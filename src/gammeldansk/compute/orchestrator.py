"""Orchestrator: keep a run training on the best available provider.

Each poll:
- read the run's lease and latest checkpoint, and each provider's status
  and quota;
- if the run is done (latest step at the budget, no live lease): notify
  once and do nothing;
- if no worker holds a live lease and none is starting: start the first
  provider in the preference order that is usable;
- if a worker holds the lease but a better provider is usable: start it.
  Its worker asks the holder to hand over (lease `yield_to`), the holder
  saves and releases, and the new worker takes over. This is how the Mac
  yields to a faster provider;
- notify on every change: holder, provider states, starts, blocks.

Usable: in the order, not blocked, quota unknown or above the minimum,
not already running or starting for this run, and for the Mac, the GPU
lock (compute.lock) not held by another process. Each unusable provider
gets a reason in `info["why_not"]`.

Lost lease: a lease that expired without a release means the worker died
(a Colab session closed or hit its usage limit). The orchestrator notifies
once, and a manual provider is blocked for `lost_cooldown` seconds (1 h by
default), so the next poll starts the next provider in the order instead
of sending the same link again. Cloud workers run with a short lease
(compute.code.CLOUD_LEASE_SECONDS), so this happens within minutes.

Blocks: a provider whose worker ended in error is blocked until Kasper
resets it (`gd orchestrate --reset <provider>`), so nothing retries in a
loop. A manual start (Colab link) that doesn't take the lease within the
grace period blocks that provider for six hours.

Dry run: decide and notify, but start nothing.

Checkpoint evals (opt-in, off by default): with an `eval_trigger`
(compute.eval_trigger, `gd orchestrate --eval-every N`), each poll
passes the latest checkpoint step to it, and it starts `gd eval` when a
new checkpoint is due.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.config import RunConfig
from ..core.lease import Lease
from ..monitor.port import Notifier
from .lock import gpu_lock_holder
from .port import Provider

MANUAL_COOLDOWN = 6 * 3600
LOST_COOLDOWN = 3600


@dataclass
class Decision:
    action: str  # "none", "start", "done"
    provider: str | None = None
    reason: str = ""
    info: dict = field(default_factory=dict)


def provider_of(lease: Lease | None) -> str | None:
    return lease.holder.split(":", 1)[0] if lease else None


class Orchestrator:
    def __init__(self, config: RunConfig, config_path: str, store,
                 providers: dict[str, Provider], notifier: Notifier, state_path: Path,
                 *, dry_run: bool = False, clock: Callable[[], float] = time.time,
                 log: Callable[[str], None] = print,
                 lost_cooldown: float = LOST_COOLDOWN,
                 runs_dir: str | Path | None = None, eval_trigger=None):
        self.c, self.config_path, self.store = config, config_path, store
        self.eval_trigger = eval_trigger
        self.providers, self.notifier = providers, notifier
        self.state_path, self.dry_run = Path(state_path), dry_run
        self.clock, self.log = clock, log
        self.lost_cooldown = lost_cooldown
        self.runs_dir = runs_dir  # where the Mac GPU lock lives; None: skip
        self.state = (json.loads(self.state_path.read_text())
                      if self.state_path.exists() else {})
        self.state.setdefault("pending", {})  # provider -> start time
        self.state.setdefault("blocked", {})  # provider -> until (inf: manual)
        self.state.setdefault("seen", {})  # what was last notified

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, default=str))
        tmp.replace(self.state_path)

    def _change(self, key: str, value: Any, message: str, event: str) -> None:
        if self.state["seen"].get(key) != value:
            self.state["seen"][key] = value
            self.notifier.notify(event, f"{self.c.name}: {message}")

    def reset(self, provider: str) -> None:
        self.state["blocked"].pop(provider, None)
        self.state["pending"].pop(provider, None)
        self._save()

    def _block(self, name: str, until: float, why: str) -> None:
        self.state["blocked"][name] = until
        self.state["pending"].pop(name, None)
        self.notifier.notify("blocked", f"{self.c.name}: {name} blocked ({why})")

    def poll(self) -> Decision:
        c, p = self.c, self.c.providers
        now = self.clock()
        lease, _ = self.store.read_lease()
        live = lease if lease is not None and lease.alive(now) else None
        holder = provider_of(live)
        latest = self.store.latest_checkpoint()
        step = latest.step if latest else 0

        statuses: dict[str, dict] = {}
        quotas: dict[str, float | None] = {}
        for name, prov in self.providers.items():
            try:
                statuses[name] = prov.status(c.name)
            except Exception as exc:
                statuses[name] = {"state": "unknown", "error": type(exc).__name__}
            try:
                quotas[name] = prov.quota_seconds()
            except Exception:
                quotas[name] = None
        self._change("holder", holder or "none",
                     f"{holder} trains from step {step}" if holder
                     else f"no worker holds the lease (step {step})", "holder")
        for name, st in statuses.items():
            self._change(f"state:{name}", st.get("state"),
                         f"{name} is {st.get('state')}", "provider")
        if lease is not None and live is None and self.state["seen"].get(
                "lost") != lease.token:
            # Expired without a release: the worker died. Once per lease.
            self.state["seen"]["lost"] = lease.token
            dead = provider_of(lease)
            silent = now - lease.heartbeat_at
            self.notifier.notify("lost", f"{c.name}: {dead} lost the lease at step "
                                 f"{step} (no heartbeat for {silent:.0f} s)")
            self.state["pending"].pop(dead, None)
            if getattr(self.providers.get(dead), "manual", False):
                self._block(dead, now + self.lost_cooldown, "lease lost")

        # Pending starts end when the provider holds the lease, fails or times out.
        for name, started in list(self.state["pending"].items()):
            state = statuses.get(name, {}).get("state")
            if holder == name:
                self.state["pending"].pop(name)
            elif state in ("error", "quota"):
                self._block(name, math.inf if state == "error" else now + 3600 * 24,
                            f"worker ended with {state}")
            elif now - started > p.start_grace_seconds:
                if getattr(self.providers.get(name), "manual", False):
                    self._block(name, now + MANUAL_COOLDOWN, "start link not used")
                elif state != "running":
                    self._block(name, math.inf, "started but never took the lease")
                else:
                    self.state["pending"].pop(name)
        for name, until in list(self.state["blocked"].items()):
            if until != math.inf and float(until) <= now:
                self.state["blocked"].pop(name)

        order = [n for n in p.order if n in self.providers]
        why_not = {n: r for n in order if (r := self._why_not(
            n, holder, statuses, quotas))}
        info = {"step": step, "holder": holder, "statuses": statuses,
                "quotas": quotas, "pending": dict(self.state["pending"]),
                "blocked": dict(self.state["blocked"]), "why_not": why_not}
        if step >= c.budget.steps and live is None:
            self._change("done", True, f"done at step {step}", "done")
            self._save()
            return Decision("none", reason="run done", info=info)

        def rank(name: str | None) -> int:
            return order.index(name) if name in order else len(order)

        starting = [n for n in self.state["pending"] if n != holder]
        best = next((n for n in order if n not in why_not), None)
        decision = Decision("none", info=info)
        if live is None:
            if starting:
                decision.reason = f"waiting for {starting[0]} to take the lease"
            elif best is None:
                decision.reason = "no usable provider: " + "; ".join(
                    f"{n} {r}" for n, r in why_not.items())
                self._change("stuck", True, "no usable provider", "stuck")
            else:
                decision = Decision("start", best, "no live lease", info)
        elif best is not None and rank(best) < rank(holder):
            if any(rank(n) < rank(holder) for n in starting):
                decision.reason = "a better provider is starting"
            else:
                decision = Decision("start", best, f"better than {holder}", info)
        else:
            decision.reason = f"{holder} holds the lease"
            self.state["seen"].pop("stuck", None)

        if decision.action == "start":
            self._start(decision)
        self._save()
        return decision

    def _why_not(self, name: str, holder: str | None, statuses: dict,
                 quotas: dict) -> str:
        """Why a provider can't start now; empty if it can."""
        reasons = []
        if name in self.state["blocked"]:
            reasons.append("blocked")
        if name == holder:
            reasons.append("holds the lease")
        q = quotas.get(name)
        if q is not None and q < self.c.providers.min_quota_seconds:
            reasons.append("quota exhausted")
        if statuses.get(name, {}).get("state") == "running":
            reasons.append("running")
        if name == "mac" and self.runs_dir is not None:
            pid = gpu_lock_holder(self.runs_dir)
            if pid is not None:
                reasons.append(f"GPU busy (pid {pid})")
        return ", ".join(reasons)

    def _start(self, d: Decision) -> None:
        name = d.provider
        if self.dry_run:
            self.notifier.notify("dry-run", f"{self.c.name}: would start {name} "
                                 f"({d.reason})")
            return
        try:
            out = self.providers[name].start(self.config_path) or {}
        except Exception as exc:
            self._block(name, math.inf, f"start failed: {type(exc).__name__}")
            d.action, d.reason = "none", f"start of {name} failed"
            return
        d.info["started"] = out
        self.state["pending"][name] = self.clock()
        if out.get("link"):
            self.notifier.notify("click", f"{self.c.name}: start {name} here: "
                                 f"{out['link']} (next.json points at {self.c.name})")
        else:
            self.notifier.notify("start", f"{self.c.name}: started {name} "
                                 f"({d.reason})")

    def loop(self, interval: float, once: bool = False) -> None:
        while True:
            try:
                d = self.poll()
                self.log(json.dumps({"event": "poll", "action": d.action,
                                     "provider": d.provider, "reason": d.reason,
                                     "step": d.info.get("step"),
                                     "holder": d.info.get("holder")}))
                if self.eval_trigger and self.eval_trigger.check(d.info.get("step")):
                    self.log(json.dumps({"event": "eval_started",
                                         "step": d.info.get("step")}))
                    self._save()
            except Exception as exc:
                self.log(json.dumps({"event": "poll_error",
                                     "error": type(exc).__name__,
                                     "detail": re.sub(r"\?\S+", "?...",
                                                      str(exc))[:200]}))
            if once:
                return
            time.sleep(interval)
