"""Run status for babysitters (`gd status`): read-only, fast, safe to poll.

One report per call: the lease, progress, speed, checkpoint, validation
loss, deadline, each provider's availability, and a verdict:

- healthy: a worker holds a live lease and heartbeats on time;
- stalled: the lease is live but the last heartbeat is older than
  `stall_seconds`. It turns into lost when the lease expires;
- lost: the lease expired without a release; the worker died;
- starting: no lease yet, but a cloud session reported it is starting;
- done: the latest checkpoint is at the step budget and no lease is held;
- needs-action: no worker holds the run and none is starting.

Reads only: the run repo (lease, slots, the latest checkpoint's meta, the
last metrics part), the control repo (next.json, session notes), the
orchestrator state file, launchd and runs/.gpu.lock. It never takes a
lock or writes to a repo.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from ..core.lease import Lease
from .lock import gpu_lock_holder

START_WINDOW = 1800  # a session note this recent counts as starting


def _age(now: float, t: float | None) -> float | None:
    return None if t is None else round(now - t, 1)


def _iso_time(text: str | None) -> float | None:
    if not text:
        return None
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


class RunView:
    """What the status needs from a store, read at one head for hub stores."""

    def __init__(self, store):
        self.store = store
        self.hub = hasattr(store, "repo") and hasattr(store, "api")
        self.head = store.head() if self.hub else None

    def _text(self, path: str) -> str | None:
        if self.hub:
            return self.store.read_text(path, self.head)
        p = self.store.root / path
        return p.read_text(encoding="utf-8") if p.exists() else None

    def lease(self) -> Lease | None:
        text = self._text("lease.json")
        if not text:
            return None
        d = json.loads(text).get("lease")
        return Lease.from_dict(d) if d else None

    def slots(self) -> dict:
        text = self._text("slots.json")
        return json.loads(text) if text else {}

    def checkpoint_meta(self, step: int) -> dict | None:
        path = ("checkpoints/latest/meta.json" if self.hub
                else f"checkpoints/step-{step}/meta.json")
        text = self._text(path)
        return json.loads(text) if text else None

    def metric_rows(self, max_parts: int = 3) -> list[dict]:
        """The newest metrics rows, oldest first, from the last few parts."""
        if self.hub:
            files = self.store.api.list_repo_files(self.store.repo, revision=self.head)
            parts = sorted(f for f in files
                           if f.startswith("records/") and "/metrics-" in f)
            texts = [self._text(f) or "" for f in parts[-max_parts:]]
        else:
            lines = (self._text("metrics.jsonl") or "").splitlines()
            texts = ["\n".join(lines[-2000:])]
        rows = []
        for text in texts:
            for line in text.splitlines():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return rows


def provider_report(name: str, prov, run: str, *, blocked: dict, min_quota: float,
                    runs_dir: str | Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        st = prov.status(run)
        out["state"] = st.get("state", "unknown")
    except Exception as exc:
        out["state"], out["error"] = "unknown", type(exc).__name__
    if name == "colab":
        out["quota"] = "unknown"
    else:
        try:
            q = prov.quota_seconds()
            out["quota"] = "unlimited" if q is None else round(q / 3600, 2)
        except Exception as exc:
            out["quota"], out["quota_error"] = "unknown", type(exc).__name__
    if name == "kaggle" and hasattr(prov, "ready"):
        out["preflight_ok"] = bool(prov.ready())
    if name == "mac" and runs_dir is not None:
        out["gpu_lock_pid"] = gpu_lock_holder(runs_dir)
    reasons = []
    if name in blocked:
        until = blocked[name]
        reasons.append("blocked" + ("" if until == float("inf") else
                                    f" until {datetime.fromtimestamp(until):%H:%M}"))
    if out["state"] in ("running", "starting"):
        reasons.append(out["state"])
    if name == "kaggle" and out.get("preflight_ok") is False:
        reasons.append("preflight not passed")
    elif isinstance(out.get("quota"), float) and out["quota"] * 3600 < min_quota:
        reasons.append("quota exhausted")
    if name == "mac" and out.get("gpu_lock_pid"):
        reasons.append(f"GPU busy (pid {out['gpu_lock_pid']})")
    out["available"] = not reasons
    if reasons:
        out["why_not"] = ", ".join(reasons)
    return out


def report(c, store, providers: dict, *, now: float,
           read_next: Callable[[], dict | None] | None = None,
           read_session: Callable[[str], dict | None] | None = None,
           orchestrator_state: Path | None = None,
           runs_dir: str | Path | None = None,
           stall_seconds: float | None = None,
           history: bool = False) -> dict[str, Any]:
    """The status of run `c`. Every input is read once.

    With `history`, also the loss curves of the newest metrics parts,
    thinned to at most HISTORY_POINTS points each (for the dashboard).
    """
    view = RunView(store)
    lease = view.lease()
    slots = view.slots()
    latest = slots.get("latest")
    step_ck = latest["step"] if latest else 0
    meta = view.checkpoint_meta(step_ck) if latest else None
    rows = view.metric_rows()
    train = next((r for r in reversed(rows) if "tokens_per_s" in r), None)
    val = next((r for r in reversed(rows) if "val_loss" in r), None)
    hb = c.checks.heartbeat_seconds
    ttl = (lease.expires_at - lease.heartbeat_at) if lease else c.checks.lease_seconds
    # Default: 2.5 beats (at least 2 min), but never more than half the lease.
    stall = stall_seconds or min(max(2.5 * hb, 120.0), ttl / 2)
    total = c.budget.steps

    step = max(step_ck, train["step"] if train else 0)
    out: dict[str, Any] = {
        "run": c.name, "repo": getattr(store, "repo", str(getattr(store, "root", ""))),
        "time": round(now, 1),
        "step": step, "steps_total": total,
        "progress": round(step / total, 4) if total else None,
        "targets": step * c.tokens_per_step, "targets_total": total * c.tokens_per_step,
        "tokens_per_s": round(train["tokens_per_s"], 1) if train else None,
        "metrics_age_s": _age(now, _iso_time(train.get("time"))) if train else None,
        "checkpoint": None, "val_loss": None, "lease": None, "deadline": None,
        "session": None, "next": None, "eta_s": None,
    }
    if latest:
        saved = _iso_time(meta.get("saved_at")) if meta else None
        out["checkpoint"] = {"step": step_ck, "age_s": _age(now, saved),
                             "provider": meta.get("provider") if meta else None}
    if train and train.get("tokens_per_s") and total:
        left = max(total - step, 0) * c.tokens_per_step
        out["eta_s"] = round(left / train["tokens_per_s"])
    if val:
        out["val_loss"] = {"value": round(val["val_loss"], 5), "step": val["step"]}
        if val.get("val_bpb") is not None:
            out["val_loss"]["bpb"] = round(val["val_bpb"], 5)
    elif meta and meta.get("val_loss") is not None:
        out["val_loss"] = {"value": round(meta["val_loss"], 5), "step": step_ck}

    holder = lease.holder.split(":", 1)[0] if lease else None
    if lease:
        out["lease"] = {
            "holder": lease.holder, "provider": holder,
            "alive": lease.alive(now),
            "heartbeat_age_s": _age(now, lease.heartbeat_at),
            "expires_in_s": round(lease.expires_at - now, 1),
            "ttl_s": round(lease.expires_at - lease.heartbeat_at, 1),
            "yield_to": lease.yield_to or None,
        }

    # Cloud sessions: the holder's note, else the most recent one.
    notes = {}
    if read_session:
        for name in providers:
            if name != "mac":
                try:
                    note = read_session(name)
                except Exception:
                    note = None
                if note:
                    notes[name] = note
    session = notes.get(holder) or max(notes.values(), key=lambda n: n.get("at", 0),
                                       default=None)
    if session:
        out["session"] = {k: session.get(k) for k in
                          ("provider", "host", "state", "rc")}
        out["session"]["age_s"] = _age(now, session.get("at"))
        if (session.get("deadline") and session.get("state") != "ended"
                and holder in (None, session.get("provider"))):
            out["deadline"] = {"at": session["deadline"],
                               "in_s": round(session["deadline"] - now, 1),
                               "provider": session.get("provider")}
    if read_next:
        try:
            nxt = read_next()
        except Exception:
            nxt = None
        if nxt:
            out["next"] = {"run": nxt.get("run"), "provider": nxt.get("provider"),
                           "age_s": _age(now, nxt.get("requested_at"))}

    orch = {}
    if orchestrator_state and Path(orchestrator_state).exists():
        orch = json.loads(Path(orchestrator_state).read_text())
    blocked = {k: float(v) for k, v in orch.get("blocked", {}).items()}
    out["orchestrator"] = {"blocked": sorted(blocked), "pending":
                           sorted(orch.get("pending", {}))} if orch else None
    out["providers"] = {
        name: provider_report(name, prov, c.name, blocked=blocked,
                              min_quota=c.providers.min_quota_seconds,
                              runs_dir=runs_dir)
        for name, prov in providers.items()}
    order = [n for n in c.providers.order if n in out["providers"]]
    out["next_provider"] = next((n for n in order
                                 if out["providers"][n]["available"]), None)

    if history:
        out["history"] = curves(rows)
    out["verdict"], out["reason"] = verdict(out, lease, now, stall)
    warnings = []
    if out["repo"].startswith(("Juunge/", "juunge/")) and hb < 60:
        warnings.append(f"heartbeat_seconds={hb:g}: each heartbeat is a hub commit; "
                        "use 60 or more for real runs")
    out["warnings"] = warnings
    return out


HISTORY_POINTS = 200


def _thin(points: list, n: int = HISTORY_POINTS) -> list:
    if len(points) <= n:
        return points
    every = len(points) / n
    return [points[int(i * every)] for i in range(n - 1)] + [points[-1]]


def curves(rows: list[dict]) -> dict[str, list]:
    """[step, value] pairs: training loss, validation loss and bits per byte.

    A resumed session repeats steps; the newest row for a step wins.
    """
    out: dict[str, dict] = {"train_loss": {}, "val_loss": {}, "val_bpb": {}}
    for r in rows:
        for key, name in (("loss", "train_loss"), ("val_loss", "val_loss"),
                          ("val_bpb", "val_bpb")):
            if isinstance(r.get(key), int | float) and "step" in r:
                out[name][r["step"]] = round(r[key], 5)
    return {k: _thin(sorted([s, v] for s, v in d.items())) for k, d in out.items()}


def verdict(r: dict, lease: Lease | None, now: float, stall: float) -> tuple[str, str]:
    if lease is not None and lease.alive(now):
        age = now - lease.heartbeat_at
        if age > stall:
            return "stalled", (f"{lease.holder}: no heartbeat for {age:.0f} s; the "
                               f"lease expires in {lease.expires_at - now:.0f} s")
        why = f"{lease.holder} at step {r['step']}, heartbeat {age:.0f} s ago"
        if lease.yield_to:
            why += f"; asked to yield to {lease.yield_to}"
        return "healthy", why
    if r["step"] >= r["steps_total"]:
        return "done", f"checkpoint at step {r['step']} of {r['steps_total']}"
    if lease is not None:
        return "lost", (f"{lease.holder} stopped heartbeating "
                        f"{now - lease.heartbeat_at:.0f} s ago; the lease expired "
                        f"{now - lease.expires_at:.0f} s ago; resume point: "
                        f"checkpoint step {(r['checkpoint'] or {}).get('step', 0)}")
    s = r.get("session")
    if s and s.get("state") in ("starting", "training") and (
            s.get("age_s") or 0) < START_WINDOW:
        return "starting", (f"{s['provider']} session {s['state']} "
                            f"{s['age_s']:.0f} s ago")
    nxt = r.get("next_provider")
    return "needs-action", (f"no worker holds the run at step {r['step']}; "
                            + (f"start {nxt}" if nxt else "no provider is available"))


def text(r: dict) -> str:
    """A few lines for people."""
    lines = [f"{r['run']}: {r['verdict'].upper()} - {r['reason']}"]
    pct = 100 * (r["progress"] or 0)
    lines.append(f"step {r['step']}/{r['steps_total']} ({pct:.1f}%)"
                 + (f", {r['tokens_per_s']:.0f} tokens/s" if r["tokens_per_s"] else ""))
    if r["checkpoint"]:
        ck = r["checkpoint"]
        age = f", {ck['age_s'] / 60:.0f} min ago" if ck["age_s"] is not None else ""
        lines.append(f"checkpoint step {ck['step']}{age}")
    if r["val_loss"]:
        v = r["val_loss"]
        lines.append(f"val loss {v['value']} at step {v['step']}")
    if r["deadline"]:
        lines.append(f"deadline in {r['deadline']['in_s'] / 60:.0f} min "
                     f"({r['deadline']['provider']})")
    for name, p in r["providers"].items():
        lines.append(f"  {name}: {p['state']}, quota {p.get('quota')}, "
                     + ("available" if p["available"] else p["why_not"]))
    lines += [f"warning: {w}" for w in r["warnings"]]
    return "\n".join(lines)
