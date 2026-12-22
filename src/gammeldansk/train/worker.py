"""The worker: train one run segment wherever it runs.

    acquire lease (or exit; or ask the holder to hand over and wait)
    load latest checkpoint from the RunStore (or initialise)
    loop: train step -> heartbeat -> checks (eval, samples, checkpoint)
    stop on: budget done, time limit, deadline, lost lease, handover
             request, health stop, signal
    final checkpoint -> verify -> release lease

During evaluation and checkpoint uploads a thread keeps heartbeating, so
a long upload does not outlive the lease. If the lease is lost anyway
(a fenced write raises LeaseLost), the worker stops without writing.

Only ports are imported here. cli.py wires the adapters.
"""

from __future__ import annotations

import hashlib
import json
import math
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ..backends.port import Backend, TrainState
from ..core import checkpoint as ck
from ..core import lease as leases
from ..core.batchplan import BatchPlan, DocFeed, PlanSpec
from ..core.config import RunConfig
from ..core.ledger import LedgerRecord
from ..core.objectives import Batch, ObjectiveStack
from ..core.sampled_head import SampledHead
from ..core.schedule import learning_rate
from ..data.port import Tokenizer
from ..eval import panels, samples
from ..monitor.port import (
    PERCENT,
    PROVIDER,
    PROVIDER_CODES,
    SAMPLES,
    SPEED,
    TRAIN_LOSS,
    TRAIN_LR,
    VALIDATION,
    Board,
    Health,
    HealthStop,
    Notifier,
)
from ..runs.port import RunStore

CHECK_ROWS = 8


@dataclass
class Deps:
    store: RunStore
    make_backend: Callable[[], Backend]
    feed: DocFeed
    val_rows: np.ndarray
    val_labels: np.ndarray
    tokenizer: Tokenizer | None
    byte_widths: np.ndarray | None
    health: Health
    board: Board
    notifier: Notifier
    provider: str
    holder: str
    clock: Callable[[], float] = time.time
    objectives: ObjectiveStack | None = None  # None: plain next-token training


@dataclass
class Options:
    kind: str = "segment"
    save_checkpoints: bool = True
    stop_at_step: int | None = None
    max_seconds: float | None = None
    deadline: float | None = None  # wall clock (deps.clock) to stop by
    wait_lease: float = 0.0  # seconds to wait for a handover if held
    stop_file: Path | None = None
    trace: Path | None = None
    log: Callable[[str], None] = print


@dataclass
class Result:
    stop_reason: str
    start_step: int = 0
    end_step: int = 0
    saved_step: int | None = None
    metrics: dict = field(default_factory=dict)


def utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def plan_spec(c: RunConfig) -> PlanSpec:
    d = c.data
    return PlanSpec(tuple((g.name, g.weight) for g in d.genres), d.context, d.lanes,
                    d.docs_per_block, d.shuffle_block, d.passes, c.seed)


class _Signals:
    def __init__(self):
        self.received: int | None = None
        self.previous = {}

    def __enter__(self):
        for s in (signal.SIGTERM, signal.SIGINT):
            try:
                self.previous[s] = signal.signal(s, self._handle)
            except ValueError:  # not the main thread
                pass
        return self

    def _handle(self, signum, frame):
        self.received = signum

    def __exit__(self, *exc):
        for s, h in self.previous.items():
            signal.signal(s, h)


class _Keepalive:
    """Heartbeat from a thread while the loop pauses (evaluation, upload)."""

    def __init__(self, store, lease, ttl: float, every: float, clock):
        self.store, self.lease, self.ttl = store, lease, ttl
        self.every, self.clock = every, clock
        self.lost = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self):
        if self.every > 0:
            self._thread = threading.Thread(target=self._loop, daemon=True,
                                            name="gd-keepalive")
            self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.wait(self.every):
            try:
                lease = leases.heartbeat(self.store, self.lease, self.ttl,
                                         self.clock())
            except Exception:  # network hiccup: try again next beat
                continue
            if lease is None:
                self.lost = True
                return
            self.lease = lease

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if exc_type is not None and issubclass(exc_type, leases.LeaseLost):
            self.lost = True
            return True
        return False


class Worker:
    def __init__(self, config: RunConfig, deps: Deps, options: Options | None = None):
        self.c, self.d, self.o = config, deps, options or Options()
        self.genres = [g.name for g in config.data.genres]
        self.total = config.budget.steps

    # Helpers

    def _keepalive(self, lease) -> _Keepalive:
        c = self.c.checks
        return _Keepalive(self.d.store, lease, c.lease_seconds, c.heartbeat_seconds,
                          self.d.clock)

    def _log(self, event: str, **kw) -> None:
        self.o.log(json.dumps({"event": event, "time": utc(), **kw}, allow_nan=False))

    def _check_loss(self, backend: Backend) -> float:
        return float(backend.row_losses(self.d.val_rows[:CHECK_ROWS]).mean())

    def _meta(self, backend, step, plan, head, best, last_val, adam_step) -> dict:
        rng = {"head": head.state_dict()}
        if self.d.objectives is not None:
            rng["objectives"] = self.d.objectives.state_dict()
        return {
            "run": self.c.name,
            "step": step,
            "targets": step * self.c.tokens_per_step,
            "adam_step": adam_step,
            "data_cursor": plan.state_dict(),
            "coverage": plan.coverage(),
            "rng": rng,
            "config_hash": self.c.recipe_hash(),
            "config": self.c.to_dict(),
            "code": ck.git_commit(),
            "backend": backend.name,
            "precision": backend.precision,
            "provider": self.d.provider,
            "val_loss": last_val,
            "best_val_loss": best,
            "check_loss": self._check_loss(backend),
            "saved_at": utc(),
        }

    def _save(self, backend, step, plan, head, best, last_val) -> int:
        # Peak memory here is what trips the Mac's health guard: get the
        # state once (views on MLX), verify one tensor at a time, and drop
        # it before the upload.
        state = backend.get_state()
        meta = self._meta(backend, step, plan, head, best, last_val,
                          state.adam_step)
        ckpt = ck.Checkpoint(state.weights, state.m, state.v, meta)
        staging = self.d.store.scratch_dir() / f"step-{step}"
        ck.save(ckpt, staging)
        ck.verify_saved(ckpt, staging)
        del state, ckpt
        score = last_val if last_val is not None else math.inf
        ref = self.d.store.put_checkpoint(staging, step, score)
        self._log("checkpoint", step=step, sha256=ref.sha256[:16], score=score)
        return step

    def _resume(self, backend: Backend):
        ref = self.d.store.latest_checkpoint()
        if ref is None:
            backend.init(self.c.seed)
            return 0, None, None, None, None
        ckpt = ck.load(self.d.store.fetch_checkpoint(ref))
        evict = getattr(self.d.store, "evict_cache", None)
        if evict:
            evict()  # the weights are in memory now; keep one copy on disk
        meta = ckpt.meta
        if meta["config_hash"] != self.c.recipe_hash():
            raise ValueError("The latest checkpoint was trained with another recipe")
        backend.set_state(TrainState(ckpt.weights, ckpt.m, ckpt.v, meta["adam_step"]))
        got = self._check_loss(backend)
        same = (meta["backend"], meta["precision"]) == (backend.name, backend.precision)
        tol = 1e-3 if same else 0.05
        if abs(got - meta["check_loss"]) > tol * max(1.0, abs(meta["check_loss"])):
            raise ValueError(
                f"Recovery check failed: {got:.5f} vs saved {meta['check_loss']:.5f}")
        self._log("resume", step=meta["step"], from_backend=meta["backend"],
                  backend=backend.name, check_loss=got, saved=meta["check_loss"])
        return (meta["step"], meta["data_cursor"], meta["rng"],
                meta.get("best_val_loss"), meta.get("val_loss"))

    # The loop

    def run(self) -> Result:
        with _Signals() as self._signals:
            return self._run()

    def _acquire(self):
        c, d, o = self.c, self.d, self.o
        lease = leases.acquire(d.store, d.holder, c.checks.lease_seconds, d.clock())
        if lease is not None or o.wait_lease <= 0:
            return lease
        give_up = d.clock() + o.wait_lease
        asked = False
        while lease is None and d.clock() < give_up:
            if not asked:
                asked = leases.request_handover(d.store, d.holder, d.clock())
                if asked:
                    self._log("handover_requested")
            time.sleep(min(15.0, max(1.0, c.checks.heartbeat_seconds / 4)))
            lease = leases.acquire(d.store, d.holder, c.checks.lease_seconds,
                                   d.clock())
        return lease

    def _run(self) -> Result:
        c, d, o = self.c, self.d, self.o
        lease = self._acquire()
        if lease is None:
            self._log("lease_held")
            return Result("lease held")
        lost = False
        backend = None
        result = Result("error")
        started = utc()
        try:
            d.health.check(force=True)
            backend = d.make_backend()
            step, cursor, rng_state, best, last_val = self._resume(backend)
            start_step = saved = step
            result = Result("running", start_step, step)
            plan = BatchPlan(plan_spec(c), d.feed, cursor)
            head = SampledHead(c.model.vocab, c.head.sampled, c.seed, c.head.correct)
            objectives = d.objectives
            if rng_state is not None:
                head.load_state_dict(rng_state["head"])
                if objectives is not None and "objectives" in rng_state:
                    objectives.load_state_dict(rng_state["objectives"])
            # Points after the checkpoint from a crashed session are dropped.
            mark = step + 1
            if step:
                d.board.restart(mark)
            d.board.layout(mark)
            d.board.scalars(mark, {PROVIDER: PROVIDER_CODES.get(d.provider, 0)})
            d.board.text(mark, "provider", f"{d.provider} ({backend.name}, "
                         f"{backend.device}, {backend.precision})")
            d.notifier.notify("start", f"{c.name}: {d.provider} from step {step}")
            self._log("start", run=c.name, step=step, backend=backend.name,
                      device=backend.device, precision=backend.precision,
                      micro_rows=backend.micro_rows, provider=d.provider,
                      objectives=[o.kind for o in c.objectives])

            t0 = time.monotonic()
            beat = d.clock()
            window_t, window_tokens, losses = time.monotonic(), 0, []
            clipped = 0
            trace = open(o.trace, "a") if o.trace else None
            reason = None
            while reason is None:
                if step >= self.total:
                    reason = "budget done"
                    break
                if o.stop_at_step is not None and step >= o.stop_at_step:
                    reason = "stop step"
                    break
                limit = o.max_seconds or c.budget.session_seconds
                if limit and time.monotonic() - t0 >= limit:
                    reason = "time limit"
                    break
                if o.deadline is not None and d.clock() >= o.deadline:
                    reason = "deadline"
                    break
                if o.stop_file is not None and o.stop_file.exists():
                    reason = "stop file"
                    break
                if self._signals.received is not None:
                    reason = f"signal {self._signals.received}"
                    break
                try:
                    d.health.check()
                except HealthStop as exc:
                    reason = f"health: {exc}"
                    break

                try:
                    rows, _ = plan.next_batch(c.budget.rows)
                except StopIteration:
                    reason = "data exhausted"
                    break
                batch = rows
                if objectives is not None:
                    batch = objectives.apply(rows, plan.last_passes, step)
                lr = learning_rate(step + 1, self.total, c.optim.lr, c.schedule)
                sample = None
                if step < c.head.until * self.total and c.head.sampled < c.model.vocab:
                    sample = head.draw(batch)
                r = backend.train_step(batch, lr, sample)
                step += 1
                result.end_step = step
                losses.append(r.loss)
                clipped += r.grad_norm > c.optim.clip
                window_tokens += rows.shape[0] * (rows.shape[1] - 1)
                if trace:
                    trace.write(json.dumps({
                        "step": step, "lr": lr, "loss": r.loss,
                        "grad_norm": r.grad_norm,
                        "batch": hashlib.sha256(rows.tobytes()).hexdigest()[:16],
                        "inputs": (hashlib.sha256(batch.inputs.tobytes()).hexdigest()
                                   [:16] if isinstance(batch, Batch) else None),
                        "head": sample is not None, "backend": backend.name}) + "\n")
                    trace.flush()

                if step % c.checks.log_every == 0 or step == self.total:
                    elapsed = time.monotonic() - window_t
                    speed = window_tokens / elapsed if elapsed > 0 else 0.0
                    row = {"step": step, "time": utc(), "loss": float(np.mean(losses)),
                           "lr": lr, "grad_norm": r.grad_norm, "tokens_per_s": speed,
                           "progress": step / self.total,
                           "head": "sampled" if sample is not None else "full",
                           "backend": backend.name, "provider": d.provider,
                           "clip_frac": clipped / max(1, len(losses))}
                    memory = getattr(backend, "memory", None)
                    if memory is not None:
                        row.update({f"mem_{k}": v for k, v in memory().items()})
                    d.store.append_metrics([row])
                    d.board.scalars(step, {TRAIN_LOSS: row["loss"], TRAIN_LR: lr,
                                           PERCENT: 100 * step / self.total,
                                           SPEED: speed})
                    self._log("train", **{k: row[k] for k in
                                          ("step", "loss", "lr", "tokens_per_s")})
                    result.metrics["tokens_per_s"] = speed
                    window_t, window_tokens, losses = time.monotonic(), 0, []
                    clipped = 0

                if d.clock() - beat >= c.checks.heartbeat_seconds:
                    lease = leases.heartbeat(d.store, lease, c.checks.lease_seconds,
                                             d.clock())
                    beat = d.clock()
                    if lease is None:
                        lost = True
                        reason = "lost lease"
                        break
                    if lease.yield_to:
                        reason = ("stop requested" if lease.yield_to == leases.STOP
                                  else f"handover to {lease.yield_to}")
                        break

                pause = time.monotonic()
                with self._keepalive(lease) as keep:
                    last_val, best = self._checks(backend, step, plan, head, best,
                                                  last_val)
                    if o.save_checkpoints and step % c.checks.checkpoint_every == 0:
                        saved = self._save(backend, step, plan, head, best,
                                           last_val)
                window_t += time.monotonic() - pause
                lease = keep.lease
                if keep.lost:
                    lost = True
                    reason = "lost lease"
                    break

            if trace:
                trace.close()
            if not lost and o.save_checkpoints and step > saved:
                with self._keepalive(lease) as keep:
                    if last_val is None or step % c.checks.eval_every:
                        last_val, best = self._evaluate(backend, step, best)
                    saved = self._save(backend, step, plan, head, best, last_val)
                lease = keep.lease
                if keep.lost:
                    lost = True
                    reason = "lost lease"
            result.stop_reason = reason
            result.saved_step = saved if o.save_checkpoints else None
            result.metrics.update(val_loss=last_val, best_val_loss=best,
                                  coverage=plan.coverage())
            self._log("stop", reason=reason, step=step, saved=result.saved_step)
            d.notifier.notify("stop", f"{c.name}: {reason} at step {step}")
            d.store.append_ledger(LedgerRecord(
                kind=o.kind, run=c.name, hypothesis=c.hypothesis,
                config_hash=c.recipe_hash(), config=c.to_dict(), provider=d.provider,
                backend=f"{backend.name}/{backend.device}/{backend.precision}",
                start_step=start_step, end_step=step, started_at=started,
                finished_at=utc(), stop_reason=reason,
                result={k: v for k, v in result.metrics.items() if k != "coverage"},
                code=ck.git_commit()))
            return result
        except BaseException as exc:
            d.notifier.notify("fail", f"{c.name}: {type(exc).__name__}")
            raise
        finally:
            if not lost:
                leases.release(d.store, lease)
            if backend is not None:
                backend.close()
            d.board.close()

    # Checks

    def _evaluate(self, backend, step, best):
        m = panels.validate(backend, self.d.val_rows, self.d.val_labels, self.genres,
                            self.d.byte_widths)
        values = {VALIDATION + "overall": m["val_loss"]}
        values.update({VALIDATION + g: v for g, v in m["val_genres"].items()})
        self.d.board.scalars(step, values)
        self.d.store.append_metrics([{"step": step, "time": utc(), **m}])
        self._log("eval", step=step, val_loss=m["val_loss"], bpb=m.get("val_bpb"))
        best = m["val_loss"] if best is None else min(best, m["val_loss"])
        return m["val_loss"], best

    def _checks(self, backend, step, plan, head, best, last_val):
        c = self.c.checks
        if step % c.eval_every == 0:
            last_val, best = self._evaluate(backend, step, best)
            self.d.store.append_metrics([{"step": step, "coverage": plan.coverage()}])
        if self.d.tokenizer is not None and step % c.samples_every == 0:
            out = samples.generate(backend, self.d.tokenizer)
            self.d.store.append_samples(step, out)
            self.d.board.text(step, SAMPLES, samples.markdown(out))
        return last_val, best
