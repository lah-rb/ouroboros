"""The stage-1 replay guard: a FORECAST tripwire on the forgetting instrument, answered by a replay share the run
can raise live (operator, 2026-10-12; rock venv).

WHY. The replay loss (general text the base model already knew) is the run's forgetting instrument, and its
bound was a level: act when it crosses +3 %. Both full runs crossed it. Their trajectories
(trainer_state.json, eval_replay_loss):

    v4 (4e-5)   +3.2 % by e0.28 -> LR halved -> +2.6 %, creep to +2.86 % at e0.98 -> STEP to +3.42 % at the
                epoch boundary -> creep to +4.42 %
    v3 (stage0) +2.62 % at e0.95 -> LR cut -> +2.02 % -> STEP to +2.79 % at e1.04 -> creep to +3.45 %

So an LR cut buys a temporary drop, not a hold, and the second pass over the domain data adds a predictable
step (+0.012 / +0.017 nats). A level alarm fires after the damage. This guard forecasts the END of the run
from the level, the recent slope and the epoch-boundary steps still ahead, and acts while the forecast is over
the threshold -- before the level gets there.

THE ANSWER IS MORE REPLAY. CMR (Critical Mixture Ratio scaling law, EMNLP 2024) keeps general loss within
eps = 0.05 nats of the base with ~60 % general data at ~1B parameters, and reports general loss rising early
then RECOVERING when the share is high enough; ours ran at 15 %. So the ladder raises the replay share first
(in steps, with a dwell to measure each step), cuts the LR only once the share is at its ceiling, and stops the
run only if asked to and the level is already over.

ADDITIVE, NOT SUBSTITUTED. Replay blocks are interleaved BETWEEN domain blocks: every domain block is still
seen exactly once per domain epoch, and a higher share costs steps (compute), never domain coverage. Stage 1
holds the LR constant after warmup, so the extra steps do not bend its schedule; the run stops when the domain
epochs are done (DomainEpochStop). Replay comes from its own pool (package.py --replay-pool), walked in one
fixed order without repeats until the pool is exhausted -- the second epoch reads FRESH general text.

DETERMINISM. A training position p belongs to optimizer step p // accum. The share is a persisted
piecewise-constant schedule by step (replay_schedule.json in the run dir); within a step the replay slots are
spread evenly (a Bresenham pattern), so every position's source and block are a pure function of p and the
schedule -- across dataloader workers, ranks and resumes. A change takes effect LAG steps after the eval that
decided it, beyond any prefetched position.

THRESHOLD. eps = 0.05 nats (CMR's tolerance) until the downstream mapping (benchmarks of checkpoints at known
replay losses) replaces it with a measured one.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

SCHEDULE_FILE = "replay_schedule.json"
CONTROL_LOG = "replay_control.jsonl"
#: An optional override of the pool walk from a cursor on (pool_order.py): the unread blocks re-ordered so a
#: content class (FIM) comes at a set rate. Without it the walk is pool_permutation(seed), as always.
POOL_ORDER_FILE = "replay_pool_order.npy"
POOL_ORDER_META = "replay_pool_order.json"
#: Steps between a decision and the first step it governs: past every prefetched position (2 workers x
#: prefetch 2 blocks < one 16-block step), and past the eval on every rank.
LAG = 2


# ── the schedule ───────────────────────────────────────────────────────


class ReplaySchedule:
    """The replay share by optimizer step: [[from_step, share], ...], ascending, first at step 0. Re-read
    from disk when the file changes (dataloader workers hold their own copy of the dataset).
    """

    def __init__(self, path: str, base_share: float):
        self.path = path
        self.base_share = float(base_share)
        self.points: list[tuple[int, float]] = [(0, self.base_share)]
        self._mtime = None
        self.refresh()

    def refresh(self) -> None:
        try:
            st = os.stat(self.path)
        except OSError:
            return
        if self._mtime == st.st_mtime_ns:
            return
        try:
            with open(self.path) as fh:
                pts = json.load(fh)["points"]
        except (OSError, ValueError, KeyError):
            return  # a torn read keeps the last good schedule
        self.points = [(int(s), float(r)) for s, r in pts]
        self._mtime = st.st_mtime_ns

    def share_at(self, step: int) -> float:
        share = self.points[0][1]
        for s, r in self.points:
            if s > step:
                break
            share = r
        return share

    def current(self) -> float:
        return self.points[-1][1]

    def set_from(self, step: int, share: float) -> None:
        """From `step` on, `share` (later points are dropped: the schedule only ever governs the future)."""
        self.points = [(s, r) for s, r in self.points if s < step] + [
            (int(step), float(share))
        ]

    def save(self) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"points": self.points, "at": time.time()}, fh)
        os.replace(tmp, self.path)
        self._mtime = os.stat(self.path).st_mtime_ns


def parse_schedule(spec: str) -> list[tuple[int, float]]:
    """A preset schedule for a FRESH run (§24d: the pool is the FIM stream and its share ramps):
    'STEP:SHARE,STEP:SHARE,...' -> [(step, share), ...], first at step 0, steps ascending, shares in [0, 1]."""
    pts = []
    for part in spec.split(","):
        s, r = part.split(":")
        pts.append((int(s), float(r)))
    if not pts or pts[0][0] != 0:
        raise ValueError(f"replay schedule {spec!r}: the first point must be at step 0")
    if any(b[0] <= a[0] for a, b in zip(pts, pts[1:])):
        raise ValueError(f"replay schedule {spec!r}: steps must ascend")
    if any(not 0.0 <= r <= 1.0 for _, r in pts):
        raise ValueError(f"replay schedule {spec!r}: shares must lie in [0, 1]")
    return pts


def replay_slots(accum: int, share: float) -> int:
    """Replay blocks in one optimizer step of `accum` blocks: never all of it (a step always trains domain)."""
    return max(0, min(accum - 1, int(round(accum * share))))


def replay_before_step(schedule: ReplaySchedule, accum: int, step: int) -> int:
    """Replay positions in steps [0, step): the sum over the schedule's segments."""
    total, pts = 0, schedule.points
    for i, (s, r) in enumerate(pts):
        end = pts[i + 1][0] if i + 1 < len(pts) else None
        lo, hi = s, step if end is None else min(end, step)
        if hi > lo:
            total += (hi - lo) * replay_slots(accum, r)
    return total


def locate(p: int, schedule: ReplaySchedule, accum: int) -> tuple[bool, int]:
    """(is_replay, cursor) for training position p: the replay cursor counts replay positions before p, the
    domain cursor domain positions before p."""
    step, j = divmod(p, accum)
    k = replay_slots(accum, schedule.share_at(step))
    before = replay_before_step(schedule, accum, step) + (j * k) // accum
    is_replay = ((j + 1) * k) // accum > (j * k) // accum
    return is_replay, (before if is_replay else p - before)


# ── the dataset ────────────────────────────────────────────────────────


def pool_permutation(seed: int, n_pool: int) -> np.ndarray:
    """The replay pool's walk: one fixed shuffle, read in order without repeats until it wraps."""
    return np.random.RandomState(int(seed) ^ 0x5EED).permutation(int(n_pool))


def enrich_order(
    remaining: np.ndarray, frac: np.ndarray, target: float, heavy_at: float = 0.5
) -> np.ndarray:
    """`remaining` (block ids in walk order) re-ordered so the running mean of `frac` (each block's share of
    the content class, aligned with `remaining`) tracks `target`: blocks at or over `heavy_at` and the rest
    are two queues, each kept in its own walk order, and the next block comes from the heavy queue while the
    class runs behind target. When a queue runs dry the other one finishes the walk."""
    heavy = [i for i in range(len(remaining)) if frac[i] >= heavy_at]
    light = [i for i in range(len(remaining)) if frac[i] < heavy_at]
    out, got, h, l = [], 0.0, 0, 0
    for n in range(len(remaining)):
        take_heavy = h < len(heavy) and (got < target * (n + 1) or l >= len(light))
        i = heavy[h] if take_heavy else light[l]
        h, l = (h + 1, l) if take_heavy else (h, l + 1)
        out.append(int(remaining[i]))
        got += float(frac[i])
    return np.asarray(out, dtype=np.int64)


def load_pool_order(run_dir: str, n_pool: int) -> Optional[tuple[int, np.ndarray]]:
    """(from_cursor, order) when the run dir carries an override, else None. An override built for another
    pool is refused, never silently skipped."""
    meta_path = os.path.join(run_dir, POOL_ORDER_META)
    if not os.path.exists(meta_path):
        return None
    meta = json.load(open(meta_path))
    order = np.load(os.path.join(run_dir, POOL_ORDER_FILE))
    start = int(meta["from_cursor"])
    if int(meta["n_pool"]) != int(n_pool) or len(order) != int(n_pool) - start:
        raise SystemExit(f"{meta_path}: built for a pool of {meta['n_pool']} from cursor {start} "
                         f"({len(order)} blocks), this pool has {n_pool}")  # fmt: skip
    return start, order



class MixedDataset:
    """Domain blocks (each once per domain epoch, a fresh permutation per epoch) with replay blocks from a
    separate pool interleaved at the scheduled share. Read in ORDER (a sequential sampler): the position IS
    the training order. torch-free so the mapping can be tested without it; __getitem__ returns whatever the
    wrapped datasets return."""

    def __init__(self, domain, pool, *, accum: int, epochs: float, seed: int, schedule: ReplaySchedule,positions: int,
                 pool_order: Optional[tuple[int, np.ndarray]] = None):  # fmt: skip
        self.domain, self.pool = domain, pool
        self.pool_order = pool_order  # (from_cursor, order): the walk from that replay cursor on
        self.accum, self.epochs, self.seed = int(accum), float(epochs), int(seed)
        self.schedule = schedule
        self.n_dom = len(domain)
        self.n_pool = len(pool) if pool is not None else 0
        self.positions = int(positions)
        self._perm: dict[int, np.ndarray] = {}
        self._pool_perm: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return self.positions

    def _domain_perm(self, epoch: int) -> np.ndarray:
        if epoch not in self._perm:
            self._perm = {
                epoch: np.random.RandomState(self.seed + epoch).permutation(self.n_dom)
            }
        return self._perm[epoch]

    def source_of(self, p: int) -> tuple[str, int]:
        """('replay' | 'domain', block index in its dataset) for position p."""
        self.schedule.refresh()
        is_replay, c = locate(p, self.schedule, self.accum)
        if self.n_pool and (is_replay or c >= self.domain_total()):
            if self._pool_perm is None:
                self._pool_perm = pool_permutation(self.seed, self.n_pool)
            if not is_replay:
                # past the last domain epoch, inside the step that finishes it: general text from the far end
                # of the pool, never a third pass over a domain block
                return "replay", int(
                    self._pool_perm[-1 - (c - self.domain_total()) % self.n_pool]
                )
            if self.pool_order is not None and 0 <= c - self.pool_order[0] < len(
                self.pool_order[1]
            ):
                return "replay", int(self.pool_order[1][c - self.pool_order[0]])
            return "replay", int(self._pool_perm[c % self.n_pool])
        epoch, i = divmod(c, self.n_dom)
        return "domain", int(self._domain_perm(epoch)[i])

    def __getitem__(self, p: int):
        src, i = self.source_of(int(p))
        return (self.pool if src == "replay" else self.domain)[i]

    # accounting for the guard and the stop
    def domain_consumed(self, steps_done: int) -> int:
        return steps_done * self.accum - replay_before_step(
            self.schedule, self.accum, steps_done
        )

    def replay_consumed(self, steps_done: int) -> int:
        return replay_before_step(self.schedule, self.accum, steps_done)

    def domain_total(self) -> int:
        return int(self.n_dom * self.epochs)

    def steps_left(self, steps_done: int) -> int:
        """Steps to finish the domain epochs if the CURRENT share holds."""
        left = max(0, self.domain_total() - self.domain_consumed(steps_done))
        per_step = self.accum - replay_slots(self.accum, self.schedule.current())
        return math.ceil(left / max(1, per_step))

    def steps_to_boundary(self, steps_done: int) -> Optional[int]:
        """Steps to the next domain-epoch boundary if the CURRENT share holds (None past the last one)."""
        if self.boundaries_left(steps_done) == 0:
            return None
        dom = self.domain_consumed(steps_done)
        nxt = (dom // max(1, self.n_dom) + 1) * self.n_dom
        per_step = self.accum - replay_slots(self.accum, self.schedule.current())
        return math.ceil((nxt - dom) / max(1, per_step))

    def boundaries_left(self, steps_done: int) -> int:
        """Domain-epoch boundaries still ahead (the second pass's step lands at each)."""
        done = self.domain_consumed(steps_done) / max(1, self.n_dom)
        return max(0, math.ceil(self.epochs) - 1 - int(done))


# ── the decision (pure) ────────────────────────────────────────────────


@dataclass
class GuardConfig:
    threshold_nats: float = 0.05  # CMR's eps, until the downstream mapping measures one
    epoch_jump_nats: float = 0.015  # the second pass's step: v4 0.0119, v3 0.0168
    window: int = 5  # evals in the slope fit
    # How far ahead the slope is projected (p23, operator 2026-10-18: "tighten the forecast range"). Projected
    # over a long run's whole remainder (~10k steps), the 5-eval slope's noise (SE 3.4e-6/step at p23's eval
    # scatter, sd 0.0011) is +-0.034 nats -- most of the 0.05 threshold. Over 2,000 it is +-0.007, and 2,000
    # is the span over which a stage-1 creep has been seen to stay linear (v3's first epoch, 2.204 at 400 ->
    # 2.234 at 2,000). The unbounded projection is still logged as `end_full`.
    horizon_steps: int = 2000
    dwell: int = 3  # evals between actions, to measure each one
    share_step: float = 0.10
    max_share: float = 0.50
    lr_cut: float = 0.5
    max_lr_cuts: int = 1
    hard_stop: bool = False
    grace_steps: int = 0  # warmup: the LR is still rising, no forecast is meaningful
    mode: str = "act"  # act | observe (decide and log, change nothing)


@dataclass
class GuardState:
    base: Optional[float] = None
    evals: list = field(default_factory=list)  # [[step, loss], ...]
    share: float = 0.0
    lr_cuts: int = 0
    last_action_eval: int = -(10**9)
    actions: list = field(default_factory=list)


def slope_per_step(evals: list, window: int) -> float:
    pts = evals[-window:]
    if len(pts) < 2:
        return 0.0
    xs = np.array([p[0] for p in pts], dtype=float)
    ys = np.array([p[1] for p in pts], dtype=float)
    if np.ptp(xs) == 0:
        return 0.0
    return float(np.polyfit(xs, ys, 1)[0])


def forecast(
    state: GuardState,
    cfg: GuardConfig,
    steps_left: int,
    boundaries_left: int,
    steps_to_boundary: Optional[int] = None,
) -> dict:
    """The replay loss `horizon` steps ahead (at most cfg.horizon_steps, never past the run's end), with the
    epoch-boundary step added only when the next boundary falls inside that horizon. Without
    `steps_to_boundary` every boundary still ahead is counted, as before."""
    level = float(np.mean([e[1] for e in state.evals[-2:]]))
    slope = slope_per_step(state.evals, cfg.window)
    horizon = min(int(steps_left), int(cfg.horizon_steps))
    if steps_to_boundary is None:
        jumps = boundaries_left
    else:
        jumps = 1 if boundaries_left > 0 and steps_to_boundary <= horizon else 0
    end = level + max(0.0, slope) * horizon + jumps * cfg.epoch_jump_nats
    end_full = level + max(0.0, slope) * steps_left + boundaries_left * cfg.epoch_jump_nats
    return {"level": level, "slope": slope, "end": end, "threshold": state.base + cfg.threshold_nats,
            "horizon": horizon, "end_full": end_full, "steps_left": steps_left,
            "boundaries_left": boundaries_left, "steps_to_boundary": steps_to_boundary}  # fmt: skip


def decide(
    state: GuardState,
    cfg: GuardConfig,
    step: int,
    steps_left: int,
    boundaries_left: int,
    steps_to_boundary: Optional[int] = None,
) -> dict:
    """{'action': none|raise_share|cut_lr|stop, 'why', 'forecast', ...}. Pure: every rank reaches the same."""
    if state.base is None or len(state.evals) < 2 or step < cfg.grace_steps:
        return {"action": "none", "why": "warming up"}
    f = forecast(state, cfg, steps_left, boundaries_left, steps_to_boundary)
    over_now = f["level"] > f["threshold"]
    out = {"forecast": f}
    if f["end"] <= f["threshold"] and not over_now:
        return {**out, "action": "none", "why": "forecast within the threshold"}
    if len(state.evals) - 1 - state.last_action_eval < cfg.dwell:
        return {**out, "action": "none", "why": "dwell: measuring the last action"}
    if state.share < cfg.max_share - 1e-9:
        return {**out, "action": "raise_share", "share": round(min(cfg.max_share, state.share + cfg.share_step), 4),
                "why": "forecast over the threshold"}  # fmt: skip
    if state.lr_cuts < cfg.max_lr_cuts:
        return {
            **out,
            "action": "cut_lr",
            "factor": cfg.lr_cut,
            "why": "replay share at its ceiling",
        }
    if over_now and cfg.hard_stop:
        return {
            **out,
            "action": "stop",
            "why": "over the threshold with every lever spent",
        }
    return {
        **out,
        "action": "none",
        "why": "levers spent" + ("; over the threshold" if over_now else ""),
    }


# ── the callbacks (torch / transformers imported lazily) ───────────────


def _callback_base():
    from transformers import TrainerCallback

    return TrainerCallback


def make_guard(out_dir: str, cfg: GuardConfig, mixed: Optional[MixedDataset], *, rank: int = 0,world: int = 1, metric: str = "eval_replay_loss"):  # fmt: skip
    """The tripwire as a TrainerCallback. Without a MixedDataset (an old corpus, replay packed into the
    blocks) the share cannot move and the ladder starts at the LR."""
    Base = _callback_base()
    state_path = os.path.join(out_dir, "replay_guard_state.json")
    log_path = os.path.join(out_dir, CONTROL_LOG)

    class ReplayGuard(Base):
        def __init__(self):
            self.cfg = cfg
            self.state = GuardState(share=mixed.schedule.current() if mixed else 0.0)
            if not mixed:
                self.state.share = (
                    cfg.max_share
                )  # nothing to raise: the ladder starts at the LR
            if os.path.exists(
                state_path
            ):  # a resumed run keeps its history and its spent levers
                try:
                    self.state = GuardState(**json.load(open(state_path)))
                except (OSError, ValueError, TypeError):
                    pass

        def _write(self, row: dict) -> None:
            if rank != 0:
                return
            with open(log_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            tmp = state_path + ".tmp"
            json.dump(asdict(self.state), open(tmp, "w"))
            os.replace(tmp, state_path)

        def on_evaluate(
            self,
            args,
            state,
            control,
            metrics=None,
            optimizer=None,
            lr_scheduler=None,
            **kw,
        ):
            loss = (metrics or {}).get(metric)
            if loss is None:
                return
            step = int(state.global_step)
            if self.state.base is None:
                self.state.base = float(
                    loss
                )  # eval_on_start: the step-0 value is the base
            self.state.evals.append([step, float(loss)])
            steps_left = (
                mixed.steps_left(step) if mixed else max(0, int(state.max_steps) - step)
            )
            bounds = mixed.boundaries_left(step) if mixed else 0
            to_bound = mixed.steps_to_boundary(step) if mixed else None
            d = decide(self.state, self.cfg, step, steps_left, bounds, to_bound)
            row = {"step": step, "epoch": state.epoch, "loss": float(loss), "share": self.state.share,
                   "lr_cuts": self.state.lr_cuts, **d, "mode": self.cfg.mode}  # fmt: skip
            act = d["action"] if self.cfg.mode == "act" else "none"
            if act != "none":
                self.state.last_action_eval = len(self.state.evals) - 1
                self.state.actions.append(
                    {"step": step, **{k: v for k, v in d.items() if k != "forecast"}}
                )
            if act == "raise_share" and mixed is not None:
                self.state.share = d["share"]
                mixed.schedule.set_from(step + LAG, d["share"])
                if rank == 0:
                    mixed.schedule.save()
            elif act == "cut_lr" and optimizer is not None:
                self.state.lr_cuts += 1
                for g in optimizer.param_groups:
                    g["lr"] *= d["factor"]
                    if "initial_lr" in g:
                        g["initial_lr"] *= d["factor"]
                if lr_scheduler is not None and hasattr(lr_scheduler, "base_lrs"):
                    lr_scheduler.base_lrs = [
                        b * d["factor"] for b in lr_scheduler.base_lrs
                    ]
            elif act == "stop":
                control.should_training_stop = True
            self._write(row)
            if world > 1:
                import torch

                torch.distributed.barrier()  # every rank past rank 0's schedule write before step+LAG
            if act != "none" and rank == 0:
                print(f"[REPLAY GUARD] step {step}: {act} -- {d['why']} (forecast end "
                      f"{d['forecast']['end']:.4f} vs {d['forecast']['threshold']:.4f})", flush=True)  # fmt: skip

    return ReplayGuard()


def make_domain_stop(mixed: MixedDataset):
    """Stop when the domain epochs are done: the step ceiling covers the highest share the guard may set."""
    Base = _callback_base()

    class DomainEpochStop(Base):
        def on_step_end(self, args, state, control, **kw):
            if mixed.domain_consumed(int(state.global_step)) >= mixed.domain_total():
                control.should_training_stop = True
                control.should_evaluate = True
                control.should_save = True

    return DomainEpochStop()


def step_ceiling(n_dom: int, epochs: float, accum: int, max_share: float) -> int:
    """Steps to finish the domain epochs at the highest share the guard may set (the run stops earlier)."""
    per_step = accum - replay_slots(accum, max_share)
    return math.ceil(n_dom * epochs / max(1, per_step))
