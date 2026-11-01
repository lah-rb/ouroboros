#!/usr/bin/env python3
"""Full-parameter two-stage training of OLMo 2 1B on corpus v4 (rock venv).

WHAT CHANGED FROM train_lora.py, and why (PROCEDURE.md §19):
  * FULL weights in fp32 with bf16 autocast. LoRA r32 (1.6 % of parameters)
    was measured a null for representation, and bf16 master weights round
    away updates at lr 4e-5.
  * BOTH GPUs. Two ways, chosen by how the script is launched:
      - torchrun --nproc_per_node 2 (the default since the 2x 3090 + NVLink
        rebuild, 2026-09-28): ZeRO-3 via FSDP (FULL_SHARD; FSDP1, see
        FSDP_VERSION for why not FSDP2), one shard per decoder layer. Each card takes its own blocks, and parameters, gradients and
        AdamW moments are sharded across the pair. Probe: 23.1 M tok/h against
        15.0 M for the layer split on the same cards (fsdp_probe.py).
      - plain python: the explicit layer device map (device_map.py), pooled
        memory with the cards running in turn. Kept for --eval-only and
        single-process use. Trainer runs its model-parallel path
        (hf_device_map spans two devices -> _n_gpu = 1).
        CUDA_VISIBLE_DEVICES is pinned to "0,1" before torch loads; unset,
        Trainer would DataParallel a single-device model.
    THE PRECISION REGIME IS THE SAME IN BOTH: fp32 parameters, gradients,
    reductions and AdamW, with only the forward/backward math in bf16
    autocast. Under FSDP, Trainer's bf16 flag would make accelerate reduce
    gradients in bf16, so it stays off there and compute_loss autocasts
    instead.
  * --accum is the GLOBAL number of blocks per optimizer step in both modes
    (ZeRO-3 runs accum / world per rank), so the batch, the step count and the
    LR schedule are identical whichever way the run is launched.
  * PACKED 4,096-token blocks from package.py (no truncation, no padding
    waste); labels come from the block's mask, so stage 2 trains on
    completions only.
  * WARMUP-STABLE-DECAY across stages: stage 1 constant after warmup (so a
    further epoch is a plain resume), stage 2 linear to zero — the shape of
    OLMo 2's own midtraining anneal.
  * Weight decay exempts embeddings (28 % of parameters), OLMo practice.
  * Per-source validation losses (papers, reference, replay, shapes): the
    replay loss is the forgetting instrument.
  * THE REPLAY GUARD (--replay-guard act, replay_control.py, 2026-10-12): a
    tripwire on the FORECAST end-of-run replay loss, answered by raising the
    replay share live (a corpus packed with --replay-pool: replay interleaved
    between domain blocks from its own pool, every domain block still once per
    epoch), then by an LR cut. The run stops when the domain epochs are done.
  * No load_best_model_at_end: the stage endpoint is the artefact, saved in
    bf16 beside the resumable fp32 checkpoints.

  PYTHONUNBUFFERED=1 ./.venv/bin/torchrun --nproc_per_node 2 train_full.py --stage 1 \\
        --corpus ~/corpora/rock-olmo-training/v4/stage1 --init ~/models/OLMo-2-0425-1B \\
        --out ~/models/olmo2-1b-spectra-full/stage1 --epochs 2          # ZeRO-3
  ./.venv/bin/python train_full.py --stage 1 ...                        # layer split
  ./.venv/bin/python train_full.py --stage 2 --corpus .../v4/stage2 --init .../stage1/final --out .../stage2 --epochs 2
  ./.venv/bin/python train_full.py --eval-only --corpus .../v4/stage1 --init <model dir> --out /tmp/x
  ./.venv/bin/python train_full.py --smoke ...
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from device_map import BIG, assert_two_gpus, build_device_map  # noqa: E402
from packed_dataset import PackedDataset, collate, manifest  # noqa: E402
import replay_control as RC  # noqa: E402

# Layer-split path only. 4 was measured for the 3090 + 3060 (2026-09-07); on 2x 3090
# the split point does not change speed (the cards run in turn: 14.93 / 14.95 / 14.97
# M tok/h at 4 / 6 / 8), and 8 balances memory (16.6 / 13.9 GB). Probe 2026-09-28.
DEFAULT_SMALL_LAYERS = 8
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
RANK = int(os.environ.get("RANK", "0"))
DISTRIBUTED = WORLD > 1
MEMDEBUG = os.environ.get("TRAIN_FULL_MEMDEBUG") == "1"
# FSDP1, not FSDP2. Under Trainer / accelerate, FSDP2 REPORTED AND CLIPPED A WRONG
# GRADIENT NORM: 0.73 / 0.56 / 0.77 / 0.68 on smoke steps 1-4, where the single-process
# layer path and FSDP1 both give 1.00 / 0.72 / 1.03 / 0.87 (2026-09-28). That is about
# 1/sqrt(2), the norm of one rank's shard, so max_grad_norm=1.0 would have clipped less
# than the recipe says. FSDP1 also peaks lower (20.95 vs 22.22 GiB). It is deprecated from
# transformers 5.20; this venv pins 5.15. Re-check the FSDP2 norm before moving.
FSDP_VERSION = int(os.environ.get("TRAIN_FULL_FSDP_VERSION", "1"))


def log(msg: str) -> None:
    if RANK == 0:
        print(msg, flush=True)


def _git() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def _sha(path: str) -> str:
    import hashlib

    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    except OSError:
        return ""


def grad_accum_steps(accum: int, world: int, micro_batch: int = 1) -> int:
    """Micro-steps per optimizer step on each rank: --accum is the GLOBAL blocks per step, spread over the ranks,
    each forward taking --micro-batch blocks. 8 blocks over 2 ranks at micro-batch 1 = 4; at micro-batch 2 = 2."""
    per_rank = accum // world
    if accum % world or per_rank % micro_batch:
        raise SystemExit(f"--accum {accum} must split over {world} rank(s) x --micro-batch {micro_batch}")
    return per_rank // micro_batch


def liger_patch() -> str:
    """Swap OLMo 2's modules for Liger's Triton kernels BEFORE the model is built (the patch is on the module's
    classes): rotary, RMSNorm, SwiGLU, and the fused linear cross-entropy, which computes the loss from the last
    hidden state and lm_head without materialising the logits (in training only: Liger's forward keeps logits
    when the model is in eval mode, so every eval here is computed as before)."""
    try:
        from liger_kernel.transformers import apply_liger_kernel_to_olmo2
    except ImportError as e:  # pragma: no cover - the rock venv carries liger-kernel since 2026-10-31
        raise SystemExit(f"--liger needs liger-kernel in this venv: {e}")
    apply_liger_kernel_to_olmo2(rope=True, rms_norm=True, swiglu=True, cross_entropy=False, fused_linear_cross_entropy=True)
    return "Liger kernels ON: RoPE, RMSNorm, SwiGLU, fused linear cross-entropy (no logits in training)"


class ParamGroupTrainer(Trainer):
    """AdamW with weight decay on matrices only — embeddings, norms and
    biases exempt (OLMo 2 practice; the embedding table is 28 % of params).

    Under FSDP it also owns the bf16 autocast (see the module docstring): the
    forward runs in bf16 while every parameter, gradient and reduction stays
    fp32."""

    fsdp_autocast = False
    #: §24c: a safetensors of `<name>::exp_avg` / `<name>::exp_avg_sq` (olmo_optim_convert.py) loaded into the
    #: fresh AdamW, so a run continues another trainer's optimization with no cold start; and OLMo 2 stage 2's
    #: decay grouping (norms decayed, embeddings not) instead of ours (embeddings, norms and biases exempt)
    init_optimizer_path: str | None = None
    decay_norms = False

    def _get_train_sampler(self, train_dataset=None):
        """A MixedDataset's position IS the training order (its domain epochs are
        permuted inside it, and the replay schedule is keyed by step): read it in
        order. Anything else keeps Trainer's sampler."""
        ds = train_dataset if train_dataset is not None else self.train_dataset
        if isinstance(ds, RC.MixedDataset):
            return torch.utils.data.SequentialSampler(ds)
        return super()._get_train_sampler(train_dataset)

    def compute_loss(self, model, inputs, *args, **kwargs):
        if self.fsdp_autocast:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return super().compute_loss(model, inputs, *args, **kwargs)
        return super().compute_loss(model, inputs, *args, **kwargs)

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        """Under FSDP: the SAME per-source losses the layer-split path logs.

        Trainer's distributed eval weights blocks by their loss-token counts
        across ranks, so masked sets (fim, replay, xml_*) come out different
        from the single-process series every earlier stage was measured on
        (2026-09-28 smoke: xml_plain 0.552 against 0.617). Here every rank runs
        every block, which a sharded forward needs anyway, and the loss is the
        mean of per-block losses, exactly as before. The blocks are split
        across the ranks: each rank runs every world-th block, padding with
        block 0 so all ranks take the same number of sharded forwards, and the
        real blocks' losses are gathered and averaged. That is the same mean at
        half the time. Log keys are unchanged (eval_<set>_loss), so
        run_status.py and the queue scripts still read them."""
        if not self.fsdp_autocast:
            return super().evaluate(
                eval_dataset=eval_dataset,
                ignore_keys=ignore_keys,
                metric_key_prefix=metric_key_prefix,
            )
        from transformers.trainer_utils import speed_metrics

        ds = eval_dataset if eval_dataset is not None else self.eval_dataset
        if isinstance(ds, dict):
            metrics = {}
            for name, d in ds.items():
                metrics.update(
                    self.evaluate(
                        eval_dataset=d, metric_key_prefix=f"{metric_key_prefix}_{name}"
                    )
                )
            return metrics
        if isinstance(ds, str):
            ds = self.eval_dataset[ds]
        start = time.time()
        dev = torch.device("cuda", torch.cuda.current_device())
        was_training = self.model.training
        self.model.eval()
        n = len(ds)
        local = []
        B = max(1, int(self.args.per_device_eval_batch_size))  # --eval-batch: blocks a forward on each rank
        with torch.no_grad():
            for s in range(math.ceil(n / (WORLD * B))):
                idx = [(s * WORLD + RANK) * B + j for j in range(B)]
                b = collate([ds[i if i < n else 0] for i in idx])
                # the padding forwards keep the ranks in step; their losses are dropped
                local += [x for i, x in zip(idx, block_losses(self.model, b, dev)) if i < n]
        gathered = [None] * WORLD
        torch.distributed.all_gather_object(gathered, local)
        losses = [x for part in gathered for x in part]
        if was_training:
            self.model.train()
        torch.cuda.empty_cache()  # hand the eval's logits buffers back before training resumes
        metrics = {f"{metric_key_prefix}_loss": sum(losses) / max(1, len(losses))}
        metrics.update(
            speed_metrics(
                metric_key_prefix, start, num_samples=len(losses), num_steps=len(losses)
            )
        )
        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(
            self.args, self.state, self.control, metrics
        )
        return metrics

    def create_optimizer(self, model=None):
        if self.optimizer is None:
            decay, no_decay = [], []
            # BY NAME, not p.ndim: under FSDP1 a sharded parameter is a flattened
            # view, so a matrix would read as 1-D. For OLMo 2 the two tests pick
            # the same set: every 1-D parameter is a norm weight (checked 2026-09-28).
            for n, p in (model if model is not None else self.model).named_parameters():
                if not p.requires_grad:
                    continue
                exempt = ("embed_tokens" in n) if self.decay_norms else ("embed_tokens" in n or "norm" in n or n.endswith(".bias"))
                (no_decay if exempt else decay).append(p)
            groups = [
                {"params": decay, "weight_decay": self.args.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ]
            self.optimizer = torch.optim.AdamW(
                groups,
                lr=self.args.learning_rate,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
                eps=self.args.adam_epsilon,
                fused=True,
            )
            if self.init_optimizer_path:
                load_moments(model if model is not None else self.model, self.optimizer, self.init_optimizer_path)
        return self.optimizer


def load_moments(model, optimizer, path: str) -> None:
    """Put another trainer's AdamW moments (olmo_optim_convert.py) into a freshly built AdamW: a FULL
    optimizer state dict keyed by clean parameter names, sharded for this rank by FSDP's own
    optim_state_dict_to_load when the model is FSDP-wrapped, loaded directly otherwise. Every trainable
    parameter must have moments: a gap is an error, never a silent cold start."""
    from safetensors.torch import load_file

    meta = json.load(open(path + ".json"))
    mom = load_file(path)
    clean = lambda n: n.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")  # noqa: E731
    name_of = {id(p): clean(n) for n, p in model.named_parameters()}
    state, groups = {}, []
    for g in optimizer.param_groups:
        names = [name_of[id(p)] for p in g["params"]]
        groups.append({**{k: v for k, v in g.items() if k != "params"}, "params": names})
        for n in names:
            if f"{n}::exp_avg" not in mom:
                raise SystemExit(f"--init-optimizer {path}: no moments for {n}")
            state[n] = {"step": torch.tensor(float(meta["step"])), "exp_avg": mom[f"{n}::exp_avg"],
                        "exp_avg_sq": mom[f"{n}::exp_avg_sq"]}  # fmt: skip
    full = {"state": state, "param_groups": groups}
    try:
        from torch.distributed.fsdp import FullOptimStateDictConfig, FullStateDictConfig, StateDictType
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        fsdp = isinstance(model, FSDP)
    except ImportError:
        fsdp = False
    if fsdp:
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True, rank0_only=False),
                                  FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=False)):  # fmt: skip
            sd = FSDP.optim_state_dict_to_load(model, optimizer, full)
    else:
        order = [n for g in groups for n in g["params"]]
        sd = {"state": {i: state[n] for i, n in enumerate(order)},
              "param_groups": [{**g, "params": list(range(sum(len(x["params"]) for x in groups[:j]),
                                                          sum(len(x["params"]) for x in groups[: j + 1])))}
                               for j, g in enumerate(groups)]}  # fmt: skip
    optimizer.load_state_dict(sd)
    log(f"  optimizer moments loaded from {path} (Adam step {meta['step']:g}, {len(state)} tensors)")


class OverrideLR(TrainerCallback):
    """Apply a NEW learning rate to a RESUMED run.

    `--lr` alone does not survive a resume: Trainer builds the optimizer and
    scheduler, then `_load_optimizer_and_scheduler` overwrites both from the
    checkpoint (trainer.py:1668), restoring the old rate -- and
    `on_train_begin` fires BEFORE that load (:1524), so the obvious hook is
    too early. The first hook after the load is `on_step_begin`, so this
    patches once, there: the param groups AND `base_lrs`, because a LambdaLR
    recomputes `lr = base_lr * lambda(step)` every step and would undo a
    param-group-only change immediately.

    Used when the pre-registered forgetting bound fires (PROCEDURE.md 19).
    """

    def __init__(self, lr: float):
        self.lr = lr
        self.done = False

    def on_step_begin(
        self, args, state, control, optimizer=None, lr_scheduler=None, **kw
    ):
        if self.done or optimizer is None:
            return
        self.done = True
        for g in optimizer.param_groups:
            g["lr"] = self.lr
            g["initial_lr"] = self.lr
        if lr_scheduler is not None and hasattr(lr_scheduler, "base_lrs"):
            lr_scheduler.base_lrs = [self.lr] * len(lr_scheduler.base_lrs)
        print(
            f"[LR OVERRIDE] resumed at step {state.global_step}; base_lrs -> {self.lr}",
            flush=True,
        )


class OverrideBeta2(TrainerCallback):
    """§25a: a NEW AdamW beta2 on a RESUMED run. torch's Optimizer.load_state_dict keeps the SAVED param groups
    (everything but the params), so a resumed run silently returns to the checkpoint's betas -- the same trap as
    the rate (OverrideLR). Patched once, at the first step after the load. Only beta2 changes: the second moment
    keeps its accumulated value and from here averages over ~1 / (1 - beta2) steps. The Adam step count carried
    from OLMo's moments (17,000+) keeps the bias correction at 1 for any beta2 up to 0.9999."""

    def __init__(self, beta2: float):
        if not 0.0 < beta2 < 1.0:
            raise ValueError(f"beta2 {beta2}: must lie in (0, 1)")
        self.beta2 = float(beta2)
        self.done = False

    def on_step_begin(self, args, state, control, optimizer=None, **kw):
        if self.done or optimizer is None:
            return
        self.done = True
        old = sorted({tuple(float(b) for b in g["betas"]) for g in optimizer.param_groups})
        for g in optimizer.param_groups:
            g["betas"] = (g["betas"][0], self.beta2)
        print(f"[BETA2 OVERRIDE] resumed at step {state.global_step}: betas {old} -> beta2 {self.beta2}", flush=True)


ANNEAL_SHAPES = ("linear", "1-sqrt")


def anneal_factor(o: float, n: int, shape: str = "linear") -> float:
    """The rate multiplier o steps into an n-step anneal to 0. linear reads (n - o) / n; 1-sqrt reads 1 - sqrt(o / n),
    which drops fast and then spends most of the window near zero (mean 1/3 of the base rate against linear's 1/2;
    §25a, after the WSD cooldown papers)."""
    x = min(max(o / n, 0.0), 1.0)
    if shape == "linear":
        return 1.0 - x
    if shape == "1-sqrt":
        return 1.0 - math.sqrt(x)
    raise ValueError(f"anneal shape {shape!r}: one of {ANNEAL_SHAPES}")


class DecayTail(TrainerCallback):
    """§24c: a RESUMED constant-rate run ends in a decay to 0 over its next N steps (linear, or §25a's 1-sqrt), keeping
    the resumed optimizer state and data position (the decay sibling of a hot checkpoint). Patched at the first
    step after the checkpoint load, as OverrideLR is, because the scheduler is restored from the checkpoint."""

    def __init__(self, n: int, shape: str = "linear"):
        anneal_factor(0, 1, shape)  # an unknown shape fails at construction, not mid-run
        self.n = int(n)
        self.shape = shape
        self.done = False

    def on_step_begin(self, args, state, control, lr_scheduler=None, **kw):
        if self.done or lr_scheduler is None:
            return
        self.done = True
        start, n, shape = state.global_step, self.n, self.shape
        lr_scheduler.lr_lambdas = [lambda s, start=start, n=n, shape=shape: anneal_factor(s - start, n, shape)] * len(lr_scheduler.lr_lambdas)
        print(f"[DECAY TAIL] from step {start}: {shape} to 0 over {n} steps (stop at {start + n})", flush=True)


def lr_schedule(stage: int, hold_rate: bool, warmup_frac: float, nominal_total: int, init_optimizer: bool) -> tuple[bool, int]:
    """(constant schedule?, warmup steps). Stages 0 / 1 are constant after a 5 % warmup; stage 2 decays
    linearly after 20 warmup steps, or with --hold-rate (§23g arm B) holds its rate after the same 20.
    Moments loaded with --warmup-frac 0 need no warmup at all (§24c)."""
    constant = stage in (0, 1) or hold_rate
    warm = max(5, int(nominal_total * warmup_frac)) if stage in (0, 1) else 20
    if init_optimizer and warmup_frac == 0:
        warm = 0
    return constant, warm


class ShapedDecay(TrainerCallback):
    """§23g arm B's anneal phase: a FRESH stage-2 run that decays to 0 in `shape` (anneal_factor) over its
    steps after `warm` warmup steps, in place of the Trainer's linear decay. Patched at the first step."""

    def __init__(self, warm: int, total: int, shape: str):
        anneal_factor(0, 1, shape)
        if total <= warm:
            raise ValueError(f"a {total}-step run cannot decay after {warm} warmup steps")
        self.warm, self.total, self.shape = int(warm), int(total), shape
        self.done = False

    def factor(self, s: int) -> float:
        return s / self.warm if s < self.warm else anneal_factor(s - self.warm, self.total - self.warm, self.shape)

    def on_step_begin(self, args, state, control, lr_scheduler=None, **kw):
        if self.done or lr_scheduler is None:
            return
        self.done = True
        lr_scheduler.lr_lambdas = [self.factor] * len(lr_scheduler.lr_lambdas)
        print(f"[SHAPED DECAY] {self.shape} to 0 over steps {self.warm}..{self.total} (warmup {self.warm})", flush=True)


class SaveAtEnd(TrainerCallback):
    """Save a full checkpoint (weights, optimizer, scheduler) at the run's last step, so the next phase can
    carry its optimizer (trainer_optim_convert.py; §23g arm B). The Trainer otherwise saves only every
    save_steps, and `final` holds weights only."""

    def on_step_end(self, args, state, control, **kw):
        if state.max_steps and state.global_step >= state.max_steps:
            control.should_save = True
        return control


class StepsFromArgs(TrainerCallback):
    """A RESUMED run's save / eval / logging intervals are its own arguments. Transformers restores them from the
    checkpoint's trainer_state.json instead ("save_steps: 100000 (from args) != 500 (from trainer_state.json)" is only
    a warning): §24k resumed p24c-1500 with --save-steps 100000 and still saved every 500, so save-total-limit 1
    rotated its anneal checkpoints away (2026-10-23). on_train_begin runs after the state is loaded."""

    def on_train_begin(self, args, state, control, **kw):
        for k in ("save_steps", "eval_steps", "logging_steps"):
            v = getattr(args, k, None)
            if v is not None and getattr(state, k, v) != v:
                print(f"[STEPS FROM ARGS] {k}: {getattr(state, k)} (checkpoint) -> {v} (this run's arguments)", flush=True)
                setattr(state, k, v)


def parse_lr_cycles(spec: str) -> list[tuple[str, int]]:
    """'D0;W,H,D;W,H,D' -> [("anneal", D0), ("warm", W), ("hold", H), ("anneal", D), ...]: a lone number is an
    anneal to 0, a triple is one heat / quench cycle (warm-up back to the base rate, hold, anneal to 0)."""
    segs: list[tuple[str, int]] = []
    for part in spec.split(";"):
        nums = [int(x) for x in part.split(",")]
        if len(nums) == 1:
            segs.append(("anneal", nums[0]))
        elif len(nums) == 3:
            segs += [("warm", nums[0]), ("hold", nums[1]), ("anneal", nums[2])]
        else:
            raise ValueError(f"lr cycles {spec!r}: each part is D or W,H,D")
    if not segs or any(n < 1 for k, n in segs if k != "hold") or any(n < 0 for _, n in segs):
        raise ValueError(f"lr cycles {spec!r}: warm-ups and anneals need at least one step")
    return segs


def lr_cycle_factor(segs: list[tuple[str, int]], start: int, s: int, shape: str = "linear") -> float:
    """The base-rate multiplier at optimizer step s of a run resumed at `start` (DecayTail's convention: an anneal
    from its first step a reads anneal_factor(s - a, n), so 1 at a and 0 at a + n; a warm-up reads (s - a) / n)."""
    o = s - start
    for kind, n in segs:
        if o < n:
            return 1.0 if kind == "hold" else (o / n if kind == "warm" else anneal_factor(o, n, shape))
        o -= n
    return 0.0


def lr_cycle_marks(segs: list[tuple[str, int]], start: int) -> tuple[list[int], list[int]]:
    """(anneal ends, hold ends) as absolute steps: the quenched and the heated states."""
    ends, holds, at = [], [], start
    for kind, n in segs:
        at += n
        (ends if kind == "anneal" else holds if kind == "hold" else []).append(at)
    return ends, holds


class LrCycles(TrainerCallback):
    """§24k (operator, 2026-10-23: "refine grain size by multiple heat / quench cycles"): a RESUMED constant-rate run
    follows parse_lr_cycles' segments from the resumed step, keeping the optimizer state and the data position. Every
    anneal's end is evaluated and saved (the quenched checkpoints), every hold's end evaluated (the heated state).
    Patched at the first step after the checkpoint load, as DecayTail is."""

    def __init__(self, spec: str, shape: str = "linear"):
        anneal_factor(0, 1, shape)
        self.segs = parse_lr_cycles(spec)
        self.shape = shape
        self.total = sum(n for _, n in self.segs)
        self.ends: set[int] = set()
        self.holds: set[int] = set()
        self.done = False

    def on_step_begin(self, args, state, control, lr_scheduler=None, **kw):
        if self.done or lr_scheduler is None:
            return
        self.done = True
        start, segs, shape = state.global_step, self.segs, self.shape
        lr_scheduler.lr_lambdas = [lambda s, start=start, segs=segs, shape=shape: lr_cycle_factor(segs, start, s, shape)] * len(lr_scheduler.lr_lambdas)
        ends, holds = lr_cycle_marks(segs, start)
        self.ends, self.holds = set(ends), set(holds)
        print(f"[LR CYCLES] from step {start}: {segs} ({shape} anneals); anneal ends {ends}, hold ends {holds} (stop at {start + self.total})", flush=True)

    def on_step_end(self, args, state, control, **kw):
        if state.global_step in self.ends:
            control.should_save = True
            control.should_evaluate = True
        elif state.global_step in self.holds:
            control.should_evaluate = True
        return control


class StopAtStep(TrainerCallback):
    """End training after optimizer step N, with that step's eval and checkpoint (the Trainer runs its
    save / evaluate for the step before it acts on should_training_stop)."""

    def __init__(self, step: int):
        self.step = int(step)

    def on_step_end(self, args, state, control, **kw):
        if state.global_step >= self.step:
            control.should_save = True
            control.should_evaluate = True
            control.should_training_stop = True
        return control


class Telemetry(TrainerCallback):
    def __init__(self):
        self.t0 = time.monotonic()
        self.history: list[dict] = []
        self.peak: dict[str, float] = {}

    def on_log(self, args, state, control, logs=None, **kw):
        row = {
            "step": state.global_step,
            "epoch": round(state.epoch or 0, 4),
            "elapsed_s": round(time.monotonic() - self.t0),
            "tokens_seen": getattr(state, "num_input_tokens_seen", 0),
        }
        row.update(
            {k: v for k, v in (logs or {}).items() if isinstance(v, (int, float))}
        )
        self.history.append(row)
        # Under torchrun each rank reads ONLY its own card: touching the other one
        # opens a CUDA context there (~0.3 GB) inside a sharded run's thin margin.
        devs = (
            [torch.cuda.current_device()]
            if DISTRIBUTED
            else range(torch.cuda.device_count())
        )
        for d in devs:
            self.peak[f"cuda:{d}"] = max(
                self.peak.get(f"cuda:{d}", 0),
                round(torch.cuda.max_memory_allocated(d) / 2**30, 2),
            )
        if MEMDEBUG:
            d = torch.cuda.current_device()
            print(
                f"[mem rank{RANK}] step {state.global_step}: now {torch.cuda.memory_allocated(d) / 2**30:.2f} GiB, "
                f"peak since last log {torch.cuda.max_memory_allocated(d) / 2**30:.2f} GiB, "
                f"reserved {torch.cuda.memory_reserved(d) / 2**30:.2f} GiB",
                flush=True,
            )
            torch.cuda.reset_peak_memory_stats(d)


def load_model(init: str, small_layers: int):
    """(model, device map). Under torchrun the model loads whole on the CPU in
    fp32 and Trainer / accelerate shards it (FSDP2); otherwise the explicit
    layer map places it across both cards."""
    if DISTRIBUTED:
        model = AutoModelForCausalLM.from_pretrained(
            init, dtype=torch.float32, attn_implementation="sdpa"
        )
        model.config.use_cache = False
        return model, {
            "fsdp": f"FSDP{FSDP_VERSION} full_shard over {WORLD} ranks, one shard per Olmo2DecoderLayer"
        }
    dm = build_device_map(small_layers)
    model = AutoModelForCausalLM.from_pretrained(
        init, dtype=torch.float32, device_map=dm, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    return model, dm


def val_sets(corpus: str, seq: int) -> dict:
    import glob

    out = {}
    for p in sorted(glob.glob(os.path.join(corpus, "val-*.bin"))):
        if p.endswith(".mask.bin"):
            continue
        name = os.path.basename(p)[len("val-") : -len(".bin")].rsplit("-", 1)[0]
        out.setdefault(name, PackedDataset(corpus, prefix=f"val-{name}", seq=seq))
    return out


def block_losses(model, b: dict, dev) -> list[float]:
    """Each block's own loss from one forward over a batch of blocks: the token mean of the shifted cross-entropy over
    the block's loss tokens, in fp32, exactly what the model's forward with labels returns for that block alone (so an
    eval at --eval-batch N is the same mean of per-block losses as at 1). The logits come out of one forward (Liger
    keeps them in eval mode); the fp32 upcast is taken one block at a time, 1.6 GB a block at the 100k vocabulary."""
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        logits = model(input_ids=b["input_ids"].to(dev), attention_mask=b["attention_mask"].to(dev)).logits
    labels = b["labels"].to(dev)
    out = []
    for i in range(logits.size(0)):
        out.append(float(torch.nn.functional.cross_entropy(logits[i, :-1].float(), labels[i, 1:], ignore_index=-100)))
    del logits
    return out


def evaluate_only(model, evals: dict, batch: int = 1) -> dict:
    from torch.utils.data import DataLoader

    model.eval()
    out = {}
    with torch.no_grad():
        for name, ds in evals.items():
            tot, n = 0.0, 0
            for b in DataLoader(ds, batch_size=batch, collate_fn=collate):
                labels = b["labels"].to(BIG)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(
                        input_ids=b["input_ids"].to(
                            next(model.model.embed_tokens.parameters()).device
                        ),
                        attention_mask=b["attention_mask"].to(
                            next(model.model.embed_tokens.parameters()).device
                        ),
                    ).logits
                shift_logits = logits[:, :-1, :].float()
                shift_labels = labels[:, 1:].to(
                    shift_logits.device
                )  # lm_head may sit on either card
                loss = torch.nn.functional.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                k = int((shift_labels != -100).sum())
                tot += float(loss)
                n += k
            out[name] = {
                "loss": round(tot / max(1, n), 4),
                "ppl": round(math.exp(min(20, tot / max(1, n))), 2),
                "tokens": n,
            }
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        type=int,
        choices=(0, 1, 2),
        default=1,
        help="0 = FIM primer (stage-1 schedule, recorded as 0), 1 = constant "
        "after warmup, 2 = linear to zero",
    )
    ap.add_argument(
        "--corpus",
        required=True,
        help="packed stage dir (train-*.bin, val-*.bin, manifest.json)",
    )
    ap.add_argument(
        "--init",
        required=True,
        help="model dir to start from (base, or the stage-1 endpoint)",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--liger", action="store_true",
                    help="Liger's Triton kernels for OLMo 2 (RoPE, RMSNorm, SwiGLU, fused linear cross-entropy: no logits "
                         "materialised in training). The same math in fused kernels; smoked 2026-10-31 (PROCEDURE §28)")  # fmt: skip
    ap.add_argument("--no-grad-checkpoint", action="store_true",
                    help="train without activation checkpointing (needs the memory the fused loss frees)")  # fmt: skip
    ap.add_argument("--micro-batch", type=int, default=1,
                    help="blocks per forward on each rank; --accum stays the GLOBAL blocks per optimizer step")  # fmt: skip
    ap.add_argument("--eval-batch", type=int, default=2,
                    help="blocks per eval forward on each rank (the val sets are 4,096-token blocks, so no padding; the "
                         "eval materialises the logits over the 100k vocabulary, which bounds it). The headroom smoke "
                         "(PROCEDURE §28b, 2026-11-01) measured it: 2 is the chain standard since 2026-11-01 (the "
                         "operator's ruling: the eval round -9 %, no memory, the trajectory at the run-to-run floor)")  # fmt: skip
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--small-layers", type=int, default=DEFAULT_SMALL_LAYERS)
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--save-total-limit", type=int, default=2)
    ap.add_argument("--resume", default=None)
    ap.add_argument(
        "--override-lr",
        action="store_true",
        help="force --lr onto a RESUMED run (the checkpoint's optimizer and "
        "scheduler would otherwise restore the old rate)",
    )
    ap.add_argument(
        "--smoke", action="store_true", help="20 steps on the first 200 blocks"
    )
    ap.add_argument(
        "--eval-only",
        action="store_true",
        help="per-source val loss of --init on --corpus, then stop",
    )
    # ── the replay guard (replay_control.py) ──
    ap.add_argument(
        "--replay-guard",
        choices=("off", "observe", "act"),
        default="off",
        help="forecast tripwire on eval_replay_loss: observe logs its decisions, act takes them",
    )
    ap.add_argument(
        "--replay-pool",
        action="store_true",
        help="the corpus carries pool-replay-*.bin (package.py --replay-pool): interleave "
        "replay at a live share instead of the packed-in mix",
    )
    ap.add_argument(
        "--replay-share",
        type=float,
        default=0.15,
        help="starting replay share (with --replay-pool)",
    )
    ap.add_argument(
        "--replay-schedule",
        default="",
        help="a FRESH run's preset share by step, 'STEP:SHARE,...' from step 0, in place of --replay-share "
        "(§24d: the pool is the FIM stream and its share ramps)",
    )
    ap.add_argument("--replay-max-share", type=float, default=0.50)
    ap.add_argument("--replay-share-step", type=float, default=0.10)
    ap.add_argument(
        "--replay-threshold-nats",
        type=float,
        default=0.05,
        help="allowed end-of-run rise over the step-0 replay loss (CMR's eps until measured)",
    )
    ap.add_argument(
        "--replay-epoch-jump",
        type=float,
        default=0.015,
        help="nats the next domain pass adds",
    )
    ap.add_argument(
        "--replay-window", type=int, default=5, help="evals in the slope fit"
    )
    ap.add_argument("--replay-dwell", type=int, default=3, help="evals between actions")
    ap.add_argument("--replay-lr-cut", type=float, default=0.5)
    ap.add_argument("--replay-max-lr-cuts", type=int, default=1)
    ap.add_argument(
        "--replay-hard-stop",
        action="store_true",
        help="stop when over with every lever spent",
    )
    ap.add_argument(
        "--pool-order",
        default=None,
        help="a FRESH run: install this pre-built replay walk override (pool_order.py --out-dir; the "
        "replay_pool_order.json, its .npy beside it) into --out before the dataset is built (§23b)",
    )
    ap.add_argument(
        "--init-optimizer",
        default=None,
        help="§24c: AdamW moments to start from (olmo_optim_convert.py output); a fresh run only",
    )
    ap.add_argument(
        "--decay-norms",
        action="store_true",
        help="§24c: OLMo 2 stage 2's weight-decay grouping (norms decayed, embeddings exempt)",
    )
    ap.add_argument(
        "--decay-tail",
        type=int,
        default=0,
        help="§24c: with --resume, decay linearly to 0 over this many steps from the resumed step",
    )
    ap.add_argument(
        "--lr-cycles",
        default="",
        help="§24k: with --resume, heat / quench cycles from the resumed step, 'D0;W,H,D;...' (an anneal, then "
        "warm-up / hold / anneal triples); every anneal end is evaluated and saved",
    )
    ap.add_argument(
        "--hold-rate",
        action="store_true",
        help="§23g arm B: a stage-2 run holds its rate after warmup instead of decaying",
    )
    ap.add_argument(
        "--save-final-checkpoint",
        action="store_true",
        help="§23g arm B: a full checkpoint (with the optimizer) at the last step, for the next phase's --init-optimizer",
    )
    ap.add_argument(
        "--anneal-shape",
        choices=ANNEAL_SHAPES,
        default="linear",
        help="§25a: the shape of --decay-tail's and --lr-cycles' anneals to 0",
    )
    ap.add_argument(
        "--override-beta2",
        type=float,
        default=0.0,
        help="§25a: force AdamW's beta2 onto a RESUMED run (the checkpoint's optimizer state restores its own 0.95)",
    )
    ap.add_argument(
        "--stop-at-step",
        type=int,
        default=0,
        help="stop after this optimizer step's eval and save (constant-LR arms of a fixed length, §23b)",
    )
    ap.add_argument(
        "--save-final-fp32",
        action="store_true",
        help="also save the fp32 endpoint as <out>/final_fp32 (the init for "
        "the next stage; chaining from the bf16 `final` rounds the weights)",
    )
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()

    assert_two_gpus()
    if DISTRIBUTED and args.eval_only:
        raise SystemExit(
            "--eval-only runs as one process: launch it with python, not torchrun"
        )
    if DISTRIBUTED and args.accum % WORLD:
        raise SystemExit(
            f"--accum {args.accum} (global blocks per step) must divide by the {WORLD} ranks"
        )
    if DISTRIBUTED:
        local = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local)
        # gloo beside NCCL: loading a sharded optimizer checkpoint on resume runs CPU
        # collectives, and accelerate alone opens an NCCL-only group ("No backend type
        # associated with device type cpu", 2026-09-28 smoke).
        torch.distributed.init_process_group(
            backend="cpu:gloo,cuda:nccl", device_id=torch.device(f"cuda:{local}")
        )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    man = manifest(args.corpus)
    seq = int(man["seq"])
    t_start = time.time()

    how = (
        f"ZeRO-3 (FSDP{FSDP_VERSION} full_shard) over {WORLD} ranks"
        if DISTRIBUTED
        else f"a layer split ({args.small_layers} layers on cuda:1)"
    )
    log(f"[{time.strftime('%H:%M:%S')}] loading {args.init} across 2 GPUs as {how}")
    if args.liger:
        log("  " + liger_patch())
    model, dm = load_model(args.init, args.small_layers)
    evals = val_sets(args.corpus, seq)
    os.makedirs(args.out, exist_ok=True)

    if args.eval_only:
        res = evaluate_only(model, evals)
        print(json.dumps(res, indent=1))
        json.dump(
            {"init": args.init, "corpus": args.corpus, "eval": res, "git": _git()},
            open(
                os.path.join(
                    args.out, f"eval_{os.path.basename(args.init.rstrip('/'))}.json"
                ),
                "w",
            ),
            indent=1,
        )
        return 0

    train_ds = PackedDataset(args.corpus, prefix="train", seq=seq)
    if args.smoke:
        train_ds = torch.utils.data.Subset(
            train_ds, list(range(min(200, len(train_ds))))
        )
        evals = {
            k: torch.utils.data.Subset(v, list(range(min(8, len(v)))))
            for k, v in evals.items()
        }
    if args.replay_guard != "off" and "replay" not in evals:
        raise SystemExit(
            "--replay-guard needs the corpus's val-replay set (the forgetting instrument)"
        )
    mixed = None
    if args.replay_pool:
        if args.stage == 2:
            raise SystemExit(
                "--replay-pool is for the constant-LR stages: a guard that adds steps would bend stage 2's decay"
            )
        pool = PackedDataset(args.corpus, prefix="pool-replay", seq=seq)
        if args.smoke:
            pool = torch.utils.data.Subset(pool, list(range(min(64, len(pool)))))
        sched_path = os.path.join(args.out, RC.SCHEDULE_FILE)
        os.makedirs(args.out, exist_ok=True)
        preset = RC.parse_schedule(args.replay_schedule) if args.replay_schedule else None
        if preset and args.resume:
            raise SystemExit("--replay-schedule presets a FRESH run; a resume reads the run dir's own schedule")
        schedule = RC.ReplaySchedule(sched_path, preset[0][1] if preset else args.replay_share)
        if (
            not args.resume
        ):  # a fresh run starts from its own share (or preset), whatever an old run left here
            schedule.points = preset or [(0, args.replay_share)]
            if RANK == 0:
                schedule.save()
            if DISTRIBUTED:
                torch.distributed.barrier()
            schedule.refresh()
        top = max(r for _, r in schedule.points)
        ceiling = RC.step_ceiling(len(train_ds), args.epochs, args.accum,
                                  max(top, args.replay_max_share if args.replay_guard == "act" else 0.0))  # fmt: skip
        if preset:
            log(f"  replay schedule preset: {schedule.points}")
        # an override of the pool walk (pool_order.py) belongs to a run's history: a resume reads it, a fresh
        # run into a dir that carries one is a mistake
        if args.pool_order and args.resume:
            raise SystemExit("--pool-order is for a fresh run; a resume reads the run dir's own override")
        # every rank checks for a leftover BEFORE rank 0 installs anything: a rank reading while another writes
        # gets a torn file (2026-10-21)
        leftover = os.path.exists(os.path.join(args.out, RC.POOL_ORDER_META))
        if leftover and not args.resume:
            raise SystemExit(f"{args.out} carries {RC.POOL_ORDER_META} from an earlier run; a fresh run starts "
                             f"from the plain walk or --pool-order -- move it aside")  # fmt: skip
        if args.pool_order:
            if DISTRIBUTED:
                torch.distributed.barrier()
            if RANK == 0:
                import shutil

                src_dir = os.path.dirname(os.path.abspath(args.pool_order))
                shutil.copyfile(args.pool_order, os.path.join(args.out, RC.POOL_ORDER_META))
                shutil.copyfile(os.path.join(src_dir, RC.POOL_ORDER_FILE), os.path.join(args.out, RC.POOL_ORDER_FILE))
            if DISTRIBUTED:
                torch.distributed.barrier()
        pool_order = RC.load_pool_order(args.out, len(pool))
        if pool_order is not None:
            meta = json.load(open(os.path.join(args.out, RC.POOL_ORDER_META)))
            log(f"  replay pool walk overridden from cursor {pool_order[0]:,} (step {meta.get('from_step')}): "
                f"{meta.get('note', '')}")  # fmt: skip
        mixed = RC.MixedDataset(train_ds, pool, accum=args.accum, epochs=args.epochs, seed=20260824,
                                schedule=schedule, positions=ceiling * args.accum, pool_order=pool_order)  # fmt: skip
        nominal = RC.step_ceiling(  # a preset's highest share bounds its length
            len(train_ds), args.epochs, args.accum, top if preset else args.replay_share
        )
        log(f"  replay pool {len(pool):,} blocks; share {'preset, top ' + format(top, '.0%') if preset else format(args.replay_share, '.0%')} -> {nominal} steps "
            f"(ceiling {ceiling} at the max share; the run stops when the domain epochs are done)")  # fmt: skip
        train_ds = mixed
        steps_per_epoch = max(1, nominal // max(1, math.ceil(args.epochs)))
        total = 20 if args.smoke else ceiling
        nominal_total = nominal
    else:
        steps_per_epoch = max(1, len(train_ds) // args.accum)
        total = 20 if args.smoke else int(steps_per_epoch * args.epochs)
        nominal_total = total
    constant, warm = lr_schedule(args.stage, args.hold_rate, args.warmup_frac, nominal_total, bool(args.init_optimizer))
    log(
        f"  blocks {len(train_ds):,} = {len(train_ds)*seq:,} tokens/epoch | {steps_per_epoch} steps/epoch x {args.epochs} = {total} steps | warmup {warm} | eval sets {list(evals)}"
    )

    if args.no_grad_checkpoint:
        log("  activation checkpointing OFF (--no-grad-checkpoint)")
    else:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    tel = Telemetry()
    targs = TrainingArguments(
        output_dir=args.out,
        max_steps=total,
        per_device_train_batch_size=args.micro_batch,
        per_device_eval_batch_size=args.eval_batch,
        gradient_accumulation_steps=grad_accum_steps(args.accum, WORLD, args.micro_batch),
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup" if constant else "linear",
        warmup_steps=warm,
        weight_decay=0.1,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
        max_grad_norm=1.0,
        # Under FSDP bf16 stays off (it would reduce gradients in bf16) and
        # compute_loss autocasts instead; see the module docstring.
        bf16=not DISTRIBUTED,
        tf32=True,
        **(
            {
                "fsdp": "full_shard auto_wrap",
                "fsdp_config": (
                    {
                        "version": 1,
                        "transformer_layer_cls_to_wrap": ["Olmo2DecoderLayer"],
                        "reshard_after_forward": "full_shard",
                        "use_orig_params": "true",
                        "sync_module_states": "true",
                        "limit_all_gathers": "true",
                        "state_dict_type": "FULL_STATE_DICT",
                    }
                    if FSDP_VERSION == 1
                    else {
                        "version": 2,
                        "transformer_layer_cls_to_wrap": ["Olmo2DecoderLayer"],
                        "reshard_after_forward": True,
                        "state_dict_type": "FULL_STATE_DICT",
                    }
                ),
            }
            if DISTRIBUTED
            else {}
        ),
        logging_steps=1 if MEMDEBUG else 10,
        eval_strategy="steps",
        eval_steps=max(10, args.eval_steps) if not args.smoke else 10,
        eval_on_start=True,
        save_strategy="steps",
        save_steps=max(10, args.save_steps) if not args.smoke else 10,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=False,
        report_to=[],
        seed=20260824,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        include_num_input_tokens_seen=True,
        gradient_checkpointing=False,  # enabled on the model directly (non-reentrant, cross-device hooks)
        disable_tqdm=True,
    )
    cbs = [tel, StepsFromArgs()]
    if args.override_lr:
        cbs.append(OverrideLR(args.lr))
    guard = None
    if args.replay_guard != "off":
        gcfg = RC.GuardConfig(
            threshold_nats=args.replay_threshold_nats, epoch_jump_nats=args.replay_epoch_jump,
            window=args.replay_window, dwell=args.replay_dwell, share_step=args.replay_share_step,
            max_share=args.replay_max_share, lr_cut=args.replay_lr_cut, max_lr_cuts=args.replay_max_lr_cuts,
            hard_stop=args.replay_hard_stop, grace_steps=warm, mode=args.replay_guard,
        )  # fmt: skip
        guard = RC.make_guard(args.out, gcfg, mixed, rank=RANK, world=WORLD)
        cbs.append(guard)
        log(f"  replay guard [{args.replay_guard}]: threshold +{gcfg.threshold_nats} nats over step 0, "
            f"epoch step {gcfg.epoch_jump_nats}, share {args.replay_share:.0%}..{gcfg.max_share:.0%}")  # fmt: skip
    if mixed is not None:
        cbs.append(RC.make_domain_stop(mixed))
    if args.decay_tail:
        if not args.resume:
            raise SystemExit("--decay-tail ends a RESUMED run (it keeps the checkpoint's optimizer and data position)")
        cbs.append(DecayTail(args.decay_tail, args.anneal_shape))
    if args.lr_cycles:
        if not args.resume or args.decay_tail:
            raise SystemExit("--lr-cycles shapes a RESUMED run's rate, in place of --decay-tail")
        cbs.append(LrCycles(args.lr_cycles, args.anneal_shape))
    if args.anneal_shape != "linear" and not (args.decay_tail or args.lr_cycles):
        if args.resume or args.stage != 2 or args.hold_rate:
            raise SystemExit("--anneal-shape shapes --decay-tail's or --lr-cycles' anneals, or a fresh decaying stage-2 run")
        cbs.append(ShapedDecay(warm, total, args.anneal_shape))
    if args.hold_rate and args.stage != 2:
        raise SystemExit("--hold-rate holds a stage-2 run's rate (stages 0 and 1 are constant already)")
    if args.save_final_checkpoint:
        cbs.append(SaveAtEnd())
    if args.override_beta2:
        if not args.resume:
            raise SystemExit("--override-beta2 patches a RESUMED run's optimizer state")
        cbs.append(OverrideBeta2(args.override_beta2))
    if args.stop_at_step:
        cbs.append(StopAtStep(args.stop_at_step))
    trainer = ParamGroupTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=evals,
        data_collator=collate,
        callbacks=cbs,
    )
    trainer.fsdp_autocast = DISTRIBUTED
    if args.init_optimizer:
        if args.resume:
            raise SystemExit("--init-optimizer is for a fresh run; a resume reads its checkpoint's optimizer")
        trainer.init_optimizer_path = args.init_optimizer
    trainer.decay_norms = args.decay_norms
    trainer.train(resume_from_checkpoint=args.resume)
    final_eval = trainer.evaluate()
    try:  # a Trainer checkpoint dir (the §22a anneal's init) carries no tokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.init)
    except (OSError, ValueError):
        tokenizer = AutoTokenizer.from_pretrained(
            os.path.expanduser("~/models/OLMo-2-0425-1B")
        )
    fp32_dir = os.path.join(args.out, "final_fp32") if args.save_final_fp32 else ""
    final_dir = os.path.join(args.out, "final")
    if DISTRIBUTED:
        # The weights are sharded: Trainer gathers the full fp32 state dict to rank 0
        # (FULL_STATE_DICT). The bf16 endpoint is cast from that file on rank 0.
        gathered = fp32_dir or os.path.join(args.out, "_final_fp32_gathered")
        trainer.save_model(gathered)
        if RANK == 0:
            tokenizer.save_pretrained(gathered)
            AutoModelForCausalLM.from_pretrained(
                gathered, dtype=torch.bfloat16
            ).save_pretrained(final_dir, safe_serialization=True)
            tokenizer.save_pretrained(final_dir)
            if not fp32_dir:
                import shutil

                shutil.rmtree(gathered)  # this run's own scratch copy
        torch.distributed.barrier()
    else:
        if fp32_dir:
            model.save_pretrained(fp32_dir, safe_serialization=True)
            tokenizer.save_pretrained(fp32_dir)
        # bf16 endpoint beside the fp32 checkpoints
        model.to(torch.bfloat16).save_pretrained(final_dir, safe_serialization=True)
        tokenizer.save_pretrained(final_dir)
    peak = dict(tel.peak)
    if DISTRIBUTED:  # each rank measured its own card
        mine = {f"cuda:{RANK}": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        allp = [None] * WORLD
        torch.distributed.all_gather_object(allp, mine)
        peak = {k: v for d in allp for k, v in d.items()}
    if RANK != 0:
        return 0
    tokens_seen = getattr(trainer.state, "num_input_tokens_seen", 0)
    hours = (time.time() - t_start) / 3600
    run = {
        "stage": args.stage,
        "init": args.init,
        "corpus": args.corpus,
        "corpus_manifest_sha": _sha(os.path.join(args.corpus, "manifest.json")),
        "device_map": dm,
        "args": vars(args),
        "steps": trainer.state.global_step,
        "epochs": trainer.state.epoch,
        "tokens_seen": tokens_seen,
        "tokens_per_hour": round(tokens_seen / max(hours, 1e-6)),
        "wall_hours": round(hours, 3),
        "peak_gib": peak,
        "parallel": f"fsdp{FSDP_VERSION}-full_shard" if DISTRIBUTED else "layer-split",
        "world": WORLD,
        "final_eval": {
            k: v for k, v in final_eval.items() if isinstance(v, (int, float))
        },
        "history": tel.history,
        "replay_guard": (
            {"actions": guard.state.actions, "share": guard.state.share, "lr_cuts": guard.state.lr_cuts,
             "base": guard.state.base, "schedule": mixed.schedule.points if mixed else None}
            if guard is not None else None
        ),  # fmt: skip
        "replay_schedule": mixed.schedule.points if mixed is not None else None,
        "git": _git(),
        "final_dir": final_dir,
        "final_fp32_dir": fp32_dir,
    }
    json.dump(run, open(os.path.join(args.out, "run.json"), "w"), indent=1)
    log(
        f"[{time.strftime('%H:%M:%S')}] DONE stage {args.stage}: {trainer.state.global_step} steps, {tokens_seen:,} tokens, {run['tokens_per_hour']/1e6:.2f}M tok/h, peak {peak}; endpoint {final_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
