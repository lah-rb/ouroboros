#!/usr/bin/env python3
"""Gate (a'), part 2: ouro_llama over a bundle reproduces its tree's own llama-completion, greedy, byte for byte.

M5's first gate (PLAN.md, 2026-12-01: the streaming bundle against the streaming tree's tool), generalised on
2026-12-11, when the llama-cpp-python fork left LLMVP: any GGUF, any bundle. The same raw-text prompt, greedy, at the
same settings, through
  ref    the tree's llama-completion (--bin-dir)
  ouro   ouro_llama over the bundle built from that tree (--bundle)
Gate: the generated text identical.

A MODEL SET is a model with everything its run needs. `mimo-v2.6-pro` (the default) is the first measurements' set:
MiMo streamed, at the best exact chat configuration of dev/moe_stream/MIMO_1T_STREAMING.md, step 43's "e16wd"
(tensor split over both cards, context 8,192, flash attention, 512-token micro-batches, 16 expert slots, 8 I/O
threads, O_DIRECT and its environment), on the bundle its production config names. `--model-set none` runs any GGUF
with no streaming and no loader environment: --model names it, --bundle defaults to the machine's default bundle.
For every set --bin-dir defaults to the bundle's tree + build/bin, read from the bundle's manifest (build the tool
there first: `cmake --build <tree>/build --target llama-completion`; a bundle build makes libraries only). Until
2026-12-26 a streamed set's tool came from one tree named here (~/build/moe_stream_ds41); a config that moved to a
bundle of another tree would have been compared with the wrong tool.

    cd llmvp && .venv/bin/python llmvp.py --stream-gate [--n 64] [--slots 16] [--ub 512] [--model <part-1.gguf>] \\
        [--packed <pack dir>] [--bin-dir <tree>/build/bin] [--bundle <its bundle>]
    cd llmvp && .venv/bin/python llmvp.py --stream-gate --model-set none --model <any.gguf> [--bundle <b>] \\
        [--bin-dir <dir>] [--split none|layer|tensor]

A new streamed model (llmvp/configs/reference.yaml S3): --model and --packed point the set at that model; the rest
of its environment is the loader's tuning and carries over.

A CONFIG'S OWN SHAPE (--config NAME; 2026-12-28): a streamed config whose model a set cannot run (Kimi K3.1 Pro: some
layers on the CPU, the experts in host slots, a pool a prompt is swept through). Both sides are the config's run
(onboarding/_gate.py config_run): the ouro side the options the server loads with, the tool their flags, one
environment. Only the context is the gate's (--ctx), and one prompt is read in one prefill. What the config states
is refused as a flag beside it; a lean, a split or an option the tool has no flag for is refused by name; and
--model naming a GGUF that only configs of such a shape serve is refused and names them.

    cd llmvp && .venv/bin/python llmvp.py --stream-gate --config kimi-k3.1-pro [--n 64] [--ctx 8192]

THE SESSION ARM (--session-config NAME; 2026-12-14, design s-rollback G3): an LLMVP session on the config, one seat,
serial (three turns at efforts 100, 0, 100, then a fourth whose first --n tokens are taken greedily from the
engine's logits: onboarding/session_history_gate.py's Worker and Tap), against the tree's llama-completion on the
same conversation as text, special tokens printed on both sides (llama-completion -sp; a family's message markers
are generated tokens too). The prompt is the session's own history, detokenized: the session-history gate's stream
comparison (run on the same session, its record here) must find it equal to the template's rendering of the
conversation up to the family's documented boundary bytes, and llama.cpp's own tokenization of it (BOS added, special
tokens parsed: what llama-completion does with the prompt) must give the seat's tokens exactly, before the two
completions mean anything. Gate: the generated texts identical (PASSED, match "identical"), or, where they part,
the parting read by margin (2026-12-17, the operator: "Clean up and loosen"). The session decoded its turns
incrementally, drafted where the config drafts, and llama-completion prefilled the conversation once; at a NEAR TIE,
two tokens whose logits are within --eps (NEAR_TIE_EPS, 0.5 logits) of each other, the two can break the tie
differently with nothing wrong (on the rig's Inkling configs the texts parted at a 0.08-logit word, and the same
head without the swap parted at the same word, the roles reversed). So the session runs again in a fresh process
(replay_child): each answered turn forced to the tokens the first run sampled, the seat's prompt checked equal to the
first run's, then llama-completion's generated text, tokenized by the model, teacher-forced as the probe, every
position's logits read. PASSED, match "near_tie", when at every position llama-completion's token is LLMVP's top
token or within --eps of it: the record and the summary line ("PASSED AT A NEAR TIE") say where the texts part (the
character and the token position), by how much there, and how many of the positions are near ties (top two within
--eps). FAILED at the first clear-margin disagreement (llama-completion's token more than --eps under LLMVP's top),
naming both tokens and the margin; FAILED as well when the reading cannot be made (llama-completion's text does not
tokenize back to itself, the replay did not rebuild the session). The record's "match" is the typed field
(SessionMatch; None on FAILED).

The plain arm (--model-set none) stays strict: ouro_llama and the tree's own tool decode one prompt in one prefill
in the same shapes, so they have no reason to break a tie differently.

    cd llmvp && .venv/bin/python llmvp.py --stream-gate --session-config qwen3.5-9b-3060 [--n 64] \\
        [--bin-dir <tree>/build/bin]

DRAFTED AGAINST UNDRAFTED (--session-config NAME --drafted; 2026-12-15, lane d-draft): on a config that drafts,
the same session four times in one LLMVP process, no llama-completion: undrafted twice (the floor), drafted with
each turn forced to the undrafted tokens, and drafted free (onboarding/session_history_gate.py DRAFTED_TOKENS,
judge_drafted). Gate: at every position where the undrafted top-two margin is at least --eps (the same near tie as the
session arm's, NEAR_TIE_EPS) the drafted argmax is the undrafted token, and the free drafted session writes the same
tokens or parts from them only at a near tie.

    cd llmvp && .venv/bin/python llmvp.py --stream-gate --session-config inkling-2-mini-26b-a3-cuda --drafted
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from enum import Enum
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:  # run as a script: a worker, or by hand
    sys.path.insert(0, str(HERE.parent))
from onboarding._gate import (  # noqa: E402
    LLMVP,
    MAC,
    PYTHON,
    config_run,
    split_flags,
    split_options,
    tool_flags,
    worker_env,
)

# --eps's default, in logits: the NEAR TIE, one reading for the session arm's margin reading and for --drafted
# (module doc). The near-tie rule and its threshold live in onboarding/margin_rule (2026-12-21: the
# batched-vision gate judges by them too).
from onboarding.margin_rule import NEAR_TIE_EPS  # noqa: E402

# On the Mac (2026-12-09, dev/moe_stream/mac_port/README.md) the streaming tree is the e5cd6e34b port: there is no
# two-card split, no O_DIRECT, and none of the CUDA-only paths.
#: Flash attention on both sides: llama-completion's -fa and ouro's flash_attn option take the same names.
FLASH_ATTN = "on"
PROMPT = (
    "Raman spectroscopy of a pale green mineral shows strong bands near 1086, 711 and 281 wavenumbers. "
    "The mineral is most likely"
)
#: The production config each streamed model set measures: its GGUF, loader environment, split and bundle are
#: read from it (core.config.load_named_config), so the gate measures what LLMVP serves on this machine.
SET_CONFIGS = {"mimo-v2.6-pro": "mimo-v2.6-pro-mac" if MAC else "mimo-v2.6-pro"}
#: The session arm's answered turns' efforts; its probe runs at the last.
SESSION_EFFORTS = (100, 0, 100)
#: How llama-completion ends a run on stdout (tools/completion/completion.cpp): the generated text, " [end of
#: text]\n" when the model wrote an end-of-generation token, then "\n\n".
END_OF_RUN = "\n\n"
END_OF_TEXT = " [end of text]\n"
#: How long one side may take. A streamed model may write a token in seconds and read a prompt at a few tokens a
#: second, and a session has thousands of tokens.
SIDE_LIMIT_S = 1800
STREAMED_SESSION_LIMIT_S = 6 * 3600


class SessionMatch(str, Enum):
    """How a PASSED session arm's text met llama-completion's (its record's "match")."""

    #: the generated texts are the same
    IDENTICAL = "identical"
    #: they part, and teacher-forced through LLMVP's session every token llama-completion wrote is LLMVP's top
    #: token or within --eps of it
    NEAR_TIE = "near_tie"


def _config_set(name: str) -> dict:
    from core.config import load_named_config

    m = load_named_config(name).model
    return {
        "model": Path(m.path),
        "env": dict(m.ouro_env),
        "stream": True,
        "split": m.split_mode,
        "bundle": m.ouro_bundle,
    }


#: name -> the model, its loader environment, whether its experts stream, its split and bundle (a streamed set's
#: from its production config, SET_CONFIGS). "none" is the plain set: --model names the GGUF, the rest comes from
#: the bundle. The tool directory is the bundle's tree for every set (resolve).
MODEL_SETS = {
    "none": {
        "model": None,
        "env": {},
        "stream": False,
        "split": None if MAC else "layer",
        "bundle": None,
    },
}


def model_set(name: str) -> dict:
    """The settings of model set `name`."""
    return _config_set(SET_CONFIGS[name]) if name in SET_CONFIGS else MODEL_SETS[name]


SPLITS = ("none", "layer", "tensor")

#: The model set's own flags and their defaults (the parser leaves them unset, so that --config can tell a stated one).
SET_DEFAULTS = {"model_set": "mimo-v2.6-pro", "slots": 16, "ub": 512}


def _tool_dir(bundle: Optional[str]) -> Path:
    """The tools of the tree ``bundle`` was built from, by its manifest."""
    from ouro_llama._lib import resolve_bundle

    manifest = json.loads((resolve_bundle(bundle) / "manifest.json").read_text())
    return Path(manifest["tree"]) / "build" / "bin"


def _resolve_config(a) -> argparse.Namespace:
    """The run of --config: everything but the context and the token count is the config's."""
    from core.config import load_named_config

    stated = [f"--{k.replace('_', '-')}" for k in ("model_set", "model", "slots", "ub", "split", "packed")
              if getattr(a, k) not in (None, "")]  # fmt: skip
    if stated:
        raise SystemExit(
            f"{', '.join(stated)} beside --config {a.config}: the config states it"
        )
    config = load_named_config(a.config)
    a.run = config_run(config, n_ctx=a.ctx)
    a.stream, a.env = True, a.run.env
    a.model, a.bundle = Path(config.model.path), a.bundle or config.model.ouro_bundle
    if a.bin_dir is None and a.which != "ouro":
        a.bin_dir = _tool_dir(a.bundle)
    return a


def _refuse_another_shape(a) -> None:
    """--model on a streamed set runs it in the set's shape, every layer on the cards and card slots alone. A GGUF that
    live configs serve, and none of them so, is not that model."""
    import logging

    from core import config as C
    from core.catalog_rules import live_configs

    asked, others = os.path.realpath(a.model), []
    for path in live_configs():
        raw = C._resolve_raw_config(path, logging.getLogger("llm-mvp"))[0]
        m = raw.get("model")
        if not isinstance(m, dict) or not m.get("path"):  # a provider's has a name
            continue
        if os.path.realpath(os.path.expanduser(str(m["path"]))) != asked:
            continue
        tiers = m.get("moe_stream_host_gib"), m.get("moe_stream_prompt_slots")
        if tiers == (None, None) and int(m.get("n_gpu_layers", -1)) < 0:
            return
        others.append(path.stem)
    if others:
        raise SystemExit(
            f"{a.model}: its configs put layers on the CPU or experts in host slots, which model set {a.model_set} "
            f"would run in another shape: use --config {' or --config '.join(others)}"
        )


def resolve(a) -> argparse.Namespace:
    """Fill what the command line left to the config or the model set: the GGUF, the environment, the split and the
    bundle; and the tool directory, from the bundle's manifest (the tree the bundle was built from).
    """
    a.run = None
    if a.config:
        return _resolve_config(a)
    for key, default in SET_DEFAULTS.items():
        if getattr(a, key) is None:
            setattr(a, key, default)
    s = model_set(a.model_set)
    if a.model is not None and s["stream"]:
        _refuse_another_shape(a)
    a.stream = bool(s["stream"])
    a.env = dict(s["env"])
    if a.packed and a.stream:
        a.env["LLAMA_MOE_STREAM_PACKED"] = str(a.packed)
    if a.model is None:
        if s["model"] is None:
            raise SystemExit("--model-set none needs --model <gguf>")
        a.model = Path(s["model"])
    if a.split is None:
        a.split = s["split"]
    if a.bundle is None:
        a.bundle = s["bundle"]
    if a.bin_dir is None and a.which != "ouro":
        a.bin_dir = _tool_dir(a.bundle)
    return a


def tool_cmd(a) -> list:
    """llama-completion's line: greedy, raw text, and the config's run, or the set's split and (streamed) expert flags."""
    if a.run is not None:
        return [str(Path(a.bin_dir) / "llama-completion"), "-m", str(a.model), *tool_flags(a.run),
                "-no-cnv", "--temp", "0", "-n", str(a.n), "--no-display-prompt", "-p", PROMPT]  # fmt: skip
    stream = []
    if a.stream:
        stream = ["--moe-stream-cache", f"{a.slots}s", "--moe-stream-io-threads", "8"]
        stream += [] if MAC else ["--moe-stream-direct"]
    return [str(Path(a.bin_dir) / "llama-completion"), "-m", str(a.model), "-ngl", "99", *split_flags(a.split),
            "-c", str(a.ctx), "-fa", FLASH_ATTN, "-ub", str(a.ub), "-b", str(max(512, a.ub)), *stream,
            "-no-cnv", "--temp", "0", "-n", str(a.n), "--no-display-prompt", "-p", PROMPT]  # fmt: skip


def ouro_options(a) -> tuple[dict, dict]:
    """The same run as ouro model / context options."""
    if a.run is not None:
        return a.run.model, a.run.context
    mo: dict = {"n_gpu_layers": 99}
    if a.stream:
        mo.update(
            {
                "moe_stream": True,
                "moe_stream_slots": a.slots,
                "moe_stream_io_threads": 8,
            }
        )
    mo.update(split_options(a.split))
    if a.stream and not MAC:
        mo["moe_stream_direct"] = True
    # swa_full off as the tools have it (common_params), not llama.cpp's C default (on): MiMo's 60 windowed
    # layers at full size do not fit beside 16 expert slots
    co = {"n_ctx": a.ctx, "n_batch": max(512, a.ub), "n_ubatch": a.ub, "flash_attn": FLASH_ATTN, "n_seq_max": 1,
          "swa_full": False}  # fmt: skip
    return mo, co


def plain_identical(ref: dict, ouro: dict) -> bool:
    """Whether the plain arm's two runs wrote the same text: what llama-completion generated (reference_generated:
    its stdout without the way the tool ends a run, and without its end-of-text mark when the model ended the text)
    against ouro's, both stripped as the arm always stripped them.

    Until 2026-12-26 the arm compared the tool's whole stdout, so a model that ended its text inside --n tokens read
    DIFFERENT with every token the same (Muse on the box: 26 of 64 tokens, then " [end of text]"). A run that did
    not end as the tool ends one, or a side with no text, is not the same text."""
    theirs = reference_generated(ref["text"]) if "text" in ref else None
    return (
        theirs is not None and "text" in ouro and theirs.strip() == ouro["text"].strip()
    )


def ref(a) -> dict:
    exe = Path(a.bin_dir) / "llama-completion"
    if not exe.is_file():
        return {
            "error": f"{exe} is missing: cmake --build {Path(a.bin_dir).parent} --target llama-completion"
        }
    env = dict(os.environ, LD_LIBRARY_PATH=str(a.bin_dir), **a.env)
    t = time.monotonic()
    r = subprocess.run(
        tool_cmd(a),
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=SIDE_LIMIT_S,
    )
    return {
        "text": r.stdout,
        "rc": r.returncode,
        "s": round(time.monotonic() - t, 1),
        "stderr_tail": r.stderr[-1500:],
    }


def ouro(a) -> dict:
    os.environ.update(a.env)  # read by the streaming loader at model load
    sys.path.insert(0, str(LLMVP))
    import numpy as np
    from ouro_llama import _lib
    from ouro_llama.core import Batch, Context, Model

    _lib.load(a.bundle)
    mo, co = ouro_options(a)
    t = time.monotonic()
    m = Model(str(a.model), mo)
    if a.run is not None and a.run.tiers is not None:
        from inference.moe_tiers import refuse_other_tiers

        refuse_other_tiers(a.config, a.run.tiers, m.moe_stream_counters())
    c = Context(m, co)
    t_load = time.monotonic() - t
    toks = m.tokenize(PROMPT.encode(), add_special=True, parse_special=False)
    b = Batch(max(512, len(toks) + 1), 0, 1)
    b.reset()
    for i, tok in enumerate(toks):
        b.add_token(tok, i, [0], i == len(toks) - 1)
    t = time.monotonic()
    assert c.decode(b) == 0
    out, pos = [], len(toks)
    for _ in range(a.n):
        tok = int(np.argmax(c.logits_ith(-1)))
        if m.token_is_eog(tok):
            break
        out.append(tok)
        b.reset()
        b.add_token(tok, pos, [0], True)
        pos += 1
        assert c.decode(b) == 0
    text = m.detokenize(out).decode("utf-8", errors="replace")
    return {"text": text, "n_prompt": len(toks), "n_gen": len(out), "load_s": round(t_load, 1),
            "gen_s": round(time.monotonic() - t, 1)}  # fmt: skip


def child_cmd(a) -> list:
    """The ouro side's own process (one bundle per process), with everything resolve() filled in; a config's reads the
    config again."""
    if a.run is not None:
        return [PYTHON, __file__, "--which", "ouro", "--config", a.config, "--n", str(a.n), "--ctx", str(a.ctx),
                "--bundle", a.bundle]  # fmt: skip
    cmd = [PYTHON, __file__, "--which", "ouro", "--model-set", a.model_set, "--model", str(a.model),
           "--n", str(a.n), "--slots", str(a.slots), "--ub", str(a.ub), "--ctx", str(a.ctx)]  # fmt: skip
    if a.packed:
        cmd += ["--packed", str(a.packed)]
    if a.split is not None:
        cmd += ["--split", a.split]
    if a.bundle is not None:
        cmd += ["--bundle", a.bundle]
    return cmd


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--which", choices=["ref", "ouro", "both", "session", "replay"], default="both"
    )
    ap.add_argument(
        "--config",
        help="a streamed config, both sides in its own shape (module doc), in place of a model set",
    )
    ap.add_argument(
        "--session-config",
        help="the session arm (G3): an LLMVP session on this config against llama-completion",
    )
    ap.add_argument(
        "--drafted",
        action="store_true",
        help="with --session-config: the session drafted against undrafted (module doc), no llama-completion",
    )
    ap.add_argument(
        "--eps",
        type=float,
        default=NEAR_TIE_EPS,
        help="the near tie, in logits: the session arm accepts a token of llama-completion's within this of "
        "LLMVP's top token, --drafted a different token where the undrafted top-two margin is under it "
        f"(default {NEAR_TIE_EPS})",
    )
    ap.add_argument(
        "--replay",
        type=Path,
        help=argparse.SUPPRESS,  # the session arm's margin reading: its job file (session_main writes it)
    )
    ap.add_argument(
        "--model-set",
        choices=[*SET_CONFIGS, *MODEL_SETS],
        help=f"the model and its run (default {SET_DEFAULTS['model_set']}, streamed); none = --model as a plain model",
    )
    ap.add_argument(
        "--model",
        type=Path,
        help="the GGUF (part 1 of a split one); default: the set's",
    )
    ap.add_argument(
        "--packed",
        default="",
        help="a streamed set's packed experts (llmvp.py --pack-experts)",
    )
    ap.add_argument(
        "--bundle",
        help="the ouro_llama bundle (default: the set's; none: the machine's default)",
    )
    ap.add_argument(
        "--bin-dir",
        type=Path,
        help="where the tree's llama-completion is (default: <bundle tree>/build/bin)",
    )
    ap.add_argument(
        "--split",
        choices=SPLITS,
        help="the split (default: the set's; tensor = both cards 1:1)",
    )
    ap.add_argument("--n", type=int, default=64, help="tokens generated")
    ap.add_argument(
        "--slots",
        type=int,
        help=f"a streamed set's expert slots (default {SET_DEFAULTS['slots']})",
    )
    ap.add_argument(
        "--ub",
        type=int,
        help=f"micro-batch (n_ubatch; default {SET_DEFAULTS['ub']})",
    )
    ap.add_argument("--ctx", type=int, default=8192, help="context")
    ap.add_argument(
        "--out",
        default=str(Path.home() / "tmp" / "llmvp_onboarding" / "stream_gate.json"),
    )
    return ap  # fmt: skip


def _session_ns(a) -> argparse.Namespace:
    """The session arm's arguments as session_history_gate's Worker reads them."""
    return argparse.Namespace(config=a.session_config, set=None, bundle=a.bundle, efforts=SESSION_EFFORTS,
                              max_tokens=2048, template_kwarg=[], eps=a.eps)  # fmt: skip


def session_child(a) -> dict:
    """The session arm's LLMVP side, in its own process: a session (session_history_gate.Worker.session) whose
    fourth turn takes --n greedy tokens, its G1 comparison, the prompt llama-completion gets, and what a replay
    needs to rebuild the same session (each answered turn's tokens, the probe's prompt ids).
    """
    import asyncio

    from onboarding import session_history_gate as shg

    os.chdir(LLMVP)
    ns = _session_ns(a)
    config = shg._load_config(ns)
    template = shg.read_chat_template(str(config.model.path))
    tokens = {"bos_token": template["bos_token"], "eos_token": template["eos_token"]}
    out: dict = {}

    async def run() -> None:
        w = shg.Worker(ns, config)
        await w.boot()
        if a.drafted:
            out["drafted"] = await shg.drafted_against_undrafted(w, probe_tokens=a.n)
            await w.backend.shutdown()
            return
        session = await w.session(
            ns.efforts, probe_tokens=a.n, probe_effort=ns.efforts[-1]
        )
        rec = session["probe"]
        g1 = shg.compare_run(w, session, template["source"], tokens)
        out["g1"] = {
            k: g1.get(k)
            for k in ("status", "why", "normalised", "differences", "compared")
        }
        out.update(reference_prompt(rec.prompt_ids, w.model))
        # special tokens as text, as llama-completion prints them (session_tool_cmd's -sp): a family's message
        # markers (inkling opens its reasoning with one) are tokens the margin reading must teacher-force too
        out["text"] = w.model.detokenize(rec.tokens, special=True).decode(
            "utf-8", errors="replace"
        )
        out["n_gen"] = len(rec.tokens)
        out["tokens"] = list(rec.tokens)
        out["prompt_ids"] = list(rec.prompt_ids or [])
        out["turn_tokens"] = session["turn_tokens"]
        await w.backend.shutdown()

    asyncio.run(run())
    return out


def replay_child(a) -> dict:
    """The session arm's margin reading, LLMVP side, in its own process (module doc): the session again, each
    answered turn forced to the tokens the first run sampled (so the seat holds the same conversation, checked
    against the first run's probe prompt), then the probe forced to llama-completion's text tokenized by the
    model, every position's logits read: LLMVP's top token and its logit, the top-two margin and the logit of
    llama-completion's token there. Drafts as the config serves, as the first run did.
    """
    import asyncio

    from onboarding import session_history_gate as shg

    os.chdir(LLMVP)
    job = json.loads(Path(a.replay).read_text())
    ns = _session_ns(a)
    config = shg._load_config(ns)
    out: dict = {}

    async def run() -> None:
        w = shg.Worker(ns, config)
        await w.boot()
        text = job["reference"]
        ids = [
            int(t)
            for t in w.model.tokenize(
                text.encode("utf-8"), add_special=False, parse_special=True
            )
        ]
        back = w.model.detokenize(ids, special=True).decode("utf-8", errors="replace")
        out.update(
            reference_ids=ids,
            round_trip=bool(ids) and back == text,
            tokenized_back=None if back == text else back,
        )
        if not out["round_trip"]:
            await w.backend.shutdown()
            return
        forced = [*job["turn_tokens"], ids]
        turns = await w.tapped_session(
            ns.efforts,
            probe_tokens=len(ids),
            forced=forced,
            refs=[*([None] * len(job["turn_tokens"])), [[t] for t in ids]],
        )
        probe = turns[-1]

        def piece(tok: int) -> str:
            return w.model.detokenize([int(tok)], special=True).decode(
                "utf-8", errors="replace"
            )

        out["turns_taken"] = [t["tokens"] == f for t, f in zip(turns, forced)]
        out["prompt_equal"] = probe["prompt_ids"] == job["prompt_ids"]
        out["rows"] = [
            {"argmax": int(r["argmax"]), "top1": float(r["top_vals"][0]), "at_ref": float(r["at_ref"][0]),
             "margin": float(r["margin"]), "argmax_piece": piece(r["argmax"]), "ref_piece": piece(t)}
            for r, t in zip(probe["rows"], ids)
        ]  # fmt: skip
        await w.backend.shutdown()

    asyncio.run(run())
    return out


def reference_prompt(seat_ids: list, model) -> dict:
    """The text llama-completion gets for the seat's tokens: the tokens detokenized (special tokens as text),
    without a leading BOS that llama-completion adds again; {"prompt", "prompt_tokens_equal"}: whether
    llama.cpp's own tokenization of that text (BOS added, special tokens parsed) is the seat's tokens.
    """
    ids = list(seat_ids)

    def again(text: str) -> list:
        return list(
            model.tokenize(text.encode("utf-8"), add_special=True, parse_special=True)
        )

    text = model.detokenize(ids, special=True).decode("utf-8", errors="replace")
    if again(text) != ids and len(ids) > 1:
        shorter = model.detokenize(ids[1:], special=True).decode(
            "utf-8", errors="replace"
        )
        if again(shorter) == ids:
            text = shorter
    return {
        "prompt": text,
        "prompt_tokens_equal": again(text) == ids,
        "prompt_tokens": len(ids),
    }


def session_tool_cmd(a, prompt_file: Path) -> list:
    """llama-completion's line for the session arm: greedy, the prompt from a file read byte for byte, no
    escape processing, the config's split (a streamed config's whole run), special tokens printed (-sp: the LLMVP
    side's text holds them too, and the margin reading teacher-forces them)."""
    if getattr(a, "run", None) is not None:
        placed = tool_flags(a.run)
    else:
        placed = ["-ngl", str(getattr(a, "layers", 99)), *split_flags(a.split), "-c", str(a.ctx), "-fa", FLASH_ATTN,
                  "-ub", str(a.ub), "-b", str(max(512, a.ub))]  # fmt: skip
    return [str(Path(a.bin_dir) / "llama-completion"), "-m", str(a.model), *placed, "-no-cnv",
            "--no-escape", "-sp", "--temp", "0", "-n", str(a.n), "--no-display-prompt", "-bf", str(prompt_file)]  # fmt: skip


def reference_generated(stdout: str) -> Optional[str]:
    """The text llama-completion generated, from its stdout (END_OF_RUN after it, END_OF_TEXT before that when
    the model ended the text); None when stdout does not end as the tool ends a run."""
    if not stdout.endswith(END_OF_RUN):
        return None
    text = stdout[: -len(END_OF_RUN)]
    return text[: -len(END_OF_TEXT)] if text.endswith(END_OF_TEXT) else text


def session_texts(ouro: dict, ref: dict) -> dict:
    """The session arm's verdict where the texts decide it: FAILED when a side failed or the two completions do
    not start from the same prompt, PASSED (SessionMatch.IDENTICAL) when the generated texts are the same; else
    {"parted": the first differing character} and the margin reading (judge_parting) decides.
    """
    if "error" in ouro:
        return {
            "status": "FAILED",
            "why": f"the LLMVP side failed: {ouro['error'][-300:]}",
        }
    g1 = ouro.get("g1") or {}
    if g1.get("status") != "PASSED":
        return {
            "status": "FAILED",
            "why": f"the session's history is not the template's: {g1.get('why')}",
        }
    if not ouro.get("prompt_tokens_equal"):
        return {"status": "FAILED", "why": "llama.cpp tokenizes the session's text into other tokens than the seat "
                "holds: the two completions would not start from the same prompt"}  # fmt: skip
    if "text" not in ref or ref.get("rc"):
        return {
            "status": "FAILED",
            "why": f"llama-completion failed: {ref.get('error') or ref.get('stderr_tail')}",
        }
    if reference_generated(ref["text"]) is None:
        return {"status": "FAILED", "why": f"llama-completion's output does not end as the tool ends a run "
                f"({END_OF_RUN!r}): its generated text cannot be read off it"}  # fmt: skip
    mine, theirs = ouro["text"].strip(), ref["text"].strip()
    if mine == theirs:
        return {
            "status": "PASSED",
            "match": SessionMatch.IDENTICAL.value,
            "why": f"{ouro.get('n_gen')} greedy tokens identical to llama-completion's",
        }
    k = next(
        (i for i, (x, y) in enumerate(zip(mine, theirs)) if x != y),
        min(len(mine), len(theirs)),
    )
    return {
        "parted": k,
        "texts": f"LLMVP {mine[k:k + 40]!r}, llama-completion {theirs[k:k + 40]!r}",
    }


def judge_parting(parted: dict, replay: dict, *, eps: float) -> dict:
    """The verdict on texts that part (session_texts' ``parted``), by margin over the replay (replay_child): at
    every position llama-completion's token must be LLMVP's top token or within ``eps`` logits of it. PASSED
    (SessionMatch.NEAR_TIE) with where the texts part, the margin there and how many positions are near ties;
    FAILED at the first clear-margin disagreement, naming both tokens and the margin; FAILED when the replay
    cannot be read (it failed, the reference does not tokenize back, the session was not rebuilt).
    """
    k = parted["parted"]
    where = f"the texts part at character {k} ({parted['texts']})"
    if "error" in replay:
        return {
            "status": "FAILED",
            "why": f"{where}; the margin reading failed: {replay['error'][-300:]}",
        }
    if not replay.get("round_trip"):
        return {"status": "FAILED", "why": f"{where}; llama-completion's text does not tokenize back to itself "
                f"(back: {str(replay.get('tokenized_back'))[:80]!r}), so its tokens cannot be teacher-forced and "
                "the parting cannot be read by margin"}  # fmt: skip
    if not all(replay.get("turns_taken") or [False]) or not replay.get("prompt_equal"):
        return {"status": "FAILED", "why": f"{where}; the replay did not rebuild the session llama-completion "
                f"ran on (turns taken {replay.get('turns_taken')}, probe prompt equal "
                f"{replay.get('prompt_equal')}), so its margins are not that session's"}  # fmt: skip
    ids, rows = replay["reference_ids"], replay.get("rows") or []
    if len(rows) != len(ids):
        return {"status": "FAILED", "why": f"{where}; the replay read {len(rows)} of llama-completion's "
                f"{len(ids)} positions"}  # fmt: skip
    flips = [
        {"position": i, "llmvp": r["argmax_piece"], "reference": r["ref_piece"],
         "gap": round(r["top1"] - r["at_ref"], 4), "margin": round(r["margin"], 4)}
        for i, (r, t) in enumerate(zip(rows, ids))
        if r["argmax"] != t
    ]  # fmt: skip
    near_ties = sum(1 for r in rows if r["margin"] < eps)
    out = {
        "parted": k,
        "eps": eps,
        "positions": len(ids),
        "flips": flips,
        "near_tie_positions": near_ties,
    }
    clear = next((f for f in flips if f["gap"] > eps), None)
    if clear is not None:
        before = [f["position"] for f in flips if f["position"] < clear["position"]]
        return {**out, "status": "FAILED", "clear": clear,
                "why": f"{where}; at position {clear['position']} llama-completion's {clear['reference']!r} is a "
                f"clear-margin disagreement: LLMVP's top token {clear['llmvp']!r} leads it by {clear['gap']:.3f} "
                f"logits (eps {eps})" + (f", after near-tie flip(s) at {before}" if before else "")}  # fmt: skip
    first = flips[0] if flips else None
    there = (
        f"at position {first['position']} LLMVP's {first['llmvp']!r} leads llama-completion's "
        f"{first['reference']!r} by {first['gap']:.3f} logits"
        if first
        else "teacher-forced, LLMVP's top token is llama-completion's at every position (the free run and the "
        "replay broke a tie differently)"
    )
    return {**out, "status": "PASSED", "match": SessionMatch.NEAR_TIE.value, "parting": first,
            "why": f"{where} at a near tie: {there}; every one of llama-completion's {len(ids)} tokens, "
            f"teacher-forced through LLMVP's session, is LLMVP's top token or within eps {eps} logits of it "
            f"({len(flips)} not its top); {near_ties} of the {len(ids)} positions are near ties (top two within "
            f"eps)"}  # fmt: skip


def judge_session(ouro: dict, ref: dict, replay: Optional[dict], *, eps: float) -> dict:
    """The session arm's verdict (module doc) over the LLMVP side's record, the reference run and, when the texts
    part, the margin reading (replay_child's record)."""
    got = session_texts(ouro, ref)
    if "parted" not in got:
        return got
    if replay is None:
        raise ValueError(
            "the texts part and no margin reading was run: session_main runs one whenever they do"
        )
    return judge_parting(got, replay, eps=eps)


def session_main(a) -> None:
    """The session arm (module doc): the LLMVP side in a child process, then llama-completion on its prompt."""
    from core.config import load_named_config

    config = load_named_config(a.session_config)
    m = config.model
    # a streamed model runs in its config's whole shape on the tool's side too, or not at all (config_run refuses)
    streamed = m.moe_stream and not a.drafted
    a.run = config_run(config, n_ctx=a.ctx) if streamed else None
    a.model = Path(m.path)
    a.split = a.split or m.split_mode
    a.layers = 99 if m.n_gpu_layers < 0 else m.n_gpu_layers
    a.ub = a.ub or SET_DEFAULTS["ub"]
    a.bundle = a.bundle or m.ouro_bundle
    a.stream, a.env = streamed, a.run.env if streamed else {}
    if a.bin_dir is None:
        a.bin_dir = _tool_dir(a.bundle)
    limit = STREAMED_SESSION_LIMIT_S if m.moe_stream else 3600
    kind = "drafted" if a.drafted else "session"
    out = Path(a.out).with_name(Path(a.out).stem + f"_{kind}_{a.session_config}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    ouro = _child(
        a,
        "session",
        ["--drafted"] if a.drafted else [],
        limit * (4 if a.drafted else 1),
    )
    res = {"session_config": a.session_config, "model": str(a.model), "bundle": a.bundle, "bin_dir": str(a.bin_dir),
           "ouro": ouro}  # fmt: skip
    if a.drafted:
        got = ouro.get("drafted") or {
            "status": "FAILED",
            "why": f"the LLMVP side failed: {ouro.get('error', '')[-300:]}",
        }
        res.update(status=got["status"], why=got["why"], eps=a.eps)
        out.write_text(json.dumps(res, indent=1))
        print(f"drafted against undrafted {res['status']}: {res['why']} (eps {a.eps} logits: a different token where "
              "the undrafted top two are within it is a near tie)")  # fmt: skip
        print(f"record: {out}")
        return
    ref_out: dict = {"error": "not run: the LLMVP side produced no prompt"}
    if "prompt" in ouro:
        prompt_file = out.with_suffix(".prompt.txt")
        prompt_file.write_bytes(ouro["prompt"].encode("utf-8"))
        exe = Path(a.bin_dir) / "llama-completion"
        if not exe.is_file():
            ref_out = {
                "error": f"{exe} is missing: cmake --build {Path(a.bin_dir).parent} --target llama-completion"
            }
        else:
            # the context holds the whole conversation and the tokens asked for (a kept session's reasoning can
            # pass the default 8,192)
            a.ctx = max(
                int(a.ctx), int(ouro.get("prompt_tokens") or 0) + int(a.n) + 256
            )
            if a.run is not None:
                a.run = config_run(config, n_ctx=a.ctx)
            t = time.monotonic()
            p = subprocess.run(session_tool_cmd(a, prompt_file), capture_output=True, text=True, errors="replace",
                               timeout=limit if streamed else SIDE_LIMIT_S,
                               env=dict(os.environ, LD_LIBRARY_PATH=str(a.bin_dir), **a.env))  # fmt: skip
            ref_out = {"text": p.stdout, "rc": p.returncode, "s": round(time.monotonic() - t, 1),
                       "stderr_tail": p.stderr[-1500:]}  # fmt: skip
    res["ref"] = ref_out
    replay = None
    if "parted" in session_texts(ouro, ref_out):
        # the margin reading: the session again with llama-completion's tokens teacher-forced (replay_child)
        job = out.with_suffix(".replay.json")
        job.write_text(json.dumps({"reference": reference_generated(ref_out["text"]),
                                   "turn_tokens": ouro["turn_tokens"], "prompt_ids": ouro["prompt_ids"]}))  # fmt: skip
        replay = _child(a, "replay", ["--replay", str(job)], limit)
        res["replay"] = replay
    res.update(judge_session(ouro, ref_out, replay, eps=a.eps))
    res.setdefault("match", None)
    res.setdefault("eps", a.eps)
    out.write_text(json.dumps(res, indent=1))
    label = {SessionMatch.IDENTICAL.value: ("PASSED", "IDENTICAL"),
             SessionMatch.NEAR_TIE.value: ("PASSED AT A NEAR TIE", "NEAR TIE")}.get(res["match"], (res["status"], "DIFFERENT"))  # fmt: skip
    print(f"session arm {label[0]}: {res['why']}")
    print(label[1])
    print(f"record: {out}")


def _child(a, which: str, extra: list, timeout: int) -> dict:
    """One of the session arm's LLMVP sides (session_child, replay_child) in its own process: its JSON line, or
    {"error": its stderr's tail}."""
    cmd = [PYTHON, __file__, "--which", which, "--session-config", a.session_config, "--n", str(a.n),
           "--eps", str(a.eps), *extra]  # fmt: skip
    if a.bundle:
        cmd += ["--bundle", str(a.bundle)]
    r = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
        env=worker_env(),
    )
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
    return json.loads(lines[-1]) if lines else {"error": r.stderr[-2000:]}


def main() -> None:
    args = build_parser().parse_args()
    if args.which in ("session", "replay"):
        child = session_child if args.which == "session" else replay_child
        print(json.dumps(child(args)), flush=True)
        os._exit(0)  # skip native finalizers
    if args.session_config:
        session_main(args)
        return
    a = resolve(args)
    if a.which == "ouro":
        print(json.dumps(ouro(a)))
        return
    res = {
        "model_set": a.model_set,
        "model": str(a.model),
        "bundle": a.bundle,
        "bin_dir": str(a.bin_dir),
    }
    if a.run is not None:
        res.update(config=a.config, tool_cmd=tool_cmd(a), env=a.env)
    if a.which in ("ref", "both"):
        res["ref"] = ref(a)
        print(
            "ref",
            json.dumps({k: v for k, v in res["ref"].items() if k != "stderr_tail"})[
                :600
            ],
            flush=True,
        )
    if a.which == "both":
        r = subprocess.run(
            child_cmd(a),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=1800,
            env=worker_env(),
        )
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
        res["ouro"] = json.loads(lines[-1]) if lines else {"error": r.stderr[-2000:]}
        print("ouro", json.dumps(res["ouro"])[:600], flush=True)
        res["identical"] = plain_identical(res["ref"], res["ouro"])
        print("IDENTICAL" if res["identical"] else "DIFFERENT")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
