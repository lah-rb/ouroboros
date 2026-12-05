#!/usr/bin/env python3
"""Run the four disputed calls at every effort level on a live LLMVP (muse-glimmer).

Each call runs through its REAL action code (agent/actions/frame_actions.py, data_ops_actions.py,
mission_actions.py) on synthetic inputs (scenarios.py). Only the model call is live: a MockEffects
subclass forwards run_inference to LLMVP through the production client (InferenceEffect), with the
request's effort replaced by the level under test. File writes and mission state stay mocked.

    uv run python dev/effort_line/disputed_calls/run.py [--samples 2] [--levels 10,50,75,100]

Writes dev/effort_line/disputed_calls/generations.jsonl: one row per (call, scenario, level,
sample), with the artifact a judge sees, the action's own outcome, and an objective check where
the step has one. Judging is judge.py's job.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import difflib
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import scenarios as S  # noqa: E402

from agent.actions.ast_actions import _build_symbol_table  # noqa: E402
from agent.actions.data_ops_actions import action_translate_data_ops_turn  # noqa: E402
from agent.actions.frame_actions import (  # noqa: E402
    action_localize_fix_target,
    action_prepare_frame,
    action_rewrite_frame_turn,
    action_splice_frame,
)
from agent.actions.mission_actions import action_derive_project_goals  # noqa: E402
from agent.effects.inference import InferenceEffect  # noqa: E402
from agent.effects.mock import MockEffects  # noqa: E402
from agent.models import FlowMeta, StepInput  # noqa: E402
from agent.persistence.models import (  # noqa: E402
    ArchitectureState,
    MissionConfig,
    MissionState,
    ModuleSpec,
)

OUT = HERE / "generations.jsonl"


class LiveEffects(MockEffects):
    """MockEffects whose model calls go to LLMVP at a forced effort."""

    def __init__(self, client: InferenceEffect, level: int, **kw):
        super().__init__(**kw)
        self._client = client
        self._level = level
        self.live_calls: list[dict] = []

    async def run_inference(self, prompt, config_overrides=None, **kw):
        cfg = dict(config_overrides or {})
        asked = cfg.get("effort")
        cfg["effort"] = self._level
        t0 = time.time()
        res = await self._client.run_inference(prompt, cfg)
        self.live_calls.append(
            dict(
                prompt=prompt,
                code_effort=asked,
                sent=cfg,
                text=res.text,
                tokens=res.tokens_generated,
                reasoning_tokens=getattr(res, "reasoning_tokens", None),
                truncated=getattr(res, "truncated", None),
                error=res.error,
                secs=round(time.time() - t0, 1),
            )
        )
        return res


def _si(eff, context=None, params=None, flow="probe", step="probe") -> StepInput:
    return StepInput(
        context=context or {},
        params=params or {},
        meta=FlowMeta(flow_name=flow, step_id=step),
        effects=eff,
    )


def _diff(a: str, b: str, path: str) -> str:
    return "".join(
        difflib.unified_diff(
            a.splitlines(keepends=True), b.splitlines(keepends=True), f"a/{path}", f"b/{path}"
        )
    )


async def run_frame(sc, eff):
    ctx = dict(
        file_path=sc["path"],
        file_content=sc["content"],
        module_directive=sc["directive"],
        root_cause=sc["root_cause"],
        change_spec=sc["change_spec"],
    )
    prep = await action_prepare_frame(_si(eff, ctx, step="prepare_frame"))
    ctx.update(prep.context_updates)
    turn = await action_rewrite_frame_turn(_si(eff, ctx, step="rewrite_frame"))
    ctx.update(turn.context_updates)
    sp = await action_splice_frame(_si(eff, ctx, step="splice_frame"))
    final = sp.context_updates.get("file_content_updated", "")
    spliced = sp.result.get("status") == "success"
    compiles = False
    if spliced:
        try:
            ast.parse(final)
            compiles = True
        except SyntaxError:
            pass
    ok = bool(spliced and compiles and sc["check"](final))
    artifact = (
        _diff(sc["content"], final, sc["path"]) or "(no change)"
        if spliced
        else f"SPLICE FAILED ({sp.observations}); the model's frame was:\n{ctx.get('model_frame', '')}"
    )
    return dict(outcome=dict(spliced=spliced, compiles=compiles), correct=ok, artifact=artifact)


async def run_localize(sc, eff):
    out = await action_localize_fix_target(
        _si(
            eff,
            context={"symbol_table": _build_symbol_table(sc["path"], sc["content"])},
            params=dict(
                target_file_path=sc["path"],
                error_output=sc["evidence"],
                flow_directive=sc["directive"],
            ),
            step="localize",
        )
    )
    r, cu = out.result, out.context_updates or {}
    kind, names = sc["truth"]
    if kind == "module":
        ok = bool(r.get("localized_module_fix"))
    else:
        ok = bool(r.get("localized_symbol_in_ast")) and cu.get("localized_symbol") in names
    if r.get("localized_module_fix"):
        artifact = f"scope: module\nstatement: {cu.get('module_statement')}\nchange: {cu.get('localized_change_spec')}"
    elif r.get("localized_symbol_in_ast"):
        artifact = f"scope: symbol\ntarget: {cu.get('localized_symbol')}\nchange: {cu.get('localized_change_spec')}"
    else:
        artifact = "NO TARGET (falls through to the whole-file rewrite)"
    return dict(outcome=dict(result=r), correct=ok, artifact=artifact)


async def run_translate(sc, eff):
    out = await action_translate_data_ops_turn(
        _si(
            eff,
            params=dict(target_file_path=sc["path"], change_spec=sc["spec"], file_content=sc["content"]),
            step="translate_ops",
        )
    )
    patched = (out.context_updates or {}).get("data_patched_text")
    ready = bool(out.result.get("ops_ready"))
    ok = bool(ready and patched and sc["check"](patched))
    artifact = (
        _diff(sc["content"], patched, sc["path"])
        if ready and patched
        else f"DEFERRED to the whole-file rewrite: {out.observations}"
    )
    return dict(outcome=dict(ops_ready=ready, observations=out.observations), correct=ok, artifact=artifact)


async def run_goals(sc, eff):
    arch = ArchitectureState(
        run_command="python main.py",
        creation_order=[m[0] for m in sc["modules"]],
        modules=[ModuleSpec(file=f, responsibility=r) for f, r in sc["modules"]],
    )
    mission = MissionState(
        objective=sc["objective"],
        status="active",
        config=MissionConfig(working_directory="/tmp/x"),
        architecture=arch,
    )
    eff._mission = mission
    out = await action_derive_project_goals(
        _si(eff, context={"mission": mission, "architecture": arch}, step="derive_goals")
    )
    goals = (out.context_updates or {}).get("goals") or []
    # published as model_dump() dicts
    functional = [
        g.get("description", "")
        for g in goals
        if g.get("type") == "functional" and g.get("origin") == "design"
    ]
    artifact = (
        "\n".join(f"{i}. {d}" for i, d in enumerate(functional, 1))
        if functional
        else "NO GOALS PARSED"
    )
    return dict(outcome=dict(n_goals=len(functional)), correct=None, artifact=artifact)


CALLS = {
    "rewrite_frame_turn": (S.FRAME, run_frame),
    "localize_fix_target": (S.LOCALIZE, run_localize),
    "translate_data_ops_turn": (S.TRANSLATE, run_translate),
    "derive_project_goals": (S.GOALS, run_goals),
}


async def main(levels, samples, concurrency, endpoint, temp):
    client = InferenceEffect(endpoint=endpoint, model_default_temperature=temp)
    sem = asyncio.Semaphore(concurrency)
    done = {
        (r["call"], r["scenario"], r["level"], r["sample"])
        for r in (json.loads(x) for x in OUT.read_text().splitlines())
    } if OUT.exists() else set()

    async def one(call, sc, fn, level, sample):
        key = (call, sc["id"], level, sample)
        if key in done:
            return
        async with sem:
            eff = LiveEffects(client, level)
            t0 = time.time()
            try:
                res = await fn(sc, eff)
                err = None
            except Exception as e:  # noqa: BLE001 — a failed run is a result
                res, err = dict(outcome={}, correct=False, artifact=f"HARNESS ERROR: {e!r}"), repr(e)
            row = dict(
                call=call, scenario=sc["id"], level=level, sample=sample, error=err,
                secs=round(time.time() - t0, 1), **res,
                live_calls=[{k: v for k, v in c.items() if k != "prompt"} for c in eff.live_calls],
                prompt=eff.live_calls[0]["prompt"] if eff.live_calls else "",
            )  # fmt: skip
            with OUT.open("a") as fh:
                fh.write(json.dumps(row, default=str) + "\n")
            toks = sum(c.get("tokens") or 0 for c in eff.live_calls)
            print(
                f"{call:24s} {sc['id']:24s} L{level:<3d} s{sample} correct={row['correct']!s:5s} "
                f"tokens={toks:5d} {row['secs']:6.1f}s {err or ''}",
                flush=True,
            )

    jobs = [
        one(call, sc, fn, level, sample)
        for call, (scs, fn) in CALLS.items()
        for sc in scs
        for sample in range(samples)
        for level in levels
    ]
    await asyncio.gather(*jobs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="10,50,75,100")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--endpoint", default="http://localhost:8008/graphql")
    ap.add_argument("--temp", type=float, default=1.0, help="the model's default temperature (muse: 1.0)")
    a = ap.parse_args()
    asyncio.run(main([int(x) for x in a.levels.split(",")], a.samples, a.concurrency, a.endpoint, a.temp))
