#!/usr/bin/env python3
"""Move the 3060 box between OCR duty and repack duty, mission and all.

The box (192.168.1.76) serves ONE primary model in 12 GB: paddle for the OCR
lanes, or gemma-4-12b for the remote repack lane -- never both. Switching is a
fixed sequence that is easy to get wrong by hand (a stale pause event, an OCR
request asking a gemma box to load paddle, orphaned tool processes), so it lives
here (operator ruling 2026-10-01: schedule the swap; it falls late at night).

    tools/transition_3060.py to repack [--wait-ocr-drained]
    tools/transition_3060.py to ocr [--wait-repack-idle] [--triage-pass MODEL]
    tools/transition_3060.py to repack --quiet-local   (free this box's GPUs)
    tools/transition_3060.py to repack --wait-translate-drained --mac-reviews
        (2026-10-07: box -> gemma repacks; the Mac -> qwen3-next 256k reviews)

  repack:    box -> gemma-4-12b-3060
  ocr:       box -> paddle-ocr-vl-3060
  translate: box -> qwen3.5-9b-3060-batched

The mission's fleet block (config.fleet, tools/fleet.py) decides the lanes: each
host runs the drains its loaded model serves. A transition therefore queues live
fleet changes (the box's model, the Mac's, any --assign) to the RUNNING mission,
whose supervisor drains the host's lanes, swaps the model and rebuilds them.
Only --triage-pass and --quiet-local stop the mission, swap the box themselves,
record the loaded models in the fleet block and start it again.

--wait-ocr-drained polls until nothing is pending OCR (the agent's own
_extraction_pending) and no OCR tool runs for the open workspace.
--wait-translate-drained polls the translate drain's own selector until it finds
nothing owed twice running (the translate profile's box lane has run dry).
--wait-repack-idle polls the newest mission log until the repack lane has
logged REPACK_LANE_IDLE three rounds running (no pack owed, no missed window
owed that it may take), so the box returns to OCR when the lane runs dry.
--triage-pass MODEL (to ocr) judges every paper waiting for OCR from its page-one
image on the box's VL model (tools/triage_pass.py) while the mission is stopped,
before the box swaps to paddle (operator ruling 2026-10-04: triage on the 3060 is
gemma's or qwen3.5-9b's, never paddle's). A failed swap or pass is logged and
the transition carries on to OCR.

The box is driven over its GraphQL API (swapModel), so no SSH is needed; a
swap persists the box's active_config.txt, so a reboot agrees with it. If the
swap fails, the mission is restarted on the profile it came from.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from agent.effects.inference import MODELS_QUERY, SWAP_MODEL_MUTATION  # noqa: E402
from agent.persistence.manager import mission_path  # noqa: E402
from tools.corpus import DEFAULT_CORPUS  # noqa: E402

WORKDIR = str(DEFAULT_CORPUS)
#: The box's and the Mac's GraphQL endpoints when the mission's fleet block names
#: none (it names them: config.fleet.hosts.<host>.endpoint, read by host()).
BOX = "http://192.168.1.76:8008/graphql"
#: The Mac (M1 Ultra): muse-glimmer-30b-mac for translation + table triage, or
#: the 256k qwen3-next for REVIEWS (operator, 2026-10-07).
MAC = "http://192.168.1.209:8008/graphql"
#: batched since 2026-10-11 (dev/caching/HYBRID.md): 8 seats in one context
MAC_REVIEW_MODEL = "qwen3-next-80b-a3-batched"
#: the Mac's muse config: translate + table triage
MAC_MUSE_MODEL = "muse-glimmer-30b-mac"
PY = str(REPO / ".venv" / "bin" / "python")

#: The mission config the corpus runs (its `knobs:` block holds the run's
#: knobs: agent/knobs.py).
MISSION_CONFIG = "spectra_scrape"

#: The box's model in each profile.
PROFILES = {
    "repack": "gemma-4-12b-3060",
    "ocr": "paddle-ocr-vl-3060",
    # TRANSLATE (operator, 2026-10-05): qwen3.5-9b-3060 beside the Mac's
    # qwen3-next -- benched on par (91 % vs 88 % pass, numeric 0.999) at 44
    # chunks/h single stream; 2 seats bought only +10 %. BATCHED since
    # 2026-10-11 (dev/caching/HYBRID.md): 4 seats in one context ran 84.9
    # chunks/h on the same bench (qwen3.5-9b-3060-batched).
    "translate": "qwen3.5-9b-3060-batched",
}


def log(msg: str) -> None:
    print(
        f"[{dt.datetime.now(dt.timezone.utc).strftime('%H:%M:%SZ')}] {msg}", flush=True
    )


def host(name: str) -> str:
    """The GraphQL endpoint of the fleet host `name` ("box" or "mac")."""
    import tools.fleet as fleet_tool

    return fleet_tool.host_endpoint(WORKDIR, name, {"box": BOX, "mac": MAC}[name])


def gql(
    query: str, timeout: float = 600, endpoint: str = "", variables: dict | None = None
) -> dict:
    """One GraphQL request to `endpoint` (default: the box); the response envelope."""
    from agent.effects.inference import graphql_sync

    return graphql_sync(endpoint or host("box"), query, variables, timeout)


def box_active(endpoint: str = "") -> str:
    models = gql(MODELS_QUERY, timeout=30, endpoint=endpoint)["data"]["models"]
    return next((m["name"] for m in models if m["state"] == "active"), "")


def fleet_mode() -> bool:
    """Does the mission carry a fleet block (config.fleet)? Without one it runs
    no lanes (agent/scheduler/fleet.py NO_FLEET_MESSAGE)."""
    import tools.fleet as fleet_tool

    try:
        return bool((fleet_tool.load(WORKDIR).get("config") or {}).get("fleet"))
    except (OSError, ValueError):
        return False


def queue_fleet_changes(box_model: str, a) -> None:
    """The transition as live fleet changes: the box's profile model, the
    Mac's role, and any --assign, each validated by the mission CLI."""
    changes = [("set-model", "box", box_model)]
    if a.mac_reviews:
        changes.append(("set-model", "mac", MAC_REVIEW_MODEL))
    elif getattr(a, "mac_muse", False):
        changes.append(("set-model", "mac", MAC_MUSE_MODEL))
    for spec in a.assign:
        drain, host, n = spec.split(":")
        changes.append(("assign", drain, host, n))
    for change in changes:
        out = mission("fleet", *change)
        log(
            f"fleet {' '.join(change)}: {out.strip().splitlines()[-1] if out.strip() else '?'}"
        )


def write_fleet(assign: list[str]) -> None:
    """While STOPPED: set assignments `drain:host:n` in the mission's fleet block."""
    import tools.fleet as fleet_tool

    def mutate(m: dict) -> str:
        fleet = (m.get("config") or {}).get("fleet") or {}
        for spec in assign:
            drain, host, n = spec.split(":")
            fleet.setdefault("lanes", {}).setdefault(drain, {})[host] = int(n)
        errs = fleet_tool.F.validate(fleet)
        if errs:
            raise RuntimeError("invalid fleet: " + "; ".join(errs))
        return f"assign {', '.join(assign)}"

    log(f"fleet {fleet_tool.edit_mission_config(WORKDIR, mutate)}")


def sync_fleet_models() -> None:
    """Record each host's LOADED model in the mission's fleet block, which
    decides the lanes (assignment x the model's drains). A mission without a
    fleet block is untouched. Stopped-only, atomic, with a backup."""
    import tools.fleet as fleet_tool

    if not (fleet_tool.load(WORKDIR).get("config") or {}).get("fleet"):
        return

    def mutate(m: dict) -> str | None:
        fleet = m["config"]["fleet"]
        changed = []
        for name in ("mac", "box"):
            h = (fleet.get("hosts") or {}).get(name)
            if not h:
                continue
            try:
                live = box_active(host(name))
            except Exception as e:  # noqa: BLE001 -- the declared model stays
                log(f"fleet: {name} unreachable ({e}); declared model kept")
                continue
            if live and live != h.get("model"):
                if live not in (h.get("models") or {}):
                    log(
                        f"fleet: {name} runs {live}, which its catalog does not list -- that host idles"
                    )
                changed.append(f"{name}: {h.get('model')} -> {live}")
                h["model"] = live
        return f"host models: {'; '.join(changed)}" if changed else None

    done = fleet_tool.edit_mission_config(WORKDIR, mutate)
    if done:
        log(f"fleet {done}")


def swap_mac(model: str) -> bool:
    """swapModel on the Mac, then a canary (a fresh server reports no capacity
    until its first request)."""
    mac = host("mac")
    if box_active(mac) != model:
        log(f"Mac swapModel -> {model}")
        try:
            res = gql(
                SWAP_MODEL_MUTATION,
                timeout=1800,
                endpoint=mac,
                variables={"name": model, "drainS": 600},
            )
        except Exception as e:  # noqa: BLE001
            log(f"Mac swap failed: {e}")
            return False
        out = (res.get("data") or {}).get("swapModel") or {}
        log(f"Mac swap result: {out}")
        if not out.get("ok"):
            return False
    try:
        res = gql(
            'query { completion(request: {prompt: "Reply with the word ready.", '
            f'maxTokens: 64, model: "{model}"}}) {{ text }} }}',
            timeout=600, endpoint=mac,
        )  # fmt: skip
    except Exception as e:  # noqa: BLE001
        log(f"Mac canary failed: {e}")
        return False
    log(
        f"Mac canary: {((res.get('data') or {}).get('completion') or {}).get('text')!r}"
    )
    return not res.get("errors")


def mission(*args: str) -> str:
    out = subprocess.run(
        [PY, "ouroboros.py", "mission", *args, "--working-dir", WORKDIR],
        cwd=REPO, capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    return out.stdout + out.stderr


def _pids(match) -> list[int]:
    out = subprocess.run(
        ["ps", "-eo", "pid=,comm=,args="], capture_output=True, text=True
    ).stdout
    pids = []
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if (
            len(parts) == 3
            and match(parts[1], parts[2])
            and int(parts[0]) != os.getpid()
        ):
            pids.append(int(parts[0]))
    return pids


def loop_pids() -> list[int]:
    return _pids(
        lambda comm, args: comm == "python"
        and "ouroboros.py start" in args
        and WORKDIR in args
    )


def open_workspace_tools() -> list[int]:
    """The mission's tool subprocesses -- never the closed shelf's."""
    return _pids(
        lambda comm, args: ("fig_review.py" in args or "extract_batch.py" in args)
        and "ouroboros-closed" not in args
    )


def mission_status() -> str:
    """The mission's status, from its state file (mission.json, the read path);
    "" when it cannot be read."""
    try:
        with open(mission_path(WORKDIR), encoding="utf-8") as fh:
            return str(json.load(fh).get("status") or "")
    except (OSError, ValueError, AttributeError):
        return ""


def stop_mission() -> None:
    log("pausing the mission")
    mission("pause")
    for _ in range(40):
        if mission_status() == "paused":
            break
        time.sleep(15)
    for pid in loop_pids():
        log(f"SIGTERM loop {pid}")
        os.kill(pid, signal.SIGTERM)
    for _ in range(60):
        if not loop_pids():
            break
        time.sleep(2)
    tools = open_workspace_tools()
    if tools:
        log(f"stopping orphaned tools {tools}")
        for pid in tools:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        time.sleep(3)


def local_lane_names() -> list[str]:
    """The fleet's lanes on THIS machine's GPUs (muse's text seats and vision
    contexts, a local paddle). --quiet-local switches every such lane off, so
    the box's GPUs can be freed for a test while the 3060 and the network
    lanes keep working."""
    import tools.fleet as fleet_tool
    from agent.paths import DEFAULT_LLMVP_ENDPOINT

    fleet = (fleet_tool.load(WORKDIR).get("config") or {}).get("fleet") or {}
    plan = fleet_tool.F.desired_lanes(fleet, local_endpoint=DEFAULT_LLMVP_ENDPOINT)
    return sorted({ln.name for ln in plan.lanes if ln.host == fleet_tool.F.LOCAL})


def mission_knob_env() -> dict[str, str]:
    """The mission config's knobs as environment variables, for every start this
    tool makes: a mission created before its config carried them runs them
    too (the mission's own config.knobs, when set, wins over the environment)."""
    from agent.knobs import env_values
    from agent.mission_config import load_mission_config

    return env_values(load_mission_config(MISSION_CONFIG).knobs)


def start_mission(profile: str, *, quiet_local: bool = False) -> str:
    from agent.scheduler.fleet import disabled_lanes

    env = {**os.environ, **mission_knob_env()}
    # Lanes are the fleet's (and its balancer's) to decide; a disable here
    # would silently veto what the fleet assigns (local translate, box OCR;
    # 2026-10-08). Only the operator's own shell value passes: the emergency
    # switch.
    off = disabled_lanes(os.environ)
    if quiet_local:
        off |= set(local_lane_names())
        log(f"local GPU lanes off: {','.join(sorted(off))}")
    env["OUROBOROS_DISABLE_LANES"] = ",".join(sorted(off))
    mission("resume")
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    logf = os.path.expanduser(f"~/tmp/run_{profile}_{stamp}.log")
    subprocess.Popen(
        [PY, "-u", "ouroboros.py", "start", "--working-dir", WORKDIR],
        cwd=REPO, env=env, stdout=open(logf, "w"), stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, start_new_session=True,
    )  # fmt: skip
    log(f"mission started on profile {profile} -> {logf}")
    return logf


async def ocr_pending() -> int:
    from agent.actions.extraction_actions import _extraction_pending
    from agent.databank import read_databank
    from agent.effects.local import LocalEffects

    bank = await read_databank(LocalEffects(WORKDIR))
    return sum(1 for r in bank.values() if _extraction_pending(r))


def wait_ocr_drained(poll_s: int = 300) -> None:
    quiet = 0
    while True:
        n = asyncio.run(ocr_pending())
        busy = [p for p in open_workspace_tools() if p]
        ocr_busy = any("extract_batch.py" in a for a in _cmdlines(busy))
        quiet = quiet + 1 if (n == 0 and not ocr_busy) else 0
        log(f"OCR pending {n}, OCR tool running {ocr_busy} (quiet polls {quiet}/2)")
        if quiet >= 2:
            return
        time.sleep(poll_s)


async def translate_owed() -> str:
    """The paper the translate drain would pick next, or "" when none is owed
    (no armed patch, no accepted lingual paper waiting) -- the drain's own
    selector, so this agrees with the lanes by construction."""
    from agent.databank import read_databank
    from agent.actions.translation_actions import select_translation_paper
    from agent.effects.local import LocalEffects

    bank = await read_databank(LocalEffects(WORKDIR))
    return select_translation_paper(bank) or ""


def wait_translate_drained(poll_s: int = 300) -> None:
    """Until the translate selector finds nothing twice running. A patch in
    flight stays armed (retranslate) until it books or ends, so an empty
    selector means the box's lane has nothing left to take."""
    quiet = 0
    while True:
        nxt = asyncio.run(translate_owed())
        quiet = quiet + 1 if not nxt else 0
        log(f"translate owed next: {nxt[:60] or '-'} (quiet polls {quiet}/2)")
        if quiet >= 2:
            return
        time.sleep(poll_s)


def reviewed(keys: list[str]) -> dict[str, str]:
    """Each key's state for --wait-reviewed: a verdict, a park, or ''."""
    from agent.databank import read_databank
    from agent.effects.local import LocalEffects

    db = asyncio.run(read_databank(LocalEffects(WORKDIR)))
    out = {}
    for k in keys:
        r = db.get(k) or {}
        if r.get("review_status") in ("accepted", "denied", "review_failed"):
            out[k] = r["review_status"]
        elif r.get("extraction_status") == "curate_oversize":
            out[k] = "parked"
        elif not r:
            out[k] = "missing"
        else:
            out[k] = ""
    return out


def wait_reviewed(
    keys: list[str],
    poll_s: int = 300,
    max_h: float = 8.0,
    *,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Until every key has a verdict or is parked (nothing left for the Mac's
    review seat), or `max_h` hours pass (a review stuck in fault backoff must
    not hold the Mac forever). `clock` and `sleep` are the wall clock and the
    wait between polls."""
    deadline = clock() + max_h * 3600
    while True:
        st = reviewed(keys)
        log(
            "reviews: " + ", ".join(f"{k[:40]}={v or 'pending'}" for k, v in st.items())
        )
        if all(st.values()):
            return
        if clock() > deadline:
            log(
                f"wait-reviewed: {max_h} h passed with reviews still pending -- proceeding"
            )
            return
        sleep(poll_s)


def wait_repack_idle(poll_s: int = 600, rounds: int = 3) -> None:
    from agent.actions.curation_actions import REPACK_LANE_IDLE

    while True:
        logs = sorted(Path(os.path.expanduser("~/tmp")).glob("run_repack_*.log"))
        tail: list[str] = []
        if logs:
            lines = logs[-1].read_text(errors="replace").splitlines()
            tail = [ln for ln in lines if "repack lane" in ln or "window repair" in ln]
        idle = 0
        for ln in reversed(tail):
            if REPACK_LANE_IDLE not in ln:
                break
            idle += 1
        log(f"repack lane idle rounds in a row: {idle}/{rounds}")
        if idle >= rounds:
            return
        time.sleep(poll_s)


def _cmdlines(pids: list[int]) -> list[str]:
    out = []
    for p in pids:
        try:
            out.append(
                Path(f"/proc/{p}/cmdline").read_bytes().replace(b"\0", b" ").decode()
            )
        except OSError:
            pass
    return out


def swap_box(model: str) -> bool:
    if box_active() == model:
        log(f"box already serves {model}")
        return True
    log(f"swapModel -> {model}")
    try:
        # drainS 600: a gemma/muse vision read can decode for ~7 minutes; a
        # swap that outlives its drain is REFUSED (nothing torn down) rather
        # than torn down under the live decode, which SIGSEGV'd the box.
        res = gql(
            SWAP_MODEL_MUTATION, timeout=1200, variables={"name": model, "drainS": 600}
        )
    except Exception as e:  # noqa: BLE001
        log(f"swap request failed: {e}")
        return False
    out = (res.get("data") or {}).get("swapModel") or {}
    log(f"swap result: {out or res.get('errors')}")
    time.sleep(5)
    active = box_active()
    log(f"box active model now: {active}")
    return bool(out.get("ok")) and active == model


def canary(model: str) -> bool:
    """A freshly swapped LLMVP reports no capacity until its first request
    (the idle-server deadlock); one short completion also proves it serves."""
    q = (
        'query { completion(request: {prompt: "Reply with the word ready.", '
        f'maxTokens: 400, model: "{model}"}}) {{ text }} }}'
    )
    try:
        res = gql(q, timeout=300)
    except Exception as e:  # noqa: BLE001
        log(f"canary {model}: {e}")
        return False
    text = ((res.get("data") or {}).get("completion") or {}).get("text")
    log(f"canary {model}: {str(text)[:60]!r} errors={res.get('errors')}")
    return text is not None and not res.get("errors")


#: Wall-clock cap on a transition's triage pass: page one takes seconds, and
#: a slow pass must not hold OCR back for long.
TRIAGE_PASS_MINUTES = 90


def triage_pass(model: str) -> None:
    """Swap the box to `model` and judge the papers waiting for OCR. The
    mission must be stopped (the pass rewrites whole sidecar records)."""
    if not (swap_box(model) and canary(model)):
        log(f"triage pass SKIPPED: the box did not come up on {model}")
        return
    log(f"triage pass on {model} (cap {TRIAGE_PASS_MINUTES} min)")
    try:
        rc = subprocess.run(
            [PY, "-u", "tools/triage_pass.py", "--model", model,
             "--max-minutes", str(TRIAGE_PASS_MINUTES)],
            cwd=REPO, timeout=(TRIAGE_PASS_MINUTES + 15) * 60,
        ).returncode  # fmt: skip
    except subprocess.TimeoutExpired:
        rc = -9
    log(f"triage pass done (rc {rc})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("to", choices=("to",))
    ap.add_argument("profile", choices=tuple(PROFILES))
    ap.add_argument("--wait-ocr-drained", action="store_true")
    ap.add_argument("--wait-repack-idle", action="store_true")
    ap.add_argument(
        "--wait-translate-drained",
        action="store_true",
        help="wait until no translation or patch is owed (the box's translate lane is idle)",
    )
    ap.add_argument(
        "--triage-pass",
        metavar="MODEL",
        default="",
        help="to ocr: judge the OCR queue's page ones on this box VL model first",
    )
    ap.add_argument(
        "--mac-reviews",
        action="store_true",
        help=f"also swap the Mac to {MAC_REVIEW_MODEL} for reviews (curate_remote, 262k seat)",
    )
    ap.add_argument(
        "--mac-muse",
        action="store_true",
        help=f"also swap the Mac back to {MAC_MUSE_MODEL} (translate_r1 + table_triage_r1)",
    )
    ap.add_argument(
        "--wait-reviewed",
        nargs="+",
        metavar="KEY",
        default=[],
        help="wait until these papers have a verdict (or are parked) before switching",
    )
    ap.add_argument(
        "--assign",
        action="append",
        default=[],
        metavar="DRAIN:HOST:N",
        help="set one fleet assignment, e.g. figtext:mac:1 (repeatable)",
    )
    ap.add_argument(
        "--quiet-local",
        action="store_true",
        help="run no lane on this machine's GPUs (free them for a test)",
    )
    a = ap.parse_args()
    box_model = PROFILES[a.profile]
    back = "ocr" if a.profile in ("repack", "translate") else "repack"
    if not fleet_mode():
        from agent.scheduler.fleet import NO_FLEET_MESSAGE

        log(NO_FLEET_MESSAGE)
        return 2
    if a.wait_ocr_drained:
        wait_ocr_drained()
    if a.wait_repack_idle:
        wait_repack_idle()
    if a.wait_translate_drained:
        wait_translate_drained()
    if a.wait_reviewed:
        wait_reviewed(a.wait_reviewed)
    if not (a.triage_pass or a.quiet_local):
        # No stop, no restart (symmetric lanes P6): the host models and
        # assignments go to the running mission as live fleet changes; its
        # supervisor drains each host's lanes, swaps the model and rebuilds
        # the lanes the new model serves.
        queue_fleet_changes(box_model, a)
        log("transition queued live (fleet mode): no restart")
        return 0
    stop_mission()
    if a.assign:
        write_fleet(a.assign)
    if a.triage_pass and a.profile == "ocr":
        triage_pass(a.triage_pass)
    if not swap_box(box_model):
        log(f"SWAP FAILED -- restarting the mission on '{back}' as it was")
        start_mission(back)
        return 2
    # the Mac follows (operator, 2026-10-07): with translation dry, its muse
    # lanes idle, so it reviews on the 256k qwen3-next -- the documents no
    # local 131k seat can take go to it first (select_curate_paper); once the
    # oversize reviews are in it returns to muse. Its lanes follow the model it
    # has loaded, which sync_fleet_models records.
    mac_model = (
        MAC_REVIEW_MODEL if a.mac_reviews else MAC_MUSE_MODEL if a.mac_muse else ""
    )
    if mac_model and not swap_mac(mac_model):
        log("Mac swap FAILED -- its lanes follow the model it still serves")
    sync_fleet_models()
    start_mission(a.profile, quiet_local=a.quiet_local)
    log("transition complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
