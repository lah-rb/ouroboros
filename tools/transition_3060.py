#!/usr/bin/env python3
"""Move the 3060 box between OCR duty and repack duty, mission and all.

The box (192.168.1.76) serves ONE primary model in 12 GB: paddle for the OCR
lanes, or gemma-4-12b for the remote repack lane -- never both. Switching is a
fixed sequence that is easy to get wrong by hand (a stale pause event, an OCR
request asking a gemma box to load paddle, orphaned tool processes), so it lives
here (operator ruling 2026-10-01: schedule the swap; it falls late at night).

    tools/transition_3060.py to repack [--wait-ocr-drained] [--bench-triage]
    tools/transition_3060.py to ocr [--wait-repack-idle] [--triage-pass MODEL]
    tools/transition_3060.py to repack --quiet-local   (free this box's GPUs)
    tools/transition_3060.py to repack --wait-translate-drained --mac-reviews
        (2026-10-07: box -> gemma repacks; the Mac -> qwen3-next 256k reviews)

  repack:    box -> gemma-4-12b-3060; mission lanes: ocr OFF, repack_r1 ON
  ocr:       box -> paddle-ocr-vl-3060; mission lanes: ocr + ocr2 ON, repack OFF
  translate: box -> qwen3.5-9b-3060; mission lanes: ocr OFF, repack OFF,
             translate_b1 ON (beside the Mac's translate_r1)

--wait-ocr-drained polls until nothing is pending OCR (the agent's own
_extraction_pending) and no OCR tool runs for the open workspace.
--wait-translate-drained polls the translate drain's own selector until it finds
nothing owed twice running (the translate profile's box lane has run dry).
--wait-repack-idle polls the newest mission log until the repack lane has
logged REPACK_LANE_IDLE three rounds running (no pack owed, no missed window
owed that it may take), so the box returns to OCR when the lane runs dry.
--bench-triage runs dev/bench_triage_judge.py's gemma arm on the idle box
BETWEEN the swap and the repack lane's start (operator ruling: bench it in the
OCR -> packing transition); the mission's muse lanes keep running meanwhile.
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
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
WORKDIR = os.path.expanduser("~/corpora/ouroboros-spectra")
BOX = "http://192.168.1.76:8008/graphql"
#: The Mac (M1 Ultra): muse-glimmer-30b-mac for translation + table triage, or
#: the 256k qwen3-next for REVIEWS (operator, 2026-10-07). mac_role_env() reads
#: which one is loaded, so every start builds only the lanes it can serve.
MAC = "http://192.168.1.209:8008/graphql"
#: batched since 2026-10-11 (dev/caching/HYBRID.md): 8 seats in one context
MAC_REVIEW_MODEL = "qwen3-next-80b-a3-batched"
MAC_REVIEW_SEAT = 262144
#: the Mac's muse config: translate_r1 + table_triage_r1 (mac_role_env -> {})
MAC_MUSE_MODEL = "muse-glimmer-30b-mac"
MAC_MUSE_SEAT = 32768
PY = str(REPO / ".venv" / "bin" / "python")

COMMON_ENV = {
    "OUROBOROS_REMOTE_CURATE_LANES": "0",
    "OUROBOROS_FIGTEXT_FIGS": "12",
    "OUROBOROS_CURATE_PAPERS": "1",
    "OUROBOROS_SCRAPER_OVERLAP_PDFS": "4",
    "OUROBOROS_CURATE_SEAT_TOKENS": "131072",
    "OUROBOROS_REMOTE_TRANSLATE_LANES": "1",
    # Pre-OCR triage OFF on this fleet (operator ruling 2026-10-04). Its page
    # read is a whole-page paddle transcription, and paddle -- a region
    # recognizer -- is not a general reader; triage on the 3060 belongs to
    # gemma (or qwen3.5-9b, benched 2026-10-05), which only hold the box when
    # the OCR lanes are off. Every read on the box had been failing on a
    # wrong model name anyway, so off changes nothing in practice.
    "OUROBOROS_PREOCR_PAPERS": "0",
    # Table triage on the Mac's muse beside the local lanes (operator,
    # 2026-10-05). Built only when llmvp_domains routes table_triage_remote.
    "OUROBOROS_REMOTE_TABLE_TRIAGE_LANES": "1",
    # Both drains share muse's 4 vision streams, so each drain's share follows
    # its lane count, and a figtext lane reads one figure at a time. The
    # table-triage backlog CLEARED on 2026-10-07 (0 pending) and figure reading
    # is the critical path (2,634 figures owed + ~9,700 behind text-first
    # reviews). 4 figtext + 1 triage (18:03Z) lifted figures 230 -> 382/h but
    # STARVED triage: a lane is refused while the vision queue is non-empty
    # ("server queue depth 1"), and four figtext lanes keep it full -- 2.1
    # papers/h against ~7.6/h of new accepts with tables (~8 tables each), 16
    # papers / 12 held packs in 3 h. So 3 figtext + 2 triage (operator,
    # 2026-10-07 21Z): triage needs ~1.5 of the 4 streams (~64 tables/h), and
    # the Mac's table_triage_r1 joins once translation stops holding the Mac.
    "OUROBOROS_FIGTEXT_LANES": "3",
    "OUROBOROS_TABLE_TRIAGE_LANES": "2",
    # Recovery tier 0 tries 12 records' new leads per round, not 6 (operator,
    # 2026-10-09): 428 BenchChem leads at 6/round (and a 300 s pause after a
    # round that recovers nothing) ran ~24 records/h, ~18 h for the batch.
    "OUROBOROS_OA_NEW_LOCATIONS": "12",
}
#: Lanes switched off on EVERY profile, merged into each start's
#: DISABLE_LANES so a profile switch does not bring them back. Operator
#: rulings 2026-10-03: translate down to one lane during the curation finale
#: (curate lanes were refused seats while four translate lanes held them);
#: later the same day the LOCAL translate lane closed too -- the translation
#: tail (~1.1 M tokens) runs on the Mac's qwen3-next (translate_r1), and the
#: seat went to a third table_triage lane.
STANDING_OFF = ("translate", "translate2", "translate3", "translate4")

PROFILES = {
    "repack": {
        "model": "gemma-4-12b-3060",
        "env": {
            "OUROBOROS_DISABLE_LANES": "ocr",
            "OUROBOROS_REMOTE_REPACK_LANES": "1",
            "OUROBOROS_BOX_TRANSLATE_LANES": "0",
        },
    },
    "ocr": {
        "model": "paddle-ocr-vl-3060",
        "env": {
            "OUROBOROS_OCR_LANES": "2",
            "OUROBOROS_REMOTE_REPACK_LANES": "0",
            "OUROBOROS_BOX_TRANSLATE_LANES": "0",
        },
    },
    # TRANSLATE (operator, 2026-10-05): qwen3.5-9b-3060 beside the Mac's
    # qwen3-next -- benched on par (91 % vs 88 % pass, numeric 0.999) at 44
    # chunks/h single stream; 2 seats bought only +10 %. One lane on
    # llmvp_domains["translate_3060"] (seats 1). Needs the route in the
    # mission's llmvp_domains; without it the lane is never built.
    # BATCHED since 2026-10-11 (dev/caching/HYBRID.md): 4 seats in one context ran
    # 84.9 chunks/h on the same bench (qwen3.5-9b-3060-batched).
    "translate": {
        "model": "qwen3.5-9b-3060-batched",
        "env": {
            "OUROBOROS_DISABLE_LANES": "ocr",
            "OUROBOROS_REMOTE_REPACK_LANES": "0",
            "OUROBOROS_BOX_TRANSLATE_LANES": "1",
        },
    },
}


def log(msg: str) -> None:
    print(
        f"[{dt.datetime.now(dt.timezone.utc).strftime('%H:%M:%SZ')}] {msg}", flush=True
    )


def gql(query: str, timeout: float = 600, endpoint: str = BOX) -> dict:
    req = urllib.request.Request(
        endpoint,
        data=json.dumps({"query": query}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def box_active(endpoint: str = BOX) -> str:
    models = gql("{ models { name state } }", timeout=30, endpoint=endpoint)["data"][
        "models"
    ]
    return next((m["name"] for m in models if m["state"] == "active"), "")


def mac_role_env_for(active: str | None) -> dict:
    """The Mac's lane counts for the model it has LOADED: qwen3-next -> one
    remote curate lane (reviews; its 262k seat takes the documents no local
    seat can) and no translate / table-triage lanes (table triage needs muse's
    vision); muse -> the COMMON_ENV defaults; unreachable (None) -> no Mac
    lanes at all. Pure: tools/fleet.py derives every role from it."""
    if active is None:
        return {"OUROBOROS_REMOTE_CURATE_LANES": "0", "OUROBOROS_REMOTE_TRANSLATE_LANES": "0",
                "OUROBOROS_REMOTE_TABLE_TRIAGE_LANES": "0"}  # fmt: skip
    if active.startswith("qwen3-next"):
        return {"OUROBOROS_REMOTE_CURATE_LANES": "1", "OUROBOROS_REMOTE_TRANSLATE_LANES": "0",
                "OUROBOROS_REMOTE_TABLE_TRIAGE_LANES": "0"}  # fmt: skip
    return {}


def mac_role_env() -> dict:
    """mac_role_env_for the model the Mac has loaded right now."""
    try:
        active = box_active(MAC)
    except Exception as e:  # noqa: BLE001
        log(f"Mac unreachable ({e}); no Mac lanes")
        active = None
    return mac_role_env_for(active)


def fleet_mode() -> bool:
    """Does the mission run in fleet mode (a config.fleet block)?"""
    try:
        with open(
            os.path.join(WORKDIR, ".agent", "mission.json"), encoding="utf-8"
        ) as fh:
            return bool((json.load(fh).get("config") or {}).get("fleet"))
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


def write_fleet(*, union: bool, assign: list[str]) -> None:
    """While STOPPED: write the union fleet (union=True) and/or set
    assignments `drain:host:n` in the mission's fleet block."""
    import tools.fleet as fleet_tool

    path = os.path.join(WORKDIR, ".agent", "mission.json")
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh).get("config") or {}
    if union:
        fleet = fleet_tool.union_fleet(
            cfg.get("llmvp_domains") or {}, fleet_tool.live_models()
        )
    else:
        fleet = cfg.get("fleet") or {}
        if not fleet:
            raise RuntimeError(
                "--assign needs a mission in fleet mode (or --fleet-union)"
            )
    for spec in assign:
        drain, host, n = spec.split(":")
        fleet.setdefault("lanes", {}).setdefault(drain, {})[host] = int(n)
    fleet_tool._write(WORKDIR, fleet)
    log(f"fleet written ({'union' if union else 'updated'}; assign {assign or '-'})")


def sync_fleet_models() -> None:
    """FLEET MODE (symmetric lanes P2): record each host's LOADED model in the
    mission's fleet block, which decides the lanes (assignment x the model's
    drains). Legacy missions (no fleet block) are untouched. Stopped-only,
    atomic, with a backup -- the set_curate_remote mechanics."""
    path = os.path.join(WORKDIR, ".agent", "mission.json")
    with open(path, encoding="utf-8") as fh:
        m = json.load(fh)
    fleet = (m.get("config") or {}).get("fleet") or {}
    if not fleet:
        return
    if loop_pids():
        raise RuntimeError("mission is running; stop it before editing mission.json")
    changed = []
    for host, endpoint in (("mac", MAC), ("box", BOX)):
        h = (fleet.get("hosts") or {}).get(host)
        if not h:
            continue
        try:
            live = box_active(endpoint)
        except Exception as e:  # noqa: BLE001 -- keep the declared model; lanes hold
            log(f"fleet: {host} unreachable ({e}); declared model kept")
            continue
        if live and live != h.get("model"):
            if live not in (h.get("models") or {}):
                log(
                    f"fleet: {host} runs {live}, which its catalog does not list -- that host idles"
                )
            changed.append(f"{host}: {h.get('model')} -> {live}")
            h["model"] = live
    if not changed:
        return
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    shutil.copy2(path, f"{path}.bak-{stamp}")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(m, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    log(f"fleet host models: {'; '.join(changed)}; backup .bak-{stamp}")


def swap_mac(model: str) -> bool:
    """swapModel on the Mac, then a canary (a fresh server reports no capacity
    until its first request)."""
    if box_active(MAC) != model:
        log(f"Mac swapModel -> {model}")
        try:
            res = gql(
                f'mutation {{ swapModel(name: "{model}", drainS: 600) {{ ok name previous rolledBack error }} }}',
                timeout=1800, endpoint=MAC,
            )  # fmt: skip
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
            timeout=600, endpoint=MAC,
        )  # fmt: skip
    except Exception as e:  # noqa: BLE001
        log(f"Mac canary failed: {e}")
        return False
    log(
        f"Mac canary: {((res.get('data') or {}).get('completion') or {}).get('text')!r}"
    )
    return not res.get("errors")


def set_curate_remote(model: str, seat_tokens: int) -> None:
    """Point llmvp_domains["curate_remote"] (the Mac's curate AND translate
    lanes) at `model`. mission.json is the canonical read path (the Loro journal
    re-bootstraps from it), so this runs only while the mission is STOPPED,
    atomically, with a backup (dev/set_ocr_domain.py's mechanics)."""
    if loop_pids():
        raise RuntimeError("mission is running; stop it before editing mission.json")
    path = os.path.join(WORKDIR, ".agent", "mission.json")
    with open(path, encoding="utf-8") as fh:
        m = json.load(fh)
    dom = m.setdefault("config", {}).setdefault("llmvp_domains", {})
    dom["curate_remote"] = {**dom.get("curate_remote", {}), "model": model,
                            "seat_tokens": seat_tokens, "seats": 1}  # fmt: skip
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    shutil.copy2(path, f"{path}.bak-{stamp}")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(m, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    log(f"curate_remote -> {model} (seat {seat_tokens}); backup .bak-{stamp}")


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


def stop_mission() -> None:
    log("pausing the mission")
    mission("pause")
    for _ in range(40):
        if "Status: paused" in mission("status"):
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


#: Lane resources that live on THIS machine's GPUs (muse's text seats and
#: vision contexts, a local paddle). --quiet-local switches every such lane
#: off, so the box's GPUs can be freed for a test while the 3060 and the
#: network lanes keep working.
LOCAL_RESOURCES = frozenset({"text_seat", "vision_ctx", "paddle"})


def local_lane_names() -> list[str]:
    from agent.scheduler.worker_pool import _all_scraper_lanes

    return sorted(
        {ln.name for ln in _all_scraper_lanes(None) if ln.resource in LOCAL_RESOURCES}
    )


def mission_env(profile: str) -> dict:
    """The start's environment, LATER LAYERS WINNING: the shell, COMMON_ENV,
    the profile, then the Mac's role (it overrides COMMON_ENV's remote lane
    counts by design -- dict(**a, **b) raised on exactly that overlap and
    left the mission down after a transition, 2026-10-07 22:02Z)."""
    env = {**os.environ, **COMMON_ENV, **PROFILES[profile]["env"], **mac_role_env()}
    for k in ("OUROBOROS_DISABLE_LANES", "OUROBOROS_OCR_LANES"):
        if k not in PROFILES[profile]["env"]:
            env.pop(k, None)
    return env


def start_mission(
    profile: str, *, repack_lanes: str | None = None, quiet_local: bool = False
) -> str:
    env = mission_env(profile)
    if repack_lanes is not None:
        env["OUROBOROS_REMOTE_REPACK_LANES"] = repack_lanes
    if fleet_mode():
        # FLEET MODE: lanes are the fleet's (and its balancer's) to decide --
        # a profile's disables and STANDING_OFF would silently veto what the
        # fleet assigns (local translate, box OCR; 2026-10-08). Only the
        # operator's own shell value stays: the emergency switch.
        off = {x for x in os.environ.get("OUROBOROS_DISABLE_LANES", "").split(",") if x}
    else:
        off = {x for x in env.get("OUROBOROS_DISABLE_LANES", "").split(",") if x}
        off |= set(STANDING_OFF)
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
    log(
        f"mission started on profile {profile} (repack lanes {env['OUROBOROS_REMOTE_REPACK_LANES']}) -> {logf}"
    )
    return logf


async def ocr_pending() -> int:
    from agent.actions.extraction_actions import _extraction_pending
    from agent.actions.scholarly_actions import read_databank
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
    from agent.actions.scholarly_actions import read_databank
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
    from agent.actions.scholarly_actions import read_databank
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


def wait_reviewed(keys: list[str], poll_s: int = 300, max_h: float = 8.0) -> None:
    """Until every key has a verdict or is parked (nothing left for the Mac's
    review seat), or `max_h` hours pass (a review stuck in fault backoff must
    not hold the Mac forever)."""
    deadline = time.time() + max_h * 3600
    while True:
        st = reviewed(keys)
        log(
            "reviews: " + ", ".join(f"{k[:40]}={v or 'pending'}" for k, v in st.items())
        )
        if all(st.values()):
            return
        if time.time() > deadline:
            log(
                f"wait-reviewed: {max_h} h passed with reviews still pending -- proceeding"
            )
            return
        time.sleep(poll_s)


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
            f'mutation {{ swapModel(name: "{model}", drainS: 600) {{ ok name previous rolledBack error }} }}',
            timeout=1200,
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
    ap.add_argument("--bench-triage", action="store_true")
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
        "--fleet-union",
        action="store_true",
        help="switch the mission to FLEET mode while it is stopped: write the union "
        "fleet (tools/fleet.py derive --union) before the swaps",
    )
    ap.add_argument(
        "--assign",
        action="append",
        default=[],
        metavar="DRAIN:HOST:N",
        help="with --fleet-union (or a mission already in fleet mode): set one "
        "assignment, e.g. figtext:mac:1 (repeatable)",
    )
    ap.add_argument(
        "--quiet-local",
        action="store_true",
        help="run no lane on this machine's GPUs (free them for a test)",
    )
    a = ap.parse_args()
    target = PROFILES[a.profile]
    back = "ocr" if a.profile in ("repack", "translate") else "repack"
    if a.wait_ocr_drained:
        wait_ocr_drained()
    if a.wait_repack_idle:
        wait_repack_idle()
    if a.wait_translate_drained:
        wait_translate_drained()
    if a.wait_reviewed:
        wait_reviewed(a.wait_reviewed)
    if fleet_mode() and not (
        a.triage_pass or a.bench_triage or a.quiet_local or a.fleet_union
    ):
        # FLEET MODE (symmetric lanes P6): no stop, no restart. The host
        # models and assignments go to the running mission as live fleet
        # changes; its supervisor drains each host's lanes, swaps the model
        # and rebuilds the lanes the new model serves.
        queue_fleet_changes(target["model"], a)
        log("transition queued live (fleet mode): no restart")
        return 0
    stop_mission()
    if a.fleet_union or a.assign:
        write_fleet(union=a.fleet_union, assign=a.assign)
    if a.triage_pass and a.profile == "ocr":
        triage_pass(a.triage_pass)
    if not swap_box(target["model"]):
        log(f"SWAP FAILED -- restarting the mission on '{back}' as it was")
        start_mission(back)
        return 2
    if a.mac_reviews:
        # the Mac follows (operator, 2026-10-07): with translation dry, its muse
        # lanes idle, so it reviews on the 256k qwen3-next -- the documents no
        # local 131k seat can take go to it first (select_curate_paper). A
        # failed swap leaves the route alone; mac_role_env() then builds the
        # lanes the Mac's actual model can serve.
        if swap_mac(MAC_REVIEW_MODEL):
            set_curate_remote(MAC_REVIEW_MODEL, MAC_REVIEW_SEAT)
        else:
            log("Mac swap FAILED -- route unchanged; Mac lanes follow its loaded model")
    elif a.mac_muse:
        # back to muse (operator, 2026-10-07): once the oversize reviews are
        # in, the Mac returns to translation + table triage
        if swap_mac(MAC_MUSE_MODEL):
            set_curate_remote(MAC_MUSE_MODEL, MAC_MUSE_SEAT)
        else:
            log("Mac swap FAILED -- route unchanged; Mac lanes follow its loaded model")
    if a.bench_triage and a.profile == "repack":
        start_mission("repack", repack_lanes="0")
        log("running the triage bench's gemma arm on the idle box")
        rc = subprocess.run(
            [PY, "-u", "dev/bench_triage_judge.py", "run", "gemma"],
            cwd=REPO,
            timeout=3 * 3600,
        ).returncode
        log(f"triage bench gemma arm done (rc {rc})")
        subprocess.run([PY, "dev/bench_triage_judge.py", "report"], cwd=REPO)
        stop_mission()
    sync_fleet_models()
    start_mission(a.profile, quiet_local=a.quiet_local)
    log("transition complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
