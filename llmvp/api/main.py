#!/usr/bin/env python3
"""
Main Entry Point for LLMvp Server

Starts the GraphQL API server with optional OpenAI compatibility shim.
The REST API is available when app.openai_shim: true is set in config.
GraphQL is the standard interaction method for this project.

Handles background process management and server startup.
"""

import argparse
import contextlib
import json
import logging
import os
import signal
import subprocess
import sys
from typing import Optional
import time
import urllib.error
import urllib.request

import psutil

# Local imports
from core.config import (
    NoActiveConfig,
    active_config_path,
    get_config,
    init_config,
    refused,
)

# Constants for background process management
PID_FILE = "/tmp/llmvp.pid"


class ServerExitedAtStartup(RuntimeError):
    """The background server process ended before it became ready."""

    def __init__(self, returncode: int):
        super().__init__(f"the server process exited with code {returncode}")
        self.returncode = returncode


def _wait_until_ready(host: str, port: int, timeout: int = 120, proc=None) -> dict:
    """Poll the GraphQL health endpoint until the server reports "ok" (the
    backend sets it once its warmup is done). Returns {"status", "pool_size"}
    (pool_size: the seats).

    ``proc``: the server's process. A server that has exited will never
    answer, so the wait ends at once (a refused config or a missing persona
    file used to be waited on for the whole timeout).

    Raises:
        ServerExitedAtStartup: the process ended before it was ready
        TimeoutError: If the server is not ready within ``timeout`` seconds
    """
    url = f"http://{host}:{port}/graphql"
    data = json.dumps({"query": "{ health { status poolSize } }"}).encode("utf-8")

    start_time = time.time()
    last_error = None

    while time.time() - start_time < timeout:
        if proc is not None and proc.poll() is not None:
            raise ServerExitedAtStartup(proc.returncode)
        try:
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as response:
                result = json.loads(response.read().decode("utf-8"))

                health = (result.get("data") or {}).get("health")
                if health and health.get("status") == "ok":
                    return {"status": "ok", "pool_size": health.get("poolSize", 0)}

        except urllib.error.HTTPError as e:
            # Server is up but might be initializing
            last_error = f"HTTP {e.code}"
        except urllib.error.URLError as e:
            # Server not yet accepting connections
            last_error = str(e.reason)
        except Exception as e:
            last_error = str(e)

        time.sleep(0.5)

    raise TimeoutError(
        f"Server did not become ready within {timeout}s. Last error: {last_error}"
    )


def _tail(path: str, lines: int) -> str:
    """The last ``lines`` lines of a text file ("" when it cannot be read)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return "".join(fh.readlines()[-lines:]).rstrip("\n")
    except OSError:
        return ""


# The command marker that identifies OUR server process. A pid alone is not
# identity: after a reboot or pid wraparound the number in PID_FILE can belong
# to an unrelated process, and the stop path used to SIGTERM (then SIGKILL) it
# on the strength of `is_running()` alone. Verify what we are about to signal.
_SERVER_CMD_MARKER = "api/main.py"


def _read_pid_file() -> "int | None":
    """The pid recorded in PID_FILE, or None when absent/unreadable."""
    try:
        with open(PID_FILE, "r") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def _owning_server_process(pid: int):
    """Return the psutil.Process ONLY if `pid` is live AND is actually our
    server; None when it is dead, inaccessible, or has been RECYCLED to some
    other program (the dangerous case — signalling it would kill a bystander).
    """
    try:
        proc = psutil.Process(pid)
        if not proc.is_running():
            return None
        cmdline = " ".join(proc.cmdline() or [])
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None
    except Exception:  # noqa: BLE001 — an unreadable cmdline is not ours to kill
        return None
    if _SERVER_CMD_MARKER not in cmdline:
        return None
    return proc


def start_background_server():
    """
    Start server as background daemon process.
    Waits for the pool to be fully ready before returning.
    """
    if os.path.exists(PID_FILE):
        # File existence alone is not "running": a crashed server (or a
        # reboot) leaves the file behind, and refusing to start on a stale
        # file means the only recovery is deleting it by hand. Verify the pid
        # actually belongs to our server — the same check `stop` uses.
        _stale_pid = _read_pid_file()
        if _stale_pid is not None and _owning_server_process(_stale_pid) is not None:
            raise RuntimeError("❌ Server is already running in background")
        print("ℹ️ Removing stale PID file (no live server owns it)")
        os.remove(PID_FILE)

    # Get config for host/port before starting background process
    config = get_config()
    host = config.app.host
    port = config.app.port

    # Prepare command without backend flag to avoid infinite loop
    cmd = [sys.executable, "api/main.py"]
    for arg in sys.argv[1:]:
        if arg not in ["--backend"]:
            cmd.append(arg)

    # Start background process as daemon — log to file instead of /dev/null
    log_dir = config.logging.directory if config.logging else "logs"
    os.makedirs(str(log_dir), exist_ok=True)
    log_path = os.path.join(str(log_dir), "llmvp_server.log")
    log_file = open(log_path, "a")

    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    # Write the child process PID to file
    with open(PID_FILE, "w") as f:
        f.write(str(proc.pid))

    print(f"✅ Server started in background (PID: {proc.pid})")
    print(f"   Logs: {log_path}")

    # Wait for the server to be ready (use configured timeout)
    timeout = config.app.backend_timeout
    try:
        ready = _wait_until_ready(host, port, timeout=timeout, proc=proc)
        print(f"✅ Server ready ({ready['pool_size']} seats)")
    except ServerExitedAtStartup as e:
        # The server refused to start (a config it will not load, a persona
        # file that is missing, a card without room). Say so now, with its own
        # last words, and leave no PID file naming a dead process.
        log_file.flush()
        with contextlib.suppress(FileNotFoundError):  # the server may have removed it
            os.remove(PID_FILE)
        raise RuntimeError(
            f"❌ Server did not start: {e}. Last lines of {log_path}:\n"
            + _tail(log_path, 12)
        ) from None
    except TimeoutError as e:
        print(f"⚠️ {e}")
        # Don't fail - server might still be starting
    except Exception as e:
        print(f"⚠️ Could not verify server status: {e}")
        # Don't fail - server is running

    return proc


def stop_background_server():
    """Gracefully stop the background server.

    Two hazards this guards, both previously live:
    * PID REUSE — the pid in PID_FILE is only signalled after confirming the
      process is actually our server. Before, any live process holding that
      number was SIGTERMed and then SIGKILLed.
    * UNSTOPPABLE ORPHAN — PID_FILE is removed only when the process is
      confirmed gone (or was never ours). Before, a blanket `finally` removed
      it even on the error path, leaving a running server holding the GPU that
      the CLI would forever report as "not running".
    """
    if not os.path.exists(PID_FILE):
        print("ℹ️ No background server is running")
        return False

    pid = _read_pid_file()
    if pid is None:
        print("ℹ️ Unreadable PID file — cleaning up")
        os.remove(PID_FILE)
        return True

    proc = _owning_server_process(pid)
    if proc is None:
        print("ℹ️ Stale PID file found (process gone or pid reused) — cleaning up")
        os.remove(PID_FILE)
        return True

    try:
        os.kill(pid, signal.SIGTERM)
        print(f"🛑 Sending stop signal to background server (PID: {pid})")

        timeout = 10
        start_time = time.time()
        while time.time() - start_time < timeout:
            if _owning_server_process(pid) is None:
                break
            time.sleep(0.5)

        if _owning_server_process(pid) is not None:
            print("⚠️ Server did not stop gracefully, forcing termination")
            os.kill(pid, signal.SIGKILL)
            # Give the kill a moment to land before deciding it worked.
            time.sleep(0.5)

        if _owning_server_process(pid) is not None:
            print(
                f"❌ Background server (PID: {pid}) is STILL RUNNING after "
                f"SIGKILL — keeping the PID file so it stays reachable"
            )
            return False

        print(f"✅ Background server (PID: {pid}) stopped")
        os.remove(PID_FILE)
        return True

    except ProcessLookupError:
        print("ℹ️ Background server process not found, cleaning up PID file")
        if os.path.exists(PID_FILE):
            os.remove(PID_FILE)
        return True
    except Exception as exc:
        # PID_FILE deliberately RETAINED: the server may still be alive, and
        # dropping the file would make it unreachable by this CLI.
        print(f"❌ Error stopping background server: {exc}")
        return False


def restart_background_server(purge: bool = True) -> int:
    """`llmvp.py --restart`: a graceful --stop, a wait for the process to fully
    exit, then --backend relaunched detached. A FULL process teardown clears
    accumulated system/memory state the in-process refresh can't (the ~weights
    + creep), for periodic maintenance or A/B-ing a restart against the
    refresh. The relaunch loads the config; where this machine's pointer names
    none the restart is refused before the stop, so a server that is up stays up.

    ``purge`` (off with --no-purge): flush the OS file cache before the
    relaunch, so it is a COLD load. Without it the freed weights sit in the
    page cache and the new process re-reads them straight back ("dump to cache
    then jump right back") -- not a clean break. Best-effort; needs the scoped
    NOPASSWD sudoers for /usr/sbin/purge."""
    try:
        active_config_path()
    except NoActiveConfig as why:
        return refused(why)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    me = os.path.join(here, "llmvp.py")
    # The server --stop stops is PID_FILE's: read it before the stop removes the
    # file, and wait on that process alone. Until 2026-12-21 this waited until
    # no `api/main.py` was left by name (pgrep), so any other LLMVP on the
    # machine (the Mac's website server) held the relaunch for the whole 90 s;
    # no process is looked up by name on these machines.
    pid = _read_pid_file()
    subprocess.run([sys.executable, me, "--stop"], cwd=here)
    for _ in range(45):  # wait until that server process is gone
        if pid is None or _owning_server_process(pid) is None:
            break
        time.sleep(2)
    time.sleep(3)  # let the 61GB teardown settle so the relaunch is clean
    if purge:
        try:
            r = subprocess.run(
                ["sudo", "-n", "/usr/sbin/purge"], capture_output=True, timeout=180
            )
            print(
                "🧹 purge:",
                (
                    "ok"
                    if r.returncode == 0
                    else f"skipped ({r.stderr.decode()[:60].strip()})"
                ),
            )
        except Exception as e:  # noqa: BLE001
            print(f"🧹 purge skipped: {e}")
    logf = open("/tmp/llmvp_restart.log", "a")
    subprocess.Popen(
        [sys.executable, me, "--backend"],
        cwd=here,
        stdout=logf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    print(
        "🔄 --restart: stopped + backend relaunching (detached -> /tmp/llmvp_restart.log)"
    )
    return 0


def run_server(host: str, port: int, log_level: str, skip_knowledge: bool = False):
    """
    Run the GraphQL API server.

    Args:
        host: Server host
        port: Server port
        log_level: Logging level
        skip_knowledge: Start without SOUL.md persona or tools
    """
    import uvicorn

    log = logging.getLogger("llm-mvp")
    log.info(f"🚀 Starting LLMvp GraphQL API on {host}:{port}")
    _warn_if_stale_cublas(log)

    # Set the flag BEFORE uvicorn spawns the app — the startup event
    # reads it from the lifecycle module since uvicorn doesn't provide
    # a way to pass parameters to ASGI startup events.
    if skip_knowledge:
        from core.lifecycle import set_skip_knowledge

        set_skip_knowledge(True)
        log.info(
            "📝 --skip-knowledge active: using bare format template "
            "(no persona/tools)"
        )

    uvicorn.run(
        "api.graphql_api:app",
        host=host,
        port=port,
        log_level=log_level.lower(),
    )


def _warn_if_stale_cublas(log) -> None:
    """Warn loudly when launched WITHOUT the pinned cuBLAS on the path.

    Ubuntu's system cuBLAS is 12.0.2.224, dated January 2023, running under
    a 2026 driver. On that build `cublasGemmEx` intermittently raises
    "an unsupported value or parameter was passed to the function" on
    device 1 and kills this process outright — three times in two days
    before ~/cuda-libs (12.9.2.10) was pinned, then 48h+ clean, then again
    on 2026-08-25 the moment a restart forgot the variable.

    Warning, never refusal: a deployment that has the right libs installed
    system-wide is legitimate, and an inference server that will not boot
    is worse than one that boots noisily. The point is that the next person
    to hand-roll `python api/main.py` sees it in the first ten lines of the
    log instead of in a stack trace some hours later.

    The libraries are the ones the onboarding gates hand their workers
    (onboarding/_gate.py CUDA_LIBS: $OURO_CUDA_LIBS, a colon list, else
    ~/cuda-libs); each must be on LD_LIBRARY_PATH.
    """
    import os

    from onboarding._gate import CUDA_LIBS

    want = [d for d in str(CUDA_LIBS).split(":") if d]
    have = os.environ.get("LD_LIBRARY_PATH") or ""
    if want and all(d in have for d in want):
        log.info("🔒 cuBLAS pinned via LD_LIBRARY_PATH (%s)", CUDA_LIBS)
        return
    if not any(os.path.isdir(d) for d in want):
        return  # not a machine that stages its own cuBLAS; nothing to say
    log.warning(
        "⚠️ LD_LIBRARY_PATH does not include %s — this process will link the "
        "SYSTEM cuBLAS. On this host that build intermittently aborts the "
        "server in cublasGemmEx on device 1. Launch via "
        "tools/ouroboros-ops/wedge_recover.sh, or set LD_LIBRARY_PATH to the "
        "cuBLAS and CUDA runtime library directories under it "
        "(~/cuda-libs/nvidia/cublas/lib:~/cuda-libs/nvidia/cuda_runtime/lib "
        "on the box; $OURO_CUDA_LIBS names them where they differ)",
        CUDA_LIBS,
    )


def _config_tools(argv: list) -> Optional[int]:
    """`--explain-config NAME` / `--export-config NAME [--full]`: inspect a config without loading the
    active one (which may be the config that is broken). Returns an exit code, or None to serve as usual.

    explain: the extends chain, then every effective key with the file that set it -- what one-level
             inheritance used to guarantee by construction.
    export:  the COMPILED config as YAML on stdout, no comments: the chain merged and this machine's model
             path redirect applied. `--full` validates it and prints every field, defaults included.
    """
    if "--explain-config" not in argv and "--export-config" not in argv:
        return None
    import yaml

    from core.config import explain_config, export_config

    ap = argparse.ArgumentParser(prog="api/main.py")
    ap.add_argument("--explain-config", metavar="NAME")
    ap.add_argument("--export-config", metavar="NAME")
    ap.add_argument(
        "--full",
        action="store_true",
        help="--export-config: validated, every default filled",
    )
    a, _ = ap.parse_known_args(argv)
    try:
        if a.explain_config:
            print(explain_config(a.explain_config))
        if a.export_config:
            out = export_config(a.export_config, full=a.full)
            sys.stdout.write(
                yaml.safe_dump(
                    out, sort_keys=False, allow_unicode=True, default_flow_style=False
                )
            )
    except (KeyError, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def declare_rung(probe: Optional[int]) -> None:
    """A server that --probe-context starts measures, so an attention nobody
    has proven on its bundle is said and not refused
    (inference/attention_record.py). Only the child of the probe it names is
    one: given by hand the flag is refused, not a way round the refusal."""
    if probe is None:
        return
    if os.getppid() != probe:
        raise SystemExit(
            f"--probe-rung {probe}: the process that started this server is "
            f"{os.getppid()}. Only --probe-context starts a rung"
        )
    from inference.backends.factory import this_process_is_a_gate

    this_process_is_a_gate()


def main():
    """Main entry point with command-line argument handling."""
    tool = _config_tools(sys.argv[1:])
    if tool is not None:
        return tool
    log = logging.getLogger("llm-mvp")

    parser = argparse.ArgumentParser(
        description="LLMvp Server - GraphQL API with optional OpenAI compatibility shim"
    )

    # Background process control
    parser.add_argument(
        "--backend",
        action="store_true",
        help="Start server in background as daemon process",
    )
    parser.add_argument(
        "--stop", action="store_true", help="Stop running background server"
    )

    # Other options
    parser.add_argument(
        "--skip-knowledge",
        action="store_true",
        help="Start without SOUL.md persona or tools — uses bare format "
        "template only. Useful for --collect-training to avoid persona "
        "contaminating raw model output.",
    )
    parser.add_argument(
        "--log-training",
        action="store_true",
        help="Capture raw model responses to captured_raw.jsonl during serving. "
        "Compatible with --backend. Captured examples can be annotated "
        "and added to knowledge/crf/curated.json, the annotated corpus.",
    )

    # ── context-ceiling probe ─────────────────────────────────────
    # Measures the largest n_ctx a model will LOAD AND DECODE on this machine,
    # then records it as probe_verified_n_ctx so the KV preflight stops having
    # to guess. The arithmetic sums KV + the weights FILE size, and file size
    # over-counts an MoE under mmap — step-3.7's real ceiling of 138240
    # accounts to 146.3GB against 137.4GB physical, i.e. the estimate forbids a
    # configuration that demonstrably works. A measurement outranks an
    # estimate; this is how the measurement gets made.
    parser.add_argument(
        "--probe-context",
        metavar="CONFIGS",
        help="Measure the real n_ctx ceiling for a comma-separated list of "
        "configs (or 'active') and record probe_verified_n_ctx. Runs instead "
        "of serving; boots and stops servers itself, leaves none behind.",
    )
    parser.add_argument(
        "--probe-resolution",
        type=int,
        default=2048,
        help="Final step size for --probe-context (default 2048)",
    )
    parser.add_argument(
        "--probe-gens",
        type=int,
        default=3,
        help="Generations required per rung (default 3). A rung "
        "that loads but cannot decode is a FAILING rung.",
    )
    parser.add_argument(
        "--probe-no-write",
        action="store_true",
        help="Measure without recording probe_verified_* into configs",
    )

    parser.add_argument(
        "--probe-rung",
        type=int,
        metavar="PID",
        help="Used by --probe-context to start its rungs: this server is a "
        "measurement of the probe with that pid, its parent.",
    )

    args = parser.parse_args()
    declare_rung(args.probe_rung)

    # The active config is loaded only for what serves it. --stop finds its
    # server by the pid file and --probe-context names its own configs, so
    # neither asks which model this machine serves (2026-12-29; until then it
    # was loaded before the command line was read).
    named_probe = bool(args.probe_context) and args.probe_context != "active"
    config = None
    if not (named_probe or args.stop):
        try:
            config = init_config()
        except NoActiveConfig as why:
            return refused(why)
        except Exception as exc:
            raise RuntimeError(f"Configuration initialization failed: {exc}")

    logging.basicConfig(
        level=getattr(logging, (config.app.log_level if config else "INFO").upper()),
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if args.probe_context:
        from argparse import Namespace

        from core.context_probe import Probe

        names = (
            [c.strip() for c in args.probe_context.split(",") if c.strip()]
            if named_probe
            else [config.model.name]
        )
        log.info("🔬 context-ceiling probe: %s", ", ".join(names))
        return Probe(
            Namespace(
                configs=names,
                resolution=args.probe_resolution,
                gens=args.probe_gens,
                boot_timeout=1200,
                start_fraction=1.0,
                no_write=args.probe_no_write,
            )
        ).run()

    # Handle stop command
    if args.stop:
        success = stop_background_server()
        return 0 if success else 1

    # Activate infield training capture if requested
    if args.log_training:
        from core.interaction_logger import enable_training_log_mode

        # The format family the FSM labels this model's output with: the
        # config's (ModelConfig.family is required, and a family without a
        # format yaml cannot boot).
        model_name = config.model.name
        family = config.model.family

        enable_training_log_mode(family, model_name)
        log.info(
            "📊 Infield training capture active — raw responses will be "
            "saved to captured_raw.jsonl (family=%s)",
            family,
        )

    # Handle background start
    if args.backend:
        start_background_server()
        return 0

    # FOREGROUND servers register in PID_FILE too. `--stop` used to know only
    # about --backend servers, so a foreground one was unstoppable by the CLI:
    # on 2026-07-25 a foreground server held port 8008 for seven hours while
    # every --stop in an overnight chain reported success against a different
    # pid, and the config switches those stops were meant to perform silently
    # never happened. A server is a server; if it owns the port it must be
    # reachable by the tool that stops servers.
    _register_foreground_pid()
    try:
        run_server(
            host=config.app.host,
            port=config.app.port,
            log_level=config.app.log_level,
            skip_knowledge=args.skip_knowledge,
        )
    finally:
        _release_foreground_pid()

    return 0


def _register_foreground_pid() -> None:
    """Claim PID_FILE for this foreground server, refusing if one is live."""
    existing = _read_pid_file()
    # OUR OWN pid is already there on the --backend path: the parent writes the
    # CHILD's pid, then the child re-execs main.py without --backend and lands
    # here. Without this check the child sees itself registered, concludes a
    # server is already running, and refuses to start — which is exactly how
    # the 2026-07-26 ceiling run found no server ("A server is already running
    # (PID: 91015)" moments after "Server started in background (PID: 91015)").
    if existing == os.getpid():
        return
    if existing is not None and _owning_server_process(existing) is not None:
        raise RuntimeError(
            f"❌ A server is already running (PID: {existing}) — stop it first"
        )
    if existing is not None:
        print("ℹ️ Removing stale PID file (no live server owns it)")
    try:
        with open(PID_FILE, "w") as f:
            f.write(str(os.getpid()))
    except OSError as exc:  # noqa: BLE001 — never block serving over bookkeeping
        print(f"⚠️ Could not write PID file ({exc}); --stop will not find me")


def _release_foreground_pid() -> None:
    """Drop PID_FILE on clean exit, but only if it is still OURS — a later
    server may legitimately own it by now."""
    try:
        if _read_pid_file() == os.getpid():
            os.remove(PID_FILE)
    except OSError:
        pass


if __name__ == "__main__":
    sys.exit(main())
