#!/usr/bin/env python3
"""
LLMvp Main CLI Entry Point

Unified command-line interface for the LLMvp project.
The GraphQL API is the standard interaction method.
OpenAI-compatible REST endpoints are available when enabled in config.

Usage:
    uv run llmvp.py
    uv run llmvp.py --backend
    uv run llmvp.py --backend --log-training   # capture raw outputs for FSM annotation
    uv run llmvp.py --stop
    uv run llmvp.py --restart [--no-purge]      # stop, wait, relaunch --backend (api/main.py)
    uv run llmvp.py --prep
    uv run llmvp.py --test

    # Benchmarking
    uv run llmvp.py --benchmark [--requests 10] [--concurrency 2] [--live]

    # Training data collection (for FSM regression fixtures; training/collect.py)
    uv run llmvp.py --collect-training          # Run prompt suite, capture to logs/captured_raw.jsonl

    # The tools (onboarding, gates, collection): `uv run llmvp.py --help` lists them
"""

import os
import sys
import subprocess


def run_preprocessing():
    """Run the preprocessing CLI to prepare static tokens"""
    try:
        # Run the preprocessing CLI using uv run
        subprocess.run(
            ["uv", "run", "python", "preprocessing/cli.py"],
            check=True,
            capture_output=True,
            text=True,
        )
        print("✅ Preprocessing completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Preprocessing failed: {e.stderr}")
        return False


def run_tests():
    """Run the test suite using pytest"""
    try:
        # Run pytest on the tests directory
        subprocess.run(
            ["uv", "run", "pytest", "tests/", "-v"],
            check=True,
            capture_output=False,  # Show output in real-time
            text=True,
        )
        print("✅ Tests completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Tests failed with return code: {e.returncode}")
        return False


def run_benchmark():
    """Run the streaming benchmark"""
    try:
        # Extract benchmark-related arguments from sys.argv
        benchmark_args = []
        i = 1
        while i < len(sys.argv):
            arg = sys.argv[i]
            if arg == "--benchmark":
                i += 1
                continue
            elif arg in ["--prep", "--test"]:
                # Skip other handled flags
                i += 1
                continue
            elif arg.startswith("--"):
                # This is a flag/option, add it and its potential value
                benchmark_args.append(arg)
                i += 1
            else:
                # This is a positional argument, add it
                benchmark_args.append(arg)
                i += 1

        # Run benchmark script with extracted arguments
        cmd = ["uv", "run", "python", "benchmarks/streaming.py"] + benchmark_args
        subprocess.run(
            cmd, check=True, capture_output=False, text=True  # Show output in real-time
        )
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Benchmark failed with return code: {e.returncode}")
        return False
    except Exception as e:
        print(f"❌ Error running benchmark: {e}")
        return False


# The tools behind llmvp.py flags. Onboarding (2026-12-03; operator: "move slot_sweep.py
# m5_probe.py m3_parity.py and moe_pack.py into LLMvp flags"): run for a streamed MoE model in
# configs/reference.yaml's order (S1 geometry, S2 pack, S3 bundle + gate, S6 sweep, S7 parity).
# 2026-12-10: --gguf-geometry, --build-bundle and --draft-scheme moved in from
# dev/gguf_geometry.py, dev/llama_bindings/build_bundle.py and llmvp/dev/draft_scheme.py.
# 2026-12-11 (the llama-cpp-python fork left LLMVP): --ppl-gate moved in from
# dev/llama_bindings/ppl_check.py; it, --stream-gate and --parity are the binding's gates.
# --collect-training is the training prompt suite's raw capture (training/collect.py).
# Each flag hands every OTHER argument to its module's own parser, so
# `llmvp.py --slot-sweep --help` lists the tool's options. Each value is the tool's module,
# imported from llmvp/.
TOOL_FLAGS = {
    "--pack-experts": "onboarding.expert_pack",
    "--stream-gate": "onboarding.stream_gate",
    "--ppl-gate": "onboarding.ppl_gate",
    "--parity": "onboarding.parity",
    "--slot-sweep": "onboarding.slot_sweep",
    "--gguf-geometry": "onboarding.gguf_geometry",
    "--build-bundle": "ouro_llama.build_bundle",
    "--draft-scheme": "onboarding.draft_scheme",
    "--collect-training": "training.collect",
}


def tools_help() -> str:
    """The tool flags, for ``llmvp.py --help``."""
    lines = ["tools (`llmvp.py <flag> --help` lists a tool's own options):"]
    lines += [f"  {flag:<18}{module}" for flag, module in TOOL_FLAGS.items()]
    return "\n".join(lines)


def run_tool(flag: str) -> int:
    """Run the tool behind ``flag`` with the rest of the command line."""
    import importlib

    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    module = importlib.import_module(TOOL_FLAGS[flag])
    sys.argv = [f"llmvp.py {flag}"] + [a for a in sys.argv[1:] if a != flag]
    rc = module.main()
    return int(rc or 0)


def main():
    """Main CLI entry point that delegates to api/main.py or runs preprocessing/tests/benchmark"""
    # Tools first: a tool flag must never fall through to a server start
    tools = [f for f in TOOL_FLAGS if f in sys.argv]
    if len(tools) > 1:
        print(f"one onboarding tool at a time: {' '.join(tools)}")
        return 2
    if tools:
        return run_tool(tools[0])

    # Handle --prep flag before importing api modules
    if "--prep" in sys.argv:
        return 0 if run_preprocessing() else 1

    # Handle --test flag before importing api modules
    if "--test" in sys.argv:
        return 0 if run_tests() else 1

    # Handle --benchmark flag before importing api modules
    if "--benchmark" in sys.argv:
        return 0 if run_benchmark() else 1

    # --restart: the server control code's (api/main.py), before any config loads
    if "--restart" in sys.argv:
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        from api.main import restart_background_server

        return restart_background_server(purge="--no-purge" not in sys.argv)

    # Add project root to Python path for proper imports
    project_root = os.path.dirname(os.path.abspath(__file__))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # Import and call the main function from api/main.py
    from api.main import main as api_main

    # Pass through all command line arguments (excluding handled flags)
    # Keep --backend, --stop, --skip-knowledge
    handled_flags = [
        "--prep",
        "--test",
        "--benchmark",
    ]
    filtered_args = [arg for arg in sys.argv[1:] if arg not in handled_flags]

    sys.argv = ["api/main.py"] + filtered_args

    if "-h" in filtered_args or "--help" in filtered_args:
        # the server's options are api/main.py's parser; the tool flags are this file's
        try:
            return api_main()
        finally:
            print("\n" + tools_help())
    return api_main()


if __name__ == "__main__":
    sys.exit(main())
