"""`llmvp.py --collect-training`: run the training prompt suite (training/prompts.py) against a running
server's rawCompletion and capture each raw output for annotation.

rawCompletion bypasses delimiter stripping, so a capture is the full model output: channel markers, thinking
text and delimiter tokens. Each is appended as one JSON line to <logging.directory>/captured_raw.jsonl (the
file --log-training writes, through the same entry builder: core/interaction_logger.py capture_entry), tagged
with the config's format family (config.model.family). A previous capture file is kept as .jsonl.bak.

The server SHOULD be started with --skip-knowledge, so the model answers the prompts without the SOUL.md
persona or tools:

    Terminal 1: uv run llmvp.py --backend --skip-knowledge
    Terminal 2: uv run llmvp.py --collect-training
"""

from __future__ import annotations

import argparse
import asyncio
import sys

import httpx

from core import config as _config
from core.inference import requested_temperature, resolve_max_tokens
from core.interaction_logger import CAPTURE_FILE, append_capture, capture_entry
from training import prompts as _prompts


def collect() -> bool:
    """Run the suite against the configured server; True when every prompt was captured."""
    try:
        config = _config.init_config()
    except _config.NoActiveConfig as why:
        _config.refused(why)
        return False
    except Exception as e:
        print(f"\u274c Failed to load config: {e}")
        return False
    TRAINING_PROMPTS = _prompts.TRAINING_PROMPTS

    model_name = config.model.name
    # The format family the FSM labels this model's output with.
    model_family = config.model.family

    endpoint = f"http://{config.app.host}:{config.app.port}/graphql"
    capture_path = config.logging.directory / CAPTURE_FILE
    capture_path.parent.mkdir(parents=True, exist_ok=True)

    # Back up any previous capture file
    if capture_path.exists():
        backup = capture_path.with_suffix(".jsonl.bak")
        capture_path.rename(backup)
        print(f"   Backed up previous captures → {backup}")

    print("\U0001f4ca Training data collection (raw capture via rawCompletion)")
    print(f"   Model: {model_name} (family: {model_family})")
    print(f"   Endpoint: {endpoint}")
    print(f"   Output: {capture_path}")
    print(f"   Prompts: {len(TRAINING_PROMPTS)}")
    print()
    print("   ⚠️  The backend MUST be started with --skip-knowledge")
    print("   to avoid persona contaminating training captures.")
    print("   e.g.: uv run llmvp.py --backend --skip-knowledge")
    print()

    async def collect():
        async with httpx.AsyncClient(timeout=300.0) as client:
            # Health check
            try:
                resp = await client.post(
                    endpoint, json={"query": "query { health { status } }"}
                )
                health = resp.json().get("data", {}).get("health", {})
                if health.get("status") != "ok":
                    print(f"\u274c Backend not ready: {health}")
                    return False
            except Exception as e:
                print(f"\u274c Cannot reach backend at {endpoint}: {e}")
                print("   Start the backend first: uv run llmvp.py --backend")
                return False

            print("\u2705 Backend is ready\n")

            success = 0
            failed = 0

            for i, prompt in enumerate(TRAINING_PROMPTS):
                print(
                    f"  [{i+1:2d}/{len(TRAINING_PROMPTS)}] {prompt.id:15s} ({prompt.category}) ... ",
                    end="",
                    flush=True,
                )

                try:
                    resp = await client.post(
                        endpoint,
                        json={
                            "query": """
                            query RawCompletion($request: CompletionRequest!) {
                                rawCompletion(request: $request) {
                                    rawText
                                    tokensGenerated
                                    finished
                                }
                            }
                        """,
                            "variables": {
                                "request": {
                                    "prompt": prompt.text,
                                    "maxTokens": resolve_max_tokens(
                                        None, gen_cfg=config.generation
                                    ),
                                    "temperature": requested_temperature(
                                        None, config.generation
                                    ),
                                }
                            },
                        },
                    )

                    data = resp.json()
                    if "errors" in data:
                        print(f"ERROR: {data['errors'][0].get('message', 'unknown')}")
                        failed += 1
                        continue

                    completion = data["data"]["rawCompletion"]
                    raw_text = completion["rawText"]
                    tokens = completion["tokensGenerated"]

                    append_capture(
                        capture_entry(
                            raw_text,
                            family=model_family,
                            model=model_name,
                            method="collect-training",
                            source=f"collect-{prompt.id}",
                            tokens=tokens,
                            stop=(
                                "finished"
                                if completion.get("finished", True)
                                else "max_tokens"
                            ),
                            prompt_excerpt=prompt.text[:200],
                            notes=f"cat={prompt.category}; NEEDS_ANNOTATION",
                        ),
                        capture_path,
                    )

                    # Check for delimiter presence (for console output only)
                    has_delims = (
                        "<|" in raw_text
                        or "[THINK]" in raw_text
                        or "</think>" in raw_text
                    )
                    delim_tag = " [delims]" if has_delims else ""
                    print(f"{tokens} tokens, {len(raw_text)} chars{delim_tag} \u2705")
                    success += 1

                except Exception as e:
                    print(f"FAILED: {e}")
                    failed += 1

            print(f"\n{'='*60}")
            print(f"Collection complete: {success} captured, {failed} failed")
            print(f"Output: {capture_path}")
            if success > 0:
                print("\nNext steps:")
                print(f"  1. Review {capture_path}")
                print("  2. Add ***[C]*** and ***[T]*** fences to raw text")
                print("  3. Copy annotated entries to knowledge/crf/curated.json")
                print(
                    "  4. Pin a new edge case in tests/test_fsm_labeller.py"
                    " (no test reads curated.json)"
                )
            return failed == 0

    return asyncio.run(collect())


def main() -> int:
    argparse.ArgumentParser(
        prog=sys.argv[0],
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    ).parse_args(sys.argv[1:])
    return 0 if collect() else 1
