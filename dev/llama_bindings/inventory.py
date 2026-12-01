#!/usr/bin/env python3
"""Every place LLMVP touches the llama-cpp-python fork, with where each use goes. 2026-12-01.

An AST scan of llmvp/ (tests and probes apart): imports of llama_cpp and its modules, attribute uses through their
aliases (`llama_cpp.llama_decode`, `internals.LlamaBatch`, `M.mtmd_tokenize` ...), method calls on the fork's
wrapper objects (`._ctx.memory_seq_rm`, `._batch.add_sequence`, `._model.token_eos` ...) and the raw-pointer reads
(`.ctx.ctx`, `.model.model`). Each symbol gets its planned home from HOME (the shim, the package, or dropped);
anything unclassified is listed as such. Writes dev/llama_bindings/CONTRACT.md; the total of fork uses is the
migration's progress count (M3 is done when LLMVP's own code has none).

    python dev/llama_bindings/inventory.py [--root llmvp] [--out dev/llama_bindings/CONTRACT.md]
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from pathlib import Path

WRAPPER_ATTRS = {"_ctx": "ctx", "_model": "model", "_batch": "batch", "_stack": "stack"}
# the fork wrappers' methods LLMVP calls, counted by name in the second table
WRAPPER_METHODS = [
    "memory_seq_rm", "memory_seq_cp", "memory_seq_add", "memory_seq_div", "memory_seq_keep", "memory_seq_pos_max",
    "memory_seq_pos_min", "memory_clear", "memory_can_shift", "get_logits_ith", "get_embeddings_ith", "decode",
    "encode", "get_state_seq_size_ext", "get_state_seq_data_ext", "set_state_seq_data_ext", "add_sequence",
    "set_batch", "load_state", "save_state", "tokenize", "detokenize", "token_get_text", "n_embd_inp",
]

# where each use goes: "shim" (a C entry point of ouro_llama), "package" (ouro_llama's Python), "drop"
HOME = {
    "memory": "shim", "decode": "shim", "encode": "shim", "logits": "shim", "embeddings": "shim", "state": "shim",
    "tokenize": "shim", "vocab": "shim", "model": "shim", "context": "shim", "batch": "shim", "log": "shim",
    "dflash": "shim (cap DFLASH)", "mtmd": "shim (cap MTMD), M2", "sampling": "shim chain + package, M2",
    "llama_class": "package", "checkpoint": "package, M2", "chat_format": "package (vision handler only), M2",
    "ngram": "drop", "lifecycle": "package",
}


EXACT = {
    "llama_cpp.Llama": "llama_class", "llama_cpp.internals": "llama_class", "llama_cpp._internals": "llama_class",
    "llama_cpp": "llama_class", "llama_cpp.llama_cpp": "llama_class", "llama_cpp.llama_cpp._lib": "log",
    "raw pointer .ctx.ctx": "context", "raw pointer .model.model": "model", "<ctx>.ctx": "context",
}


def classify(sym: str) -> str:
    if sym in EXACT:
        return EXACT[sym]
    s = sym.lower()
    rules = [
        ("ngram", "ngram"), ("speculative", "ngram"), ("mtmd", "mtmd"), ("chat_format", "chat_format"),
        ("checkpoint", "checkpoint"), ("sampl", "sampling"), ("logit_bias", "sampling"), ("tokendataarray", "sampling"),
        ("embeddings_nextn", "dflash"), ("embeddings_layer_inp", "dflash"), ("target_layer", "dflash"),
        ("memory_", "memory"), ("seq_", "memory"), ("state", "state"), ("decode", "decode"), ("encode", "encode"),
        ("logits", "logits"), ("embd", "model"), ("embedding", "embeddings"), ("tokeniz", "tokenize"),
        ("detokeniz", "tokenize"), ("vocab", "vocab"), ("token", "vocab"), ("batch", "batch"), ("log_set", "log"),
        ("ggml_log", "log"), ("model", "model"), ("rope", "model"), ("n_rs_seq", "context"), ("causal", "context"),
        ("context", "context"), ("n_ctx", "context"), ("llama.", "llama_class"), ("close", "lifecycle"),
        ("reset", "lifecycle"), ("eval", "llama_class"), ("generate", "llama_class"), ("n_tokens", "llama_class"),
        ("input_ids", "llama_class"), ("ops", "memory"), ("cells", "memory"), ("recr", "memory"), ("rm", "memory"),
    ]
    for key, home in rules:
        if key in s:
            return home
    return "?"


def scan(root: Path) -> dict[str, list[str]]:
    uses: dict[str, list[str]] = defaultdict(list)
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root.parent)
        if "/tests/" in f"/{rel}" or path.name.startswith("probe_") or ".venv" in path.parts:
            continue
        try:
            tree = ast.parse(path.read_text(), filename=str(path))
        except SyntaxError:
            continue
        aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] == "llama_cpp":
                        aliases[a.asname or a.name.split(".")[0]] = a.name
                        uses[f"import {a.name}"].append(f"{rel}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "llama_cpp":
                for a in node.names:
                    full = f"{node.module}.{a.name}"
                    aliases[a.asname or a.name] = full
                    uses[f"from-import {full}"].append(f"{rel}:{node.lineno}")
        bases = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                base = node.value
                if isinstance(base, ast.Name) and base.id in aliases:
                    uses[f"{aliases[base.id]}.{node.attr}"].append(f"{rel}:{node.lineno}")
                elif isinstance(base, ast.Attribute) and base.attr in WRAPPER_ATTRS:
                    uses[f"<{WRAPPER_ATTRS[base.attr]}>.{node.attr}"].append(f"{rel}:{node.lineno}")
                elif node.attr in ("ctx", "model") and isinstance(base, ast.Attribute) and base.attr in ("ctx", "model", "_ctx", "_model"):
                    uses[f"raw pointer .{base.attr}.{node.attr}"].append(f"{rel}:{node.lineno}")
            elif isinstance(node, ast.Name) and node.id in aliases and isinstance(node.ctx, ast.Load) and id(node) not in bases:
                # a bare use of an imported fork name (Llama(...), LlamaBatch(...))
                uses[f"{aliases[node.id]}"].append(f"{rel}:{node.lineno}")
    return uses


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2] / "llmvp")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "CONTRACT.md")
    a = ap.parse_args()
    uses = scan(a.root)
    rows = sorted(uses.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    total = sum(len(v) for k, v in uses.items() if not k.startswith(("import ", "from-import ")))
    by_home: dict[str, int] = defaultdict(int)
    for sym, where in rows:
        if not sym.startswith(("import ", "from-import ")):
            by_home[HOME.get(classify(sym), "?")] += len(where)
    lines = [
        "# The fork contract: every use of llama-cpp-python in LLMVP (generated by `inventory.py`; do not edit)",
        "",
        f"**{total} uses** of {len([r for r in rows if not r[0].startswith(('import ', 'from-import '))])} symbols "
        f"(imports apart) in `{a.root.name}/` outside tests and probes. By planned home: "
        + ", ".join(f"{h} {n}" for h, n in sorted(by_home.items(), key=lambda kv: -kv[1])) + ".",
        "",
        "| symbol | uses | home | where (first 4) |",
        "|---|---|---|---|",
    ]
    for sym, where in rows:
        home = "import" if sym.startswith(("import ", "from-import ")) else HOME.get(classify(sym), "?")
        files = sorted(set(where), key=where.index)
        lines.append(f"| `{sym}` | {len(where)} | {home} | {', '.join(files[:4])}{' …' if len(files) > 4 else ''} |")
    # the AST scan sees `x._ctx.method(...)` chains only; calls through a local (`ctx = inst._ctx; ctx.decode(...)`)
    # are counted here by the method's name, over the same files
    import re
    pat = re.compile(r"\.(" + "|".join(WRAPPER_METHODS) + r")\(")
    by_name: dict[str, int] = defaultdict(int)
    for path in sorted(a.root.rglob("*.py")):
        rel = str(path.relative_to(a.root.parent))
        if "/tests/" in f"/{rel}" or path.name.startswith("probe_") or ".venv" in path.parts:
            continue
        for m in pat.finditer(path.read_text()):
            by_name[m.group(1)] += 1
    lines += ["", "## The wrapper methods by name (text search; includes calls through locals)", "",
              "| method | calls |", "|---|---|"]
    lines += [f"| `{k}` | {v} |" for k, v in sorted(by_name.items(), key=lambda kv: -kv[1])]
    a.out.write_text("\n".join(lines) + "\n")
    print(f"{total} uses of the fork in {a.root}; wrote {a.out}")
    for h, n in sorted(by_home.items(), key=lambda kv: -kv[1]):
        print(f"  {h}: {n}")


if __name__ == "__main__":
    main()
