"""Intake of one Claude Code build (integrity, not a judgment): the files it left, whether they parse, the run's
time and tokens from its result event.  usage: intake.py <tag>"""
import json, os, sys, py_compile, tempfile

OUT = os.path.expanduser("~/ouroboros-runs/frontier_cc_20261219")
tag = sys.argv[1]
o = os.path.join(OUT, tag)
run = json.load(open(os.path.join(o, "run.json")))
res, init = run.get("result") or {}, run.get("init") or {}
print(f"== {tag}: asked {run['model_asked']}, served {init.get('model')}, CLI {init.get('claude_code_version')}, mode {init.get('permissionMode')}")
print(f"   exit {run['exit_code']}, result {res.get('subtype')} / {res.get('terminal_reason')}, error {res.get('is_error')}")
print(f"   wall {run['wall_s']} s = {run['wall_s']/60:.1f} min; duration_ms {res.get('duration_ms')}, api {res.get('duration_api_ms')}; turns {res.get('num_turns')}; cost estimate ${res.get('total_cost_usd')}")
tot = {}
for m, u in (res.get("modelUsage") or {}).items():
    print(f"   {m}: in {u.get('inputTokens'):,} out {u.get('outputTokens'):,} (thinking {u.get('thinkingTokens')}) cache read {u.get('cacheReadInputTokens'):,} cache write {u.get('cacheCreationInputTokens'):,} cost ${u.get('costUSD')}")
    for k in ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens"):
        tot[k] = tot.get(k, 0) + (u.get(k) or 0)
print("   total tokens:", {k: f"{v:,}" for k, v in tot.items()}, "all:", f"{sum(tot.values()):,}")
print("   permission denials:", [(d.get("tool_name"), str(d.get("tool_input"))[:90]) for d in (res.get("permission_denials") or [])])
root = os.path.join(o, "artifact_raw")
SKIP = {".venv", ".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".claude", "node_modules", ".mypy_cache"}
files = []
for dp, dn, fn in os.walk(root):
    skipped = [d for d in dn if d in SKIP]
    dn[:] = [d for d in dn if d not in SKIP]
    for d in skipped:
        print("   (left out of the count:", os.path.relpath(os.path.join(dp, d), root) + "/)")
    for f in fn:
        p = os.path.join(dp, f)
        files.append((os.path.relpath(p, root), os.path.getsize(p)))
py = [f for f, _ in files if f.endswith(".py")]
lines = 0
bad = []
for f in py:
    p = os.path.join(root, f)
    lines += sum(1 for _ in open(p, errors="replace"))
    try:
        with tempfile.NamedTemporaryFile(suffix=".pyc") as t:
            py_compile.compile(p, cfile=t.name, doraise=True)
    except Exception as e:
        bad.append((f, str(e)[:120]))
print(f"   files {len(files)} ({sum(s for _, s in files):,} B); python {len(py)} files, {lines:,} lines; do not parse: {bad or 'none'}")
for f, s in sorted(files):
    print(f"      {s:>8,}  {f}")
