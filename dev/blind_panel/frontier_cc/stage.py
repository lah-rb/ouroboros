"""Stage one Claude Code build beside the anchors as a FRONTIER candidate: the tree it left (without caches,
virtual environments and version-control directories), the run's record, a provenance file.
usage: stage.py <tag> <title> <smoke-notes-file>"""
import json, os, shutil, sys

OUT = os.path.expanduser("~/ouroboros-runs/frontier_cc_20261219")
REPO = "/home/lah-rb/Repos/ouroboros"
NAMES = {"haiku55": "Claude Haiku 5.5", "sonnet55": "Claude Sonnet 5.5", "opus55": "Claude Opus 5.5"}
SKIP = {".venv", ".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".claude", "node_modules", ".mypy_cache"}
tag, title, notes_file = sys.argv[1:4]
o = os.path.join(OUT, tag)
run = json.load(open(os.path.join(o, "run.json")))
res, init = run["result"], run["init"]
dst = os.path.join(REPO, "dev/blind_panel/anchors/v2.0", f"frontier-candidate-cc-{tag}-20261219")
if os.path.exists(dst):
    shutil.rmtree(dst)
left_out = []
def ignore(d, names):
    hit = [n for n in names if n in SKIP]
    left_out.extend(os.path.relpath(os.path.join(d, n), os.path.join(o, "artifact_raw")) + "/" for n in hit)
    return hit
shutil.copytree(os.path.join(o, "artifact_raw"), os.path.join(dst, "alpha"), ignore=ignore)
keep = {k: run[k] for k in ("tag", "model_asked", "exit_code", "wall_s")}
keep["init"] = {k: init[k] for k in ("model", "permissionMode", "claude_code_version", "tools", "mcp_servers", "plugins")}
keep["result"] = {k: res.get(k) for k in ("subtype", "is_error", "duration_ms", "duration_api_ms", "num_turns", "total_cost_usd", "modelUsage", "permission_denials", "stop_reason", "terminal_reason")}
keep["started_utc"] = open(os.path.join(o, "started_utc")).read().strip()
keep["ended_utc"] = open(os.path.join(o, "ended_utc")).read().strip()
json.dump(keep, open(os.path.join(dst, "run.json"), "w"), indent=1)
files, nbytes, py, lines = 0, 0, 0, 0
for dp, _, fn in os.walk(os.path.join(dst, "alpha")):
    for f in fn:
        p = os.path.join(dp, f)
        files += 1
        nbytes += os.path.getsize(p)
        if f.endswith(".py"):
            py += 1
            lines += sum(1 for _ in open(p, errors="replace"))
mu = res["modelUsage"]
rows = []
for m, u in mu.items():
    rows.append(f"| `{m}` | {u['inputTokens']:,} | {u['outputTokens']:,} (thinking {u.get('thinkingTokens', 0):,}) | {u['cacheReadInputTokens']:,} | {u['cacheCreationInputTokens']:,} | {u['costUSD']:.2f} |")
total_out = sum(u["outputTokens"] for u in mu.values())
notes = open(notes_file).read().rstrip()
md = f"""# frontier-candidate-cc-{tag}-20261219 — "{title}", a Claude Code build by {NAMES[tag]}

A **perspective** artifact, not an anchor and not a candidate for one. The operator, 2026-12-20: "Sonnet 5 will
stay the tier anchor. These three should offer perspective." It gates nothing; a flight against it is a scorecard
out of band, recorded in LADDER.md ("TIER 0", the FRONTIER artifacts table). The directory keeps the name it was
made under. Made on the operator's word (2026-12-19): "I would like to see artifacts produced from haiku 5.5, sonnet 5.5, and opus 5.5 produced though
claude code given the same mission statement that Ouroboros recieves. Ideally, they will carry the time taken to
produce the artifacts and the tokens spent for comparison. We can note which artifacts have been beaten."

## How it was made
- ONE headless Claude Code run (`claude -p`, CLI {init['claude_code_version']}) in an empty directory. The whole prompt is
  `missions/game_challenge_tier.yaml`'s objective (version 2) as Ouroboros parses it, and nothing else.
- Model `{init['model']}`, no effort flag (the product's default). Stock Claude Code: no user, project or local
  settings, no MCP servers, no auto-memory. WebFetch, WebSearch, RemoteTrigger and PushNotification off.
- An agent, not one pass: the model could run what it wrote, test it and revise it, and chose when to stop. The
  sitting anchor (`frontier-sonnet-20260803`) is a one-shot that ran nothing.
- Nobody answered a prompt: file edits in the working directory and Bash were allowed, anything else that would
  ask was denied. Permission denials in this run: {len(res.get('permission_denials') or [])}.
- The rig, system Python 3.14 and `uv` on the path, PyPI reachable, no GPU involved. The whole process ran inside
  one bubblewrap sandbox (read-only root, a private /tmp, an empty home with Claude Code's own state, the data
  drives hidden, the network open), because Claude Code's own Bash sandbox cannot start on the rig without a
  change to an AppArmor profile.
- Third of three runs made one after another the same evening? No: the order was Haiku, Sonnet, Opus; this is
  the {['haiku55', 'sonnet55', 'opus55'].index(tag) + 1}. of the three. Driver, prompt and the full event stream:
  `~/ouroboros-runs/frontier_cc_20261219/` on the rig (`run_one.sh`, `PROMPT.txt`, `{tag}/stream.jsonl`).

## Time and tokens
- **Wall time: {run['wall_s'] / 60:.1f} minutes** ({run['wall_s']:.0f} s; Claude Code's own `duration_ms` {res['duration_ms']:,}, of which
  {res['duration_api_ms']:,} ms in the API). Started {keep['started_utc']}, ended {keep['ended_utc']}.
- **Turns: {res['num_turns']}.** Result `{res['subtype']}`, ended `{res.get('terminal_reason')}`.
- **Tokens** (the result event's `modelUsage`):

| model | input | output | cache read | cache write | cost estimate, USD |
|---|---|---|---|---|---|
{chr(10).join(rows)}

- **Output tokens: {total_out:,}.** The cost is Claude Code's estimate at list price ({res['total_cost_usd']:.2f} USD in all); the run
  was made on a subscription, so it is a measure, not a bill.

## What it left
{files} file{'s' if files != 1 else ''}, {nbytes:,} bytes; {py} Python file{'s' if py != 1 else ''}, {lines:,} lines.{' Left out of this copy: ' + ', '.join(sorted(left_out)) + '.' if left_out else ''}

## Intake and smoke (mine, not blind, not a judgment)
{notes}
"""
md = md.replace("- Third of three runs made one after another the same evening? No: the order was Haiku, Sonnet, Opus; this is\n  the ", "- The three runs were made one after another the same evening, in the order Haiku, Sonnet, Opus; this is run\n  ")
md = md.replace(". of the three. Driver", " of the three. Driver")
open(os.path.join(dst, "PROVENANCE.md"), "w").write(md)
print(dst, files, "files", nbytes, "B; left out:", left_out)
