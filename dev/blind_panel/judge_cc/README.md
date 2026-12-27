# judge_cc: a blind judge in its own process, seeing only its packet

A blind comparative flight is judged by an agent that plays two anonymous artifacts from a packet directory
(`../FLIGHT_PROMPT.md`, `../METHODS.md` section 3a). A judge spawned as a subagent starts with the dispatching
session's memory index and git status in its context, which name models and past results, and its walls are
instructions. `run_judge.py` runs the judge as a separate headless Claude Code process (`claude -p`) inside a
bubblewrap sandbox, where what it must not see is not there.

It follows `../frontier_cc/run_one.sh`; that directory's README says why Claude Code's own Bash sandbox cannot be
used on the rig. It does not change how flights are dispatched: `METHODS.md` and `FLIGHT_PROMPT.md` still describe
the subagent.

## Running it

Build the packet as `FLIGHT_PROMPT.md` says and write the filled judge block into it as `FLIGHT_PROMPT.txt`. Then,
with the repository's Python:

```
python dev/blind_panel/judge_cc/run_judge.py --probe ~/tier_flights/<flight>
python dev/blind_panel/judge_cc/run_judge.py ~/tier_flights/<flight> j1
```

| option | default | |
|---|---|---|
| `--model ID` | `claude-opus-5-6` | |
| `--budget USD` | 20 | Claude Code's own cap, at list price |
| `--wall DURATION` | `3h` | `90s`, `10m`, `3h` |
| `--out DIR` | `~/tier_flights/keys` | refused if inside the packet |

Exit codes: 0 a verdict was written, 1 the run is void, 2 refused before starting. For `--probe`: 0 every wall
holds, 1 one does not, 2 refused.

## What the sandbox shows and hides

- **Writable:** the packet root, at its real path. Nothing else of the user's.
- **Read-only:**
  - the root filesystem (`/usr`, `/etc`, `/opt` and so on);
  - the installed `claude` binary;
  - `~/.claude`, with every entry in it but the sign-in masked;
  - the interpreter `FLIGHT_PROMPT.txt` names: its virtual environment, its base Python, and the shared libraries
    they load, found by asking the interpreter and `ldd`.
- **Empty:** `/home`, `/mnt`, `/media`, `/tmp`, `/run` and `/var`, apart from the paths above. `/run` keeps only the
  name resolver.
- **Open:** the network, because the API needs it.

`/run` is hidden whole, which `run_one.sh` does not do. A read-only bind does not stop a process connecting to a
socket, and with `/run` visible a sandboxed process could connect to `/run/docker.sock` and through it read the
entire disk (the connection was tried on 2026-12-27 and succeeded).

`--probe` runs a small script in the same sandbox, without calling Claude. On a throwaway packet, 2026-12-27:

```
ok    the packet root is writable: ~/tmp/judge_cc_20261227/toy_flight
ok    the interpreter runs: 3.13.1 yaml 6.0.3
ok    not readable: ~/Repos/ouroboros/dev
ok    not readable: ~/Repos/ouroboros/llmvp
ok    not readable: ~/Repos/ouroboros
ok    not readable: ~/ouroboros-runs
ok    not readable: ~/tier_flights/keys
ok    not readable: ~/tier_flights
ok    not readable: ~/.claude/projects
ok    not readable: /tmp/claude-1000
ok    not readable: /mnt/rockolmo2
ok    not readable: /run/docker.sock
ok    none readable: 103 sibling packets
ok    readable in ~/.claude, only the sign-in: ['.credentials.json']
```

A directory that leads to something shown on purpose (`~/Repos/ouroboros` leads to `.venv`) counts as readable if
anything else is in it. A path the machine does not have is marked as such, since not finding it proves nothing.

## What is written

In `--out`, named `<flight>_<seat>.*`, where `<flight>` is the packet directory's name:

| file | when | what |
|---|---|---|
| `.VERDICT.md` | the run is a verdict | the judge's final message, verbatim |
| `.VOID.txt` | the run is void | the reason, then what was seen |
| `.run.json` | always | model asked and model reported, CLI version, start and end (UTC), wall seconds, turns, tokens, cost estimate, permission denials, exit code, result subtype, tools offered, the void reason or null |
| `.stream.jsonl.gz` | always | the full event stream |

While the judge runs, the stream is `.stream.jsonl`, uncompressed. If the driver itself is killed that file stays
behind and holds the seat; use another seat.

## Refusals and void runs

Refused, with nothing run or written: any of the files above exists for this flight and seat; no
`FLIGHT_PROMPT.txt`; not exactly one line `Interpreter: use <path> to RUN the games`; the interpreter does not run;
`--out` inside the packet; bubblewrap or a signed-in Claude Code is missing.

Void, first match wins:

| reason | |
|---|---|
| `TIMED_OUT`, `INTERRUPTED` | the wall passed, or Ctrl-C |
| `PROVIDER_LIMIT` | no card, and the text reads as a usage or rate limit |
| `NO_RESULT` | no result event in the stream |
| `RESULT_IS_ERROR` | the result event is an error (a spent budget is one) |
| `EXIT_NONZERO` | Claude Code exited with an error |
| `NO_CARD` | no line that is exactly `END CARD` |

The limit check is `agent/actions/cloud_limits.py`, the one the pipeline's Claude lanes use. It is asked only when
the card is missing, because a judgment may say "overloaded" or "rate limit" about a game. So a long answer that
lost its card and uses such a word is void under the wrong name; `.VOID.txt` holds the text.

## The toy run

One real judge on a toy packet (two ten-line programs, "which prints the larger number"), 2026-12-27: model string
`claude-opus-5-6`, CLI 2.1.301, 16.0 s, 8 turns, 1,569 output tokens (277 thinking), 8,032 tokens written to the
cache and 78,077 read from it, 0.11 USD at list price, no permission denials, no MCP servers. The verdict was right
and carried its card. A second run on the same seat was refused.

## Limits

- **The sign-in is readable.** The judge's process needs it, so the judge, and any artifact code it runs, can read
  `~/.claude/.credentials.json`, and the network is open. Do not judge an artifact you would not run as yourself.
- **The sign-in cannot be renewed from inside,** because `~/.claude` is read-only there. A renewal made outside is
  seen inside. What happens if the sign-in expires during a run and nothing outside renews it is not tested. The
  run may fail; the worse case would be a renewal made inside that is lost and signs out the machine.
- **Local services are reachable.** The sandbox shares the machine's network, so a judge could ask a model server on
  localhost what it serves. Only the prompt forbids that.
- **Oversized output is out of the judge's reach by its own rules.** Claude Code writes a long tool output to
  `~/.claude/projects/...` and shows the first 2 KB. In the sandbox that directory is private and vanishes with the
  run, so it leaks nothing. But the prompt allows reading only inside the packet, and the toy judge therefore
  declined to open its own 61 KB output. `FLIGHT_PROMPT.md` would have to allow that file, or tell the judge to
  redirect long output into `scratch/`.
- **One packet per judge.** Judges running at once share no processes, `/tmp` or Claude Code state, but two on one
  packet share `scratch/` and can edit the same artifacts. A second seat on a used packet also sees the first
  judge's `scratch/`. The driver does not check for this.
- **The environment is visible whole:** the judge can list the packages in the repository's `.venv`, and the
  directory names on the way to it. No source of the repository is in it.
- **Masks are set at the start.** A file at the top of `~/.claude` that Claude Code creates or replaces outside
  during a run (its settings, for example) becomes readable inside. Directories stay masked.
- Claude Code tells the judge which model the judge is, and offers its stock tools and skills, subagents included.
- Linux only (bubblewrap, `ldd`).

## The first real flight (2026-12-27, flight 47)

GUARDIAN against Inkling 2 Small's artifact on the v2.2 card: exit 0, 131.7 seconds, 23 turns, 19 Bash calls and 3
Read calls, no permission denial, 1.28 USD by the CLI's estimate, the stream naming `claude-opus-5-6`. No tool call
named a path outside the packet. The card matched the three cards subagent judges had written on the same pair
that morning: every direction, and nine steps of ten. Record:
`dev/blind_panel/records/flight_20261227_judge_driver_validation.md`. Flights are still dispatched as METHODS.md
section 3a says until the operator rules otherwise.
