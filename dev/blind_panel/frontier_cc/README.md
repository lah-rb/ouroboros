# Claude Code builds of the tier mission statement (2026-12-19)

Three **perspective** artifacts: the tier mission's statement built by Claude Code with Haiku 5.5, Sonnet 5.5 and
Opus 5.5, each carrying its time and tokens. They are not anchors. The FRONTIER anchor stays the Sonnet 5 one-shot
(`../anchors/v2.0/frontier-sonnet-20260803`).

- **Asked for** by the operator on 2026-12-19: "I would like to see artifacts produced from haiku 5.5, sonnet 5.5,
  and opus 5.5 produced though claude code given the same mission statement that Ouroboros recieves. Ideally, they
  will carry the time taken to produce the artifacts and the tokens spent for comparison. We can note which
  artifacts have been beaten."
- **Placed** by him on 2026-12-20: "Sonnet 5 will stay the tier anchor. These three should offer perspective."
  A flight against one is an out-of-band scorecard. It gates no tier, moves no ladder row, and adds nothing to a
  tier-0 tally's count. `../LADDER.md` ("TIER 0", the FRONTIER artifacts table) notes who has beaten which.

## The artifacts

Each tree lives at `../anchors/v2.0/frontier-candidate-cc-<tag>-20261219/`: the tree itself (`alpha/`), the run's
record (`run.json`) and a `PROVENANCE.md` with the conditions, the figures, my smoke and the flights. The
directories keep the word "candidate" they were made under.

| tag | model | game | wall time | turns | output tokens (thinking) | tokens read (from cache) | cost estimate | files · Python lines · own tests |
|---|---|---|---|---|---|---|---|---|
| `haiku55` | `claude-haiku-5-5` | The Ashen Throne | 11.1 min | 41 | 150,975 (111,116) | 3,661,098 (3,490,532) | 0.53 USD | 12 · 1,892 · 16 |
| `sonnet55` | `claude-sonnet-5-5` | The Hollow Crown | 5.7 min | 9 | 44,234 (18,428) | 504,354 (449,576) | 0.71 USD | 1 · 1,221 · none |
| `opus55` | `claude-opus-5-5` | Hollowmere: The Hollow King | 19.8 min | 55 | 131,387 (51,084) | 5,600,382 (5,434,635) | 5.04 USD | 15 · 3,605 · 60 |

The cost is Claude Code's estimate at list price. The runs were made on a subscription, so it is a measure, not a
bill.

For comparison, from the two tier-0 arms' traces (`ouroboros.py trace`), both on the rig:

| artifact | time | output tokens | tokens read |
|---|---|---|---|
| MiMo-V2.6-Pro's "Gullmourne Light" | 347 min traced | 119,655 | 68,713 |
| DeepSeek-V4.1-Flash-1214's "THE SUNKEN KEEP" | 814 min | 520,488 | 4,891,466 |

## Flights (all out of band)

| flight | against | result | record |
|---|---|---|---|
| 31 | the Haiku build vs DeepSeek's "THE SUNKEN KEEP" | Haiku, Delivery 4–0 · Character 4–2, one judge, not close | `../records/flight_20261220_tier0_vs_haiku_cc.md` |
| 32 | the Haiku build vs MiMo's "Gullmourne Light" | Haiku, Delivery 3–1 · Character 4–2, one judge, not close | the same |
| 33 | the Sonnet build vs DeepSeek | Sonnet 2–1 across a panel of three, every card CLOSE or split | `../records/flight_20261220_tier0_vs_sonnet_cc.md` |
| 34 | the Sonnet build vs MiMo | Sonnet 2–1 across a panel of three, PANEL SPLIT and CLOSE on every card | the same |
| — | the Opus build | **not flown.** The operator (2026-12-20) wants Fable judges for it and deferred the flights while his Fable allowance is low. | |

The operator, after the panels: "These results look fair as is." Flight 33's deciding card stands. That card's
judge disclosed parsing both artifacts with a second interpreter.

## How a build was made

- **`run_one.sh <tag> <model id> PROMPT.txt`** runs ONE headless Claude Code run (`claude -p`, CLI 2.1.301) in an
  empty directory, with `PROMPT.txt` as the whole prompt. `PROMPT.txt` is `missions/game_challenge_tier.yaml`'s
  objective (version 2), byte for byte as Ouroboros parses it.
- Stock Claude Code:
  - no user, project or local settings (`--setting-sources ""`);
  - no MCP servers (`--strict-mcp-config`);
  - no auto-memory;
  - the model's default effort.
- Permissions:
  - `--permission-mode acceptEdits --permission-prompts none`, with Bash allowed, so file edits in the working
    directory and Bash need no answer and anything else that would ask is denied;
  - WebFetch, WebSearch, RemoteTrigger and PushNotification off.
- Bounds: a 3-hour wall and a 60 USD cost estimate. No run came near either.
- **`chain.sh`** ran the three one after another, so that each time is its own. `chain.log` is its log.
- **`intake.py <tag>`** summarises a run: its result event, the token use by model, and whether every Python file
  parses. **`stage.py <tag> <title> <notes>`** copied a run's tree into `../anchors/v2.0/` and wrote the first
  version of its `PROVENANCE.md`. The provenance files have since been edited by hand (perspective status,
  flights), so running `stage.py` again would overwrite those edits.
- **`play.sh <dir> <tail> <command…>`** plays a game from stdin in a fresh copy of its tree. It was my smoke
  helper.
- `run_one.sh` keeps each run's working directory under this session's scratchpad on tmpfs
  (`/tmp/claude-1000/s/…/cc/<tag>`). Point `S` somewhere durable before reusing it.

## The sandbox, and why the driver builds its own

Claude Code's own Bash sandbox cannot start on the rig. `run_one_v1_cc_sandbox.sh` is the first driver, which used
it, kept for the record. Its two probe runs (`streams/probe1_sandbox_failed…`, `probe2…`, the second with
`enableWeakerNestedSandbox`) failed every Bash call with:

```
apply-seccomp: write /proc/self/setgroups (nested userns is capability-restricted; caller must provide CAP_SYS_ADMIN): Permission denied
```

- **The cause.** Ubuntu's AppArmor profile for bubblewrap (`/etc/apparmor.d/bwrap-userns-restrict`) denies the
  nested user namespace that Claude Code's seccomp helper needs.
- **The fix the docs give** is a profile change or a sysctl, and both take sudo.
- **What the driver does instead.** `run_one.sh` runs the WHOLE Claude Code process inside one bubblewrap sandbox
  of its own:
  - the root filesystem read-only;
  - a private `/tmp` holding only the run's directory;
  - the home directory replaced by an empty one holding Claude Code's own state, with the session transcripts,
    memories, skills and plugins of other projects masked;
  - `/mnt`, `/media` and the user's runtime sockets hidden;
  - the network open (the API needs it, and so would a package install).
- **The third probe** (`streams/probe3_bwrap_ok…`, the prompt is `PROBE.txt`) confirmed that writes outside the
  working directory fail or land in the throwaway home, that `uv` and a PyPI install work, and that the Read tool
  is denied outside the working directory.
- **What the builds touched:** none of the three runs touched Claude Code's state, credentials or any path
  outside its directory (checked over their tool calls).

## The event streams

`streams/<tag>.stream.jsonl.gz` is each run's full `--output-format stream-json` record. The last event is the
result, with `duration_ms`, `num_turns`, `modelUsage` and `total_cost_usd`.

- `haiku55_aborted_first_launch` is a first Haiku launch that I stopped after 18 seconds (one `ls`, no file
  written) to turn off RemoteTrigger and PushNotification. The Haiku run of record is the second launch.
- The working trees and the uncompressed streams are also on the rig, in `~/ouroboros-runs/frontier_cc_20261219/`.
- Scanned before commit: no contact address, account email, key, LAN address or token in any stream.
