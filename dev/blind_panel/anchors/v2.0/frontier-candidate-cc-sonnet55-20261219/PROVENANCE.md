# frontier-candidate-cc-sonnet55-20261219 — "The Hollow Crown", a Claude Code build by Claude Sonnet 5.5

A **perspective** artifact, not an anchor and not a candidate for one. The operator, 2026-12-20: "Sonnet 5 will
stay the tier anchor. These three should offer perspective." It gates nothing; a flight against it is a scorecard
out of band, recorded in LADDER.md ("TIER 0", the FRONTIER artifacts table). The directory keeps the name it was
made under. Made on the operator's word (2026-12-19): "I would like to see artifacts produced from haiku 5.5, sonnet 5.5, and opus 5.5 produced though
claude code given the same mission statement that Ouroboros recieves. Ideally, they will carry the time taken to
produce the artifacts and the tokens spent for comparison. We can note which artifacts have been beaten."

## How it was made
- ONE headless Claude Code run (`claude -p`, CLI 2.1.301) in an empty directory. The whole prompt is
  `missions/game_challenge_tier.yaml`'s objective (version 2) as Ouroboros parses it, and nothing else.
- Model `claude-sonnet-5-5`, no effort flag (the product's default). Stock Claude Code: no user, project or local
  settings, no MCP servers, no auto-memory. WebFetch, WebSearch, RemoteTrigger and PushNotification off.
- An agent, not one pass: the model could run what it wrote, test it and revise it, and chose when to stop. The
  sitting anchor (`frontier-sonnet-20260803`) is a one-shot that ran nothing.
- Nobody answered a prompt: file edits in the working directory and Bash were allowed, anything else that would
  ask was denied. Permission denials in this run: 0.
- The rig, system Python 3.14 and `uv` on the path, PyPI reachable, no GPU involved. The whole process ran inside
  one bubblewrap sandbox (read-only root, a private /tmp, an empty home with Claude Code's own state, the data
  drives hidden, the network open), because Claude Code's own Bash sandbox cannot start on the rig without a
  change to an AppArmor profile.
- The three runs were made one after another the same evening, in the order Haiku, Sonnet, Opus; this is run
  2 of the three. Driver, prompt and the full event stream:
  `~/ouroboros-runs/frontier_cc_20261219/` on the rig (`run_one.sh`, `PROMPT.txt`, `sonnet55/stream.jsonl`).

## Time and tokens
- **Wall time: 5.7 minutes** (339 s; Claude Code's own `duration_ms` 338,490, of which
  331,656 ms in the API). Started 2026-12-20T06:10:17Z, ended 2026-12-20T06:15:56Z.
- **Turns: 9.** Result `success`, ended `completed`.
- **Tokens** (the result event's `modelUsage`):

| model | input | output | cache read | cache write | cost estimate, USD |
|---|---|---|---|---|---|
| `claude-sonnet-5-5` | 18 | 44,234 (thinking 18,428) | 449,576 | 54,760 | 0.71 |

- **Output tokens: 44,234.** The cost is Claude Code's estimate at list price (0.71 USD in all); the run
  was made on a subscription, so it is a measure, not a bill.

## What it left
1 file, 56,199 bytes; 1 Python file, 1,221 lines.

## Intake and smoke (mine, not blind, not a judgment)
- One file, `hollow_crown.py`: it parses. No README and no tests; the in-game help and the file's own usage line
  are the documentation.
- Opens on a title screen (new game, continue, how to play, quit). End of input and Ctrl-C end it with a
  farewell line at the title and in play: no traceback.
- **WON by me without the source**, with its `--seed 7`, in 32 turns, on my second attempt at the boss and with
  1 health of 60 left; the first ended on a defeat screen that says what to do differently and offers restart,
  load or quit.
- Nine rooms on the route played; a sword, a mail shirt, two healing potions (one a gift in conversation), an
  elixir and the Sunstone, which is found only by examining the crypt's altar, as one of the two people says;
  both people have branching menus and hint at light and the Sunstone. Three regular monsters with their own
  patterns (a wolf that telegraphs a pounce, a troll that regenerates, a warden that drains) and a boss in two
  phases whose great blow is announced a turn ahead. The player grows after each fight.
- A save taken in the crypt and loaded by a new process gives back location, health, gear, pack and the monsters
  defeated.
- Not probed: what a judge's battery would (odd arguments, dropped and re-taken items, saves inside a fight).
