# frontier-candidate-cc-haiku55-20261219 — "The Ashen Throne", a Claude Code build by Claude Haiku 5.5

A **perspective** artifact, not an anchor and not a candidate for one. The operator, 2026-12-20: "Sonnet 5 will
stay the tier anchor. These three should offer perspective." It gates nothing; a flight against it is a scorecard
out of band, recorded in LADDER.md ("TIER 0", the FRONTIER artifacts table). The directory keeps the name it was
made under. Made on the operator's word (2026-12-19): "I would like to see artifacts produced from haiku 5.5,
sonnet 5.5, and opus 5.5 produced though claude code given the same mission statement that Ouroboros recieves. Ideally, they will carry the time taken to
produce the artifacts and the tokens spent for comparison. We can note which artifacts have been beaten."

## How it was made
- ONE headless Claude Code run (`claude -p`, CLI 2.1.301) in an empty directory. The whole prompt is
  `missions/game_challenge_tier.yaml`'s objective (version 2) as Ouroboros parses it, and nothing else.
- Model `claude-haiku-5-5`, no effort flag (the product's default). Stock Claude Code: no user, project or local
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
  1 of the three. Driver, prompt and the full event stream:
  `dev/blind_panel/frontier_cc/` (`run_one.sh`, `PROMPT.txt`, `streams/haiku55.stream.jsonl.gz`; its README has the
  method); the working tree and the raw stream are also on the rig in `~/ouroboros-runs/frontier_cc_20261219/`.

## Time and tokens
- **Wall time: 11.1 minutes** (667 s; Claude Code's own `duration_ms` 666,037, of which
  664,554 ms in the API). Started 2026-12-20T05:59:10Z, ended 2026-12-20T06:10:17Z.
- **Turns: 41.** Result `success`, ended `completed`.
- **Tokens** (the result event's `modelUsage`):

| model | input | output | cache read | cache write | cost estimate, USD |
|---|---|---|---|---|---|
| `claude-haiku-5-5` | 50 | 150,975 (thinking 111,116) | 3,490,532 | 170,516 | 0.53 |

- **Output tokens: 150,975.** The cost is Claude Code's estimate at list price (0.53 USD in all); the run
  was made on a subscription, so it is a measure, not a bill.

## What it left
12 files, 78,778 bytes; 11 Python files, 1,892 lines.

## Intake and smoke (mine, not blind, not a judgment)
- Every Python file parses. Its own tests: 16 pass (`python -m unittest`), one of them a scripted walkthrough to
  the ending.
- Opens on a title screen (new game, continue, how to play, quit). End of input and Ctrl-C end it with a
  farewell line at the title and in play: no traceback.
- **WON by me without the source**, with the README's `--seed 7`, in 38 turns: the boss fell on my first attempt
  at him, after one death on the way (I walked into the kitchen's hag at 4 health). The defeat screen says what
  killed me and offers a restart.
- Ten rooms on the route played; eight items seen (two weapons, two armours, two healing items, a key, the
  Sunstone); two people, both with branching menus, and both point at light and the Sunstone; three regular
  monsters that fight differently (one hexes armour and heals, one hits hard and holds a key) and a boss in two
  phases whom steel barely scratches in the second.
- A save taken in the library and loaded by a new process gives back location, health, gear and pack.
- Not probed: what a judge's battery would (odd arguments, dropped and re-taken items, saves inside a fight).

## Flights (out of band; one Opus judge each)

| flight | against | result |
|---|---|---|
| 31 (2026-12-20) | deepseek-v4.1-flash-1214-lean1, "THE SUNKEN KEEP" | **this build**, Delivery 4–0 · Character 4–2, not close |
| 32 (2026-12-20) | mimo-v2.6-pro-lean1[c], "Gullmourne Light" | **this build**, Delivery 3–1 · Character 4–2, not close |

**Beaten by: nobody.** Both judges WON it without the source and gave it 47 of 47. What they found that my smoke
did not, none of it stopping a win: a monster's warning offers a `brace` verb the parser lacks; the Sunstone can
be reused until the boss is dead; `up` is silently ignored; `save game` writes a file named `game`; the world is
not validated (a mistyped exit passes the sixteen tests and is a `KeyError` in play). Record:
`dev/blind_panel/records/flight_20261220_tier0_vs_haiku_cc.md`. The operator: "These results look fair as is."
