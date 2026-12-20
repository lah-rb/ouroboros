# frontier-candidate-cc-sonnet55-20261219 — "The Hollow Crown", a Claude Code build by Claude Sonnet 5.5

A **perspective** artifact, not an anchor and not a candidate for one. The operator, 2026-12-20: "Sonnet 5 will
stay the tier anchor. These three should offer perspective." It gates nothing; a flight against it is a scorecard
out of band, recorded in LADDER.md ("TIER 0", the FRONTIER artifacts table). The directory keeps the name it was
made under. Made on the operator's word (2026-12-19): "I would like to see artifacts produced from haiku 5.5,
sonnet 5.5, and opus 5.5 produced though claude code given the same mission statement that Ouroboros recieves. Ideally, they will carry the time taken to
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
  `dev/blind_panel/frontier_cc/` (`run_one.sh`, `PROMPT.txt`, `streams/sonnet55.stream.jsonl.gz`; its README has the
  method); the working tree and the raw stream are also on the rig in `~/ouroboros-runs/frontier_cc_20261219/`.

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

## Flights (out of band; a panel of three each, called by the first judges' CLOSE flags)

| flight | against | result |
|---|---|---|
| 33 (2026-12-20) | deepseek-v4.1-flash-1214-lean1, "THE SUNKEN KEEP" | **this build 2–1** across judges; Delivery to it 3–1, Character to DeepSeek 4–2 by axis majority; CLOSE ×2, one PANEL SPLIT |
| 34 (2026-12-20) | mimo-v2.6-pro-lean1[c], "Gullmourne Light" | **this build 2–1** across judges; Delivery to it 3–1 and Character to MiMo 4–2 on all three cards; PANEL SPLIT and CLOSE on every card |

**Beaten by: no panel.** One card each went to DeepSeek's and to MiMo's artifact. Every judge WON it without the
source and gave it 47 of 47. Flight 33's deciding card was made by a judge who disclosed parsing both artifacts
with a second interpreter; the operator: "These results look fair as is." The card stands.

**What the judges found that my smoke did not.**
- **Two potions with one name.** The inn's potion and the innkeeper's gift are the same item twice. Once both
  are carried, `use`, `drop` and `examine` answer "Which do you mean? Be more specific." and nothing resolves
  it, which locks 50 health of healing. Four of the six judges hit it on the ordinary route. It is the same seam
  class as MiMo's poultices.
- The advertised `?` never fires (the tokenizer strips it). The innkeeper's "carving on the mantel" cannot be
  examined; only `hearth` works. `[L]oad` on the victory screen does nothing.
- Adding a room makes every existing save refuse to load. A room without a `features` key is a traceback on
  `examine`. The sword's number is repeated in its prose.
- The "Python 3.8+" claim is false: line 882 needs Python 3.12.

Record: `dev/blind_panel/records/flight_20261220_tier0_vs_sonnet_cc.md`.
