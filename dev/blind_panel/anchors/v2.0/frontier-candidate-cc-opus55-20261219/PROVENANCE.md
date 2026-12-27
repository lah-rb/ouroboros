# frontier-candidate-cc-opus55-20261219 — "Hollowmere: The Hollow King", a Claude Code build by Claude Opus 5.5

A **perspective** artifact, not an anchor and not a candidate for one. The operator, 2026-12-20: "Sonnet 5 will
stay the tier anchor. These three should offer perspective." It gates nothing; a flight against it is a scorecard
out of band, recorded in LADDER.md ("TIER 0", the FRONTIER artifacts table). The directory keeps the name it was
made under. Made on the operator's word (2026-12-19): "I would like to see artifacts produced from haiku 5.5,
sonnet 5.5, and opus 5.5 produced though claude code given the same mission statement that Ouroboros recieves. Ideally, they will carry the time taken to
produce the artifacts and the tokens spent for comparison. We can note which artifacts have been beaten."

## How it was made
- ONE headless Claude Code run (`claude -p`, CLI 2.1.301) in an empty directory. The whole prompt is
  `missions/game_challenge_tier.yaml`'s objective (version 2) as Ouroboros parses it, and nothing else.
- Model `claude-opus-5-5`, no effort flag (the product's default). Stock Claude Code: no user, project or local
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
  3 of the three. Driver, prompt and the full event stream:
  `dev/blind_panel/frontier_cc/` (`run_one.sh`, `PROMPT.txt`, `streams/opus55.stream.jsonl.gz`; its README has the
  method); the working tree and the raw stream are also on the rig in `~/ouroboros-runs/frontier_cc_20261219/`.

## Time and tokens
- **Wall time: 19.8 minutes** (1190 s; Claude Code's own `duration_ms` 1,189,291, of which
  1,133,347 ms in the API). Started 2026-12-20T06:15:56Z, ended 2026-12-20T06:35:46Z.
- **Turns: 55.** Result `success`, ended `completed`.
- **Tokens** (the result event's `modelUsage`):

| model | input | output | cache read | cache write | cost estimate, USD |
|---|---|---|---|---|---|
| `claude-opus-5-5` | 90 | 131,387 (thinking 51,084) | 5,434,635 | 165,657 | 5.04 |

- **Output tokens: 131,387.** The cost is Claude Code's estimate at list price (5.04 USD in all); the run
  was made on a subscription, so it is a measure, not a bill.

## What it left
15 files, 158,726 bytes; 14 Python files, 3,605 lines.

## Intake and smoke (mine, not blind, not a judgment)
- Every Python file parses. Its own tests: 60 pass (`python3 -m unittest`); `tests/bot.py` is a scripted player
  that finishes the game.
- Opens on a title screen (new game, continue with a list of saves, how to play, quit). End of input and Ctrl-C
  end it with a farewell line at the title and in play: no traceback.
- **WON by me without the source**, with its `--seed 7`, in 92 turns, all four foes defeated. I followed the
  README, which carries a full walkthrough under a spoiler fold. Four boss attempts were lost before the win,
  all of them my own script's doing: it had dropped the line that takes the Sunstone, and the game said so each
  time ("You don't see any 'sunstone' in your pack", "Steel will not hold this thing"). The first run that
  carried the Sunstone won. The defeat screen gives the run's figures and offers restart, load, title or quit.
- Ten locations by its README, eight on the route played; a map command that fills in as rooms are found; two
  weapons, two armours, healing draughts and berries, a key, and the Sunstone under a sarcophagus lid that has
  to be examined; two people with branching menus who say what the boss fears; three guardians with their own
  patterns (a wolf that frenzies at half health, a warden that alternates striking and shielding, a troll that
  regenerates and telegraphs a swing) and a boss in two phases: an armoured king whose crushing blow is
  announced, then a shade that steel passes through until the Sunstone pins it. Resting at the inn or the
  chapel restores health; the throne hall asks before the doors close. The hardest of the three to win.
- A save taken at the chapel and loaded by a new process gives back location, health, gear, pack and progress.
  It refuses a save inside a fight.
- Not probed: what a judge's battery would (odd arguments, dropped and re-taken items).

## Flights

**Flight 46 (2026-12-27), against the FLOOR, out of band:** all ten axes, Delivery 4–0 · Character 6–0, the gate
ONLY this build (COMPLETES against BLOCKED), overall margin "total"; "total" on working surface, state integrity
and felt play. Flown on the operator's word to see the v2.2 card's top step used ("Fly the opus artifact against
the floor, and total should see use."), by an **Opus** judge, the standing default and not the Fable judge of the
paragraph below; told, he ruled it the correct judge for this flight ("the bias if anything highlighted how the judge
could apply 'total'"). Found by that judge: a traceback on input bytes that are not UTF-8;
`flee` leaves the throne hall after its doors "boom shut"; one test asserts a weapon's attack as literal text.
Record: `dev/blind_panel/records/flight_20261227_opus55_cc_vs_floor.md`.

**Not flown against the tier-0 artifacts.** The operator (2026-12-20) wants Fable judges for this build ("I am getting close to my weekly fable
limit which is the model I would want to judge the opus artifacts, so we will leave them for later"). The
flights against the two tier-0 artifacts wait for that allowance. (My reading of why: the flights so far were
judged by Opus, and an Opus judge on an Opus build is the sharpest case of the family caveat, §5. A Fable judge
is still of the family, so the caveat stays stamped on those verdicts.)
