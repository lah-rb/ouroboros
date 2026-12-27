# Blind flights: `ouroboros.py tier flight`

A blind flight puts two anonymous artifacts, a challenger and a standard, before a judge who plays both and makes ten
forced choices (`dev/blind_panel/TIER_RUBRIC_v2.md`). This package does the steps a dispatcher used to do by hand,
and runs each judge as its own headless Claude Code process (`claude -p`) in a sandbox where it can see only its
packet. A judge spawned as a subagent started with the dispatching session's memory index and git status in its
context, which name models and past results, and its walls were instructions.

| file | what |
|---|---|
| `cli.py`, `flights.py` | the four verbs; preparing, flying, seating a panel, reading |
| `sides.py` | finds the challenger and the standard |
| `card.py` | reads the card that ends a verdict |
| `judge.py`, `sandbox.py`, `probe_inside.py` | one judge, its sandbox, and the proof of its walls |

Three things live elsewhere, once: the judge's brief (`dev/blind_panel/FLIGHT_PROMPT.md`), how a packet's side is
built (`dev/blind_panel/make_judge_packet.py`), and the standards (`dev/blind_panel/anchors/v2.0/standards.yaml`).

## Flying

```
ouroboros.py tier flight prepare --challenger tier_20261219-135111:1 --standard guardian --judge-model claude-opus-5-6
    (write what you expect in the RECORD.md it names)
ouroboros.py tier flight fly 20261228_flight48
ouroboros.py tier flight panel 20261228_flight48     only if one is owed
ouroboros.py tier flight show 20261228_flight48      the cards again; runs nothing
```

Run it with the repository's Python: the interpreter it runs under is the one the judge is given.

**`prepare`** numbers the flight, builds and checks both sides, probes the sandbox, starts each artifact once at end
of input, and shows how it went. No judge runs.

| option | default | |
|---|---|---|
| `--challenger` | required | `<run>:<arm>`; a `.../staged/armNN` path; another artifact's directory; or a standard's name |
| `--standard` | required | a role of `standards.yaml`: `guardian`, `floor`, `frontier`, or the perspective artifacts `cc-haiku55`, `cc-sonnet55`, `cc-opus55` |
| `--judge-model ID` | required | |
| `--challenger-config NAME` | from the run's `MANIFEST.txt` | the model that made the challenger, for the leak scan |
| `--side A\|B` | drawn | the challenger's side; seats 2 and 3 are flipped from it |
| `--seats 1\|3` | 1 | 3 prepares a whole panel at once |
| `--budget USD`, `--wall` | 20, `3h` | per judge |

**`fly`** runs every prepared seat that has not flown, all at once, then prints each card with the sides named and
what is owed next: a panel (the judge flagged CLOSE), a halt (PANEL SPLIT), a replacement for a void judge, or
nothing.

**`panel`** prepares seats 2 and 3, each with its own packet, sides flipped from seat 1. Its first call stops there
and adds a section to the record for what you expect of the panel. Its second call flies them. A flight that was not
flagged CLOSE needs `--because "<reason>"`, for the rubric's other grounds (a tier boundary, a split the operator
escalates). In a panel with a void judge, it seats another on the void one's side.

Exit codes: 0 done, 1 a judge is void or a card does not read, 2 refused.

## Where everything is

The root is `~/tier_flights`, or the knob `OUROBOROS_FLIGHTS`. The standards file can be moved with
`OUROBOROS_TIER_STANDARDS`.

| path | what |
|---|---|
| `<flight>/`, `<flight>_j2/`, ... | the packets: `A/`, `B/`, `FLIGHT_PROMPT.txt`, and the judge's `scratch/` |
| `keys/<flight>.flight.json` | sides, models, limits, seats, and the expectation as it stood when judges started; the code reads this |
| `keys/<packet>.KEY.txt` | which side is which, for a person |
| `keys/<flight>.RECORD.md` | the expectation, the launch check, the packet builds |
| `keys/<flight>_<seat>.VERDICT.md` | the judge's final message, verbatim |
| `keys/<flight>_<seat>.card.json` | the card as data, sides named, with tallies and flags |
| `keys/<flight>_<seat>.run.json` | model asked and reported, CLI version, times, turns, tokens, cost, exit code |
| `keys/<flight>_<seat>.stream.jsonl.gz` | the full event stream |
| `keys/<flight>_<seat>.VOID.txt` | instead of a verdict: the reason, then what was seen |

## What is enforced

- **No judge starts before the expectation is written.** `fly` refuses a missing record, a missing section and an
  empty one. It checks that there is text, not that the text says anything.
- A side whose packet carries its model's name, a past score, or anything its source does not have stops
  `prepare`, which then leaves nothing behind.
- So does a sandbox wall that does not hold.
- **An artifact is never started outside a sandbox.** The launch check starts a copy behind the judge's walls, with
  less in reach than a judge has: no sign-in, no network, and the packet's side read-only. It is stopped after 20
  seconds and reported as `TIMED OUT`. If anything in the packet's `A/` or `B/` differs afterwards, `prepare` refuses
  the flight and names the files.
- A challenger that is the standard, an unknown role, an arm that was never staged, and a challenger no manifest
  names are refused.
- A record is never overwritten, a flown seat is not flown again, and a packet with a `scratch/` is not flown.
- A card out of form is an `UnreadableCard` with the line that broke it. The verdict is kept and nothing is guessed.
- The gate line must agree with the two completion states, and a BLOCKED artifact must not take the overall from
  one that completes. A card that breaks this is printed as contradicting itself.

A PANEL SPLIT is raised when the two panels' tallies point at different artifacts, or when the judge says so. CLOSE
is only what the judge says, read from the prose: `SELF-FLAG: CLOSE`, unless it is denied in place.

## Still the dispatcher's

Reading the launch check and the packet builds before writing the expectation (a traceback at end of input may be the
artifact's own defect, while a missing data file may mean its tree is incomplete here). Deciding that a flight falls on a tier boundary. Writing the
repository's record: `LADDER.md`, `TIER_JUDGEMENTS.md`, `records/`.

## One judge by hand

`python -m agent.tier.flight.judge <packet> <seat> --model ID [--budget USD] [--wall 3h] [--out DIR]` runs one judge
on a packet built some other way, and `--probe <packet>` proves its walls without one. It follows
`dev/blind_panel/frontier_cc/run_one.sh`; that directory's README says why Claude Code's own Bash sandbox cannot be
used on the rig.

A run is void, first match wins:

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
  run, so it leaks nothing. The prompt allows reading only inside the packet, and a toy judge declined to open its
  own 61 KB output. `FLIGHT_PROMPT.md` now tells the judge to send long output to a file under `scratch/`.
- **One packet per judge** is `tier flight`'s rule: `fly` refuses a packet that has a `scratch/`. `judge.py` run by
  hand does not check.
- **A driver that is killed** (not interrupted) leaves `<flight>_<seat>.stream.jsonl` behind, writes no VOID file,
  and its seat stays taken. `show` says so. There is no command that frees it: prepare a new flight.
- **The environment is visible whole:** the judge can list the packages in the repository's `.venv`, and the
  directory names on the way to it. No source of the repository is in it.
- **Masks are set at the start.** A file at the top of `~/.claude` that Claude Code creates or replaces outside
  during a run (its settings, for example) becomes readable inside. Directories stay masked.
- Claude Code tells the judge which model the judge is, and offers its stock tools and skills, subagents included.
- Linux only (bubblewrap, `ldd`).

## The proofs

**The command, end to end (2026-12-27),** on two toy adventures of one mould, with real judges and the flights' root
and standards file pointed at a scratch directory. `fly` refused before the expectation was written. After one line
of it, seat 1 took 67.4 s and 0.56 USD, called a tie and flagged CLOSE. `panel` prepared two flipped seats, refused
to fly them without their own expectation, then ran both at once:

| seat | challenger on | start to end (UTC) | seconds | turns | output tokens | USD | overall |
|---|---|---|---|---|---|---|---|
| j1 | B | 22:25:36 to 22:26:43 | 67.4 | 10 | 7,907 | 0.56 | tie, near |
| j2 | A | 22:26:52 to 22:28:00 | 68.7 | 12 | 7,993 | 0.58 | the standard, near |
| j3 | A | 22:26:52 to 22:28:00 | 68.1 | 12 | 7,954 | 0.58 | tie, near |

All three streams named `claude-opus-5-6`, with no permission denials.

**The first real flight (2026-12-27, flight 47),** flown with `judge.py` alone: GUARDIAN against Inkling 2 Small's
artifact on the v2.2 card. Exit 0, 131.7 seconds, 23 turns, 19 Bash calls and 3 Read calls, no permission denial,
1.28 USD by the CLI's estimate, the stream naming `claude-opus-5-6`. No tool call named a path outside the packet.
The card matched the three cards subagent judges had written on the same pair that morning: every direction, and
nine steps of ten. Record: `dev/blind_panel/records/flight_20261227_judge_driver_validation.md`.
