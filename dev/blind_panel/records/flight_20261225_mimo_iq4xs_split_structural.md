# Flights 35 to 37 (2026-12-25): MiMo-V2.6-Pro on the 4-bit always-on part, split with the Mac, structural phase

The operator, 2026-12-25: "I do want to see the arm resumed and judged under the 4 bit spilt." He named no opponent.
Flown: the tier's path (GUARDIAN, then FRONTIER) and the Claude Code build by Haiku 5.5 as perspective, at once, one
judge each (Opus 5.6, the `opus` alias of the dispatching session), sides drawn; the FRONTIER flight's CLOSE flag
seated a panel of three (TIER_RUBRIC_v2 section 6), sides flipped for seats 2 and 3. Packets
`~/tier_flights/20261225_flight{35,36,36_j2,36_j3,37}/`, keys and the pre-registered expectation in
`~/tier_flights/keys/` (written before dispatch).

## The candidate

`tier_20261223-223111` arm 1, config row `mimo-v2.6-pro-split-iq4xs-lean05`, "Duskhollow", the rig with the Mac as
the split's member: eleven Python files (2,741 lines), a README and pyproject.toml; the program writes its
world.json at startup. 1,217 minutes in the batch's record, 8 cycles; 39 model calls stand in its history (474,982
tokens generated; two stopped legs and a rolled-back serial fallback are not in it).

What a reader of its row has to know:
- **Four serving configs.** The 4-bit split at lean 0.5 made the design and the goals, and a first build turn that
  was cut at 103,217 tokens and rolled back on the operator's word; the 4-bit split at lean 1 and the Q8 split at
  lean 1 each ran a build attempt that was stopped; `mimo-v2.6-pro-split-iq4xs-lean1-196k` built it: one turn,
  164,986 tokens, 11 of the design's 12 files, one failed gate.
- **Nothing the model wrote after the build ships, but for two symbol rewrites of models.py.** The build answer
  ended models.py with a stray `</parameter>`; the model named that line in three diagnoses and the framework had no
  step to remove a line that is not code until main line `49381da2` (`remove_module_line`). Nine files then carried
  an import finding taken while models.py did not parse; from main line `f5230628` the sweep re-checks such a
  finding before asking the model, and all nine completed with no model turn. So this is close to a raw build
  answer with the README and pyproject of the setup turn.
- **One goal was closed by hand** on the operator's word (world.json, declared a runtime artifact after the build;
  `OPERATOR_EDITS.md` in the run directory). The design critic, shown no data files, had asked for a module that
  generates the world; the critic's prompt and its view of the blueprint were changed the same day (`f5230628`).
- **Staged by hand** after the scan fix of main line `131a59dc` ("split" is a config label, as "lean" is); the
  blocked stage log is kept beside the clean one.

Smoke (the dispatcher's, unblind, light): title, new, help, look, status, inventory, movement, take, examine, a fight
with theft, save, load in a new process, end of input at three kinds of prompt: no traceback. A bare number at a
numbered conversation menu is "not understood". Not played to a win before dispatch.

## Verdicts

| flight | opponent | candidate's side | overall | Delivery | Character | flags |
|---|---|---|---|---|---|---|
| 35 | GUARDIAN `guardian-gptoss-20261219` | A | **candidate** | 4-0 | 6-0 | none |
| 36, judge 1 | FRONTIER `frontier-sonnet-20260803` | B | **candidate** | 2-2 | 3-3 | CLOSE |
| 36, judge 2 | the same | A | **candidate** | 1-3 | 3-3 | CLOSE |
| 36, judge 3 | the same | A | **candidate** | 1-3 | 3-3 | CLOSE |
| 37 | the Haiku 5.5 build (perspective) | A | the Haiku build | 0-4 | 2-4 | none |

- **Panel on the FRONTIER flight: the candidate 3-0 across judges, CLOSE x3.** Delivery 2-2, 1-3, 1-3 (the anchor
  ahead in two of three; the candidate held A4 scope in all three). Character 3-3 three times with the same split:
  ambition, imagination and experience to the candidate; craft, workability and documentation to the anchor. Each
  judge gave the same reason for the overall: both games can be won and both meet the checklist in full (47/47), the
  anchor is the tidier program, the candidate is the richer game and what it reaches for works. Judges 2 and 3 said
  plainly that their overall goes against their own Delivery tally.
- Every judge WON both games on play alone; the candidate's nine rooms are all reachable and nothing is unplaced.
- Wall disclosures: each judge reported that its session saved oversized command output outside the packet and that
  it did not open those copies.

## What the judges charged the candidate with

- **The numbered conversation menu takes no number** (all five judges): dialogue.py matches numbers, the main prompt
  never passes a bare one, and the README says options are answered by number. `talk to <npc> about <topic>` works
  and is in the help; `talk to <npc> <number>` works and is documented nowhere. Topics match by substring
  (`about the wyrm` gives the dagger's speech), and the printed full names are refused (`talk to old sage aldric`).
- **Saves:** a corrupt save file, or a slash in a slot name, raises and ends the session; `save ../../x` writes
  outside the save folder.
- **Nouns:** matching against item description text (`examine me`, `take all`, `drop it`, `use spring` act on the
  wrong thing); a hardcoded noun table in parser.py breaks newly named items and carries nouns of another world
  (`goblin`, `shadow_king`, `oathblade`).
- **Fights:** loot can be taken mid-fight at no cost and flee always succeeds; a wounded monster is announced at
  full health; the boss forgets its phase on a flee and heals again. The Grave Warden's Key does nothing.
- **For it:** the boss design works (two judges lost with the ordinary blade and won with the dagger), the gate on
  the boss room names its three anchors, the thief steals and gives back, saves round-trip exactly, the loader
  validates every reference.

## Reading

- Against the dispatcher's expectations: flights 35 and 37 as written. On 36 the lean was to the FRONTIER on
  Delivery (it took Delivery in two of three) with CLOSE likely; the overall went to the candidate three times.
- The same morning a raw build answer of the Q8 part (replay B of the judged arm's build prompt) scored 0-4 / 2-4
  against the Haiku build, as this artifact did; MiMo's finished Q8 artifact ("Gullmourne Light") scored 1-3 / 2-4
  (flight 32). One judge each.
- This is ONE artifact, of one design, with no repair pass after the build. It shows that the 4-bit split can
  produce an artifact that takes the FRONTIER's overall; it does not measure what the 4-bit part costs. The record
  of that question is in `~/tier_flights/keys/20261225_replay_flights.RECORD.md` (four raw answers of one prompt:
  the three Q8 answers stand above the one 4-bit answer, and the two answers of the same shape stand first and
  third).
