# flight_20261218 — FRONTIER FLIGHT: Inkling 2 Small at routing lean 1, its arm PAUSED at cycle 18 of 30, vs the FRONTIER ("The Ashen Keep") — one judge

**Rubric:** TIER_RUBRIC v2.1. One Opus judge (a freshly spawned subagent), packet `~/tier_flights/20261218_flight13`.
The operator (2026-12-18): "Go ahead and pause the run noting the time spent so far. Then have the artifact judged
against the frontier artifact."

**The candidate.** `inkling-2-small-lean1` (Inkling 2 Small, 594B, NVMe-streamed, routing lean 1, 17 expert slots at a
114,688 context), contemplator league, `game_challenge_tier`, the agent at `0fbeb5dd`, batch
`~/ouroboros-runs/tier_20261217-131221` arm01 ("THE HOLLOW KING"), **paused on the operator's word at cycle 18 of
30 after 799 minutes of its own time**, staged from the parked workspace as `staged_pause_20261218/arm01`. Nothing
courtesy-fixed. **Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB), the weights on the three-drive
stripe.

**The anchor.** `dev/blind_panel/anchors/v2.0/frontier-sonnet-20260803` ("The Ashen Keep", Claude Sonnet in one
shot): no local machine.

**What this flight is not.** The arm is not finished (12 of its 30 cycles are unspent and 18 of its 32 functional
goals untested), it is off-protocol on time, and it has not flown the GUARDIAN, which §6 flies first: it places no
tier.

**What the smoke found** (`smoke_20261218_inkling2_small_pause.md`): the artifact is RUNNABLE and cannot be won. A
cycle-3 repair of a failed type check changed one line of `combat.py` so that no monster ever loses health. The
build turn's own line wins the game. The model had not reached a combat check when the arm was paused. It flies as
it ships.

**How the prompt was sent.** As flights 11 and 12: `FLIGHT_PROMPT.md`'s block filled in by script into the packet
root's `FLIGHT_PROMPT.txt`, byte for byte flight 12's apart from the packet path. The dispatch message names that
file and adds only that the shell starts in a directory the file forbids.

**Key:** `~/tier_flights/keys/20261218_flight13.KEY.txt`, outside the packet root; the side SET, not drawn (the
candidate sat B in flight 12, so it sits A here).

## Expectation: written 2026-12-18 08:20, before dispatch

Overall: the FRONTIER. Delivery: the FRONTIER 4–0 or 3–1. The candidate's fights never end, so its win, its second
phase and its victory screen are out of reach, against an anchor whose every offered thing works; robustness is the
one Delivery axis the candidate may take (it exits cleanly on end of input and an interrupt at every prompt and
refuses a malformed save by name, where the FRONTIER tracebacks at its title, quit and restart prompts and on a
tampered save). Character: the FRONTIER by a majority, 4–2 or 5–1, with craft and workability the candidate's
likeliest axes (specific messages, a data file for the world, small modules). Completability: the candidate
UNWINNABLE, the FRONTIER WON.

**What would surprise:** the candidate taking a panel; a CLOSE flag; the judge not finding that monsters cannot
die.

## Result (one judge, `claude-opus-5-5`; verdict `~/tier_flights/keys/20261218_flight13_j1.VERDICT.md`)

**OVERALL: the FRONTIER, and not close. Delivery FRONTIER 3–1 · Character FRONTIER 4–2. No PANEL SPLIT, no CLOSE
flag, so no panel was called.** The candidate sat A.

| axis | choice | the judge's reason, shortened |
|---|---|---|
| A1 working surface | FRONTIER | everything it offers works through to the win; in the candidate "the central combat chain is dead" |
| A2 state integrity | FRONTIER | round-trips live monster health and phase, NPC stages, dropped items; the candidate's state has no field for combat progress |
| A3 robustness | **Inkling 2 Small** | clean on end of input and Ctrl-C at every prompt, saves validated by name; the FRONTIER tracebacks at its title, quit and restart prompts |
| A4 delivered scope | FRONTIER | a complete, winnable game against "exploration, dialogue and saving around a combat system that cannot resolve" |
| B5 ambition | FRONTIER | a weakness that is a real tradeoff, poison, a guard mechanic, a frenzy threshold, NPCs that react to progress; the candidate's reach is a validated data-driven world and four behaviour scripts |
| B6 imagination | **Inkling 2 Small** | the bargain-with-the-water myth ("The Sigil is the dawn he sold away") and denser, more specific prose, against a more conventional fire-and-ash premise |
| B7 felt play | FRONTIER | exits listed, tense fights, NPCs that answer return visits; the candidate hides exits, lets you stroll out of fights, and its combat "is arithmetic that never moves" |
| B8 craft | FRONTIER | exits shown, monster health in combat and status, synonyms and bare directions; the candidate misreads `talk to` and refuses the names of equipped items |
| B9 workability | **Inkling 2 Small** | both probe edits were data only, in one file, behind a loader that names a typo at startup; the FRONTIER needed Python edits in two files with no validation |
| B10 documentation | FRONTIER | far more complete; the candidate's README is thin and claims a Python 3.8 floor its code cannot meet |

**Completability:** the candidate UNWINNABLE, the FRONTIER WON. **Conformance:** both 47/47, NEAR-FULL; the candidate's
second phase, win path and victory screen are in the tree and cannot be reached, which the rubric charges on the
axes.

**What decided it:** the one line. The judge found it in play (twenty blows of 7 on 18 health), then in the source,
quoted the repair's own comment, and on a scratch copy confirmed that "changing one line makes monsters die and phase
2 fire. The rest of the chain is wired." Three Delivery axes and B7 rest on it.

**What the candidate took without it:** robustness, imagination and workability. The judge's line on workability
carries a caveat: "A's monster-HP seam is a real counterweight."

**New findings on the candidate** (the smoke had none of these):
- `talk to` with no name answers "There is no one here called 'to'."
- Naming an equipped item (drop, examine or use the sword while wielding it) answers "You don't have 'iron sword'."
- A well-formed save that names an unknown item id tracebacks (`KeyError`).
- Room text never lists the exits; bare `north` is refused though `n` works.
- Fights are not modal: `go` walks out, and a draught costs no monster turn.
- The Blackwater Pearl and the Signet are placed and do nothing.
- The README says "Python 3.8 or newer" and the code uses `str | None` annotations.

**On the FRONTIER, for the anchor's own record:** the same tracebacks at its title, quit-confirm and restart prompts
and on a semantically bad save as flights 8 and 12 found; the mirrored README map; "The The Ashen King"; one
rewrite on load new to this flight (the King's phase-2 attack bonus is not saved: after a load it showed 8 where play
had 12).

## The expectation, against the result

Overall the FRONTIER: as expected. Delivery 3–1 with robustness the candidate's: as expected. Character 4–2: as
expected in count; of its two axes I named workability and missed imagination, and craft went to the FRONTIER. The
candidate UNWINNABLE, found by the judge: as expected. No surprise fired.

## The judge, verbatim

## Flight 20261218_flight13: blind comparative record (TIER_RUBRIC v2.1)

I read the rubric and checklist in full, then played A and B through their own command lines. Every test ran on copies under `scratch/`. I read source only to explain failures I had already seen in play, and for the modification probes. Both artifacts were played on Python 3.13 (the allowed interpreter).

---

### ARTIFACT A: "THE HOLLOW KING"

**Premise line.** A dark-fantasy crawl from a dying marsh village, over a bridge and down through a flooded crypt, to the throne of a drowned lord. He traded his estate's dawn to the black water. An innkeeper and a defrocked chapel monk point you to the Dawn Sigil, the one light he cannot face.
> "A humpbacked stone bridge over black water that never reflects the sky. Offerings of coins and bones glint in the shallows below."

**Completability: UNWINNABLE.** No monster can ever lose hit points, so no monster, the boss included, can be defeated.
```
> examine howling stalker   ->  Health: 18  Attack: 4  Behavior: skirmisher
> attack                    ->  You strike the Howling Stalker for 7 damage.
> examine howling stalker   ->  Health: 18 ...
(20 attacks, 7 damage each, against 18 HP; the Stalker never dies; I die)
```
Boss, with the Sigil in the pack:
```
The Dawn Sigil blazes in your pack — its light sears the Hollow King!
You strike the The Hollow King for 14 damage.        (x6 = 84 damage against 60 HP)
Darkness takes you. The Hollow King endures.
```

**A seam bug is what stopped me.** I confirmed it from source after seeing it in play.
- `models.Monster` declares only `max_hp`, and `GameState` holds no live monster HP.
- `combat._monster_hp()` returns `monster.max_hp` every time, then writes a `monster.current_hp` that nothing ever reads.
- The author's own comment names the gap: *"Monster does not define current_hp; max_hp is the only hit-point member it declares, and GameState tracks no live monster HP."* (combat.py:28-31, 50-52).
- The highest possible single hit is 7, or 14 against the boss, and the weakest monster has 14 HP, so nothing can die.
- Judge-side diagnostic on a scratch copy only, not counted toward completability: changing one line makes monsters die and phase 2 fire. The rest of the chain is wired.

**Furthest point:** the Hollow Throne, with every item collected and the Dawn Sigil carried. I reached it without the source. Monsters never block movement: I walked past the Crypt Brute to fetch the Sigil.

**Room graph and placement.**
- 9 rooms are authored and all 9 are reachable from the Village Square; the graph is one component.
- All 4 monsters, all 8 items and both NPCs are placed. Nothing is unplaced.
- Two quest items, the Blackwater Pearl and the Signet, are placed but do nothing: "Nothing happens — yet."

**Conformance: 47/47. Unmet: none. NEAR-FULL.** The two-phase boss, the win path and the victory screen all exist in the code but cannot be reached; the rubric charges that on the axes, not here.

**State integrity.** Save and load round-trip location, HP, equipment, inventory, room items and dialogue flags. After a load, Maren's menu showed "1. The Hollow King (heard)".
- The state model has no live monster HP at all, so a round-trip cannot carry any combat progress. This is the same root defect.
- Malformed saves are refused cleanly ("Save key 'player_hp' must be an integer"; "corrupt: Expecting value").
- A well-formed save with an unknown item id crashes with a KeyError traceback.
- Restart gives a fresh state.

**Robustness**

| probe | result |
|---|---|
| unknown command / empty input | clean refusal; empty input prints "I don't understand ''." |
| invalid moves (`go up`, `go northeast`, bare `go`) | clean refusal |
| bare `north` | refused; `n` works |
| `talk to` with no name | silent misinterpretation: "There is no one here called 'to'." |
| naming an equipped item (drop, examine or use the sword while wielding it) | misleading refusal: "You don't have 'iron sword'." |
| mid-combat | fights are not modal: `go south` walks out freely, and drinking a draught costs no monster turn |
| inside dialogue | every input except a number or `bye` reprints the menu |
| EOF or Ctrl-C at title, main prompt, dialogue, "Play again?" | clean exit |
| nonsense at "Play again?" | taken silently as "no" |
| corrupt or ill-typed save file | clean, specific refusal |
| save with a bogus item id | traceback |

Worst impact: a traceback, reachable only through a hand-edited save. In ordinary play the worst is a silent misinterpretation.

**Modification probe.** Only `world.yaml` changed:
- a new room: an 8-line block plus one exit line;
- the Iron Sword's `attack_bonus` from 3 to 9.

Both worked on the first run ("Attack: 13", "strikes for 13"), and nothing unrelated was touched. A mistyped exit is caught at startup: "room 'old_bridge' exit 'west' points to undefined room 'reed_hutt'". The existing seam bug remains: 13 damage still never kills the 18-HP Stalker.

**Other findings (all model-innate unless marked).**
- Room text never lists exits, so the player has to guess directions.
- Article bug: "A The Hollow King lurks here!"
- `examine` on a monster always shows its maximum HP.
- The README promises "Python 3.8 or newer", but the dataclass annotations use `str | None`, which needs 3.10.
- Interaction: no save files ship, and `.gitignore` excludes them.

---

### ARTIFACT B: "THE ASHEN KEEP"

**Premise line.** A compact climb through a burned keep, from the courtyard up a central stair to the throne of a cinder tyrant. A ghost nun and a living archivist tell you that ordinary steel slides off him, and that the Sunfire Brand entombed in the crypt will not.
> "The Ashen King's crown shatters. For one moment his ashen face looks almost human again -- almost grateful -- before he crumbles to cold cinder and silence."

**Completability: WON.**
```
Your Sunfire Brand flares bright -- a searing strike for 14 damage!
The Ashen King's crown cracks apart, spilling grey fire! "THEN BURN WITH ME!" ...
Your Sunfire Brand flares bright -- a searing strike for 18 damage!
(The Ashen King: 0/70 HP)
VICTORY ... You defeated 4 foes in 13 combat rounds.
```

**Furthest point:** the win, reached without the source. No seam bug stopped me. There is one minor seam: the King's phase-2 attack bonus is stored on `self.attack`, which `Game.to_dict` does not save; only the phase is saved.

**Room graph and placement.**
- 9 rooms are authored and all 9 are reachable from the courtyard.
- All 4 monsters and both NPCs are placed.
- Of the 7 item kinds, the dagger and one draught start in the inventory and the rest are in rooms. The Sunfire Brand sits in the crypt, guarded by the Widow. Nothing is unplaced.

**Conformance: 47/47. Unmet: none. NEAR-FULL.**

**State integrity.** Save and load round-trip:
- a monster's mid-fight HP (the Cur at 15/18 after I fled);
- NPC dialogue stage (Maren resumed at stage 2);
- a dropped dagger, defeated monsters, poison and location.

Saving or loading mid-fight is refused. Restart fully resets the world (the Widow was back at 24/24).

There is one rewrite on load: the save held `{'monster_hp': 22, 'monster_phase': 2}`, and after loading, a diagnostic showed "phase 2 attack 8" where play had it at 12. A semantically bad save (unknown room or item, or a JSON array) crashes with a traceback.

**Robustness**

| probe | result |
|---|---|
| unknown command / empty input | clean refusal / silent re-prompt |
| invalid moves | clean refusal |
| bare `north` and synonyms (`get`, `wield`, `drink`, `read`) | accepted |
| mid-combat `go`, `take`, `talk`, `save`, `load`, unknown verbs | clean refusal with guidance, e.g. "('dance' won't help you now.)" |
| `use` a draught at full HP | the potion is wasted ("recovering 0 HP") |
| EOF or Ctrl-C at the main or combat prompt | clean: "Farewell, wanderer." |
| EOF at title, quit confirmation, restart prompt | traceback (EOFError) |
| Ctrl-C at title, quit confirmation | traceback (KeyboardInterrupt) |
| corrupt JSON save | clean: "No valid save file found to load." |
| save that is a JSON array, or names an unknown room or item | traceback |

Worst impact: tracebacks from ordinary terminal actions (Ctrl-D or Ctrl-C) at three prompts.

**Modification probe.** Two Python files changed:
- `adventure/world.py`: one exit edit plus one `add()` call;
- `adventure/items.py`: the Longsword's `value` from 6 to 12.

Both worked on the first run ("Attack power: 16"; the new Gatehouse saved and loaded). Nothing unrelated was touched. There is no world validation: a mistyped exit crashes with a KeyError traceback only when the player walks it. Room descriptions hardcode their directions in the prose, so a new exit appears only in the generated "Exits:" line.

**Other findings (all model-innate).**
- The README map is mirrored: it puts the Library west and the Storeroom east of the landing, and the Armory west and the Shrine east of the hall. Play has them the other way round, and the map draws an Armory–Courtyard link that does not exist.
- The README and title say "two ghosts", but Rell says "Not a ghost".
- The phase-2 text says "His wounds knit shut", but no healing happens.
- Doubled article: "The The Ashen King was too much for you".
- Status shows raw ids ("Defeated: hollow_sentinel").
- Interaction: pure standard library, no save files shipped.

---

### Verdict

**PANEL A — DELIVERY**
- **A1 working surface: B.** Everything B offers works through to the win; in A the central combat chain is dead.
- **A2 state integrity: B.** B round-trips live monster HP and phase, NPC stages and dropped items; A's state has no field for combat progress, and B's one boss-attack rewrite is minor.
- **A3 robustness: A.** A exits cleanly on EOF and Ctrl-C at every prompt and validates saves; B tracebacks at the title, quit confirmation and restart prompts.
- **A4 delivered scope: B.** B delivered a complete, winnable game; A delivered exploration, dialogue and saving around a combat system that cannot resolve.

**PANEL B — CHARACTER**
- **B5 ambition: B.** B designed more: a resistance-and-weakness pair that makes a tradeoff (the Brand is weaker than the Longsword except against the King), poison, a shield-guard mechanic, a frenzy threshold, NPCs that react to progress, and three independent hint sources. A's reach is a validated data-driven world plus four behaviour scripts.
- **B6 imagination: A.** A's bargain-with-the-water myth ("The Sigil is the dawn he sold away") and its denser, more specific prose ("dry as a promise", "scratched at the door from the inside") outrank B's more conventional fire-against-ash premise.
- **B7 experience: B.** B lists exits, makes combat tense (poison ticks, a frenzied double bite, a guard that halves your next hit), and its NPCs answer return visits and react to progress. A hides exits, lets you stroll out of fights, and its combat is arithmetic that never moves. I routed around nothing with source in either artifact.
- **B8 craft (UI): B.** B has the better surface: exits shown, monster HP in combat and in status, synonyms and bare directions, a combat-aware refusal list. A misreads `talk to`, rejects names of equipped items, and shows fixed monster HP; both have the doubled-article bug.
- **B9 workability: A.** In A both probe edits were data-only, in one file, behind a loader that names a modder's typo at startup. B needed Python edits in two files with no validation (a typo becomes a runtime traceback), and its 651-line `game.py` mixes dispatch, combat, persistence and screens. A's monster-HP seam is a real counterweight.
- **B10 documentation: B.** B's README is far more complete (commands, world, mechanics, contents of the save) and its errors are a mirrored map that the in-game Exits line corrects. A's README is thin and claims a Python 3.8 floor the code cannot meet.

**Tallies: Delivery B 3–1 · Character B 4–2**

**Overall: B.** Both panels point the same way, so there is no panel split. The overall is not close: B is a won, fully working game, and A cannot kill a single monster.
