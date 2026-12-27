# guardian-gptoss-20261219 — the GUARDIAN since 2026-12-19

Promoted on the operator's word (2026-12-19): "Accept the new artifact as the guardian and archieve the august
version next to the previous guardian." It replaces `guardian-gptoss-20260803`, which stays beside it, retired,
with the candidate of 2026-08-19.

## Provenance
- Source: the Mac's `tier_20261219-101910/staged/arm01/alpha`, a byte-identical copy taken without macOS metadata
  (every file's sha256 checked against the Mac's tree). The staged litter is kept (`out.txt`, a capture of its own
  title screen): an anchor is CHARGED AS IT SHIPS.
- Producer: gpt-oss-120b-a5, grinder league, on the Mac (Apple M1 Ultra, 128 GiB), default top phase, stopped at
  its two-hour inspection: 122 min, 58 cycles, 29 of 37 goals (functional 22 of 30), 0 degenerate cuts.
- Framework: `67c68e09` on the side branch `functional-survey` (the main line of that day plus the functional
  survey, forced on for this arm). The survey confirmed 12 of 29 goals in one session that reached the victory
  screen; the one-by-one sweep tested the rest it got to.
- "The Ancient Temple": seven modules, 764 lines, rooms in `world.yaml`, everything else in `world.py`.

- **Where `out.txt` came from (found 2026-12-19, after the promotion):** not from the model's build. A stored
  regression check of one of the mission's goals is `printf '1\n' | timeout 30 python3 main.py > out.txt && grep -qF … out.txt`,
  and the framework's run of it left the file in the workspace. The anchor keeps it, as it shipped; the
  framework has since stopped leaving a check's files behind (the cold floor, `05923d46`).

## Why it is the anchor
Two blind flights against the sitting anchor, one Opus judge and one Fable judge, the sides mixed, gave the same
ten votes: Delivery 4–0, Character 3–3 (this artifact: ambition, felt play, documentation; the old anchor:
imagination, and narrowly surface craft and workability), no split, not CLOSE. It is WON without the source at 47
of 47; the old anchor is UNWINNABLE at 41 of 47 (eight judges). Same model, same wall: the difference is the
framework. Record: `dev/blind_panel/records/flight_20261219_gptoss_survey_vs_guardian.md` (flights 23 and 24) and
`smoke_20261219_gptoss_mac_survey.md`.

## Known defects (charged in the flights; read before using this anchor)
- Nothing guards anything: no monster attacks first, and every room's gear can be taken beside it.
- The win is short and safe: with the Amulet of Light the boss falls in two blows (four without the sword), and his
  second phase begins and ends on the same turn. Without the amulet he cannot be hurt.
- Each restart in one process leaves the boss stronger (7, 10, 13, 16 a blow): the second phase raises his attack
  in a table every game shares.
- The game saves after every turn, so a `load` in play changes nothing; the title menu's Load Game restores the
  world, but not the opened secret wall and not a wounded monster's health.
- A dropped sword stays equipped. An elixir used at full health is consumed.
- No inventory command; full names are required (`take elixir` fails); `save`, `load` are missing from `help`; the
  parser accepts `restart` and nothing handles it.
- Tracebacks: end of input at the title menu and at "Play again?", Ctrl-C at any prompt, and a start from another
  directory (`world.yaml` is looked up in the current one).
- The shrine's description promises a priest who is in no room; the Secret Chamber is empty.
- README: `talk <npc>` is refused (`talk to`), and it says `world.yaml` holds the items, people and monsters.
- Found by flight 38's judge (2026-12-27): the treasury is described as "locked behind a riddle" and has neither
  riddle nor lock; a new game overwrites the old save after one command; `attack <anything>` ignores the name it
  is given.
- Found by the judges of flights 39 to 44 (2026-12-27), each by more than one: the damage line reports the blow
  before armour ("strikes back for 6" when 3 is lost); `attack <name>` hits whatever stands in the room; a corrupt
  save prints the exception's text and a new game then overwrites the file; a wrong exit in `world.yaml` loads
  silently and raises `KeyError` when walked; the README points at a requirements file that is not there; `quit`
  asks "Play again?".

## Its FRONTIER card (flight 38, 2026-12-27)
One Opus judge, the side drawn: **the FRONTIER, Delivery 4–0 · Character 6–0, no split, not close.** Both WON at 47
of 47. This is the card of the artifact that is the tier-1 boundary: it takes no axis from the FRONTIER. The
nearest was B9 workability (its YAML rooms are the easier to extend). Record:
`dev/blind_panel/records/flight_20261227_guardian_vs_frontier.md`.

## Flights as the anchor against re-flown rows (2026-12-27, flights 39 to 44)
Lost to GLM-5.3 full (1–3 / 0–6), Muse on the rig (1–3 / 1–5), MiMo-V2.6-Flash exact (0–4 / 0–6) and lean 1
(1–3 / 0–6) and DeepSeek-V4.1-Flash-1214's structural artifact (0–4 / 0–6), none close. Took the overall from
Inkling 2 Small 3–0 across a panel, CLOSE ×3, on cards of Delivery 2–2 and Character 1–5: Inkling's game cannot be
won. The axes it took from the winners: state integrity twice (saves that hold no room contents), working surface
and documentation once. Record: `dev/blind_panel/records/flight_20261227_six_vs_todays_guardian.md`.
