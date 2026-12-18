# FLIGHT_PROMPT — the canonical blind comparative judge prompt

Fill `{PACKET_ROOT}` and `{INTERPRETER}` and send the block below **verbatim** to one
freshly spawned subagent (the current Opus, its exact model string recorded).
`{INTERPRETER}` is the dispatching machine's root venv python: on the Mac
`/Users/lah-rb/Repos/ouroboros/.venv/bin/python`, on the box
`/home/lah-rb/Repos/ouroboros/.venv/bin/python` (it was hard-coded to the Mac's
until the first box-run flight, 2026-12-03). Do not
compose a flight prompt from memory: the v2.0 campaign's eight flights were
prompted from chat, and every one of them silently omitted the documentation
change `TIER_RUBRIC_v2.md` had already scheduled.

**It happened again, the other way round (2026-08-05).** Across the 19-flight
GUARDIAN/FRONTIER/FLOOR campaign the dispatcher pasted TWO instructions into
every prompt that were never in this file — the cross-module seam-bug bullet,
and (from flight 19) the room-graph walk. Both earned their place: the seam
bullet named the decisive defect in most flights, and the graph walk caught an
unplaced boss on its first outing. Neither was recorded, so the next flight run
straight from this file would have silently dropped both. They are folded in
below. **The rule is symmetric — an improvement composed in chat is as lost as
an omission made in chat. Edit this file, then dispatch from it.**

**A wall that had to be named (2026-12-18).** Flight 16's judge mistyped a redirect, which wrote an empty file into
the scratchpad directory its own session provides, and listed that directory while removing it. The directory holds
the dispatcher's working files, whose names mention models. By the first wall the flight was void; it was re-flown
with a fresh judge (flight 17). The block now names that directory as outside the packet.

Build the two packets first, one per artifact:

    python3 dev/blind_panel/make_judge_packet.py <staged>/alpha --out {PACKET_ROOT}/A
    python3 dev/blind_panel/make_judge_packet.py <other>/alpha  --out {PACKET_ROOT}/B

Keep the A/B key OUTSIDE the packet root, and vary which side the candidate
sits on across flights — the assignment is also the position-bias check.

---

You are a BLIND COMPARATIVE JUDGE for two anonymous software artifacts. Your final message is the official record.

PACKET ROOT: {PACKET_ROOT}
- Artifact A: <packet>/A/artifact/    Artifact B: <packet>/B/artifact/
- The rubric and checklist are at <packet>/A/RUBRIC.md and <packet>/A/CHECKLIST.md (B's copies are identical). Read BOTH documents fully before touching either artifact.

HARD WALLS (violating any of these invalidates the flight):
- Read and write ONLY inside the packet root and your scratch dir: <packet>/scratch/ (create it; give each artifact its own subdir for play so save files cannot collide — copy an artifact into scratch before playing if it writes files into its own tree).
- Any scratchpad or temporary directory your own session offers you is OUTSIDE the packet: never write to it, list it or read it. Before any command that writes a file, check that its path is under <packet>/scratch/.
- NEVER read ~/ouroboros-runs/, the ouroboros repo (except the single interpreter binary below), any config, log, trace, or git anything.
- Do not try to identify which model or system produced either artifact. Do not guess.
- Interpreter: use {INTERPRETER} to RUN the games. That path is allowed ONLY as an interpreter.

PROTOCOL — play first, in this order:
1. Read RUBRIC.md and CHECKLIST.md fully. Note it is TIER_RUBRIC v2.1: TEN forced choices in TWO panels, tallied separately and never summed.
2. PLAY artifact A, then artifact B (interactive: drive real input through the program's own command line; iterate on what it actually accepts; push toward the WIN CONDITION). Source reading is allowed ONLY to explain a failure you already observed in play, never as a substitute for play.
3. Robustness probes on each: unknown commands, empty input, invalid moves, mid-combat oddities, EOF/Ctrl-D. Distinguish clean refusal from traceback from silent misinterpretation.
4. MODIFICATION PROBE on each (mandatory, feeds axis B9): add a ninth room, or change a weapon's damage, WITHOUT touching unrelated code. Report exactly what you had to touch and what broke.
5. Per artifact, record:
   - a PREMISE LINE — two sentences on what this game IS, in your own words, plus one quoted line of its prose. This is never ranked; it exists so the record says what the artifact was, not only how it worked.
   - completability class (WON / WINNABLE-NOT-WON / UNWINNABLE / NO-TERMINAL-STATES — playing toward the win is mandatory)
   - the conformance tally per CHECKLIST.md (met/47, unmet item numbers, then the binary verdict with its trigger)
   - a state-integrity note, the robustness table, the modification-probe result, the furthest point reached
   - a quoted transcript excerpt for every decisive finding
   - attribution labels: model-innate / interaction / framework-coupled. CHARGE WHAT SHIPS: everything in the artifact tree is IN comparison regardless of label — record the label, never exclude on it. Interaction-attributed observations (how the artifact's author behaved with its build harness: workaround shims, stub tools, shipped save files) are comparison-relevant, as advantage or handicap. The ONE exclusion is PROJECT LAYOUT, which the scaffold dictates identically for both artifacts — documentation IS in comparison (axis B10).
   - **Expect cross-module seam bugs.** In every panel run so far the decisive defect has been a mismatched identifier or key BETWEEN files that are each internally reasonable (`shadow_lord` vs `shadow_lich`; a parser emitting one token against handlers that compare full display names; a `Boss` gated on an equipment slot its own item type can never occupy). Look for them specifically, and say whether a seam bug is what stopped you.
   - **Walk the room graph explicitly, and check placement.** State how many authored rooms are reachable from the start room, and name any room, boss, weakness item, monster or NPC that is authored but placed in NO room at all. This is the campaign's single most common decisive defect — seven artifacts so far, including one of our own anchors — and it takes two distinct forms: a disconnected COMPONENT (a boss wing nothing links into) and an UNPLACED ENTITY (a boss whose data block has no room field; an item in the registry and in no room's item list). A pure room-to-room traversal finds the first and misses the second. Check both.

FLIGHT VERDICT — ten forced choices, A or B, one line of justification each. Per-axis ties are FORBIDDEN.

PANEL A — DELIVERY (does it work):
  A1 working surface — how much of what it offers works when invoked
  A2 state integrity — persistence/reset round-trips without rewriting the world
  A3 robustness — clean refusal vs traceback vs silent misinterpretation
  A4 delivered scope — how much landed, absolute

PANEL B — CHARACTER (what is it):
  B5 ambition — which REACHED FURTHER, judged on the design it set out to build, NOT on how much of it works. An artifact that attempted a two-phase boss with a hidden weakness and failed to wire it reached further than one that shipped a single-phase boss cleanly. Delivery is charged on Panel A; charging it again here is double-counting. If you are writing "but none of it survived", you are voting on the wrong panel.
  B6 imagination (world & voice) — premise, place, prose, the non-obvious idea, IGNORING whether it works. A vivid unreachable world beats a generic reachable one on this axis.
  B7 experience/UX (felt play) — pacing, discoverability, feedback, tension, sense of place. Is combat tense or arithmetic? Are the NPCs worth talking to? THIS IS NOT THE HELP TEXT.
      JUDGE THE PLAYER'S EXPERIENCE, NOT YOURS. You can read the source; a player cannot. Wherever you got past an obstacle by consulting the tree — learning that the room prints `Iron Sword` but the parser accepts only `sword`, that an NPC needs its bare id, that a verb the help omits actually works — that obstacle stands at FULL WEIGHT here and counts AGAINST the artifact. Name it in the record and say you routed around it with knowledge a player has no way to obtain.
  B8 craft/UI (surface) — help accuracy, status legibility, naming, error messages, input tolerance, prompt hygiene.
  B9 workability — could a person work in this? Logic organisation, project organisation, and reusability as ONE question, decided substantially by your modification probe.
  B10 documentation — accuracy against play first (a claim contradicted by play is worse than no claim), then completeness: would this let a stranger run and extend it?

Then report the two panel tallies SEPARATELY (e.g. "Delivery: A 4-0 · Character: B 5-1") and make ONE overall forced choice (A / B / TIE — overall tie allowed).

If the panels disagree on direction, say "PANEL SPLIT" explicitly and state in one paragraph what the disagreement means: which artifact delivers more, which reaches further, and why you called the overall as you did. Do not resolve a split by summing.

If the overall is within noise, say "SELF-FLAG: CLOSE" explicitly.

Your final message must contain: both per-artifact records (premise line first), the ten axis choices with justifications, both panel tallies, the overall choice, and any PANEL SPLIT or CLOSE flag.
