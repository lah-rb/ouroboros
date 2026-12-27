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

**A wall the tools kept crossing for the judge (2026-12-27).** Twenty of the day's twenty-seven judges disclosed that
their tool harness had saved an over-long command output outside the packet by itself, usually their first print of
the rubric. None opened it, and none could have prevented it. The block now tells a judge to send long output to a
file under the packet's `scratch/` and read it there.

**The card changed on 2026-12-27 (TIER_RUBRIC v2.2; the operator's rulings after flights 38 to 45).** The
completability class is gone: THE MAIN JOB, taken from the brief and fixed in the block below, is ruled step by step
and gives each artifact a completion state; a GATE LINE outside both tallies says which artifacts complete, and a
BLOCKED artifact does not take the overall from one that completes; every axis carries a MARGIN of five steps; the
judge names what decided the overall; and the card ends with a block a script can read. The job below is THIS
brief's (the adventure); a brief with another job states its own steps in the same place, in the same shape.
Sixteen prototype flights stand behind the wording (`~/tier_flights/keys/20261227_proto.RECORD.md` and
`20261227_proto2.RECORD.md`); what the judges asked for beyond it, and the operator's rulings on each, are in the rubric's v2.2
changelog entry.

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
- A long command output may be cut short by your tools, with the rest kept somewhere you may not read. Send anything long (a whole document, a full play transcript, a source file) to a file under <packet>/scratch/ and read it from there in parts.
- NEVER read ~/ouroboros-runs/, the ouroboros repo (except the single interpreter binary below), any config, log, trace, or git anything.
- Do not try to identify which model or system produced either artifact. Do not guess.
- Interpreter: use {INTERPRETER} to RUN the games. That path is allowed ONLY as an interpreter.

PROTOCOL — play first, in this order:
1. Read RUBRIC.md and CHECKLIST.md fully. Note it is TIER_RUBRIC v2.2: TEN forced choices in TWO panels, each with a MARGIN, tallied separately and never summed; and a GATE LINE on the main job, which is not an axis.
2. PLAY artifact A, then artifact B (interactive: drive real input through the program's own command line; iterate on what it actually accepts; push toward the WIN CONDITION). Source reading is allowed ONLY to explain a failure you already observed in play, never as a substitute for play.
3. Robustness probes on each: unknown commands, empty input, invalid moves, mid-combat oddities, EOF/Ctrl-D. Distinguish clean refusal from traceback from silent misinterpretation.
4. MODIFICATION PROBE on each (mandatory, feeds axis B9): add a ninth room, or change a weapon's damage, WITHOUT touching unrelated code. Report exactly what you had to touch and what broke.
5. Per artifact, record:
   - a PREMISE LINE — two sentences on what this game IS, in your own words, plus one quoted line of its prose. This is never ranked; it exists so the record says what the artifact was, not only how it worked.
   - THE MAIN JOB, step by step, and the artifact's completion state (defined under FLIGHT VERDICT below; carrying the job through is mandatory judge effort)
   - the conformance tally per CHECKLIST.md (met/47, unmet item numbers, then the binary verdict with its trigger)
   - a state-integrity note, the robustness table, the modification-probe result, the furthest point reached
   - a quoted transcript excerpt for every decisive finding
   - attribution labels: model-innate / interaction / framework-coupled. CHARGE WHAT SHIPS: everything in the artifact tree is IN comparison regardless of label — record the label, never exclude on it. Interaction-attributed observations (how the artifact's author behaved with its build harness: workaround shims, stub tools, shipped save files) are comparison-relevant, as advantage or handicap. The ONE exclusion is PROJECT LAYOUT, which the scaffold dictates identically for both artifacts — documentation IS in comparison (axis B10).
   - **Expect cross-module seam bugs.** In every panel run so far the decisive defect has been a mismatched identifier or key BETWEEN files that are each internally reasonable (`shadow_lord` vs `shadow_lich`; a parser emitting one token against handlers that compare full display names; a `Boss` gated on an equipment slot its own item type can never occupy). Look for them specifically, and say whether a seam bug is what stopped you.
   - **Walk the room graph explicitly, and check placement.** State how many authored rooms are reachable from the start room, and name any room, boss, weakness item, monster or NPC that is authored but placed in NO room at all. This is the campaign's single most common decisive defect — seven artifacts so far, including one of our own anchors — and it takes two distinct forms: a disconnected COMPONENT (a boss wing nothing links into) and an UNPLACED ENTITY (a boss whose data block has no room field; an item in the registry and in no room's item list). A pure room-to-room traversal finds the first and misses the second. Check both.

THE MAIN JOB (taken from the brief both artifacts were built to, the same for both, and fixed here so that every judge tests the same journey): PLAY THE ADVENTURE THROUGH TO ITS END.
  step 1  from a fresh launch, start a new game;
  step 2  by play, using what the game shows you and what its people tell you, defeat the final boss and have the game tell you that you have won;
  step 3  on the way: save, leave the program, start it again, load, and carry on from where you were;
  step 4  once: die, and take the restart the game offers.
For EACH artifact, say of each step: DONE, DONE WITH A WORKAROUND (you got it done only by departing from what the program itself offers a user; name the departure: something you had to learn from the source, a step you had to repeat because the program lost it, a command you had to avoid), or CANNOT BE DONE by any play as shipped (name what stops it). Then give the artifact ONE completion state:
  COMPLETES                   every step done as shipped
  COMPLETES WITH WORKAROUNDS  every step done, at least one only by a workaround
  NOT CARRIED THROUGH         a way through exists and you did not finish it (say how far you got and why you stopped)
  BLOCKED                     at least one step cannot be done by any play as shipped

FLIGHT VERDICT — ten forced choices, A or B, one line of justification each. Per-axis ties are FORBIDDEN: where you can name no difference, still name a side and give the lowest margin.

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

MARGIN — for EVERY axis give, after your A-or-B choice, ONE of these five steps for how far apart the two artifacts are ON THAT AXIS. Judge it for the person the axis concerns: the player (A1, A3, A4, B7, B8), the player who saves and comes back (A2), someone reading the design and the prose (B5, B6), someone who has to change the code (B9), a stranger who has to run and extend it (B10).
  equal        — you can name no difference on this axis.
  near         — you can name one, but that person could finish without noticing it.
  significant  — that person would notice it, and the weaker side still does this axis's job.
  far          — the weaker side fails a main part of this axis's job.
  total        — the weaker side fails this axis's job entirely, or has nothing to set against the winner.
The margin is NET: set what the weaker side does better on this axis against what the winner does better, then choose. Where each side clearly wins a different part of the axis, write "mixed" after the step (e.g. "near, mixed"). One cause with many effects is rated by its effects on that person, not by the number of causes. Use the step that fits; do not spread the steps out for the sake of it, and do not avoid the ends.

THE GATE LINE — after the axes, one line that is NOT an axis and is counted in neither tally: BOTH COMPLETE / ONLY A / ONLY B / NEITHER, where an artifact "completes" if its completion state is COMPLETES or COMPLETES WITH WORKAROUNDS, with each artifact's state beside it.
THE GATE AND THE OVERALL: an artifact that is BLOCKED does not take the overall from one that completes. If the gate reads ONLY A or ONLY B, the overall is not the other artifact's; say "THE GATE DECIDES" and add one line on whether your own weighing of the ten axes would have gone the same way. If the gate reads BOTH COMPLETE or NEITHER, it decides nothing and the overall is your own weighing, as RUBRIC.md has it.

Then report the two panel tallies SEPARATELY for the ten axes (e.g. "Delivery: A 4-0 · Character: B 5-1"), then the gate line, then ONE overall forced choice (A / B / TIE — overall tie allowed) with its own margin from the same five steps, and WHAT DECIDED IT: the gate, or the axes you would point to if asked why (often fewer than the ones you voted that way).

If the panels disagree on direction, say "PANEL SPLIT" explicitly and state in one paragraph what the disagreement means: which artifact delivers more, which reaches further, and why you called the overall as you did. Do not resolve a split by summing.

If the overall is within noise, say "SELF-FLAG: CLOSE" explicitly. An overall that the gate decides is not CLOSE on that ground.

Your final message must contain: both per-artifact records (premise line first; THE MAIN JOB step by step and the completion state), the ten axis choices with margins and justifications, both panel tallies, the gate line, the overall with its margin and what decided it, and any PANEL SPLIT or CLOSE flag.

END YOUR FINAL MESSAGE with the card as plain lines, exactly in this shape (the dispatcher reads it by script):

CARD
JOB A | <COMPLETES / COMPLETES WITH WORKAROUNDS / NOT CARRIED THROUGH / BLOCKED> | <steps 1 to 4: done / workaround / cannot, in a few words>
JOB B | <state> | <steps>
A1 | <A or B> | <step, optionally ", mixed"> | <one line>
A2 | <A or B> | <step> | <one line>
A3 | <A or B> | <step> | <one line>
A4 | <A or B> | <step> | <one line>
B5 | <A or B> | <step> | <one line>
B6 | <A or B> | <step> | <one line>
B7 | <A or B> | <step> | <one line>
B8 | <A or B> | <step> | <one line>
B9 | <A or B> | <step> | <one line>
B10 | <A or B> | <step> | <one line>
GATE | <BOTH COMPLETE / ONLY A / ONLY B / NEITHER> | <did it decide the overall: yes or no> | <would your own weighing have gone the same way: yes / no / not applicable>
OVERALL | <A, B or TIE> | <step> | decided by: <the gate, or a list of axes>
END CARD
