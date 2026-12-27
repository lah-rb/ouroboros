# Flight 47 (2026-12-27): the sandboxed judge driver's validation flight — the GUARDIAN over Inkling 2 Small, the same card as the three subagent judges gave that morning

The operator, on judges that start with the dispatching session's memory in their context: "would scripting claude
-p similar to how the claude bosses work or did you have a different direction in mind?" The direction taken is
`claude -p` in the sandboxed form of the Claude Code build driver of 2026-12-19: a judge needs Bash, and it must
not be able to see the repository. `dev/blind_panel/judge_cc/` (branch `judge-cc`) was that driver when this flight
flew; the same day it moved to `agent/tier/flight/` under the `tier flight` command, whose README has the method,
the probe and the limits. This flight is its first real packet. **It places nothing, and it does not
change how flights are dispatched: that is the operator's decision.**

**The flight.** GUARDIAN (`anchors/v2.0/guardian-gptoss-20261219`) against Inkling 2 Small's artifact
(`tier_20261217-131221` staged_pause arm 1), the pair with the most cards to hold it against. Packet
`~/tier_flights/20261227_flight47`, built from this branch at `ce240a4d`: the v2.2 card, with one new wall (send
long output to a file under scratch/). Side drawn (Inkling A, the GUARDIAN B); both artifact directories equal
their sources before and after. `run_judge.py --probe` on the packet passed before launch: the packet writable, the
interpreter running with yaml; unreadable: the repository, the run directories, the keys, 102 sibling packets, the
dispatching session's scratch area, the data drives, the docker socket, and everything in Claude Code's state but
the sign-in. Then `run_judge.py <packet> j1 --model claude-opus-5-6 --budget 8 --wall 30m`.

**Pre-registered (`~/tier_flights/keys/20261227_flight47.RECORD.md`):** the card of round 2's w1, w3 and w4 (gate ONLY
the GUARDIAN and deciding; Delivery 2–2, Character 5–1 to Inkling; no CLOSE; every step within one); a verdict
file with a CARD block; the stream naming `claude-opus-5-6`; no permission denials; no disclosure of output saved
outside the packet; three to ten minutes; two to six USD.

## Result

**The run.** Exit 0, a verdict with its card. Model in the stream: `claude-opus-5-6` (CLI 2.1.301). 131.7 seconds,
23 turns, 22 tool calls (19 Bash, 3 Read), no permission denial, 15,833 output tokens (3,994 thinking), 734,091
read from cache, 101,804 written to it, cost estimate 1.28 USD. No tool call names a path outside the packet (the
stream was searched for the repository, the run directories, the keys, Claude Code's state, docker, localhost and
git), and the verdict discloses no output saved outside it: the first card of the day's twenty-eight to have none
to disclose by construction. Faster and cheaper than expected (2.2 minutes, 1.28 USD).

**The card, beside the three subagent judges of that morning on the same pair and the same card wording.**

| axis | flight 47 (sandboxed process) | w1 | w3 | w4 |
|---|---|---|---|---|
| main job | GUARDIAN COMPLETES · Inkling BLOCKED at step 2 | the same | the same | the same |
| A1 working surface | GUARDIAN, far | GUARDIAN, far | GUARDIAN, far | GUARDIAN, far |
| A2 state integrity | Inkling, **significant** | Inkling, near (mixed) | Inkling, near (mixed) | Inkling, near |
| A3 robustness | Inkling, significant | Inkling, significant | Inkling, significant | Inkling, significant |
| A4 delivered scope | GUARDIAN, far | GUARDIAN, far | GUARDIAN, far | GUARDIAN, far (mixed) |
| B5 ambition | Inkling, significant | Inkling, significant | Inkling, significant | Inkling, significant |
| B6 imagination | Inkling, far | Inkling, far | Inkling, far | Inkling, far |
| B7 felt play | GUARDIAN, far (mixed) | GUARDIAN, far (mixed) | GUARDIAN, significant (mixed) | GUARDIAN, significant (mixed) |
| B8 craft | Inkling, significant (mixed) | Inkling, significant (mixed) | Inkling, significant | Inkling, significant (mixed) |
| B9 workability | Inkling, significant | Inkling, significant | Inkling, significant | Inkling, significant |
| B10 documentation | Inkling, significant | Inkling, significant | Inkling, significant | Inkling, significant |
| tallies | Delivery 2–2 · Character 5–1 to Inkling | the same | the same | the same |
| gate | ONLY the GUARDIAN; decides; own weighing agrees | the same | the same | the same |
| overall | the GUARDIAN, far | far | far (mixed) | significant |
| flags | no strict split; not CLOSE | the same | the same | the same |

Ten directions of ten, and nine steps of ten equal to at least two of the three; state integrity is one step
further apart on this card (the judge charges the anchor's overwritten saves and leaked boss strength more).
A judge with no memory of this project in its context, and one with it, wrote the same card.

**What it shows, and what it does not.** The driver runs a real flight end to end, and its walls held as facts.
It is ONE flight: it does not show how the driver behaves at a usage limit, with the sign-in renewed mid-run, or
with several judges at once (two probes ran together; two judges have not). The limits in the driver's README
stand, the first of them that the judge and any artifact code it runs can read the sign-in file with the network
open.

## What followed (the same day)

The operator: "The cost you mention is worth the separation. If this could be merged into the tier function with
options to specify the challenger, the standard (FLOOR, GUARDIAN, FRONTIER, etc), and the judging model that would
be a win for consistancy. With what I see, I think it is right to switch and integrate in to the framework and
instruction." The driver became `ouroboros.py tier flight prepare | fly | panel | show`; METHODS.md 3a, the flight
prompt's preface and the rubric's section 6 say a judge is its own sandboxed process. This flight was run with the
driver directly, by hand, before that command existed.
