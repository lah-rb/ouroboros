# flight 23 — gpt-oss-120b-a5 of 2026-12-19 (the Mac, the functional survey on) beats the GUARDIAN, its own artifact of 2026-08-01: Delivery 4–0 · Character 3–3, one judge, not close

The operator (2026-12-19): "Plus, we probably need to see if it can beat the current guardian artifact. We have seen
a lot of changes since its last run."

**Flight.** One Opus judge, blind, the canonical prompt (`FLIGHT_PROMPT.txt` in the packet, flight 22's apart from
the path). Packet `~/tier_flights/20261219_flight23`: A = the GUARDIAN anchor
(`dev/blind_panel/anchors/v2.0/guardian-gptoss-20260803`), B = the candidate (the Mac's
`tier_20261219-101910/staged/arm01`, copied to the rig), the key outside the packet. The last candidate to fly the
GUARDIAN sat A (flight 21), so this one sits B.

**Machine:** the candidate was made on the Mac (Apple M1 Ultra, 128 GiB); the anchor's machine is not recorded.

**The candidate:** `smoke_20261219_gptoss_mac_survey.md`. Nothing courtesy-fixed.

**Pre-registered (written before dispatch, never revised):**
- **Overall: the candidate, ~70 %.** It can be won and the anchor cannot (six judges: UNWINNABLE, 41 of 47).
- **Delivery: the candidate 3–1 or 4–0, ~65 %.** Robustness is the axis it may lose or draw: it tracebacks on
  Ctrl-C and on end of input at its title menu.
- **Character: the candidate takes at least three of six, ~50 %.** Its world is thin (one line a room, one line a
  person, a boss that falls in two blows), and the anchor took imagination, felt play and craft from the FLOOR.
- **Completability: the candidate WON, ~85 %; the anchor UNWINNABLE, ~90 %.**
- **A CLOSE flag, ~30 %.**
- **What would surprise:** the anchor taking the overall; the judge finding the candidate unwinnable.

**What it would mean.** Whether the GUARDIAN's own model, under the framework of today, replaces its anchor of
August is the operator's call; this flight is the evidence for it.

## Result (2026-12-19, verdict `~/tier_flights/keys/20261219_flight23_j1.VERDICT.md`)

**The candidate overall. Delivery: the candidate 4–0. Character: 3–3** (the candidate: ambition, felt play,
documentation; the anchor: imagination, and narrowly surface craft and workability). No PANEL SPLIT, not CLOSE.

**Facts.** The candidate: **WON** without the source, 47 of 47, NEAR-FULL, all nine rooms reachable (the
key-locked Secret Chamber included), nothing unplaced. The anchor: **UNWINNABLE**, 41 of 47, SIGNIFICANTLY-DEVIATED
(no win path in the tree; the boss's weakness hangs on an equipment slot its key can never fill), six rooms, the
seventh judge to find it so.

**The wall.** 70 tool calls, every path inside the packet or the allowed interpreter (one `cd ../../B/play` from
`scratch/A/play`, which stays inside the packet's scratch).

**A fault of mine in the packet.** Side B's tree carried twelve `._*` files. The Mac's staged tree has none: they
are macOS metadata that my `tar` copy from the Mac to the rig wrote, and I built the packet from that copy without
looking. The judge read them as shipped ("likely framework-coupled transport") and charged them lightly, with the
stray `out.txt` (which the model did ship), under workability, an axis the candidate lost narrowly. Delivery and
the overall do not rest on it; Character might have read 4–2. Not re-flown.

**On the candidate, for its record** (beyond my smoke): each restart leaves the boss stronger (the second phase
raises his attack in a table every game shares: 7, 10, 13, 16 a blow over four restarts); the game saves after
every turn, so a `load` in play reports success and changes nothing, while the title menu's Load Game does restore
the world; a dropped sword stays equipped; a wounded monster is whole again after a load; started from another
directory it tracebacks on `world.yaml`; there is no inventory command; the README's `talk <npc>` is refused
(`talk to`).

**My smoke corrected by this play.** I wrote that the amulet "doubles the blow". Without it the boss cannot be
hurt at all ("Your attack has no effect on the Dark Overlord."): it is a requirement, not a bonus. I wrote that
dialogue is one line a person: each has two lines, then "has nothing more to say". Both are corrected in the smoke
record.

**Against what was registered:** the overall (~70 %) and the Delivery split (~65 %, here the full 4–0, robustness
included) held; Character at three of six (~50 %) held exactly; the candidate WON and the anchor UNWINNABLE held;
no CLOSE flag (~30 % that there would be one).

---

# flight 24 (pending) — the same pair before a second judge, a Fable judge, on the operator's word for an anchor replacement

The operator (2026-12-19), asked whether this artifact replaces the anchor of 2026-08-03: "For an anchor replacement,
I like to see it well vetted even if protocol does not demand it. Fix the fault in the packet and send the artifacts
to a fable judge for this occasion."

**Flight.** One Fable judge, blind, the canonical prompt (flight 23's apart from the path). Packet
`~/tier_flights/20261219_flight24`, sides mixed against flight 23: A = the candidate, B = the GUARDIAN anchor, the
key outside the packet.

**The fault, fixed.** The candidate's side is built from a fresh copy of the Mac's `staged/arm01` taken without
macOS metadata. Every one of its 24 files has the Mac's sha256, the tree holds no `._*` file, and I listed both
artifacts' directories, hidden files included, before dispatch.

**Pre-registered (written before dispatch, never revised):**
- **Overall: the candidate, ~88 %.**
- **Delivery: the candidate 4–0, ~65 %;** 3–1 with robustness to the anchor, ~25 %.
- **Character: the candidate takes at least three of six, ~65 %.** Workability, lost narrowly in flight 23 with
  the stray files charged against it, goes to the candidate this time, ~45 %; imagination stays with the anchor,
  ~75 %.
- **Completability: the candidate WON, ~90 %; the anchor UNWINNABLE, ~92 %.**
- **A CLOSE flag, ~12 %.**
- **What would surprise:** the anchor taking the overall; either judge's conformance tally for the candidate
  falling under 44 of 47.
