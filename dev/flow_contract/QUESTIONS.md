# Decisions for the operator

Q1 to Q14, Q16 and Q17 were answered on 2026-12-30; his answer stands under each. Q15 is set aside: nothing is built for
it. Stage names and numbers are from `PLAN.md`; "before" says which stage waits for the answer.

## Set aside

**Q15. When a local model edits a flow, may it widen its own contract?** No stage waits for it.
The contract stops a step that goes beyond its declaration. A model that edits both can add the read to the declaration
in the same change.
This is only about a language model that edits a flow and its declaration in one change, not about anything a flow does
at run time.

    widening:   reads: ["objective"]            ->  reads: ["objective", "goals[].status"]
    narrowing:  reads: ["objective", "notes"]   ->  reads: ["objective"]

(a) Allowed, but the linter compares with the last accepted flows and lists every widening (a new read, write, ruling,
`may_publish` or `on_failed`); a change with one in it waits for you. (b) Allowed freely, since it is at least visible.
(c) Contract files are closed to local models.
(c) stops most useful edits, which need some new input. (b) leaves the trust you want to build to chance.
*Recommendation: (a).*

**Set aside (2026-12-30).** "I am not really sure this is a decision to be making yet. We are closer to the goal than
ever before, but it has no concrete shape yet. Just a few pontial shapes tucked away in my mind. This is probably a
YAGNI violation today." So no stage builds a comparison with the last accepted flows, a list of widenings or a closed
set of contract files, and S5 does not wait. The question comes back when a local model editing flows has a shape.

`FIELD_RULINGS.md` has a ruling for every shared field, before S3, and since 2026-12-31 every one has his answer. Open:
what to do with test guidance (`GOAL_MARKS.md`; a replay that withholds it is waiting to run), and the ruling of two
fields S3 found a second writer of, `environment_verified` and `tests_verified`. Proposed for both: once set, they stay.

**What clears a counter: answered (2026-12-31).** He had asked whether trigger spots calling something like
`clear(id, trigger, why)` would be over-abstracting. The advice: each counter declares what clears it; the operation
that is the trigger does the clearing; the linter refuses any other write that lowers one; no free-standing `clear`.
"I will defer to your judgement here since you are closer to the whole of the code". The design is in `PLAN.md` section
2.4, the values in `GOAL_MARKS.md`; the coordinator accepted them under that word, both choices included.

**The Qwen polish run that was held: finished (2026-12-31).** "It is finished. If we want to do a follow up we will start
from scratch." Nothing is converted or resumed.

**The content brief: a step of its own (2026-12-31).** After the test on the written files: "Agreed, the content brief as
a step of its own is the next place to go with this". It is part of S4, not built and not yet measured.

**Machine time for the checks (2026-12-31).** "I would focus on the check we need to merge the seam work to mainline. That
being said, if we can economize by running multiple checks over swarm configs or checking for reduction possibilities it
would be appreciated." On the re-plan, the same evening:

- Segments of a check may start from copies of the finished Qwen run's stored states: "yes".
- "Lets go with the 25.5h version for confidence": the six checks stand as proposed, and the smallest set is not taken.
- "Just to clarify when I say swarm, I just mean a model serving multiple questions in parallel. Nothing more. I have been
  using the term for a while as the capability gets better, so I am sure the configs marked swarm are outdated. They are
  worth updating, and checks on this rig would do well to run qwen 3.8 27b with dflash serving simultaneous requests." So
  the rig's checks run several segments at once on the drafted config, with a limit on each reply; never an arm that
  counts for the ladder.

**Which fields are deleted: answered and done (2026-12-31).** He asked: "Can you prove that retest_count and
attempts_archived are dead and qualifiy whether the death was replacement or rot? The other potential deletions should
undergo the same rigor." On the proof (`DEAD_FIELDS.md`, which has the list and his words): "agreed, now". The loader will refuse a mission file
of another version, and the invariants will be checked when a mission is loaded (ruled; built with S3b, not in the code yet): "I agree, check the save missions at load and refuse." (2026-12-31)

## Answered

**Q1. Does an undeclared key stop the step, or only get reported?** Before S1a.
(a) It raises, in a served mission too. (b) It raises in tests and smoke, and warns in a mission. (c) Lint only.
(b) keeps two behaviours for good, and a warning is what hid these faults. (a) costs at most a failed cycle for each
wrong declaration: the loop already returns to the controller on a runtime error.
*Recommendation: (a), with Q10's limit.*
**Answer:** Yes: it raises, in a served mission too.

**Q2. How does an output say it may be absent?** Before S1b.
(a) A second list with reasons: `may_publish: {key: "why"}`. (b) A mark on each entry of `publishes`. (c) `None`
counts as arrived.
(b) rewrites all 819 entries. (c) is what happens today under another name.
*Recommendation: (a). The reason uses the same form as `absent_means` on a section.*
**Answer:** Yes: `may_publish` with a reason.

**Q3. May a consumer still write `optional` freely?** Before S1b.
(a) No: the linter works it out from the paths, and an `optional` that is always or never there is an error. (b) Yes,
as today, with a warning.
(a) means correcting 356 to 584 entries, most by script. Under (b) the 807 optional keys stay unsorted.
*Recommendation: (a).*
**Answer:** Agreed: the linter works `optional` out.

**Q4. Where does a mission declaration stand?** Before S3.
(a) Once per action, in a CUE definition that every step with this action unifies with; `compiled.json` shows it on each
step. (b) On each step, as in the sketch. (c) In Python, beside the action.
(b) repeats 135 declarations over 343 steps, and the four controllers would drift. (c) hides the contract from the flow.
*Recommendation: (a); an action used by one step has it written on that step.*
**Answer:** Agreed: once an action, shown on each step.

**Q5. How are mission writes made?** Before S6; it decides about a quarter of the work.
(a) On a draft that checks each assignment and records it as an operation; the runtime applies them when the step ends.
(b) Actions return patches by hand. (c) Check assignments on the live record.
(b) is the purest and touches all 255 places. (c) is cheapest and leaves the lost-update fault. (a) gives (b)'s result
with about 30 places rewritten, at the price that an assignment does more than it seems to.
*Recommendation: (a).*
**Answer:** "Good touch, does this work well in the existing projections system?" It does, and a projection then knows
when it is out of date: `PLAN.md` section 2.10.

**Q6. What does a flow's status say, and what passes up?** Before S2. This is your "typed status like failed".
(a) Every flow can end `failed`, meaning only "could not do its job", with a typed cause that passes through each
parent; its own verdicts get other names (`rejected`). (b) One fixed set of statuses for all flows. (c) Status words
as today, plus a cause.
(b) loses verdicts parents route on (`bail`, `no_change`, `full_rewrite_requested`). (c) leaves a gate's "no" and a
crash looking the same, as in 30 of 51 calls.
*Recommendation: (a). The cause passes through; the child's context does not.*
**Answer:** Agreed: `failed` means only "could not do its job".

**Q7. What does a parent do with a `failed` it has no rule for?** Before S2.
(a) It fails too, with the same cause. (b) Its catch-all rule takes it, as today. (c) The linter refuses the flow.
Of 51 calls, 25 have only a catch-all; `smoke` passes with four failures hidden that way.
*Recommendation: (a), and the linter asks for `on_failed: {to, because}` where a flow means to carry on. S2 first gives
the 25 their present target, so no route changes on the day of the merge.*
**Answer:** Agreed: the parent fails too, unless it declares `on_failed`.

**Q8. Model calls inside actions: leave, declare or lift?** Before S4.
Leaving costs nothing. Declaring the 38 costs about 3 agent-hours and would have caught 9 surveyed cases. Lifting the 19
single ones costs 10 to 15 more; the other 19 first need a fan-out step.
*Recommendation: declare all. Lift one, the content brief, whose failure is only a warning today.*
**Answer:** Agreed: declare all, lift the content brief.

**Q9. How much rig time may the checks take?** Before S1b.
(a) One served arm each after S1b, S5 and S6. (b) One, after S6. (c) None: suites, smoke and replay of finished runs.
With (b) a fault of S1b or S5 is found three stages later. (c) leaves the 31 units no test reached to be tried in use.
*Recommendation: (a), with a fast model, as filler between other runs.*
**Answer:** "Take as much time as is needed to be [thorough] with a fast model or 2 (qwen 3.8 27b and gpt-oss 120b (mac)
are a good pair for testing the upper and lower acceptable range)." The runs, passes and hours are in `PLAN.md` section
4, planned anew on 2026-12-31 for economy.

**Q10. When the same contract error comes back?** Before S1a.
(a) The mission pauses when it hits the same error at the same step twice in a row. (b) It goes on until the budget
ends. (c) It pauses at once.
*Recommendation: (a).*
**Answer:** Agreed: a pause at the second time in a row. On 2026-12-31, whether a required context key, input, section or
return that is missing or empty twice in a row counts too, which a weak model can cause: "I think it is fine, if a model
is that weak it probably does not need to be handling agent work". It counts.

**Q11. Who rules on a field with several writers?** Before S3; `goals[].status`
first.
(a) I draft a ruling for each from the code, you approve the table. (b) You rule only on those where writers disagree
and the rest read `latest`. (c) No rulings; the linter lists the fields.
`latest` written everywhere proves nothing, so (b) needs the drafts anyway.
*Recommendation: (a), with the disagreements at the top.*
**Answer:** "Agreed, context snippets appreciated." The draft is `FIELD_RULINGS.md`. On it, 2026-12-31:

- `goals[].status`, two operations `complete(goal, by)` and `reopen(goal, by, evidence)`: "Agreed. We will probably want
  to define a fairly strict schema here."
- `goals[].reports`, append, emptied by `reopen` and by the archive: "agreed". Reports a reopen drops are archived, not
  thrown away: "agreed".
- `regression_reopened`, `regression_check_failed`, `regression_autocompleted`: "The shape makes sense, but do the marks
  hold their weight? If we are rethinking the schema more coheasively I think these should be audited." On the audit:
  "agreed". They become the two records `completed` and `reopened`, and the status follows from them.
- A goal at the reopen limit reads as open while the mission is parked on it, and a resume works it once more before the
  gate runs again: "agreed" (built, `0c01ec7b`).
- Saved missions when the shape changes: "This makes the decision easy. If the artifact is of interest, archieve the
  mission and start the mission brownfield. No change needed. We are not published, so this is a non-issue." They are not
  carried over in any form.
- Every other field, first: "The rest I would like to come back to." Then, on the table with the flow sets and the use of
  each field: "search_ findings looks good, but I would probably keep the last 5. I think this has precident in
  diagnose_issue. The rest in the table look solid. Blocks 2 and 3 look safe as is."

**Q12. When does a step's write reach the disk?** Before S6.
(a) When the step ends; long drains call `commit()`. (b) At once, as with the 94 saves today.
Under (a) a step that dies leaves no half-written change, but its finished part is lost unless it committed.
*Recommendation: (a), with a commit after each item in every drain.*
**Answer:** "Agreed, similar question to 5": when a step ends, and no projection or sub-flow can see a write that is not
applied yet (section 2.10).

**Q13. The three UNDECIDED sections of `fail-on-absence`.** Before S0.
`interact` can judge a session in which no turn was played; `project_ops` can plan the setup and write a README with no
file listing, because the scan lists only some file types.
*Recommendation: `interact` gets the exit `survey` has for an empty session, and the section becomes required. In
`project_ops` the scan names every file, so an absent listing means an empty workspace and says so.*
**Answer:** Agreed, and done on `fail-on-absence`.

**Q14. Do the databank and the notes belong to this work?** Before S7; nothing else waits.
(a) Yes, after S1a. (b) Later, as its own project. (c) No.
It catches 14 of the 159 cases, the most of any stage, but only corpus missions feel the databank part.
*Recommendation: (a) when a corpus mission is next planned, otherwise (b).*
**Answer:** "I would just rather take care of it while it is in attention." S7 is in; section 5 expands it.

**Q16. May a mission with goals and no design go on?** Before S3b.
The planning rule lets a brownfield mission pass without one, so no later flow can count on a design.
(a) Ingest always stores a design, thin if it must be; without one the mission pauses. (b) A state `undesigned`, which
only flows that declare it accept. (c) As now.
(c) leaves the 193 proofs the design gives in section 2.9 unproved. (b) keeps a rarely used second road through every flow.
*Recommendation: (a).*
**Answer:** "Agreed."

**Q17. Do databank rows become changes?** Before S7.
(a) A booking appends only the changed fields and the reader folds them, after one compaction of both files. (b) Rows stay
whole; the one writer reads the current row and changes its fields under a lock.
(b) needs no compaction, and still rewrites a row of up to 113 fields for each change. (a) removes the read before the
write, which is where the faults were, and shrinks a 539 MB file to about 82.
*Recommendation: (a), with the comparison of all 18,591 papers before and after as the condition.*
**Answer:** "Yes."
