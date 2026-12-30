# Decisions for the operator

Most consequential first. Stage names and numbers are from `PLAN.md`; "before" says which stage waits for the answer.

**Q1. Does an undeclared key stop the step, or only get reported?** Before S1a.
(a) It raises, in a served mission too. (b) It raises in tests and smoke, and warns in a mission. (c) Lint only.
(b) keeps two behaviours for good, and a warning is what hid these faults. (a) costs at most a failed cycle for each
wrong declaration: the loop already returns to the controller on a runtime error.
*Recommendation: (a), with Q10's limit.*

**Q2. How does an output say it may be absent?** Before S1b.
(a) A second list with reasons: `may_publish: {key: "why"}`. (b) A mark on each entry of `publishes`. (c) `None`
counts as arrived.
(b) rewrites all 819 entries. (c) is what happens today under another name.
*Recommendation: (a). The reason uses the same form as `absent_means` on a section.*

**Q3. May a consumer still write `optional` freely?** Before S1b.
(a) No: the linter works it out from the paths, and an `optional` that is always or never there is an error. (b) Yes,
as today, with a warning.
(a) means correcting 356 to 584 entries, most by script. Under (b) the 807 optional keys stay unsorted.
*Recommendation: (a).*

**Q4. Where does a mission declaration stand?** Before S3.
(a) Once per action, in a CUE definition that every step with this action unifies with; `compiled.json` shows it on each
step. (b) On each step, as in the sketch. (c) In Python, beside the action.
(b) repeats 134 declarations over 342 steps, and the four controllers would drift. (c) hides the contract from the flow.
*Recommendation: (a); an action used by one step has it written on that step.*

**Q5. How are mission writes made?** Before S6; it decides about a quarter of the work.
(a) On a draft that checks each assignment and records it as an operation; the runtime applies them when the step ends.
(b) Actions return patches by hand. (c) Check assignments on the live record.
(b) is the purest and touches all 255 places. (c) is cheapest and leaves the lost-update fault. (a) gives (b)'s result
with about 30 places rewritten, at the price that an assignment does more than it seems to.
*Recommendation: (a).*

**Q6. What does a flow's status say, and what passes up?** Before S2. This is your "typed status like failed".
(a) Every flow can end `failed`, meaning only "could not do its job", with a typed cause that passes through each
parent; its own verdicts get other names (`rejected`). (b) One fixed set of statuses for all flows. (c) Status words
as today, plus a cause.
(b) loses verdicts parents route on (`bail`, `no_change`, `full_rewrite_requested`). (c) leaves a gate's "no" and a
crash looking the same, as in 30 of 51 calls.
*Recommendation: (a). The cause passes through; the child's context does not.*

**Q7. What does a parent do with a `failed` it has no rule for?** Before S2.
(a) It fails too, with the same cause. (b) Its catch-all rule takes it, as today. (c) The linter refuses the flow.
Of 51 calls, 25 have only a catch-all; `smoke` passes with four failures hidden that way.
*Recommendation: (a), and the linter asks for `on_failed: {to, because}` where a flow means to carry on. S2 first gives
the 25 their present target, so no route changes on the day of the merge.*

**Q8. Model calls inside actions: leave, declare or lift?** Before S4.
Leaving costs nothing. Declaring the 38 costs about 3 agent-hours and would have caught 9 surveyed cases. Lifting the 19
single ones costs 10 to 15 more; the other 19 first need a fan-out step.
*Recommendation: declare all. Lift one, the content brief, whose failure is only a warning today.*

**Q9. How much rig time may the checks take?** Before S1b.
(a) One served arm each after S1b, S5 and S6. (b) One, after S6. (c) None: suites, smoke and replay of finished runs.
With (b) a fault of S1b or S5 is found three stages later. (c) leaves the 30 units no test reached to be tried in use.
*Recommendation: (a), with a fast model, as filler between other runs.*

**Q10. When the same contract error comes back?** Before S1a.
(a) The mission pauses when it hits the same error at the same step twice in a row. (b) It goes on until the budget
ends. (c) It pauses at once.
*Recommendation: (a).*

**Q11. Who rules on a field with several writers?** Before S3; 35 fields, `goals[].status` with 24 writing functions first.
(a) I draft a ruling for each from the code, you approve the table. (b) You rule only on those where writers disagree
and the rest read `latest`. (c) No rulings; the linter lists the fields.
`latest` written everywhere proves nothing, so (b) needs the drafts anyway.
*Recommendation: (a), with the disagreements at the top.*

**Q12. When does a step's write reach the disk?** Before S6.
(a) When the step ends; long drains call `commit()`. (b) At once, as with the 94 saves today.
Under (a) a step that dies leaves no half-written change, but its finished part is lost unless it committed.
*Recommendation: (a), with a commit after each item in every drain.*

**Q13. The three UNDECIDED sections of `fail-on-absence`.** Before S0.
`interact` can judge a session in which no turn was played; `project_ops` can plan the setup and write a README with no
file listing, because the scan lists only some file types.
*Recommendation: `interact` gets the exit `survey` has for an empty session, and the section becomes required. In
`project_ops` the scan names every file, so an absent listing means an empty workspace and says so.*

**Q14. Do the databank and the notes belong to this work?** Before S7; nothing else waits.
(a) Yes, after S1a. (b) Later, as its own project. (c) No.
It catches 14 of the 159 cases, the most of any stage, but only corpus missions feel the databank part.
*Recommendation: (a) when a corpus mission is next planned, otherwise (b).*
