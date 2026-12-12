// set.cue — the ops set: a single terminal task worked until done. The task
// goal (one, type "task_exec") is incomplete until the completion judge
// marks it complete; then the run finishes.

package ouroboros

flow_sets: ops: {
	entry_flow: "ops_control"
	routable:   true
	phases: [
		{
			kind:        "goal_type_incomplete"
			phase:       "task_exec"
			goal_type:   "task_exec"
			observation: "Task in progress: {incomplete}/{total} task goal(s) incomplete"
		},
		{kind: "terminal", phase: "complete", observation: "Task complete"},
	]
}
