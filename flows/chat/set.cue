// set.cue — the middle manager's conversational turns (ouroboros.py
// chat-serve). Each turn is one stateless run of chat_control with no goal
// ladder; the lone terminal rule answers `mission status`.

package ouroboros

flow_sets: chat: {
	entry_flow: "chat_control"
	phases: [{kind: "terminal", phase: "complete", observation: "Chat turn"}]
}
