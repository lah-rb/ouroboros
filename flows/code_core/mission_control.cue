// mission_control.cue — the code_core controller (Pipeline v9).
//
// The steps live in flows/shared/mission_control_body.cue, shared with the
// three contract_swarm arms. This instance's structural batch is
// build_structure, and only it carries the session-mode route
// (build_structure_session is a code_core flow).

package ouroboros

mission_control: #FlowDefinition & _mission_control & {
	_self:           "mission_control"
	_batch_flow:     "build_structure"
	_session_create: true
}
