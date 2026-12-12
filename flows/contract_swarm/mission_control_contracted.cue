// mission_control_contracted.cue — the batch_contracted controller.
//
// The steps live in flows/shared/mission_control_body.cue, shared with
// code_core's mission_control. The structural batch dispatches
// build_structure_contracted (author contracts → one batch completion
// implementing them, no worker fan-out).

package ouroboros

mission_control_contracted: #FlowDefinition & _mission_control & {
	_self:       "mission_control_contracted"
	_batch_flow: "build_structure_contracted"
}
