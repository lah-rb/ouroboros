// mission_control_integrated.cue — the integrated controller.
//
// The steps live in flows/shared/mission_control_body.cue, shared with
// code_core's mission_control. The structural batch dispatches
// build_structure_integrated (the full contract swarm, then one
// seam-owning integrator pass).

package ouroboros

mission_control_integrated: #FlowDefinition & _mission_control & {
	_self:       "mission_control_integrated"
	_batch_flow: "build_structure_integrated"
}
