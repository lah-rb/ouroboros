// mission_control_swarm.cue — the contract_swarm controller.
//
// The steps live in flows/shared/mission_control_body.cue, shared with
// code_core's mission_control. The structural batch dispatches
// build_contracts (contract → review → concurrent symbol workers → splice).

package ouroboros

mission_control_swarm: #FlowDefinition & _mission_control & {
	_self:       "mission_control_swarm"
	_batch_flow: "build_contracts"
}
