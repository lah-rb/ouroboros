// set.cue — the code pipeline's three controller arms in this directory.
// Each runs the code pipeline's phase rules; only the structural batch its
// controller tail-calls differs.

package ouroboros

// The contract → review → concurrent symbol workers → splice pipeline
// (build_contracts).
flow_sets: contract_swarm: {
	entry_flow: "mission_control_swarm"
	phases:     _code_pipeline_phases
}

// Ablation "batch + doctest & company": author contracts first, then ONE
// batch completion implements them (build_structure_contracted, no worker
// fan-out). Isolates contract rigor from the swarm's parallelism.
flow_sets: batch_contracted: {
	entry_flow: "mission_control_contracted"
	phases:     _code_pipeline_phases
}

// Coordination variant: the full contract swarm, then ONE seam-owning
// integrator pass re-emits the assembled package reconciled
// (build_structure_integrated). Isolates the coordination fix from the
// parallelism.
flow_sets: integrated: {
	entry_flow: "mission_control_integrated"
	phases:     _code_pipeline_phases
}
