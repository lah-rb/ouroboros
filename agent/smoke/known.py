"""What the smoke finds and lets pass, each with what settles it."""

from __future__ import annotations

#: (flow, step) that end their flow with an exception no step states.
BREAKS: dict[tuple[str, str], str] = {
    ("curate_paper", "ingest_review"): (
        "no session opens: the action raises, and the loop books a failed cycle"
    ),
    ("research_gate", "coverage_check"): (
        "no mission: load_mission fails and its one rule goes on without it (S2)"
    ),
}

#: (flow, step) that has no rule for a failure -> where a failure goes today:
#: every step that runs a flow and names `failed` nowhere, and a step that fails
#: with one way out. S2 gives each a rule, first to the step named here. The
#: smoke fails on a step that is not listed, and on one whose failure goes
#: elsewhere; a test holds the list to the flows.
NO_RULE: dict[tuple[str, str], set[str]] = {
    ("build_contracts", "run_set_env"): {"run_batch_checks"},
    ("build_structure", "run_set_env"): {"run_batch_checks"},
    ("build_structure_contracted", "run_set_env"): {"run_batch_checks"},
    ("build_structure_integrated", "run_set_env"): {"run_batch_checks"},
    ("design_and_plan", "deep_domain_research"): {"design_initial"},
    ("design_and_plan", "quick_domain_research"): {"design_initial"},
    ("diagnose_issue", "do_escalate"): {"store_search_findings"},
    ("discover_drain", "round"): {"record"},
    ("escalate", "do_web_search"): {"fold_search"},
    ("file_ops", "escalate_diagnose"): {"compile_report_failure"},
    ("file_ops", "run_add_symbol"): {"compile_report_failure"},
    ("file_ops", "run_create"): {"compile_report_failure"},
    ("file_ops", "run_data_patch"): {"compile_report_failure"},
    ("file_ops", "run_import_frame_edit"): {"compile_report_failure"},
    ("file_ops", "run_module_frame_edit"): {"compile_report_failure"},
    ("file_ops", "run_patch"): {"compile_report_failure"},
    ("file_ops", "run_rewrite"): {"compile_report_failure"},
    ("file_ops", "run_set_env"): {"compile_report_success"},
    ("ingest_workspace", "domain_research"): {"handoff"},
    ("interact", "gather_context"): {"size_world"},
    ("mission_control", "dispatch_env_escalation"): {"store_env_escalation"},
    ("mission_control", "dispatch_polish_gate"): {"harvest_polish_findings"},
    ("mission_control", "dispatch_quality_gate"): {"harvest_quality_findings"},
    ("mission_control_contracted", "dispatch_env_escalation"): {"store_env_escalation"},
    ("mission_control_contracted", "dispatch_polish_gate"): {"harvest_polish_findings"},
    ("mission_control_contracted", "dispatch_quality_gate"): {
        "harvest_quality_findings"
    },
    ("mission_control_integrated", "dispatch_env_escalation"): {"store_env_escalation"},
    ("mission_control_integrated", "dispatch_polish_gate"): {"harvest_polish_findings"},
    ("mission_control_integrated", "dispatch_quality_gate"): {
        "harvest_quality_findings"
    },
    ("mission_control_swarm", "dispatch_env_escalation"): {"store_env_escalation"},
    ("mission_control_swarm", "dispatch_polish_gate"): {"harvest_polish_findings"},
    ("mission_control_swarm", "dispatch_quality_gate"): {"harvest_quality_findings"},
    ("ops_task", "run_terminal"): {"gate_reground_criteria"},
    ("patch", "patch_data_file"): {"advance_file"},
    ("project_ops", "detect_env"): {"collect_installs"},
    ("project_ops", "escalate_env"): {"build_report_failure"},
    ("project_ops", "gather_context"): {"declare_artifacts"},
    ("project_ops", "run_installs"): {"escalate_env"},
    ("project_ops", "run_test_installs"): {"build_report_success"},
    ("quality_gate", "run_probe"): {"record_probe_error"},
    ("research_control_v3", "dispatch_research_gate"): {
        "gate_blocked",
        "harvest_findings",
    },
    ("research_gate", "load_mission"): {"coverage_check"},
    ("rewrite", "gather_context"): {"offer_context_menu"},
    ("survey", "gather_context"): {"size_world"},
    ("survey", "run_session"): {"choose_eval_mode", "end_session_gave_up"},
}
