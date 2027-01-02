// mission_units.cue — what each action, formatter and projection reads and
// writes of the mission.
//
// Written by `ouroboros.py mission-table --write` from the source; do not edit
// it. The linter refuses a compile where the two differ, so a change to an
// action that touches another field of the mission shows here. What the scan
// gets wrong is corrected in mission_fields.cue, with the reason.
//
// A path starts at the mission; `goals[].{id,status}` is two fields of every
// goal, and `config.*` a record used as a whole. A write says what it does to
// the field: KINDS in agent/mission_scan.py.

package ouroboros

mission_units: {
	acquire_batch: {
		reads: [
			"config.{dataset_staging_dir,working_directory}",
			"research_plan.aspects[].{description,name}",
			"status",
		]
	}
	admit_proposals: {
		reads: [
			"consumer_session.{round,transcript}",
			"goals[].added_criteria[].{at,by,finding,round,text}",
			"goals[].filed.{at,by,finding,round}",
			"goals[].reports[].{change_spec,flow,status,summary}",
			"goals[].{acceptance_checks,description,gate_failures,id,last_completed_at,origin,pass_criteria,regression_check_failed,retired_reports,status,superseded_by,type}",
			"pending_directive",
			"proposals[].*",
			"reopen_pairs[].{reopened_goal_id,state,trigger_goal_id}",
		]
		writes: {
			"goals": ["append"]
			"goals[].acceptance_derive_attempts": ["clear"]
			"goals[].acceptance_grounded": ["clear"]
			"goals[].added_criteria": ["append"]
			"goals[].gate_failures": ["set", "raise", "clear"]
			"goals[].interaction_mode": ["set"]
			"goals[].last_completed_at": ["set"]
			"goals[].reports": ["clear"]
			"goals[].repro_commands": ["replace"]
			"goals[].retired_reports": ["append"]
			"goals[].status": ["set"]
			"goals[].type": ["set"]
			"goals[].verification_evidence": ["set"]
			"proposals": ["change"]
			"quality_verified": ["set", "clear"]
		}
	}
	apply_batch_results: {
		reads: ["goals[].{associated_files,import_reviewed,lint_reviewed,status,type}"]
		writes: {
			"goals[].reports": ["append"]
			"goals[].status": ["set"]
			"notes": ["append"]
			"structural_batch_sent": ["set"]
		}
	}
	apply_contention_resolution: {
		reads: [
			"goals[].{acceptance_checks,authored_test,description,id}",
			"pending_directive",
			"reopen_pairs[].events[].output",
			"reopen_pairs[].{count,governing,reopened_goal_id,state,trigger_goal_id}",
		]
		writes: {
			"goals[].acceptance_checks": ["change", "replace"]
			"goals[].regression_check_failed": ["clear"]
			"goals[].regression_reopened": ["clear"]
			"goals[].status": ["set"]
			"goals[].superseded_by": ["set"]
			"notes": ["append"]
			"pending_directive": ["set"]
			"reopen_pairs[].governing": ["set"]
			"reopen_pairs[].state": ["set"]
		}
	}
	apply_data_ops: {
		reads: ["config.task_profile"]
	}
	apply_fix_target: {
		reads: ["goals[].{associated_files,description,id,last_completed_at,regression_autocompleted,reports,retired_reports,status,type}"]
		writes: {
			"goals[].last_completed_at": ["set"]
			"goals[].regression_reopened": ["set"]
			"goals[].reports": ["clear"]
			"goals[].retired_reports": ["append"]
			"goals[].status": ["set"]
			"notes": ["append"]
		}
	}
	apply_multi_file_changes: {
		reads: ["config.task_profile"]
	}
	apply_paper_tags: {
		reads: ["research_plan.aspects[].name"]
	}
	apply_quality_gate_results: {
		writes: {
			"notes": ["append"]
		}
	}
	apply_research_gate_results: {
		writes: {
			"notes": ["append"]
		}
	}
	apply_reversal_ruling: {
		reads: [
			"goals[].{acceptance_checks,authored_test,description,id,status}",
			"pending_directive",
			"proposals[].*",
			"reopen_pairs[].{reopened_goal_id,state,trigger_goal_id}",
		]
		writes: {
			"goals": ["append"]
			"goals[].acceptance_checks": ["change", "replace"]
			"goals[].gate_failures": ["clear"]
			"goals[].regression_check_failed": ["clear"]
			"goals[].regression_reopened": ["clear"]
			"goals[].status": ["set"]
			"goals[].superseded_by": ["set"]
			"notes": ["append"]
			"pending_directive": ["set"]
			"pending_directive_round": ["set"]
			"proposals": ["change"]
			"quality_verified": ["set", "clear"]
		}
	}
	apply_verification_results: {
		writes: {
			"notes": ["append"]
		}
	}
	assemble_contract_files: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].file",
			"architecture.{creation_order,transient_files}",
			"config.task_profile",
		]
	}
	attach_directive_report: {
		reads: [
			"architecture.{run_command,smoke_command}",
			"config.working_directory",
			"environment_verified",
			"goals[].failed_attempts[].*",
			"goals[].reports[].*",
			"goals[].{associated_files,description,finding_signature,id,import_reviewed,last_escalation_attempts,lint_reviewed,reports_archived,retired_reports,status,type}",
			"notes[].*",
			"smoke_baseline_ok",
			"workspace_ledger[].{description,kind}",
		]
		writes: {
			"environment_verified": ["set"]
			"goals": ["append"]
			"goals[].diagnosis_traced": ["clear"]
			"goals[].diagnosis_unresolved": ["clear"]
			"goals[].failed_attempts": ["append", "clear"]
			"goals[].last_completed_at": ["set"]
			"goals[].last_escalation_attempts": ["clear"]
			"goals[].reports": ["append", "clear"]
			"goals[].reports_archived": ["raise"]
			"goals[].retired_reports": ["clear"]
			"goals[].status": ["set"]
			"notes": ["remove"]
			"regression_dirty": ["set"]
			"smoke_baseline_ok": ["set", "clear"]
			"workspace_ledger": ["append", "remove"]
		}
	}
	author_regression_test: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].file",
			"architecture.{creation_order,transient_files}",
			"config.task_profile",
			"goals[].{acceptance_checks,authored_test_attempts,description,id}",
			"observed_transient_files",
		]
		writes: {
			"goals[].acceptance_checks": ["replace"]
			"goals[].authored_test": ["replace"]
			"goals[].authored_test_attempts": ["raise"]
			"notes": ["append"]
		}
	}
	book_failed_plan: {
		reads: ["plans_without_goals"]
		writes: {
			"plans_without_goals": ["raise"]
		}
	}
	book_survey_results: {
		reads: [
			"goals[].failed_attempts[].*",
			"goals[].reports[].*",
			"goals[].{capability_absent,description,id,last_escalation_attempts,reports_archived,retired_reports,status}",
			"notes[].*",
		]
		writes: {
			"goals[].capability_absent": ["clear"]
			"goals[].diagnosis_traced": ["clear"]
			"goals[].diagnosis_unresolved": ["clear"]
			"goals[].failed_attempts": ["clear"]
			"goals[].last_completed_at": ["set"]
			"goals[].last_escalation_attempts": ["clear"]
			"goals[].regression_autocompleted": ["clear"]
			"goals[].regression_check_failed": ["clear"]
			"goals[].regression_reopened": ["clear"]
			"goals[].reports": ["append", "clear"]
			"goals[].reports_archived": ["raise"]
			"goals[].retired_reports": ["clear"]
			"goals[].status": ["set"]
			"notes": ["append", "remove"]
		}
	}
	check_artifact_oracles: {
		reads: [
			"config.task_profile",
			"objective",
			"task_definition.{completion_criteria,output_format_spec}",
		]
	}
	check_aspect_coverage: {
		reads: [
			"goals[].{finding_signature,milestone,type}",
			"research_plan.aspects[].{coverage_target,name}",
		]
	}
	check_declared_dependencies: {
		reads: ["notes[].undeclared_imports"]
		writes: {
			"notes": ["append"]
		}
	}
	check_pipeline_phase: {
		reads: [
			"architecture",
			"config.{flow_set,origin,polish_max_entries,top_phase}",
			"environment_verified",
			"goals[].{acceptance_checks,acceptance_grounded,id,regression_check_failed,regression_reopened,status,type}",
			"pending_directive",
			"pending_warnings[].status",
			"polish_entries",
			"proposals[].state",
			"quality_verified",
			"regression_dirty",
			"reopen_pairs[].{reopened_goal_id,state,trigger_goal_id}",
			"research_plan",
			"tests_verified",
		]
	}
	check_profile_oracle: {
		reads: [
			"config.task_profile",
			"objective",
			"task_definition.completion_criteria",
		]
	}
	check_session_file: {
		reads: [
			"architecture.data_shapes[].{consumed_by,example,file,structure}",
			"architecture.modules[].file",
			"architecture.state_shapes[].{consumed_by,name,owner,structure}",
			"architecture.{creation_order,run_command,smoke_command,transient_files}",
			"environment_verified",
			"goals[].{associated_files,description,interaction_mode,last_completed_at,reports,retired_reports,status,type}",
			"smoke_baseline_ok",
		]
		writes: {
			"goals[].last_completed_at": ["set"]
			"goals[].reports": ["clear"]
			"goals[].retired_reports": ["append"]
			"goals[].status": ["set"]
		}
	}
	conclude_diagnosis: {
		reads: ["goals[].{diagnosis_traced,diagnosis_unresolved,expected_error,id}"]
		writes: {
			"goals[].diagnosis_traced": ["replace"]
			"goals[].diagnosis_unresolved": ["replace"]
			"goals[].expected_error": ["set"]
		}
	}
	create_fix_task_from_diagnosis: {
		writes: {
			"notes": ["append"]
		}
	}
	curate_drain_batch: {
		reads: ["objective"]
	}
	curate_ingest_review: {
		reads: ["objective"]
	}
	curate_sweep_next: {
		reads: ["goals[].{id,status,type}"]
		writes: {
			"goals[].status": ["set"]
		}
	}
	derive_curation_goals: {
		reads: ["goals[].finding_signature"]
		writes: {
			"goals": ["append"]
		}
	}
	derive_directive_goals: {
		reads: [
			"architecture.creation_order",
			"architecture.modules[].file",
			"config.task_profile",
			"consumer_session.{designed,round}",
			"goals[].finding_signature",
			"pending_directive",
			"pending_directive_round",
			"proposals[].{goal_id,signature,state}",
		]
		writes: {
			"architecture.creation_order": ["append"]
			"architecture.modules": ["append"]
			"goals": ["append"]
			"pending_directive": ["clear"]
			"pending_directive_round": ["clear"]
			"proposals": ["append"]
		}
	}
	derive_extraction_goals: {
		reads: ["goals[].finding_signature"]
		writes: {
			"goals": ["append"]
		}
	}
	derive_project_goals: {
		reads: [
			"architecture.data_shapes[].{consumed_by,file,structure}",
			"architecture.modules[].{file,responsibility}",
			"architecture.{run_command,smoke_command,transient_files}",
			"objective",
		]
		writes: {
			"architecture.data_shapes[].content_brief": ["set"]
			"goals": ["replace"]
			"plans_without_goals": ["clear"]
		}
	}
	derive_research_goals: {
		reads: [
			"goals[].finding_signature",
			"research_plan.aspects[].{coverage_target,name}",
		]
		writes: {
			"goals": ["append"]
		}
	}
	derive_task_goal: {
		reads: [
			"goals[].finding_signature",
			"objective",
			"task_definition",
		]
		writes: {
			"goals": ["append"]
			"task_definition": ["set"]
		}
	}
	design_gate: {
		reads: [
			"architecture.creation_order",
			"architecture.modules[].file",
			"goals",
		]
	}
	detect_solver_task: {
		reads: ["objective"]
	}
	discover_lane_select: {
		reads: [
			"config.corpus_languages",
			"research_plan.aspects[].{coverage_target,description,name,seed_queries}",
		]
	}
	evaluate_deterministic_result: {
		reads: ["goals[].{expected_error,id}"]
	}
	exa_probe_gate: {
		reads: [
			"config.web_research",
			"objective",
			"task_definition.{attempts,search_findings}",
		]
	}
	extract_pdf_batch: {
		reads: [
			"config.dataset_staging_dir",
			"status",
		]
	}
	fig_review_sweep_next: {
		reads: ["goals[].{id,status,type}"]
		writes: {
			"goals[].status": ["set"]
		}
	}
	finalize_mission: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].file",
			"architecture.{creation_order,transient_files}",
			"config.top_phase",
			"goals[].failed_attempts[].*",
			"goals[].reports[].*",
			"goals[].{id,last_escalation_attempts,reports_archived,retired_reports,status}",
			"id",
			"notes[].*",
			"observed_transient_files",
			"status",
		]
		writes: {
			"completed_at_phase": ["set"]
			"goals[].diagnosis_traced": ["clear"]
			"goals[].diagnosis_unresolved": ["clear"]
			"goals[].failed_attempts": ["clear"]
			"goals[].last_completed_at": ["set"]
			"goals[].last_escalation_attempts": ["clear"]
			"goals[].reports": ["clear"]
			"goals[].reports_archived": ["raise"]
			"goals[].retired_reports": ["clear"]
			"notes": ["remove"]
			"status": ["set"]
		}
	}
	flush_transient_files: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].file",
			"architecture.{creation_order,transient_files}",
			"notes[].content",
			"observed_transient_files",
			"pending_warnings[].{attempts,evidence,kind,status,subject}",
		]
		writes: {
			"notes": ["append"]
			"observed_transient_files": ["append"]
			"pending_warnings": ["append"]
			"pending_warnings[].evidence": ["set"]
			"pending_warnings[].status": ["set"]
		}
	}
	format_architecture_summary: {
		reads: [
			"architecture.modules[].file",
			"architecture.{creation_order,import_scheme,run_command}",
		]
	}
	format_aspect_definitions: {
		reads: ["research_plan.aspects[].{description,name}"]
	}
	format_critic_blueprint: {
		reads: [
			"architecture.data_shapes[].{consumed_by,example,file,structure}",
			"architecture.interfaces[].{callee,caller,signature,symbol}",
			"architecture.modules[].{defines,file,imports_from,responsibility}",
			"architecture.{import_scheme,init_files,run_command,smoke_command,transient_files,working_directory}",
		]
	}
	format_existing_architecture: {
		reads: [
			"architecture.interfaces[].{callee,caller,signature,symbol}",
			"architecture.modules[].{defines,file,imports_from,responsibility}",
			"architecture.{import_scheme,init_files,run_command,smoke_command,working_directory}",
		]
	}
	format_existing_goals: {
		reads: ["goals[].{description,origin,pass_criteria,status,superseded_by,type}"]
	}
	format_feedback_block: {
		reads: ["task_definition.last_feedback"]
	}
	format_mission_meta: {
		reads: [
			"config.working_directory",
			"objective",
			"pending_directive",
			"router_findings",
		]
	}
	format_polish_verified_behaviors: {
		reads: ["goals[].{description,origin,pass_criteria,status,superseded_by,type}"]
	}
	format_prior_rejection: {
		reads: ["architecture.{coherence_criteria,coherence_reason}"]
	}
	format_search_findings: {
		reads: ["task_definition.search_findings"]
	}
	format_workspace_ledger: {
		reads: ["workspace_ledger[].{description,kind,status}"]
	}
	functional_sweep_next: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].file",
			"architecture.{creation_order,run_command,smoke_command,transient_files}",
			"config.{functional_survey,held_out_tests,task_profile}",
			"goals[].added_criteria[].{at,by,round,text}",
			"goals[].failed_attempts[].{crashed,diagnosis_summary,flow,pre_headline,reason,target_file,target_symbol}",
			"goals[].reports[].{acceptance_vetoed,change_spec,conclusion_rejected,crashed,diagnosis_kind,edit_refused,files_affected,flow,headline,module_operation,module_statement,not_applied,recommended_flow,related_symbols,root_cause,status,summary,target_file,target_symbol,terminal_failure,terminal_output,verdict_lost}",
			"goals[].{acceptance_checks,associated_files,authored_test,capability_absent,description,diagnosis_traced,diagnosis_unresolved,docs_remedy,id,interaction_mode,last_completed_at,origin,pass_criteria,regression_autocompleted,regression_check_failed,regression_reopened,repair_tests,repro_commands,retest_streak,retired_reports,status,type,verification_evidence}",
			"observed_transient_files",
			"reopen_pairs[].{reopened_goal_id,state,trigger_goal_id}",
			"survey_dispatched",
		]
		writes: {
			"goals[].acceptance_checks": ["append", "change"]
			"goals[].authored_test": ["replace"]
			"goals[].capability_absent": ["clear"]
			"goals[].failed_attempts": ["append"]
			"goals[].failed_attempts[].reason": ["set"]
			"goals[].last_completed_at": ["set"]
			"goals[].regression_autocompleted": ["set", "clear"]
			"goals[].regression_check_failed": ["clear"]
			"goals[].regression_reopened": ["set", "clear"]
			"goals[].repair_tests": ["replace"]
			"goals[].reports": ["remove", "clear"]
			"goals[].retest_streak": ["raise", "clear"]
			"goals[].retired_reports": ["append"]
			"goals[].status": ["set"]
			"notes": ["append"]
			"survey_dispatched": ["set"]
		}
	}
	gate_author_test: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].file",
			"architecture.{creation_order,transient_files}",
			"config.{authored_tests,task_profile}",
			"goals[].added_criteria[].{at,by,round,text}",
			"goals[].{authored_test,authored_test_attempts,description,docs_remedy,id,interaction_mode,origin,pass_criteria,type}",
			"observed_transient_files",
		]
	}
	gate_goal_acceptance: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].file",
			"architecture.{creation_order,transient_files}",
			"goals[].failed_attempts[].{crashed,flow}",
			"goals[].{acceptance_checks,acceptance_derive_attempts,acceptance_grounded,authored_test,description,finding_signature,id,last_completed_at,reports,retired_reports,status,type}",
			"observed_transient_files",
		]
		writes: {
			"goals": ["append"]
			"goals[].acceptance_checks": ["change"]
			"goals[].last_completed_at": ["set"]
			"goals[].reports": ["clear"]
			"goals[].retired_reports": ["append"]
			"goals[].status": ["set"]
			"goals[].verification_evidence": ["set"]
		}
	}
	gate_reground_criteria: {
		reads: ["task_definition.completion_criteria_grounded"]
	}
	gate_reground_output_format: {
		reads: ["task_definition.{output_format_grounded,output_format_spec}"]
	}
	gather_contention: {
		reads: [
			"consumer_session.{round,transcript}",
			"goals[].added_criteria[].{at,by,round,text}",
			"goals[].filed.{at,by,finding,round}",
			"goals[].reports[].{flow,headline,status,summary}",
			"goals[].{acceptance_checks,authored_test,description,docs_remedy,failed_attempts,id,origin,pass_criteria,status,superseded_by,type}",
			"proposals[].*",
			"reopen_pairs[].events[].{check,check_name,output,return_code,timestamp}",
			"reopen_pairs[].{count,reopened_goal_id,state,trigger_goal_id}",
		]
		writes: {
			"notes": ["append"]
			"proposals": ["change"]
			"reopen_pairs[].state": ["set"]
		}
	}
	generate_content_batch: {
		reads: [
			"architecture.data_shapes[].{consumed_by,example,file,structure}",
			"config.task_profile",
			"goals[].{associated_files,description,status,type}",
		]
		writes: {
			"content_batch_sent": ["set"]
			"goals[].description": ["set"]
			"goals[].reports": ["append"]
			"goals[].status": ["set"]
			"notes": ["append"]
		}
	}
	goal_search_gate: {
		reads: [
			"goals[].added_criteria[].{at,by,round,text}",
			"goals[].failed_attempts[].{diagnosis_summary,flow,reason,target_file,target_symbol}",
			"goals[].reports[].{acceptance_vetoed,flow,headline,status,summary,verdict_lost}",
			"goals[].{acceptance_checks,description,docs_remedy,escalation_count,finding_signature,id,last_escalation_attempts,pass_criteria,retest_streak,type}",
			"notes[].{category,content,source_flow,tags}",
		]
		writes: {
			"goals[].escalation_count": ["raise"]
			"goals[].last_escalation_attempts": ["set"]
			"goals[].retest_streak": ["clear"]
		}
	}
	ground_design_gate_verdict: {
		reads: [
			"architecture.modules[].file",
			"architecture.{coherence_attempts,coherence_criteria}",
		]
		writes: {
			"architecture": ["set"]
			"architecture.coherence_attempts": ["raise"]
			"architecture.coherence_criteria": ["replace", "clear"]
			"architecture.coherence_reason": ["set", "clear"]
			"notes": ["append"]
		}
	}
	handle_events: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].file",
			"architecture.{creation_order,transient_files}",
			"config.{fleet,knobs}",
			"goals[].description",
			"notes[].event_id",
			"observed_transient_files",
		]
		writes: {
			"config.fleet": ["replace"]
			"config.knobs": ["replace"]
			"goals": ["append"]
			"notes": ["append"]
			"status": ["set"]
		}
	}
	harvest_polish_findings: {
		reads: [
			"config.polish_max_entries",
			"goals[].{finding_signature,last_completed_at,reports,retired_reports,status,type}",
			"pending_directive",
			"polish_designed",
			"polish_entries",
			"proposals[].{goal_id,signature,state}",
		]
		writes: {
			"consumer_session": ["set"]
			"goals[].docs_remedy": ["set"]
			"goals[].last_completed_at": ["set"]
			"goals[].pass_criteria": ["set"]
			"goals[].reports": ["clear"]
			"goals[].retired_reports": ["append"]
			"goals[].status": ["set"]
			"notes": ["append"]
			"pending_directive": ["set"]
			"pending_directive_round": ["set"]
			"polish_designed": ["replace"]
			"polish_entries": ["raise"]
			"proposals": ["append"]
			"quality_verified": ["clear"]
		}
	}
	harvest_quality_findings: {
		reads: [
			"goals[].reports[].{flow,headline,summary}",
			"goals[].{description,finding_signature,gate_failures,id,last_completed_at,origin,pass_criteria,retired_reports,shape_refutes,status,superseded_by,type}",
			"notes",
			"proposals[].{goal_id,signature,state}",
			"refuted_claims",
		]
		writes: {
			"goals": ["append"]
			"goals[].failed_attempts": ["append"]
			"goals[].gate_failures": ["raise", "clear"]
			"goals[].last_completed_at": ["set"]
			"goals[].reports": ["clear"]
			"goals[].repro_commands": ["replace"]
			"goals[].retired_reports": ["append"]
			"goals[].shape_refutes": ["raise"]
			"goals[].status": ["set"]
			"goals[].verification_evidence": ["set"]
			"notes": ["replace"]
			"proposals": ["append"]
			"quality_verified": ["set"]
			"refuted_claims": ["raise"]
		}
	}
	harvest_research_findings: {
		reads: [
			"goals[].{finding_signature,last_completed_at,reports,retired_reports,status}",
			"notes",
		]
		writes: {
			"goals[].last_completed_at": ["set"]
			"goals[].reports": ["clear"]
			"goals[].retired_reports": ["append"]
			"goals[].status": ["set"]
			"notes": ["append", "replace"]
		}
	}
	insert_new_symbol: {
		reads: ["config.task_profile"]
	}
	judge_task_completion: {
		reads: [
			"goals[].finding_signature",
			"task_definition.{attempts,completion_criteria}",
			"workspace_ledger[].{description,kind}",
		]
		writes: {
			"goals[].status": ["set"]
			"task_definition.attempts": ["raise"]
			"task_definition.last_feedback": ["set"]
			"workspace_ledger": ["append", "remove"]
		}
	}
	load_mission_state: {
		reads: [
			"goals",
			"id",
			"status",
		]
	}
	log_validation_notes: {
		writes: {
			"notes": ["append"]
		}
	}
	mark_quality_verified: {
		reads: [
			"goals",
			"refuted_claims",
		]
		writes: {
			"goals[].gate_failures": ["clear"]
			"quality_verified": ["set"]
			"refuted_claims": ["raise"]
		}
	}
	ocr_drain_batch: {
		reads: [
			"config.dataset_staging_dir",
			"status",
		]
	}
	open_escalation_session: {
		reads: ["config.web_research"]
	}
	open_router_session: {
		reads: ["objective"]
	}
	open_search_session: {
		reads: ["config.web_research"]
	}
	open_structural_session: {
		reads: [
			"architecture.data_shapes[].{consumed_by,content_brief,example,file,structure}",
			"architecture.interfaces[].{callee,caller,signature,symbol}",
			"architecture.modules[].{defines,file,imports_from,responsibility}",
			"architecture.state_shapes[].{name,owner,structure}",
			"architecture.{creation_order,import_scheme,notes,run_command,smoke_command}",
			"objective",
		]
	}
	oversize_cut_batch: {
		reads: ["config.dataset_staging_dir"]
	}
	park_on_gate_fault: {
		reads: ["notes"]
		writes: {
			"notes": ["append", "replace"]
			"status": ["set"]
		}
	}
	parse_and_store_architecture: {
		reads: ["architecture.{state_shapes,transient_files}"]
		writes: {
			"architecture": ["set"]
			"notes": ["append"]
		}
	}
	parse_and_store_research_plan: {
		reads: ["config.corpus_target"]
		writes: {
			"research_plan": ["set"]
		}
	}
	parse_contracts: {
		reads: [
			"architecture.data_shapes[].{consumed_by,example,file,structure}",
			"architecture.modules[].{file,imports_from}",
			"architecture.state_shapes[].{consumed_by,name,owner,structure}",
			"architecture.{creation_order,transient_files}",
			"goals[].{associated_files,description}",
		]
		writes: {
			"goals[].description": ["set"]
		}
	}
	pdf_extract_sweep_next: {
		reads: ["goals[].{id,status,type}"]
		writes: {
			"goals[].status": ["set"]
		}
	}
	persist_routing: {
		reads: [
			"config",
			"objective",
		]
		writes: {
			"config.flow_set": ["set"]
			"config.task_profile": ["set"]
			"pending_directive": ["set"]
			"router_findings": ["set"]
		}
	}
	persist_transient_files: {
		reads: ["architecture.transient_files"]
		writes: {
			"architecture.transient_files": ["replace"]
		}
	}
	prepare_tag_grounding: {
		reads: ["id"]
	}
	project_file_context: {
		reads: [
			"architecture.data_shapes[].{consumed_by,content_brief,example,file,structure}",
			"architecture.interfaces[].{callee,caller,signature,symbol}",
			"architecture.modules[].{defines,file,imports_from,responsibility}",
			"architecture.state_shapes[].{consumed_by,name,owner,structure}",
			"architecture.{import_scheme,notes,run_command}",
			"config.working_directory",
			"goals[].{description,type}",
			"notes[].{category,content,tags,timestamp}",
			"objective",
		]
	}
	project_fix_target_menu: {
		reads: [
			"architecture.data_shapes[].{consumed_by,file}",
			"architecture.modules[].{defines,file,responsibility}",
		]
	}
	project_interaction_context: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].{file,responsibility}",
			"architecture.run_command",
			"config.working_directory",
			"goals[].reports[].{flow,status,summary,timestamp}",
			"goals[].{description,id,status}",
			"notes[].{category,content,source_flow,tags,timestamp}",
			"objective",
		]
	}
	project_quality_overview: {
		reads: [
			"architecture.data_shapes[].{consumed_by,content_brief,example,file,structure}",
			"architecture.interfaces[].{callee,caller,signature,symbol}",
			"architecture.modules[].{defines,file}",
			"architecture.state_shapes[].{consumed_by,name,owner,structure}",
			"architecture.{creation_order,import_scheme,run_command}",
			"goals[].{description,origin,pass_criteria,status,superseded_by,type}",
			"objective",
		]
	}
	project_setup_context: {
		reads: [
			"architecture.data_shapes[].{file,structure}",
			"architecture.modules[].file",
			"architecture.{creation_order,import_scheme,init_files,run_command}",
			"config.working_directory",
			"objective",
			"workspace_ledger[].{description,kind,status}",
		]
	}
	push_note: {
		writes: {
			"notes": ["append"]
		}
	}
	quality_sweep_next: {
		reads: [
			"goals[].failed_attempts[].{crashed,diagnosis_summary,flow,pre_headline,reason,target_file,target_symbol}",
			"goals[].reports[].{change_spec,crashed,diagnosis_kind,failed_edit,files_affected,flow,headline,module_operation,module_statement,not_applied,recommended_flow,related_symbols,root_cause,status,summary,target_file,target_symbol}",
			"goals[].{description,diagnosis_traced,diagnosis_unresolved,finding_signature,id,repro_commands,round_failures,status,type,verification_evidence}",
			"reopen_pairs[].{reopened_goal_id,state,trigger_goal_id}",
		]
		writes: {
			"goals[].failed_attempts": ["append"]
			"goals[].round_failures": ["raise", "clear"]
			"goals[].status": ["set"]
		}
	}
	reconcile_acceptance: {
		reads: ["goals[].{acceptance_checks,acceptance_conflicts,authored_test,description,finding_signature,id,last_completed_at,reports,retired_reports,status}"]
		writes: {
			"goals": ["append"]
			"goals[].acceptance_checks": ["remove", "change"]
			"goals[].acceptance_conflicts": ["raise", "remove"]
			"goals[].acceptance_grounded": ["clear"]
			"goals[].last_completed_at": ["set"]
			"goals[].reports": ["clear"]
			"goals[].retired_reports": ["append"]
			"goals[].status": ["set"]
			"goals[].verification_evidence": ["set"]
			"notes": ["append"]
		}
	}
	record_unresolved_fix_target: {
		reads: ["goals[].{description,id}"]
		writes: {
			"goals[].reports": ["append"]
		}
	}
	regression_sweep: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].file",
			"architecture.{creation_order,transient_files}",
			"common_cause_seen",
			"goals[].{acceptance_checks,acceptance_grounded,description,finding_signature,id,last_completed_at,regression_autocompleted,regression_check_failed,regression_reopened,reports,retired_reports,status}",
			"observed_transient_files",
			"reopen_pairs[].{count,reopened_goal_id,state,trigger_goal_id}",
		]
		writes: {
			"common_cause_seen": ["append", "remove"]
			"goals[].capability_absent": ["clear"]
			"goals[].last_completed_at": ["set"]
			"goals[].regression_autocompleted": ["set"]
			"goals[].regression_check_failed": ["set", "clear"]
			"goals[].regression_reopened": ["set", "clear"]
			"goals[].reports": ["clear"]
			"goals[].retest_streak": ["clear"]
			"goals[].retired_reports": ["append"]
			"goals[].status": ["set"]
			"notes": ["append"]
			"regression_dirty": ["clear"]
			"reopen_pairs": ["append"]
			"reopen_pairs[].count": ["raise"]
			"reopen_pairs[].events": ["append"]
			"reopen_pairs[].state": ["set"]
		}
	}
	remove_module_line: {
		reads: ["config.task_profile"]
	}
	render_batch_blueprint: {
		reads: [
			"architecture.data_shapes[].{consumed_by,content_brief,example,file,structure}",
			"architecture.interfaces[].{callee,caller,signature,symbol}",
			"architecture.modules[].{defines,file,imports_from,responsibility}",
			"architecture.state_shapes[].{name,owner,structure}",
			"architecture.{creation_order,import_scheme,notes,run_command,smoke_command}",
		]
	}
	render_data_registry_brief: {
		reads: [
			"architecture.data_shapes[].{consumed_by,example,file,structure}",
			"goals[].{associated_files,description}",
		]
	}
	reopen_curation_goal: {
		reads: ["goals[].{status,type}"]
		writes: {
			"goals[].status": ["set"]
		}
	}
	reopen_extraction_goal: {
		reads: ["goals[].{status,type}"]
		writes: {
			"goals[].status": ["set"]
		}
	}
	reprobe_completion: {
		reads: ["task_definition.completion_criteria"]
	}
	research_decompose: {
		reads: ["config.web_research"]
	}
	run_batch_file_checks: {
		reads: [
			"architecture.data_shapes[].{consumed_by,example,file,structure}",
			"architecture.modules[].file",
			"architecture.{creation_order,run_command,smoke_command,transient_files}",
			"environment_verified",
			"goals[].{associated_files,description,interaction_mode,last_completed_at,reports,retired_reports,status,type}",
			"smoke_baseline_ok",
		]
		writes: {
			"goals[].last_completed_at": ["set"]
			"goals[].reports": ["clear"]
			"goals[].retired_reports": ["append"]
			"goals[].status": ["set"]
		}
	}
	run_goal_acceptance: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].file",
			"architecture.{creation_order,transient_files}",
			"observed_transient_files",
		]
	}
	run_stale_tests: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].file",
			"architecture.{creation_order,transient_files}",
			"observed_transient_files",
		]
	}
	run_test_suite_gate: {
		reads: [
			"config.{held_out_tests,test_gate}",
			"goals[].{authored_test,finding_signature,last_completed_at,repair_tests,reports,retired_reports,status}",
			"objective",
		]
		writes: {
			"goals": ["append"]
			"goals[].last_completed_at": ["set"]
			"goals[].reports": ["clear"]
			"goals[].retired_reports": ["append"]
			"goals[].status": ["set"]
			"tests_verified": ["set"]
		}
	}
	run_validation_checks: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].file",
			"architecture.{creation_order,transient_files}",
			"observed_transient_files",
		]
	}
	run_validation_checks_from_env: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].file",
			"architecture.{creation_order,run_command,smoke_command,transient_files}",
			"environment_verified",
			"goals[].{associated_files,description,id,import_reviewed,interaction_mode,last_completed_at,lint_reviewed,reports,retired_reports,status,type}",
			"smoke_baseline_ok",
		]
		writes: {
			"goals[].import_reviewed": ["set"]
			"goals[].last_completed_at": ["set"]
			"goals[].lint_reviewed": ["set"]
			"goals[].reports": ["clear"]
			"goals[].retired_reports": ["append"]
			"goals[].status": ["set"]
		}
	}
	scan_project: {
		reads: [
			"config.{audio,modality_sidecar_max_audio,modality_sidecar_max_images,vision}",
			"objective",
		]
	}
	session_next_file: {
		reads: [
			"architecture.data_shapes[].{consumed_by,example,file,structure}",
			"architecture.modules[].file",
			"architecture.state_shapes[].{consumed_by,name,owner,structure}",
			"architecture.{creation_order,transient_files}",
		]
	}
	slice_batch_files: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].file",
			"architecture.{creation_order,transient_files}",
			"config.task_profile",
		]
	}
	snapshot_workspace: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].file",
			"architecture.{creation_order,transient_files}",
			"observed_transient_files",
		]
	}
	splice_frame: {
		reads: ["config.task_profile"]
	}
	start_diagnosis_session: {
		reads: [
			"goals[].{authored_test,id,search_findings,search_findings_source}",
			"workspace_ledger[].{description,kind,status}",
		]
	}
	store_data_registry: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].file",
			"architecture.{creation_order,transient_files}",
		]
	}
	store_env_escalation_findings: {
		reads: [
			"common_cause_seen",
			"goals[].id",
		]
		writes: {
			"common_cause_seen": ["remove"]
			"goals[].search_findings": ["set"]
			"goals[].search_findings_source": ["set"]
			"notes": ["append"]
		}
	}
	store_goal_acceptance: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].file",
			"architecture.{creation_order,transient_files}",
			"goals[].{acceptance_checks,acceptance_derive_attempts,id}",
			"observed_transient_files",
		]
		writes: {
			"goals[].acceptance_checks": ["replace"]
			"goals[].acceptance_derive_attempts": ["raise"]
			"goals[].acceptance_grounded": ["set"]
		}
	}
	store_goal_search_findings: {
		reads: ["goals[].{description,escalation_count,id,retest_streak,search_findings}"]
		writes: {
			"goals[].escalation_count": ["set"]
			"goals[].last_escalation_attempts": ["set"]
			"goals[].retest_streak": ["set"]
			"goals[].search_findings": ["set"]
			"goals[].search_findings_source": ["set"]
		}
	}
	store_reground_criteria: {
		reads: ["task_definition.completion_criteria"]
		writes: {
			"task_definition.completion_criteria": ["replace"]
			"task_definition.completion_criteria_grounded": ["set"]
		}
	}
	store_reground_output_format: {
		reads: ["task_definition"]
		writes: {
			"task_definition.output_format_grounded": ["set"]
			"task_definition.output_format_spec": ["replace"]
		}
	}
	store_search_findings: {
		reads: ["task_definition"]
		writes: {
			"task_definition.search_findings": ["set"]
		}
	}
	store_survey_acceptance: {
		reads: [
			"architecture.data_shapes[].file",
			"architecture.modules[].file",
			"architecture.{creation_order,transient_files}",
			"goals[].{acceptance_checks,acceptance_derive_attempts,acceptance_grounded,authored_test,id}",
			"observed_transient_files",
		]
		writes: {
			"goals[].acceptance_checks": ["replace"]
			"goals[].acceptance_derive_attempts": ["raise"]
			"goals[].acceptance_grounded": ["set"]
		}
	}
	structural_sweep_next: {
		reads: [
			"architecture.data_shapes[].{consumed_by,example,file,structure}",
			"architecture.modules[].file",
			"architecture.{creation_order,run_command,smoke_command,transient_files}",
			"config.{flow_set,structural_mode,working_directory}",
			"content_batch_sent",
			"environment_verified",
			"goals[].added_criteria[].{at,by,round,text}",
			"goals[].failed_attempts[].{flow,reason}",
			"goals[].reports[].check_findings[].{code,file,kind,line,message}",
			"goals[].reports[].{change_spec,checks_failed,crashed,diagnosis_kind,flow,module_operation,module_statement,recommended_flow,related_symbols,root_cause,status,summary,target_file,target_symbol,terminal_output}",
			"goals[].{associated_files,batch_triaged,creation_parked_at,description,docs_remedy,id,import_reviewed,interaction_mode,last_completed_at,lint_reviewed,origin,pass_criteria,regression_autocompleted,regression_reopened,reports_archived,retired_reports,status,type}",
			"id",
			"seam_gate_tries",
			"smoke_baseline_ok",
			"structural_batch_sent",
		]
		writes: {
			"goals[].creation_parked_at": ["set"]
			"goals[].import_reviewed": ["set"]
			"goals[].last_completed_at": ["set"]
			"goals[].lint_reviewed": ["set"]
			"goals[].regression_reopened": ["set", "clear"]
			"goals[].reports": ["clear"]
			"goals[].retired_reports": ["append"]
			"goals[].status": ["set"]
			"notes": ["append"]
			"seam_gate_tries": ["raise"]
		}
	}
	supervise_corpus: {
		reads: [
			"config.fleet",
			"goals[].{description,finding_signature,milestone,status}",
		]
		writes: {
			"goals": ["append"]
			"goals[].description": ["set"]
			"goals[].last_completed_at": ["set"]
			"goals[].milestone": ["replace"]
			"goals[].status": ["set"]
			"notes": ["append"]
		}
	}
	swarm_diagnose_batch: {
		reads: [
			"goals[].reports[].check_findings[].{code,kind}",
			"goals[].reports[].{checks_failed,flow,status,terminal_output}",
			"goals[].{associated_files,batch_triaged,description,id,import_reviewed,lint_reviewed,status,type}",
		]
		writes: {
			"goals[].batch_triaged": ["set"]
			"goals[].lint_reviewed": ["set"]
			"goals[].reports": ["append"]
			"notes": ["append"]
		}
	}
	synth_check_done: {
		reads: ["config.synth"]
	}
	synth_generate_round: {
		reads: ["config.{llmvp_domains,synth}"]
	}
	synth_plan_round: {
		reads: ["config.synth"]
	}
	warning_sweep_next: {
		reads: ["pending_warnings[].{attempts,evidence,id,kind,prescribed_fix,source_flow,status,subject}"]
		writes: {
			"pending_warnings[].attempts": ["raise"]
			"pending_warnings[].status": ["set"]
		}
	}
	write_patched_file: {
		reads: ["config.task_profile"]
	}
	write_session_file: {
		reads: ["config.task_profile"]
	}
}
