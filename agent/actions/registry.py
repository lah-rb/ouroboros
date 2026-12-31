"""Action registry — register, lookup, and execute actions.

Actions are async callables with signature (StepInput) -> StepOutput.
The registry maps action names (referenced in flow YAML) to their implementations.
"""

from __future__ import annotations

import importlib
import logging
from typing import Awaitable, Callable

from agent.models import StepInput, StepOutput

logger = logging.getLogger(__name__)

# Type alias for action callables
ActionCallable = Callable[[StepInput], Awaitable[StepOutput]]


class ActionNotFoundError(Exception):
    """Raised when a requested action is not in the registry."""

    pass


class ActionRegistry:
    """Registry mapping action names to async callable implementations.

    Actions are referenced by name in flow YAML step definitions.
    The registry provides lookup and execution.
    """

    def __init__(self) -> None:
        self._actions: dict[str, ActionCallable] = {}

    def register(self, name: str, action: ActionCallable) -> None:
        """Register an action callable under a name.

        Args:
            name: The action name as referenced in flow YAML.
            action: An async callable with signature (StepInput) -> StepOutput.

        Raises:
            ValueError: If the name is already registered (a second
                registration would silently replace the first).
        """
        if name in self._actions:
            raise ValueError(f"Action {name!r} is already registered")
        self._actions[name] = action

    def get(self, name: str) -> ActionCallable:
        """Look up an action by name.

        Args:
            name: The action name.

        Returns:
            The registered action callable.

        Raises:
            ActionNotFoundError: If no action is registered under that name.
        """
        if name not in self._actions:
            raise ActionNotFoundError(
                f"Action {name!r} not found. "
                f"Registered actions: {list(self._actions.keys())}"
            )
        return self._actions[name]

    def has(self, name: str) -> bool:
        """Check if an action is registered."""
        return name in self._actions

    @property
    def registered_actions(self) -> list[str]:
        """List all registered action names."""
        return list(self._actions.keys())

    def name_map(self) -> dict[str, str]:
        """Registered action name -> the name of the function that runs it
        (an alias maps to the function it names)."""
        return {name: getattr(fn, "__name__", "") for name, fn in self._actions.items()}


# ── Built-in Actions ──────────────────────────────────────────────────


async def action_read_files(step_input: StepInput) -> StepOutput:
    """Read a file through the effects interface.

    With no effects the read is refused (file_found False): the loop always
    injects effects, and a direct open() would bypass the effects seam.

    Params:
        target: Path to the file to read.

    Publishes:
        target_file: dict with 'path' and 'content' keys.
        related_files: list (empty for now).

    Result:
        file_found: bool indicating whether the file exists.
    """
    target = step_input.params.get("target", "")

    if not target:
        return StepOutput(
            result={"file_found": False},
            observations="No target file path provided.",
            context_updates={},
        )

    # Use effects interface if available
    if step_input.effects is not None:
        fc = await step_input.effects.read_file(target)
        if fc.exists:
            content = fc.content or ""
            result: dict = {"file_found": True, "content_bytes": len(content)}
            if step_input.params.get("size_for_rewrite"):
                # Rewrite's size gate (2026-09-26): a whole-file regeneration
                # reads the file AND writes it back, so it is sized by the
                # whole-if-it-fits rule (agent/context_fit.py) with the file's
                # own regeneration counted as used. It replaces a fixed
                # 24,000-char gate sized for one 32k window (engine.py at
                # 40KB built a 39k-token prompt against it, 2026-08-07).
                from agent.context_fit import fit, measure

                (file_tokens,), _how = await measure(step_input.effects, [content])
                f = await fit(step_input.effects, content, used=file_tokens)
                result["whole_rewrite_fits"] = f.whole
                result["rewrite_fit"] = f.describe()
            return StepOutput(
                result=result,
                observations=f"Read {fc.size} characters from {target}",
                context_updates={
                    "target_file": {"path": fc.path, "content": fc.content},
                    "related_files": [],
                },
            )
        else:
            return StepOutput(
                result={"file_found": False},
                observations=f"File not found: {target}",
                context_updates={},
            )

    # No effects: refuse rather than read the disk directly (see above).
    return StepOutput(
        result={"file_found": False},
        observations="No effects available — file read skipped",
        context_updates={},
    )


async def action_log_completion(step_input: StepInput) -> StepOutput:
    """Terminal action that logs completion and produces a summary.

    Publishes:
        summary: A summary string of the flow execution.
    """
    summary = step_input.params.get("message", "Flow completed successfully.")

    return StepOutput(
        result={"completed": True},
        observations=summary,
        context_updates={
            "summary": summary,
        },
    )


async def action_flag_rewrite_too_large(step_input: StepInput) -> StepOutput:
    """Terminal for rewrite's size gate: the target is too large for a
    whole-file regeneration (the prompt would overflow the context window —
    engine.py at 40KB built a 39k-token prompt against a 32k window, burning
    the round). Publishes a headline that rides the failed report into the
    next diagnose seed, steering it to name a SYMBOL-scoped target (patch
    works at any file size)."""
    tf = step_input.context.get("target_file") or {}
    path = tf.get("path", "the target") if isinstance(tf, dict) else "the target"
    size = len(tf.get("content", "") or "") if isinstance(tf, dict) else 0
    headline = (
        f"{path} is too large ({size // 1024}KB) for a whole-file rewrite on "
        f"this model's window — a symbol-scoped fix is required: name the "
        f"specific function/method in target_symbol"
    )
    logger.warning("rewrite size gate: %s", headline)
    return StepOutput(
        result={"too_large": True},
        observations=headline,
        # edit_refused rides the failed report (DirectiveReport.edit_refused):
        # nothing was written, so the sweep must not book an attempt or seed
        # the next diagnosis from this refusal (FIX_LIST tier_20260924 §11.4).
        context_updates={"headline": headline, "edit_refused": True},
    )


async def action_noop(step_input: StepInput) -> StepOutput:
    """No-op action — does nothing, returns empty result.

    Useful for testing transitions without side effects.
    """
    return StepOutput(
        result={},
        observations="No-op action executed.",
        context_updates={},
    )


# Every registered action, in registration order: the module under
# agent/actions/ that defines it, and the names it registers there. A name
# `n` runs that module's `action_n`, except the names in _FUNCTION_NAMES.
# A module appears once per run of consecutive names.
_ACTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # The built-ins defined above.
    ("registry", ("read_files", "log_completion", "noop", "flag_rewrite_too_large")),
    (
        "mission_actions",
        (
            "load_mission_state",
            "stop_without_mission",
            "handle_events",
            "finalize_mission",
            "park_on_gate_fault",
            "enter_idle",
            "design_gate",
            "parse_and_store_architecture",
            "ground_design_gate_verdict",
            "persist_transient_files",
            "derive_project_goals",
            "derive_directive_goals",
            "check_pipeline_phase",
            "structural_sweep_next",
        ),
    ),
    (
        "batch_structural_actions",
        ("slice_batch_files", "run_batch_file_checks", "apply_batch_results"),
    ),
    (
        "session_structural_actions",
        (
            "open_structural_session",
            "session_next_file",
            "write_session_file",
            "rewind_session_turn",
            "check_session_file",
        ),
    ),
    ("extraction_actions", ("derive_extraction_goals",)),
    ("operations_actions", ("derive_task_goal", "judge_task_completion")),
    (
        "oracle_actions",
        (
            "record_output_sanity",
            "check_artifact_oracles",
            "check_boot_liveness",
            "gate_reground_output_format",
        ),
    ),
    ("operations_actions", ("store_reground_output_format",)),
    ("oracle_actions", ("gate_reground_criteria",)),
    (
        "operations_actions",
        ("store_reground_criteria", "exa_probe_gate", "store_search_findings"),
    ),
    (
        "oracle_actions",
        ("reprobe_completion", "record_completion_verify", "check_profile_oracle"),
    ),
    (
        "extraction_actions",
        (
            "pdf_extract_sweep_next",
            "extract_pdf_batch",
            "ocr_drain_batch",
            "check_extraction_complete",
            "reopen_extraction_goal",
        ),
    ),
    (
        "curation_actions",
        (
            "derive_curation_goals",
            "fig_review_sweep_next",
            "fig_review_batch",
            "figtext_drain_batch",
        ),
    ),
    ("translation_actions", ("translate_drain_batch",)),
    ("table_triage_actions", ("table_triage_drain_batch",)),
    ("oversize_cut", ("oversize_cut_batch",)),
    ("ocr_loop_actions", ("ocr_loop_batch",)),
    ("synth_actions", ("synth_plan_round", "synth_generate_round", "synth_check_done")),
    (
        "curation_actions",
        (
            "curate_drain_batch",
            "repack_drain_batch",
            "curate_sweep_next",
            "curate_ingest_review",
            "curate_pack_data",
            "curate_book_result",
            "check_curation_complete",
            "build_corpus_dataset",
            "reopen_curation_goal",
        ),
    ),
    ("mission_actions", ("functional_sweep_next", "harvest_quality_findings")),
    (
        "survey_actions",
        (
            "check_survey_evidence",
            "store_survey_acceptance",
            "book_survey_results",
        ),
    ),
    (
        "polish_actions",
        (
            "mark_quality_verified",
            "read_shipped_docs",
            "prepare_questionnaire",
            "record_answer",
            "harvest_polish_findings",
            "route_polish_findings",
            "split_consumer_brief",
            "polish_entry_not_run",
        ),
    ),
    ("admission_actions", ("admit_proposals",)),
    (
        "contention_actions",
        (
            "gather_contention",
            "apply_contention_resolution",
            "apply_reversal_ruling",
        ),
    ),
    (
        "mission_actions",
        (
            "quality_sweep_next",
            "warning_sweep_next",
            "run_test_suite_gate",
            "regression_sweep",
            "store_env_escalation_findings",
            "persist_routing",
        ),
    ),
    (
        "router_actions",
        ("open_router_session", "router_read", "router_run", "conclude_route"),
    ),
    ("mission_actions", ("apply_fix_target", "record_unresolved_fix_target")),
    (
        "refinement_actions",
        (
            "push_note",
            "scan_project",
            "extract_search_queries",
            "exa_search",
            "run_validation_checks",
        ),
    ),
    ("operations_actions", ("detect_solver_task", "run_property_probe")),
    ("refinement_actions", ("execute_project_setup", "apply_quality_gate_results")),
    (
        "verification_actions",
        (
            "prepare_finding_verification",
            "record_finding_verification",
            "apply_verification_results",
        ),
    ),
    (
        "scholarly_actions",
        (
            "scholarly_search",
            "load_query_history",
            "snowball_expand",
            "merge_candidates",
            "catalog_batch_next",
            "recover_oa_locations",
            "mine_bibliographies",
            "biblio_snowball",
        ),
    ),
    # resolve_oa_pdf, download_papers, navigate_landing_page and
    # fetch_references run inside acquire_batch (with an OCR lane); they are
    # Python functions, not flow actions.
    ("acquire_overlap_actions", ("acquire_batch",)),
    ("scholarly_actions", ("apply_paper_tags",)),
    (
        "research_plan_actions",
        (
            "parse_and_store_research_plan",
            "derive_research_goals",
        ),
    ),
    (
        "intake_actions",
        (
            "supervise_corpus",
            "discover_lane_select",
            "discover_lane_record",
            "catalog_lane_select",
            "catalog_lane_release",
        ),
    ),
    ("research_plan_actions", ("harvest_research_findings",)),
    (
        "research_gate_actions",
        (
            "check_aspect_coverage",
            "finalize_crosslinks",
            "prepare_tag_grounding",
            "record_tag_grounding",
            "apply_research_gate_results",
        ),
    ),
    ("diagnostic_actions", ("compile_diagnosis", "create_fix_task_from_diagnosis")),
    ("file_ops_actions", ("apply_multi_file_changes", "name_edit_failure")),
    (
        "research_actions",
        ("build_and_query_repomap", "validate_cross_file_consistency"),
    ),
    (
        "interactive_actions",
        (
            "start_interactive_session",
            "send_interaction",
            "close_interactive_session",
            "close_terminal",
            "flush_transient_files",
            "snapshot_workspace",
            "probe_eval_context",
            "note_lost_ux_assessment",
            "note_empty_session",
            "note_gate_without_terminal",
            "size_world_view",
            "fetch_world_entry",
            "confirm_close_gate",
            "execute_commands_batch",
            "end_inference_session",
        ),
    ),
    (
        "ast_actions",
        (
            "extract_symbol_bodies",
            "fetch_symbol_body",
            "start_edit_session",
            "prepare_next_rewrite",
            "load_next_file",
            "write_patched_file",
            "build_call_graph",
            "insert_new_symbol",
            "prepare_insert_context",
            "rewrite_symbol_turn",
            "capture_bail_turn",
            "finalize_edit_session",
            "close_edit_session",
        ),
    ),
    ("data_ops_actions", ("translate_data_ops_turn", "apply_data_ops")),
    (
        "frame_actions",
        (
            "check_module_fix",
            "remove_module_line",
            "next_import_fix",
            "localize_fix_target",
            "prepare_frame",
            "rewrite_frame_turn",
            "splice_frame",
        ),
    ),
    (
        "pipeline_actions",
        (
            "lookup_validation_env",
            "run_validation_checks_from_env",
            "check_data_file",
            "persist_validation_env",
            "log_validation_notes",
            "check_dependency_coverage",
            "check_declared_dependencies",
            "parse_dep_check_result",
            "collect_env_field",
            "verify_project_env",
            "parse_inference_json",
            "evaluate_deterministic_result",
            "gate_goal_acceptance",
            "run_goal_acceptance",
            "store_goal_acceptance",
            "apply_acceptance_verdict",
            "reconcile_acceptance",
        ),
    ),
    (
        "reporting_actions",
        (
            "compile_directive_report",
            "note_failed_edit",
            "build_directive_report",
            "note_setup_skipped",
            "attach_directive_report",
        ),
    ),
    (
        "diagnosis_session_actions",
        (
            "start_diagnosis_session",
            "execute_symbol_trace",
            "conclude_diagnosis",
            "systemic_scan",
            "gate_author_test",
        ),
    ),
    ("authored_test_actions", ("author_regression_test",)),
    ("diagnosis_session_actions", ("goal_search_gate", "store_goal_search_findings")),
    (
        "escalation_actions",
        (
            "open_escalation_session",
            "escalation_read",
            "escalation_run",
            "escalation_propose",
            "escalation_fold_search",
            "escalation_fold_consult",
            "conclude_escalation",
        ),
    ),
    (
        "contract_swarm_actions",
        (
            "parse_contracts",
            "generate_content_batch",
            "swarm_diagnose_batch",
            "apply_contract_review",
            "swarm_generate_symbols",
            "assemble_contract_files",
            "run_contract_doctests",
            "run_contract_typecheck",
            "store_data_registry",
        ),
    ),
    (
        "deep_search_actions",
        ("open_search_session", "search_run", "condense_results", "conclude_search"),
    ),
    (
        "deep_research_actions",
        (
            "research_decompose",
            "research_select",
            "research_wave",
            "research_verify",
            "research_merge_reflect",
            "research_synthesize",
        ),
    ),
)

# Registered names whose function is not `action_<name>`.
_FUNCTION_NAMES = {"execute_commands_batch": "action_execute_commands_batch_mcp"}


def build_action_registry() -> ActionRegistry:
    """An ActionRegistry holding every action in _ACTIONS. The action
    modules are imported here, when the registry is built, not when this
    module is imported."""
    registry = ActionRegistry()
    for module_name, names in _ACTIONS:
        module = importlib.import_module(f"agent.actions.{module_name}")
        for name in names:
            function = _FUNCTION_NAMES.get(name, f"action_{name}")
            registry.register(name, getattr(module, function))
    return registry
