# Ouroboros Blueprint

Generated: 2026-12-31T18:46:16.354437+00:00
Source Hash: `1d72441b713d…`
Flows: **64** | Actions: **229** | Context Keys: **291**

## Legend

### Data Flow Symbols
| Symbol | Name | Meaning |
|--------|------|---------|
| ○ | Required Input | Data the flow cannot execute without |
| ◑ | Optional Input | Data that enriches but isn't required |
| ● | Published Output | Context key added to accumulator |
| ◆ | Terminal Status | Terminal outcome of a flow |

### Step Type Symbols
| Symbol | Name | Meaning |
|--------|------|---------|
| ▷ | Inference Step | Step that invokes LLM inference |
| □ | Action Step | Generic computation (registered callable) |
| ↳ | Sub-flow Invocation | Delegates to a child flow |
| ⟲ | Tail-call | Continues execution in another flow |
| ∅ | Noop Step | Pass-through for routing logic only |

### Resolver Symbols
| Symbol | Name | Meaning |
|--------|------|---------|
| ⑂ | Rule Resolver | Deterministic condition evaluation, no inference cost |

### Effect & System Symbols
| Symbol | Name | Meaning |
|--------|------|---------|
| 𓉗 | File System | File read/write operations |
| 𓇴→ | Persistence Write | Save to persistent state |
| →𓇴 | Persistence Read | Load from persistent state |
| 𓇆 | Notes/Learnings | Accumulated observations and learnings |
| 𓁿 | Frustration | Emotional weight of accumulated failure |
| ⌘ | Subprocess | Terminal/shell execution |
| ⟶ | Inference Call | Token flow to/from model |

### Gate Symbols
| Symbol | Name | Meaning |
|--------|------|---------|
| 𓉫 | Gate Open | Checkpoint passed, path available |
| 𓉪 | Gate Closed | Checkpoint failed, path blocked |

## System Diagrams

### mission_control — Agent Orchestration Hub

```mermaid
flowchart TD
    %% mission_control v9

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_state["□ load_state ⑂"]
    apply_last_result["□ apply_last_result ⑂"]
    process_events["□ process_events ⑂"]
    check_phase["□ check_phase ⑂"]
    admit_proposals["□ admit_proposals ⑂"]
    admission_blocked(["◆ □ admission_blocked"])
    dispatch_planning[/"⟲ ∅ dispatch_planning"\]
    dispatch_replan[/"⟲ ∅ dispatch_replan"\]
    structural_sweep_next["□ structural_sweep_next ⑂"]
    structural_blocked(["◆ □ structural_blocked"])
    dispatch_session_create[/"⟲ ∅ dispatch_session_create"\]
    dispatch_batch_create[/"⟲ ∅ dispatch_batch_create"\]
    dispatch_content_batch[/"⟲ ∅ dispatch_content_batch"\]
    dispatch_diagnose_batch[/"⟲ ∅ dispatch_diagnose_batch"\]
    dispatch_structural_create[/"⟲ ∅ dispatch_structural_create"\]
    dispatch_structural_fix[/"⟲ ∅ dispatch_structural_fix"\]
    dispatch_environment_setup[/"⟲ ∅ dispatch_environment_setup"\]
    functional_sweep_next["□ functional_sweep_next ⑂"]
    functional_blocked(["◆ □ functional_blocked"])
    resolve_fix_target{{"▷ resolve_fix_target"}}
    record_unresolved_fix_target[/"⟲ □ record_unresolved_fix_target"\]
    apply_fix_target["□ apply_fix_target ⑂"]
    warning_sweep_next["□ warning_sweep_next ⑂"]
    dispatch_warning_diagnosis[/"⟲ ∅ dispatch_warning_diagnosis"\]
    dispatch_functional_test[/"⟲ ∅ dispatch_functional_test"\]
    dispatch_functional_survey[/"⟲ ∅ dispatch_functional_survey"\]
    dispatch_functional_fix[/"⟲ ∅ dispatch_functional_fix"\]
    dispatch_quality_gate[["↳ dispatch_quality_gate ⑂"]]
    quality_blocked(["◆ □ quality_blocked"])
    mark_quality_verified["□ mark_quality_verified ⑂"]
    dispatch_polish_gate[["↳ dispatch_polish_gate ⑂"]]
    harvest_polish_findings["□ harvest_polish_findings ⑂"]
    harvest_quality_findings["□ harvest_quality_findings ⑂"]
    reopen_limit_blocked(["◆ □ reopen_limit_blocked"])
    quality_sweep_next["□ quality_sweep_next ⑂"]
    dispatch_test_gate["□ dispatch_test_gate ⑂"]
    regression_sweep_next["□ regression_sweep_next ⑂"]
    dispatch_env_escalation[["↳ dispatch_env_escalation ⑂"]]
    store_env_escalation["□ store_env_escalation ⑂"]
    dispatch_quality_fix[/"⟲ ∅ dispatch_quality_fix"\]
    completed(["◆ □ completed"])
    idle[/"⟲ □ idle"\]
    aborted(["◆ □ aborted"])

    style load_state stroke-width:3px,stroke:#2d5a27

    load_state -->|⑂ result.mission.status == 'active'| apply_last_result
    load_state -->|⑂ result.mission.status == 'paused'| idle
    load_state -->|⑂ result.mission.status == 'completed'| completed
    load_state -->|⑂ always| aborted
    apply_last_result -->|⑂ result.events_pending == true| process_events
    apply_last_result -->|⑂ context.mission.pending_directive != ''| check_phase
    apply_last_result -->|⑂ result.needs_plan == true| dispatch_planning
    apply_last_result -->|⑂ always| check_phase
    process_events -->|⑂ result.abort_requested == true| aborted
    process_events -->|⑂ result.pause_requested == true| idle
    process_events -->|⑂ always| check_phase
    check_phase -->|⑂ result.phase == 'admission'| admit_proposals
    check_phase -->|⑂ result.phase == 'replan'| dispatch_replan
    check_phase -->|⑂ result.phase == 'contention'| dispatch_replan
    check_phase -->|⑂ result.phase == 'regression'| regression_sweep_next
    check_phase -->|⑂ result.phase == 'plan'| dispatch_planning
    check_phase -->|⑂ result.phase == 'structural'| structural_sweep_next
    check_phase -->|⑂ result.phase == 'environment'| dispatch_environment_setup
    check_phase -->|⑂ result.phase == 'warning'| warning_sweep_next
    check_phase -->|⑂ result.phase == 'functional'| functional_sweep_next
    check_phase -->|⑂ result.phase == 'quality_fix'| quality_sweep_next
    check_phase -->|⑂ result.phase == 'test_suite'| dispatch_test_gate
    check_phase -->|⑂ result.phase == 'quality'| dispatch_quality_gate
    check_phase -->|⑂ result.phase == 'polish'| dispatch_polish_gate
    check_phase -->|⑂ result.phase == 'complete'| completed
    check_phase -->|⑂ always| dispatch_planning
    admit_proposals -->|⑂ result.unadmitted == true| admission_blocked
    admit_proposals -->|⑂ result.blocked == true| reopen_limit_blocked
    admit_proposals -->|⑂ always| check_phase
    tc_dispatch_planning(("⟲ design_and_plan"))
    style tc_dispatch_planning fill:#f0e6f6,stroke:#663399
    dispatch_planning -.->|tail-call| tc_dispatch_planning
    tc_dispatch_replan(("⟲ replan"))
    style tc_dispatch_replan fill:#f0e6f6,stroke:#663399
    dispatch_replan -.->|tail-call| tc_dispatch_replan
    structural_sweep_next -->|⑂ result.needs_replan == true| dispatch_replan
    structural_sweep_next -->|⑂ result.sweep_complete == true| check_phase
    structural_sweep_next -->|⑂ result.blocked == true| structural_blocked
    structural_sweep_next -->|⑂ result.needs_batch_create == true| dispatch_batch_create
    structural_sweep_next -->|⑂ result.needs_session_create == true| dispatch_session_create
    structural_sweep_next -->|⑂ result.needs_content_batch == true| dispatch_content_batch
    structural_sweep_next -->|⑂ result.needs_diagnose_batch == true| dispatch_diagnose_batch
    structural_sweep_next -->|⑂ result.needs_create == true| dispatch_structural_create
    structural_sweep_next -->|⑂ result.needs_fix == true| dispatch_structural_fix
    structural_sweep_next -->|⑂ always| check_phase
    tc_dispatch_session_create(("⟲ build_structure_session"))
    style tc_dispatch_session_create fill:#f0e6f6,stroke:#663399
    dispatch_session_create -.->|tail-call| tc_dispatch_session_create
    tc_dispatch_batch_create(("⟲ build_structure"))
    style tc_dispatch_batch_create fill:#f0e6f6,stroke:#663399
    dispatch_batch_create -.->|tail-call| tc_dispatch_batch_create
    tc_dispatch_content_batch(("⟲ create_content_batch"))
    style tc_dispatch_content_batch fill:#f0e6f6,stroke:#663399
    dispatch_content_batch -.->|tail-call| tc_dispatch_content_batch
    tc_dispatch_diagnose_batch(("⟲ diagnose_batch"))
    style tc_dispatch_diagnose_batch fill:#f0e6f6,stroke:#663399
    dispatch_diagnose_batch -.->|tail-call| tc_dispatch_diagnose_batch
    tc_dispatch_structural_create(("⟲ file_ops"))
    style tc_dispatch_structural_create fill:#f0e6f6,stroke:#663399
    dispatch_structural_create -.->|tail-call| tc_dispatch_structural_create
    tc_dispatch_structural_fix(("⟲ $ref:context.dispatch_config.flow"))
    style tc_dispatch_structural_fix fill:#f0e6f6,stroke:#663399
    dispatch_structural_fix -.->|tail-call| tc_dispatch_structural_fix
    tc_dispatch_environment_setup(("⟲ project_ops"))
    style tc_dispatch_environment_setup fill:#f0e6f6,stroke:#663399
    dispatch_environment_setup -.->|tail-call| tc_dispatch_environment_setup
    functional_sweep_next -->|⑂ result.sweep_complete == true| check_phase
    functional_sweep_next -->|⑂ result.blocked == true| functional_blocked
    functional_sweep_next -->|⑂ result.needs_survey == true| dispatch_functional_survey
    functional_sweep_next -->|⑂ result.needs_test == true| dispatch_functional_test
    functional_sweep_next -->|⑂ result.needs_fix == true| dispatch_functional_fix
    functional_sweep_next -->|⑂ result.needs_target_resolution == true| resolve_fix_target
    functional_sweep_next -->|⑂ always| check_phase
    tc_record_unresolved_fix_target(("⟲ mission_control"))
    style tc_record_unresolved_fix_target fill:#f0e6f6,stroke:#663399
    record_unresolved_fix_target -.->|tail-call| tc_record_unresolved_fix_target
    apply_fix_target -->|⑂ result.target_applied == true| dispatch_functional_fix
    apply_fix_target -->|⑂ always| check_phase
    warning_sweep_next -->|⑂ result.needs_diagnosis == true| dispatch_warning_diagnosis
    warning_sweep_next -->|⑂ always| check_phase
    tc_dispatch_warning_diagnosis(("⟲ diagnose_issue"))
    style tc_dispatch_warning_diagnosis fill:#f0e6f6,stroke:#663399
    dispatch_warning_diagnosis -.->|tail-call| tc_dispatch_warning_diagnosis
    tc_dispatch_functional_test(("⟲ interact"))
    style tc_dispatch_functional_test fill:#f0e6f6,stroke:#663399
    dispatch_functional_test -.->|tail-call| tc_dispatch_functional_test
    tc_dispatch_functional_survey(("⟲ survey"))
    style tc_dispatch_functional_survey fill:#f0e6f6,stroke:#663399
    dispatch_functional_survey -.->|tail-call| tc_dispatch_functional_survey
    tc_dispatch_functional_fix(("⟲ $ref:context.dispatch_config.flow"))
    style tc_dispatch_functional_fix fill:#f0e6f6,stroke:#663399
    dispatch_functional_fix -.->|tail-call| tc_dispatch_functional_fix
    dispatch_quality_gate -->|⑂ result.status == 'success'| mark_quality_verified
    dispatch_quality_gate -->|⑂ result.status == 'blocked'| quality_blocked
    dispatch_quality_gate -->|⑂ always| harvest_quality_findings
    mark_quality_verified -->|⑂ always| check_phase
    dispatch_polish_gate -->|⑂ always| harvest_polish_findings
    harvest_polish_findings -->|⑂ always| check_phase
    harvest_quality_findings -->|⑂ result.done == true| completed
    harvest_quality_findings -->|⑂ result.blocked == true| reopen_limit_blocked
    harvest_quality_findings -->|⑂ always| check_phase
    quality_sweep_next -->|⑂ result.needs_fix == true| dispatch_quality_fix
    quality_sweep_next -->|⑂ always| check_phase
    dispatch_test_gate -->|⑂ always| check_phase
    regression_sweep_next -->|⑂ result.common_cause == true| dispatch_env_escalation
    regression_sweep_next -->|⑂ always| check_phase
    dispatch_env_escalation -->|⑂ always| store_env_escalation
    store_env_escalation -->|⑂ always| check_phase
    tc_dispatch_quality_fix(("⟲ $ref:context.dispatch_config.flow"))
    style tc_dispatch_quality_fix fill:#f0e6f6,stroke:#663399
    dispatch_quality_fix -.->|tail-call| tc_dispatch_quality_fix
    tc_idle(("⟲ mission_control"))
    style tc_idle fill:#f0e6f6,stroke:#663399
    idle -.->|tail-call| tc_idle

    style completed fill:#c8e6c9,stroke:#2d5a27
    style aborted fill:#ffcdd2,stroke:#b71c1c
```

### All Flows — System Architecture View

```mermaid
flowchart TD
    %% Ouroboros System View — All Architectural Flows

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    add_symbol["add_symbol\n6 steps ▷1"]
    biblio_drain["biblio_drain\n3 steps"]
    build_contracts["build_contracts\n18 steps ▷3"]
    build_structure["build_structure\n11 steps ▷1"]
    build_structure_contracted["build_structure_contracted\n15 steps ▷3"]
    build_structure_integrated["build_structure_integrated\n20 steps ▷4"]
    build_structure_session["build_structure_session\n14 steps ▷2"]
    catalog_drain["catalog_drain\n9 steps ▷1"]
    chat_control["chat_control\n6 steps ▷2"]
    classify["classify\n12 steps ▷1"]
    consumer_session["consumer_session\n6 steps ▷1"]
    create["create\n6 steps ▷2"]
    create_content_batch["create_content_batch\n5 steps"]
    curate_control["curate_control\n16 steps"]
    curate_drain["curate_drain\n2 steps"]
    curate_gate["curate_gate\n4 steps"]
    curate_paper["curate_paper\n5 steps"]
    data_patch["data_patch\n5 steps"]
    deep_research["deep_research\n9 steps"]
    deep_search["deep_search\n9 steps ▷1"]
    design_and_plan["design_and_plan\n19 steps ▷3"]
    diagnose_batch["diagnose_batch\n5 steps"]
    diagnose_issue["diagnose_issue\n22 steps ▷2"]
    discover_drain["discover_drain\n6 steps"]
    discover_round["discover_round\n7 steps ▷1"]
    escalate["escalate\n17 steps ▷3"]
    extract_control["extract_control\n13 steps"]
    extract_gate["extract_gate\n3 steps"]
    extract_pdfs["extract_pdfs\n3 steps"]
    fig_review["fig_review\n3 steps"]
    figtext_drain["figtext_drain\n2 steps"]
    file_ops["file_ops\n30 steps"]
    ingest_workspace["ingest_workspace\n9 steps ▷1"]
    interact["interact\n34 steps ▷6"]
    mission_control["mission_control\n43 steps ▷1"]
    mission_control_contracted["mission_control_contracted\n42 steps ▷1"]
    mission_control_integrated["mission_control_integrated\n42 steps ▷1"]
    mission_control_swarm["mission_control_swarm\n42 steps ▷1"]
    oa_recover_drain["oa_recover_drain\n2 steps"]
    ocr_drain["ocr_drain\n2 steps"]
    ocr_loop_drain["ocr_loop_drain\n2 steps"]
    ops_control["ops_control\n9 steps"]
    ops_task["ops_task\n31 steps ▷8"]
    oversize_cut_drain["oversize_cut_drain\n2 steps"]
    patch["patch\n11 steps"]
    patch_module["patch_module\n6 steps"]
    plan_research["plan_research\n6 steps ▷1"]
    polish_gate["polish_gate\n17 steps ▷5"]
    prepare_context["prepare_context\n4 steps"]
    project_ops["project_ops\n19 steps ▷2"]
    quality_gate["quality_gate\n37 steps ▷8"]
    repack_drain["repack_drain\n2 steps"]
    replan["replan\n15 steps ▷4"]
    research["research\n6 steps ▷2"]
    research_control_v3["research_control_v3\n13 steps"]
    research_gate["research_gate\n9 steps ▷1"]
    rewrite["rewrite\n9 steps ▷2"]
    run_commands["run_commands\n4 steps"]
    run_session["run_session\n7 steps ▷2"]
    set_env["set_env\n5 steps ▷1"]
    survey["survey\n23 steps ▷6"]
    synth_control["synth_control\n9 steps"]
    table_triage_drain["table_triage_drain\n2 steps"]
    translate_drain["translate_drain\n2 steps"]

    classify -.->|⟲ handoff_code_core| ingest_workspace
    classify -.->|⟲ handoff_ops| ops_control
    create_content_batch -.->|⟲ report_success| mission_control
    escalate ==>|↳ do_web_search| deep_search
    build_structure -.->|⟲ report_success| project_ops
    build_structure -.->|⟲ report_failed| mission_control
    build_structure ==>|↳ run_set_env| set_env
    build_structure_session -.->|⟲ report_success| project_ops
    build_structure_session -.->|⟲ report_failed| mission_control
    design_and_plan -.->|⟲ complete| mission_control
    design_and_plan ==>|↳ quick_domain_research| research
    design_and_plan ==>|↳ deep_domain_research| deep_research
    diagnose_issue -.->|⟲ done| mission_control
    diagnose_issue ==>|↳ do_escalate| escalate
    file_ops -.->|⟲ report_success| mission_control
    file_ops ==>|↳ run_create| create
    file_ops ==>|↳ run_module_frame_edit| patch_module
    file_ops ==>|↳ run_patch| patch
    file_ops ==>|↳ run_add_symbol| add_symbol
    file_ops ==>|↳ run_data_patch| data_patch
    file_ops ==>|↳ run_rewrite| rewrite
    file_ops ==>|↳ run_set_env| set_env
    file_ops ==>|↳ escalate_diagnose| diagnose_issue
    ingest_workspace -.->|⟲ handoff| mission_control
    ingest_workspace ==>|↳ domain_research| research
    interact -.->|⟲ report_success| mission_control
    interact ==>|↳ run_deterministic| run_commands
    interact ==>|↳ gather_context| prepare_context
    interact ==>|↳ run_session| run_session
    mission_control -.->|⟲ dispatch_planning| design_and_plan
    mission_control -.->|⟲ dispatch_replan| replan
    mission_control -.->|⟲ dispatch_session_create| build_structure_session
    mission_control -.->|⟲ dispatch_batch_create| build_structure
    mission_control -.->|⟲ dispatch_content_batch| create_content_batch
    mission_control -.->|⟲ dispatch_diagnose_batch| diagnose_batch
    mission_control -.->|⟲ dispatch_structural_create| file_ops
    mission_control -.->|⟲ dispatch_environment_setup| project_ops
    mission_control -.->|⟲ record_unresolved_fix_target| mission_control
    mission_control -.->|⟲ dispatch_warning_diagnosis| diagnose_issue
    mission_control -.->|⟲ dispatch_functional_test| interact
    mission_control -.->|⟲ dispatch_functional_survey| survey
    mission_control ==>|↳ dispatch_quality_gate| quality_gate
    mission_control ==>|↳ dispatch_polish_gate| polish_gate
    mission_control ==>|↳ dispatch_env_escalation| escalate
    patch ==>|↳ patch_data_file| data_patch
    polish_gate ==>|↳ consumer_run| consumer_session
    project_ops -.->|⟲ report_success| mission_control
    project_ops ==>|↳ gather_context| prepare_context
    project_ops ==>|↳ detect_env| set_env
    project_ops ==>|↳ run_installs| run_commands
    project_ops ==>|↳ escalate_env| escalate
    quality_gate ==>|↳ run_startup_check| run_commands
    quality_gate ==>|↳ run_ux_verification| run_session
    replan -.->|⟲ complete| mission_control
    rewrite ==>|↳ gather_context| prepare_context
    survey -.->|⟲ report_booked| mission_control
    survey ==>|↳ gather_context| prepare_context
    survey ==>|↳ run_session| run_session
    build_contracts -.->|⟲ report_success| mission_control
    build_contracts ==>|↳ run_set_env| set_env
    build_structure_contracted -.->|⟲ report_success| mission_control
    build_structure_contracted ==>|↳ run_set_env| set_env
    build_structure_integrated -.->|⟲ report_success| mission_control
    build_structure_integrated ==>|↳ run_set_env| set_env
    diagnose_batch -.->|⟲ report_success| mission_control
    mission_control_contracted -.->|⟲ dispatch_planning| design_and_plan
    mission_control_contracted -.->|⟲ dispatch_replan| replan
    mission_control_contracted -.->|⟲ dispatch_batch_create| build_structure_contracted
    mission_control_contracted -.->|⟲ dispatch_content_batch| create_content_batch
    mission_control_contracted -.->|⟲ dispatch_diagnose_batch| diagnose_batch
    mission_control_contracted -.->|⟲ dispatch_structural_create| file_ops
    mission_control_contracted -.->|⟲ dispatch_environment_setup| project_ops
    mission_control_contracted -.->|⟲ record_unresolved_fix_target| mission_control
    mission_control_contracted -.->|⟲ dispatch_warning_diagnosis| diagnose_issue
    mission_control_contracted -.->|⟲ dispatch_functional_test| interact
    mission_control_contracted -.->|⟲ dispatch_functional_survey| survey
    mission_control_contracted -.->|⟲ idle| mission_control_contracted
    mission_control_contracted ==>|↳ dispatch_quality_gate| quality_gate
    mission_control_contracted ==>|↳ dispatch_polish_gate| polish_gate
    mission_control_contracted ==>|↳ dispatch_env_escalation| escalate
    mission_control_integrated -.->|⟲ dispatch_planning| design_and_plan
    mission_control_integrated -.->|⟲ dispatch_replan| replan
    mission_control_integrated -.->|⟲ dispatch_batch_create| build_structure_integrated
    mission_control_integrated -.->|⟲ dispatch_content_batch| create_content_batch
    mission_control_integrated -.->|⟲ dispatch_diagnose_batch| diagnose_batch
    mission_control_integrated -.->|⟲ dispatch_structural_create| file_ops
    mission_control_integrated -.->|⟲ dispatch_environment_setup| project_ops
    mission_control_integrated -.->|⟲ record_unresolved_fix_target| mission_control
    mission_control_integrated -.->|⟲ dispatch_warning_diagnosis| diagnose_issue
    mission_control_integrated -.->|⟲ dispatch_functional_test| interact
    mission_control_integrated -.->|⟲ dispatch_functional_survey| survey
    mission_control_integrated -.->|⟲ idle| mission_control_integrated
    mission_control_integrated ==>|↳ dispatch_quality_gate| quality_gate
    mission_control_integrated ==>|↳ dispatch_polish_gate| polish_gate
    mission_control_integrated ==>|↳ dispatch_env_escalation| escalate
    mission_control_swarm -.->|⟲ dispatch_planning| design_and_plan
    mission_control_swarm -.->|⟲ dispatch_replan| replan
    mission_control_swarm -.->|⟲ dispatch_batch_create| build_contracts
    mission_control_swarm -.->|⟲ dispatch_content_batch| create_content_batch
    mission_control_swarm -.->|⟲ dispatch_diagnose_batch| diagnose_batch
    mission_control_swarm -.->|⟲ dispatch_structural_create| file_ops
    mission_control_swarm -.->|⟲ dispatch_environment_setup| project_ops
    mission_control_swarm -.->|⟲ record_unresolved_fix_target| mission_control
    mission_control_swarm -.->|⟲ dispatch_warning_diagnosis| diagnose_issue
    mission_control_swarm -.->|⟲ dispatch_functional_test| interact
    mission_control_swarm -.->|⟲ dispatch_functional_survey| survey
    mission_control_swarm -.->|⟲ idle| mission_control_swarm
    mission_control_swarm ==>|↳ dispatch_quality_gate| quality_gate
    mission_control_swarm ==>|↳ dispatch_polish_gate| polish_gate
    mission_control_swarm ==>|↳ dispatch_env_escalation| escalate
    curate_control -.->|⟲ dispatch_fig_review| fig_review
    curate_control -.->|⟲ dispatch_curate| curate_paper
    curate_control -.->|⟲ idle| curate_control
    curate_control ==>|↳ dispatch_curate_gate| curate_gate
    curate_paper -.->|⟲ return_success| curate_control
    fig_review -.->|⟲ return_success| curate_control
    extract_control -.->|⟲ dispatch_extract| extract_pdfs
    extract_control -.->|⟲ idle| extract_control
    extract_control ==>|↳ dispatch_extract_gate| extract_gate
    extract_pdfs -.->|⟲ return_success| extract_control
    ops_control -.->|⟲ dispatch_task| ops_task
    ops_control -.->|⟲ idle| ops_control
    ops_task -.->|⟲ return_success| ops_control
    ops_task ==>|↳ run_terminal| run_session
    discover_drain ==>|↳ round| discover_round
    plan_research -.->|⟲ complete| research_control_v3
    research_control_v3 -.->|⟲ dispatch_planning| plan_research
    research_control_v3 -.->|⟲ await_lanes| research_control_v3
    research_control_v3 ==>|↳ dispatch_research_gate| research_gate
    synth_control -.->|⟲ next_round| synth_control

    style mission_control fill:#e8f0e6,stroke:#2d5a27,stroke-width:3px
    style create_plan fill:#e8f0e6,stroke:#2d5a27,stroke-width:2px
```

## System Context

**Ouroboros** is a flow-driven autonomous coding agent backed by LLMVP local inference.
It operates as a pure GraphQL client — all inference flows through `http://localhost:8008/graphql` by default.

### Actors
- **Shop Director (User)** — Sets missions, checks in periodically via CLI.
- **Junior Developer (Local Model)** — Runs continuously via LLMVP, follows structured flows.
- **Senior Developer (External API)** — Consulted on escalation (design pending).

### Subsystem Boundaries
- **Flow Engine** — Declarative CUE graphs with typed I/O and explicit transitions.
- **Effects Interface** — Swappable protocol for all side effects (file I/O, subprocess, inference, persistence).
- **Persistence** — File-backed JSON in `.agent/` with atomic writes.
- **LLMVP** — External GraphQL inference server (separate project).

### Flow Inventory (by context tier)
| Category | Count |
|----------|-------|
| Mission-Objective Flows | 8 |
| Project-Goal Flows | 10 |
| Flow-Directive Flows | 15 |
| Session-Task Flows | 31 |
| **Total** | **64** |

## Mission Lifecycle

`mission_control` is the hub flow orchestrating the entire agent lifecycle.
Child task flows tail-call back to `mission_control` on completion, creating a continuous cycle.

### mission_control Steps

- □ **load_state** ⑂ — Load mission state and event queue
- □ **apply_last_result** ⑂ — Attach returning flow's directive report to goal
- □ **process_events** ⑂ — Process user messages, abort/pause signals
- □ **check_phase** ⑂ — Determine which pipeline phase to enter based on goal statuses
- □ **admit_proposals** ⑂ — Compare each proposed goal with the goals and carry the verdict out
- □ **admission_blocked**  — The gate gave no verdict a sweep can work on: park the mission with its cause ◆ `blocked`
- ∅ **dispatch_planning**  — No architecture or goals — dispatch design_and_plan ⟲ → `design_and_plan`
- ∅ **dispatch_replan**  — Pending directive — decompose against the existing codebase ⟲ → `replan`
- □ **structural_sweep_next** ⑂ — Find next incomplete structural goal in creation order
- □ **structural_blocked**  — The gate gave no verdict a sweep can work on: park the mission with its cause ◆ `blocked`
- ∅ **dispatch_session_create**  — Create every architecture file one per turn, checked between ⟲ → `build_structure_session`
- ∅ **dispatch_batch_create**  — Batch-create all architecture files in one generation ⟲ → `build_structure`
- ∅ **dispatch_content_batch**  — Fan out all missing data-file goals in one burst ⟲ → `create_content_batch`
- ∅ **dispatch_diagnose_batch**  — Triage all gate-failed goals in one burst ⟲ → `diagnose_batch`
- ∅ **dispatch_structural_create**  — Create next file in dependency order ⟲ → `file_ops`
- ∅ **dispatch_structural_fix**  — Repair a structural file that failed its gate ⟲ → `$ref:context.dispatch_config.flow`
- ∅ **dispatch_environment_setup**  — Install dependencies and verify tooling ⟲ → `project_ops`
- □ **functional_sweep_next** ⑂ — Find next incomplete functional goal
- □ **functional_blocked**  — The gate gave no verdict a sweep can work on: park the mission with its cause ◆ `blocked`
- ▷ **resolve_fix_target**  — Model selects which file to fix based on diagnosis
- □ **record_unresolved_fix_target**  — No fix target resolved — record it on the goal; the sweep re-diagnoses next cycle ⟲ → `mission_control`
- □ **apply_fix_target** ⑂ — Apply LLM-selected fix target to dispatch config
- □ **warning_sweep_next** ⑂ — Take the next evidenced warning and build its diagnosis dispatch
- ∅ **dispatch_warning_diagnosis**  — Diagnose an evidenced warning (no session behind it) ⟲ → `diagnose_issue`
- ∅ **dispatch_functional_test**  — Test a functional capability via interact ⟲ → `interact`
- ∅ **dispatch_functional_survey**  — Play-test the whole program once for evidence of many goals ⟲ → `survey`
- ∅ **dispatch_functional_fix**  — Fix a file identified by failed functional test ⟲ → `$ref:context.dispatch_config.flow`
- ↳ **dispatch_quality_gate** ⑂ — Final quality gate for mission completion
- □ **quality_blocked**  — The gate gave no verdict a sweep can work on: park the mission with its cause ◆ `blocked`
- □ **mark_quality_verified** ⑂ — Record that the quality gate passed
- ↳ **dispatch_polish_gate** ⑂ — Consumer evaluation pass over the finished product
- □ **harvest_polish_findings** ⑂ — Propose goals from the consumer's experience, or re-open theirs
- □ **harvest_quality_findings** ⑂ — Propose goals from quality-gate findings, or re-open theirs
- □ **reopen_limit_blocked**  — The gate gave no verdict a sweep can work on: park the mission with its cause ◆ `blocked`
- □ **quality_sweep_next** ⑂ — Diagnose -> file_ops -> complete the next quality goal
- □ **dispatch_test_gate** ⑂ — Run the repo's test suite; harvest fix goals or certify
- □ **regression_sweep_next** ⑂ — Run all completed goals' acceptance checks; reopen regressed goals
- ↳ **dispatch_env_escalation** ⑂ — Escalate a common-cause (environment-suspect) failure
- □ **store_env_escalation** ⑂ — Write the escalation's findings onto the affected goals
- ∅ **dispatch_quality_fix**  — Dispatch a diagnose_issue/file_ops fix for a quality finding ⟲ → `$ref:context.dispatch_config.flow`
- □ **completed**  — Mark mission complete ◆ `completed`
- □ **idle**  — Wait for events ⟲ → `mission_control`
- □ **aborted**  — Mission aborted ◆ `aborted`

### Tail-Call Targets (flows that return to mission_control)

- `build_contracts` → `mission_control` (from step `report_success`)
- `build_contracts` → `mission_control` (from step `report_failed`)
- `build_structure` → `mission_control` (from step `report_failed`)
- `build_structure_contracted` → `mission_control` (from step `report_success`)
- `build_structure_contracted` → `mission_control` (from step `report_failed`)
- `build_structure_integrated` → `mission_control` (from step `report_success`)
- `build_structure_integrated` → `mission_control` (from step `report_failed`)
- `build_structure_session` → `mission_control` (from step `report_failed`)
- `create_content_batch` → `mission_control` (from step `report_success`)
- `create_content_batch` → `mission_control` (from step `report_failed`)
- `design_and_plan` → `mission_control` (from step `complete`)
- `diagnose_batch` → `mission_control` (from step `report_success`)
- `diagnose_batch` → `mission_control` (from step `report_failed`)
- `diagnose_issue` → `mission_control` (from step `done`)
- `diagnose_issue` → `mission_control` (from step `failed`)
- `file_ops` → `mission_control` (from step `report_success`)
- `file_ops` → `mission_control` (from step `report_failure`)
- `file_ops` → `mission_control` (from step `report_diagnosed`)
- `file_ops` → `mission_control` (from step `report_bail`)
- `ingest_workspace` → `mission_control` (from step `handoff`)
- `interact` → `mission_control` (from step `report_success`)
- `interact` → `mission_control` (from step `report_with_issues`)
- `interact` → `mission_control` (from step `failed`)
- `mission_control` → `mission_control` (from step `record_unresolved_fix_target`)
- `mission_control` → `mission_control` (from step `idle`)
- `mission_control_contracted` → `mission_control` (from step `record_unresolved_fix_target`)
- `mission_control_integrated` → `mission_control` (from step `record_unresolved_fix_target`)
- `mission_control_swarm` → `mission_control` (from step `record_unresolved_fix_target`)
- `project_ops` → `mission_control` (from step `report_success`)
- `project_ops` → `mission_control` (from step `failed`)
- `replan` → `mission_control` (from step `complete`)
- `survey` → `mission_control` (from step `report_booked`)
- `survey` → `mission_control` (from step `gave_up`)

## Flow Catalog

### Mission-Objective Flows

#### classify (v1)
*In-graph task router: pick flow_set (ops|code_core) + capability profile
via two menu turns, persist them onto the mission, and hand off to the
chosen controller. The full-local autonomy entry (flow_set=="auto");
explicit config skips it.*

**Tier:** `mission_objective`
**Inputs:** ○ mission_id
**Terminal:** ◆ failed
**Publishes:** ● mission · ● inference_session_id · ● router_session_id · ● router_turn · ● router_corrections · ● router_choice · ● routed_flow_set · ● routed_profile · ● router_findings
**Tail-calls:** ⟲ ingest_workspace · ⟲ ops_control
**Effects:** end_inference_session · ⟶ inference · →𓇴 load mission · →𓇴 read events · 𓇴→ save mission · session_inference · start_inference_session · 𓉗 file write
**Stats:** 12 steps · ▷ 1 inference · 8 ⑂ rule

**Prompts:**
- **explore** ▷ (): Scout the workspace: run a command, read a file, or conclude

```mermaid
flowchart TD
    %% classify v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_mission["□ load_mission ⑂"]
    open_router_session["□ open_router_session ⑂"]
    explore{{"▷ explore"}}
    do_run["□ do_run ⑂"]
    do_read["□ do_read ⑂"]
    check_budget(["∅ check_budget ⑂"])
    conclude_route["□ conclude_route ⑂"]
    end_router_session["□ end_router_session ⑂"]
    persist_routing["□ persist_routing ⑂"]
    handoff_code_core[/"⟲ ∅ handoff_code_core"\]
    handoff_ops[/"⟲ ∅ handoff_ops"\]
    failed(["◆ □ failed"])

    style load_mission stroke-width:3px,stroke:#2d5a27

    load_mission -->|⑂ result.mission.status == 'active'| open_router_session
    load_mission -->|⑂ always| failed
    open_router_session -->|⑂ result.session_started == true| explore
    open_router_session -->|⑂ always| persist_routing
    do_run -->|⑂ always| check_budget
    do_read -->|⑂ always| check_budget
    check_budget -->|⑂ context.get⟮'router_turn', 0⟯ ›= 5 or context.get⟮'router_corrections', 0⟯ ›= 4| conclude_route
    check_budget -->|⑂ always| explore
    conclude_route -->|⑂ always| end_router_session
    end_router_session -->|⑂ always| persist_routing
    persist_routing -->|⑂ result.flow_set == 'code_core'| handoff_code_core
    persist_routing -->|⑂ always| handoff_ops
    tc_handoff_code_core(("⟲ ingest_workspace"))
    style tc_handoff_code_core fill:#f0e6f6,stroke:#663399
    handoff_code_core -.->|tail-call| tc_handoff_code_core
    tc_handoff_ops(("⟲ ops_control"))
    style tc_handoff_ops fill:#f0e6f6,stroke:#663399
    handoff_ops -.->|tail-call| tc_handoff_ops

    style failed fill:#ffcdd2,stroke:#b71c1c
```

#### design_and_plan (v5)
*Design or reconcile project architecture, then derive project goals.
Goals are the plan — no separate task list. Auto-detects whether
full architecture design is needed (no architecture), reconciliation
is needed (drift detected), or goals can be derived directly.*

**Tier:** `mission_objective` · **Returns:** `architecture_updated`, `goals_derived`
**Inputs:** ○ mission_id
**Terminal:** ◆ failed
**Publishes:** ● mission · ● project_manifest · ● repo_map_formatted · ● research_summary · ● inference_response · ● architecture · ● drift_facts · ● design_gate_feedback · ● goals
**Sub-flows:** ↳ research · ↳ deep_research
**Tail-calls:** ⟲ mission_control
**Effects:** ⟶ inference · 𓉗 list dir · →𓇴 load mission · push_note · →𓇴 read events · 𓉗 file read · 𓇴→ save mission
**Stats:** 19 steps · ▷ 3 inference · 17 ⑂ rule

**Prompts:**
- **design_initial** ▷ (t*0.2): Design project architecture from scratch
  Injects: {← context.mission_objective}, {← context.repo_map_formatted}, {← context.project_file_list}, {← context.design_gate_feedback}, {← context.research_summary}
- **design_reconcile** ▷ (t*0.2): Reconcile architecture with drifted codebase
  Injects: {← context.mission_objective}, {← context.repo_map_formatted}, {← context.project_file_list}, {← context.design_gate_feedback}, {← context.research_summary} (+1 more)
- **design_gate_critique** ▷ (t*0.1): Adversarially critique the blueprint for internal coherence
  Injects: {← context.blueprint_summary}, {← context.mission_objective}, {← context.tooling_convention}, {← context.drift_facts_rendered}, {← context.prior_rejection}

```mermaid
flowchart TD
    %% design_and_plan v5

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_mission["□ load_mission ⑂"]
    scan_workspace["□ scan_workspace ⑂"]
    build_repomap["□ build_repomap ⑂"]
    design_gate_route["□ design_gate_route ⑂"]
    domain_research(["∅ domain_research ⑂"])
    quick_domain_research[["↳ quick_domain_research ⑂"]]
    deep_domain_research[["↳ deep_domain_research ⑂"]]
    save_research["□ save_research ⑂"]
    design_initial{{"▷ design_initial ⑂"}}
    design_reconcile{{"▷ design_reconcile ⑂"}}
    parse_architecture["□ parse_architecture ⑂"]
    parse_architecture_reconcile["□ parse_architecture_reconcile ⑂"]
    design_gate_facts["□ design_gate_facts ⑂"]
    design_gate_critique{{"▷ design_gate_critique ⑂"}}
    design_gate_ground["□ design_gate_ground ⑂"]
    design_gate_pass(["∅ design_gate_pass ⑂"])
    derive_goals["□ derive_goals ⑂"]
    complete[/"⟲ ∅ complete"\]
    failed(["◆ □ failed"])

    style load_mission stroke-width:3px,stroke:#2d5a27

    load_mission -->|⑂ result.mission.status == 'active'| scan_workspace
    load_mission -->|⑂ always| failed
    scan_workspace -->|⑂ always| build_repomap
    build_repomap -->|⑂ always| design_gate_route
    design_gate_route -->|⑂ result.has_architecture == false and context.mission.config.web_research == true| domain_research
    design_gate_route -->|⑂ result.has_architecture == false| design_initial
    design_gate_route -->|⑂ result.drift_detected == true| design_reconcile
    design_gate_route -->|⑂ result.has_tasks == true| derive_goals
    design_gate_route -->|⑂ always| derive_goals
    domain_research -->|⑂ context.mission.config.deep_research == true| deep_domain_research
    domain_research -->|⑂ always| quick_domain_research
    quick_domain_research -->|⑂ result.status == 'success'| save_research
    quick_domain_research -->|⑂ always| design_initial
    deep_domain_research -->|⑂ result.status == 'success'| save_research
    deep_domain_research -->|⑂ always| design_initial
    save_research -->|⑂ always| design_initial
    design_initial -->|⑂ result.tokens_generated › 0| parse_architecture
    design_initial -->|⑂ meta.attempt ‹= 2| design_initial
    design_initial -->|⑂ always| failed
    design_reconcile -->|⑂ result.tokens_generated › 0| parse_architecture_reconcile
    design_reconcile -->|⑂ always| failed
    parse_architecture -->|⑂ result.architecture_parsed == true| design_gate_facts
    parse_architecture -->|⑂ always| derive_goals
    parse_architecture_reconcile -->|⑂ result.architecture_parsed == true| design_gate_facts
    parse_architecture_reconcile -->|⑂ always| derive_goals
    design_gate_facts -->|⑂ always| design_gate_critique
    design_gate_critique -->|⑂ result.tokens_generated › 0| design_gate_ground
    design_gate_critique -->|⑂ always| derive_goals
    design_gate_ground -->|⑂ result.coherent == true| design_gate_pass
    design_gate_ground -->|⑂ result.coherent == false and meta.attempt ‹= 2| design_reconcile
    design_gate_ground -->|⑂ always| failed
    design_gate_pass -->|⑂ always| derive_goals
    derive_goals -->|⑂ result.goals_derived == true| complete
    derive_goals -->|⑂ always| complete
    tc_complete(("⟲ mission_control"))
    style tc_complete fill:#f0e6f6,stroke:#663399
    complete -.->|tail-call| tc_complete

    style failed fill:#ffcdd2,stroke:#b71c1c
```

#### ingest_workspace (v1)
*Adopt an existing (non-Ouroboros) workspace: scan the code, build a
dependency map, extract the existing architecture into
mission.architecture, then hand off to mission_control so the
pending directive can be repaired against the real files. No
greenfield design, no build-everything goal derivation.*

**Tier:** `mission_objective` · **Returns:** `architecture_ingested`
**Inputs:** ○ mission_id
**Terminal:** ◆ failed
**Publishes:** ● mission · ● project_manifest · ● repo_map_formatted · ● inference_response · ● research_summary
**Sub-flows:** ↳ research
**Tail-calls:** ⟲ mission_control
**Effects:** ⟶ inference · 𓉗 list dir · →𓇴 load mission · push_note · →𓇴 read events · 𓉗 file read · 𓇴→ save mission
**Stats:** 9 steps · ▷ 1 inference · 7 ⑂ rule

**Prompts:**
- **extract_architecture** ▷ (t*0.2): inference step
  Injects: {← context.mission_objective}, {← context.repo_map_formatted}, {← context.project_file_list}

```mermaid
flowchart TD
    %% ingest_workspace v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_mission["□ load_mission ⑂"]
    scan_workspace["□ scan_workspace ⑂"]
    build_repomap["□ build_repomap ⑂"]
    extract_architecture{{"▷ extract_architecture ⑂"}}
    parse_architecture["□ parse_architecture ⑂"]
    domain_research[["↳ domain_research ⑂"]]
    save_research["□ save_research ⑂"]
    handoff[/"⟲ ∅ handoff"\]
    failed(["◆ □ failed"])

    style load_mission stroke-width:3px,stroke:#2d5a27

    load_mission -->|⑂ result.mission.status == 'active'| scan_workspace
    load_mission -->|⑂ always| failed
    scan_workspace -->|⑂ always| build_repomap
    build_repomap -->|⑂ always| extract_architecture
    extract_architecture -->|⑂ result.tokens_generated › 0| parse_architecture
    extract_architecture -->|⑂ always| handoff
    parse_architecture -->|⑂ result.architecture_parsed == true and context.mission.config.web_research == true| domain_research
    parse_architecture -->|⑂ always| handoff
    domain_research -->|⑂ result.status == 'success'| save_research
    domain_research -->|⑂ always| handoff
    save_research -->|⑂ always| handoff
    tc_handoff(("⟲ mission_control"))
    style tc_handoff fill:#f0e6f6,stroke:#663399
    handoff -.->|tail-call| tc_handoff

    style failed fill:#ffcdd2,stroke:#b71c1c
```

#### plan_research (v1)
*Decompose the mission's research abstract into aspects with seed
queries and coverage targets (mission.research_plan), then derive
per-aspect discovery goals plus one corpus catalog goal.*

**Tier:** `mission_objective` · **Returns:** `plan_parsed`
**Inputs:** ○ mission_id
**Terminal:** ◆ failed
**Publishes:** ● mission · ● events · ● inference_response
**Tail-calls:** ⟲ research_control_v3
**Effects:** ⟶ inference · →𓇴 load mission · →𓇴 read events · 𓇴→ save mission
**Stats:** 6 steps · ▷ 1 inference · 4 ⑂ rule

**Prompts:**
- **design_plan** ▷ (t*0.4): Decompose the abstract into research aspects
  Injects: {← context.mission_objective}

```mermaid
flowchart TD
    %% plan_research v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_mission["□ load_mission ⑂"]
    design_plan{{"▷ design_plan ⑂"}}
    parse_plan["□ parse_plan ⑂"]
    derive_goals["□ derive_goals ⑂"]
    complete[/"⟲ ∅ complete"\]
    failed(["◆ □ failed"])

    style load_mission stroke-width:3px,stroke:#2d5a27

    load_mission -->|⑂ result.mission.status == 'active'| design_plan
    load_mission -->|⑂ always| failed
    design_plan -->|⑂ result.tokens_generated › 0| parse_plan
    design_plan -->|⑂ always| failed
    parse_plan -->|⑂ result.plan_parsed == true| derive_goals
    parse_plan -->|⑂ always| failed
    derive_goals -->|⑂ always| complete
    tc_complete(("⟲ research_control_v3"))
    style tc_complete fill:#f0e6f6,stroke:#663399
    complete -.->|tail-call| tc_complete

    style failed fill:#ffcdd2,stroke:#b71c1c
```

#### polish_gate (v1)
*A consumer uses the finished product and says what it was like.
Produces goals, not a verdict — there is no pass/fail here, only
what a user wanted that they did not get.*

**Tier:** `mission_objective` · **Returns:** `terminal_output`, `polish_findings`, `triaged_findings`, `triage_failure`, `experience_summary`
**Inputs:** ○ working_directory · ○ mission_id · ◑ architecture_run_command · ◑ architecture · ◑ mission_goals
**Terminal:** ◆ success · ◆ failed
**Publishes:** ● project_manifest · ● shipped_docs · ● inference_response · ● consumer_charter · ● questionnaire · ● terminal_output · ● inference_session_id · ● terminal_failure · ● question_queue · ● question_current (+7 more)
**Sub-flows:** ↳ consumer_session
**Effects:** end_inference_session · ⟶ inference · 𓉗 list dir · →𓇴 load mission · 𓉗 file read
**Stats:** 17 steps · ▷ 5 inference · 11 ⑂ rule

**Prompts:**
- **write_brief** ▷ (t*0.5): Write the consumer's orientation and their questionnaire
  Injects: {← context.project_listing}, {← context.project_docs}, {← input.architecture_run_command}
- **ask_question** ▷ (): Put one question to the consumer, in their own session
- **summarize_experience** ▷ (): The consumer reflects on the whole experience
- **conclude** ▷ (t*0.3): Turn the consumer's experience into goals
  Injects: {← context.questionnaire_report}, {← context.experience_summary}
- **triage_findings** ▷ (t*0.3): Route each finding to a direct fix, a documentation remedy or a design pass, with its pass description
  Injects: {← context.consumer_findings}, {← context.existing_architecture}, {← context.verified_behaviours}, {← context.project_listing}, {← context.project_docs} (+5 more)

```mermaid
flowchart TD
    %% polish_gate v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    scan_project["□ scan_project ⑂"]
    read_docs["□ read_docs ⑂"]
    write_brief{{"▷ write_brief ⑂"}}
    split_brief["□ split_brief ⑂"]
    consumer_run[["↳ consumer_run ⑂"]]
    prepare_questionnaire["□ prepare_questionnaire ⑂"]
    ask_question{{"▷ ask_question"}}
    record_answer["□ record_answer ⑂"]
    summarize_experience{{"▷ summarize_experience"}}
    end_session["□ end_session ⑂"]
    conclude{{"▷ conclude ⑂"}}
    triage_findings{{"▷ triage_findings ⑂"}}
    route_findings["□ route_findings ⑂"]
    gate_done(["◆ ∅ gate_done"])
    no_product(["◆ □ no_product"])
    no_brief(["◆ □ no_brief"])
    no_terminal(["◆ □ no_terminal"])

    style scan_project stroke-width:3px,stroke:#2d5a27

    scan_project -->|⑂ result.file_count › 0| read_docs
    scan_project -->|⑂ always| no_product
    read_docs -->|⑂ always| write_brief
    write_brief -->|⑂ always| split_brief
    split_brief -->|⑂ result.ok == true| consumer_run
    split_brief -->|⑂ always| no_brief
    consumer_run -->|⑂ context.get⟮'terminal_failure', ''⟯ != ''| no_terminal
    consumer_run -->|⑂ always| prepare_questionnaire
    prepare_questionnaire -->|⑂ result.has_next == true| ask_question
    prepare_questionnaire -->|⑂ always| summarize_experience
    record_answer -->|⑂ result.has_next == true| ask_question
    record_answer -->|⑂ always| summarize_experience
    end_session -->|⑂ always| conclude
    conclude -->|⑂ always| triage_findings
    triage_findings -->|⑂ always| route_findings
    route_findings -->|⑂ result.reask == true| triage_findings
    route_findings -->|⑂ always| gate_done

    style gate_done fill:#c8e6c9,stroke:#2d5a27
    style no_product fill:#ffcdd2,stroke:#b71c1c
    style no_brief fill:#ffcdd2,stroke:#b71c1c
    style no_terminal fill:#ffcdd2,stroke:#b71c1c
```

#### quality_gate (v7)
*Project-wide quality validation. Four-phase gate:
1. Deterministic checks — file scan, cross-file consistency, lint
2. Behavioral validation — run_commands (fast-fail), then
   run_session (UX verification, completion mode only)
3. Summary — LLM reviews all results and emits findings
4. Verification — findings with repros are probed against the
   live program; the verdict is derived from surviving claims*

**Tier:** `mission_objective` · **Returns:** `verdict`, `blocking_issues`, `check_results`, `terminal_output`, `dep_coverage`, `gate_failure_reason`
**Inputs:** ○ working_directory · ○ mission_id · ◑ mission_objective · ◑ architecture_run_command · ◑ architecture_smoke_command · ◑ architecture · ◑ mode · ◑ task_profile
**Terminal:** ◆ success · ◆ failed · ◆ blocked
**Publishes:** ● project_manifest · ● cross_file_summary · ● inference_response · ● validation_results · ● task_spec · ● dep_check_imports · ● dep_check_manifest · ● dep_manifest_defects · ● dep_coverage_result · ● gate_failure_reason (+17 more)
**Sub-flows:** ↳ run_commands · ↳ run_session · ↳ run_commands
**Effects:** end_inference_session · ⟶ inference · 𓉗 list dir · →𓇴 load mission · push_note · 𓉗 file read · ⌘ command · 𓇴→ save mission · 𓉗 file write
**Stats:** 37 steps · ▷ 8 inference · 33 ⑂ rule

**Prompts:**
- **plan_checks** ▷ (t*0.0): LLM plans deterministic validation checks (imports, lint)
  Injects: {← context.project_listing}, {← input.working_directory}
- **probe_generate** ▷ (t*0.2): Generate a property-based differential test for the candidate
  Injects: {← context.task_spec}
- **analyze_deps** ▷ (t*0.0): LLM checks whether all imports are covered by declared dependencies
  Injects: {← context.dep_check_imports}, {← context.dep_check_manifest}
- **plan_ux_charter** ▷ (t*0.5): Author an exploratory UX charter for the quality session
  Injects: {← context.project_listing}, {← input.mission_objective}, {← input.architecture_run_command}
- **evaluate_ux_stateless** ▷ (t*0.2): Assess the UX session from its transcript (the session did not fit)
  Injects: {← context.ux_transcript}, {← input.mission_objective}
- **evaluate_ux_session** ▷ (t*0.2): Assess UX session — the model already has full context in KV cache
  Injects: {← input.mission_objective}
- **summarize** ▷ (t*0.1): Summarize all quality results into actionable findings
  Injects: {← context.validation_summary}, {← context.project_file_list}, {← context.cross_file_summary}, {← context.terminal_output}, {← context.ux_session_assessment} (+5 more)
- **judge_finding** ▷ (t*0.2): Judge whether the probe transcript confirms the claimed defect
  Injects: {← context.probe_claim}, {← context.probe_expected}, {← context.probe_repro_block}, {← context.probe_launch}, {← context.terminal_output}

```mermaid
flowchart TD
    %% quality_gate v7

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    scan_project["□ scan_project ⑂"]
    cross_file_check["□ cross_file_check ⑂"]
    plan_checks{{"▷ plan_checks ⑂"}}
    execute_checks["□ execute_checks ⑂"]
    profile_oracle["□ profile_oracle ⑂"]
    probe_gate["□ probe_gate ⑂"]
    probe_generate{{"▷ probe_generate ⑂"}}
    probe_run["□ probe_run ⑂"]
    gather_dep_info["□ gather_dep_info ⑂"]
    analyze_deps{{"▷ analyze_deps ⑂"}}
    parse_dep_result["□ parse_dep_result ⑂"]
    check_mode_for_behavioral(["∅ check_mode_for_behavioral ⑂"])
    run_startup_check[["↳ run_startup_check ⑂"]]
    check_boot_liveness["□ check_boot_liveness ⑂"]
    plan_ux_charter{{"▷ plan_ux_charter ⑂"}}
    run_ux_verification[["↳ run_ux_verification ⑂"]]
    choose_ux_eval_mode["□ choose_ux_eval_mode ⑂"]
    release_ux_session["□ release_ux_session ⑂"]
    evaluate_ux_stateless{{"▷ evaluate_ux_stateless ⑂"}}
    evaluate_ux_session{{"▷ evaluate_ux_session ⑂"}}
    check_ux_assessment["□ check_ux_assessment ⑂"]
    end_ux_session["□ end_ux_session ⑂"]
    flush_transient_ux["□ flush_transient_ux ⑂"]
    summarize{{"▷ summarize ⑂"}}
    evaluate_results["□ evaluate_results ⑂"]
    prepare_finding_verification["□ prepare_finding_verification ⑂"]
    run_probe[["↳ run_probe ⑂"]]
    judge_finding{{"▷ judge_finding ⑂"}}
    record_and_advance["□ record_and_advance ⑂"]
    record_probe_error["□ record_probe_error ⑂"]
    flush_transient_probe["□ flush_transient_probe ⑂"]
    flush_transient_final["□ flush_transient_final ⑂"]
    apply_verification_results["□ apply_verification_results ⑂"]
    gate_pass(["◆ ∅ gate_pass"])
    gate_fail(["◆ ∅ gate_fail"])
    no_terminal(["◆ □ no_terminal"])
    pass_empty(["◆ ∅ pass_empty"])

    style scan_project stroke-width:3px,stroke:#2d5a27

    scan_project -->|⑂ result.file_count › 0| cross_file_check
    scan_project -->|⑂ always| pass_empty
    cross_file_check -->|⑂ always| plan_checks
    plan_checks -->|⑂ result.tokens_generated › 0| execute_checks
    plan_checks -->|⑂ always| check_mode_for_behavioral
    execute_checks -->|⑂ always| profile_oracle
    profile_oracle -->|⑂ always| probe_gate
    probe_gate -->|⑂ result.run_probe == true| probe_generate
    probe_gate -->|⑂ always| gather_dep_info
    probe_generate -->|⑂ result.tokens_generated › 0| probe_run
    probe_generate -->|⑂ always| gather_dep_info
    probe_run -->|⑂ always| gather_dep_info
    gather_dep_info -->|⑂ result.dep_check_skipped == true| check_mode_for_behavioral
    gather_dep_info -->|⑂ always| analyze_deps
    analyze_deps -->|⑂ result.tokens_generated › 0| parse_dep_result
    analyze_deps -->|⑂ always| check_mode_for_behavioral
    parse_dep_result -->|⑂ result.deps_ok == true| check_mode_for_behavioral
    parse_dep_result -->|⑂ always| gate_fail
    check_mode_for_behavioral -->|⑂ input.get⟮'mode', 'completion'⟯ == 'completion'| run_startup_check
    check_mode_for_behavioral -->|⑂ always| summarize
    run_startup_check -->|⑂ context.get⟮'terminal_failure', ''⟯ != ''| no_terminal
    run_startup_check -->|⑂ result.status == 'success'| check_boot_liveness
    run_startup_check -->|⑂ always| summarize
    check_boot_liveness -->|⑂ result.boot_clean == true| plan_ux_charter
    check_boot_liveness -->|⑂ always| summarize
    plan_ux_charter -->|⑂ always| run_ux_verification
    run_ux_verification -->|⑂ context.get⟮'terminal_failure', ''⟯ != ''| no_terminal
    run_ux_verification -->|⑂ always| choose_ux_eval_mode
    choose_ux_eval_mode -->|⑂ result.in_session_fits == true| evaluate_ux_session
    choose_ux_eval_mode -->|⑂ always| release_ux_session
    release_ux_session -->|⑂ always| evaluate_ux_stateless
    evaluate_ux_stateless -->|⑂ always| check_ux_assessment
    evaluate_ux_session -->|⑂ always| check_ux_assessment
    check_ux_assessment -->|⑂ always| end_ux_session
    end_ux_session -->|⑂ always| flush_transient_ux
    flush_transient_ux -->|⑂ always| summarize
    summarize -->|⑂ result.tokens_generated › 0| evaluate_results
    summarize -->|⑂ always| pass_empty
    evaluate_results -->|⑂ result.has_findings == true and input.get⟮'mode', 'completion'⟯ == 'completion'| prepare_finding_verification
    evaluate_results -->|⑂ result.all_passing == true| gate_pass
    evaluate_results -->|⑂ result.all_passing == false| gate_fail
    evaluate_results -->|⑂ always| gate_pass
    prepare_finding_verification -->|⑂ result.has_next == true| run_probe
    prepare_finding_verification -->|⑂ always| apply_verification_results
    run_probe -->|⑂ result.status == 'success'| judge_finding
    run_probe -->|⑂ always| record_probe_error
    judge_finding -->|⑂ result.tokens_generated › 0| record_and_advance
    judge_finding -->|⑂ always| record_probe_error
    record_and_advance -->|⑂ result.has_next == true| flush_transient_probe
    record_and_advance -->|⑂ always| flush_transient_final
    record_probe_error -->|⑂ result.has_next == true| flush_transient_probe
    record_probe_error -->|⑂ always| flush_transient_final
    flush_transient_probe -->|⑂ always| run_probe
    flush_transient_final -->|⑂ always| apply_verification_results
    apply_verification_results -->|⑂ result.all_passing == true| gate_pass
    apply_verification_results -->|⑂ always| gate_fail

    style gate_pass fill:#c8e6c9,stroke:#2d5a27
    style gate_fail fill:#ffcdd2,stroke:#b71c1c
    style pass_empty fill:#ffcdd2,stroke:#b71c1c
```

#### replan (v1)
*Decompose a pending directive into additions to the existing codebase.
Append-only goal derivation against the current architecture — new files
become structural goals, everything else becomes functional capability
goals to build. No greenfield re-design.*

**Tier:** `mission_objective` · **Returns:** `goals_derived`
**Inputs:** ○ mission_id
**Terminal:** ◆ failed
**Publishes:** ● mission · ● project_manifest · ● repo_map_formatted · ● repo_file_index · ● contention_brief · ● contention_pair · ● inference_response
**Tail-calls:** ⟲ mission_control
**Effects:** ⟶ inference · 𓉗 list dir · →𓇴 load mission · →𓇴 read events · 𓉗 file read · 𓇴→ save mission
**Stats:** 15 steps · ▷ 4 inference · 13 ⑂ rule

**Prompts:**
- **resolve_contention** ▷ (t*0.2): Decide what the product does about two goals that reopen each other
  Injects: {← context.mission_objective}, {← context.existing_architecture}, {← context.contention_brief}
- **rule_on_reversal** ▷ (t*0.2): Decide between a goal and a proposal that reverses it
  Injects: {← context.mission_objective}, {← context.existing_architecture}, {← context.contention_brief}
- **decompose_directive** ▷ (t*0.2): Decompose the pending directive into goals against the existing codebase
  Injects: {← context.mission_objective}, {← context.pending_directive}, {← context.existing_architecture}, {← context.existing_goals}, {← context.repo_map_formatted} (+4 more)
- **decompose_repair** ▷ (t*0.2): Decompose a bug-fix directive into the minimal fix goal(s)
  Injects: {← context.mission_objective}, {← context.pending_directive}, {← context.existing_architecture}, {← context.existing_goals}, {← context.repo_map_formatted} (+3 more)

```mermaid
flowchart TD
    %% replan v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_mission["□ load_mission ⑂"]
    scan_workspace["□ scan_workspace ⑂"]
    build_repomap["□ build_repomap ⑂"]
    choose_design(["∅ choose_design ⑂"])
    gather_contention["□ gather_contention ⑂"]
    resolve_contention{{"▷ resolve_contention ⑂"}}
    rule_on_reversal{{"▷ rule_on_reversal ⑂"}}
    apply_reversal_ruling["□ apply_reversal_ruling ⑂"]
    apply_contention["□ apply_contention ⑂"]
    choose_decompose(["∅ choose_decompose ⑂"])
    decompose_directive{{"▷ decompose_directive ⑂"}}
    decompose_repair{{"▷ decompose_repair ⑂"}}
    derive_directive_goals["□ derive_directive_goals ⑂"]
    complete[/"⟲ ∅ complete"\]
    failed(["◆ □ failed"])

    style load_mission stroke-width:3px,stroke:#2d5a27

    load_mission -->|⑂ result.mission.status == 'active'| scan_workspace
    load_mission -->|⑂ always| failed
    scan_workspace -->|⑂ always| build_repomap
    build_repomap -->|⑂ always| choose_design
    choose_design -->|⑂ context.mission.contention_pending == true| gather_contention
    choose_design -->|⑂ context.mission.pending_directive != ''| choose_decompose
    choose_design -->|⑂ always| complete
    gather_contention -->|⑂ result.reversal == true| rule_on_reversal
    gather_contention -->|⑂ result.pending == true| resolve_contention
    gather_contention -->|⑂ always| choose_design
    resolve_contention -->|⑂ always| apply_contention
    rule_on_reversal -->|⑂ always| apply_reversal_ruling
    apply_reversal_ruling -->|⑂ always| choose_design
    apply_contention -->|⑂ always| choose_design
    choose_decompose -->|⑂ context.mission.config.task_profile == 'repair'| decompose_repair
    choose_decompose -->|⑂ always| decompose_directive
    decompose_directive -->|⑂ result.tokens_generated › 0| derive_directive_goals
    decompose_directive -->|⑂ always| failed
    decompose_repair -->|⑂ result.tokens_generated › 0| derive_directive_goals
    decompose_repair -->|⑂ always| failed
    derive_directive_goals -->|⑂ always| complete
    tc_complete(("⟲ mission_control"))
    style tc_complete fill:#f0e6f6,stroke:#663399
    complete -.->|tail-call| tc_complete

    style failed fill:#ffcdd2,stroke:#b71c1c
```

#### research_gate (v1)
*Research completion gate: aspect coverage (exact+close tags vs
targets), corpus cross-link finalization, and tag-grounding
probes. Verdict derived from probed facts.*

**Tier:** `mission_objective` · **Returns:** `verdict`, `blocking_issues`, `stats`
**Inputs:** ○ mission_id · ○ working_directory
**Terminal:** ◆ success · ◆ failed
**Publishes:** ● mission · ● events · ● coverage_report · ● grounding_queue · ● grounded_tags · ● ungrounded_tags · ● probe_abstract · ● probe_tags · ● probe_paper_key · ● inference_response (+1 more)
**Effects:** ⟶ inference · →𓇴 load mission · push_note · →𓇴 read events · 𓉗 file write
**Stats:** 9 steps · ▷ 1 inference · 7 ⑂ rule

**Prompts:**
- **judge_grounding** ▷ (t*0.2): Judge whether the abstract supports the queued tags
  Injects: {← context.probe_abstract}, {← context.probe_tags}

```mermaid
flowchart TD
    %% research_gate v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_mission["□ load_mission ⑂"]
    coverage_check["□ coverage_check ⑂"]
    finalize_crosslinks["□ finalize_crosslinks ⑂"]
    prepare_grounding["□ prepare_grounding ⑂"]
    judge_grounding{{"▷ judge_grounding ⑂"}}
    record_grounding["□ record_grounding ⑂"]
    apply_results["□ apply_results ⑂"]
    gate_pass(["◆ ∅ gate_pass"])
    gate_fail(["◆ ∅ gate_fail"])

    style load_mission stroke-width:3px,stroke:#2d5a27

    load_mission -->|⑂ always| coverage_check
    coverage_check -->|⑂ always| finalize_crosslinks
    finalize_crosslinks -->|⑂ always| prepare_grounding
    prepare_grounding -->|⑂ result.has_next == true| judge_grounding
    prepare_grounding -->|⑂ always| apply_results
    judge_grounding -->|⑂ always| record_grounding
    record_grounding -->|⑂ result.has_next == true| judge_grounding
    record_grounding -->|⑂ always| apply_results
    apply_results -->|⑂ result.all_passing == true| gate_pass
    apply_results -->|⑂ always| gate_fail

    style gate_pass fill:#c8e6c9,stroke:#2d5a27
    style gate_fail fill:#ffcdd2,stroke:#b71c1c
```

### Project-Goal Flows

#### curate_control (v1)
*Curator pipeline controller. Bootstraps the fig-review and
curation goals from the databank, sweeps both worklists, and
completes when the deterministic curation gate passes and the
corpus dataset is built.*

**Tier:** `project_goal` · **Returns:** `final_status`
**Inputs:** ○ mission_id · ◑ last_result · ◑ last_status · ◑ last_goal_id
**Terminal:** ◆ blocked · ◆ completed · ◆ aborted
**Publishes:** ● mission · ● events · ● dispatch_config · ● gate_failure_reason · ● pending_curation · ● subflow_error
**Sub-flows:** ↳ curate_gate
**Tail-calls:** ⟲ curate_control · ⟲ curate_paper · ⟲ fig_review
**Effects:** ack_events · archive_overflow · →𓇴 load mission · →𓇴 read events · ⌘ command · 𓇴→ save mission
**Stats:** 16 steps · 9 ⑂ rule

```mermaid
flowchart TD
    %% curate_control v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_state["□ load_state ⑂"]
    apply_last_result["□ apply_last_result ⑂"]
    process_events["□ process_events ⑂"]
    bootstrap_goals["□ bootstrap_goals ⑂"]
    check_phase["□ check_phase ⑂"]
    fig_review_sweep_next["□ fig_review_sweep_next ⑂"]
    dispatch_fig_review[/"⟲ ∅ dispatch_fig_review"\]
    curate_sweep_next["□ curate_sweep_next ⑂"]
    sweep_blocked(["◆ □ sweep_blocked"])
    dispatch_curate[/"⟲ ∅ dispatch_curate"\]
    dispatch_curate_gate[["↳ dispatch_curate_gate ⑂"]]
    gate_blocked(["◆ □ gate_blocked"])
    reopen_goal["□ reopen_goal ⑂"]
    completed(["◆ □ completed"])
    idle[/"⟲ □ idle"\]
    aborted(["◆ □ aborted"])

    style load_state stroke-width:3px,stroke:#2d5a27

    load_state -->|⑂ result.mission.status == 'active'| apply_last_result
    load_state -->|⑂ result.mission.status == 'paused'| idle
    load_state -->|⑂ result.mission.status == 'completed'| completed
    load_state -->|⑂ always| aborted
    apply_last_result -->|⑂ result.events_pending == true| process_events
    apply_last_result -->|⑂ always| bootstrap_goals
    process_events -->|⑂ result.abort_requested == true| aborted
    process_events -->|⑂ result.pause_requested == true| idle
    process_events -->|⑂ always| bootstrap_goals
    bootstrap_goals -->|⑂ result.goals_ready == true| check_phase
    bootstrap_goals -->|⑂ always| completed
    check_phase -->|⑂ result.phase == 'fig_review'| fig_review_sweep_next
    check_phase -->|⑂ result.phase == 'curate'| curate_sweep_next
    check_phase -->|⑂ result.phase == 'curate_gate'| dispatch_curate_gate
    check_phase -->|⑂ always| completed
    fig_review_sweep_next -->|⑂ result.needs_fig_review == true| dispatch_fig_review
    fig_review_sweep_next -->|⑂ always| check_phase
    tc_dispatch_fig_review(("⟲ fig_review"))
    style tc_dispatch_fig_review fill:#f0e6f6,stroke:#663399
    dispatch_fig_review -.->|tail-call| tc_dispatch_fig_review
    curate_sweep_next -->|⑂ result.needs_curate == true| dispatch_curate
    curate_sweep_next -->|⑂ result.blocked == true| sweep_blocked
    curate_sweep_next -->|⑂ always| check_phase
    tc_dispatch_curate(("⟲ curate_paper"))
    style tc_dispatch_curate fill:#f0e6f6,stroke:#663399
    dispatch_curate -.->|tail-call| tc_dispatch_curate
    dispatch_curate_gate -->|⑂ result.status == 'success'| completed
    dispatch_curate_gate -->|⑂ context.get⟮'subflow_error', ''⟯ == '' and len⟮context.get⟮'pending_curation'⟯ or ⟦⟧⟯ › 0| reopen_goal
    dispatch_curate_gate -->|⑂ always| gate_blocked
    reopen_goal -->|⑂ always| check_phase
    tc_idle(("⟲ curate_control"))
    style tc_idle fill:#f0e6f6,stroke:#663399
    idle -.->|tail-call| tc_idle

    style completed fill:#c8e6c9,stroke:#2d5a27
    style aborted fill:#ffcdd2,stroke:#b71c1c
```

#### extract_control (v1)
*Extractor pipeline controller. Bootstraps the corpus extraction
goal from the databank, sweeps pending OA PDFs through the
PaddleOCR-VL toolchain in batches, and completes when the
deterministic extraction gate passes.*

**Tier:** `project_goal` · **Returns:** `final_status`
**Inputs:** ○ mission_id · ◑ last_result · ◑ last_status · ◑ last_goal_id
**Terminal:** ◆ blocked · ◆ completed · ◆ aborted
**Publishes:** ● mission · ● events · ● dispatch_config · ● pending_extractions · ● subflow_error
**Sub-flows:** ↳ extract_gate
**Tail-calls:** ⟲ extract_control · ⟲ extract_pdfs
**Effects:** ack_events · archive_overflow · →𓇴 load mission · →𓇴 read events · ⌘ command · 𓇴→ save mission
**Stats:** 13 steps · 8 ⑂ rule

```mermaid
flowchart TD
    %% extract_control v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_state["□ load_state ⑂"]
    apply_last_result["□ apply_last_result ⑂"]
    process_events["□ process_events ⑂"]
    bootstrap_goals["□ bootstrap_goals ⑂"]
    check_phase["□ check_phase ⑂"]
    pdf_extract_sweep_next["□ pdf_extract_sweep_next ⑂"]
    dispatch_extract[/"⟲ ∅ dispatch_extract"\]
    dispatch_extract_gate[["↳ dispatch_extract_gate ⑂"]]
    gate_blocked(["◆ □ gate_blocked"])
    reopen_goal["□ reopen_goal ⑂"]
    completed(["◆ □ completed"])
    idle[/"⟲ □ idle"\]
    aborted(["◆ □ aborted"])

    style load_state stroke-width:3px,stroke:#2d5a27

    load_state -->|⑂ result.mission.status == 'active'| apply_last_result
    load_state -->|⑂ result.mission.status == 'paused'| idle
    load_state -->|⑂ result.mission.status == 'completed'| completed
    load_state -->|⑂ always| aborted
    apply_last_result -->|⑂ result.events_pending == true| process_events
    apply_last_result -->|⑂ always| bootstrap_goals
    process_events -->|⑂ result.abort_requested == true| aborted
    process_events -->|⑂ result.pause_requested == true| idle
    process_events -->|⑂ always| bootstrap_goals
    bootstrap_goals -->|⑂ result.goals_ready == true| check_phase
    bootstrap_goals -->|⑂ always| completed
    check_phase -->|⑂ result.phase == 'pdf_extract'| pdf_extract_sweep_next
    check_phase -->|⑂ result.phase == 'extract_gate'| dispatch_extract_gate
    check_phase -->|⑂ always| completed
    pdf_extract_sweep_next -->|⑂ result.needs_extract == true| dispatch_extract
    pdf_extract_sweep_next -->|⑂ always| check_phase
    tc_dispatch_extract(("⟲ extract_pdfs"))
    style tc_dispatch_extract fill:#f0e6f6,stroke:#663399
    dispatch_extract -.->|tail-call| tc_dispatch_extract
    dispatch_extract_gate -->|⑂ result.status == 'success'| completed
    dispatch_extract_gate -->|⑂ context.get⟮'subflow_error', ''⟯ == '' and len⟮context.get⟮'pending_extractions'⟯ or ⟦⟧⟯ › 0| reopen_goal
    dispatch_extract_gate -->|⑂ always| gate_blocked
    reopen_goal -->|⑂ always| check_phase
    tc_idle(("⟲ extract_control"))
    style tc_idle fill:#f0e6f6,stroke:#663399
    idle -.->|tail-call| tc_idle

    style completed fill:#c8e6c9,stroke:#2d5a27
    style aborted fill:#ffcdd2,stroke:#b71c1c
```

#### mission_control (v9)
*Deterministic pipeline. Computes the current phase from goal
statuses and dispatches the appropriate work without LLM routing.
Phases: plan → structural sweep → environment → functional sweep → quality gate.*

**Tier:** `project_goal` · **Returns:** `final_status`
**Inputs:** ○ mission_id · ◑ last_result · ◑ last_status · ◑ last_goal_id
**Terminal:** ◆ blocked · ◆ completed · ◆ aborted
**Publishes:** ● mission · ● events · ● gate_failure_reason · ● dispatch_config · ● selected_fix_target · ● quality_results · ● polish_findings · ● experience_summary · ● triaged_findings · ● triage_failure (+8 more)
**Sub-flows:** ↳ quality_gate · ↳ polish_gate · ↳ escalate
**Tail-calls:** ⟲ $ref:context.dispatch_config.flow · ⟲ build_structure · ⟲ build_structure_session · ⟲ create_content_batch · ⟲ design_and_plan · ⟲ diagnose_batch · ⟲ diagnose_issue · ⟲ file_ops · ⟲ interact · ⟲ mission_control · ⟲ project_ops · ⟲ replan · ⟲ survey
**Effects:** ack_events · archive_overflow · ⟶ inference · →𓇴 load mission · →𓇴 read events · ⌘ command · 𓇴→ save mission
**Stats:** 43 steps · ▷ 1 inference · 19 ⑂ rule

**Prompts:**
- **resolve_fix_target** ▷ (): Model selects which file to fix based on diagnosis

```mermaid
flowchart TD
    %% mission_control v9

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_state["□ load_state ⑂"]
    apply_last_result["□ apply_last_result ⑂"]
    process_events["□ process_events ⑂"]
    check_phase["□ check_phase ⑂"]
    admit_proposals["□ admit_proposals ⑂"]
    admission_blocked(["◆ □ admission_blocked"])
    dispatch_planning[/"⟲ ∅ dispatch_planning"\]
    dispatch_replan[/"⟲ ∅ dispatch_replan"\]
    structural_sweep_next["□ structural_sweep_next ⑂"]
    structural_blocked(["◆ □ structural_blocked"])
    dispatch_session_create[/"⟲ ∅ dispatch_session_create"\]
    dispatch_batch_create[/"⟲ ∅ dispatch_batch_create"\]
    dispatch_content_batch[/"⟲ ∅ dispatch_content_batch"\]
    dispatch_diagnose_batch[/"⟲ ∅ dispatch_diagnose_batch"\]
    dispatch_structural_create[/"⟲ ∅ dispatch_structural_create"\]
    dispatch_structural_fix[/"⟲ ∅ dispatch_structural_fix"\]
    dispatch_environment_setup[/"⟲ ∅ dispatch_environment_setup"\]
    functional_sweep_next["□ functional_sweep_next ⑂"]
    functional_blocked(["◆ □ functional_blocked"])
    resolve_fix_target{{"▷ resolve_fix_target"}}
    record_unresolved_fix_target[/"⟲ □ record_unresolved_fix_target"\]
    apply_fix_target["□ apply_fix_target ⑂"]
    warning_sweep_next["□ warning_sweep_next ⑂"]
    dispatch_warning_diagnosis[/"⟲ ∅ dispatch_warning_diagnosis"\]
    dispatch_functional_test[/"⟲ ∅ dispatch_functional_test"\]
    dispatch_functional_survey[/"⟲ ∅ dispatch_functional_survey"\]
    dispatch_functional_fix[/"⟲ ∅ dispatch_functional_fix"\]
    dispatch_quality_gate[["↳ dispatch_quality_gate ⑂"]]
    quality_blocked(["◆ □ quality_blocked"])
    mark_quality_verified["□ mark_quality_verified ⑂"]
    dispatch_polish_gate[["↳ dispatch_polish_gate ⑂"]]
    harvest_polish_findings["□ harvest_polish_findings ⑂"]
    harvest_quality_findings["□ harvest_quality_findings ⑂"]
    reopen_limit_blocked(["◆ □ reopen_limit_blocked"])
    quality_sweep_next["□ quality_sweep_next ⑂"]
    dispatch_test_gate["□ dispatch_test_gate ⑂"]
    regression_sweep_next["□ regression_sweep_next ⑂"]
    dispatch_env_escalation[["↳ dispatch_env_escalation ⑂"]]
    store_env_escalation["□ store_env_escalation ⑂"]
    dispatch_quality_fix[/"⟲ ∅ dispatch_quality_fix"\]
    completed(["◆ □ completed"])
    idle[/"⟲ □ idle"\]
    aborted(["◆ □ aborted"])

    style load_state stroke-width:3px,stroke:#2d5a27

    load_state -->|⑂ result.mission.status == 'active'| apply_last_result
    load_state -->|⑂ result.mission.status == 'paused'| idle
    load_state -->|⑂ result.mission.status == 'completed'| completed
    load_state -->|⑂ always| aborted
    apply_last_result -->|⑂ result.events_pending == true| process_events
    apply_last_result -->|⑂ context.mission.pending_directive != ''| check_phase
    apply_last_result -->|⑂ result.needs_plan == true| dispatch_planning
    apply_last_result -->|⑂ always| check_phase
    process_events -->|⑂ result.abort_requested == true| aborted
    process_events -->|⑂ result.pause_requested == true| idle
    process_events -->|⑂ always| check_phase
    check_phase -->|⑂ result.phase == 'admission'| admit_proposals
    check_phase -->|⑂ result.phase == 'replan'| dispatch_replan
    check_phase -->|⑂ result.phase == 'contention'| dispatch_replan
    check_phase -->|⑂ result.phase == 'regression'| regression_sweep_next
    check_phase -->|⑂ result.phase == 'plan'| dispatch_planning
    check_phase -->|⑂ result.phase == 'structural'| structural_sweep_next
    check_phase -->|⑂ result.phase == 'environment'| dispatch_environment_setup
    check_phase -->|⑂ result.phase == 'warning'| warning_sweep_next
    check_phase -->|⑂ result.phase == 'functional'| functional_sweep_next
    check_phase -->|⑂ result.phase == 'quality_fix'| quality_sweep_next
    check_phase -->|⑂ result.phase == 'test_suite'| dispatch_test_gate
    check_phase -->|⑂ result.phase == 'quality'| dispatch_quality_gate
    check_phase -->|⑂ result.phase == 'polish'| dispatch_polish_gate
    check_phase -->|⑂ result.phase == 'complete'| completed
    check_phase -->|⑂ always| dispatch_planning
    admit_proposals -->|⑂ result.unadmitted == true| admission_blocked
    admit_proposals -->|⑂ result.blocked == true| reopen_limit_blocked
    admit_proposals -->|⑂ always| check_phase
    tc_dispatch_planning(("⟲ design_and_plan"))
    style tc_dispatch_planning fill:#f0e6f6,stroke:#663399
    dispatch_planning -.->|tail-call| tc_dispatch_planning
    tc_dispatch_replan(("⟲ replan"))
    style tc_dispatch_replan fill:#f0e6f6,stroke:#663399
    dispatch_replan -.->|tail-call| tc_dispatch_replan
    structural_sweep_next -->|⑂ result.needs_replan == true| dispatch_replan
    structural_sweep_next -->|⑂ result.sweep_complete == true| check_phase
    structural_sweep_next -->|⑂ result.blocked == true| structural_blocked
    structural_sweep_next -->|⑂ result.needs_batch_create == true| dispatch_batch_create
    structural_sweep_next -->|⑂ result.needs_session_create == true| dispatch_session_create
    structural_sweep_next -->|⑂ result.needs_content_batch == true| dispatch_content_batch
    structural_sweep_next -->|⑂ result.needs_diagnose_batch == true| dispatch_diagnose_batch
    structural_sweep_next -->|⑂ result.needs_create == true| dispatch_structural_create
    structural_sweep_next -->|⑂ result.needs_fix == true| dispatch_structural_fix
    structural_sweep_next -->|⑂ always| check_phase
    tc_dispatch_session_create(("⟲ build_structure_session"))
    style tc_dispatch_session_create fill:#f0e6f6,stroke:#663399
    dispatch_session_create -.->|tail-call| tc_dispatch_session_create
    tc_dispatch_batch_create(("⟲ build_structure"))
    style tc_dispatch_batch_create fill:#f0e6f6,stroke:#663399
    dispatch_batch_create -.->|tail-call| tc_dispatch_batch_create
    tc_dispatch_content_batch(("⟲ create_content_batch"))
    style tc_dispatch_content_batch fill:#f0e6f6,stroke:#663399
    dispatch_content_batch -.->|tail-call| tc_dispatch_content_batch
    tc_dispatch_diagnose_batch(("⟲ diagnose_batch"))
    style tc_dispatch_diagnose_batch fill:#f0e6f6,stroke:#663399
    dispatch_diagnose_batch -.->|tail-call| tc_dispatch_diagnose_batch
    tc_dispatch_structural_create(("⟲ file_ops"))
    style tc_dispatch_structural_create fill:#f0e6f6,stroke:#663399
    dispatch_structural_create -.->|tail-call| tc_dispatch_structural_create
    tc_dispatch_structural_fix(("⟲ $ref:context.dispatch_config.flow"))
    style tc_dispatch_structural_fix fill:#f0e6f6,stroke:#663399
    dispatch_structural_fix -.->|tail-call| tc_dispatch_structural_fix
    tc_dispatch_environment_setup(("⟲ project_ops"))
    style tc_dispatch_environment_setup fill:#f0e6f6,stroke:#663399
    dispatch_environment_setup -.->|tail-call| tc_dispatch_environment_setup
    functional_sweep_next -->|⑂ result.sweep_complete == true| check_phase
    functional_sweep_next -->|⑂ result.blocked == true| functional_blocked
    functional_sweep_next -->|⑂ result.needs_survey == true| dispatch_functional_survey
    functional_sweep_next -->|⑂ result.needs_test == true| dispatch_functional_test
    functional_sweep_next -->|⑂ result.needs_fix == true| dispatch_functional_fix
    functional_sweep_next -->|⑂ result.needs_target_resolution == true| resolve_fix_target
    functional_sweep_next -->|⑂ always| check_phase
    tc_record_unresolved_fix_target(("⟲ mission_control"))
    style tc_record_unresolved_fix_target fill:#f0e6f6,stroke:#663399
    record_unresolved_fix_target -.->|tail-call| tc_record_unresolved_fix_target
    apply_fix_target -->|⑂ result.target_applied == true| dispatch_functional_fix
    apply_fix_target -->|⑂ always| check_phase
    warning_sweep_next -->|⑂ result.needs_diagnosis == true| dispatch_warning_diagnosis
    warning_sweep_next -->|⑂ always| check_phase
    tc_dispatch_warning_diagnosis(("⟲ diagnose_issue"))
    style tc_dispatch_warning_diagnosis fill:#f0e6f6,stroke:#663399
    dispatch_warning_diagnosis -.->|tail-call| tc_dispatch_warning_diagnosis
    tc_dispatch_functional_test(("⟲ interact"))
    style tc_dispatch_functional_test fill:#f0e6f6,stroke:#663399
    dispatch_functional_test -.->|tail-call| tc_dispatch_functional_test
    tc_dispatch_functional_survey(("⟲ survey"))
    style tc_dispatch_functional_survey fill:#f0e6f6,stroke:#663399
    dispatch_functional_survey -.->|tail-call| tc_dispatch_functional_survey
    tc_dispatch_functional_fix(("⟲ $ref:context.dispatch_config.flow"))
    style tc_dispatch_functional_fix fill:#f0e6f6,stroke:#663399
    dispatch_functional_fix -.->|tail-call| tc_dispatch_functional_fix
    dispatch_quality_gate -->|⑂ result.status == 'success'| mark_quality_verified
    dispatch_quality_gate -->|⑂ result.status == 'blocked'| quality_blocked
    dispatch_quality_gate -->|⑂ always| harvest_quality_findings
    mark_quality_verified -->|⑂ always| check_phase
    dispatch_polish_gate -->|⑂ always| harvest_polish_findings
    harvest_polish_findings -->|⑂ always| check_phase
    harvest_quality_findings -->|⑂ result.done == true| completed
    harvest_quality_findings -->|⑂ result.blocked == true| reopen_limit_blocked
    harvest_quality_findings -->|⑂ always| check_phase
    quality_sweep_next -->|⑂ result.needs_fix == true| dispatch_quality_fix
    quality_sweep_next -->|⑂ always| check_phase
    dispatch_test_gate -->|⑂ always| check_phase
    regression_sweep_next -->|⑂ result.common_cause == true| dispatch_env_escalation
    regression_sweep_next -->|⑂ always| check_phase
    dispatch_env_escalation -->|⑂ always| store_env_escalation
    store_env_escalation -->|⑂ always| check_phase
    tc_dispatch_quality_fix(("⟲ $ref:context.dispatch_config.flow"))
    style tc_dispatch_quality_fix fill:#f0e6f6,stroke:#663399
    dispatch_quality_fix -.->|tail-call| tc_dispatch_quality_fix
    tc_idle(("⟲ mission_control"))
    style tc_idle fill:#f0e6f6,stroke:#663399
    idle -.->|tail-call| tc_idle

    style completed fill:#c8e6c9,stroke:#2d5a27
    style aborted fill:#ffcdd2,stroke:#b71c1c
```

#### mission_control_contracted (v9)
*Deterministic pipeline. Computes the current phase from goal
statuses and dispatches the appropriate work without LLM routing.
Phases: plan → structural sweep → environment → functional sweep → quality gate.*

**Tier:** `project_goal` · **Returns:** `final_status`
**Inputs:** ○ mission_id · ◑ last_result · ◑ last_status · ◑ last_goal_id
**Terminal:** ◆ blocked · ◆ completed · ◆ aborted
**Publishes:** ● mission · ● events · ● gate_failure_reason · ● dispatch_config · ● selected_fix_target · ● quality_results · ● polish_findings · ● experience_summary · ● triaged_findings · ● triage_failure (+8 more)
**Sub-flows:** ↳ quality_gate · ↳ polish_gate · ↳ escalate
**Tail-calls:** ⟲ $ref:context.dispatch_config.flow · ⟲ build_structure_contracted · ⟲ create_content_batch · ⟲ design_and_plan · ⟲ diagnose_batch · ⟲ diagnose_issue · ⟲ file_ops · ⟲ interact · ⟲ mission_control · ⟲ mission_control_contracted · ⟲ project_ops · ⟲ replan · ⟲ survey
**Effects:** ack_events · archive_overflow · ⟶ inference · →𓇴 load mission · →𓇴 read events · ⌘ command · 𓇴→ save mission
**Stats:** 42 steps · ▷ 1 inference · 19 ⑂ rule

**Prompts:**
- **resolve_fix_target** ▷ (): Model selects which file to fix based on diagnosis

```mermaid
flowchart TD
    %% mission_control_contracted v9

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_state["□ load_state ⑂"]
    apply_last_result["□ apply_last_result ⑂"]
    process_events["□ process_events ⑂"]
    check_phase["□ check_phase ⑂"]
    admit_proposals["□ admit_proposals ⑂"]
    admission_blocked(["◆ □ admission_blocked"])
    dispatch_planning[/"⟲ ∅ dispatch_planning"\]
    dispatch_replan[/"⟲ ∅ dispatch_replan"\]
    structural_sweep_next["□ structural_sweep_next ⑂"]
    structural_blocked(["◆ □ structural_blocked"])
    dispatch_batch_create[/"⟲ ∅ dispatch_batch_create"\]
    dispatch_content_batch[/"⟲ ∅ dispatch_content_batch"\]
    dispatch_diagnose_batch[/"⟲ ∅ dispatch_diagnose_batch"\]
    dispatch_structural_create[/"⟲ ∅ dispatch_structural_create"\]
    dispatch_structural_fix[/"⟲ ∅ dispatch_structural_fix"\]
    dispatch_environment_setup[/"⟲ ∅ dispatch_environment_setup"\]
    functional_sweep_next["□ functional_sweep_next ⑂"]
    functional_blocked(["◆ □ functional_blocked"])
    resolve_fix_target{{"▷ resolve_fix_target"}}
    record_unresolved_fix_target[/"⟲ □ record_unresolved_fix_target"\]
    apply_fix_target["□ apply_fix_target ⑂"]
    warning_sweep_next["□ warning_sweep_next ⑂"]
    dispatch_warning_diagnosis[/"⟲ ∅ dispatch_warning_diagnosis"\]
    dispatch_functional_test[/"⟲ ∅ dispatch_functional_test"\]
    dispatch_functional_survey[/"⟲ ∅ dispatch_functional_survey"\]
    dispatch_functional_fix[/"⟲ ∅ dispatch_functional_fix"\]
    dispatch_quality_gate[["↳ dispatch_quality_gate ⑂"]]
    quality_blocked(["◆ □ quality_blocked"])
    mark_quality_verified["□ mark_quality_verified ⑂"]
    dispatch_polish_gate[["↳ dispatch_polish_gate ⑂"]]
    harvest_polish_findings["□ harvest_polish_findings ⑂"]
    harvest_quality_findings["□ harvest_quality_findings ⑂"]
    reopen_limit_blocked(["◆ □ reopen_limit_blocked"])
    quality_sweep_next["□ quality_sweep_next ⑂"]
    dispatch_test_gate["□ dispatch_test_gate ⑂"]
    regression_sweep_next["□ regression_sweep_next ⑂"]
    dispatch_env_escalation[["↳ dispatch_env_escalation ⑂"]]
    store_env_escalation["□ store_env_escalation ⑂"]
    dispatch_quality_fix[/"⟲ ∅ dispatch_quality_fix"\]
    completed(["◆ □ completed"])
    idle[/"⟲ □ idle"\]
    aborted(["◆ □ aborted"])

    style load_state stroke-width:3px,stroke:#2d5a27

    load_state -->|⑂ result.mission.status == 'active'| apply_last_result
    load_state -->|⑂ result.mission.status == 'paused'| idle
    load_state -->|⑂ result.mission.status == 'completed'| completed
    load_state -->|⑂ always| aborted
    apply_last_result -->|⑂ result.events_pending == true| process_events
    apply_last_result -->|⑂ context.mission.pending_directive != ''| check_phase
    apply_last_result -->|⑂ result.needs_plan == true| dispatch_planning
    apply_last_result -->|⑂ always| check_phase
    process_events -->|⑂ result.abort_requested == true| aborted
    process_events -->|⑂ result.pause_requested == true| idle
    process_events -->|⑂ always| check_phase
    check_phase -->|⑂ result.phase == 'admission'| admit_proposals
    check_phase -->|⑂ result.phase == 'replan'| dispatch_replan
    check_phase -->|⑂ result.phase == 'contention'| dispatch_replan
    check_phase -->|⑂ result.phase == 'regression'| regression_sweep_next
    check_phase -->|⑂ result.phase == 'plan'| dispatch_planning
    check_phase -->|⑂ result.phase == 'structural'| structural_sweep_next
    check_phase -->|⑂ result.phase == 'environment'| dispatch_environment_setup
    check_phase -->|⑂ result.phase == 'warning'| warning_sweep_next
    check_phase -->|⑂ result.phase == 'functional'| functional_sweep_next
    check_phase -->|⑂ result.phase == 'quality_fix'| quality_sweep_next
    check_phase -->|⑂ result.phase == 'test_suite'| dispatch_test_gate
    check_phase -->|⑂ result.phase == 'quality'| dispatch_quality_gate
    check_phase -->|⑂ result.phase == 'polish'| dispatch_polish_gate
    check_phase -->|⑂ result.phase == 'complete'| completed
    check_phase -->|⑂ always| dispatch_planning
    admit_proposals -->|⑂ result.unadmitted == true| admission_blocked
    admit_proposals -->|⑂ result.blocked == true| reopen_limit_blocked
    admit_proposals -->|⑂ always| check_phase
    tc_dispatch_planning(("⟲ design_and_plan"))
    style tc_dispatch_planning fill:#f0e6f6,stroke:#663399
    dispatch_planning -.->|tail-call| tc_dispatch_planning
    tc_dispatch_replan(("⟲ replan"))
    style tc_dispatch_replan fill:#f0e6f6,stroke:#663399
    dispatch_replan -.->|tail-call| tc_dispatch_replan
    structural_sweep_next -->|⑂ result.needs_replan == true| dispatch_replan
    structural_sweep_next -->|⑂ result.sweep_complete == true| check_phase
    structural_sweep_next -->|⑂ result.blocked == true| structural_blocked
    structural_sweep_next -->|⑂ result.needs_batch_create == true| dispatch_batch_create
    structural_sweep_next -->|⑂ result.needs_content_batch == true| dispatch_content_batch
    structural_sweep_next -->|⑂ result.needs_diagnose_batch == true| dispatch_diagnose_batch
    structural_sweep_next -->|⑂ result.needs_create == true| dispatch_structural_create
    structural_sweep_next -->|⑂ result.needs_fix == true| dispatch_structural_fix
    structural_sweep_next -->|⑂ always| check_phase
    tc_dispatch_batch_create(("⟲ build_structure_contracted"))
    style tc_dispatch_batch_create fill:#f0e6f6,stroke:#663399
    dispatch_batch_create -.->|tail-call| tc_dispatch_batch_create
    tc_dispatch_content_batch(("⟲ create_content_batch"))
    style tc_dispatch_content_batch fill:#f0e6f6,stroke:#663399
    dispatch_content_batch -.->|tail-call| tc_dispatch_content_batch
    tc_dispatch_diagnose_batch(("⟲ diagnose_batch"))
    style tc_dispatch_diagnose_batch fill:#f0e6f6,stroke:#663399
    dispatch_diagnose_batch -.->|tail-call| tc_dispatch_diagnose_batch
    tc_dispatch_structural_create(("⟲ file_ops"))
    style tc_dispatch_structural_create fill:#f0e6f6,stroke:#663399
    dispatch_structural_create -.->|tail-call| tc_dispatch_structural_create
    tc_dispatch_structural_fix(("⟲ $ref:context.dispatch_config.flow"))
    style tc_dispatch_structural_fix fill:#f0e6f6,stroke:#663399
    dispatch_structural_fix -.->|tail-call| tc_dispatch_structural_fix
    tc_dispatch_environment_setup(("⟲ project_ops"))
    style tc_dispatch_environment_setup fill:#f0e6f6,stroke:#663399
    dispatch_environment_setup -.->|tail-call| tc_dispatch_environment_setup
    functional_sweep_next -->|⑂ result.sweep_complete == true| check_phase
    functional_sweep_next -->|⑂ result.blocked == true| functional_blocked
    functional_sweep_next -->|⑂ result.needs_survey == true| dispatch_functional_survey
    functional_sweep_next -->|⑂ result.needs_test == true| dispatch_functional_test
    functional_sweep_next -->|⑂ result.needs_fix == true| dispatch_functional_fix
    functional_sweep_next -->|⑂ result.needs_target_resolution == true| resolve_fix_target
    functional_sweep_next -->|⑂ always| check_phase
    tc_record_unresolved_fix_target(("⟲ mission_control"))
    style tc_record_unresolved_fix_target fill:#f0e6f6,stroke:#663399
    record_unresolved_fix_target -.->|tail-call| tc_record_unresolved_fix_target
    apply_fix_target -->|⑂ result.target_applied == true| dispatch_functional_fix
    apply_fix_target -->|⑂ always| check_phase
    warning_sweep_next -->|⑂ result.needs_diagnosis == true| dispatch_warning_diagnosis
    warning_sweep_next -->|⑂ always| check_phase
    tc_dispatch_warning_diagnosis(("⟲ diagnose_issue"))
    style tc_dispatch_warning_diagnosis fill:#f0e6f6,stroke:#663399
    dispatch_warning_diagnosis -.->|tail-call| tc_dispatch_warning_diagnosis
    tc_dispatch_functional_test(("⟲ interact"))
    style tc_dispatch_functional_test fill:#f0e6f6,stroke:#663399
    dispatch_functional_test -.->|tail-call| tc_dispatch_functional_test
    tc_dispatch_functional_survey(("⟲ survey"))
    style tc_dispatch_functional_survey fill:#f0e6f6,stroke:#663399
    dispatch_functional_survey -.->|tail-call| tc_dispatch_functional_survey
    tc_dispatch_functional_fix(("⟲ $ref:context.dispatch_config.flow"))
    style tc_dispatch_functional_fix fill:#f0e6f6,stroke:#663399
    dispatch_functional_fix -.->|tail-call| tc_dispatch_functional_fix
    dispatch_quality_gate -->|⑂ result.status == 'success'| mark_quality_verified
    dispatch_quality_gate -->|⑂ result.status == 'blocked'| quality_blocked
    dispatch_quality_gate -->|⑂ always| harvest_quality_findings
    mark_quality_verified -->|⑂ always| check_phase
    dispatch_polish_gate -->|⑂ always| harvest_polish_findings
    harvest_polish_findings -->|⑂ always| check_phase
    harvest_quality_findings -->|⑂ result.done == true| completed
    harvest_quality_findings -->|⑂ result.blocked == true| reopen_limit_blocked
    harvest_quality_findings -->|⑂ always| check_phase
    quality_sweep_next -->|⑂ result.needs_fix == true| dispatch_quality_fix
    quality_sweep_next -->|⑂ always| check_phase
    dispatch_test_gate -->|⑂ always| check_phase
    regression_sweep_next -->|⑂ result.common_cause == true| dispatch_env_escalation
    regression_sweep_next -->|⑂ always| check_phase
    dispatch_env_escalation -->|⑂ always| store_env_escalation
    store_env_escalation -->|⑂ always| check_phase
    tc_dispatch_quality_fix(("⟲ $ref:context.dispatch_config.flow"))
    style tc_dispatch_quality_fix fill:#f0e6f6,stroke:#663399
    dispatch_quality_fix -.->|tail-call| tc_dispatch_quality_fix
    tc_idle(("⟲ mission_control_contracted"))
    style tc_idle fill:#f0e6f6,stroke:#663399
    idle -.->|tail-call| tc_idle

    style completed fill:#c8e6c9,stroke:#2d5a27
    style aborted fill:#ffcdd2,stroke:#b71c1c
```

#### mission_control_integrated (v9)
*Deterministic pipeline. Computes the current phase from goal
statuses and dispatches the appropriate work without LLM routing.
Phases: plan → structural sweep → environment → functional sweep → quality gate.*

**Tier:** `project_goal` · **Returns:** `final_status`
**Inputs:** ○ mission_id · ◑ last_result · ◑ last_status · ◑ last_goal_id
**Terminal:** ◆ blocked · ◆ completed · ◆ aborted
**Publishes:** ● mission · ● events · ● gate_failure_reason · ● dispatch_config · ● selected_fix_target · ● quality_results · ● polish_findings · ● experience_summary · ● triaged_findings · ● triage_failure (+8 more)
**Sub-flows:** ↳ quality_gate · ↳ polish_gate · ↳ escalate
**Tail-calls:** ⟲ $ref:context.dispatch_config.flow · ⟲ build_structure_integrated · ⟲ create_content_batch · ⟲ design_and_plan · ⟲ diagnose_batch · ⟲ diagnose_issue · ⟲ file_ops · ⟲ interact · ⟲ mission_control · ⟲ mission_control_integrated · ⟲ project_ops · ⟲ replan · ⟲ survey
**Effects:** ack_events · archive_overflow · ⟶ inference · →𓇴 load mission · →𓇴 read events · ⌘ command · 𓇴→ save mission
**Stats:** 42 steps · ▷ 1 inference · 19 ⑂ rule

**Prompts:**
- **resolve_fix_target** ▷ (): Model selects which file to fix based on diagnosis

```mermaid
flowchart TD
    %% mission_control_integrated v9

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_state["□ load_state ⑂"]
    apply_last_result["□ apply_last_result ⑂"]
    process_events["□ process_events ⑂"]
    check_phase["□ check_phase ⑂"]
    admit_proposals["□ admit_proposals ⑂"]
    admission_blocked(["◆ □ admission_blocked"])
    dispatch_planning[/"⟲ ∅ dispatch_planning"\]
    dispatch_replan[/"⟲ ∅ dispatch_replan"\]
    structural_sweep_next["□ structural_sweep_next ⑂"]
    structural_blocked(["◆ □ structural_blocked"])
    dispatch_batch_create[/"⟲ ∅ dispatch_batch_create"\]
    dispatch_content_batch[/"⟲ ∅ dispatch_content_batch"\]
    dispatch_diagnose_batch[/"⟲ ∅ dispatch_diagnose_batch"\]
    dispatch_structural_create[/"⟲ ∅ dispatch_structural_create"\]
    dispatch_structural_fix[/"⟲ ∅ dispatch_structural_fix"\]
    dispatch_environment_setup[/"⟲ ∅ dispatch_environment_setup"\]
    functional_sweep_next["□ functional_sweep_next ⑂"]
    functional_blocked(["◆ □ functional_blocked"])
    resolve_fix_target{{"▷ resolve_fix_target"}}
    record_unresolved_fix_target[/"⟲ □ record_unresolved_fix_target"\]
    apply_fix_target["□ apply_fix_target ⑂"]
    warning_sweep_next["□ warning_sweep_next ⑂"]
    dispatch_warning_diagnosis[/"⟲ ∅ dispatch_warning_diagnosis"\]
    dispatch_functional_test[/"⟲ ∅ dispatch_functional_test"\]
    dispatch_functional_survey[/"⟲ ∅ dispatch_functional_survey"\]
    dispatch_functional_fix[/"⟲ ∅ dispatch_functional_fix"\]
    dispatch_quality_gate[["↳ dispatch_quality_gate ⑂"]]
    quality_blocked(["◆ □ quality_blocked"])
    mark_quality_verified["□ mark_quality_verified ⑂"]
    dispatch_polish_gate[["↳ dispatch_polish_gate ⑂"]]
    harvest_polish_findings["□ harvest_polish_findings ⑂"]
    harvest_quality_findings["□ harvest_quality_findings ⑂"]
    reopen_limit_blocked(["◆ □ reopen_limit_blocked"])
    quality_sweep_next["□ quality_sweep_next ⑂"]
    dispatch_test_gate["□ dispatch_test_gate ⑂"]
    regression_sweep_next["□ regression_sweep_next ⑂"]
    dispatch_env_escalation[["↳ dispatch_env_escalation ⑂"]]
    store_env_escalation["□ store_env_escalation ⑂"]
    dispatch_quality_fix[/"⟲ ∅ dispatch_quality_fix"\]
    completed(["◆ □ completed"])
    idle[/"⟲ □ idle"\]
    aborted(["◆ □ aborted"])

    style load_state stroke-width:3px,stroke:#2d5a27

    load_state -->|⑂ result.mission.status == 'active'| apply_last_result
    load_state -->|⑂ result.mission.status == 'paused'| idle
    load_state -->|⑂ result.mission.status == 'completed'| completed
    load_state -->|⑂ always| aborted
    apply_last_result -->|⑂ result.events_pending == true| process_events
    apply_last_result -->|⑂ context.mission.pending_directive != ''| check_phase
    apply_last_result -->|⑂ result.needs_plan == true| dispatch_planning
    apply_last_result -->|⑂ always| check_phase
    process_events -->|⑂ result.abort_requested == true| aborted
    process_events -->|⑂ result.pause_requested == true| idle
    process_events -->|⑂ always| check_phase
    check_phase -->|⑂ result.phase == 'admission'| admit_proposals
    check_phase -->|⑂ result.phase == 'replan'| dispatch_replan
    check_phase -->|⑂ result.phase == 'contention'| dispatch_replan
    check_phase -->|⑂ result.phase == 'regression'| regression_sweep_next
    check_phase -->|⑂ result.phase == 'plan'| dispatch_planning
    check_phase -->|⑂ result.phase == 'structural'| structural_sweep_next
    check_phase -->|⑂ result.phase == 'environment'| dispatch_environment_setup
    check_phase -->|⑂ result.phase == 'warning'| warning_sweep_next
    check_phase -->|⑂ result.phase == 'functional'| functional_sweep_next
    check_phase -->|⑂ result.phase == 'quality_fix'| quality_sweep_next
    check_phase -->|⑂ result.phase == 'test_suite'| dispatch_test_gate
    check_phase -->|⑂ result.phase == 'quality'| dispatch_quality_gate
    check_phase -->|⑂ result.phase == 'polish'| dispatch_polish_gate
    check_phase -->|⑂ result.phase == 'complete'| completed
    check_phase -->|⑂ always| dispatch_planning
    admit_proposals -->|⑂ result.unadmitted == true| admission_blocked
    admit_proposals -->|⑂ result.blocked == true| reopen_limit_blocked
    admit_proposals -->|⑂ always| check_phase
    tc_dispatch_planning(("⟲ design_and_plan"))
    style tc_dispatch_planning fill:#f0e6f6,stroke:#663399
    dispatch_planning -.->|tail-call| tc_dispatch_planning
    tc_dispatch_replan(("⟲ replan"))
    style tc_dispatch_replan fill:#f0e6f6,stroke:#663399
    dispatch_replan -.->|tail-call| tc_dispatch_replan
    structural_sweep_next -->|⑂ result.needs_replan == true| dispatch_replan
    structural_sweep_next -->|⑂ result.sweep_complete == true| check_phase
    structural_sweep_next -->|⑂ result.blocked == true| structural_blocked
    structural_sweep_next -->|⑂ result.needs_batch_create == true| dispatch_batch_create
    structural_sweep_next -->|⑂ result.needs_content_batch == true| dispatch_content_batch
    structural_sweep_next -->|⑂ result.needs_diagnose_batch == true| dispatch_diagnose_batch
    structural_sweep_next -->|⑂ result.needs_create == true| dispatch_structural_create
    structural_sweep_next -->|⑂ result.needs_fix == true| dispatch_structural_fix
    structural_sweep_next -->|⑂ always| check_phase
    tc_dispatch_batch_create(("⟲ build_structure_integrated"))
    style tc_dispatch_batch_create fill:#f0e6f6,stroke:#663399
    dispatch_batch_create -.->|tail-call| tc_dispatch_batch_create
    tc_dispatch_content_batch(("⟲ create_content_batch"))
    style tc_dispatch_content_batch fill:#f0e6f6,stroke:#663399
    dispatch_content_batch -.->|tail-call| tc_dispatch_content_batch
    tc_dispatch_diagnose_batch(("⟲ diagnose_batch"))
    style tc_dispatch_diagnose_batch fill:#f0e6f6,stroke:#663399
    dispatch_diagnose_batch -.->|tail-call| tc_dispatch_diagnose_batch
    tc_dispatch_structural_create(("⟲ file_ops"))
    style tc_dispatch_structural_create fill:#f0e6f6,stroke:#663399
    dispatch_structural_create -.->|tail-call| tc_dispatch_structural_create
    tc_dispatch_structural_fix(("⟲ $ref:context.dispatch_config.flow"))
    style tc_dispatch_structural_fix fill:#f0e6f6,stroke:#663399
    dispatch_structural_fix -.->|tail-call| tc_dispatch_structural_fix
    tc_dispatch_environment_setup(("⟲ project_ops"))
    style tc_dispatch_environment_setup fill:#f0e6f6,stroke:#663399
    dispatch_environment_setup -.->|tail-call| tc_dispatch_environment_setup
    functional_sweep_next -->|⑂ result.sweep_complete == true| check_phase
    functional_sweep_next -->|⑂ result.blocked == true| functional_blocked
    functional_sweep_next -->|⑂ result.needs_survey == true| dispatch_functional_survey
    functional_sweep_next -->|⑂ result.needs_test == true| dispatch_functional_test
    functional_sweep_next -->|⑂ result.needs_fix == true| dispatch_functional_fix
    functional_sweep_next -->|⑂ result.needs_target_resolution == true| resolve_fix_target
    functional_sweep_next -->|⑂ always| check_phase
    tc_record_unresolved_fix_target(("⟲ mission_control"))
    style tc_record_unresolved_fix_target fill:#f0e6f6,stroke:#663399
    record_unresolved_fix_target -.->|tail-call| tc_record_unresolved_fix_target
    apply_fix_target -->|⑂ result.target_applied == true| dispatch_functional_fix
    apply_fix_target -->|⑂ always| check_phase
    warning_sweep_next -->|⑂ result.needs_diagnosis == true| dispatch_warning_diagnosis
    warning_sweep_next -->|⑂ always| check_phase
    tc_dispatch_warning_diagnosis(("⟲ diagnose_issue"))
    style tc_dispatch_warning_diagnosis fill:#f0e6f6,stroke:#663399
    dispatch_warning_diagnosis -.->|tail-call| tc_dispatch_warning_diagnosis
    tc_dispatch_functional_test(("⟲ interact"))
    style tc_dispatch_functional_test fill:#f0e6f6,stroke:#663399
    dispatch_functional_test -.->|tail-call| tc_dispatch_functional_test
    tc_dispatch_functional_survey(("⟲ survey"))
    style tc_dispatch_functional_survey fill:#f0e6f6,stroke:#663399
    dispatch_functional_survey -.->|tail-call| tc_dispatch_functional_survey
    tc_dispatch_functional_fix(("⟲ $ref:context.dispatch_config.flow"))
    style tc_dispatch_functional_fix fill:#f0e6f6,stroke:#663399
    dispatch_functional_fix -.->|tail-call| tc_dispatch_functional_fix
    dispatch_quality_gate -->|⑂ result.status == 'success'| mark_quality_verified
    dispatch_quality_gate -->|⑂ result.status == 'blocked'| quality_blocked
    dispatch_quality_gate -->|⑂ always| harvest_quality_findings
    mark_quality_verified -->|⑂ always| check_phase
    dispatch_polish_gate -->|⑂ always| harvest_polish_findings
    harvest_polish_findings -->|⑂ always| check_phase
    harvest_quality_findings -->|⑂ result.done == true| completed
    harvest_quality_findings -->|⑂ result.blocked == true| reopen_limit_blocked
    harvest_quality_findings -->|⑂ always| check_phase
    quality_sweep_next -->|⑂ result.needs_fix == true| dispatch_quality_fix
    quality_sweep_next -->|⑂ always| check_phase
    dispatch_test_gate -->|⑂ always| check_phase
    regression_sweep_next -->|⑂ result.common_cause == true| dispatch_env_escalation
    regression_sweep_next -->|⑂ always| check_phase
    dispatch_env_escalation -->|⑂ always| store_env_escalation
    store_env_escalation -->|⑂ always| check_phase
    tc_dispatch_quality_fix(("⟲ $ref:context.dispatch_config.flow"))
    style tc_dispatch_quality_fix fill:#f0e6f6,stroke:#663399
    dispatch_quality_fix -.->|tail-call| tc_dispatch_quality_fix
    tc_idle(("⟲ mission_control_integrated"))
    style tc_idle fill:#f0e6f6,stroke:#663399
    idle -.->|tail-call| tc_idle

    style completed fill:#c8e6c9,stroke:#2d5a27
    style aborted fill:#ffcdd2,stroke:#b71c1c
```

#### mission_control_swarm (v9)
*Deterministic pipeline. Computes the current phase from goal
statuses and dispatches the appropriate work without LLM routing.
Phases: plan → structural sweep → environment → functional sweep → quality gate.*

**Tier:** `project_goal` · **Returns:** `final_status`
**Inputs:** ○ mission_id · ◑ last_result · ◑ last_status · ◑ last_goal_id
**Terminal:** ◆ blocked · ◆ completed · ◆ aborted
**Publishes:** ● mission · ● events · ● gate_failure_reason · ● dispatch_config · ● selected_fix_target · ● quality_results · ● polish_findings · ● experience_summary · ● triaged_findings · ● triage_failure (+8 more)
**Sub-flows:** ↳ quality_gate · ↳ polish_gate · ↳ escalate
**Tail-calls:** ⟲ $ref:context.dispatch_config.flow · ⟲ build_contracts · ⟲ create_content_batch · ⟲ design_and_plan · ⟲ diagnose_batch · ⟲ diagnose_issue · ⟲ file_ops · ⟲ interact · ⟲ mission_control · ⟲ mission_control_swarm · ⟲ project_ops · ⟲ replan · ⟲ survey
**Effects:** ack_events · archive_overflow · ⟶ inference · →𓇴 load mission · →𓇴 read events · ⌘ command · 𓇴→ save mission
**Stats:** 42 steps · ▷ 1 inference · 19 ⑂ rule

**Prompts:**
- **resolve_fix_target** ▷ (): Model selects which file to fix based on diagnosis

```mermaid
flowchart TD
    %% mission_control_swarm v9

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_state["□ load_state ⑂"]
    apply_last_result["□ apply_last_result ⑂"]
    process_events["□ process_events ⑂"]
    check_phase["□ check_phase ⑂"]
    admit_proposals["□ admit_proposals ⑂"]
    admission_blocked(["◆ □ admission_blocked"])
    dispatch_planning[/"⟲ ∅ dispatch_planning"\]
    dispatch_replan[/"⟲ ∅ dispatch_replan"\]
    structural_sweep_next["□ structural_sweep_next ⑂"]
    structural_blocked(["◆ □ structural_blocked"])
    dispatch_batch_create[/"⟲ ∅ dispatch_batch_create"\]
    dispatch_content_batch[/"⟲ ∅ dispatch_content_batch"\]
    dispatch_diagnose_batch[/"⟲ ∅ dispatch_diagnose_batch"\]
    dispatch_structural_create[/"⟲ ∅ dispatch_structural_create"\]
    dispatch_structural_fix[/"⟲ ∅ dispatch_structural_fix"\]
    dispatch_environment_setup[/"⟲ ∅ dispatch_environment_setup"\]
    functional_sweep_next["□ functional_sweep_next ⑂"]
    functional_blocked(["◆ □ functional_blocked"])
    resolve_fix_target{{"▷ resolve_fix_target"}}
    record_unresolved_fix_target[/"⟲ □ record_unresolved_fix_target"\]
    apply_fix_target["□ apply_fix_target ⑂"]
    warning_sweep_next["□ warning_sweep_next ⑂"]
    dispatch_warning_diagnosis[/"⟲ ∅ dispatch_warning_diagnosis"\]
    dispatch_functional_test[/"⟲ ∅ dispatch_functional_test"\]
    dispatch_functional_survey[/"⟲ ∅ dispatch_functional_survey"\]
    dispatch_functional_fix[/"⟲ ∅ dispatch_functional_fix"\]
    dispatch_quality_gate[["↳ dispatch_quality_gate ⑂"]]
    quality_blocked(["◆ □ quality_blocked"])
    mark_quality_verified["□ mark_quality_verified ⑂"]
    dispatch_polish_gate[["↳ dispatch_polish_gate ⑂"]]
    harvest_polish_findings["□ harvest_polish_findings ⑂"]
    harvest_quality_findings["□ harvest_quality_findings ⑂"]
    reopen_limit_blocked(["◆ □ reopen_limit_blocked"])
    quality_sweep_next["□ quality_sweep_next ⑂"]
    dispatch_test_gate["□ dispatch_test_gate ⑂"]
    regression_sweep_next["□ regression_sweep_next ⑂"]
    dispatch_env_escalation[["↳ dispatch_env_escalation ⑂"]]
    store_env_escalation["□ store_env_escalation ⑂"]
    dispatch_quality_fix[/"⟲ ∅ dispatch_quality_fix"\]
    completed(["◆ □ completed"])
    idle[/"⟲ □ idle"\]
    aborted(["◆ □ aborted"])

    style load_state stroke-width:3px,stroke:#2d5a27

    load_state -->|⑂ result.mission.status == 'active'| apply_last_result
    load_state -->|⑂ result.mission.status == 'paused'| idle
    load_state -->|⑂ result.mission.status == 'completed'| completed
    load_state -->|⑂ always| aborted
    apply_last_result -->|⑂ result.events_pending == true| process_events
    apply_last_result -->|⑂ context.mission.pending_directive != ''| check_phase
    apply_last_result -->|⑂ result.needs_plan == true| dispatch_planning
    apply_last_result -->|⑂ always| check_phase
    process_events -->|⑂ result.abort_requested == true| aborted
    process_events -->|⑂ result.pause_requested == true| idle
    process_events -->|⑂ always| check_phase
    check_phase -->|⑂ result.phase == 'admission'| admit_proposals
    check_phase -->|⑂ result.phase == 'replan'| dispatch_replan
    check_phase -->|⑂ result.phase == 'contention'| dispatch_replan
    check_phase -->|⑂ result.phase == 'regression'| regression_sweep_next
    check_phase -->|⑂ result.phase == 'plan'| dispatch_planning
    check_phase -->|⑂ result.phase == 'structural'| structural_sweep_next
    check_phase -->|⑂ result.phase == 'environment'| dispatch_environment_setup
    check_phase -->|⑂ result.phase == 'warning'| warning_sweep_next
    check_phase -->|⑂ result.phase == 'functional'| functional_sweep_next
    check_phase -->|⑂ result.phase == 'quality_fix'| quality_sweep_next
    check_phase -->|⑂ result.phase == 'test_suite'| dispatch_test_gate
    check_phase -->|⑂ result.phase == 'quality'| dispatch_quality_gate
    check_phase -->|⑂ result.phase == 'polish'| dispatch_polish_gate
    check_phase -->|⑂ result.phase == 'complete'| completed
    check_phase -->|⑂ always| dispatch_planning
    admit_proposals -->|⑂ result.unadmitted == true| admission_blocked
    admit_proposals -->|⑂ result.blocked == true| reopen_limit_blocked
    admit_proposals -->|⑂ always| check_phase
    tc_dispatch_planning(("⟲ design_and_plan"))
    style tc_dispatch_planning fill:#f0e6f6,stroke:#663399
    dispatch_planning -.->|tail-call| tc_dispatch_planning
    tc_dispatch_replan(("⟲ replan"))
    style tc_dispatch_replan fill:#f0e6f6,stroke:#663399
    dispatch_replan -.->|tail-call| tc_dispatch_replan
    structural_sweep_next -->|⑂ result.needs_replan == true| dispatch_replan
    structural_sweep_next -->|⑂ result.sweep_complete == true| check_phase
    structural_sweep_next -->|⑂ result.blocked == true| structural_blocked
    structural_sweep_next -->|⑂ result.needs_batch_create == true| dispatch_batch_create
    structural_sweep_next -->|⑂ result.needs_content_batch == true| dispatch_content_batch
    structural_sweep_next -->|⑂ result.needs_diagnose_batch == true| dispatch_diagnose_batch
    structural_sweep_next -->|⑂ result.needs_create == true| dispatch_structural_create
    structural_sweep_next -->|⑂ result.needs_fix == true| dispatch_structural_fix
    structural_sweep_next -->|⑂ always| check_phase
    tc_dispatch_batch_create(("⟲ build_contracts"))
    style tc_dispatch_batch_create fill:#f0e6f6,stroke:#663399
    dispatch_batch_create -.->|tail-call| tc_dispatch_batch_create
    tc_dispatch_content_batch(("⟲ create_content_batch"))
    style tc_dispatch_content_batch fill:#f0e6f6,stroke:#663399
    dispatch_content_batch -.->|tail-call| tc_dispatch_content_batch
    tc_dispatch_diagnose_batch(("⟲ diagnose_batch"))
    style tc_dispatch_diagnose_batch fill:#f0e6f6,stroke:#663399
    dispatch_diagnose_batch -.->|tail-call| tc_dispatch_diagnose_batch
    tc_dispatch_structural_create(("⟲ file_ops"))
    style tc_dispatch_structural_create fill:#f0e6f6,stroke:#663399
    dispatch_structural_create -.->|tail-call| tc_dispatch_structural_create
    tc_dispatch_structural_fix(("⟲ $ref:context.dispatch_config.flow"))
    style tc_dispatch_structural_fix fill:#f0e6f6,stroke:#663399
    dispatch_structural_fix -.->|tail-call| tc_dispatch_structural_fix
    tc_dispatch_environment_setup(("⟲ project_ops"))
    style tc_dispatch_environment_setup fill:#f0e6f6,stroke:#663399
    dispatch_environment_setup -.->|tail-call| tc_dispatch_environment_setup
    functional_sweep_next -->|⑂ result.sweep_complete == true| check_phase
    functional_sweep_next -->|⑂ result.blocked == true| functional_blocked
    functional_sweep_next -->|⑂ result.needs_survey == true| dispatch_functional_survey
    functional_sweep_next -->|⑂ result.needs_test == true| dispatch_functional_test
    functional_sweep_next -->|⑂ result.needs_fix == true| dispatch_functional_fix
    functional_sweep_next -->|⑂ result.needs_target_resolution == true| resolve_fix_target
    functional_sweep_next -->|⑂ always| check_phase
    tc_record_unresolved_fix_target(("⟲ mission_control"))
    style tc_record_unresolved_fix_target fill:#f0e6f6,stroke:#663399
    record_unresolved_fix_target -.->|tail-call| tc_record_unresolved_fix_target
    apply_fix_target -->|⑂ result.target_applied == true| dispatch_functional_fix
    apply_fix_target -->|⑂ always| check_phase
    warning_sweep_next -->|⑂ result.needs_diagnosis == true| dispatch_warning_diagnosis
    warning_sweep_next -->|⑂ always| check_phase
    tc_dispatch_warning_diagnosis(("⟲ diagnose_issue"))
    style tc_dispatch_warning_diagnosis fill:#f0e6f6,stroke:#663399
    dispatch_warning_diagnosis -.->|tail-call| tc_dispatch_warning_diagnosis
    tc_dispatch_functional_test(("⟲ interact"))
    style tc_dispatch_functional_test fill:#f0e6f6,stroke:#663399
    dispatch_functional_test -.->|tail-call| tc_dispatch_functional_test
    tc_dispatch_functional_survey(("⟲ survey"))
    style tc_dispatch_functional_survey fill:#f0e6f6,stroke:#663399
    dispatch_functional_survey -.->|tail-call| tc_dispatch_functional_survey
    tc_dispatch_functional_fix(("⟲ $ref:context.dispatch_config.flow"))
    style tc_dispatch_functional_fix fill:#f0e6f6,stroke:#663399
    dispatch_functional_fix -.->|tail-call| tc_dispatch_functional_fix
    dispatch_quality_gate -->|⑂ result.status == 'success'| mark_quality_verified
    dispatch_quality_gate -->|⑂ result.status == 'blocked'| quality_blocked
    dispatch_quality_gate -->|⑂ always| harvest_quality_findings
    mark_quality_verified -->|⑂ always| check_phase
    dispatch_polish_gate -->|⑂ always| harvest_polish_findings
    harvest_polish_findings -->|⑂ always| check_phase
    harvest_quality_findings -->|⑂ result.done == true| completed
    harvest_quality_findings -->|⑂ result.blocked == true| reopen_limit_blocked
    harvest_quality_findings -->|⑂ always| check_phase
    quality_sweep_next -->|⑂ result.needs_fix == true| dispatch_quality_fix
    quality_sweep_next -->|⑂ always| check_phase
    dispatch_test_gate -->|⑂ always| check_phase
    regression_sweep_next -->|⑂ result.common_cause == true| dispatch_env_escalation
    regression_sweep_next -->|⑂ always| check_phase
    dispatch_env_escalation -->|⑂ always| store_env_escalation
    store_env_escalation -->|⑂ always| check_phase
    tc_dispatch_quality_fix(("⟲ $ref:context.dispatch_config.flow"))
    style tc_dispatch_quality_fix fill:#f0e6f6,stroke:#663399
    dispatch_quality_fix -.->|tail-call| tc_dispatch_quality_fix
    tc_idle(("⟲ mission_control_swarm"))
    style tc_idle fill:#f0e6f6,stroke:#663399
    idle -.->|tail-call| tc_idle

    style completed fill:#c8e6c9,stroke:#2d5a27
    style aborted fill:#ffcdd2,stroke:#b71c1c
```

#### ops_control (v1)
*Ops pipeline controller. Derives one task goal from the objective,
then drives run_session work cycles (which derive the grounded
definition-of-done) and judges completion against the done-checks
until the task is complete.*

**Tier:** `project_goal` · **Returns:** `final_status`
**Inputs:** ○ mission_id · ◑ last_result · ◑ last_status · ◑ last_goal_id
**Terminal:** ◆ completed · ◆ aborted
**Publishes:** ● mission · ● events
**Tail-calls:** ⟲ ops_control · ⟲ ops_task
**Effects:** ack_events · archive_overflow · →𓇴 load mission · →𓇴 read events · ⌘ command · 𓇴→ save mission
**Stats:** 9 steps · 5 ⑂ rule

```mermaid
flowchart TD
    %% ops_control v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_state["□ load_state ⑂"]
    apply_last_result["□ apply_last_result ⑂"]
    process_events["□ process_events ⑂"]
    bootstrap_goals["□ bootstrap_goals ⑂"]
    check_phase["□ check_phase ⑂"]
    dispatch_task[/"⟲ ∅ dispatch_task"\]
    completed(["◆ □ completed"])
    idle[/"⟲ □ idle"\]
    aborted(["◆ □ aborted"])

    style load_state stroke-width:3px,stroke:#2d5a27

    load_state -->|⑂ result.mission.status == 'active'| apply_last_result
    load_state -->|⑂ result.mission.status == 'paused'| idle
    load_state -->|⑂ result.mission.status == 'completed'| completed
    load_state -->|⑂ always| aborted
    apply_last_result -->|⑂ result.events_pending == true| process_events
    apply_last_result -->|⑂ always| bootstrap_goals
    process_events -->|⑂ result.abort_requested == true| aborted
    process_events -->|⑂ result.pause_requested == true| idle
    process_events -->|⑂ always| bootstrap_goals
    bootstrap_goals -->|⑂ result.goals_ready == true| check_phase
    bootstrap_goals -->|⑂ always| completed
    check_phase -->|⑂ result.phase == 'task_exec'| dispatch_task
    check_phase -->|⑂ result.phase == 'complete'| completed
    check_phase -->|⑂ always| completed
    tc_dispatch_task(("⟲ ops_task"))
    style tc_dispatch_task fill:#f0e6f6,stroke:#663399
    dispatch_task -.->|tail-call| tc_dispatch_task
    tc_idle(("⟲ ops_control"))
    style tc_idle fill:#f0e6f6,stroke:#663399
    idle -.->|tail-call| tc_idle

    style completed fill:#c8e6c9,stroke:#2d5a27
    style aborted fill:#ffcdd2,stroke:#b71c1c
```

#### ops_task (v1)
*One ops work cycle: accomplish-charter → run_session → completion
checks → judge → complete or loop-with-feedback.*

**Tier:** `project_goal` · **Returns:** `task_done`
**Inputs:** ○ mission_id · ○ working_directory
**Publishes:** ● mission · ● project_manifest · ● search_queries · ● raw_search_results · ● inference_response · ● setup_results · ● terminal_output · ● inference_session_id · ● validation_results · ● sanity_artifact_excerpt (+2 more)
**Sub-flows:** ↳ run_session
**Tail-calls:** ⟲ ops_control
**Effects:** end_inference_session · file_exists · ⟶ inference · 𓉗 list dir · →𓇴 load mission · mcp_connect · →𓇴 read events · 𓉗 file read · ⌘ command · 𓇴→ save mission · 𓉗 file write
**Stats:** 31 steps · ▷ 8 inference · 29 ⑂ rule

**Prompts:**
- **plan_provision** ▷ (t*0.2): Plan setup/install commands the task's environment needs
  Injects: {← context.task_spec}, {← context.workspace_ledger}, {← context.feedback_block}
- **plan_charter** ▷ (t*0.4): Write an accomplish-charter for the terminal session
  Injects: {← context.task_spec}, {← context.workspace_context}, {← context.search_findings_block}, {← context.workspace_ledger}, {← context.feedback_block} (+1 more)
- **reground_criteria** ▷ (t*0.1): Derive the definition-of-done grounded in the explored workspace
  Injects: {← context.task_spec}, {← context.working_directory}, {← context.workspace_context}, {← context.session_tail}
- **reground_output_format** ▷ (t*0.1): Re-derive the output-format spec grounded in the scanned workspace
  Injects: {← context.task_spec}, {← context.working_directory}, {← context.workspace_context}, {← context.session_tail}
- **sanity_plausibility** ▷ (t*0.1): Judge whether the produced answer is plausible (type/magnitude)
  Injects: {← context.task_spec}, {← context.sanity_artifact_excerpt}
- **probe_generate** ▷ (t*0.2): Generate a property-based differential test for the candidate
  Injects: {← context.task_spec}
- **judge_step** ▷ (t*0.1): Judge whether the task is complete
  Injects: {← context.task_spec}, {← context.validation_summary}, {← context.session_tail}
- **verify_completion** ▷ (t*0.1): Confirm genuine completion from the fresh re-probe
  Injects: {← context.task_spec}, {← context.vbh_transcript}

```mermaid
flowchart TD
    %% ops_task v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_state["□ load_state ⑂"]
    gather_context["□ gather_context ⑂"]
    exa_probe_gate["□ exa_probe_gate ⑂"]
    exa_search["□ exa_search ⑂"]
    store_search_findings["□ store_search_findings ⑂"]
    plan_provision{{"▷ plan_provision ⑂"}}
    run_provision["□ run_provision ⑂"]
    plan_charter{{"▷ plan_charter ⑂"}}
    run_terminal[["↳ run_terminal ⑂"]]
    gate_reground_criteria["□ gate_reground_criteria ⑂"]
    reground_criteria{{"▷ reground_criteria ⑂"}}
    store_reground_criteria["□ store_reground_criteria ⑂"]
    run_checks["□ run_checks ⑂"]
    gate_reground["□ gate_reground ⑂"]
    reground_output_format{{"▷ reground_output_format ⑂"}}
    store_reground_format["□ store_reground_format ⑂"]
    artifact_oracle["□ artifact_oracle ⑂"]
    sanity_plausibility{{"▷ sanity_plausibility ⑂"}}
    record_sanity["□ record_sanity ⑂"]
    probe_gate["□ probe_gate ⑂"]
    probe_generate{{"▷ probe_generate ⑂"}}
    probe_run["□ probe_run ⑂"]
    judge_step{{"▷ judge_step ⑂"}}
    reprobe_completion["□ reprobe_completion ⑂"]
    verify_completion{{"▷ verify_completion ⑂"}}
    record_completion_verify["□ record_completion_verify ⑂"]
    decide["□ decide ⑂"]
    end_session_success["□ end_session_success ⑂"]
    end_session_loop["□ end_session_loop ⑂"]
    return_success[/"⟲ ∅ return_success"\]
    return_loop[/"⟲ ∅ return_loop"\]

    style load_state stroke-width:3px,stroke:#2d5a27

    load_state -->|⑂ result.mission.status == 'active'| gather_context
    load_state -->|⑂ always| return_loop
    gather_context -->|⑂ always| exa_probe_gate
    exa_probe_gate -->|⑂ result.should_search == true| exa_search
    exa_probe_gate -->|⑂ always| plan_provision
    exa_search -->|⑂ always| store_search_findings
    store_search_findings -->|⑂ always| plan_provision
    plan_provision -->|⑂ result.tokens_generated › 0| run_provision
    plan_provision -->|⑂ always| plan_charter
    run_provision -->|⑂ always| plan_charter
    plan_charter -->|⑂ result.tokens_generated › 0| run_terminal
    plan_charter -->|⑂ always| return_loop
    run_terminal -->|⑂ always| gate_reground_criteria
    gate_reground_criteria -->|⑂ result.needs_reground == true| reground_criteria
    gate_reground_criteria -->|⑂ always| run_checks
    reground_criteria -->|⑂ result.tokens_generated › 0| store_reground_criteria
    reground_criteria -->|⑂ always| run_checks
    store_reground_criteria -->|⑂ always| run_checks
    run_checks -->|⑂ always| gate_reground
    gate_reground -->|⑂ result.needs_reground == true| reground_output_format
    gate_reground -->|⑂ always| artifact_oracle
    reground_output_format -->|⑂ result.tokens_generated › 0| store_reground_format
    reground_output_format -->|⑂ always| artifact_oracle
    store_reground_format -->|⑂ always| artifact_oracle
    artifact_oracle -->|⑂ result.check_plausibility == true| sanity_plausibility
    artifact_oracle -->|⑂ always| probe_gate
    sanity_plausibility -->|⑂ always| record_sanity
    record_sanity -->|⑂ always| probe_gate
    probe_gate -->|⑂ result.run_probe == true| probe_generate
    probe_gate -->|⑂ always| judge_step
    probe_generate -->|⑂ result.tokens_generated › 0| probe_run
    probe_generate -->|⑂ always| judge_step
    probe_run -->|⑂ always| judge_step
    judge_step -->|⑂ always| reprobe_completion
    reprobe_completion -->|⑂ result.do_verify == true| verify_completion
    reprobe_completion -->|⑂ always| decide
    verify_completion -->|⑂ always| record_completion_verify
    record_completion_verify -->|⑂ always| decide
    decide -->|⑂ result.task_done == true| end_session_success
    decide -->|⑂ always| end_session_loop
    end_session_success -->|⑂ always| return_success
    end_session_loop -->|⑂ always| return_loop
    tc_return_success(("⟲ ops_control"))
    style tc_return_success fill:#f0e6f6,stroke:#663399
    return_success -.->|tail-call| tc_return_success
    tc_return_loop(("⟲ ops_control"))
    style tc_return_loop fill:#f0e6f6,stroke:#663399
    return_loop -.->|tail-call| tc_return_loop

```

#### research_control_v3 (v1)
*Flat scraper controller: supervises milestones and the intake lanes
every cycle; completes through the research gate once every corpus
milestone is met and nothing is owed downstream.*

**Tier:** `project_goal` · **Returns:** `final_status`
**Inputs:** ○ mission_id · ◑ last_result · ◑ last_status · ◑ last_goal_id
**Terminal:** ◆ blocked · ◆ completed · ◆ aborted
**Publishes:** ● mission · ● events · ● gate_results · ● subflow_error · ● gate_failure_reason
**Sub-flows:** ↳ research_gate
**Tail-calls:** ⟲ plan_research · ⟲ research_control_v3
**Effects:** ack_events · archive_overflow · →𓇴 load mission · push_note · →𓇴 read events · ⌘ command · 𓇴→ save mission
**Stats:** 13 steps · 7 ⑂ rule

```mermaid
flowchart TD
    %% research_control_v3 v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_state["□ load_state ⑂"]
    apply_last_result["□ apply_last_result ⑂"]
    process_events["□ process_events ⑂"]
    check_phase["□ check_phase ⑂"]
    dispatch_planning[/"⟲ ∅ dispatch_planning"\]
    supervise["□ supervise ⑂"]
    await_lanes[/"⟲ ∅ await_lanes"\]
    dispatch_research_gate[["↳ dispatch_research_gate ⑂"]]
    harvest_findings["□ harvest_findings ⑂"]
    gate_blocked(["◆ □ gate_blocked"])
    completed(["◆ □ completed"])
    idle[/"⟲ □ idle"\]
    aborted(["◆ □ aborted"])

    style load_state stroke-width:3px,stroke:#2d5a27

    load_state -->|⑂ result.mission.status == 'active'| apply_last_result
    load_state -->|⑂ result.mission.status == 'paused'| idle
    load_state -->|⑂ result.mission.status == 'completed'| completed
    load_state -->|⑂ always| aborted
    apply_last_result -->|⑂ result.events_pending == true| process_events
    apply_last_result -->|⑂ result.needs_plan == true| dispatch_planning
    apply_last_result -->|⑂ always| check_phase
    process_events -->|⑂ result.abort_requested == true| aborted
    process_events -->|⑂ result.pause_requested == true| idle
    process_events -->|⑂ always| check_phase
    check_phase -->|⑂ result.phase == 'plan'| dispatch_planning
    check_phase -->|⑂ result.phase == 'supervise'| supervise
    check_phase -->|⑂ always| supervise
    tc_dispatch_planning(("⟲ plan_research"))
    style tc_dispatch_planning fill:#f0e6f6,stroke:#663399
    dispatch_planning -.->|tail-call| tc_dispatch_planning
    supervise -->|⑂ result.admitted == true| dispatch_research_gate
    supervise -->|⑂ always| await_lanes
    tc_await_lanes(("⟲ research_control_v3"))
    style tc_await_lanes fill:#f0e6f6,stroke:#663399
    await_lanes -.->|tail-call| tc_await_lanes
    dispatch_research_gate -->|⑂ result.status == 'success'| completed
    dispatch_research_gate -->|⑂ context.get⟮'gate_results'⟯ == None| gate_blocked
    dispatch_research_gate -->|⑂ always| harvest_findings
    harvest_findings -->|⑂ result.harvested == true| await_lanes
    harvest_findings -->|⑂ always| gate_blocked
    tc_idle(("⟲ research_control_v3"))
    style tc_idle fill:#f0e6f6,stroke:#663399
    idle -.->|tail-call| tc_idle

    style completed fill:#c8e6c9,stroke:#2d5a27
    style aborted fill:#ffcdd2,stroke:#b71c1c
```

#### synth_control (v1)
*Round-driven controller for the synthetic-corpus template bank.
Each round asks the text model(s) for placeholder templates in the
cells with the largest deficits, gates them deterministically, and
appends the survivors to the bank; loops until the bank is complete.*

**Tier:** `project_goal` · **Returns:** `final_status`, `synth_summary`
**Inputs:** ○ mission_id
**Terminal:** ◆ completed · ◆ aborted
**Publishes:** ● mission · ● events · ● synth_units · ● synth_summary
**Tail-calls:** ⟲ synth_control
**Effects:** ack_events · archive_overflow · →𓇴 load mission · →𓇴 read events · 𓇴→ save mission
**Stats:** 9 steps · 5 ⑂ rule

```mermaid
flowchart TD
    %% synth_control v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_state["□ load_state ⑂"]
    process_events["□ process_events ⑂"]
    plan_round["□ plan_round ⑂"]
    generate_round["□ generate_round ⑂"]
    check_done["□ check_done ⑂"]
    next_round[/"⟲ ∅ next_round"\]
    completed(["◆ □ completed"])
    idle[/"⟲ □ idle"\]
    aborted(["◆ □ aborted"])

    style load_state stroke-width:3px,stroke:#2d5a27

    load_state -->|⑂ result.mission.status == 'active'| process_events
    load_state -->|⑂ result.mission.status == 'paused'| idle
    load_state -->|⑂ result.mission.status == 'completed'| completed
    load_state -->|⑂ always| aborted
    process_events -->|⑂ result.abort_requested == true| aborted
    process_events -->|⑂ result.pause_requested == true| idle
    process_events -->|⑂ always| plan_round
    plan_round -->|⑂ result.units_ready == true| generate_round
    plan_round -->|⑂ result.bank_complete == true| completed
    plan_round -->|⑂ always| idle
    generate_round -->|⑂ always| check_done
    check_done -->|⑂ result.done == true| completed
    check_done -->|⑂ result.paused == true| idle
    check_done -->|⑂ always| next_round
    tc_next_round(("⟲ synth_control"))
    style tc_next_round fill:#f0e6f6,stroke:#663399
    next_round -.->|tail-call| tc_next_round
    tc_idle(("⟲ synth_control"))
    style tc_idle fill:#f0e6f6,stroke:#663399
    idle -.->|tail-call| tc_idle

    style completed fill:#c8e6c9,stroke:#2d5a27
    style aborted fill:#ffcdd2,stroke:#b71c1c
```

### Flow-Directive Flows

#### build_contracts (v1)
*Contract-driven parallel structural creation: author per-module
symbol contracts, gate-review them, fan out one worker per top-level
symbol concurrently, assemble files via sentinel splice, gate the
results, and book the batch to mission_control_swarm.*

**Tier:** `flow_directive` · **Returns:** `files_changed`, `batch_manifest`, `directive_report`
**Inputs:** ○ mission_id · ○ goal_id · ○ working_directory · ○ flow_directive
**Terminal:** ◆ failed
**Publishes:** ● mission · ● events · ● inference_response · ● data_registry · ● contract_set · ● contract_feedback · ● contract_revision · ● swarm_token_base · ● batch_manifest · ● files_changed (+5 more)
**Sub-flows:** ↳ set_env
**Tail-calls:** ⟲ mission_control
**Effects:** ⟶ inference · →𓇴 load mission · →𓇴 read events · 𓉗 file read · ⌘ command · 𓇴→ save mission
**Stats:** 18 steps · ▷ 3 inference · 12 ⑂ rule

**Prompts:**
- **author_data_registry** ▷ (): Coin one canonical entity-id namespace across the data files
- **author_contracts** ▷ (): Author per-module symbol contracts (typed stubs + DbC docstrings + doctests)
- **review_contracts** ▷ (): Fresh-context cohesion review of the contract set

```mermaid
flowchart TD
    %% build_contracts v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_state["□ load_state ⑂"]
    no_mission(["◆ □ no_mission"])
    author_data_registry{{"▷ author_data_registry"}}
    store_data_registry["□ store_data_registry ⑂"]
    author_contracts{{"▷ author_contracts"}}
    parse_contracts["□ parse_contracts ⑂"]
    review_contracts{{"▷ review_contracts"}}
    apply_review["□ apply_review ⑂"]
    fan_out_workers["□ fan_out_workers ⑂"]
    assemble_files["□ assemble_files ⑂"]
    lookup_env["□ lookup_env ⑂"]
    run_set_env[["↳ run_set_env ⑂"]]
    run_batch_checks["□ run_batch_checks ⑂"]
    run_doctests["□ run_doctests ⑂"]
    run_type_check["□ run_type_check ⑂"]
    apply_results["□ apply_results ⑂"]
    report_success[/"⟲ ∅ report_success"\]
    report_failed[/"⟲ ∅ report_failed"\]

    style load_state stroke-width:3px,stroke:#2d5a27

    load_state -->|⑂ result.mission == None| no_mission
    load_state -->|⑂ context.mission.architecture != None and len⟮context.mission.architecture.data_shapes or ⟦⟧⟯ ›= 2| author_data_registry
    load_state -->|⑂ always| author_contracts
    store_data_registry -->|⑂ always| author_contracts
    parse_contracts -->|⑂ result.no_files == true| apply_results
    parse_contracts -->|⑂ result.parse_ok == true| review_contracts
    parse_contracts -->|⑂ result.revisions_left › 0| author_contracts
    parse_contracts -->|⑂ always| review_contracts
    apply_review -->|⑂ result.revise == true| author_contracts
    apply_review -->|⑂ always| fan_out_workers
    fan_out_workers -->|⑂ result.any_ok == true| assemble_files
    fan_out_workers -->|⑂ always| apply_results
    assemble_files -->|⑂ result.files_written › 0| lookup_env
    assemble_files -->|⑂ always| apply_results
    lookup_env -->|⑂ result.env_found == true| run_batch_checks
    lookup_env -->|⑂ result.is_data_file == true| run_batch_checks
    lookup_env -->|⑂ result.skip_validation == true| run_batch_checks
    lookup_env -->|⑂ always| run_set_env
    run_set_env -->|⑂ result.status == 'success' and meta.attempt ‹= 1| lookup_env
    run_set_env -->|⑂ always| run_batch_checks
    run_batch_checks -->|⑂ always| run_doctests
    run_doctests -->|⑂ always| run_type_check
    run_type_check -->|⑂ always| apply_results
    apply_results -->|⑂ result.wrote_any == true| report_success
    apply_results -->|⑂ always| report_failed
    tc_report_success(("⟲ mission_control"))
    style tc_report_success fill:#f0e6f6,stroke:#663399
    report_success -.->|tail-call| tc_report_success
    tc_report_failed(("⟲ mission_control"))
    style tc_report_failed fill:#f0e6f6,stroke:#663399
    report_failed -.->|tail-call| tc_report_failed

    style no_mission fill:#ffcdd2,stroke:#b71c1c
```

#### build_structure (v1)
*One-shot batch creation of all architecture files. Generates the
whole project in shared context, slices per-file, gates each file
deterministically, completes passing structural goals, and chains
into project_ops on success (declare artifacts + verify env while
the files are freshly written); failure returns to mission_control.*

**Tier:** `flow_directive` · **Returns:** `files_changed`, `batch_manifest`, `directive_report`
**Inputs:** ○ mission_id · ○ goal_id · ○ working_directory · ○ flow_directive
**Terminal:** ◆ failed
**Publishes:** ● mission · ● events · ● inference_response · ● batch_manifest · ● files_changed · ● primary_code_file · ● batch_check_results · ● directive_report
**Sub-flows:** ↳ set_env
**Tail-calls:** ⟲ mission_control · ⟲ project_ops
**Effects:** fetch_runaway_capture · ⟶ inference · →𓇴 load mission · →𓇴 read events · 𓉗 file read · 𓇴→ save mission
**Stats:** 11 steps · ▷ 1 inference · 7 ⑂ rule

**Prompts:**
- **generate_all_files** ▷ (): Generate every architecture file in one completion

```mermaid
flowchart TD
    %% build_structure v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_state["□ load_state ⑂"]
    no_mission(["◆ □ no_mission"])
    generate_all_files{{"▷ generate_all_files"}}
    slice_and_write["□ slice_and_write ⑂"]
    lookup_env["□ lookup_env ⑂"]
    run_set_env[["↳ run_set_env ⑂"]]
    run_batch_checks["□ run_batch_checks ⑂"]
    run_type_check["□ run_type_check ⑂"]
    apply_results["□ apply_results ⑂"]
    report_success[/"⟲ ∅ report_success"\]
    report_failed[/"⟲ ∅ report_failed"\]

    style load_state stroke-width:3px,stroke:#2d5a27

    load_state -->|⑂ result.mission == None| no_mission
    load_state -->|⑂ always| generate_all_files
    slice_and_write -->|⑂ result.retry_batch == true and meta.attempt ‹ 3| generate_all_files
    slice_and_write -->|⑂ result.files_written › 0| lookup_env
    slice_and_write -->|⑂ always| apply_results
    lookup_env -->|⑂ result.env_found == true| run_batch_checks
    lookup_env -->|⑂ result.is_data_file == true| run_batch_checks
    lookup_env -->|⑂ result.skip_validation == true| run_batch_checks
    lookup_env -->|⑂ always| run_set_env
    run_set_env -->|⑂ result.status == 'success' and meta.attempt ‹= 1| lookup_env
    run_set_env -->|⑂ always| run_batch_checks
    run_batch_checks -->|⑂ always| run_type_check
    run_type_check -->|⑂ always| apply_results
    apply_results -->|⑂ result.wrote_any == true| report_success
    apply_results -->|⑂ always| report_failed
    tc_report_success(("⟲ project_ops"))
    style tc_report_success fill:#f0e6f6,stroke:#663399
    report_success -.->|tail-call| tc_report_success
    tc_report_failed(("⟲ mission_control"))
    style tc_report_failed fill:#f0e6f6,stroke:#663399
    report_failed -.->|tail-call| tc_report_failed

    style no_mission fill:#ffcdd2,stroke:#b71c1c
```

#### build_structure_contracted (v1)
*Author per-module contracts (typed stubs + DbC docstrings + doctests +
entity-id registry), then generate the whole project in ONE completion
that implements those contracts — no worker fan-out. Slices per-file,
gates each file, completes passing structural goals, returns a batch
summary to mission_control_contracted.*

**Tier:** `flow_directive` · **Returns:** `files_changed`, `batch_manifest`, `directive_report`
**Inputs:** ○ mission_id · ○ goal_id · ○ working_directory · ○ flow_directive
**Terminal:** ◆ failed
**Publishes:** ● mission · ● events · ● inference_response · ● data_registry · ● contract_set · ● contract_feedback · ● contract_revision · ● swarm_token_base · ● batch_manifest · ● files_changed (+3 more)
**Sub-flows:** ↳ set_env
**Tail-calls:** ⟲ mission_control
**Effects:** fetch_runaway_capture · ⟶ inference · →𓇴 load mission · →𓇴 read events · 𓉗 file read · 𓇴→ save mission
**Stats:** 15 steps · ▷ 3 inference · 9 ⑂ rule

**Prompts:**
- **author_data_registry** ▷ (): Coin one canonical entity-id namespace across the data files
- **author_contracts** ▷ (): Author per-module symbol contracts (typed stubs + DbC docstrings + doctests)
- **generate_all_files** ▷ (): Generate every file in one completion, implementing the authored contracts

```mermaid
flowchart TD
    %% build_structure_contracted v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_state["□ load_state ⑂"]
    no_mission(["◆ □ no_mission"])
    author_data_registry{{"▷ author_data_registry"}}
    store_data_registry["□ store_data_registry ⑂"]
    author_contracts{{"▷ author_contracts"}}
    parse_contracts["□ parse_contracts ⑂"]
    generate_all_files{{"▷ generate_all_files"}}
    slice_and_write["□ slice_and_write ⑂"]
    lookup_env["□ lookup_env ⑂"]
    run_set_env[["↳ run_set_env ⑂"]]
    run_batch_checks["□ run_batch_checks ⑂"]
    run_type_check["□ run_type_check ⑂"]
    apply_results["□ apply_results ⑂"]
    report_success[/"⟲ ∅ report_success"\]
    report_failed[/"⟲ ∅ report_failed"\]

    style load_state stroke-width:3px,stroke:#2d5a27

    load_state -->|⑂ result.mission == None| no_mission
    load_state -->|⑂ context.mission.architecture != None and len⟮context.mission.architecture.data_shapes or ⟦⟧⟯ ›= 2| author_data_registry
    load_state -->|⑂ always| author_contracts
    store_data_registry -->|⑂ always| author_contracts
    parse_contracts -->|⑂ result.no_files == true| apply_results
    parse_contracts -->|⑂ result.parse_ok == true| generate_all_files
    parse_contracts -->|⑂ result.revisions_left › 0| author_contracts
    parse_contracts -->|⑂ always| generate_all_files
    slice_and_write -->|⑂ result.files_written › 0| lookup_env
    slice_and_write -->|⑂ always| apply_results
    lookup_env -->|⑂ result.env_found == true| run_batch_checks
    lookup_env -->|⑂ result.is_data_file == true| run_batch_checks
    lookup_env -->|⑂ result.skip_validation == true| run_batch_checks
    lookup_env -->|⑂ always| run_set_env
    run_set_env -->|⑂ result.status == 'success' and meta.attempt ‹= 1| lookup_env
    run_set_env -->|⑂ always| run_batch_checks
    run_batch_checks -->|⑂ always| run_type_check
    run_type_check -->|⑂ always| apply_results
    apply_results -->|⑂ result.wrote_any == true| report_success
    apply_results -->|⑂ always| report_failed
    tc_report_success(("⟲ mission_control"))
    style tc_report_success fill:#f0e6f6,stroke:#663399
    report_success -.->|tail-call| tc_report_success
    tc_report_failed(("⟲ mission_control"))
    style tc_report_failed fill:#f0e6f6,stroke:#663399
    report_failed -.->|tail-call| tc_report_failed

    style no_mission fill:#ffcdd2,stroke:#b71c1c
```

#### build_structure_integrated (v1)
*Contract-driven parallel structural creation with a single seam-owning
integrator: author per-module symbol contracts, gate-review them, fan out
one worker per top-level symbol concurrently, assemble files via sentinel
splice, then reconcile the whole assembled package in one integrator
completion, gate the reconciled result, and book the batch.*

**Tier:** `flow_directive` · **Returns:** `files_changed`, `batch_manifest`, `directive_report`
**Inputs:** ○ mission_id · ○ goal_id · ○ working_directory · ○ flow_directive
**Terminal:** ◆ failed
**Publishes:** ● mission · ● events · ● inference_response · ● data_registry · ● contract_set · ● contract_feedback · ● contract_revision · ● swarm_token_base · ● batch_manifest · ● files_changed (+5 more)
**Sub-flows:** ↳ set_env
**Tail-calls:** ⟲ mission_control
**Effects:** fetch_runaway_capture · ⟶ inference · →𓇴 load mission · →𓇴 read events · 𓉗 file read · ⌘ command · 𓇴→ save mission
**Stats:** 20 steps · ▷ 4 inference · 13 ⑂ rule

**Prompts:**
- **author_data_registry** ▷ (): Coin one canonical entity-id namespace across the data files
- **author_contracts** ▷ (): Author per-module symbol contracts (typed stubs + DbC docstrings + doctests)
- **review_contracts** ▷ (): Fresh-context cohesion review of the contract set
- **reconcile_integration** ▷ (): Single integrator reconciles cross-file coherence over the assembled package

```mermaid
flowchart TD
    %% build_structure_integrated v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_state["□ load_state ⑂"]
    no_mission(["◆ □ no_mission"])
    author_data_registry{{"▷ author_data_registry"}}
    store_data_registry["□ store_data_registry ⑂"]
    author_contracts{{"▷ author_contracts"}}
    parse_contracts["□ parse_contracts ⑂"]
    review_contracts{{"▷ review_contracts"}}
    apply_review["□ apply_review ⑂"]
    fan_out_workers["□ fan_out_workers ⑂"]
    assemble_files["□ assemble_files ⑂"]
    reconcile_integration{{"▷ reconcile_integration"}}
    slice_and_write["□ slice_and_write ⑂"]
    lookup_env["□ lookup_env ⑂"]
    run_set_env[["↳ run_set_env ⑂"]]
    run_batch_checks["□ run_batch_checks ⑂"]
    run_doctests["□ run_doctests ⑂"]
    run_type_check["□ run_type_check ⑂"]
    apply_results["□ apply_results ⑂"]
    report_success[/"⟲ ∅ report_success"\]
    report_failed[/"⟲ ∅ report_failed"\]

    style load_state stroke-width:3px,stroke:#2d5a27

    load_state -->|⑂ result.mission == None| no_mission
    load_state -->|⑂ context.mission.architecture != None and len⟮context.mission.architecture.data_shapes or ⟦⟧⟯ ›= 2| author_data_registry
    load_state -->|⑂ always| author_contracts
    store_data_registry -->|⑂ always| author_contracts
    parse_contracts -->|⑂ result.no_files == true| apply_results
    parse_contracts -->|⑂ result.parse_ok == true| review_contracts
    parse_contracts -->|⑂ result.revisions_left › 0| author_contracts
    parse_contracts -->|⑂ always| review_contracts
    apply_review -->|⑂ result.revise == true| author_contracts
    apply_review -->|⑂ always| fan_out_workers
    fan_out_workers -->|⑂ result.any_ok == true| assemble_files
    fan_out_workers -->|⑂ always| apply_results
    assemble_files -->|⑂ result.files_written › 0| reconcile_integration
    assemble_files -->|⑂ always| apply_results
    slice_and_write -->|⑂ result.files_written › 0| lookup_env
    slice_and_write -->|⑂ always| apply_results
    lookup_env -->|⑂ result.env_found == true| run_batch_checks
    lookup_env -->|⑂ result.is_data_file == true| run_batch_checks
    lookup_env -->|⑂ result.skip_validation == true| run_batch_checks
    lookup_env -->|⑂ always| run_set_env
    run_set_env -->|⑂ result.status == 'success' and meta.attempt ‹= 1| lookup_env
    run_set_env -->|⑂ always| run_batch_checks
    run_batch_checks -->|⑂ always| run_doctests
    run_doctests -->|⑂ always| run_type_check
    run_type_check -->|⑂ always| apply_results
    apply_results -->|⑂ result.wrote_any == true| report_success
    apply_results -->|⑂ always| report_failed
    tc_report_success(("⟲ mission_control"))
    style tc_report_success fill:#f0e6f6,stroke:#663399
    report_success -.->|tail-call| tc_report_success
    tc_report_failed(("⟲ mission_control"))
    style tc_report_failed fill:#f0e6f6,stroke:#663399
    report_failed -.->|tail-call| tc_report_failed

    style no_mission fill:#ffcdd2,stroke:#b71c1c
```

#### build_structure_session (v1)
*Session structural creation. Opens one inference session seeded with
the architecture blueprint, writes each declared file in its own turn
in creation order, checks every file against the contracts and against
what the earlier files declared, repairs in-session on a violation,
and chains into project_ops on success.*

**Tier:** `flow_directive` · **Returns:** `files_changed`, `directive_report`
**Inputs:** ○ mission_id · ○ goal_id · ○ working_directory · ○ flow_directive
**Terminal:** ◆ failed
**Publishes:** ● mission · ● events · ● structural_session_id · ● inference_session_id · ● session_files_written · ● files_changed · ● pending_files · ● batch_manifest · ● current_file · ● binding_vocabulary (+6 more)
**Tail-calls:** ⟲ mission_control · ⟲ project_ops
**Effects:** end_inference_session · ⟶ inference · →𓇴 load mission · →𓇴 read events · 𓇴→ save mission · start_inference_session
**Stats:** 14 steps · ▷ 2 inference · 9 ⑂ rule

**Prompts:**
- **generate_file** ▷ (): Write ONE file, bound to the contracts and to its written siblings
- **repair_file** ▷ (): Rewrite the file to satisfy the violations, in-session

```mermaid
flowchart TD
    %% build_structure_session v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_state["□ load_state ⑂"]
    no_mission(["◆ □ no_mission"])
    open_session["□ open_session ⑂"]
    next_file["□ next_file ⑂"]
    generate_file{{"▷ generate_file"}}
    write_file["□ write_file ⑂"]
    check_file["□ check_file ⑂"]
    repair_file{{"▷ repair_file"}}
    rewind_failed_file["□ rewind_failed_file ⑂"]
    apply_results["□ apply_results ⑂"]
    close_success["□ close_success ⑂"]
    close_failed["□ close_failed ⑂"]
    report_success[/"⟲ ∅ report_success"\]
    report_failed[/"⟲ ∅ report_failed"\]

    style load_state stroke-width:3px,stroke:#2d5a27

    load_state -->|⑂ result.mission == None| no_mission
    load_state -->|⑂ always| open_session
    open_session -->|⑂ result.session_started == true| next_file
    open_session -->|⑂ always| report_failed
    next_file -->|⑂ result.has_next == true| generate_file
    next_file -->|⑂ always| apply_results
    write_file -->|⑂ result.write_success == true| check_file
    write_file -->|⑂ always| rewind_failed_file
    check_file -->|⑂ result.file_ok == true| next_file
    check_file -->|⑂ result.repairs_left › 0 and meta.attempt ‹= 200| repair_file
    check_file -->|⑂ always| next_file
    rewind_failed_file -->|⑂ always| next_file
    apply_results -->|⑂ result.wrote_any == true| close_success
    apply_results -->|⑂ always| close_failed
    close_success -->|⑂ always| report_success
    close_failed -->|⑂ always| report_failed
    tc_report_success(("⟲ project_ops"))
    style tc_report_success fill:#f0e6f6,stroke:#663399
    report_success -.->|tail-call| tc_report_success
    tc_report_failed(("⟲ mission_control"))
    style tc_report_failed fill:#f0e6f6,stroke:#663399
    report_failed -.->|tail-call| tc_report_failed

    style no_mission fill:#ffcdd2,stroke:#b71c1c
```

#### create_content_batch (v1)
*Fan out one stateless completion per missing data-file goal — the
content analog of build_contracts' symbol swarm. Parse-gated,
per-goal booked; failures degrade to the serial create path.*

**Tier:** `flow_directive` · **Returns:** `files_changed`, `directive_report`
**Inputs:** ○ mission_id · ○ flow_directive · ◑ goal_id · ◑ working_directory
**Terminal:** ◆ failed
**Publishes:** ● mission · ● events · ● files_changed · ● directive_report
**Tail-calls:** ⟲ mission_control
**Effects:** →𓇴 load mission · →𓇴 read events · ⟶ inference · 𓇴→ save mission
**Stats:** 5 steps · 2 ⑂ rule

```mermaid
flowchart TD
    %% create_content_batch v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_state["□ load_state ⑂"]
    no_mission(["◆ □ no_mission"])
    fan_out_content["□ fan_out_content ⑂"]
    report_success[/"⟲ ∅ report_success"\]
    report_failed[/"⟲ ∅ report_failed"\]

    style load_state stroke-width:3px,stroke:#2d5a27

    load_state -->|⑂ result.mission == None| no_mission
    load_state -->|⑂ always| fan_out_content
    fan_out_content -->|⑂ result.any_ok == true| report_success
    fan_out_content -->|⑂ always| report_failed
    tc_report_success(("⟲ mission_control"))
    style tc_report_success fill:#f0e6f6,stroke:#663399
    report_success -.->|tail-call| tc_report_success
    tc_report_failed(("⟲ mission_control"))
    style tc_report_failed fill:#f0e6f6,stroke:#663399
    report_failed -.->|tail-call| tc_report_failed

    style no_mission fill:#ffcdd2,stroke:#b71c1c
```

#### curate_paper (v1)
*Review one extracted paper (accept/deny as a data reference)
and, if accepted, pack its raw data into the open-key dataset
behind deterministic gates. Ingest once, snapshot, branch.*

**Tier:** `flow_directive` · **Returns:** `directive_report`
**Inputs:** ○ mission_id · ○ goal_id · ○ flow_directive · ○ paper_key · ○ working_directory
**Publishes:** ● curate_state · ● directive_report
**Tail-calls:** ⟲ curate_control
**Effects:** end_inference_session · purge_inference_snapshot · session_inference · session_snapshot · start_inference_session
**Stats:** 5 steps · 3 ⑂ rule

```mermaid
flowchart TD
    %% curate_paper v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    ingest_review["□ ingest_review ⑂"]
    pack_data["□ pack_data ⑂"]
    book_result["□ book_result ⑂"]
    return_success[/"⟲ ∅ return_success"\]
    return_failed[/"⟲ ∅ return_failed"\]

    style ingest_review stroke-width:3px,stroke:#2d5a27

    ingest_review -->|⑂ result.verdict == 'accepted'| pack_data
    ingest_review -->|⑂ always| book_result
    pack_data -->|⑂ always| book_result
    book_result -->|⑂ result.status == 'success'| return_success
    book_result -->|⑂ always| return_failed
    tc_return_success(("⟲ curate_control"))
    style tc_return_success fill:#f0e6f6,stroke:#663399
    return_success -.->|tail-call| tc_return_success
    tc_return_failed(("⟲ curate_control"))
    style tc_return_failed fill:#f0e6f6,stroke:#663399
    return_failed -.->|tail-call| tc_return_failed

```

#### diagnose_batch (v1)
*Fan out one stateless triage diagnosis per gate-failed goal —
confidence-gated; confident triages pre-fill the patch dispatch,
the rest fall back to interactive diagnose_issue.*

**Tier:** `flow_directive` · **Returns:** `directive_report`
**Inputs:** ○ mission_id · ○ flow_directive · ◑ goal_id · ◑ working_directory
**Terminal:** ◆ failed
**Publishes:** ● mission · ● events · ● directive_report
**Tail-calls:** ⟲ mission_control
**Effects:** →𓇴 load mission · →𓇴 read events · 𓉗 file read · ⟶ inference · 𓇴→ save mission
**Stats:** 5 steps · 2 ⑂ rule

```mermaid
flowchart TD
    %% diagnose_batch v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_state["□ load_state ⑂"]
    no_mission(["◆ □ no_mission"])
    fan_out_triage["□ fan_out_triage ⑂"]
    report_success[/"⟲ ∅ report_success"\]
    report_failed[/"⟲ ∅ report_failed"\]

    style load_state stroke-width:3px,stroke:#2d5a27

    load_state -->|⑂ result.mission == None| no_mission
    load_state -->|⑂ always| fan_out_triage
    fan_out_triage -->|⑂ result.any_ok == true| report_success
    fan_out_triage -->|⑂ always| report_failed
    tc_report_success(("⟲ mission_control"))
    style tc_report_success fill:#f0e6f6,stroke:#663399
    report_success -.->|tail-call| tc_report_success
    tc_report_failed(("⟲ mission_control"))
    style tc_report_failed fill:#f0e6f6,stroke:#663399
    report_failed -.->|tail-call| tc_report_failed

    style no_mission fill:#ffcdd2,stroke:#b71c1c
```

#### diagnose_issue (v13)
*Trace-and-conclude investigation. Opens a memoryful session,
seeds it with goal + test result + transcript + project + prior
attempts, then loops on a single compound menu (trace a symbol,
or conclude). Each trace injects cross-file evidence into the
session's KV cache. Model decides when it has enough signal to
conclude; otherwise the flow auto-concludes after 8 turns.*

**Tier:** `flow_directive` · **Returns:** `root_cause`, `fix_task_created`, `directive_report`
**Inputs:** ○ mission_id · ○ goal_id · ○ flow_directive · ◑ goal_description · ◑ target_file_path · ◑ error_description · ◑ error_output · ◑ what_happened · ◑ error_headline · ◑ file_context · ◑ failed_attempts_context
**Publishes:** ● mission · ● search_brief · ● expected_outcome · ● force_consult · ● escalation_prior · ● escalation_summary · ● escalation_started · ● diagnosis_session_id · ● inference_session_id · ● investigation_turn (+27 more)
**Sub-flows:** ↳ escalate
**Tail-calls:** ⟲ mission_control
**Effects:** end_inference_session · ⟶ inference · 𓉗 list dir · →𓇴 load mission · push_note · 𓉗 file read · 𓇴→ save mission · session_inference · start_inference_session
**Stats:** 22 steps · ▷ 2 inference · 18 ⑂ rule

**Prompts:**
- **investigate** ▷ (): Trace another symbol or conclude — single compound menu, loops until budget or conclude
- **author_prepare** ▷ (): Before writing the regression test: trace what it needs, or write

```mermaid
flowchart TD
    %% diagnose_issue v13

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    search_gate["□ search_gate ⑂"]
    do_escalate[["↳ do_escalate ⑂"]]
    store_search_findings["□ store_search_findings ⑂"]
    start_session["□ start_session ⑂"]
    investigate{{"▷ investigate"}}
    execute_trace["□ execute_trace ⑂"]
    check_budget(["∅ check_budget ⑂"])
    conclude["□ conclude ⑂"]
    systemic_scan["□ systemic_scan ⑂"]
    author_test_gate["□ author_test_gate ⑂"]
    author_prepare{{"▷ author_prepare"}}
    author_trace["□ author_trace ⑂"]
    author_budget(["∅ author_budget ⑂"])
    author_test["□ author_test ⑂"]
    end_session["□ end_session ⑂"]
    end_session_failure["□ end_session_failure ⑂"]
    compile_diagnosis["□ compile_diagnosis ⑂"]
    create_fix_task["□ create_fix_task ⑂"]
    compile_report_done["□ compile_report_done ⑂"]
    compile_report_failure["□ compile_report_failure ⑂"]
    done[/"⟲ ∅ done"\]
    failed[/"⟲ ∅ failed"\]

    style search_gate stroke-width:3px,stroke:#2d5a27

    search_gate -->|⑂ result.should_search == true| do_escalate
    search_gate -->|⑂ always| start_session
    do_escalate -->|⑂ always| store_search_findings
    store_search_findings -->|⑂ always| start_session
    start_session -->|⑂ result.session_started == true| investigate
    start_session -->|⑂ always| compile_report_failure
    execute_trace -->|⑂ always| check_budget
    check_budget -->|⑂ context.investigation_turn + context.get⟮'trace_corrections', 0⟯ ›= 55| conclude
    check_budget -->|⑂ always| investigate
    conclude -->|⑂ result.conclusion_rejected == true| end_session_failure
    conclude -->|⑂ result.conclusion_empty == true| end_session_failure
    conclude -->|⑂ result.conclusion_refuted == true| check_budget
    conclude -->|⑂ result.payload_incomplete == true| investigate
    conclude -->|⑂ always| systemic_scan
    systemic_scan -->|⑂ always| author_test_gate
    author_test_gate -->|⑂ result.should_author == true| author_prepare
    author_test_gate -->|⑂ always| end_session
    author_trace -->|⑂ always| author_budget
    author_budget -->|⑂ context.investigation_turn + context.get⟮'trace_corrections', 0⟯ ›= 55| author_test
    author_budget -->|⑂ always| author_prepare
    author_test -->|⑂ always| end_session
    end_session -->|⑂ always| compile_diagnosis
    end_session_failure -->|⑂ always| compile_report_failure
    compile_diagnosis -->|⑂ always| create_fix_task
    create_fix_task -->|⑂ always| compile_report_done
    compile_report_done -->|⑂ always| done
    compile_report_failure -->|⑂ always| failed
    tc_done(("⟲ mission_control"))
    style tc_done fill:#f0e6f6,stroke:#663399
    done -.->|tail-call| tc_done
    tc_failed(("⟲ mission_control"))
    style tc_failed fill:#f0e6f6,stroke:#663399
    failed -.->|tail-call| tc_failed

```

#### extract_pdfs (v1)
*Extract markdown + figures from a batch of OA PDFs via the
PaddleOCR-VL toolchain; verify against the publisher text layer;
update databank records by quality policy.*

**Tier:** `flow_directive` · **Returns:** `directive_report`
**Inputs:** ○ mission_id · ○ goal_id · ○ flow_directive · ○ paper_keys · ○ working_directory
**Publishes:** ● directive_report
**Tail-calls:** ⟲ extract_control
**Effects:** →𓇴 load mission · ⌘ command
**Stats:** 3 steps · 1 ⑂ rule

```mermaid
flowchart TD
    %% extract_pdfs v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    extract["□ extract ⑂"]
    return_success[/"⟲ ∅ return_success"\]
    return_failed[/"⟲ ∅ return_failed"\]

    style extract stroke-width:3px,stroke:#2d5a27

    extract -->|⑂ result.status == 'failed'| return_failed
    extract -->|⑂ always| return_success
    tc_return_success(("⟲ extract_control"))
    style tc_return_success fill:#f0e6f6,stroke:#663399
    return_success -.->|tail-call| tc_return_success
    tc_return_failed(("⟲ extract_control"))
    style tc_return_failed fill:#f0e6f6,stroke:#663399
    return_failed -.->|tail-call| tc_return_failed

```

#### fig_review (v1)
*VLM figure readings (figtext) for a batch of extracted papers
via the fig_review sidecar; book results into the databank.*

**Tier:** `flow_directive` · **Returns:** `directive_report`
**Inputs:** ○ mission_id · ○ goal_id · ○ flow_directive · ○ paper_keys · ○ working_directory
**Publishes:** ● directive_report
**Tail-calls:** ⟲ curate_control
**Effects:** ⌘ command
**Stats:** 3 steps · 1 ⑂ rule

```mermaid
flowchart TD
    %% fig_review v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    review_figs["□ review_figs ⑂"]
    return_success[/"⟲ ∅ return_success"\]
    return_failed[/"⟲ ∅ return_failed"\]

    style review_figs stroke-width:3px,stroke:#2d5a27

    review_figs -->|⑂ result.status == 'failed'| return_failed
    review_figs -->|⑂ always| return_success
    tc_return_success(("⟲ curate_control"))
    style tc_return_success fill:#f0e6f6,stroke:#663399
    return_success -.->|tail-call| tc_return_success
    tc_return_failed(("⟲ curate_control"))
    style tc_return_failed fill:#f0e6f6,stroke:#663399
    return_failed -.->|tail-call| tc_return_failed

```

#### file_ops (v3)
*File operations lifecycle. Routes to create/patch/rewrite,
validates output, diagnoses a failed check, reports to
mission_control via structured returns.*

**Tier:** `flow_directive` · **Returns:** `target_file`, `files_changed`, `write_action`, `edit_summary`, `validation`, `bail_reason`
**Inputs:** ○ mission_id · ○ goal_id · ○ target_file_path · ○ flow_directive · ◑ working_directory · ◑ file_context · ◑ mode · ◑ prompt_variant · ◑ own_checks_decide · ◑ target_symbol · ◑ change_spec · ◑ diagnosis_kind · ◑ module_statement · ◑ module_operation · ◑ related_symbols
**Publishes:** ● files_changed · ● edit_failure · ● subflow_error · ● target_file · ● module_statement · ● module_directive · ● module_fix_symbol_continue · ● headline · ● bail_reason · ● edit_summary (+12 more)
**Sub-flows:** ↳ create · ↳ patch_module · ↳ patch · ↳ add_symbol · ↳ patch_module · ↳ data_patch · ↳ rewrite · ↳ set_env · ↳ diagnose_issue
**Tail-calls:** ⟲ mission_control
**Effects:** →𓇴 load mission · push_note · 𓉗 file read · ⌘ command · ⟶ inference · 𓇴→ save mission · 𓇴→ write state
**Stats:** 30 steps · 26 ⑂ rule

```mermaid
flowchart TD
    %% file_ops v3

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    check_exists["□ check_exists ⑂"]
    run_create[["↳ run_create ⑂"]]
    read_target["□ read_target ⑂"]
    check_module_fix["□ check_module_fix ⑂"]
    remove_module_line["□ remove_module_line ⑂"]
    run_module_frame_edit[["↳ run_module_frame_edit ⑂"]]
    reread_after_module_fix["□ reread_after_module_fix ⑂"]
    extract_symbols["□ extract_symbols ⑂"]
    run_localize["□ run_localize ⑂"]
    run_patch[["↳ run_patch ⑂"]]
    run_add_symbol[["↳ run_add_symbol ⑂"]]
    next_import_fix["□ next_import_fix ⑂"]
    run_import_frame_edit[["↳ run_import_frame_edit ⑂"]]
    run_data_patch[["↳ run_data_patch ⑂"]]
    run_rewrite[["↳ run_rewrite ⑂"]]
    lookup_env["□ lookup_env ⑂"]
    run_data_check["□ run_data_check ⑂"]
    run_set_env[["↳ run_set_env ⑂"]]
    run_checks["□ run_checks ⑂"]
    check_diagnose_budget(["∅ check_diagnose_budget ⑂"])
    escalate_diagnose[["↳ escalate_diagnose ⑂"]]
    note_failed_edit["□ note_failed_edit ⑂"]
    log_and_report_success["□ log_and_report_success ⑂"]
    compile_report_success["□ compile_report_success ⑂"]
    compile_report_failure["□ compile_report_failure ⑂"]
    report_success[/"⟲ ∅ report_success"\]
    report_failure[/"⟲ ∅ report_failure"\]
    report_diagnosed[/"⟲ ∅ report_diagnosed"\]
    compile_report_bail["□ compile_report_bail ⑂"]
    report_bail[/"⟲ □ report_bail"\]

    style check_exists stroke-width:3px,stroke:#2d5a27

    check_exists -->|⑂ input.get⟮'target_file_path', ''⟯ == ''| run_create
    check_exists -->|⑂ result.file_found == true| read_target
    check_exists -->|⑂ always| run_create
    run_create -->|⑂ result.status == 'success'| lookup_env
    run_create -->|⑂ always| compile_report_failure
    read_target -->|⑂ result.file_found == true| check_module_fix
    read_target -->|⑂ always| compile_report_failure
    check_module_fix -->|⑂ result.line_removal == 'take_out'| remove_module_line
    check_module_fix -->|⑂ result.line_removal == 'refused'| compile_report_failure
    check_module_fix -->|⑂ result.is_module_fix == true and result.module_operation != 'add' and result.module_line_top_level == true| run_rewrite
    check_module_fix -->|⑂ result.is_module_fix == true| run_module_frame_edit
    check_module_fix -->|⑂ always| extract_symbols
    remove_module_line -->|⑂ result.status == 'success'| lookup_env
    remove_module_line -->|⑂ always| compile_report_failure
    run_module_frame_edit -->|⑂ result.status == 'success' and context.module_fix_symbol_continue == true| reread_after_module_fix
    run_module_frame_edit -->|⑂ result.status == 'success'| lookup_env
    run_module_frame_edit -->|⑂ result.status == 'full_rewrite_requested'| run_rewrite
    run_module_frame_edit -->|⑂ always| compile_report_failure
    reread_after_module_fix -->|⑂ result.file_found == true| extract_symbols
    reread_after_module_fix -->|⑂ always| lookup_env
    extract_symbols -->|⑂ context.module_frame_edited == true and result.target_is_plain_symbol != true| lookup_env
    extract_symbols -->|⑂ result.target_symbol_named == true and result.target_symbol_is_identifier == false and result.symbols_extracted › 0| run_localize
    extract_symbols -->|⑂ result.target_symbol_named == true and result.target_symbol_redefined == true and result.symbols_extracted › 0| run_rewrite
    extract_symbols -->|⑂ result.target_symbol_named == true and result.target_name_bound == true and result.symbols_extracted › 0| run_localize
    extract_symbols -->|⑂ result.target_symbol_named == true and result.target_symbol_in_ast == false and result.symbols_extracted › 0| run_add_symbol
    extract_symbols -->|⑂ result.target_symbol_named == true and result.symbols_extracted › 0| run_patch
    extract_symbols -->|⑂ result.data_patch_eligible == true| run_data_patch
    extract_symbols -->|⑂ result.symbols_extracted › 0| run_localize
    extract_symbols -->|⑂ always| run_rewrite
    run_localize -->|⑂ result.localized_symbol_in_ast == true| run_patch
    run_localize -->|⑂ result.localized_no_change == true| lookup_env
    run_localize -->|⑂ result.localized_module_fix == true and result.module_operation != 'add' and result.module_line_top_level == true| run_rewrite
    run_localize -->|⑂ result.localized_module_fix == true| run_module_frame_edit
    run_localize -->|⑂ always| run_rewrite
    run_patch -->|⑂ result.status == 'success'| next_import_fix
    run_patch -->|⑂ result.status == 'bail'| compile_report_bail
    run_patch -->|⑂ always| compile_report_failure
    run_add_symbol -->|⑂ result.status == 'success'| next_import_fix
    run_add_symbol -->|⑂ always| compile_report_failure
    next_import_fix -->|⑂ result.has_import_fix == true| run_import_frame_edit
    next_import_fix -->|⑂ always| lookup_env
    run_import_frame_edit -->|⑂ result.status == 'success'| next_import_fix
    run_import_frame_edit -->|⑂ always| compile_report_failure
    run_data_patch -->|⑂ result.status == 'success'| lookup_env
    run_data_patch -->|⑂ result.status == 'full_rewrite_requested'| run_rewrite
    run_data_patch -->|⑂ result.status == 'no_change'| run_rewrite
    run_data_patch -->|⑂ always| compile_report_failure
    run_rewrite -->|⑂ result.status == 'success'| lookup_env
    run_rewrite -->|⑂ always| compile_report_failure
    lookup_env -->|⑂ result.is_data_file == true| run_data_check
    lookup_env -->|⑂ result.env_found == true| run_checks
    lookup_env -->|⑂ result.skip_validation == true| compile_report_success
    lookup_env -->|⑂ always| run_set_env
    run_data_check -->|⑂ result.all_passing == true| compile_report_success
    run_data_check -->|⑂ result.syntax_failed == true| check_diagnose_budget
    run_data_check -->|⑂ always| compile_report_success
    run_set_env -->|⑂ result.status == 'success' and meta.attempt ‹= 1| lookup_env
    run_set_env -->|⑂ always| compile_report_success
    run_checks -->|⑂ result.all_passing == true| compile_report_success
    run_checks -->|⑂ result.syntax_failed == true| check_diagnose_budget
    run_checks -->|⑂ result.smoke_failed == true| check_diagnose_budget
    run_checks -->|⑂ result.block_reason != '' and result.block_reason != 'syntax'| check_diagnose_budget
    run_checks -->|⑂ result.has_issues == true| log_and_report_success
    check_diagnose_budget -->|⑂ meta.attempt ‹= 1| escalate_diagnose
    check_diagnose_budget -->|⑂ always| compile_report_failure
    escalate_diagnose -->|⑂ result.status == 'diagnosed'| note_failed_edit
    escalate_diagnose -->|⑂ always| compile_report_failure
    note_failed_edit -->|⑂ always| report_diagnosed
    log_and_report_success -->|⑂ always| compile_report_success
    compile_report_success -->|⑂ always| report_success
    compile_report_failure -->|⑂ always| report_failure
    tc_report_success(("⟲ mission_control"))
    style tc_report_success fill:#f0e6f6,stroke:#663399
    report_success -.->|tail-call| tc_report_success
    tc_report_failure(("⟲ mission_control"))
    style tc_report_failure fill:#f0e6f6,stroke:#663399
    report_failure -.->|tail-call| tc_report_failure
    tc_report_diagnosed(("⟲ mission_control"))
    style tc_report_diagnosed fill:#f0e6f6,stroke:#663399
    report_diagnosed -.->|tail-call| tc_report_diagnosed
    compile_report_bail -->|⑂ always| report_bail
    tc_report_bail(("⟲ mission_control"))
    style tc_report_bail fill:#f0e6f6,stroke:#663399
    report_bail -.->|tail-call| tc_report_bail

```

#### interact (v4)
*Route product interaction to the appropriate sub-flow.
Deterministic goals use run_commands + exit code evaluation (zero inference).
Exploratory goals use persona-driven run_session + inference evaluation.*

**Tier:** `flow_directive` · **Returns:** `terminal_output`, `evaluation_result`, `directive_report`
**Inputs:** ○ mission_id · ○ goal_id · ○ flow_directive · ◑ working_directory · ◑ interaction_context · ◑ interaction_mode · ◑ run_command · ◑ interactive_prompt · ◑ charter_mode
**Publishes:** ● workspace_snapshot · ● terminal_output · ● all_passed · ● terminal_failure · ● headline · ● summary · ● project_manifest · ● repo_map_formatted · ● interaction_context_view · ● world_base_tokens (+17 more)
**Sub-flows:** ↳ run_commands · ↳ prepare_context · ↳ run_session
**Tail-calls:** ⟲ mission_control
**Effects:** end_inference_session · ⟶ inference · 𓉗 list dir · →𓇴 load mission · 𓇴→ save mission
**Stats:** 34 steps · ▷ 6 inference · 26 ⑂ rule

**Prompts:**
- **offer_world_menu** ▷ (): Pull the world entries the test needs before writing the charter
- **plan_interaction** ▷ (): Craft a test charter for the run_session sub-flow
- **plan_interaction_explore** ▷ (): Craft an explore-and-build charter for a not-yet-built capability
- **evaluate_in_session** ▷ (): Evaluate in the tester's session (big-context models)
- **evaluate_outcome** ▷ (): Evaluate whether the product interaction achieved its goal
- **derive_acceptance** ▷ (t*0.1): Derive the regression check grounded in the passing session
  Injects: {← context.session_tail}, {← input.flow_directive}

```mermaid
flowchart TD
    %% interact v4

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    snapshot_workspace["□ snapshot_workspace ⑂"]
    check_mode(["∅ check_mode ⑂"])
    run_deterministic[["↳ run_deterministic ⑂"]]
    evaluate_deterministic["□ evaluate_deterministic ⑂"]
    gather_context[["↳ gather_context ⑂"]]
    size_world["□ size_world ⑂"]
    offer_world_menu{{"▷ offer_world_menu"}}
    fetch_world_entry["□ fetch_world_entry ⑂"]
    choose_charter(["∅ choose_charter ⑂"])
    plan_interaction{{"▷ plan_interaction"}}
    plan_interaction_explore{{"▷ plan_interaction_explore"}}
    run_session[["↳ run_session ⑂"]]
    note_empty_session["□ note_empty_session ⑂"]
    load_stored_checks["□ load_stored_checks ⑂"]
    run_acceptance_checks["□ run_acceptance_checks ⑂"]
    choose_eval_mode["□ choose_eval_mode ⑂"]
    release_session_for_eval["□ release_session_for_eval ⑂"]
    evaluate_in_session{{"▷ evaluate_in_session"}}
    acceptance_verdict["□ acceptance_verdict ⑂"]
    evaluate_outcome{{"▷ evaluate_outcome"}}
    parse_evaluation["□ parse_evaluation ⑂"]
    reconcile_acceptance["□ reconcile_acceptance ⑂"]
    end_eval_session_success["□ end_eval_session_success ⑂"]
    arm_acceptance(["∅ arm_acceptance ⑂"])
    derive_acceptance{{"▷ derive_acceptance ⑂"}}
    store_acceptance["□ store_acceptance ⑂"]
    end_eval_session_failure["□ end_eval_session_failure ⑂"]
    flush_transient_success["□ flush_transient_success ⑂"]
    flush_transient_failure["□ flush_transient_failure ⑂"]
    compile_report_success["□ compile_report_success ⑂"]
    compile_report_failure["□ compile_report_failure ⑂"]
    report_success[/"⟲ ∅ report_success"\]
    report_with_issues[/"⟲ ∅ report_with_issues"\]
    failed[/"⟲ ∅ failed"\]

    style snapshot_workspace stroke-width:3px,stroke:#2d5a27

    snapshot_workspace -->|⑂ always| check_mode
    check_mode -->|⑂ input.get⟮'interaction_mode', ''⟯ == 'deterministic'| run_deterministic
    check_mode -->|⑂ always| gather_context
    run_deterministic -->|⑂ context.get⟮'terminal_failure', ''⟯ != ''| flush_transient_failure
    run_deterministic -->|⑂ always| evaluate_deterministic
    evaluate_deterministic -->|⑂ result.goal_met == true| flush_transient_success
    evaluate_deterministic -->|⑂ always| flush_transient_failure
    gather_context -->|⑂ always| size_world
    size_world -->|⑂ result.world_indexed == true| offer_world_menu
    size_world -->|⑂ always| choose_charter
    fetch_world_entry -->|⑂ always| offer_world_menu
    choose_charter -->|⑂ input.get⟮'charter_mode', ''⟯ == 'explore'| plan_interaction_explore
    choose_charter -->|⑂ always| plan_interaction
    run_session -->|⑂ context.get⟮'terminal_failure', ''⟯ != ''| flush_transient_failure
    run_session -->|⑂ len⟮context.get⟮'session_history'⟯ or ⟦⟧⟯ › 0| load_stored_checks
    run_session -->|⑂ always| note_empty_session
    note_empty_session -->|⑂ always| end_eval_session_failure
    load_stored_checks -->|⑂ result.has_checks == true| run_acceptance_checks
    load_stored_checks -->|⑂ always| choose_eval_mode
    run_acceptance_checks -->|⑂ always| acceptance_verdict
    choose_eval_mode -->|⑂ result.in_session_fits == true| evaluate_in_session
    choose_eval_mode -->|⑂ always| release_session_for_eval
    release_session_for_eval -->|⑂ always| evaluate_outcome
    acceptance_verdict -->|⑂ always| choose_eval_mode
    parse_evaluation -->|⑂ result.get⟮'goal_met'⟯ == true and context.get⟮'acceptance_ok', true⟯ == true| end_eval_session_success
    parse_evaluation -->|⑂ result.get⟮'goal_met'⟯ == true and context.get⟮'acceptance_ok', true⟯ == false| reconcile_acceptance
    parse_evaluation -->|⑂ always| end_eval_session_failure
    reconcile_acceptance -->|⑂ result.get⟮'now_ok'⟯ == true| end_eval_session_success
    reconcile_acceptance -->|⑂ always| end_eval_session_failure
    end_eval_session_success -->|⑂ always| arm_acceptance
    arm_acceptance -->|⑂ context.get⟮'acceptance_needs_derive'⟯ == true| derive_acceptance
    arm_acceptance -->|⑂ always| flush_transient_success
    derive_acceptance -->|⑂ result.tokens_generated › 0| store_acceptance
    derive_acceptance -->|⑂ always| flush_transient_success
    store_acceptance -->|⑂ always| flush_transient_success
    end_eval_session_failure -->|⑂ always| flush_transient_failure
    flush_transient_success -->|⑂ always| compile_report_success
    flush_transient_failure -->|⑂ always| compile_report_failure
    compile_report_success -->|⑂ always| report_success
    compile_report_failure -->|⑂ always| report_with_issues
    tc_report_success(("⟲ mission_control"))
    style tc_report_success fill:#f0e6f6,stroke:#663399
    report_success -.->|tail-call| tc_report_success
    tc_report_with_issues(("⟲ mission_control"))
    style tc_report_with_issues fill:#f0e6f6,stroke:#663399
    report_with_issues -.->|tail-call| tc_report_with_issues
    tc_failed(("⟲ mission_control"))
    style tc_failed fill:#f0e6f6,stroke:#663399
    failed -.->|tail-call| tc_failed

```

#### project_ops (v4)
*Initialize project tooling and structure. Creates config files,
directories, installs dependencies, and detects validation tooling.*

**Tier:** `flow_directive` · **Returns:** `files_changed`, `env_detected`, `directive_report`
**Inputs:** ○ mission_id · ○ goal_id · ○ flow_directive · ○ working_directory · ◑ project_setup_context · ◑ setup_focus
**Publishes:** ● project_manifest · ● repo_map_formatted · ● setup_skipped · ● inference_response · ● mission · ● files_changed · ● edit_failure · ● install_commands · ● all_passed · ● terminal_output (+3 more)
**Sub-flows:** ↳ prepare_context · ↳ set_env · ↳ run_commands · ↳ escalate · ↳ run_commands
**Tail-calls:** ⟲ mission_control
**Effects:** file_exists · ⟶ inference · →𓇴 load mission · 𓉗 file read · ⌘ command · 𓇴→ save mission
**Stats:** 19 steps · ▷ 2 inference · 15 ⑂ rule

**Prompts:**
- **declare_artifacts** ▷ (): Name the files this program writes while running
- **plan_setup** ▷ (): Determine what setup actions are needed

```mermaid
flowchart TD
    %% project_ops v4

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    gather_context[["↳ gather_context ⑂"]]
    skip_setup["□ skip_setup ⑂"]
    declare_artifacts{{"▷ declare_artifacts"}}
    persist_artifacts["□ persist_artifacts ⑂"]
    plan_setup{{"▷ plan_setup"}}
    write_files["□ write_files ⑂"]
    check_declared_deps["□ check_declared_deps ⑂"]
    detect_env[["↳ detect_env ⑂"]]
    collect_installs["□ collect_installs ⑂"]
    run_installs[["↳ run_installs ⑂"]]
    verify_env["□ verify_env ⑂"]
    escalate_env[["↳ escalate_env ⑂"]]
    verify_env_after_escalation["□ verify_env_after_escalation ⑂"]
    collect_test_installs["□ collect_test_installs ⑂"]
    run_test_installs[["↳ run_test_installs ⑂"]]
    build_report_success["□ build_report_success ⑂"]
    build_report_failure["□ build_report_failure ⑂"]
    report_success[/"⟲ ∅ report_success"\]
    failed[/"⟲ ∅ failed"\]

    style gather_context stroke-width:3px,stroke:#2d5a27

    gather_context -->|⑂ result.status == 'success' and len⟮context.get⟮'project_manifest'⟯ or ⟦⟧⟯ == 0| skip_setup
    gather_context -->|⑂ always| declare_artifacts
    skip_setup -->|⑂ always| check_declared_deps
    persist_artifacts -->|⑂ always| plan_setup
    write_files -->|⑂ result.parse_failed == true| build_report_failure
    write_files -->|⑂ always| check_declared_deps
    check_declared_deps -->|⑂ always| detect_env
    detect_env -->|⑂ always| collect_installs
    collect_installs -->|⑂ result.commands_found == true| run_installs
    collect_installs -->|⑂ always| collect_test_installs
    run_installs -->|⑂ context.get⟮'all_passed'⟯ == true| verify_env
    run_installs -->|⑂ always| escalate_env
    verify_env -->|⑂ result.env_verified == true| collect_test_installs
    verify_env -->|⑂ always| escalate_env
    escalate_env -->|⑂ result.status == 'resolved'| verify_env_after_escalation
    escalate_env -->|⑂ always| build_report_failure
    verify_env_after_escalation -->|⑂ result.env_verified == true| collect_test_installs
    verify_env_after_escalation -->|⑂ always| build_report_failure
    collect_test_installs -->|⑂ result.commands_found == true| run_test_installs
    collect_test_installs -->|⑂ always| build_report_success
    run_test_installs -->|⑂ always| build_report_success
    build_report_success -->|⑂ always| report_success
    build_report_failure -->|⑂ always| failed
    tc_report_success(("⟲ mission_control"))
    style tc_report_success fill:#f0e6f6,stroke:#663399
    report_success -.->|tail-call| tc_report_success
    tc_failed(("⟲ mission_control"))
    style tc_failed fill:#f0e6f6,stroke:#663399
    failed -.->|tail-call| tc_failed

```

#### survey (v1)
*One play session over the whole program that confirms many functional
goals at once, each by a quote of what the program printed at a named
turn. Confirmed goals complete with a report; the rest are left to the
one-by-one functional sweep. Gives up, booking nothing, when the
program cannot be played or nothing is confirmed.*

**Tier:** `flow_directive` · **Returns:** `goals_confirmed`, `goals_not_confirmed`
**Inputs:** ○ mission_id · ○ flow_directive · ○ survey_goals · ◑ working_directory · ◑ interaction_context · ◑ interactive_prompt
**Publishes:** ● workspace_snapshot · ● project_manifest · ● repo_map_formatted · ● interaction_context_view · ● world_base_tokens · ● world_pulls · ● world_pulls_block · ● world_feedback · ● world_request · ● execution_persona (+10 more)
**Sub-flows:** ↳ prepare_context · ↳ run_session
**Tail-calls:** ⟲ mission_control
**Effects:** archive_overflow · end_inference_session · ⟶ inference · 𓉗 list dir · →𓇴 load mission · mission_apply · 𓇴→ save mission
**Stats:** 23 steps · ▷ 6 inference · 17 ⑂ rule

**Prompts:**
- **offer_world_menu** ▷ (): Pull the world entries the route needs before writing the charter
- **plan_survey** ▷ (): Write the charter for one session that plays the whole program
- **evaluate_in_session** ▷ (): Judge every surveyed goal in the tester's session
- **evaluate_outcome** ▷ (): Judge every surveyed goal from the session's transcript
- **derive_checks** ▷ (t*0.1): Derive the regression checks for every confirmed goal in one reply
  Injects: {← context.session_tail}, {← context.confirmed_goal_list}
- **repair_checks** ▷ (t*0.1): Derive again for the goals left with no check, shown why each check failed
  Injects: {← context.session_tail}, {← context.confirmed_goal_list}, {← context.failed_check_list}

```mermaid
flowchart TD
    %% survey v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    snapshot_workspace["□ snapshot_workspace ⑂"]
    gather_context[["↳ gather_context ⑂"]]
    size_world["□ size_world ⑂"]
    offer_world_menu{{"▷ offer_world_menu"}}
    fetch_world_entry["□ fetch_world_entry ⑂"]
    plan_survey{{"▷ plan_survey"}}
    run_session[["↳ run_session ⑂"]]
    choose_eval_mode["□ choose_eval_mode ⑂"]
    release_session_for_eval["□ release_session_for_eval ⑂"]
    evaluate_in_session{{"▷ evaluate_in_session"}}
    evaluate_outcome{{"▷ evaluate_outcome"}}
    check_evidence["□ check_evidence ⑂"]
    end_session_confirmed["□ end_session_confirmed ⑂"]
    derive_checks{{"▷ derive_checks ⑂"}}
    store_checks["□ store_checks ⑂"]
    repair_checks{{"▷ repair_checks ⑂"}}
    store_repaired_checks["□ store_repaired_checks ⑂"]
    book_results["□ book_results ⑂"]
    flush_transient_booked["□ flush_transient_booked ⑂"]
    report_booked[/"⟲ ∅ report_booked"\]
    end_session_gave_up["□ end_session_gave_up ⑂"]
    flush_transient_gave_up["□ flush_transient_gave_up ⑂"]
    gave_up[/"⟲ ∅ gave_up"\]

    style snapshot_workspace stroke-width:3px,stroke:#2d5a27

    snapshot_workspace -->|⑂ always| gather_context
    gather_context -->|⑂ always| size_world
    size_world -->|⑂ result.world_indexed == true| offer_world_menu
    size_world -->|⑂ always| plan_survey
    fetch_world_entry -->|⑂ always| offer_world_menu
    run_session -->|⑂ len⟮context.get⟮'session_history'⟯ or ⟦⟧⟯ › 0| choose_eval_mode
    run_session -->|⑂ always| end_session_gave_up
    choose_eval_mode -->|⑂ result.in_session_fits == true| evaluate_in_session
    choose_eval_mode -->|⑂ always| release_session_for_eval
    release_session_for_eval -->|⑂ always| evaluate_outcome
    check_evidence -->|⑂ result.verified_count › 0| end_session_confirmed
    check_evidence -->|⑂ always| end_session_gave_up
    end_session_confirmed -->|⑂ always| derive_checks
    derive_checks -->|⑂ result.tokens_generated › 0| store_checks
    derive_checks -->|⑂ always| book_results
    store_checks -->|⑂ result.unarmed › 0| repair_checks
    store_checks -->|⑂ always| book_results
    repair_checks -->|⑂ result.tokens_generated › 0| store_repaired_checks
    repair_checks -->|⑂ always| book_results
    store_repaired_checks -->|⑂ always| book_results
    book_results -->|⑂ always| flush_transient_booked
    flush_transient_booked -->|⑂ always| report_booked
    tc_report_booked(("⟲ mission_control"))
    style tc_report_booked fill:#f0e6f6,stroke:#663399
    report_booked -.->|tail-call| tc_report_booked
    end_session_gave_up -->|⑂ always| flush_transient_gave_up
    flush_transient_gave_up -->|⑂ always| gave_up
    tc_gave_up(("⟲ mission_control"))
    style tc_gave_up fill:#f0e6f6,stroke:#663399
    gave_up -.->|tail-call| tc_gave_up

```

### Session-Task Flows

#### add_symbol (v1)
*AST-aware insertion of a new symbol into an existing file.
Infers placement from the symbol's qualified name (method
goes into parent class; top-level function goes end of file).
Produces a single-symbol-shaped inference call — never a full
file rewrite.*

**Tier:** `session_task` · **Returns:** `files_changed`, `edit_summary`, `needed_imports`, `edit_failure`
**Inputs:** ○ file_path · ○ file_content · ○ symbol_table · ○ flow_directive · ○ target_symbol · ◑ change_spec · ◑ mode · ◑ file_context · ◑ working_directory · ◑ validation_errors
**Terminal:** ◆ success · ◆ failed
**Publishes:** ● current_symbol · ● inference_response · ● files_changed · ● edit_summary · ● needed_imports · ● edit_failure
**Effects:** ⟶ inference
**Stats:** 6 steps · ▷ 1 inference · 2 ⑂ rule

**Prompts:**
- **generate_new_symbol** ▷ (): Generate the body of a new symbol matching the change_spec

```mermaid
flowchart TD
    %% add_symbol v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    prepare["□ prepare ⑂"]
    generate_new_symbol{{"▷ generate_new_symbol"}}
    insert_and_write["□ insert_and_write ⑂"]
    report_success(["◆ ∅ report_success"])
    report_failure(["◆ □ report_failure"])
    failed(["◆ □ failed"])

    style prepare stroke-width:3px,stroke:#2d5a27

    prepare -->|⑂ result.prepared == true| generate_new_symbol
    prepare -->|⑂ always| failed
    insert_and_write -->|⑂ result.inserted == true| report_success
    insert_and_write -->|⑂ always| report_failure

    style report_success fill:#c8e6c9,stroke:#2d5a27
    style report_failure fill:#ffcdd2,stroke:#b71c1c
    style failed fill:#ffcdd2,stroke:#b71c1c
```

#### biblio_drain (v1)
*Mine reference DOIs from curator-accepted papers' markdown, then
promote repeatedly-cited unheld works into candidates. Bounded,
provenance-stamped, capped pending the stop-criteria discussion.*

**Tier:** `session_task` · **Returns:** `biblio_summary`, `biblio_mine_summary`
**Inputs:** ○ working_directory
**Terminal:** ◆ success
**Publishes:** ● biblio_mine_summary · ● biblio_summary
**Effects:** 𓉗 file read
**Stats:** 3 steps · 2 ⑂ rule

```mermaid
flowchart TD
    %% biblio_drain v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    mine["□ mine ⑂"]
    walk["□ walk ⑂"]
    done(["◆ ∅ done"])

    style mine stroke-width:3px,stroke:#2d5a27

    mine -->|⑂ always| walk
    walk -->|⑂ always| done

    style done fill:#c8e6c9,stroke:#2d5a27
```

#### catalog_drain (v1)
*Acquire and catalog one batch from the candidate worklist: OA
resolution, PDF download, references, aspect tagging.*

**Tier:** `session_task` · **Returns:** `catalog_summary`
**Inputs:** ○ working_directory
**Terminal:** ◆ failed · ◆ success
**Publishes:** ● mission · ● events · ● catalog_keys · ● catalog_batch · ● inference_response · ● directive_report · ● catalog_summary
**Effects:** ⟶ inference · →𓇴 load mission · →𓇴 read events
**Stats:** 9 steps · ▷ 1 inference · 7 ⑂ rule

**Prompts:**
- **tag_papers** ▷ (t*0.3): Tag the batch against the plan's aspects (one turn)
  Injects: {← context.aspects_block}, {← context.papers_block}

```mermaid
flowchart TD
    %% catalog_drain v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_mission["□ load_mission ⑂"]
    no_mission(["◆ □ no_mission"])
    select["□ select ⑂"]
    load_batch["□ load_batch ⑂"]
    acquire["□ acquire ⑂"]
    tag_papers{{"▷ tag_papers ⑂"}}
    apply_tags["□ apply_tags ⑂"]
    release["□ release ⑂"]
    done(["◆ ∅ done"])

    style load_mission stroke-width:3px,stroke:#2d5a27

    load_mission -->|⑂ result.mission == None| no_mission
    load_mission -->|⑂ always| select
    select -->|⑂ result.batch_size › 0| load_batch
    select -->|⑂ always| done
    load_batch -->|⑂ result.batch_size › 0| acquire
    load_batch -->|⑂ always| release
    acquire -->|⑂ result.untagged › 0| tag_papers
    acquire -->|⑂ always| apply_tags
    tag_papers -->|⑂ always| apply_tags
    apply_tags -->|⑂ always| release
    release -->|⑂ always| done

    style no_mission fill:#ffcdd2,stroke:#b71c1c
    style done fill:#c8e6c9,stroke:#2d5a27
```

#### chat_control (v1)
*One middle-manager turn: decide (answer directly vs web search),
search when needed, compose the Markdown answer.*

**Tier:** `session_task` · **Returns:** `answer`
**Inputs:** ○ message · ○ charter · ◑ search_available
**Terminal:** ◆ success · ◆ failed
**Publishes:** ● chat_choice · ● raw_search_results · ● answer
**Effects:** ⟶ inference · mcp_connect
**Stats:** 6 steps · ▷ 2 inference · 3 ⑂ rule

**Prompts:**
- **decide** ▷ (): Decide: answer directly or search the web first
- **compose_answer** ▷ (t*0.6): Compose the Markdown answer for the project lead
  Injects: {← context.search_block}, {← input.message}, {← input.charter}

```mermaid
flowchart TD
    %% chat_control v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    route(["∅ route ⑂"])
    decide{{"▷ decide"}}
    run_search["□ run_search ⑂"]
    compose_answer{{"▷ compose_answer ⑂"}}
    done(["◆ ∅ done"])
    no_answer(["◆ ∅ no_answer"])

    style route stroke-width:3px,stroke:#2d5a27

    route -->|⑂ input.get⟮'search_available'⟯ == false| compose_answer
    route -->|⑂ always| decide
    run_search -->|⑂ always| compose_answer
    compose_answer -->|⑂ result.tokens_generated › 0| done
    compose_answer -->|⑂ always| no_answer

    style done fill:#c8e6c9,stroke:#2d5a27
    style no_answer fill:#ffcdd2,stroke:#b71c1c
```

#### consumer_session (v1)
*Interactive session driven by a consumer persona over a
pre-launched program. No shell: the model can only talk to the
product. The inference session outlives the PTY so the caller
can put the questionnaire to the same consumer.*

**Tier:** `session_task` · **Returns:** `terminal_output`, `inference_session_id`, `launch_command`, `terminal_failure`
**Inputs:** ○ execution_persona · ○ working_directory · ○ launch_command · ◑ environment_vars · ◑ expected_prompt
**Terminal:** ◆ success · ◆ failed
**Publishes:** ● mcp_connection_id · ● mcp_session_id · ● inference_session_id · ● session_history · ● launch_command · ● terminal_failure · ● inference_response · ● planned_action · ● close_question_pending · ● close_questions (+1 more)
**Effects:** ⟶ inference · mcp_call_tool · mcp_connect · start_inference_session · venv_env_overrides
**Stats:** 6 steps · ▷ 1 inference · 3 ⑂ rule

**Prompts:**
- **plan_interaction** ▷ (): Consumer decides what to do next — type something, or stop

```mermaid
flowchart TD
    %% consumer_session v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    start_session["□ start_session ⑂"]
    plan_interaction{{"▷ plan_interaction"}}
    execute_interaction["□ execute_interaction ⑂"]
    confirm_close["□ confirm_close ⑂"]
    close_session(["◆ □ close_session"])
    close_failure(["◆ □ close_failure"])

    style start_session stroke-width:3px,stroke:#2d5a27

    start_session -->|⑂ result.session_started == true| plan_interaction
    start_session -->|⑂ always| close_failure
    execute_interaction -->|⑂ result.session_done == true| confirm_close
    execute_interaction -->|⑂ result.stuck_detected == true| close_session
    execute_interaction -->|⑂ result.process_exited == true| confirm_close
    execute_interaction -->|⑂ result.command_sent == true| plan_interaction
    execute_interaction -->|⑂ result.refused == true| plan_interaction
    execute_interaction -->|⑂ always| close_failure
    confirm_close -->|⑂ result.question_asked == true| plan_interaction
    confirm_close -->|⑂ always| close_session

    style close_session fill:#c8e6c9,stroke:#2d5a27
    style close_failure fill:#ffcdd2,stroke:#b71c1c
```

#### create (v2)
*Create a new source file. Uses file_context projection for
architecture-guided dependency content, generates content via
inference, writes to disk. Called by file_ops when the target
file does not exist.*

**Tier:** `session_task` · **Returns:** `files_changed`, `edit_failure`
**Inputs:** ○ mission_id · ○ goal_id · ○ target_file_path · ○ flow_directive · ○ file_context · ◑ prompt_variant
**Terminal:** ◆ success · ◆ failed
**Publishes:** ● inference_response · ● files_changed · ● edit_failure
**Effects:** ⟶ inference · 𓉗 file read
**Stats:** 6 steps · ▷ 2 inference · 2 ⑂ rule

**Prompts:**
- **generate_content** ▷ (): Generate file content
- **generate_tests** ▷ (): Generate test file content

```mermaid
flowchart TD
    %% create v2

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    select_prompt(["∅ select_prompt ⑂"])
    generate_content{{"▷ generate_content"}}
    generate_tests{{"▷ generate_tests"}}
    write_files["□ write_files ⑂"]
    done(["◆ ∅ done"])
    failed(["◆ □ failed"])

    style select_prompt stroke-width:3px,stroke:#2d5a27

    select_prompt -->|⑂ input.get⟮'prompt_variant'⟯ == 'test_generation'| generate_tests
    select_prompt -->|⑂ always| generate_content
    write_files -->|⑂ result.files_written › 0| done
    write_files -->|⑂ always| failed

    style done fill:#c8e6c9,stroke:#2d5a27
    style failed fill:#ffcdd2,stroke:#b71c1c
```

#### curate_drain (v1)
*Review + pack one seat-sized extracted paper through the curator
gates on an idle batched text seat. Runs as a worker-pool lane;
mission-clean; returns an attempt summary.*

**Tier:** `session_task` · **Returns:** `work_units`, `curate_drain_summary`
**Inputs:** ○ working_directory
**Terminal:** ◆ success
**Publishes:** ● curate_drain_summary
**Stats:** 2 steps · 1 ⑂ rule

```mermaid
flowchart TD
    %% curate_drain v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    drain["□ drain ⑂"]
    done(["◆ ∅ done"])

    style drain stroke-width:3px,stroke:#2d5a27

    drain -->|⑂ always| done

    style done fill:#c8e6c9,stroke:#2d5a27
```

#### curate_gate (v1)
*Deterministic curation gate: every extracted paper terminal,
corpus.json built. The dataset + key registry are the next
stage's input contract; zero silent inclusions by construction.*

**Tier:** `session_task` · **Returns:** `pending_curation`, `gate_failure_reason`
**Inputs:** ○ mission_id · ○ working_directory
**Terminal:** ◆ success · ◆ failed
**Publishes:** ● pending_curation · ● gate_failure_reason
**Effects:** 𓉗 file read
**Stats:** 4 steps · 2 ⑂ rule

```mermaid
flowchart TD
    %% curate_gate v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    check["□ check ⑂"]
    build_corpus["□ build_corpus ⑂"]
    gate_pass(["◆ ∅ gate_pass"])
    gate_fail(["◆ ∅ gate_fail"])

    style check stroke-width:3px,stroke:#2d5a27

    check -->|⑂ result.gate_passed == true| build_corpus
    check -->|⑂ always| gate_fail
    build_corpus -->|⑂ result.built == true| gate_pass
    build_corpus -->|⑂ always| gate_fail

    style gate_pass fill:#c8e6c9,stroke:#2d5a27
    style gate_fail fill:#ffcdd2,stroke:#b71c1c
```

#### data_patch (v1)
*Surgical path-scoped edit of a data file via data_ops. Translates
the prose change_spec into structured operations (set/add/remove/move at
RFC-6901 pointers), dry-runs them, and writes the result — preserving
comments and key order. Falls back to full rewrite on any miss.*

**Tier:** `session_task` · **Returns:** `files_changed`, `edit_summary`, `data_files_changed`, `data_edit`
**Inputs:** ○ target_file_path · ○ file_content · ○ flow_directive · ◑ change_spec · ◑ file_context
**Terminal:** ◆ success · ◆ no_change · ◆ full_rewrite_requested
**Publishes:** ● data_patched_text · ● data_ops_summary · ● data_ops_authored · ● data_edit · ● files_changed · ● edit_summary · ● data_files_changed
**Effects:** 𓉗 file read · ⟶ inference
**Stats:** 5 steps · 2 ⑂ rule

```mermaid
flowchart TD
    %% data_patch v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    translate_ops["□ translate_ops ⑂"]
    apply_ops["□ apply_ops ⑂"]
    finalize(["◆ ∅ finalize"])
    no_change(["◆ ∅ no_change"])
    request_rewrite(["◆ ∅ request_rewrite"])

    style translate_ops stroke-width:3px,stroke:#2d5a27

    translate_ops -->|⑂ result.ops_ready == true| apply_ops
    translate_ops -->|⑂ result.status == 'no_change'| no_change
    translate_ops -->|⑂ always| request_rewrite
    apply_ops -->|⑂ result.status == 'success'| finalize
    apply_ops -->|⑂ always| request_rewrite

    style finalize fill:#c8e6c9,stroke:#2d5a27
```

#### deep_research (v1)
*Parallel stateless research sweep: decompose the brief into independent
angles, fan them out (search+condense per angle) on the batched engine,
reflect on the merged ledger between waves, synthesize with citations.*

**Tier:** `session_task` · **Returns:** `research_summary`, `sufficient`, `queries_run`
**Inputs:** ○ brief · ◑ working_directory
**Terminal:** ◆ success · ◆ deferred
**Publishes:** ● research_brief · ● research_candidates · ● research_angles · ● research_ledger · ● research_wave_n · ● research_queries_run · ● research_summary · ● research_sufficient · ● research_wave_hits · ● queries_run
**Effects:** mcp_connect · ⟶ inference
**Stats:** 9 steps · 7 ⑂ rule

```mermaid
flowchart TD
    %% deep_research v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    decompose["□ decompose ⑂"]
    select["□ select ⑂"]
    wave["□ wave ⑂"]
    verify["□ verify ⑂"]
    merge_reflect["□ merge_reflect ⑂"]
    check_budget(["∅ check_budget ⑂"])
    synthesize["□ synthesize ⑂"]
    done(["◆ ∅ done"])
    unavailable(["◆ ∅ unavailable"])

    style decompose stroke-width:3px,stroke:#2d5a27

    decompose -->|⑂ result.research_started == true| select
    decompose -->|⑂ always| unavailable
    select -->|⑂ result.n_selected › 0| wave
    select -->|⑂ always| synthesize
    wave -->|⑂ always| verify
    verify -->|⑂ always| merge_reflect
    merge_reflect -->|⑂ result.sufficient == true| synthesize
    merge_reflect -->|⑂ result.n_gaps == 0| synthesize
    merge_reflect -->|⑂ always| check_budget
    check_budget -->|⑂ context.research_wave_n ›= 3| synthesize
    check_budget -->|⑂ always| select
    synthesize -->|⑂ always| done

    style done fill:#c8e6c9,stroke:#2d5a27
```

#### deep_search (v1)
*Bounded reflect-and-refine web-research loop: name the missing fact,
search it, condense the hits into the session, repeat, then synthesize a
grounded summary. The shared deep-search primitive.*

**Tier:** `session_task` · **Returns:** `research_summary`, `sufficient`, `queries_run`
**Inputs:** ○ brief
**Terminal:** ◆ success · ◆ deferred
**Publishes:** ● inference_session_id · ● search_session_id · ● search_round · ● search_corrections · ● search_queries_run · ● search_budget · ● research_summary · ● search_sufficient · ● search_choice · ● raw_search_results (+3 more)
**Effects:** end_inference_session · ⟶ inference · mcp_connect · session_inference · start_inference_session
**Stats:** 9 steps · ▷ 1 inference · 6 ⑂ rule

**Prompts:**
- **reflect** ▷ (): Name the missing fact → search it, or conclude done

```mermaid
flowchart TD
    %% deep_search v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    start_session["□ start_session ⑂"]
    reflect{{"▷ reflect"}}
    do_search["□ do_search ⑂"]
    condense["□ condense ⑂"]
    check_budget(["∅ check_budget ⑂"])
    synthesize["□ synthesize ⑂"]
    end_session["□ end_session ⑂"]
    done(["◆ ∅ done"])
    unavailable(["◆ ∅ unavailable"])

    style start_session stroke-width:3px,stroke:#2d5a27

    start_session -->|⑂ result.session_started == true| reflect
    start_session -->|⑂ always| unavailable
    do_search -->|⑂ result.has_hits == true| condense
    do_search -->|⑂ always| check_budget
    condense -->|⑂ always| check_budget
    check_budget -->|⑂ context.get⟮'search_round', 0⟯ ›= 4 or context.get⟮'search_corrections', 0⟯ ›= 3| synthesize
    check_budget -->|⑂ always| reflect
    synthesize -->|⑂ always| end_session
    end_session -->|⑂ always| done

    style done fill:#c8e6c9,stroke:#2d5a27
```

#### discover_drain (v1)
*One discovery round for the charter the milestones most need,
merged into the databank and booked in the discovery state.*

**Tier:** `session_task` · **Returns:** `discover_summary`
**Inputs:** ○ working_directory
**Terminal:** ◆ failed · ◆ success
**Publishes:** ● mission · ● events · ● discover_target · ● discovery_stats · ● discover_summary
**Sub-flows:** ↳ discover_round
**Effects:** →𓇴 load mission · →𓇴 read events
**Stats:** 6 steps · 4 ⑂ rule

```mermaid
flowchart TD
    %% discover_drain v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_mission["□ load_mission ⑂"]
    no_mission(["◆ □ no_mission"])
    select["□ select ⑂"]
    round[["↳ round ⑂"]]
    record["□ record ⑂"]
    done(["◆ ∅ done"])

    style load_mission stroke-width:3px,stroke:#2d5a27

    load_mission -->|⑂ result.mission == None| no_mission
    load_mission -->|⑂ always| select
    select -->|⑂ result.selected == true| round
    select -->|⑂ always| done
    round -->|⑂ always| record
    record -->|⑂ always| done

    style no_mission fill:#ffcdd2,stroke:#b71c1c
    style done fill:#c8e6c9,stroke:#2d5a27
```

#### discover_round (v1)
*One scholarly discovery round for one aspect: refine queries,
search, snowball, merge candidates into the databank.*

**Tier:** `session_task` · **Returns:** `discovery_stats`, `directive_report`
**Inputs:** ○ aspect_name · ○ working_directory · ◑ aspect_description · ◑ seed_queries · ◑ coverage_target · ◑ have_count · ◑ corpus_languages
**Terminal:** ◆ success
**Publishes:** ● prior_queries · ● inference_response · ● search_queries · ● raw_candidates · ● discovery_stats · ● directive_report
**Effects:** ⟶ inference
**Stats:** 7 steps · ▷ 1 inference · 6 ⑂ rule

**Prompts:**
- **refine_queries** ▷ (t*0.5): Refine scholarly queries for the aspect
  Injects: {← context.prior_queries}, {← input.aspect_name}, {← input.aspect_description}, {← input.seed_queries}, {← input.coverage_target} (+2 more)

```mermaid
flowchart TD
    %% discover_round v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    load_history["□ load_history ⑂"]
    refine_queries{{"▷ refine_queries ⑂"}}
    extract_queries["□ extract_queries ⑂"]
    search["□ search ⑂"]
    snowball["□ snowball ⑂"]
    merge["□ merge ⑂"]
    done(["◆ ∅ done"])

    style load_history stroke-width:3px,stroke:#2d5a27

    load_history -->|⑂ always| refine_queries
    refine_queries -->|⑂ result.tokens_generated › 0| extract_queries
    refine_queries -->|⑂ always| search
    extract_queries -->|⑂ always| search
    search -->|⑂ always| snowball
    snowball -->|⑂ always| merge
    merge -->|⑂ always| done

    style done fill:#c8e6c9,stroke:#2d5a27
```

#### escalate (v1)
*Bounded READ-ONLY recovery loop for a failed deterministic step:
read/run/propose with a small budget, then conclude resolved
(invoker re-validates) or
deferred (invoker's failure path). The shared escalation primitive.*

**Tier:** `session_task` · **Returns:** `escalation_summary`, `escalation_started`
**Inputs:** ○ failure_evidence · ○ expected_outcome · ◑ target_file_path · ◑ invoking_flow · ◑ force_consult
**Terminal:** ◆ resolved · ◆ deferred
**Publishes:** ● inference_session_id · ● escalation_session_id · ● escalation_started · ● escalation_turn · ● escalation_corrections · ● escalation_choice_arg · ● escalation_choice · ● inference_response · ● escalation_last_exit · ● escalation_proposals (+2 more)
**Sub-flows:** ↳ deep_search
**Effects:** end_inference_session · ⟶ inference · 𓉗 file read · session_inference · start_inference_session
**Stats:** 17 steps · ▷ 3 inference · 12 ⑂ rule

**Prompts:**
- **work** ▷ (): Pick one action: read a file, run a command, propose a fix, research, consult, or conclude
- **draft_proposal** ▷ (): Write the complete proposed file for the propose_fix pick (recorded, never written)
- **do_consult** ▷ (0.4): Put the situation + question to the supervising boss model
  Injects: {← context.escalation_choice_arg}, {← input.failure_evidence}, {← input.expected_outcome}

```mermaid
flowchart TD
    %% escalate v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    start_session["□ start_session ⑂"]
    work{{"▷ work"}}
    draft_proposal{{"▷ draft_proposal"}}
    do_read["□ do_read ⑂"]
    do_run["□ do_run ⑂"]
    do_propose["□ do_propose ⑂"]
    do_web_search[["↳ do_web_search ⑂"]]
    fold_search["□ fold_search ⑂"]
    do_consult{{"▷ do_consult ⑂"}}
    fold_consult["□ fold_consult ⑂"]
    check_budget(["∅ check_budget ⑂"])
    conclude["□ conclude ⑂"]
    end_session_resolved["□ end_session_resolved ⑂"]
    end_session_deferred["□ end_session_deferred ⑂"]
    resolved(["◆ ∅ resolved"])
    deferred(["◆ ∅ deferred"])
    deferred_no_session(["◆ ∅ deferred_no_session"])

    style start_session stroke-width:3px,stroke:#2d5a27

    start_session -->|⑂ result.session_started == true and result.force_consult == true| do_consult
    start_session -->|⑂ result.session_started == true| work
    start_session -->|⑂ always| deferred_no_session
    do_read -->|⑂ always| check_budget
    do_run -->|⑂ always| check_budget
    do_propose -->|⑂ always| check_budget
    do_web_search -->|⑂ always| fold_search
    fold_search -->|⑂ always| check_budget
    do_consult -->|⑂ always| fold_consult
    fold_consult -->|⑂ always| check_budget
    check_budget -->|⑂ context.get⟮'escalation_turn', 0⟯ ›= 6 or context.get⟮'escalation_corrections', 0⟯ ›= 4| conclude
    check_budget -->|⑂ always| work
    conclude -->|⑂ result.outcome == 'resolved'| end_session_resolved
    conclude -->|⑂ always| end_session_deferred
    end_session_resolved -->|⑂ always| resolved
    end_session_deferred -->|⑂ always| deferred

```

#### extract_gate (v1)
*Deterministic extraction gate: every OA PDF terminal. The
per-record extraction_quality distribution is the stage's
scorecard and the dataset stage's input contract.*

**Tier:** `session_task` · **Returns:** `pending_extractions`
**Inputs:** ○ mission_id · ○ working_directory
**Terminal:** ◆ success · ◆ failed
**Publishes:** ● pending_extractions
**Stats:** 3 steps · 1 ⑂ rule

```mermaid
flowchart TD
    %% extract_gate v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    check["□ check ⑂"]
    gate_pass(["◆ ∅ gate_pass"])
    gate_fail(["◆ ∅ gate_fail"])

    style check stroke-width:3px,stroke:#2d5a27

    check -->|⑂ result.gate_passed == true| gate_pass
    check -->|⑂ always| gate_fail

    style gate_pass fill:#c8e6c9,stroke:#2d5a27
    style gate_fail fill:#ffcdd2,stroke:#b71c1c
```

#### figtext_drain (v1)
*Describe a bounded, claimed slice of undescribed figures through
the fig_review pipeline on muse's vision contexts. Runs as a
worker-pool lane; mission-clean; returns an attempt summary.*

**Tier:** `session_task` · **Returns:** `work_units`, `figtext_summary`
**Inputs:** ○ working_directory
**Terminal:** ◆ success
**Publishes:** ● figtext_summary
**Stats:** 2 steps · 1 ⑂ rule

```mermaid
flowchart TD
    %% figtext_drain v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    drain["□ drain ⑂"]
    done(["◆ ∅ done"])

    style drain stroke-width:3px,stroke:#2d5a27

    drain -->|⑂ always| done

    style done fill:#c8e6c9,stroke:#2d5a27
```

#### oa_recover_drain (v1)
*Walk a bounded slice of oa_unresolved papers through Wayback,
citation_pdf_url, and CORE-by-DOI recovery routes, plus a few stale
acquisition retries and monthly re-checks of earlier misses. A
success flips the record to oa_pdf so the OCR lane picks it up.*

**Tier:** `session_task` · **Returns:** `recover_summary`
**Inputs:** ○ working_directory
**Terminal:** ◆ success
**Publishes:** ● recover_summary
**Stats:** 2 steps · 1 ⑂ rule

```mermaid
flowchart TD
    %% oa_recover_drain v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    drain["□ drain ⑂"]
    done(["◆ ∅ done"])

    style drain stroke-width:3px,stroke:#2d5a27

    drain -->|⑂ always| done

    style done fill:#c8e6c9,stroke:#2d5a27
```

#### ocr_drain (v1)
*Drain a bounded, claimed slice of the OCR backlog through the
resident paddle model. Runs as a worker-pool lane;
mission-clean; returns an attempt summary.*

**Tier:** `session_task` · **Returns:** `work_units`, `ocr_summary`
**Inputs:** ○ working_directory
**Terminal:** ◆ success
**Publishes:** ● ocr_summary
**Stats:** 2 steps · 1 ⑂ rule

```mermaid
flowchart TD
    %% ocr_drain v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    drain["□ drain ⑂"]
    done(["◆ ∅ done"])

    style drain stroke-width:3px,stroke:#2d5a27

    drain -->|⑂ always| done

    style done fill:#c8e6c9,stroke:#2d5a27
```

#### ocr_loop_drain (v1)
*Repair the next document held for collapsed OCR loops: a backup read
of each marked page, a splice at the marker, a judgement of the splice
against the page image. Returns an attempt summary.*

**Tier:** `session_task` · **Returns:** `ocr_loop_summary`
**Inputs:** ○ working_directory
**Terminal:** ◆ success
**Publishes:** ● ocr_loop_summary
**Stats:** 2 steps · 1 ⑂ rule

```mermaid
flowchart TD
    %% ocr_loop_drain v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    drain["□ drain ⑂"]
    done(["◆ ∅ done"])

    style drain stroke-width:3px,stroke:#2d5a27

    drain -->|⑂ always| done

    style done fill:#c8e6c9,stroke:#2d5a27
```

#### oversize_cut_drain (v1)
*Plan and apply a chapter cut for the smallest undecided document whose
curator floor exceeds the local seat: one escalated call for the unit
plan, the shared apply for the cut. Returns an attempt summary.*

**Tier:** `session_task` · **Returns:** `oversize_cut_summary`
**Inputs:** ○ working_directory
**Terminal:** ◆ success
**Publishes:** ● oversize_cut_summary
**Stats:** 2 steps · 1 ⑂ rule

```mermaid
flowchart TD
    %% oversize_cut_drain v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    drain["□ drain ⑂"]
    done(["◆ ∅ done"])

    style drain stroke-width:3px,stroke:#2d5a27

    drain -->|⑂ always| done

    style done fill:#c8e6c9,stroke:#2d5a27
```

#### patch (v3)
*Surgical AST-aware editing of the diagnose-named symbol plus
related symbols, spanning files when related_symbols are
file-qualified. Generates single-symbol bodies; the splicer
places each at AST-computed line offsets; each file is written
once as its queue drains. Relies on diagnose naming the exact
target_symbol and file_ops routing guaranteeing AST presence.*

**Tier:** `session_task` · **Returns:** `files_changed`, `edit_summary`, `bail_reason`, `needed_imports`
**Inputs:** ○ file_path · ○ file_content · ○ symbol_table · ○ target_symbol · ○ flow_directive · ○ change_spec · ◑ mode · ◑ file_context · ◑ working_directory · ◑ validation_errors · ◑ related_symbols
**Terminal:** ◆ success · ◆ bail · ◆ failed
**Publishes:** ● edit_session_id · ● file_content · ● file_path · ● mode · ● rewrite_queue · ● current_symbol · ● cross_file_queue · ● unresolved_symbols · ● files_changed · ● call_graph_block (+13 more)
**Sub-flows:** ↳ data_patch
**Effects:** end_inference_session · →𓇴 load mission · 𓉗 file read · 𓇴→ save mission · session_inference · start_inference_session
**Stats:** 11 steps · 8 ⑂ rule

```mermaid
flowchart TD
    %% patch v3

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    start_session["□ start_session ⑂"]
    begin_rewrite["□ begin_rewrite ⑂"]
    build_call_graph["□ build_call_graph ⑂"]
    rewrite_symbol["□ rewrite_symbol ⑂"]
    write_file["□ write_file ⑂"]
    advance_file["□ advance_file ⑂"]
    patch_data_file[["↳ patch_data_file ⑂"]]
    finalize(["◆ □ finalize"])
    capture_bail_reason["□ capture_bail_reason ⑂"]
    close_bail(["◆ □ close_bail"])
    session_failed(["◆ ∅ session_failed"])

    style start_session stroke-width:3px,stroke:#2d5a27

    start_session -->|⑂ result.session_started == true| begin_rewrite
    start_session -->|⑂ always| session_failed
    begin_rewrite -->|⑂ result.has_next == true| build_call_graph
    begin_rewrite -->|⑂ always| capture_bail_reason
    build_call_graph -->|⑂ always| rewrite_symbol
    rewrite_symbol -->|⑂ result.has_next == true| build_call_graph
    rewrite_symbol -->|⑂ always| write_file
    write_file -->|⑂ result.write_success == false| finalize
    write_file -->|⑂ always| advance_file
    advance_file -->|⑂ result.is_data_file == true| patch_data_file
    advance_file -->|⑂ result.has_next == true| build_call_graph
    advance_file -->|⑂ always| finalize
    patch_data_file -->|⑂ always| advance_file
    capture_bail_reason -->|⑂ always| close_bail

    style finalize fill:#c8e6c9,stroke:#2d5a27
    style session_failed fill:#ffcdd2,stroke:#b71c1c
```

#### patch_module (v1)
*Module-frame editor: the model edits a file's non-symbol frame
(imports, docstring, top-level, __main__) while function/class
bodies are preserved and spliced back deterministically. Fired for
import-class fixes the symbol patch can't express. Any splice
mismatch → full_rewrite_requested (file_ops falls back to rewrite).*

**Tier:** `session_task` · **Returns:** `files_changed`, `edit_summary`, `module_frame_edited`
**Inputs:** ○ target_file_path · ○ file_content · ○ flow_directive · ◑ module_directive · ◑ module_statement · ◑ change_spec · ◑ root_cause
**Terminal:** ◆ success · ◆ full_rewrite_requested · ◆ failed
**Publishes:** ● frame_text · ● preserved_bodies · ● model_frame · ● files_changed · ● edit_summary · ● module_frame_edited
**Effects:** ⟶ inference
**Stats:** 6 steps · 3 ⑂ rule

```mermaid
flowchart TD
    %% patch_module v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    prepare_frame["□ prepare_frame ⑂"]
    rewrite_frame["□ rewrite_frame ⑂"]
    splice["□ splice ⑂"]
    report_success(["◆ ∅ report_success"])
    request_rewrite(["◆ ∅ request_rewrite"])
    report_failure(["◆ ∅ report_failure"])

    style prepare_frame stroke-width:3px,stroke:#2d5a27

    prepare_frame -->|⑂ result.frame_ready == true| rewrite_frame
    prepare_frame -->|⑂ always| request_rewrite
    rewrite_frame -->|⑂ result.frame_edited == true| splice
    rewrite_frame -->|⑂ always| request_rewrite
    splice -->|⑂ result.status == 'success'| report_success
    splice -->|⑂ result.status == 'full_rewrite_requested'| request_rewrite
    splice -->|⑂ always| report_failure

    style report_success fill:#c8e6c9,stroke:#2d5a27
    style report_failure fill:#ffcdd2,stroke:#b71c1c
```

#### prepare_context (v4)
*Lightweight project scan. Walks the workspace to build a file
manifest and AST-based dependency map. Zero inference calls.
File content loading is handled by projection materializers
with architecture-guided selection.*

**Tier:** `session_task` · **Returns:** `project_manifest`, `repo_map_formatted`
**Inputs:** ○ working_directory · ○ task_description · ◑ target_file_path · ◑ name_every_file
**Terminal:** ◆ success
**Publishes:** ● project_manifest · ● repo_map_formatted
**Effects:** 𓉗 list dir · →𓇴 load mission · 𓉗 file read
**Stats:** 4 steps · 2 ⑂ rule

```mermaid
flowchart TD
    %% prepare_context v4

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    scan_workspace["□ scan_workspace ⑂"]
    build_repomap["□ build_repomap ⑂"]
    empty_project(["◆ ∅ empty_project"])
    complete(["◆ ∅ complete"])

    style scan_workspace stroke-width:3px,stroke:#2d5a27

    scan_workspace -->|⑂ result.file_count › 0| build_repomap
    scan_workspace -->|⑂ result.file_count == 0| empty_project
    build_repomap -->|⑂ always| complete

    style empty_project fill:#c8e6c9,stroke:#2d5a27
    style complete fill:#c8e6c9,stroke:#2d5a27
```

#### repack_drain (v1)
*Pack one accepted paper that still owes a pack, on the lane's remote
engine; book only a pack that passed the gates, leave every failure
for the muse lanes. With none owed, re-pack one booked partial pack's
missed windows and merge the passes. Mission-clean; returns an
attempt summary.*

**Tier:** `session_task` · **Returns:** `work_units`, `repack_drain_summary`
**Inputs:** ○ working_directory
**Terminal:** ◆ success
**Publishes:** ● repack_drain_summary
**Stats:** 2 steps · 1 ⑂ rule

```mermaid
flowchart TD
    %% repack_drain v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    drain["□ drain ⑂"]
    done(["◆ ∅ done"])

    style drain stroke-width:3px,stroke:#2d5a27

    drain -->|⑂ always| done

    style done fill:#c8e6c9,stroke:#2d5a27
```

#### research (v2)
*Search for information and summarize into dense, actionable text.
The caller provides a specific research_query. This flow plans
search queries, executes them, and returns a summary.*

**Tier:** `session_task` · **Returns:** `summary`, `queries_run`, `results_found`
**Inputs:** ○ research_query · ◑ research_context · ◑ max_results
**Terminal:** ◆ success · ◆ empty
**Publishes:** ● inference_response · ● search_queries · ● raw_search_results · ● research_summary
**Effects:** ⟶ inference · mcp_connect
**Stats:** 6 steps · ▷ 2 inference · 2 ⑂ rule

**Prompts:**
- **plan_queries** ▷ (): Generate up to 3 targeted search queries from the research question
- **summarize** ▷ (): Distill search results into dense, actionable guidance

```mermaid
flowchart TD
    %% research v2

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    plan_queries{{"▷ plan_queries"}}
    extract_queries["□ extract_queries ⑂"]
    search["□ search ⑂"]
    summarize{{"▷ summarize"}}
    done(["◆ ∅ done"])
    no_results(["◆ ∅ no_results"])

    style plan_queries stroke-width:3px,stroke:#2d5a27

    extract_queries -->|⑂ result.query_count › 0| search
    extract_queries -->|⑂ always| search
    search -->|⑂ result.results_found › 0| summarize
    search -->|⑂ always| no_results

    style done fill:#c8e6c9,stroke:#2d5a27
```

#### rewrite (v2)
*Replace an existing file's entire content via inference.
Uses file_context projection for target content and dependency
context. Generates a complete replacement and writes to disk.*

**Tier:** `session_task` · **Returns:** `files_changed`, `edit_failure`, `headline`, `edit_refused`
**Inputs:** ○ mission_id · ○ goal_id · ○ target_file_path · ○ flow_directive · ◑ working_directory · ◑ file_context · ◑ validation_errors · ◑ change_spec · ◑ module_directive
**Terminal:** ◆ failed · ◆ success
**Publishes:** ● target_file · ● headline · ● edit_refused · ● project_manifest · ● repo_map_formatted · ● context_request · ● drilldown_bodies · ● drilldown_picks · ● drilldown_feedback · ● drilldown_corrections (+3 more)
**Sub-flows:** ↳ prepare_context
**Effects:** ⟶ inference · 𓉗 file read
**Stats:** 9 steps · ▷ 2 inference · 4 ⑂ rule

**Prompts:**
- **offer_context_menu** ▷ (): Optionally pull full symbol bodies from related files before rewriting
- **generate_rewrite** ▷ (): Generate complete file replacement

```mermaid
flowchart TD
    %% rewrite v2

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    read_target["□ read_target ⑂"]
    too_large(["◆ □ too_large"])
    gather_context[["↳ gather_context ⑂"]]
    offer_context_menu{{"▷ offer_context_menu"}}
    fetch_symbol["□ fetch_symbol ⑂"]
    generate_rewrite{{"▷ generate_rewrite"}}
    write_file["□ write_file ⑂"]
    done(["◆ ∅ done"])
    failed(["◆ □ failed"])

    style read_target stroke-width:3px,stroke:#2d5a27

    read_target -->|⑂ result.get⟮'whole_rewrite_fits', True⟯ == False| too_large
    read_target -->|⑂ always| gather_context
    gather_context -->|⑂ always| offer_context_menu
    fetch_symbol -->|⑂ result.refused_again == true| generate_rewrite
    fetch_symbol -->|⑂ always| offer_context_menu
    write_file -->|⑂ result.files_written › 0| done
    write_file -->|⑂ always| failed

    style too_large fill:#ffcdd2,stroke:#b71c1c
    style done fill:#c8e6c9,stroke:#2d5a27
    style failed fill:#ffcdd2,stroke:#b71c1c
```

#### run_commands (v2)
*Execute shell commands deterministically via MCP terminal.
Start PTY session, run each command in sequence, capture output,
close. Zero inference.*

**Tier:** `session_task` · **Returns:** `output`, `exit_codes`, `all_passed`, `terminal_failure`
**Inputs:** ○ commands · ○ working_directory · ◑ timeout · ◑ environment_vars · ◑ stop_on_error
**Terminal:** ◆ success · ◆ failed
**Publishes:** ● mcp_connection_id · ● mcp_session_id · ● terminal_failure · ● terminal_output · ● exit_codes · ● all_passed
**Effects:** end_inference_session · mcp_call_tool · mcp_connect · start_inference_session · venv_env_overrides
**Stats:** 4 steps · 2 ⑂ rule

```mermaid
flowchart TD
    %% run_commands v2

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    start_terminal["□ start_terminal ⑂"]
    execute_commands["□ execute_commands ⑂"]
    close_session(["◆ □ close_session"])
    close_failure(["◆ □ close_failure"])

    style start_terminal stroke-width:3px,stroke:#2d5a27

    start_terminal -->|⑂ result.session_started == true| execute_commands
    start_terminal -->|⑂ always| close_failure
    execute_commands -->|⑂ always| close_session

    style close_session fill:#c8e6c9,stroke:#2d5a27
    style close_failure fill:#ffcdd2,stroke:#b71c1c
```

#### run_session (v3)
*Interactive terminal session driven by an execution persona.
The model acts as a user — tries things, observes, adapts.
Multi-turn with memoryful inference session. Uses PTY via MCP
for true interactive program support.

The inference session is kept alive after the PTY closes so
the calling flow can run evaluation in the same KV cache context.
The caller is responsible for ending the inference session.*

**Tier:** `session_task` · **Returns:** `terminal_output`, `terminal_failure`, `inference_session_id`, `launch_command`
**Inputs:** ○ execution_persona · ○ working_directory · ◑ environment_vars · ◑ expected_prompt
**Terminal:** ◆ success · ◆ failed
**Publishes:** ● mcp_connection_id · ● mcp_session_id · ● inference_session_id · ● session_history · ● terminal_failure · ● inference_response · ● planned_action · ● launch_command · ● close_question_pending · ● close_questions (+1 more)
**Effects:** ⟶ inference · mcp_call_tool · mcp_connect · start_inference_session · venv_env_overrides
**Stats:** 7 steps · ▷ 2 inference · 3 ⑂ rule

**Prompts:**
- **plan_interaction** ▷ (): Model decides what to do next — shell command, write a file, send input, relaunch, or close
- **compose_file** ▷ (): Write the complete content of the file the write_file pick named

```mermaid
flowchart TD
    %% run_session v3

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    start_session["□ start_session ⑂"]
    plan_interaction{{"▷ plan_interaction"}}
    compose_file{{"▷ compose_file"}}
    execute_interaction["□ execute_interaction ⑂"]
    confirm_close["□ confirm_close ⑂"]
    close_session(["◆ □ close_session"])
    close_failure(["◆ □ close_failure"])

    style start_session stroke-width:3px,stroke:#2d5a27

    start_session -->|⑂ result.session_started == true| plan_interaction
    start_session -->|⑂ always| close_failure
    execute_interaction -->|⑂ result.session_done == true| confirm_close
    execute_interaction -->|⑂ result.stuck_detected == true| close_session
    execute_interaction -->|⑂ result.process_exited == true| confirm_close
    execute_interaction -->|⑂ result.command_sent == true| plan_interaction
    execute_interaction -->|⑂ result.refused == true| plan_interaction
    execute_interaction -->|⑂ always| close_failure
    confirm_close -->|⑂ result.question_asked == true| plan_interaction
    confirm_close -->|⑂ always| close_session

    style close_session fill:#c8e6c9,stroke:#2d5a27
    style close_failure fill:#ffcdd2,stroke:#b71c1c
```

#### set_env (v2)
*Detect project validation tooling. Scans the project, makes one
inference call to determine language-appropriate syntax, lint,
and format commands, and persists to .agent/env.json.*

**Tier:** `session_task` · **Returns:** `env_detected`
**Inputs:** ○ working_directory · ○ mission_id · ◑ target_file_path
**Terminal:** ◆ success · ◆ failed
**Publishes:** ● project_manifest · ● inference_response · ● env_config
**Effects:** ⟶ inference · 𓉗 list dir · →𓇴 load mission · 𓉗 file read · 𓉗 file write
**Stats:** 5 steps · ▷ 1 inference · 2 ⑂ rule

**Prompts:**
- **detect_tooling** ▷ (): Infer validation commands for this project's languages

```mermaid
flowchart TD
    %% set_env v2

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    scan["□ scan ⑂"]
    detect_tooling{{"▷ detect_tooling"}}
    persist_env["□ persist_env ⑂"]
    done(["◆ ∅ done"])
    failed(["◆ ∅ failed"])

    style scan stroke-width:3px,stroke:#2d5a27

    scan -->|⑂ always| detect_tooling
    persist_env -->|⑂ result.env_saved == true| done
    persist_env -->|⑂ always| done

    style done fill:#c8e6c9,stroke:#2d5a27
    style failed fill:#ffcdd2,stroke:#b71c1c
```

#### table_triage_drain (v1)
*Read a bounded slice of one accepted paper's OCR'd tables against
their pages on muse's vision path, keep the corrections the gate
accepts in the paper's sidecar, and release the paper's pack when
every table has an outcome. Mission-clean; returns an attempt summary.*

**Tier:** `session_task` · **Returns:** `work_units`, `table_triage_summary`
**Inputs:** ○ working_directory
**Terminal:** ◆ success
**Publishes:** ● table_triage_summary
**Stats:** 2 steps · 1 ⑂ rule

```mermaid
flowchart TD
    %% table_triage_drain v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    drain["□ drain ⑂"]
    done(["◆ ∅ done"])

    style drain stroke-width:3px,stroke:#2d5a27

    drain -->|⑂ always| done

    style done fill:#c8e6c9,stroke:#2d5a27
```

#### translate_drain (v1)
*Translate one claimed extract_lingual paper to English on muse
text seats, verify with the deterministic gate, and book it back
as extracted (md_en_path) or translate_failed with reasons.*

**Tier:** `session_task` · **Returns:** `work_units`, `translate_summary`
**Inputs:** ○ working_directory
**Terminal:** ◆ success
**Publishes:** ● translate_summary
**Effects:** 𓉗 file read · ⟶ inference
**Stats:** 2 steps · 1 ⑂ rule

```mermaid
flowchart TD
    %% translate_drain v1

    subgraph Legend[" "]
        L1["▷ Inference  □ Action  ↳ Sub-flow  ∅ Noop"]
        L2["⑂ Rule resolver  ◆ Terminal  ⟲ Tail-call"]
    end
    style Legend fill:#f5f5f5,stroke:#ccc,stroke-width:1px
    style L1 fill:#f5f5f5,stroke:none,color:#555
    style L2 fill:#f5f5f5,stroke:none,color:#555

    drain["□ drain ⑂"]
    done(["◆ ∅ done"])

    style drain stroke-width:3px,stroke:#2d5a27

    drain -->|⑂ always| done

    style done fill:#c8e6c9,stroke:#2d5a27
```


## Context Key Dictionary

| Key | Published By | Consumed By | Consumers | Audit Flags |
|-----|-------------|-------------|-----------|-------------|
| `acceptance_needs_derive` | `interact.load_stored_checks`, `interact.reconcile_acceptance` |  | 0 | never_consumed |
| `acceptance_ok` | `interact.acceptance_verdict`, `interact.reconcile_acceptance` |  | 0 | never_consumed |
| `acceptance_vetoed` | `interact.reconcile_acceptance` | `interact.compile_report_failure` | 1 | single_consumer |
| `all_passed` | `run_commands.execute_commands`, `interact.run_deterministic`, `project_ops.run_installs` | `interact.evaluate_deterministic` | 1 | single_consumer |
| `already_rewritten` | `patch.rewrite_symbol` | `patch.rewrite_symbol`, `patch.write_file` | 2 | single_consumer |
| `already_rewritten_block` |  | `patch.rewrite_symbol` | 1 | — |
| `answer` | `chat_control.compose_answer` | `chat_control.done` | 1 | single_consumer |
| `architecture` | `design_and_plan.parse_architecture`, `design_and_plan.parse_architecture_reconcile` | `design_and_plan.derive_goals` | 1 | single_consumer |
| `author_test_brief` | `diagnose_issue.author_test_gate` | `diagnose_issue.author_test` | 1 | single_consumer |
| `bail_reason` | `diagnose_issue.conclude`, `file_ops.check_module_fix`, `file_ops.remove_module_line` (+3) | `diagnose_issue.compile_report_failure`, `file_ops.compile_report_failure`, `file_ops.compile_report_bail` (+2) | 5 | — |
| `batch_check_results` | `build_structure.run_batch_checks`, `build_structure.run_type_check`, `build_structure_session.check_file` (+8) | `build_structure.run_type_check`, `build_structure.apply_results`, `build_structure_session.check_file` (+9) | 12 | — |
| `batch_manifest` | `build_structure.slice_and_write`, `build_structure_session.next_file`, `build_contracts.parse_contracts` (+8) | `build_structure.apply_results`, `build_structure_session.apply_results`, `build_contracts.apply_results` (+2) | 5 | — |
| `biblio_mine_summary` | `biblio_drain.mine` |  | 0 | never_consumed |
| `biblio_summary` | `biblio_drain.walk` | `biblio_drain.done` | 1 | single_consumer |
| `binding_vocabulary` | `build_structure_session.next_file` | `build_structure_session.generate_file`, `build_structure_session.repair_file` | 2 | single_consumer |
| `call_graph_block` | `patch.build_call_graph` | `patch.rewrite_symbol` | 1 | single_consumer |
| `catalog_batch` | `catalog_drain.load_batch`, `catalog_drain.acquire` | `catalog_drain.acquire`, `catalog_drain.tag_papers`, `catalog_drain.apply_tags` | 3 | single_consumer |
| `catalog_keys` | `catalog_drain.select` | `catalog_drain.load_batch`, `catalog_drain.release` | 2 | single_consumer |
| `catalog_summary` | `catalog_drain.release` | `catalog_drain.done` | 1 | single_consumer |
| `change_spec` | `diagnose_issue.conclude`, `diagnose_issue.systemic_scan` | `add_symbol.generate_new_symbol`, `diagnose_issue.systemic_scan`, `diagnose_issue.author_test_gate` (+3) | 6 | — |
| `chat_choice` | `chat_control.decide` | `chat_control.compose_answer` | 1 | single_consumer |
| `chat_choice_arg` |  | `chat_control.run_search`, `chat_control.compose_answer` | 2 | — |
| `close_question_pending` | `consumer_session.execute_interaction`, `consumer_session.confirm_close`, `run_session.execute_interaction` (+1) | `consumer_session.execute_interaction`, `consumer_session.confirm_close`, `run_session.execute_interaction` (+1) | 4 | — |
| `close_questions` | `consumer_session.confirm_close`, `run_session.confirm_close` | `consumer_session.confirm_close`, `run_session.confirm_close` | 2 | — |
| `conclusion_refuted` | `diagnose_issue.conclude` | `diagnose_issue.conclude` | 1 | single_consumer |
| `conclusion_rejected` | `diagnose_issue.conclude` | `diagnose_issue.compile_report_failure` | 1 | single_consumer |
| `condense_unavailable` | `deep_search.condense` | `deep_search.condense` | 1 | single_consumer |
| `consumer_charter` | `polish_gate.split_brief` | `polish_gate.consumer_run` | 1 | single_consumer |
| `contention_brief` | `replan.gather_contention` | `replan.resolve_contention`, `replan.rule_on_reversal` | 2 | single_consumer |
| `contention_pair` | `replan.gather_contention` | `replan.apply_reversal_ruling`, `replan.apply_contention` | 2 | single_consumer |
| `context_request` | `rewrite.offer_context_menu` |  | 0 | never_consumed |
| `context_request_arg` |  | `rewrite.fetch_symbol` | 1 | — |
| `contract_feedback` | `build_contracts.parse_contracts`, `build_contracts.apply_review`, `build_structure_contracted.parse_contracts` (+2) | `build_contracts.author_contracts`, `build_structure_contracted.author_contracts`, `build_structure_integrated.author_contracts` | 3 | — |
| `contract_revision` | `build_contracts.parse_contracts`, `build_contracts.apply_review`, `build_structure_contracted.parse_contracts` (+2) | `build_contracts.parse_contracts`, `build_contracts.apply_review`, `build_structure_contracted.parse_contracts` (+2) | 5 | — |
| `contract_set` | `build_contracts.parse_contracts`, `build_structure_contracted.parse_contracts`, `build_structure_integrated.parse_contracts` | `build_contracts.review_contracts`, `build_contracts.apply_review`, `build_contracts.fan_out_workers` (+9) | 12 | — |
| `coverage_report` | `research_gate.coverage_check` | `research_gate.apply_results` | 1 | single_consumer |
| `cross_file_queue` | `patch.begin_rewrite`, `patch.advance_file` | `patch.advance_file` | 1 | single_consumer |
| `cross_file_summary` | `quality_gate.cross_file_check` | `quality_gate.plan_checks`, `quality_gate.summarize` | 2 | single_consumer |
| `curate_drain_summary` | `curate_drain.drain` | `curate_drain.done` | 1 | single_consumer |
| `curate_state` | `curate_paper.ingest_review`, `curate_paper.pack_data` | `curate_paper.pack_data`, `curate_paper.book_result` | 2 | single_consumer |
| `current_file` | `build_structure_session.next_file` | `build_structure_session.generate_file`, `build_structure_session.write_file`, `build_structure_session.check_file` (+2) | 5 | single_consumer |
| `current_symbol` | `add_symbol.prepare`, `patch.begin_rewrite`, `patch.rewrite_symbol` (+1) | `add_symbol.generate_new_symbol`, `patch.build_call_graph`, `patch.rewrite_symbol` (+1) | 4 | — |
| `data_edit` | `data_patch.translate_ops`, `data_patch.apply_ops`, `patch.advance_file` (+1) | `patch.advance_file`, `patch.finalize` | 2 | single_consumer |
| `data_files_changed` | `data_patch.apply_ops`, `patch.advance_file`, `patch.patch_data_file` | `patch.advance_file`, `patch.finalize` | 2 | single_consumer |
| `data_hop_edits` | `patch.advance_file` | `patch.advance_file`, `patch.finalize` | 2 | single_consumer |
| `data_hop_files` | `patch.advance_file` | `patch.advance_file`, `patch.finalize` | 2 | single_consumer |
| `data_ops_authored` | `data_patch.translate_ops` | `data_patch.apply_ops` | 1 | single_consumer |
| `data_ops_summary` | `data_patch.translate_ops` | `data_patch.apply_ops` | 1 | single_consumer |
| `data_patched_text` | `data_patch.translate_ops` | `data_patch.apply_ops` | 1 | single_consumer |
| `data_registry` | `build_contracts.store_data_registry`, `build_structure_contracted.store_data_registry`, `build_structure_integrated.store_data_registry` | `build_structure_session.next_file`, `build_structure_session.check_file`, `build_contracts.parse_contracts` (+2) | 5 | — |
| `data_sections` | `patch.advance_file` | `patch.patch_data_file` | 1 | single_consumer |
| `dep_check_imports` | `quality_gate.gather_dep_info` | `quality_gate.analyze_deps` | 1 | single_consumer |
| `dep_check_manifest` | `quality_gate.gather_dep_info` | `quality_gate.analyze_deps` | 1 | single_consumer |
| `dep_coverage_result` | `quality_gate.parse_dep_result` |  | 0 | never_consumed |
| `dep_manifest_defects` | `quality_gate.gather_dep_info` | `quality_gate.parse_dep_result` | 1 | single_consumer |
| `design_gate_feedback` | `design_and_plan.design_gate_ground` | `design_and_plan.design_initial`, `design_and_plan.design_reconcile` | 2 | single_consumer |
| `diagnosis` | `diagnose_issue.compile_diagnosis` | `diagnose_issue.create_fix_task`, `diagnose_issue.compile_report_done` | 2 | single_consumer |
| `diagnosis_confidence` | `diagnose_issue.conclude` | `diagnose_issue.compile_diagnosis` | 1 | single_consumer |
| `diagnosis_contradiction` | `diagnose_issue.conclude` | `diagnose_issue.compile_report_done` | 1 | single_consumer |
| `diagnosis_kind` | `diagnose_issue.conclude` | `diagnose_issue.systemic_scan`, `diagnose_issue.author_test_gate`, `diagnose_issue.compile_diagnosis` | 3 | single_consumer |
| `diagnosis_session_id` | `diagnose_issue.start_session` | `diagnose_issue.investigate`, `diagnose_issue.execute_trace`, `diagnose_issue.conclude` (+4) | 7 | single_consumer |
| `diagnosis_text` | `diagnose_issue.conclude` | `diagnose_issue.compile_diagnosis`, `diagnose_issue.compile_report_done`, `diagnose_issue.compile_report_failure` | 3 | single_consumer |
| `directive_report` | `create_content_batch.fan_out_content`, `build_structure.apply_results`, `build_structure_session.apply_results` (+20) | `diagnose_issue.done`, `diagnose_issue.failed`, `file_ops.note_failed_edit` (+10) | 13 | — |
| `discover_summary` | `discover_drain.record` | `discover_drain.done` | 1 | single_consumer |
| `discover_target` | `discover_drain.select` | `discover_drain.round`, `discover_drain.record` | 2 | single_consumer |
| `discovery_stats` | `discover_drain.round`, `discover_round.merge` | `discover_drain.record`, `discover_round.done` | 2 | — |
| `dispatch_config` | `mission_control.structural_sweep_next`, `mission_control.functional_sweep_next`, `mission_control.apply_fix_target` (+20) | `mission_control.dispatch_session_create`, `mission_control.dispatch_batch_create`, `mission_control.dispatch_content_batch` (+53) | 56 | — |
| `drift_facts` | `design_and_plan.design_gate_facts` | `design_and_plan.design_gate_critique` | 1 | single_consumer |
| `drilldown_bodies` | `rewrite.fetch_symbol` | `rewrite.offer_context_menu`, `rewrite.fetch_symbol`, `rewrite.generate_rewrite` | 3 | single_consumer |
| `drilldown_corrections` | `rewrite.fetch_symbol` | `rewrite.offer_context_menu`, `rewrite.fetch_symbol` | 2 | single_consumer |
| `drilldown_feedback` | `rewrite.fetch_symbol` | `rewrite.offer_context_menu`, `rewrite.fetch_symbol` | 2 | single_consumer |
| `drilldown_picks` | `rewrite.fetch_symbol` | `rewrite.offer_context_menu`, `rewrite.fetch_symbol` | 2 | single_consumer |
| `dropped_rewrites` | `patch.rewrite_symbol` | `patch.rewrite_symbol`, `patch.finalize` | 2 | single_consumer |
| `edit_failure` | `add_symbol.insert_and_write`, `add_symbol.report_failure`, `add_symbol.failed` (+8) | `add_symbol.report_failure`, `add_symbol.failed`, `create.failed` (+3) | 6 | — |
| `edit_refused` | `file_ops.run_rewrite`, `rewrite.too_large` | `file_ops.compile_report_failure` | 1 | single_consumer |
| `edit_session_id` | `patch.start_session` | `patch.rewrite_symbol`, `patch.finalize`, `patch.capture_bail_reason` (+1) | 4 | single_consumer |
| `edit_summary` | `add_symbol.insert_and_write`, `data_patch.apply_ops`, `file_ops.remove_module_line` (+8) | `file_ops.compile_report_success`, `file_ops.compile_report_failure`, `file_ops.report_success` (+1) | 4 | single_consumer |
| `edit_summary_parts` | `patch.write_file` | `patch.write_file`, `patch.finalize` | 2 | single_consumer |
| `env_affected_goal_ids` | `mission_control.regression_sweep_next`, `mission_control_contracted.regression_sweep_next`, `mission_control_integrated.regression_sweep_next` (+1) | `mission_control.store_env_escalation`, `mission_control_contracted.store_env_escalation`, `mission_control_integrated.store_env_escalation` (+1) | 4 | — |
| `env_common_cause_signature` | `mission_control.regression_sweep_next`, `mission_control_contracted.regression_sweep_next`, `mission_control_integrated.regression_sweep_next` (+1) | `mission_control.store_env_escalation`, `mission_control_contracted.store_env_escalation`, `mission_control_integrated.store_env_escalation` (+1) | 4 | — |
| `env_config` | `set_env.persist_env` |  | 0 | never_consumed |
| `env_expected_outcome` | `mission_control.regression_sweep_next`, `mission_control_contracted.regression_sweep_next`, `mission_control_integrated.regression_sweep_next` (+1) | `mission_control.dispatch_env_escalation`, `mission_control_contracted.dispatch_env_escalation`, `mission_control_integrated.dispatch_env_escalation` (+1) | 4 | — |
| `env_failure_evidence` | `mission_control.regression_sweep_next`, `mission_control_contracted.regression_sweep_next`, `mission_control_integrated.regression_sweep_next` (+1) | `mission_control.dispatch_env_escalation`, `mission_control_contracted.dispatch_env_escalation`, `mission_control_integrated.dispatch_env_escalation` (+1) | 4 | — |
| `error_analysis` | `diagnose_issue.conclude` | `diagnose_issue.compile_diagnosis`, `diagnose_issue.create_fix_task` | 2 | single_consumer |
| `error_description` |  | `diagnose_issue.start_session`, `diagnose_issue.compile_diagnosis` | 2 | — |
| `error_headline` |  | `diagnose_issue.search_gate`, `diagnose_issue.start_session` | 2 | — |
| `error_output` |  | `diagnose_issue.start_session` | 1 | — |
| `escalation_choice` | `escalate.work` |  | 0 | never_consumed |
| `escalation_choice_arg` | `escalate.start_session` | `escalate.draft_proposal`, `escalate.do_read`, `escalate.do_run` (+3) | 6 | single_consumer |
| `escalation_corrections` | `escalate.start_session`, `escalate.do_read`, `escalate.do_run` (+3) | `escalate.start_session`, `escalate.do_read`, `escalate.do_run` (+4) | 7 | single_consumer |
| `escalation_last_exit` | `escalate.do_run` | `escalate.conclude` | 1 | single_consumer |
| `escalation_prior` | `diagnose_issue.search_gate` | `diagnose_issue.store_search_findings` | 1 | single_consumer |
| `escalation_proposals` | `escalate.do_propose` | `escalate.do_propose`, `escalate.conclude` | 2 | single_consumer |
| `escalation_session_id` | `escalate.start_session` | `escalate.work`, `escalate.draft_proposal`, `escalate.do_read` (+5) | 8 | single_consumer |
| `escalation_started` | `escalate.start_session`, `diagnose_issue.do_escalate`, `mission_control.dispatch_env_escalation` (+3) | `diagnose_issue.store_search_findings`, `mission_control.store_env_escalation`, `mission_control_contracted.store_env_escalation` (+2) | 5 | — |
| `escalation_summary` | `escalate.conclude`, `escalate.resolved`, `escalate.deferred` (+5) | `escalate.resolved`, `escalate.deferred`, `diagnose_issue.store_search_findings` (+4) | 7 | — |
| `escalation_turn` | `escalate.start_session`, `escalate.do_read`, `escalate.do_run` (+3) | `escalate.start_session`, `escalate.work`, `escalate.do_read` (+5) | 8 | single_consumer |
| `events` | `create_content_batch.load_state`, `build_structure.load_state`, `build_structure_session.load_state` (+17) | `mission_control.apply_last_result`, `mission_control.process_events`, `mission_control_contracted.apply_last_result` (+14) | 17 | — |
| `execution_persona` | `interact.plan_interaction`, `interact.plan_interaction_explore`, `quality_gate.plan_ux_charter` (+1) |  | 0 | never_consumed |
| `exit_codes` | `run_commands.execute_commands` |  | 0 | never_consumed |
| `expected_outcome` | `diagnose_issue.search_gate` | `diagnose_issue.do_escalate` | 1 | single_consumer |
| `experience_summary` | `mission_control.dispatch_polish_gate`, `polish_gate.summarize_experience`, `mission_control_contracted.dispatch_polish_gate` (+2) | `mission_control.harvest_polish_findings`, `polish_gate.conclude`, `polish_gate.triage_findings` (+3) | 6 | — |
| `failed_attempts_context` |  | `diagnose_issue.start_session` | 1 | — |
| `figtext_summary` | `figtext_drain.drain` | `figtext_drain.done` | 1 | single_consumer |
| `file_content` | `patch.start_session`, `patch.advance_file` | `add_symbol.generate_new_symbol`, `add_symbol.insert_and_write`, `data_patch.translate_ops` (+5) | 8 | — |
| `file_content_updated` | `patch.rewrite_symbol`, `patch.advance_file` | `patch.rewrite_symbol`, `patch.write_file` | 2 | single_consumer |
| `file_context` |  | `add_symbol.generate_new_symbol`, `data_patch.translate_ops`, `diagnose_issue.start_session` (+6) | 9 | — |
| `file_outline_block` |  | `add_symbol.generate_new_symbol` | 1 | — |
| `file_path` | `patch.start_session`, `patch.advance_file` | `add_symbol.generate_new_symbol`, `add_symbol.insert_and_write`, `patch.start_session` (+6) | 9 | — |
| `files_changed` | `create_content_batch.fan_out_content`, `add_symbol.insert_and_write`, `build_structure.slice_and_write` (+26) | `build_structure.run_batch_checks`, `build_structure.run_type_check`, `build_structure_session.write_file` (+18) | 21 | — |
| `fix_task_created` | `diagnose_issue.create_fix_task` | `diagnose_issue.compile_report_done` | 1 | single_consumer |
| `flow_directive` |  | `add_symbol.generate_new_symbol`, `diagnose_issue.start_session`, `patch.start_session` (+1) | 4 | — |
| `force_consult` | `diagnose_issue.search_gate` | `diagnose_issue.do_escalate` | 1 | single_consumer |
| `frame_text` | `patch_module.prepare_frame` | `patch_module.rewrite_frame`, `patch_module.splice` | 2 | single_consumer |
| `gate_failure_reason` | `mission_control.admit_proposals`, `mission_control.structural_sweep_next`, `mission_control.functional_sweep_next` (+23) | `mission_control.admission_blocked`, `mission_control.structural_blocked`, `mission_control.functional_blocked` (+25) | 28 | — |
| `gate_results` | `research_control_v3.dispatch_research_gate`, `research_gate.apply_results` | `research_control_v3.harvest_findings` | 1 | single_consumer |
| `gate_terminal_output` | `quality_gate.prepare_finding_verification` | `quality_gate.apply_verification_results` | 1 | single_consumer |
| `goal_acceptance_checks` | `interact.load_stored_checks`, `interact.store_acceptance` | `interact.run_acceptance_checks` | 1 | single_consumer |
| `goal_description` |  | `diagnose_issue.start_session` | 1 | — |
| `goals` | `design_and_plan.derive_goals` |  | 0 | never_consumed |
| `grounded_tags` | `research_gate.prepare_grounding`, `research_gate.record_grounding` | `research_gate.record_grounding` | 1 | single_consumer |
| `grounding_queue` | `research_gate.prepare_grounding`, `research_gate.record_grounding` | `research_gate.record_grounding` | 1 | single_consumer |
| `headline` | `file_ops.check_module_fix`, `file_ops.remove_module_line`, `file_ops.run_rewrite` (+4) | `file_ops.compile_report_success`, `file_ops.compile_report_failure`, `interact.compile_report_success` (+1) | 4 | — |
| `hypotheses` | `diagnose_issue.conclude` | `diagnose_issue.compile_diagnosis` | 1 | single_consumer |
| `import_fix_content` | `file_ops.next_import_fix` | `file_ops.run_import_frame_edit` | 1 | single_consumer |
| `import_fix_file` | `file_ops.next_import_fix` | `file_ops.run_import_frame_edit` | 1 | single_consumer |
| `inference_degenerate` |  | `build_structure.slice_and_write`, `build_structure_contracted.slice_and_write`, `build_structure_integrated.slice_and_write` | 3 | — |
| `inference_error` |  | `chat_control.no_answer`, `add_symbol.report_failure`, `add_symbol.failed` (+8) | 11 | — |
| `inference_request_id` |  | `build_structure.slice_and_write`, `build_structure_contracted.slice_and_write`, `build_structure_integrated.slice_and_write` | 3 | — |
| `inference_response` | `consumer_session.plan_interaction`, `escalate.draft_proposal`, `escalate.do_consult` (+58) | `consumer_session.execute_interaction`, `escalate.do_propose`, `escalate.fold_consult` (+57) | 60 | — |
| `inference_session_id` | `classify.open_router_session`, `consumer_session.start_session`, `consumer_session.close_session` (+13) | `classify.end_router_session`, `consumer_session.plan_interaction`, `consumer_session.confirm_close` (+36) | 39 | — |
| `inference_session_turn_id` |  | `build_structure_session.rewind_failed_file` | 1 | — |
| `inference_tokens_generated` | `build_contracts.fan_out_workers`, `build_structure_integrated.fan_out_workers` | `add_symbol.report_failure`, `add_symbol.failed`, `build_structure.slice_and_write` (+11) | 14 | — |
| `inference_truncated` |  | `consumer_session.execute_interaction`, `escalate.do_propose`, `run_session.execute_interaction` (+8) | 11 | — |
| `install_commands` | `project_ops.collect_installs` | `project_ops.escalate_env` | 1 | single_consumer |
| `interaction_context_view` | `interact.size_world`, `survey.size_world` | `interact.offer_world_menu`, `interact.plan_interaction`, `interact.plan_interaction_explore` (+2) | 5 | — |
| `investigation_choice` | `diagnose_issue.investigate`, `diagnose_issue.author_prepare` |  | 0 | never_consumed |
| `investigation_choice_arg` |  | `diagnose_issue.execute_trace`, `diagnose_issue.author_trace` | 2 | — |
| `investigation_response` | `diagnose_issue.investigate` | `diagnose_issue.conclude` | 1 | single_consumer |
| `investigation_turn` | `diagnose_issue.start_session`, `diagnose_issue.execute_trace`, `diagnose_issue.conclude` (+1) | `diagnose_issue.investigate`, `diagnose_issue.execute_trace`, `diagnose_issue.check_budget` (+4) | 7 | single_consumer |
| `judge_response` | `ops_task.reprobe_completion` | `ops_task.decide` | 1 | single_consumer |
| `last_goal_id` |  | `mission_control.apply_last_result`, `mission_control.regression_sweep_next`, `mission_control_contracted.apply_last_result` (+9) | 12 | — |
| `last_query` | `deep_search.do_search` | `deep_search.condense` | 1 | single_consumer |
| `last_result` |  | `mission_control.apply_last_result`, `mission_control_contracted.apply_last_result`, `mission_control_integrated.apply_last_result` (+5) | 8 | — |
| `last_status` |  | `mission_control.apply_last_result`, `mission_control_contracted.apply_last_result`, `mission_control_integrated.apply_last_result` (+5) | 8 | — |
| `launch_command` | `consumer_session.start_session`, `consumer_session.execute_interaction`, `run_session.execute_interaction` (+1) | `consumer_session.execute_interaction`, `consumer_session.confirm_close`, `run_session.execute_interaction` (+4) | 7 | — |
| `localized_change_spec` | `file_ops.run_localize` |  | 0 | never_consumed |
| `localized_symbol` | `file_ops.run_localize` |  | 0 | never_consumed |
| `mcp_connection_id` | `consumer_session.start_session`, `run_commands.start_terminal`, `run_session.start_session` | `consumer_session.execute_interaction`, `consumer_session.close_session`, `consumer_session.close_failure` (+6) | 9 | — |
| `mcp_session_id` | `consumer_session.start_session`, `consumer_session.execute_interaction`, `run_commands.start_terminal` (+3) | `consumer_session.plan_interaction`, `consumer_session.execute_interaction`, `consumer_session.confirm_close` (+10) | 13 | — |
| `mission` | `classify.load_mission`, `classify.persist_routing`, `create_content_batch.load_state` (+109) | `classify.open_router_session`, `classify.persist_routing`, `create_content_batch.fan_out_content` (+307) | 310 | — |
| `mission_objective` |  | `quality_gate.probe_gate`, `ops_task.probe_gate` | 2 | — |
| `mode` | `patch.start_session` | `add_symbol.generate_new_symbol`, `patch.start_session`, `patch.rewrite_symbol` (+1) | 4 | — |
| `model_frame` | `patch_module.rewrite_frame` | `patch_module.splice` | 1 | single_consumer |
| `module_directive` | `file_ops.check_module_fix`, `file_ops.run_localize`, `file_ops.next_import_fix` | `file_ops.run_import_frame_edit`, `patch_module.rewrite_frame` | 2 | — |
| `module_fix_symbol_continue` | `file_ops.check_module_fix` |  | 0 | never_consumed |
| `module_frame_edited` | `file_ops.run_module_frame_edit`, `patch_module.splice` | `file_ops.extract_symbols` | 1 | single_consumer |
| `module_operation` | `diagnose_issue.conclude` | `diagnose_issue.compile_diagnosis` | 1 | single_consumer |
| `module_statement` | `diagnose_issue.conclude`, `file_ops.check_module_fix`, `file_ops.run_localize` (+1) | `diagnose_issue.compile_diagnosis`, `file_ops.remove_module_line`, `file_ops.run_import_frame_edit` (+1) | 4 | — |
| `needed_imports` | `add_symbol.insert_and_write`, `file_ops.run_patch`, `file_ops.run_add_symbol` (+2) | `file_ops.next_import_fix`, `patch.rewrite_symbol` | 2 | — |
| `no_turns` | `interact.note_empty_session` | `interact.compile_report_failure` | 1 | single_consumer |
| `ocr_loop_summary` | `ocr_loop_drain.drain` | `ocr_loop_drain.done` | 1 | single_consumer |
| `ocr_summary` | `ocr_drain.drain` | `ocr_drain.done` | 1 | single_consumer |
| `oversize_cut_summary` | `oversize_cut_drain.drain` | `oversize_cut_drain.done` | 1 | single_consumer |
| `passthrough_tasks` | `quality_gate.prepare_finding_verification` | `quality_gate.apply_verification_results` | 1 | single_consumer |
| `pending_curation` | `curate_control.dispatch_curate_gate`, `curate_gate.check` |  | 0 | never_consumed |
| `pending_extractions` | `extract_control.dispatch_extract_gate`, `extract_gate.check` |  | 0 | never_consumed |
| `pending_files` | `build_structure_session.next_file` | `build_structure_session.next_file`, `build_structure_session.check_file` | 2 | single_consumer |
| `planned_action` | `consumer_session.plan_interaction`, `run_session.plan_interaction` | `consumer_session.execute_interaction`, `consumer_session.confirm_close`, `run_session.execute_interaction` (+1) | 4 | — |
| `planned_action_arg` |  | `consumer_session.execute_interaction`, `consumer_session.confirm_close`, `run_session.compose_file` (+2) | 5 | — |
| `polish_findings` | `mission_control.dispatch_polish_gate`, `polish_gate.conclude`, `mission_control_contracted.dispatch_polish_gate` (+2) | `mission_control.harvest_polish_findings`, `polish_gate.triage_findings`, `polish_gate.route_findings` (+3) | 6 | — |
| `preserved_bodies` | `patch_module.prepare_frame` | `patch_module.splice` | 1 | single_consumer |
| `primary_code_file` | `build_structure.slice_and_write`, `build_contracts.parse_contracts`, `build_contracts.fan_out_workers` (+7) | `build_structure.lookup_env`, `build_structure.run_set_env`, `build_contracts.lookup_env` (+5) | 8 | — |
| `prior_queries` | `discover_round.load_history` | `discover_round.refine_queries` | 1 | single_consumer |
| `probe_abstract` | `research_gate.prepare_grounding`, `research_gate.record_grounding` | `research_gate.judge_grounding` | 1 | single_consumer |
| `probe_claim` | `quality_gate.prepare_finding_verification`, `quality_gate.record_and_advance`, `quality_gate.record_probe_error` | `quality_gate.judge_finding` | 1 | single_consumer |
| `probe_commands` | `quality_gate.prepare_finding_verification`, `quality_gate.record_and_advance`, `quality_gate.record_probe_error` |  | 0 | never_consumed |
| `probe_expected` | `quality_gate.prepare_finding_verification`, `quality_gate.record_and_advance`, `quality_gate.record_probe_error` | `quality_gate.judge_finding` | 1 | single_consumer |
| `probe_launch` | `quality_gate.prepare_finding_verification`, `quality_gate.record_and_advance`, `quality_gate.record_probe_error` | `quality_gate.judge_finding` | 1 | single_consumer |
| `probe_paper_key` | `research_gate.prepare_grounding`, `research_gate.record_grounding` | `research_gate.judge_grounding` | 1 | single_consumer |
| `probe_repro_block` | `quality_gate.prepare_finding_verification`, `quality_gate.record_and_advance`, `quality_gate.record_probe_error` | `quality_gate.judge_finding` | 1 | single_consumer |
| `probe_tags` | `research_gate.prepare_grounding`, `research_gate.record_grounding` | `research_gate.judge_grounding` | 1 | single_consumer |
| `project_manifest` | `design_and_plan.scan_workspace`, `ingest_workspace.scan_workspace`, `interact.gather_context` (+9) | `design_and_plan.design_gate_route`, `design_and_plan.design_initial`, `design_and_plan.design_reconcile` (+23) | 26 | — |
| `quality_results` | `mission_control.dispatch_quality_gate`, `quality_gate.evaluate_results`, `quality_gate.apply_verification_results` (+3) | `mission_control.mark_quality_verified`, `mission_control.harvest_quality_findings`, `mission_control.completed` (+11) | 14 | — |
| `queries_run` | `deep_research.synthesize`, `deep_research.done`, `deep_search.synthesize` (+1) | `deep_research.done`, `deep_search.done` | 2 | — |
| `question_current` | `polish_gate.prepare_questionnaire`, `polish_gate.record_answer` | `polish_gate.ask_question` | 1 | single_consumer |
| `question_queue` | `polish_gate.prepare_questionnaire`, `polish_gate.record_answer` | `polish_gate.record_answer` | 1 | single_consumer |
| `questionnaire` | `polish_gate.split_brief` | `polish_gate.prepare_questionnaire` | 1 | single_consumer |
| `questionnaire_answers` | `polish_gate.prepare_questionnaire`, `polish_gate.record_answer` | `polish_gate.record_answer`, `polish_gate.conclude`, `polish_gate.triage_findings` | 3 | single_consumer |
| `raw_candidates` | `discover_round.search`, `discover_round.snowball` | `discover_round.snowball`, `discover_round.merge` | 2 | single_consumer |
| `raw_search_results` | `chat_control.run_search`, `deep_search.do_search`, `research.search` (+1) | `chat_control.compose_answer`, `deep_search.condense`, `research.summarize` (+1) | 4 | — |
| `recommended_flow` | `diagnose_issue.conclude` | `diagnose_issue.author_test_gate`, `diagnose_issue.compile_diagnosis` | 2 | single_consumer |
| `recover_summary` | `oa_recover_drain.drain` | `oa_recover_drain.done` | 1 | single_consumer |
| `refuted_findings` | `quality_gate.prepare_finding_verification`, `quality_gate.record_and_advance`, `quality_gate.record_probe_error` | `quality_gate.record_and_advance`, `quality_gate.record_probe_error`, `quality_gate.apply_verification_results` | 3 | single_consumer |
| `related_symbols` | `diagnose_issue.conclude`, `diagnose_issue.systemic_scan` | `diagnose_issue.systemic_scan`, `diagnose_issue.compile_diagnosis` | 2 | single_consumer |
| `repack_drain_summary` | `repack_drain.drain` | `repack_drain.done` | 1 | single_consumer |
| `repo_file_index` | `replan.build_repomap` | `replan.decompose_directive`, `replan.decompose_repair` | 2 | single_consumer |
| `repo_map_formatted` | `design_and_plan.build_repomap`, `ingest_workspace.build_repomap`, `interact.gather_context` (+5) | `design_and_plan.design_initial`, `design_and_plan.design_reconcile`, `ingest_workspace.extract_architecture` (+8) | 11 | — |
| `research_angles` | `deep_research.decompose`, `deep_research.select`, `deep_research.merge_reflect` | `deep_research.wave` | 1 | single_consumer |
| `research_brief` | `deep_research.decompose` | `deep_research.select`, `deep_research.merge_reflect`, `deep_research.synthesize` | 3 | single_consumer |
| `research_candidates` | `deep_research.decompose`, `deep_research.select`, `deep_research.merge_reflect` | `deep_research.select` | 1 | single_consumer |
| `research_ledger` | `deep_research.decompose`, `deep_research.wave`, `deep_research.verify` | `deep_research.select`, `deep_research.wave`, `deep_research.verify` (+2) | 5 | single_consumer |
| `research_queries_run` | `deep_research.decompose`, `deep_research.wave` | `deep_research.select`, `deep_research.wave`, `deep_research.synthesize` | 3 | single_consumer |
| `research_sufficient` | `deep_research.decompose`, `deep_research.merge_reflect`, `deep_research.synthesize` (+2) | `deep_research.done`, `deep_research.unavailable` | 2 | single_consumer |
| `research_summary` | `deep_research.decompose`, `deep_research.synthesize`, `deep_research.done` (+10) | `deep_research.done`, `deep_research.unavailable`, `deep_search.done` (+6) | 9 | — |
| `research_wave_hits` | `deep_research.wave`, `deep_research.verify` | `deep_research.verify` | 1 | single_consumer |
| `research_wave_n` | `deep_research.decompose`, `deep_research.wave` | `deep_research.wave`, `deep_research.verify`, `deep_research.merge_reflect` (+1) | 4 | single_consumer |
| `rewrite_queue` | `patch.begin_rewrite`, `patch.rewrite_symbol`, `patch.advance_file` | `patch.rewrite_symbol` | 1 | single_consumer |
| `root_cause` | `diagnose_issue.conclude` | `diagnose_issue.author_test_gate`, `diagnose_issue.compile_diagnosis`, `patch_module.rewrite_frame` | 3 | — |
| `routed_flow_set` | `classify.conclude_route` | `classify.persist_routing` | 1 | single_consumer |
| `routed_profile` | `classify.conclude_route` | `classify.persist_routing` | 1 | single_consumer |
| `router_choice` | `classify.explore` |  | 0 | never_consumed |
| `router_choice_arg` |  | `classify.do_run`, `classify.do_read` | 2 | — |
| `router_corrections` | `classify.open_router_session`, `classify.do_run`, `classify.do_read` | `classify.do_run`, `classify.do_read`, `classify.check_budget` | 3 | single_consumer |
| `router_findings` | `classify.conclude_route` | `classify.persist_routing` | 1 | single_consumer |
| `router_session_id` | `classify.open_router_session` | `classify.explore`, `classify.do_run`, `classify.do_read` (+1) | 4 | single_consumer |
| `router_turn` | `classify.open_router_session`, `classify.do_run`, `classify.do_read` | `classify.explore`, `classify.do_run`, `classify.do_read` (+1) | 4 | single_consumer |
| `sanity_artifact_excerpt` | `ops_task.artifact_oracle` | `ops_task.sanity_plausibility`, `ops_task.record_sanity` | 2 | single_consumer |
| `search_available` |  | `chat_control.route`, `chat_control.compose_answer` | 2 | — |
| `search_brief` | `diagnose_issue.search_gate` | `diagnose_issue.do_escalate` | 1 | single_consumer |
| `search_budget` | `deep_search.start_session` | `deep_search.reflect` | 1 | single_consumer |
| `search_choice` | `deep_search.reflect` |  | 0 | never_consumed |
| `search_choice_arg` |  | `deep_search.do_search`, `deep_search.condense` | 2 | — |
| `search_corrections` | `deep_search.start_session`, `deep_search.do_search` | `deep_search.do_search`, `deep_search.check_budget` | 2 | single_consumer |
| `search_queries` | `research.extract_queries`, `ops_task.exa_probe_gate`, `discover_round.extract_queries` | `chat_control.run_search`, `research.search`, `ops_task.exa_search` (+1) | 4 | — |
| `search_queries_run` | `deep_search.start_session`, `deep_search.do_search` | `deep_search.do_search`, `deep_search.synthesize` | 2 | single_consumer |
| `search_round` | `deep_search.start_session`, `deep_search.condense` | `deep_search.reflect`, `deep_search.do_search`, `deep_search.condense` (+1) | 4 | single_consumer |
| `search_session_id` | `deep_search.start_session` | `deep_search.reflect`, `deep_search.do_search`, `deep_search.condense` (+1) | 4 | single_consumer |
| `search_sufficient` | `deep_search.start_session`, `deep_search.synthesize`, `deep_search.done` (+1) | `deep_search.done`, `deep_search.unavailable` | 2 | single_consumer |
| `selected_fix_target` | `mission_control.resolve_fix_target`, `mission_control_contracted.resolve_fix_target`, `mission_control_integrated.resolve_fix_target` (+1) | `mission_control.apply_fix_target`, `mission_control_contracted.apply_fix_target`, `mission_control_integrated.apply_fix_target` (+1) | 4 | — |
| `session_files_written` | `build_structure_session.open_session`, `build_structure_session.next_file`, `build_structure_session.write_file` | `build_structure_session.next_file`, `build_structure_session.write_file`, `build_structure_session.check_file` (+1) | 4 | single_consumer |
| `session_history` | `consumer_session.start_session`, `consumer_session.execute_interaction`, `run_session.start_session` (+3) | `consumer_session.plan_interaction`, `consumer_session.execute_interaction`, `consumer_session.confirm_close` (+8) | 11 | — |
| `session_repairs` | `build_structure_session.next_file`, `build_structure_session.check_file` | `build_structure_session.check_file` | 1 | single_consumer |
| `session_summary` |  | `consumer_session.close_session`, `consumer_session.close_failure`, `run_session.close_session` (+5) | 8 | — |
| `session_truncated_files` | `build_structure_session.write_file` | `build_structure_session.next_file`, `build_structure_session.write_file` | 2 | single_consumer |
| `setup_results` | `ops_task.run_provision` | `ops_task.decide` | 1 | single_consumer |
| `setup_skipped` | `project_ops.skip_setup` | `project_ops.build_report_success`, `project_ops.build_report_failure` | 2 | single_consumer |
| `shipped_docs` | `polish_gate.read_docs` | `polish_gate.write_brief`, `polish_gate.split_brief`, `polish_gate.triage_findings` | 3 | single_consumer |
| `structural_session_id` | `build_structure_session.open_session` | `build_structure_session.generate_file`, `build_structure_session.repair_file`, `build_structure_session.rewind_failed_file` | 3 | single_consumer |
| `subflow_error` | `file_ops.run_create`, `file_ops.run_add_symbol`, `file_ops.run_rewrite` (+8) | `file_ops.compile_report_failure`, `interact.note_empty_session`, `mission_control.admission_blocked` (+27) | 30 | — |
| `summary` | `interact.evaluate_deterministic`, `interact.note_empty_session`, `interact.parse_evaluation` | `interact.compile_report_success`, `interact.compile_report_failure` | 2 | single_consumer |
| `survey_failed_checks` | `survey.store_checks` | `survey.repair_checks` | 1 | single_consumer |
| `survey_findings` | `survey.check_evidence` | `survey.book_results` | 1 | single_consumer |
| `survey_headline` | `survey.check_evidence` | `survey.book_results` | 1 | single_consumer |
| `survey_summary` | `survey.check_evidence` | `survey.book_results` | 1 | single_consumer |
| `survey_unarmed` | `survey.store_checks` | `survey.repair_checks`, `survey.store_repaired_checks` | 2 | single_consumer |
| `survey_verified` | `survey.check_evidence` | `survey.derive_checks`, `survey.store_checks`, `survey.book_results` | 3 | single_consumer |
| `swarm_token_base` | `build_contracts.parse_contracts`, `build_contracts.apply_review`, `build_structure_contracted.parse_contracts` (+2) | `build_contracts.parse_contracts`, `build_contracts.apply_review`, `build_contracts.fan_out_workers` (+4) | 7 | — |
| `symbol_table` | `file_ops.extract_symbols`, `patch.advance_file` | `add_symbol.generate_new_symbol`, `add_symbol.insert_and_write`, `file_ops.run_localize` (+3) | 6 | — |
| `synth_summary` | `synth_control.generate_round` | `synth_control.check_done` | 1 | single_consumer |
| `synth_units` | `synth_control.plan_round` | `synth_control.generate_round` | 1 | single_consumer |
| `table_triage_summary` | `table_triage_drain.drain` | `table_triage_drain.done` | 1 | single_consumer |
| `target_file` | `diagnose_issue.conclude`, `file_ops.read_target`, `file_ops.reread_after_module_fix` (+1) | `diagnose_issue.systemic_scan`, `diagnose_issue.author_test_gate`, `diagnose_issue.compile_diagnosis` (+8) | 11 | — |
| `target_file_path` |  | `design_and_plan.build_repomap`, `diagnose_issue.create_fix_task`, `file_ops.log_and_report_success` (+5) | 8 | — |
| `target_kind` |  | `add_symbol.prepare` | 1 | — |
| `target_symbol` | `diagnose_issue.conclude` | `add_symbol.prepare`, `add_symbol.generate_new_symbol`, `add_symbol.insert_and_write` (+6) | 9 | — |
| `task_profile` |  | `quality_gate.profile_oracle`, `ops_task.artifact_oracle` | 2 | — |
| `task_spec` | `quality_gate.probe_gate` | `quality_gate.probe_generate` | 1 | single_consumer |
| `terminal_failure` | `consumer_session.start_session`, `run_commands.start_terminal`, `run_session.start_session` (+6) | `interact.compile_report_failure`, `polish_gate.no_terminal`, `project_ops.escalate_env` (+1) | 4 | — |
| `terminal_output` | `consumer_session.close_session`, `consumer_session.close_failure`, `run_commands.execute_commands` (+16) | `consumer_session.close_session`, `consumer_session.close_failure`, `run_session.close_session` (+29) | 32 | — |
| `test_guidance` | `diagnose_issue.conclude` | `diagnose_issue.compile_diagnosis` | 1 | single_consumer |
| `test_install_commands` | `project_ops.collect_test_installs` |  | 0 | never_consumed |
| `trace_corrections` | `diagnose_issue.execute_trace`, `diagnose_issue.author_trace` | `diagnose_issue.execute_trace`, `diagnose_issue.check_budget`, `diagnose_issue.author_trace` (+1) | 4 | single_consumer |
| `traced_symbols` | `diagnose_issue.start_session`, `diagnose_issue.execute_trace`, `diagnose_issue.author_trace` | `diagnose_issue.execute_trace`, `diagnose_issue.conclude`, `diagnose_issue.author_trace` | 3 | single_consumer |
| `translate_summary` | `translate_drain.drain` | `translate_drain.done` | 1 | single_consumer |
| `triage_attempts` | `polish_gate.route_findings` | `polish_gate.route_findings` | 1 | single_consumer |
| `triage_failure` | `mission_control.dispatch_polish_gate`, `polish_gate.route_findings`, `polish_gate.no_product` (+5) | `mission_control.harvest_polish_findings`, `mission_control_contracted.harvest_polish_findings`, `mission_control_integrated.harvest_polish_findings` (+1) | 4 | — |
| `triage_note` | `polish_gate.route_findings` | `polish_gate.triage_findings` | 1 | single_consumer |
| `triaged_findings` | `mission_control.dispatch_polish_gate`, `polish_gate.route_findings`, `mission_control_contracted.dispatch_polish_gate` (+2) | `mission_control.harvest_polish_findings`, `mission_control_contracted.harvest_polish_findings`, `mission_control_integrated.harvest_polish_findings` (+1) | 4 | — |
| `ungrounded_tags` | `research_gate.prepare_grounding`, `research_gate.record_grounding` | `research_gate.record_grounding`, `research_gate.apply_results` | 2 | single_consumer |
| `unresolved_symbols` | `diagnose_issue.start_session`, `diagnose_issue.execute_trace`, `diagnose_issue.conclude` (+3) | `diagnose_issue.execute_trace`, `diagnose_issue.conclude`, `diagnose_issue.author_trace` (+2) | 5 | — |
| `ux_session_assessment` | `quality_gate.evaluate_ux_stateless`, `quality_gate.evaluate_ux_session`, `quality_gate.check_ux_assessment` | `quality_gate.check_ux_assessment`, `quality_gate.summarize` | 2 | single_consumer |
| `validation_commands` | `file_ops.lookup_env` | `file_ops.run_checks` | 1 | single_consumer |
| `validation_errors` |  | `add_symbol.generate_new_symbol`, `patch.start_session` | 2 | — |
| `validation_output` | `file_ops.run_data_check`, `file_ops.run_checks` | `file_ops.escalate_diagnose` | 1 | single_consumer |
| `validation_results` | `file_ops.run_data_check`, `file_ops.run_checks`, `interact.run_acceptance_checks` (+9) | `file_ops.escalate_diagnose`, `file_ops.note_failed_edit`, `file_ops.log_and_report_success` (+18) | 21 | — |
| `validation_strategy` |  | `interact.run_acceptance_checks`, `ops_task.run_checks` | 2 | — |
| `vbh_transcript` | `ops_task.reprobe_completion` | `ops_task.verify_completion` | 1 | single_consumer |
| `verification_queue` | `quality_gate.prepare_finding_verification`, `quality_gate.record_and_advance`, `quality_gate.record_probe_error` | `quality_gate.record_and_advance`, `quality_gate.record_probe_error` | 2 | single_consumer |
| `verified_findings` | `quality_gate.prepare_finding_verification`, `quality_gate.record_and_advance`, `quality_gate.record_probe_error` | `quality_gate.record_and_advance`, `quality_gate.record_probe_error`, `quality_gate.apply_verification_results` | 3 | single_consumer |
| `violations` | `build_structure_session.check_file` | `build_structure_session.repair_file` | 1 | single_consumer |
| `what_happened` |  | `diagnose_issue.start_session` | 1 | — |
| `worker_results` | `build_contracts.fan_out_workers`, `build_structure_integrated.fan_out_workers` | `build_contracts.assemble_files`, `build_structure_integrated.assemble_files` | 2 | — |
| `working_directory` |  | `add_symbol.insert_and_write`, `diagnose_issue.execute_trace`, `diagnose_issue.systemic_scan` (+7) | 10 | — |
| `workspace_snapshot` | `interact.snapshot_workspace`, `survey.snapshot_workspace` | `interact.load_stored_checks`, `interact.run_acceptance_checks`, `interact.store_acceptance` (+9) | 12 | — |
| `world_base_tokens` | `interact.size_world`, `survey.size_world` | `interact.fetch_world_entry`, `survey.fetch_world_entry` | 2 | — |
| `world_feedback` | `interact.size_world`, `interact.fetch_world_entry`, `survey.size_world` (+1) | `interact.offer_world_menu`, `survey.offer_world_menu` | 2 | — |
| `world_pulls` | `interact.size_world`, `interact.fetch_world_entry`, `survey.size_world` (+1) | `interact.offer_world_menu`, `interact.fetch_world_entry`, `survey.offer_world_menu` (+1) | 4 | — |
| `world_pulls_block` | `interact.size_world`, `interact.fetch_world_entry`, `survey.size_world` (+1) | `interact.offer_world_menu`, `interact.plan_interaction`, `interact.plan_interaction_explore` (+2) | 5 | — |
| `world_request` | `interact.offer_world_menu`, `survey.offer_world_menu` |  | 0 | never_consumed |
| `world_request_arg` |  | `interact.fetch_world_entry`, `survey.fetch_world_entry` | 2 | — |

## Action Registry

| Action | Module | Effects Used | Referenced By |
|--------|--------|-------------|---------------|
| `acquire_batch` | `agent.actions.acquire_overlap_actions` | — | `catalog_drain.acquire` |
| `admit_proposals` | `agent.actions.admission_actions` | save_mission | `mission_control.admit_proposals`, `mission_control_contracted.admit_proposals`, `mission_control_integrated.admit_proposals` (+1) |
| `apply_acceptance_verdict` | `agent.actions.pipeline_actions` | — | `interact.acceptance_verdict` |
| `apply_batch_results` | `agent.actions.batch_structural_actions` | load_mission, save_mission | `build_structure.apply_results`, `build_structure_session.apply_results`, `build_contracts.apply_results` (+2) |
| `apply_contention_resolution` | `agent.actions.contention_actions` | save_mission | `replan.apply_contention` |
| `apply_contract_review` | `agent.actions.contract_swarm_actions` | — | `build_contracts.apply_review`, `build_structure_integrated.apply_review` |
| `apply_data_ops` | `agent.actions.data_ops_actions` | read_file | `data_patch.apply_ops` |
| `apply_fix_target` | `agent.actions.mission_actions` | save_mission | `mission_control.apply_fix_target`, `mission_control_contracted.apply_fix_target`, `mission_control_integrated.apply_fix_target` (+1) |
| `apply_multi_file_changes` | `agent.actions.file_ops_actions` | read_file | `create.write_files`, `project_ops.write_files`, `rewrite.write_file` |
| `apply_paper_tags` | `agent.actions.scholarly_actions` | — | `catalog_drain.apply_tags` |
| `apply_quality_gate_results` | `agent.actions.refinement_actions` | push_note | `quality_gate.evaluate_results` |
| `apply_research_gate_results` | `agent.actions.research_gate_actions` | push_note | `research_gate.apply_results` |
| `apply_reversal_ruling` | `agent.actions.contention_actions` | save_mission | `replan.apply_reversal_ruling` |
| `apply_verification_results` | `agent.actions.verification_actions` | push_note | `quality_gate.apply_verification_results` |
| `assemble_contract_files` | `agent.actions.contract_swarm_actions` | — | `build_contracts.assemble_files`, `build_structure_integrated.assemble_files` |
| `attach_directive_report` | `agent.actions.reporting_actions` | run_command, archive_overflow, save_mission | `mission_control.apply_last_result`, `mission_control_contracted.apply_last_result`, `mission_control_integrated.apply_last_result` (+5) |
| `author_regression_test` | `agent.actions.authored_test_actions` | — | `diagnose_issue.author_test` |
| `biblio_snowball` | `agent.actions.scholarly_actions` | — | `biblio_drain.walk` |
| `book_survey_results` | `agent.actions.survey_actions` | load_mission, archive_overflow, save_mission, mission_apply | `survey.book_results` |
| `build_and_query_repomap` | `agent.actions.research_actions` | list_directory, read_file | `design_and_plan.build_repomap`, `ingest_workspace.build_repomap`, `prepare_context.build_repomap` (+1) |
| `build_call_graph` | `agent.actions.ast_actions` | — | `patch.build_call_graph` |
| `build_corpus_dataset` | `agent.actions.curation_actions` | read_file | `curate_gate.build_corpus` |
| `build_directive_report` | `agent.actions.reporting_actions` | — | `project_ops.build_report_success`, `project_ops.build_report_failure` |
| `capture_bail_turn` | `agent.actions.ast_actions` | session_inference | `patch.capture_bail_reason` |
| `catalog_batch_next` | `agent.actions.scholarly_actions` | — | `catalog_drain.load_batch` |
| `catalog_lane_release` | `agent.actions.intake_actions` | — | `catalog_drain.release` |
| `catalog_lane_select` | `agent.actions.intake_actions` | — | `catalog_drain.select` |
| `check_artifact_oracles` | `agent.actions.oracle_actions` | — | `ops_task.artifact_oracle` |
| `check_aspect_coverage` | `agent.actions.research_gate_actions` | — | `research_gate.coverage_check` |
| `check_boot_liveness` | `agent.actions.oracle_actions` | — | `quality_gate.check_boot_liveness` |
| `check_curation_complete` | `agent.actions.curation_actions` | — | `curate_gate.check` |
| `check_data_file` | `agent.actions.pipeline_actions` | read_file | `file_ops.run_data_check` |
| `check_declared_dependencies` | `agent.actions.pipeline_actions` | read_file, load_mission, save_mission | `project_ops.check_declared_deps` |
| `check_dependency_coverage` | `agent.actions.pipeline_actions` | read_file | `quality_gate.gather_dep_info` |
| `check_extraction_complete` | `agent.actions.extraction_actions` | — | `extract_gate.check` |
| `check_module_fix` | `agent.actions.frame_actions` | — | `file_ops.check_module_fix` |
| `check_pipeline_phase` | `agent.actions.mission_actions` | — | `mission_control.check_phase`, `mission_control_contracted.check_phase`, `mission_control_integrated.check_phase` (+5) |
| `check_profile_oracle` | `agent.actions.oracle_actions` | — | `quality_gate.profile_oracle` |
| `check_session_file` | `agent.actions.session_structural_actions` | — | `build_structure_session.check_file` |
| `check_survey_evidence` | `agent.actions.survey_actions` | — | `survey.check_evidence` |
| `close_edit_session` | `agent.actions.ast_actions` | end_inference_session | `patch.close_bail` |
| `close_interactive_session` | `agent.actions.interactive_actions` | — | `consumer_session.close_session`, `consumer_session.close_failure`, `run_session.close_session` (+1) |
| `close_terminal` | `agent.actions.interactive_actions` | mcp_call_tool, end_inference_session | `run_commands.close_session`, `run_commands.close_failure` |
| `collect_env_field` | `agent.actions.pipeline_actions` | — | `project_ops.collect_installs`, `project_ops.collect_test_installs` |
| `compile_diagnosis` | `agent.actions.diagnostic_actions` | — | `diagnose_issue.compile_diagnosis` |
| `compile_directive_report` | `agent.actions.reporting_actions` | run_inference | `diagnose_issue.compile_report_done`, `diagnose_issue.compile_report_failure`, `file_ops.compile_report_success` (+4) |
| `conclude_diagnosis` | `agent.actions.diagnosis_session_actions` | load_mission, save_mission | `diagnose_issue.conclude` |
| `conclude_escalation` | `agent.actions.escalation_actions` | session_inference | `escalate.conclude` |
| `conclude_route` | `agent.actions.router_actions` | session_inference | `classify.conclude_route` |
| `conclude_search` | `agent.actions.deep_search_actions` | session_inference | `deep_search.synthesize` |
| `condense_results` | `agent.actions.deep_search_actions` | start_inference_session, session_inference, end_inference_session | `deep_search.condense` |
| `confirm_close_gate` | `agent.actions.interactive_actions` | — | `consumer_session.confirm_close`, `run_session.confirm_close` |
| `create_fix_task_from_diagnosis` | `agent.actions.diagnostic_actions` | push_note | `diagnose_issue.create_fix_task` |
| `curate_book_result` | `agent.actions.curation_actions` | end_inference_session, purge_inference_snapshot | `curate_paper.book_result` |
| `curate_drain_batch` | `agent.actions.curation_actions` | — | `curate_drain.drain` |
| `curate_ingest_review` | `agent.actions.curation_actions` | purge_inference_snapshot, start_inference_session, session_inference, session_snapshot | `curate_paper.ingest_review` |
| `curate_pack_data` | `agent.actions.curation_actions` | session_inference, end_inference_session, start_inference_session | `curate_paper.pack_data` |
| `curate_sweep_next` | `agent.actions.curation_actions` | save_mission | `curate_control.curate_sweep_next` |
| `derive_curation_goals` | `agent.actions.curation_actions` | save_mission | `curate_control.bootstrap_goals` |
| `derive_directive_goals` | `agent.actions.mission_actions` | save_mission | `replan.derive_directive_goals` |
| `derive_extraction_goals` | `agent.actions.extraction_actions` | save_mission | `extract_control.bootstrap_goals` |
| `derive_project_goals` | `agent.actions.mission_actions` | run_inference, save_mission | `design_and_plan.derive_goals` |
| `derive_research_goals` | `agent.actions.research_plan_actions` | save_mission | `plan_research.derive_goals` |
| `derive_task_goal` | `agent.actions.operations_actions` | save_mission | `ops_control.bootstrap_goals` |
| `design_gate` | `agent.actions.mission_actions` | — | `design_and_plan.design_gate_route`, `design_and_plan.design_gate_facts` |
| `detect_solver_task` | `agent.actions.operations_actions` | — | `quality_gate.probe_gate`, `ops_task.probe_gate` |
| `discover_lane_record` | `agent.actions.intake_actions` | — | `discover_drain.record` |
| `discover_lane_select` | `agent.actions.intake_actions` | — | `discover_drain.select` |
| `end_inference_session` | `agent.actions.interactive_actions` | end_inference_session | `classify.end_router_session`, `deep_search.end_session`, `escalate.end_session_resolved` (+16) |
| `enter_idle` | `agent.actions.mission_actions` | — | `mission_control.idle`, `mission_control_contracted.idle`, `mission_control_integrated.idle` (+6) |
| `escalation_fold_consult` | `agent.actions.escalation_actions` | — | `escalate.fold_consult` |
| `escalation_fold_search` | `agent.actions.escalation_actions` | — | `escalate.fold_search` |
| `escalation_propose` | `agent.actions.escalation_actions` | read_file | `escalate.do_propose` |
| `escalation_read` | `agent.actions.escalation_actions` | — | `escalate.do_read` |
| `escalation_run` | `agent.actions.escalation_actions` | — | `escalate.do_run` |
| `evaluate_deterministic_result` | `agent.actions.pipeline_actions` | load_mission | `interact.evaluate_deterministic` |
| `exa_probe_gate` | `agent.actions.operations_actions` | — | `ops_task.exa_probe_gate` |
| `exa_search` | `agent.actions.refinement_actions` | mcp_connect | `chat_control.run_search`, `research.search`, `ops_task.exa_search` |
| `execute_commands_batch` | `agent.actions.interactive_actions` | — | `run_commands.execute_commands` |
| `execute_project_setup` | `agent.actions.refinement_actions` | file_exists, run_command, write_file | `ops_task.run_provision` |
| `execute_symbol_trace` | `agent.actions.diagnosis_session_actions` | read_file | `diagnose_issue.execute_trace`, `diagnose_issue.author_trace` |
| `extract_pdf_batch` | `agent.actions.extraction_actions` | run_command, load_mission | `extract_pdfs.extract` |
| `extract_search_queries` | `agent.actions.refinement_actions` | — | `research.extract_queries`, `discover_round.extract_queries` |
| `extract_symbol_bodies` | `agent.actions.ast_actions` | — | `file_ops.extract_symbols` |
| `fetch_symbol_body` | `agent.actions.ast_actions` | read_file | `rewrite.fetch_symbol` |
| `fetch_world_entry` | `agent.actions.interactive_actions` | — | `interact.fetch_world_entry`, `survey.fetch_world_entry` |
| `fig_review_batch` | `agent.actions.curation_actions` | run_command | `fig_review.review_figs` |
| `fig_review_sweep_next` | `agent.actions.curation_actions` | save_mission | `curate_control.fig_review_sweep_next` |
| `figtext_drain_batch` | `agent.actions.curation_actions` | — | `figtext_drain.drain` |
| `finalize_crosslinks` | `agent.actions.research_gate_actions` | write_file | `research_gate.finalize_crosslinks` |
| `finalize_edit_session` | `agent.actions.ast_actions` | load_mission, save_mission, end_inference_session | `patch.finalize` |
| `finalize_mission` | `agent.actions.mission_actions` | archive_overflow, save_mission | `mission_control.completed`, `mission_control.aborted`, `mission_control_contracted.completed` (+15) |
| `flag_rewrite_too_large` | `agent.actions.registry` | — | `rewrite.too_large` |
| `flush_transient_files` | `agent.actions.interactive_actions` | load_mission, list_directory, save_mission | `interact.flush_transient_success`, `interact.flush_transient_failure`, `quality_gate.flush_transient_ux` (+4) |
| `functional_sweep_next` | `agent.actions.mission_actions` | save_mission | `mission_control.functional_sweep_next`, `mission_control_contracted.functional_sweep_next`, `mission_control_integrated.functional_sweep_next` (+1) |
| `gate_author_test` | `agent.actions.diagnosis_session_actions` | load_mission | `diagnose_issue.author_test_gate` |
| `gate_goal_acceptance` | `agent.actions.pipeline_actions` | load_mission, save_mission | `interact.load_stored_checks` |
| `gate_reground_criteria` | `agent.actions.oracle_actions` | — | `ops_task.gate_reground_criteria` |
| `gate_reground_output_format` | `agent.actions.oracle_actions` | — | `ops_task.gate_reground` |
| `gather_contention` | `agent.actions.contention_actions` | save_mission | `replan.gather_contention` |
| `generate_content_batch` | `agent.actions.contract_swarm_actions` | run_inference, save_mission | `create_content_batch.fan_out_content` |
| `goal_search_gate` | `agent.actions.diagnosis_session_actions` | load_mission, save_mission | `diagnose_issue.search_gate` |
| `ground_design_gate_verdict` | `agent.actions.mission_actions` | save_mission | `design_and_plan.design_gate_ground` |
| `handle_events` | `agent.actions.mission_actions` | save_mission, ack_events | `mission_control.process_events`, `mission_control_contracted.process_events`, `mission_control_integrated.process_events` (+6) |
| `harvest_polish_findings` | `agent.actions.polish_actions` | save_mission | `mission_control.harvest_polish_findings`, `mission_control_contracted.harvest_polish_findings`, `mission_control_integrated.harvest_polish_findings` (+1) |
| `harvest_quality_findings` | `agent.actions.mission_actions` | load_mission, save_mission | `mission_control.harvest_quality_findings`, `mission_control_contracted.harvest_quality_findings`, `mission_control_integrated.harvest_quality_findings` (+1) |
| `harvest_research_findings` | `agent.actions.research_plan_actions` | load_mission, push_note, save_mission | `research_control_v3.harvest_findings` |
| `insert_new_symbol` | `agent.actions.ast_actions` | — | `add_symbol.insert_and_write` |
| `judge_task_completion` | `agent.actions.operations_actions` | save_mission | `ops_task.decide` |
| `load_mission_state` | `agent.actions.mission_actions` | load_mission, read_events | `classify.load_mission`, `create_content_batch.load_state`, `build_structure.load_state` (+22) |
| `load_next_file` | `agent.actions.ast_actions` | read_file | `patch.advance_file` |
| `load_query_history` | `agent.actions.scholarly_actions` | — | `discover_round.load_history` |
| `localize_fix_target` | `agent.actions.frame_actions` | run_inference | `file_ops.run_localize` |
| `log_completion` | `agent.actions.registry` | — | `classify.failed`, `design_and_plan.failed`, `ingest_workspace.failed` (+2) |
| `log_validation_notes` | `agent.actions.pipeline_actions` | push_note | `file_ops.log_and_report_success` |
| `lookup_validation_env` | `agent.actions.pipeline_actions` | — | `build_structure.lookup_env`, `file_ops.lookup_env`, `build_contracts.lookup_env` (+2) |
| `mark_quality_verified` | `agent.actions.polish_actions` | — | `mission_control.mark_quality_verified`, `mission_control_contracted.mark_quality_verified`, `mission_control_integrated.mark_quality_verified` (+1) |
| `merge_candidates` | `agent.actions.scholarly_actions` | — | `discover_round.merge` |
| `mine_bibliographies` | `agent.actions.scholarly_actions` | read_file | `biblio_drain.mine` |
| `name_edit_failure` | `agent.actions.file_ops_actions` | — | `add_symbol.report_failure`, `add_symbol.failed`, `create.failed` (+1) |
| `next_import_fix` | `agent.actions.frame_actions` | read_file | `file_ops.next_import_fix` |
| `noop` | `agent.actions.registry` | — | — |
| `note_empty_session` | `agent.actions.interactive_actions` | — | `interact.note_empty_session` |
| `note_failed_edit` | `agent.actions.reporting_actions` | — | `file_ops.note_failed_edit` |
| `note_gate_without_terminal` | `agent.actions.interactive_actions` | — | `quality_gate.no_terminal` |
| `note_lost_ux_assessment` | `agent.actions.interactive_actions` | — | `quality_gate.check_ux_assessment` |
| `note_setup_skipped` | `agent.actions.reporting_actions` | — | `project_ops.skip_setup` |
| `ocr_drain_batch` | `agent.actions.extraction_actions` | — | `ocr_drain.drain` |
| `ocr_loop_batch` | `agent.actions.ocr_loop_actions` | — | `ocr_loop_drain.drain` |
| `open_escalation_session` | `agent.actions.escalation_actions` | start_inference_session | `escalate.start_session` |
| `open_router_session` | `agent.actions.router_actions` | start_inference_session | `classify.open_router_session` |
| `open_search_session` | `agent.actions.deep_search_actions` | start_inference_session | `deep_search.start_session` |
| `open_structural_session` | `agent.actions.session_structural_actions` | start_inference_session | `build_structure_session.open_session` |
| `oversize_cut_batch` | `agent.actions.oversize_cut` | — | `oversize_cut_drain.drain` |
| `park_on_gate_fault` | `agent.actions.mission_actions` | load_mission, save_mission | `mission_control.admission_blocked`, `mission_control.structural_blocked`, `mission_control.functional_blocked` (+21) |
| `parse_and_store_architecture` | `agent.actions.mission_actions` | save_mission | `design_and_plan.parse_architecture`, `design_and_plan.parse_architecture_reconcile`, `ingest_workspace.parse_architecture` |
| `parse_and_store_research_plan` | `agent.actions.research_plan_actions` | save_mission | `plan_research.parse_plan` |
| `parse_contracts` | `agent.actions.contract_swarm_actions` | — | `build_contracts.parse_contracts`, `build_structure_contracted.parse_contracts`, `build_structure_integrated.parse_contracts` |
| `parse_dep_check_result` | `agent.actions.pipeline_actions` | — | `quality_gate.parse_dep_result` |
| `parse_inference_json` | `agent.actions.pipeline_actions` | — | `interact.parse_evaluation` |
| `pdf_extract_sweep_next` | `agent.actions.extraction_actions` | save_mission | `extract_control.pdf_extract_sweep_next` |
| `persist_routing` | `agent.actions.mission_actions` | save_mission, write_file | `classify.persist_routing` |
| `persist_transient_files` | `agent.actions.mission_actions` | load_mission, save_mission | `project_ops.persist_artifacts` |
| `persist_validation_env` | `agent.actions.pipeline_actions` | write_file | `set_env.persist_env` |
| `polish_entry_not_run` | `agent.actions.polish_actions` | — | `polish_gate.no_product`, `polish_gate.no_brief`, `polish_gate.no_terminal` |
| `prepare_finding_verification` | `agent.actions.verification_actions` | — | `quality_gate.prepare_finding_verification` |
| `prepare_frame` | `agent.actions.frame_actions` | — | `patch_module.prepare_frame` |
| `prepare_insert_context` | `agent.actions.ast_actions` | — | `add_symbol.prepare` |
| `prepare_next_rewrite` | `agent.actions.ast_actions` | — | `patch.begin_rewrite` |
| `prepare_questionnaire` | `agent.actions.polish_actions` | — | `polish_gate.prepare_questionnaire` |
| `prepare_tag_grounding` | `agent.actions.research_gate_actions` | — | `research_gate.prepare_grounding` |
| `probe_eval_context` | `agent.actions.interactive_actions` | — | `interact.choose_eval_mode`, `quality_gate.choose_ux_eval_mode`, `survey.choose_eval_mode` |
| `push_note` | `agent.actions.refinement_actions` | push_note | `design_and_plan.save_research`, `file_ops.report_bail`, `ingest_workspace.save_research` |
| `quality_sweep_next` | `agent.actions.mission_actions` | save_mission | `mission_control.quality_sweep_next`, `mission_control_contracted.quality_sweep_next`, `mission_control_integrated.quality_sweep_next` (+1) |
| `read_files` | `agent.actions.registry` | read_file | `file_ops.check_exists`, `file_ops.read_target`, `file_ops.reread_after_module_fix` (+1) |
| `read_shipped_docs` | `agent.actions.polish_actions` | list_directory, read_file | `polish_gate.read_docs` |
| `reconcile_acceptance` | `agent.actions.pipeline_actions` | save_mission | `interact.reconcile_acceptance` |
| `record_answer` | `agent.actions.polish_actions` | — | `polish_gate.record_answer` |
| `record_completion_verify` | `agent.actions.oracle_actions` | — | `ops_task.record_completion_verify` |
| `record_finding_verification` | `agent.actions.verification_actions` | — | `quality_gate.record_and_advance`, `quality_gate.record_probe_error` |
| `record_output_sanity` | `agent.actions.oracle_actions` | — | `ops_task.record_sanity` |
| `record_tag_grounding` | `agent.actions.research_gate_actions` | — | `research_gate.record_grounding` |
| `record_unresolved_fix_target` | `agent.actions.mission_actions` | save_mission | `mission_control.record_unresolved_fix_target`, `mission_control_contracted.record_unresolved_fix_target`, `mission_control_integrated.record_unresolved_fix_target` (+1) |
| `recover_oa_locations` | `agent.actions.scholarly_actions` | — | `oa_recover_drain.drain` |
| `regression_sweep` | `agent.actions.mission_actions` | save_mission | `mission_control.regression_sweep_next`, `mission_control_contracted.regression_sweep_next`, `mission_control_integrated.regression_sweep_next` (+1) |
| `remove_module_line` | `agent.actions.frame_actions` | — | `file_ops.remove_module_line` |
| `reopen_curation_goal` | `agent.actions.curation_actions` | save_mission | `curate_control.reopen_goal` |
| `reopen_extraction_goal` | `agent.actions.extraction_actions` | save_mission | `extract_control.reopen_goal` |
| `repack_drain_batch` | `agent.actions.curation_actions` | — | `repack_drain.drain` |
| `reprobe_completion` | `agent.actions.oracle_actions` | run_command, read_file | `ops_task.reprobe_completion` |
| `research_decompose` | `agent.actions.deep_research_actions` | run_inference | `deep_research.decompose` |
| `research_merge_reflect` | `agent.actions.deep_research_actions` | run_inference | `deep_research.merge_reflect` |
| `research_select` | `agent.actions.deep_research_actions` | run_inference | `deep_research.select` |
| `research_synthesize` | `agent.actions.deep_research_actions` | run_inference | `deep_research.synthesize` |
| `research_verify` | `agent.actions.deep_research_actions` | run_inference | `deep_research.verify` |
| `research_wave` | `agent.actions.deep_research_actions` | mcp_connect, run_inference | `deep_research.wave` |
| `rewind_session_turn` | `agent.actions.session_structural_actions` | — | `build_structure_session.rewind_failed_file` |
| `rewrite_frame_turn` | `agent.actions.frame_actions` | run_inference | `patch_module.rewrite_frame` |
| `rewrite_symbol_turn` | `agent.actions.ast_actions` | session_inference | `patch.rewrite_symbol` |
| `route_polish_findings` | `agent.actions.polish_actions` | — | `polish_gate.route_findings` |
| `router_read` | `agent.actions.router_actions` | — | `classify.do_read` |
| `router_run` | `agent.actions.router_actions` | — | `classify.do_run` |
| `run_batch_file_checks` | `agent.actions.batch_structural_actions` | read_file | `build_structure.run_batch_checks`, `build_contracts.run_batch_checks`, `build_structure_contracted.run_batch_checks` (+1) |
| `run_contract_doctests` | `agent.actions.contract_swarm_actions` | run_command | `build_contracts.run_doctests`, `build_structure_integrated.run_doctests` |
| `run_contract_typecheck` | `agent.actions.contract_swarm_actions` | read_file | `build_structure.run_type_check`, `build_contracts.run_type_check`, `build_structure_contracted.run_type_check` (+1) |
| `run_goal_acceptance` | `agent.actions.pipeline_actions` | — | `interact.run_acceptance_checks` |
| `run_property_probe` | `agent.actions.operations_actions` | write_file, run_command | `quality_gate.probe_run`, `ops_task.probe_run` |
| `run_test_suite_gate` | `agent.actions.mission_actions` | run_command, save_mission | `mission_control.dispatch_test_gate`, `mission_control_contracted.dispatch_test_gate`, `mission_control_integrated.dispatch_test_gate` (+1) |
| `run_validation_checks` | `agent.actions.refinement_actions` | run_command, load_mission | `quality_gate.execute_checks`, `ops_task.run_checks` |
| `run_validation_checks_from_env` | `agent.actions.pipeline_actions` | run_command, load_mission, write_state, save_mission | `file_ops.run_checks` |
| `scan_project` | `agent.actions.refinement_actions` | list_directory, read_file, load_mission | `design_and_plan.scan_workspace`, `ingest_workspace.scan_workspace`, `polish_gate.scan_project` (+5) |
| `scholarly_search` | `agent.actions.scholarly_actions` | — | `discover_round.search` |
| `search_run` | `agent.actions.deep_search_actions` | mcp_connect | `deep_search.do_search` |
| `send_interaction` | `agent.actions.interactive_actions` | mcp_call_tool | `consumer_session.execute_interaction`, `run_session.execute_interaction` |
| `session_next_file` | `agent.actions.session_structural_actions` | — | `build_structure_session.next_file` |
| `size_world_view` | `agent.actions.interactive_actions` | — | `interact.size_world`, `survey.size_world` |
| `slice_batch_files` | `agent.actions.batch_structural_actions` | fetch_runaway_capture | `build_structure.slice_and_write`, `build_structure_contracted.slice_and_write`, `build_structure_integrated.slice_and_write` |
| `snapshot_workspace` | `agent.actions.interactive_actions` | load_mission, list_directory | `interact.snapshot_workspace`, `survey.snapshot_workspace` |
| `snowball_expand` | `agent.actions.scholarly_actions` | — | `discover_round.snowball` |
| `splice_frame` | `agent.actions.frame_actions` | — | `patch_module.splice` |
| `split_consumer_brief` | `agent.actions.polish_actions` | — | `polish_gate.split_brief` |
| `start_diagnosis_session` | `agent.actions.diagnosis_session_actions` | start_inference_session, list_directory, load_mission | `diagnose_issue.start_session` |
| `start_edit_session` | `agent.actions.ast_actions` | start_inference_session | `patch.start_session` |
| `start_interactive_session` | `agent.actions.interactive_actions` | mcp_connect, venv_env_overrides, mcp_call_tool, start_inference_session | `consumer_session.start_session`, `run_commands.start_terminal`, `run_session.start_session` |
| `stop_without_mission` | `agent.actions.mission_actions` | — | `create_content_batch.no_mission`, `build_structure.no_mission`, `build_structure_session.no_mission` (+6) |
| `store_data_registry` | `agent.actions.contract_swarm_actions` | — | `build_contracts.store_data_registry`, `build_structure_contracted.store_data_registry`, `build_structure_integrated.store_data_registry` |
| `store_env_escalation_findings` | `agent.actions.mission_actions` | load_mission, save_mission | `mission_control.store_env_escalation`, `mission_control_contracted.store_env_escalation`, `mission_control_integrated.store_env_escalation` (+1) |
| `store_goal_acceptance` | `agent.actions.pipeline_actions` | save_mission | `interact.store_acceptance` |
| `store_goal_search_findings` | `agent.actions.diagnosis_session_actions` | save_mission | `diagnose_issue.store_search_findings` |
| `store_reground_criteria` | `agent.actions.operations_actions` | save_mission | `ops_task.store_reground_criteria` |
| `store_reground_output_format` | `agent.actions.operations_actions` | save_mission | `ops_task.store_reground_format` |
| `store_search_findings` | `agent.actions.operations_actions` | save_mission | `ops_task.store_search_findings` |
| `store_survey_acceptance` | `agent.actions.survey_actions` | load_mission, save_mission | `survey.store_checks`, `survey.store_repaired_checks` |
| `structural_sweep_next` | `agent.actions.mission_actions` | save_mission | `mission_control.structural_sweep_next`, `mission_control_contracted.structural_sweep_next`, `mission_control_integrated.structural_sweep_next` (+1) |
| `supervise_corpus` | `agent.actions.intake_actions` | — | `research_control_v3.supervise` |
| `swarm_diagnose_batch` | `agent.actions.contract_swarm_actions` | read_file, run_inference, save_mission | `diagnose_batch.fan_out_triage` |
| `swarm_generate_symbols` | `agent.actions.contract_swarm_actions` | run_inference | `build_contracts.fan_out_workers`, `build_structure_integrated.fan_out_workers` |
| `synth_check_done` | `agent.actions.synth_actions` | — | `synth_control.check_done` |
| `synth_generate_round` | `agent.actions.synth_actions` | — | `synth_control.generate_round` |
| `synth_plan_round` | `agent.actions.synth_actions` | — | `synth_control.plan_round` |
| `systemic_scan` | `agent.actions.diagnosis_session_actions` | session_inference | `diagnose_issue.systemic_scan` |
| `table_triage_drain_batch` | `agent.actions.table_triage_actions` | — | `table_triage_drain.drain` |
| `translate_data_ops_turn` | `agent.actions.data_ops_actions` | read_file, run_inference | `data_patch.translate_ops` |
| `translate_drain_batch` | `agent.actions.translation_actions` | read_file, run_inference | `translate_drain.drain` |
| `validate_cross_file_consistency` | `agent.actions.research_actions` | list_directory, read_file | `quality_gate.cross_file_check` |
| `verify_project_env` | `agent.actions.pipeline_actions` | file_exists, read_file, run_command | `project_ops.verify_env`, `project_ops.verify_env_after_escalation` |
| `warning_sweep_next` | `agent.actions.mission_actions` | save_mission | `mission_control.warning_sweep_next`, `mission_control_contracted.warning_sweep_next`, `mission_control_integrated.warning_sweep_next` (+1) |
| `write_patched_file` | `agent.actions.ast_actions` | — | `patch.write_file` |
| `write_session_file` | `agent.actions.session_structural_actions` | — | `build_structure_session.write_file` |

## Step Templates

| Template | Action | Used By |
|----------|--------|---------|
| `apply_batch_results` | `apply_batch_results` | `build_contracts.apply_results`, `build_structure_integrated.apply_results` |
| `close_session` | `end_inference_session` | `build_structure_session.close_success`, `build_structure_session.close_failed`, `diagnose_issue.end_session`, `diagnose_issue.end_session_failure`, `interact.release_session_for_eval` (+14) |
| `controller_idle` | `enter_idle` | `curate_control.idle`, `extract_control.idle`, `ops_control.idle`, `research_control_v3.idle`, `synth_control.idle` |
| `controller_next` | `noop` | `synth_control.next_round` |
| `cross_file_check` | `validate_cross_file_consistency` | `quality_gate.cross_file_check` |
| `edit_failed` | `name_edit_failure` | `add_symbol.report_failure`, `add_symbol.failed` |
| `execute_search` | `exa_search` | `research.search` |
| `extract_symbols` | `extract_symbol_bodies` | `file_ops.extract_symbols` |
| `flush_transient` | `flush_transient_files` | `interact.flush_transient_success`, `interact.flush_transient_failure`, `quality_gate.flush_transient_ux`, `quality_gate.flush_transient_probe`, `quality_gate.flush_transient_final` (+2) |
| `gate_blocked` | `park_on_gate_fault` | `curate_control.sweep_blocked`, `curate_control.gate_blocked`, `extract_control.gate_blocked`, `research_control_v3.gate_blocked` |
| `gather_project_context` | `flow` | `interact.gather_context`, `project_ops.gather_context`, `rewrite.gather_context`, `survey.gather_context` |
| `load_mission` | `load_mission_state` | `design_and_plan.load_mission`, `ingest_workspace.load_mission`, `replan.load_mission`, `curate_control.load_state`, `extract_control.load_state` (+7) |
| `load_mission_or_stop` | `load_mission_state` | `build_structure.load_state`, `build_structure_session.load_state`, `diagnose_batch.load_state`, `catalog_drain.load_mission`, `discover_drain.load_mission` (+1) |
| `lookup_env` | `lookup_validation_env` | — |
| `mission_aborted` | `finalize_mission` | — |
| `no_mission` | `stop_without_mission` | — |
| `process_events` | `handle_events` | `curate_control.process_events`, `extract_control.process_events`, `ops_control.process_events`, `research_control_v3.process_events`, `synth_control.process_events` |
| `push_note` | `push_note` | `design_and_plan.save_research`, `ingest_workspace.save_research` |
| `read_target_file` | `read_files` | `file_ops.read_target`, `file_ops.reread_after_module_fix`, `rewrite.read_target` |
| `return_failed` | `noop` | `build_structure.report_failed`, `build_structure_session.report_failed`, `build_contracts.report_failed`, `build_structure_contracted.report_failed`, `build_structure_integrated.report_failed` (+2) |
| `return_success` | `noop` | `build_contracts.report_success`, `build_structure_contracted.report_success`, `build_structure_integrated.report_success`, `diagnose_batch.report_success`, `create_content_batch.report_success` |
| `return_to_director` | `noop` | `diagnose_issue.done`, `diagnose_issue.failed`, `file_ops.report_success`, `file_ops.report_failure`, `file_ops.report_diagnosed` (+7) |
| `run_batch_checks` | `run_batch_file_checks` | `build_structure.run_batch_checks`, `build_contracts.run_batch_checks`, `build_structure_contracted.run_batch_checks`, `build_structure_integrated.run_batch_checks` |
| `run_set_env` | `flow` | — |
| `run_type_check` | `run_contract_typecheck` | `build_structure.run_type_check`, `build_contracts.run_type_check`, `build_structure_contracted.run_type_check`, `build_structure_integrated.run_type_check` |
| `scan_workspace` | `scan_project` | `design_and_plan.scan_workspace`, `ingest_workspace.scan_workspace`, `polish_gate.scan_project`, `quality_gate.scan_project`, `replan.scan_workspace` (+1) |
| `slice_batch` | `slice_batch_files` | `build_structure.slice_and_write`, `build_structure_contracted.slice_and_write`, `build_structure_integrated.slice_and_write` |
| `snapshot_workspace` | `snapshot_workspace` | `interact.snapshot_workspace`, `survey.snapshot_workspace` |
| `terminal_failure` | `noop` | `patch.session_failed`, `quality_gate.gate_fail`, `quality_gate.pass_empty`, `research_gate.gate_fail` |
| `terminal_success` | `noop` | `data_patch.finalize`, `prepare_context.empty_project`, `quality_gate.gate_pass`, `research_gate.gate_pass` |
| `tool_loop_gate` | `noop` | `classify.check_budget`, `deep_search.check_budget`, `escalate.check_budget` |
| `write_files` | `apply_multi_file_changes` | `create.write_files`, `project_ops.write_files`, `rewrite.write_file` |