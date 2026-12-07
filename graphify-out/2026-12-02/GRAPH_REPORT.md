# Graph Report - BTP  (2026-12-01)

## Corpus Check
- Corpus is ~46,102 words - fits in a single context window. You may not need a graph.

## Summary
- 921 nodes · 2172 edges · 66 communities (54 shown, 12 thin omitted)
- Extraction: 90% EXTRACTED · 10% INFERRED · 0% AMBIGUOUS · INFERRED: 207 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Extended Analysis & Plotting
- LLM Output Validation Gate
- Streamlit Demo UI
- Experiment Configuration
- Episodic Memory Store
- Agentic Selection Architecture
- Evaluation Metrics
- QoS Drift Simulation
- Skyline & Numba Kernels
- QWS Constants & Synthetic Data
- Agent Reasoning & LLM Protocol
- WS-DREAM Experiment Runner
- Anthropic & OpenAI Backends
- Pool Preprocessing & Sampling
- Agent Controller & Decision Loop
- WS-DREAM Dataset Loaders
- CSV Experiment Storage
- Controller & Perception Types
- Weighted Sum Baseline
- Demo Heuristic Backend
- QWS Dataset v2.0 Schema
- TOPSIS Baseline
- Candidate Pool Perception
- QWS Dataset Loader
- Evaluation Protocol & Tests
- Inferred Attribute Weights (Current)
- Inferred Attribute Weights (Past)
- WS-DREAM Loader Tests
- LLM JSON Output Parser
- Dataset Download Orchestrator
- Paper Methodology & Hypotheses
- Held-Out QWS Regret Heatmap
- Results Overview (Current)
- Task-Kind Generalization (Current)
- Sudden Drift Trace (Current)
- Task-Kind Generalization (Past)
- Concurrent Experiment Runner
- Sudden Drift Trace (Past)
- Held-Out QWS Heatmap (Past)
- Results Overview (Past)
- Task Profiles & Held-Out Tasks
- Adaptation Lag Chart (Past)
- QWS Regret Distribution (Past)
- Adaptation Lag Chart (Current)
- Cost-Quality Pareto Frontier
- QWS Regret Distribution (Current)
- Regret by Condition (Current)
- Drift Failover Timeline (Current)
- Regret by Condition (Past)
- Drift Failover Timeline (Past)
- Latency by Condition (Current)
- Strategy Selection Frequency (Current)
- API Calls Efficiency Chart
- Latency by Condition (Past)
- Strategy Selection Frequency (Past)
- SQLite LLM Response Cache
- Agent Decision Latency (Current)
- Agent Decision Latency (Past)
- AgentDecision Data Model
- Decision Regret Metric
- Run All Shell Script
- Thread-Pooled Runner Concept
- Global Fixed Baseline Concept
- BTP Project Root

## God Nodes (most connected - your core abstractions)
1. `CandidatePool` - 55 edges
2. `AgentController` - 29 edges
3. `validate_agent_output()` - 24 edges
4. `LLMBackend` - 21 edges
5. `summarize_pool()` - 20 edges
6. `topsis()` - 20 edges
7. `run_stable_protocol()` - 20 edges
8. `run_drift_protocol()` - 18 edges
9. `MemoryStore` - 17 edges
10. `load_wsdream_dataset1()` - 17 edges

## Surprising Connections (you probably didn't know these)
- `SQLiteCache in AgentController` --semantically_similar_to--> `In-Memory Dictionary LLM Cache (AgentController._llm_cache)`  [INFERRED] [semantically similar]
  ARCHITECTURE.md → docs/spec.md
- `build_controller()` --calls--> `build_backend_from_config()`  [INFERRED]
  app/streamlit_demo.py → src/agentic_selection/agent/llm_backends.py
- `build_controller()` --calls--> `load_config()`  [INFERRED]
  app/streamlit_demo.py → src/agentic_selection/utils/config.py
- `main()` --calls--> `load_qws()`  [INFERRED]
  scripts/02_prepare_data.py → src/agentic_selection/data/qws_loader.py
- `main()` --calls--> `AgentController`  [INFERRED]
  scripts/04_run_stable_experiment.py → src/agentic_selection/agent/controller.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Deterministic MCDM Action Tools Controlled by Agent** — paper_agentic_cloud_selection_paper_perceive_reason_act_remember, paper_agentic_cloud_selection_paper_weighted_sum, paper_agentic_cloud_selection_paper_topsis, paper_agentic_cloud_selection_paper_skyline_then_topsis [EXTRACTED 1.00]
- **Modular OODA Agent Architecture Components** — architecture_agentic_cloud_service_selection, architecture_ooda_loop, architecture_candidate_pool, architecture_reasoning_strategy, architecture_sqlite_cache [EXTRACTED 1.00]
- **Real-World QoS Datasets & Disclosed Schema/Parsing Corrections** — paper_agentic_cloud_selection_paper_qws_dataset, paper_agentic_cloud_selection_paper_wsdream_dataset_1, paper_agentic_cloud_selection_paper_wsdream_dataset_2, readme_qws_schema_correction, readme_wsdream_dataset_split, readme_qws_parsing_fixes [EXTRACTED 1.00]
- **QWS Quality-of-Service Parameters** — data_raw_qws_qws_dataset_v2_response_time, data_raw_qws_qws_dataset_v2_availability, data_raw_qws_qws_dataset_v2_throughput, data_raw_qws_qws_dataset_v2_successability, data_raw_qws_qws_dataset_v2_reliability, data_raw_qws_qws_dataset_v2_compliance, data_raw_qws_qws_dataset_v2_best_practices, data_raw_qws_qws_dataset_v2_latency, data_raw_qws_qws_dataset_v2_documentation [EXTRACTED 1.00]
- **QWS Service Record Schema** — data_raw_qws_qws_dataset_v2_response_time, data_raw_qws_qws_dataset_v2_availability, data_raw_qws_qws_dataset_v2_throughput, data_raw_qws_qws_dataset_v2_successability, data_raw_qws_qws_dataset_v2_reliability, data_raw_qws_qws_dataset_v2_compliance, data_raw_qws_qws_dataset_v2_best_practices, data_raw_qws_qws_dataset_v2_latency, data_raw_qws_qws_dataset_v2_documentation, data_raw_qws_qws_dataset_v2_service_name, data_raw_qws_qws_dataset_v2_wsdl_address [EXTRACTED 1.00]
- **Adaptation Lag Comparison Across Experimental Conditions** — results_figures_adaptation_lag_by_condition_global_fixed, results_figures_adaptation_lag_by_condition_lookup_table, results_figures_adaptation_lag_by_condition_agent_weights_only, results_figures_adaptation_lag_by_condition_agent_full, results_figures_adaptation_lag_by_condition_mean_adaptation_lag [EXTRACTED 1.00]
- **Sudden Drift Failover Transition** — results_figures_drift_failover_timeline_drift_injection, results_figures_drift_failover_timeline_target_service, results_figures_drift_failover_timeline_alternative_service, results_figures_drift_failover_timeline_rapid_agent_failover [EXTRACTED 1.00]
- **QoS Shift Adaptation Policy Comparison** — results_figures_drift_trace_example_global_fixed, results_figures_drift_trace_example_lookup_table, results_figures_drift_trace_example_agent_weights_only, results_figures_drift_trace_example_full_agent [EXTRACTED 1.00]
- **Compared Service Selection Conditions in Results Overview** — results_figures_project_results_overview_global_fixed, results_figures_project_results_overview_lookup_table, results_figures_project_results_overview_agent_weights_only, results_figures_project_results_overview_agent_full [EXTRACTED 1.00]
- **QWS Trial-Level Regret Policy Comparison** — results_figures_qws_regret_distribution_global_fixed, results_figures_qws_regret_distribution_lookup_table, results_figures_qws_regret_distribution_agent_weights_only, results_figures_qws_regret_distribution_agent_full [EXTRACTED 1.00]
- **Evaluated Methods in QWS Mean Regret Comparison** — results_figures_qws_regret_heatmap_global_fixed, results_figures_qws_regret_heatmap_lookup_table, results_figures_qws_regret_heatmap_agent_weights_only, results_figures_qws_regret_heatmap_agent_full [EXTRACTED 1.00]
- **Agent Inferred QoS Weight Profiles Comparison** — results_figures_radar_chart_weights_batch_processing, results_figures_radar_chart_weights_streaming, results_figures_radar_chart_weights_compliance_sensitive_backend [EXTRACTED 1.00]
- **Decision Quality Method Comparison (Regret Across Conditions)** — results_figures_regret_by_condition_global_fixed, results_figures_regret_by_condition_lookup_table, results_figures_regret_by_condition_agent_weights_only, results_figures_regret_by_condition_agent_full [EXTRACTED 1.00]
- **Regret by Task Kind Compared Policies** — results_figures_regret_by_task_kind_global_fixed, results_figures_regret_by_task_kind_lookup_table, results_figures_regret_by_task_kind_agent_weights_only, results_figures_regret_by_task_kind_full_agent [EXTRACTED 1.00]
- **Agent Decision Strategies Compared by Selection Frequency** — results_figures_strategy_selection_frequency_weighted_sum, results_figures_strategy_selection_frequency_topsis, results_figures_strategy_selection_frequency_skyline_then_topsis [EXTRACTED 1.00]
- **Adaptation Lag Comparison Across Experimental Conditions After QoS Degradation** — results_past_results__0111_figures_adaptation_lag_by_condition_global_fixed, results_past_results__0111_figures_adaptation_lag_by_condition_lookup_table, results_past_results__0111_figures_adaptation_lag_by_condition_agent_weights_only, results_past_results__0111_figures_adaptation_lag_by_condition_agent_full, results_past_results__0111_figures_adaptation_lag_by_condition_mean_adaptation_lag [EXTRACTED 1.00]
- **Sudden Drift Failover Flow** — results_past_results__0111_figures_drift_failover_timeline_drift_injection_round_8, results_past_results__0111_figures_drift_failover_timeline_target_service, results_past_results__0111_figures_drift_failover_timeline_alternative_service, results_past_results__0111_figures_drift_failover_timeline_rapid_service_failover [EXTRACTED 1.00]
- **Sudden QoS Shift Adaptation Comparison** — results_past_results__0111_figures_drift_trace_example_full_agent, results_past_results__0111_figures_drift_trace_example_agent_weights_only, results_past_results__0111_figures_drift_trace_example_global_fixed, results_past_results__0111_figures_drift_trace_example_lookup_table, results_past_results__0111_figures_drift_trace_example_qos_degradation_round_8 [EXTRACTED 1.00]
- **Exact-Match Dictionary Caching Latency Comparison** — results_past_results__0111_figures_latency_by_condition_system_response_time_chart, results_past_results__0111_figures_latency_by_condition_mean_latency_seconds, results_past_results__0111_figures_latency_by_condition_exact_match_dictionary_caching, results_past_results__0111_figures_latency_by_condition_agent_weights_only, results_past_results__0111_figures_latency_by_condition_agent_full [EXTRACTED 1.00]
- **Evaluated Cost vs. Quality Strategies** — results_past_results__0111_figures_pareto_frontier_global_fixed, results_past_results__0111_figures_pareto_frontier_lookup_table, results_past_results__0111_figures_pareto_frontier_agent_weights_only, results_past_results__0111_figures_pareto_frontier_agent_full [EXTRACTED 1.00]
- **Evaluated Cloud Service Selection Conditions** — results_past_results__0111_figures_project_results_overview_global_fixed, results_past_results__0111_figures_project_results_overview_lookup_table, results_past_results__0111_figures_project_results_overview_agent_weights_only, results_past_results__0111_figures_project_results_overview_agent_full [EXTRACTED 1.00]
- **QWS Trial-Level Regret Comparison Across Methods** — results_past_results__0111_figures_qws_regret_distribution_global_fixed, results_past_results__0111_figures_qws_regret_distribution_lookup_table, results_past_results__0111_figures_qws_regret_distribution_agent_weights_only, results_past_results__0111_figures_qws_regret_distribution_agent_full [EXTRACTED 1.00]
- **Methods Compared on QWS Mean Regret** — results_past_results__0111_figures_qws_regret_heatmap_global_fixed, results_past_results__0111_figures_qws_regret_heatmap_lookup_table, results_past_results__0111_figures_qws_regret_heatmap_agent_weights_only, results_past_results__0111_figures_qws_regret_heatmap_agent_full [EXTRACTED 1.00]
- **Agent Inferred Attribute Weight Profiles** — results_past_results__0111_figures_radar_chart_weights_batch_processing, results_past_results__0111_figures_radar_chart_weights_streaming, results_past_results__0111_figures_radar_chart_weights_compliance_sensitive_backend [EXTRACTED 1.00]
- **Decision Quality Comparison Across Four Methods** — results_past_results__0111_figures_regret_by_condition_global_fixed, results_past_results__0111_figures_regret_by_condition_lookup_table, results_past_results__0111_figures_regret_by_condition_agent_weights_only, results_past_results__0111_figures_regret_by_condition_agent_full [EXTRACTED 1.00]
- **Mean Regret Comparison Across Task Kinds** — results_past_results__0111_figures_regret_by_task_kind_global_fixed, results_past_results__0111_figures_regret_by_task_kind_lookup_table, results_past_results__0111_figures_regret_by_task_kind_agent_weights_only, results_past_results__0111_figures_regret_by_task_kind_full_agent [EXTRACTED 1.00]
- **Agent Strategy Selection Frequency Comparison** — results_past_results__0111_figures_strategy_selection_frequency_weighted_sum, results_past_results__0111_figures_strategy_selection_frequency_topsis, results_past_results__0111_figures_strategy_selection_frequency_skyline_then_topsis [EXTRACTED 1.00]

## Communities (66 total, 12 thin omitted)

### Community 0 - "Extended Analysis & Plotting"
Cohesion: 0.08
Nodes (43): main(), _parse_trace(), _plot_drift_trace(), _plot_latency(), _plot_strategy_frequency(), _plot_task_kind_regret(), _read_csv(), _read_memory_records() (+35 more)

### Community 1 - "LLM Output Validation Gate"
Cohesion: 0.05
Nodes (36): default_degenerate_threshold(), _fallback(), validate_agent_output(), ValidationResult, get_lookup_weights(), nearest_profile_key(), get_wsdream_lookup_weights(), test_all_profile_weights_sum_to_one_and_cover_all_attributes() (+28 more)

### Community 2 - "Streamlit Demo UI"
Cohesion: 0.08
Nodes (16): bar_data(), load_qws(), load_result_table(), score_table(), main(), main(), check_processed_data(), main() (+8 more)

### Community 3 - "Experiment Configuration"
Cohesion: 0.06
Nodes (33): agent, k_memory, tool_menu, base_seed, degradation_magnitude, degradation_profile, degrade_start_round, n_rounds (+25 more)

### Community 4 - "Episodic Memory Store"
Cohesion: 0.16
Nodes (13): format_digest(), make_record(), MemoryRecord, MemoryStore, new_record_id(), test_format_digest_empty_records_returns_empty_string(), test_format_digest_includes_task_and_outcome(), test_memory_append_and_load_roundtrip() (+5 more)

### Community 5 - "Agentic Selection Architecture"
Cohesion: 0.08
Nodes (27): Agentic Cloud Service Selection Framework, CandidatePool Dataclass, ReasoningStrategy Interface (DirectWeightReasoner, ClassificationReasoner), SQLiteCache in AgentController, Experiment Pipeline Validation Log (144 Passed Pytest Suite & 2,507 QWS Check), Al-Masri & Mahmoud (2007) QWS Web Service Discovery, IEEE ICWS 2026 Call for Papers (Era of Agentic AI), Idrissi (2015) Agent-based Skyline and ELECTRE-Is (+19 more)

### Community 6 - "Evaluation Metrics"
Cohesion: 0.14
Nodes (19): adaptation_lag(), AdaptationLagResult, DecisionCostSummary, fallback_trigger_rate(), mean_confidence_interval(), MeanCI, stability(), summarize_decision_cost() (+11 more)

### Community 7 - "QoS Drift Simulation"
Cohesion: 0.15
Nodes (15): _degradation_curve(), DriftSequence, find_common_top_choice(), simulate_drift_sequence(), wsdream2_to_drift_sequence(), _run_single_drift_trial(), make_pool(), test_find_common_top_choice_consensus() (+7 more)

### Community 8 - "Skyline & Numba Kernels"
Cohesion: 0.14
Nodes (11): rank_skyline_then_topsis(), skyline(), _skyline_numba(), skyline_then_topsis(), CandidatePool, test_skyline_all_nondominated_when_no_dominance(), test_skyline_chunking_invariant_to_result(), test_skyline_excludes_dominated_point() (+3 more)

### Community 9 - "QWS Constants & Synthetic Data"
Cohesion: 0.13
Nodes (11): generate_synthetic_qws(), _sample_bounded(), real_qws_path(), small_2attr_pool(), synthetic_qws_normalized(), synthetic_qws_raw(), test_generate_synthetic_qws_different_seeds_differ(), test_generate_synthetic_qws_reproducible() (+3 more)

### Community 10 - "Agent Reasoning & LLM Protocol"
Cohesion: 0.22
Nodes (6): LLMBackend, PoolPerception, build_prompt(), ClassificationReasoner, DirectWeightReasoner, ReasoningStrategy

### Community 11 - "WS-DREAM Experiment Runner"
Cohesion: 0.21
Nodes (11): aggregate_condition(), build_slice_pool(), load_or_build_aggregates(), main(), markdown_table(), normalize_temporal(), positive_int(), reference_regret() (+3 more)

### Community 12 - "Anthropic & OpenAI Backends"
Cohesion: 0.14
Nodes (5): AnthropicBackend, build_backend_from_config(), OllamaBackend, OpenAIBackend, main()

### Community 13 - "Pool Preprocessing & Sampling"
Cohesion: 0.14
Nodes (14): impute_missing(), inject_missingness(), normalize_benefit_oriented(), sample_candidate_pool(), _run_single_condition(), test_impute_missing_column_mean(), test_inject_missingness_reproducible_and_bounded(), test_normalize_all_values_within_unit_interval() (+6 more)

### Community 14 - "Agent Controller & Decision Loop"
Cohesion: 0.29
Nodes (10): AgentController, MockBackend, make_pool(), test_controller_garbage_response_triggers_fallback(), test_controller_logs_to_memory_and_uses_memory_across_calls(), test_controller_sequenced_responses_can_script_a_specific_scenario(), test_controller_strategy_override_forces_topsis_even_if_llm_says_otherwise(), test_controller_unknown_strategy_override_raises() (+2 more)

### Community 15 - "WS-DREAM Dataset Loaders"
Cohesion: 0.20
Nodes (6): aggregate_wsdream2_file(), download_wsdream_dataset1(), load_wsdream_dataset2_aggregated(), load_wsdream_dataset2_long(), _read_matrix(), wsdream1_to_candidate_pool()

### Community 18 - "Weighted Sum Baseline"
Cohesion: 0.21
Nodes (11): rank_weighted_sum(), weighted_sum(), test_regret_positive_when_method_picks_suboptimal(), test_regret_zero_when_method_picks_reference_optimal(), test_rank_weighted_sum_sorted_descending(), test_weighted_sum_hand_computed(), test_weighted_sum_missing_attribute_column_raises(), test_weighted_sum_missing_weight_for_attribute_raises() (+3 more)

### Community 19 - "Demo Heuristic Backend"
Cohesion: 0.18
Nodes (8): build_controller(), DemoHeuristicBackend, infer_demo_decision(), infer_demo_profile(), _renormalize_to_attributes(), test_demo_backend_returns_parseable_json_contract(), test_infer_demo_decision_covers_all_attributes_and_sums_to_one(), test_infer_demo_profile_detects_streaming_language()

### Community 20 - "QWS Dataset v2.0 Schema"
Cohesion: 0.18
Nodes (15): Availability, Best Practices, Compliance, Documentation, Eyhab Al-Masri, Latency, Dr. Qusay H. Mahmoud, QWS Dataset (2.0) (+7 more)

### Community 21 - "TOPSIS Baseline"
Cohesion: 0.19
Nodes (8): rank_topsis(), topsis(), test_rank_topsis_sorted_descending(), test_topsis_empty_pool_returns_empty_series(), test_topsis_hand_computed_ABC_only(), test_topsis_identical_rows_all_get_max_closeness_no_nan(), test_topsis_rejects_nan_values(), test_topsis_single_candidate_is_trivially_best()

### Community 22 - "Candidate Pool Perception"
Cohesion: 0.30
Nodes (11): _outlier_row_fraction(), summarize_pool(), test_summarize_pool_basic_shape(), test_summarize_pool_constant_column_correlation_is_zero_not_nan(), test_summarize_pool_missing_fraction_from_separate_pre_imputation_df(), test_summarize_pool_no_conflict_when_positively_correlated(), test_summarize_pool_perfect_negative_correlation_detected(), test_summarize_pool_prompt_text_is_nonempty_string() (+3 more)

### Community 23 - "QWS Dataset Loader"
Cohesion: 0.20
Nodes (7): load_qws(), parse_qws_text(), test_parse_qws_text_assigns_unique_service_ids(), test_parse_qws_text_handles_embedded_comma_row(), test_parse_qws_text_numeric_columns_are_numeric(), test_parse_qws_text_skips_comment_and_blank_lines(), test_real_qws_file_parses_to_exactly_2507_rows_no_warning()

### Community 24 - "Evaluation Protocol & Tests"
Cohesion: 0.20
Nodes (9): run_drift_protocol(), run_stable_protocol(), controller(), _smart_responder(), test_run_drift_protocol_produces_rows_for_each_condition(), test_run_drift_protocol_resumable(), test_run_stable_protocol_extending_n_pools_only_adds_new_rows(), test_run_stable_protocol_is_resumable_no_duplicate_rows() (+1 more)

### Community 25 - "Inferred Attribute Weights (Current)"
Cohesion: 0.24
Nodes (13): Availability, batch_processing, Best Practices, Agent Inferred Attribute Weights Radar Chart, Compliance, compliance_sensitive_backend, Documentation, Latency (+5 more)

### Community 26 - "Inferred Attribute Weights (Past)"
Cohesion: 0.24
Nodes (13): Agent Inferred Attribute Weights Radar Chart, Availability, batch_processing, Best Practices, Compliance, compliance_sensitive_backend, Documentation, Latency (+5 more)

### Community 27 - "WS-DREAM Loader Tests"
Cohesion: 0.27
Nodes (9): load_wsdream_dataset1(), test_aggregate_wsdream2_file_computes_service_time_means(), test_load_wsdream_dataset1_missing_files_raises(), test_load_wsdream_dataset1_missing_sentinel_converted_to_nan(), test_load_wsdream_dataset1_parses_shapes_correctly(), test_real_wsdream1_loads_and_aggregates_without_error(), test_wsdream1_to_candidate_pool_computes_correct_means(), test_wsdream1_to_candidate_pool_filters_by_min_observations() (+1 more)

### Community 28 - "LLM JSON Output Parser"
Cohesion: 0.26
Nodes (7): LLMOutputParseError, parse_llm_json(), test_parse_llm_json_markdown_fenced(), test_parse_llm_json_non_object_json_raises(), test_parse_llm_json_plain(), test_parse_llm_json_totally_invalid_raises_with_raw_text_attached(), test_parse_llm_json_with_preamble_text()

### Community 29 - "Dataset Download Orchestrator"
Cohesion: 0.21
Nodes (4): ensure_qws(), ensure_wsdream_dataset1(), _warn_synthetic_fallback(), download_qws()

### Community 30 - "Paper Methodology & Hypotheses"
Cohesion: 0.20
Nodes (9): Adaptation Lag Metric (with Right-Censoring), Experimental Hypotheses H1-H4 (Stable Parity, Drift Lag, Held-Out Generalization, Cost), Decision Regret Metric, Skyline + TOPSIS Hybrid Selection Strategy, TOPSIS MCDM Algorithm (Pre-Normalized Matrix), Weighted Sum MCDM Algorithm, Smoke-Scale QWS Evaluation Summary (2026-09-04), Extended BTP Analysis & Memory Strategy Frequencies (+1 more)

### Community 31 - "Held-Out QWS Regret Heatmap"
Cohesion: 0.31
Nodes (10): Agent: full, Agent: weights only, Global fixed, Held Out 2 Agent Generalization Advantage (Agent variants 0.000 vs Global fixed and Lookup table 0.030), Held Out Tasks (Held Out 0 through Held Out 7), Lookup table, QWS Mean Regret (lower is better, 0.000-0.034), Where Each Method Wins and Struggles (QWS Regret Heatmap) (+2 more)

### Community 32 - "Results Overview (Current)"
Cohesion: 0.44
Nodes (9): Agent: Full Condition, Agent: Weights Only Condition, Context-Aware Cloud Service Selection, Project Results Overview Figure (Context-Aware Cloud Service Selection), Global Fixed Condition, Lookup Table Condition, Adaptation After QoS Drift (Mean Lag in Rounds: Global fixed 2.0, Lookup table 2.0, Agent: weights only 0.0, Agent: full 0.0), QWS Decision Quality (Mean Regret: Global fixed 0.0103, Lookup table 0.0057, Agent: weights only 0.0112, Agent: full 0.0061) (+1 more)

### Community 33 - "Task-Kind Generalization (Current)"
Cohesion: 0.42
Nodes (8): Agent Weights-Only (Mean Regret: 0.013 Held-Out, 0.008 Known), Generalization Beyond Known Task Profiles Chart (regret_by_task_kind.png), Full Agent (Mean Regret: 0.005 Held-Out, 0.007 Known), Global Fixed (Mean Regret: 0.009 Held-Out, 0.012 Known), Held-Out Requests, Known Task Profiles, Lookup Table (Mean Regret: 0.009 Held-Out, 0.001 Known), Mean Regret (lower is better)

### Community 34 - "Sudden Drift Trace (Current)"
Cohesion: 0.33
Nodes (9): Adaptation Trace After a Sudden QoS Shift, Agent weights-only, Compliance Sensitive Backend Task (Trial Seed 5000), Delayed Switch Away from Degraded Service at Round 10 (2-Round Lag), Full agent, Global fixed, Immediate Switch Away from Degraded Service at Round 8, Lookup table (+1 more)

### Community 35 - "Task-Kind Generalization (Past)"
Cohesion: 0.39
Nodes (9): Agent Weights-Only (0.007 held-out, 0.008 known), Regret by Task Kind Chart: Generalization Beyond Known Task Profiles, Full Agent (0.005 held-out, 0.007 known), Generalization Beyond Known Task Profiles, Global Fixed (0.009 held-out, 0.012 known), Held-out Requests, Known Profiles, Lookup Table (0.009 held-out, 0.001 known) (+1 more)

### Community 37 - "Sudden Drift Trace (Past)"
Cohesion: 0.36
Nodes (7): Adaptation Trace After a Sudden QoS Shift, Agent weights-only, Compliance Sensitive Backend (trial seed 5000), Full agent, Global fixed, Lookup table, QoS degradation begins (evaluation round 8)

### Community 38 - "Held-Out QWS Heatmap (Past)"
Cohesion: 0.36
Nodes (8): Agent: full, Agent: weights only, Global fixed, Held-Out QWS Tasks (Held Out 0 to Held Out 7), Named QWS Tasks (Batch processing, Compliance-sensitive backend, Financial transaction, IoT telemetry ingestion, Low-cost prototype, Streaming), Lookup table, QWS Mean Regret Metric (lower is better, 0.000-0.057), QWS Mean Regret Heatmap (Where Each Method Wins and Struggles)

### Community 39 - "Results Overview (Past)"
Cohesion: 0.46
Nodes (8): Agent: Full Condition, Agent: Weights Only Condition, Global Fixed Condition, Lookup Table Condition, Context-Aware Cloud Service Selection Results Overview, Adaptation After QoS Drift (Mean Lag in Rounds), QWS Decision Quality (Mean Regret), WS-DREAM Deterministic Offline Controller (Pipeline Validation)

### Community 40 - "Task Profiles & Held-Out Tasks"
Cohesion: 0.43
Nodes (3): all_task_keys(), HeldOutTask, TaskProfile

### Community 41 - "Adaptation Lag Chart (Past)"
Cohesion: 0.62
Nodes (7): Agent (full) condition (0.0 rounds adaptation lag), Agent (weights only) condition (0.0 rounds adaptation lag), Response Speed After QoS Degradation Chart (adaptation_lag_by_condition.png), Global fixed condition (2.0 rounds adaptation lag), Lookup table condition (2.0 rounds adaptation lag), Mean Adaptation Lag in Rounds (95% CI), QoS Degradation

### Community 42 - "QWS Regret Distribution (Past)"
Cohesion: 0.43
Nodes (7): Agent: Full Policy (mean regret 0.0061), Agent: Weights Only Policy (mean regret 0.0112), Trial-Level Regret Distribution (QWS Benchmark Figure), Evaluated Service Pool, Global Fixed Policy (mean regret 0.0103), Lookup Table Policy (mean regret 0.0057), Trial-Level Regret (lower is better)

### Community 43 - "Adaptation Lag Chart (Current)"
Cohesion: 0.52
Nodes (7): Agent (full) (mean adaptation lag 0.0 rounds), Agent (weights only) (mean adaptation lag 0.0 rounds), Response Speed After QoS Degradation (Adaptation Lag by Condition Chart), Global fixed (mean adaptation lag 2.0 rounds), Lookup table (mean adaptation lag 2.0 rounds), Mean Adaptation Lag in Rounds (95% CI, lower is better), QoS Degradation

### Community 44 - "Cost-Quality Pareto Frontier"
Cohesion: 0.38
Nodes (7): Agent (full), Agent (weights only), Cost vs. Quality Pareto Frontier, Global fixed, Lookup table, Mean API Calls (Operational Cost), Mean Regret (Decision Quality)

### Community 45 - "QWS Regret Distribution (Current)"
Cohesion: 0.38
Nodes (7): Agent: full (mean regret ~0.0061), Agent: weights only (mean regret ~0.0077, median ~0.0038), Evaluated Service Pool (QWS), Global fixed (mean regret ~0.0103, IQR up to ~0.0245), Lookup table (mean regret ~0.0057, lowest mean), Trial-Level Regret (lower is better), Trial-Level Regret Distribution Figure

### Community 46 - "Regret by Condition (Current)"
Cohesion: 0.57
Nodes (7): Agent (full) (mean regret 0.0061), Agent (weights only) (mean regret 0.0077), Decision Quality Across Methods (Regret by Condition), Global fixed (mean regret 0.0103), Lookup table (mean regret 0.0057), Mean Regret (95% CI, lower is better), Regret Pooled Across All Task Profiles

### Community 47 - "Drift Failover Timeline (Current)"
Cohesion: 0.47
Nodes (5): Alternative Service, Drift Injection (Round 8), Live Failover Timeline (Profile: sudden), Sudden Drift Profile, Target Service

### Community 48 - "Regret by Condition (Past)"
Cohesion: 0.60
Nodes (6): Agent (Full) Condition (Mean Regret 0.0061), Agent (Weights Only) Condition (Mean Regret 0.0112), Decision Quality Across Methods (Regret by Condition Figure), Global Fixed Condition (Mean Regret 0.0103), Lookup Table Condition (Mean Regret 0.0057), Mean Regret (95% CI, Pooled Across All Task Profiles)

### Community 49 - "Drift Failover Timeline (Past)"
Cohesion: 0.53
Nodes (6): Alternative Service, Drift Injection (Evaluation Round 8), Live Failover Timeline (Profile: sudden), Rapid Service Failover, Sudden Drift Profile, Target Service

### Community 50 - "Latency by Condition (Current)"
Cohesion: 0.60
Nodes (4): Agent (full) Condition (29.3776s mean latency), Agent (weights only) Condition (31.3193s mean latency), Mean Latency in Seconds (95% CI, lower is better), System Response Time Chart (Impact of Exact-Match Dictionary Caching)

### Community 51 - "Strategy Selection Frequency (Current)"
Cohesion: 0.80
Nodes (5): Agent Strategy Selection Frequency, Recorded decisions, Skyline Then Topsis (378 recorded decisions), Topsis (2452 recorded decisions), Weighted Sum (3838 recorded decisions)

### Community 52 - "API Calls Efficiency Chart"
Cohesion: 0.70
Nodes (5): Agent (full) Condition (0.00 Mean API Calls), Agent (weights only) Condition (0.00 Mean API Calls), Exact-Match Dictionary Caching, LLM Invocation Efficiency Chart (api_calls_by_condition.png), Mean API Calls (95% CI)

### Community 53 - "Latency by Condition (Past)"
Cohesion: 0.60
Nodes (4): Agent (full), Agent (weights only), Mean Latency in Seconds (95% CI), System Response Time: Latency by Condition Chart

### Community 54 - "Strategy Selection Frequency (Past)"
Cohesion: 0.80
Nodes (5): Agent Strategy Selection Frequency Chart, Recorded Decisions, Skyline Then Topsis, Topsis, Weighted Sum

### Community 56 - "Agent Decision Latency (Current)"
Cohesion: 1.00
Nodes (4): Agent Weights-Only Condition, Agent Decision Latency Chart, Full Agent Condition, Mean Wall-Clock Time Per Decision (seconds)

### Community 57 - "Agent Decision Latency (Past)"
Cohesion: 0.83
Nodes (4): Agent Decision Latency Chart (past_results__0111), Agent weights-only Condition (0.031s mean decision latency), Full agent Condition (0.029s mean decision latency), Mean Wall-Clock Time Per Decision (seconds, lower is better)

## Knowledge Gaps
- **49 isolated node(s):** `btp`, `CandidatePool Dataclass`, `ReasoningStrategy Interface (DirectWeightReasoner, ClassificationReasoner)`, `ExperimentRunner (Thread-Pooled Protocol Execution)`, `QWS Missing Cost Attribute Schema Correction` (+44 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 265 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **12 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `CandidatePool` connect `Skyline & Numba Kernels` to `Concurrent Experiment Runner`, `QoS Drift Simulation`, `Pool Preprocessing & Sampling`, `Agent Controller & Decision Loop`, `Controller & Perception Types`, `Weighted Sum Baseline`, `TOPSIS Baseline`, `Candidate Pool Perception`, `Evaluation Protocol & Tests`?**
  _High betweenness centrality (0.028) - this node is a cross-community bridge._
- **Are the 38 inferred relationships involving `CandidatePool` (e.g. with `AgentController` and `summarize_pool()`) actually correct?**
  _`CandidatePool` has 38 INFERRED edges - model-reasoned connections that need verification._
- **What connects `btp`, `CandidatePool Dataclass`, `ReasoningStrategy Interface (DirectWeightReasoner, ClassificationReasoner)` to the rest of the system?**
  _49 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Extended Analysis & Plotting` be split into smaller, more focused modules?**
  _Cohesion score 0.07927565392354124 - nodes in this community are weakly interconnected._
- **Why does `validate_agent_output()` connect `LLM Output Validation Gate` to `Controller & Perception Types`, `Agent Reasoning & LLM Protocol`, `Agent Controller & Decision Loop`?**
  _High betweenness centrality (0.018) - this node is a cross-community bridge._
- **Are the 21 inferred relationships involving `AgentController` (e.g. with `main()` and `main()`) actually correct?**
  _`AgentController` has 21 INFERRED edges - model-reasoned connections that need verification._
- **Should `LLM Output Validation Gate` be split into smaller, more focused modules?**
  _Cohesion score 0.05136612021857923 - nodes in this community are weakly interconnected._