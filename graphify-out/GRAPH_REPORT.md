# Graph Report - BTP  (2026-12-07)

## Corpus Check
- 69 files · ~0 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 760 nodes · 2141 edges · 35 communities (31 shown, 4 thin omitted)
- Extraction: 84% EXTRACTED · 16% INFERRED · 0% AMBIGUOUS · INFERRED: 341 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- protocols.py
- tier1_gemini_decision.py
- weights
- CandidatePool
- figures.py
- metrics.py
- tier2_llm.py
- DirectWeightReasoner
- stage_figures.py
- config.py
- qws.py
- models
- SentenceTransformerEmbedder
- data/__init__.py
- cloud_iaas.py
- wsdream.py
- cascade
- drift
- eval
- sweep
- validate_agent_output()
- config.yaml
- llm
- paths
- missingness
- rate_limit
- stability
- threshold_grid
- ExactHashIndex
- wsdream
- online_stream
- scalability
- SQLiteCache
- test_smoke.py
- cascade-qos

## God Nodes (most connected - your core abstractions)
1. `CandidatePool` - 67 edges
2. `load_config()` - 39 edges
3. `test_expanded_metrics_and_all_figures()` - 32 edges
4. `AgentController` - 31 edges
5. `main()` - 28 edges
6. `run_stable_protocol()` - 26 edges
7. `CascadeController` - 24 edges
8. `SemanticIndex` - 24 edges
9. `sample_candidate_pool()` - 23 edges
10. `run_drift_protocol()` - 23 edges

## Surprising Connections (you probably didn't know these)
- `test_stage_figures_save_png()` --calls--> `_save_fig()`  [INFERRED]
  tests/test_eval.py → src/cascade_qos/analysis/stage_figures.py
- `ExactHashIndex` --calls--> `main()`  [INFERRED]
  src/cascade_qos/tiers/tier0_index.py → experiments/run_stage4_cascade_test.py
- `SentenceTransformerEmbedder` --calls--> `main()`  [INFERRED]
  src/cascade_qos/tiers/tier0_index.py → experiments/run_stage4_cascade_test.py
- `SentenceTransformerEmbedder` --calls--> `main()`  [INFERRED]
  src/cascade_qos/tiers/tier0_index.py → experiments/run_stage4_tuning.py
- `SentenceTransformerEmbedder` --uses--> `main()`  [INFERRED]
  src/cascade_qos/tiers/tier0_index.py → experiments/run_drift.py

## Import Cycles
- None detected.

## Communities (35 total, 4 thin omitted)

### Community 0 - "protocols.py"
Cohesion: 0.07
Nodes (57): main(), main(), main(), main(), _record(), main(), main(), _idx_factory() (+49 more)

### Community 1 - "tier1_gemini_decision.py"
Cohesion: 0.05
Nodes (22): DryRunEmbedder, DryRunSweepSystem1, DryRunSystem1, execute_with_rate_limit(), _extract_status_code(), is_rate_limit_or_transient_error(), RateLimiter, retry_on_rate_limit() (+14 more)

### Community 2 - "weights"
Cohesion: 0.08
Nodes (63): description, weights, description, weights, qos_archetypes, cloud_iaas, balanced_general, compute_heavy (+55 more)

### Community 3 - "CandidatePool"
Cohesion: 0.09
Nodes (27): _degradation_curve(), DriftSequence, find_common_top_choice(), make_drift_alert_fn(), simulate_drift_sequence(), _baseline_result(), _make_decide_fn(), _agent_fn() (+19 more)

### Community 4 - "figures.py"
Cohesion: 0.15
Nodes (36): main(), build_all_figures(), format_latency(), format_regret(), plot_fig01_qos_radar(), plot_fig02_tier_traffic_donut(), plot_fig03_method_comparison_bar(), plot_fig04_per_task_accuracy_bar() (+28 more)

### Community 5 - "metrics.py"
Cohesion: 0.10
Nodes (29): main(), main(), main(), main(), load_qws_normalized(), adaptation_lag(), AdaptationLagResult, cost_quality_curve() (+21 more)

### Community 6 - "tier2_llm.py"
Cohesion: 0.10
Nodes (14): _kendall_tau_top_k(), _t2_cost_usd(), _crc_tau_write(), _t2_cost_usd(), IndexHit, CachedTier2Response, make_record(), new_record_id() (+6 more)

### Community 7 - "DirectWeightReasoner"
Cohesion: 0.11
Nodes (14): build_prompt(), _default_cloud_iaas_seen_archetypes(), DirectWeightReasoner, _format_archetype_anchors(), format_digest(), LLMOutputParseError, MemoryRecord, MemoryStore (+6 more)

### Community 8 - "stage_figures.py"
Cohesion: 0.19
Nodes (30): apply_publication_style(), _apply_paper_style(), _bold_best_latex(), build_paper_artifacts(), build_stage_artifacts(), export_paper_tables(), export_stage_tables(), main() (+22 more)

### Community 9 - "config.py"
Cohesion: 0.11
Nodes (24): AgentConfig, AppConfig, CascadeConfig, CloudIaasConfig, DriftConfig, EvalConfig, FiguresConfig, _filter_fields() (+16 more)

### Community 10 - "qws.py"
Cohesion: 0.10
Nodes (13): normalize_benefit_oriented(), download_qws(), generate_synthetic_qws(), load_qws(), parse_qws_text(), _sample_bounded(), synthetic_qws_normalized(), synthetic_qws_raw() (+5 more)

### Community 11 - "models"
Cohesion: 0.09
Nodes (23): input_per_1m_usd, output_per_1m_usd, input_per_1m_usd, output_per_1m_usd, gemini-2.5-flash, gemini-4-hydrogen, nvidia/nemotron-3.5-bolt-e4b, nvidia/nemotron-3-ultra-550b-a55b (+15 more)

### Community 12 - "SentenceTransformerEmbedder"
Cohesion: 0.17
Nodes (6): SentenceTransformerEmbedder, _align_weights(), _l2_normalize(), LocalEmbeddingTier1, Embedder, test_local_embedding_tier1()

### Community 13 - "data/__init__.py"
Cohesion: 0.20
Nodes (11): all_task_keys(), CloudIaaSTask, get_cloud_iaas_lookup_weights(), get_lookup_weights(), get_wsdream_lookup_weights(), _lookup_from_table(), nearest_profile_key(), _tokenize_intent() (+3 more)

### Community 14 - "cloud_iaas.py"
Cohesion: 0.26
Nodes (15): main(), _missing_pct(), _prepare_cloud_iaas(), _prepare_qws(), _prepare_wsdream2(), _sha256_file(), build_cloud_iaas_catalog(), download_cloud_iaas() (+7 more)

### Community 15 - "wsdream.py"
Cohesion: 0.15
Nodes (9): aggregate_wsdream2_file(), download_wsdream_dataset1(), download_wsdream_dataset2(), load_wsdream_dataset1(), load_wsdream_dataset2_aggregated(), load_wsdream_dataset2_long(), _read_matrix(), wsdream1_to_candidate_pool() (+1 more)

### Community 16 - "cascade"
Cohesion: 0.14
Nodes (14): cascade, confidence_agg, confidence_threshold, embedder_model, gemini_decision_api_key_env, gemini_decision_api_version, gemini_decision_mode, gemini_decision_model (+6 more)

### Community 17 - "drift"
Cohesion: 0.20
Nodes (10): drift, degradation_magnitude, degradation_profile, degradation_profiles, degrade_start_round, drift_rounds, n_trials, pool_size (+2 more)

### Community 18 - "eval"
Cohesion: 0.20
Nodes (10): eval, bootstrap_resamples, bootstrap_seed, include_paraphrased_warm, n_passes, n_pools, paraphrases_per_task, pool_size (+2 more)

### Community 19 - "sweep"
Cohesion: 0.22
Nodes (9): sweep, n_held_out, n_pools, n_profiles, pool_size, random_router_seed, random_router_trials, seed (+1 more)

### Community 20 - "validate_agent_output()"
Cohesion: 0.36
Nodes (5): default_degenerate_threshold(), _fallback(), validate_agent_output(), ValidationResult, test_validation_gate_all_failure_modes()

### Community 21 - "config.yaml"
Cohesion: 0.25
Nodes (7): agent, k_memory, tool_menu, figures, dpi, formats, show_titles

### Community 22 - "llm"
Cohesion: 0.25
Nodes (8): llm, api_key_env, base_url, max_tokens, model, provider, temperature, timeout_s

### Community 23 - "paths"
Cohesion: 0.25
Nodes (8): paths, cloud_iaas_memory_path, data_dir, figures_dir, memory_path, runs_dir, tables_dir, wsdream_memory_path

### Community 24 - "missingness"
Cohesion: 0.33
Nodes (6): missingness, fractions, imputation_strategy, n_pools, pool_size, seed

### Community 25 - "rate_limit"
Cohesion: 0.33
Nodes (6): rate_limit, backoff_base_s, backoff_max_s, max_retries, tier1_min_interval_s, tier2_min_interval_s

### Community 26 - "stability"
Cohesion: 0.33
Nodes (6): stability, n_tasks, pool_size, seed, stability_repeats, stability_temperatures

### Community 27 - "threshold_grid"
Cohesion: 0.33
Nodes (6): threshold_grid, confidence_thresholds, n_pools, pool_size, seed, similarity_thresholds

### Community 29 - "wsdream"
Cohesion: 0.40
Nodes (5): wsdream, min_observations, n_pools, pool_size, seed

### Community 30 - "online_stream"
Cohesion: 0.50
Nodes (4): online_stream, n_requests, rolling_window, seed

### Community 31 - "scalability"
Cohesion: 0.50
Nodes (4): scalability, n_repeats, pool_sizes, seed

## Knowledge Gaps
- **1 isolated node(s):** `cascade-qos`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 247 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **4 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `CandidatePool` connect `CandidatePool` to `protocols.py`, `metrics.py`, `tier2_llm.py`, `DirectWeightReasoner`, `config.py`, `cloud_iaas.py`?**
  _High betweenness centrality (0.065) - this node is a cross-community bridge._
- **Are the 29 inferred relationships involving `CandidatePool` (e.g. with `test_drift_sequence_and_consensus()` and `test_expanded_metrics_and_all_figures()`) actually correct?**
  _`CandidatePool` has 29 INFERRED edges - model-reasoned connections that need verification._
- **What connects `cascade-qos` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `protocols.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06674132138857783 - nodes in this community are weakly interconnected._
- **Why does `load_config()` connect `config.py` to `protocols.py`, `figures.py`, `metrics.py`, `SentenceTransformerEmbedder`, `cloud_iaas.py`?**
  _High betweenness centrality (0.024) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `load_config()` (e.g. with `main()` and `main()`) actually correct?**
  _`load_config()` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Should `tier1_gemini_decision.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05454545454545454 - nodes in this community are weakly interconnected._