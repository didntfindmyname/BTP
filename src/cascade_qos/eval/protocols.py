"""Evaluation protocols: stable (cold/warm), drift (K=1), and stability (§4.1)."""
from __future__ import annotations

import concurrent.futures
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from cascade_qos.data.preprocessing import impute_missing, inject_missingness, sample_candidate_pool
from cascade_qos.data.tasks import (
    GLOBAL_FIXED_WEIGHTS,
    HELD_OUT_TASKS,
    PARAPHRASED_TASKS,
    TASK_LOOKUP_TABLE,
    TASK_PROFILES,
    get_lookup_weights,
)
from cascade_qos.eval.drift import find_common_top_choice, simulate_drift_sequence
from cascade_qos.eval.metrics import (
    adaptation_lag,
    attribute_failure_mode,
    cumulative_drift_regret,
    dollar_cost_per_1k,
    ndcg_at_k,
    regret,
    selected_service_qos,
    stability,
    weight_cosine_similarity,
    weight_mae,
)
from cascade_qos.eval.storage import ExperimentStorage
from cascade_qos.mcdm.dispatch import score_pool
from cascade_qos.mcdm.topsis import topsis
from cascade_qos.mcdm.weighted_sum import weighted_sum
from cascade_qos.tiers.cascade import CascadeController
from cascade_qos.tiers.tier0_index import SemanticIndex
from cascade_qos.tiers.tier2_llm import AgentController
from cascade_qos.types import CandidatePool, HeldOutTask, TaskProfile

STABLE_CONDITIONS = ("global_fixed", "lookup_table", "agent_weights_only", "agent_full", "cascade")
STABLE_KEY_COLUMNS = ["task_key", "pool_seed", "condition", "pass_idx"]
STABLE_RESULT_FIELDS = [
    "task_key",
    "task_kind",
    "task_description",
    "pool_seed",
    "condition",
    "pass_idx",
    "pass_kind",
    "regret",
    "top1_hit",
    "ndcg_at_5",
    "weight_cosine_sim",
    "weight_mae_json",
    "achieved_qos_json",
    "oracle_qos_json",
    "failure_mode",
    "tier",
    "tier1_confidence",
    "fallback_triggered",
    "latency_seconds",
    "routing_overhead_seconds",
    "api_calls",
    "top_service_id",
    "strategy",
    "weights_json",
    "is_synthetic_data",
    "prompt_tokens",
    "completion_tokens",
]

DRIFT_CONDITIONS = (
    "global_fixed",
    "lookup_table",
    "naive_service_id_cache",
    "agent_weights_only",
    "agent_full",
    "cascade",
)
DRIFT_KEY_COLUMNS = ["task_key", "trial_seed", "condition", "profile"]
DRIFT_RESULT_FIELDS = [
    "task_key",
    "trial_seed",
    "condition",
    "target_service_id",
    "degrade_start_round",
    "n_rounds",
    "profile",
    "lag_rounds",
    "censored",
    "trace_json",
    "round_regrets_json",
    "cumulative_drift_regret",
    "tier",
    "tier1_confidence",
    "tiers_json",
    "is_synthetic_data",
    "n_switches",
]


def _execute_trials(trials: Sequence[Callable[[], None]], max_workers: int) -> None:
    if max_workers <= 1:
        for t in trials:
            t()
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(t) for t in trials]
        for future in concurrent.futures.as_completed(futures):
            future.result()


def _baseline_result(pool: CandidatePool, weights: Dict[str, float]) -> dict:
    scores = topsis(pool, weights)
    return {
        "scores": scores,
        "fallback": False,
        "latency": 0.0,
        "routing_overhead": 0.0,
        "api_calls": 0,
        "top_id": scores.sort_values(ascending=False).index[0],
        "strategy": "topsis",
        "weights": dict(weights),
        "w_json": json.dumps(weights),
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "tier": "baseline",
        "tier1_confidence": None,
    }


def _controller_result(dec, tier: str, tier1_confidence: Optional[float]) -> dict:
    return {
        "scores": dec.ranking,
        "fallback": dec.fallback_triggered,
        "latency": dec.latency_seconds,
        "routing_overhead": float(getattr(dec, "routing_overhead_seconds", 0.0)),
        "api_calls": dec.api_calls,
        "top_id": dec.top_service_id(),
        "strategy": dec.strategy,
        "weights": dict(dec.weights),
        "w_json": json.dumps(dec.weights),
        "prompt_tokens": dec.prompt_tokens,
        "completion_tokens": dec.completion_tokens,
        "tier": tier,
        "tier1_confidence": tier1_confidence,
    }


def run_stable_protocol(
    normalized_df: pd.DataFrame,
    attribute_cols: Sequence[str],
    storage: ExperimentStorage,
    agent_controller: AgentController,
    n_pools: int = 30,
    pool_size: int = 20,
    base_seed: int = 1000,
    is_synthetic_data: bool = False,
    task_profiles: Sequence[TaskProfile] = TASK_PROFILES,
    held_out_tasks: Sequence[HeldOutTask] = HELD_OUT_TASKS,
    conditions: Sequence[str] = ("global_fixed", "lookup_table", "agent_weights_only", "agent_full"),
    global_fixed_weights: Optional[Dict[str, float]] = None,
    lookup_table: Optional[Dict[str, Dict[str, float]]] = None,
    lookup_weights_fn: Optional[Callable[[str], Dict[str, float]]] = None,
    n_passes: int = 2,
    cascade_controller: Optional[CascadeController] = None,
    include_paraphrased_warm: bool = False,
    paraphrases_per_task: int = 2,
    silent_mistake_regret_threshold: float = 0.05,
) -> pd.DataFrame:
    """Run stable-condition benchmark across passes (pass 0 = cold, pass 1+ = warm)."""
    global_fixed_weights = global_fixed_weights if global_fixed_weights is not None else GLOBAL_FIXED_WEIGHTS
    lookup_table = lookup_table if lookup_table is not None else TASK_LOOKUP_TABLE
    lookup_weights_fn = lookup_weights_fn if lookup_weights_fn is not None else get_lookup_weights

    base_tasks: List[Tuple[str, str, str]] = [
        (p.key, "profile", p.description) for p in task_profiles
    ] + [(f"held_out_{i}", "held_out", t.description) for i, t in enumerate(held_out_tasks)]

    ref_by_key: Dict[str, dict] = {p.key: lookup_table[p.key] for p in task_profiles}
    for i, t in enumerate(held_out_tasks):
        ref_by_key[f"held_out_{i}"] = lookup_table[t.nearest_profile_key]

    para_tasks: List[Tuple[str, str, str]] = []
    if include_paraphrased_warm:
        for p in task_profiles:
            for pi, pdesc in enumerate(PARAPHRASED_TASKS.get(p.key, [])[:paraphrases_per_task]):
                pkey = f"{p.key}_para_{pi}"
                para_tasks.append((pkey, "paraphrased", pdesc))
                ref_by_key[pkey] = lookup_table[p.key]

    def _run_one(task_key, task_kind, task_description, seed, condition, ref_weights, pass_idx):
        if not storage.should_run({
            "task_key": task_key,
            "pool_seed": seed,
            "condition": condition,
            "pass_idx": pass_idx,
        }):
            return

        pool = CandidatePool(sample_candidate_pool(normalized_df, n=pool_size, seed=seed), attribute_cols)
        if condition == "cascade" and cascade_controller is None:
            raise ValueError("cascade_controller is required when condition='cascade'")

        lookup_arg = task_key if task_kind == "profile" else task_description
        if task_kind == "paraphrased":
            lookup_arg = task_key.split("_para_")[0]

        dispatch: Dict[str, Callable[[], dict]] = {
            "global_fixed": lambda: _baseline_result(pool, global_fixed_weights),
            "lookup_table": lambda: _baseline_result(pool, lookup_weights_fn(lookup_arg)),
            "agent_weights_only": lambda: _controller_result(
                agent_controller.decide(task_description, pool, strategy_override="topsis"), "llm", None
            ),
            "agent_full": lambda: _controller_result(
                agent_controller.decide(task_description, pool), "llm", None
            ),
            "cascade": lambda: (lambda dec: _controller_result(dec, dec.tier, dec.tier1_confidence))(
                cascade_controller.decide(task_description, pool)  # type: ignore[union-attr]
            ),
        }
        if condition not in dispatch:
            raise ValueError(f"unknown condition: {condition}")
        res = dispatch[condition]()

        r = regret(pool.df, res["scores"], ref_weights, attribute_cols)
        ndcg5 = ndcg_at_k(pool.df, res["scores"], ref_weights, attribute_cols, k=5)
        cos_sim = weight_cosine_similarity(res["weights"], ref_weights, attribute_cols)
        w_mae = weight_mae(res["weights"], ref_weights, attribute_cols)
        ach_qos = selected_service_qos(pool.df, res["scores"], attribute_cols)
        oracle_scores = weighted_sum(pool, ref_weights)
        ora_qos = selected_service_qos(pool.df, oracle_scores, attribute_cols)
        f_mode = attribute_failure_mode(
            res["tier"],
            r,
            res["weights"],
            ref_weights,
            res["strategy"],
            "weighted_sum",
            attribute_cols,
            regret_threshold=silent_mistake_regret_threshold,
        )
        storage.record({
            "task_key": task_key,
            "task_kind": task_kind,
            "task_description": task_description,
            "pool_seed": seed,
            "condition": condition,
            "pass_idx": pass_idx,
            "pass_kind": "cold" if pass_idx == 0 else "warm",
            "regret": r,
            "top1_hit": bool(r <= 1e-9),
            "ndcg_at_5": ndcg5,
            "weight_cosine_sim": cos_sim,
            "weight_mae_json": json.dumps(w_mae),
            "achieved_qos_json": json.dumps(ach_qos),
            "oracle_qos_json": json.dumps(ora_qos),
            "failure_mode": f_mode,
            "tier": res["tier"],
            "tier1_confidence": res["tier1_confidence"],
            "fallback_triggered": res["fallback"],
            "latency_seconds": res["latency"],
            "routing_overhead_seconds": res["routing_overhead"],
            "api_calls": res["api_calls"],
            "top_service_id": res["top_id"],
            "strategy": res["strategy"],
            "weights_json": res["w_json"],
            "is_synthetic_data": is_synthetic_data,
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
        })

    cold_warm_seed_records: Dict[str, Tuple[str, Dict[str, float], str]] = {}

    def _run_cold_isolated_cascade(task_key: str, task_description: str, pool: CandidatePool) -> dict:
        assert cascade_controller is not None
        with tempfile.TemporaryDirectory() as cold_tmp:
            cold_idx = SemanticIndex(Path(cold_tmp) / "cold.db", cascade_controller.semantic_index.embedder)
            cold_ctrl = CascadeController(
                agent_controller=cascade_controller.agent_controller,
                semantic_index=cold_idx,
                system1_model=cascade_controller.system1_model,
                similarity_threshold=cascade_controller.similarity_threshold,
                confidence_threshold=cascade_controller.confidence_threshold,
                write_back_tier1=False,
            )
            dec = cold_ctrl.decide(task_description, pool)
            if task_key not in cold_warm_seed_records and not dec.fallback_triggered:
                if dec.tier == "llm" or cascade_controller.write_back_tier1:
                    cold_warm_seed_records[task_key] = (task_description, dict(dec.weights), dec.strategy)
            return _controller_result(dec, dec.tier, dec.tier1_confidence)

    for pass_idx in range(n_passes):
        pass_tasks = base_tasks + (para_tasks if pass_idx >= 1 else [])
        trials = []
        for tk, tkind, td in pass_tasks:
            for pi in range(n_pools):
                s = base_seed + pi
                rw = ref_by_key[tk]
                for cond in conditions:
                    if pass_idx == 0 and cond == "cascade" and cascade_controller is not None:
                        def _cold_task(tk=tk, tkind=tkind, td=td, s=s, rw=rw, p_idx=pass_idx):
                            if not storage.should_run({
                                "task_key": tk,
                                "pool_seed": s,
                                "condition": "cascade",
                                "pass_idx": p_idx,
                            }):
                                return
                            pool = CandidatePool(sample_candidate_pool(normalized_df, n=pool_size, seed=s), attribute_cols)
                            res = _run_cold_isolated_cascade(tk, td, pool)
                            r = regret(pool.df, res["scores"], rw, attribute_cols)
                            ndcg5 = ndcg_at_k(pool.df, res["scores"], rw, attribute_cols, k=5)
                            cos_sim = weight_cosine_similarity(res["weights"], rw, attribute_cols)
                            w_mae = weight_mae(res["weights"], rw, attribute_cols)
                            ach_qos = selected_service_qos(pool.df, res["scores"], attribute_cols)
                            oracle_scores = weighted_sum(pool, rw)
                            ora_qos = selected_service_qos(pool.df, oracle_scores, attribute_cols)
                            f_mode = attribute_failure_mode(
                                res["tier"], r, res["weights"], rw, res["strategy"], "weighted_sum",
                                attribute_cols, regret_threshold=silent_mistake_regret_threshold,
                            )
                            storage.record({
                                "task_key": tk, "task_kind": tkind, "task_description": td,
                                "pool_seed": s, "condition": "cascade", "pass_idx": p_idx,
                                "pass_kind": "cold", "regret": r, "top1_hit": bool(r <= 1e-9),
                                "ndcg_at_5": ndcg5, "weight_cosine_sim": cos_sim,
                                "weight_mae_json": json.dumps(w_mae), "achieved_qos_json": json.dumps(ach_qos),
                                "oracle_qos_json": json.dumps(ora_qos), "failure_mode": f_mode,
                                "tier": res["tier"], "tier1_confidence": res["tier1_confidence"],
                                "fallback_triggered": res["fallback"], "latency_seconds": res["latency"],
                                "routing_overhead_seconds": res["routing_overhead"], "api_calls": res["api_calls"],
                                "top_service_id": res["top_id"], "strategy": res["strategy"],
                                "weights_json": res["w_json"], "is_synthetic_data": is_synthetic_data,
                                "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
                            })
                        trials.append(_cold_task)
                    else:
                        trials.append(
                            lambda tk=tk, tkind=tkind, td=td, s=s, c=cond, rw=rw, p_idx=pass_idx:
                            _run_one(tk, tkind, td, s, c, rw, p_idx)
                        )
        _execute_trials(trials, max_workers=1 if cascade_controller is not None else 10)
        if pass_idx == 0 and cascade_controller is not None:
            for _, (desc, w, strat) in cold_warm_seed_records.items():
                cascade_controller.semantic_index.add(desc, w, strat)
    return storage.load_all()


def run_drift_protocol(
    normalized_df: pd.DataFrame,
    attribute_cols: Sequence[str],
    storage: ExperimentStorage,
    agent_controller: AgentController,
    n_trials: int = 5,
    pool_size: int = 20,
    n_rounds: int = 16,
    degrade_start_round: int = 6,
    degradation_profile: str = "sudden",
    degradation_magnitude: float = 0.75,
    static_reevaluation_period: int = 1,
    max_seed_attempts_for_consensus: int = 25,
    base_seed: int = 5000,
    is_synthetic_data: bool = False,
    task_profiles: Sequence[TaskProfile] = TASK_PROFILES,
    degraded_attributes_by_profile: Dict[str, List[str]] | None = None,
    conditions: Sequence[str] = ("global_fixed", "lookup_table", "agent_weights_only", "agent_full"),
    drift_alert_fn: Optional[Callable[[pd.DataFrame, int], bool]] = None,
    cascade_controller: Optional[CascadeController] = None,
    held_out_tasks: Sequence[HeldOutTask] = (),
) -> pd.DataFrame:
    """Run controlled drift protocol under equal re-evaluation cadence (K=1)."""

    def _make_decide_fn(
        condition: str,
        task_desc: str,
        lookup_w: Dict[str, float],
        round_tiers: List[str],
        round_confs: List[Optional[float]],
    ) -> Tuple[Callable[[pd.DataFrame], object], int]:
        if condition == "cascade" and cascade_controller is None:
            raise ValueError("cascade_controller is required when condition='cascade'")

        def _baseline_fn(p: pd.DataFrame, w: Dict[str, float]) -> object:
            round_tiers.append("baseline")
            round_confs.append(None)
            return topsis(CandidatePool(p, attribute_cols), w).sort_values(ascending=False).index[0]

        def _agent_fn(p: pd.DataFrame, so: Optional[str]) -> object:
            round_tiers.append("llm")
            round_confs.append(None)
            return agent_controller.decide(task_desc, CandidatePool(p, attribute_cols), strategy_override=so).top_service_id()

        def _cascade_fn(p: pd.DataFrame) -> object:
            dec = cascade_controller.decide(task_desc, CandidatePool(p, attribute_cols))  # type: ignore[union-attr]
            round_tiers.append(dec.tier)
            round_confs.append(dec.tier1_confidence)
            return dec.top_service_id()

        cached_sid: List[object] = []

        def _naive_cache_fn(p: pd.DataFrame) -> object:
            round_tiers.append("naive_cache")
            round_confs.append(None)
            if not cached_sid:
                cached_sid.append(topsis(CandidatePool(p, attribute_cols), lookup_w).sort_values(ascending=False).index[0])
            return cached_sid[0]

        builders: Dict[str, Tuple[Callable[[pd.DataFrame], object], int]] = {
            "global_fixed": (lambda p: _baseline_fn(p, GLOBAL_FIXED_WEIGHTS), static_reevaluation_period),
            "lookup_table": (lambda p: _baseline_fn(p, lookup_w), static_reevaluation_period),
            "naive_service_id_cache": (_naive_cache_fn, 1),
            "agent_weights_only": (lambda p: _agent_fn(p, "topsis"), 1),
            "agent_full": (lambda p: _agent_fn(p, None), 1),
            "cascade": (_cascade_fn, 1),
        }
        if condition not in builders:
            raise ValueError(f"unknown condition: {condition}")
        return builders[condition]

    def _run_trial(task_key, task_desc, ref_profile_key, is_held_out, trial_i, default_degraded):
        trial_seed = base_seed + trial_i
        lookup_w = get_lookup_weights(task_desc) if is_held_out else TASK_LOOKUP_TABLE[ref_profile_key]

        if all(
            not storage.should_run({
                "task_key": task_key,
                "trial_seed": trial_seed,
                "condition": c,
                "profile": degradation_profile,
            })
            for c in conditions
        ):
            return

        pool, target = None, None
        for attempt in range(max_seed_attempts_for_consensus):
            candidate_pool = CandidatePool(
                sample_candidate_pool(normalized_df, n=pool_size, seed=trial_seed * 1000 + attempt),
                attribute_cols,
            )
            t = find_common_top_choice(
                candidate_pool,
                {
                    "global_fixed": lambda p: topsis(p, GLOBAL_FIXED_WEIGHTS),
                    "lookup_table": lambda p, lw=lookup_w: topsis(p, lw),
                },
            )
            if t is not None:
                pool, target = candidate_pool, t
                break
        if pool is None:
            return

        seq = simulate_drift_sequence(
            pool.df,
            attribute_cols,
            target_service_id=target,
            degraded_attributes=default_degraded,
            n_rounds=n_rounds,
            degrade_start_round=degrade_start_round,
            profile=degradation_profile,
            magnitude=degradation_magnitude,
            seed=trial_seed,
        )

        ref_w = TASK_LOOKUP_TABLE[ref_profile_key]
        w_vec = np.array([ref_w[c] for c in attribute_cols], dtype=float)
        round_ref_scores = [
            pd.Series(p_df.loc[:, list(attribute_cols)].to_numpy(dtype=float) @ w_vec, index=p_df.index)
            for p_df in seq.pools
        ]

        for condition in conditions:
            if not storage.should_run({
                "task_key": task_key,
                "trial_seed": trial_seed,
                "condition": condition,
                "profile": degradation_profile,
            }):
                continue

            round_tiers: List[str] = []
            round_confs: List[Optional[float]] = []
            decide_fn, reeval = _make_decide_fn(condition, task_desc, lookup_w, round_tiers, round_confs)

            result = adaptation_lag(
                seq.pools,
                target,
                degrade_start_round,
                decide_fn,
                reevaluation_period=reeval,
                drift_alert_fn=drift_alert_fn,
            )

            trace = result.active_recommendation_trace
            n_switches = sum(1 for i in range(1, len(trace)) if trace[i] != trace[i - 1]) if trace else 0
            round_regrets = [
                float(ref_s.max() - ref_s.loc[trace[r_idx]])
                for r_idx, ref_s in enumerate(round_ref_scores)
            ]
            cum_drift_reg = cumulative_drift_regret(round_regrets, start_round=degrade_start_round)

            storage.record({
                "task_key": task_key,
                "trial_seed": trial_seed,
                "condition": condition,
                "target_service_id": target,
                "degrade_start_round": degrade_start_round,
                "n_rounds": n_rounds,
                "profile": degradation_profile,
                "lag_rounds": result.lag_rounds if result.lag_rounds is not None else "",
                "censored": result.censored,
                "trace_json": str(trace),
                "round_regrets_json": json.dumps(round_regrets),
                "cumulative_drift_regret": cum_drift_reg,
                "tier": round_tiers[0] if round_tiers else "",
                "tier1_confidence": round_confs[0] if round_confs else None,
                "tiers_json": json.dumps(round_tiers),
                "is_synthetic_data": is_synthetic_data,
                "n_switches": n_switches,
            })

    profile_by_key = {p.key: p for p in TASK_PROFILES}
    drift_tasks = []
    for profile in task_profiles:
        deg = (degraded_attributes_by_profile or {}).get(
            profile.key, profile.dominant_attributes[:2] or profile.dominant_attributes
        )
        drift_tasks.append((profile.key, profile.description, profile.key, False, deg))
    for i, t in enumerate(held_out_tasks):
        ref_p = profile_by_key.get(t.nearest_profile_key)
        deg = (ref_p.dominant_attributes[:2] or ref_p.dominant_attributes) if ref_p else list(attribute_cols[:2])
        drift_tasks.append((f"held_out_{i}", t.description, t.nearest_profile_key, True, deg))

    trials = [
        (lambda tk=tk, td=td, rpk=rpk, is_ho=is_ho, t_i=trial_i, d=deg:
         _run_trial(tk, td, rpk, is_ho, t_i, d))
        for tk, td, rpk, is_ho, deg in drift_tasks
        for trial_i in range(n_trials)
    ]
    _execute_trials(trials, max_workers=1 if cascade_controller is not None else 10)
    return storage.load_all()


@dataclass
class StabilityResult:
    service_stability: float
    weight_variance: float
    top_service_ids: List[object]
    weights_list: List[Dict[str, float]]


def run_stability_protocol(
    agent_controller: AgentController,
    task_description: str,
    pool: CandidatePool,
    n_repeats: int = 5,
    strategy_override: Optional[str] = None,
) -> StabilityResult:
    """Measure output stability across repeated identical prompts (§4.1)."""
    top_ids: List[object] = []
    weights_list: List[Dict[str, float]] = []
    for _ in range(n_repeats):
        dec = agent_controller.decide(
            task_description,
            pool,
            strategy_override=strategy_override,
            use_memory=False,
            use_cache=False,
        )
        top_ids.append(dec.top_service_id())
        weights_list.append(dict(dec.weights))

    svc_stab = stability(top_ids)
    attrs = list(weights_list[0].keys()) if weights_list else []
    w_var = float(np.mean([np.var([w[a] for w in weights_list]) for a in attrs])) if attrs else 0.0
    return StabilityResult(
        service_stability=svc_stab,
        weight_variance=w_var,
        top_service_ids=top_ids,
        weights_list=weights_list,
    )


def run_scalability_protocol(
    normalized_df: pd.DataFrame,
    attribute_cols: Sequence[str],
    cascade_controller: CascadeController,
    agent_controller: AgentController,
    pool_sizes: Sequence[int] = (25, 100, 500, 2507),
    n_repeats: int = 3,
    seed: int = 2000,
    task_description: Optional[str] = None,
) -> pd.DataFrame:
    import time

    desc = task_description or TASK_PROFILES[0].description
    weights = TASK_LOOKUP_TABLE[TASK_PROFILES[0].key]
    rows: List[dict] = []
    for ps in pool_sizes:
        effective_n = min(int(ps), len(normalized_df))
        replace = int(ps) > len(normalized_df)
        for rep in range(n_repeats):
            pool_df = sample_candidate_pool(normalized_df, n=int(ps), seed=seed + rep, replace=replace)
            pool = CandidatePool(pool_df, attribute_cols)

            t0 = time.perf_counter()
            score_pool(pool, weights, "skyline_then_topsis")
            mcdm_s = time.perf_counter() - t0

            cas_dec = cascade_controller.decide(desc, pool)
            rows.append({
                "pool_size": int(ps),
                "effective_pool_size": effective_n,
                "repeat": rep,
                "condition": "mcdm_only",
                "latency_seconds": mcdm_s,
            })
            rows.append({
                "pool_size": int(ps),
                "effective_pool_size": effective_n,
                "repeat": rep,
                "condition": "cascade",
                "latency_seconds": cas_dec.latency_seconds,
            })
            ag_dec = agent_controller.decide(desc, pool, use_cache=False)
            rows.append({
                "pool_size": int(ps),
                "effective_pool_size": effective_n,
                "repeat": rep,
                "condition": "agent_full",
                "latency_seconds": ag_dec.latency_seconds,
            })
    return pd.DataFrame(rows)


def run_missingness_protocol(
    normalized_df: pd.DataFrame,
    attribute_cols: Sequence[str],
    cascade_controller: CascadeController,
    agent_controller: AgentController,
    fractions: Sequence[float] = (0.0, 0.10, 0.25),
    imputation_strategy: str = "column_mean",
    n_pools: int = 5,
    pool_size: int = 20,
    seed: int = 3000,
) -> pd.DataFrame:
    rows: List[dict] = []
    for frac in fractions:
        for pi in range(n_pools):
            clean_df = sample_candidate_pool(normalized_df, n=pool_size, seed=seed + pi)
            if frac > 0.0:
                masked_df = inject_missingness(clean_df, attribute_cols, fraction=float(frac), seed=seed + pi + int(frac * 100))
                imputed_df = impute_missing(masked_df, attribute_cols, strategy=imputation_strategy)
            else:
                imputed_df = clean_df
            pool = CandidatePool(imputed_df, attribute_cols)
            for prof in TASK_PROFILES[:4]:
                ref_w = TASK_LOOKUP_TABLE[prof.key]
                lu_scores = topsis(pool, ref_w)
                lu_r = regret(clean_df, lu_scores, ref_w, attribute_cols)
                rows.append({"missing_fraction": float(frac), "pool_idx": pi, "task_key": prof.key, "condition": "lookup_table", "regret": lu_r})

                cas_dec = cascade_controller.decide(prof.description, pool)
                cas_r = regret(clean_df, cas_dec.ranking, ref_w, attribute_cols)
                rows.append({"missing_fraction": float(frac), "pool_idx": pi, "task_key": prof.key, "condition": "cascade", "regret": cas_r})

                ag_dec = agent_controller.decide(prof.description, pool, use_cache=False)
                ag_r = regret(clean_df, ag_dec.ranking, ref_w, attribute_cols)
                rows.append({"missing_fraction": float(frac), "pool_idx": pi, "task_key": prof.key, "condition": "agent_full", "regret": ag_r})
    return pd.DataFrame(rows)


def run_online_stream_protocol(
    normalized_df: pd.DataFrame,
    attribute_cols: Sequence[str],
    cascade_controller: CascadeController,
    n_requests: int = 60,
    rolling_window: int = 10,
    pool_size: int = 20,
    seed: int = 4000,
    input_per_1m_usd: float = 0.40,
    output_per_1m_usd: float = 0.40,
    tier1_per_1k_calls_usd: float = 0.05,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    stream_items: List[Tuple[str, str, dict]] = []
    for p in TASK_PROFILES:
        stream_items.append(("seen", p.description, TASK_LOOKUP_TABLE[p.key]))
        for pdesc in PARAPHRASED_TASKS.get(p.key, []):
            stream_items.append(("paraphrased", pdesc, TASK_LOOKUP_TABLE[p.key]))
    for t in HELD_OUT_TASKS:
        stream_items.append(("unseen", t.description, TASK_LOOKUP_TABLE[t.nearest_profile_key]))

    rows: List[dict] = []
    tiers_hist: List[str] = []
    cum_cascade_cost = 0.0
    cum_llm_cost = 0.0
    baseline_call_cost = (1000.0 / 1e6) * input_per_1m_usd + (150.0 / 1e6) * output_per_1m_usd

    for req_i in range(n_requests):
        idx = int(rng.integers(0, len(stream_items)))
        tkind, desc, ref_w = stream_items[idx]
        pool = CandidatePool(sample_candidate_pool(normalized_df, n=pool_size, seed=seed + req_i), attribute_cols)
        dec = cascade_controller.decide(desc, pool)
        r = regret(pool.df, dec.ranking, ref_w, attribute_cols)
        tiers_hist.append(dec.tier)

        win = tiers_hist[-rolling_window:]
        wn = len(win)
        t0_pct = sum(1 for t in win if t == "index") * 100.0 / wn
        t1_pct = sum(1 for t in win if t == "laya") * 100.0 / wn
        t2_pct = sum(1 for t in win if t == "llm") * 100.0 / wn

        req_cost = dollar_cost_per_1k(
            [dec.prompt_tokens],
            [dec.completion_tokens],
            [dec.tier],
            input_per_1m_usd=input_per_1m_usd,
            output_per_1m_usd=output_per_1m_usd,
            tier1_per_1k_calls_usd=tier1_per_1k_calls_usd,
        ) / 1000.0
        cum_cascade_cost += req_cost
        cum_llm_cost += max(baseline_call_cost, req_cost)
        savings_pct = ((cum_llm_cost - cum_cascade_cost) / cum_llm_cost * 100.0) if cum_llm_cost > 0 else 0.0

        rows.append({
            "request_idx": req_i + 1,
            "task_kind": tkind,
            "tier": dec.tier,
            "regret": r,
            "api_calls": dec.api_calls,
            "rolling_t0_pct": t0_pct,
            "rolling_t1_pct": t1_pct,
            "rolling_t2_pct": t2_pct,
            "cumulative_cost_savings_pct": savings_pct,
        })
    return pd.DataFrame(rows)


def run_threshold_grid_protocol(
    normalized_df: pd.DataFrame,
    attribute_cols: Sequence[str],
    agent_controller: AgentController,
    semantic_index_factory: Callable[[], object],
    system1_model: object,
    similarity_thresholds: Sequence[float] = (0.75, 0.80, 0.85, 0.90, 0.95),
    confidence_thresholds: Sequence[float] = (0.50, 0.60, 0.70, 0.80, 0.90),
    n_pools: int = 3,
    pool_size: int = 20,
    seed: int = 6000,
    input_per_1m_usd: float = 0.40,
    output_per_1m_usd: float = 0.40,
    tier1_per_1k_calls_usd: float = 0.05,
) -> pd.DataFrame:
    rows: List[dict] = []
    tasks = [(p.key, p.description, TASK_LOOKUP_TABLE[p.key]) for p in TASK_PROFILES[:4]]
    for sim_t in similarity_thresholds:
        for conf_t in confidence_thresholds:
            idx = semantic_index_factory()
            cas = CascadeController(
                agent_controller=agent_controller,
                semantic_index=idx,  # type: ignore[arg-type]
                system1_model=system1_model,  # type: ignore[arg-type]
                similarity_threshold=float(sim_t),
                confidence_threshold=float(conf_t),
            )
            regs, tiers, p_toks, c_toks = [], [], [], []
            for pass_i in range(2):
                for pi in range(n_pools):
                    pool = CandidatePool(sample_candidate_pool(normalized_df, n=pool_size, seed=seed + pi), attribute_cols)
                    for _, desc, ref_w in tasks:
                        dec = cas.decide(desc, pool)
                        regs.append(regret(pool.df, dec.ranking, ref_w, attribute_cols))
                        tiers.append(dec.tier)
                        p_toks.append(dec.prompt_tokens)
                        c_toks.append(dec.completion_tokens)
            cost_1k = dollar_cost_per_1k(
                p_toks, c_toks, tiers,
                input_per_1m_usd=input_per_1m_usd,
                output_per_1m_usd=output_per_1m_usd,
                tier1_per_1k_calls_usd=tier1_per_1k_calls_usd,
            )
            rows.append({
                "similarity_threshold": float(sim_t),
                "confidence_threshold": float(conf_t),
                "mean_regret": float(np.mean(regs)) if regs else 0.0,
                "escalation_rate": float(sum(t == "llm" for t in tiers) / len(tiers)) if tiers else 0.0,
                "cost_per_1k_usd": cost_1k,
            })
    return pd.DataFrame(rows)


def run_wsdream2_drift_protocol(
    data_dir: Path | str,
    storage: ExperimentStorage,
    agent_controller: AgentController,
    cascade_controller: Optional[CascadeController] = None,
    n_trials: int = 3,
    pool_size: int = 20,
    n_rounds: int = 20,
    base_seed: int = 9500,
    conditions: Sequence[str] = ("global_fixed", "lookup_table", "naive_service_id_cache", "agent_full", "cascade"),
    allow_synthetic_fallback: bool = True,
) -> pd.DataFrame:
    from cascade_qos.data.preprocessing import normalize_benefit_oriented
    from cascade_qos.data.tasks import WSDREAM_ATTRIBUTE_COLUMNS, WSDREAM_GLOBAL_FIXED_WEIGHTS, WSDREAM_TASK_LOOKUP_TABLE, WSDREAM_TASK_PROFILES, get_wsdream_lookup_weights
    from cascade_qos.data.wsdream import load_wsdream_dataset2_long
    from cascade_qos.eval.drift import wsdream2_to_drift_sequence

    ws2_dir = Path(data_dir) / "raw" / "wsdream2"
    has_raw = (ws2_dir / "rtdata.txt").exists() and (ws2_dir / "tpdata.txt").exists()
    is_synth = not has_raw

    if has_raw:
        rt_df = load_wsdream_dataset2_long(ws2_dir / "rtdata.txt", "response_time")
        tp_df = load_wsdream_dataset2_long(ws2_dir / "tpdata.txt", "throughput")
        rt_users = wsdream2_to_drift_sequence(rt_df, list(range(min(100, pool_size * 3))), value_col="response_time")
        tp_users = wsdream2_to_drift_sequence(tp_df, list(range(min(100, pool_size * 3))), value_col="throughput")
        common_users = sorted(set(rt_users.keys()) & set(tp_users.keys()))
        if not common_users:
            has_raw = False
            is_synth = True

    if not has_raw and not allow_synthetic_fallback:
        raise FileNotFoundError(f"WS-DREAM #2 raw files not found at {ws2_dir}")

    rng = np.random.default_rng(base_seed)
    ws_attrs = WSDREAM_ATTRIBUTE_COLUMNS
    degrade_start = max(1, n_rounds // 3)

    for prof in WSDREAM_TASK_PROFILES:
        ref_w = WSDREAM_TASK_LOOKUP_TABLE[prof.key]
        w_vec = np.array([ref_w[c] for c in ws_attrs], dtype=float)
        for trial_i in range(n_trials):
            trial_seed = base_seed + trial_i
            if all(
                not storage.should_run({
                    "task_key": prof.key,
                    "trial_seed": trial_seed,
                    "condition": c,
                    "profile": "wsdream2",
                })
                for c in conditions
            ):
                continue

            pools: List[pd.DataFrame] = []
            if has_raw:
                uid = common_users[trial_i % len(common_users)]
                rt_mat = rt_users[uid].iloc[:n_rounds, :pool_size]
                tp_mat = tp_users[uid].iloc[:n_rounds, :pool_size]
                for r_idx in range(min(n_rounds, len(rt_mat), len(tp_mat))):
                    raw_p = pd.DataFrame({
                        "response_time": rt_mat.iloc[r_idx].to_numpy(dtype=float),
                        "throughput": tp_mat.iloc[r_idx].to_numpy(dtype=float),
                    }, index=[f"ws_{sid}" for sid in rt_mat.columns])
                    raw_p = raw_p.fillna(raw_p.median()).fillna(0.5)
                    pools.append(normalize_benefit_oriented(raw_p, ws_attrs, cost_attributes=["response_time"]))
            else:
                base_p = pd.DataFrame({
                    "response_time": rng.uniform(0.2, 0.95, size=pool_size),
                    "throughput": rng.uniform(0.2, 0.95, size=pool_size),
                }, index=[f"ws_{i:03d}" for i in range(pool_size)])
                for r_idx in range(n_rounds):
                    snap = base_p.copy()
                    if r_idx >= degrade_start:
                        drift_noise = rng.normal(0.0, 0.08, size=pool_size)
                        snap["response_time"] = np.clip(snap["response_time"] + drift_noise, 0.0, 1.0)
                        snap["throughput"] = np.clip(snap["throughput"] - drift_noise, 0.0, 1.0)
                        if r_idx == degrade_start:
                            top0 = topsis(CandidatePool(base_p, ws_attrs), ref_w).sort_values(ascending=False).index[0]
                            snap.loc[top0, ws_attrs] *= 0.25
                            base_p = snap.copy()
                    pools.append(snap)

            if len(pools) < 2:
                continue
            target = topsis(CandidatePool(pools[0], ws_attrs), ref_w).sort_values(ascending=False).index[0]
            round_ref_scores = [
                pd.Series(p_df.loc[:, list(ws_attrs)].to_numpy(dtype=float) @ w_vec, index=p_df.index)
                for p_df in pools
            ]
            lu_w = get_wsdream_lookup_weights(prof.key)

            for cond in conditions:
                if not storage.should_run({
                    "task_key": prof.key,
                    "trial_seed": trial_seed,
                    "condition": cond,
                    "profile": "wsdream2",
                }):
                    continue
                tiers_list: List[str] = []
                cached_id: List[object] = []
                trace: List[object] = []
                for p_df in pools:
                    cp = CandidatePool(p_df, ws_attrs)
                    if cond == "global_fixed":
                        tiers_list.append("baseline")
                        trace.append(topsis(cp, WSDREAM_GLOBAL_FIXED_WEIGHTS).sort_values(ascending=False).index[0])
                    elif cond == "lookup_table":
                        tiers_list.append("baseline")
                        trace.append(topsis(cp, lu_w).sort_values(ascending=False).index[0])
                    elif cond == "naive_service_id_cache":
                        tiers_list.append("naive_cache")
                        if not cached_id:
                            cached_id.append(topsis(cp, lu_w).sort_values(ascending=False).index[0])
                        trace.append(cached_id[0])
                    elif cond == "agent_full":
                        tiers_list.append("llm")
                        dec = agent_controller.decide(prof.description, cp)
                        trace.append(dec.top_service_id())
                    elif cond == "cascade" and cascade_controller is not None:
                        dec = cascade_controller.decide(prof.description, cp)
                        tiers_list.append(dec.tier)
                        trace.append(dec.top_service_id())

                round_regrets = [float(rs.max() - rs.loc[trace[ri]]) for ri, rs in enumerate(round_ref_scores)]
                cum_reg = cumulative_drift_regret(round_regrets, start_round=degrade_start)
                lag = next((i - degrade_start for i in range(degrade_start, len(trace)) if trace[i] != target), None)
                storage.record({
                    "task_key": prof.key,
                    "trial_seed": trial_seed,
                    "condition": cond,
                    "target_service_id": target,
                    "degrade_start_round": degrade_start,
                    "n_rounds": len(pools),
                    "profile": "wsdream2",
                    "lag_rounds": lag if lag is not None else "",
                    "censored": lag is None,
                    "trace_json": str(trace),
                    "round_regrets_json": json.dumps(round_regrets),
                    "cumulative_drift_regret": cum_reg,
                    "tier": tiers_list[0] if tiers_list else "",
                    "tier1_confidence": None,
                    "tiers_json": json.dumps(tiers_list),
                    "is_synthetic_data": is_synth,
                    "n_switches": sum(1 for i in range(1, len(trace)) if trace[i] != trace[i - 1]),
                })
    return storage.load_all()
