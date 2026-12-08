#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from tabulate import tabulate

from cascade_qos.config import load_config
from cascade_qos.data.cloud_iaas import load_cloud_iaas_normalized, sample_cloud_iaas_pool
from cascade_qos.data.tasks import CLOUD_IAAS_TASK_PROFILE_BY_KEY, CLOUD_IAAS_TASKS
from cascade_qos.eval.metrics import (
    binary_expected_calibration_error,
    brier_score,
    regret,
    warm_t0_hit_rate,
    weight_mae,
)
from cascade_qos.mcdm.dispatch import score_pool
from cascade_qos.tiers.rate_limit import RateLimiter
from cascade_qos.tiers.tier0_index import SentenceTransformerEmbedder
from cascade_qos.tiers.tier1_cache import Tier1DecisionCache, schema_hash
from cascade_qos.tiers.tier1_gemini_decision import GeminiDecisionModel
from cascade_qos.tiers.tier1_local_embed import DEFAULT_CLOUD_IAAS_ARCHETYPES, LocalEmbeddingTier1
from cascade_qos.tiers.tier2_llm import (
    AgentController,
    DirectWeightReasoner,
    Tier2LLMCache,
    build_backend_from_config,
)
from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS, CandidatePool
from run_stage3_indexer_decision import CLOUD_IAAS_PARAPHRASES

TAU_ESC_GRID = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
TAU_WRITE_GRID = [0.70, 0.75, 0.80, 0.85, 0.90]
TAU_T0_GRID = [0.80, 0.85, 0.90, 0.93]
TAU_MARGIN_GRID = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
POLICIES = ["ungated", "gated"]


def _crc_tau_write(confs: np.ndarray, errs: np.ndarray, alpha: float) -> float:
    candidates = sorted(set(float(c) for c in confs) | {0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99, 1.0})
    for t in candidates:
        mask = confs >= t
        n = int(mask.sum())
        if n == 0:
            continue
        k = float(errs[mask].sum())
        if (k + 1.0) / (n + 1.0) <= alpha:
            return float(t)
    return 1.0


def _t2_cost_usd(in_tok: int, out_tok: int, cfg_pricing: Any, model_name: str) -> float:
    m_price = cfg_pricing.models.get(model_name, {})
    in_rate = float(m_price.get("input_per_1m_usd", cfg_pricing.default_input_per_1m_usd))
    out_rate = float(m_price.get("output_per_1m_usd", cfg_pricing.default_output_per_1m_usd))
    return (in_tok / 1e6) * in_rate + (out_tok / 1e6) * out_rate


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 Calibration-Split Tuning (first 10 pools).")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--t1-cache", default="results/cache/tier1_decision_cache.jsonl")
    parser.add_argument("--t2-cache", default="results/cache/tier2_llm_cache.jsonl")
    args = parser.parse_args()

    cfg = load_config(args.config)
    base_seed = cfg.cloud_iaas.seed
    pool_size = cfg.cloud_iaas.pool_size

    norm_df, is_synth = load_cloud_iaas_normalized(cfg.paths.data_dir)
    if is_synth:
        raise RuntimeError("Refusing to run Stage 4 tuning on synthetic data")

    cal_pools: List[CandidatePool] = [
        sample_cloud_iaas_pool(norm_df, n=pool_size, seed=base_seed + i) for i in range(10)
    ]

    archetypes = cfg.cloud_iaas.cloud_iaas_archetypes or DEFAULT_CLOUD_IAAS_ARCHETYPES
    attrs = CLOUD_IAAS_ATTRIBUTE_COLUMNS
    tool_menu = tuple(cfg.agent.tool_menu)
    s_hash = schema_hash(archetypes, attrs)

    embedder = SentenceTransformerEmbedder(cfg.cascade.embedder_model)
    embedder.warmup()

    t1_rl = RateLimiter(cfg.rate_limit.tier1_min_interval_s)
    t1_model = GeminiDecisionModel(
        model_id=cfg.cascade.gemini_decision_model,
        api_version=cfg.cascade.gemini_decision_api_version,
        api_key_env=cfg.cascade.gemini_decision_api_key_env,
        mode="choice",
        confidence_agg="mean",
        qos_archetypes=archetypes,
        rate_limiter=t1_rl,
        max_retries=cfg.rate_limit.max_retries,
        backoff_base_s=cfg.rate_limit.backoff_base_s,
        backoff_max_s=cfg.rate_limit.backoff_max_s,
    )
    t1_cache = Tier1DecisionCache(args.t1_cache)

    seen_archetypes = {k: v for k, v in archetypes.items() if k in CLOUD_IAAS_TASK_PROFILE_BY_KEY}
    t2_backend = build_backend_from_config(cfg.llm, rate_limit=cfg.rate_limit)
    t2_ctrl = AgentController(
        backend=t2_backend,
        attribute_cols=attrs,
        memory_path=cfg.cloud_iaas.cloud_iaas_memory_path,
        tool_menu=tool_menu,
        k_memory=cfg.agent.k_memory,
        reasoning_strategy=DirectWeightReasoner(archetypes=seen_archetypes),
    )
    t2_cache = Tier2LLMCache(args.t2_cache)

    t1_unit_cost = cfg.pricing.tier1_per_1k_calls_usd / 1000.0
    score_pool(cal_pools[0], {c: 1.0 / len(attrs) for c in attrs}, "weighted_sum")

    # Pre-fetch/cache all unique queries (24 exact + 48 paraphrased) for T1 and T2
    all_queries: List[Tuple[str, str, Any]] = []
    for task in CLOUD_IAAS_TASKS:
        all_queries.append(("exact", task.description, task))
        for p_text in CLOUD_IAAS_PARAPHRASES[task.task_key]:
            all_queries.append(("paraphrased", p_text, task))

    t1_preds: Dict[str, Any] = {}
    t2_preds: Dict[str, Any] = {}
    q_vecs: Dict[str, np.ndarray] = {}
    for _, q_text, _ in all_queries:
        if q_text not in q_vecs:
            v = np.asarray(embedder.embed(q_text), dtype=np.float32)
            n = float(np.linalg.norm(v))
            q_vecs[q_text] = v / n if n > 0.0 else v
        if q_text not in t1_preds:
            t1_preds[q_text] = t1_cache.predict(t1_model, q_text, attrs, tool_menu, s_hash)
        if q_text not in t2_preds:
            t2_preds[q_text] = t2_cache.predict(
                t2_ctrl,
                q_text,
                cal_pools[0],
                cfg.llm.provider,
                cfg.llm.model,
                "DirectWeightReasoner",
                s_hash,
                cfg.llm.temperature,
                strategy_override="weighted_sum",
            )

    # Precompute per-(query, pool) scores, regret, and w_mae for T1 and T2
    t1_eval: Dict[Tuple[str, int], Tuple[float, float]] = {}
    t2_eval: Dict[Tuple[str, int], Tuple[float, float]] = {}
    cal_confs_list: List[float] = []
    cal_errs_list: List[float] = []
    for _, q_text, task in all_queries:
        p1 = t1_preds[q_text]
        p2 = t2_preds[q_text]
        mae1 = float(np.mean(list(weight_mae(p1.weights, task.weights, attrs).values())))
        mae2 = float(np.mean(list(weight_mae(p2.weights, task.weights, attrs).values())))
        for pool_idx, pool in enumerate(cal_pools):
            s1 = score_pool(pool, p1.weights, "weighted_sum")
            s2 = score_pool(pool, p2.weights, "weighted_sum")
            reg1 = regret(pool.df, s1, task.weights, attrs)
            t1_eval[(q_text, pool_idx)] = (reg1, mae1)
            t2_eval[(q_text, pool_idx)] = (regret(pool.df, s2, task.weights, attrs), mae2)
            cal_confs_list.append(float(p1.confidence))
            cal_errs_list.append(1.0 if reg1 > 1e-9 else 0.0)

    cal_confs = np.asarray(cal_confs_list, dtype=float)
    cal_errs = np.asarray(cal_errs_list, dtype=float)
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
    p_err_post = np.clip(iso.fit_transform(cal_confs, cal_errs), 0.0, 1.0)
    p_err_pre = np.clip(1.0 - cal_confs, 0.0, 1.0)
    pre_ece = binary_expected_calibration_error(p_err_pre, cal_errs)
    post_ece = binary_expected_calibration_error(p_err_post, cal_errs)
    pre_brier = brier_score(p_err_pre, cal_errs)
    post_brier = brier_score(p_err_post, cal_errs)
    tau_write_crc_001 = _crc_tau_write(cal_confs, cal_errs, 0.01)
    tau_write_crc_002 = _crc_tau_write(cal_confs, cal_errs, 0.02)
    tau_write_crc_005 = _crc_tau_write(cal_confs, cal_errs, 0.05)

    # Precompute pairwise cosine similarities across unique queries
    exact_descs = [t.description for t in CLOUD_IAAS_TASKS]
    exact_mat = np.vstack([q_vecs[d] for d in exact_descs])

    grid_rows: List[Dict[str, Any]] = []
    for policy in POLICIES:
        for tau_t0 in TAU_T0_GRID:
            for tau_esc in TAU_ESC_GRID:
                t2_esc_errs = [
                    1.0 if t2_eval[(q_text, p_i)][0] > 0.01 else 0.0
                    for p_i in range(len(cal_pools))
                    for _, q_text, _ in all_queries
                    if t1_preds[q_text].confidence < tau_esc
                ]
                t2_crc_risk = ((sum(t2_esc_errs) + 1.0) / (len(t2_esc_errs) + 1.0)) if t2_esc_errs else 1.0
                allow_t2_wb = policy == "ungated" or t2_crc_risk <= 0.01
                write_grid = [tau_esc] if policy == "ungated" else [tw for tw in TAU_WRITE_GRID if tw >= tau_esc]
                for tau_write in write_grid:
                    cold_t2_calls = 0
                    cold_regs, cold_maes, cold_costs, cold_lats = [], [], [], []
                    hard_regs, hard_maes = [], []
                    cached_entries: List[Tuple[np.ndarray, str, str]] = []
                    seen_cached_queries: set[str] = set()

                    for pool_idx in range(len(cal_pools)):
                        for task in CLOUD_IAAS_TASKS:
                            q_text = task.description
                            p1 = t1_preds[q_text]
                            p2 = t2_preds[q_text]
                            if p1.confidence >= tau_esc:
                                reg, mae = t1_eval[(q_text, pool_idx)]
                                cost = t1_unit_cost
                                lat = p1.latency_ms + 1.0
                                src = ("t1", q_text)
                                allow_wb = policy == "ungated" or p1.confidence >= tau_write
                            else:
                                cold_t2_calls += 1
                                reg, mae = t2_eval[(q_text, pool_idx)]
                                cost = t1_unit_cost + _t2_cost_usd(p2.input_tokens, p2.output_tokens, cfg.pricing, cfg.llm.model)
                                lat = p1.latency_ms + p2.latency_ms + 1.0
                                src = ("t2", q_text)
                                allow_wb = (not p2.fallback_triggered) and allow_t2_wb
                            cold_regs.append(reg)
                            cold_maes.append(mae)
                            cold_costs.append(cost)
                            cold_lats.append(lat)
                            if task.tier == "hard":
                                hard_regs.append(reg)
                                hard_maes.append(mae)
                            if pool_idx == 0 and allow_wb and q_text not in seen_cached_queries:
                                cached_entries.append((q_vecs[q_text], src[0], q_text))
                                seen_cached_queries.add(q_text)

                    warm_t0_hits = 0
                    warm_poison = 0
                    warm_tiers: List[str] = []
                    warm_regs, warm_maes, warm_costs, warm_lats = [], [], [], []
                    idx_vecs = np.vstack([e[0] for e in cached_entries]) if cached_entries else np.zeros((0, exact_mat.shape[1]))
                    for pool_idx in range(len(cal_pools)):
                        for _, q_text, task in all_queries:
                            sims = idx_vecs @ q_vecs[q_text] if len(idx_vecs) > 0 else np.array([])
                            if len(sims) > 0 and float(np.max(sims)) >= tau_t0:
                                best_i = int(np.argmax(sims))
                                _, src_tier, src_q = cached_entries[best_i]
                                src_w = t1_preds[src_q].weights if src_tier == "t1" else t2_preds[src_q].weights
                                s_hit = score_pool(cal_pools[pool_idx], src_w, "weighted_sum")
                                reg = regret(cal_pools[pool_idx].df, s_hit, task.weights, attrs)
                                mae = float(np.mean(list(weight_mae(src_w, task.weights, attrs).values())))
                                cost = 0.0
                                lat = 12.5
                                warm_t0_hits += 1
                                warm_tiers.append("index")
                                if reg > 0.01:
                                    warm_poison += 1
                            else:
                                p1 = t1_preds[q_text]
                                p2 = t2_preds[q_text]
                                if p1.confidence >= tau_esc:
                                    reg, mae = t1_eval[(q_text, pool_idx)]
                                    cost = t1_unit_cost
                                    lat = p1.latency_ms + 12.5
                                    warm_tiers.append("decision")
                                    if (policy == "ungated" or p1.confidence >= tau_write) and q_text not in seen_cached_queries:
                                        cached_entries.append((q_vecs[q_text], "t1", q_text))
                                        seen_cached_queries.add(q_text)
                                        idx_vecs = np.vstack([e[0] for e in cached_entries])
                                else:
                                    reg, mae = t2_eval[(q_text, pool_idx)]
                                    cost = t1_unit_cost + _t2_cost_usd(p2.input_tokens, p2.output_tokens, cfg.pricing, cfg.llm.model)
                                    lat = p1.latency_ms + p2.latency_ms + 12.5
                                    warm_tiers.append("llm")
                                    if (not p2.fallback_triggered) and allow_t2_wb and q_text not in seen_cached_queries:
                                        cached_entries.append((q_vecs[q_text], "t2", q_text))
                                        seen_cached_queries.add(q_text)
                                        idx_vecs = np.vstack([e[0] for e in cached_entries])
                            warm_regs.append(reg)
                            warm_maes.append(mae)
                            warm_costs.append(cost)
                            warm_lats.append(lat)
                            if task.tier == "hard":
                                hard_regs.append(reg)
                                hard_maes.append(mae)

                    all_costs = cold_costs + warm_costs
                    all_regs = cold_regs + warm_regs
                    all_maes = cold_maes + warm_maes
                    pass_kinds = ["cold"] * len(cold_regs) + ["warm"] * len(warm_regs)
                    all_tiers = ["other"] * len(cold_regs) + warm_tiers
                    grid_rows.append(
                        {
                            "write_back_policy": policy,
                            "tau_t0": tau_t0,
                            "tau_t1": tau_esc,
                            "tau_write": tau_write,
                            "cold_t2_escalation_rate": cold_t2_calls / len(cold_regs),
                            "warm_t0_hit_rate": warm_t0_hit_rate(all_tiers, pass_kinds),
                            "write_back_poison_rate": (warm_poison / warm_t0_hits) if warm_t0_hits > 0 else 0.0,
                            "hard_regret": float(np.mean(hard_regs)),
                            "hard_w_mae": float(np.mean(hard_maes)),
                            "overall_regret": float(np.mean(all_regs)),
                            "overall_w_mae": float(np.mean(all_maes)),
                            "cost_per_1k_usd": float(np.mean(all_costs) * 1000.0),
                            "cold_cost_per_1k_usd": float(np.mean(cold_costs) * 1000.0),
                            "warm_lat_p50_ms": float(np.median(warm_lats)),
                            "pre_ece": pre_ece,
                            "post_ece": post_ece,
                            "pre_brier": pre_brier,
                            "post_brier": post_brier,
                            "tau_write_crc_001": tau_write_crc_001,
                            "tau_write_crc_002": tau_write_crc_002,
                            "tau_write_crc_005": tau_write_crc_005,
                            "t2_crc_risk": t2_crc_risk,
                            "allow_tier2_write_back": allow_t2_wb,
                            "is_synthetic_data": False,
                        }
                    )

    grid_df = pd.DataFrame(grid_rows)
    runs_dir = Path(cfg.paths.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    grid_out = runs_dir / "stage4_calibration_grid.csv"
    grid_df.to_csv(grid_out, index=False)

    gated = grid_df[grid_df["write_back_policy"] == "gated"].copy()
    gated["esc_dist"] = (gated["cold_t2_escalation_rate"] - (1.0 / 3.0)).abs()
    crc_safe = gated[gated["write_back_poison_rate"] <= 0.01]
    pool_sel = crc_safe if len(crc_safe) > 0 else gated
    best = pool_sel.sort_values(
        by=["hard_regret", "warm_lat_p50_ms", "cost_per_1k_usd", "hard_w_mae", "esc_dist"],
        ascending=[True, True, True, True, True],
    ).iloc[0]

    t1_local = LocalEmbeddingTier1(
        embedder=embedder,
        archetypes=archetypes,
        mode="nearest",
        confidence_signal="margin",
    )
    t1_local.warmup()
    loc_preds = {q_text: t1_local.predict_intent(q_text, attrs, tool_menu) for _, q_text, _ in all_queries}
    loc_eval: Dict[Tuple[str, int], Tuple[float, float]] = {}
    for _, q_text, task in all_queries:
        pl = loc_preds[q_text]
        mael = float(np.mean(list(weight_mae(pl.weights, task.weights, attrs).values())))
        for pool_idx, pool in enumerate(cal_pools):
            sl = score_pool(pool, pl.weights, "weighted_sum")
            loc_eval[(q_text, pool_idx)] = (regret(pool.df, sl, task.weights, attrs), mael)

    best_tau_t0 = float(best["tau_t0"])
    margin_rows: List[Dict[str, Any]] = []
    for tau_m in TAU_MARGIN_GRID:
        m_hard_regs: List[float] = []
        m_all_regs: List[float] = []
        m_all_costs: List[float] = []
        m_cached: List[Tuple[np.ndarray, Dict[str, float]]] = []
        m_seen: set[str] = set()
        for pool_idx in range(len(cal_pools)):
            for task in CLOUD_IAAS_TASKS:
                q_text = task.description
                pl = loc_preds[q_text]
                p2 = t2_preds[q_text]
                if pl.confidence >= tau_m:
                    reg = loc_eval[(q_text, pool_idx)][0]
                    cost = 0.0
                    w_m = pl.weights
                else:
                    reg = t2_eval[(q_text, pool_idx)][0]
                    cost = _t2_cost_usd(p2.input_tokens, p2.output_tokens, cfg.pricing, cfg.llm.model)
                    w_m = p2.weights
                m_all_regs.append(reg)
                m_all_costs.append(cost)
                if task.tier == "hard":
                    m_hard_regs.append(reg)
                if pool_idx == 0 and q_text not in m_seen:
                    m_cached.append((q_vecs[q_text], w_m))
                    m_seen.add(q_text)
        m_idx_vecs = np.vstack([e[0] for e in m_cached]) if m_cached else np.zeros((0, exact_mat.shape[1]))
        for pool_idx in range(len(cal_pools)):
            for _, q_text, task in all_queries:
                sims = m_idx_vecs @ q_vecs[q_text] if len(m_idx_vecs) > 0 else np.array([])
                if len(sims) > 0 and float(np.max(sims)) >= best_tau_t0:
                    src_w = m_cached[int(np.argmax(sims))][1]
                    s_hit = score_pool(cal_pools[pool_idx], src_w, "weighted_sum")
                    reg = regret(cal_pools[pool_idx].df, s_hit, task.weights, attrs)
                    cost = 0.0
                else:
                    pl = loc_preds[q_text]
                    p2 = t2_preds[q_text]
                    if pl.confidence >= tau_m:
                        reg = loc_eval[(q_text, pool_idx)][0]
                        cost = 0.0
                        w_m = pl.weights
                    else:
                        reg = t2_eval[(q_text, pool_idx)][0]
                        cost = _t2_cost_usd(p2.input_tokens, p2.output_tokens, cfg.pricing, cfg.llm.model)
                        w_m = p2.weights
                    if q_text not in m_seen:
                        m_cached.append((q_vecs[q_text], w_m))
                        m_seen.add(q_text)
                        m_idx_vecs = np.vstack([e[0] for e in m_cached])
                m_all_regs.append(reg)
                m_all_costs.append(cost)
                if task.tier == "hard":
                    m_hard_regs.append(reg)
        margin_rows.append(
            {
                "tau_margin": tau_m,
                "hard_regret": float(np.mean(m_hard_regs)),
                "overall_regret": float(np.mean(m_all_regs)),
                "cost_per_1k_usd": float(np.mean(m_all_costs) * 1000.0),
            }
        )
    best_margin = pd.DataFrame(margin_rows).sort_values(
        by=["hard_regret", "overall_regret", "cost_per_1k_usd", "tau_margin"],
        ascending=[True, True, True, True],
    ).iloc[0]

    locked = {
        "tau_t0_star": float(best["tau_t0"]),
        "tau_t1_star": float(best["tau_t1"]),
        "tau_write_star": float(max(tau_write_crc_001, float(best["tau_write"]))),
        "tau_write_grid_star": float(best["tau_write"]),
        "tau_write_crc_alpha_001": float(tau_write_crc_001),
        "tau_write_crc_alpha_002": float(tau_write_crc_002),
        "tau_write_crc_alpha_005": float(tau_write_crc_005),
        "tau_margin_star": float(best_margin["tau_margin"]),
        "iso_x_thresholds": [float(x) for x in iso.X_thresholds_],
        "iso_y_thresholds": [float(y) for y in iso.y_thresholds_],
        "cal_pre_ece": float(pre_ece),
        "cal_post_ece": float(post_ece),
        "cal_pre_brier": float(pre_brier),
        "cal_post_brier": float(post_brier),
        "pre_ece": float(pre_ece),
        "post_ece": float(post_ece),
        "pre_brier": float(pre_brier),
        "post_brier": float(post_brier),
        "write_back_policy": "gated",
        "allow_tier2_write_back": bool(best["allow_tier2_write_back"]),
        "t2_cal_crc_risk": float(best["t2_crc_risk"]),
        "cold_t2_escalation_rate": float(best["cold_t2_escalation_rate"]),
        "warm_t0_hit_rate": float(best["warm_t0_hit_rate"]),
        "write_back_poison_rate": float(best["write_back_poison_rate"]),
        "hard_regret": float(best["hard_regret"]),
        "hard_w_mae": float(best["hard_w_mae"]),
        "cost_per_1k_usd": float(best["cost_per_1k_usd"]),
    }
    locked_out = runs_dir / "stage4_locked_params.json"
    locked_out.write_text(json.dumps(locked, indent=2), encoding="utf-8")

    print("\n=== Stage 4 Calibration: Locked Operating Point (Gated) ===")
    print(json.dumps(locked, indent=2))
    print(f"\nSaved: {grid_out} ({len(grid_df)} rows) and {locked_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
