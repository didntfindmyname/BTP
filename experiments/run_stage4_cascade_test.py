#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from tabulate import tabulate

from cascade_qos.config import load_config
from cascade_qos.data.cloud_iaas import load_cloud_iaas_normalized, sample_cloud_iaas_pool
from cascade_qos.data.tasks import CLOUD_IAAS_TASK_PROFILE_BY_KEY, CLOUD_IAAS_TASKS
from cascade_qos.eval.metrics import (
    binary_expected_calibration_error,
    brier_score,
    ndcg_at_k,
    regret,
    warm_t0_hit_rate,
    weight_cosine_similarity,
    weight_mae,
)
from cascade_qos.mcdm.dispatch import score_pool
from cascade_qos.tiers.rate_limit import RateLimiter
from cascade_qos.tiers.tier0_index import ExactHashIndex, SemanticIndex, SentenceTransformerEmbedder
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


def _t2_cost_usd(in_tok: int, out_tok: int, cfg_pricing: Any, model_name: str) -> float:
    m_price = cfg_pricing.models.get(model_name, {})
    in_rate = float(m_price.get("input_per_1m_usd", cfg_pricing.default_input_per_1m_usd))
    out_rate = float(m_price.get("output_per_1m_usd", cfg_pricing.default_output_per_1m_usd))
    return (in_tok / 1e6) * in_rate + (out_tok / 1e6) * out_rate


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 Held-Out Test Evaluation (last 20 pools).")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--locked-params", default="results/runs/stage4_locked_params.json")
    parser.add_argument("--t1-cache", default="results/cache/tier1_decision_cache.jsonl")
    parser.add_argument("--t2-cache", default="results/cache/tier2_llm_cache.jsonl")
    parser.add_argument("--local-margin-threshold", type=float, default=0.12)
    args = parser.parse_args()

    cfg = load_config(args.config)
    locked = json.loads(Path(args.locked_params).read_text(encoding="utf-8"))
    tau_t0 = float(locked["tau_t0_star"])
    tau_t1 = float(locked["tau_t1_star"])
    tau_write = float(locked.get("tau_write_star", cfg.cascade.write_back_confidence_threshold))
    tau_margin = float(locked.get("tau_margin_star", args.local_margin_threshold))
    allow_t2_wb = bool(locked.get("allow_tier2_write_back", False))

    base_seed = cfg.cloud_iaas.seed
    pool_size = cfg.cloud_iaas.pool_size

    norm_df, is_synth = load_cloud_iaas_normalized(cfg.paths.data_dir)
    if is_synth:
        raise RuntimeError("Refusing to run Stage 4 test on synthetic data")

    test_pools: List[CandidatePool] = [
        sample_cloud_iaas_pool(norm_df, n=pool_size, seed=base_seed + i) for i in range(10, 30)
    ]

    archetypes = cfg.cloud_iaas.cloud_iaas_archetypes or DEFAULT_CLOUD_IAAS_ARCHETYPES
    attrs = CLOUD_IAAS_ATTRIBUTE_COLUMNS
    tool_menu = tuple(cfg.agent.tool_menu)
    s_hash = schema_hash(archetypes, attrs)

    embedder = SentenceTransformerEmbedder(cfg.cascade.embedder_model)
    embedder.warmup()

    t1_cloud = GeminiDecisionModel(
        model_id=cfg.cascade.gemini_decision_model,
        api_version=cfg.cascade.gemini_decision_api_version,
        api_key_env=cfg.cascade.gemini_decision_api_key_env,
        mode="choice",
        confidence_agg="mean",
        qos_archetypes=archetypes,
        rate_limiter=RateLimiter(cfg.rate_limit.tier1_min_interval_s),
        max_retries=cfg.rate_limit.max_retries,
        backoff_base_s=cfg.rate_limit.backoff_base_s,
        backoff_max_s=cfg.rate_limit.backoff_max_s,
    )
    t1_local = LocalEmbeddingTier1(
        embedder=embedder,
        archetypes=archetypes,
        mode="nearest",
        confidence_signal="margin",
    )
    t1_local.warmup()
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

    score_pool(test_pools[0], {c: 1.0 / len(attrs) for c in attrs}, "weighted_sum")

    warm_queries = []
    for task in CLOUD_IAAS_TASKS:
        warm_queries.append(("exact", task.description, task))
        for p_text in CLOUD_IAAS_PARAPHRASES[task.task_key]:
            warm_queries.append(("paraphrased", p_text, task))

    rows: List[Dict[str, Any]] = []

    def _record(
        method: str,
        pass_kind: str,
        q_kind: str,
        task: Any,
        pool: CandidatePool,
        pool_seed: int,
        weights: Dict[str, float],
        tier_used: str,
        lat_ms: float,
        c_t1: float,
        c_t2: float,
        fallback_triggered: bool = False,
    ) -> None:
        scores = score_pool(pool, weights, "weighted_sum")
        reg = regret(pool.df, scores, task.weights, attrs)
        ndcg5 = ndcg_at_k(pool.df, scores, task.weights, attrs, k=5)
        cos_sim = weight_cosine_similarity(weights, task.weights, attrs)
        mae = float(np.mean(list(weight_mae(weights, task.weights, attrs).values())))
        rows.append(
            {
                "method": method,
                "pass_kind": pass_kind,
                "query_kind": q_kind,
                "difficulty": task.tier,
                "task_key": task.task_key,
                "pool_seed": pool_seed,
                "tier_used": tier_used,
                "regret": reg,
                "top1_hit": int(reg <= 1e-9),
                "ndcg@5": ndcg5,
                "w_cos_sim": cos_sim,
                "w_mae": mae,
                "latency_ms": lat_ms,
                "t1_cost_usd": c_t1,
                "t2_cost_usd": c_t2,
                "total_cost_usd": c_t1 + c_t2,
                "write_back_poison": int(tier_used == "index" and reg > 0.01),
                "fallback_triggered": int(fallback_triggered),
                "is_synthetic_data": False,
            }
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        idx_cloud = SemanticIndex(tmp_dir / "cloud_warm.db", embedder)
        idx_exact = ExactHashIndex()
        idx_margin = SemanticIndex(tmp_dir / "margin_warm.db", embedder)
        idx_local = SemanticIndex(tmp_dir / "local_warm.db", embedder)

        # Cold Pass (20 pools x 24 tasks)
        for p_idx, pool in enumerate(test_pools):
            pool_seed = base_seed + 10 + p_idx
            for task in CLOUD_IAAS_TASKS:
                # 1. agent_full_t2
                p2 = t2_cache.predict(
                    t2_ctrl, task.description, pool, cfg.llm.provider, cfg.llm.model,
                    "DirectWeightReasoner", s_hash, cfg.llm.temperature, strategy_override="weighted_sum",
                )
                c2 = _t2_cost_usd(p2.input_tokens, p2.output_tokens, cfg.pricing, cfg.llm.model)
                t_s = time.perf_counter()
                score_pool(pool, p2.weights, "weighted_sum")
                s_ms = (time.perf_counter() - t_s) * 1000.0
                _record("agent_full_t2", "cold", "exact", task, pool, pool_seed, p2.weights, "llm", p2.latency_ms + s_ms, 0.0, c2, p2.fallback_triggered)

                # 2. cascade_full_t0_t1_t2 (cold: empty T0)
                t0 = time.perf_counter()
                p1 = t1_cache.predict(t1_cloud, task.description, attrs, tool_menu, s_hash)
                if p1.confidence >= tau_t1:
                    w_c = p1.weights
                    tier_c = "decision"
                    lat_c = p1.latency_ms + 1.0
                    c_t1, c_t2 = t1_unit_cost, 0.0
                    fb_c = False
                    if p_idx == 0 and p1.confidence >= tau_write:
                        idx_cloud.add(task.description, w_c, "weighted_sum")
                else:
                    w_c = p2.weights
                    tier_c = "llm"
                    lat_c = p1.latency_ms + p2.latency_ms + 1.0
                    c_t1, c_t2 = t1_unit_cost, c2
                    fb_c = p2.fallback_triggered
                    if p_idx == 0 and allow_t2_wb and not p2.fallback_triggered:
                        idx_cloud.add(task.description, w_c, "weighted_sum")
                _record("cascade_full_t0_t1_t2", "cold", "exact", task, pool, pool_seed, w_c, tier_c, lat_c, c_t1, c_t2, fb_c)

                # 2b. exact_hash_t0_t1_t2 (cold: empty ExactHashIndex)
                if p1.confidence >= tau_t1:
                    if p_idx == 0 and p1.confidence >= tau_write:
                        idx_exact.add(task.description, p1.weights, "weighted_sum")
                    _record("exact_hash_t0_t1_t2", "cold", "exact", task, pool, pool_seed, p1.weights, "decision", p1.latency_ms + 1.0, t1_unit_cost, 0.0, False)
                else:
                    if p_idx == 0 and allow_t2_wb and not p2.fallback_triggered:
                        idx_exact.add(task.description, p2.weights, "weighted_sum")
                    _record("exact_hash_t0_t1_t2", "cold", "exact", task, pool, pool_seed, p2.weights, "llm", p1.latency_ms + p2.latency_ms + 1.0, t1_unit_cost, c2, p2.fallback_triggered)

                # 3. cascade_local_t1_t2 (cold: empty T0)
                t_loc0 = time.perf_counter()
                p1_loc = t1_local.predict_intent(task.description, attrs, tool_menu)
                loc_ms = (time.perf_counter() - t_loc0) * 1000.0
                if p1_loc.confidence >= args.local_margin_threshold:
                    w_l = p1_loc.weights
                    tier_l = "local_embed"
                    lat_l = loc_ms + 1.0
                    c_t1_l, c_t2_l = 0.0, 0.0
                    if p_idx == 0:
                        idx_local.add(task.description, w_l, "weighted_sum")
                else:
                    w_l = p2.weights
                    tier_l = "llm"
                    lat_l = loc_ms + p2.latency_ms + 1.0
                    c_t1_l, c_t2_l = 0.0, c2
                    if p_idx == 0:
                        idx_local.add(task.description, w_l, "weighted_sum")
                _record("cascade_local_t1_t2", "cold", "exact", task, pool, pool_seed, w_l, tier_l, lat_l, c_t1_l, c_t2_l)

                # 4. margin_router_t0_t2 (cold: empty T0, T0 -> T2 on margin < tau_margin)
                if p1_loc.confidence >= tau_margin:
                    if p_idx == 0:
                        idx_margin.add(task.description, p1_loc.weights, "weighted_sum")
                    _record("margin_router_t0_t2", "cold", "exact", task, pool, pool_seed, p1_loc.weights, "local_embed", loc_ms + 1.0, 0.0, 0.0)
                else:
                    if p_idx == 0:
                        idx_margin.add(task.description, p2.weights, "weighted_sum")
                    _record("margin_router_t0_t2", "cold", "exact", task, pool, pool_seed, p2.weights, "llm", loc_ms + p2.latency_ms + 1.0, 0.0, c2)

        # Warm Pass (20 pools x 72 queries)
        for p_idx, pool in enumerate(test_pools):
            pool_seed = base_seed + 10 + p_idx
            for q_kind, q_text, task in warm_queries:
                # 1. agent_full_t2
                p2 = t2_cache.predict(
                    t2_ctrl, q_text, pool, cfg.llm.provider, cfg.llm.model,
                    "DirectWeightReasoner", s_hash, cfg.llm.temperature, strategy_override="weighted_sum",
                )
                c2 = _t2_cost_usd(p2.input_tokens, p2.output_tokens, cfg.pricing, cfg.llm.model)
                _record("agent_full_t2", "warm", q_kind, task, pool, pool_seed, p2.weights, "llm", p2.latency_ms + 0.8, 0.0, c2, p2.fallback_triggered)

                # 2. cascade_full_t0_t1_t2
                t0 = time.perf_counter()
                hit_c = idx_cloud.query(q_text, similarity_threshold=tau_t0, expected_attributes=attrs)
                t0_ms = (time.perf_counter() - t0) * 1000.0
                if hit_c is not None:
                    _record("cascade_full_t0_t1_t2", "warm", q_kind, task, pool, pool_seed, hit_c.weights, "index", t0_ms + 0.8, 0.0, 0.0)
                else:
                    p1 = t1_cache.predict(t1_cloud, q_text, attrs, tool_menu, s_hash)
                    if p1.confidence >= tau_t1:
                        if p1.confidence >= tau_write:
                            idx_cloud.add(q_text, p1.weights, "weighted_sum")
                        _record("cascade_full_t0_t1_t2", "warm", q_kind, task, pool, pool_seed, p1.weights, "decision", t0_ms + p1.latency_ms + 0.8, t1_unit_cost, 0.0)
                    else:
                        if allow_t2_wb and not p2.fallback_triggered:
                            idx_cloud.add(q_text, p2.weights, "weighted_sum")
                        _record("cascade_full_t0_t1_t2", "warm", q_kind, task, pool, pool_seed, p2.weights, "llm", t0_ms + p1.latency_ms + p2.latency_ms + 0.8, t1_unit_cost, c2, p2.fallback_triggered)

                # 2b. exact_hash_t0_t1_t2
                t0_e = time.perf_counter()
                hit_e = idx_exact.query(q_text, expected_attributes=attrs)
                t0_e_ms = (time.perf_counter() - t0_e) * 1000.0
                if hit_e is not None:
                    _record("exact_hash_t0_t1_t2", "warm", q_kind, task, pool, pool_seed, hit_e.weights, "index", t0_e_ms + 0.8, 0.0, 0.0)
                else:
                    p1_e = t1_cache.predict(t1_cloud, q_text, attrs, tool_menu, s_hash)
                    if p1_e.confidence >= tau_t1:
                        if p1_e.confidence >= tau_write:
                            idx_exact.add(q_text, p1_e.weights, "weighted_sum")
                        _record("exact_hash_t0_t1_t2", "warm", q_kind, task, pool, pool_seed, p1_e.weights, "decision", t0_e_ms + p1_e.latency_ms + 0.8, t1_unit_cost, 0.0, False)
                    else:
                        if allow_t2_wb and not p2.fallback_triggered:
                            idx_exact.add(q_text, p2.weights, "weighted_sum")
                        _record("exact_hash_t0_t1_t2", "warm", q_kind, task, pool, pool_seed, p2.weights, "llm", t0_e_ms + p1_e.latency_ms + p2.latency_ms + 0.8, t1_unit_cost, c2, p2.fallback_triggered)

                # 3. cascade_local_t1_t2
                t0_l = time.perf_counter()
                hit_l = idx_local.query(q_text, similarity_threshold=tau_t0, expected_attributes=attrs)
                t0_l_ms = (time.perf_counter() - t0_l) * 1000.0
                if hit_l is not None:
                    _record("cascade_local_t1_t2", "warm", q_kind, task, pool, pool_seed, hit_l.weights, "index", t0_l_ms + 0.8, 0.0, 0.0)
                else:
                    t_loc0 = time.perf_counter()
                    p1_loc = t1_local.predict_intent(q_text, attrs, tool_menu)
                    loc_ms = (time.perf_counter() - t_loc0) * 1000.0
                    if p1_loc.confidence >= args.local_margin_threshold:
                        idx_local.add(q_text, p1_loc.weights, "weighted_sum")
                        _record("cascade_local_t1_t2", "warm", q_kind, task, pool, pool_seed, p1_loc.weights, "local_embed", t0_l_ms + loc_ms + 0.8, 0.0, 0.0)
                    else:
                        idx_local.add(q_text, p2.weights, "weighted_sum")
                        _record("cascade_local_t1_t2", "warm", q_kind, task, pool, pool_seed, p2.weights, "llm", t0_l_ms + loc_ms + p2.latency_ms + 0.8, 0.0, c2)

                # 4. margin_router_t0_t2
                t0_m = time.perf_counter()
                hit_m = idx_margin.query(q_text, similarity_threshold=tau_t0, expected_attributes=attrs)
                t0_m_ms = (time.perf_counter() - t0_m) * 1000.0
                if hit_m is not None:
                    _record("margin_router_t0_t2", "warm", q_kind, task, pool, pool_seed, hit_m.weights, "index", t0_m_ms + 0.8, 0.0, 0.0)
                else:
                    t_m0 = time.perf_counter()
                    p1_m = t1_local.predict_intent(q_text, attrs, tool_menu)
                    m_ms = (time.perf_counter() - t_m0) * 1000.0
                    if p1_m.confidence >= tau_margin:
                        idx_margin.add(q_text, p1_m.weights, "weighted_sum")
                        _record("margin_router_t0_t2", "warm", q_kind, task, pool, pool_seed, p1_m.weights, "local_embed", t0_m_ms + m_ms + 0.8, 0.0, 0.0)
                    else:
                        idx_margin.add(q_text, p2.weights, "weighted_sum")
                        _record("margin_router_t0_t2", "warm", q_kind, task, pool, pool_seed, p2.weights, "llm", t0_m_ms + m_ms + p2.latency_ms + 0.8, 0.0, c2)

    runs_dir = Path(cfg.paths.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_path = runs_dir / "stage4_cloud_iaas_test.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)

    methods = ("agent_full_t2", "cascade_full_t0_t1_t2", "exact_hash_t0_t1_t2", "margin_router_t0_t2", "cascade_local_t1_t2")
    print(f"\n=== Stage 4 Test Split (20 pools, tau_T0*={tau_t0}, tau_T1*={tau_t1}, tau_write*={tau_write}, tau_margin*={tau_margin}) ===")
    diff_rows = []
    for method in methods:
        for diff in ("easy", "medium", "hard"):
            sub = df[(df["method"] == method) & (df["difficulty"] == diff)]
            diff_rows.append([
                method, diff, len(sub),
                f"{sub['regret'].mean():.4f}", f"{sub['top1_hit'].mean():.4f}",
                f"{sub['w_mae'].mean():.4f}", f"{sub['latency_ms'].median():.1f}",
                f"${sub['total_cost_usd'].mean() * 1000.0:.4f}",
            ])
    print(tabulate(diff_rows, headers=["method", "difficulty", "n", "regret", "top1_hit", "w_mae", "lat_p50_ms", "cost_per_1k"], tablefmt="github"))

    pw_rows = []
    for method in methods:
        method_df = df[df["method"] == method]
        for pk in ("cold", "warm"):
            sub = method_df[method_df["pass_kind"] == pk]
            hits = sub[sub["tier_used"] == "index"]
            poison = float(hits["write_back_poison"].mean() * 100.0) if len(hits) else 0.0
            t0_hit_pct = (
                warm_t0_hit_rate(method_df["tier_used"].tolist(), method_df["pass_kind"].tolist(), warm_label="warm")
                * 100.0
                if pk == "warm"
                else float((sub["tier_used"] == "index").mean() * 100.0)
            )
            pw_rows.append([
                method, pk, len(sub),
                f"{t0_hit_pct:.1f}%",
                f"{(sub['tier_used'] == 'llm').mean() * 100.0:.1f}%",
                f"{sub['latency_ms'].median():.1f}",
                f"${sub['total_cost_usd'].mean() * 1000.0:.4f}",
                f"{sub['regret'].mean():.4f}",
                f"{poison:.2f}%",
            ])
    print("\n=== Stage 4 Test Split: Cold vs Warm ===")
    print(tabulate(pw_rows, headers=["method", "pass", "n", "t0_hit%", "t2_esc%", "lat_p50_ms", "cost_per_1k", "regret", "poison%"], tablefmt="github"))
    print(f"\nSaved: {out_path} (synthetic_rows={int(df['is_synthetic_data'].sum())})")

    iso_x = np.asarray(locked.get("iso_x_thresholds", []), dtype=float)
    iso_y = np.asarray(locked.get("iso_y_thresholds", []), dtype=float)
    if len(iso_x) >= 2 and len(iso_x) == len(iso_y):
        test_confs: List[float] = []
        test_errs: List[float] = []
        for pool in test_pools:
            for _, q_text, task in warm_queries:
                p1_cal = t1_cache.predict(t1_cloud, q_text, attrs, tool_menu, s_hash)
                sc_cal = score_pool(pool, p1_cal.weights, "weighted_sum")
                reg_cal = regret(pool.df, sc_cal, task.weights, attrs)
                test_confs.append(float(p1_cal.confidence))
                test_errs.append(1.0 if reg_cal > 1e-9 else 0.0)
        confs_arr = np.asarray(test_confs, dtype=float)
        errs_arr = np.asarray(test_errs, dtype=float)
        p_err_pre = np.clip(1.0 - confs_arr, 0.0, 1.0)
        p_err_post = np.clip(np.interp(confs_arr, iso_x, iso_y), 0.0, 1.0)
        def _rel_bins(p_err: np.ndarray, errs: np.ndarray, n_bins: int = 10) -> List[Dict[str, float]]:
            p_acc = 1.0 - p_err
            y_acc = 1.0 - errs
            edges = np.linspace(0.0, 1.0, n_bins + 1)
            bins_out: List[Dict[str, float]] = []
            for idx in range(n_bins):
                lo, hi = edges[idx], edges[idx + 1]
                mask = (p_acc >= lo) & (p_acc <= hi) if idx == n_bins - 1 else (p_acc >= lo) & (p_acc < hi)
                cnt = int(mask.sum())
                if cnt > 0:
                    bins_out.append({
                        "bin_center": float(0.5 * (lo + hi)),
                        "pred_acc": float(p_acc[mask].mean()),
                        "emp_acc": float(y_acc[mask].mean()),
                        "count": cnt,
                    })
            return bins_out

        heldout_cal = {
            "n_obs": len(confs_arr),
            "pre_ece": binary_expected_calibration_error(p_err_pre, errs_arr),
            "post_ece": binary_expected_calibration_error(p_err_post, errs_arr),
            "pre_brier": brier_score(p_err_pre, errs_arr),
            "post_brier": brier_score(p_err_post, errs_arr),
            "pre_bins": _rel_bins(p_err_pre, errs_arr),
            "post_bins": _rel_bins(p_err_post, errs_arr),
        }
        cal_out = runs_dir / "stage4_heldout_calibration.json"
        cal_out.write_text(json.dumps(heldout_cal, indent=2), encoding="utf-8")
        print(f"\n=== Stage 4 Held-Out Test Calibration (20 pools, n={heldout_cal['n_obs']}) ===")
        print(json.dumps(heldout_cal, indent=2))

    fb_summary: Dict[str, Any] = {}
    for m in methods:
        sub_m = df[df["method"] == m]
        fb_summary[m] = {
            "n_queries": int(len(sub_m)),
            "n_fallbacks": int(sub_m["fallback_triggered"].sum()),
            "fallback_rate": float(sub_m["fallback_triggered"].mean()) if len(sub_m) else 0.0,
        }
    summary_out = runs_dir / "stage4_summary.json"
    summary_out.write_text(json.dumps({"fallback_summary": fb_summary}, indent=2), encoding="utf-8")
    print(f"\nSaved fallback summary: {summary_out}")

    para_rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_p:
        idx_c_para = SemanticIndex(Path(tmp_p) / "para_cloud.db", embedder)
        idx_e_para = ExactHashIndex()
        for task in CLOUD_IAAS_TASKS:
            p1_seed = t1_cache.predict(t1_cloud, task.description, attrs, tool_menu, s_hash)
            if p1_seed.confidence >= tau_t1:
                if p1_seed.confidence >= tau_write:
                    idx_c_para.add(task.description, p1_seed.weights, "weighted_sum")
                    idx_e_para.add(task.description, p1_seed.weights, "weighted_sum")
            else:
                p2_seed = t2_cache.predict(
                    t2_ctrl, task.description, test_pools[0], cfg.llm.provider, cfg.llm.model,
                    "DirectWeightReasoner", s_hash, cfg.llm.temperature, strategy_override="weighted_sum",
                )
                idx_c_para.add(task.description, p2_seed.weights, "weighted_sum")
                idx_e_para.add(task.description, p2_seed.weights, "weighted_sum")

        para_queries = [(qk, qt, t) for qk, qt, t in warm_queries if qk == "paraphrased"]
        for p_idx, pool in enumerate(test_pools):
            pool_seed = base_seed + 10 + p_idx
            for q_kind, q_text, task in para_queries:
                p2 = t2_cache.predict(
                    t2_ctrl, q_text, pool, cfg.llm.provider, cfg.llm.model,
                    "DirectWeightReasoner", s_hash, cfg.llm.temperature, strategy_override="weighted_sum",
                )
                c2 = _t2_cost_usd(p2.input_tokens, p2.output_tokens, cfg.pricing, cfg.llm.model)

                for method_name, use_semantic in (("cascade_full_t0_t1_t2", True), ("exact_hash_t0_t1_t2", False)):
                    t_q0 = time.perf_counter()
                    hit_p = (
                        idx_c_para.query(q_text, similarity_threshold=tau_t0, expected_attributes=attrs)
                        if use_semantic
                        else idx_e_para.query(q_text, expected_attributes=attrs)
                    )
                    q0_ms = (time.perf_counter() - t_q0) * 1000.0
                    if hit_p is not None:
                        w_use, tier_use, lat_use, ct1, ct2 = hit_p.weights, "index", q0_ms + 0.8, 0.0, 0.0
                    else:
                        p1 = t1_cache.predict(t1_cloud, q_text, attrs, tool_menu, s_hash)
                        if p1.confidence >= tau_t1:
                            w_use, tier_use, lat_use, ct1, ct2 = p1.weights, "decision", q0_ms + p1.latency_ms + 0.8, t1_unit_cost, 0.0
                        else:
                            w_use, tier_use, lat_use, ct1, ct2 = p2.weights, "llm", q0_ms + p1.latency_ms + p2.latency_ms + 0.8, t1_unit_cost, c2
                    sc_p = score_pool(pool, w_use, "weighted_sum")
                    reg_p = regret(pool.df, sc_p, task.weights, attrs)
                    para_rows.append(
                        {
                            "method": method_name,
                            "pass_kind": "warm",
                            "query_kind": q_kind,
                            "difficulty": task.tier,
                            "task_key": task.task_key,
                            "pool_seed": pool_seed,
                            "tier_used": tier_use,
                            "regret": reg_p,
                            "top1_hit": int(reg_p <= 1e-9),
                            "ndcg@5": ndcg_at_k(pool.df, sc_p, task.weights, attrs, k=5),
                            "w_cos_sim": weight_cosine_similarity(w_use, task.weights, attrs),
                            "w_mae": float(np.mean(list(weight_mae(w_use, task.weights, attrs).values()))),
                            "latency_ms": lat_use,
                            "t1_cost_usd": ct1,
                            "t2_cost_usd": ct2,
                            "total_cost_usd": ct1 + ct2,
                            "write_back_poison": int(tier_use == "index" and reg_p > 0.01),
                            "is_synthetic_data": False,
                        }
                    )

    para_df = pd.DataFrame(para_rows)
    para_out = runs_dir / "stage4_cloud_iaas_paraphrase_ablation.csv"
    para_df.to_csv(para_out, index=False)
    para_summary = []
    for method_name in ("cascade_full_t0_t1_t2", "exact_hash_t0_t1_t2"):
        sub_p = para_df[para_df["method"] == method_name]
        hits_p = sub_p[sub_p["tier_used"] == "index"]
        poison_p = float(hits_p["write_back_poison"].mean() * 100.0) if len(hits_p) else 0.0
        para_summary.append([
            method_name,
            len(sub_p),
            f"{warm_t0_hit_rate(sub_p['tier_used'].tolist(), sub_p['pass_kind'].tolist()) * 100.0:.1f}%",
            f"{sub_p['latency_ms'].median():.1f}",
            f"{np.percentile(sub_p['latency_ms'], 95):.1f}",
            f"${sub_p['total_cost_usd'].mean() * 1000.0:.4f}",
            f"{sub_p['top1_hit'].mean():.4f}",
            f"{poison_p:.2f}%",
        ])
    print("\n=== Stage 4 Paraphrased Warm Stream (Exact-Populated T0 -> 48 Paraphrases x 20 Pools) ===")
    print(tabulate(para_summary, headers=["method", "n", "warm_t0_hit%", "warm_p50_ms", "warm_p95_ms", "cost_per_1k", "top1_hit", "warm_poison%"], tablefmt="github"))
    print(f"Saved: {para_out} (synthetic_rows={int(para_df['is_synthetic_data'].sum())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
