"""3-Tier Cascade Controller: Tier 0 (SemanticIndex) -> Tier 1 (Laya) -> Tier 2 (LLM) -> Step 4 (MCDM)."""
from __future__ import annotations

import threading
import time
from typing import Dict, Optional

from cascade_qos.mcdm.dispatch import score_pool
from cascade_qos.tiers.tier0_index import SemanticIndex
from cascade_qos.tiers.tier2_llm import AgentController, new_record_id
from cascade_qos.tiers.validation import validate_agent_output
from cascade_qos.types import CandidatePool, CascadeDecision, PoolPerception, System1Model


class CascadeController:
    def __init__(
        self,
        agent_controller: AgentController,
        semantic_index: SemanticIndex,
        system1_model: System1Model,
        similarity_threshold: float = 0.85,
        confidence_threshold: float = 0.70,
        write_back_tier1: bool = True,
        write_back_confidence_threshold: Optional[float] = None,
        allow_tier2_write_back: bool = True,
    ) -> None:
        self.agent_controller = agent_controller
        self.semantic_index = semantic_index
        self.system1_model = system1_model
        self.similarity_threshold = similarity_threshold
        self.confidence_threshold = confidence_threshold
        self.write_back_tier1 = write_back_tier1
        self.write_back_confidence_threshold = (
            confidence_threshold
            if write_back_confidence_threshold is None
            else write_back_confidence_threshold
        )
        self.allow_tier2_write_back = allow_tier2_write_back
        self._tier2_lock = threading.Lock()

    def warmup(self, sample_pool: Optional[CandidatePool] = None) -> None:
        if hasattr(self.semantic_index.embedder, "warmup"):
            self.semantic_index.embedder.warmup()
        else:
            self.semantic_index.embedder.embed("warmup")
        if hasattr(self.system1_model, "warmup"):
            self.system1_model.warmup()
        if sample_pool is not None:
            attrs = self.agent_controller.attribute_cols
            score_pool(sample_pool, {c: 1.0 / len(attrs) for c in attrs}, "skyline_then_topsis")

    @staticmethod
    def _empty_perception(candidate_pool: CandidatePool) -> PoolPerception:
        attrs = list(candidate_pool.attribute_cols)
        return PoolPerception(
            n_candidates=len(candidate_pool.df),
            attribute_cols=attrs,
            variance={c: 0.0 for c in attrs},
            pairwise_correlation={},
            conflict_score=0.0,
            outlier_fraction=0.0,
            missing_fraction=0.0,
        )

    def _try_fast_tier(
        self,
        task_description: str,
        candidate_pool: CandidatePool,
        weights: Dict[str, float],
        strategy: str,
        tier: str,
        tier1_confidence: Optional[float],
        strategy_override: Optional[str],
        t0: float,
        overhead_s: float = 0.0,
    ) -> Optional[CascadeDecision]:
        val = validate_agent_output(
            {"weights": weights, "strategy": strategy, "justification": f"{tier}_fast_tier"},
            task_description,
            list(candidate_pool.attribute_cols),
            self.agent_controller.tool_menu,
        )
        if val.fallback_triggered:
            return None
        eff_strat = strategy_override or val.strategy
        ranking = score_pool(candidate_pool, val.weights, eff_strat)
        if (
            tier == "laya"
            and self.write_back_tier1
            and tier1_confidence is not None
            and tier1_confidence >= self.write_back_confidence_threshold
        ):
            self.semantic_index.add(task_description, val.weights, eff_strat)
        return CascadeDecision(
            record_id=new_record_id(),
            task_description=task_description,
            perception=self._empty_perception(candidate_pool),
            weights=val.weights,
            strategy=eff_strat,
            justification=val.justification,
            fallback_triggered=False,
            fallback_reason=None,
            ranking=ranking,
            latency_seconds=max(0.0, (time.perf_counter() - t0) - overhead_s),
            api_calls=0,
            raw_llm_text=None,
            tier=tier,
            tier1_confidence=tier1_confidence,
        )

    def decide(
        self,
        task_description: str,
        candidate_pool: CandidatePool,
        strategy_override: Optional[str] = None,
        use_memory: bool = True,
    ) -> CascadeDecision:
        t0 = time.perf_counter()
        attrs = list(candidate_pool.attribute_cols)
        tool_menu = self.agent_controller.tool_menu

        hit = self.semantic_index.query(
            task_description,
            similarity_threshold=self.similarity_threshold,
            expected_attributes=attrs,
        )
        if hit is not None:
            dec = self._try_fast_tier(
                task_description, candidate_pool, hit.weights, hit.strategy, "index", None, strategy_override, t0
            )
            if dec is not None:
                return dec

        t_t0_end = time.perf_counter()
        prop = self.system1_model.predict_intent(task_description, attrs, tool_menu)
        t1_overhead = float(getattr(self.system1_model, "last_overhead_seconds", 0.0))
        t_t1_end = time.perf_counter()
        t0_elapsed = t_t0_end - t0
        t1_elapsed = max(0.0, (t_t1_end - t_t0_end) - t1_overhead)
        if prop.confidence >= self.confidence_threshold:
            dec = self._try_fast_tier(
                task_description,
                candidate_pool,
                prop.weights,
                prop.strategy,
                "laya",
                prop.confidence,
                strategy_override,
                t0,
                overhead_s=t1_overhead,
            )
            if dec is not None:
                dec.routing_overhead_seconds = t0_elapsed
                return dec

        with self._tier2_lock:
            llm_dec = self.agent_controller.decide(
                task_description,
                candidate_pool,
                strategy_override=strategy_override,
                use_memory=use_memory,
                use_cache=False,
            )
        t2_overhead = (
            float(getattr(self.agent_controller.backend, "last_overhead_seconds", 0.0))
            if llm_dec.api_calls > 0
            else 0.0
        )

        if self.allow_tier2_write_back and not llm_dec.fallback_triggered:
            self.semantic_index.add(task_description, llm_dec.weights, llm_dec.strategy)

        return CascadeDecision(
            record_id=llm_dec.record_id,
            task_description=task_description,
            perception=llm_dec.perception,
            weights=llm_dec.weights,
            strategy=llm_dec.strategy,
            justification=llm_dec.justification,
            fallback_triggered=llm_dec.fallback_triggered,
            fallback_reason=llm_dec.fallback_reason,
            ranking=llm_dec.ranking,
            latency_seconds=max(0.0, (time.perf_counter() - t0) - (t1_overhead + t2_overhead)),
            api_calls=llm_dec.api_calls,
            raw_llm_text=llm_dec.raw_llm_text,
            prompt_tokens=llm_dec.prompt_tokens,
            completion_tokens=llm_dec.completion_tokens,
            tier="llm",
            tier1_confidence=prop.confidence,
            routing_overhead_seconds=t0_elapsed + t1_elapsed,
        )
