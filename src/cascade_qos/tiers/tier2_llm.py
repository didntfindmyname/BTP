"""Tier 2: System 2 LLM AgentController, ReasoningStrategy, MemoryStore, perception, and backends."""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

from cascade_qos.config import LLMConfig, RateLimitConfig
from cascade_qos.data.tasks import (
    CLOUD_IAAS_LOOKUP_TABLE,
    CLOUD_IAAS_TASK_PROFILES,
    TASK_LOOKUP_TABLE,
    get_lookup_weights,
)
from cascade_qos.mcdm.dispatch import score_pool
from cascade_qos.tiers.rate_limit import RateLimiter, execute_with_rate_limit
from cascade_qos.tiers.validation import DEFAULT_TOOL_MENU, ValidationResult, validate_agent_output
from cascade_qos.types import (
    CLOUD_IAAS_ATTRIBUTE_COLUMNS,
    AgentDecision,
    CandidatePool,
    LLMBackend,
    PoolPerception,
)


def _outlier_row_fraction(df: pd.DataFrame, attribute_cols: Sequence[str]) -> float:
    if len(df) == 0:
        return 0.0
    sub = df[list(attribute_cols)]
    valid_cols = sub.count()[lambda s: s >= 4].index
    if len(valid_cols) == 0:
        return 0.0
    sub_valid = sub[valid_cols]
    q1 = sub_valid.quantile(0.25)
    q3 = sub_valid.quantile(0.75)
    iqr = q3 - q1
    valid_cols = iqr[iqr > 1e-12].index
    if len(valid_cols) == 0:
        return 0.0
    sub_valid = sub[valid_cols]
    lo = q1[valid_cols] - 1.5 * iqr[valid_cols]
    hi = q3[valid_cols] + 1.5 * iqr[valid_cols]
    return float(((sub_valid < lo) | (sub_valid > hi)).any(axis=1).mean())


def summarize_pool(pool: CandidatePool, missing_df: pd.DataFrame | None = None) -> PoolPerception:
    """Compute a PoolPerception summary for a candidate pool."""
    attribute_cols = list(pool.attribute_cols)
    sub = pool.df.loc[:, attribute_cols]
    variance = {c: float(sub[c].var(ddof=0)) if sub[c].notna().any() else 0.0 for c in attribute_cols}

    corr_matrix = sub.corr()
    pairwise_correlation: Dict[str, float] = {}
    for a, b in combinations(attribute_cols, 2):
        if sub[a].nunique() <= 1 or sub[b].nunique() <= 1:
            corr = 0.0
        else:
            val = corr_matrix.loc[a, b]
            corr = 0.0 if pd.isna(val) else float(val)
        pairwise_correlation[f"{a}|{b}"] = corr

    negative_corrs = [v for v in pairwise_correlation.values() if v < 0]
    conflict_score = float(np.mean([-v for v in negative_corrs])) if negative_corrs else 0.0
    outlier_fraction = _outlier_row_fraction(sub, attribute_cols)
    ref = missing_df.loc[:, attribute_cols] if missing_df is not None else sub
    missing_fraction = float(ref.isnull().mean().mean()) if len(ref) else 0.0

    return PoolPerception(
        n_candidates=len(pool.df),
        attribute_cols=attribute_cols,
        variance=variance,
        pairwise_correlation=pairwise_correlation,
        conflict_score=conflict_score,
        outlier_fraction=outlier_fraction,
        missing_fraction=missing_fraction,
    )


@dataclass
class MemoryRecord:
    record_id: str
    timestamp: str
    task_description: str
    perception_vector: List[float]
    weights: Dict[str, float]
    strategy: str
    justification: str
    fallback_triggered: bool
    fallback_reason: Optional[str]
    outcome: Optional[Dict[str, Any]] = None

    def to_json_line(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_dict(d: dict) -> "MemoryRecord":
        return MemoryRecord(**d)


def new_record_id() -> str:
    return uuid.uuid4().hex[:12]


def make_record(
    task_description: str,
    perception_vector: np.ndarray,
    weights: Dict[str, float],
    strategy: str,
    justification: str,
    fallback_triggered: bool,
    fallback_reason: Optional[str],
) -> MemoryRecord:
    return MemoryRecord(
        record_id=new_record_id(),
        timestamp=datetime.now(timezone.utc).isoformat(),
        task_description=task_description,
        perception_vector=[float(x) for x in perception_vector],
        weights=weights,
        strategy=strategy,
        justification=justification,
        fallback_triggered=fallback_triggered,
        fallback_reason=fallback_reason,
    )


def format_digest(records: Sequence[MemoryRecord]) -> str:
    if not records:
        return ""
    lines = []
    for r in records:
        top_w = sorted(r.weights.items(), key=lambda kv: kv[1], reverse=True)[:3]
        w_str = ", ".join(f"{k}:{v:.2f}" for k, v in top_w)
        out_str = f" outcome={r.outcome}" if r.outcome else ""
        lines.append(f"- task={r.task_description[:80]!r} | strategy={r.strategy} | weights=[{w_str}]{out_str}")
    return "\n".join(lines)


class MemoryStore:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.touch()
        self._records: Optional[List[MemoryRecord]] = None
        self._lock = threading.Lock()

    def append(self, record: MemoryRecord) -> None:
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(record.to_json_line() + "\n")
            if self._records is not None:
                self._records.append(record)

    def load_all(self) -> List[MemoryRecord]:
        if self._records is not None:
            return self._records
        records = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(MemoryRecord.from_dict(json.loads(line)))
        self._records = records
        return records

    def record_outcome(self, record_id: str, outcome: Dict[str, Any]) -> bool:
        records = self.load_all()
        found = False
        for r in records:
            if r.record_id == record_id:
                r.outcome = outcome
                found = True
        if found:
            with open(self.path, "w", encoding="utf-8") as f:
                for r in records:
                    f.write(r.to_json_line() + "\n")
        return found

    def nearest(self, query_vector: np.ndarray, k: int = 3, query_task: str = "") -> List[MemoryRecord]:
        records = self.load_all()
        if not records:
            return []
        fast_scored = []
        for r in records:
            v = np.array(r.perception_vector, dtype=float)
            if v.shape != query_vector.shape:
                continue
            fast_scored.append((float(np.linalg.norm(v - query_vector)), r))
        fast_scored.sort(key=lambda t: t[0])
        final_scored = []
        for dist, r in fast_scored[:50]:
            text_sim = SequenceMatcher(None, query_task, r.task_description).ratio() if query_task else 0.0
            final_scored.append((dist - text_sim * 10.0, r))
        final_scored.sort(key=lambda t: t[0])
        return [r for _, r in final_scored[:k]]


class AnthropicBackend:
    def __init__(
        self,
        model: str = "claude-haiku-4-5-20251001",
        api_key: Optional[str] = None,
        api_key_env: str = "ANTHROPIC_API_KEY",
        max_tokens: int = 1000,
        temperature: float = 0.0,
        timeout: float = 120.0,
        rate_limiter: Optional[RateLimiter] = None,
        max_retries: int = 5,
        backoff_base_s: float = 2.0,
        backoff_max_s: float = 60.0,
    ):
        import anthropic

        key = api_key or os.environ.get(api_key_env)
        if not key:
            raise ValueError(f"No Anthropic API key found. Set {api_key_env}.")
        self._client = anthropic.Anthropic(api_key=key, timeout=timeout)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.rate_limiter = rate_limiter
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self.last_overhead_seconds: float = 0.0
        self.last_retry_count: int = 0

    def complete(self, system_prompt: str, user_prompt: str, json_schema: dict | None = None) -> Tuple[str, dict]:
        resp, _, overhead_s, retry_count = execute_with_rate_limit(
            lambda: self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            ),
            rate_limiter=self.rate_limiter,
            max_retries=self.max_retries,
            backoff_base_s=self.backoff_base_s,
            backoff_max_s=self.backoff_max_s,
        )
        self.last_overhead_seconds = overhead_s
        self.last_retry_count = retry_count
        text = "".join(block.text for block in resp.content if getattr(block, "type", None) == "text")
        usage = {
            "prompt_tokens": resp.usage.input_tokens if hasattr(resp, "usage") else 0,
            "completion_tokens": resp.usage.output_tokens if hasattr(resp, "usage") else 0,
        }
        return text, usage


class OpenAIBackend:
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: Optional[str] = None,
        max_tokens: int = 1000,
        temperature: float = 0.0,
        timeout: float = 120.0,
        rate_limiter: Optional[RateLimiter] = None,
        max_retries: int = 5,
        backoff_base_s: float = 2.0,
        backoff_max_s: float = 60.0,
    ):
        import openai

        key = api_key or os.environ.get(api_key_env)
        if not key:
            raise ValueError(f"No API key found. Set {api_key_env}.")
        self._client = openai.OpenAI(api_key=key, base_url=base_url, timeout=timeout)
        self.model = model
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.rate_limiter = rate_limiter
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self.last_overhead_seconds: float = 0.0
        self.last_retry_count: int = 0

    def complete(self, system_prompt: str, user_prompt: str, json_schema: dict | None = None) -> Tuple[str, dict]:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_schema is not None:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp, _, overhead_s, retry_count = execute_with_rate_limit(
                lambda: self._client.chat.completions.create(**kwargs),
                rate_limiter=self.rate_limiter,
                max_retries=self.max_retries,
                backoff_base_s=self.backoff_base_s,
                backoff_max_s=self.backoff_max_s,
            )
        except Exception as exc:
            if "response_format" in kwargs and "400" in str(exc):
                kwargs.pop("response_format", None)
                resp, _, overhead_s, retry_count = execute_with_rate_limit(
                    lambda: self._client.chat.completions.create(**kwargs),
                    rate_limiter=self.rate_limiter,
                    max_retries=self.max_retries,
                    backoff_base_s=self.backoff_base_s,
                    backoff_max_s=self.backoff_max_s,
                )
            else:
                raise
        self.last_overhead_seconds = overhead_s
        self.last_retry_count = retry_count
        text = resp.choices[0].message.content or ""
        usage = {
            "prompt_tokens": resp.usage.prompt_tokens if hasattr(resp, "usage") and resp.usage else 0,
            "completion_tokens": resp.usage.completion_tokens if hasattr(resp, "usage") and resp.usage else 0,
        }
        return text, usage


class OllamaBackend:
    def __init__(
        self,
        model: str = "qwen2.5:1.5b",
        host: Optional[str] = None,
        temperature: float = 0.0,
        timeout: float = 300.0,
        rate_limiter: Optional[RateLimiter] = None,
        max_retries: int = 5,
        backoff_base_s: float = 2.0,
        backoff_max_s: float = 60.0,
    ):
        self.model = model
        resolved_host = host or os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434"
        self.host = resolved_host.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout
        self.rate_limiter = rate_limiter
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self.last_overhead_seconds: float = 0.0
        self.last_retry_count: int = 0
        self._session = requests.Session()

    def complete(self, system_prompt: str, user_prompt: str, json_schema: dict | None = None) -> Tuple[str, dict]:
        schema = json_schema if json_schema is not None else {
            "type": "object",
            "properties": {
                "weights": {"type": "object", "additionalProperties": {"type": "number"}},
                "strategy": {"type": "string"},
                "justification": {"type": "string"},
            },
            "required": ["weights", "strategy", "justification"],
        }

        def _post() -> dict:
            resp = self._session.post(
                f"{self.host}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "options": {"temperature": self.temperature},
                    "format": schema,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json()

        data, _, overhead_s, retry_count = execute_with_rate_limit(
            _post,
            rate_limiter=self.rate_limiter,
            max_retries=self.max_retries,
            backoff_base_s=self.backoff_base_s,
            backoff_max_s=self.backoff_max_s,
        )
        self.last_overhead_seconds = overhead_s
        self.last_retry_count = retry_count
        text = data.get("message", {}).get("content", "")
        usage = {
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
        }
        return text, usage


class MockBackend:
    def __init__(
        self,
        fixed_response: Optional[str] = None,
        responses: Optional[Sequence[str]] = None,
        responder: Optional[Callable[[str, str], str]] = None,
    ):
        if sum(x is not None for x in (fixed_response, responses, responder)) != 1:
            raise ValueError("MockBackend requires exactly one of fixed_response, responses, or responder")
        self._fixed_response = fixed_response
        self._responses: List[str] = list(responses) if responses is not None else []
        self._responder = responder
        self._call_count = 0

    def complete(self, system_prompt: str, user_prompt: str, json_schema: dict | None = None) -> Tuple[str, dict]:
        self._call_count += 1
        usage = {"prompt_tokens": 10, "completion_tokens": 20}
        if self._responder is not None:
            return self._responder(system_prompt, user_prompt), usage
        if self._fixed_response is not None:
            return self._fixed_response, usage
        idx = min(self._call_count - 1, len(self._responses) - 1)
        return self._responses[idx], usage


_OPENAI_COMPAT_DEFAULTS: Dict[str, Tuple[Optional[str], str, str]] = {
    "nvidia_nim": ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY", "meta/llama-3.3-70b-instruct"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-2.5-flash"),
    "openai": (None, "OPENAI_API_KEY", "gpt-4o-mini"),
}


def build_backend_from_config(
    config: dict | LLMConfig,
    rate_limit: Optional[RateLimitConfig] = None,
) -> LLMBackend:
    cfg = asdict(config) if isinstance(config, LLMConfig) else dict(config)
    provider = str(cfg.get("provider", "mock")).lower()
    rl = RateLimiter(rate_limit.tier2_min_interval_s) if rate_limit is not None else None
    max_retries = rate_limit.max_retries if rate_limit is not None else 5
    backoff_base_s = rate_limit.backoff_base_s if rate_limit is not None else 2.0
    backoff_max_s = rate_limit.backoff_max_s if rate_limit is not None else 60.0
    timeout_s = float(cfg.get("timeout_s") or 120.0)

    if provider == "anthropic":
        return AnthropicBackend(
            model=cfg.get("model") or "claude-haiku-4-5-20251001",
            api_key=cfg.get("api_key"),
            api_key_env=cfg.get("api_key_env") or "ANTHROPIC_API_KEY",
            max_tokens=cfg.get("max_tokens", 1000),
            temperature=cfg.get("temperature", 0.0),
            timeout=timeout_s,
            rate_limiter=rl,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            backoff_max_s=backoff_max_s,
        )
    if provider in _OPENAI_COMPAT_DEFAULTS:
        def_url, def_env, def_model = _OPENAI_COMPAT_DEFAULTS[provider]
        base_url = cfg.get("base_url") or def_url
        api_key_env = cfg.get("api_key_env") or def_env
        return OpenAIBackend(
            model=cfg.get("model") or def_model,
            api_key=cfg.get("api_key"),
            api_key_env=api_key_env,
            base_url=base_url,
            max_tokens=cfg.get("max_tokens", 1000),
            temperature=cfg.get("temperature", 0.0),
            timeout=timeout_s,
            rate_limiter=rl,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            backoff_max_s=backoff_max_s,
        )
    if provider == "ollama":
        return OllamaBackend(
            model=cfg.get("model") or "qwen2.5:1.5b",
            host=cfg.get("host") or cfg.get("base_url"),
            temperature=cfg.get("temperature", 0.0),
            timeout=timeout_s,
            rate_limiter=rl,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            backoff_max_s=backoff_max_s,
        )
    if provider == "mock":
        return MockBackend(fixed_response=cfg.get("fixed_response") or "{}")
    raise ValueError(f"unknown llm provider: {provider!r}")


class LLMOutputParseError(Exception):
    def __init__(self, message: str, raw_text: str):
        super().__init__(message)
        self.raw_text = raw_text


SYSTEM_PROMPT_TEMPLATE = """You = agent reasoner.

Decide 2 things:
1. QoS weights (0-1, sum to 1).
2. 1 strategy from menu.

DO NOT RANK. Output JSON only. No invented attrs/strategies.

Attrs (use exactly these): {attribute_list}

Strategies (pick 1):
- "weighted_sum": Linear. Good when no sharp trade-offs.
- "topsis": Geometric distance to ideal. Good for well-rounded candidates.
- "skyline_then_topsis": Pareto filter -> TOPSIS. Good for large pools to drop dominated candidates first.

Output strictly JSON:
{{
  "weights": {{"attr": <float>, ...}},
  "strategy": "<strategy_name>",
  "justification": "<reason>"
}}
"""

USER_PROMPT_TEMPLATE = """Task:
\"\"\"{task_description}\"\"\"

Pool:
{perception_text}

{memory_digest_section}Output JSON now."""


def _sync_tool_menu_prompt(prompt: str, tool_menu: Sequence[str]) -> str:
    if set(tool_menu) != set(DEFAULT_TOOL_MENU):
        lines = "\n".join(f'- "{t}"' for t in tool_menu)
        return re.sub(
            r"Strategies \(pick 1\):.*?Output strictly JSON:",
            f"Strategies (pick 1):\n{lines}\n\nOutput strictly JSON:",
            prompt,
            flags=re.DOTALL,
        )
    return prompt


def build_prompt(
    task_description: str,
    perception: PoolPerception,
    attribute_cols: Sequence[str],
    memory_digest: str = "",
    tool_menu: Sequence[str] = DEFAULT_TOOL_MENU,
) -> Tuple[str, str]:
    system_prompt = _sync_tool_menu_prompt(
        SYSTEM_PROMPT_TEMPLATE.format(attribute_list=", ".join(attribute_cols)),
        tool_menu,
    )
    memory_section = f"Past valid JSON examples:\n{memory_digest}\n\n" if memory_digest.strip() else ""
    user_prompt = USER_PROMPT_TEMPLATE.format(
        task_description=task_description,
        perception_text=perception.to_prompt_text(),
        memory_digest_section=memory_section,
    )
    return system_prompt, user_prompt


def parse_llm_json(raw_text: str) -> dict:
    text = raw_text.strip()
    candidates = [text]
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        candidates.insert(0, fence_match.group(1))
    brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if brace_match:
        candidates.append(brace_match.group(0))

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as e:
            last_error = e
            continue
        if isinstance(parsed, dict):
            return parsed
        last_error = ValueError(f"parsed JSON is not an object: {type(parsed)}")

    raise LLMOutputParseError(
        f"Could not parse a JSON object from response (last error: {last_error!r})",
        raw_text=raw_text,
    )


class ReasoningStrategy(Protocol):
    def decide(
        self,
        backend: LLMBackend,
        task_description: str,
        perception: PoolPerception,
        attribute_cols: Sequence[str],
        memory_digest: str = "",
        tool_menu: Sequence[str] = DEFAULT_TOOL_MENU,
    ) -> Tuple[dict, str, dict]: ...


def _default_cloud_iaas_seen_archetypes() -> Dict[str, Dict[str, Any]]:
    return {
        p.key: {
            "name": p.name,
            "description": p.description,
            "weights": dict(CLOUD_IAAS_LOOKUP_TABLE[p.key]),
        }
        for p in CLOUD_IAAS_TASK_PROFILES
    }


def _format_archetype_anchors(
    archetypes: Dict[str, Dict[str, Any]],
    attribute_cols: Sequence[str],
) -> str:
    lines: List[str] = []
    for key, entry in archetypes.items():
        raw_w = entry.get("weights", {})
        cleaned = {c: max(0.0, float(raw_w.get(c, 0.0))) for c in attribute_cols}
        total = sum(cleaned.values())
        if total <= 0.0:
            continue
        norm_w = {c: round(v / total, 4) for c, v in cleaned.items()}
        name = str(entry.get("name", key))
        desc = str(entry.get("description", "")).strip()
        lines.append(f"- {name} ({key}): {desc} | reference_weights={json.dumps(norm_w)}")
    return "\n".join(lines)


class DirectWeightReasoner:
    def __init__(self, archetypes: Optional[Dict[str, Dict[str, Any]]] = None, max_parse_retries: int = 0) -> None:
        self.archetypes = archetypes
        self.max_parse_retries = max_parse_retries

    def _archetype_dict(self, attribute_cols: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        if self.archetypes is not None:
            return self.archetypes
        if set(attribute_cols) == set(CLOUD_IAAS_ATTRIBUTE_COLUMNS):
            return _default_cloud_iaas_seen_archetypes()
        return {}

    def _resolve_anchors(self, attribute_cols: Sequence[str]) -> str:
        arch = self._archetype_dict(attribute_cols)
        return _format_archetype_anchors(arch, attribute_cols) if arch else ""

    @staticmethod
    def _blend_archetypes(
        raw_arch_w: Dict[str, Any],
        arch_dict: Dict[str, Dict[str, Any]],
        attribute_cols: Sequence[str],
        raw_text: str,
    ) -> Dict[str, float]:
        if not raw_arch_w:
            raise LLMOutputParseError("Empty 'archetype_weights' object", raw_text=raw_text)
        coeffs: Dict[str, float] = {}
        for k, v in raw_arch_w.items():
            if k not in arch_dict:
                raise LLMOutputParseError(f"Unknown archetype {k!r} in 'archetype_weights'", raw_text=raw_text)
            try:
                val = float(v)
            except (TypeError, ValueError) as exc:
                raise LLMOutputParseError(f"Non-numeric coefficient for {k!r}", raw_text=raw_text) from exc
            if not math.isfinite(val):
                raise LLMOutputParseError(f"Non-finite coefficient for {k!r}", raw_text=raw_text)
            if val > 0.0:
                coeffs[k] = val
        c_sum = sum(coeffs.values())
        if c_sum <= 0.0:
            raise LLMOutputParseError("All archetype coefficients are zero or negative", raw_text=raw_text)
        blended = {c: 0.0 for c in attribute_cols}
        for k, coef in coeffs.items():
            alpha = coef / c_sum
            ref_w = arch_dict[k].get("weights", {})
            ref_clean = {c: max(0.0, float(ref_w.get(c, 0.0))) for c in attribute_cols}
            ref_tot = sum(ref_clean.values())
            if ref_tot > 0.0:
                for c in attribute_cols:
                    blended[c] += alpha * (ref_clean[c] / ref_tot)
        tot = sum(blended.values())
        if tot <= 0.0:
            raise LLMOutputParseError("Blended weights summed to zero", raw_text=raw_text)
        return {c: v / tot for c, v in blended.items()}

    def decide(
        self,
        backend: LLMBackend,
        task_description: str,
        perception: PoolPerception,
        attribute_cols: Sequence[str],
        memory_digest: str = "",
        tool_menu: Sequence[str] = DEFAULT_TOOL_MENU,
        tier1_proposal: Optional[Tuple[str, float]] = None,
    ) -> Tuple[dict, str, dict]:
        system_prompt, user_prompt = build_prompt(
            task_description, perception, attribute_cols, memory_digest, tool_menu
        )
        arch_dict = self._archetype_dict(attribute_cols)
        anchors_text = _format_archetype_anchors(arch_dict, attribute_cols) if arch_dict else ""
        if anchors_text:
            anchor_block = (
                "\n\nSeen Reference Archetypes:\n"
                f"{anchors_text}\n\n"
                "Convex Archetype Blending Rules:\n"
                "- Output a sparse convex combination of 1 to 3 seen archetypes in strict JSON:\n"
                '  {"archetype_weights": {"<seen_archetype>": <float>, ...}, "strategy": "weighted_sum", "justification": "<brief>"}\n'
                "- Single-intent query -> put 1.0 on the single matching archetype.\n"
                "- Compound / multi-constraint query -> split weights across the 2-3 relevant archetypes (e.g. 0.55/0.45 or 0.50/0.30/0.20).\n"
                "- Use ONLY keys from the Seen Reference Archetypes list above; coefficients must be positive and sum to 1.0."
            )
            system_prompt = f"{system_prompt}{anchor_block}"
        if tier1_proposal is not None:
            t1_key, t1_conf = tier1_proposal
            user_prompt = f"{user_prompt}\nTier 1 initial proposal: {t1_key} (confidence={t1_conf:.3f})."

        if arch_dict:
            arch_props = {k: {"type": "number"} for k in arch_dict}
            json_schema: Dict[str, Any] = {
                "type": "object",
                "properties": {
                    "archetype_weights": {"type": "object", "properties": arch_props},
                    "strategy": {"type": "string"},
                    "justification": {"type": "string"},
                },
                "required": ["archetype_weights", "strategy", "justification"],
            }
        else:
            weight_props = {c: {"type": "number"} for c in attribute_cols}
            json_schema = {
                "type": "object",
                "properties": {
                    "weights": {
                        "type": "object",
                        "properties": weight_props,
                        "required": list(attribute_cols),
                        "additionalProperties": False,
                    },
                    "strategy": {"type": "string"},
                    "justification": {"type": "string"},
                },
                "required": ["weights", "strategy", "justification"],
                "additionalProperties": False,
            }

        last_exc: Optional[LLMOutputParseError] = None
        for _ in range(1 + self.max_parse_retries):
            raw_text, usage_dict = backend.complete(system_prompt, user_prompt, json_schema=json_schema)
            try:
                parsed = parse_llm_json(raw_text)
                if arch_dict and isinstance(parsed.get("archetype_weights"), dict):
                    parsed["weights"] = self._blend_archetypes(
                        parsed["archetype_weights"], arch_dict, attribute_cols, raw_text
                    )
                    return parsed, raw_text, usage_dict
                raw_w = parsed.get("weights")
                if not isinstance(raw_w, dict):
                    raise LLMOutputParseError("Missing 'archetype_weights' or 'weights' in JSON response", raw_text=raw_text)
                cleaned: Dict[str, float] = {}
                for c in attribute_cols:
                    if c not in raw_w:
                        raise LLMOutputParseError(f"Missing attribute {c!r} in 'weights'", raw_text=raw_text)
                    try:
                        val = float(raw_w[c])
                    except (TypeError, ValueError) as exc:
                        raise LLMOutputParseError(f"Non-numeric weight for {c!r}", raw_text=raw_text) from exc
                    if not math.isfinite(val):
                        raise LLMOutputParseError(f"Non-finite weight for {c!r}", raw_text=raw_text)
                    cleaned[c] = max(0.0, val)
                total = sum(cleaned.values())
                if total <= 0.0:
                    raise LLMOutputParseError("All weights are zero or negative", raw_text=raw_text)
                parsed["weights"] = {c: v / total for c, v in cleaned.items()}
                return parsed, raw_text, usage_dict
            except LLMOutputParseError as exc:
                last_exc = exc
        raise last_exc  # type: ignore[misc]


CLASSIFICATION_SYSTEM_PROMPT = """You = agent reasoner.

Decide 2 things:
1. Category from list.
2. 1 strategy from menu.

DO NOT RANK. Output JSON only. No invented categories.

Categories (pick 1):
{categories}

Strategies (pick 1):
- "weighted_sum": Linear. Good when no sharp trade-offs.
- "topsis": Geometric distance to ideal. Good for well-rounded candidates.
- "skyline_then_topsis": Pareto filter -> TOPSIS. Good for large pools to drop dominated candidates first.

Output strictly JSON:
{{
  "category": "<category_name>",
  "strategy": "<strategy_name>",
  "justification": "<reason>"
}}
"""


class ClassificationReasoner:
    def decide(
        self,
        backend: LLMBackend,
        task_description: str,
        perception: PoolPerception,
        attribute_cols: Sequence[str],
        memory_digest: str = "",
        tool_menu: Sequence[str] = DEFAULT_TOOL_MENU,
    ) -> Tuple[dict, str, dict]:
        categories = "\n".join(f"- {k}" for k in TASK_LOOKUP_TABLE.keys())
        system_prompt = _sync_tool_menu_prompt(
            CLASSIFICATION_SYSTEM_PROMPT.format(categories=categories),
            tool_menu,
        )
        memory_section = f"Past valid JSON examples:\n{memory_digest}\n\n" if memory_digest.strip() else ""
        user_prompt = USER_PROMPT_TEMPLATE.format(
            task_description=task_description,
            perception_text=perception.to_prompt_text(),
            memory_digest_section=memory_section,
        )
        json_schema = {
            "type": "object",
            "properties": {
                "category": {"type": "string"},
                "strategy": {"type": "string"},
                "justification": {"type": "string"},
            },
            "required": ["category", "strategy", "justification"],
        }
        raw_text, usage_dict = backend.complete(system_prompt, user_prompt, json_schema=json_schema)
        parsed = parse_llm_json(raw_text)
        category = parsed.get("category", "")
        weights = get_lookup_weights(category, fallback="global")
        final_dict = {
            "weights": weights,
            "strategy": parsed.get("strategy", ""),
            "justification": parsed.get("justification", ""),
            "category": category,
        }
        return final_dict, raw_text, usage_dict


class SQLiteCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        conn = sqlite3.connect(self.path)
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, val TEXT)")
        finally:
            conn.close()

    def get(self, key: str) -> Optional[dict]:
        with self._lock:
            conn = sqlite3.connect(self.path)
            try:
                row = conn.execute("SELECT val FROM cache WHERE key = ?", (key,)).fetchone()
                return json.loads(row[0]) if row else None
            finally:
                conn.close()

    def set(self, key: str, val: dict) -> None:
        with self._lock:
            conn = sqlite3.connect(self.path)
            try:
                conn.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, json.dumps(val)))
                conn.commit()
            finally:
                conn.close()


class AgentController:
    """Tier 2 LLM Agent Controller (Perceive -> Reason -> Act -> Remember)."""

    def __init__(
        self,
        backend: LLMBackend,
        attribute_cols: Sequence[str],
        memory_path: Path | str,
        tool_menu: Sequence[str] = DEFAULT_TOOL_MENU,
        k_memory: int = 3,
        reasoning_strategy: Optional[ReasoningStrategy] = None,
    ):
        self.backend = backend
        self.attribute_cols = list(attribute_cols)
        self.memory = MemoryStore(memory_path)
        self.tool_menu = tuple(tool_menu)
        self.k_memory = k_memory
        self.reasoning_strategy = reasoning_strategy or DirectWeightReasoner()
        self._cache_path = Path(memory_path).parent / "llm_cache.db"
        self._cache_lock = threading.Lock()
        self._llm_cache: Optional[SQLiteCache] = None

    def _get_cache(self) -> SQLiteCache:
        with self._cache_lock:
            if self._llm_cache is None:
                self._llm_cache = SQLiteCache(self._cache_path)
            return self._llm_cache

    def decide(
        self,
        task_description: str,
        candidate_pool: CandidatePool,
        strategy_override: Optional[str] = None,
        use_memory: bool = True,
        use_cache: bool = True,
        tier1_proposal: Optional[Tuple[str, float]] = None,
    ) -> AgentDecision:
        perception = summarize_pool(candidate_pool)
        digest = ""
        if use_memory:
            neighbors = self.memory.nearest(perception.to_vector(), k=self.k_memory, query_task=task_description)
            digest = format_digest(neighbors)

        t0 = time.perf_counter()
        api_calls = 0
        prompt_tokens = 0
        completion_tokens = 0
        overhead_s = 0.0
        cache_key = json.dumps((task_description, perception.to_prompt_text(), digest))

        cache = self._get_cache() if use_cache else None
        cached_result = cache.get(cache_key) if cache is not None else None
        if cached_result is not None:
            parsed, raw_text, usage_dict = (
                cached_result["parsed"],
                cached_result["raw_text"],
                cached_result["usage_dict"],
            )
            prompt_tokens = usage_dict.get("prompt_tokens", 0)
            completion_tokens = usage_dict.get("completion_tokens", 0)
        else:
            try:
                if tier1_proposal is not None and isinstance(self.reasoning_strategy, DirectWeightReasoner):
                    parsed, raw_text, usage_dict = self.reasoning_strategy.decide(
                        self.backend,
                        task_description,
                        perception,
                        self.attribute_cols,
                        digest,
                        self.tool_menu,
                        tier1_proposal=tier1_proposal,
                    )
                else:
                    parsed, raw_text, usage_dict = self.reasoning_strategy.decide(
                        self.backend, task_description, perception, self.attribute_cols, digest, self.tool_menu
                    )
                api_calls = 1
                overhead_s = float(getattr(self.backend, "last_overhead_seconds", 0.0))
                prompt_tokens = usage_dict.get("prompt_tokens", 0)
                completion_tokens = usage_dict.get("completion_tokens", 0)
                if cache is not None:
                    cache.set(cache_key, {"parsed": parsed, "raw_text": raw_text, "usage_dict": usage_dict})
            except LLMOutputParseError as e:
                parsed, raw_text = None, e.raw_text
                api_calls = 1
                overhead_s = float(getattr(self.backend, "last_overhead_seconds", 0.0))
                if cache is not None:
                    cache.set(
                        cache_key,
                        {"parsed": None, "raw_text": raw_text, "usage_dict": {"prompt_tokens": 0, "completion_tokens": 0}},
                    )
        latency = max(0.0, (time.perf_counter() - t0) - overhead_s)

        validated: ValidationResult = validate_agent_output(
            parsed, task_description, self.attribute_cols, self.tool_menu
        )
        effective_strategy = strategy_override or validated.strategy
        ranking = score_pool(candidate_pool, validated.weights, effective_strategy)

        record = make_record(
            task_description=task_description,
            perception_vector=perception.to_vector(),
            weights=validated.weights,
            strategy=validated.strategy,
            justification=validated.justification,
            fallback_triggered=validated.fallback_triggered,
            fallback_reason=validated.fallback_reason,
        )
        if use_memory:
            self.memory.append(record)

        return AgentDecision(
            record_id=record.record_id,
            task_description=task_description,
            perception=perception,
            weights=validated.weights,
            strategy=effective_strategy,
            justification=validated.justification,
            fallback_triggered=validated.fallback_triggered,
            fallback_reason=validated.fallback_reason,
            ranking=ranking,
            latency_seconds=latency,
            api_calls=api_calls,
            raw_llm_text=raw_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


@dataclass(frozen=True)
class CachedTier2Response:
    weights: Dict[str, float]
    strategy: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    fallback_triggered: bool
    cache_hit: bool


class Tier2LLMCache:
    def __init__(self, cache_path: Path | str = "results/cache/tier2_llm_cache.jsonl") -> None:
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: Dict[Tuple[str, str, str, str, str, float], Dict[str, Any]] = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = (
                    str(rec["provider"]),
                    str(rec["model"]),
                    str(rec["reasoner_mode"]),
                    str(rec["schema_hash"]),
                    str(rec["task_description"]),
                    round(float(rec["temperature"]), 4),
                )
                self._entries[key] = rec

    def predict(
        self,
        agent_ctrl: AgentController,
        task_description: str,
        candidate_pool: CandidatePool,
        provider: str,
        model: str,
        reasoner_mode: str,
        s_hash: str,
        temperature: float,
        strategy_override: Optional[str] = "weighted_sum",
        tier1_proposal: Optional[Tuple[str, float]] = None,
    ) -> CachedTier2Response:
        temp_key = round(float(temperature), 4)
        prop_tag = f"{tier1_proposal[0]}:{tier1_proposal[1]:.3f}" if tier1_proposal else ""
        key = (provider, model, f"{reasoner_mode}:{prop_tag}", s_hash, task_description, temp_key)
        cached = self._entries.get(key)
        if cached is not None:
            return CachedTier2Response(
                weights=dict(cached["weights"]),
                strategy=str(cached["strategy"]),
                latency_ms=float(cached["latency_ms"]),
                input_tokens=int(cached["input_tokens"]),
                output_tokens=int(cached["output_tokens"]),
                fallback_triggered=bool(cached.get("fallback_triggered", False)),
                cache_hit=True,
            )

        dec = agent_ctrl.decide(
            task_description,
            candidate_pool,
            strategy_override=strategy_override,
            use_memory=False,
            use_cache=False,
            tier1_proposal=tier1_proposal,
        )
        latency_ms = float(dec.latency_seconds * 1000.0)
        rec = {
            "provider": provider,
            "model": model,
            "reasoner_mode": f"{reasoner_mode}:{prop_tag}",
            "schema_hash": s_hash,
            "task_description": task_description,
            "temperature": temp_key,
            "weights": dict(dec.weights),
            "strategy": dec.strategy,
            "latency_ms": latency_ms,
            "input_tokens": int(dec.prompt_tokens),
            "output_tokens": int(dec.completion_tokens),
            "fallback_triggered": bool(dec.fallback_triggered),
        }
        self._entries[key] = rec
        with self.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        return CachedTier2Response(
            weights=dict(dec.weights),
            strategy=dec.strategy,
            latency_ms=latency_ms,
            input_tokens=int(dec.prompt_tokens),
            output_tokens=int(dec.completion_tokens),
            fallback_triggered=bool(dec.fallback_triggered),
            cache_hit=False,
        )
