# Cascade-QoS

`cascade-qos` is a three-tier, intent-decoupled cascading framework for QoS-aware cloud and web-service selection. It separates natural-language intent inference (mapping workload descriptions to normalized QoS weight vectors) from deterministic multi-criteria decision-making (MCDM) over live candidate pools.

## Quick Start

1. **Prerequisites:** Python `>= 3.13` (see [pyproject.toml](pyproject.toml)).
2. **Install dependencies:**
   ```bash
   uv sync
   # or: pip install -e .
   ```
3. **Configure API keys:**
   ```bash
   cp .env.example .env
   ```
   Fill in `GEMINI_API_KEY`, `GROQ_API_KEY`, or other provider keys needed for Tier 1/Tier 2 LLM calls. Local Tier 0 embeddings (`all-MiniLM-L6-v2`) and offline artifact generation require no API keys.
4. **Run the test suite:**
   ```bash
   pytest -q
   ```

## Commands

| Command | Purpose |
|---------|---------|
| `pytest -q` | Run unit and evaluation tests (`tests/`) |
| `python experiments/prepare_data.py` | Download and normalize Cloud IaaS (`instances.vantage.sh`) and WS-DREAM 2 datasets |
| `python experiments/run_stage1_diagnostics.py` | Evaluate local embedding and MCDM gate baselines (Stage 1) |
| `python experiments/run_stage2_decision_only.py` | Evaluate standalone Tier 1 `gemini-decision-1` (Stage 2) |
| `python experiments/run_stage3_indexer_decision.py` | Evaluate Tier 0 + Tier 1 with un-gated write-back (Stage 3) |
| `python experiments/run_stage4_tuning.py` | Fit isotonic calibration and lock CRC thresholds on the 10 calibration pools |
| `python experiments/run_stage4_cascade_test.py` | Run held-out 20-pool test, paraphrase stream, and WS-DREAM 2 drift evaluation |
| `python -m cascade_qos.analysis.stage_figures` | Regenerate Stage 1-4 and paper figures and LaTeX tables from `results/runs/` |

All experiment scripts accept `--config path/to/config.yaml` (default: [config.yaml](config.yaml)).

## Project Layout

```text
.
├── config.yaml                 # Default cascade, LLM, rate-limit, and evaluation settings
├── pyproject.toml              # Package metadata (cascade-qos 0.2.0) and pytest config
├── src/cascade_qos/
│   ├── config.py               # YAML config dataclasses and loader
│   ├── types.py                # CandidatePool, CascadeDecision, and domain attribute constants
│   ├── data/                   # Real Cloud IaaS, WS-DREAM 2, QWS loaders and task definitions
│   ├── tiers/                  # Tier 0 SemanticIndex, Tier 1 classifiers, Tier 2 ConvexBlender, validator
│   ├── mcdm/                   # weighted_sum, topsis, skyline (Numba-accelerated), and dispatcher
│   ├── eval/                   # Metrics (regret, NDCG@k, ECE, Brier, bootstrap CI) and protocols
│   └── analysis/               # Publication figures (figures.py, stage_figures.py) and LaTeX tables
├── experiments/                # Stage 1-4 runners, data preparation, and sweeps
├── tests/                      # Unit, data, MCDM, tier, and eval tests
├── results/
│   ├── runs/                   # Per-query CSVs, locked calibration JSONs, summaries
│   ├── tables/paper/           # CSV, LaTeX tables, and Wilcoxon significance JSON
│   └── figures/paper/          # Generated 300 DPI PNG/PDF paper figures
└── btp/                        # Overleaf-synced LaTeX manuscript (main.tex) and assets
```

## Locked Stage 4 Parameters

Calibration on the 10 Cloud IaaS calibration pools (`seed=7000..7009`) locks the following parameters in [stage4_locked_params.json](results/runs/stage4_locked_params.json):

- Tier 0 cosine similarity threshold (`tau_t0_star`): `0.85`
- Tier 1 serving escalation threshold (`tau_t1_star`): `0.60`
- Tier 1 cache write-back gate (`tau_write_star`): `0.70` (enforcing the Conformal Risk Control lower bound `tau_write_crc_alpha_001 = 0.595` at `alpha = 0.01`)
- Tier 2 write-back (`allow_tier2_write_back`): `false`

All held-out datasets and exported run logs enforce `is_synthetic_data=False`.

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the request flow, module boundaries, design rationale, and Architecture Decision Records (ADRs).
