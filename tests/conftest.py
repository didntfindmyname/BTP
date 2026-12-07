from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cascade_qos.data.preprocessing import normalize_benefit_oriented  # noqa: E402
from cascade_qos.data.qws import generate_synthetic_qws  # noqa: E402
from cascade_qos.types import QWS_ATTRIBUTE_COLUMNS  # noqa: E402


@pytest.fixture
def small_2attr_pool() -> pd.DataFrame:
    return pd.DataFrame(
        {"attr1": [0.8, 0.4, 0.6, 0.3], "attr2": [0.2, 0.9, 0.5, 0.3]},
        index=["A", "B", "C", "D"],
    )


@pytest.fixture
def synthetic_qws_raw() -> pd.DataFrame:
    return generate_synthetic_qws(n=200, seed=123)


@pytest.fixture
def synthetic_qws_normalized(synthetic_qws_raw) -> pd.DataFrame:
    return normalize_benefit_oriented(synthetic_qws_raw, QWS_ATTRIBUTE_COLUMNS)


@pytest.fixture
def real_qws_path() -> Path:
    return PROJECT_ROOT / "data" / "raw" / "qws" / "QWS_Dataset_v2.txt"
