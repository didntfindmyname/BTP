from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_exp(script_name: str, *args: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(PROJECT_ROOT / "experiments" / script_name), *args]
    return subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)


def test_experiments_dry_run_smoke(tmp_path):
    stable_csv = tmp_path / "runs" / "stable_dry.csv"
    drift_csv = tmp_path / "runs" / "drift_dry.csv"
    sweep_csv = tmp_path / "tables" / "cost_quality_curve.csv"
    stab_csv = tmp_path / "tables" / "stability_check.csv"

    r1 = _run_exp("run_stable.py", "--dry-run", "--n-pools", "2", "--output-csv", str(stable_csv))
    assert r1.returncode == 0, r1.stderr
    assert stable_csv.exists()

    r2 = _run_exp("run_sweep.py", "--dry-run", "--n-pools", "2", "--output-csv", str(sweep_csv))
    assert r2.returncode == 0, r2.stderr
    assert sweep_csv.exists()

    r3 = _run_exp("run_drift.py", "--dry-run", "--n-trials", "1", "--profile", "sudden", "--output-csv", str(drift_csv))
    assert r3.returncode == 0, r3.stderr
    assert drift_csv.exists()

    r4 = _run_exp("run_stability.py", "--dry-run", "--n-repeats", "2", "--n-tasks", "2", "--output-csv", str(stab_csv))
    assert r4.returncode == 0, r4.stderr
    assert stab_csv.exists()

    r5 = _run_exp("run_stress_tests.py", "--dry-run", "--output-dir", str(tmp_path / "runs"))
    assert r5.returncode == 0, r5.stderr

    r6 = _run_exp("build_artifacts.py", "--allow-synthetic")
    assert r6.returncode == 0, r6.stderr
