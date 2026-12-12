"""Regenerate every result file and the README, in dependency order.

Usage: python scripts/run_all.py
"""

import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "describe_datasets.py",
    "benchmark_risksets.py",
    "convergence.py",
    "experiment_cv.py",
    "experiment_bootstrap.py",
    "synthetic_recovery.py",
    "ph_checks.py",
    "stability_selection.py",
    "benchmark_fit.py",
    "build_readme.py",
]

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for script in SCRIPTS:
        print(f"=== {script}", flush=True)
        subprocess.run([sys.executable, str(here / script)], check=True)
