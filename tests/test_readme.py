"""The README is generated from results/; it must match what the builder writes."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_matches_results():
    script = ROOT / "scripts" / "build_readme.py"
    completed = subprocess.run([sys.executable, str(script), "--check"], check=False)
    assert completed.returncode == 0, "README.md is stale: run python scripts/build_readme.py"
