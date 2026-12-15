#!/usr/bin/env python3
"""Local `< 0.5s` CPU grader for Front A (`Compose Hub3 Q23..25 + V1b Retain`, `Arms C1a, C1b, C2, C3`).
Reuses `grade_dual_four_mate_and_hub3.py` directly on `records/development/2026-12-14-compose-hub3-q23to25-and-v1b-retain`.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DUAL_GRADER = ROOT / "records/development/2026-12-14-dual-four-mate-and-hub3/grade_dual_four_mate_and_hub3.py"


def main() -> None:
    if (HERE / "compose_solve_summary.json").exists() and not (HERE / "solve_summary.json").exists():
        shutil.copy2(HERE / "compose_solve_summary.json", HERE / "solve_summary.json")
    subprocess.run([sys.executable, str(DUAL_GRADER), "--dir", str(HERE)], check=True)
    if (HERE / "dual_four_mate_and_hub3_graded_summary.json").exists():
        shutil.copy2(
            HERE / "dual_four_mate_and_hub3_graded_summary.json",
            HERE / "compose_hub3_and_v1b_retain_graded_summary.json",
        )


if __name__ == "__main__":
    main()
