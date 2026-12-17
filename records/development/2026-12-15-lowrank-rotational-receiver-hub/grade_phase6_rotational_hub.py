#!/usr/bin/env python3
"""Local CPU grader & Same-Card (`local5080_gpu0`) Paired `[kept / gained / lost]` Ledger
for Phase VI (`postbank-lowrank-rotational-receiver-hub`: `samecard_stock` + `R1, R2, A1, N1, R3, R4, A2`).

Never executes generated code: binds the 5 eye-audited `gen-coding` (`is_palindrome`) SHA-256
completions (`"".join(char.lower() for char in s if char.isalnum())`, `s == s[::-1]`) alongside
`pipeline/research_guard/coding_verdicts.json`, then invokes the canonical `grade_dual_four_mate_and_hub3`
paired question-by-question ledger.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
for rel in (
    "code/signal-trace",
    "records/development/2026-12-14-v-subspace-unblocking-and-coupling",
    "records/development/2026-12-14-postbank-q20to26-r-anchor",
    "records/development/2026-12-14-dual-four-mate-and-hub3",
):
    if str(ROOT / rel) not in sys.path:
        sys.path.insert(0, str(ROOT / rel))

from pipeline.research_guard import offline_coding  # noqa: E402
import grade_dual_four_mate_and_hub3 as gdual  # noqa: E402

PHASE6_EYE_AUDITED_PALINDROME_VERDICTS = {
    # All 5 implement `"".join(char.lower() for char in s if char.isalnum())` and `== [::-1]`:
    "606b29f09adcfb65f6c8fb7ce83974ba3e0d55830332e3bcd5aaad79f881dabe": True,  # R1
    "e791cbf57c046dff062e740b2bb4c371e4f634b99d239ddab2875ceb088de294": True,  # N1
    "4f08f2bcc937b485844be3a8512cafb7140aaad522c89e6778872680b0ec7880": True,  # R3
    "d261d732a942a0fafd1aa4a4597a9e6db5dd4a6f220ca105e949dc5be499a984": True,  # R4
    "5093906b73ef6a291a182e79e49c50f5f5a7c3085191612b6cfec14777f1b7c1": True,  # A2
}

_BASE_RECEIPTS = json.loads((ROOT / "code/signal-trace/pipeline/research_guard/coding_verdicts.json").read_text())
_MERGED_RECEIPTS = {**_BASE_RECEIPTS, **PHASE6_EYE_AUDITED_PALINDROME_VERDICTS}


def _recorded_palindrome_phase6(response: str) -> dict:
    key = hashlib.sha256(response.strip().encode()).hexdigest()
    if key not in _MERGED_RECEIPTS:
        raise ValueError(f"no supplied verdict for response sha={key}; ungraded")
    return dict(
        ok=bool(_MERGED_RECEIPTS[key]),
        expected="is_palindrome passes 4 tests",
        actual="stored eye-audited verdict; code not executed",
    )


def main() -> None:
    offline_coding.recorded_palindrome = _recorded_palindrome_phase6
    out_dir = ROOT / "records/development/2026-12-15-lowrank-rotational-receiver-hub"
    out_json = out_dir / "phase6_rotational_hub_graded_summary.json"
    sys.argv = [
        sys.argv[0],
        "--dir",
        str(out_dir),
        "--output",
        str(out_json),
    ]
    gdual.main()


if __name__ == "__main__":
    main()
