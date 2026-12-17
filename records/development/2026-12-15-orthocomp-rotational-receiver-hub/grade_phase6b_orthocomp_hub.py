#!/usr/bin/env python3
"""Local CPU grader & Same-Card Paired `[kept / gained / lost]` Ledger for Phase VI-B
(`postbank-orthocomp-rotational-receiver-hub`: `samecard_stock` + `R1, R1b, A1b, R3, R5a, R5b, R6`).

Never executes generated code: binds eye-audited `gen-coding` (`is_palindrome`) SHA-256
completions alongside `pipeline/research_guard/coding_verdicts.json`, then invokes
`grade_dual_four_mate_and_hub3` paired question-by-question grading.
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
    "records/development/2026-12-14-dual-four-mate-and_hub3"
    if False
    else "records/development/2026-12-14-dual-four-mate-and-hub3",
):
    if str(ROOT / rel) not in sys.path:
        sys.path.insert(0, str(ROOT / rel))

from pipeline.research_guard import offline_coding  # noqa: E402
import grade_dual_four_mate_and_hub3 as gdual  # noqa: E402

EYE_AUDITED_PALINDROME_VERDICTS: dict[str, bool] = {
    "606b29f09adcfb65f6c8fb7ce83974ba3e0d55830332e3bcd5aaad79f881dabe": True,
    "e791cbf57c046dff062e740b2bb4c371e4f634b99d239ddab2875ceb088de294": True,
    "4f08f2bcc937b485844be3a8512cafb7140aaad522c89e6778872680b0ec7880": True,
    "d261d732a942a0fafd1aa4a4597a9e6db5dd4a6f220ca105e949dc5be499a984": True,
    "5093906b73ef6a291a182e79e49c50f5f5a7c3085191612b6cfec14777f1b7c1": True,
    "3589f49b368b3d34223ffffe863f63dec91f191ab11009318456ee3d052b592b": True,
    "c94ad3a68344bb84d32ad252b6a297e19b2afe1e7af5eb6e05ee0db4581186e5": True,
}

_BASE_RECEIPTS = json.loads((ROOT / "code/signal-trace/pipeline/research_guard/coding_verdicts.json").read_text())
_MERGED_RECEIPTS = {**_BASE_RECEIPTS, **EYE_AUDITED_PALINDROME_VERDICTS}


def _recorded_palindrome_phase6b(response: str) -> dict:
    key = hashlib.sha256(response.strip().encode()).hexdigest()
    if key not in _MERGED_RECEIPTS:
        raise ValueError(f"no supplied verdict for response sha={key}; eye-audit before adding")
    return dict(
        ok=bool(_MERGED_RECEIPTS[key]),
        expected="is_palindrome passes 4 tests",
        actual="stored eye-audited verdict; code not executed",
    )


def main() -> None:
    offline_coding.recorded_palindrome = _recorded_palindrome_phase6b
    out_dir = ROOT / "records/development/2026-12-15-orthocomp-rotational-receiver-hub"
    out_json = out_dir / "phase6b_orthocomp_hub_graded_summary.json"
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
