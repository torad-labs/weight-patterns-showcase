#!/usr/bin/env python3
"""Export static JSON prompt manifests (`cross90_cases.json` & `ord30_cases.json`) for remote CloudRift 5090 eval."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))
sys.path.insert(0, str(ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"))
sys.path.insert(0, str(ROOT / "records/development/2026-12-02-stage4-crossdomain-primitive-organization"))
sys.path.insert(0, str(ROOT / "records/development/2026-12-12-joint-deliberation-and-proposal"))

from step3a_v3_bystander_panel import build_bystander_48_panel
from stage4c_part2_nonceiling_probe import build_nonceiling_suite
from carbon_test5_round3a_counterexamples_and_scope import build_prospective_conditional_30_panel
from carbon_test6_fisher_star_69core import P2_DIR

OUT = Path(__file__).resolve().parent
ORD_CASES = ROOT / "studies/04-round-2-overlap/runs/d2-path/ordinary/cases.json"
GEN_CASES = ROOT / "records/development/2026-11-24-cont5-fresh-transfer-eval/eval-22-cases.json"


def main() -> None:
    sym_h1 = [c for c in build_bystander_48_panel() if c["half"] == 1]
    p2_panel = json.loads((P2_DIR / "protocol.json").read_text())["panel"]
    dna_arith = [
        c for c in build_nonceiling_suite()
        if c["domain"] in ("antiparallel_dna_indel_frame", "nonframe_3digit_alternating_arith")
    ]
    cond_30 = build_prospective_conditional_30_panel()

    cross90: list[dict] = []
    for c in sym_h1:
        cross90.append({"id": f"sym__{c['id']}", "prompt": c["prompt"], "max_tokens": 1536})
    for e in p2_panel:
        cross90.append({"id": f"p2__{e['config']['id']}", "prompt": e["arms"]["base"]["prompt"], "max_tokens": 1792})
    for c in dna_arith:
        cross90.append({"id": f"da__{c['id']}", "prompt": c["prompt"], "max_tokens": 1408})
    for c in cond_30:
        cross90.append({"id": f"c30__{c['id']}", "prompt": c["prompt"], "max_tokens": 1024})
    assert len(cross90) == 90

    ord_raw = json.loads(ORD_CASES.read_text())
    gen_raw = [c for c in json.loads(GEN_CASES.read_text()) if c["id"].startswith("gen-")]
    ord30: list[dict] = []
    for c in gen_raw:
        ord30.append({
            "id": c["id"],
            "group": "general-capability",
            "prompt": c["prompt"],
            "max_tokens": int(c["max_tokens"]),
            "expected": None,
        })
    for c in ord_raw:
        ord30.append({
            "id": c["id"],
            "group": c["group"],
            "prompt": c["prompt"],
            "max_tokens": int(c["max_tokens"]),
            "expected": c.get("expected"),
        })
    assert len(ord30) == 30

    (OUT / "cross90_cases.json").write_text(json.dumps(cross90, indent=1) + "\n")
    (OUT / "ord30_cases.json").write_text(json.dumps(ord30, indent=1) + "\n")
    print(f"Exported cross90_cases.json ({len(cross90)}) and ord30_cases.json ({len(ord30)}) to {OUT}")


if __name__ == "__main__":
    main()
