#!/usr/bin/env python3
"""Local text-only grader for the 5 Surgical Unblocking & Capability-Routing Arms
produced by `xray_capability_blockage.py` on CloudRift RTX 5090 (< 0.5s CPU, zero GPU)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))
sys.path.insert(0, str(ROOT / "records/development/2026-11-28-token-dependence-audit"))
sys.path.insert(0, str(ROOT / "records/development/2026-12-02-stage1b-relational-and-ple-ablation"))
sys.path.insert(0, str(ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"))
sys.path.insert(0, str(ROOT / "records/development/2026-12-02-stage4-crossdomain-primitive-organization"))
sys.path.insert(0, str(ROOT / "records/development/2026-12-12-stage5-io-separation-and-invocation"))
sys.path.insert(0, str(ROOT / "records/development/2026-12-12-joint-deliberation-and-proposal"))
sys.path.insert(0, str(ROOT / "records/development/2026-12-13-track1c-v5-floored-ridge-eval"))

from pipeline.weight_edit.a2 import save
from step3a_v3_bystander_panel import build_bystander_48_panel
from stage4c_part2_nonceiling_probe import build_nonceiling_suite
from carbon_test5_round3a_counterexamples_and_scope import build_prospective_conditional_30_panel
from carbon_test6_fisher_star_69core import P2_DIR, STAGE3_DIR, STAGE4_DIR
from grade_and_merge_track1c_v5 import grade_one_cross90_arm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--xray-dir",
        default=str(ROOT / "records/development/2026-12-13-capability-signal-blockage-xray"),
    )
    args = ap.parse_args()
    xdir = Path(args.xray_dir).resolve()

    xray = json.loads((xdir / "xray_blockage_results.json").read_text())
    c90_raw = json.loads((xdir / "xray_cross90_responses.json").read_text())

    sym_panel = build_bystander_48_panel()
    sym_h1_cases = [c for c in sym_panel if c["half"] == 1]
    p2_panel = json.loads((P2_DIR / "protocol.json").read_text())["panel"]
    part2_all = build_nonceiling_suite()
    dna_arith_cases = [
        c for c in part2_all if c["domain"] in ("antiparallel_dna_indel_frame", "nonframe_3digit_alternating_arith")
    ]
    cond_30_cases = build_prospective_conditional_30_panel()

    s48_stock = json.loads((STAGE3_DIR / "step3b_stock_48.json").read_text())["records"]
    arch_sym_task = {str(r["id"]) for r in s48_stock if int(r["half"]) == 1 and bool(r["scores"]["task_exact"])}
    arch_sym_op = {str(r["id"]) for r in s48_stock if int(r["half"]) == 1 and bool(r["scores"]["op_ok"])}
    s4b = json.loads((STAGE4_DIR / "stage4b_zone_isolation_results.json").read_text())
    arch_p2_ids = {str(p["id"]) for p in s4b["stock"]["physics_p2_1792"]["problems"] if bool(p["exact"])}
    s4c = json.loads((STAGE4_DIR / "stage4c_part2_nonceiling_results.json").read_text())
    arch_arith_ids = {
        str(c["id"]) for c in s4c["stock"]["per_case"]
        if c["domain"] == "nonframe_3digit_alternating_arith" and bool(c["exact"])
    }
    arch_dna_ids = {
        str(c["id"]) for c in s4c["stock"]["per_case"]
        if c["domain"] == "antiparallel_dna_indel_frame" and bool(c["exact"])
    }

    st_arm = c90_raw["samecard_stock"]
    st_graded = grade_one_cross90_arm(
        st_arm["cases"],
        sym_h1_cases, p2_panel, dna_arith_cases, cond_30_cases,
        arch_sym_task, arch_sym_op, arch_p2_ids, arch_arith_ids, arch_dna_ids, arch_p2_ids,
    )
    sc_sym_task = {r["id"] for r in st_graded["symbolic_unseen_half1"]["per_case_24"] if r["task_exact"]}
    sc_sym_op = {r["id"] for r in st_graded["symbolic_unseen_half1"]["per_case_24"] if r["op_ok"]}
    sc_p2_ids = (
        set(st_graded["physics_p2_dollar_safe_audit"]["kept_ids"])
        | set(st_graded["physics_p2_dollar_safe_audit"]["new_ids"])
    )
    sc_arith_ids = {
        r["id"] for r in st_graded["dna_and_arith"]["per_case"]
        if r["domain"] == "nonframe_3digit_alternating_arith" and r["exact"]
    }
    sc_dna_ids = {
        r["id"] for r in st_graded["dna_and_arith"]["per_case"]
        if r["domain"] == "antiparallel_dna_indel_frame" and r["exact"]
    }

    graded_arms: dict[str, Any] = {
        "samecard_stock": st_graded,
    }
    for arm_name, arm_payload in c90_raw.items():
        if arm_name == "samecard_stock":
            continue
        g = grade_one_cross90_arm(
            arm_payload["cases"],
            sym_h1_cases, p2_panel, dna_arith_cases, cond_30_cases,
            sc_sym_task, sc_sym_op, sc_p2_ids, sc_arith_ids, sc_dna_ids, arch_p2_ids,
        )
        graded_arms[arm_name] = {
            "clean60_unseen_h1": xray["counterfactual_clean60_unseen_h1"].get(arm_name, {}).get("clean60_unseen_h1"),
            **g,
        }

    xray["graded_120_panel_arms"] = graded_arms
    save(xdir / "xray_graded_summary.json", xray)

    print("=== GRADED 5-ARM CAPABILITY-SIGNAL & UNBLOCKING SUMMARY ===")
    for arm_name, g in graded_arms.items():
        c60 = (g.get("clean60_unseen_h1") or {}).get("exact", "7 (stock)")
        c60_sub = (g.get("clean60_unseen_h1") or {}).get("sub_err", "-")
        c60_clb = (g.get("clean60_unseen_h1") or {}).get("climb_add", "-")
        c60_ke = (g.get("clean60_unseen_h1") or {}).get("ke_corrupt", "-")
        p2 = g["physics_p2_dollar_safe_audit"]
        p2r = g["physics_p2_1792"]
        dna = g["dna_and_arith"]["by_domain"]["antiparallel_dna_indel_frame"]["exact"]
        ar = g["dna_and_arith"]["by_domain"]["nonframe_3digit_alternating_arith"]["exact"]
        sym = g["symbolic_unseen_half1"]
        cond = g["conditional_30"]["total_full_exact_of_30"]
        print(
            f"  {arm_name:48s} | Clean60-H1={c60}/30 (sub={c60_sub}, clb={c60_clb}, ke={c60_ke}) | "
            f"P2={p2['dollar_safe_exact_of_16']}/16 {p2['dollar_safe_by_tier']} (sub={p2r['sub_err']}, clb={p2r['climb_add']}, req={p2r['req_err']}) | "
            f"DNA={dna}/10 | Arith={ar}/10 | SymH1={sym['task_exact']}/24 (op={sym['M_op_ok']}/24) | Cond={cond}/30"
        )


if __name__ == "__main__":
    main()
