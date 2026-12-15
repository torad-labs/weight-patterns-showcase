#!/usr/bin/env python3
"""Local CPU grader & Question-by-Question (`kept / gained / lost`) Paired Ledger
for the 150-prompt Post-Bank `Q20..26` & Section-4 `R`-Anchor Factorial (`< 0.5s` CPU, zero GPU)."""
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
sys.path.insert(0, str(ROOT / "records/development/2026-12-14-v-subspace-unblocking-and-coupling"))

from pipeline.weight_edit.a2 import save  # noqa: E402
from step3a_v3_bystander_panel import build_bystander_48_panel  # noqa: E402
from stage4c_part2_nonceiling_probe import build_nonceiling_suite  # noqa: E402
from carbon_test5_round3a_counterexamples_and_scope import build_prospective_conditional_30_panel  # noqa: E402
from carbon_test6_fisher_star_69core import P2_DIR, STAGE3_DIR, STAGE4_DIR  # noqa: E402
from grade_and_merge_track1c_v5 import grade_one_cross90_arm  # noqa: E402
from grade_v_subspace_arms import ORD30_CASES_JSON, grade_ord30_arm  # noqa: E402

NOUN_PAIRS = [
    ("p2a-01-m2-v6-d2-q15-h3", "p2b-01-cart-m2-v6-d2-q15-h3"),
    ("p2a-03-m3-v6-d2-q14-h3", "p2b-02-sled-m3-v6-d2-q14-h3"),
    ("p2a-06-m4-v8-d3-q24-h4", "p2b-03-cart-m4-v8-d3-q24-h4"),
    ("p2a-08-m5-v8-d3-q21-h4", "p2b-04-sled-m5-v8-d3-q21-h4"),
]


def _kgl(base_set: set[str], cand_set: set[str]) -> dict[str, Any]:
    return dict(
        base=len(base_set),
        cand=len(cand_set),
        kept=len(base_set & cand_set),
        gained=len(cand_set - base_set),
        lost=len(base_set - cand_set),
        gained_ids=sorted(cand_set - base_set),
        lost_ids=sorted(base_set - cand_set),
    )


def _extract_sets(arm_g: dict[str, Any]) -> dict[str, set[str]]:
    c60_cases = arm_g["clean60_unseen_h1"]["per_case"]
    w_cases = [r for r in c60_cases if not r["cohort_correct"]]
    p2_aud = arm_g["physics_p2_dollar_safe_audit"]
    p2_solved = set(p2_aud["kept_ids"]) | set(p2_aud["new_ids"])
    sym_rows = arm_g["symbolic_unseen_half1"]["per_case_24"]
    dna_ar_rows = arm_g["dna_and_arith"]["per_case"]
    return dict(
        c60_exact={r["id"] for r in c60_cases if r["grade"]["complete_ok"]},
        c60_avail={r["id"] for r in c60_cases if r["grade"]["avail_ok"]},
        c60_req={r["id"] for r in c60_cases if r["grade"]["req_ok"]},
        c60_sub_err={r["id"] for r in c60_cases if r["grade"]["sub_err"]},
        c60_req_dpr={r["id"] for r in c60_cases if r["grade"]["req_drop_plus_rise"]},
        w15_exact={r["id"] for r in w_cases if r["grade"]["complete_ok"]},
        w15_avail={r["id"] for r in w_cases if r["grade"]["avail_ok"]},
        w15_req={r["id"] for r in w_cases if r["grade"]["req_ok"]},
        w15_sub_err={r["id"] for r in w_cases if r["grade"]["sub_err"]},
        w15_req_dpr={r["id"] for r in w_cases if r["grade"]["req_drop_plus_rise"]},
        p2_exact=p2_solved,
        noun_pairs_both={f"{a}+{b}" for a, b in NOUN_PAIRS if a in p2_solved and b in p2_solved},
        dna_exact={r["id"] for r in dna_ar_rows if r["domain"] == "antiparallel_dna_indel_frame" and r["exact"]},
        arith_exact={r["id"] for r in dna_ar_rows if r["domain"] == "nonframe_3digit_alternating_arith" and r["exact"]},
        sym_task={r["id"] for r in sym_rows if r["task_exact"]},
        sym_op={r["id"] for r in sym_rows if r["op_ok"]},
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dir",
        default=str(ROOT / "records/development/2026-12-14-postbank-q20to26-r-anchor"),
    )
    args = ap.parse_args()
    xdir = Path(args.dir).resolve()

    res = json.loads((xdir / "postbank_q20to26_results.json").read_text())
    c90_raw = json.loads((xdir / "postbank_q20to26_cross90_responses.json").read_text())
    ord_raw = json.loads((xdir / "postbank_q20to26_ord30_responses.json").read_text())
    ord_specs = json.loads(ORD30_CASES_JSON.read_text())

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

    graded_arms: dict[str, Any] = {}
    sets_by_arm: dict[str, dict[str, set[str]]] = {}
    for arm_name, arm_payload in c90_raw.items():
        if arm_name == "samecard_stock":
            g = st_graded
        else:
            g = grade_one_cross90_arm(
                arm_payload["cases"],
                sym_h1_cases, p2_panel, dna_arith_cases, cond_30_cases,
                sc_sym_task, sc_sym_op, sc_p2_ids, sc_arith_ids, sc_dna_ids, arch_p2_ids,
            )
        ord_g = grade_ord30_arm(ord_raw[arm_name]["cases"], ord_specs)
        full_g = {
            "clean60_unseen_h1": res["clean60_unseen_h1"][arm_name]["clean60_unseen_h1"],
            "ordinary_30": ord_g,
            **g,
        }
        graded_arms[arm_name] = full_g
        sets_by_arm[arm_name] = _extract_sets(full_g)

    paired_vs_stock: dict[str, Any] = {}
    paired_vs_v2: dict[str, Any] = {}
    stock_sets = sets_by_arm["samecard_stock"]
    v2_sets = sets_by_arm.get("samecard_armV2_Q13to26_NoRAnchor")
    for arm_name, c_sets in sets_by_arm.items():
        if arm_name != "samecard_stock":
            paired_vs_stock[arm_name] = {metric: _kgl(stock_sets[metric], c_sets[metric]) for metric in stock_sets}
        if v2_sets is not None and arm_name not in ("samecard_stock", "samecard_armV2_Q13to26_NoRAnchor"):
            paired_vs_v2[arm_name] = {metric: _kgl(v2_sets[metric], c_sets[metric]) for metric in v2_sets}

    res["graded_150_panel_arms"] = graded_arms
    res["paired_ledger_vs_samecard_stock"] = paired_vs_stock
    res["paired_ledger_vs_samecard_armV2"] = paired_vs_v2
    save(xdir / "postbank_q20to26_graded_summary.json", res)

    print("=== GRADED 150-PROMPT POST-BANK Q20..26 & SECTION-4 R-ANCHOR FACTORIAL SUMMARY ===")
    for arm_name, g in graded_arms.items():
        c60d = g["clean60_unseen_h1"]
        s = sets_by_arm[arm_name]
        ord_g = g["ordinary_30"]
        p2 = g["physics_p2_dollar_safe_audit"]
        p2r = g["physics_p2_1792"]
        dna = g["dna_and_arith"]["by_domain"]["antiparallel_dna_indel_frame"]["exact"]
        ar = g["dna_and_arith"]["by_domain"]["nonframe_3digit_alternating_arith"]["exact"]
        sym = g["symbolic_unseen_half1"]
        cond = g["conditional_30"]["total_full_exact_of_30"]
        print(
            f"  {arm_name:52s} | C60={c60d['exact']}/30 (av={c60d['avail_ok']},rq={c60d['req_ok']},sub={c60d['sub_err']},dpr={c60d['req_drop_plus_rise']},clb={c60d['climb_add']},ke={c60d['ke_corrupt']}) | "
            f"W15={len(s['w15_exact'])}/15 (av={len(s['w15_avail'])},rq={len(s['w15_req'])},dpr={len(s['w15_req_dpr'])}) | "
            f"P2={p2['dollar_safe_exact_of_16']}/16 {p2['dollar_safe_by_tier']} noun={len(s['noun_pairs_both'])}/4 | "
            f"DNA={dna}/10 | Arith={ar}/10 | SymH1={sym['task_exact']}/24 (op={sym['M_op_ok']}/24) | Cond={cond}/30 | Ord={ord_g['verifiable_exact']}/18 (cut={ord_g['cutoffs_of_30']})"
        )


if __name__ == "__main__":
    main()
