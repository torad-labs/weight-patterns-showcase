#!/usr/bin/env python3
"""Local CPU grader & Same-GPU Question-by-Question (`kept / gained / lost`) Paired Ledger
for the Sharded Multi-GPU 150-Prompt Evaluation (`Arms S1–S5`, `< 0.5s` CPU, zero GPU).

Grades each shard's arms strictly against the `samecard_stock` run executed on that exact
same physical GPU (`shard_id`), eliminating 100% of cross-card / cross-GPU wording differences.
"""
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
sys.path.insert(0, str(ROOT / "records/development/2026-12-14-postbank-q20to26-r-anchor"))

from pipeline.weight_edit.a2 import save  # noqa: E402
from step3a_v3_bystander_panel import build_bystander_48_panel  # noqa: E402
from stage4c_part2_nonceiling_probe import build_nonceiling_suite  # noqa: E402
from carbon_test5_round3a_counterexamples_and_scope import build_prospective_conditional_30_panel  # noqa: E402
from carbon_test6_fisher_star_69core import P2_DIR, STAGE3_DIR, STAGE4_DIR  # noqa: E402
from grade_and_merge_track1c_v5 import grade_one_cross90_arm  # noqa: E402
from grade_v_subspace_arms import ORD30_CASES_JSON, grade_ord30_arm  # noqa: E402
from grade_postbank_q20to26_r_anchor import _extract_sets, _kgl  # noqa: E402


def _extract_sets_ext(arm_g: dict[str, Any]) -> dict[str, set[str]]:
    base = _extract_sets(arm_g)
    c60_cases = arm_g["clean60_unseen_h1"]["per_case"]
    w_cases = [r for r in c60_cases if not r["cohort_correct"]]
    base["c60_climb_add"] = {r["id"] for r in c60_cases if r["grade"]["climb_add"]}
    base["w15_climb_add"] = {r["id"] for r in w_cases if r["grade"]["climb_add"]}
    return base


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dir",
        default=str(ROOT / "records/development/2026-12-14-dual-four-mate-and-hub3"),
    )
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    xdir = Path(args.dir).resolve()

    solve = xdir / "compose_solve_summary.json"
    if not solve.exists():
        solve = xdir / "solve_summary.json"
    solve_doc = json.loads(solve.read_text()) if solve.exists() else {}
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

    shard_files = sorted(xdir.glob("eval_*_summary.json"))
    if not shard_files:
        raise FileNotFoundError(f"No eval_*_summary.json found in {xdir}")

    graded_shards: dict[str, Any] = {}
    graded_arms: dict[str, Any] = {}
    sets_by_arm: dict[str, dict[str, set[str]]] = {}
    paired_vs_samegpu_stock: dict[str, Any] = {}
    stock_texts_by_shard: dict[str, dict[str, str]] = {}

    for sf in shard_files:
        sdoc = json.loads(sf.read_text())
        sid = sdoc["shard_id"]
        c90_raw = json.loads((xdir / f"eval_{sid}_cross90_responses.json").read_text())
        ord_raw = json.loads((xdir / f"eval_{sid}_ord30_responses.json").read_text())
        h1_raw = json.loads((xdir / f"eval_{sid}_clean60_h1_responses.json").read_text())

        st_arm = c90_raw["samecard_stock"]
        stock_texts_by_shard[sid] = {
            **{f"c60::{k}": v["content"] for k, v in h1_raw["samecard_stock"]["cases"].items()},
            **{f"c90::{k}": v["content"] for k, v in st_arm["cases"].items()},
            **{f"ord::{k}": v["content"] for k, v in ord_raw["samecard_stock"]["cases"].items()},
        }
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

        ord_st = grade_ord30_arm(ord_raw["samecard_stock"]["cases"], ord_specs)
        full_st = {
            "shard_id": sid,
            "clean60_unseen_h1": sdoc["clean60_unseen_h1"]["samecard_stock"]["clean60_unseen_h1"],
            "ordinary_30": ord_st,
            **st_graded,
        }
        stock_key = f"samecard_stock__{sid}"
        graded_shards[stock_key] = full_st
        st_sets = _extract_sets_ext(full_st)

        for arm_name, arm_payload in c90_raw.items():
            if arm_name == "samecard_stock":
                continue
            g = grade_one_cross90_arm(
                arm_payload["cases"],
                sym_h1_cases, p2_panel, dna_arith_cases, cond_30_cases,
                sc_sym_task, sc_sym_op, sc_p2_ids, sc_arith_ids, sc_dna_ids, arch_p2_ids,
            )
            ord_g = grade_ord30_arm(ord_raw[arm_name]["cases"], ord_specs)
            full_g = {
                "shard_id": sid,
                "clean60_unseen_h1": sdoc["clean60_unseen_h1"][arm_name]["clean60_unseen_h1"],
                "ordinary_30": ord_g,
                **g,
            }
            graded_arms[arm_name] = full_g
            c_sets = _extract_sets_ext(full_g)
            sets_by_arm[arm_name] = c_sets
            paired_vs_samegpu_stock[arm_name] = {
                "shard_id": sid,
                "metrics": {metric: _kgl(st_sets[metric], c_sets[metric]) for metric in st_sets},
            }

    # Audit cross-GPU Stock text identity across shards:
    shard_ids = sorted(stock_texts_by_shard.keys())
    cross_shard_stock_parity: dict[str, Any] = {}
    if len(shard_ids) >= 2:
        ref_sid = shard_ids[0]
        ref_map = stock_texts_by_shard[ref_sid]
        for other_sid in shard_ids[1:]:
            omap = stock_texts_by_shard[other_sid]
            exact_matches = sum(1 for k in ref_map if ref_map[k] == omap.get(k))
            cross_shard_stock_parity[f"{ref_sid}_vs_{other_sid}"] = dict(
                exact_text_matches=exact_matches,
                total_prompts=len(ref_map),
            )

    merged_out = dict(
        solve_summary=solve_doc,
        cross_shard_stock_parity=cross_shard_stock_parity,
        graded_stock_by_shard=graded_shards,
        graded_150_panel_arms=graded_arms,
        paired_ledger_vs_samegpu_stock=paired_vs_samegpu_stock,
    )
    save(args.output or xdir / "dual_four_mate_and_hub3_graded_summary.json", merged_out)

    print("=== CROSS-SHARD STOCK PARITY ===")
    print(" ", cross_shard_stock_parity)
    print("\n=== GRADED SHARDED 150-PROMPT DUAL FOUR-MATE R+A & 3-MATRIX HUB SUMMARY ===")
    for skey, g in graded_shards.items():
        c60d = g["clean60_unseen_h1"]
        s = _extract_sets_ext(g)
        ord_g = g["ordinary_30"]
        p2 = g["physics_p2_dollar_safe_audit"]
        dna = g["dna_and_arith"]["by_domain"]["antiparallel_dna_indel_frame"]["exact"]
        ar = g["dna_and_arith"]["by_domain"]["nonframe_3digit_alternating_arith"]["exact"]
        sym = g["symbolic_unseen_half1"]
        cond = g["conditional_30"]["total_full_exact_of_30"]
        print(
            f"  {skey:50s} | C60={c60d['exact']}/30 (av={c60d['avail_ok']},rq={c60d['req_ok']},sub={c60d['sub_err']},dpr={c60d['req_drop_plus_rise']},clb={c60d['climb_add']},ke={c60d['ke_corrupt']}) | "
            f"W15={len(s['w15_exact'])}/15 (av={len(s['w15_avail'])},rq={len(s['w15_req'])},dpr={len(s['w15_req_dpr'])}) | "
            f"P2={p2['dollar_safe_exact_of_16']}/16 {p2['dollar_safe_by_tier']} noun={len(s['noun_pairs_both'])}/4 | "
            f"DNA={dna}/10 | Arith={ar}/10 | SymH1={sym['task_exact']}/24 (op={sym['M_op_ok']}/24) | Cond={cond}/30 | Ord={ord_g['verifiable_exact']}/18 (cut={ord_g['cutoffs_of_30']})"
        )
    print("  " + "-" * 165)
    for arm_name, g in graded_arms.items():
        c60d = g["clean60_unseen_h1"]
        s = sets_by_arm[arm_name]
        ord_g = g["ordinary_30"]
        p2 = g["physics_p2_dollar_safe_audit"]
        dna = g["dna_and_arith"]["by_domain"]["antiparallel_dna_indel_frame"]["exact"]
        ar = g["dna_and_arith"]["by_domain"]["nonframe_3digit_alternating_arith"]["exact"]
        sym = g["symbolic_unseen_half1"]
        cond = g["conditional_30"]["total_full_exact_of_30"]
        pl = paired_vs_samegpu_stock[arm_name]["metrics"]
        c60_kgl = f"{pl['c60_exact']['kept']}k+{pl['c60_exact']['gained']}g-{pl['c60_exact']['lost']}l"
        print(
            f"  {arm_name:50s} [{g['shard_id']}] | C60={c60d['exact']}/30 [{c60_kgl}] (av={c60d['avail_ok']},rq={c60d['req_ok']},sub={c60d['sub_err']},dpr={c60d['req_drop_plus_rise']},clb={c60d['climb_add']},ke={c60d['ke_corrupt']}) | "
            f"W15={len(s['w15_exact'])}/15 (av={len(s['w15_avail'])},rq={len(s['w15_req'])},dpr={len(s['w15_req_dpr'])}) | "
            f"P2={p2['dollar_safe_exact_of_16']}/16 {p2['dollar_safe_by_tier']} noun={len(s['noun_pairs_both'])}/4 | "
            f"DNA={dna}/10 | Arith={ar}/10 | SymH1={sym['task_exact']}/24 (op={sym['M_op_ok']}/24) | Cond={cond}/30 | Ord={ord_g['verifiable_exact']}/18 (cut={ord_g['cutoffs_of_30']})"
        )


if __name__ == "__main__":
    main()
