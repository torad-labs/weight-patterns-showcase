#!/usr/bin/env python3
"""Local text-only grading & summary merger for Track I-D (`v6`) and Front 2 (`v7`).

Runs in < 0.5s CPU locally (zero GPU, zero model loads, zero heavy disk IO) once
`remote_eval_harmony_69core.py` completes on CloudRift RTX 5090 and its JSON outputs are pulled.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any
from zoneinfo import ZoneInfo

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


def now_ct() -> str:
    return datetime.now(ZoneInfo("America/Chicago")).isoformat()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="Run name under studies/04-round-2-overlap/runs/")
    ap.add_argument("--eval-dir", required=True, help="Local evaluation record folder")
    ap.add_argument("--prefix", required=True, help="Arm prefix (e.g. track1d_v6 or track1e_v7)")
    args = ap.parse_args()

    out_dir = Path(args.eval_dir).resolve()
    run_dir = ROOT / "studies/04-round-2-overlap/runs" / args.run
    raw_sum = json.loads((out_dir / "remote_summary_pre_cross90_grade.json").read_text())
    cross90_raw = json.loads((out_dir / "cross_domain_90_responses.json").read_text())
    res_doc = json.loads((run_dir / "result.json").read_text())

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

    st_arm = cross90_raw["samecard_stock"]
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

    cross_domain_90: dict[str, Any] = {
        "samecard_stock": {"elapsed_s": st_arm["elapsed_s"], **st_graded},
    }
    for arm_name, arm_payload in cross90_raw.items():
        if arm_name == "samecard_stock":
            continue
        graded = grade_one_cross90_arm(
            arm_payload["cases"],
            sym_h1_cases, p2_panel, dna_arith_cases, cond_30_cases,
            sc_sym_task, sc_sym_op, sc_p2_ids, sc_arith_ids, sc_dna_ids, arch_p2_ids,
        )
        cross_domain_90[arm_name] = {"elapsed_s": arm_payload["elapsed_s"], **graded}

    best_step = int(raw_sum["best_step"])
    final_step = int(raw_sum["final_step"])
    best_key = f"best_pass{best_step}"
    final_key = f"final_pass{final_step}"
    tube_best = raw_sum["unseen_clean60_half1_manifold_tube"][f"{args.prefix}_best_pass{best_step}"]
    tube_final = raw_sum["unseen_clean60_half1_manifold_tube"][f"{args.prefix}_final_pass{final_step}"]

    cd_st = cross_domain_90["samecard_stock"]
    cd_best = cross_domain_90[best_key]
    cd_final = cross_domain_90[final_key]

    p2_a_best = cd_best["physics_p2_dollar_safe_audit"]
    p2_a_final = cd_final["physics_p2_dollar_safe_audit"]
    p2_raw_best = cd_best["physics_p2_1792"]
    p2_raw_final = cd_final["physics_p2_1792"]
    c30_best = cd_best["round3b_strict_partner_and_family_audit"]["cond30_strict_audit"]
    c30_final = cd_final["round3b_strict_partner_and_family_audit"]["cond30_strict_audit"]
    dna_st = cd_st["dna_and_arith"]["by_domain"]["antiparallel_dna_indel_frame"]["exact"]
    dna_best = cd_best["dna_and_arith"]["by_domain"]["antiparallel_dna_indel_frame"]["exact"]
    dna_final = cd_final["dna_and_arith"]["by_domain"]["antiparallel_dna_indel_frame"]["exact"]

    wct_h1 = ((raw_sum.get("identical_tokens_word_conditioned_test") or {}).get("half1")) or {}
    perm_p = float(wct_h1.get("p_greater", 1.0))
    perm_obs = float(wct_h1.get("observed", 0.0))

    gguf_best = raw_sum["gguf_audit_best"]
    gguf_final = raw_sum["gguf_audit_final"]
    ord_sum = raw_sum["ordinary_30_live_summary_best"]
    ord_sp = raw_sum["ordinary_30_computational_spillover_best"]
    c60_best = raw_sum["clean60_greedy_diagnostic_best"]
    c60_final = raw_sum["clean60_greedy_diagnostic_final"]
    ridge_audit = raw_sum["per_pass_build_ridge_audit"]
    total_sub_01_blocks = sum(int(v["sub_0_1_ridge_count"]) for v in ridge_audit.values())

    prospective_check = {
        "C1_0a_exact_zero": bool(
            tube_best["control_c1_0a_max_abs_turn_diff"] == 0.0
            and tube_final["control_c1_0a_max_abs_turn_diff"] == 0.0
            and raw_sum["identical_tokens_control_0a"]["max_abs_turn_diff"] == 0.0
            and ord_sp["control_0a"]["max_abs_turn_diff"] == 0.0
        ),
        "C2_zero_sub_0_1_ridge_selections_all_passes": {
            "total_sub_0_1_ridge_blocks_across_all_passes": total_sub_01_blocks,
            "pass": bool(total_sub_01_blocks == 0),
        },
        "C3_all_532_non_core69_tensors_byte_exact": bool(
            gguf_best["non_editable_exact"] == 532
            and gguf_final["non_editable_exact"] == 532
            and gguf_best["bf16_nan_inf_total"] == 0
            and gguf_final["bf16_nan_inf_total"] == 0
        ),
        "P1_clean_drift_and_selectivity": {
            "best_step": best_step,
            "final_step": final_step,
            "best_half0_right_rms": res_doc["steps"][best_step - 1]["right_rms"],
            "final_half0_right_rms": res_doc["steps"][final_step - 1]["right_rms"],
            "best_half0_bg_rms": res_doc["steps"][best_step - 1]["bg_rms"],
            "final_half0_bg_rms": res_doc["steps"][final_step - 1]["bg_rms"],
            "best_unseen_half1_right_rms": tube_best["unseen_half1_right_step_rms_over_turn"],
            "final_unseen_half1_right_rms": tube_final["unseen_half1_right_step_rms_over_turn"],
            "best_unseen_half1_selectivity_active_over_right_x": tube_best["unseen_half1_selectivity_active_over_right_x"],
            "final_unseen_half1_selectivity_active_over_right_x": tube_final["unseen_half1_selectivity_active_over_right_x"],
            "unseen_right_rms_lt_0_072_pass": bool(tube_best["unseen_half1_right_step_rms_over_turn"] < 0.072),
            "half0_bg_rms_lt_0_038_pass": bool(res_doc["steps"][best_step - 1]["bg_rms"] < 0.038),
        },
        "P2_unseen_half1_tube_and_clean60_greedy": {
            "best_tube_excess_closed_pct": tube_best["unseen_half1_median_tube_excess_closed_pct"],
            "final_tube_excess_closed_pct": tube_final["unseen_half1_median_tube_excess_closed_pct"],
            "best_hull_sq_err_closed_pct": tube_best["unseen_half1_median_hull_sq_err_closed_pct"],
            "final_hull_sq_err_closed_pct": tube_final["unseen_half1_median_hull_sq_err_closed_pct"],
            "best_donor_mean_sq_err_closed_pct": tube_best["unseen_half1_median_donor_mean_sq_err_closed_pct"],
            "word_conditioned_observed": perm_obs,
            "word_conditioned_perm_p": perm_p,
            "samecard_stock_unseen_clean60_greedy_of_30": c60_best["half1_unseen_all_30"]["stock_greedy_complete"],
            "best_unseen_clean60_greedy_of_30": c60_best["half1_unseen_all_30"]["edited_greedy_complete"],
            "final_unseen_clean60_greedy_of_30": c60_final["half1_unseen_all_30"]["edited_greedy_complete"],
            "tube_gt_30pct_pass": bool(tube_best["unseen_half1_median_tube_excess_closed_pct"] > 30.0),
            "perm_p_le_0_001_pass": bool(perm_p <= 0.001),
            "unseen_clean60_ge_16_pass": bool(c60_best["half1_unseen_all_30"]["edited_greedy_complete"] >= 16),
        },
        "P3_cross_domain_dna_and_faraday_p2": {
            "samecard_stock_faraday_p2_of_16": cd_st["physics_p2_dollar_safe_audit"]["dollar_safe_exact_of_16"],
            "best_faraday_p2_dollar_safe_of_16": p2_a_best["dollar_safe_exact_of_16"],
            "final_faraday_p2_dollar_safe_of_16": p2_a_final["dollar_safe_exact_of_16"],
            "best_climb_add_count": p2_raw_best["climb_add"],
            "final_climb_add_count": p2_raw_final["climb_add"],
            "best_sub_err_count": p2_raw_best["sub_err"],
            "final_sub_err_count": p2_raw_final["sub_err"],
            "best_req_err_count": p2_raw_best["req_err"],
            "final_req_err_count": p2_raw_final["req_err"],
            "samecard_stock_dna_indel_of_10": dna_st,
            "best_dna_indel_of_10": dna_best,
            "final_dna_indel_of_10": dna_final,
            "best_cond30_full_exact_of_30": c30_best["full_exact_answers_of_30"],
            "final_cond30_full_exact_of_30": c30_final["full_exact_answers_of_30"],
            "best_symbolic_h1_of_24": cd_best["symbolic_unseen_half1"]["task_exact"],
            "final_symbolic_h1_of_24": cd_final["symbolic_unseen_half1"]["task_exact"],
            "best_symbolic_h1_pairs_of_12": cd_best["round3b_strict_partner_and_family_audit"]["symbolic_12_pairs"]["both_tasks_right_of_12"],
            "final_symbolic_h1_pairs_of_12": cd_final["round3b_strict_partner_and_family_audit"]["symbolic_12_pairs"]["both_tasks_right_of_12"],
            "ordinary_verifiable_of_18": ord_sum["edited_verifiable_ok"],
            "dna_ge_5_pass": bool(dna_best >= 5),
            "climb_add_le_1_pass": bool(int(p2_raw_best["climb_add"]) <= 1),
            "cond30_ge_29_pass": bool(c30_best["full_exact_answers_of_30"] >= 29),
            "ordinary_18_pass": bool(ord_sum["edited_verifiable_ok"] == 18),
        },
    }

    summary_doc = {
        "merged_at_ct": now_ct(),
        **raw_sum,
        "prospective_predictions_audit": prospective_check,
        "cross_domain_90_prompts": cross_domain_90,
    }
    save(out_dir / "summary.json", summary_doc)

    print(f"=== {args.run} ({args.prefix}) COMPLETE GRADED SUMMARY ===")
    print(f"Best step: Pass {best_step} ({gguf_best['model_sha256'][:12]}) | Final step: Pass {final_step} ({gguf_final['model_sha256'][:12]})")
    print(f"GGUF exact non-core69: {gguf_best['non_editable_exact']}/532 | changed: {gguf_best['target_changed_tensors']}/69 ({gguf_best['target_changed_bf16_values']:,} BF16) | sub-0.1 ridges: {total_sub_01_blocks}")
    print(f"Unseen H1 Tube: best={tube_best['unseen_half1_median_tube_excess_closed_pct']:+.2f}% (hull {tube_best['unseen_half1_median_hull_sq_err_closed_pct']:+.2f}%, right={tube_best['unseen_half1_right_step_rms_over_turn']:.5f}, sel={tube_best['unseen_half1_selectivity_active_over_right_x']:.3f}x) | final={tube_final['unseen_half1_median_tube_excess_closed_pct']:+.2f}%")
    print(f"Word-conditioned H1: +{perm_obs:.4f} (p={perm_p})")
    print(f"Clean-60-v2 Unseen H1 greedy: Stock {c60_best['half1_unseen_all_30']['stock_greedy_complete']}/30 -> Best {c60_best['half1_unseen_all_30']['edited_greedy_complete']}/30 | Final {c60_final['half1_unseen_all_30']['edited_greedy_complete']}/30 (H0: {c60_best['half0_all_30']['stock_greedy_complete']}/30 -> {c60_best['half0_all_30']['edited_greedy_complete']}/30)")
    print(f"Ordinary-30: {ord_sum['edited_verifiable_ok']}/18 (resp_rms={ord_sp['ordinary_response_rms_move_over_turn']['all_30']['median_1_69']:.5f}, prompt_rms={ord_sp['ordinary_prompt_rms_move_over_turn']['median_1_69']:.5f})")
    for aname in ("samecard_stock", best_key, final_key):
        if aname not in cross_domain_90:
            continue
        cd = cross_domain_90[aname]
        p2a = cd["physics_p2_dollar_safe_audit"]
        p2r = cd["physics_p2_1792"]
        c30 = cd["round3b_strict_partner_and_family_audit"]["cond30_strict_audit"]
        p12 = cd["round3b_strict_partner_and_family_audit"]["symbolic_12_pairs"]
        dna = cd["dna_and_arith"]["by_domain"]["antiparallel_dna_indel_frame"]["exact"]
        ari = cd["dna_and_arith"]["by_domain"]["nonframe_3digit_alternating_arith"]["exact"]
        sym = cd["symbolic_unseen_half1"]["task_exact"]
        print(f"Cross90 [{aname:14s}]: P2={p2a['dollar_safe_exact_of_16']:2d}/16 (sub={p2r['sub_err']} climb_add={p2r['climb_add']} req_err={p2r['req_err']}) | Cond30={c30['full_exact_answers_of_30']}/30 | DNA={dna}/10 | Arith3D={ari}/10 | SymH1={sym:2d}/24 (pairs={p12['both_tasks_right_of_12']}/12)")


if __name__ == "__main__":
    main()
