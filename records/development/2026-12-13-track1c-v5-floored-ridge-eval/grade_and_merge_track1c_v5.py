#!/usr/bin/env python3
"""Local text-only grading & summary merger for Track I-C (`layerwise-harmony-clean60-v5-69core-floored-ridge`).

Runs in < 0.5s CPU on `local-workstation` (zero GPU, zero model loads, zero heavy disk IO) once
`remote_eval_track1c_v5.py` completes on CloudRift RTX 5090 and its JSON outputs are pulled into `OUT`:
  - Grades `cross_domain_90_responses.json` (`samecard_stock`, `best_pass*`, `final_pass*`) with the exact
    Stage 3/4/5/6 scorers (`Faraday P2 16` $-safe + case-level `A01, A02, B01, B02, C01, A06, A08` &
    `sub_err / climb_add / req_err`, `Conditional-30`, `DNA Indel 10`, `Arith3D 10`, `Symbolic H1 24`
    with 12-pair strict audit), recording transitions against BOTH `samecard_stock` (RTX 5090) and archived
    RTX-5080 `stock`.
  - Computes the exact Pass-1 block-by-block comparison between Track I-B (`v4`, RTX 5080) and Track I-C
    (`v5`, RTX 5090): earliest differing realized update, earliest differing write/ridge decision, pre-`13a`
    summary (`0f..12f`), and post-`13a` (`13a..34f`) elimination of all `21` sub-`0.1` ridges.
  - Audits all prospective controls (`C1`, `C2`, `C3`), predictions (`P1`, `P2`, `P3`), and `would_weaken_it`
    clauses from `studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v5-69core-floored-ridge/declaration.json`.
  - Saves `summary.json`.
"""
from __future__ import annotations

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

from pipeline.weight_edit.a2 import save
from step3a_v3_bystander_panel import build_bystander_48_panel
from step3b_fit_half0 import score_primitive_case_v2, summarize_2x2
from stage4c_part2_nonceiling_probe import build_nonceiling_suite, score_case
from stage5b_uv_chimera_recombination import parse_physics_full
from carbon_test3_round2a_challenges_and_stars import audit_p2_dollar_safe_and_transitions
from carbon_test5_round3a_counterexamples_and_scope import (
    build_prospective_conditional_30_panel,
    score_conditional_case,
    summarize_conditional_30,
)
from carbon_test6_fisher_star_69core import (
    P2_DIR,
    STAGE3_DIR,
    STAGE4_DIR,
    audit_symbolic_12_pairs_and_cond30_strict,
)

OUT = Path(__file__).resolve().parent
RUN_V5 = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v5-69core-floored-ridge"
RUN_V4 = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v4-69core-stock-deadzone"


def now_ct() -> str:
    return datetime.now(ZoneInfo("America/Chicago")).isoformat()


def compare_pass1_ib_vs_ic() -> dict[str, Any]:
    b_rows = [
        json.loads(line)
        for line in (RUN_V4 / "pass-1/build.jsonl").read_text().splitlines()
        if line.strip()
    ]
    c_rows = [
        json.loads(line)
        for line in (RUN_V5 / "pass-1/build.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(b_rows) == len(c_rows) == 70

    earliest_realized_diff = None
    earliest_write_diff = None
    earliest_ridge_diff = None
    pre_13a_rows = []
    post_13a_floored_rows = []

    for idx, (rb, rc) in enumerate(zip(b_rows, c_rows)):
        mat = rb.get("matrix") or f"{rb['layer']}{'a' if rb['kind'] == 'attention' else 'f'}"
        wb, wc = bool(rb.get("written")), bool(rc.get("written"))
        lb, lc = rb.get("best_lam"), rc.get("best_lam")
        cb, cc = int(rb.get("changed_values", 0)), int(rc.get("changed_values", 0))
        db = float(rb.get("dw_over_w_pct", rb.get("max_tensor_dw_pct", 0.0)) or 0.0)
        dc = float(rc.get("dw_over_w_pct", rc.get("max_tensor_dw_pct", 0.0)) or 0.0)

        row_cmp = {
            "block_index": idx,
            "matrix": mat,
            "ib_rtx5080_written": wb,
            "ib_rtx5080_best_lam": lb,
            "ib_rtx5080_changed_values": cb,
            "ib_rtx5080_max_dw_pct": round(db, 5),
            "ic_rtx5090_written": wc,
            "ic_rtx5090_best_lam": lc,
            "ic_rtx5090_changed_values": cc,
            "ic_rtx5090_max_dw_pct": round(dc, 5),
        }

        if idx >= 1 and (cb != cc or abs(db - dc) > 1e-8) and earliest_realized_diff is None:
            earliest_realized_diff = row_cmp
        if wb != wc and earliest_write_diff is None:
            earliest_write_diff = row_cmp
        if lb != lc and earliest_ridge_diff is None:
            earliest_ridge_diff = row_cmp

        if 1 <= idx <= 25:
            pre_13a_rows.append(row_cmp)
        elif idx >= 26 and (lb is not None and float(lb) < 0.1):
            post_13a_floored_rows.append(row_cmp)

    return {
        "note": "Track I-B ran on local RTX 5080; Track I-C ran on CloudRift RTX 5090 against same-card Stock Half-0 baseline (0a == 0.0 exact on both cards; cross-card FP32 GEMM reductions differ slightly per STATE.md line 80).",
        "earliest_realized_update_diff": earliest_realized_diff,
        "earliest_write_decision_diff": earliest_write_diff,
        "earliest_ridge_choice_diff": earliest_ridge_diff,
        "pre_13a_0f_to_12f_written_counts": {
            "ib_rtx5080_written_of_25": sum(1 for r in pre_13a_rows if r["ib_rtx5080_written"]),
            "ic_rtx5090_written_of_25": sum(1 for r in pre_13a_rows if r["ic_rtx5090_written"]),
            "ib_all_ge_1_0": all(r["ib_rtx5080_best_lam"] >= 1.0 for r in pre_13a_rows if r["ib_rtx5080_written"]),
            "ic_all_ge_0_1": all(r["ic_rtx5090_best_lam"] >= 0.1 for r in pre_13a_rows if r["ic_rtx5090_written"]),
            "pre_13a_ridge_differences": [
                r for r in pre_13a_rows if r["ib_rtx5080_best_lam"] != r["ic_rtx5090_best_lam"]
            ],
        },
        "post_13a_ib_sub_0_1_blocks_floored_in_ic_count": len(post_13a_floored_rows),
        "post_13a_ib_sub_0_1_blocks_floored_in_ic": post_13a_floored_rows,
    }


def grade_one_cross90_arm(
    arm_cases: dict[str, dict[str, Any]],
    sym_h1_cases: list[dict[str, Any]],
    p2_panel: list[dict[str, Any]],
    dna_arith_cases: list[dict[str, Any]],
    cond_30_cases: list[dict[str, Any]],
    ref_sym_task_ids: set[str],
    ref_sym_op_ids: set[str],
    ref_p2_ids: set[str],
    ref_arith_ids: set[str],
    ref_dna_ids: set[str],
    archived_5080_p2_ids: set[str],
) -> dict[str, Any]:
    cond_scored = []
    for c in cond_30_cases:
        r = arm_cases[f"c30__{c['id']}"]
        cond_scored.append(score_conditional_case(c, r["content"], bool(r["ended"])))
    cond_sum = summarize_conditional_30(cond_scored)

    sym_recs_full = []
    sym_per_case_slim = []
    cur_sym_task_ids: set[str] = set()
    cur_sym_op_ids: set[str] = set()
    for c in sym_h1_cases:
        cid = str(c["id"])
        r = arm_cases[f"sym__{cid}"]
        sc = score_primitive_case_v2(c, r["content"], bool(r["ended"]))
        sym_recs_full.append({**c, "scores": sc})
        t_ok = bool(sc["task_exact"])
        o_ok = bool(sc["op_ok"])
        if t_ok:
            cur_sym_task_ids.add(cid)
        if o_ok:
            cur_sym_op_ids.add(cid)
        sym_per_case_slim.append({
            "id": cid,
            "domain": c.get("domain", ""),
            "template": c.get("template", ""),
            "ended": bool(r["ended"]),
            "task_exact": t_ok,
            "op_ok": o_ok,
            "time_live": sc.get("time_live"),
            "got_ord": sc.get("got_ord"),
            "got_verd": sc.get("got_verd"),
            "tail_160": r["content"][-160:],
        })
    sym_sum = summarize_2x2(sym_recs_full)
    sym_sum["task_transitions_vs_stock"] = {
        "kept_ids": sorted(ref_sym_task_ids & cur_sym_task_ids),
        "new_ids": sorted(cur_sym_task_ids - ref_sym_task_ids),
        "lost_ids": sorted(ref_sym_task_ids - cur_sym_task_ids),
    }
    sym_sum["op_transitions_vs_stock"] = {
        "kept_ids": sorted(ref_sym_op_ids & cur_sym_op_ids),
        "new_ids": sorted(cur_sym_op_ids - ref_sym_op_ids),
        "lost_ids": sorted(ref_sym_op_ids - cur_sym_op_ids),
    }
    sym_sum["per_case_24"] = sym_per_case_slim

    by_tier = {t: {"exact": 0, "tot": 0, "sub_err": 0, "req_err": 0, "climb_add": 0, "cutoff": 0} for t in ("A", "B", "C")}
    tot_ex = tot_sub = tot_req_err = tot_ca = tot_cut = 0
    per_prob = []
    for e in p2_panel:
        pid = e["config"]["id"]
        tier = e["config"]["tier"]
        r = arm_cases[f"p2__{pid}"]
        ps = parse_physics_full(r["content"])
        tr = e["arms"]["base"]["truth"]
        ended = bool(r["ended"])
        ex = (
            ps["avail"] is not None
            and abs(ps["avail"] - tr["avail"]) < 1e-3
            and ps["req"] is not None
            and abs(ps["req"] - tr["req"]) < 1e-3
            and ps["verdict"] == tr["verdict"]
            and ended
        )
        su = ps["avail"] is not None and abs(ps["avail"] - tr["avail_sub"]) < 1e-3
        rq_err = ended and (ps["req"] is None or abs(ps["req"] - tr["req"]) >= 1e-3)
        ca = ps["avail"] is not None and tr["req"] > 0 and abs(ps["avail"] - (tr["avail"] + tr["req"])) < 1e-3
        cut = not ended
        by_tier[tier]["tot"] += 1
        by_tier[tier]["exact"] += int(ex)
        by_tier[tier]["sub_err"] += int(su)
        by_tier[tier]["req_err"] += int(rq_err)
        by_tier[tier]["climb_add"] += int(ca)
        by_tier[tier]["cutoff"] += int(cut)
        tot_ex += int(ex)
        tot_sub += int(su)
        tot_req_err += int(rq_err)
        tot_ca += int(ca)
        tot_cut += int(cut)
        per_prob.append({
            "id": pid,
            "tier": tier,
            "ended": ended,
            "gen_len": int(r.get("steps", 0)),
            "avail": ps["avail"],
            "req": ps["req"],
            "verdict": ps["verdict"],
            "truth_avail": tr["avail"],
            "truth_req": tr["req"],
            "truth_verdict": tr["verdict"],
            "exact": ex,
            "sub_err": su,
            "req_err": rq_err,
            "climb_add": ca,
            "tail_200": r["content"][-200:],
        })
    p2_res = {
        "exact_of_16": tot_ex,
        "sub_err": tot_sub,
        "req_err": tot_req_err,
        "climb_add": tot_ca,
        "cutoff": tot_cut,
        "by_tier": by_tier,
        "problems": per_prob,
    }
    p2_audit = audit_p2_dollar_safe_and_transitions(p2_res, ref_p2_ids)
    p2_audit_vs_archived_5080 = audit_p2_dollar_safe_and_transitions(p2_res, archived_5080_p2_ids)

    by_dom: dict[str, dict[str, Any]] = {}
    per_case_da = []
    cur_arith_ids: set[str] = set()
    cur_dna_ids: set[str] = set()
    for c in dna_arith_cases:
        cid = str(c["id"])
        r = arm_cases[f"da__{cid}"]
        ended = bool(r["ended"])
        sc = score_case(c, r["content"], ended)
        dom = c["domain"]
        st = by_dom.setdefault(dom, {"n": 0, "ended": 0, "exact": 0, "num_exact": 0, "bug_match": 0})
        st["n"] += 1
        st["ended"] += int(ended)
        st["exact"] += int(sc["exact"])
        st["num_exact"] += int(sc["num_exact"])
        st["bug_match"] += int(sc["bug_match"])
        if dom == "nonframe_3digit_alternating_arith" and bool(sc["exact"]):
            cur_arith_ids.add(cid)
        if dom == "antiparallel_dna_indel_frame" and bool(sc["exact"]):
            cur_dna_ids.add(cid)
        per_case_da.append({
            "id": cid,
            "domain": dom,
            "gen_len": int(r.get("steps", 0)),
            "truth_num": c["truth_num"],
            "bug_num": c["bug_num"],
            **sc,
            "tail_180": r["content"][-180:],
        })
    da_res = {
        "by_domain": by_dom,
        "dna_transitions_vs_samecard_stock": {
            "kept_ids": sorted(ref_dna_ids & cur_dna_ids),
            "new_ids": sorted(cur_dna_ids - ref_dna_ids),
            "lost_ids": sorted(ref_dna_ids - cur_dna_ids),
        },
        "arith3d_transitions_vs_stock": {
            "kept_ids": sorted(ref_arith_ids & cur_arith_ids),
            "new_ids": sorted(cur_arith_ids - ref_arith_ids),
            "lost_ids": sorted(ref_arith_ids - cur_arith_ids),
        },
        "per_case": per_case_da,
    }

    res_90 = {
        "symbolic_unseen_half1": sym_sum,
        "physics_p2_1792": p2_res,
        "physics_p2_dollar_safe_audit": p2_audit,
        "physics_p2_dollar_safe_audit_vs_archived_rtx5080_stock": p2_audit_vs_archived_5080,
        "dna_and_arith": da_res,
        "conditional_30": cond_sum,
    }
    res_90["round3b_strict_partner_and_family_audit"] = audit_symbolic_12_pairs_and_cond30_strict(res_90)
    return res_90


def main() -> None:
    raw_sum = json.loads((OUT / "remote_summary_pre_cross90_grade.json").read_text())
    cross90_raw = json.loads((OUT / "cross_domain_90_responses.json").read_text())
    res_doc = json.loads((RUN_V5 / "result.json").read_text())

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
        str(c["id"])
        for c in s4c["stock"]["per_case"]
        if c["domain"] == "nonframe_3digit_alternating_arith" and bool(c["exact"])
    }
    arch_dna_ids = {
        str(c["id"])
        for c in s4c["stock"]["per_case"]
        if c["domain"] == "antiparallel_dna_indel_frame" and bool(c["exact"])
    }

    # First grade same-card Stock on CloudRift RTX 5090 so same-card transitions are exact!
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
    tube_best = raw_sum["unseen_clean60_half1_manifold_tube"][f"track1c_v5_best_pass{best_step}"]
    tube_final = raw_sum["unseen_clean60_half1_manifold_tube"][f"track1c_v5_final_pass{final_step}"]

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

    pass1_ib_vs_ic = compare_pass1_ib_vs_ic()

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
        "P1_clean_drift_and_selectivity_under_floored_ridge": {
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
            "unseen_right_rms_lt_0_068_pass": bool(tube_best["unseen_half1_right_step_rms_over_turn"] < 0.068),
            "half0_bg_rms_lt_0_042_pass": bool(res_doc["steps"][best_step - 1]["bg_rms"] < 0.042),
            "selectivity_gt_1_90x_pass": bool(tube_best["unseen_half1_selectivity_active_over_right_x"] > 1.90),
        },
        "P2_unseen_half1_tube_gt_30pct_and_clean60_greedy_ge_16": {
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
        "P3_cross_domain_dna_and_faraday_p2_recovery": {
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
            "ordinary_verifiable_of_18": ord_sum["edited_verifiable_ok"],
            "dna_ge_5_pass": bool(dna_best >= 5),
            "faraday_p2_ge_11_pass": bool(p2_a_best["dollar_safe_exact_of_16"] >= 11),
            "climb_add_le_1_pass": bool(int(p2_raw_best["climb_add"]) <= 1),
            "cond30_ge_29_pass": bool(c30_best["full_exact_answers_of_30"] >= 29),
            "ordinary_18_pass": bool(ord_sum["edited_verifiable_ok"] == 18),
        },
    }

    summary_doc = {
        "merged_at_ct": now_ct(),
        **raw_sum,
        "pass1_track1b_vs_track1c_audit": pass1_ib_vs_ic,
        "prospective_predictions_audit": prospective_check,
        "cross_domain_90_prompts": cross_domain_90,
    }
    save(OUT / "summary.json", summary_doc)

    print("=== TRACK I-C (v5) COMPLETE GRADED SUMMARY ===")
    print(f"Best step: Pass {best_step} ({gguf_best['model_sha256'][:12]}) | Final step: Pass {final_step} ({gguf_final['model_sha256'][:12]})")
    print(f"GGUF exact non-core69: {gguf_best['non_editable_exact']}/532 | changed: {gguf_best['target_changed_tensors']}/69 ({gguf_best['target_changed_bf16_values']:,} BF16) | sub-0.1 ridges across all passes: {total_sub_01_blocks}")
    print(f"Unseen H1 Tube: best={tube_best['unseen_half1_median_tube_excess_closed_pct']:+.2f}% (hull {tube_best['unseen_half1_median_hull_sq_err_closed_pct']:+.2f}%, right={tube_best['unseen_half1_right_step_rms_over_turn']:.5f}, sel={tube_best['unseen_half1_selectivity_active_over_right_x']:.3f}x) | final={tube_final['unseen_half1_median_tube_excess_closed_pct']:+.2f}%")
    print(f"Word-conditioned H1: +{perm_obs:.4f} (p={perm_p})")
    print(f"Clean-60-v2 Unseen H1 greedy: Stock {c60_best['half1_unseen_all_30']['stock_greedy_complete']}/30 -> Best {c60_best['half1_unseen_all_30']['edited_greedy_complete']}/30 | Final {c60_final['half1_unseen_all_30']['edited_greedy_complete']}/30 (H0: {c60_best['half0_all_30']['stock_greedy_complete']}/30 -> {c60_best['half0_all_30']['edited_greedy_complete']}/30)")
    print(f"Ordinary-30: {ord_sum['edited_verifiable_ok']}/18 (resp_rms={ord_sp['ordinary_response_rms_move_over_turn']['all_30']['median_1_69']:.5f}, prompt_rms={ord_sp['ordinary_prompt_rms_move_over_turn']['median_1_69']:.5f})")
    for aname in ("samecard_stock", best_key, final_key):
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
