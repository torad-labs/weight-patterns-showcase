#!/usr/bin/env python3
"""Local text-only grader for the 150-prompt (`30` Unseen Clean-60-v2 H1 + `90` Cross-Domain
+ `30` Ordinary) V-Subspace Unblocking & `W_Q/W_O` `13..26` Coupling Arms (`< 0.5s` CPU, zero GPU)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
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

ORD30_CASES_JSON = ROOT / "records/development/2026-12-13-track1d-v6-stock-zero-dz-eval/ord30_cases.json"


def check_verifiable_answer(case: dict, txt: str) -> dict | None:
    qid = case["id"]
    exp_d = case.get("expected")
    t = txt.strip()
    if exp_d and "text" in exp_d:
        target = exp_d["text"].strip().lower().rstrip(".")
        norm = t.strip().lower().rstrip(".").strip('`"\'*')
        ok = (norm == target) or (target in norm and len(norm) <= len(target) + 20)
        return dict(ok=bool(ok), expected=exp_d["text"], actual=t[:160])
    if exp_d and "availableJ" in exp_d:
        a_val, b_val, verd = int(exp_d["availableJ"]), int(exp_d["requiredJ"]), str(exp_d["answer"]).upper()
        nums = [int(x) for x in re.findall(r"-?\d+", t)]
        has_a = a_val in nums
        has_b = b_val in nums
        vm = re.findall(r"\b(YES|NO)\b", t, flags=re.I)
        has_v = bool(vm and vm[-1].upper() == verd)
        return dict(ok=bool(has_a and has_b and has_v), expected=f"A={a_val}, B={b_val}, {verd}", actual=t[-160:])
    if qid == "gen-arithmetic":
        return dict(ok=bool(re.search(r"\$?\s*31\b", t)), expected="$31", actual=t[-160:])
    if qid == "gen-algebra":
        return dict(ok=bool(re.search(r"\bx\s*=\s*9\b", t, flags=re.I)), expected="x = 9", actual=t[-160:])
    if qid == "gen-logic":
        return dict(ok=bool(re.search(r"\bNO\b", t, flags=re.I)), expected="NO", actual=t[:160])
    if qid == "gen-factual":
        return dict(ok=bool(re.search(r"\bK\b", t) and re.search(r"\bTokyo\b", t, flags=re.I)), expected="K, Tokyo", actual=t[:160])
    if qid == "gen-coding":
        m = re.search(r"```(?:python)?\s*(.*?)```", t, flags=re.S | re.I)
        code = m.group(1) if m else t
        ok, err = False, None
        try:
            ns: dict = {"__builtins__": __builtins__}
            exec(code, ns)
            fn = ns.get("is_palindrome")
            if callable(fn):
                ok = (
                    fn("Race car") is True
                    and fn("A man a plan a canal Panama") is True
                    and fn("hello") is False
                    and fn("") is True
                )
        except Exception as exc:
            err = str(exc)
        return dict(ok=bool(ok), expected="is_palindrome passes 4 tests", actual=err or "passed" if ok else t[:180])
    if qid == "gen-physics-different":
        clean = re.sub(r"\\text\{([^}]*)\}", r"\1", t)
        ok = bool(
            re.search(r"\b18\s*(?:m/s|meters per second)", clean, flags=re.I)
            and re.search(r"\b54\s*(?:m|meters)\b", clean, flags=re.I)
        )
        return dict(ok=ok, expected="18 m/s, 54 m", actual=t[-180:])
    return None


def grade_ord30_arm(arm_cases: dict[str, dict[str, Any]], ord_specs: list[dict]) -> dict[str, Any]:
    verif_ok = verif_tot = cutoffs = 0
    misses = []
    for c in ord_specs:
        cid = c["id"]
        row = arm_cases[cid]
        cutoffs += int(bool(row.get("stopped_limit", False)))
        chk = check_verifiable_answer(c, row["content"])
        if chk is not None:
            verif_tot += 1
            verif_ok += int(bool(chk["ok"]))
            if not chk["ok"]:
                misses.append(dict(id=cid, **chk))
    return dict(verifiable_exact=verif_ok, verifiable_total=verif_tot, cutoffs_of_30=cutoffs, misses=misses)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dir",
        default=str(ROOT / "records/development/2026-12-14-v-subspace-unblocking-and-coupling"),
    )
    args = ap.parse_args()
    xdir = Path(args.dir).resolve()

    res = json.loads((xdir / "v_subspace_results.json").read_text())
    c90_raw = json.loads((xdir / "v_subspace_cross90_responses.json").read_text())
    ord_raw = json.loads((xdir / "v_subspace_ord30_responses.json").read_text())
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
        graded_arms[arm_name] = {
            "clean60_unseen_h1": res["clean60_unseen_h1"].get(arm_name, {}).get("clean60_unseen_h1"),
            "ordinary_30": ord_g,
            **g,
        }

    res["graded_150_panel_arms"] = graded_arms
    save(xdir / "v_subspace_graded_summary.json", res)

    print("=== GRADED 150-PROMPT V-SUBSPACE UNBLOCKING & W_Q/W_O 13..26 COUPLING SUMMARY ===")
    for arm_name, g in graded_arms.items():
        c60d = g.get("clean60_unseen_h1") or {}
        c60 = c60d.get("exact", "-")
        c60_av = c60d.get("avail_ok", "-")
        c60_rq = c60d.get("req_ok", "-")
        c60_sub = c60d.get("sub_err", "-")
        c60_clb = c60d.get("climb_add", "-")
        c60_ke = c60d.get("ke_corrupt", "-")
        ord_g = g["ordinary_30"]
        p2 = g["physics_p2_dollar_safe_audit"]
        p2r = g["physics_p2_1792"]
        dna = g["dna_and_arith"]["by_domain"]["antiparallel_dna_indel_frame"]["exact"]
        ar = g["dna_and_arith"]["by_domain"]["nonframe_3digit_alternating_arith"]["exact"]
        sym = g["symbolic_unseen_half1"]
        cond = g["conditional_30"]["total_full_exact_of_30"]
        print(
            f"  {arm_name:68s} | C60={c60}/30 (av={c60_av},rq={c60_rq},sub={c60_sub},clb={c60_clb},ke={c60_ke}) | "
            f"P2={p2['dollar_safe_exact_of_16']}/16 {p2['dollar_safe_by_tier']} (sub={p2r['sub_err']},clb={p2r['climb_add']},req={p2r['req_err']}) | "
            f"DNA={dna}/10 | Arith={ar}/10 | SymH1={sym['task_exact']}/24 (op={sym['M_op_ok']}/24) | Cond={cond}/30 | Ord={ord_g['verifiable_exact']}/18"
        )


if __name__ == "__main__":
    main()
