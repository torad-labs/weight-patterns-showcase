#!/usr/bin/env python3
"""Local `< 0.5s` CPU grader for Front B (`Second-Domain Symbolic Half-0 -> Unseen Symbolic Half-1 &
Multi-Domain Physics + Symbolic Post-Bank W_Q`, `Arms B1–B4`).

Also parses detailed Unseen Symbolic Half-1 (`n = 24`) `M_op` (`op_ok`, `op_unshifted_bug`) and
`M_time` (`time_live`, `time_stale_op2`) primitive breakdowns with exact same-GPU `kept / gained / lost`!
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DUAL_GRADER = ROOT / "records/development/2026-12-14-dual-four-mate-and-hub3/grade_dual_four_mate_and_hub3.py"


def main() -> None:
    subprocess.run([sys.executable, str(DUAL_GRADER), "--dir", str(HERE)], check=True)
    gpath = HERE / "dual_four_mate_and_hub3_graded_summary.json"
    gdoc = json.loads(gpath.read_text())

    # Add detailed Unseen Symbolic Half-1 (n=24) primitive M_op / M_time / unshifted_bug / stale_op2 breakdown:
    st_sym = gdoc["graded_stock_by_shard"]["samecard_stock__cr_frontB"]["symbolic_unseen_half1"]["per_case_24"]
    st_op_ids = {r["id"] for r in st_sym if r["op_ok"]}
    st_live_ids = {r["id"] for r in st_sym if r.get("time_live")}
    st_task_ids = {r["id"] for r in st_sym if r["task_exact"]}

    print("\n=== UNSEEN SYMBOLIC HALF-1 (n=24) PRIMITIVE BREAKDOWN (M_op vs M_time vs TaskExact) ===")
    print(
        f"  samecard_stock: TaskExact={len(st_task_ids)}/24 | M_op={len(st_op_ids)}/24 "
        f"(unshifted_bug={sum(1 for r in st_sym if r.get('op_unshifted_bug'))}) | "
        f"M_time_live={len(st_live_ids)}/24 (stale_op2={sum(1 for r in st_sym if r.get('time_stale_op2'))})"
    )
    sym_detail = {}
    for arm_name, adoc in gdoc["graded_150_panel_arms"].items():
        pc = adoc["symbolic_unseen_half1"]["per_case_24"]
        op_ids = {r["id"] for r in pc if r["op_ok"]}
        live_ids = {r["id"] for r in pc if r.get("time_live")}
        task_ids = {r["id"] for r in pc if r["task_exact"]}
        unsh = sum(1 for r in pc if r.get("op_unshifted_bug"))
        stale = sum(1 for r in pc if r.get("time_stale_op2"))
        sym_detail[arm_name] = dict(
            task_exact=len(task_ids),
            task_kgl=f"{len(st_task_ids & task_ids)}k+{len(task_ids - st_task_ids)}g-{len(st_task_ids - task_ids)}l",
            m_op=len(op_ids),
            m_op_kgl=f"{len(st_op_ids & op_ids)}k+{len(op_ids - st_op_ids)}g-{len(st_op_ids - op_ids)}l",
            unshifted_bug=unsh,
            m_time_live=len(live_ids),
            m_time_kgl=f"{len(st_live_ids & live_ids)}k+{len(live_ids - st_live_ids)}g-{len(st_live_ids - live_ids)}l",
            stale_op2=stale,
        )
        print(
            f"  {arm_name:50s}: TaskExact={len(task_ids)}/24 [{sym_detail[arm_name]['task_kgl']}] | "
            f"M_op={len(op_ids)}/24 [{sym_detail[arm_name]['m_op_kgl']}] (unshifted={unsh}) | "
            f"M_time={len(live_ids)}/24 [{sym_detail[arm_name]['m_time_kgl']}] (stale={stale})"
        )

    gdoc["symbolic_unseen_half1_primitive_detail"] = sym_detail
    out_p = HERE / "second_domain_symbolic_postbank_graded_summary.json"
    out_p.write_text(json.dumps(gdoc, indent=2) + "\n")
    shutil.copy2(out_p, gpath)


if __name__ == "__main__":
    main()
