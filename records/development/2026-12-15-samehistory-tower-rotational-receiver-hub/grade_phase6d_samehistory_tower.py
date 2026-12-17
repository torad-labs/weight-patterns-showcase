#!/usr/bin/env python3
"""Same-Card Paired `[kept / gained / lost]` Grader for Phase VI-D
(`postbank-samehistory-tower-rotational-receiver-hub`: `samecard_stock` +
`R1d, A1d, R5d, R3ds, R7du, R7d, R7a, R3dk`).

Grades BOTH:
  1. The untouched 150-prompt benchmark (`138` verifiable prompts across `Clean-60-v2` H1 [30],
     `Faraday P2` [16], `Symbolic Unseen H1` [24], `Cross-90 Unseen DNA` [10], `3D Arith` [10],
     `Conditional-30` [30], and `Ordinary-30` [18 verifiable; eye-audited `is_palindrome` SHA-256s,
     never executing generated code]), AND
  2. The sealed 16-prompt unseen `dna_half1_unseen_cases.json` benchmark (`8` `coding_12bp` +
     `8` `assay_14bp`, making `26` strictly unseen DNA prompts total and `154` verifiable prompts total!).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
for rel in (
    "code/signal-trace",
    "records/development/2026-12-14-v-subspace-unblocking-and-coupling",
    "records/development/2026-12-14-postbank-q20to26-r-anchor",
    "records/development/2026-12-14-dual-four-mate-and-hub3",
    "records/development/2026-12-15-multirank-tower-rotational-receiver-hub",
):
    if str(ROOT / rel) not in sys.path:
        sys.path.insert(0, str(ROOT / rel))

from pipeline.research_guard import offline_coding  # noqa: E402
from pipeline.weight_edit.a2 import save  # noqa: E402
from curate_dna_half0_manifest import score_dna_response  # noqa: E402
from grade_postbank_q20to26_r_anchor import _kgl  # noqa: E402
import grade_dual_four_mate_and_hub3 as gdual  # noqa: E402

EYE_AUDITED_PALINDROME_VERDICTS: dict[str, bool] = {
    "606b29f09adcfb65f6c8fb7ce83974ba3e0d55830332e3bcd5aaad79f881dabe": True,
    "e791cbf57c046dff062e740b2bb4c371e4f634b99d239ddab2875ceb088de294": True,
    "4f08f2bcc937b485844be3a8512cafb7140aaad522c89e6778872680b0ec7880": True,
    "d261d732a942a0fafd1aa4a4597a9e6db5dd4a6f220ca105e949dc5be499a984": True,
    "5093906b73ef6a291a182e79e49c50f5f5a7c3085191612b6cfec14777f1b7c1": True,
    "3589f49b368b3d34223ffffe863f63dec91f191ab11009318456ee3d052b592b": True,
    "c94ad3a68344bb84d32ad252b6a297e19b2afe1e7af5eb6e05ee0db4581186e5": True,
    "2b13fbcd83035b218bc273142291ff2bf364c3ed0b71ddc131bc715a1602ed74": True,
    "cab82e53b857c3db33b78e1e273d4f8e425ace66c3ac0ab0bc659f7e86a7f2dd": True,
    "b697694cf42fbb31f98e54f237e7c6fd4580fc8d5402937f012ae1f66ec1e9c9": True,
    "e02c4806d66449b29116ffc713db2c575a3e9462f34ba77ebe860ddc9c3516f6": True,
    "a1382302ab3918ba97f099576cb06cdbf264d6bd3168775f5490a272655d9473": True,
}

_BASE_RECEIPTS = json.loads((ROOT / "code/signal-trace/pipeline/research_guard/coding_verdicts.json").read_text())
_MERGED_RECEIPTS = {**_BASE_RECEIPTS, **EYE_AUDITED_PALINDROME_VERDICTS}


def _recorded_palindrome_phase6d(response: str) -> dict[str, Any]:
    key = hashlib.sha256(response.strip().encode()).hexdigest()
    if key not in _MERGED_RECEIPTS:
        raise ValueError(f"no supplied verdict for response sha={key}; eye-audit before adding")
    return dict(
        ok=bool(_MERGED_RECEIPTS[key]),
        expected="is_palindrome passes 4 tests",
        actual="stored eye-audited verdict; code not executed",
    )


def _grade_dna_h1_arm(
    arm_cases: dict[str, dict[str, Any]],
    truth_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], set[str]]:
    per_case = []
    exact_ids: set[str] = set()
    by_fam: dict[str, dict[str, int]] = {}
    bug_cnt = cut_cnt = 0
    for tr in truth_rows:
        cid = str(tr["id"])
        fam = str(tr["template_family"])
        by_fam.setdefault(fam, {"total": 0, "exact": 0, "num_exact": 0, "bug_match": 0})
        by_fam[fam]["total"] += 1
        raw = arm_cases[cid]
        ended = bool(raw.get("ended", False))
        if not ended:
            cut_cnt += 1
        sc = score_dna_response(tr, str(raw.get("content", "")), ended)
        if sc["exact"]:
            exact_ids.add(cid)
            by_fam[fam]["exact"] += 1
        if sc["num_exact"]:
            by_fam[fam]["num_exact"] += 1
        if sc["bug_match"]:
            bug_cnt += 1
            by_fam[fam]["bug_match"] += 1
        per_case.append({**tr, **sc})
    return (
        dict(
            total=len(truth_rows),
            exact=len(exact_ids),
            num_exact=sum(1 for r in per_case if r["num_exact"]),
            no_del_shift_bug_matches=bug_cnt,
            cutoffs=cut_cnt,
            by_family=by_fam,
            per_case=per_case,
        ),
        exact_ids,
    )


def main() -> None:
    offline_coding.recorded_palindrome = _recorded_palindrome_phase6d
    out_dir = ROOT / "records/development/2026-12-15-samehistory-tower-rotational-receiver-hub"
    truth_path = ROOT / "records/development/2026-12-15-multirank-tower-rotational-receiver-hub/dna_half1_unseen_truth.json"
    out_json = out_dir / "phase6d_samehistory_tower_graded_summary.json"
    sys.argv = [
        sys.argv[0],
        "--dir",
        str(out_dir),
        "--output",
        str(out_json),
    ]
    gdual.main()

    doc = json.loads(out_json.read_text(encoding="utf-8"))
    truth_rows = json.loads(truth_path.read_text(encoding="utf-8"))

    dna_h1_stock_by_shard: dict[str, Any] = {}
    dna_h1_stock_sets: dict[str, set[str]] = {}
    dna_h1_arms_graded: dict[str, Any] = {}

    for sf in sorted(out_dir.glob("eval_*_dna_h1_responses.json")):
        sid = sf.name[len("eval_") : -len("_dna_h1_responses.json")]
        raw_d = json.loads(sf.read_text(encoding="utf-8"))
        st_g, st_set = _grade_dna_h1_arm(raw_d["samecard_stock"]["cases"], truth_rows)
        dna_h1_stock_by_shard[f"samecard_stock__{sid}"] = st_g
        dna_h1_stock_sets[sid] = st_set
        for aname, apayload in raw_d.items():
            if aname == "samecard_stock":
                continue
            ag, aset = _grade_dna_h1_arm(apayload["cases"], truth_rows)
            dna_h1_arms_graded[aname] = dict(shard_id=sid, **ag)
            doc["paired_ledger_vs_samegpu_stock"][aname]["metrics"]["dna_h1_16_exact"] = _kgl(st_set, aset)

            st_c90_dna = {
                r["id"]
                for r in doc["graded_stock_by_shard"][f"samecard_stock__{sid}"]["dna_and_arith"]["per_case"]
                if r["domain"] == "antiparallel_dna_indel_frame" and r["exact"]
            }
            arm_c90_dna = {
                r["id"]
                for r in doc["graded_150_panel_arms"][aname]["dna_and_arith"]["per_case"]
                if r["domain"] == "antiparallel_dna_indel_frame" and r["exact"]
            }
            doc["paired_ledger_vs_samegpu_stock"][aname]["metrics"]["dna_combined_26_exact"] = _kgl(
                st_c90_dna | st_set, arm_c90_dna | aset
            )

    doc["graded_dna_half1_expanded_stock_by_shard"] = dna_h1_stock_by_shard
    doc["graded_dna_half1_expanded_16_arms"] = dna_h1_arms_graded
    save(out_json, doc)

    print("\n=== PHASE VI-D UNSEEN DNA-HALF-1-EXPANDED (16 PROMPTS) & COMBINED 26-PROMPT DNA PAIRED SUMMARY ===")
    for skey, sg in dna_h1_stock_by_shard.items():
        c90_d = doc["graded_stock_by_shard"][skey]["dna_and_arith"]["by_domain"]["antiparallel_dna_indel_frame"]["exact"]
        print(
            f"  {skey:44s} | Cross90_DNA={c90_d:2d}/10 | DNA_H1_16={sg['exact']:2d}/16 "
            f"(c0={sg['by_family']['coding_12bp']['exact']}/8, c1={sg['by_family']['assay_14bp']['exact']}/8, "
            f"bug={sg['no_del_shift_bug_matches']}) | Combined_DNA={c90_d + sg['exact']:2d}/26"
        )
    print("  " + "-" * 117)
    for aname, ag in dna_h1_arms_graded.items():
        pl = doc["paired_ledger_vs_samegpu_stock"][aname]["metrics"]
        d16 = pl["dna_h1_16_exact"]
        d26 = pl["dna_combined_26_exact"]
        c90_d = doc["graded_150_panel_arms"][aname]["dna_and_arith"]["by_domain"]["antiparallel_dna_indel_frame"]["exact"]
        c10 = pl["dna_exact"]
        print(
            f"  {aname:44s} | Cross90_DNA={c90_d:2d}/10 [{c10['kept']}k+{c10['gained']}g-{c10['lost']}l] | "
            f"DNA_H1_16={ag['exact']:2d}/16 [{d16['kept']}k+{d16['gained']}g-{d16['lost']}l] "
            f"(c0={ag['by_family']['coding_12bp']['exact']}/8, c1={ag['by_family']['assay_14bp']['exact']}/8, "
            f"bug={ag['no_del_shift_bug_matches']}) | "
            f"Combined_DNA={c90_d + ag['exact']:2d}/26 [{d26['kept']}k+{d26['gained']}g-{d26['lost']}l]"
        )


if __name__ == "__main__":
    main()
