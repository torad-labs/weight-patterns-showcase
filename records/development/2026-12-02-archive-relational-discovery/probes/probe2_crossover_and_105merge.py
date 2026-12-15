#!/usr/bin/env python3
"""Stage 1A Probe 2:
1. Exact failure-mode autopsy of the P2 per-problem crossover (why harmony_v2 fixed 3/8 Stock failures
   yet broke 8/8 Stock exacts; why subspace_v2 flipped all 4 Tier-B noun paraphrases).
2. Internal geometry separating REPAIRED vs BROKEN vs PRESERVED problems inside each checkpoint.
3. Exact 105-merge (attn, ffn, ple) & L13/L14 shared-KV producer/consumer anatomy in
   `same-input-successful-repairs`, `same-input-failed-repair`, and `same-input-operation-comparison`.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RES_DIR = ROOT / "records/development/2026-12-02-faraday-p2-probe/results"
CIDS = ["stock", "stock_hint", "d1", "a2_path", "subspace_v2", "harmony_v2", "harmony_v1"]


def cos(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if (na > eps and nb > eps) else 0.0


def main() -> None:
    metas = {c: json.loads((RES_DIR / f"result_{c}.json").read_text()) for c in CIDS}
    tensors = {c: np.load(RES_DIR / f"tensors_{c}.npz") for c in CIDS}

    print("=== 1. AUTOPSY OF SPECIFIC SURPRISING CROSSOVERS (base_tail_300) ===")
    interesting = [
        ("harmony_v2", "p2a-01-m2-v6-d2-q15-h3", "Stock EXACT(61)->harmony_v2 OTH(113)"),
        ("harmony_v2", "p2a-03-m3-v6-d2-q14-h3", "Stock EXACT(94)->harmony_v2 OTH(190)"),
        ("harmony_v2", "p2a-05-m4-v5-d2-q18-h2", "Stock OTH(32)->harmony_v2 EXACT(112)"),
        ("harmony_v2", "p2a-06-m4-v8-d3-q24-h4", "Stock SUB(-16)->harmony_v2 EXACT(224)"),
        ("harmony_v2", "p2c-04-narr-m5-v6-d2-q19-h3", "Stock CAP->harmony_v2 EXACT(171)"),
        ("subspace_v2", "p2b-01-cart-m2-v6-d2-q15-h3", "Stock EXACT(61)->subspace_v2 OTH(-37)"),
        ("subspace_v2", "p2b-02-sled-m3-v6-d2-q14-h3", "Stock EXACT(94)->subspace_v2 OTH(-29)"),
        ("stock", "p2b-03-cart-m4-v8-d3-q24-h4", "Stock OTH(384) vs d1/a2_path EXACT(224)"),
        ("d1", "p2b-03-cart-m4-v8-d3-q24-h4", "d1 REPAIRED p2b-03"),
    ]
    for cid, pid, desc in interesting:
        pobj = next(p for p in metas[cid]["problems"] if p["id"] == pid)
        tail = pobj.get("base_tail_300", "").replace("\n", " | ")
        print(f"\n[{desc}] ({cid} / {pid}):")
        print(f"  truth: avail={pobj['behavioral']['base']['truth_avail']}, req={pobj['behavioral']['base']['truth_req']}, sub={pobj['behavioral']['base']['truth_avail_sub']}")
        print(f"  tail : {tail}")

    # 2. Check free-arms slopes dAvail/dE_d and dAvail/dQ across all 7 checkpoints!
    print("\n=== 2. EMPIRICAL BEHAVIORAL DERIVATIVES IN PASS A FREE ARMS (base vs plus_d vs plus_Q) ===")
    for cid in CIDS:
        sd_pos1 = sd_neg1 = sd_zero = sd_other = 0
        sq_neg1 = sq_pos1 = sq_zero = sq_other = 0
        n_valid_d = n_valid_q = 0
        for p in metas[cid]["problems"]:
            m_mass = int(p["id"].split("-m")[1].split("-")[0]) if "-m" in p["id"] else None
            # Better: get delta_E from truth_avail difference between plus_d and base!
            b_base = p["behavioral"]["base"]
            b_pd = p["behavioral"]["plus_d"]
            b_pq = p["behavioral"]["plus_Q"]
            de = b_pd["truth_avail"] - b_base["truth_avail"]
            if b_base["avail"] is not None and b_pd["avail"] is not None:
                n_valid_d += 1
                sl = (b_pd["avail"] - b_base["avail"]) / de
                if abs(sl - 1.0) < 0.05: sd_pos1 += 1
                elif abs(sl + 1.0) < 0.05: sd_neg1 += 1
                elif abs(sl) < 0.05: sd_zero += 1
                else: sd_other += 1
            if b_base["avail"] is not None and b_pq["avail"] is not None:
                n_valid_q += 1
                slq = (b_pq["avail"] - b_base["avail"]) / (-de)  # truth_avail_pq - base = -de, so dAvail/dQ:
                slq = (b_pq["avail"] - b_base["avail"]) / de
                if abs(slq + 1.0) < 0.05: sq_neg1 += 1
                elif abs(slq - 1.0) < 0.05: sq_pos1 += 1
                elif abs(slq) < 0.05: sq_zero += 1
                else: sq_other += 1
        print(
            f"  {cid:<12} | dAvail/dE_d (n={n_valid_d:2d}): +1={sd_pos1:2d}, -1={sd_neg1:2d}, 0(drop)={sd_zero:2d}, wild={sd_other:2d} "
            f"| dAvail/dQ (n={n_valid_q:2d}): -1(ok)={sq_neg1:2d}, +1={sq_pos1:2d}, 0={sq_zero:2d}, wild={sq_other:2d}"
        )

    # 3. Inspect `same-input-successful-repairs` + `same-input-failed-repair` + `same-input-operation-comparison`!
    print("\n=== 3. 105-MERGE ANATOMY OF DISJOINT REPAIRS (ATTN-ONLY vs FFN-ONLY vs FAILED EDIT) ===")
    si_dir = ROOT / "studies/04-round-2-overlap/runs/same-input-operation-comparison"
    succ_dir = ROOT / "studies/04-round-2-overlap/runs/same-input-successful-repairs"
    fail_dir = ROOT / "studies/04-round-2-overlap/runs/same-input-failed-repair/readout"

    pe = json.loads((si_dir / "prefix-effects.json").read_text())
    ce = json.loads((si_dir / "common-origin-effects.json").read_text())
    print("prefix-effects.json keys:", list(pe.keys()))
    for k, v in pe.items():
        if isinstance(v, (int, float, str)):
            print(f"  {k}: {v}")
        elif isinstance(v, dict):
            print(f"  {k}: dict keys={list(v.keys())[:8]}")
        elif isinstance(v, list):
            print(f"  {k}: list len={len(v)}, elem0={type(v[0]).__name__}")

    attn_npz = np.load(succ_dir / "attention_repair-all-cells.npz")
    ffn_npz = np.load(succ_dir / "ffn_repair-all-cells.npz")
    fail_reg = np.load(fail_dir / "registered-vectors.npz")
    fail_fld = np.load(fail_dir / "fields.npz")
    print("attention_repair-all-cells.npz:", {k: attn_npz[k].shape for k in attn_npz.files})
    print("ffn_repair-all-cells.npz:", {k: ffn_npz[k].shape for k in ffn_npz.files})
    print("failed registered-vectors.npz:", {k: fail_reg[k].shape for k in fail_reg.files})
    print("failed fields.npz:", {k: fail_fld[k].shape for k in fail_fld.files})


if __name__ == "__main__":
    main()
