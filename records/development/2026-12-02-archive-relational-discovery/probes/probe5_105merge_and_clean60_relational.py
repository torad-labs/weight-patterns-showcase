#!/usr/bin/env python3
"""Stage 1A Probe 5:
1. 105-Merge Direct vs Inherited Anatomy across the L13/L14 Shared-KV Bottleneck in
   `same-input-successful-repairs` (attn_repair vs ffn_repair) vs `same-input-failed-repair`.
2. Natural Friction->Descent Cross-Talk in `descent-operand-identity/contrast/result.json` (9 flip vs 9 stable pairs):
   Does changing later friction Q leak into earlier descent specifically at Global Layers (L4, L9, L14, L19, L24, L29)?!
3. Spotless Clean-60-v2 Cross-Stage Trajectory Relational Check (`baseline/` Stock vs `harmony_v2` `cur-clean-merges/`).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
GLOBAL_LAYERS = {4, 9, 14, 19, 24, 29, 34}


def main() -> None:
    # ==================== 1. 105-MERGE DIRECT VS INHERITED ACROSS L0..34 ====================
    print("=== 1. 105-MERGE DIRECT VS INHERITED PROPAGATION (ATTN-REPAIR vs FFN-REPAIR vs FAILED EDIT) ===")
    succ_dir = ROOT / "studies/04-round-2-overlap/runs/same-input-successful-repairs"
    fail_dir = ROOT / "studies/04-round-2-overlap/runs/same-input-failed-repair/readout"
    a_npz = np.load(succ_dir / "attention_repair-all-cells.npz")
    f_npz = np.load(succ_dir / "ffn_repair-all-cells.npz")
    fl_npz = np.load(fail_dir / "fields.npz")

    # 105 merges per layer l in 0..34: 3*l = attn, 3*l+1 = ffn, 3*l+2 = ple!
    # Check mean over pre-fork common decoded rows (rows 172..244 -> check shape & indices!)
    a_dir = np.mean(a_npz["direct_turn_l2"][172:245], axis=0)      # (105,)
    a_inh = np.mean(a_npz["inherited_turn_l2"][172:245], axis=0)   # (105,)
    f_dir = np.mean(f_npz["direct_turn_l2"][172:245], axis=0)      # (105,)
    f_inh = np.mean(f_npz["inherited_turn_l2"][172:245], axis=0)   # (105,)
    fl_dir = np.mean(fl_npz["direct_turn"][172:245], axis=0)
    fl_inh = np.mean(fl_npz["inherited_turn"][172:245], axis=0)

    print(f"{'L':>2} {'Kind':<4} | {'AttnRep:Dir(a/f/p)':>22} {'AttnRep:Inh(a/f/p)':>22} | {'FFNRep:Dir(a/f/p)':>22} {'FFNRep:Inh(a/f/p)':>22}")
    print("-" * 106)
    for l in [0, 1, 4, 8, 9, 12, 13, 14, 15, 16, 19, 20, 24, 29, 30, 33, 34]:
        kind = "GLOB" if l in GLOBAL_LAYERS else "SLID"
        ad = f"{a_dir[3*l]:.4f}/{a_dir[3*l+1]:.4f}/{a_dir[3*l+2]:.4f}"
        ai = f"{a_inh[3*l]:.4f}/{a_inh[3*l+1]:.4f}/{a_inh[3*l+2]:.4f}"
        fd = f"{f_dir[3*l]:.4f}/{f_dir[3*l+1]:.4f}/{f_dir[3*l+2]:.4f}"
        fi = f"{f_inh[3*l]:.4f}/{f_inh[3*l+1]:.4f}/{f_inh[3*l+2]:.4f}"
        print(f"{l:2d} {kind:<4} | {ad:>22} {ai:>22} | {fd:>22} {fi:>22}")

    # Also check per-layer cosine between Attn-Repair and FFN-Repair in `same-input-operation-comparison` if stored!
    si_dir = ROOT / "studies/04-round-2-overlap/runs/same-input-operation-comparison"
    for jf in sorted(si_dir.glob("*.json")):
        obj = json.loads(jf.read_text())
        if isinstance(obj, dict):
            print(f"  {jf.name}: keys={list(obj.keys())[:8]}")

    # ==================== 2. GLOBAL vs SLIDING ATTENTION LEAKAGE IN THE 18 FRICTION PAIRS ====================
    print("\n=== 2. NATURAL FRICTION->DESCENT CROSS-TALK (`descent-operand-identity/contrast/result.json`) ===")
    ct = json.loads((ROOT / "studies/04-round-2-overlap/runs/descent-operand-identity/contrast/result.json").read_text())
    same_d, flip_d, same_f, flip_f = [], [], [], []
    for pair in ct["pairs"]:
        if pair.get("changed") != "loss":
            continue
        pl = pair.get("per_layer", {})
        if len(pl.get("descent", [])) == 35:
            if pair.get("same_local_convention"):
                same_d.append(pl["descent"])
                same_f.append(pl["friction"])
            else:
                flip_d.append(pl["descent"])
                flip_f.append(pl["friction"])
    same_d_m = np.mean(same_d, axis=0)
    flip_d_m = np.mean(flip_d, axis=0)
    same_f_m = np.mean(same_f, axis=0)
    flip_f_m = np.mean(flip_f, axis=0)
    print(f"Loaded {len(same_d)} stable-sign friction pairs vs {len(flip_d)} flipped-descent-sign friction pairs!")
    print("Layer-by-layer turn shift at EARLIER DESCENT when LATER FRICTION Q changes:")
    for l in range(35):
        tag = "<-- GLOBAL!" if l in GLOBAL_LAYERS else ("<-- SLID-KV!" if l == 13 else "")
        ratio = flip_d_m[l] / max(same_d_m[l], 1e-12)
        if l in {0, 2, 4, 8, 9, 12, 13, 14, 15, 16, 17, 19, 20, 24, 28, 29, 30, 32, 33, 34} or ratio > 1.8:
            print(f"  L{l:02d} | stable_desc={same_d_m[l]:.5f} | flip_desc={flip_d_m[l]:.5f} (flip/stable={ratio:5.2f}x) | stable_fric={same_f_m[l]:.5f} {tag}")


if __name__ == "__main__":
    main()
