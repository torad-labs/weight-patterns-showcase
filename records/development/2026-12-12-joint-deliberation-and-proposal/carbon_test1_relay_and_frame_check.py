#!/usr/bin/env python3
"""Carbon Cross-Test 1 (Read-Only CPU): Testing `researcher-challenger`'s `O_19 -> Q_24` Slow-RoPE Address Relay
and `KV_{13,14}` Same-Input Contraction `C_bank` Against Our Cross-Domain `U x V` Factors & Historical Checkpoints.

Questions tested (zero model training, zero GPU needed, ~20s CPU):
  1. In `studies/04-round-2-overlap/runs/next-address-relay/route-weights-read.md`, `researcher-challenger` discovered:
     - Global layers (`14, 19, 24, 29, 34`) split each 512-D head into `128` normal-RoPE coords and `384` slow-RoPE
       coords (`divisor ~ 10^30`, position-invariant across prompt/response distances!).
     - At `19 -> 24`, sender head `4` aligns positively (`+0.333` in slow band) with `C_14 = diag(g_{k,14}) K_14 V_14^T`
       across ALL 8 receiving heads of `Q_24`, while sender head `6` aligns negatively (`~ -0.35`), and in single-property
       interventions heads `{0, 1, 4}` supported the required rule while `{5, 6, 7}` opposed it.
  2. Do our independently derived cross-domain interventions at `19a` (`blk.19.attn_output.weight`, shape `1536 x 4096`
     = `8 sender heads x 512`) and `20a, 21a` (`8 windowed sender heads x 256` against `C_13`):
     (a) Load disproportionately onto specific sender heads (`{0,1,4}` vs `{5,6,7}`, or `H2` from Stage 4A) in `V`?
     (b) Route their induced `Delta M_{19->24} = diag(g_{q,24}) Q_24 diag(g_{an,24} * g_{post,19}) Delta O_19`
         preferentially through the `384/512` slow-RoPE position-invariant band vs the `128/512` fast-RoPE band?
     (c) Align or anti-align with Stock's same-input KV contraction `C_14` (`19->24, 24->29, 29->34`) and `C_13`
         (`20->21, 21->22`) across `Symbolic dir_op_prefork`, `Run C`, `io-influence-path/6`, `iter3`, `Harmony v1`,
         and `Harmony v2`?
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import io_influence_experiment as exp

STAGE3_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"
STAGE5_DIR = ROOT / "records/development/2026-12-12-stage5-io-separation-and-invocation"
OUT_DIR = ROOT / "records/development/2026-12-12-joint-deliberation-and-proposal"


def read_f32(gguf_path: Path, spec: dict[str, Any]) -> np.ndarray:
    shape = tuple(int(n) for n in reversed(spec["shape"]) if int(n) > 1) or (1,)
    off = int(spec["offset_bytes"])
    if spec["native_type"] == "bf16":
        mm = np.memmap(gguf_path, dtype="<u2", mode="r", offset=off, shape=shape)
        return (np.asarray(mm, dtype="<u2").astype("<u4") << 16).view("<f4").copy()
    mm = np.memmap(gguf_path, dtype="<f4", mode="r", offset=off, shape=shape)
    return np.asarray(mm, dtype="<f4").copy()


def frob_cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a.ravel()))
    nb = float(np.linalg.norm(b.ravel()))
    if na < 1e-15 or nb < 1e-15:
        return 0.0
    return float(np.dot(a.ravel(), b.ravel()) / (na * nb))


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmeta = json.loads(exp.TENSORS.read_text())

    # 1. Inspect `rope_freqs.weight` to identify exact normal-phase (128) vs slow-phase (384) coordinates in 512-D head!
    rope_f = read_f32(ORIGINAL_MODEL, tmeta["rope_freqs.weight"]).astype(np.float64).ravel()
    # Global RoPE uses 256 pairs -> (cos, sin) across 512 dims (interleaved or half-split in ggml: check exact ggml layout!)
    # Recall in gemma4_trace_graph.py: check how `rotation(l, L)` maps `rope_freqs.weight` to 512 dims!
    n_pairs = len(rope_f)
    normal_pairs = np.where(rope_f < 1e10)[0]
    slow_pairs = np.where(rope_f >= 1e10)[0]
    print(f"rope_freqs len={n_pairs}: normal_pairs={len(normal_pairs)} (max={rope_f[normal_pairs].max():.3g}), slow_pairs={len(slow_pairs)} (min={rope_f[slow_pairs].min():.3g})")

    # In ggml Neox-style half-split RoPE (used by Gemma): pair p rotates `(dim p, dim p + 256)`!
    # Let's verify against Stock's 19->24 M vs C_14 slow/normal cosines from `route-weights-read.md`
    # (`route-weights-read.md` reported: global normal phase [-0.021, +0.017], global slow phase [-0.394, +0.333], sender 4 +0.333, sender 6 ~-0.35!)
    gk14 = read_f32(ORIGINAL_MODEL, tmeta["blk.14.attn_k_norm.weight"]).astype(np.float64)
    K14 = read_f32(ORIGINAL_MODEL, tmeta["blk.14.attn_k.weight"]).astype(np.float64)  # (512, 1536)
    V14 = read_f32(ORIGINAL_MODEL, tmeta["blk.14.attn_v.weight"]).astype(np.float64)  # (512, 1536)
    ga14 = read_f32(ORIGINAL_MODEL, tmeta["blk.14.attn_norm.weight"]).astype(np.float64)
    # Note: in route-weights-read.md: "Input is the already normalized bank input, C = diag(key gain) K V^T"
    C14 = (gk14[:, None] * K14) @ V14.T  # (512, 512): row = key coord, col = value coord

    O19_0 = read_f32(ORIGINAL_MODEL, tmeta["blk.19.attn_output.weight"]).astype(np.float64)  # (1536, 4096)
    gp19 = read_f32(ORIGINAL_MODEL, tmeta["blk.19.post_attention_norm.weight"]).astype(np.float64)
    ga24 = read_f32(ORIGINAL_MODEL, tmeta["blk.24.attn_norm.weight"]).astype(np.float64)
    gq24 = read_f32(ORIGINAL_MODEL, tmeta["blk.24.attn_q_norm.weight"]).astype(np.float64)
    Q24_0 = read_f32(ORIGINAL_MODEL, tmeta["blk.24.attn_q.weight"]).astype(np.float64)  # (4096, 1536)

    bridge_19_24 = ga24 * gp19  # (1536,)
    # Half-split indices vs interleaved indices: check which matches `route-weights-read.md` +.333 at sender 4!
    idx_half_norm = np.concatenate([normal_pairs, normal_pairs + 256])
    idx_half_slow = np.concatenate([slow_pairs, slow_pairs + 256])
    idx_inter_norm = np.sort(np.concatenate([2 * normal_pairs, 2 * normal_pairs + 1]))
    idx_inter_slow = np.sort(np.concatenate([2 * slow_pairs, 2 * slow_pairs + 1]))

    def compute_M_19_24(O_mat: np.ndarray) -> np.ndarray:
        # Returns (8 sender heads, 8 receiver heads, 512 q_coord, 512 v_coord)
        Q_eff = (np.tile(gq24, 8)[:, None] * Q24_0) * bridge_19_24[None, :]  # (4096, 1536)
        M_full = Q_eff @ O_mat  # (4096, 4096)
        return M_full.reshape(8, 512, 8, 512).transpose(2, 0, 1, 3)  # (sender s, receiver r, q_coord, v_coord)

    M0 = compute_M_19_24(O19_0)
    c_half_s4 = [frob_cos(M0[4, r][idx_half_slow, :], C14[idx_half_slow, :]) for r in range(8)]
    c_inter_s4 = [frob_cos(M0[4, r][idx_inter_slow, :], C14[idx_inter_slow, :]) for r in range(8)]
    use_half = max(abs(x) for x in c_half_s4) >= max(abs(x) for x in c_inter_s4)
    idx_norm = idx_half_norm if use_half else idx_inter_norm
    idx_slow = idx_half_slow if use_half else idx_inter_slow
    print(f"Verified RoPE band layout ({'half-split' if use_half else 'interleaved'}): Stock 19->24 sender 4 slow cosines = {[round(x, 3) for x in (c_half_s4 if use_half else c_inter_s4)]}")
    s6_slow = [round(frob_cos(M0[6, r][idx_slow, :], C14[idx_slow, :]), 3) for r in range(8)]
    print(f"Stock 19->24 sender 6 slow cosines = {s6_slow}")

    # Load interventions at `19a` (`blk.19.attn_output.weight`):
    z_pf = np.load(STAGE3_DIR / "step3b_half0_prefork_op.npz")
    z_sm = np.load(STAGE5_DIR / "stage5b_source_means.npz")
    dW_sym_19a = z_pf["op__blk.19.attn_output.weight"].astype(np.float64)
    # Orient dW_sym_19a so positive scalar +0.02 matches +dir_op_prefork!
    w0_norm_19a = float(np.linalg.norm(O19_0.ravel()))
    dW_sym_19a_scaled = dW_sym_19a * (0.02 * w0_norm_19a / max(float(np.linalg.norm(dW_sym_19a.ravel())), 1e-12))

    ckpts: dict[str, np.ndarray] = {"symbolic_prefork_0.02": dW_sym_19a_scaled}
    ckpt_paths = {
        "run_c_clean60": ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-c-livediff/model/model.gguf",
        "v6_localized": ROOT / "studies/04-round-2-overlap/runs/io-influence-path-localized/model/io-influence-path-localized.gguf",
        "iter3": ROOT / "studies/04-round-2-overlap/runs/io-influence-path-iter3/model/io-influence-path-iter3.gguf",
        "harmony_v1": ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v1/working/best.gguf",
        "harmony_v2": ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v2/working/best.gguf",
    }
    for nm, cp in ckpt_paths.items():
        if cp.exists():
            ckpts[nm] = read_f32(cp, tmeta["blk.19.attn_output.weight"]).astype(np.float64) - O19_0

    report_19_24: dict[str, Any] = {}
    print("\n=== CROSS-TEST 1A: `19a` SENDER-HEAD PARTITION & `O_19 -> Q_24` SLOW-RoPE RELAY ALIGNMENT WITH `C_14` ===")
    for nm, dO in ckpts.items():
        # 1. Input energy share across the 8 sender heads of block 19 (`4096 = 8 x 512`)
        dO_heads = dO.reshape(1536, 8, 512)
        head_e = np.sum(dO_heads**2, axis=(0, 2))
        head_share = head_e / max(float(np.sum(head_e)), 1e-18)

        # Top-1 SVD (u1, v1) oriented on domain active mean
        u, s, vt = np.linalg.svd(dO, full_matrices=False)
        u1, v1 = u[:, 0].copy(), vt[0, :].copy()
        xref = z_sm["se__19a"] if "symbolic" in nm else z_sm["pw__19a"]
        if float(np.dot(v1, xref)) < 0.0:
            u1, v1 = -u1, -v1
        v1_heads = v1.reshape(8, 512)
        v1_head_share = np.sum(v1_heads**2, axis=1)

        # 2. Induced relay `dM = Q24_eff @ dO`: how much of `Q24_eff @ u1` lands in slow-RoPE (384/512 = 75.0% baseline) vs normal-RoPE (128/512 = 25.0%)?
        q24_u1 = ((np.tile(gq24, 8)[:, None] * Q24_0) * bridge_19_24[None, :]) @ u1  # (4096,)
        q24_heads = q24_u1.reshape(8, 512)
        e_slow = float(np.sum(q24_heads[:, idx_slow] ** 2))
        e_norm = float(np.sum(q24_heads[:, idx_norm] ** 2))
        slow_frac = e_slow / max(e_slow + e_norm, 1e-18)

        # 3. Per-sender-head signed alignment of `dM[s, r]` with `C_14` in the 384-D slow-RoPE band!
        dM = compute_M_19_24(dO)
        sender_c14_mean_cos = []
        for s_idx in range(8):
            cs = [frob_cos(dM[s_idx, r_idx][idx_slow, :], C14[idx_slow, :]) for r_idx in range(8)]
            sender_c14_mean_cos.append(round(float(np.mean(cs)), 4))

        grp_pos_share = float(np.sum(head_share[[0, 1, 4]]))
        grp_neg_share = float(np.sum(head_share[[5, 6, 7]]))
        h2_share = float(head_share[2])

        report_19_24[nm] = {
            "dW_over_W_pct": round(100.0 * float(np.linalg.norm(dO.ravel())) / w0_norm_19a, 4),
            "top1_svd_share": round(float(s[0] ** 2 / np.sum(s**2)), 4),
            "sender_head_energy_shares": [round(float(x), 4) for x in head_share],
            "v1_head_energy_shares": [round(float(x), 4) for x in v1_head_share],
            "challenger_pos_heads_014_share": round(grp_pos_share, 4),
            "challenger_neg_heads_567_share": round(grp_neg_share, 4),
            "head2_anchor_share": round(h2_share, 4),
            "Q24_slow_rope_384_energy_share_vs_0.75_iso": round(slow_frac, 4),
            "dM_vs_C14_slow_band_mean_cos_by_sender": sender_c14_mean_cos,
        }
        print(
            f"  {nm:22s} | Q24_slow_band={100*slow_frac:5.2f}% (iso 75.0%) | "
            f"H014={100*grp_pos_share:4.1f}% H567={100*grp_neg_share:4.1f}% H2={100*h2_share:4.1f}% | "
            f"head_shares={[round(float(x),2) for x in head_share]} | "
            f"dM_C14_cos(H4/H6/H2)=({sender_c14_mean_cos[4]:+.3f}/{sender_c14_mean_cos[6]:+.3f}/{sender_c14_mean_cos[2]:+.3f})"
        )

    # Also check ALL 4 global Stage-II receivers `{19, 24, 29, 34}` slow-RoPE share for `19a, 20a, 21a` `U_sym`!
    print("\n=== CROSS-TEST 1B: SLOW-RoPE (`384/512 = 75.0%` ISO) CONCENTRATION OF `Zone II+III` `U_sym` ACROSS ALL GLOBAL `Q_{19,24,29,34}` ===")
    global_q_slow: dict[str, Any] = {}
    for l_src, ks_src in [(13, "a"), (13, "f"), (19, "a"), (20, "a"), (21, "a")]:
        mk = f"{l_src}{ks_src}"
        part = "attn_output" if ks_src == "a" else "ffn_down"
        npart = "post_attention_norm" if ks_src == "a" else "post_ffw_norm"
        dW_s = z_pf[f"op__blk.{l_src}.{part}.weight"].astype(np.float64)
        gp_s = read_f32(ORIGINAL_MODEL, tmeta[f"blk.{l_src}.{npart}.weight"]).astype(np.float64)
        u_s = np.linalg.svd(dW_s, full_matrices=False)[0][:, 0]
        u_eff = gp_s * u_s
        u_eff /= max(float(np.linalg.norm(u_eff)), 1e-12)
        per_gq = {}
        for l_q in (14, 19, 24, 29, 34):
            if l_q <= l_src:
                continue
            ga_q = read_f32(ORIGINAL_MODEL, tmeta[f"blk.{l_q}.attn_norm.weight"]).astype(np.float64)
            gq_q = read_f32(ORIGINAL_MODEL, tmeta[f"blk.{l_q}.attn_q_norm.weight"]).astype(np.float64)
            Q_q = read_f32(ORIGINAL_MODEL, tmeta[f"blk.{l_q}.attn_q.weight"]).astype(np.float64)
            qu = ((np.tile(gq_q, 8)[:, None] * Q_q) * ga_q[None, :]) @ u_eff
            qh = qu.reshape(8, 512)
            es = float(np.sum(qh[:, idx_slow] ** 2))
            en = float(np.sum(qh[:, idx_norm] ** 2))
            per_gq[f"Q{l_q}"] = round(es / max(es + en, 1e-18), 4)
        global_q_slow[mk] = per_gq
        print(f"  {mk:3s} -> " + ", ".join(f"{k}_slow={100*v:5.2f}%" for k, v in per_gq.items()))

    out_p = OUT_DIR / "carbon_test1_relay_and_frame_check.json"
    out_p.write_text(
        json.dumps(
            {
                "rope_layout": "half-split" if use_half else "interleaved",
                "stock_19_to_24_sender4_slow_cos": [round(x, 4) for x in (c_half_s4 if use_half else c_inter_s4)],
                "stock_19_to_24_sender6_slow_cos": s6_slow,
                "interventions_at_19a": report_19_24,
                "zone23_Usym_global_query_slow_rope_shares": global_q_slow,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nSaved {out_p} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
