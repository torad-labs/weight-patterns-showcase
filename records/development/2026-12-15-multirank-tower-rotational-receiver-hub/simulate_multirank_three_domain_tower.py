#!/usr/bin/env python3
"""Real-Scale (12.58M BF16 parameter) Mixed-Width Gemma 4 Hub-3 Phase VI-C Simulator:
Clean-Whitened Multi-Rank Operational Subspace (`k_op = 4`, `Theorems c1..c3`) &
Inductive 3-Domain Orthogonal-Complement `SO(d_h)` Rotational Tower (`U_3 ⊥ (U_1 ⊕ U_2)`, `Theorems c4..c7`).

Reads the REAL Stock Gemma 4 E2B BF16 weights (`blk.23/24/25.attn_q.weight`,
`blk.23/24/25.attn_q_norm.weight`, and `blk.13/14.attn_{k,k_norm,v}.weight`,
mixed widths `8` heads x `{256, 512, 256}` = `12,582,912` BF16 parameters) read-only,
executes exact `rms_norm` + `apply_rope` + `softmax` attention against frozen KV banks
`(13, 14)` and exact `ggml` BF16 RNE quantization across 3 seeds (`0, 1, 2`) on
verified 2-component disjoint splits (`hub.split_grouped_families`), and tests:

  1. Pillar 1 — Multi-Family Operational Subspace (`k_op = 4`) vs Rank-1 Centroid (`k_op = 1`)
     & Full-Space Nuisance Dead-Zone (`32`-D state = `4`-D cross-family operational manifold +
     `28`-D high-variance problem-number nuisance):
       - `D1_fullspace_tube_sod` (Phase VI `R1` analogue: `~60%+` Stock wrong items masked),
       - `D1_rank1_choked_sod` (Phase VI-B `R1b` analogue: 1D `u_op` misses secondary family modes
         and is choked after 1 step by `150x` smaller `v_star` denominator),
       - `D1_multirank_opsubspace_sod` (Phase VI-C `R1c` analogue: Clean-Whitened `k_op = 4`
         operational subspace + matched natural-variance units, `Theorems c1..c3`),
       - `D1_multirank_additive` (Phase VI-C `A1c` analogue: unconstrained additive control).
  2. Pillar 2 — Inductive 3-Domain Orthogonal-Complement `SO(d_h)` Tower (`Domain 1: Physics` +
     `Domain 2: Symbolic` + `Domain 3: DNA`):
       - `D12_orthocomp_sod` (`R5c`: `U_2 ⊥ U_1` on `D1_multirank_opsubspace_sod`),
       - `D123_unprojected_sod` (`R7_unproj`: unprojected Domain 3 composed onto `D12`, overwriting
         BOTH `U_1` and `U_2`, `Theorem c6`),
       - `D123_additive_composed` (`A3_composed`: `RMSNorm` denominator blowup across 3 domains),
       - `D123_joint_sod` (`R8_joint`: simultaneous un-decoupled 3-domain joint `SO(d_h)`),
       - `D123_orthocomp_tower_sod` (`R7c`: Domain 3 solved strictly inside `so((U_1 ⊕ U_2)^perp)`
         on top of `D12_orthocomp_sod`, `Theorems c4, c5, c7`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "code/signal-trace") not in sys.path:
    sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.paths import ORIGINAL_MODEL  # noqa: E402
from pipeline.weight_edit.a2 import from_bf16, to_bf16  # noqa: E402
from pipeline.weight_edit import postbank_multirank_tower_hub as mhub  # noqa: E402
from pipeline.weight_edit import postbank_orthocomp_hub as ohub  # noqa: E402
from pipeline.weight_edit import postbank_receiver_hub as hub  # noqa: E402


def read_gguf_tensor(tensors_meta: dict, name: str) -> np.ndarray:
    meta = tensors_meta[name]
    raw_shape = [int(s) for s in meta["shape"]]
    resident = tuple(n for n in reversed(raw_shape) if n > 1) or (1,)
    kind = str(meta["native_type"])
    offset = int(meta["offset_bytes"])
    if kind == "bf16":
        mm = np.memmap(ORIGINAL_MODEL, dtype="<u2", mode="r", offset=offset, shape=resident)
        return ((np.asarray(mm, dtype="<u2").astype("<u4")) << 16).view("<f4").copy()
    mm = np.memmap(ORIGINAL_MODEL, dtype="<f4", mode="r", offset=offset, shape=resident)
    return np.asarray(mm, dtype="<f4").copy()


def rms_norm_np(x: np.ndarray, gain: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x * inv_rms) * gain, inv_rms


def apply_rope_np(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    return np.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)


def apply_rope_adj_np(gy: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    half = gy.shape[-1] // 2
    ga, gb = gy[..., :half], gy[..., half:]
    return np.concatenate([ga * cos + gb * sin, -ga * sin + gb * cos], axis=-1)


def rms_norm_adj_np(gy: np.ndarray, x: np.ndarray, gain: np.ndarray, inv_rms: np.ndarray) -> np.ndarray:
    u = gy * gain
    s = x * inv_rms
    d = float(x.shape[-1])
    dot_su = np.sum(s * u, axis=-1, keepdims=True) / d
    return inv_rms * (u - s * dot_su)


def forward_head_vec(
    w_h: np.ndarray,
    q_gain: np.ndarray,
    cos_pos: np.ndarray,
    sin_pos: np.ndarray,
    x_in: np.ndarray,
    k_slots: np.ndarray,
    v_slots: np.ndarray,
    proj_out: np.ndarray,
) -> np.ndarray:
    q_proj = x_in @ w_h.T
    q_normed, _ = rms_norm_np(q_proj, q_gain, 1e-6)
    q_rope = apply_rope_np(q_normed, cos_pos, sin_pos)
    scores = np.einsum("nd,nsd->ns", q_rope, k_slots)
    scores_shift = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores_shift)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    mixed = np.einsum("ns,nsd->nd", probs, v_slots)
    return mixed @ proj_out


def vjp_head_dir(
    w_h: np.ndarray,
    q_gain: np.ndarray,
    cos_pos: np.ndarray,
    sin_pos: np.ndarray,
    x_in: np.ndarray,
    k_slots: np.ndarray,
    v_slots: np.ndarray,
    proj_out: np.ndarray,
    u_dirs: np.ndarray,  # (N, D_out)
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(q_proj, g_q_proj)` of shape `(N, d_h)` for directional VJP `<z_i, u_dirs_i>`."""
    q_proj = x_in @ w_h.T
    q_normed, inv_rms = rms_norm_np(q_proj, q_gain, 1e-6)
    q_rope = apply_rope_np(q_normed, cos_pos, sin_pos)
    scores = np.einsum("nd,nsd->ns", q_rope, k_slots)
    scores_shift = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores_shift)
    probs /= np.sum(probs, axis=-1, keepdims=True)

    # Scalar sensitivity per slot `val_u[n, s] = <v_slots[n, s] @ proj_out, u_dirs[n]>`:
    p_u = np.einsum("do,no->nd", proj_out, u_dirs)  # (N, d_h)
    val_u = np.einsum("nsd,nd->ns", v_slots, p_u)   # (N, S)
    mean_vu = np.sum(probs * val_u, axis=-1, keepdims=True)
    d_scores = probs * (val_u - mean_vu)            # (N, S)
    g_q_rope = np.einsum("ns,nsd->nd", d_scores, k_slots)
    g_q_norm = apply_rope_adj_np(g_q_rope, cos_pos, sin_pos)
    g_q_proj = rms_norm_adj_np(g_q_norm, q_proj, q_gain, inv_rms)
    return q_proj, g_q_proj


def bf16_quantize_heads(w_list: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    bits_list, f32_list = [], []
    for w in w_list:
        u2 = to_bf16(w.astype(np.float32))
        bits_list.append(u2)
        f32_list.append(from_bf16(u2).astype(np.float64))
    return bits_list, f32_list


def run_single_seed(
    seed: int,
    arch: hub.ArchitectureSpec,
    stock_hub: dict[int, tuple[np.ndarray, np.ndarray]],
    stock_banks: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    d_out = 32  # 4-D multi-family operational manifold (coords 0..3) + 28-D problem-number nuisance (coords 4..31)!
    k_op = 4
    heads_cfg = [
        (23, 256, 13, stock_hub[23][0][:256].astype(np.float64), stock_hub[23][1].astype(np.float64)),
        (24, 512, 14, stock_hub[24][0][:512].astype(np.float64), stock_hub[24][1].astype(np.float64)),
        (25, 256, 13, stock_hub[25][0][:256].astype(np.float64), stock_hub[25][1].astype(np.float64)),
    ]
    w0_heads = [cfg[3].copy() for cfg in heads_cfg]
    w0_bits, _ = bf16_quantize_heads(w0_heads)

    x_bg = rng.standard_normal((1600, 1536))
    x_bg /= np.sqrt(np.mean(x_bg * x_bg, axis=-1, keepdims=True) + 1e-6)
    cov_in = (x_bg.T @ x_bg) / float(len(x_bg))

    q_in_basis, _ = np.linalg.qr(rng.standard_normal((1536, 18)))
    b_d1 = (q_in_basis[:, :4].T) * math.sqrt(1536.0)   # 4 style-family modes in Domain 1!
    b_d2 = (q_in_basis[:, 4:8].T) * math.sqrt(1536.0)  # Domain 2 (`Symbolic`)
    b_d3 = (q_in_basis[:, 8:12].T) * math.sqrt(1536.0) # Domain 3 (`DNA`)
    b_sh = (q_in_basis[:, 12:14].T) * math.sqrt(1536.0)

    p_d1_heads, p_d2_ov_heads, p_d2_pp_heads, p_d3_ov_heads, p_d3_pp_heads = [], [], [], [], []
    w_star_d1, w_perp_d2, w_ov_d3, w_perp_d3 = [], [], [], []

    for h_idx, (layer, d_h, _, w0_h, _) in enumerate(heads_cfg):
        # Domain 1 uses 4 planes (`8` dims: cols 0..3 Stock query -> cols 4..7 target keys for the 4 family modes!)
        u1_init, _, _ = np.linalg.svd(w0_h @ b_d1.T, full_matrices=False)
        q1, _ = np.linalg.qr(np.column_stack([u1_init[:, :4], rng.standard_normal((d_h, 4))]))
        p1 = q1[:, :8]
        p_d1_heads.append(p1)
        s1 = np.zeros((8, 8))
        for m_i, ang in enumerate((0.62, -0.58, 0.54, -0.50)):
            s1[m_i, 4 + m_i] = ang
            s1[4 + m_i, m_i] = -ang
        pl1 = hub.subspace_rotation_plan(arch, layer, 0, p1 @ s1 @ p1.T, top_planes=4)
        w1_star = pl1.rotation @ w0_h
        w_star_d1.append(w1_star)

        # Domain 2 (`Symbolic`): orthogonal plane `p2_pp` in `p1^perp`, plus overlapping shortcut sharing `p1[:, 4:6]`
        raw2 = np.column_stack([w0_h @ b_d2[:2].T, rng.standard_normal((d_h, 6))])
        raw2 -= p1 @ (p1.T @ raw2)
        q2, _ = np.linalg.qr(raw2)
        p2_pp = q2[:, :4]
        p2_ov = np.column_stack([p1[:, 4:6], q2[:, 4:6]])
        p_d2_pp_heads.append(p2_pp)
        p_d2_ov_heads.append(p2_ov)
        s2 = np.zeros((4, 4))
        s2[0, 2], s2[2, 0] = 1.25, -1.25
        s2[1, 3], s2[3, 1] = -1.10, 1.10
        pl2 = hub.subspace_rotation_plan(arch, layer, 0, p2_pp @ s2 @ p2_pp.T, top_planes=2)
        w2_star = pl2.rotation @ w1_star
        w_perp_d2.append(w2_star)

        # Domain 3 (`DNA`):
        #   - `p3_ov` overlaps BOTH `p1[:, 6:7]` (Domain 1!) AND `p2_pp[:, 2:3]` (Domain 2!) (`Theorem c6`),
        #   - `p3_pp` sits strictly inside `(p1 ⊕ p2_pp)^perp` (`Theorems c4, c5`)!
        p12 = np.column_stack([p1, p2_pp])
        raw3 = np.column_stack([w0_h @ b_d3[:2].T, rng.standard_normal((d_h, 6))])
        raw3 -= p12 @ (p12.T @ raw3)
        q3, _ = np.linalg.qr(raw3)
        p3_pp = q3[:, :4]
        p3_ov = np.column_stack([p1[:, 6:7], p2_pp[:, 2:3], q3[:, 4:6]])
        p_d3_pp_heads.append(p3_pp)
        p_d3_ov_heads.append(p3_ov)

        s3 = np.zeros((4, 4))
        s3[0, 2], s3[2, 0] = 1.35, -1.35
        s3[1, 3], s3[3, 1] = -1.20, 1.20
        pl3_pp = hub.subspace_rotation_plan(arch, layer, 0, p3_pp @ s3 @ p3_pp.T, top_planes=2)
        pl3_ov = hub.subspace_rotation_plan(arch, layer, 0, p3_ov @ s3 @ p3_ov.T, top_planes=2)
        w_perp_d3.append(pl3_pp.rotation @ w2_star)
        w_ov_d3.append(pl3_ov.rotation @ w2_star)

    def build_multifamily_domain1(n_fit: int = 16, n_unseen: int = 24):
        """Domain 1 with 4 cross-family operational modes (`coords 0..3`) where disjoint folds excite
        different mixes of the 4 operational modes (low rank-1 centroid cosine, high rank-4 subspace affinity!),
        plus 28 high-variance problem-number nuisance coordinates (`coords 4..31`) masking `>= 60%` of full-space LOO!"""
        tmpls = [f"D1_F0_{i % 2}" if i < n_fit // 2 else f"D1_F1_{i % 2}" for i in range(n_fit)]
        sqs = [f"D1_SQ_{i}" for i in range(n_fit)]
        folds = list(hub.split_grouped_families(tmpls, sqs, n_folds=2))

        dom_rng = np.random.default_rng(1000 + seed)
        base_mem = dom_rng.standard_normal((10, 1536))
        base_mem /= np.sqrt(np.mean(base_mem * base_mem, axis=-1, keepdims=True) + 1e-6)

        def _make_split(n_obs: int, fold_balanced: bool):
            # Disjoint family mixture weights over the 4 operational modes:
            # First half emphasizes modes (0, 1) with signed mix on (2, 3); second half emphasizes (2, 3) with opposite sign on 1,
            # so a single 1D centroid collapses across families (`cos ~ 0.15`), while `span(modes 0..3)` transfers!
            mode_w = np.zeros((n_obs, 4))
            for i in range(n_obs):
                fam = i % 4 if not fold_balanced else (0 if i < n_obs // 4 else 1 if i < n_obs // 2 else 2 if i < 3 * n_obs // 4 else 3)
                if fam == 0:
                    mode_w[i] = [1.0, 0.45, 0.15, 0.10]
                elif fam == 1:
                    mode_w[i] = [0.35, -0.95, 0.20, -0.15]
                elif fam == 2:
                    mode_w[i] = [0.20, 0.15, 1.0, 0.40]
                else:
                    mode_w[i] = [0.15, -0.20, 0.35, -0.95]
            mode_w /= np.linalg.norm(mode_w, axis=-1, keepdims=True)

            x_w = (mode_w @ b_d1) + 0.70 * b_sh[0][None, :] + 0.18 * rng.standard_normal((n_obs, 1536))
            x_w /= np.sqrt(np.mean(x_w * x_w, axis=-1, keepdims=True) + 1e-6)
            x_c = 0.85 * (mode_w @ b_d1) + 0.70 * b_sh[0][None, :] + 0.20 * rng.standard_normal((n_obs, 1536))
            x_c /= np.sqrt(np.mean(x_c * x_c, axis=-1, keepdims=True) + 1e-6)

            per_head = []
            z_star = np.zeros((n_obs, d_out))
            for h_idx, (_, d_h, bank_l, w0_h, q_gain) in enumerate(heads_cfg):
                wk, wk_gain, wv = stock_banks[bank_l]
                ang = rng.uniform(-0.10, 0.10, size=(n_obs, d_h // 2))
                cp, sp = np.cos(ang), np.sin(ang)
                x_mem = base_mem[None, :, :] + 0.10 * rng.standard_normal((n_obs, 10, 1536))
                x_mem /= np.sqrt(np.mean(x_mem * x_mem, axis=-1, keepdims=True) + 1e-6)
                k_raw = np.einsum("nsi,di->nsd", x_mem, wk)
                k_n, _ = rms_norm_np(k_raw, wk_gain, 1e-6)
                k_sl = apply_rope_np(k_n, cp[:, None, :], sp[:, None, :])
                v_raw = np.einsum("nsi,di->nsd", x_mem, wv)
                v_sl, _ = rms_norm_np(v_raw, np.ones(d_h), 1e-6)

                # Plant 4 mode-specific target keys in slots 0..3 and 4 Stock distractor keys in slots 4..7:
                p_mat, _ = np.linalg.qr(dom_rng.standard_normal((d_h, d_out)))
                for m_k in range(4):
                    xm_proto = b_d1[m_k] + 0.70 * b_sh[0]
                    xm_proto /= math.sqrt(float(np.mean(xm_proto * xm_proto)) + 1e-6)
                    qs_m, _ = rms_norm_np(xm_proto[None, :] @ w_star_d1[h_idx].T, q_gain, 1e-6)
                    q0_m, _ = rms_norm_np(xm_proto[None, :] @ w0_h.T, q_gain, 1e-6)
                    qsr = apply_rope_np(np.repeat(qs_m, n_obs, axis=0), cp, sp)
                    q0r = apply_rope_np(np.repeat(q0_m, n_obs, axis=0), cp, sp)
                    us = qsr / np.maximum(np.linalg.norm(qsr, axis=-1, keepdims=True), 1e-8)
                    u0 = q0r / np.maximum(np.linalg.norm(q0r, axis=-1, keepdims=True), 1e-8)
                    ks_med = float(np.median(np.linalg.norm(k_sl, axis=-1)))
                    qn_med = float(np.median(np.linalg.norm(qsr, axis=-1)))
                    tl = 2.4 / max(ks_med * qn_med, 1e-8)
                    k_sl[:, m_k, :] = 0.35 * k_sl[:, m_k, :] + (tl * ks_med) * us
                    k_sl[:, 4 + m_k, :] = 0.35 * k_sl[:, 4 + m_k, :] + (0.85 * tl * ks_med) * u0
                    # Align value slot difference `v_{m_k} - v_{4+m_k}` with operational readout coord `m_k`:
                    v_sl[:, m_k, :] = +1.4 * p_mat[:, m_k][None, :]
                    v_sl[:, 4 + m_k, :] = -1.4 * p_mat[:, m_k][None, :]

                per_head.append((cp, sp, k_sl, v_sl, p_mat))
                z_star += forward_head_vec(w_star_d1[h_idx], q_gain, cp, sp, x_w, k_sl, v_sl, p_mat)

            # Build `n_c = n_obs` clean donors per wrong item (`clean_donor_stack` shape `(n_obs, n_obs, d_out)`):
            # In coords 0..3, matched donors match `z_star[i, :4]` up to small clean operational spread (`0.05`);
            # in coords 4..31 (`28` problem-number nuisance coords), donors carry large variance (`0.95`) that masks full-space `r_loo`!
            nuis_donors = 0.95 * rng.standard_normal((n_obs, d_out - 4))
            donor_stack = np.zeros((n_obs, n_obs, d_out))
            for i in range(n_obs):
                donor_stack[i, :, :4] = z_star[i, None, :4] + 0.06 * rng.standard_normal((n_obs, 4))
                donor_stack[i, :, 4:] = z_star[i, None, 4:] + nuis_donors
            w_nuis = np.zeros((n_obs, d_out))
            w_nuis[:, 4:] = 0.35 * rng.standard_normal((n_obs, d_out - 4))
            return x_w, x_c, per_head, z_star, donor_stack, w_nuis

        return folds, _make_split(n_fit, True), _make_split(n_unseen, False)

    def build_secondary_domain(
        dom_tag: str,
        seed_off: int,
        x_mix: np.ndarray,
        w_base_ref: list[np.ndarray],
        w_perp_teacher: list[np.ndarray],
        w_ov_teacher: list[np.ndarray] | None,
        amp_scale: float,
    ):
        """Build Domain 2 (`Symbolic`) or Domain 3 (`DNA`) with BOTH an overlapping shortcut key and an
        orthogonal-complement key so unprojected composition overwrites prior domain(s) while `so(U_locked^perp)` decouples cleanly!"""
        n_fit, n_unseen = 16, 24
        tmpls = [f"{dom_tag}_A_{i % 2}" if i < 8 else f"{dom_tag}_B_{i % 2}" for i in range(n_fit)]
        sqs = [f"{dom_tag}_SQ_{i}" for i in range(n_fit)]
        folds = list(hub.split_grouped_families(tmpls, sqs, n_folds=2))

        dom_rng = np.random.default_rng(seed_off + seed)
        base_mem = dom_rng.standard_normal((6, 1536))
        base_mem /= np.sqrt(np.mean(base_mem * base_mem, axis=-1, keepdims=True) + 1e-6)
        x_proto = x_mix / math.sqrt(float(np.mean(x_mix * x_mix)) + 1e-6)

        def _make_split(n_obs: int):
            amp = rng.uniform(0.82, 1.18, size=(n_obs, 1))
            xw = amp * x_proto[None, :] + 0.22 * rng.standard_normal((n_obs, 1536))
            xw /= np.sqrt(np.mean(xw * xw, axis=-1, keepdims=True) + 1e-6)
            per_head = []
            y_targ = np.zeros(n_obs)
            for h_idx, (_, d_h, bank_l, _, q_gain) in enumerate(heads_cfg):
                wk, wk_gain, wv = stock_banks[bank_l]
                ang = rng.uniform(-0.10, 0.10, size=(n_obs, d_h // 2))
                cp, sp = np.cos(ang), np.sin(ang)
                x_mem = base_mem[None, :, :] + 0.12 * rng.standard_normal((n_obs, 6, 1536))
                x_mem /= np.sqrt(np.mean(x_mem * x_mem, axis=-1, keepdims=True) + 1e-6)
                k_raw = np.einsum("nsi,di->nsd", x_mem, wk)
                k_n, _ = rms_norm_np(k_raw, wk_gain, 1e-6)
                k_sl = apply_rope_np(k_n, cp[:, None, :], sp[:, None, :])
                v_raw = np.einsum("nsi,di->nsd", x_mem, wv)
                v_sl, _ = rms_norm_np(v_raw, np.ones(d_h), 1e-6)
                v_sl = v_sl * amp_scale

                q_pp, _ = rms_norm_np(x_proto[None, :] @ w_perp_teacher[h_idx].T, q_gain, 1e-6)
                q_bs, _ = rms_norm_np(x_proto[None, :] @ w_base_ref[h_idx].T, q_gain, 1e-6)
                qppr = apply_rope_np(np.repeat(q_pp, n_obs, axis=0), cp, sp)
                qbsr = apply_rope_np(np.repeat(q_bs, n_obs, axis=0), cp, sp)
                upp = qppr / np.maximum(np.linalg.norm(qppr, axis=-1, keepdims=True), 1e-8)
                ubs = qbsr / np.maximum(np.linalg.norm(qbsr, axis=-1, keepdims=True), 1e-8)
                ks_s = float(np.median(np.linalg.norm(k_sl, axis=-1)))
                qn_s = float(np.median(np.linalg.norm(qppr, axis=-1)))
                tl = 2.3 / max(ks_s * qn_s, 1e-8)

                if w_ov_teacher is not None:
                    q_ov, _ = rms_norm_np(x_proto[None, :] @ w_ov_teacher[h_idx].T, q_gain, 1e-6)
                    qovr = apply_rope_np(np.repeat(q_ov, n_obs, axis=0), cp, sp)
                    uov = qovr / np.maximum(np.linalg.norm(qovr, axis=-1, keepdims=True), 1e-8)
                    k_sl[:, 0, :] = 0.35 * k_sl[:, 0, :] + (1.15 * tl * ks_s) * uov  # stronger overlapping shortcut!
                    k_sl[:, 1, :] = 0.35 * k_sl[:, 1, :] + (1.02 * tl * ks_s) * upp  # clean orthogonal route!
                    k_sl[:, 2, :] = 0.35 * k_sl[:, 2, :] + (0.85 * tl * ks_s) * ubs
                else:
                    k_sl[:, 0, :] = 0.35 * k_sl[:, 0, :] + (1.05 * tl * ks_s) * upp
                    k_sl[:, 2, :] = 0.35 * k_sl[:, 2, :] + (0.85 * tl * ks_s) * ubs

                u_out = dom_rng.standard_normal((d_h, 1))
                u_out /= np.linalg.norm(u_out)
                v_sl[:, 0, :] = +1.5 * amp_scale * u_out[:, 0][None, :]
                v_sl[:, 1, :] = +1.5 * amp_scale * u_out[:, 0][None, :]
                v_sl[:, 2, :] = -1.5 * amp_scale * u_out[:, 0][None, :]
                per_head.append((cp, sp, k_sl, v_sl, u_out))
                y_targ += forward_head_vec(w_perp_teacher[h_idx], q_gain, cp, sp, xw, k_sl, v_sl, u_out)[:, 0]
            return xw, per_head, y_targ

        return folds, _make_split(n_fit), _make_split(n_unseen)

    d1_folds, d1_fit, d1_unseen = build_multifamily_domain1()
    # Overlapping Domain-2 teacher for `D2` (`Symbolic`):
    w_ov_d2 = []
    for h_idx, (layer, _, _, _, _) in enumerate(heads_cfg):
        p2_ov = p_d2_ov_heads[h_idx]
        s2o = np.zeros((4, 4))
        s2o[0, 2], s2o[2, 0] = 1.30, -1.30
        s2o[1, 3], s2o[3, 1] = -1.15, 1.15
        pl2o = hub.subspace_rotation_plan(arch, layer, 0, p2_ov @ s2o @ p2_ov.T, top_planes=2)
        w_ov_d2.append(pl2o.rotation @ w_star_d1[h_idx])

    d2_folds, d2_fit, d2_unseen = build_secondary_domain(
        "D2", 2000, 0.70 * b_d1[0] + 0.95 * b_d2[0] + 0.60 * b_sh[0], w_star_d1, w_perp_d2, w_ov_d2, 3.2
    )
    d3_folds, d3_fit, d3_unseen = build_secondary_domain(
        "D3", 3000, 0.65 * b_d1[3] + 0.65 * b_d2[1] + 0.95 * b_d3[0] + 0.55 * b_sh[1], w_perp_d2, w_perp_d3, w_ov_d3, 3.0
    )

    def eval_d1(w_heads: list[np.ndarray], split_data) -> tuple[np.ndarray, np.ndarray]:
        xw, xc, ph, _, _, w_nuis = split_data
        zw = w_nuis.copy()
        zc = np.zeros((len(xc), d_out))
        for h_idx, (_, _, _, _, q_gain) in enumerate(heads_cfg):
            cp, sp, ks, vs, pm = ph[h_idx]
            zw += forward_head_vec(w_heads[h_idx], q_gain, cp, sp, xw, ks, vs, pm)
            zc += forward_head_vec(w_heads[h_idx], q_gain, cp, sp, xc, ks, vs, pm)
        return zw, zc

    def eval_secondary(w_heads: list[np.ndarray], split_data) -> np.ndarray:
        xw, ph, _ = split_data
        y = np.zeros(len(xw))
        for h_idx, (_, _, _, _, q_gain) in enumerate(heads_cfg):
            cp, sp, ks, vs, uo = ph[h_idx]
            y += forward_head_vec(w_heads[h_idx], q_gain, cp, sp, xw, ks, vs, uo)[:, 0]
        return y

    zw0_fit, zc0_fit = eval_d1(w0_heads, d1_fit)
    _, _, _, z1_star_fit, d1_donors_fit, _ = d1_fit
    n_w_fit, n_c_fit, _ = d1_donors_fit.shape
    loo_fac = (float(n_c_fit) / float(n_c_fit - 1)) ** 2
    mu_d1_fit = np.mean(d1_donors_fit, axis=1)
    c_loo_sq_full = float(
        np.mean(loo_fac * np.mean(np.sum((d1_donors_fit - mu_d1_fit[:, None, :]) ** 2, axis=-1), axis=1))
    )
    r_loo_full = math.sqrt(c_loo_sq_full)
    c_unit_loo_var = c_loo_sq_full / float(d_out)
    v_star_small = c_unit_loo_var / 150.0  # matches Phase VI-B `0.90 / 0.006087 ~ 148x`!

    stock_full_masked = int(np.sum(np.linalg.norm(mu_d1_fit - zw0_fit, axis=-1) <= r_loo_full))

    # Compare 1D operational axis vs Clean-Whitened Multi-Rank (`k_op = 4`) operational subspace across folds!
    tr0, tr1 = d1_folds[0][0], d1_folds[1][0]
    op1_f0 = ohub.fit_vocabulary_free_operational_axis(
        np.vstack([np.mean(d1_donors_fit[tr0][:, tr0], axis=0), zw0_fit[tr0]]),
        np.array([True] * len(tr0) + [False] * len(tr0)),
        np.arange(2 * len(tr0)),
    )
    op1_f1 = ohub.fit_vocabulary_free_operational_axis(
        np.vstack([np.mean(d1_donors_fit[tr1][:, tr1], axis=0), zw0_fit[tr1]]),
        np.array([True] * len(tr1) + [False] * len(tr1)),
        np.arange(2 * len(tr1)),
    )
    fold_cos_1d = abs(float(np.dot(op1_f0["u_op"], op1_f1["u_op"])))

    mr_full = mhub.fit_clean_whitened_multirank_operational_subspace(d1_donors_fit, zw0_fit, rank_op=k_op)
    mr_f0 = mhub.fit_clean_whitened_multirank_operational_subspace(d1_donors_fit[tr0][:, tr0], zw0_fit[tr0], rank_op=k_op)
    mr_f1 = mhub.fit_clean_whitened_multirank_operational_subspace(d1_donors_fit[tr1][:, tr1], zw0_fit[tr1], rank_op=k_op)
    fold_aff_mr = mhub.subspace_affinity_metrics(mr_f0["u_op_basis"], mr_f1["u_op_basis"])
    stock_mr_masked = int(
        np.sum(np.linalg.norm(mr_full["mu_donor_op"] - mr_full["wrong_orig_op"], axis=-1) <= mr_full["r_op_subspace_loo"])
    )

    op1_full = ohub.fit_vocabulary_free_operational_axis(
        np.vstack([np.mean(d1_donors_fit, axis=0), zw0_fit]),
        np.array([True] * n_c_fit + [False] * n_w_fit),
        np.arange(n_c_fit + n_w_fit),
    )

    ridge_grid = (0.1, 1.0, 10.0)
    dose_grid = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)

    def qcov_for(w_heads: list[np.ndarray]) -> dict[int, np.ndarray]:
        return {h_i: 0.5 * (w_heads[h_i] @ cov_in @ w_heads[h_i].T + (w_heads[h_i] @ cov_in @ w_heads[h_i].T).T) for h_i in range(3)}

    def solve_d1_variant(mode: str, solver_kind: str) -> tuple[list[np.ndarray], list[np.ndarray], list[hub.RotationPlan], int]:
        cur_w = [w.copy() for w in w0_heads]
        cur_bits, cur_w = bf16_quantize_heads(cur_w)
        cum_plans = [hub.RotationPlan(heads_cfg[i][0], 0, heads_cfg[i][1], np.eye(heads_cfg[i][1]), active_rank=0, complement_action="identity") for i in range(3)]

        def _obj(wh: list[np.ndarray]) -> float:
            zw, zc = eval_d1(wh, d1_fit)
            c_dr = float(np.mean((zc - zc0_fit) ** 2))
            if mode == "full_tube":
                d_n = np.linalg.norm(mu_d1_fit - zw, axis=-1)
                w_ex = float(np.mean(np.maximum(0.0, d_n - r_loo_full) ** 2)) / float(d_out)
                return w_ex + c_dr
            if mode == "rank1_choked":
                u1 = op1_full["u_op"]
                gaps = np.abs((mu_d1_fit - zw) @ u1)
                w_ex = float(np.mean(np.maximum(0.0, gaps - op1_full["r_op_loo"]) ** 2))
                c_op = float(np.mean(((zc - zc0_fit) @ u1) ** 2))
                return (w_ex + c_op) / op1_full["op_loo_var"] + (c_dr / v_star_small)
            u_b = mr_full["u_op_basis"]
            d_op = np.linalg.norm((mu_d1_fit - zw) @ u_b, axis=-1)
            w_ex = float(np.mean(np.maximum(0.0, d_op - mr_full["r_op_subspace_loo"]) ** 2))
            c_op = float(np.mean(np.sum(((zc - zc0_fit) @ u_b) ** 2, axis=-1)))
            return mhub.matched_natural_variance_objective(
                w_ex, c_op, mr_full["op_subspace_loo_var"], c_dr, c_unit_loo_var
            )

        best_o = _obj(cur_w)
        best_bits, best_w, best_plans = cur_bits, cur_w, list(cum_plans)
        stale, steps = 0, 0
        while steps < 8:
            steps += 1
            zw, _ = eval_d1(cur_w, d1_fit)
            if mode == "full_tube":
                df = mu_d1_fit - zw
                dn = np.linalg.norm(df, axis=-1)
                ud = df / np.maximum(dn[:, None], 1e-12)
                yv = np.maximum(0.0, dn - r_loo_full)
            elif mode == "rank1_choked":
                u1 = op1_full["u_op"]
                gp = (mu_d1_fit - zw) @ u1
                ud = np.repeat(u1[None, :], len(zw), axis=0)
                yv = np.sign(gp) * np.maximum(0.0, np.abs(gp) - op1_full["r_op_loo"])
            else:
                u_b = mr_full["u_op_basis"]
                df_op = (mu_d1_fit - zw) @ u_b
                dn_op = np.linalg.norm(df_op, axis=-1)
                ud = (df_op / np.maximum(dn_op[:, None], 1e-12)) @ u_b.T
                yv = np.maximum(0.0, dn_op - mr_full["r_op_subspace_loo"])

            xw_f, _, ph_f, _, _, _ = d1_fit
            cm = np.eye(len(yv))
            tv = np.zeros(len(yv), dtype=np.int64)
            rf_map, add_map = {}, {}
            for h_i, (_, _, _, _, q_gain) in enumerate(heads_cfg):
                cp, sp, ks, vs, pm = ph_f[h_i]
                qp, gq = vjp_head_dir(cur_w[h_i], q_gain, cp, sp, xw_f, ks, vs, pm, ud)
                rf_map[h_i] = (gq, qp)
                add_map[h_i] = (gq, xw_f)

            best_lam, best_cv = ridge_grid[-1], float("inf")
            qc = qcov_for(cur_w)
            for lam in ridge_grid:
                cve = 0.0
                for tr_i, va_i in d1_folds:
                    if solver_kind == "additive":
                        rs = hub.fit_task_gram(add_map, cm, tv, yv, tr_i, lam)
                    else:
                        rs = hub.fit_bivector_cayley_gram(rf_map, cm, tv, yv, tr_i, lam, query_covariances=qc, top_planes=4)
                    cve += float(np.mean((rs["prediction"][va_i] - yv[va_i]) ** 2))
                if cve < best_cv:
                    best_cv, best_lam = cve, lam

            if solver_kind == "additive":
                ff = hub.fit_task_gram(add_map, cm, tv, yv, np.arange(len(yv)), best_lam)
            else:
                ff = hub.fit_bivector_cayley_gram(rf_map, cm, tv, yv, np.arange(len(yv)), best_lam, query_covariances=qc, top_planes=4)

            c_best_o = float("inf")
            c_bits, c_w, c_plans = cur_bits, cur_w, list(cum_plans)
            for dose in dose_grid:
                if solver_kind == "additive":
                    prop = [cur_w[i] + dose * ff["delta"][i] for i in range(3)]
                    cb, cw = bf16_quantize_heads(prop)
                    cpl = list(cum_plans)
                else:
                    cpl = []
                    prop = []
                    for i in range(3):
                        sp_i = hub.subspace_rotation_plan(arch, heads_cfg[i][0], 0, dose * ff["skew"][i], top_planes=4)
                        cp_i = hub.compose_rotation_plans(sp_i, cum_plans[i], arch)
                        cpl.append(cp_i)
                        prop.append(cp_i.rotation @ w0_heads[i])
                    cb, cw = bf16_quantize_heads(prop)
                ov = _obj(cw)
                if ov < c_best_o:
                    c_best_o, c_bits, c_w, c_plans = ov, cb, cw, cpl

            changed = sum(int(np.count_nonzero(c_bits[i] != cur_bits[i])) for i in range(3))
            if c_best_o < best_o - 1e-7:
                best_o, best_bits, best_w, best_plans = c_best_o, c_bits, c_w, c_plans
                stale = 0
            else:
                stale += 1
            cur_bits, cur_w, cum_plans = c_bits, c_w, c_plans
            if changed == 0 or stale >= 2:
                break
        return best_bits, best_w, best_plans, steps

    b_r1, w_r1, pl_r1, st_r1 = solve_d1_variant("full_tube", "cayley")
    b_r1b, w_r1b, pl_r1b, st_r1b = solve_d1_variant("rank1_choked", "cayley")
    b_r1c, w_r1c, pl_r1c, st_r1c = solve_d1_variant("multirank_op", "cayley")
    b_a1c, w_a1c, _, st_a1c = solve_d1_variant("multirank_op", "additive")

    def solve_secondary_on_base(
        base_plans: list[hub.RotationPlan],
        locked_list_per_head: list[list[np.ndarray]] | None,
        folds_s,
        fit_s,
        solver_kind: str = "cayley",
        base_w_override: list[np.ndarray] | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[hub.RotationPlan], list[hub.RotationPlan]]:
        locked_map = None
        if locked_list_per_head is not None:
            locked_map = {
                i: mhub.merge_orthogonal_locked_bases(locked_list_per_head[i], heads_cfg[i][1])
                for i in range(3)
            }
        if base_w_override is not None:
            cur_bits, cur_w = bf16_quantize_heads(base_w_override)
        else:
            cur_bits, cur_w = bf16_quantize_heads([base_plans[i].rotation @ w0_heads[i] for i in range(3)])
        cum_step = [hub.RotationPlan(heads_cfg[i][0], 0, heads_cfg[i][1], np.eye(heads_cfg[i][1]), active_rank=0, complement_action="identity") for i in range(3)]
        xw_s, ph_s, yt_s = fit_s
        best_o = float(np.mean((yt_s - eval_secondary(cur_w, fit_s)) ** 2))
        best_bits, best_w, best_step = cur_bits, cur_w, list(cum_step)
        stale = 0
        for _ in range(2):
            yn = eval_secondary(cur_w, fit_s)
            yv = yt_s - yn
            ud = np.ones((len(yv), 1))
            cm, tv = np.eye(len(yv)), np.zeros(len(yv), dtype=np.int64)
            rf_m, add_m = {}, {}
            for i, (_, _, _, _, q_gain) in enumerate(heads_cfg):
                cp, sp, ks, vs, uo = ph_s[i]
                qp, gq = vjp_head_dir(cur_w[i], q_gain, cp, sp, xw_s, ks, vs, uo, ud)
                rf_m[i], add_m[i] = (gq, qp), (gq, xw_s)
            qc = qcov_for(cur_w)
            best_lam, best_cv = ridge_grid[-1], float("inf")
            for lam in ridge_grid:
                cve = 0.0
                for tr_i, va_i in folds_s:
                    if solver_kind == "additive":
                        rs = hub.fit_task_gram(add_m, cm, tv, yv, tr_i, lam)
                    else:
                        rs = ohub.fit_orthocomp_bivector_cayley_gram(
                            rf_m, cm, tv, yv, tr_i, lam, locked_bases=locked_map, query_covariances=qc, top_planes=2
                        )
                    cve += float(np.mean((rs["prediction"][va_i] - yv[va_i]) ** 2))
                if cve < best_cv:
                    best_cv, best_lam = cve, lam
            if solver_kind == "additive":
                ff = hub.fit_task_gram(add_m, cm, tv, yv, np.arange(len(yv)), best_lam)
            else:
                ff = ohub.fit_orthocomp_bivector_cayley_gram(
                    rf_m, cm, tv, yv, np.arange(len(yv)), best_lam, locked_bases=locked_map, query_covariances=qc, top_planes=2
                )
            c_best_o = float("inf")
            c_bits, c_w, c_step = cur_bits, cur_w, list(cum_step)
            for dose in dose_grid:
                if solver_kind == "additive":
                    prop = [cur_w[i] + dose * ff["delta"][i] for i in range(3)]
                    cb, cw = bf16_quantize_heads(prop)
                    cst = list(cum_step)
                else:
                    cst, prop = [], []
                    for i in range(3):
                        if locked_map is not None:
                            sp_i = ohub.orthocomp_rotation_plan(arch, heads_cfg[i][0], 0, dose * ff["skew"][i], locked_map[i], top_planes=2)
                        else:
                            sp_i = hub.subspace_rotation_plan(arch, heads_cfg[i][0], 0, dose * ff["skew"][i], top_planes=2)
                        cp_s = hub.compose_rotation_plans(sp_i, cum_step[i], arch)
                        cst.append(cp_s)
                        tot_i = hub.compose_rotation_plans(cp_s, base_plans[i], arch)
                        prop.append(tot_i.rotation @ w0_heads[i])
                    cb, cw = bf16_quantize_heads(prop)
                ov = float(np.mean((yt_s - eval_secondary(cw, fit_s)) ** 2))
                if ov < c_best_o:
                    c_best_o, c_bits, c_w, c_step = ov, cb, cw, cst
            if c_best_o < best_o - 1e-7:
                best_o, best_bits, best_w, best_step = c_best_o, c_bits, c_w, c_step
                stale = 0
            else:
                stale += 1
            cur_bits, cur_w, cum_step = c_bits, c_w, c_step
            if stale >= 2:
                break
        tot_plans = [hub.compose_rotation_plans(best_step[i], base_plans[i], arch) for i in range(3)]
        return best_bits, best_w, best_step, tot_plans

    u1_bases = [[ohub.active_rotation_basis(pl_r1c[i].rotation)] for i in range(3)]
    b_d12, w_d12, step_d2_perp, pl_d12 = solve_secondary_on_base(pl_r1c, u1_bases, d2_folds, d2_fit)
    u12_bases = [
        [ohub.active_rotation_basis(pl_r1c[i].rotation), ohub.active_rotation_basis(step_d2_perp[i].rotation)]
        for i in range(3)
    ]

    # 3-Domain Tower (`R7c`, locked in `(U_1 ⊕ U_2)^perp`) vs Unprojected 3rd Domain (`R7_unproj`) vs Composed Additive (`A3`):
    b_tower, w_tower, step_d3_perp, pl_tower = solve_secondary_on_base(pl_d12, u12_bases, d3_folds, d3_fit)
    b_unproj3, w_unproj3, step_d3_unproj, pl_unproj3 = solve_secondary_on_base(pl_d12, None, d3_folds, d3_fit)
    _, w_add12, _, _ = solve_secondary_on_base(pl_r1c, None, d2_folds, d2_fit, solver_kind="additive", base_w_override=w_a1c)
    b_add123, w_add123, _, _ = solve_secondary_on_base(pl_r1c, None, d3_folds, d3_fit, solver_kind="additive", base_w_override=w_add12)

    # Simultaneous 3-domain un-decoupled Joint `SO(d_h)` (`R8_joint`, `top_planes = 8`):
    cur_jw = [w.copy() for w in w0_heads]
    _, cur_jw = bf16_quantize_heads(cur_jw)
    cum_jp = [hub.RotationPlan(heads_cfg[i][0], 0, heads_cfg[i][1], np.eye(heads_cfg[i][1]), active_rank=0, complement_action="identity") for i in range(3)]
    for _ in range(3):
        zw_j, _ = eval_d1(cur_jw, d1_fit)
        u_b = mr_full["u_op_basis"]
        df_op = (mu_d1_fit - zw_j) @ u_b
        dn_op = np.linalg.norm(df_op, axis=-1)
        ud1 = (df_op / np.maximum(dn_op[:, None], 1e-12)) @ u_b.T
        y1 = np.maximum(0.0, dn_op - mr_full["r_op_subspace_loo"])
        y2 = d2_fit[2] - eval_secondary(cur_jw, d2_fit)
        y3 = d3_fit[2] - eval_secondary(cur_jw, d3_fit)
        y_all = np.concatenate([y1, y2, y3])
        tv_all = np.array([0] * len(y1) + [1] * len(y2) + [2] * len(y3), dtype=np.int64)
        cm_all = np.eye(len(y_all))
        rf_j = {}
        for i, (_, _, _, _, q_gain) in enumerate(heads_cfg):
            cp1, sp1, ks1, vs1, pm1 = d1_fit[2][i]
            qp1, gq1 = vjp_head_dir(cur_jw[i], q_gain, cp1, sp1, d1_fit[0], ks1, vs1, pm1, ud1)
            cp2, sp2, ks2, vs2, uo2 = d2_fit[1][i]
            qp2, gq2 = vjp_head_dir(cur_jw[i], q_gain, cp2, sp2, d2_fit[0], ks2, vs2, uo2, np.ones((len(y2), 1)))
            cp3, sp3, ks3, vs3, uo3 = d3_fit[1][i]
            qp3, gq3 = vjp_head_dir(cur_jw[i], q_gain, cp3, sp3, d3_fit[0], ks3, vs3, uo3, np.ones((len(y3), 1)))
            rf_j[i] = (np.vstack([gq1, gq2, gq3]), np.vstack([qp1, qp2, qp3]))
        ff_j = hub.fit_bivector_cayley_gram(
            rf_j, cm_all, tv_all, y_all, np.arange(len(y_all)), 1.0, query_covariances=qcov_for(cur_jw), top_planes=8
        )
        nxt_jp, prop_j = [], []
        for i in range(3):
            sp_j = hub.subspace_rotation_plan(arch, heads_cfg[i][0], 0, 1.0 * ff_j["skew"][i], top_planes=8)
            cp_j = hub.compose_rotation_plans(sp_j, cum_jp[i], arch)
            nxt_jp.append(cp_j)
            prop_j.append(cp_j.rotation @ w0_heads[i])
        _, cur_jw = bf16_quantize_heads(prop_j)
        cum_jp = nxt_jp

    # Evaluate strictly on UNSEEN splits across all 3 domains + `RMSNorm` denominator drift + subspace tower diagnostics!
    zw0_u, _ = eval_d1(w0_heads, d1_unseen)
    y2_0_u = eval_secondary(w0_heads, d2_unseen)
    y3_0_u = eval_secondary(w0_heads, d3_unseen)
    z1_star_u = d1_unseen[3]
    y2_star_u = d2_unseen[2]
    y3_star_u = d3_unseen[2]

    def unseen_metrics(wh: list[np.ndarray]) -> dict[str, float]:
        zw_u, _ = eval_d1(wh, d1_unseen)
        y2_u = eval_secondary(wh, d2_unseen)
        y3_u = eval_secondary(wh, d3_unseen)
        d1_0 = float(np.mean(np.sum((z1_star_u[:, :4] - zw0_u[:, :4]) ** 2, axis=-1)))
        d1_1 = float(np.mean(np.sum((z1_star_u[:, :4] - zw_u[:, :4]) ** 2, axis=-1)))
        d2_0 = float(np.mean((y2_star_u - y2_0_u) ** 2))
        d2_1 = float(np.mean((y2_star_u - y2_u) ** 2))
        d3_0 = float(np.mean((y3_star_u - y3_0_u) ** 2))
        d3_1 = float(np.mean((y3_star_u - y3_u) ** 2))
        denom_dr = 0.0
        for i in range(3):
            n0 = np.linalg.norm(x_bg[:256] @ w0_heads[i].T, axis=-1)
            n1 = np.linalg.norm(x_bg[:256] @ wh[i].T, axis=-1)
            denom_dr = max(denom_dr, 100.0 * float(np.max(np.abs(n1 - n0) / np.maximum(n0, 1e-8))))
        return dict(
            unseen_d1_op4_closure_pct=round(100.0 * (1.0 - d1_1 / max(d1_0, 1e-12)), 2),
            unseen_d2_closure_pct=round(100.0 * (1.0 - d2_1 / max(d2_0, 1e-12)), 2),
            unseen_d3_closure_pct=round(100.0 * (1.0 - d3_1 / max(d3_0, 1e-12)), 2),
            max_rmsnorm_denom_drift_pct=round(denom_dr, 4),
        )

    def tower_audit_3head(p1_l, p2_l, p3_l, b1_l, b12_l, b123_l):
        pcos_13, pcos_23, comm_max, ord_max, ov_u1, ov_u2 = [], [], 0.0, 0.0, [], []
        for i in range(3):
            r1, r2, r3 = p1_l[i].rotation, p2_l[i].rotation, p3_l[i].rotation
            u1, u2, u3 = ohub.active_rotation_basis(r1), ohub.active_rotation_basis(r2), ohub.active_rotation_basis(r3)
            c13 = ohub.subspace_principal_cosines(u1, u3)
            c23 = ohub.subspace_principal_cosines(u2, u3)
            pcos_13.append(float(np.max(c13)) if len(c13) else 0.0)
            pcos_23.append(float(np.max(c23)) if len(c23) else 0.0)
            comm_max = max(
                comm_max,
                float(np.linalg.norm(r2 @ r1 - r1 @ r2)),
                float(np.linalg.norm(r3 @ r1 - r1 @ r3)),
                float(np.linalg.norm(r3 @ r2 - r2 @ r3)),
            )
            ord_max = max(ord_max, float(np.linalg.norm(r3 @ r2 @ r1 - r1 @ r2 @ r3)))
            f1_i = from_bf16(b1_l[i]).astype(np.float64)
            f12_i = from_bf16(b12_l[i]).astype(np.float64)
            f123_i = from_bf16(b123_l[i]).astype(np.float64)
            if u1.shape[1]:
                ov_u1.append(100.0 * float(np.linalg.norm(u1.T @ (f123_i - f1_i))) / max(float(np.linalg.norm(u1.T @ f1_i)), 1e-12))
            if u2.shape[1]:
                ov_u2.append(100.0 * float(np.linalg.norm(u2.T @ (f123_i - f12_i))) / max(float(np.linalg.norm(u2.T @ f12_i)), 1e-12))
        return dict(
            max_cos_13=round(max(pcos_13), 6),
            max_cos_23=round(max(pcos_23), 6),
            max_commutator_fro=comm_max,
            max_3way_order_fro=ord_max,
            mean_post_bf16_u1_overwrite_pct=round(float(np.mean(ov_u1)) if ov_u1 else 0.0, 4),
            mean_post_bf16_u2_overwrite_pct=round(float(np.mean(ov_u2)) if ov_u2 else 0.0, 4),
        )

    return dict(
        seed=seed,
        stock_full_masked_of_16=stock_full_masked,
        stock_multirank_op_masked_of_16=stock_mr_masked,
        fold_1d_op_axis_cosine=round(fold_cos_1d, 4),
        fold_multirank_op_mean_principal_cos=fold_aff_mr["mean_principal_cos"],
        fold_multirank_op_max_principal_cos=fold_aff_mr["max_principal_cos"],
        steps_executed=dict(R1_full=st_r1, R1b_rank1_choked=st_r1b, R1c_multirank_op=st_r1c, A1c_additive=st_a1c),
        arms=dict(
            D1_fullspace_tube_sod=unseen_metrics(w_r1),
            D1_rank1_choked_sod=unseen_metrics(w_r1b),
            D1_multirank_opsubspace_sod=unseen_metrics(w_r1c),
            D1_multirank_additive=unseen_metrics(w_a1c),
            D12_orthocomp_sod=unseen_metrics(w_d12),
            D123_unprojected_sod=unseen_metrics(w_unproj3),
            D123_additive_composed=unseen_metrics(w_add123),
            D123_joint_sod=unseen_metrics(cur_jw),
            D123_orthocomp_tower_sod=unseen_metrics(w_tower),
        ),
        tower_audits=dict(
            unprojected_3domain=tower_audit_3head(pl_r1c, step_d2_perp, step_d3_unproj, b_r1c, b_d12, b_unproj3),
            orthocomp_3domain_tower=tower_audit_3head(pl_r1c, step_d2_perp, step_d3_perp, b_r1c, b_d12, b_tower),
        ),
    )


def main() -> None:
    t0 = time.monotonic()
    arch_path = ROOT / "studies/04-round-2-overlap/runs/functional-layout-original/source-records/architecture.json"
    tensors_path = ROOT / "studies/04-round-2-overlap/runs/sent-overlap/wrong-inputs/tensors.json"
    arch = hub.ArchitectureSpec.from_record(json.loads(arch_path.read_text(encoding="utf-8")))
    tensors_meta = json.loads(tensors_path.read_text(encoding="utf-8"))

    stock_hub = {
        l: (read_gguf_tensor(tensors_meta, f"blk.{l}.attn_q.weight"), read_gguf_tensor(tensors_meta, f"blk.{l}.attn_q_norm.weight"))
        for l in (23, 24, 25)
    }
    stock_banks = {
        b: (
            read_gguf_tensor(tensors_meta, f"blk.{b}.attn_k.weight"),
            read_gguf_tensor(tensors_meta, f"blk.{b}.attn_k_norm.weight"),
            read_gguf_tensor(tensors_meta, f"blk.{b}.attn_v.weight"),
        )
        for b in (13, 14)
    }

    per_seed = [run_single_seed(s, arch, stock_hub, stock_banks) for s in (0, 1, 2)]
    arm_keys = list(per_seed[0]["arms"].keys())
    mean_arms = {
        ak: {
            mk: round(float(np.mean([ps["arms"][ak][mk] for ps in per_seed])), 4)
            for mk in per_seed[0]["arms"][ak]
        }
        for ak in arm_keys
    }
    out_doc = dict(
        simulator="Phase VI-C Mixed-Width Gemma 4 Hub-3 {256, 512, 256} 12.58M-Parameter BF16 Simulator",
        lean_spec="spec/lean/MultiRankSubspaceAndThreeDomainTower.lean (c1..c7)",
        seeds=[0, 1, 2],
        elapsed_seconds=round(time.monotonic() - t0, 2),
        mean_stock_full_masked_of_16=round(float(np.mean([p["stock_full_masked_of_16"] for p in per_seed])), 2),
        mean_stock_multirank_op_masked_of_16=round(float(np.mean([p["stock_multirank_op_masked_of_16"] for p in per_seed])), 2),
        mean_fold_1d_op_axis_cosine=round(float(np.mean([p["fold_1d_op_axis_cosine"] for p in per_seed])), 4),
        mean_fold_multirank_op_mean_principal_cos=round(
            float(np.mean([p["fold_multirank_op_mean_principal_cos"] for p in per_seed])), 4
        ),
        three_seed_means=mean_arms,
        mean_tower_audits=dict(
            unprojected_3domain={
                k: float(np.mean([p["tower_audits"]["unprojected_3domain"][k] for p in per_seed]))
                for k in per_seed[0]["tower_audits"]["unprojected_3domain"]
            },
            orthocomp_3domain_tower={
                k: float(np.mean([p["tower_audits"]["orthocomp_3domain_tower"][k] for p in per_seed]))
                for k in per_seed[0]["tower_audits"]["orthocomp_3domain_tower"]
            },
        ),
        per_seed=per_seed,
    )
    out_path = Path(__file__).resolve().parent / "simulation_results.json"
    out_path.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out_doc.items() if k != "per_seed"}, indent=2))


if __name__ == "__main__":
    main()
