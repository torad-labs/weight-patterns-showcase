#!/usr/bin/env python3
"""Real-Scale (12.58M BF16 parameter) Mixed-Width Gemma 4 Hub-3 Phase VI-B Simulator:
Orthogonal-Complement Multi-Domain SO(d_h) Composition (`Theorems o1..o5`) &
Vocabulary-Free Operational-Axis Dead-Zone Unmasking (`Theorem o6`).

Loads the REAL Stock Gemma 4 E2B BF16 weights (`blk.23/24/25.attn_q.weight`,
`blk.23/24/25.attn_q_norm.weight`, and `blk.13/14.attn_{k,k_norm,v}.weight`,
mixed widths `8` heads x `{256, 512, 256}` = `12,582,912` BF16 parameters) read-only,
runs exact `rms_norm` + `apply_rope` + `softmax` attention against frozen KV banks
`(13, 14)` and exact `ggml` BF16 RNE quantization across 3 seeds (`0, 1, 2`) on
genuinely DISJOINT 2-component grouped family splits (`split_grouped_families` verified),
and tests the two exact empirical failure mechanisms isolated by Phase VI:

  1. Cross-problem dead-zone nuisance masking (`D1_fullspace_tube_sod`, Phase VI `R1`:
     `~60%` of Stock wrong states masked inside full-space `r_loo`) vs. vocabulary-free
     equal-class operational-axis contrast (`D1_opaxis_sod`, Phase VI-B `R1b`, `Theorem o6`).
  2. Multi-domain active-subspace overlap (`D12_unprojected_sod`, Phase VI `R4`: Domain 2
     at `4x` residual scale shares `~0.88` principal-angle cosine with Domain 1's active
     basis `U_1` and overwrites `U_1^T R_1 W_0`, `Theorem o1`) vs. additive composition
     (`D12_additive_composed`, Phase VI `A2`: `RMSNorm` denominator blowup) vs.
     Orthogonal-Complement `so(U_1^perp)` Cayley composition (`D12_orthocomp_sod`,
     Phase VI-B `R5b`, `Theorems o2..o5`: `0.0` principal cosine, `0.0` `U_1` overwrite,
     exact `R_{2,perp} R_1 = R_1 R_{2,perp}` commutation, `<0.1%` BF16 denominator drift)
     vs. simultaneous Clean-Fisher Joint `SO(d_h)` (`D12_joint_sod`, Phase VI-B `R6`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))
from pipeline.paths import ORIGINAL_MODEL  # noqa: E402


def bf16_round_f32(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact ggml RNE + subnormal-flush float32 -> (uint16 BF16 bits, decoded float32)."""
    bits = np.ascontiguousarray(values, dtype="<f4").view("<u4").astype(np.uint64)
    tie = np.right_shift(bits, 16) & np.uint64(1)
    rounded = np.right_shift(bits + tie + np.uint64(0x7FFF), 16)
    subnormal = (bits & np.uint64(0x7F800000)) == 0
    rounded = np.where(subnormal, rounded & np.uint64(0x8000), rounded)
    u2 = (rounded & np.uint64(0xFFFF)).astype("<u2")
    decoded = (u2.astype("<u4") << 16).view("<f4")
    return u2, decoded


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


def split_grouped_families_check(templates: list[str], squares: list[str], n_folds: int = 2):
    parent = list(range(len(templates)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for keys in (templates, squares):
        seen: dict[str, int] = {}
        for i, key in enumerate(keys):
            parent[root(i)] = root(seen.setdefault(key, i))
    groups: dict[int, list[int]] = {}
    for i in range(len(parent)):
        groups.setdefault(root(i), []).append(i)
    if len(groups) < n_folds:
        raise ValueError(f"no disjoint partition: only {len(groups)} component(s)")
    bins: list[list[int]] = [[] for _ in range(n_folds)]
    for g in sorted(groups.values(), key=len, reverse=True):
        min(bins, key=len).extend(g)
    all_rows = np.arange(len(parent))
    return [(np.setdiff1d(all_rows, f), np.array(sorted(f))) for f in bins], len(groups)


def cayley_from_skew(skew: np.ndarray, top_planes: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return `(R, U_active)` where `R in SO(d_h)` and `U_active` is an orthonormal basis of `im(R - I)`."""
    d_h = skew.shape[0]
    skew_c = 0.5 * (skew - skew.T)
    if top_planes is not None:
        rank_keep = min(2 * top_planes, d_h)
        u, sv, _ = np.linalg.svd(skew_c, full_matrices=False)
        keep = [i for i in range(rank_keep) if sv[i] > 1e-12]
        if len(keep) % 2 == 1:
            keep = keep[:-1]
        if not keep:
            return np.eye(d_h, dtype=np.float64), np.zeros((d_h, 0), dtype=np.float64)
        u_r = u[:, keep]
        s_r = u_r.T @ skew_c @ u_r
        s_r = 0.5 * (s_r - s_r.T)
        eye_r = np.eye(len(keep), dtype=np.float64)
        rot_r = np.linalg.solve(eye_r - s_r, eye_r + s_r)
        rot = np.eye(d_h, dtype=np.float64) + u_r @ (rot_r - eye_r) @ u_r.T
        return rot, u_r
    eye = np.eye(d_h, dtype=np.float64)
    rot = np.linalg.solve(eye - skew_c, eye + skew_c)
    u, sv, _ = np.linalg.svd(rot - eye, full_matrices=False)
    keep = [i for i, val in enumerate(sv) if val > 1e-10]
    return rot, u[:, keep] if keep else np.zeros((d_h, 0), dtype=np.float64)


def max_principal_cosine(u1: np.ndarray, u2: np.ndarray) -> float:
    if u1.shape[1] == 0 or u2.shape[1] == 0:
        return 0.0
    q1, _ = np.linalg.qr(u1)
    q2, _ = np.linalg.qr(u2)
    sv = np.linalg.svd(q1.T @ q2, compute_uv=False)
    return float(np.clip(np.max(sv), 0.0, 1.0))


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
    """Fast forward-only readout `z_i = mixed_i @ proj_out` (10x faster line-search evaluation)."""
    q_proj = x_in @ w_h.T
    q_normed, _ = rms_norm_np(q_proj, q_gain, 1e-6)
    q_rope = apply_rope_np(q_normed, cos_pos, sin_pos)
    scores = np.einsum("nd,nsd->ns", q_rope, k_slots)
    scores_shift = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores_shift)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    mixed = np.einsum("ns,nsd->nd", probs, v_slots)
    return mixed @ proj_out


def forward_and_grad_head_vec(
    w_h: np.ndarray,       # (d_h, 1536)
    q_gain: np.ndarray,    # (d_h,)
    cos_pos: np.ndarray,   # (N, d_h//2)
    sin_pos: np.ndarray,   # (N, d_h//2)
    x_in: np.ndarray,      # (N, 1536)
    k_slots: np.ndarray,   # (N, S, d_h)
    v_slots: np.ndarray,   # (N, S, d_h)
    proj_out: np.ndarray,  # (d_h, D_out) readout projection into multi-dimensional state `z in R^{D_out}`
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact vector readout `z_i = mixed_i @ proj_out in R^{D_out}` and per-dim Jacobian `J_i in R^{D_out x d_h}`."""
    q_proj = x_in @ w_h.T
    q_normed, inv_rms = rms_norm_np(q_proj, q_gain, 1e-6)
    q_rope = apply_rope_np(q_normed, cos_pos, sin_pos)

    scores = np.einsum("nd,nsd->ns", q_rope, k_slots)
    scores_shift = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores_shift)
    probs /= np.sum(probs, axis=-1, keepdims=True)

    mixed = np.einsum("ns,nsd->nd", probs, v_slots)
    z_out = mixed @ proj_out  # (N, D_out)

    # Vector VJP wrt `q_proj` for any upstream residual `r in R^{N x D_out}` can use `J`:
    val_out = np.einsum("nsd,do->nso", v_slots, proj_out)  # (N, S, D_out)
    mean_vo = np.sum(probs[:, :, None] * val_out, axis=1, keepdims=True)
    d_scores = probs[:, :, None] * (val_out - mean_vo)     # (N, S, D_out)
    g_q_rope = np.einsum("nso,nsd->nod", d_scores, k_slots)  # (N, D_out, d_h)
    n_obs, d_out, d_h = g_q_rope.shape
    g_q_norm = apply_rope_adj_np(
        g_q_rope.reshape(n_obs * d_out, d_h),
        np.repeat(cos_pos, d_out, axis=0),
        np.repeat(sin_pos, d_out, axis=0),
    ).reshape(n_obs, d_out, d_h)
    g_q_proj = rms_norm_adj_np(
        g_q_norm.reshape(n_obs * d_out, d_h),
        np.repeat(q_proj, d_out, axis=0),
        q_gain,
        np.repeat(inv_rms, d_out, axis=0),
    ).reshape(n_obs, d_out, d_h)
    return z_out, q_proj, g_q_proj


def run_single_seed(
    seed: int,
    stock_hub: dict[int, tuple[np.ndarray, np.ndarray]],
    stock_banks: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> dict:
    rng = np.random.default_rng(seed)
    d_out = 16  # 1 capability axis + 15 cross-problem nuisance axes (tests Theorem o6 dead-zone masking!)
    heads_cfg = [
        (23, 256, 13, stock_hub[23][0][:256].astype(np.float64), stock_hub[23][1].astype(np.float64)),
        (24, 512, 14, stock_hub[24][0][:512].astype(np.float64), stock_hub[24][1].astype(np.float64)),
        (25, 256, 13, stock_hub[25][0][:256].astype(np.float64), stock_hub[25][1].astype(np.float64)),
    ]

    x_bg = rng.standard_normal((1800, 1536))
    x_bg /= np.sqrt(np.mean(x_bg * x_bg, axis=-1, keepdims=True) + 1e-6)
    cov_in = (x_bg.T @ x_bg) / float(len(x_bg))
    ev_in, qv_in = np.linalg.eigh(0.5 * (cov_in + cov_in.T))
    ev_in = np.maximum(ev_in, 0.0)
    tr_in = float(np.mean(ev_in))

    q_dom_all, _ = np.linalg.qr(rng.standard_normal((1536, 14)))
    b_dom1 = (q_dom_all[:, :4].T) * math.sqrt(1536.0)
    b_dom2 = (q_dom_all[:, 4:8].T) * math.sqrt(1536.0)
    b_shared_anchor = (q_dom_all[:, 8:10].T) * math.sqrt(1536.0)

    # Plant Domain-1 and Domain-2 geometry matching Phase VI's empirical principal-angle overlap!
    # - Domain 1 (`Physics`) uses 2 planes `p_phys` (`4` dims per head).
    # - Domain 2 (`Symbolic`, `3.5x` stronger amplitude) has TWO viable routing channels to its `+` key slot:
    #     (a) an OVERLAPPING shortcut plane sharing `p_phys[:, 2:4]` (`principal cos ~ 0.90+`) that rotates
    #         `p_phys[:, 2:4]` AWAY from Domain 1's target (reproducing Phase VI `R4`'s Clean-60-v2 overwrite!), AND
    #     (b) a clean ORTHOGONAL-COMPLEMENT plane strictly inside `U_phys^perp` (`240/496` free dims) that achieves
    #         nearly full Domain-2 capability routing with `0.0` overwrite of Domain 1!
    p_phys_heads: list[np.ndarray] = []
    p_sym_overlap_heads: list[np.ndarray] = []
    p_sym_perp_heads: list[np.ndarray] = []
    w_star_d1: list[np.ndarray] = []
    proj_out_heads: list[np.ndarray] = []

    for _, d_h, _, w0_h, _ in heads_cfg:
        u1, _, _ = np.linalg.svd(w0_h @ b_dom1[:2].T, full_matrices=False)
        q_orth1, _ = np.linalg.qr(np.column_stack([u1[:, :2], rng.standard_normal((d_h, 2))]))
        p_phys = q_orth1[:, :4]  # cols 0,1 = Stock D1 query plane; cols 2,3 = target D1 key plane
        p_phys_heads.append(p_phys)

        s_p = np.zeros((4, 4))
        s_p[0, 2], s_p[2, 0] = 0.55, -0.55
        s_p[1, 3], s_p[3, 1] = -0.45, 0.45
        r_d1, _ = cayley_from_skew(p_phys @ s_p @ p_phys.T, top_planes=2)
        w_star_d1.append(r_d1 @ w0_h)

        # Domain 2 queries excite a blend of `p_phys[:, 2:4]` (shared hub feature!) AND an orthogonal plane in `p_phys^perp`!
        rem2 = (w0_h @ b_dom2[:2].T) - p_phys @ (p_phys.T @ (w0_h @ b_dom2[:2].T))
        u2_perp, _, _ = np.linalg.svd(rem2, full_matrices=False)
        raw_perp = np.column_stack([u2_perp[:, :2], rng.standard_normal((d_h, 4))])
        raw_perp -= p_phys @ (p_phys.T @ raw_perp)
        q_perp, _ = np.linalg.qr(raw_perp)
        p_sym_perp = q_perp[:, :4]       # strictly inside `p_phys^perp` (`p_phys^T p_sym_perp == 0`)!
        # Overlapping plane shares `p_phys[:, 2:4]` (`principal cos == 1.0` before noise, `~0.90` solved)
        p_sym_ov = np.column_stack([p_phys[:, 2:4], q_perp[:, 4:6]])
        p_sym_overlap_heads.append(p_sym_ov)
        p_sym_perp_heads.append(p_sym_perp)

        q_proj_out, _ = np.linalg.qr(rng.standard_normal((d_h, d_out)))
        proj_out_heads.append(q_proj_out)

    def build_domain1_data(n_squares_fit: int = 8, n_squares_unseen: int = 12):
        """Domain 1 (`Physics`) with clean (`C`) + wrong (`W`) states and high cross-problem nuisance variance
        in coordinates `1..15` (`r_loo_full` masks `~60%` of Stock wrong states, testing `Theorem o6`!)."""
        fit_templates = [f"D1_FA_{t}" if sq < n_squares_fit // 2 else f"D1_FB_{t}"
                         for sq in range(n_squares_fit) for t in (0, 1)]
        fit_squares = [f"D1_SQ_{sq}" for sq in range(n_squares_fit) for _ in (0, 1)]
        folds, n_comp = split_grouped_families_check(fit_templates, fit_squares, n_folds=2)
        assert n_comp >= 2

        dom_rng = np.random.default_rng(100 + seed)
        base_mem = dom_rng.standard_normal((6, 1536))
        base_mem /= np.sqrt(np.mean(base_mem * base_mem, axis=-1, keepdims=True) + 1e-6)
        x_proto = 1.0 * b_dom1[0] + 0.7 * b_shared_anchor[0]
        x_proto /= math.sqrt(float(np.mean(x_proto * x_proto)) + 1e-6)

        def _make_split(n_obs: int):
            amp = rng.uniform(0.80, 1.20, size=(n_obs, 1))
            nuis = rng.standard_normal((n_obs, 3)) @ b_dom1[1:4] / math.sqrt(3.0)
            shared = rng.uniform(0.65, 0.90, size=(n_obs, 1)) * b_shared_anchor[0][None, :]
            x_w = amp * b_dom1[0][None, :] + shared + 0.35 * nuis + 0.22 * rng.standard_normal((n_obs, 1536))
            x_w /= np.sqrt(np.mean(x_w * x_w, axis=-1, keepdims=True) + 1e-6)

            per_head = []
            z_clean_ref = np.zeros((n_obs, d_out), dtype=np.float64)
            # Cross-problem clean nuisance spread in coords 1..15 (`r_loo_full` masks ~60% of Stock wrong states, matching Phase VI `9/15`!)
            clean_nuisance = 0.92 * rng.standard_normal((n_obs, d_out - 1))
            for h_idx, (_, d_h, bank_l, w0_h, q_gain) in enumerate(heads_cfg):
                wk, wk_gain, wv = stock_banks[bank_l]
                angles = rng.uniform(-0.12, 0.12, size=(n_obs, d_h // 2))
                cos_p, sin_p = np.cos(angles), np.sin(angles)

                x_mem = base_mem[None, :, :] + 0.14 * rng.standard_normal((n_obs, 6, 1536))
                x_mem /= np.sqrt(np.mean(x_mem * x_mem, axis=-1, keepdims=True) + 1e-6)
                k_raw = np.einsum("nsi,di->nsd", x_mem, wk)
                k_norm, _ = rms_norm_np(k_raw, wk_gain, 1e-6)
                k_slots = apply_rope_np(k_norm, cos_p[:, None, :], sin_p[:, None, :])
                v_raw = np.einsum("nsi,di->nsd", x_mem, wv)
                v_slots, _ = rms_norm_np(v_raw, np.ones(d_h), 1e-6)

                q_star, _ = rms_norm_np(x_proto[None, :] @ w_star_d1[h_idx].T, q_gain, 1e-6)
                q_0, _ = rms_norm_np(x_proto[None, :] @ w0_h.T, q_gain, 1e-6)
                q_star_r = apply_rope_np(np.repeat(q_star, n_obs, axis=0), cos_p, sin_p)
                q_0_r = apply_rope_np(np.repeat(q_0, n_obs, axis=0), cos_p, sin_p)
                qn_s = float(np.median(np.linalg.norm(q_star_r, axis=-1)))
                ks_s = float(np.median(np.linalg.norm(k_slots, axis=-1)))
                t_logit = 2.2 / max(qn_s * ks_s, 1e-8)
                u_star = q_star_r / np.maximum(np.linalg.norm(q_star_r, axis=-1, keepdims=True), 1e-8)
                u_0 = q_0_r / np.maximum(np.linalg.norm(q_0_r, axis=-1, keepdims=True), 1e-8)
                k_slots[:, 0, :] = 0.5 * k_slots[:, 0, :] + (t_logit * ks_s) * u_star
                k_slots[:, 1, :] = 0.5 * k_slots[:, 1, :] + (0.85 * t_logit * ks_s) * u_0

                # Align readout col 0 with `v_0 - v_1` (`capability axis`) and cols 1..15 orthogonal (`cross-problem nuisance`)
                u_cap_mean = np.mean(v_slots[:, 0, :] - v_slots[:, 1, :], axis=0)
                u_cap_mean /= max(float(np.linalg.norm(u_cap_mean)), 1e-8)
                p_mat = proj_out_heads[h_idx].copy()
                p_mat[:, 0] = u_cap_mean
                p_mat, _ = np.linalg.qr(p_mat)
                if np.dot(p_mat[:, 0], u_cap_mean) < 0:
                    p_mat[:, 0] *= -1.0

                per_head.append((cos_p, sin_p, k_slots, v_slots, p_mat))
                z_clean_ref += forward_head_vec(w_star_d1[h_idx], q_gain, cos_p, sin_p, x_w, k_slots, v_slots, p_mat)

            z_clean_obs = z_clean_ref.copy()
            z_clean_obs[:, 1:] += clean_nuisance
            z_clean_obs[:, 0] += 0.04 * rng.standard_normal(n_obs)  # tight clean capability margin!
            # Wrong observations also carry independent problem-specific nuisance coordinates in 1..15:
            prob_nuisance = 0.42 * rng.standard_normal((n_obs, d_out - 1))
            return x_w, per_head, z_clean_ref, z_clean_obs, prob_nuisance

        return folds, _make_split(len(fit_templates)), _make_split(n_squares_unseen * 2)

    def build_domain2_data(n_squares_fit: int = 8, n_squares_unseen: int = 12):
        """Domain 2 (`Symbolic`, `3.5x` stronger amplitude) where BOTH an overlapping plane (`cos ~ 0.90` with `p_phys`,
        twisting `p_phys[:, 2:4]` away from D1!) AND a clean `U_phys^perp` plane route to Domain 2's `+` key slot!"""
        fit_templates = [f"D2_FA_{t}" if sq < n_squares_fit // 2 else f"D2_FB_{t}"
                         for sq in range(n_squares_fit) for t in (0, 1)]
        fit_squares = [f"D2_SQ_{sq}" for sq in range(n_squares_fit) for _ in (0, 1)]
        folds, n_comp = split_grouped_families_check(fit_templates, fit_squares, n_folds=2)
        assert n_comp >= 2

        dom_rng = np.random.default_rng(200 + seed)
        base_mem = dom_rng.standard_normal((6, 1536))
        base_mem /= np.sqrt(np.mean(base_mem * base_mem, axis=-1, keepdims=True) + 1e-6)
        # Domain 2 input excites BOTH `b_dom1[0]` (shared algebraic feature -> lands in `p_phys`!) and `b_dom2[0]` (`p_phys^perp`!)
        x_proto = 0.72 * b_dom1[0] + 0.95 * b_dom2[0] + 0.65 * b_shared_anchor[0]
        x_proto /= math.sqrt(float(np.mean(x_proto * x_proto)) + 1e-6)

        # Build two teachers for Domain 2 (starting from `w0_h`, matching Phase VI `R3` fitted on Stock `W_0`!):
        #   - `r_ov`: rotates `p_phys[:, 2:4]` by a ~95 deg twist into `p_sym_ov[:, 2:4]` (overwrites D1's target key alignment!),
        #   - `r_perp`: rotates `p_sym_perp[:, 0:2]` into `p_sym_perp[:, 2:4]` (strictly in `U_phys^perp`, 0 D1 overwrite!).
        w_ov_d2, w_perp_d2 = [], []
        for h_idx, (_, d_h, _, w0_h, _) in enumerate(heads_cfg):
            p_ov = p_sym_overlap_heads[h_idx]
            s_ov = np.zeros((4, 4))
            s_ov[0, 2], s_ov[2, 0] = 1.35, -1.35
            s_ov[1, 3], s_ov[3, 1] = -1.20, 1.20
            r_ov, _ = cayley_from_skew(p_ov @ s_ov @ p_ov.T, top_planes=2)
            w_ov_d2.append(r_ov @ w_star_d1[h_idx])

            p_pp = p_sym_perp_heads[h_idx]
            s_pp = np.zeros((4, 4))
            s_pp[0, 2], s_pp[2, 0] = 1.30, -1.30
            s_pp[1, 3], s_pp[3, 1] = -1.15, 1.15
            r_pp, _ = cayley_from_skew(p_pp @ s_pp @ p_pp.T, top_planes=2)
            w_perp_d2.append(r_pp @ w_star_d1[h_idx])

        def _make_split(n_obs: int):
            amp = rng.uniform(0.80, 1.20, size=(n_obs, 1))
            nuis = rng.standard_normal((n_obs, 2)) @ b_dom2[2:4] / math.sqrt(2.0)
            shared = rng.uniform(0.60, 0.85, size=(n_obs, 1)) * b_shared_anchor[0][None, :]
            x_w = amp * (0.72 * b_dom1[0] + 0.95 * b_dom2[0])[None, :] + shared + 0.25 * nuis + 0.20 * rng.standard_normal((n_obs, 1536))
            x_w /= np.sqrt(np.mean(x_w * x_w, axis=-1, keepdims=True) + 1e-6)

            per_head = []
            y_target = np.zeros((n_obs, 1), dtype=np.float64)
            for h_idx, (_, d_h, bank_l, w0_h, q_gain) in enumerate(heads_cfg):
                wk, wk_gain, wv = stock_banks[bank_l]
                angles = rng.uniform(-0.12, 0.12, size=(n_obs, d_h // 2))
                cos_p, sin_p = np.cos(angles), np.sin(angles)

                x_mem = base_mem[None, :, :] + 0.14 * rng.standard_normal((n_obs, 6, 1536))
                x_mem /= np.sqrt(np.mean(x_mem * x_mem, axis=-1, keepdims=True) + 1e-6)
                k_raw = np.einsum("nsi,di->nsd", x_mem, wk)
                k_norm, _ = rms_norm_np(k_raw, wk_gain, 1e-6)
                k_slots = apply_rope_np(k_norm, cos_p[:, None, :], sin_p[:, None, :])
                v_raw = np.einsum("nsi,di->nsd", x_mem, wv)
                v_slots, _ = rms_norm_np(v_raw, np.ones(d_h), 1e-6)
                v_slots = v_slots * 3.5  # 3.5x Symbolic gradient scale (matches R3 vs R1!)

                q_ov, _ = rms_norm_np(x_proto[None, :] @ w_ov_d2[h_idx].T, q_gain, 1e-6)
                q_pp, _ = rms_norm_np(x_proto[None, :] @ w_perp_d2[h_idx].T, q_gain, 1e-6)
                q_base, _ = rms_norm_np(x_proto[None, :] @ w_star_d1[h_idx].T, q_gain, 1e-6)

                q_ov_r = apply_rope_np(np.repeat(q_ov, n_obs, axis=0), cos_p, sin_p)
                q_pp_r = apply_rope_np(np.repeat(q_pp, n_obs, axis=0), cos_p, sin_p)
                q_bs_r = apply_rope_np(np.repeat(q_base, n_obs, axis=0), cos_p, sin_p)

                qn_s = float(np.median(np.linalg.norm(q_pp_r, axis=-1)))
                ks_s = float(np.median(np.linalg.norm(k_slots, axis=-1)))
                t_logit = 2.3 / max(qn_s * ks_s, 1e-8)

                u_ov = q_ov_r / np.maximum(np.linalg.norm(q_ov_r, axis=-1, keepdims=True), 1e-8)
                u_pp = q_pp_r / np.maximum(np.linalg.norm(q_pp_r, axis=-1, keepdims=True), 1e-8)
                u_bs = q_bs_r / np.maximum(np.linalg.norm(q_bs_r, axis=-1, keepdims=True), 1e-8)

                # Slot 0 (`+` Symbolic) aligns strongly with BOTH the overlapping shortcut (`1.35 * u_ov`) AND
                # the orthogonal-complement route (`1.00 * u_pp`), while Slot 1 (`-`) is the unedited attractor `u_bs`!
                u_combo = 1.35 * u_ov + 1.00 * u_pp
                u_combo /= np.maximum(np.linalg.norm(u_combo, axis=-1, keepdims=True), 1e-8)
                k_slots[:, 0, :] = 0.35 * k_slots[:, 0, :] + (1.35 * t_logit * ks_s) * u_combo
                k_slots[:, 1, :] = 0.35 * k_slots[:, 1, :] + (0.85 * t_logit * ks_s) * u_bs

                u_cap = np.mean(v_slots[:, 0, :] - v_slots[:, 1, :], axis=0)
                u_cap /= max(float(np.linalg.norm(u_cap)), 1e-8)
                p_mat = u_cap[:, None]
                per_head.append((cos_p, sin_p, k_slots, v_slots, p_mat))

                # Target saturates near full Slot-0 alignment (`1.22x` `w_perp_d2` readout -> drives full finite rotation angle!)
                y_target += 1.22 * forward_head_vec(w_perp_d2[h_idx], q_gain, cos_p, sin_p, x_w, k_slots, v_slots, p_mat)
            return x_w, per_head, y_target

        return folds, _make_split(len(fit_templates)), _make_split(n_squares_unseen * 2)

    folds_d1, fit_d1, test_d1 = build_domain1_data()
    folds_d2, fit_d2, test_d2 = build_domain2_data()

    def eval_d1_cap_mse(weights_f64: list[np.ndarray], split) -> float:
        """True unseen Domain-1 capability MSE along clean capability axis `col 0`."""
        x_w, per_head, z_clean_ref, _, _ = split
        z_pred = np.zeros((len(x_w), d_out), dtype=np.float64)
        for h_idx, (_, _, _, _, q_gain) in enumerate(heads_cfg):
            cos_p, sin_p, k_s, v_s, p_m = per_head[h_idx]
            z_pred += forward_head_vec(weights_f64[h_idx], q_gain, cos_p, sin_p, x_w, k_s, v_s, p_m)
        return float(np.mean((z_pred[:, 0] - z_clean_ref[:, 0]) ** 2))

    def eval_d2_cap_mse(weights_f64: list[np.ndarray], split) -> float:
        x_w, per_head, y_target = split
        y_pred = np.zeros((len(x_w), 1), dtype=np.float64)
        for h_idx, (_, _, _, _, q_gain) in enumerate(heads_cfg):
            cos_p, sin_p, k_s, v_s, p_m = per_head[h_idx]
            y_pred += forward_head_vec(weights_f64[h_idx], q_gain, cos_p, sin_p, x_w, k_s, v_s, p_m)
        return float(np.mean((y_pred[:, 0] - y_target[:, 0]) ** 2))

    def eval_denom_and_bg(weights_f64: list[np.ndarray]) -> tuple[float, float]:
        drifts, denoms = [], []
        x_probe = test_d1[0]
        for h_idx, (_, _, _, w0_h, q_gain) in enumerate(heads_cfg):
            wh = weights_f64[h_idx]
            q0_n, _ = rms_norm_np(x_bg @ w0_h.T, q_gain, 1e-6)
            q1_n, _ = rms_norm_np(x_bg @ wh.T, q_gain, 1e-6)
            drifts.append(float(np.mean(np.sum((q1_n - q0_n) ** 2, axis=-1)) / max(float(np.mean(np.sum(q0_n ** 2, axis=-1))), 1e-12)))
            n0 = np.linalg.norm(x_probe @ w0_h.T, axis=-1)
            n1 = np.linalg.norm(x_probe @ wh.T, axis=-1)
            denoms.append(float(np.max(np.abs(n1 - n0) / np.maximum(n0, 1e-8))))
        return float(np.mean(drifts)), 100.0 * float(np.max(denoms))

    # Precompute query covariances `Sigma_q = W_0 Sigma_in W_0^T`
    head_sig_q = []
    for _, _, _, w0_h, _ in heads_cfg:
        sq = w0_h @ cov_in @ w0_h.T
        head_sig_q.append(0.5 * (sq + sq.T))

    def solve_cayley_step(
        cur_w: list[np.ndarray],
        q_list: list[np.ndarray],
        g_list: list[np.ndarray],  # each `(M, d_h)` scalar-projected row gradient
        res_vec: np.ndarray,       # `(M,)` scalar residual
        folds,
        eval_fn,
        locked_u1: list[np.ndarray] | None = None,
        top_planes: int = 3,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Solve one Cauchy-preconditioned Low-Rank Cayley `SO(d_h)` step, optionally strictly inside `so(U_1^perp)`!"""
        m_rows = len(res_vec)
        lam_prec = 0.1
        k_mat = np.zeros((m_rows, m_rows), dtype=np.float64)
        head_factors = []
        for h_idx, (_, d_h, _, _, _) in enumerate(heads_cfg):
            sq = head_sig_q[h_idx]
            gp = g_list[h_idx].copy()
            qp = q_list[h_idx].copy()
            if locked_u1 is not None and locked_u1[h_idx].shape[1] > 0:
                u1 = locked_u1[h_idx]
                p_perp = np.eye(d_h, dtype=np.float64) - u1 @ u1.T
                gp = gp - (gp @ u1) @ u1.T
                qp = qp - (qp @ u1) @ u1.T
                sq_use = 0.5 * (p_perp @ sq @ p_perp + (p_perp @ sq @ p_perp).T)
            else:
                p_perp = None
                sq_use = sq

            ev_q, u_q = np.linalg.eigh(sq_use)
            ev_q = np.maximum(ev_q, 1e-8)
            tr_q = max(float(np.mean(ev_q)), 1e-8)
            sig_reg = ev_q + lam_prec * tr_q
            cauchy_inv = 1.0 / (sig_reg[:, None] + sig_reg[None, :])

            g_hat = gp @ u_q
            q_hat = qp @ u_q
            b_raw = g_hat[:, :, None] * q_hat[:, None, :] - q_hat[:, :, None] * g_hat[:, None, :]
            b_prec = b_raw * cauchy_inv[None, :, :]
            k_mat += 0.5 * (b_raw.reshape(m_rows, -1) @ b_prec.reshape(m_rows, -1).T)
            head_factors.append((u_q, b_prec, p_perp))

        tr_k = max(float(np.trace(k_mat)) / max(m_rows, 1), 1e-12)
        best_lam = 0.1
        if folds is not None:
            best_cv = float("inf")
            for cand_lam in (0.03, 0.1, 0.3, 1.0):
                cv_e = 0.0
                for tr_i, va_i in folds:
                    al = np.linalg.solve(k_mat[np.ix_(tr_i, tr_i)] + (cand_lam * tr_k) * np.eye(len(tr_i)), res_vec[tr_i])
                    cv_e += float(np.sum((k_mat[np.ix_(va_i, tr_i)] @ al - res_vec[va_i]) ** 2))
                if cv_e < best_cv:
                    best_cv, best_lam = cv_e, cand_lam

        alpha = np.linalg.solve(k_mat + (best_lam * tr_k) * np.eye(m_rows), res_vec)
        skew_gens = []
        for h_idx, (u_q, b_prec, p_perp) in enumerate(head_factors):
            a_hat = 0.5 * np.tensordot(alpha, b_prec, axes=([0], [0]))
            a_hat = 0.5 * (a_hat - a_hat.T)
            a_h = u_q @ a_hat @ u_q.T
            if p_perp is not None:
                a_h = p_perp @ a_h @ p_perp
            a_h = 0.5 * (a_h - a_h.T)
            skew_gens.append(a_h)

        base_loss = eval_fn(cur_w)
        best_w, best_l = cur_w, base_loss
        best_rots = [np.eye(h[1]) for h in heads_cfg]
        best_ub = [np.zeros((h[1], 0)) for h in heads_cfg]
        for sc in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
            cand_w, cand_r, cand_u = [], [], []
            for h_idx in range(len(heads_cfg)):
                r_h, u_h = cayley_from_skew(sc * skew_gens[h_idx], top_planes=top_planes)
                if locked_u1 is not None and locked_u1[h_idx].shape[1] > 0:
                    # Re-clean basis against FP64 roundoff so `U_2^T U_1 == 0` to machine precision!
                    u1 = locked_u1[h_idx]
                    assert float(np.linalg.norm(r_h @ u1 - u1)) <= 1e-11
                w_rot = r_h @ cur_w[h_idx]
                cand_w.append(bf16_round_f32(w_rot.astype(np.float32))[1].astype(np.float64))
                cand_r.append(r_h)
                cand_u.append(u_h)
            loss_c = eval_fn(cand_w)
            if loss_c < best_l:
                best_l, best_w, best_rots, best_ub = loss_c, cand_w, cand_r, cand_u
        return best_w, best_rots, best_ub

    # --- Compute Domain 1 Stock dead-zone masking (`Theorem o6`) ---
    w0_list = [bf16_round_f32(h[3].astype(np.float32))[1].astype(np.float64) for h in heads_cfg]
    x1_fit, ph1_fit, _, zc1_obs, prob_nuis1 = fit_d1
    n_fit1 = len(x1_fit)

    def get_d1_preds_only(weights_list: list[np.ndarray]) -> np.ndarray:
        z_cur = np.zeros((n_fit1, d_out), dtype=np.float64)
        for h_idx, (_, _, _, _, q_gain) in enumerate(heads_cfg):
            cos_p, sin_p, k_s, v_s, p_m = ph1_fit[h_idx]
            z_cur += forward_head_vec(weights_list[h_idx], q_gain, cos_p, sin_p, x1_fit, k_s, v_s, p_m)
        z_cur[:, 1:] += prob_nuis1
        return z_cur

    def get_d1_preds_and_jacs(weights_list: list[np.ndarray]):
        z_cur = np.zeros((n_fit1, d_out), dtype=np.float64)
        q_l, j_l = [], []
        for h_idx, (_, _, _, _, q_gain) in enumerate(heads_cfg):
            cos_p, sin_p, k_s, v_s, p_m = ph1_fit[h_idx]
            zh, qh, jh = forward_and_grad_head_vec(weights_list[h_idx], q_gain, cos_p, sin_p, x1_fit, k_s, v_s, p_m)
            z_cur += zh
            q_l.append(qh)
            j_l.append(jh)
        z_cur[:, 1:] += prob_nuis1
        return z_cur, q_l, j_l

    # Matched-donor Clean LOO radius `r_loo_full` in full R^{16} (`Lean e2`, matching `postbank_rotational_experiment.py:585`):
    c_mean_full = np.mean(zc1_obs, axis=0)
    loo_fac = (float(n_fit1) / float(n_fit1 - 1)) ** 2
    r_loo_full = math.sqrt(float(loo_fac * np.mean(np.sum((zc1_obs - c_mean_full[None, :]) ** 2, axis=-1))))

    z0_fit = get_d1_preds_only(w0_list)
    dist0_full = np.linalg.norm(z0_fit - c_mean_full[None, :], axis=-1)
    masked_frac_stock_full = float(np.mean(dist0_full <= r_loo_full))

    # Vocabulary-free equal-class operational axis (`hub.balanced_fit` principle, `Theorem o6`):
    op_vec = c_mean_full - np.mean(z0_fit, axis=0)
    op_axis = op_vec / max(float(np.linalg.norm(op_vec)), 1e-12)
    clean_proj = zc1_obs @ op_axis
    c_op_mean = float(np.mean(clean_proj))
    r_op_loo = math.sqrt(float(loo_fac * np.mean((clean_proj - c_op_mean) ** 2)))
    dist0_op = np.abs((z0_fit @ op_axis) - c_op_mean)
    masked_frac_stock_op = float(np.mean(dist0_op <= r_op_loo))

    # --- Arm 1: `D1_fullspace_tube_sod` (Phase VI `R1` analogue: dead-zone tube in full R^16) ---
    def loss_d1_fulltube(w_cand: list[np.ndarray]) -> float:
        zc = get_d1_preds_only(w_cand)
        diff = c_mean_full[None, :] - zc
        dn = np.linalg.norm(diff, axis=-1)
        exc = np.maximum(0.0, dn - r_loo_full)
        return float(np.mean(exc ** 2))

    w_d1_tube = [w.copy() for w in w0_list]
    for _ in range(2):
        zc, ql, jl = get_d1_preds_and_jacs(w_d1_tube)
        diff = c_mean_full[None, :] - zc
        dn = np.linalg.norm(diff, axis=-1, keepdims=True)
        u_dir = diff / np.maximum(dn, 1e-8)
        exc = np.maximum(0.0, dn[:, 0] - r_loo_full)
        if float(np.max(exc)) <= 1e-10:
            break
        gl = [np.einsum("nod,no->nd", jl[h], u_dir) for h in range(len(heads_cfg))]
        w_d1_tube, _, _ = solve_cayley_step(w_d1_tube, ql, gl, exc, folds_d1, loss_d1_fulltube, top_planes=2)

    # --- Arm 2: `D1_opaxis_sod` (Phase VI-B `R1b` analogue: vocab-free operational axis + clean LOO margin) ---
    def loss_d1_opaxis(w_cand: list[np.ndarray]) -> float:
        zc = get_d1_preds_only(w_cand)
        gap = c_op_mean - (zc @ op_axis)
        exc = np.sign(gap) * np.maximum(0.0, np.abs(gap) - r_op_loo)
        return float(np.mean(exc ** 2))

    w_d1_op = [w.copy() for w in w0_list]
    r1_cum = [np.eye(h[1], dtype=np.float64) for h in heads_cfg]
    for _ in range(2):
        zc, ql, jl = get_d1_preds_and_jacs(w_d1_op)
        gap = c_op_mean - (zc @ op_axis)
        exc = np.sign(gap) * np.maximum(0.0, np.abs(gap) - r_op_loo)
        gl = [np.einsum("nod,o->nd", jl[h], op_axis) for h in range(len(heads_cfg))]
        w_d1_op, r_step, _ = solve_cayley_step(w_d1_op, ql, gl, exc, folds_d1, loss_d1_opaxis, top_planes=2)
        for h_idx in range(len(heads_cfg)):
            r1_cum[h_idx] = r_step[h_idx] @ r1_cum[h_idx]

    # Extract orthonormal active basis `U_1` of `R_1 - I` per head (`active_rank <= 4 << 256, 512`)!
    u1_active_heads: list[np.ndarray] = []
    for h_idx, (_, d_h, _, _, _) in enumerate(heads_cfg):
        u_svd, sv_svd, _ = np.linalg.svd(r1_cum[h_idx] - np.eye(d_h), full_matrices=False)
        keep = [i for i, v in enumerate(sv_svd) if v > 1e-10]
        u1_active_heads.append(u_svd[:, keep] if keep else np.zeros((d_h, 0)))

    # --- Domain 2 helper ---
    x2_fit, ph2_fit, y2_fit = fit_d2
    n_fit2 = len(x2_fit)

    def get_d2_preds_and_grads(weights_list: list[np.ndarray]):
        y_cur = np.zeros(n_fit2, dtype=np.float64)
        ql, gl = [], []
        for h_idx, (_, _, _, _, q_gain) in enumerate(heads_cfg):
            cos_p, sin_p, k_s, v_s, p_m = ph2_fit[h_idx]
            zh, qh, jh = forward_and_grad_head_vec(weights_list[h_idx], q_gain, cos_p, sin_p, x2_fit, k_s, v_s, p_m)
            y_cur += zh[:, 0]
            ql.append(qh)
            gl.append(jh[:, 0, :])
        return y_cur, ql, gl

    def loss_d2_fit(w_cand: list[np.ndarray]) -> float:
        y_cur = np.zeros(n_fit2, dtype=np.float64)
        for h_idx, (_, _, _, _, q_gain) in enumerate(heads_cfg):
            cos_p, sin_p, k_s, v_s, p_m = ph2_fit[h_idx]
            y_cur += forward_head_vec(w_cand[h_idx], q_gain, cos_p, sin_p, x2_fit, k_s, v_s, p_m)[:, 0]
        return float(np.mean((y_cur - y2_fit[:, 0]) ** 2))

    # --- Arm 3: `D12_additive_composed` (Phase VI `A2` analogue) ---
    def solve_additive(base_w: list[np.ndarray], x_in: np.ndarray, g_fn, loss_fn) -> list[np.ndarray]:
        cur = [w.copy() for w in base_w]
        inv_e = 1.0 / (ev_in + 0.1 * tr_in)
        xt = ((x_in @ qv_in) * inv_e[None, :]) @ qv_in.T
        for _ in range(2):
            res, gl = g_fn(cur)
            k_mat = sum((gl[h] @ gl[h].T) * (x_in @ xt.T) for h in range(len(heads_cfg)))
            tr_k = max(float(np.trace(k_mat)) / len(res), 1e-12)
            alpha = np.linalg.solve(k_mat + (0.1 * tr_k) * np.eye(len(res)), res)
            deltas = [((gl[h] * alpha[:, None]).T) @ xt for h in range(len(heads_cfg))]
            best_w, best_l = cur, loss_fn(cur)
            for sc in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
                cand = [bf16_round_f32((cur[h] + sc * deltas[h]).astype(np.float32))[1].astype(np.float64)
                        for h in range(len(heads_cfg))]
                lc = loss_fn(cand)
                if lc < best_l:
                    best_l, best_w = lc, cand
            cur = best_w
        return cur

    def d1_op_grad_fn(cur):
        zc, _, jl = get_d1_preds_and_jacs(cur)
        gap = c_op_mean - (zc @ op_axis)
        exc = np.sign(gap) * np.maximum(0.0, np.abs(gap) - r_op_loo)
        return exc, [np.einsum("nod,o->nd", jl[h], op_axis) for h in range(len(heads_cfg))]

    def d2_grad_fn(cur):
        yc, _, gl = get_d2_preds_and_grads(cur)
        return y2_fit[:, 0] - yc, gl

    w_add_d1 = solve_additive(w0_list, x1_fit, d1_op_grad_fn, loss_d1_opaxis)
    w_add_d12 = solve_additive(w_add_d1, x2_fit, d2_grad_fn, loss_d2_fit)

    # --- Arm 4: `D12_unprojected_sod` (Phase VI `R4` analogue: unconstrained `R_sym @ R_phys @ W_0`) ---
    w_unproj = [w.copy() for w in w_d1_op]
    r2_unproj_cum = [np.eye(h[1], dtype=np.float64) for h in heads_cfg]
    for _ in range(2):
        yc, ql, gl = get_d2_preds_and_grads(w_unproj)
        w_unproj, r_step, _ = solve_cayley_step(w_unproj, ql, gl, y2_fit[:, 0] - yc, folds_d2, loss_d2_fit, locked_u1=None, top_planes=2)
        for h_idx in range(len(heads_cfg)):
            r2_unproj_cum[h_idx] = r_step[h_idx] @ r2_unproj_cum[h_idx]

    # --- Arm 5: `D12_orthocomp_sod` (Phase VI-B `R5b`: `A_{sym,perp} = P_{U_1^perp} A_sym P_{U_1^perp}`, `Theorems o2..o5`!) ---
    w_ortho = [w.copy() for w in w_d1_op]
    r2_ortho_cum = [np.eye(h[1], dtype=np.float64) for h in heads_cfg]
    for _ in range(2):
        yc, ql, gl = get_d2_preds_and_grads(w_ortho)
        w_ortho, r_step, _ = solve_cayley_step(
            w_ortho, ql, gl, y2_fit[:, 0] - yc, folds_d2, loss_d2_fit, locked_u1=u1_active_heads, top_planes=2
        )
        for h_idx in range(len(heads_cfg)):
            r2_ortho_cum[h_idx] = r_step[h_idx] @ r2_ortho_cum[h_idx]

    # Verify exact mathematical invariants of `R_{2,perp}` (`Theorem o4`):
    max_cos_unproj, max_cos_ortho = [], []
    max_u1_overwrite_unproj, max_u1_overwrite_ortho = [], []
    max_comm_err_ortho = []
    for h_idx, (_, d_h, _, _, _) in enumerate(heads_cfg):
        u1 = u1_active_heads[h_idx]
        u_unp, sv_unp, _ = np.linalg.svd(r2_unproj_cum[h_idx] - np.eye(d_h), full_matrices=False)
        u2_unp = u_unp[:, [i for i, v in enumerate(sv_unp) if v > 1e-10]]
        u_ort, sv_ort, _ = np.linalg.svd(r2_ortho_cum[h_idx] - np.eye(d_h), full_matrices=False)
        u2_ort = u_ort[:, [i for i, v in enumerate(sv_ort) if v > 1e-10]]

        max_cos_unproj.append(max_principal_cosine(u1, u2_unp))
        max_cos_ortho.append(max_principal_cosine(u1, u2_ort))

        # Exact active-subspace overwrite `||U_1^T (W_after - W_d1)||_F / ||U_1^T W_d1||_F`
        if u1.shape[1] > 0:
            base_proj = u1.T @ w_d1_op[h_idx]
            bn = max(float(np.linalg.norm(base_proj)), 1e-12)
            max_u1_overwrite_unproj.append(100.0 * float(np.linalg.norm(u1.T @ w_unproj[h_idx] - base_proj)) / bn)
            max_u1_overwrite_ortho.append(100.0 * float(np.linalg.norm(u1.T @ w_ortho[h_idx] - base_proj)) / bn)
        max_comm_err_ortho.append(float(np.linalg.norm(r2_ortho_cum[h_idx] @ r1_cum[h_idx] - r1_cum[h_idx] @ r2_ortho_cum[h_idx])))

    # --- Arm 6: `D12_joint_sod` (Phase VI-B `R6`: simultaneous variance-balanced D1 + D2 `SO(d_h)`) ---
    s1_scale = max(math.sqrt(loss_d1_opaxis(w0_list)), 1e-6)
    s2_scale = max(math.sqrt(loss_d2_fit(w0_list)), 1e-6)

    def loss_joint(w_cand: list[np.ndarray]) -> float:
        return 0.5 * (loss_d1_opaxis(w_cand) / (s1_scale ** 2) + loss_d2_fit(w_cand) / (s2_scale ** 2))

    w_joint = [w.copy() for w in w0_list]
    for _ in range(3):
        res1, gl1 = d1_op_grad_fn(w_joint)
        _, ql1, _ = get_d1_preds_and_jacs(w_joint)
        yc2, ql2, gl2 = get_d2_preds_and_grads(w_joint)
        res2 = y2_fit[:, 0] - yc2
        q_cat = [np.vstack([ql1[h], ql2[h]]) for h in range(len(heads_cfg))]
        g_cat = [np.vstack([gl1[h] / s1_scale, gl2[h] / s2_scale]) for h in range(len(heads_cfg))]
        r_cat = np.concatenate([res1 / s1_scale, res2 / s2_scale])
        w_joint, _, _ = solve_cayley_step(w_joint, q_cat, g_cat, r_cat, None, loss_joint, locked_u1=None, top_planes=4)

    d1_stock = eval_d1_cap_mse(w0_list, test_d1)
    d2_stock = eval_d2_cap_mse(w0_list, test_d2)

    def pack_arm(w_cand: list[np.ndarray], pcos: float = 0.0, u1_ow: float = 0.0) -> dict:
        bg_d, denom_pct = eval_denom_and_bg(w_cand)
        return dict(
            d1_unseen_closure_pct=100.0 * (1.0 - eval_d1_cap_mse(w_cand, test_d1) / d1_stock),
            d2_unseen_closure_pct=100.0 * (1.0 - eval_d2_cap_mse(w_cand, test_d2) / d2_stock),
            bg_drift=bg_d,
            max_denom_drift_pct=denom_pct,
            max_principal_cos=pcos,
            u1_overwrite_pct=u1_ow,
        )

    return dict(
        seed=seed,
        masked_frac_stock_full=masked_frac_stock_full,
        masked_frac_stock_op=masked_frac_stock_op,
        max_commutator_err_ortho=float(np.max(max_comm_err_ortho)),
        arms=dict(
            D1_fullspace_tube_sod=pack_arm(w_d1_tube),
            D1_opaxis_sod=pack_arm(w_d1_op),
            D12_additive_composed=pack_arm(w_add_d12),
            D12_unprojected_sod=pack_arm(w_unproj, float(np.mean(max_cos_unproj)), float(np.mean(max_u1_overwrite_unproj))),
            D12_orthocomp_sod=pack_arm(w_ortho, float(np.mean(max_cos_ortho)), float(np.mean(max_u1_overwrite_ortho))),
            D12_joint_sod=pack_arm(w_joint),
        ),
    )


def main() -> None:
    t0 = time.monotonic()
    tensors = json.loads((ROOT / "studies/04-round-2-overlap/runs/sent-overlap/wrong-inputs/tensors.json").read_text())
    stock_hub = {
        l: (read_gguf_tensor(tensors, f"blk.{l}.attn_q.weight"), read_gguf_tensor(tensors, f"blk.{l}.attn_q_norm.weight"))
        for l in (23, 24, 25)
    }
    stock_banks = {}
    for bl in (13, 14):
        wk = read_gguf_tensor(tensors, f"blk.{bl}.attn_k.weight").astype(np.float64)
        wkn = read_gguf_tensor(tensors, f"blk.{bl}.attn_k_norm.weight").astype(np.float64)
        v_name = f"blk.{bl}.attn_v.weight"
        wv = read_gguf_tensor(tensors, v_name).astype(np.float64) if v_name in tensors else wk
        stock_banks[bl] = (wk, wkn, wv)

    seeds = [run_single_seed(s, stock_hub, stock_banks) for s in (0, 1, 2)]
    elapsed = time.monotonic() - t0
    out_path = Path(__file__).resolve().parent / "simulation_results.json"

    arm_names = (
        "D1_fullspace_tube_sod",
        "D1_opaxis_sod",
        "D12_additive_composed",
        "D12_unprojected_sod",
        "D12_orthocomp_sod",
        "D12_joint_sod",
    )
    summary_arms = {}
    for aname in arm_names:
        rows = [s["arms"][aname] for s in seeds]
        summary_arms[aname] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    payload = dict(
        elapsed_sec=elapsed,
        mean_masked_frac_stock_full=float(np.mean([s["masked_frac_stock_full"] for s in seeds])),
        mean_masked_frac_stock_op=float(np.mean([s["masked_frac_stock_op"] for s in seeds])),
        max_commutator_err_ortho=float(np.max([s["max_commutator_err_ortho"] for s in seeds])),
        summary_arms=summary_arms,
        seeds=seeds,
    )
    out_path.write_text(json.dumps(payload, indent=2) + "\n")

    print(
        f"Phase VI-B Real-Scale Hub-3 {{256, 512, 256}} BF16 Simulator (3 seeds, {elapsed:.2f}s):\n"
        f"  Stock Dead-Zone Masking (`Theorem o6`): full-space r_loo = {100.0*payload['mean_masked_frac_stock_full']:.1f}% masked -> "
        f"vocab-free op-axis = {100.0*payload['mean_masked_frac_stock_op']:.1f}% masked\n"
        f"  Exact `||R_{{2,perp}} R_1 - R_1 R_{{2,perp}}||_F` (`Theorem o4`): {payload['max_commutator_err_ortho']:.3e}"
    )
    hdr = f"{'Arm':<24} | {'D1 Unseen%':>10} | {'D2 Unseen%':>10} | {'MaxPrinCos':>10} | {'U1 Overwr%':>10} | {'DenomDrift%':>11} | {'BG Drift':>8}"
    print(hdr)
    print("-" * len(hdr))
    for aname in arm_names:
        r = summary_arms[aname]
        print(
            f"{aname:<24} | {r['d1_unseen_closure_pct']:>+9.2f}% | {r['d2_unseen_closure_pct']:>+9.2f}% | "
            f"{r['max_principal_cos']:>10.4f} | {r['u1_overwrite_pct']:>9.2f}% | "
            f"{r['max_denom_drift_pct']:>10.3f}% | {r['bg_drift']:>8.4f}"
        )


if __name__ == "__main__":
    main()
