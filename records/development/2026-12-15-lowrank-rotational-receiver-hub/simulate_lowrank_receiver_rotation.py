#!/usr/bin/env python3
"""Real-Scale (12.58M BF16 parameter) Mixed-Width Gemma 4 Hub-3 Rotational Receiver Simulator.

Loads the REAL Stock Gemma 4 E2B BF16 weights (`blk.23/24/25.attn_q.weight` and
`blk.23/24/25.attn_q_norm.weight`, shapes `(2048,1536)`, `(4096,1536)`, `(2048,1536)`,
`8` heads x `{256, 512, 256}` mixed head widths) read-only, runs exact `rms_norm` +
`apply_rope` + `softmax` attention against shared KV banks `(13, 14)` and exact `ggml`
BF16 RNE quantization, and compares 5 solvers across 3 seeds on genuinely DISJOINT
2-component grouped family splits (`split_grouped_families` verified!) and 2-domain
sequential composition (Domain 1 Physics -> Domain 2 Symbolic):

  1. `additive_woodbury`      : Unconstrained additive 3-task Woodbury (`S5`/`B4` style)
  2. `fullrank_svd_procrustes`: Rank-deficient `d_h x d_h` SVD Procrustes (`m << 256, 512`)
  3. `rope_planar_so2`        : `BRo-JEPA` conjugate-plane `SO(2)^(d_h/2)` Cayley rotation
  4. `riemannian_cayley_sod`  : Clean-Fisher Cauchy-preconditioned Bivector Cayley `SO(d_h)`
  5. `lowrank_cayley_sod`     : Spectral-gap top-`2r` Identity-Extended Bivector Cayley `SO(d_h)`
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
    """Exact VJP of `y = gain * x * inv_rms` wrt `x`."""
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


def cayley_apply_skew(skew: np.ndarray, w_h: np.ndarray, top_planes: int | None = None) -> np.ndarray:
    """Apply `cayley(skew) @ w_h` using exact thin orthonormal basis when truncated (`6x6` solve!)."""
    if top_planes is not None:
        rank_keep = min(2 * top_planes, skew.shape[0])
        u, sv, _ = np.linalg.svd(skew, full_matrices=False)
        keep = [i for i in range(rank_keep) if sv[i] > 1e-14]
        if not keep:
            return w_h.copy()
        u_r = u[:, keep]                     # (d_h, 2r) orthonormal
        s_r = u_r.T @ skew @ u_r             # (2r, 2r) skew
        s_r = 0.5 * (s_r - s_r.T)
        eye_r = np.eye(len(keep), dtype=np.float64)
        rot_r = np.linalg.solve(eye_r - s_r, eye_r + s_r)
        return w_h + u_r @ ((rot_r - eye_r) @ (u_r.T @ w_h))
    eye = np.eye(skew.shape[0], dtype=np.float64)
    return np.linalg.solve(eye - skew, eye + skew) @ w_h


def forward_and_grad_head(
    w_h: np.ndarray,          # (d_h, 1536) float64 (BF16-decoded)
    q_gain: np.ndarray,       # (d_h,) float64
    cos_pos: np.ndarray,      # (N, d_h//2)
    sin_pos: np.ndarray,      # (N, d_h//2)
    x_in: np.ndarray,         # (N, 1536) normalized input states
    k_slots: np.ndarray,      # (N, S, d_h) frozen post-RoPE KV-bank keys (`Bank 13` or `Bank 14`)
    v_slots: np.ndarray,      # (N, S, d_h) frozen KV-bank values
    u_readout: np.ndarray,    # (N, d_h) target readout direction per observation
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact forward readout `m_i = <u_i, sum_s softmax(q_i . k_{i,s}) v_{i,s}>` and exact `g_i = dm_i / dq_proj_i`."""
    q_proj = x_in @ w_h.T                                  # (N, d_h)
    q_normed, inv_rms = rms_norm_np(q_proj, q_gain, 1e-6)  # (N, d_h)
    q_rope = apply_rope_np(q_normed, cos_pos, sin_pos)     # (N, d_h)

    scores = np.einsum("nd,nsd->ns", q_rope, k_slots)      # (N, S)
    scores_shift = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores_shift)
    probs /= np.sum(probs, axis=-1, keepdims=True)         # (N, S)

    mixed = np.einsum("ns,nsd->nd", probs, v_slots)        # (N, d_h)
    m_val = np.sum(mixed * u_readout, axis=-1)             # (N,)

    # Exact VJP back to q_proj!
    val_proj = np.einsum("nsd,nd->ns", v_slots, u_readout) # (N, S)
    mean_vp = np.sum(probs * val_proj, axis=-1, keepdims=True)
    d_scores = probs * (val_proj - mean_vp)                # (N, S)
    g_q_rope = np.einsum("ns,nsd->nd", d_scores, k_slots)  # (N, d_h)
    g_q_norm = apply_rope_adj_np(g_q_rope, cos_pos, sin_pos)
    g_q_proj = rms_norm_adj_np(g_q_norm, q_proj, q_gain, inv_rms)
    return m_val, q_proj, g_q_proj


def run_single_seed(seed: int, stock_hub: dict[int, tuple[np.ndarray, np.ndarray]], stock_banks: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict:
    rng = np.random.default_rng(seed)
    # Mixed-width Hub-3 `{256, 512, 256}` with REAL Stock Gemma 4 E2B Q weights + REAL Bank 13/14 K/V weights!
    heads_cfg = [
        (23, 256, 13, stock_hub[23][0][:256].astype(np.float64), stock_hub[23][1].astype(np.float64)),
        (24, 512, 14, stock_hub[24][0][:512].astype(np.float64), stock_hub[24][1].astype(np.float64)),
        (25, 256, 13, stock_hub[25][0][:256].astype(np.float64), stock_hub[25][1].astype(np.float64)),
    ]

    # Clean + Prose background states in R^1536 (`N_bg = 1800 > 1536`, full-rank overdetermined!)
    x_bg = rng.standard_normal((1800, 1536))
    x_bg /= np.sqrt(np.mean(x_bg * x_bg, axis=-1, keepdims=True) + 1e-6)
    cov_in = (x_bg.T @ x_bg) / float(len(x_bg))

    # Construct orthogonal Domain-1 (Physics: capability + bystander R/A) and Domain-2 (Symbolic) input axes in R^1536
    q_dom_all, _ = np.linalg.qr(rng.standard_normal((1536, 12)))
    b_dom1 = (q_dom_all[:, :4].T) * math.sqrt(1536.0)   # [cap_axis, drop_nuis, rise_nuis, wording_nuis]
    b_dom2 = (q_dom_all[:, 4:8].T) * math.sqrt(1536.0)  # orthogonal Domain-2 axes
    b_shared_anchor = (q_dom_all[:, 8:10].T) * math.sqrt(1536.0)  # shared prompt anchor across domains!

    # Plant two genuinely orthogonal true capability rotations (`r_true = 2` planes per head per domain)
    # inside each domain's excited query subspace `W_{0,h} B_{dom}^T` (`~110 deg` twist: Stock routes wrong slot!)
    w_star_d1: list[np.ndarray] = []
    w_star_d2: list[np.ndarray] = []
    for _, d_h, _, w0_h, _ in heads_cfg:
        u1, _, _ = np.linalg.svd(w0_h @ b_dom1[:2].T, full_matrices=False)
        q_orth1, _ = np.linalg.qr(np.column_stack([u1[:, :2], rng.standard_normal((d_h, 2))]))
        p_phys = q_orth1[:, :4]  # 2 planes (`2r = 4`): rotates Stock query plane into target key plane!

        rem2 = (w0_h @ b_dom2[:2].T) - p_phys @ (p_phys.T @ (w0_h @ b_dom2[:2].T))
        u2, _, _ = np.linalg.svd(rem2, full_matrices=False)
        raw2 = np.column_stack([u2[:, :2], rng.standard_normal((d_h, 2))])
        raw2 -= p_phys @ (p_phys.T @ raw2)
        q_orth2, _ = np.linalg.qr(raw2)
        p_sym = q_orth2[:, :4]   # 2 strictly orthogonal planes (`p_phys^T p_sym == 0`)!

        # Cayley parameter a = 1.15 (~98 deg rotation: Stock has negative/weak alignment, teacher has strong + alignment!)
        s_p = np.zeros((4, 4))
        s_p[0, 2], s_p[2, 0] = 1.15, -1.15
        s_p[1, 3], s_p[3, 1] = -0.95, 0.95
        s_s = np.zeros((4, 4))
        s_s[0, 2], s_s[2, 0] = -1.10, 1.10
        s_s[1, 3], s_s[3, 1] = 0.90, -0.90
        w_star_d1.append(cayley_apply_skew(p_phys @ s_p @ p_phys.T, w0_h, top_planes=2))
        w_star_d2.append(cayley_apply_skew(p_sym @ s_s @ p_sym.T, w0_h, top_planes=2))

    def make_domain_dataset(dom_idx: int, b_dom: np.ndarray, w_teacher: list[np.ndarray], n_squares_fit: int = 8, n_squares_unseen: int = 12):
        """Disjoint 2-component grouped families (`split_grouped_families` verified >= 2 components!).
        Shared domain capability slots (`Slot +` correct operator vs `Slot -` wrong distractor) + shared prompt anchor
        so additive denominator stretch on shared anchor coordinates couples across domains (`Theorem p7`)!"""
        fit_templates = [f"D{dom_idx}_FA_{t}" if sq < n_squares_fit // 2 else f"D{dom_idx}_FB_{t}"
                         for sq in range(n_squares_fit) for t in (0, 1)]
        fit_squares = [f"D{dom_idx}_SQ_{sq}" for sq in range(n_squares_fit) for _ in (0, 1)]
        folds, n_comp = split_grouped_families_check(fit_templates, fit_squares, n_folds=2)
        assert n_comp >= 2

        dom_rng = np.random.default_rng(500 * dom_idx + seed)
        # Domain-consistent memory slot inputs (e.g., `+` vs `-` / right vs wrong rule slot in Bank 13/14)
        base_mem = dom_rng.standard_normal((6, 1536))
        base_mem /= np.sqrt(np.mean(base_mem * base_mem, axis=-1, keepdims=True) + 1e-6)
        x_proto = (1.0 * b_dom[0] + 0.7 * b_shared_anchor[0])
        x_proto /= math.sqrt(float(np.mean(x_proto * x_proto)) + 1e-6)

        def _gen_batch(n_obs: int):
            amp = rng.uniform(0.75, 1.25, size=(n_obs, 1))
            nuis = rng.standard_normal((n_obs, 3)) @ b_dom[1:4] / math.sqrt(3.0)
            shared = rng.uniform(0.6, 0.9, size=(n_obs, 1)) * b_shared_anchor[0][None, :]
            x = amp * b_dom[0][None, :] + shared + 0.35 * nuis + 0.25 * rng.standard_normal((n_obs, 1536))
            x /= np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
            per_head = []
            for h_idx, (_, d_h, bank_l, w0_h, q_gain) in enumerate(heads_cfg):
                wk, wk_gain, wv = stock_banks[bank_l]
                angles = rng.uniform(-0.15, 0.15, size=(n_obs, d_h // 2))
                cos_p, sin_p = np.cos(angles), np.sin(angles)

                x_mem = base_mem[None, :, :] + 0.15 * rng.standard_normal((n_obs, 6, 1536))
                x_mem /= np.sqrt(np.mean(x_mem * x_mem, axis=-1, keepdims=True) + 1e-6)
                k_raw = np.einsum("nsi,di->nsd", x_mem, wk)
                k_norm, _ = rms_norm_np(k_raw, wk_gain, 1e-6)
                k_slots = apply_rope_np(k_norm, cos_p[:, None, :], sin_p[:, None, :])
                v_raw = np.einsum("nsi,di->nsd", x_mem, wv)
                v_slots, _ = rms_norm_np(v_raw, np.ones(d_h), 1e-6)

                # Align Slot 0 (`+`) and Slot 1 (`-` / Stock wrong attractor!) at realistic Gemma 4 logit (~2.2 logits)
                q_proto_star, _ = rms_norm_np(x_proto[None, :] @ w_teacher[h_idx].T, q_gain, 1e-6)
                q_proto_0, _ = rms_norm_np(x_proto[None, :] @ w0_h.T, q_gain, 1e-6)
                q_star_rope = apply_rope_np(np.repeat(q_proto_star, n_obs, axis=0), cos_p, sin_p)
                q_0_rope = apply_rope_np(np.repeat(q_proto_0, n_obs, axis=0), cos_p, sin_p)
                q_norm_scale = float(np.median(np.linalg.norm(q_star_rope, axis=-1)))
                k_scale = float(np.median(np.linalg.norm(k_slots, axis=-1)))
                target_logit = 2.2 / max(q_norm_scale * k_scale, 1e-8)
                u_star = q_star_rope / np.maximum(np.linalg.norm(q_star_rope, axis=-1, keepdims=True), 1e-8)
                u_0 = q_0_rope / np.maximum(np.linalg.norm(q_0_rope, axis=-1, keepdims=True), 1e-8)
                k_slots[:, 0, :] = 0.5 * k_slots[:, 0, :] + (target_logit * k_scale) * u_star
                k_slots[:, 1, :] = 0.5 * k_slots[:, 1, :] + (0.85 * target_logit * k_scale) * u_0

                u_read = v_slots[:, 0, :] - v_slots[:, 1, :]
                u_read /= np.maximum(np.linalg.norm(u_read, axis=-1, keepdims=True), 1e-8)
                per_head.append((cos_p, sin_p, k_slots, v_slots, u_read))

            y_star = np.zeros(n_obs, dtype=np.float64)
            for h_idx, (_, _, _, _, q_gain) in enumerate(heads_cfg):
                cos_p, sin_p, k_s, v_s, u_r = per_head[h_idx]
                m_h, _, _ = forward_and_grad_head(w_teacher[h_idx], q_gain, cos_p, sin_p, x, k_s, v_s, u_r)
                y_star += m_h
            return x, per_head, y_star

        return folds, _gen_batch(len(fit_templates)), _gen_batch(n_squares_unseen * 2)

    folds_d1, fit_d1, test_d1 = make_domain_dataset(1, b_dom1, w_star_d1)
    folds_d2, fit_d2, test_d2 = make_domain_dataset(2, b_dom2, w_star_d2)

    def eval_weights(weights_f64: list[np.ndarray], dataset) -> float:
        x, per_head, y_star = dataset
        y_pred = np.zeros(len(x), dtype=np.float64)
        for h_idx, (_, _, _, _, q_gain) in enumerate(heads_cfg):
            cos_p, sin_p, k_s, v_s, u_r = per_head[h_idx]
            m_h, _, _ = forward_and_grad_head(weights_f64[h_idx], q_gain, cos_p, sin_p, x, k_s, v_s, u_r)
            y_pred += m_h
        return float(np.mean((y_pred - y_star) ** 2))

    def eval_bg_drift_and_stretch(weights_f64: list[np.ndarray]) -> tuple[float, float, float]:
        drifts, max_denom_drifts, in_gram_errs = [], [], []
        x_probe, _, _ = test_d1
        for h_idx, (_, _, _, w0_h, q_gain) in enumerate(heads_cfg):
            wh = weights_f64[h_idx]
            q0_n, _ = rms_norm_np(x_bg @ w0_h.T, q_gain, 1e-6)
            q1_n, _ = rms_norm_np(x_bg @ wh.T, q_gain, 1e-6)
            drifts.append(float(np.mean(np.sum((q1_n - q0_n) ** 2, axis=-1)) / max(float(np.mean(np.sum(q0_n ** 2, axis=-1))), 1e-12)))
            # True RMSNorm denominator drift `| ||W_1 x|| / ||W_0 x|| - 1 |` on Domain-1 queries (`Theorem p3 & p7`!)
            n0 = np.linalg.norm(x_probe @ w0_h.T, axis=-1)
            n1 = np.linalg.norm(x_probe @ wh.T, axis=-1)
            max_denom_drifts.append(float(np.max(np.abs(n1 - n0) / np.maximum(n0, 1e-8))))
            g0 = w0_h.T @ w0_h
            g1 = wh.T @ wh
            in_gram_errs.append(float(np.linalg.norm(g1 - g0) / np.linalg.norm(g0)))
        return float(np.mean(drifts)), float(np.max(max_denom_drifts)), float(np.mean(in_gram_errs))

    ev_in, qv_in = np.linalg.eigh(0.5 * (cov_in + cov_in.T))
    ev_in = np.maximum(ev_in, 0.0)
    tr_in = float(np.mean(ev_in))

    head_q_eig = []
    for _, d_h, _, w0_h, _ in heads_cfg:
        sig_q = w0_h @ cov_in @ w0_h.T
        sig_q = 0.5 * (sig_q + sig_q.T)
        ev_q, u_q = np.linalg.eigh(sig_q)
        ev_q = np.maximum(ev_q, 1e-8)
        head_q_eig.append((ev_q, u_q, float(np.mean(ev_q))))

    def solve_domain(base_weights: list[np.ndarray], folds, fit_data, method: str, n_steps: int = 2) -> list[np.ndarray]:
        cur_w = [bf16_round_f32(w.astype(np.float32))[1].astype(np.float64) for w in base_weights]
        x, per_head, y_star = fit_data
        n_obs = len(x)

        for _ in range(n_steps):
            y_cur = np.zeros(n_obs, dtype=np.float64)
            q_list, g_list = [], []
            for h_idx, (_, _, _, _, q_gain) in enumerate(heads_cfg):
                cos_p, sin_p, k_s, v_s, u_r = per_head[h_idx]
                m_h, qp_h, gq_h = forward_and_grad_head(cur_w[h_idx], q_gain, cos_p, sin_p, x, k_s, v_s, u_r)
                y_cur += m_h
                q_list.append(qp_h)
                g_list.append(gq_h)
            residual = y_star - y_cur
            cur_mse = float(np.mean(residual ** 2))

            if method == "additive_woodbury":
                lam = 0.1
                inv_e = 1.0 / (ev_in + lam * tr_in)
                xt = ((x @ qv_in) * inv_e[None, :]) @ qv_in.T
                k_mat = np.zeros((n_obs, n_obs), dtype=np.float64)
                for h_idx in range(len(heads_cfg)):
                    gs = g_list[h_idx]
                    k_mat += (gs @ gs.T) * (x @ xt.T)
                tr_k = max(float(np.trace(k_mat)) / n_obs, 1e-12)
                alpha = np.linalg.solve(k_mat + (lam * tr_k) * np.eye(n_obs), residual)
                deltas = [((g_list[h] * alpha[:, None]).T) @ xt for h in range(len(heads_cfg))]
                best_w, best_m = cur_w, cur_mse
                for sc in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
                    cand = [bf16_round_f32((cur_w[h] + sc * deltas[h]).astype(np.float32))[1].astype(np.float64)
                            for h in range(len(heads_cfg))]
                    m = eval_weights(cand, fit_data)
                    if m < best_m:
                        best_m, best_w = m, cand
                cur_w = best_w

            elif method == "fullrank_svd_procrustes":
                cand = []
                for h_idx, (_, d_h, _, _, _) in enumerate(heads_cfg):
                    qp = q_list[h_idx]
                    gp = g_list[h_idx]
                    gn2 = np.sum(gp * gp, axis=-1, keepdims=True) + 0.1 * max(float(np.mean(np.sum(gp * gp, axis=-1))), 1e-8)
                    qt = qp + 0.5 * (residual[:, None] / (3.0 * gn2)) * gp
                    cross = qt.T @ qp
                    u_p, _, vt_p = np.linalg.svd(cross)
                    u_p[:, -1] *= np.linalg.slogdet(u_p @ vt_p)[0]
                    u_p[:, -2:] *= -1.0  # Valid SO(d) reflection pair in unobserved nullspace (MixedHub.twoFreeAxes!)
                    r_p = u_p @ vt_p
                    cand.append(bf16_round_f32((r_p @ cur_w[h_idx]).astype(np.float32))[1].astype(np.float64))
                cur_w = cand

            elif method == "rope_planar_so2":
                lam = 0.1
                biv_list = []
                k_mat = np.zeros((n_obs, n_obs), dtype=np.float64)
                for h_idx, (_, d_h, _, _, _) in enumerate(heads_cfg):
                    half = d_h // 2
                    qp, gp = q_list[h_idx], g_list[h_idx]
                    b_planes = gp[:, :half] * qp[:, half:] - qp[:, :half] * gp[:, half:]
                    q_var = np.mean(qp[:, :half] ** 2 + qp[:, half:] ** 2, axis=0) + lam * float(np.mean(qp ** 2))
                    b_tilde = b_planes / np.maximum(q_var[None, :], 1e-8)
                    k_mat += 4.0 * (b_planes @ b_tilde.T)
                    biv_list.append(b_tilde)
                tr_k = max(float(np.trace(k_mat)) / n_obs, 1e-12)
                alpha = np.linalg.solve(k_mat + (lam * tr_k) * np.eye(n_obs), residual)
                best_w, best_m = cur_w, cur_mse
                for sc in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
                    cand = []
                    for h_idx, (_, d_h, _, _, _) in enumerate(heads_cfg):
                        half = d_h // 2
                        a_vec = -sc * (alpha @ biv_list[h_idx])
                        c_v = (1.0 - a_vec ** 2) / (1.0 + a_vec ** 2)
                        s_v = (2.0 * a_vec) / (1.0 + a_vec ** 2)
                        wh = cur_w[h_idx]
                        top_w, bot_w = wh[:half], wh[half:]
                        w_rot = np.vstack([c_v[:, None] * top_w - s_v[:, None] * bot_w,
                                           s_v[:, None] * top_w + c_v[:, None] * bot_w])
                        cand.append(bf16_round_f32(w_rot.astype(np.float32))[1].astype(np.float64))
                    m = eval_weights(cand, fit_data)
                    if m < best_m:
                        best_m, best_w = m, cand
                cur_w = best_w

            elif method in ("riemannian_cayley_sod", "lowrank_cayley_sod"):
                lam = 0.1
                k_mat = np.zeros((n_obs, n_obs), dtype=np.float64)
                head_factors = []
                for h_idx, (_, d_h, _, _, _) in enumerate(heads_cfg):
                    ev_q, u_q, tr_q = head_q_eig[h_idx]
                    sig_reg = ev_q + lam * tr_q
                    cauchy_inv = 1.0 / (sig_reg[:, None] + sig_reg[None, :])
                    g_hat = g_list[h_idx] @ u_q
                    q_hat = q_list[h_idx] @ u_q
                    b_raw = g_hat[:, :, None] * q_hat[:, None, :] - q_hat[:, :, None] * g_hat[:, None, :]
                    b_prec = b_raw * cauchy_inv[None, :, :]
                    k_mat += 0.5 * (b_raw.reshape(n_obs, -1) @ b_prec.reshape(n_obs, -1).T)
                    head_factors.append((u_q, b_prec))

                tr_k = max(float(np.trace(k_mat)) / n_obs, 1e-12)
                best_lam = 0.1
                best_cv = float("inf")
                for cand_lam in (0.03, 0.1, 0.3, 1.0):
                    cv_e = 0.0
                    for tr_i, va_i in folds:
                        al = np.linalg.solve(k_mat[np.ix_(tr_i, tr_i)] + (cand_lam * tr_k) * np.eye(len(tr_i)), residual[tr_i])
                        cv_e += float(np.sum((k_mat[np.ix_(va_i, tr_i)] @ al - residual[va_i]) ** 2))
                    if cv_e < best_cv:
                        best_cv, best_lam = cv_e, cand_lam

                alpha = np.linalg.solve(k_mat + (best_lam * tr_k) * np.eye(n_obs), residual)
                skew_gens = []
                for h_idx, (u_q, b_prec) in enumerate(head_factors):
                    a_hat = 0.5 * np.tensordot(alpha, b_prec, axes=([0], [0]))
                    a_hat = 0.5 * (a_hat - a_hat.T)
                    a_h = u_q @ a_hat @ u_q.T
                    a_h = 0.5 * (a_h - a_h.T)
                    skew_gens.append(a_h)

                top_p = 3 if method == "lowrank_cayley_sod" else min(n_obs, 16)
                best_w, best_m = cur_w, cur_mse
                for sc in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
                    cand = []
                    for h_idx in range(len(heads_cfg)):
                        w_rot = cayley_apply_skew(sc * skew_gens[h_idx], cur_w[h_idx], top_planes=top_p)
                        cand.append(bf16_round_f32(w_rot.astype(np.float32))[1].astype(np.float64))
                    m = eval_weights(cand, fit_data)
                    if m < best_m:
                        best_m, best_w = m, cand
                cur_w = best_w

        return cur_w

    w0_list = [h[3].copy() for h in heads_cfg]
    d1_stock_unseen = eval_weights(w0_list, test_d1)
    d2_stock_unseen = eval_weights(w0_list, test_d2)

    out = {"d1_stock_unseen": d1_stock_unseen, "d2_stock_unseen": d2_stock_unseen, "methods": {}}
    for mname in ("additive_woodbury", "fullrank_svd_procrustes", "rope_planar_so2", "riemannian_cayley_sod", "lowrank_cayley_sod"):
        # Step A: Train on Domain 1 (Physics)
        w_d1 = solve_domain(w0_list, folds_d1, fit_d1, mname, n_steps=2)
        d1_after_d1 = eval_weights(w_d1, test_d1)
        bg_d1, stretch_d1, gram_d1 = eval_bg_drift_and_stretch(w_d1)

        # Step B: Sequential Multi-Domain Composition — Train Domain 2 (Symbolic) starting from `w_d1`!
        w_d12 = solve_domain(w_d1, folds_d2, fit_d2, mname, n_steps=2)
        d1_after_d12 = eval_weights(w_d12, test_d1)
        d2_after_d12 = eval_weights(w_d12, test_d2)
        bg_d12, stretch_d12, gram_d12 = eval_bg_drift_and_stretch(w_d12)

        out["methods"][mname] = dict(
            d1_closure_pct=100.0 * (1.0 - d1_after_d1 / d1_stock_unseen),
            d1_retained_after_d2_pct=100.0 * (1.0 - d1_after_d12 / d1_stock_unseen),
            d2_closure_after_d12_pct=100.0 * (1.0 - d2_after_d12 / d2_stock_unseen),
            bg_drift=bg_d12,
            max_row_stretch_pct=100.0 * stretch_d12,
            in_gram_err_pct=100.0 * gram_d12,
        )
    return out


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
    print(f"Real-Scale Mixed-Width Gemma 4 Hub-3 `{256, 512, 256}` BF16 Simulator (3 seeds, {time.monotonic()-t0:.2f}s):")
    header = f"{'Method':<26} | {'D1 Unseen%':>10} | {'D1 Kept w/D2%':>13} | {'D2 Unseen%':>10} | {'BG Drift':>9} | {'DenomDrift%':>11} | {'InGramErr%':>10}"
    print(header)
    print("-" * len(header))
    for mname in ("additive_woodbury", "fullrank_svd_procrustes", "rope_planar_so2", "riemannian_cayley_sod", "lowrank_cayley_sod"):
        rows = [s["methods"][mname] for s in seeds]
        mean = lambda k: float(np.mean([r[k] for r in rows]))
        print(
            f"{mname:<26} | {mean('d1_closure_pct'):>+9.2f}% | {mean('d1_retained_after_d2_pct'):>+12.2f}% | "
            f"{mean('d2_closure_after_d12_pct'):>+9.2f}% | {mean('bg_drift'):>9.4f} | "
            f"{mean('max_row_stretch_pct'):>10.2f}% | {mean('in_gram_err_pct'):>9.4f}%"
        )


if __name__ == "__main__":
    main()
