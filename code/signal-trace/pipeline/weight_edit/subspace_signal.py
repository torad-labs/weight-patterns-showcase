"""Signal-protected subspace loss (`subspace-signal/2`) and read-only regional drift watchdog.

Implements the Reviewer Round 2 and Carbon peer-reviewed `subspace-signal/2` objective:
  - Strictly unbanded, C^infinity signal residual `r_sig = sqrt(w * rho_sum) * (T^T g_hat - alpha)`
    with zero tolerance band and zero borrowed constants (`round-2-method.json` verbatim).
  - Dimension- and two-group-consistent reliability weight:
      rho_sum = max(1 - (C_gap + v_pool_g) / ||g||^2, 0)
    combining Paper 3 Eq. 2-3 full-vector mean-difference chance `C_gap = S_c^2/K_c + S_w^2/K_w`
    and pooled 1-D within-group directional variance `v_pool_g`.
  - Exact finite-0.0 `g_hat` hygiene where `||g|| <= gap_tol`, explicit prompt masking
    (`rho[0:prompt_mask_len, :] = 0` under full R-row weighting), and explicit `(312, 61)`
    ownership handoff (`rho[312, 61] = 0`) when corroborated `L_pre` is bound.
  - Read-only `RegionalDriftWatchdog` (strictly `torch.no_grad()`, disk-memmapped `U_im`
    with exact float64 re-orthonormalization and explicit vector projection) splitting
    orthogonal-complement drift `L_O` (`tau_rms`, `tau_max`) across computational regions
    (`ke_setup`, `descent`, `friction`, `climb_verdict`) alongside read-only spherical `L_trace`.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
import hashlib
from itertools import chain
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pipeline.overlap.complete_overlap import validate_pairs

from . import full_loss_maps
from .reference_rule import Outside
from .turn_pair import Turns, row_threads

FORMAT = 'subspace-signal/2'
LOSS_VERSION = 'subspace-signal-v2'
TOLERANCE_POLICY = 'unbanded-signal-field-rho-sum'

EPS64 = float(np.finfo(np.float64).eps)
ORTH_BOUND_FACTOR = 64.0

DEFAULT_REGIONS: dict[str, tuple[int, int]] = {
    'ke_setup': (172, 240),
    'descent': (240, 350),
    'friction': (350, 410),
    'climb_verdict': (410, 560),
}

METRICS = {
    'sig_loss': 'subspace.sig_loss',
    'sig_loss_pos': 'subspace.sig_loss_s_pos',
    'sig_loss_neg': 'subspace.sig_loss_s_neg',
    'sig_active_cells': 'subspace.sig_active_cells',
    'readonly_sphere_loss': 'subspace.readonly_sphere_loss',
    'readonly_l_o_rms': 'subspace.readonly_l_o_rms',
    'readonly_l_o_max': 'subspace.readonly_l_o_max',
    'o_outside_rms_cells': 'subspace.o_outside_rms_cells',
    'o_outside_max_cells': 'subspace.o_outside_max_cells',
    'ke_setup_l_o_rms': 'subspace.region.ke_setup.l_o_rms',
    'ke_setup_l_o_max': 'subspace.region.ke_setup.l_o_max',
    'ke_setup_stock_dist': 'subspace.region.ke_setup.stock_dist',
    'descent_l_o_rms': 'subspace.region.descent.l_o_rms',
    'friction_l_o_rms': 'subspace.region.friction.l_o_rms',
    'climb_verdict_l_o_rms': 'subspace.region.climb_verdict.l_o_rms',
    'climb_verdict_l_o_max': 'subspace.region.climb_verdict.l_o_max',
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def reorth_against_g(basis: np.ndarray, g_hat: np.ndarray) -> np.ndarray:
    """Householder QR polish of `[g_hat, basis^T]` so `[basis; g_hat^T]` is orthonormal to ~2*eps64."""
    if basis.shape[0] == 0:
        return basis.astype(np.float64, copy=False)
    augmented = np.vstack([g_hat[None, :], basis]).T  # (D, r + 1)
    q_mat, _ = np.linalg.qr(augmented, mode='reduced')
    return q_mat[:, 1:].T


def _fast_reorth_f64(u_raw: np.ndarray, g_hat: np.ndarray, has_g: bool) -> np.ndarray:
    """Fast float64 re-orthonormalization of a stored float32 basis via two-pass GS + r x r Cholesky.

    Achieves ~1e-15 orthonormality on nearly-orthonormal float32 bases in ~1/10th the cost of
    ambient D x r Householder QR, falling back to exact Householder QR if ill-conditioned.
    """
    u = np.asarray(u_raw, dtype=np.float64)
    if u.shape[0] == 0:
        return u
    if has_g:
        u = u - np.outer(u @ g_hat, g_hat)
        u = u - np.outer(u @ g_hat, g_hat)
    try:
        chol = np.linalg.cholesky(u @ u.T)
        return np.linalg.solve(chol, u)
    except np.linalg.LinAlgError:
        if has_g:
            return reorth_against_g(u, g_hat)
        q_u, _ = np.linalg.qr(u.T, mode='reduced')
        return q_u.T


def gap_tolerance(k_total: int, dim: int, mu_c_norm: float | np.ndarray, mu_w_norm: float | np.ndarray):
    """Machine-precision zero-gap threshold scaled by cohort size, dimension, and group norms."""
    scale = np.maximum(np.maximum(mu_c_norm, mu_w_norm), 1.0)
    return max(k_total, dim) * EPS64 * scale


def fit_orth_complement_cell(
    z_c: np.ndarray,
    mu_w: np.ndarray,
    k_w: int,
    *,
    dim_ambient: int | None = None,
) -> dict[str, Any]:
    """Fit stabilized nuisance basis `U_im` and exact isometric full-refit LOO complement radii.

    Resolves Reviewer Blockers 1–3:
      - Two-pass classical Gram-Schmidt orthogonalization against `g_hat`.
      - Pre-projection SVD cutoff `max(K_c, D) * eps64 * ||X_c||_2` and algebraic rank cap `r <= K_c - 1`.
      - Householder QR polish and hard `64 * eps64` orthonormality assertion on `[U; g_hat^T]`.
      - Exact full-refit LOO inside the isometric `(K_c + 1)`-D economy QR span of `[Z_c - z_0; mu_w - z_0]`,
        refitting `mu^(-a)`, `g^(-a)`, two-pass GS, SV-thresholded `U^(-a)` (`ra <= K_c - 2`), and QR polish.
      - Zero borrowed factor `2`: returns exact `C_o`, `tau_rms = sqrt(C_o)`, and `tau_max = max_a e_a`.
    """
    z_c = np.asarray(z_c, dtype=np.float64)
    mu_w = np.asarray(mu_w, dtype=np.float64)
    k_c, dim = z_c.shape
    d_eff = dim if dim_ambient is None else int(dim_ambient)
    if k_c < 2:
        raise ValueError('Orthogonal complement fitting requires at least 2 correct witnesses')

    mu_c = z_c.mean(axis=0)
    mu_c_norm = float(np.linalg.norm(mu_c))
    x_c = z_c - mu_c
    _, s_raw, vt_raw = np.linalg.svd(x_c, full_matrices=False)
    x_norm = float(s_raw[0]) if len(s_raw) else 0.0
    # Centering z_c - mu_c introduces O(eps64 * ||mu_c||) roundoff even for identical rows.
    tol = max(k_c, d_eff) * EPS64 * max(x_norm, mu_c_norm)

    gap = mu_w - mu_c
    g_norm = float(np.linalg.norm(gap))
    g_tol = float(gap_tolerance(k_c + k_w, d_eff, mu_c_norm, float(np.linalg.norm(mu_w))))

    max_orth_err = 0.0
    if g_norm > g_tol:
        g_hat = gap / g_norm
        x1 = x_c - np.outer(x_c @ g_hat, g_hat)
        x_nuis = x1 - np.outer(x1 @ g_hat, g_hat)
        _, s_n, vt_n = np.linalg.svd(x_nuis, full_matrices=False)
        rank = min(k_c - 1, int(np.sum(s_n > tol)))
        u_mat = reorth_against_g(vt_n[:rank], g_hat)
        basis_full = np.vstack([u_mat, g_hat[None, :]]) if rank > 0 else g_hat[None, :]
        max_orth_err = float(np.max(np.abs(basis_full @ basis_full.T - np.eye(basis_full.shape[0]))))
        if max_orth_err > ORTH_BOUND_FACTOR * EPS64:
            raise ValueError(f'Basis orthonormality violation {max_orth_err:.3e} > {ORTH_BOUND_FACTOR}*eps64')
    else:
        g_hat = np.zeros(dim, dtype=np.float64)
        rank = min(k_c - 1, int(np.sum(s_raw > tol)))
        u_mat = vt_raw[:rank]
        if rank > 0:
            max_orth_err = float(np.max(np.abs(u_mat @ u_mat.T - np.eye(rank))))
            if max_orth_err > ORTH_BOUND_FACTOR * EPS64:
                raise ValueError(f'Zero-gap basis orthonormality violation {max_orth_err:.3e}')

    # Exact isometric full-refit LOO inside (K_c + 1)-D economy QR span of [Z_c - z_0; mu_w - z_0]
    origin = z_c[0]
    stacked = np.vstack([z_c - origin, (mu_w - origin)[None, :]])  # (K_c + 1, dim)
    _, r_qr = np.linalg.qr(stacked.T, mode='reduced')
    coords = r_qr.T  # (K_c + 1, K_c + 1), isometric to stacked!
    zc_iso = coords[:k_c]
    mu_w_iso = coords[k_c]
    mu_w_norm = float(np.linalg.norm(mu_w))

    e_sq = np.empty(k_c, dtype=np.float64)
    max_loo_orth_err = 0.0
    for a in range(k_c):
        others = np.delete(zc_iso, a, axis=0)
        mu_a = others.mean(axis=0)
        x_a = others - mu_a
        _, sa_raw, vta_raw = np.linalg.svd(x_a, full_matrices=False)
        xa_norm = float(sa_raw[0]) if len(sa_raw) else 0.0
        mu_a_ambient_norm = float(np.linalg.norm(np.delete(z_c, a, axis=0).mean(axis=0)))
        tol_a = max(k_c - 1, d_eff) * EPS64 * max(xa_norm, mu_a_ambient_norm)

        gap_a = mu_w_iso - mu_a
        gn_a = float(np.linalg.norm(gap_a))
        gtol_a = float(gap_tolerance(k_c - 1 + k_w, d_eff, mu_a_ambient_norm, mu_w_norm))

        delta_a = zc_iso[a] - mu_a
        if gn_a > gtol_a:
            gh_a = gap_a / gn_a
            x1_a = x_a - np.outer(x_a @ gh_a, gh_a)
            xn_a = x1_a - np.outer(x1_a @ gh_a, gh_a)
            _, san, vtan = np.linalg.svd(xn_a, full_matrices=False)
            ra = min(k_c - 2, int(np.sum(san > tol_a)))
            ua = reorth_against_g(vtan[:ra], gh_a)
            b_a = np.vstack([ua, gh_a[None, :]]) if ra > 0 else gh_a[None, :]
            err_a = float(np.max(np.abs(b_a @ b_a.T - np.eye(b_a.shape[0]))))
            if err_a > max_loo_orth_err:
                max_loo_orth_err = err_a
            if err_a > ORTH_BOUND_FACTOR * EPS64:
                raise ValueError(f'LOO orthonormality violation {err_a:.3e} > {ORTH_BOUND_FACTOR}*eps64')
            d_o = delta_a - float(np.dot(delta_a, gh_a)) * gh_a
            if ra > 0:
                d_o = d_o - (d_o @ ua.T) @ ua
        else:
            ra = min(k_c - 2, int(np.sum(sa_raw > tol_a)))
            ua = vta_raw[:ra]
            d_o = delta_a - (delta_a @ ua.T) @ ua if ra > 0 else delta_a
        e_sq[a] = float(np.dot(d_o, d_o))

    c_o = float(e_sq.mean())
    tau_rms = math.sqrt(c_o) if c_o > 0.0 else 0.0
    tau_max = math.sqrt(float(e_sq.max())) if float(e_sq.max()) > 0.0 else 0.0
    return dict(
        mu_c=mu_c,
        g_hat=g_hat,
        has_gap=bool(g_norm > g_tol),
        u_basis=u_mat,
        rank=rank,
        c_o=c_o,
        tau_rms=tau_rms,
        tau_max=tau_max,
        max_orth_err=max_orth_err,
        max_loo_orth_err=max_loo_orth_err,
    )


def fit_subspace_signal_arrays(
    z_c: np.ndarray,
    z_w: np.ndarray,
    *,
    prompt_mask_len: int = 0,
    excluded_cells: Sequence[tuple[int, int]] = (),
    compute_watchdog_basis: bool = False,
    watchdog_basis_path: Path | None = None,
) -> dict[str, Any]:
    """Vectorized float64 builder for `subspace-signal/2` arrays from witness turn tensors.

    Args:
      z_c: `(K_c, R, M, D)` correct-witness aligned mean turns.
      z_w: `(K_w, R, M, D)` wrong-witness aligned mean turns.
      prompt_mask_len: if > 0, sets `rho[:prompt_mask_len, :] = 0.0` (retaining full R-row weighting).
      excluded_cells: sequence of `(ref_pos, merge)` cells set to `rho[i, m] = 0.0`
        (e.g., `[(312, 61)]` when corroborated `L_pre` owns `(312, 61)`).
      compute_watchdog_basis: if True, also computes stabilized Blocker 1-2 `U_im`, `C_o`,
        `tau_rms`, `tau_max`, streaming `u_basis.f32.npy` directly to `watchdog_basis_path`
        if provided so it never bloats RAM.
    """
    z_c = np.asarray(z_c, dtype=np.float64)
    z_w = np.asarray(z_w, dtype=np.float64)
    if z_c.ndim != 4 or z_w.ndim != 4 or z_c.shape[1:] != z_w.shape[1:]:
        raise ValueError('z_c and z_w must be 4-D (K, R, M, D) arrays with identical (R, M, D)')
    k_c, rows, merges, dim = z_c.shape
    k_w = z_w.shape[0]
    if k_c < 2 or k_w < 2:
        raise ValueError('At least 2 correct and 2 wrong witnesses are required')
    if not (np.isfinite(z_c).all() and np.isfinite(z_w).all()):
        raise ValueError('Witness turns must be finite')

    mu_c = z_c.mean(axis=0)  # (R, M, D)
    mu_w = z_w.mean(axis=0)
    x_c = z_c - mu_c[None, ...]
    x_w = z_w - mu_w[None, ...]

    gap = mu_w - mu_c
    g_sq = np.sum(gap * gap, axis=-1)  # (R, M)
    g_norm = np.sqrt(g_sq)
    g_tol = gap_tolerance(k_c + k_w, dim, np.linalg.norm(mu_c, axis=-1), np.linalg.norm(mu_w, axis=-1))
    valid = g_norm > g_tol

    # Finite 0.0 g_hat on zero-gap cells (Reviewer Condition 2)
    g_hat = np.zeros_like(gap)
    g_hat[valid] = gap[valid] / g_norm[valid, None]
    alpha = np.sum(mu_c * g_hat, axis=-1)

    # Paper 3 Eq. 2-3 full-vector group-mean chance + pooled 1-D directional spread
    sc2 = np.sum(x_c * x_c, axis=(0, -1)) / (k_c - 1)
    sw2 = np.sum(x_w * x_w, axis=(0, -1)) / (k_w - 1)
    c_gap = sc2 / k_c + sw2 / k_w

    proj_c = np.einsum('krmd,rmd->krm', x_c, g_hat)
    proj_w = np.einsum('krmd,rmd->krm', x_w, g_hat)
    vc_g = np.sum(proj_c * proj_c, axis=0) / (k_c - 1)
    vw_g = np.sum(proj_w * proj_w, axis=0) / (k_w - 1)
    v_pool_g = ((k_c - 1) * vc_g + (k_w - 1) * vw_g) / (k_c + k_w - 2)

    safe_g = np.where(valid, g_sq, 1.0)
    rho = np.where(valid, np.maximum(1.0 - (c_gap + v_pool_g) / safe_g, 0.0), 0.0)
    rho_raw = rho.copy()

    if prompt_mask_len > 0:
        if prompt_mask_len > rows:
            raise ValueError(f'prompt_mask_len {prompt_mask_len} exceeds reference rows {rows}')
        rho[:prompt_mask_len, :] = 0.0
    for ref_i, merge_m in excluded_cells:
        if not (0 <= ref_i < rows and 0 <= merge_m < merges):
            raise ValueError(f'Excluded cell {(ref_i, merge_m)} out of bounds for {(rows, merges)}')
        rho[ref_i, merge_m] = 0.0

    result: dict[str, Any] = dict(
        g_hat=g_hat,
        alpha=alpha,
        rho=rho,
        rho_raw=rho_raw,
        mu_c=mu_c,
        c_gap=c_gap,
        v_pool_g=v_pool_g,
        g_sq=g_sq,
        valid_gap=valid,
        k_c=k_c,
        k_w=k_w,
        rows=rows,
        merges=merges,
        width=dim,
        prompt_mask_len=int(prompt_mask_len),
        excluded_cells=[[int(i), int(m)] for i, m in excluded_cells],
    )

    if compute_watchdog_basis:
        max_rank = k_c - 1
        c_o = np.zeros((rows, merges), dtype=np.float64)
        tau_rms = np.zeros((rows, merges), dtype=np.float64)
        tau_max = np.zeros((rows, merges), dtype=np.float64)
        u_rank = np.zeros((rows, merges), dtype=np.int16)
        if watchdog_basis_path is not None:
            watchdog_basis_path.parent.mkdir(parents=True, exist_ok=True)
            u_store = np.lib.format.open_memmap(
                watchdog_basis_path, mode='w+', dtype=np.float32, shape=(rows, merges, max_rank, dim)
            )
            u_store[:] = 0.0
        else:
            u_store = np.zeros((rows, merges, max_rank, dim), dtype=np.float32)

        max_orth = 0.0
        max_loo_orth = 0.0
        for i in range(rows):
            for m in range(merges):
                cell = fit_orth_complement_cell(z_c[:, i, m, :], mu_w[i, m, :], k_w, dim_ambient=dim)
                c_o[i, m] = cell['c_o']
                tau_rms[i, m] = cell['tau_rms']
                tau_max[i, m] = cell['tau_max']
                r_im = cell['rank']
                u_rank[i, m] = r_im
                if r_im > 0:
                    u_store[i, m, :r_im, :] = cell['u_basis'].astype(np.float32)
                max_orth = max(max_orth, cell['max_orth_err'])
                max_loo_orth = max(max_loo_orth, cell['max_loo_orth_err'])
        if watchdog_basis_path is not None:
            u_store.flush()
            del u_store
        else:
            result['u_basis'] = u_store
        result.update(
            c_o=c_o,
            tau_rms=tau_rms,
            tau_max=tau_max,
            u_rank=u_rank,
            max_rank=max_rank,
            max_orth_err=max_orth,
            max_loo_orth_err=max_loo_orth,
        )
    return result


def save_artifact(
    directory: Path,
    fitted: Mapping[str, Any],
    *,
    reference_binding: Mapping[str, Any],
    witness_metadata: Mapping[str, Any],
    watchdog_basis_path: Path | None = None,
) -> dict[str, Any]:
    """Persist frozen `subspace-signal/2` arrays + SHA-256 bound metadata with full parameter provenance."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    array_names = ('g_hat', 'alpha', 'rho', 'mu_c', 'c_gap', 'v_pool_g', 'g_sq')
    optional_names = ('c_o', 'tau_rms', 'tau_max', 'u_rank')
    files: dict[str, dict[str, Any]] = {}
    for name in array_names:
        path = directory / f'{name}.npy'
        np.save(path, np.asarray(fitted[name], dtype=np.float64), allow_pickle=False)
        files[name] = dict(record=path.name, sha256=_sha256_file(path), shape=list(fitted[name].shape), dtype='float64')
    for name in optional_names:
        if name in fitted:
            path = directory / f'{name}.npy'
            arr = np.asarray(fitted[name])
            np.save(path, arr, allow_pickle=False)
            files[name] = dict(record=path.name, sha256=_sha256_file(path), shape=list(arr.shape), dtype=str(arr.dtype))

    if watchdog_basis_path is not None and watchdog_basis_path.exists():
        target = directory / 'u_basis.f32.npy'
        if watchdog_basis_path.resolve() != target.resolve():
            watchdog_basis_path.replace(target)
        arr_meta = np.load(target, mmap_mode='r', allow_pickle=False)
        files['u_basis'] = dict(record=target.name, sha256=_sha256_file(target), shape=list(arr_meta.shape), dtype='float32')
    elif 'u_basis' in fitted:
        target = directory / 'u_basis.f32.npy'
        arr = np.asarray(fitted['u_basis'], dtype=np.float32)
        np.save(target, arr, allow_pickle=False)
        files['u_basis'] = dict(record=target.name, sha256=_sha256_file(target), shape=list(arr.shape), dtype='float32')

    k_c, k_w = int(fitted['k_c']), int(fitted['k_w'])
    rows, merges, width = int(fitted['rows']), int(fitted['merges']), int(fitted['width'])
    metadata = dict(
        format=FORMAT,
        loss_version=LOSS_VERSION,
        tolerance_policy=TOLERANCE_POLICY,
        shape=dict(rows=rows, merges=merges, width=width, k_c=k_c, k_w=k_w),
        prompt_mask_len=int(fitted['prompt_mask_len']),
        excluded_cells=list(fitted['excluded_cells']),
        reference=dict(reference_binding),
        witnesses=dict(witness_metadata),
        files=files,
        parameters=dict(
            rho_sum=dict(
                measured_from=witness_metadata.get('source_record', 'original-operation-witnesses'),
                derivation=(
                    'max(1 - (C_gap + v_pool_g) / ||mu_w - mu_c||^2, 0), combining Paper 3 Eq. 2-3 '
                    'finite-sample D-dimensional mean-difference noise C_gap = S_c^2/K_c + S_w^2/K_w '
                    'plus population directional overlap variance v_pool_g (enforcing d_prime > 1 '
                    'single-trace separability as K_c, K_w -> inf)'
                ),
                scales_with='(K_c, K_w, D), witness cohort, and merge layer',
            ),
            gap_tol=dict(
                measured_from='IEEE-754 float64 machine epsilon and group mean norms',
                derivation='max(K_c + K_w, D) * eps_f64 * max(||mu_c||_2, ||mu_w||_2, 1.0)',
                scales_with='(K_c, K_w, D) and ambient float64 precision',
            ),
            tau_rms=dict(
                measured_from=witness_metadata.get('source_record', 'original-operation-witnesses'),
                derivation='sqrt(mean_a ||P_{O^(-a)}(z^(a) - mu^(-a))||_2^2) from exact full-refit LOO (read-only watchdog, zero borrowed multiplier)',
                scales_with='(K_c, K_w, D), witness cohort, and merge layer',
            ),
            tau_max=dict(
                measured_from=witness_metadata.get('source_record', 'original-operation-witnesses'),
                derivation='max_a ||P_{O^(-a)}(z^(a) - mu^(-a))||_2 from exact full-refit LOO (read-only watchdog, zero borrowed multiplier)',
                scales_with='(K_c, K_w, D), witness cohort, and merge layer',
            ),
        ),
        diagnostics=dict(
            active_cells=int(np.sum(fitted['rho'] > 0.0)),
            total_cells=int(rows * merges),
            max_orth_err=float(fitted.get('max_orth_err', 0.0)),
            max_loo_orth_err=float(fitted.get('max_loo_orth_err', 0.0)),
        ),
    )
    meta_path = directory / 'metadata.json'
    meta_path.write_text(json.dumps(metadata, indent=2) + '\n')
    return metadata


def load_artifact(directory: Path, *, verify_hashes: bool = True) -> dict[str, Any]:
    """Load and SHA-256 verify a frozen `subspace-signal/2` artifact directory."""
    directory = Path(directory)
    meta_path = directory / 'metadata.json'
    metadata = json.loads(meta_path.read_text())
    if metadata.get('format') != FORMAT:
        raise ValueError(f"Expected {FORMAT} artifact, got {metadata.get('format')!r}")
    arrays: dict[str, Any] = {}
    for key, info in metadata['files'].items():
        path = directory / info['record']
        if not path.is_file():
            raise FileNotFoundError(f'Missing artifact array {path}')
        if verify_hashes and _sha256_file(path) != info['sha256']:
            raise ValueError(f'SHA-256 mismatch on {path}')
        if key == 'u_basis':
            # Strictly memmapped on disk (Carbon Refinement 2: never load 9+ GB into trainer heap!)
            arrays[key] = np.load(path, mmap_mode='r', allow_pickle=False)
        else:
            arrays[key] = np.load(path, allow_pickle=False)
    return dict(metadata=metadata, metadata_sha256=_sha256_file(meta_path), arrays=arrays, directory=directory)


def signal_residual(
    current: torch.Tensor,
    g_hat: torch.Tensor,
    alpha: torch.Tensor,
    rho: torch.Tensor,
    mass: torch.Tensor,
) -> Outside:
    """Weighted unbanded signal residual `sqrt(mass * rho) * (T^T g_hat - alpha)` of shape `(P, 1)`.

    C^infinity smooth everywhere in `current`. Active flag marks cells with `rho > 0`.
    """
    with row_threads(current):
        return _signal_residual(current, g_hat, alpha, rho, mass)


def _signal_residual(current, g_hat, alpha, rho, mass):
    current = current.double()
    g_hat = g_hat.detach().double()
    alpha = alpha.detach().double()
    rho = rho.detach().double()
    mass = mass.detach().double()
    if (current.ndim != 2 or g_hat.shape != current.shape
            or alpha.shape != current.shape[:1] or rho.shape != current.shape[:1]
            or mass.shape != current.shape[:1]):
        raise ValueError('current and g_hat must be (P, D) with matching (P,) alpha, rho, mass')
    if not all(bool(torch.isfinite(v).all()) for v in (current, g_hat, alpha, rho, mass)):
        raise ValueError('subspace signal inputs must be finite')
    if bool((rho < 0).any()) or bool((mass <= 0).any()):
        raise ValueError('rho must be nonnegative and represented mass must be positive')
    signed = (current * g_hat).sum(dim=-1) - alpha
    active = rho > 0
    weight_root = (mass * rho).sqrt()
    residual = (weight_root * signed).unsqueeze(-1)  # (P, 1) preserves 2-D pair-by-coord contract
    return Outside(residual, active)


class SubspaceReference:
    """Drop-in `Reference` for `subspace-signal/2` keeping bit-exact DTW reference turns.

    Compatible with `turn_correction.correspondence`, `turn_correction.measurement`,
    `full_graph._derivative`, `trace_response.measure`, `prechoice_trace_driver.weight_gradient`,
    and `prechoice_trace_driver.calibrate_gradients`.
    """

    def __init__(
        self,
        original: Sequence[torch.Tensor],
        g_hat: Sequence[torch.Tensor],
        alpha: Sequence[torch.Tensor],
        rho: Sequence[torch.Tensor],
        *,
        expected_merges: int,
        sphere_chance: Sequence[torch.Tensor] | None = None,
    ):
        if (type(expected_merges) is not int or expected_merges < 1
                or any(len(seq) != expected_merges for seq in (original, g_hat, alpha, rho))):
            raise ValueError('SubspaceReference must supply every declared merge')
        shape = original[0].shape
        if (len(shape) != 2 or min(shape) < 1
                or any(v.shape != shape or not bool(torch.isfinite(v).all()) for v in original)):
            raise ValueError('original turns need complete finite event-by-coordinate arrays')
        if any(v.shape != shape or not bool(torch.isfinite(v).all()) for v in g_hat):
            raise ValueError('g_hat needs complete finite event-by-coordinate arrays')
        if any(v.shape != shape[:1] or not bool(torch.isfinite(v).all()) for v in alpha):
            raise ValueError('alpha needs complete finite per-event arrays')
        if any(v.shape != shape[:1] or not bool(torch.isfinite(v).all()) or bool((v < 0).any()) for v in rho):
            raise ValueError('rho needs complete finite nonnegative per-event arrays')
        if sphere_chance is not None:
            if len(sphere_chance) != expected_merges or any(
                v.shape != shape[:1] or not bool(torch.isfinite(v).all()) or bool((v < 0).any())
                for v in sphere_chance
            ):
                raise ValueError('sphere_chance needs complete finite nonnegative per-event arrays')
            self._chance = tuple(v.detach().double().cpu().clone() for v in sphere_chance)
        else:
            self._chance = tuple(torch.zeros(shape[0], dtype=torch.float64) for _ in range(expected_merges))

        self._reference = tuple(v.detach().double().cpu().clone() for v in original)
        self._g_hat = tuple(v.detach().double().cpu().clone() for v in g_hat)
        self._alpha = tuple(v.detach().double().cpu().clone() for v in alpha)
        self._rho = tuple(v.detach().double().cpu().clone() for v in rho)
        self.rows, self.width = int(shape[0]), int(shape[1])
        self.merges = expected_merges

    @classmethod
    def from_artifact(
        cls,
        artifact_dir: Path,
        original_turns: Sequence[torch.Tensor] | np.ndarray,
        *,
        sphere_chance: Sequence[torch.Tensor] | np.ndarray | None = None,
        verify_hashes: bool = True,
    ) -> SubspaceReference:
        loaded = load_artifact(artifact_dir, verify_hashes=verify_hashes)
        arrs = loaded['arrays']
        g_hat_np = arrs['g_hat']
        alpha_np = arrs['alpha']
        rho_np = arrs['rho']
        merges = int(g_hat_np.shape[1])
        if isinstance(original_turns, np.ndarray):
            orig_seq = [torch.from_numpy(np.array(original_turns[:, m], copy=True)) for m in range(merges)]
        else:
            orig_seq = list(original_turns)
        if isinstance(sphere_chance, np.ndarray):
            ch_seq = [torch.from_numpy(np.array(sphere_chance[:, m], copy=True)) for m in range(merges)]
        else:
            ch_seq = sphere_chance
        return cls(
            orig_seq,
            [torch.from_numpy(np.array(g_hat_np[:, m], copy=True)) for m in range(merges)],
            [torch.from_numpy(np.array(alpha_np[:, m], copy=True)) for m in range(merges)],
            [torch.from_numpy(np.array(rho_np[:, m], copy=True)) for m in range(merges)],
            expected_merges=merges,
            sphere_chance=ch_seq,
        )

    def _validated_pairs(self, pairs, current_len: int):
        index = torch.as_tensor(pairs).detach().cpu()
        if index.dtype not in (torch.int32, torch.int64):
            raise ValueError('correspondence needs integer event pairs')
        validate_pairs(index.numpy(), self.rows, current_len)
        original, reached = index[:, 0].long(), index[:, 1].long()
        multiplicity = torch.bincount(original, minlength=self.rows)
        mass = 1.0 / (self.rows * self.merges * multiplicity[original].double())
        return original, reached, mass

    def measure(self, forward, pairs) -> Iterator[Outside]:
        stream = iter(Turns(forward, expected_merges=self.merges))
        first = next(stream)
        current = chain([first], stream)
        if first.shape[1] != self.width:
            raise ValueError('the current coordinates differ from the original')
        original, reached, mass = self._validated_pairs(pairs, len(first))
        for value, g_m, a_m, r_m in zip(current, self._g_hat, self._alpha, self._rho):
            device = value.device
            yield signal_residual(
                value[reached.to(device)],
                g_m[original].to(device),
                a_m[original].to(device),
                r_m[original].to(device),
                mass.to(device),
            )

    def measure_detailed(self, current_turns: Sequence[torch.Tensor], pairs) -> dict[str, Any]:
        """Detailed read-only decomposition into `L_sig`, `L_sig(s>0)`, `L_sig(s<0)`, and active cells."""
        if len(current_turns) != self.merges:
            raise ValueError('expected every declared merge in current_turns')
        original, reached, mass = self._validated_pairs(pairs, len(current_turns[0]))
        terms, pos_terms, neg_terms = [], [], []
        active_cells = 0
        with torch.no_grad():
            for m, value in enumerate(current_turns):
                cur = value.detach().double().cpu()[reached]
                g_m = self._g_hat[m][original]
                a_m = self._alpha[m][original]
                r_m = self._rho[m][original]
                s = (cur * g_m).sum(dim=-1) - a_m
                # Use exact residual square matching `measure()` bit-for-bit
                res = (mass * r_m).sqrt() * s
                sq = res.square()
                terms.append(float(sq.sum()))
                pos_terms.append(float(sq[s > 0.0].sum()))
                neg_terms.append(float(sq[s < 0.0].sum()))
                active_cells += int((r_m > 0.0).sum())
        return dict(
            objective=math.fsum(terms),
            sig_loss_pos=math.fsum(pos_terms),
            sig_loss_neg=math.fsum(neg_terms),
            sig_active_cells=active_cells,
            outside=active_cells,
            pair_merge_cells=len(original) * self.merges,
        )


@dataclass
class RegionalDriftWatchdog:
    """Strictly read-only (`torch.no_grad()`) regional `L_O` and spherical `L_trace` monitor.

    Reads `u_basis` sequentially row-major from a disk memmap `(R, M, max_rank, D)` in float32,
    re-orthonormalizes `[g_hat, U^T]` in float64 per evaluated cell so float32 storage introduces
    zero cross-terms, and advises the OS to drop scanned memmap pages (`POSIX_FADV_DONTNEED`) so
    the 4.7 GB file never stays pinned in page cache. Never modifies gradients, weights, or closure.
    """

    mu_c: np.ndarray                         # (R, M, D) float64
    g_hat: np.ndarray                        # (R, M, D) float64
    u_basis: np.ndarray | None               # (R, M, max_rank, D) float32 memmap (or None)
    u_rank: np.ndarray | None                # (R, M) int16
    c_o: np.ndarray | None                   # (R, M) float64
    tau_rms: np.ndarray | None               # (R, M) float64
    tau_max: np.ndarray | None               # (R, M) float64
    regions: Mapping[str, tuple[int, int]]
    reference_turns: Sequence[torch.Tensor] | None = None
    sphere_chance: Sequence[torch.Tensor] | None = None
    stock_ref_aligned_turns: np.ndarray | None = None  # strictly (R, M, D) reference-aligned!
    u_basis_path: Path | None = None

    def __post_init__(self):
        if self.stock_ref_aligned_turns is not None:
            arr = np.asarray(self.stock_ref_aligned_turns)
            if arr.shape != self.mu_c.shape:
                raise ValueError(
                    f'stock_ref_aligned_turns must be reference-aligned with shape {self.mu_c.shape}, got {arr.shape}'
                )
            if not bool(np.isfinite(arr).all()):
                raise ValueError('stock_ref_aligned_turns must be finite')

    @classmethod
    def from_artifact(
        cls,
        artifact_dir: Path,
        *,
        reference_turns: Sequence[torch.Tensor] | None = None,
        sphere_chance: Sequence[torch.Tensor] | None = None,
        stock_ref_aligned_turns: np.ndarray | None = None,
        regions: Mapping[str, tuple[int, int]] | None = None,
        verify_hashes: bool = True,
    ) -> RegionalDriftWatchdog:
        loaded = load_artifact(artifact_dir, verify_hashes=verify_hashes)
        arrs = loaded['arrays']
        rows = int(arrs['mu_c'].shape[0])
        reg = dict(DEFAULT_REGIONS) if regions is None else dict(regions)
        # Clamp default regions cleanly if used on a smaller synthetic fixture
        reg = {k: (min(a, rows), min(b, rows)) for k, (a, b) in reg.items() if min(a, rows) < min(b, rows)}
        u_info = loaded['metadata']['files'].get('u_basis')
        u_path = (Path(artifact_dir) / u_info['record']) if u_info is not None else None
        return cls(
            mu_c=arrs['mu_c'],
            g_hat=arrs['g_hat'],
            u_basis=arrs.get('u_basis'),
            u_rank=arrs.get('u_rank'),
            c_o=arrs.get('c_o'),
            tau_rms=arrs.get('tau_rms'),
            tau_max=arrs.get('tau_max'),
            regions=reg,
            reference_turns=reference_turns,
            sphere_chance=sphere_chance,
            stock_ref_aligned_turns=stock_ref_aligned_turns,
            u_basis_path=u_path,
        )

    def _release_u_basis_pages(self) -> None:
        """Hint Linux page cache to drop read-only `u_basis` pages after a sequential scan."""
        if self.u_basis_path is None or not hasattr(os, 'posix_fadvise') or not hasattr(os, 'POSIX_FADV_DONTNEED'):
            return
        try:
            fd = os.open(str(self.u_basis_path), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass

    def evaluate(self, current_turns: Sequence[torch.Tensor], pairs) -> dict[str, Any]:
        """Compute read-only regional `L_O(tau_rms/tau_max)`, `ke_setup` stock dist, and spherical `L_trace`."""
        rows, merges, width = self.mu_c.shape
        if len(current_turns) != merges:
            raise ValueError('current_turns merge count differs from watchdog artifact')
        index = np.asarray(pairs, dtype=np.int64)
        validate_pairs(index, rows, len(current_turns[0]))
        orig, cur_idx = index[:, 0], index[:, 1]
        mult = np.bincount(orig, minlength=rows)
        mass = 1.0 / (rows * merges * mult[orig].astype(np.float64))

        out: dict[str, Any] = dict(pair_merge_cells=int(len(orig) * merges))
        with torch.no_grad():
            # 1. Read-only historical spherical L_trace
            if self.reference_turns is not None and self.sphere_chance is not None:
                sph_terms = []
                sph_outside = 0
                for m in range(merges):
                    cur_m = current_turns[m].detach().double().cpu().numpy()[cur_idx]
                    ref_m = self.reference_turns[m].detach().double().cpu().numpy()[orig]
                    c_m = self.sphere_chance[m].detach().double().cpu().numpy()[orig]
                    d_ref = np.linalg.norm(cur_m - ref_m, axis=-1)
                    tau_s = np.sqrt(2.0 * np.maximum(c_m, 0.0))
                    active = d_ref > tau_s
                    exc = np.where(c_m > 0.0, np.maximum(d_ref - tau_s, 0.0), d_ref)
                    sph_terms.append(float(np.sum(mass * exc * exc)))
                    sph_outside += int(np.sum(active))
                out['readonly_sphere_loss'] = math.fsum(sph_terms)
                out['readonly_sphere_outside'] = sph_outside

            # 2. Read-only regional L_O (tau_rms & tau_max): strictly sequential row-major scan over i!
            if (self.u_basis is not None and self.u_rank is not None
                    and self.c_o is not None and self.tau_rms is not None and self.tau_max is not None):
                by_ref_rms = np.zeros(rows, dtype=np.float64)
                by_ref_max = np.zeros(rows, dtype=np.float64)
                out_rms_cells = 0
                out_max_cells = 0

                # Group pair indices by reference position i so u_basis[i] is read strictly sequentially once!
                pairs_by_ref: list[list[int]] = [[] for _ in range(rows)]
                for p_idx in range(len(orig)):
                    pairs_by_ref[int(orig[p_idx])].append(p_idx)
                cur_np_merges = [t.detach().double().cpu().numpy() for t in current_turns]

                for i_int in range(rows):
                    p_list = pairs_by_ref[i_int]
                    if not p_list:
                        continue
                    j_indices = [int(cur_idx[p_idx]) for p_idx in p_list]
                    w_list = [float(mass[p_idx]) for p_idx in p_list]
                    # Read one contiguous ref-position slab u_basis[i_int] (M, max_rank, D) sequentially
                    u_slab = self.u_basis[i_int]
                    for m in range(merges):
                        gh = self.g_hat[i_int, m]
                        has_g = bool(np.dot(gh, gh) > 0.5)
                        r_im = int(self.u_rank[i_int, m])
                        u_orth = _fast_reorth_f64(u_slab[m, :r_im, :], gh, has_g) if r_im > 0 else np.empty((0, width), dtype=np.float64)
                        mu_im = self.mu_c[i_int, m]
                        c_val = float(self.c_o[i_int, m])
                        t_rms = float(self.tau_rms[i_int, m])
                        t_max = float(self.tau_max[i_int, m])
                        cur_m = cur_np_merges[m]
                        for j_int, w_p in zip(j_indices, w_list):
                            delta = cur_m[j_int] - mu_im
                            # Explicit float64 vector projection (zero subtractive cancellation!)
                            delta_o = delta - float(np.dot(delta, gh)) * gh if has_g else delta.copy()
                            if u_orth.shape[0] > 0:
                                delta_o = delta_o - (delta_o @ u_orth.T) @ u_orth
                            d_o = float(np.linalg.norm(delta_o))
                            e_rms = max(d_o - t_rms, 0.0) if c_val > 0.0 else d_o
                            e_max = max(d_o - t_max, 0.0) if c_val > 0.0 else d_o
                            if e_rms > 0.0:
                                out_rms_cells += 1
                                by_ref_rms[i_int] += w_p * (e_rms * e_rms)
                            if e_max > 0.0:
                                out_max_cells += 1
                                by_ref_max[i_int] += w_p * (e_max * e_max)

                self._release_u_basis_pages()
                out['readonly_l_o_rms'] = float(by_ref_rms.sum())
                out['readonly_l_o_max'] = float(by_ref_max.sum())
                out['o_outside_rms_cells'] = out_rms_cells
                out['o_outside_max_cells'] = out_max_cells
                out['regions'] = {
                    name: dict(
                        ref_start=a,
                        ref_end=b,
                        l_o_rms=float(by_ref_rms[a:b].sum()),
                        l_o_max=float(by_ref_max[a:b].sum()),
                    )
                    for name, (a, b) in self.regions.items()
                }

            # 3. Own-stock turn distance on ke_setup (ref 172..239) using strictly reference-aligned stock turns
            if self.stock_ref_aligned_turns is not None and 'ke_setup' in self.regions:
                a, b = self.regions['ke_setup']
                sel = (orig >= a) & (orig < b)
                if np.any(sel):
                    ke_terms = []
                    o_sel, c_sel, m_sel = orig[sel], cur_idx[sel], mass[sel]
                    for m in range(merges):
                        cur_m = current_turns[m].detach().double().cpu().numpy()[c_sel]
                        stk_m = np.asarray(self.stock_ref_aligned_turns[o_sel, m, :], dtype=np.float64)
                        diff_sq = np.sum((cur_m - stk_m) ** 2, axis=-1)
                        ke_terms.append(float(np.sum(m_sel * diff_sq)))
                    out['ke_setup_stock_dist'] = math.fsum(ke_terms)
                    if 'regions' in out and 'ke_setup' in out['regions']:
                        out['regions']['ke_setup']['stock_dist'] = out['ke_setup_stock_dist']
        return out


def build_subspace_loss_maps(
    reference: SubspaceReference,
    current_turns: Sequence[torch.Tensor],
    pairs,
    *,
    merge_labels: Sequence[Mapping[str, Any]],
    identity: full_loss_maps.LossIdentity,
    observation: Mapping[str, Any],
    declared_objective: float,
    objective_reduction: str = 'fsum',
    watchdog_summary: Mapping[str, Any] | None = None,
) -> full_loss_maps.LossMaps:
    """Build canonical scalar-verified `LossMaps` for `subspace-signal/2`.

    Preserves the full `full_loss_maps.LossMaps` array contract (`distance`, `radius`,
    `excess`, `weighted_loss`, `outside`, `reference_radius`, `pairs`, `pair_mass`, etc.)
    so `write_local`, `render_loss_views`, `render_cell_overlay`, `recorder_attributes`,
    and `correspondence_changes` work cleanly without touching spherical `full_loss_maps.py`.
    """
    expected_merges = reference.merges
    if len(current_turns) != expected_merges:
        raise ValueError('every declared merge is required')
    labels = full_loss_maps._labels(merge_labels, expected_merges)
    obs = dict(observation)
    if (obs.get('kind') not in ('fresh_native', 'held_history',
                                'continuous_prediction', 'installed_displacement_surrogate')
            or any(k not in obs or obs[k] is None for k in ('model_revision', 'acquisition_id', 'history_id'))
            or type(obs.get('complete')) is not bool):
        raise ValueError('label measurement kind, model revision, acquisition and history')

    rows, width = reference.rows, reference.width
    c_len = int(current_turns[0].shape[0])
    index = np.asarray(pairs, dtype=np.int64).copy()
    validate_pairs(index, rows, c_len)
    ri, ci = torch.from_numpy(index[:, 0].copy()), torch.from_numpy(index[:, 1].copy())
    multiplicity = torch.bincount(ri, minlength=rows)
    mass = 1.0 / (rows * expected_merges * multiplicity[ri].double())

    shape = (len(index), expected_merges)
    arrays: dict[str, np.ndarray] = {
        key: np.empty(shape, dtype=np.float64)
        for key in ('distance', 'radius', 'excess', 'weighted_loss', 'formula_weighted_loss', 'signed_projection', 'rho')
    }
    arrays['outside'] = np.empty(shape, dtype=np.bool_)
    arrays['reference_radius'] = np.zeros((rows, expected_merges), dtype=np.float64)

    terms, pos_terms, neg_terms, per_merge = [], [], [], []
    with torch.no_grad():
        for m in range(expected_merges):
            cur = full_loss_maps._tensor(current_turns[m])
            if cur.shape != (c_len, width):
                raise ValueError('current turn shape mismatch across merges')
            g_m = reference._g_hat[m][ri]
            a_m = reference._alpha[m][ri]
            r_m = reference._rho[m][ri]
            s = (cur[ci] * g_m).sum(dim=-1) - a_m
            active = r_m > 0.0
            res = (mass * r_m).sqrt() * s
            sq = res.square()
            term = full_loss_maps._number(sq.sum(), nonnegative=True)
            terms.append(term)
            pos_terms.append(float(sq[s > 0.0].sum()))
            neg_terms.append(float(sq[s < 0.0].sum()))

            abs_s = s.abs()
            arrays['signed_projection'][:, m] = s.numpy()
            arrays['rho'][:, m] = r_m.numpy()
            arrays['distance'][:, m] = abs_s.numpy()
            arrays['radius'][:, m] = 0.0
            arrays['excess'][:, m] = (abs_s * active.double()).numpy()
            arrays['outside'][:, m] = active.numpy()
            arrays['weighted_loss'][:, m] = sq.numpy()
            arrays['formula_weighted_loss'][:, m] = (mass * r_m * s.square()).numpy()

            per_merge.append(labels[m] | dict(
                objective=term,
                outside=int(active.sum()),
                cells=len(index),
                max_distance=float(abs_s.max()),
                max_excess=float((abs_s * active.double()).max()),
                max_pair_weighted_loss=float(sq.max()),
                sig_loss_pos=pos_terms[-1],
                sig_loss_neg=neg_terms[-1],
            ))

    if objective_reduction == 'fsum':
        total = math.fsum(terms)
    elif objective_reduction == 'torch_sum':
        total = float(torch.tensor(terms, dtype=torch.float64).sum())
    else:
        raise ValueError('name the actual declared scalar reduction: fsum or torch_sum')
    declared = full_loss_maps._number(declared_objective, nonnegative=True)
    if total != declared:
        raise ValueError(f'local canonical subspace scalar {total!r} differs from declared {declared!r}')

    reference_loss = np.zeros((rows, expected_merges), dtype=np.float64)
    current_loss = np.zeros((c_len, expected_merges), dtype=np.float64)
    np.add.at(reference_loss, index[:, 0], arrays['weighted_loss'])
    np.add.at(current_loss, index[:, 1], arrays['weighted_loss'])
    arrays.update(
        pairs=index,
        pair_mass=mass.numpy(),
        reference_multiplicity=multiplicity.numpy(),
        current_multiplicity=np.bincount(index[:, 1], minlength=c_len),
        reference_position_merge_loss=reference_loss,
        current_position_merge_loss=current_loss,
        reference_position_block_loss=reference_loss.reshape(rows, -1, 3).sum(axis=2),
        current_position_block_loss=current_loss.reshape(c_len, -1, 3).sum(axis=2),
    )
    regrouped = {
        key: float(arrays[key].sum())
        for key in (
            'weighted_loss', 'formula_weighted_loss', 'reference_position_merge_loss',
            'current_position_merge_loss', 'reference_position_block_loss', 'current_position_block_loss',
        )
    }
    summary = dict(
        format='subspace-signal-loss-maps/2',
        loss_version=identity.loss_version,
        objective=declared,
        canonical_objective=total,
        canonical_matches_declared=True,
        objective_reduction=objective_reduction,
        reference_positions=rows,
        current_positions=c_len,
        coordinates=width,
        pairs=len(index),
        merges=expected_merges,
        blocks=expected_merges // 3,
        pair_merge_cells=len(index) * expected_merges,
        outside=int(arrays['outside'].sum()),
        sig_active_cells=int(arrays['outside'].sum()),
        sig_loss_pos=math.fsum(pos_terms),
        sig_loss_neg=math.fsum(neg_terms),
        max_distance=float(arrays['distance'].max()),
        observation_complete=obs['complete'],
        tolerance_numeric_sha256=hashlib.sha256(arrays['reference_radius'].tobytes()).hexdigest(),
        max_excess=float(arrays['excess'].max()),
        max_pair_weighted_loss=float(arrays['weighted_loss'].max()),
        represented_mass=float(mass.sum()) * expected_merges,
        regrouped_sums=regrouped,
        regrouping_roundoff={k: v - declared for k, v in regrouped.items()},
        weighted_loss_definition='squared scalar unbanded signal residual w * rho_sum * ((T^T g_hat) - alpha)^2',
    )
    if watchdog_summary is not None:
        summary['readonly_watchdog'] = dict(watchdog_summary)
    return full_loss_maps.LossMaps(identity, obs, labels, arrays, summary, per_merge)


def render_subspace_cell_overlay(
    maps: full_loss_maps.LossMaps,
    reference: SubspaceReference,
    current_turns: Sequence[torch.Tensor],
    *,
    pair_index: int,
    merge: int,
    path: Path,
) -> Path:
    """Illustrative subspace-signal cell overlay matching `full_loss_maps.render_cell_overlay`.

    Verifies exact parity between the local turn's `|T_cur^T g_hat - alpha|` and
    `maps.arrays['distance'][pair_index, merge]` (resolving Reviewer Blocker 1).
    """
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    ref_pos, cur_pos = [int(x) for x in maps.arrays['pairs'][pair_index]]
    b = full_loss_maps._tensor(current_turns[merge])[cur_pos]
    g_m = reference._g_hat[merge][ref_pos]
    a_m = float(reference._alpha[merge][ref_pos])
    r_m = float(reference._rho[merge][ref_pos])
    s = float((b * g_m).sum()) - a_m
    abs_s = abs(s)
    if abs_s != float(maps.arrays['distance'][pair_index, merge]):
        raise ValueError('selected subspace turn projection differs from the measured local cell')

    # Illustrative 2-D projection: x = coordinate along g_hat (centered at alpha), y = orthogonal component norm
    g_norm_sq = float((g_m * g_m).sum())
    t_ref = reference._reference[merge][ref_pos]
    s_ref = float((t_ref * g_m).sum()) - a_m
    delta_ref = b - t_ref
    perp = delta_ref - float((delta_ref * g_m).sum()) * g_m if g_norm_sq > 0.5 else delta_ref
    y_cur = float(torch.linalg.vector_norm(perp))

    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=160)
    ax.axvline(0.0, color='#1b7837', linestyle='--', linewidth=1.2, label='correct-group centroid (s=0)')
    ax.scatter([s_ref], [0.0], color='#2166ac', s=55, zorder=4, label=f'coord ref (s={s_ref:+.4f})')
    ax.scatter([s], [y_cur], color='#b2182b', s=65, zorder=5, label=f'current (s={s:+.4f})')
    ax.annotate('', xy=(0.0, y_cur), xytext=(s, y_cur),
                arrowprops=dict(arrowstyle='->', color='#b2182b', lw=1.5))
    lbl = maps.merge_labels[merge]
    ax.set_title(
        f"Subspace cell ({ref_pos}->{cur_pos}) blk {lbl['block']} {lbl['branch']} | "
        f"rho={r_m:.3f}, loss={maps.arrays['weighted_loss'][pair_index, merge]:.3e}",
        fontsize=9,
    )
    ax.set_xlabel('Signed projection along g_hat: s = T^T g_hat - alpha')
    ax.set_ylabel('Orthogonal turn difference ||P_perp(T_cur - T_ref)||_2')
    ax.legend(fontsize=8, loc='best')
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path

