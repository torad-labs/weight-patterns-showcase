"""Token-free, zero-DTW per-matrix Input->Output Influence path solver (`io-influence-path/1`).

Implements the 3rd-paper per-matrix inverse chain (`reports/how-the-path-edit-works.pdf`,
Eqs. 4-8) directly on each matrix's complete Input->Output influence rather than on
token-aligned residual states:

  1. Directional influence (turn):  T_r(W_k) = d_r(W_k) - h_r / ||h_r||
  2. Radial influence (log-gain):   L_r(W_k) = log(||m_r(W_k)|| / ||h_r||)
     where y_r = W_k x_r, m_r = h_r + g_k * y_r / rms(y_r), d_r = m_r / ||m_r||.

Targets come strictly from the fitting half's original Stock group overlap (zero DTW,
zero token alignment, zero reference wording template):
  - Wrong fitting answers: shift each wrong answer's response-mean (T, L) toward
    original + sigma_k * (c_bar_k - w_bar_k), with sigma_turn[0a] = 0 because merge 0's
    turn is dominated by raw token embeddings (state-overlap/declaration.json).
  - Correct fitting answers & all prompt positions: hold every step at its original
    same-mode Stock (T^0_r, L^0_r).

Each matrix k in path order (0a -> 34f) reads the actual arriving (x_k, h_k) from the
working GGUF (containing all earlier edits 0..k-1), solves with the exact combined
(A^perp, A^para) Kronecker preconditioner to float32 exhaustion (Paper 3 Section 5.4),
chooses its ridge lambda_k strictly by 2-fold held-out cross-validation in exact native
BF16 (where no-change competes), and writes W_k + dW_k in exact `ggml_fp32_to_bf16` format
only when both held-out BF16 and full fitting BF16 losses strictly decrease.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

from pipeline.weight_edit.a2 import NORM_EPSILON, from_bf16, to_bf16
from pipeline.weight_edit.io_influence_ops import EPS, closed, closed_with_denom, gram

FORMAT = 'io-influence-path/1'
FORMAT_V2 = 'io-influence-path/2'
FORMAT_V3 = 'io-influence-path/3'
FORMAT_V4 = 'io-influence-path/4'
FORMAT_V5 = 'io-influence-path/5'
FORMAT_V6 = 'io-influence-path/6'
FORMAT_V7 = 'io-influence-path/7'
# The BF16 matrix solver shared by every objective mode. /2 (November 30, 2026): the ridge scale is
# the largest top Kronecker eigenvalue across both folds, and `refine_io` ends at the resolution of
# the installed BF16 matrix. Every solve record carries it, so results name the solver that ran.
SOLVER = 'io-influence-solver/2'
OBJECTIVE_MODES = ('independent', 'differential', 'localized', 'unified_revision')
LOCALIZED_COHORT_MODES = ('localized', 'unified_revision')
MULTIPASS_MODES = ('stock_anchored', 'projected_local_cmean')
FLT_MIN_NORMAL = float(np.finfo(np.float32).tiny)
RIDGE_EXP_LIMIT = int(math.floor(-math.log2(EPS)))  # 23: IEEE float32 precision bound (ladder.py:422)


def rounded_bf16_exact(w: torch.Tensor) -> torch.Tensor:
    """Bit-exact `ggml_fp32_to_bf16` round-to-nearest-even with subnormal flush-to-zero on GPU/CPU."""
    subnormal = w.abs() < FLT_MIN_NORMAL
    cleaned = torch.where(subnormal, torch.copysign(torch.zeros_like(w), w), w)
    return cleaned.to(torch.bfloat16).to(torch.float32)


def verify_bf16_parity(w: torch.Tensor) -> None:
    """Assert GPU/CPU `rounded_bf16_exact` matches `a2.from_bf16(a2.to_bf16(...))` bit-for-bit."""
    gpu_bits = rounded_bf16_exact(w).detach().cpu().numpy().view(np.uint32)
    ref_bits = from_bf16(to_bf16(w.detach().cpu().numpy().ravel())).reshape(w.shape).view(np.uint32)
    if not np.array_equal(gpu_bits, ref_bits):
        mismatches = int(np.count_nonzero(gpu_bits != ref_bits))
        raise ValueError(f'rounded_bf16_exact disagrees with ggml_fp32_to_bf16 at {mismatches} elements')


class MergeIO:
    """Post-merge unit direction d = m/||m|| and radial log-norm log(||m||) from y = x @ W.

    Exposes exact first-order orthogonal (A^perp) and radial (A^para) forward & adjoint
    operators with respect to dy = x @ dW (3rd paper Eq. 4 & 6 + radial log-norm twin).
    """

    def __init__(self, y: torch.Tensor, h: torch.Tensor, g: torch.Tensor):
        self.rms = torch.sqrt((y * y).mean(1, keepdim=True) + NORM_EPSILON)
        self.sent = y / self.rms
        merged = h + g * self.sent
        self.size = merged.norm(dim=1, keepdim=True).clamp_min(1e-12)
        self.to = merged / self.size
        self.log_size = torch.log(self.size[:, 0])
        self.g = g
        self.width = y.shape[1]
        self.ratio = 1.0 / (self.size * self.rms)

    def forward_both(self, dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact first-order (delta_d, delta_log_size) for perturbation dy = x @ dW."""
        d = (dy - self.sent * (self.sent * dy).sum(1, keepdim=True) / self.width) / self.rms
        d = self.g * d
        proj = (self.to * d).sum(1, keepdim=True)
        return (d - self.to * proj) / self.size, (proj / self.size)[:, 0]

    def adjoint_both(self, v_perp: torch.Tensor, v_para: torch.Tensor) -> torch.Tensor:
        """Exact adjoint of forward_both mapping (v_perp, v_para) back to dy-space."""
        u = (v_perp - self.to * (self.to * v_perp).sum(1, keepdim=True) + v_para[:, None] * self.to) / self.size
        u = self.g * u
        return (u - self.sent * (self.sent * u).sum(1, keepdim=True) / self.width) / self.rms


def combined_output_action(merge: MergeIO, cp: torch.Tensor, cl: torch.Tensor) -> torch.Tensor:
    """Exact combined orthogonal + radial output Hessian averaged over rows.

    For row r with orthogonal weight cp_r >= 0 and radial weight cl_r >= 0:
      B_perp,r = P_y g P_m g P_y = P_y g^2 P_y - v_r v_r^T
      B_para,r = P_y g (to_r to_r^T) g P_y = v_r v_r^T
      where v_r = P_y (g * to_r).
    Summing gives:
      sum_r (cp_r B_perp,r + cl_r B_para,r)
      = (sum cp_r) diag(g^2) - (S_p g^2 + g^2 S_p)/D + Y^T diag(cp * ||Y g||^2) Y / D^2
        + V^T diag(cl - cp) V.
    Identity check: when cl == cp, V^T diag(0) V vanishes and B reduces to P_y g^2 P_y.
    """
    y, g2, d = merge.sent, merge.g ** 2, merge.width
    cp_col = cp[:, None] if cp.ndim == 1 else cp
    cl_col = cl[:, None] if cl.ndim == 1 else cl
    cp_sum = float(cp_col.sum().double())
    second = y.T @ (cp_col * y)
    u = merge.g * merge.to
    v = u - y * (y * u).sum(1, keepdim=True) / d
    b = (
        torch.diag(g2) * cp_sum
        - (second * g2[None, :] + g2[:, None] * second) / d
        + y.T @ (cp_col * (y * y * g2).sum(1, keepdim=True) * y) / (d ** 2)
        + v.T @ ((cl_col - cp_col) * v)
    )
    return (b + b.T) * 0.5


def build_preconditioner(prob: dict[str, Any], merge: MergeIO):
    """Exact trace-matched combined (A^perp, A^para) Kronecker preconditioner (G_in (x) B_out).

    Input weights q_r = a_r^2 * (w_perp,r + w_para,r / D) track each row's exact Hessian trace.
    Normalizing B_out by Z = sum_r q_r ||x_r||^2 guarantees:
      tr(G_in (x) B_out) == tr(sum_r (x_r x_r^T) (x) a_r^2 (w_perp,r B_perp,r + w_para,r B_para,r))
    identically, with exact relative weighting between orthogonal B_perp and radial v v^T even
    when C_T / C_L exceeds 1,000x or when w_perp == 0 (e.g. merge 0a).
    """
    x = prob['x']
    d = merge.width
    a2 = merge.ratio[:, 0] ** 2
    x_sq = prob['x_sq']
    q = a2 * (prob['row_w_perp'] + prob['row_w_para'] / d)
    z_norm = float((q * x_sq).sum().double())
    if not (math.isfinite(z_norm) and z_norm > 0.0):
        z_norm = 1.0
    inputs = gram(x, q[:, None])
    inputs = (inputs + inputs.T) * 0.5
    values, vectors = torch.linalg.eigh(inputs)
    del inputs
    scale = (a2 * x_sq) / z_norm
    cp = prob['row_w_perp'] * scale
    cl = prob['row_w_para'] * scale
    b = combined_output_action(merge, cp, cl)
    out_values, out_vectors = torch.linalg.eigh(b)
    return values.clamp(min=0), vectors, out_values.clamp(min=0), out_vectors


def _deterministic_pool_matrix(gid: np.ndarray, n_groups: int, device: torch.device) -> torch.Tensor:
    """Build exact deterministic float64 averaging matrix P of shape (n_groups, len(gid))."""
    n_rows = len(gid)
    pool = np.zeros((n_groups, n_rows), dtype=np.float64)
    if n_rows > 0 and n_groups > 0:
        counts = np.bincount(gid, minlength=n_groups).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        pool[gid, np.arange(n_rows)] = 1.0 / counts[gid]
    return torch.from_numpy(pool).to(device=device, dtype=torch.float64)


@dataclass(frozen=True)
class MatrixTarget:
    """Immutable original Stock I/O target for one matrix, derived strictly from fitting members."""
    position: int
    layer: int
    kind: str
    gc_turn: float
    chance_turn: float
    sigma_turn: float
    delta_turn: torch.Tensor       # (1536,) float32: sigma_turn * (c_bar_T - w_bar_T)
    gc_gain: float
    chance_gain: float
    sigma_gain: float
    delta_gain: float              # scalar: sigma_gain * (c_bar_L - w_bar_L)
    turn_excluded_embedding: bool  # True only at position 0 (0a)
    chance_turn_correct: float = 0.0  # s_{T,C}^2 / n_c: exact sampling variance of correct group mean turn
    chance_gain_correct: float = 0.0  # s_{L,C}^2 / n_c: exact sampling variance of correct group mean gain
    turn_kept_share: float = 1.0      # ||kept gap||^2 / ||gap||^2 under `discount_correct_variation` (1 when off)
    gain_kept_share: float = 1.0
    turn_disagree_share: float = 0.0  # share of ||gap||^2 lying in directions of observed correct variation


def _apply_causal_w2_window(
    d2: torch.Tensor,
    row_offsets: list[tuple[int, int]],
    col_offsets: list[tuple[int, int]],
) -> torch.Tensor:
    """Causal 2-step transition squared distance `0.5 * (D^2[r-1, c-1] + D^2[r, c])` across trace boundaries.

    Order of boundary masking is critical:
      1. First forbid matching any interior step `r > s_0(i)` to step 0 `s_0(j)` of another trace (`out[:, s_j] = inf`).
      2. Second restore 1-step fallback `out[s_i, :] = d2[s_i, :]` at step 0 `s_0(i)` of each query trace `i`
         (so step 0 of trace `i` can still match step 0 `s_0(j)` of other traces!).
    """
    out = torch.empty_like(d2)
    out[0, :] = d2[0, :]
    out[:, 0] = float('inf')
    if d2.shape[0] > 1 and d2.shape[1] > 1:
        out[1:, 1:] = 0.5 * (d2[:-1, :-1] + d2[1:, 1:])
    for s_j, _ in col_offsets:
        out[:, s_j] = float('inf')
    for s_i, _ in row_offsets:
        out[s_i, :] = d2[s_i, :]
    return out


@torch.no_grad()
def localize_cohort_steps(
    turns_70: np.ndarray | torch.Tensor,
    step_counts: list[int] | np.ndarray,
    correct_mask: np.ndarray,
    *,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Order-free, zero-token, zero-DTW, zero-constant causal `Emergent` step localization (`io-influence-path/6`).

    Fits strictly on the supplied cohort of `M` traces (`turns_70` of shape `[N_steps, K, D]`):
      1. Unlabeled step-local merge-0 (`0a`, `position == 0`) ridge orthogonalization with parameter-free
         isotropic trace ridge `lambda_0 = tr(Sigma_0) / D`, removing prefix-token reading directions.
      2. Leave-self-out per-merge squared Welch SNR weights `w_k` across `k = 1..K-1` (`w_0 = 0`), plus
         raw unweighted context distance `D^2_raw` across `k = 1..K-1` for stage donor matching.
      3. Causal 2-step transition window `W_2` and emergent causal score
           `z_emerge(r) = z_stack(r) - max(0, z_0a(r))`
         which cancels post-divergence prefix-token echo (where `0a` already separates the emitted tokens)
         and preserves shared valid operations present in both `C` and `W` (`D^2_C ~ D^2_W`).
      4. Family-wise correct-trace peak noise second moment (accounting for trace-length multiple testing
         with zero guessed constants):
           `C_emerge = mean_{c in C} (max_{s in c} max(0, z_emerge(s)))^2`, `tau_emerge = sqrt(C_emerge)`
         and continuous Wiener step shrinkage on wrong-trace steps:
           `gamma(r) = max(0, 1 - C_emerge / max(z_emerge(r), 0)^2)`  (strictly > 0 iff `z_emerge(r) > tau_emerge`).
      5. Context-matched donor row indices `donor_global_rows[r, j]` in `C` minimizing `W_2(D^2_raw)`.
    """
    counts = [int(s) for s in step_counts]
    c_mask = np.asarray(correct_mask, dtype=bool)
    m_count = len(counts)
    if len(c_mask) != m_count:
        raise ValueError(f'step_counts length {m_count} != correct_mask length {len(c_mask)}')
    if any(s <= 0 for s in counts):
        raise ValueError('All trace step_counts must be positive')

    c_m = [i for i in range(m_count) if c_mask[i]]
    w_m = [i for i in range(m_count) if not c_mask[i]]
    if len(c_m) < 2 or len(w_m) < 2:
        raise ValueError(f'localize_cohort_steps requires >= 2 correct and >= 2 wrong traces, got {len(c_m)}C/{len(w_m)}W')

    offsets: list[tuple[int, int]] = []
    cur = 0
    for s in counts:
        offsets.append((cur, cur + s))
        cur += s
    n_steps = cur

    t_np = turns_70.detach().cpu().numpy() if isinstance(turns_70, torch.Tensor) else np.asarray(turns_70)
    if t_np.ndim != 3 or t_np.shape[0] != n_steps or t_np.shape[1] < 2:
        raise ValueError(f'Expected turns_70 of shape ({n_steps}, K>=2, D), got {t_np.shape}')
    n_merges, width = int(t_np.shape[1]), int(t_np.shape[2])
    dev = torch.device(device) if device is not None else (torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu'))

    c_rows_t = torch.cat([torch.arange(offsets[i][0], offsets[i][1], device=dev) for i in c_m])

    # 1. Step-local merge-0 (`0a`) unlabeled ridge operator & C-normalized 0a squared distance
    x0 = torch.as_tensor(t_np[:, 0, :], device=dev, dtype=torch.float32)
    mu0 = x0.mean(0, keepdim=True)
    x0c = x0 - mu0
    gram0 = (x0c.double().T @ x0c.double()) / float(n_steps)
    lam0 = float(torch.trace(gram0) / float(width))
    reg0 = gram0 + max(lam0, 1e-18) * torch.eye(width, device=dev, dtype=torch.float64)
    pinv0 = (torch.linalg.solve(reg0, x0c.double().T) / float(n_steps)).float()

    tc0 = x0[c_rows_t].double()
    rms0 = float(torch.sqrt(((tc0 - tc0.mean(0, keepdim=True)) ** 2).sum(1).mean()).clamp_min(1e-12))
    z0 = x0 / rms0
    sq0 = (z0 * z0).sum(1)
    d2_0a = (sq0[:, None] + sq0[None, :] - 2.0 * (z0 @ z0.T)).clamp_min_(0.0)
    del z0, sq0

    # 2. Beyond-0a per-merge leave-self-out Welch SNR^2 weights w_k & raw unweighted stage distance
    w_k = np.zeros(n_merges, dtype=np.float64)
    d2_raw = torch.zeros((n_steps, n_steps), device=dev, dtype=torch.float32)
    n_tail = float(n_merges - 1)
    for k in range(1, n_merges):
        yk = torch.as_tensor(t_np[:, k, :], device=dev, dtype=torch.float32)
        tc_u = yk[c_rows_t].double()
        rms_u = float(torch.sqrt(((tc_u - tc_u.mean(0, keepdim=True)) ** 2).sum(1).mean()).clamp_min(1e-12))
        zu = yk / rms_u
        squ = (zu * zu).sum(1)
        d2_raw.add_((squ[:, None] + squ[None, :] - 2.0 * (zu @ zu.T)).clamp_min_(0.0), alpha=1.0 / n_tail)
        del zu, squ

        muk = yk.mean(0, keepdim=True)
        bk = pinv0 @ (yk - muk)
        res = (yk - muk) - (x0c @ bk)
        rc = res[c_rows_t].double()
        rmsk = float(torch.sqrt(((rc - rc.mean(0, keepdim=True)) ** 2).sum(1).mean()).clamp_min(1e-12))
        zk_mat = res / rmsk
        sq = (zk_mat * zk_mat).sum(1)
        dk = (sq[:, None] + sq[None, :] - 2.0 * (zk_mat @ zk_mat.T)).clamp_min_(0.0)
        md = torch.empty((n_steps, m_count), device=dev, dtype=torch.float32)
        for mi, (sm, em) in enumerate(offsets):
            md[:, mi] = dk[:, sm:em].min(dim=1).values
        md_np = md.cpu().numpy()
        cp, wp = [], []
        for mi, (sm, em) in enumerate(offsets):
            cl = [x for x in c_m if x != mi]
            wl = [x for x in w_m if x != mi]
            zk_step = md_np[sm:em, cl].mean(1) - md_np[sm:em, wl].mean(1)
            (cp if mi in c_m else wp).append(float(zk_step.max()))
        cm_v, cs_v = float(np.mean(cp)), float(np.std(cp, ddof=1))
        wm_v, ws_v = float(np.mean(wp)), float(np.std(wp, ddof=1))
        denom_snr = math.sqrt((cs_v * cs_v) / len(cp) + (ws_v * ws_v) / len(wp) + 1e-12)
        snr = max(0.0, wm_v - cm_v) / denom_snr
        w_k[k] = float(snr * snr)
        del yk, bk, res, zk_mat, sq, dk, md
    d2_raw.clamp_min_(0.0)

    w_sum = float(w_k[1:].sum())
    if w_sum > 1e-12:
        w_norm = w_k / w_sum
    else:
        w_norm = np.zeros(n_merges, dtype=np.float64)
        w_norm[1:] = 1.0 / n_tail

    d2_worth = torch.zeros((n_steps, n_steps), device=dev, dtype=torch.float32)
    for k in range(1, n_merges):
        if w_norm[k] <= 0.0:
            continue
        yk = torch.as_tensor(t_np[:, k, :], device=dev, dtype=torch.float32)
        muk = yk.mean(0, keepdim=True)
        bk = pinv0 @ (yk - muk)
        res = (yk - muk) - (x0c @ bk)
        rc = res[c_rows_t].double()
        rmsk = float(torch.sqrt(((rc - rc.mean(0, keepdim=True)) ** 2).sum(1).mean()).clamp_min(1e-12))
        zk_mat = res / rmsk
        sq = (zk_mat * zk_mat).sum(1)
        dk = (sq[:, None] + sq[None, :] - 2.0 * (zk_mat @ zk_mat.T)).clamp_min_(0.0)
        d2_worth.add_(dk, alpha=float(w_norm[k]))
        del yk, bk, res, zk_mat, sq, dk

    d2_0a_w2 = _apply_causal_w2_window(d2_0a, offsets, offsets)
    d2_worth_w2 = _apply_causal_w2_window(d2_worth, offsets, offsets)
    d2_raw_w2 = _apply_causal_w2_window(d2_raw, offsets, offsets)
    del d2_0a, d2_worth, d2_raw, x0, x0c, pinv0

    def _loo_score(d_w2: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        md = torch.empty((n_steps, m_count), device=dev, dtype=torch.float32)
        arg = torch.empty((n_steps, m_count), device=dev, dtype=torch.int64)
        for mi, (sm, em) in enumerate(offsets):
            v, ix = d_w2[:, sm:em].min(dim=1)
            md[:, mi] = v
            arg[:, mi] = ix
        md_np = md.cpu().numpy()
        arg_np = arg.cpu().numpy()
        z_all = np.empty(n_steps, dtype=np.float64)
        for mi, (sm, em) in enumerate(offsets):
            cl = [x for x in c_m if x != mi]
            wl = [x for x in w_m if x != mi]
            z_all[sm:em] = md_np[sm:em, cl].mean(1) - md_np[sm:em, wl].mean(1)
        return z_all, arg_np

    z_stack, _ = _loo_score(d2_worth_w2)
    z_0a, _ = _loo_score(d2_0a_w2)
    _, arg_raw = _loo_score(d2_raw_w2)
    del d2_worth_w2, d2_0a_w2, d2_raw_w2
    if dev.type == 'cuda':
        torch.cuda.empty_cache()

    z_emerge = z_stack - np.maximum(0.0, z_0a)
    c_peak_sq = [
        float((np.maximum(0.0, z_emerge[offsets[ci][0]:offsets[ci][1]]).max()) ** 2)
        for ci in c_m
    ]
    c_emerge = float(np.mean(c_peak_sq))
    tau_emerge = math.sqrt(max(c_emerge, 1e-18))

    gamma = np.zeros(n_steps, dtype=np.float64)
    for wi in w_m:
        sw, ew = offsets[wi]
        zw = z_emerge[sw:ew]
        act = zw > tau_emerge
        if np.any(act):
            gamma[sw:ew][act] = np.maximum(0.0, 1.0 - c_emerge / np.maximum(zw[act] ** 2, 1e-18))

    donor_global_rows = np.empty((n_steps, len(c_m)), dtype=np.int64)
    for j_loc, ci in enumerate(c_m):
        sc, _ = offsets[ci]
        donor_global_rows[:, j_loc] = sc + arg_raw[:, ci]

    return dict(
        steps_total=n_steps,
        step_counts=counts,
        correct_mask=c_mask.copy(),
        offsets=offsets,
        c_m=c_m,
        w_m=w_m,
        w_k=w_k,
        w_norm=w_norm,
        z_stack=z_stack,
        z_0a=z_0a,
        z_emerge=z_emerge,
        C_emerge=c_emerge,
        tau_emerge=tau_emerge,
        gamma=gamma,
        donor_global_rows=donor_global_rows,
    )


@torch.no_grad()
def score_external_steps_with_localizer(
    turns_70_fit: np.ndarray | torch.Tensor,
    fit_step_counts: list[int] | np.ndarray,
    fit_correct_mask: np.ndarray,
    turns_70_eval: np.ndarray | torch.Tensor,
    eval_step_counts: list[int] | np.ndarray,
    *,
    device: torch.device | None = None,
    chunk_rows: int = 16000,
) -> dict[str, Any]:
    """Score an unseen/external cohort strictly against a frozen fitting bank (ZERO eval labels read!).

    Fits `(mu0, pinv0, rms0, w_norm, C_emerge, tau_emerge)` exclusively on `turns_70_fit` via
    `localize_cohort_steps`, then evaluates `z_emerge_eval`, `gamma_eval`, and `donor_fit_rows`
    (pointing into `turns_70_fit`'s `C` traces) on `turns_70_eval` without using any label of `eval`.
    """
    dev = torch.device(device) if device is not None else (torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu'))
    fit_loc = localize_cohort_steps(turns_70_fit, fit_step_counts, fit_correct_mask, device=dev)
    t_fit = turns_70_fit.detach().cpu().numpy() if isinstance(turns_70_fit, torch.Tensor) else np.asarray(turns_70_fit)
    t_eval = turns_70_eval.detach().cpu().numpy() if isinstance(turns_70_eval, torch.Tensor) else np.asarray(turns_70_eval)

    e_counts = [int(s) for s in eval_step_counts]
    eval_offsets: list[tuple[int, int]] = []
    ecur = 0
    for s in e_counts:
        eval_offsets.append((ecur, ecur + s))
        ecur += s
    n_eval = ecur
    n_fit = fit_loc['steps_total']
    n_merges, width = int(t_fit.shape[1]), int(t_fit.shape[2])
    if t_eval.ndim != 3 or t_eval.shape != (n_eval, n_merges, width):
        raise ValueError(f'Expected turns_70_eval of shape ({n_eval}, {n_merges}, {width}), got {t_eval.shape}')

    fit_offsets = fit_loc['offsets']
    c_m, w_m = fit_loc['c_m'], fit_loc['w_m']
    w_norm = fit_loc['w_norm']
    c_rows_t = torch.cat([torch.arange(fit_offsets[i][0], fit_offsets[i][1], device=dev) for i in c_m])

    x0_fit = torch.as_tensor(t_fit[:, 0, :], device=dev, dtype=torch.float32)
    mu0 = x0_fit.mean(0, keepdim=True)
    x0_fit_c = x0_fit - mu0
    gram0 = (x0_fit_c.double().T @ x0_fit_c.double()) / float(n_fit)
    lam0 = float(torch.trace(gram0) / float(width))
    reg0 = gram0 + max(lam0, 1e-18) * torch.eye(width, device=dev, dtype=torch.float64)
    pinv0 = (torch.linalg.solve(reg0, x0_fit_c.double().T) / float(n_fit)).float()

    tc0 = x0_fit[c_rows_t].double()
    rms0 = float(torch.sqrt(((tc0 - tc0.mean(0, keepdim=True)) ** 2).sum(1).mean()).clamp_min(1e-12))
    z0_fit = x0_fit / rms0
    z0_eval = torch.as_tensor(t_eval[:, 0, :], device=dev, dtype=torch.float32) / rms0
    d2_0a_cpu = (
        (z0_eval * z0_eval).sum(1)[:, None] + (z0_fit * z0_fit).sum(1)[None, :] - 2.0 * (z0_eval @ z0_fit.T)
    ).clamp_min_(0.0).cpu()
    x0_eval_c = torch.as_tensor(t_eval[:, 0, :], device=dev, dtype=torch.float32) - mu0
    del z0_fit, z0_eval

    d2_worth_cpu = torch.zeros((n_eval, n_fit), dtype=torch.float32)
    d2_raw_cpu = torch.zeros((n_eval, n_fit), dtype=torch.float32)
    n_tail = float(n_merges - 1)
    for r0 in range(0, n_eval, chunk_rows):
        r1 = min(n_eval, r0 + chunk_rows)
        m_ch = r1 - r0
        dw_g = torch.zeros((m_ch, n_fit), device=dev, dtype=torch.float32)
        dr_g = torch.zeros((m_ch, n_fit), device=dev, dtype=torch.float32)
        x0_ch = x0_eval_c[r0:r1]
        for k in range(1, n_merges):
            yk_fit = torch.as_tensor(t_fit[:, k, :], device=dev, dtype=torch.float32)
            yk_ch = torch.as_tensor(t_eval[r0:r1, k, :], device=dev, dtype=torch.float32)
            tc_u = yk_fit[c_rows_t].double()
            rms_u = float(torch.sqrt(((tc_u - tc_u.mean(0, keepdim=True)) ** 2).sum(1).mean()).clamp_min(1e-12))
            zu_fit, zu_ch = yk_fit / rms_u, yk_ch / rms_u
            du = ((zu_ch * zu_ch).sum(1)[:, None] + (zu_fit * zu_fit).sum(1)[None, :] - 2.0 * (zu_ch @ zu_fit.T)).clamp_min_(0.0)
            dr_g.add_(du, alpha=1.0 / n_tail)
            del zu_fit, zu_ch, du

            if w_norm[k] > 0.0:
                muk = yk_fit.mean(0, keepdim=True)
                bk = pinv0 @ (yk_fit - muk)
                res_fit = (yk_fit - muk) - (x0_fit_c @ bk)
                res_ch = (yk_ch - muk) - (x0_ch @ bk)
                rc = res_fit[c_rows_t].double()
                rmsk = float(torch.sqrt(((rc - rc.mean(0, keepdim=True)) ** 2).sum(1).mean()).clamp_min(1e-12))
                zo_fit, zo_ch = res_fit / rmsk, res_ch / rmsk
                do = ((zo_ch * zo_ch).sum(1)[:, None] + (zo_fit * zo_fit).sum(1)[None, :] - 2.0 * (zo_ch @ zo_fit.T)).clamp_min_(0.0)
                dw_g.add_(do, alpha=float(w_norm[k]))
                del bk, res_fit, res_ch, zo_fit, zo_ch, do
            del yk_fit, yk_ch
        d2_worth_cpu[r0:r1] = dw_g.cpu()
        d2_raw_cpu[r0:r1] = dr_g.cpu()
        del dw_g, dr_g

    del x0_fit, x0_fit_c, x0_eval_c, pinv0

    def _eval_w2_score(d_cpu: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        d_g = _apply_causal_w2_window(d_cpu.to(dev), eval_offsets, fit_offsets)
        md = np.empty((n_eval, len(fit_offsets)), dtype=np.float32)
        arg = np.empty((n_eval, len(fit_offsets)), dtype=np.int64)
        for mi, (sm, em) in enumerate(fit_offsets):
            v, ix = d_g[:, sm:em].min(dim=1)
            md[:, mi] = v.cpu().numpy()
            arg[:, mi] = ix.cpu().numpy()
        del d_g
        z_out = md[:, c_m].mean(1).astype(np.float64) - md[:, w_m].mean(1).astype(np.float64)
        return z_out, arg

    z_stack_eval, _ = _eval_w2_score(d2_worth_cpu)
    z_0a_eval, _ = _eval_w2_score(d2_0a_cpu)
    _, arg_raw_eval = _eval_w2_score(d2_raw_cpu)
    del d2_worth_cpu, d2_0a_cpu, d2_raw_cpu
    if dev.type == 'cuda':
        torch.cuda.empty_cache()

    z_emerge_eval = z_stack_eval - np.maximum(0.0, z_0a_eval)
    c_emerge = fit_loc['C_emerge']
    tau_emerge = fit_loc['tau_emerge']
    gamma_eval = np.zeros(n_eval, dtype=np.float64)
    act = z_emerge_eval > tau_emerge
    if np.any(act):
        gamma_eval[act] = np.maximum(0.0, 1.0 - c_emerge / np.maximum(z_emerge_eval[act] ** 2, 1e-18))

    donor_fit_rows = np.empty((n_eval, len(c_m)), dtype=np.int64)
    for j_loc, ci in enumerate(c_m):
        sc, _ = fit_offsets[ci]
        donor_fit_rows[:, j_loc] = sc + arg_raw_eval[:, ci]

    return dict(
        fit_loc=fit_loc,
        eval_offsets=eval_offsets,
        z_emerge=z_emerge_eval,
        gamma_all=gamma_eval,
        donor_fit_rows=donor_fit_rows,
    )


def _matched_trace_resolution(
    o_t, o_l, c_t, c_l, mean_t, mean_l, donors, loc, turn_diverged, gain_diverged,
):
    """Compare RMS paths on the same Stock-selected rows, before pooling answers.

    With n matched donors, donor_j - mean(others) = n/(n-1) * (donor_j - mean).
    Both sides use the same normalized row weights and raw turn/gain units.
    """
    gamma = np.asarray(loc['gamma'])
    n = donors.shape[1]
    if n < 2:
        raise ValueError('clean-to-clean resolution requires two distinct correct answers')
    loo = n / (n - 1)

    def energy(t, l, w):
        return np.array([w @ np.einsum('ij,ij->i', t, t), w @ (l*l)])

    wrong = []
    required = np.array([turn_diverged, gain_diverged])
    for wi in loc['w_m']:
        start, end = loc['offsets'][wi]
        rows = start + np.flatnonzero(gamma[start:end] > 0)
        entry = dict(answer_index=int(wi), active_steps=len(rows), resolved=False)
        wrong.append(entry)
        if not len(rows):
            continue
        w = gamma[rows] / gamma[rows].sum()
        mt, ml = mean_t[rows], mean_l[rows]
        radius_sq = sum(energy(o_t[d]-mt, o_l[d]-ml, w) for d in donors[rows].T) * (loo**2 / n)
        err_sq = energy(c_t[rows]-mt, c_l[rows]-ml, w)
        stock_sq = energy(o_t[rows]-mt, o_l[rows]-ml, w)
        move_sq = energy(c_t[rows]-o_t[rows], c_l[rows]-o_l[rows], w)
        # A channel already inside the clean spread need not be pushed away from Stock.
        inside = err_sq <= radius_sq
        closer = (stock_sq <= radius_sq) | (err_sq < move_sq)
        entry.update(remaining_rms=np.sqrt(err_sq).tolist(), clean_loo_rms=np.sqrt(radius_sq).tolist(),
                     original_rms=np.sqrt(stock_sq).tolist(), movement_rms=np.sqrt(move_sq).tolist(),
                     resolved=bool(required.any() and (inside & closer)[required].all()))

    # Each correct answer is its own preservation control: measure its displacement
    # against its Stock distance to *other* context-matched correct answers.
    clean = []
    budgets = []
    for j, ci in enumerate(loc['c_m']):
        start, end = loc['offsets'][ci]
        sl = slice(start, end)
        w = np.full(end-start, 1. / (end-start))
        other_t = (n * mean_t[sl] - o_t[donors[sl, j]]) / (n - 1)
        other_l = (n * mean_l[sl] - o_l[donors[sl, j]]) / (n - 1)
        radius_sq = energy(o_t[sl]-other_t, o_l[sl]-other_l, w)
        drift_sq = energy(c_t[sl]-o_t[sl], c_l[sl]-o_l[sl], w)
        budgets.append(radius_sq)
        clean.append(dict(answer_index=int(ci), drift_rms=np.sqrt(drift_sq).tolist(),
                          clean_loo_rms=np.sqrt(radius_sq).tolist(), preserved=bool((drift_sq <= radius_sq).all())))
    return wrong, clean, np.mean(budgets, axis=0)


def finite_max(label: str, *values: float) -> float:
    """Validate each component first: max(0.0, nan) would silently report zero."""
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f'Non-finite {label} measurement')
    return float(max(values))


def evaluate_localized_half0_objective_matrix(
    orig_turn: np.ndarray,
    orig_gain: np.ndarray,
    cur_turn: np.ndarray,
    cur_gain: np.ndarray,
    steps_total: int,
    loc_full: dict[str, Any],
    *,
    bg_orig_turn: np.ndarray | None = None,
    bg_orig_gain: np.ndarray | None = None,
    bg_cur_turn: np.ndarray | None = None,
    bg_cur_gain: np.ndarray | None = None,
    answer_of: np.ndarray | None = None,
    bg_answer_of: np.ndarray | None = None,
    exclude_merge: bool = False,
    objective_mode: str = 'localized',
    localized_stay_terms: bool = True,
    localized_unshrunk_donor: bool = False,
    localized_live_differential: bool = False,
) -> dict[str, Any]:
    """Exact dimensionless Stock-normalized realized localized objective at one matrix (`io-influence-path/6–7`).

    Evaluates the ACTUAL realized identical-token turns & gains `(cur_turn, cur_gain)` of an
    edited model strictly on `Half 0` (+ optional training ordinary background prompts) against
    the IMMUTABLE Stock `C`-donor goal and Stock staying anchors using the exact same
    chance-normalized variance units (`S_loc`, `C_loc`, `C_Tc`) as `make_problem(..., 'localized')`.
    When `localized_stay_terms=False`, all staying and correct-mean loss weights are 0.0 while
    passive drift RMS metrics remain reported. When `localized_unshrunk_donor=True`, active rows
    (`gamma > 0`) target the raw unshrunk Stock `C`-donor turn and log-gain means with no
    `sigma * gamma` shrinkage or `G > 2C` channel gate (keeping `exclude_merge` at 0.0).
    When `localized_live_differential=True`, active rows score the live wrong-minus-matched-donor
    difference `(T_w_live - T_c_live)` against `(1 - sigma * gamma) * (T_w_stock - T_c_stock)`
    (or `0` when unshrunk), canceling shared non-discriminative drift algebraically.
    Zero Half-1 data, zero text/tokens, zero free hyperparameters.
    """
    if localized_live_differential and not localized_stay_terms:
        raise ValueError(
            'localized_live_differential=True requires localized_stay_terms=True '
            '(matched-donor Stock anchor prevents the unanchored reverse-correct-push cheat)'
        )
    o_t = np.asarray(orig_turn, dtype=np.float64)
    o_l = np.asarray(orig_gain, dtype=np.float64)
    c_t = np.asarray(cur_turn, dtype=np.float64)
    c_l = np.asarray(cur_gain, dtype=np.float64)
    if (o_t.ndim != 2 or not o_t.size or c_t.shape != o_t.shape
            or o_l.shape != (len(o_t),) or c_l.shape != o_l.shape
            or len(o_t) < steps_total or (answer_of is not None and len(answer_of) != len(o_t))):
        raise ValueError('Expected matching nonempty Half-0 turn and gain rows')
    # Validate enrollment before computing even the excluded control: NumPy
    # broadcasts singleton rows, and an empty Stock turn must not disable gain.
    quartet = (bg_orig_turn, bg_orig_gain, bg_cur_turn, bg_cur_gain)
    has_bg = any(x is not None for x in quartet) or bg_answer_of is not None
    if has_bg:
        if any(x is None for x in quartet):
            raise ValueError('Background requires both Stock and edited turn and gain')
        n_bg = len(bg_answer_of) if bg_answer_of is not None else len(bg_orig_turn)
        if (not n_bg or np.shape(bg_orig_turn) != (n_bg, o_t.shape[1])
                or np.shape(bg_cur_turn) != (n_bg, o_t.shape[1])
                or np.shape(bg_orig_gain) != (n_bg,) or np.shape(bg_cur_gain) != (n_bg,)):
            raise ValueError('Expected matching nonempty background turn and gain rows')
    turn_maxima = [np.abs(c_t - o_t).max()]
    gain_maxima = [np.abs(c_l - o_l).max()]
    if has_bg:
        turn_maxima.append(np.abs(np.subtract(bg_cur_turn, bg_orig_turn, dtype=np.float64)).max())
        gain_maxima.append(np.abs(np.subtract(bg_cur_gain, bg_orig_gain, dtype=np.float64)).max())
    max_abs_t = finite_max('turn difference', *turn_maxima)
    max_abs_l = finite_max('gain difference', *gain_maxima)

    if exclude_merge:
        return dict(
            background_measured=has_bg,
            max_abs_turn_diff=max_abs_t,
            max_abs_gain_diff=max_abs_l,
            j_total=0.0,
            j_active=0.0,
            j_stay=0.0,
            j_c_mean=0.0,
            j_stay_donor=0.0,
            j_stay_corr=0.0,
            j_stay_intact=0.0,
            j_stay_prompt=0.0,
            j_stay_bg=0.0,
            active_sq_err_closed_pct=0.0,
            active_along_matched_gap=0.0,
            path_gap_rms=0.0,
            path_wrong_orth_rms=0.0,
            path_corr_proj=1.0,
            path_net_sep_closed=0.0,
            right_step_rms=0.0,
            intact_wrong_step_rms=0.0,
            prompt_step_rms=0.0,
            bg_step_rms=0.0,
            distance_to_correct_answer_trace=0.0,
            distance_to_original_wrong_trace=0.0,
            initial_distance_between_wrong_and_correct=0.0,
            turn_distance_to_correct_answer_trace=0.0,
            turn_distance_to_original_wrong_trace=0.0,
            initial_turn_distance_between_wrong_and_correct=0.0,
            true_distance_closed_fraction=0.0,
            true_turn_distance_closed_fraction=0.0,
            closer_to_correct_than_wrong_trace=False,
            initial_group_gap_over_correct_resolution_turn=0.0,
            initial_group_gap_over_correct_resolution_gain=0.0,
            remaining_group_gap_over_correct_resolution_turn=0.0,
            remaining_group_gap_over_correct_resolution_gain=0.0,
            remaining_group_gap_over_correct_resolution=0.0,
            block_has_significant_wrong_correct_divergence=False,
            inside_correct_trace_resolution=False,
            wrong_answer_resolution=[], correct_answer_preservation=[],
            protected_group_preservation={}, protected_traces_preserved=True,
        )

    loc_offsets = loc_full['offsets']
    loc_c_m = loc_full['c_m']
    loc_w_m = loc_full['w_m']
    n_c = len(loc_c_m)
    gamma = np.asarray(loc_full['gamma'], dtype=np.float64)
    donors = np.asarray(loc_full['donor_global_rows'], dtype=np.int64)

    o_ts, o_ls = o_t[:steps_total], o_l[:steps_total]
    c_ts, c_ls = c_t[:steps_total], c_l[:steps_total]

    # Context-matched Stock C-donor means
    t_donors = np.zeros_like(o_ts)
    l_donors = np.zeros_like(o_ls)
    for j in range(n_c):
        dj = donors[:, j]
        t_donors += o_ts[dj]
        l_donors += o_ls[dj]
    t_donors /= float(max(n_c, 1))
    l_donors /= float(max(n_c, 1))

    w_diffs_t, w_diffs_l = [], []
    cur_rem_diffs_t, cur_rem_diffs_l = [], []
    act_idx_l, act_wt_l, intact_idx_l = [], [], []
    for wi in loc_w_m:
        sw, ew = loc_offsets[wi]
        gw = gamma[sw:ew]
        al = np.flatnonzero(gw > 0.0)
        il = np.flatnonzero(gw <= 0.0)
        intact_idx_l.extend((sw + il).tolist())
        if len(al) > 0:
            wt = gw[al] / float(gw[al].sum())
            rg = sw + al
            w_diffs_t.append((wt[:, None] * (t_donors[rg] - o_ts[rg])).sum(axis=0))
            w_diffs_l.append(float((wt * (l_donors[rg] - o_ls[rg])).sum()))
            cur_rem_diffs_t.append((wt[:, None] * (c_ts[rg] - t_donors[rg])).sum(axis=0))
            cur_rem_diffs_l.append(float((wt * (c_ls[rg] - l_donors[rg])).sum()))
            act_idx_l.extend(rg.tolist())
            act_wt_l.extend(wt.tolist())

    n_w_act = len(w_diffs_t)
    act_idx = np.asarray(act_idx_l, dtype=np.int64)
    act_wt = np.asarray(act_wt_l, dtype=np.float64)
    if n_w_act > 0 and act_wt.size > 0:
        act_wt = act_wt / float(act_wt.sum())
    intact_idx = np.asarray(intact_idx_l, dtype=np.int64)

    corr_idx = np.concatenate([np.arange(loc_offsets[ci][0], loc_offsets[ci][1], dtype=np.int64) for ci in loc_c_m])
    c_ans_o_t = np.stack([o_ts[loc_offsets[ci][0]:loc_offsets[ci][1]].mean(axis=0) for ci in loc_c_m])
    c_ans_o_l = np.array([float(o_ls[loc_offsets[ci][0]:loc_offsets[ci][1]].mean()) for ci in loc_c_m], dtype=np.float64)
    c_ans_c_t = np.stack([c_ts[loc_offsets[ci][0]:loc_offsets[ci][1]].mean(axis=0) for ci in loc_c_m])
    c_ans_c_l = np.array([float(c_ls[loc_offsets[ci][0]:loc_offsets[ci][1]].mean()) for ci in loc_c_m], dtype=np.float64)
    C_Tc = float(c_ans_o_t.var(axis=0, ddof=1).sum() / n_c)
    C_Lc = float(c_ans_o_l.var(ddof=1) / n_c)

    G_T = 0.0
    G_L = 0.0
    if n_w_act >= 2:
        dt_mat = np.stack(w_diffs_t)
        mean_dt = dt_mat.mean(axis=0)
        G_T = float((mean_dt * mean_dt).sum())
        act_don = donors[act_idx]
        don_st_t = np.empty((n_c, o_ts.shape[1]), dtype=np.float64)
        don_st_l = np.empty(n_c, dtype=np.float64)
        for j in range(n_c):
            dj = act_don[:, j]
            don_st_t[j] = (act_wt[:, None] * o_ts[dj]).sum(axis=0)
            don_st_l[j] = float((act_wt * o_ls[dj]).sum())
        s_tw = float(dt_mat.var(axis=0, ddof=1).sum())
        c_tc_loc = float(don_st_t.var(axis=0, ddof=1).sum() / n_c)
        C_T_loc = c_tc_loc + s_tw / n_w_act
        S_T_loc = s_tw + c_tc_loc
        sig_T = 1.0 if localized_unshrunk_donor else (max(0.0, 1.0 - C_T_loc / max(G_T, 1e-18)) if G_T > 2.0 * C_T_loc else 0.0)

        dl_vec = np.asarray(w_diffs_l, dtype=np.float64)
        mean_dl = float(dl_vec.mean())
        G_L = mean_dl * mean_dl
        s_lw = float(dl_vec.var(ddof=1))
        c_lc_loc = float(don_st_l.var(ddof=1) / n_c)
        C_L_loc = c_lc_loc + s_lw / n_w_act
        S_L_loc = s_lw + c_lc_loc
        sig_L = 1.0 if localized_unshrunk_donor else (max(0.0, 1.0 - C_L_loc / max(G_L, 1e-18)) if G_L > 2.0 * C_L_loc else 0.0)
    elif n_w_act == 1:
        G_T = float((w_diffs_t[0] * w_diffs_t[0]).sum())
        G_L = float(w_diffs_l[0] * w_diffs_l[0])
        if localized_unshrunk_donor:
            act_don = donors[act_idx]
            don_st_t = np.empty((n_c, o_ts.shape[1]), dtype=np.float64)
            don_st_l = np.empty(n_c, dtype=np.float64)
            for j in range(n_c):
                dj = act_don[:, j]
                don_st_t[j] = (act_wt[:, None] * o_ts[dj]).sum(axis=0)
                don_st_l[j] = float((act_wt * o_ls[dj]).sum())
            c_tc_loc = float(don_st_t.var(axis=0, ddof=1).sum() / n_c)
            c_lc_loc = float(don_st_l.var(ddof=1) / n_c)
            C_T_loc = max(c_tc_loc, C_Tc, 1e-12)
            C_L_loc = max(c_lc_loc, C_Lc, 1e-12)
            S_T_loc = max(n_c * c_tc_loc, n_c * C_Tc, 1e-12)
            S_L_loc = max(n_c * c_lc_loc, n_c * C_Lc, 1e-12)
            sig_T = 1.0
            sig_L = 1.0
        else:
            C_T_loc = max(C_Tc * 2.0, 1e-12)
            C_L_loc = max(C_Lc * 2.0, 1e-12)
            S_T_loc = max(n_c * C_Tc * 2.0, 1e-12)
            S_L_loc = max(n_c * C_Lc * 2.0, 1e-12)
            sig_T = sig_L = 0.0
    else:
        C_T_loc = max(C_Tc * 2.0, 1e-12)
        C_L_loc = max(C_Lc * 2.0, 1e-12)
        S_T_loc = max(n_c * C_Tc * 2.0, 1e-12)
        S_L_loc = max(n_c * C_Lc * 2.0, 1e-12)
        sig_T = sig_L = 0.0

    w_perp = (1.0 / max(S_T_loc, 1e-12)) if sig_T > 0.0 else 0.0
    w_para = (1.0 / max(S_L_loc, 1e-12)) if sig_L > 0.0 else 0.0
    stay_p = (1.0 / max(C_T_loc, 1e-12)) if localized_stay_terms else 0.0
    stay_l = (1.0 / max(C_L_loc, 1e-12)) if localized_stay_terms else 0.0
    cmean_p = (1.0 / max(C_Tc, 1e-12)) if localized_stay_terms else 0.0
    cmean_l = (1.0 / max(C_Lc, 1e-12)) if localized_stay_terms else 0.0

    j_active = 0.0
    j_stay_donor = 0.0
    act_closed_pct = 0.0
    act_along = 0.0
    path_gap_rms = 0.0
    path_wrong_orth_rms = 0.0
    path_corr_proj = 1.0
    path_net_sep_closed = 0.0
    distance_to_correct_answer_trace = 0.0
    distance_to_original_wrong_trace = 0.0
    initial_distance_between_wrong_and_correct = 0.0
    turn_distance_to_correct_answer_trace = 0.0
    turn_distance_to_original_wrong_trace = 0.0
    initial_turn_distance_between_wrong_and_correct = 0.0
    true_distance_closed_fraction = 0.0
    true_turn_distance_closed_fraction = 0.0
    closer_to_correct_than_wrong_trace = False
    initial_group_gap_over_correct_resolution_turn = 0.0
    initial_group_gap_over_correct_resolution_gain = 0.0
    remaining_group_gap_over_correct_resolution_turn = 0.0
    remaining_group_gap_over_correct_resolution_gain = 0.0
    remaining_group_gap_over_correct_resolution = 0.0
    block_has_significant_wrong_correct_divergence = False
    turn_diverged = gain_diverged = False
    if len(act_idx) > 0:
        c_don_live_t = None
        c_don_live_l = None
        if n_c > 0:
            c_don_live_t = np.zeros_like(t_donors[act_idx])
            c_don_live_l = np.zeros_like(l_donors[act_idx])
            act_don_rows = donors[act_idx]
            for j in range(n_c):
                dj = act_don_rows[:, j]
                c_don_live_t += c_ts[dj]
                c_don_live_l += c_ls[dj]
            c_don_live_t /= float(n_c)
            c_don_live_l /= float(n_c)

        if localized_live_differential and c_don_live_t is not None and c_don_live_l is not None:
            stock_diff_t = o_ts[act_idx] - t_donors[act_idx]
            stock_diff_l = o_ls[act_idx] - l_donors[act_idx]
            if localized_unshrunk_donor:
                goal_diff_t = np.zeros_like(stock_diff_t) if sig_T > 0.0 else stock_diff_t
                goal_diff_l = np.zeros_like(stock_diff_l) if sig_L > 0.0 else stock_diff_l
            else:
                g_act = gamma[act_idx]
                goal_diff_t = (1.0 - sig_T * g_act)[:, None] * stock_diff_t
                goal_diff_l = (1.0 - sig_L * g_act) * stock_diff_l
            cur_diff_t = c_ts[act_idx] - c_don_live_t
            cur_diff_l = c_ls[act_idx] - c_don_live_l
            et_sq = float((act_wt * ((cur_diff_t - goal_diff_t) ** 2).sum(axis=1)).sum())
            el_sq = float((act_wt * ((cur_diff_l - goal_diff_l) ** 2)).sum())
            ec_t_sq = float((act_wt * ((c_don_live_t - t_donors[act_idx]) ** 2).sum(axis=1)).sum())
            ec_l_sq = float((act_wt * ((c_don_live_l - l_donors[act_idx]) ** 2)).sum())
            j_stay_donor = stay_p * ec_t_sq + stay_l * ec_l_sq
        else:
            j_stay_donor = 0.0
            if localized_unshrunk_donor:
                goal_t = t_donors[act_idx]
                goal_l = l_donors[act_idx]
            else:
                g_act = gamma[act_idx]
                goal_t = o_ts[act_idx] + sig_T * g_act[:, None] * (t_donors[act_idx] - o_ts[act_idx])
                goal_l = o_ls[act_idx] + sig_L * g_act * (l_donors[act_idx] - o_ls[act_idx])
            et_sq = float((act_wt * ((c_ts[act_idx] - goal_t) ** 2).sum(axis=1)).sum())
            el_sq = float((act_wt * ((c_ls[act_idx] - goal_l) ** 2)).sum())
        j_active = w_perp * et_sq + w_para * el_sq

        # Direct solver-independent comparison of Current Trace vs Spotless Correct Trace vs Original Wrong Trace.
        gap_raw = t_donors[act_idx] - o_ts[act_idx]
        gap_gain_raw = l_donors[act_idx] - o_ls[act_idx]
        err0 = float((act_wt * (gap_raw ** 2).sum(axis=1)).sum())
        err0_l = float((act_wt * (gap_gain_raw ** 2)).sum())
        err1 = float((act_wt * ((c_ts[act_idx] - t_donors[act_idx]) ** 2).sum(axis=1)).sum())
        err1_l = float((act_wt * ((c_ls[act_idx] - l_donors[act_idx]) ** 2)).sum())
        dw_raw = c_ts[act_idx] - o_ts[act_idx]
        dw_gain_raw = c_ls[act_idx] - o_ls[act_idx]
        move_sq = float((act_wt * (dw_raw ** 2).sum(axis=1)).sum())
        move_sq_l = float((act_wt * (dw_gain_raw ** 2)).sum())

        path_gap_rms = math.sqrt(max(err0, 0.0))
        turn_distance_to_correct_answer_trace = math.sqrt(max(err1, 0.0))
        turn_distance_to_original_wrong_trace = math.sqrt(max(move_sq, 0.0))
        initial_turn_distance_between_wrong_and_correct = path_gap_rms

        inv_s_t = 1.0 / max(S_T_loc, 1e-12)
        inv_s_l = 1.0 / max(S_L_loc, 1e-12)
        distance_to_correct_answer_trace = math.sqrt(max(inv_s_t * err1 + inv_s_l * err1_l, 0.0))
        distance_to_original_wrong_trace = math.sqrt(max(inv_s_t * move_sq + inv_s_l * move_sq_l, 0.0))
        initial_distance_between_wrong_and_correct = math.sqrt(max(inv_s_t * err0 + inv_s_l * err0_l, 0.0))

        if initial_distance_between_wrong_and_correct > 1e-12:
            true_distance_closed_fraction = 1.0 - (
                distance_to_correct_answer_trace / initial_distance_between_wrong_and_correct
            )
        if err0 > 1e-30:
            act_closed_pct = (1.0 - err1 / err0) * 100.0
            true_turn_distance_closed_fraction = 1.0 - (turn_distance_to_correct_answer_trace / path_gap_rms)
            act_along = float((act_wt * (dw_raw * gap_raw).sum(axis=1)).sum()) / err0
            path_wrong_orth_rms = math.sqrt(max(0.0, move_sq - (act_along * act_along) * err0))
            if c_don_live_t is not None:
                dc_raw = c_don_live_t - t_donors[act_idx]
                path_corr_proj = 1.0 + float((act_wt * (dc_raw * gap_raw).sum(axis=1)).sum()) / err0
            path_net_sep_closed = act_along - (path_corr_proj - 1.0)

        if n_w_act >= 1:
            cur_mean_rem_t = np.stack(cur_rem_diffs_t).mean(axis=0)
            cur_mean_rem_l = float(np.mean(cur_rem_diffs_l))
            cur_group_gap_t_sq = float((cur_mean_rem_t * cur_mean_rem_t).sum())
            cur_group_gap_l_sq = cur_mean_rem_l * cur_mean_rem_l
            initial_group_gap_over_correct_resolution_turn = G_T / max(C_T_loc, 1e-12)
            initial_group_gap_over_correct_resolution_gain = G_L / max(C_L_loc, 1e-12)
            remaining_group_gap_over_correct_resolution_turn = cur_group_gap_t_sq / max(C_T_loc, 1e-12)
            remaining_group_gap_over_correct_resolution_gain = cur_group_gap_l_sq / max(C_L_loc, 1e-12)
            turn_diverged = bool(initial_group_gap_over_correct_resolution_turn > 2.0)
            gain_diverged = bool(initial_group_gap_over_correct_resolution_gain > 2.0)
            block_has_significant_wrong_correct_divergence = bool(turn_diverged or gain_diverged)
            if block_has_significant_wrong_correct_divergence:
                active_res_gaps = []
                if turn_diverged:
                    active_res_gaps.append(remaining_group_gap_over_correct_resolution_turn)
                if gain_diverged:
                    active_res_gaps.append(remaining_group_gap_over_correct_resolution_gain)
                remaining_group_gap_over_correct_resolution = finite_max('resolution gap', *active_res_gaps)
            else:
                remaining_group_gap_over_correct_resolution = float(
                    remaining_group_gap_over_correct_resolution_turn
                )
            if gain_diverged and not turn_diverged:
                # Gain-only diverging block (e.g., 34a): judge closeness on combined directional+radial metric.
                closer_to_correct_than_wrong_trace = bool(
                    distance_to_correct_answer_trace < distance_to_original_wrong_trace
                )
            else:
                closer_to_correct_than_wrong_trace = bool(
                    (turn_distance_to_correct_answer_trace < turn_distance_to_original_wrong_trace)
                    and (distance_to_correct_answer_trace < distance_to_original_wrong_trace)
                )
        else:
            closer_to_correct_than_wrong_trace = bool(
                (turn_distance_to_correct_answer_trace < turn_distance_to_original_wrong_trace)
                and (distance_to_correct_answer_trace < distance_to_original_wrong_trace)
            )

    wrong_resolution, clean_preservation, clean_budget_sq = _matched_trace_resolution(
        o_ts, o_ls, c_ts, c_ls, t_donors, l_donors, donors, loc_full, turn_diverged, gain_diverged)
    inside_correct_trace_resolution = bool(wrong_resolution and all(a['resolved'] for a in wrong_resolution))

    rc_t = c_ans_c_t.mean(axis=0) - c_ans_o_t.mean(axis=0)
    rc_l = float(c_ans_c_l.mean() - c_ans_o_l.mean())
    j_c_mean = cmean_p * float((rc_t * rc_t).sum()) + cmean_l * (rc_l * rc_l)

    protected_groups = {}

    def _stay_pair(group: str, orig_sub_t: np.ndarray, cur_sub_t: np.ndarray, orig_sub_l: np.ndarray, cur_sub_l: np.ndarray) -> tuple[float, float]:
        if len(orig_sub_t) == 0:
            return 0.0, 0.0
        dt = cur_sub_t - orig_sub_t
        dl = cur_sub_l - orig_sub_l
        dt_sq = float((dt * dt).sum(axis=1).mean())
        dl_sq = float((dl * dl).mean())
        ref_sq = float((orig_sub_t * orig_sub_t).sum(axis=1).mean())
        # Common per-merge clean response scale, not a claimed prompt/background noise estimate.
        protected_groups[group] = dict(drift_rms=[math.sqrt(dt_sq), math.sqrt(dl_sq)],
                                       clean_rms_budget=np.sqrt(clean_budget_sq).tolist(),
                                       preserved=bool(np.all([dt_sq, dl_sq] <= clean_budget_sq)))
        return stay_p * dt_sq + stay_l * dl_sq, math.sqrt(dt_sq / max(ref_sq, 1e-30))

    j_stay_corr, right_rms = _stay_pair('correct', o_ts[corr_idx], c_ts[corr_idx], o_ls[corr_idx], c_ls[corr_idx])
    j_stay_intact, intact_rms = _stay_pair('intact_wrong', o_ts[intact_idx], c_ts[intact_idx], o_ls[intact_idx], c_ls[intact_idx])
    j_stay_prompt, prompt_rms = _stay_pair('prompt', o_t[steps_total:], c_t[steps_total:], o_l[steps_total:], c_l[steps_total:])
    if has_bg:
        j_stay_bg, bg_rms = _stay_pair(
            'background',
            np.asarray(bg_orig_turn, dtype=np.float64),
            np.asarray(bg_cur_turn, dtype=np.float64),
            np.asarray(bg_orig_gain, dtype=np.float64),
            np.asarray(bg_cur_gain, dtype=np.float64),
        )
    else:
        j_stay_bg, bg_rms = 0.0, 0.0

    j_stay = j_c_mean + j_stay_donor + j_stay_corr + j_stay_intact + j_stay_prompt + j_stay_bg
    if objective_mode == 'unified_revision':
        n_phys_rows = len(o_t)
        local_member_phys = np.asarray(answer_of, dtype=np.int64) if answer_of is not None else None
        if has_bg:
            bg_ids = (
                np.asarray(bg_answer_of, dtype=np.int64)
                if bg_answer_of is not None
                else np.zeros(n_bg, dtype=np.int64)
            )
            o_t_all = np.concatenate([o_t, np.asarray(bg_orig_turn, dtype=np.float64)], axis=0)
            o_l_all = np.concatenate([o_l, np.asarray(bg_orig_gain, dtype=np.float64)], axis=0)
            c_t_all = np.concatenate([c_t, np.asarray(bg_cur_turn, dtype=np.float64)], axis=0)
            c_l_all = np.concatenate([c_l, np.asarray(bg_cur_gain, dtype=np.float64)], axis=0)
        else:
            bg_ids = np.empty(0, dtype=np.int64)
            o_t_all, o_l_all, c_t_all, c_l_all = o_t, o_l, c_t, c_l
        uni_wt_np, div_mask_np, _, spread_t_u, spread_l_u = _unified_revision_weights_and_spread(
            o_ts, o_ls, t_donors, l_donors, donors, loc_offsets, loc_c_m, gamma,
            n_phys_rows, local_member_phys, bg_ids,
        )
        ref_t_all = o_t_all.copy()
        ref_l_all = o_l_all.copy()
        fraction = (gamma > 0) if localized_unshrunk_donor else gamma
        ref_t_all[:steps_total] += fraction[:, None] * (t_donors - o_ts)
        ref_l_all[:steps_total] += fraction * (l_donors - o_ls)
        res_t_sq = ((c_t_all - ref_t_all) ** 2).sum(axis=1)
        res_l_sq = (c_l_all - ref_l_all) ** 2
        row_loss = uni_wt_np * (res_t_sq / spread_t_u + res_l_sq / spread_l_u)
        j_active = float(row_loss[div_mask_np].sum())
        j_stay_corr = float(row_loss[corr_idx].sum())
        j_stay_intact = float(row_loss[intact_idx].sum())
        j_stay_prompt = float(row_loss[steps_total:n_phys_rows].sum())
        j_stay_bg = float(row_loss[n_phys_rows:].sum())
        j_stay = j_stay_corr + j_stay_intact + j_stay_prompt + j_stay_bg
        j_c_mean = j_stay_donor = 0.0
    return dict(
        background_measured=has_bg,
        max_abs_turn_diff=max_abs_t,
        max_abs_gain_diff=max_abs_l,
        j_total=float(j_active + j_stay),
        j_active=float(j_active),
        j_stay=float(j_stay),
        j_c_mean=float(j_c_mean),
        j_stay_donor=float(j_stay_donor),
        j_stay_corr=float(j_stay_corr),
        j_stay_intact=float(j_stay_intact),
        j_stay_prompt=float(j_stay_prompt),
        j_stay_bg=float(j_stay_bg),
        active_sq_err_closed_pct=float(act_closed_pct),
        active_along_matched_gap=float(act_along),
        path_gap_rms=float(path_gap_rms),
        path_wrong_orth_rms=float(path_wrong_orth_rms),
        path_corr_proj=float(path_corr_proj),
        path_net_sep_closed=float(path_net_sep_closed),
        right_step_rms=float(right_rms),
        intact_wrong_step_rms=float(intact_rms),
        prompt_step_rms=float(prompt_rms),
        bg_step_rms=float(bg_rms),
        distance_to_correct_answer_trace=float(distance_to_correct_answer_trace),
        distance_to_original_wrong_trace=float(distance_to_original_wrong_trace),
        initial_distance_between_wrong_and_correct=float(initial_distance_between_wrong_and_correct),
        turn_distance_to_correct_answer_trace=float(turn_distance_to_correct_answer_trace),
        turn_distance_to_original_wrong_trace=float(turn_distance_to_original_wrong_trace),
        initial_turn_distance_between_wrong_and_correct=float(initial_turn_distance_between_wrong_and_correct),
        true_distance_closed_fraction=float(true_distance_closed_fraction),
        true_turn_distance_closed_fraction=float(true_turn_distance_closed_fraction),
        closer_to_correct_than_wrong_trace=bool(closer_to_correct_than_wrong_trace),
        initial_group_gap_over_correct_resolution_turn=float(initial_group_gap_over_correct_resolution_turn),
        initial_group_gap_over_correct_resolution_gain=float(initial_group_gap_over_correct_resolution_gain),
        remaining_group_gap_over_correct_resolution_turn=float(remaining_group_gap_over_correct_resolution_turn),
        remaining_group_gap_over_correct_resolution_gain=float(remaining_group_gap_over_correct_resolution_gain),
        remaining_group_gap_over_correct_resolution=float(remaining_group_gap_over_correct_resolution),
        block_has_significant_wrong_correct_divergence=bool(block_has_significant_wrong_correct_divergence),
        inside_correct_trace_resolution=inside_correct_trace_resolution,
        wrong_answer_resolution=wrong_resolution,
        correct_answer_preservation=clean_preservation,
        protected_group_preservation=protected_groups,
        protected_traces_preserved=(all(a['preserved'] for a in clean_preservation)
                                    and all(a['preserved'] for a in protected_groups.values())),
    )


def discount_correct_variation(correct_means: np.ndarray, gap: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Discount the correct-minus-wrong gap along directions of observed correct variation.

    `correct_means` (n_c, D) are the correct answers' per-answer response means and `gap` (D,) is
    mean_C - mean_W. Along each principal direction u_j of the correct answers' scatter about their own
    mean, with lambda_j = mean_i <c_i - c_bar, u_j>^2 and a_j = <gap, u_j>, the correct answers' mean
    squared displacement from the wrong mean is exactly a_j^2 + lambda_j: a_j^2 is the part they all share,
    lambda_j the part each carries alone. The gap keeps the shared share kappa_j = a_j^2 / (a_j^2 + lambda_j)
    of its component along u_j. Directions with no observed correct variation keep the gap whole.
    A direction is counted only above NumPy's `matrix_rank` tolerance S.max * max(n_c, D) * eps.
    Zero tokens, zero answer text: only the original groups' computation.
    """
    C = np.asarray(correct_means, dtype=np.float64)
    g = np.asarray(gap, dtype=np.float64)
    if C.ndim != 2 or g.shape != (C.shape[1],):
        raise ValueError(f'expected correct_means (n, D) and gap (D,), got {C.shape} and {g.shape}')
    E = C - C.mean(0)
    _, S, Vt = np.linalg.svd(E, full_matrices=False)
    tol = float(S.max()) * max(E.shape) * float(np.finfo(np.float64).eps) if S.size else 0.0
    keep = S > tol
    U = Vt[keep]
    lam = (S[keep] ** 2) / C.shape[0]
    a = U @ g
    kappa = (a * a) / (a * a + lam)
    kept = g - U.T @ ((1.0 - kappa) * a)
    gg = float(g @ g)
    info = dict(
        rank=int(keep.sum()),
        kept_share=float(kept @ kept) / gg if gg > 0.0 else 1.0,
        disagree_share=float(a @ a) / gg if gg > 0.0 else 0.0,
    )
    return kept, info


def compute_member_means(
    turn_steps: torch.Tensor,
    gain_steps: torch.Tensor,
    step_member_ids: np.ndarray,
    n_members: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact deterministic float64-pooled per-member response means `(mean_T [M, D], mean_L [M])`."""
    pool = _deterministic_pool_matrix(step_member_ids, n_members, turn_steps.device)
    mean_T = pool @ turn_steps.double()
    mean_L = pool @ gain_steps.double()
    return mean_T.float(), mean_L.float()


def compute_half0_j_nat_reference(
    stock_T: np.ndarray,
    stock_L: np.ndarray,
    correct_mask: np.ndarray,
    *,
    exclude_first_merge_turn: bool = True,
    single_answer_variance: bool = False,
    correct_variation_discount: bool = False,
) -> dict[str, Any]:
    """Build immutable Stock Half-0 natural-generation `J_nat` reference (zero tokens, zero DTW, zero Half 1).

    With `correct_variation_discount` the goal's gap is `discount_correct_variation` of the Stock gap at
    every matrix (turn and gain), the same target the solver is given (`compute_stock_target`).
    """
    c_m = np.asarray(correct_mask, dtype=bool)
    w_m = ~c_m
    if int(c_m.sum()) < 2 or int(w_m.sum()) < 2:
        raise ValueError('J_nat requires at least 2 correct and 2 wrong Half-0 answers')
    Tc0 = np.asarray(stock_T[c_m], dtype=np.float64)
    Tw0 = np.asarray(stock_T[w_m], dtype=np.float64)
    Lc0 = np.asarray(stock_L[c_m], dtype=np.float64)
    Lw0 = np.asarray(stock_L[w_m], dtype=np.float64)

    dT0 = Tc0.mean(0) - Tw0.mean(0)
    GT = (dT0 * dT0).sum(-1)
    sTc2 = Tc0.var(0, ddof=1).sum(-1)
    CTc = sTc2 / c_m.sum()
    CTw = Tw0.var(0, ddof=1).sum(-1) / w_m.sum()
    CT = CTc + CTw
    sigT = np.where(GT > 2.0 * CT, np.maximum(0.0, 1.0 - CT / np.maximum(GT, 1e-18)), 0.0)
    if exclude_first_merge_turn and sigT.shape[0] > 0:
        sigT[0] = 0.0

    dL0 = Lc0.mean(0) - Lw0.mean(0)
    GL = dL0 * dL0
    sLc2 = Lc0.var(0, ddof=1)
    CLc = sLc2 / c_m.sum()
    CLw = Lw0.var(0, ddof=1) / w_m.sum()
    CL = CLc + CLw
    sigL = np.where(GL > 2.0 * CL, np.maximum(0.0, 1.0 - CL / np.maximum(GL, 1e-18)), 0.0)

    kept_dT, kept_dL = dT0, dL0
    if correct_variation_discount:
        kept_dT = np.stack([discount_correct_variation(Tc0[:, k, :], dT0[k])[0] for k in range(dT0.shape[0])])
        kept_dL = np.array([discount_correct_variation(Lc0[:, k:k + 1], dL0[k:k + 1])[0][0] for k in range(dL0.shape[0])])
    goal_dT = (Tw0.mean(0) - Tc0.mean(0)) + sigT[:, None] * kept_dT
    goal_dL = (Lw0.mean(0) - Lc0.mean(0)) + sigL * kept_dL
    return dict(
        c_mask=c_m, w_mask=w_m,
        Tc0=Tc0, Tw0=Tw0, Lc0=Lc0, Lw0=Lw0,
        Tc0_mean=Tc0.mean(0), Lc0_mean=Lc0.mean(0),
        CT=CT, CTc=CTc, sTc2=sTc2, sigT=sigT, goal_dT=goal_dT,
        CL=CL, CLc=CLc, sLc2=sLc2, sigL=sigL, goal_dL=goal_dL,
        exclude_first_merge_turn=bool(exclude_first_merge_turn),
        single_answer_variance=bool(single_answer_variance),
        correct_variation_discount=bool(correct_variation_discount),
    )


def evaluate_half0_j_nat(
    ref: dict[str, Any],
    cur_T: np.ndarray,
    cur_L: np.ndarray,
) -> dict[str, float]:
    """Purely computational natural-generation objective `J_nat` on Half 0 (zero tokens, zero DTW, zero Half 1).

    Exact natural-generation counterpart of the per-matrix chance-normalized differential objective:
      J_nat = mean_k [ L_diff_T + L_diff_L + L_c_mean_T + L_c_mean_L + L_c_indiv_T + L_c_indiv_L ]
    excluding merge 0's raw token-embedding turn when `exclude_first_merge_turn=True`.
    When `single_answer_variance=True`, `L_c_indiv` divides by exact single-answer variance
    `s_{T,C}^2 = n_c * C_{T,C}` and `s_{L,C}^2 = n_c * C_{L,C}` rather than group-mean variance `(C_T, C_L)`.
    """
    c_m, w_m = ref['c_mask'], ref['w_mask']
    Tc = np.asarray(cur_T[c_m], dtype=np.float64)
    Tw = np.asarray(cur_T[w_m], dtype=np.float64)
    Lc = np.asarray(cur_L[c_m], dtype=np.float64)
    Lw = np.asarray(cur_L[w_m], dtype=np.float64)

    rT = (Tw.mean(0) - Tc.mean(0)) - ref['goal_dT']
    rL = (Lw.mean(0) - Lc.mean(0)) - ref['goal_dL']
    rcT = Tc.mean(0) - ref['Tc0_mean']
    rcL = Lc.mean(0) - ref['Lc0_mean']
    per_cT = ((Tc - ref['Tc0']) ** 2).sum(-1).mean(0)
    per_cL = ((Lc - ref['Lc0']) ** 2).mean(0)

    sl_t = slice(1, None) if ref['exclude_first_merge_turn'] else slice(None)
    denom_ci_T = ref['sTc2'] if ref.get('single_answer_variance', False) else ref['CT']
    denom_ci_L = ref['sLc2'] if ref.get('single_answer_variance', False) else ref['CL']
    diff_T = float(np.mean(np.where(ref['sigT'] > 0.0, (rT * rT).sum(-1) / np.maximum(ref['CT'], 1e-12), 0.0)[sl_t]))
    diff_L = float(np.mean(np.where(ref['sigL'] > 0.0, (rL * rL) / np.maximum(ref['CL'], 1e-12), 0.0)))
    stay_cmean_T = float(np.mean(((rcT * rcT).sum(-1) / np.maximum(ref['CTc'], 1e-12))[sl_t]))
    stay_cmean_L = float(np.mean((rcL * rcL) / np.maximum(ref['CLc'], 1e-12)))
    stay_cindiv_T = float(np.mean((per_cT / np.maximum(denom_ci_T, 1e-12))[sl_t]))
    stay_cindiv_L = float(np.mean(per_cL / np.maximum(denom_ci_L, 1e-12)))
    stay_T = stay_cmean_T + stay_cindiv_T
    stay_L = stay_cmean_L + stay_cindiv_L

    before_w = np.sqrt(((ref['Tw0'].mean(0) - ref['Tc0_mean']) ** 2).sum(-1))
    after_w = np.sqrt(((Tw.mean(0) - ref['Tc0_mean']) ** 2).sum(-1))
    corr_drift_rms = np.sqrt(per_cT)
    return dict(
        j_nat=diff_T + diff_L + stay_T + stay_L,
        diff_T=diff_T,
        diff_L=diff_L,
        stay_T=stay_T,
        stay_L=stay_L,
        stay_cmean_T=stay_cmean_T,
        stay_cmean_L=stay_cmean_L,
        stay_cindiv_T=stay_cindiv_T,
        stay_cindiv_L=stay_cindiv_L,
        median_after_over_before_rms=float(np.median(after_w[sl_t] / np.maximum(before_w[sl_t], 1e-9))),
        median_corr_drift_rms=float(np.median(corr_drift_rms[sl_t])),
    )


def compute_stock_target(
    position: int,
    layer: int,
    kind: str,
    orig_turn_steps: torch.Tensor,
    orig_gain_steps: torch.Tensor,
    step_member_ids: np.ndarray,
    correct_member: np.ndarray,
    *,
    exclude_first_merge_turn: bool = True,
    correct_variation_discount: bool = False,
) -> tuple[MatrixTarget, torch.Tensor, torch.Tensor]:
    """Compute deterministic zero-DTW group I/O target and per-member original means from fitting members only.

    With `correct_variation_discount` the target's gap is `discount_correct_variation` of the group gap
    (turn and gain); the noise shrinkage `sigma` and its gate stay computed on the whole gap.
    Returns (MatrixTarget, orig_member_mean_T [M, 1536], orig_member_mean_L [M]).
    """
    device = orig_turn_steps.device
    n_members = len(correct_member)
    pool = _deterministic_pool_matrix(step_member_ids, n_members, device)
    mean_T = pool @ orig_turn_steps.double()
    mean_L = pool @ orig_gain_steps.double()

    c_idx = np.flatnonzero(correct_member)
    w_idx = np.flatnonzero(~correct_member)
    if len(c_idx) < 2 or len(w_idx) < 2:
        raise ValueError('Computing group gap and chance requires at least 2 correct and 2 wrong fitting answers')

    T_c, T_w = mean_T[c_idx], mean_T[w_idx]
    L_c, L_w = mean_L[c_idx], mean_L[w_idx]

    diff_T = T_c.mean(0) - T_w.mean(0)
    G_T = float((diff_T * diff_T).sum())
    C_Tc = float(T_c.var(0, unbiased=True).sum() / len(c_idx))
    C_Tw = float(T_w.var(0, unbiased=True).sum() / len(w_idx))
    C_T = C_Tc + C_Tw
    gc_T = G_T / max(C_T, 1e-18)

    turn_excl = bool(exclude_first_merge_turn and position == 0)
    if turn_excl:
        sig_T = 0.0
    else:
        sig_T = max(0.0, 1.0 - C_T / max(G_T, 1e-18)) if G_T > 2.0 * C_T else 0.0

    diff_L = float(L_c.mean() - L_w.mean())
    G_L = diff_L * diff_L
    C_Lc = float(L_c.var(unbiased=True) / len(c_idx))
    C_Lw = float(L_w.var(unbiased=True) / len(w_idx))
    C_L = C_Lc + C_Lw
    gc_L = G_L / max(C_L, 1e-18)
    sig_L = max(0.0, 1.0 - C_L / max(G_L, 1e-18)) if G_L > 2.0 * C_L else 0.0

    kept_T, kept_L = diff_T, diff_L
    info_T = dict(kept_share=1.0, disagree_share=0.0)
    info_L = dict(kept_share=1.0)
    if correct_variation_discount:
        kept_np, info_T = discount_correct_variation(T_c.cpu().numpy(), diff_T.cpu().numpy())
        kept_T = torch.from_numpy(kept_np).to(device=device, dtype=torch.float64)
        kept_l, info_L = discount_correct_variation(L_c.cpu().numpy()[:, None], np.array([diff_L]))
        kept_L = float(kept_l[0])

    target = MatrixTarget(
        position=position, layer=layer, kind=kind,
        gc_turn=gc_T, chance_turn=C_T, sigma_turn=sig_T,
        delta_turn=(sig_T * kept_T).float(),
        gc_gain=gc_L, chance_gain=C_L, sigma_gain=sig_L,
        delta_gain=float(sig_L * kept_L),
        turn_excluded_embedding=turn_excl,
        chance_turn_correct=C_Tc,
        chance_gain_correct=C_Lc,
        turn_kept_share=float(info_T['kept_share']),
        gain_kept_share=float(info_L['kept_share']),
        turn_disagree_share=float(info_T['disagree_share']),
    )
    return target, mean_T.float(), mean_L.float()


def _equal_answer_row_weights(
    row_member_ids: np.ndarray,
    selected_members: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """Deterministic float64 per-row weights giving each selected answer equal weight 1/len(selected_members)."""
    n_rows = len(row_member_ids)
    weights = np.zeros(n_rows, dtype=np.float64)
    n_m = len(selected_members)
    if n_rows > 0 and n_m > 0:
        for mid in selected_members:
            loc = np.flatnonzero(row_member_ids == mid)
            if len(loc) > 0:
                weights[loc] = 1.0 / (n_m * len(loc))
    return torch.from_numpy(weights).to(device=device, dtype=torch.float64)


def _unified_revision_weights_and_spread(
    o_ts: np.ndarray,
    o_ls: np.ndarray,
    t_donors: np.ndarray,
    l_donors: np.ndarray,
    donors: np.ndarray,
    loc_offsets: list[tuple[int, int]],
    loc_c_m: list[int],
    gamma_np: np.ndarray,
    n_phys_rows: int,
    local_member_of_phys_row: np.ndarray | None,
    bg_trace_ids: np.ndarray,
    *, excluded: bool = False,
) -> tuple[np.ndarray, np.ndarray, int, float, float]:
    """Branch-free trajectory-unit weights `omega_r` and step-level clean LOO spread `(S_T, S_L)`.

    Why trajectory units instead of `1 / (N * |rows|)`: on real traces (`Clean-60-v2`), ~97% of a
    wrong answer's tokens are intact setup/prompt rows (`gamma_r == 0`), so uniform `1/|rows|` puts
    98.5%-99% of the objective weight on staying at Stock (`1/L` dilution). Splitting any trace
    purely by `gamma_r > 0` into its diverging trajectory unit (internal weights `gamma / sum(gamma)`)
    and its non-diverging trajectory unit (uniform over non-diverging rows), with each trajectory
    unit weighing `1 / n_units`, uses zero label branches, gives every row `omega_r > 0` with
    `sum_r omega_r == 1`, and is invariant to trace length `L`.

    Why step-level clean LOO spread `(S_T, S_L)`: the numerator sums per-step squared residuals
    `||T_r(W) - T*_r||^2` and `(L_r(W) - L*_r)^2`, so `(S_T, S_L)` must have per-step squared units
    (collapsing whole-answer means before squaring cancels alternating step log-gains by ~1/L).
    At each clean step row `r`, the `n_c` matched clean donor values obey Lean's exact identity
    `mean_k ||x_{r,k} - mean_{-k}||^2 = (n_c/(n_c-1))^2 mean_k ||x_{r,k} - mean||^2`.
    """
    n_c = len(loc_c_m)
    if n_c < 2:
        raise ValueError('unified_revision needs at least two spotless correct answers to measure its spread unit')
    steps_total = len(gamma_np)
    n_total = n_phys_rows + len(bg_trace_ids)
    uni_wt_np = np.zeros(n_total, dtype=np.float64)
    div_mask_np = np.zeros(n_total, dtype=bool)
    div_mask_np[:steps_total] = gamma_np > 0.0
    n_units = 0

    if local_member_of_phys_row is not None:
        for mi, (sw, ew) in enumerate(loc_offsets):
            div_r = sw + np.flatnonzero(gamma_np[sw:ew] > 0.0)
            if len(div_r) > 0:
                uni_wt_np[div_r] = gamma_np[div_r] / float(gamma_np[div_r].sum())
                n_units += 1
            member_r = np.flatnonzero(local_member_of_phys_row == mi)
            non_div_r = member_r[~div_mask_np[member_r]]
            if len(non_div_r) > 0:
                uni_wt_np[non_div_r] = 1.0 / float(len(non_div_r))
                n_units += 1
    else:
        for sw, ew in loc_offsets:
            div_r = sw + np.flatnonzero(gamma_np[sw:ew] > 0.0)
            non_div_r = sw + np.flatnonzero(gamma_np[sw:ew] <= 0.0)
            if len(div_r) > 0:
                uni_wt_np[div_r] = gamma_np[div_r] / float(gamma_np[div_r].sum())
                n_units += 1
            if len(non_div_r) > 0:
                uni_wt_np[non_div_r] = 1.0 / float(len(non_div_r))
                n_units += 1
        if n_phys_rows > steps_total:
            uni_wt_np[steps_total:n_phys_rows] = 1.0 / float(n_phys_rows - steps_total)
            n_units += 1

    if len(bg_trace_ids) > 0:
        for bid in np.unique(bg_trace_ids):
            br = n_phys_rows + np.flatnonzero(bg_trace_ids == bid)
            if len(br) > 0:
                uni_wt_np[br] = 1.0 / float(len(br))
                n_units += 1
    if n_units <= 0:
        raise ValueError('unified_revision found zero trajectory units')
    uni_wt_np /= float(n_units)

    c_rows_parts: list[np.ndarray] = []
    c_wt_parts: list[np.ndarray] = []
    for ci in loc_c_m:
        sw, ew = loc_offsets[ci]
        cnt = ew - sw
        c_rows_parts.append(np.arange(sw, ew, dtype=np.int64))
        c_wt_parts.append(np.full(cnt, 1.0 / float(n_c * cnt), dtype=np.float64))
    c_step_rows = np.concatenate(c_rows_parts)
    c_step_wt = np.concatenate(c_wt_parts)
    c_don = donors[c_step_rows]
    mt_c = t_donors[c_step_rows]
    ml_c = l_donors[c_step_rows]
    sq_t = np.zeros(len(c_step_rows), dtype=np.float64)
    sq_l = np.zeros(len(c_step_rows), dtype=np.float64)
    for j_loc in range(n_c):
        dj = c_don[:, j_loc]
        dt = o_ts[dj] - mt_c
        dl = o_ls[dj] - ml_c
        sq_t += (dt * dt).sum(axis=1)
        sq_l += dl * dl
    loo_scale = ((n_c / (n_c - 1.0)) ** 2) / float(n_c)
    spread_t = float((c_step_wt * sq_t).sum()) * loo_scale
    spread_l = float((c_step_wt * sq_l).sum()) * loo_scale
    if not excluded and not (spread_t > 0.0 and spread_l > 0.0 and math.isfinite(spread_t) and math.isfinite(spread_l)):
        raise ValueError(f'spotless correct answers show no spread (S_T={spread_t}, S_L={spread_l}); the unit is undefined')
    return uni_wt_np, div_mask_np, n_units, spread_t, spread_l


def _make_unified_revision_problem(
    *,
    x: torch.Tensor,
    x_sq: torch.Tensor,
    h: torch.Tensor,
    y0: torch.Tensor,
    h_unit: torch.Tensor,
    h_log: torch.Tensor,
    orig_t: torch.Tensor,
    orig_l: torch.Tensor,
    stay_d_target: torch.Tensor,
    stay_l_target: torch.Tensor,
    sub_ans: np.ndarray,
    sub_is_step: np.ndarray,
    correct_member: np.ndarray,
    member_mask: np.ndarray,
    target: MatrixTarget,
    localized_cohort: dict[str, Any] | None,
    bg_rows: torch.Tensor,
    bg_trace_ids: np.ndarray,
    unshrunk: bool,
    corr_step_rows: torch.Tensor,
    prompt_rows: torch.Tensor,
    stay_rows: torch.Tensor,
    c_rows_np: np.ndarray,
    wrong_members: np.ndarray,
    corr_members: np.ndarray,
) -> dict[str, Any]:
    """One branch-free model-revision loss over every trajectory unit against its spotless reference.

    Every row r of every trace (diverging wrong region, intact/prompt region, spotless right trace,
    ordinary-text background) enters the single homogeneous quadratic form

        E(W) = sum_r omega_r [ ||T_r(W) - T*_r||^2 / S_T + (L_r(W) - L*_r)^2 / S_L ],

    with live current-model turn `T_r(W) = d_r(W) - h_r/||h_r||` and trajectory-unit weights
    `omega_r > 0` (`sum_r omega_r = 1`, split purely by `gamma_r > 0` with zero label branch and
    zero `1/L` trace-length dilution). The fixed reference interpolates Stock and the matched
    clean donor mean by gamma (Stock where gamma=0); the declared unshrunk variant uses
    the full donor on supported rows. In both cases the row weights still use measured gamma.
    `(S_T, S_L)` is the per-step matched clean leave-one-out spread unit (Lean spec (e2)).
    Merge 0 (`0a`) is the unedited control: its weights `(w_perp, w_para)` are zero.
    """
    device = x.device
    if localized_cohort is None:
        raise ValueError('objective_mode="unified_revision" requires localized_cohort computed on the selected member_mask')
    sub_steps_total = int(sub_is_step.sum())
    if len(localized_cohort['offsets']) != int(member_mask.sum()) or int(localized_cohort['steps_total']) != sub_steps_total:
        raise ValueError('localized_cohort shape disagrees with member_mask subset; folds must use fold-isolated localizers')
    if not np.array_equal(np.asarray(localized_cohort['correct_mask'], dtype=bool), correct_member[member_mask]):
        raise ValueError('localized_cohort correct_mask disagrees with correct_member[member_mask]')
    if sub_steps_total > 0 and not bool(np.all(sub_is_step[:sub_steps_total])):
        raise ValueError('make_problem unified_revision expects contiguous answer steps followed by prompt rows')

    loc_offsets = localized_cohort['offsets']
    loc_c_m, loc_w_m = localized_cohort['c_m'], localized_cohort['w_m']
    n_c = len(loc_c_m)
    if n_c < 2:
        raise ValueError('unified_revision needs at least two spotless correct answers to measure its spread unit')
    gamma_np = np.asarray(localized_cohort['gamma'], dtype=np.float64)
    donors = np.asarray(localized_cohort['donor_global_rows'], dtype=np.int64)
    orig_t_steps = orig_t[:sub_steps_total].double()
    orig_l_steps = orig_l[:sub_steps_total].double()

    t_donors = torch.zeros_like(orig_t_steps)
    l_donors = torch.zeros_like(orig_l_steps)
    for j_loc in range(n_c):
        d_idx = torch.from_numpy(donors[:, j_loc]).to(device=device, dtype=torch.long)
        t_donors.add_(orig_t_steps[d_idx])
        l_donors.add_(orig_l_steps[d_idx])
    t_donors.div_(float(n_c))
    l_donors.div_(float(n_c))

    excl_0a = bool(target.turn_excluded_embedding)
    gamma = torch.from_numpy(gamma_np).to(device=device, dtype=torch.float64)
    ref_t = orig_t.double().clone()
    ref_l = orig_l.double().clone()
    fraction = (gamma > 0) if unshrunk else gamma
    ref_t[:sub_steps_total] += fraction[:, None] * (t_donors - orig_t_steps)
    ref_l[:sub_steps_total] += fraction * (l_donors - orig_l_steps)
    ref_d_f64 = h_unit.double() + ref_t
    ref_l_f64 = h_log.double() + ref_l
    ref_d = ref_d_f64.float()
    ref_l_target = ref_l_f64.float()

    selected_members = np.flatnonzero(member_mask)
    local_of_global = np.full(len(member_mask), -1, dtype=np.int64)
    local_of_global[selected_members] = np.arange(len(selected_members), dtype=np.int64)
    local_member_phys = local_of_global[np.asarray(sub_ans, dtype=np.int64)]
    o_ts_np = orig_t_steps.detach().cpu().numpy()
    o_ls_np = orig_l_steps.detach().cpu().numpy()
    t_don_np = t_donors.detach().cpu().numpy()
    l_don_np = l_donors.detach().cpu().numpy()
    uni_wt_np, div_mask_np, n_units, spread_t, spread_l = _unified_revision_weights_and_spread(
        o_ts_np, o_ls_np, t_don_np, l_don_np, donors, loc_offsets, loc_c_m, gamma_np,
        len(sub_ans), local_member_phys, np.asarray(bg_trace_ids, dtype=np.int64), excluded=excl_0a,
    )
    uni_wt = torch.from_numpy(uni_wt_np).to(device=device, dtype=torch.float64)
    div_row_mask = torch.from_numpy(div_mask_np).to(device=device)
    n_traces = int(len(selected_members) + len(np.unique(bg_trace_ids)))
    w_perp = 0.0 if excl_0a else 1.0 / spread_t
    w_para = 0.0 if excl_0a else 1.0 / spread_l

    # Diagnostics only (never part of the loss): the localized diverging steps of wrong answers
    act_idx: list[int] = []
    act_w: list[float] = []
    intact_idx: list[int] = []
    n_w_act = 0
    for wi in loc_w_m:
        sw, ew = loc_offsets[wi]
        gw = gamma_np[sw:ew]
        act_local = np.flatnonzero(gw > 0.0)
        intact_idx.extend((sw + np.flatnonzero(gw <= 0.0)).tolist())
        if len(act_local) > 0:
            n_w_act += 1
            act_idx.extend((sw + act_local).tolist())
            act_w.extend((gw[act_local] / float(gw[act_local].sum())).tolist())
    act_rows = torch.tensor(act_idx, device=device, dtype=torch.long)
    act_wt = torch.tensor([v / max(n_w_act, 1) for v in act_w], device=device, dtype=torch.float64)
    d_dim = orig_t.shape[1]
    if len(act_rows) > 0:
        act_orig_t = orig_t_steps[act_rows]
        act_donor_t = t_donors[act_rows]
        act_gap_t = act_donor_t - act_orig_t
        act_donor_indices = torch.from_numpy(donors[act_idx]).to(device=device, dtype=torch.long)
        path_gap_sq = float((act_wt * (act_gap_t * act_gap_t).sum(1)).sum())
        ask_t = ref_t[act_rows] - act_orig_t
        ask_turn_rms = math.sqrt(max(float((act_wt * (ask_t * ask_t).sum(1)).sum()), 0.0)) if not excl_0a else 0.0
        ask_gain = float((act_wt * (ref_l[act_rows] - orig_l_steps[act_rows])).sum()) if not excl_0a else 0.0
    else:
        act_orig_t = act_donor_t = act_gap_t = torch.empty((0, d_dim), device=device, dtype=torch.float64)
        act_donor_indices = torch.empty((0, n_c), device=device, dtype=torch.long)
        path_gap_sq, ask_turn_rms, ask_gain = 0.0, 0.0, 0.0

    c_row_wt = _equal_answer_row_weights(sub_ans[c_rows_np], corr_members, device)
    orig_T_c = (
        (c_row_wt.unsqueeze(0) @ orig_t[corr_step_rows].double()).squeeze(0) if len(corr_step_rows)
        else torch.zeros(d_dim, device=device, dtype=torch.float64)
    )
    orig_L_c = float((c_row_wt * orig_l[corr_step_rows].double()).sum()) if len(corr_step_rows) else 0.0
    has_gap = (not excl_0a) and path_gap_sq > 0.0

    return dict(
        objective_mode='unified_revision', localized_unshrunk_donor=unshrunk,
        x=x, x_sq=x_sq, h=h, y0=y0, h_unit=h_unit, h_log=h_log,
        ref_d=ref_d, ref_l=ref_l_target, ref_d_f64=ref_d_f64, ref_l_f64=ref_l_f64,
        uni_wt=uni_wt, uni_wt_f32=uni_wt.float(), uni_wrong_row_mask=div_row_mask,
        n_traces=n_traces, n_units=n_units,
        stay_d_target=stay_d_target, stay_l_target=stay_l_target,
        act_rows=act_rows, act_wt=act_wt, act_orig_T=act_orig_t, act_donor_T=act_donor_t, act_gap_T=act_gap_t,
        act_donor_indices=act_donor_indices,
        path_gap_sq=float(path_gap_sq), path_gap_rms=math.sqrt(max(path_gap_sq, 0.0)),
        w_stay_rows=torch.tensor(intact_idx, device=device, dtype=torch.long),
        corr_step_rows=corr_step_rows, prompt_rows=prompt_rows, bg_rows=bg_rows, stay_rows=stay_rows,
        n_wrong=len(wrong_members), n_wrong_active=n_w_act, n_correct=len(corr_members),
        c_row_wt=c_row_wt, c_row_wt_f32=c_row_wt.float(), orig_T_c=orig_T_c, orig_L_c=float(orig_L_c),
        w_perp=float(w_perp), w_para=float(w_para),
        row_w_perp=(w_perp * uni_wt).float(), row_w_para=(w_para * uni_wt).float(),
        spread_turn=float(spread_t), spread_gain=float(spread_l),
        gc_turn=0.0 if excl_0a else float(path_gap_sq / spread_t), sigma_turn=1.0 if has_gap else 0.0, chance_turn=float(spread_t),
        gc_gain=0.0, sigma_gain=1.0 if has_gap else 0.0, chance_gain=float(spread_l),
        single_trace_var_turn=float(spread_t), single_trace_var_gain=float(spread_l),
        ask_turn_rms=float(ask_turn_rms), ask_gain=float(ask_gain),
    )


def make_problem(
    x_all: torch.Tensor,
    h_all: torch.Tensor,
    y0_all: torch.Tensor,
    orig_turn_all: torch.Tensor,
    orig_gain_all: torch.Tensor,
    orig_member_mean_T: torch.Tensor,
    orig_member_mean_L: torch.Tensor,
    answer_of: np.ndarray,
    is_answer_step: np.ndarray,
    correct_member: np.ndarray,
    member_mask: np.ndarray,
    target: MatrixTarget,
    step_scale: float = 1.0,
    objective_mode: str = 'independent',
    *,
    cur_member_mean_T: torch.Tensor | None = None,
    cur_member_mean_L: torch.Tensor | None = None,
    per_correct_stock_anchor: bool = False,
    multipass_mode: str = 'stock_anchored',
    localized_cohort: dict[str, Any] | None = None,
    cur_turn_all: torch.Tensor | None = None,
    cur_gain_all: torch.Tensor | None = None,
    bg_x_all: torch.Tensor | None = None,
    bg_h_all: torch.Tensor | None = None,
    bg_y0_all: torch.Tensor | None = None,
    bg_orig_turn_all: torch.Tensor | None = None,
    bg_orig_gain_all: torch.Tensor | None = None,
    bg_answer_of: np.ndarray | None = None,
    bg_member_mask: np.ndarray | None = None,
    localized_stay_terms: bool = True,
    localized_unshrunk_donor: bool = False,
    localized_live_differential: bool = False,
) -> dict[str, Any]:
    """Slice rows belonging to `member_mask` for fixed-original-target path-order I/O solve.

    Critically, `h_all` is the CURRENT edited model's incoming stream, while
    `orig_turn_all` / `orig_gain_all` and `orig_member_mean_{T,L}` supply the staying baseline
    and immutable Stock per-member means (same-mode `passed()`).

    Supported modes (100% model-agnostic, zero hardcoded layers, zero tokens/DTW):
      - `independent` (`io-influence-path/1`, Pass 1):
          Wrong answer a targets fixed `orig_member_mean_{T,L}[a] + step_scale * delta_{T,L}`;
          correct steps & prompts stay at `(T^0_r, L^0_r)`.
      - `differential` (`io-influence-path/2`, Pass 2, and `io-influence-path/3`, iterative multi-pass):
          Eliminates the quadratic common-mode stay-penalty cheat AND reverse correct-push cheat
          with zero tuned hyperparameters:
            1. Live group differential `(mean_W(T) - mean_C(T))` targets:
                 - single-pass (`cur_member_mean_T is None`): `(orig_T_w - orig_T_c) + step_scale * delta_turn`
                 - iterative multi-pass (`cur_member_mean_T` provided):
                   `cur_diff + step_scale * (goal_diff - cur_diff)` where
                   `goal_diff = (stock_T_w - stock_T_c) + delta_turn` is the IMMUTABLE Stock goal
                   (automatically contracts remaining gap AND pulls back if a prior pass overshot,
                   even when individual response token lengths changed between passes!).
            2. Correct-group-mean anchor `mean_C(T) - mean_C(T^stock)` weighted by its own exact
               sampling variance `1/C_{T,C}` (`C_{T,C} = s_{T,C}^2 / n_c`; same for `1/C_{L,C}`),
               ALWAYS anchored to immutable Stock.
            3. Optional token-independent per-correct-answer immutable Stock mean anchor
               (`per_correct_stock_anchor=True`, `io-influence-path/3`):
               `mean_{b in C} ||mean_t T_b(W) - T_b^stock||^2 / C_T` (and radial `1/C_L` twin),
               preventing opposite-sign individual correct-answer random-walk drift across passes
               even when generated response lengths differ from Stock.
            4. Separated un-diluted staying terms on correct answer steps (`1/|C|`, anchored to
               start-of-pass local trust region `orig_turn_all[cr]`) and prompt positions (`1/|P|`,
               ALWAYS anchored to immutable Stock `orig_turn_all[pr]`), weighted by `1/C_T` and `1/C_L`.
    """
    if objective_mode == 'unified_revision' and step_scale != 1.0:
        raise ValueError('unified_revision uses its fixed Stock reference and requires step_scale=1')
    if objective_mode not in OBJECTIVE_MODES:
        raise ValueError(f'Unknown objective_mode {objective_mode!r}; expected one of {OBJECTIVE_MODES}')
    if multipass_mode not in MULTIPASS_MODES:
        raise ValueError(f'Unknown multipass_mode {multipass_mode!r}; expected one of {MULTIPASS_MODES}')
    if (cur_member_mean_T is None) != (cur_member_mean_L is None):
        raise ValueError('cur_member_mean_T and cur_member_mean_L must both be provided or both be None')
    if (cur_turn_all is None) != (cur_gain_all is None):
        raise ValueError('cur_turn_all and cur_gain_all must both be provided or both be None')
    bg_inputs = (bg_x_all, bg_h_all, bg_y0_all, bg_orig_turn_all, bg_orig_gain_all, bg_answer_of, bg_member_mask)
    has_bg = any(v is not None for v in bg_inputs)
    if has_bg and not all(v is not None for v in bg_inputs):
        raise ValueError('All background staying arguments must be provided together or all None')
    if has_bg and objective_mode not in LOCALIZED_COHORT_MODES:
        raise ValueError('Ordinary-text background rows are supported in objective_mode="localized" or "unified_revision" only')
    if localized_unshrunk_donor and objective_mode not in LOCALIZED_COHORT_MODES:
        raise ValueError('unshrunk donor requires a localized cohort')
    if (not localized_stay_terms or localized_live_differential) and objective_mode != 'localized':
        raise ValueError(
            'localized_stay_terms=False and '
            'localized_live_differential=True require objective_mode="localized"'
        )
    if has_bg and not localized_stay_terms:
        raise ValueError('Ordinary-text background staying rows cannot be supplied when localized_stay_terms=False')
    if localized_live_differential and not localized_stay_terms:
        raise ValueError(
            'localized_live_differential=True requires localized_stay_terms=True '
            '(matched-donor Stock anchor prevents the unanchored reverse-correct-push cheat)'
        )

    device = x_all.device
    all_selected = bool(np.all(member_mask))
    if all_selected:
        x, h, y0 = x_all, h_all, y0_all
        orig_t, orig_l = orig_turn_all, orig_gain_all
        cur_t, cur_l = cur_turn_all, cur_gain_all
        sub_ans = answer_of
        sub_is_step = is_answer_step
    else:
        row_sel = member_mask[answer_of]
        idx = torch.from_numpy(np.flatnonzero(row_sel)).to(device=device, dtype=torch.long)
        x, h, y0 = x_all[idx], h_all[idx], y0_all[idx]
        orig_t, orig_l = orig_turn_all[idx], orig_gain_all[idx]
        cur_t = cur_turn_all[idx] if cur_turn_all is not None else None
        cur_l = cur_gain_all[idx] if cur_gain_all is not None else None
        sub_ans = answer_of[row_sel]
        sub_is_step = is_answer_step[row_sel]

    n_phys_rows = x.shape[0]
    bg_rows = torch.empty(0, device=device, dtype=torch.long)
    if has_bg:
        bg_sel = bg_member_mask[bg_answer_of]
        bg_idx = torch.from_numpy(np.flatnonzero(bg_sel)).to(device=device, dtype=torch.long)
        if len(bg_idx) > 0:
            x = torch.cat([x, bg_x_all[bg_idx]], dim=0)
            h = torch.cat([h, bg_h_all[bg_idx]], dim=0)
            y0 = torch.cat([y0, bg_y0_all[bg_idx]], dim=0)
            orig_t = torch.cat([orig_t, bg_orig_turn_all[bg_idx]], dim=0)
            orig_l = torch.cat([orig_l, bg_orig_gain_all[bg_idx]], dim=0)
            bg_rows = torch.arange(n_phys_rows, n_phys_rows + len(bg_idx), device=device, dtype=torch.long)

    h_norm = h.norm(dim=1, keepdim=True).clamp_min(1e-12)
    h_unit = h / h_norm
    h_log = torch.log(h_norm[:, 0])

    # Convert staying (T^base, L^base) targets into current-stream d/log_size coordinates:
    #   T_r(W) - T^base_r = merge.to[r] - (h_unit[r] + orig_t[r])
    #   L_r(W) - L^base_r = merge.log_size[r] - (h_log[r] + orig_l[r])
    stay_d_target = h_unit + orig_t
    stay_l_target = h_log + orig_l

    sub_wrong_step = (~correct_member[sub_ans]) & sub_is_step
    sub_corr_step = correct_member[sub_ans] & sub_is_step
    sub_stay = ~sub_wrong_step

    wrong_members = np.flatnonzero(member_mask & (~correct_member))
    corr_members = np.flatnonzero(member_mask & correct_member)

    w_rows_np = np.flatnonzero(sub_wrong_step)
    c_rows_np = np.flatnonzero(sub_corr_step)
    p_rows_np = np.flatnonzero(~sub_is_step)

    w_rows = torch.from_numpy(w_rows_np).to(device=device, dtype=torch.long)
    stay_rows = torch.from_numpy(np.flatnonzero(sub_stay)).to(device=device, dtype=torch.long)
    corr_step_rows = torch.from_numpy(c_rows_np).to(device=device, dtype=torch.long)
    prompt_rows = torch.from_numpy(p_rows_np).to(device=device, dtype=torch.long)

    # Dimensionless chance-normalized weights (zero guessed constants!)
    w_perp = (1.0 / max(target.chance_turn, 1e-12)) if target.sigma_turn > 0.0 else 0.0
    w_para = (1.0 / max(target.chance_gain, 1e-12)) if target.sigma_gain > 0.0 else 0.0
    stay_w_perp = 1.0 / max(target.chance_turn, 1e-12)
    stay_w_para = 1.0 / max(target.chance_gain, 1e-12)

    n_rows = x.shape[0]
    row_w_perp = torch.zeros(n_rows, device=device, dtype=torch.float32)
    row_w_para = torch.zeros(n_rows, device=device, dtype=torch.float32)
    x_sq = (x * x).sum(1)

    if objective_mode == 'unified_revision':
        return _make_unified_revision_problem(
            x=x, x_sq=x_sq, h=h, y0=y0, h_unit=h_unit, h_log=h_log, orig_t=orig_t, orig_l=orig_l,
            stay_d_target=stay_d_target, stay_l_target=stay_l_target,
            sub_ans=sub_ans, sub_is_step=sub_is_step, correct_member=correct_member, member_mask=member_mask,
            target=target, localized_cohort=localized_cohort, bg_rows=bg_rows, unshrunk=localized_unshrunk_donor,
            bg_trace_ids=(
                np.asarray(bg_answer_of, dtype=np.int64)[bg_member_mask[bg_answer_of]] + len(correct_member)
                if has_bg else np.empty(0, dtype=np.int64)
            ),
            corr_step_rows=corr_step_rows, prompt_rows=prompt_rows, stay_rows=stay_rows,
            c_rows_np=c_rows_np, wrong_members=wrong_members, corr_members=corr_members,
        )

    if objective_mode == 'localized':
        if localized_cohort is None:
            raise ValueError('objective_mode="localized" requires localized_cohort computed on the selected member_mask')
        sub_steps_total = int(sub_is_step.sum())
        if len(localized_cohort['offsets']) != int(member_mask.sum()) or int(localized_cohort['steps_total']) != sub_steps_total:
            raise ValueError(
                'localized_cohort shape disagrees with member_mask subset '
                f"({len(localized_cohort['offsets'])} vs {int(member_mask.sum())} members, "
                f"{localized_cohort['steps_total']} vs {sub_steps_total} answer steps); "
                'folds must use strictly fold-isolated localizers'
            )
        if not np.array_equal(np.asarray(localized_cohort['correct_mask'], dtype=bool), correct_member[member_mask]):
            raise ValueError('localized_cohort correct_mask disagrees with correct_member[member_mask]')
        # Verify answer steps come contiguously first (`0..sub_steps_total-1`), matching `passed()`
        if sub_steps_total > 0 and not bool(np.all(sub_is_step[:sub_steps_total])):
            raise ValueError('make_problem localized mode expects contiguous answer steps followed by prompt rows')

        loc_offsets = localized_cohort['offsets']
        loc_c_m = localized_cohort['c_m']
        loc_w_m = localized_cohort['w_m']
        n_c_loc = len(loc_c_m)
        gamma = np.asarray(localized_cohort['gamma'], dtype=np.float64)
        donors = np.asarray(localized_cohort['donor_global_rows'], dtype=np.int64)

        orig_t_steps = orig_t[:sub_steps_total].double()
        orig_l_steps = orig_l[:sub_steps_total].double()

        # Accumulate context-matched C-donor means with zero 3D temporary allocation
        T_donors = torch.zeros_like(orig_t_steps)
        L_donors = torch.zeros_like(orig_l_steps)
        for j_loc in range(n_c_loc):
            d_idx = torch.from_numpy(donors[:, j_loc]).to(device=device, dtype=torch.long)
            T_donors.add_(orig_t_steps[d_idx])
            L_donors.add_(orig_l_steps[d_idx])
        T_donors.div_(float(max(n_c_loc, 1)))
        L_donors.div_(float(max(n_c_loc, 1)))

        w_act_diffs_T: list[torch.Tensor] = []
        w_act_diffs_L: list[float] = []
        act_row_indices: list[int] = []
        act_row_weights: list[float] = []
        intact_w_indices: list[int] = []

        for wi in loc_w_m:
            sw, ew = loc_offsets[wi]
            gw = gamma[sw:ew]
            act_local = np.flatnonzero(gw > 0.0)
            intact_local = np.flatnonzero(gw <= 0.0)
            intact_w_indices.extend((sw + intact_local).tolist())
            if len(act_local) > 0:
                g_sum = float(gw[act_local].sum())
                wt_norm = torch.from_numpy(gw[act_local] / g_sum).to(device=device, dtype=torch.float64)
                rows_g = sw + act_local
                rows_t = torch.from_numpy(rows_g).to(device=device, dtype=torch.long)
                tw_i = (wt_norm[:, None] * orig_t_steps[rows_t]).sum(0)
                tc_i = (wt_norm[:, None] * T_donors[rows_t]).sum(0)
                lw_i = float((wt_norm * orig_l_steps[rows_t]).sum())
                lc_i = float((wt_norm * L_donors[rows_t]).sum())
                w_act_diffs_T.append(tc_i - tw_i)
                w_act_diffs_L.append(lc_i - lw_i)
                act_row_indices.extend(rows_g.tolist())
                act_row_weights.extend((gw[act_local] / g_sum).tolist())

        n_w_act = len(w_act_diffs_T)
        if n_w_act > 0:
            act_row_weights = [w_val / float(n_w_act) for w_val in act_row_weights]

        # Whole-answer correct-group mean sampling variance C_{T,C}, C_{L,C} on this cohort
        c_ans_means_T = torch.stack([orig_t_steps[loc_offsets[ci][0]:loc_offsets[ci][1]].mean(0) for ci in loc_c_m])
        c_ans_means_L = torch.tensor(
            [float(orig_l_steps[loc_offsets[ci][0]:loc_offsets[ci][1]].mean()) for ci in loc_c_m],
            device=device, dtype=torch.float64,
        )
        C_Tc = float(c_ans_means_T.var(0, unbiased=True).sum() / n_c_loc)
        C_Lc = float(c_ans_means_L.var(unbiased=True) / n_c_loc)

        # Merge 0 (`0a`, `turn_excluded_embedding=True`) is the unlabeled prefix-token control merge (`w_0 = 0`):
        # exclude both its directional turn and radial log-gain targets so `0a` stays untouched (`0.000` control).
        excl_0a = bool(target.turn_excluded_embedding)
        if n_w_act >= 2:
            diffs_T_mat = torch.stack(w_act_diffs_T)
            mean_diff_T = diffs_T_mat.mean(0)
            G_T_loc = float((mean_diff_T * mean_diff_T).sum())

            wt_t = torch.tensor(act_row_weights, device=device, dtype=torch.float64)
            donor_stage_T = torch.empty((n_c_loc, orig_t_steps.shape[1]), device=device, dtype=torch.float64)
            donor_stage_L = torch.empty(n_c_loc, device=device, dtype=torch.float64)
            act_donors_np = donors[act_row_indices]
            for j_loc in range(n_c_loc):
                dj = torch.from_numpy(act_donors_np[:, j_loc]).to(device=device, dtype=torch.long)
                donor_stage_T[j_loc] = (wt_t[:, None] * orig_t_steps[dj]).sum(0)
                donor_stage_L[j_loc] = (wt_t * orig_l_steps[dj]).sum()

            s_Tw_loc_sq = float(diffs_T_mat.var(0, unbiased=True).sum())
            C_Tc_loc = float(donor_stage_T.var(0, unbiased=True).sum() / n_c_loc)
            C_Tw_loc = s_Tw_loc_sq / n_w_act
            C_T_loc = C_Tc_loc + C_Tw_loc
            S_T_loc = s_Tw_loc_sq + C_Tc_loc
            gc_T_loc = G_T_loc / max(C_T_loc, 1e-18)
            sig_T_loc = (
                0.0 if excl_0a else (
                    1.0 if localized_unshrunk_donor
                    else (max(0.0, 1.0 - C_T_loc / max(G_T_loc, 1e-18)) if G_T_loc > 2.0 * C_T_loc else 0.0)
                )
            )

            diffs_L_vec = torch.tensor(w_act_diffs_L, device=device, dtype=torch.float64)
            mean_diff_L = float(diffs_L_vec.mean())
            G_L_loc = mean_diff_L * mean_diff_L
            s_Lw_loc_sq = float(diffs_L_vec.var(unbiased=True))
            C_Lc_loc = float(donor_stage_L.var(unbiased=True) / n_c_loc)
            C_Lw_loc = s_Lw_loc_sq / n_w_act
            C_L_loc = C_Lc_loc + C_Lw_loc
            S_L_loc = s_Lw_loc_sq + C_Lc_loc
            gc_L_loc = G_L_loc / max(C_L_loc, 1e-18)
            sig_L_loc = (
                0.0 if excl_0a else (
                    1.0 if localized_unshrunk_donor
                    else (max(0.0, 1.0 - C_L_loc / max(G_L_loc, 1e-18)) if G_L_loc > 2.0 * C_L_loc else 0.0)
                )
            )
        elif n_w_act == 1 and localized_unshrunk_donor:
            mean_diff_T = w_act_diffs_T[0]
            mean_diff_L = float(w_act_diffs_L[0])
            wt_t = torch.tensor(act_row_weights, device=device, dtype=torch.float64)
            wt_t = wt_t / wt_t.sum().clamp_min(1e-18)
            donor_stage_T = torch.empty((n_c_loc, orig_t_steps.shape[1]), device=device, dtype=torch.float64)
            donor_stage_L = torch.empty(n_c_loc, device=device, dtype=torch.float64)
            act_donors_np = donors[act_row_indices]
            for j_loc in range(n_c_loc):
                dj = torch.from_numpy(act_donors_np[:, j_loc]).to(device=device, dtype=torch.long)
                donor_stage_T[j_loc] = (wt_t[:, None] * orig_t_steps[dj]).sum(0)
                donor_stage_L[j_loc] = (wt_t * orig_l_steps[dj]).sum()
            C_Tc_loc = float(donor_stage_T.var(0, unbiased=True).sum() / n_c_loc)
            C_Lc_loc = float(donor_stage_L.var(unbiased=True) / n_c_loc)
            C_T_loc = max(C_Tc_loc, C_Tc, 1e-12)
            C_L_loc = max(C_Lc_loc, C_Lc, 1e-12)
            S_T_loc = max(n_c_loc * C_Tc_loc, n_c_loc * C_Tc, 1e-12)
            S_L_loc = max(n_c_loc * C_Lc_loc, n_c_loc * C_Lc, 1e-12)
            gc_T_loc = float((mean_diff_T * mean_diff_T).sum()) / max(C_T_loc, 1e-18)
            gc_L_loc = (mean_diff_L * mean_diff_L) / max(C_L_loc, 1e-18)
            sig_T_loc = 0.0 if excl_0a else 1.0
            sig_L_loc = 0.0 if excl_0a else 1.0
        else:
            mean_diff_T = torch.zeros(orig_t_steps.shape[1], device=device, dtype=torch.float64)
            mean_diff_L = 0.0
            C_T_loc = max(C_Tc * 2.0, 1e-12)
            C_L_loc = max(C_Lc * 2.0, 1e-12)
            S_T_loc = max(n_c_loc * C_Tc * 2.0, 1e-12)
            S_L_loc = max(n_c_loc * C_Lc * 2.0, 1e-12)
            gc_T_loc = gc_L_loc = sig_T_loc = sig_L_loc = 0.0

        act_rows = torch.tensor(act_row_indices, device=device, dtype=torch.long)
        act_wt = torch.tensor(act_row_weights, device=device, dtype=torch.float64)
        if len(act_wt) > 0 and float(act_wt.sum()) > 0.0:
            act_wt = act_wt / act_wt.sum()

        donor_unique_rows = torch.empty(0, device=device, dtype=torch.long)
        donor_pool_f64 = torch.empty((0, 0), device=device, dtype=torch.float64)
        act_diff_T_target = torch.empty((0, orig_t_steps.shape[1]), device=device, dtype=torch.float64)
        act_diff_L_target = torch.empty(0, device=device, dtype=torch.float64)
        act_donor_L_stock = torch.empty(0, device=device, dtype=torch.float64)
        if len(act_rows) > 0:
            if localized_live_differential and n_c_loc > 0:
                act_donors_np = donors[act_row_indices]
                u_donors_np, inv_idx = np.unique(act_donors_np, return_inverse=True)
                inv_mat = inv_idx.reshape(len(act_row_indices), n_c_loc)
                pool_np = np.zeros((len(act_row_indices), len(u_donors_np)), dtype=np.float64)
                for j_loc in range(n_c_loc):
                    np.add.at(pool_np, (np.arange(len(act_row_indices)), inv_mat[:, j_loc]), 1.0 / float(n_c_loc))
                donor_unique_rows = torch.from_numpy(u_donors_np).to(device=device, dtype=torch.long)
                donor_pool_f64 = torch.from_numpy(pool_np).to(device=device, dtype=torch.float64)

                stock_diff_T = orig_t_steps[act_rows] - T_donors[act_rows]
                stock_diff_L = orig_l_steps[act_rows] - L_donors[act_rows]
                if localized_unshrunk_donor:
                    goal_diff_T = torch.zeros_like(stock_diff_T) if sig_T_loc > 0.0 else stock_diff_T
                    goal_diff_L = torch.zeros_like(stock_diff_L) if sig_L_loc > 0.0 else stock_diff_L
                else:
                    gamma_act = torch.from_numpy(gamma[act_row_indices]).to(device=device, dtype=torch.float64)
                    goal_diff_T = (1.0 - sig_T_loc * gamma_act[:, None]) * stock_diff_T
                    goal_diff_L = (1.0 - sig_L_loc * gamma_act) * stock_diff_L

                if cur_t is not None and cur_l is not None:
                    cur_t_steps = cur_t[:sub_steps_total].double()
                    cur_l_steps = cur_l[:sub_steps_total].double()
                    start_diff_T = cur_t_steps[act_rows] - (donor_pool_f64 @ cur_t_steps[donor_unique_rows])
                    start_diff_L = cur_l_steps[act_rows] - (donor_pool_f64 @ cur_l_steps[donor_unique_rows])
                else:
                    start_diff_T = stock_diff_T
                    start_diff_L = stock_diff_L

                delta_step_T = (
                    float(step_scale) * (goal_diff_T - start_diff_T)
                    if sig_T_loc > 0.0 else torch.zeros_like(start_diff_T)
                )
                delta_step_L = (
                    float(step_scale) * (goal_diff_L - start_diff_L)
                    if sig_L_loc > 0.0 else torch.zeros_like(start_diff_L)
                )
                act_diff_T_target = start_diff_T + delta_step_T
                act_diff_L_target = start_diff_L + delta_step_L
                act_donor_L_stock = L_donors[act_rows]
                act_d_target = stay_d_target[:0]
                act_l_target = stay_l_target[:0]
            elif localized_unshrunk_donor:
                if sig_T_loc > 0.0:
                    if cur_t is not None and cur_l is not None:
                        cur_t_steps = cur_t[:sub_steps_total].double()
                        cur_l_steps = cur_l[:sub_steps_total].double()
                        delta_step_T = float(step_scale) * (T_donors[act_rows] - cur_t_steps[act_rows])
                        delta_step_L = float(step_scale) * (L_donors[act_rows] - cur_l_steps[act_rows])
                        act_d_target = h_unit[act_rows] + (
                            T_donors[act_rows] if float(step_scale) == 1.0 else (cur_t_steps[act_rows] + delta_step_T)
                        ).float()
                        act_l_target = h_log[act_rows] + (
                            L_donors[act_rows] if float(step_scale) == 1.0 else (cur_l_steps[act_rows] + delta_step_L)
                        ).float()
                    else:
                        delta_step_T = float(step_scale) * (T_donors[act_rows] - orig_t_steps[act_rows])
                        delta_step_L = float(step_scale) * (L_donors[act_rows] - orig_l_steps[act_rows])
                        act_d_target = (
                            (h_unit[act_rows] + T_donors[act_rows].float())
                            if float(step_scale) == 1.0
                            else (stay_d_target[act_rows] + delta_step_T.float())
                        )
                        act_l_target = (
                            (h_log[act_rows] + L_donors[act_rows].float())
                            if float(step_scale) == 1.0
                            else (stay_l_target[act_rows] + delta_step_L.float())
                        )
                else:
                    delta_step_T = torch.zeros_like(orig_t_steps[act_rows])
                    delta_step_L = torch.zeros_like(orig_l_steps[act_rows])
                    act_d_target = stay_d_target[act_rows]
                    act_l_target = stay_l_target[act_rows]
            else:
                gamma_act = torch.from_numpy(gamma[act_row_indices]).to(device=device, dtype=torch.float64)
                if cur_t is not None and cur_l is not None:
                    cur_t_steps = cur_t[:sub_steps_total].double()
                    cur_l_steps = cur_l[:sub_steps_total].double()
                    goal_T = orig_t_steps[act_rows] + sig_T_loc * gamma_act[:, None] * (T_donors[act_rows] - orig_t_steps[act_rows])
                    goal_L = orig_l_steps[act_rows] + sig_L_loc * gamma_act * (L_donors[act_rows] - orig_l_steps[act_rows])
                    delta_step_T = float(step_scale) * (goal_T - cur_t_steps[act_rows]) if sig_T_loc > 0.0 else torch.zeros_like(goal_T)
                    delta_step_L = float(step_scale) * (goal_L - cur_l_steps[act_rows]) if sig_L_loc > 0.0 else torch.zeros_like(goal_L)
                    act_d_target = h_unit[act_rows] + (cur_t_steps[act_rows] + delta_step_T).float()
                    act_l_target = h_log[act_rows] + (cur_l_steps[act_rows] + delta_step_L).float()
                else:
                    delta_step_T = float(step_scale) * sig_T_loc * gamma_act[:, None] * (T_donors[act_rows] - orig_t_steps[act_rows])
                    delta_step_L = float(step_scale) * sig_L_loc * gamma_act * (L_donors[act_rows] - orig_l_steps[act_rows])
                    act_d_target = stay_d_target[act_rows] + delta_step_T.float()
                    act_l_target = stay_l_target[act_rows] + delta_step_L.float()
            ask_turn_rms = float(torch.sqrt((act_wt * (delta_step_T * delta_step_T).sum(1)).sum()))
            ask_gain_val = float((act_wt * delta_step_L).sum())
        else:
            act_d_target = stay_d_target[:0]
            act_l_target = stay_l_target[:0]
            ask_turn_rms = 0.0
            ask_gain_val = 0.0

        w_stay_rows = torch.tensor(intact_w_indices, device=device, dtype=torch.long)
        c_row_wt = _equal_answer_row_weights(sub_ans[c_rows_np], corr_members, device)
        orig_T_c = (c_row_wt.unsqueeze(0) @ orig_t[corr_step_rows].double()).squeeze(0) if len(corr_step_rows) else torch.zeros(orig_t.shape[1], device=device, dtype=torch.float64)
        orig_L_c = float((c_row_wt * orig_l[corr_step_rows].double()).sum()) if len(corr_step_rows) else 0.0

        # Active per-step residual `ed_sq` averages individual active wrong traces against the n_c-donor
        # centroid, so its exact unbiased variance unit is single-trace localized variance
        # S_{loc} = s_{W,loc}^2 + C_{C,loc} = n_{w,act} * C_{W,loc} + C_{C,loc} (avoiding the n_{w,act}x
        # group-mean unit mismatch of iter2). At 0a (`excl_0a`), all localized weights including stay
        # are 0.0 so `nothing == 0.0` algebraically (`no_change_zero_ask`, Control C1).
        # When `localized_stay_terms=False`, all staying and correct-mean weights are 0.0 while
        # `eval_detailed` still measures and reports passive drift RMS metrics.
        w_perp_loc = (1.0 / max(S_T_loc, 1e-12)) if sig_T_loc > 0.0 else 0.0
        w_para_loc = (1.0 / max(S_L_loc, 1e-12)) if sig_L_loc > 0.0 else 0.0
        stay_w_perp_loc = 0.0 if (excl_0a or not localized_stay_terms) else (1.0 / max(C_T_loc, 1e-12))
        stay_w_para_loc = 0.0 if (excl_0a or not localized_stay_terms) else (1.0 / max(C_L_loc, 1e-12))
        c_mean_perp_loc = 0.0 if (excl_0a or not localized_stay_terms) else (1.0 / max(C_Tc, 1e-12))
        c_mean_para_loc = 0.0 if (excl_0a or not localized_stay_terms) else (1.0 / max(C_Lc, 1e-12))

        if len(act_rows) > 0:
            if w_perp_loc > 0.0:
                row_w_perp[act_rows] += (w_perp_loc * act_wt).float()
            if w_para_loc > 0.0:
                row_w_para[act_rows] += (w_para_loc * act_wt).float()
            if localized_live_differential and len(donor_unique_rows) > 0:
                u_wt = (donor_pool_f64.T @ act_wt).float()
                if w_perp_loc > 0.0 or stay_w_perp_loc > 0.0:
                    row_w_perp[donor_unique_rows] += (w_perp_loc + stay_w_perp_loc) * u_wt
                if w_para_loc > 0.0 or stay_w_para_loc > 0.0:
                    row_w_para[donor_unique_rows] += (w_para_loc + stay_w_para_loc) * u_wt
        if len(w_stay_rows) > 0:
            if stay_w_perp_loc > 0.0:
                row_w_perp[w_stay_rows] += stay_w_perp_loc / len(w_stay_rows)
            if stay_w_para_loc > 0.0:
                row_w_para[w_stay_rows] += stay_w_para_loc / len(w_stay_rows)
        if len(corr_step_rows) > 0:
            if c_mean_perp_loc > 0.0 or stay_w_perp_loc > 0.0:
                row_w_perp[corr_step_rows] += (c_mean_perp_loc * c_row_wt).float() + (stay_w_perp_loc / len(corr_step_rows))
            if c_mean_para_loc > 0.0 or stay_w_para_loc > 0.0:
                row_w_para[corr_step_rows] += (c_mean_para_loc * c_row_wt).float() + (stay_w_para_loc / len(corr_step_rows))
        if len(prompt_rows) > 0:
            if stay_w_perp_loc > 0.0:
                row_w_perp[prompt_rows] += stay_w_perp_loc / len(prompt_rows)
            if stay_w_para_loc > 0.0:
                row_w_para[prompt_rows] += stay_w_para_loc / len(prompt_rows)
        if len(bg_rows) > 0:
            if stay_w_perp_loc > 0.0:
                row_w_perp[bg_rows] += stay_w_perp_loc / len(bg_rows)
            if stay_w_para_loc > 0.0:
                row_w_para[bg_rows] += stay_w_para_loc / len(bg_rows)

        # Pure-computation 3-line path reference tensors (read-only when localized_live_differential=False;
        # `act_donor_T` also anchors matched Stock C donors when localized_live_differential=True).
        if len(act_rows) > 0:
            act_orig_T = orig_t_steps[act_rows]
            act_donor_T = T_donors[act_rows]
            act_gap_T = act_donor_T - act_orig_T
            act_donor_indices = torch.from_numpy(donors[act_row_indices]).to(device=device, dtype=torch.long)
            path_gap_sq = float((act_wt * (act_gap_T * act_gap_T).sum(1)).sum())
        else:
            d_dim = orig_t_steps.shape[1]
            act_orig_T = torch.empty((0, d_dim), device=device, dtype=torch.float64)
            act_donor_T = torch.empty((0, d_dim), device=device, dtype=torch.float64)
            act_gap_T = torch.empty((0, d_dim), device=device, dtype=torch.float64)
            act_donor_indices = torch.empty((0, n_c_loc), device=device, dtype=torch.long)
            path_gap_sq = 0.0
        path_gap_rms = math.sqrt(max(path_gap_sq, 0.0))

        return dict(
            objective_mode='localized',
            localized_stay_terms=bool(localized_stay_terms),
            localized_unshrunk_donor=bool(localized_unshrunk_donor),
            localized_live_differential=bool(localized_live_differential),
            x=x, x_sq=x_sq, h=h, y0=y0, h_unit=h_unit, h_log=h_log,
            stay_d_target=stay_d_target, stay_l_target=stay_l_target,
            act_rows=act_rows, act_wt=act_wt, act_wt_f32=act_wt.float(),
            act_d_target=act_d_target, act_l_target=act_l_target,
            donor_unique_rows=donor_unique_rows, donor_pool_f64=donor_pool_f64,
            act_diff_T_target=act_diff_T_target, act_diff_L_target=act_diff_L_target,
            act_donor_L_stock=act_donor_L_stock,
            act_orig_T=act_orig_T, act_donor_T=act_donor_T, act_gap_T=act_gap_T,
            act_donor_indices=act_donor_indices,
            path_gap_sq=float(path_gap_sq), path_gap_rms=float(path_gap_rms),
            w_stay_rows=w_stay_rows, corr_step_rows=corr_step_rows, prompt_rows=prompt_rows, bg_rows=bg_rows, stay_rows=stay_rows,
            n_wrong=len(wrong_members), n_wrong_active=n_w_act, n_correct=len(corr_members),
            c_row_wt=c_row_wt, c_row_wt_f32=c_row_wt.float(),
            orig_T_c=orig_T_c, orig_L_c=float(orig_L_c),
            w_perp=float(w_perp_loc), w_para=float(w_para_loc),
            c_mean_perp=float(c_mean_perp_loc), c_mean_para=float(c_mean_para_loc),
            stay_w_perp=float(stay_w_perp_loc), stay_w_para=float(stay_w_para_loc),
            row_w_perp=row_w_perp, row_w_para=row_w_para,
            gc_turn=float(gc_T_loc), sigma_turn=float(sig_T_loc), chance_turn=float(C_T_loc),
            gc_gain=float(gc_L_loc), sigma_gain=float(sig_L_loc), chance_gain=float(C_L_loc),
            single_trace_var_turn=float(S_T_loc), single_trace_var_gain=float(S_L_loc),
            ask_turn_rms=float(ask_turn_rms), ask_gain=float(ask_gain_val),
            mean_diff_T=mean_diff_T, mean_diff_L=float(mean_diff_L),
        )

    if objective_mode == 'differential':
        w_row_wt = _equal_answer_row_weights(sub_ans[w_rows_np], wrong_members, device)
        c_row_wt = _equal_answer_row_weights(sub_ans[c_rows_np], corr_members, device)

        if cur_member_mean_T is not None and cur_member_mean_L is not None:
            wm_t = torch.from_numpy(wrong_members).to(device=device, dtype=torch.long)
            cm_t = torch.from_numpy(corr_members).to(device=device, dtype=torch.long)
            stock_T_w = orig_member_mean_T[wm_t].double().mean(0) if len(wrong_members) else torch.zeros(orig_t.shape[1], device=device, dtype=torch.float64)
            stock_T_c = orig_member_mean_T[cm_t].double().mean(0) if len(corr_members) else torch.zeros(orig_t.shape[1], device=device, dtype=torch.float64)
            stock_L_w = float(orig_member_mean_L[wm_t].double().mean()) if len(wrong_members) else 0.0
            stock_L_c = float(orig_member_mean_L[cm_t].double().mean()) if len(corr_members) else 0.0

            cur_T_w = cur_member_mean_T[wm_t].double().mean(0) if len(wrong_members) else torch.zeros(orig_t.shape[1], device=device, dtype=torch.float64)
            cur_T_c = cur_member_mean_T[cm_t].double().mean(0) if len(corr_members) else torch.zeros(orig_t.shape[1], device=device, dtype=torch.float64)
            cur_L_w = float(cur_member_mean_L[wm_t].double().mean()) if len(wrong_members) else 0.0
            cur_L_c = float(cur_member_mean_L[cm_t].double().mean()) if len(corr_members) else 0.0
            cur_diff_T = cur_T_w - cur_T_c
            cur_diff_L = cur_L_w - cur_L_c

            if multipass_mode == 'projected_local_cmean':
                # `io-influence-path/4`: project the full fitting group's remaining gap strictly onto
                # the immutable Stock capability axis `delta_turn` (ignoring sideways hesitation wording
                # and giving both CV folds the exact same capability ask, identical to Pass 1 when
                # cur == stock), while anchoring `c_mean` to start-of-pass `cur_T_c` so Pass p stays
                # strictly orthogonal to correct answers without fighting valid Pass-(p-1) rewordings.
                wm_all_t = torch.from_numpy(np.flatnonzero(~correct_member)).to(device=device, dtype=torch.long)
                cm_all_t = torch.from_numpy(np.flatnonzero(correct_member)).to(device=device, dtype=torch.long)
                st_diff_all_T = orig_member_mean_T[wm_all_t].double().mean(0) - orig_member_mean_T[cm_all_t].double().mean(0)
                cur_diff_all_T = cur_member_mean_T[wm_all_t].double().mean(0) - cur_member_mean_T[cm_all_t].double().mean(0)
                rem_all_T = (st_diff_all_T + target.delta_turn.double()) - cur_diff_all_T
                d_sq = float((target.delta_turn.double() * target.delta_turn.double()).sum())
                if target.sigma_turn > 0.0 and d_sq > 1e-18:
                    frac_T = float((rem_all_T * target.delta_turn.double()).sum()) / d_sq
                    ask_diff_T = float(step_scale) * frac_T * target.delta_turn.double()
                else:
                    ask_diff_T = torch.zeros_like(rem_all_T)

                st_diff_all_L = float(orig_member_mean_L[wm_all_t].double().mean() - orig_member_mean_L[cm_all_t].double().mean())
                cur_diff_all_L = float(cur_member_mean_L[wm_all_t].double().mean() - cur_member_mean_L[cm_all_t].double().mean())
                rem_all_L = float((st_diff_all_L + float(target.delta_gain)) - cur_diff_all_L)
                ask_diff_L = float(step_scale) * rem_all_L if target.sigma_gain > 0.0 else 0.0

                target_diff_T = cur_diff_T + ask_diff_T
                target_diff_L = float(cur_diff_L + ask_diff_L)
                orig_T_c = cur_T_c
                orig_L_c = float(cur_L_c)
            else:
                goal_diff_T = (stock_T_w - stock_T_c) + target.delta_turn.double()
                goal_diff_L = float((stock_L_w - stock_L_c) + float(target.delta_gain))
                ask_diff_T = float(step_scale) * (goal_diff_T - cur_diff_T)
                ask_diff_L = float(step_scale) * (goal_diff_L - cur_diff_L)
                target_diff_T = cur_diff_T + ask_diff_T
                target_diff_L = float(cur_diff_L + ask_diff_L)
                orig_T_c = stock_T_c
                orig_L_c = float(stock_L_c)
        else:
            # Fixed original Stock fold means (exact Pass 2 deterministic float64 GEMV)
            orig_T_w = (w_row_wt.unsqueeze(0) @ orig_t[w_rows].double()).squeeze(0) if len(w_rows) else torch.zeros(orig_t.shape[1], device=device, dtype=torch.float64)
            orig_T_c = (c_row_wt.unsqueeze(0) @ orig_t[corr_step_rows].double()).squeeze(0) if len(corr_step_rows) else torch.zeros(orig_t.shape[1], device=device, dtype=torch.float64)
            orig_L_w = float((w_row_wt * orig_l[w_rows].double()).sum()) if len(w_rows) else 0.0
            orig_L_c = float((c_row_wt * orig_l[corr_step_rows].double()).sum()) if len(corr_step_rows) else 0.0
            ask_diff_T = float(step_scale) * target.delta_turn.double()
            ask_diff_L = float(step_scale) * float(target.delta_gain)
            target_diff_T = (orig_T_w - orig_T_c) + ask_diff_T
            target_diff_L = float((orig_L_w - orig_L_c) + ask_diff_L)

        c_var_T = target.chance_turn_correct if target.chance_turn_correct > 0.0 else target.chance_turn
        c_var_L = target.chance_gain_correct if target.chance_gain_correct > 0.0 else target.chance_gain
        # Exclude merge 0's raw token-embedding turn from cross-pass group/member turn anchors
        # (matching Paper 3 §5.1, `state-overlap/declaration.json`, and `evaluate_half0_j_nat`).
        c_mean_perp = 0.0 if target.turn_excluded_embedding else (1.0 / max(c_var_T, 1e-12))
        c_mean_para = 1.0 / max(c_var_L, 1e-12)

        c_gid = None
        c_pool = None
        stock_corr_member_T = None
        stock_corr_member_L = None
        c_indiv_perp = 0.0
        c_indiv_para = 0.0
        if per_correct_stock_anchor and len(corr_step_rows) > 0 and len(corr_members) > 0:
            c_to_local = np.full(len(correct_member), -1, dtype=np.int64)
            c_to_local[corr_members] = np.arange(len(corr_members))
            c_gid_np = c_to_local[sub_ans[c_rows_np]]
            c_gid = torch.from_numpy(c_gid_np).to(device=device, dtype=torch.long)
            c_pool = _deterministic_pool_matrix(c_gid_np, len(corr_members), device)
            cm_t = torch.from_numpy(corr_members).to(device=device, dtype=torch.long)
            stock_corr_member_T = orig_member_mean_T[cm_t].double()
            stock_corr_member_L = orig_member_mean_L[cm_t].double()
            c_indiv_perp = 0.0 if target.turn_excluded_embedding else stay_w_perp
            c_indiv_para = stay_w_para

        if len(w_rows) > 0:
            if w_perp > 0.0:
                row_w_perp[w_rows] += (w_perp * w_row_wt).float()
            if w_para > 0.0:
                row_w_para[w_rows] += (w_para * w_row_wt).float()
        if len(corr_step_rows) > 0:
            row_w_perp[corr_step_rows] += ((w_perp + c_mean_perp + c_indiv_perp) * c_row_wt).float() + (stay_w_perp / len(corr_step_rows))
            row_w_para[corr_step_rows] += ((w_para + c_mean_para + c_indiv_para) * c_row_wt).float() + (stay_w_para / len(corr_step_rows))
        if len(prompt_rows) > 0:
            row_w_perp[prompt_rows] += stay_w_perp / len(prompt_rows)
            row_w_para[prompt_rows] += stay_w_para / len(prompt_rows)

        return dict(
            objective_mode='differential',
            per_correct_stock_anchor=bool(per_correct_stock_anchor and c_pool is not None),
            x=x, x_sq=x_sq, h=h, y0=y0, h_unit=h_unit, h_log=h_log,
            stay_d_target=stay_d_target, stay_l_target=stay_l_target,
            w_rows=w_rows, corr_step_rows=corr_step_rows, prompt_rows=prompt_rows, stay_rows=stay_rows,
            n_wrong=len(wrong_members), n_correct=len(corr_members),
            w_row_wt=w_row_wt, c_row_wt=c_row_wt,
            w_row_wt_f32=w_row_wt.float(), c_row_wt_f32=c_row_wt.float(),
            c_gid=c_gid, c_pool=c_pool,
            stock_corr_member_T=stock_corr_member_T, stock_corr_member_L=stock_corr_member_L,
            orig_T_c=orig_T_c, orig_L_c=float(orig_L_c),
            target_diff_T=target_diff_T, target_diff_L=float(target_diff_L),
            ask_diff_T=ask_diff_T, ask_diff_L=float(ask_diff_L),
            w_perp=float(w_perp), w_para=float(w_para),
            c_mean_perp=float(c_mean_perp), c_mean_para=float(c_mean_para),
            c_indiv_perp=float(c_indiv_perp), c_indiv_para=float(c_indiv_para),
            stay_w_perp=float(stay_w_perp), stay_w_para=float(stay_w_para),
            row_w_perp=row_w_perp, row_w_para=row_w_para,
        )

    # Default `'independent'` (Pass 1, bit-exact preserved)
    m_to_local = np.full(len(correct_member), -1, dtype=np.int64)
    m_to_local[wrong_members] = np.arange(len(wrong_members))
    w_gid_np = m_to_local[sub_ans[sub_wrong_step]]
    w_gid = torch.from_numpy(w_gid_np).to(device=device, dtype=torch.long)
    n_wrong = len(wrong_members)
    w_counts = torch.bincount(w_gid, minlength=n_wrong).float().clamp_min(1.0)
    w_inv_counts = (1.0 / w_counts)[w_gid]
    w_pool = _deterministic_pool_matrix(w_gid_np, n_wrong, device)

    wm_t = torch.from_numpy(wrong_members).to(device=device, dtype=torch.long)
    wrong_target_T = orig_member_mean_T[wm_t] + float(step_scale) * target.delta_turn[None, :]
    wrong_target_L = orig_member_mean_L[wm_t] + float(step_scale) * float(target.delta_gain)

    if len(w_rows) > 0:
        if w_perp > 0.0:
            row_w_perp[w_rows] = (w_perp / max(n_wrong, 1)) * w_inv_counts
        if w_para > 0.0:
            row_w_para[w_rows] = (w_para / max(n_wrong, 1)) * w_inv_counts
    if len(stay_rows) > 0:
        row_w_perp[stay_rows] = stay_w_perp / max(len(stay_rows), 1)
        row_w_para[stay_rows] = stay_w_para / max(len(stay_rows), 1)

    return dict(
        objective_mode='independent',
        x=x, x_sq=x_sq, h=h, y0=y0, h_unit=h_unit, h_log=h_log,
        stay_d_target=stay_d_target, stay_l_target=stay_l_target,
        w_rows=w_rows, w_gid=w_gid, n_wrong=n_wrong, w_inv_counts=w_inv_counts, w_pool=w_pool,
        wrong_target_T=wrong_target_T, wrong_target_L=wrong_target_L,
        stay_rows=stay_rows, corr_step_rows=corr_step_rows, prompt_rows=prompt_rows,
        w_perp=float(w_perp), w_para=float(w_para),
        stay_w_perp=float(stay_w_perp), stay_w_para=float(stay_w_para),
        row_w_perp=row_w_perp, row_w_para=row_w_para,
    )


def _wrong_group_means(prob: dict[str, Any], merge: MergeIO) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic float64 wrong-answer response means (zero CUDA atomicAdd jitter)."""
    w_rows = prob['w_rows']
    T_w = (merge.to[w_rows] - prob['h_unit'][w_rows]).double()
    L_w = (merge.log_size[w_rows] - prob['h_log'][w_rows]).double()
    mean_T = prob['w_pool'] @ T_w
    mean_L = prob['w_pool'] @ L_w
    return mean_T, mean_L


def _differential_group_means(prob: dict[str, Any], merge: MergeIO) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Deterministic float64 group means (T_w, T_c, L_w, L_c) via 1xN cuBLAS DGEMV."""
    wr, cr = prob['w_rows'], prob['corr_step_rows']
    Tw = (prob['w_row_wt'].unsqueeze(0) @ (merge.to[wr] - prob['h_unit'][wr]).double()).squeeze(0)
    Tc = (prob['c_row_wt'].unsqueeze(0) @ (merge.to[cr] - prob['h_unit'][cr]).double()).squeeze(0)
    Lw = float((prob['w_row_wt'] * (merge.log_size[wr] - prob['h_log'][wr]).double()).sum())
    Lc = float((prob['c_row_wt'] * (merge.log_size[cr] - prob['h_log'][cr]).double()).sum())
    return Tw, Tc, Lw, Lc


def _sync_scalars(tensors: list[torch.Tensor]) -> list[float]:
    """Transfer a batch of 0-D float64 scalar GPU tensors to host Python floats in one sync."""
    if not tensors:
        return []
    if len(tensors) == 1:
        return [float(tensors[0].item())]
    return [float(v) for v in torch.stack(tensors).tolist()]


def _loc_slices(prob: dict[str, Any]) -> dict[str, Any]:
    """Lazily cache immutable row-indexed target and reference slices needed for active localized terms."""
    cached = prob.get('_loc_slices_cache')
    if cached is not None:
        return cached
    ar, ws, cr, pr = prob['act_rows'], prob['w_stay_rows'], prob['corr_step_rows'], prob['prompt_rows']
    ur = prob.get('donor_unique_rows')
    bg = prob.get('bg_rows')
    hu, hl = prob['h_unit'], prob['h_log']
    sd, sl = prob['stay_d_target'], prob['stay_l_target']
    need_live = bool(prob.get('localized_live_differential') and ur is not None and len(ur) > 0 and len(ar) > 0)
    need_cmean = bool(len(cr) > 0 and (prob.get('c_mean_perp', 0.0) > 0.0 or prob.get('c_mean_para', 0.0) > 0.0))
    need_stay_d = bool(prob.get('stay_w_perp', 0.0) > 0.0)
    need_stay_l = bool(prob.get('stay_w_para', 0.0) > 0.0)
    cached = dict(
        h_unit_ar=hu[ar] if need_live else hu[:0],
        h_log_ar=hl[ar] if need_live else hl[:0],
        h_unit_ur=hu[ur] if need_live else hu[:0],
        h_log_ur=hl[ur] if need_live else hl[:0],
        h_unit_cr=hu[cr] if need_cmean else hu[:0],
        h_log_cr=hl[cr] if need_cmean else hl[:0],
        stay_d_cr=sd[cr] if (need_stay_d and len(cr) > 0) else sd[:0],
        stay_l_cr=sl[cr] if (need_stay_l and len(cr) > 0) else sl[:0],
        stay_d_ws=sd[ws] if (need_stay_d and len(ws) > 0) else sd[:0],
        stay_l_ws=sl[ws] if (need_stay_l and len(ws) > 0) else sl[:0],
        stay_d_pr=sd[pr] if (need_stay_d and len(pr) > 0) else sd[:0],
        stay_l_pr=sl[pr] if (need_stay_l and len(pr) > 0) else sl[:0],
        stay_d_bg=sd[bg] if (need_stay_d and bg is not None and len(bg) > 0) else sd[:0],
        stay_l_bg=sl[bg] if (need_stay_l and bg is not None and len(bg) > 0) else sl[:0],
    )
    prob['_loc_slices_cache'] = cached
    return cached


def _localized_live_diff_residuals(
    prob: dict[str, Any], merge: MergeIO,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic float64 live localized wrong-minus-donor & matched-donor anchor residuals (zero atomicAdd)."""
    ar, ur = prob['act_rows'], prob['donor_unique_rows']
    dp = prob['donor_pool_f64']
    sl = _loc_slices(prob)
    t_act = (merge.to[ar] - sl['h_unit_ar']).double()
    t_c = dp @ (merge.to[ur] - sl['h_unit_ur']).double()
    ed = (t_act - t_c) - prob['act_diff_T_target']
    ec_t = t_c - prob['act_donor_T']
    l_act = (merge.log_size[ar] - sl['h_log_ar']).double()
    l_c = dp @ (merge.log_size[ur] - sl['h_log_ur']).double()
    el = (l_act - l_c) - prob['act_diff_L_target']
    ec_l = l_c - prob['act_donor_L_stock']
    return ed, el, ec_t, ec_l


def _unified_residuals(prob: dict[str, Any], merge: MergeIO) -> tuple[torch.Tensor, torch.Tensor]:
    """Live float64 residuals of every row against its spotless reference (`unified_revision`)."""
    ref_d = prob['ref_d_f64'] if 'ref_d_f64' in prob else prob['ref_d'].double()
    ref_l = prob['ref_l_f64'] if 'ref_l_f64' in prob else prob['ref_l'].double()
    return merge.to.double() - ref_d, merge.log_size.double() - ref_l


def _eval_fast_with_cache(
    prob: dict[str, Any],
    merge: MergeIO,
    change_sq: float,
    ridge: float,
    *,
    capture_cache: bool = False,
) -> tuple[float, dict[str, Any] | None]:
    """Deterministic float64 scalar objective value for CG line search, batching independent GPU scalar syncs."""
    if prob.get('objective_mode') == 'unified_revision':
        res_d, res_l = _unified_residuals(prob, merge)
        wt = prob['uni_wt']
        turn_sq, gain_sq = _sync_scalars([(wt * (res_d * res_d).sum(1)).sum(), (wt * (res_l * res_l)).sum()])
        val = ridge * change_sq + prob['w_perp'] * turn_sq + prob['w_para'] * gain_sq
        return val, (dict(prob=prob, merge=merge, unified=(res_d, res_l)) if capture_cache else None)
    if prob.get('objective_mode') == 'localized':
        ar, ws, cr, pr = prob['act_rows'], prob['w_stay_rows'], prob['corr_step_rows'], prob['prompt_rows']
        sl = _loc_slices(prob)
        terms: list[tuple[str, float, torch.Tensor]] = []
        live_diff_res = None
        tc_cached = None
        if len(ar) > 0:
            if prob.get('localized_live_differential') and len(prob['donor_unique_rows']) > 0:
                ed, el, ec_t, ec_l = _localized_live_diff_residuals(prob, merge)
                if capture_cache:
                    live_diff_res = (ed, el, ec_t, ec_l)
                if prob['w_perp'] > 0.0:
                    terms.append(('mul', prob['w_perp'], (prob['act_wt'] * (ed * ed).sum(1)).sum()))
                if prob['w_para'] > 0.0:
                    terms.append(('mul', prob['w_para'], (prob['act_wt'] * (el * el)).sum()))
                if prob['stay_w_perp'] > 0.0:
                    terms.append(('mul', prob['stay_w_perp'], (prob['act_wt'] * (ec_t * ec_t).sum(1)).sum()))
                if prob['stay_w_para'] > 0.0:
                    terms.append(('mul', prob['stay_w_para'], (prob['act_wt'] * (ec_l * ec_l)).sum()))
            else:
                if prob['w_perp'] > 0.0:
                    ed = (merge.to[ar] - prob['act_d_target']).double()
                    terms.append(('mul', prob['w_perp'], (prob['act_wt'] * (ed * ed).sum(1)).sum()))
                    del ed
                if prob['w_para'] > 0.0:
                    el = (merge.log_size[ar] - prob['act_l_target']).double()
                    terms.append(('mul', prob['w_para'], (prob['act_wt'] * (el * el)).sum()))
                    del el
        if len(cr) > 0:
            if prob['c_mean_perp'] > 0.0:
                Tc = (prob['c_row_wt'].unsqueeze(0) @ (merge.to[cr] - sl['h_unit_cr']).double()).squeeze(0)
                if capture_cache:
                    tc_cached = Tc
                rcT = Tc - prob['orig_T_c']
                terms.append(('mul', prob['c_mean_perp'], (rcT * rcT).sum()))
                del rcT
            if prob['c_mean_para'] > 0.0:
                Lc_t = (prob['c_row_wt'] * (merge.log_size[cr] - sl['h_log_cr']).double()).sum()
                terms.append(('c_mean_para', prob['c_mean_para'], Lc_t))
            if prob['stay_w_perp'] > 0.0:
                cd = merge.to[cr] - sl['stay_d_cr']
                terms.append(('mul', prob['stay_w_perp'], (cd * cd).double().sum() / len(cr)))
                del cd
            if prob['stay_w_para'] > 0.0:
                cl = merge.log_size[cr] - sl['stay_l_cr']
                terms.append(('mul', prob['stay_w_para'], (cl * cl).double().sum() / len(cr)))
                del cl
        if len(ws) > 0:
            if prob['stay_w_perp'] > 0.0:
                wd = merge.to[ws] - sl['stay_d_ws']
                terms.append(('mul', prob['stay_w_perp'], (wd * wd).double().sum() / len(ws)))
                del wd
            if prob['stay_w_para'] > 0.0:
                wl = merge.log_size[ws] - sl['stay_l_ws']
                terms.append(('mul', prob['stay_w_para'], (wl * wl).double().sum() / len(ws)))
                del wl
        if len(pr) > 0:
            if prob['stay_w_perp'] > 0.0:
                pd = merge.to[pr] - sl['stay_d_pr']
                terms.append(('mul', prob['stay_w_perp'], (pd * pd).double().sum() / len(pr)))
                del pd
            if prob['stay_w_para'] > 0.0:
                pl = merge.log_size[pr] - sl['stay_l_pr']
                terms.append(('mul', prob['stay_w_para'], (pl * pl).double().sum() / len(pr)))
                del pl
        bg = prob.get('bg_rows')
        if bg is not None and len(bg) > 0:
            if prob['stay_w_perp'] > 0.0:
                bd = merge.to[bg] - sl['stay_d_bg']
                terms.append(('mul', prob['stay_w_perp'], (bd * bd).double().sum() / len(bg)))
                del bd
            if prob['stay_w_para'] > 0.0:
                bl = merge.log_size[bg] - sl['stay_l_bg']
                terms.append(('mul', prob['stay_w_para'], (bl * bl).double().sum() / len(bg)))
                del bl
        scalars = _sync_scalars([t for _, _, t in terms])
        val = ridge * change_sq
        lc_cached = None
        for (kind, weight, _), s in zip(terms, scalars):
            if kind == 'c_mean_para':
                lc_cached = s
                rcL = s - prob['orig_L_c']
                val += weight * (rcL * rcL)
            else:
                val += weight * s
        cache = (
            dict(prob=prob, merge=merge, live_diff=live_diff_res, Tc=tc_cached, Lc=lc_cached)
            if capture_cache else None
        )
        return val, cache

    return _eval_fast_legacy(prob, merge, change_sq, ridge), None


def eval_fast(prob: dict[str, Any], merge: MergeIO, change_sq: float, ridge: float) -> float:
    """Deterministic float64 scalar objective value for CG line search."""
    return _eval_fast_with_cache(prob, merge, change_sq, ridge, capture_cache=False)[0]


def _eval_fast_legacy(prob: dict[str, Any], merge: MergeIO, change_sq: float, ridge: float) -> float:
    """Legacy independent/differential objective evaluator."""

    if prob.get('objective_mode') == 'differential':
        Tw, Tc, Lw, Lc = _differential_group_means(prob, merge)
        rT = (Tw - Tc) - prob['target_diff_T']
        rL = (Lw - Lc) - prob['target_diff_L']
        rcT = Tc - prob['orig_T_c']
        rcL = Lc - prob['orig_L_c']
        val = (
            prob['w_perp'] * float((rT * rT).sum())
            + prob['w_para'] * (rL * rL)
            + prob['c_mean_perp'] * float((rcT * rcT).sum())
            + prob['c_mean_para'] * (rcL * rcL)
            + ridge * change_sq
        )
        cr, pr = prob['corr_step_rows'], prob['prompt_rows']
        if prob.get('per_correct_stock_anchor') and len(cr) > 0:
            n_c = max(prob['n_correct'], 1)
            c_ip, c_il = prob['c_indiv_perp'], prob['c_indiv_para']
            if c_ip > 0.0:
                ecT = (prob['c_pool'] @ (merge.to[cr] - prob['h_unit'][cr]).double()) - prob['stock_corr_member_T']
                val += c_ip * float((ecT * ecT).sum() / n_c)
            if c_il > 0.0:
                ecL = (prob['c_pool'] @ (merge.log_size[cr] - prob['h_log'][cr]).double()) - prob['stock_corr_member_L']
                val += c_il * float((ecL * ecL).sum() / n_c)
        if len(cr) > 0:
            cd = merge.to[cr] - prob['stay_d_target'][cr]
            cl = merge.log_size[cr] - prob['stay_l_target'][cr]
            val += prob['stay_w_perp'] * float((cd * cd).double().sum() / len(cr))
            val += prob['stay_w_para'] * float((cl * cl).double().sum() / len(cr))
        if len(pr) > 0:
            pd = merge.to[pr] - prob['stay_d_target'][pr]
            pl = merge.log_size[pr] - prob['stay_l_target'][pr]
            val += prob['stay_w_perp'] * float((pd * pd).double().sum() / len(pr))
            val += prob['stay_w_para'] * float((pl * pl).double().sum() / len(pr))
        return val

    n_w = max(prob['n_wrong'], 1)
    n_s = max(len(prob['stay_rows']), 1)

    mean_T, mean_L = _wrong_group_means(prob, merge)
    res_T = mean_T - prob['wrong_target_T'].double()
    res_L = mean_L - prob['wrong_target_L'].double()

    sr = prob['stay_rows']
    s_d = merge.to[sr] - prob['stay_d_target'][sr]
    s_l = merge.log_size[sr] - prob['stay_l_target'][sr]

    return (
        prob['w_perp'] * float((res_T * res_T).sum() / n_w)
        + prob['w_para'] * float((res_L * res_L).sum() / n_w)
        + prob['stay_w_perp'] * float((s_d * s_d).double().sum() / n_s)
        + prob['stay_w_para'] * float((s_l * s_l).double().sum() / n_s)
        + ridge * change_sq
    )


def _path_metrics(prob: dict[str, Any], merge: MergeIO) -> tuple[float, float, float, float, float, float]:
    """Read-only localized wrong-to-donor path diagnostics (never part of any loss)."""
    ar = prob['act_rows']
    path_gap_rms = float(prob.get('path_gap_rms', 0.0))
    path_wrong_proj = 0.0
    path_wrong_sq_closed_pct = 0.0
    path_wrong_orth_rms = 0.0
    path_corr_proj = 1.0
    path_net_sep_closed = 0.0
    gap_sq = float(prob.get('path_gap_sq', 0.0))
    if len(ar) > 0 and gap_sq > 1e-18 and 'act_orig_T' in prob:
        aw = prob['act_wt']
        gap_t = prob['act_gap_T']
        t_w_live = (merge.to[ar] - prob['h_unit'][ar]).double()
        dw_stock = t_w_live - prob['act_orig_T']
        rem_donor = t_w_live - prob['act_donor_T']
        path_wrong_proj = float((aw * (dw_stock * gap_t).sum(1)).sum()) / gap_sq
        rem_sq = float((aw * (rem_donor * rem_donor).sum(1)).sum())
        path_wrong_sq_closed_pct = (1.0 - rem_sq / gap_sq) * 100.0
        move_sq = float((aw * (dw_stock * dw_stock).sum(1)).sum())
        path_wrong_orth_rms = math.sqrt(max(0.0, move_sq - (path_wrong_proj * path_wrong_proj) * gap_sq))
        d_idx_mat = prob.get('act_donor_indices')
        if d_idx_mat is not None and d_idx_mat.numel() > 0:
            t_c_live = torch.zeros_like(prob['act_donor_T'])
            n_c_d = d_idx_mat.shape[1]
            for j_loc in range(n_c_d):
                dj = d_idx_mat[:, j_loc]
                t_c_live.add_((merge.to[dj] - prob['h_unit'][dj]).double())
            t_c_live.div_(float(n_c_d))
            dc_stock = t_c_live - prob['act_donor_T']
            path_corr_proj = 1.0 + float((aw * (dc_stock * gap_t).sum(1)).sum()) / gap_sq
        path_net_sep_closed = path_wrong_proj - (path_corr_proj - 1.0)

    return path_gap_rms, path_wrong_proj, path_wrong_sq_closed_pct, path_wrong_orth_rms, path_corr_proj, path_net_sep_closed


def _unified_eval_detailed(prob: dict[str, Any], merge: MergeIO) -> dict[str, float]:
    """`eval_detailed` for `unified_revision`: the one loss, reported by trace group for reading only."""
    res_d, res_l = _unified_residuals(prob, merge)
    wt = prob['uni_wt']
    turn_rows = prob['w_perp'] * wt * (res_d * res_d).sum(1)
    gain_rows = prob['w_para'] * wt * (res_l * res_l)
    wm = prob['uni_wrong_row_mask']
    loss_w_perp, loss_w_para, loss_s_perp, loss_s_para = _sync_scalars([
        turn_rows[wm].sum(), gain_rows[wm].sum(), turn_rows[~wm].sum(), gain_rows[~wm].sum(),
    ])
    ar, ws, cr, pr, bg = prob['act_rows'], prob['w_stay_rows'], prob['corr_step_rows'], prob['prompt_rows'], prob['bg_rows']

    def _rms(rows: torch.Tensor, res: torch.Tensor) -> float:
        if len(rows) == 0:
            return 0.0
        sub = res[rows]
        return math.sqrt(max(float((sub * sub).sum() / len(rows)), 0.0))

    stay_d = (merge.to - prob['stay_d_target']).double()
    stay_l = (merge.log_size - prob['stay_l_target']).double()
    wrong_turn_rem_rms = (
        math.sqrt(max(float((prob['act_wt'] * (res_d[ar] * res_d[ar]).sum(1)).sum()), 0.0)) if len(ar) else 0.0
    )
    wrong_gain_rem_rms = (
        math.sqrt(max(float((prob['act_wt'] * res_l[ar] * res_l[ar]).sum()), 0.0)) if len(ar) else 0.0
    )
    corr_mean_turn_drift_rms = 0.0
    if len(cr) > 0:
        rcT = (prob['c_row_wt'].unsqueeze(0) @ (merge.to[cr] - prob['h_unit'][cr]).double()).squeeze(0) - prob['orig_T_c']
        corr_mean_turn_drift_rms = float(torch.sqrt((rcT * rcT).sum()))
    path = _path_metrics(prob, merge)
    return dict(
        data_loss=loss_w_perp + loss_w_para + loss_s_perp + loss_s_para,
        loss_w_perp=loss_w_perp,
        loss_w_para=loss_w_para,
        loss_c_mean_perp=0.0,
        loss_c_mean_para=0.0,
        loss_c_indiv_perp=0.0,
        loss_c_indiv_para=0.0,
        loss_s_perp=loss_s_perp,
        loss_s_para=loss_s_para,
        wrong_turn_rem_rms=wrong_turn_rem_rms,
        wrong_gain_rem_rms=wrong_gain_rem_rms,
        corr_turn_drift_rms=_rms(cr, stay_d),
        corr_mean_turn_drift_rms=corr_mean_turn_drift_rms,
        corr_indiv_stock_drift_rms=0.0,
        corr_gain_drift_rms=_rms(cr, stay_l[:, None]),
        prompt_turn_drift_rms=_rms(pr, stay_d),
        intact_wrong_turn_drift_rms=_rms(ws, stay_d),
        bg_turn_drift_rms=_rms(bg, stay_d),
        bg_gain_drift_rms=_rms(bg, stay_l[:, None]),
        path_gap_rms=path[0],
        path_wrong_proj=path[1],
        path_wrong_sq_closed_pct=path[2],
        path_wrong_orth_rms=path[3],
        path_corr_proj=path[4],
        path_net_sep_closed=path[5],
    )


def eval_detailed(prob: dict[str, Any], merge: MergeIO) -> dict[str, float]:
    """Full deterministic decomposed objective + RMS diagnostics (zero ridge)."""
    if prob.get('objective_mode') == 'unified_revision':
        return _unified_eval_detailed(prob, merge)
    if prob.get('objective_mode') == 'localized':
        ar, ws, cr, pr = prob['act_rows'], prob['w_stay_rows'], prob['corr_step_rows'], prob['prompt_rows']
        loss_w_perp, loss_w_para = 0.0, 0.0
        wrong_turn_rem_rms, wrong_gain_rem_rms = 0.0, 0.0
        loss_s_perp, loss_s_para = 0.0, 0.0
        if len(ar) > 0:
            if prob.get('localized_live_differential') and len(prob['donor_unique_rows']) > 0:
                ed, el, ec_t, ec_l = _localized_live_diff_residuals(prob, merge)
                if prob['stay_w_perp'] > 0.0:
                    loss_s_perp += prob['stay_w_perp'] * float((prob['act_wt'] * (ec_t * ec_t).sum(1)).sum())
                if prob['stay_w_para'] > 0.0:
                    loss_s_para += prob['stay_w_para'] * float((prob['act_wt'] * (ec_l * ec_l)).sum())
            else:
                ed = (merge.to[ar] - prob['act_d_target']).double()
                el = (merge.log_size[ar] - prob['act_l_target']).double()
            ed_sq = float((prob['act_wt'] * (ed * ed).sum(1)).sum())
            el_sq = float((prob['act_wt'] * (el * el)).sum())
            if prob['w_perp'] > 0.0:
                loss_w_perp = prob['w_perp'] * ed_sq
                wrong_turn_rem_rms = math.sqrt(max(ed_sq, 0.0))
            if prob['w_para'] > 0.0:
                loss_w_para = prob['w_para'] * el_sq
                wrong_gain_rem_rms = math.sqrt(max(el_sq, 0.0))

        loss_c_mean_perp, loss_c_mean_para, corr_mean_turn_drift_rms = 0.0, 0.0, 0.0
        corr_turn_rms, corr_gain_rms, prompt_turn_rms, intact_wrong_turn_rms = 0.0, 0.0, 0.0, 0.0
        if len(cr) > 0:
            Tc = (prob['c_row_wt'].unsqueeze(0) @ (merge.to[cr] - prob['h_unit'][cr]).double()).squeeze(0)
            Lc = float((prob['c_row_wt'] * (merge.log_size[cr] - prob['h_log'][cr]).double()).sum())
            rcT = Tc - prob['orig_T_c']
            rcL = Lc - prob['orig_L_c']
            corr_mean_turn_drift_rms = float(torch.sqrt((rcT * rcT).sum()))
            if prob['c_mean_perp'] > 0.0:
                loss_c_mean_perp = prob['c_mean_perp'] * float((rcT * rcT).sum())
            if prob['c_mean_para'] > 0.0:
                loss_c_mean_para = prob['c_mean_para'] * (rcL * rcL)
            cd = merge.to[cr] - prob['stay_d_target'][cr]
            cl = merge.log_size[cr] - prob['stay_l_target'][cr]
            cd_sq = float((cd * cd).double().sum() / len(cr))
            cl_sq = float((cl * cl).double().sum() / len(cr))
            loss_s_perp += prob['stay_w_perp'] * cd_sq
            loss_s_para += prob['stay_w_para'] * cl_sq
            corr_turn_rms = math.sqrt(max(cd_sq, 0.0))
            corr_gain_rms = math.sqrt(max(cl_sq, 0.0))
        if len(ws) > 0:
            wd = merge.to[ws] - prob['stay_d_target'][ws]
            wl = merge.log_size[ws] - prob['stay_l_target'][ws]
            wd_sq = float((wd * wd).double().sum() / len(ws))
            wl_sq = float((wl * wl).double().sum() / len(ws))
            loss_s_perp += prob['stay_w_perp'] * wd_sq
            loss_s_para += prob['stay_w_para'] * wl_sq
            intact_wrong_turn_rms = math.sqrt(max(wd_sq, 0.0))
        if len(pr) > 0:
            pd = merge.to[pr] - prob['stay_d_target'][pr]
            pl = merge.log_size[pr] - prob['stay_l_target'][pr]
            pd_sq = float((pd * pd).double().sum() / len(pr))
            pl_sq = float((pl * pl).double().sum() / len(pr))
            loss_s_perp += prob['stay_w_perp'] * pd_sq
            loss_s_para += prob['stay_w_para'] * pl_sq
            prompt_turn_rms = math.sqrt(max(pd_sq, 0.0))
        bg_turn_rms, bg_gain_rms = 0.0, 0.0
        bg = prob.get('bg_rows')
        if bg is not None and len(bg) > 0:
            bd = merge.to[bg] - prob['stay_d_target'][bg]
            bl = merge.log_size[bg] - prob['stay_l_target'][bg]
            bd_sq = float((bd * bd).double().sum() / len(bg))
            bl_sq = float((bl * bl).double().sum() / len(bg))
            loss_s_perp += prob['stay_w_perp'] * bd_sq
            loss_s_para += prob['stay_w_para'] * bl_sq
            bg_turn_rms = math.sqrt(max(bd_sq, 0.0))
            bg_gain_rms = math.sqrt(max(bl_sq, 0.0))

        path_gap_rms, path_wrong_proj, path_wrong_sq_closed_pct, path_wrong_orth_rms, path_corr_proj, path_net_sep_closed = (
            _path_metrics(prob, merge)
        )

        return dict(
            data_loss=loss_w_perp + loss_w_para + loss_c_mean_perp + loss_c_mean_para + loss_s_perp + loss_s_para,
            loss_w_perp=loss_w_perp,
            loss_w_para=loss_w_para,
            loss_c_mean_perp=loss_c_mean_perp,
            loss_c_mean_para=loss_c_mean_para,
            loss_c_indiv_perp=0.0,
            loss_c_indiv_para=0.0,
            loss_s_perp=loss_s_perp,
            loss_s_para=loss_s_para,
            wrong_turn_rem_rms=wrong_turn_rem_rms,
            wrong_gain_rem_rms=wrong_gain_rem_rms,
            corr_turn_drift_rms=corr_turn_rms,
            corr_mean_turn_drift_rms=corr_mean_turn_drift_rms,
            corr_indiv_stock_drift_rms=0.0,
            corr_gain_drift_rms=corr_gain_rms,
            prompt_turn_drift_rms=prompt_turn_rms,
            intact_wrong_turn_drift_rms=intact_wrong_turn_rms,
            bg_turn_drift_rms=bg_turn_rms,
            bg_gain_drift_rms=bg_gain_rms,
            path_gap_rms=path_gap_rms,
            path_wrong_proj=path_wrong_proj,
            path_wrong_sq_closed_pct=path_wrong_sq_closed_pct,
            path_wrong_orth_rms=path_wrong_orth_rms,
            path_corr_proj=path_corr_proj,
            path_net_sep_closed=path_net_sep_closed,
        )

    if prob.get('objective_mode') == 'differential':
        Tw, Tc, Lw, Lc = _differential_group_means(prob, merge)
        rT = (Tw - Tc) - prob['target_diff_T']
        rL = (Lw - Lc) - prob['target_diff_L']
        rcT = Tc - prob['orig_T_c']
        rcL = Lc - prob['orig_L_c']
        loss_w_perp = prob['w_perp'] * float((rT * rT).sum())
        loss_w_para = prob['w_para'] * (rL * rL)
        loss_c_mean_perp = prob['c_mean_perp'] * float((rcT * rcT).sum())
        loss_c_mean_para = prob['c_mean_para'] * (rcL * rcL)

        cr, pr = prob['corr_step_rows'], prob['prompt_rows']
        loss_c_indiv_perp, loss_c_indiv_para, corr_indiv_stock_drift_rms = 0.0, 0.0, 0.0
        if prob.get('per_correct_stock_anchor') and len(cr) > 0:
            n_c = max(prob['n_correct'], 1)
            c_ip, c_il = prob['c_indiv_perp'], prob['c_indiv_para']
            ecT = (prob['c_pool'] @ (merge.to[cr] - prob['h_unit'][cr]).double()) - prob['stock_corr_member_T']
            ecL = (prob['c_pool'] @ (merge.log_size[cr] - prob['h_log'][cr]).double()) - prob['stock_corr_member_L']
            if c_ip > 0.0:
                loss_c_indiv_perp = c_ip * float((ecT * ecT).sum() / n_c)
            if c_il > 0.0:
                loss_c_indiv_para = c_il * float((ecL * ecL).sum() / n_c)
            corr_indiv_stock_drift_rms = float(torch.sqrt((ecT * ecT).sum(1).mean()))
        loss_s_perp, loss_s_para = 0.0, 0.0
        corr_turn_rms, corr_gain_rms, prompt_turn_rms = 0.0, 0.0, 0.0
        if len(cr) > 0:
            cd = merge.to[cr] - prob['stay_d_target'][cr]
            cl = merge.log_size[cr] - prob['stay_l_target'][cr]
            cd_sq = float((cd * cd).double().sum() / len(cr))
            cl_sq = float((cl * cl).double().sum() / len(cr))
            loss_s_perp += prob['stay_w_perp'] * cd_sq
            loss_s_para += prob['stay_w_para'] * cl_sq
            corr_turn_rms = math.sqrt(max(cd_sq, 0.0))
            corr_gain_rms = math.sqrt(max(cl_sq, 0.0))
        if len(pr) > 0:
            pd = merge.to[pr] - prob['stay_d_target'][pr]
            pl = merge.log_size[pr] - prob['stay_l_target'][pr]
            pd_sq = float((pd * pd).double().sum() / len(pr))
            pl_sq = float((pl * pl).double().sum() / len(pr))
            loss_s_perp += prob['stay_w_perp'] * pd_sq
            loss_s_para += prob['stay_w_para'] * pl_sq
            prompt_turn_rms = math.sqrt(max(pd_sq, 0.0))

        return dict(
            data_loss=(
                loss_w_perp + loss_w_para
                + loss_c_mean_perp + loss_c_mean_para
                + loss_c_indiv_perp + loss_c_indiv_para
                + loss_s_perp + loss_s_para
            ),
            loss_w_perp=loss_w_perp,
            loss_w_para=loss_w_para,
            loss_c_mean_perp=loss_c_mean_perp,
            loss_c_mean_para=loss_c_mean_para,
            loss_c_indiv_perp=loss_c_indiv_perp,
            loss_c_indiv_para=loss_c_indiv_para,
            loss_s_perp=loss_s_perp,
            loss_s_para=loss_s_para,
            wrong_turn_rem_rms=float(torch.sqrt((rT * rT).sum())),
            wrong_gain_rem_rms=abs(float(rL)),
            corr_turn_drift_rms=corr_turn_rms,
            corr_mean_turn_drift_rms=float(torch.sqrt((rcT * rcT).sum())),
            corr_indiv_stock_drift_rms=corr_indiv_stock_drift_rms,
            corr_gain_drift_rms=corr_gain_rms,
            prompt_turn_drift_rms=prompt_turn_rms,
        )

    n_w = max(prob['n_wrong'], 1)
    n_s = max(len(prob['stay_rows']), 1)

    mean_T, mean_L = _wrong_group_means(prob, merge)
    res_T = mean_T - prob['wrong_target_T'].double()
    res_L = mean_L - prob['wrong_target_L'].double()
    loss_w_perp = prob['w_perp'] * float((res_T * res_T).sum() / n_w)
    loss_w_para = prob['w_para'] * float((res_L * res_L).sum() / n_w)

    sr = prob['stay_rows']
    s_d = merge.to[sr] - prob['stay_d_target'][sr]
    s_l = merge.log_size[sr] - prob['stay_l_target'][sr]
    loss_s_perp = prob['stay_w_perp'] * float((s_d * s_d).double().sum() / n_s)
    loss_s_para = prob['stay_w_para'] * float((s_l * s_l).double().sum() / n_s)

    c_rows = prob['corr_step_rows']
    c_d = merge.to[c_rows] - prob['stay_d_target'][c_rows]
    c_l = merge.log_size[c_rows] - prob['stay_l_target'][c_rows]
    p_rows = prob['prompt_rows']
    p_d = merge.to[p_rows] - prob['stay_d_target'][p_rows]

    return dict(
        data_loss=loss_w_perp + loss_w_para + loss_s_perp + loss_s_para,
        loss_w_perp=loss_w_perp,
        loss_w_para=loss_w_para,
        loss_c_mean_perp=0.0,
        loss_c_mean_para=0.0,
        loss_c_indiv_perp=0.0,
        loss_c_indiv_para=0.0,
        loss_s_perp=loss_s_perp,
        loss_s_para=loss_s_para,
        wrong_turn_rem_rms=float(torch.sqrt((res_T * res_T).sum(1).mean())),
        wrong_gain_rem_rms=float(torch.sqrt((res_L * res_L).mean())),
        corr_turn_drift_rms=float(torch.sqrt((c_d * c_d).double().sum(1).mean())) if len(c_rows) else 0.0,
        corr_mean_turn_drift_rms=float(torch.sqrt((c_d.double().mean(0) ** 2).sum())) if len(c_rows) else 0.0,
        corr_indiv_stock_drift_rms=0.0,
        corr_gain_drift_rms=float(torch.sqrt((c_l * c_l).double().mean())) if len(c_rows) else 0.0,
        prompt_turn_drift_rms=float(torch.sqrt((p_d * p_d).double().sum(1).mean())) if len(p_rows) else 0.0,
    )


def downhill_direction(
    prob: dict[str, Any],
    merge: MergeIO,
    change: torch.Tensor,
    ridge: float,
    *,
    live_cache: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Exact deterministic minus-half gradient `-0.5 * dL/d(change)` of `eval_fast`."""
    device = merge.to.device
    n_rows = prob['x'].shape[0]

    if prob.get('objective_mode') == 'unified_revision':
        if (
            live_cache is not None and live_cache.get('prob') is prob
            and live_cache.get('merge') is merge and live_cache.get('unified') is not None
        ):
            res_d, res_l = live_cache['unified']
        else:
            res_d, res_l = _unified_residuals(prob, merge)
        v_perp = (-(prob['w_perp'] * prob['uni_wt'])[:, None] * res_d).float()
        v_para = (-(prob['w_para'] * prob['uni_wt']) * res_l).float()
        return prob['x'].T @ merge.adjoint_both(v_perp, v_para) - ridge * change

    v_perp = torch.zeros((n_rows, merge.width), device=device, dtype=torch.float32)
    v_para = torch.zeros(n_rows, device=device, dtype=torch.float32)

    if prob.get('objective_mode') == 'localized':
        ar, ws, cr, pr = prob['act_rows'], prob['w_stay_rows'], prob['corr_step_rows'], prob['prompt_rows']
        sl = _loc_slices(prob)
        use_cache = (
            live_cache is not None
            and live_cache.get('prob') is prob
            and live_cache.get('merge') is merge
        )
        if len(ar) > 0:
            if prob.get('localized_live_differential') and len(prob['donor_unique_rows']) > 0:
                if use_cache and live_cache.get('live_diff') is not None:
                    ed, el, ec_t, ec_l = live_cache['live_diff']
                else:
                    ed, el, ec_t, ec_l = _localized_live_diff_residuals(prob, merge)
                ur = prob['donor_unique_rows']
                dp = prob['donor_pool_f64']
                if prob['w_perp'] > 0.0:
                    w_ed = (prob['w_perp'] * prob['act_wt'][:, None]) * ed
                    v_perp[ar] -= w_ed.float()
                    v_perp[ur] += (dp.T @ w_ed).float()
                if prob['w_para'] > 0.0:
                    w_el = (prob['w_para'] * prob['act_wt']) * el
                    v_para[ar] -= w_el.float()
                    v_para[ur] += (dp.T @ w_el).float()
                if prob['stay_w_perp'] > 0.0:
                    w_ec_t = (prob['stay_w_perp'] * prob['act_wt'][:, None]) * ec_t
                    v_perp[ur] -= (dp.T @ w_ec_t).float()
                if prob['stay_w_para'] > 0.0:
                    w_ec_l = (prob['stay_w_para'] * prob['act_wt']) * ec_l
                    v_para[ur] -= (dp.T @ w_ec_l).float()
            else:
                if prob['w_perp'] > 0.0:
                    v_perp[ar] -= prob['w_perp'] * prob['act_wt_f32'][:, None] * (merge.to[ar] - prob['act_d_target'])
                if prob['w_para'] > 0.0:
                    v_para[ar] -= prob['w_para'] * prob['act_wt_f32'] * (merge.log_size[ar] - prob['act_l_target'])
        if len(ws) > 0:
            if prob['stay_w_perp'] > 0.0:
                v_perp[ws] -= (prob['stay_w_perp'] / len(ws)) * (merge.to[ws] - sl['stay_d_ws'])
            if prob['stay_w_para'] > 0.0:
                v_para[ws] -= (prob['stay_w_para'] / len(ws)) * (merge.log_size[ws] - sl['stay_l_ws'])
        if len(cr) > 0:
            c_wt = prob['c_row_wt_f32']
            if prob['c_mean_perp'] > 0.0:
                if use_cache and live_cache.get('Tc') is not None:
                    Tc = live_cache['Tc']
                else:
                    Tc = (prob['c_row_wt'].unsqueeze(0) @ (merge.to[cr] - sl['h_unit_cr']).double()).squeeze(0)
                rcT = (Tc - prob['orig_T_c']).float()
                v_perp[cr] -= prob['c_mean_perp'] * c_wt[:, None] * rcT[None, :]
            if prob['c_mean_para'] > 0.0:
                if use_cache and live_cache.get('Lc') is not None:
                    Lc = live_cache['Lc']
                else:
                    Lc = float((prob['c_row_wt'] * (merge.log_size[cr] - sl['h_log_cr']).double()).sum())
                rcL = float(Lc - prob['orig_L_c'])
                v_para[cr] -= prob['c_mean_para'] * c_wt * rcL
            if prob['stay_w_perp'] > 0.0:
                v_perp[cr] -= (prob['stay_w_perp'] / len(cr)) * (merge.to[cr] - sl['stay_d_cr'])
            if prob['stay_w_para'] > 0.0:
                v_para[cr] -= (prob['stay_w_para'] / len(cr)) * (merge.log_size[cr] - sl['stay_l_cr'])
        if len(pr) > 0:
            if prob['stay_w_perp'] > 0.0:
                v_perp[pr] -= (prob['stay_w_perp'] / len(pr)) * (merge.to[pr] - sl['stay_d_pr'])
            if prob['stay_w_para'] > 0.0:
                v_para[pr] -= (prob['stay_w_para'] / len(pr)) * (merge.log_size[pr] - sl['stay_l_pr'])
        bg = prob.get('bg_rows')
        if bg is not None and len(bg) > 0:
            if prob['stay_w_perp'] > 0.0:
                v_perp[bg] -= (prob['stay_w_perp'] / len(bg)) * (merge.to[bg] - sl['stay_d_bg'])
            if prob['stay_w_para'] > 0.0:
                v_para[bg] -= (prob['stay_w_para'] / len(bg)) * (merge.log_size[bg] - sl['stay_l_bg'])
        return prob['x'].T @ merge.adjoint_both(v_perp, v_para) - ridge * change

    if prob.get('objective_mode') == 'differential':
        Tw, Tc, Lw, Lc = _differential_group_means(prob, merge)
        rT = ((Tw - Tc) - prob['target_diff_T']).float()
        rL = float((Lw - Lc) - prob['target_diff_L'])
        rcT = (Tc - prob['orig_T_c']).float()
        rcL = float(Lc - prob['orig_L_c'])

        wr, cr, pr = prob['w_rows'], prob['corr_step_rows'], prob['prompt_rows']
        w_wt = prob['w_row_wt_f32']
        c_wt = prob['c_row_wt_f32']
        if prob['w_perp'] > 0.0:
            v_perp[wr] -= prob['w_perp'] * w_wt[:, None] * rT[None, :]
            v_perp[cr] += prob['w_perp'] * c_wt[:, None] * rT[None, :]
        if prob['w_para'] > 0.0:
            v_para[wr] -= prob['w_para'] * w_wt * rL
            v_para[cr] += prob['w_para'] * c_wt * rL
        if len(cr) > 0:
            if prob['c_mean_perp'] > 0.0:
                v_perp[cr] -= prob['c_mean_perp'] * c_wt[:, None] * rcT[None, :]
            if prob['c_mean_para'] > 0.0:
                v_para[cr] -= prob['c_mean_para'] * c_wt * rcL
            if prob.get('per_correct_stock_anchor'):
                c_ip, c_il = prob['c_indiv_perp'], prob['c_indiv_para']
                if c_ip > 0.0:
                    ecT = ((prob['c_pool'] @ (merge.to[cr] - prob['h_unit'][cr]).double()) - prob['stock_corr_member_T']).float()
                    v_perp[cr] -= c_ip * c_wt[:, None] * ecT[prob['c_gid']]
                if c_il > 0.0:
                    ecL = ((prob['c_pool'] @ (merge.log_size[cr] - prob['h_log'][cr]).double()) - prob['stock_corr_member_L']).float()
                    v_para[cr] -= c_il * c_wt * ecL[prob['c_gid']]
            v_perp[cr] -= (prob['stay_w_perp'] / len(cr)) * (merge.to[cr] - prob['stay_d_target'][cr])
            v_para[cr] -= (prob['stay_w_para'] / len(cr)) * (merge.log_size[cr] - prob['stay_l_target'][cr])
        if len(pr) > 0:
            v_perp[pr] -= (prob['stay_w_perp'] / len(pr)) * (merge.to[pr] - prob['stay_d_target'][pr])
            v_para[pr] -= (prob['stay_w_para'] / len(pr)) * (merge.log_size[pr] - prob['stay_l_target'][pr])
        return prob['x'].T @ merge.adjoint_both(v_perp, v_para) - ridge * change

    n_w = max(prob['n_wrong'], 1)
    n_s = max(len(prob['stay_rows']), 1)
    w_rows, w_gid, inv_c = prob['w_rows'], prob['w_gid'], prob['w_inv_counts']
    sr = prob['stay_rows']

    mean_T, mean_L = _wrong_group_means(prob, merge)
    res_T = (mean_T - prob['wrong_target_T'].double()).float()
    res_L = (mean_L - prob['wrong_target_L'].double()).float()

    if prob['w_perp'] > 0.0:
        v_perp[w_rows] = -(prob['w_perp'] / n_w) * res_T[w_gid] * inv_c[:, None]
    if prob['w_para'] > 0.0:
        v_para[w_rows] = -(prob['w_para'] / n_w) * res_L[w_gid] * inv_c
    v_perp[sr] = -(prob['stay_w_perp'] / n_s) * (merge.to[sr] - prob['stay_d_target'][sr])
    v_para[sr] = -(prob['stay_w_para'] / n_s) * (merge.log_size[sr] - prob['stay_l_target'][sr])
    return prob['x'].T @ merge.adjoint_both(v_perp, v_para) - ridge * change


def directional_curvature(
    prob: dict[str, Any],
    merge: MergeIO,
    direction: torch.Tensor,
    y_dir: torch.Tensor,
    ridge: float,
    *,
    dir_sq: float | None = None,
) -> float:
    """Exact deterministic Gauss-Newton / Eq. 8 curvature along `direction` using `y_dir = x @ direction`."""
    dd, dl = merge.forward_both(y_dir)

    if prob.get('objective_mode') == 'unified_revision':
        wt = prob['uni_wt']
        parts = [(wt * (dd.double() ** 2).sum(1)).sum(), (wt * dl.double() ** 2).sum()]
        if dir_sq is None:
            parts.append((direction * direction).double().sum())
        vals = _sync_scalars(parts)
        dsq = vals[2] if dir_sq is None else dir_sq
        return prob['w_perp'] * vals[0] + prob['w_para'] * vals[1] + ridge * dsq

    if prob.get('objective_mode') == 'localized':
        ar, ws, cr, pr = prob['act_rows'], prob['w_stay_rows'], prob['corr_step_rows'], prob['prompt_rows']
        terms: list[tuple[str, float, torch.Tensor]] = []
        if dir_sq is None:
            terms.append(('dir_sq', ridge, (direction * direction).double().sum()))
        if len(ar) > 0:
            if prob.get('localized_live_differential') and len(prob['donor_unique_rows']) > 0:
                ur = prob['donor_unique_rows']
                dp = prob['donor_pool_f64']
                dd_c = dp @ dd[ur].double()
                dl_c = dp @ dl[ur].double()
                if prob['w_perp'] > 0.0:
                    dd_diff = dd[ar].double() - dd_c
                    terms.append(('mul', prob['w_perp'], (prob['act_wt'] * (dd_diff * dd_diff).sum(1)).sum()))
                    del dd_diff
                if prob['w_para'] > 0.0:
                    dl_diff = dl[ar].double() - dl_c
                    terms.append(('mul', prob['w_para'], (prob['act_wt'] * (dl_diff * dl_diff)).sum()))
                    del dl_diff
                if prob['stay_w_perp'] > 0.0:
                    terms.append(('mul', prob['stay_w_perp'], (prob['act_wt'] * (dd_c * dd_c).sum(1)).sum()))
                if prob['stay_w_para'] > 0.0:
                    terms.append(('mul', prob['stay_w_para'], (prob['act_wt'] * (dl_c * dl_c)).sum()))
                del dd_c, dl_c
            else:
                if prob['w_perp'] > 0.0:
                    terms.append(('mul', prob['w_perp'], (prob['act_wt'] * (dd[ar].double() ** 2).sum(1)).sum()))
                if prob['w_para'] > 0.0:
                    terms.append(('mul', prob['w_para'], (prob['act_wt'] * (dl[ar].double() ** 2)).sum()))
        if len(ws) > 0:
            if prob['stay_w_perp'] > 0.0:
                terms.append(('mul', prob['stay_w_perp'], (dd[ws] * dd[ws]).double().sum() / len(ws)))
            if prob['stay_w_para'] > 0.0:
                terms.append(('mul', prob['stay_w_para'], (dl[ws] * dl[ws]).double().sum() / len(ws)))
        if len(cr) > 0:
            if prob['c_mean_perp'] > 0.0:
                dTc = (prob['c_row_wt'].unsqueeze(0) @ dd[cr].double()).squeeze(0)
                terms.append(('mul', prob['c_mean_perp'], (dTc * dTc).sum()))
                del dTc
            if prob['c_mean_para'] > 0.0:
                dLc_t = (prob['c_row_wt'] * dl[cr].double()).sum()
                terms.append(('c_mean_para', prob['c_mean_para'], dLc_t))
            if prob['stay_w_perp'] > 0.0:
                terms.append(('mul', prob['stay_w_perp'], (dd[cr] * dd[cr]).double().sum() / len(cr)))
            if prob['stay_w_para'] > 0.0:
                terms.append(('mul', prob['stay_w_para'], (dl[cr] * dl[cr]).double().sum() / len(cr)))
        if len(pr) > 0:
            if prob['stay_w_perp'] > 0.0:
                terms.append(('mul', prob['stay_w_perp'], (dd[pr] * dd[pr]).double().sum() / len(pr)))
            if prob['stay_w_para'] > 0.0:
                terms.append(('mul', prob['stay_w_para'], (dl[pr] * dl[pr]).double().sum() / len(pr)))
        bg = prob.get('bg_rows')
        if bg is not None and len(bg) > 0:
            if prob['stay_w_perp'] > 0.0:
                terms.append(('mul', prob['stay_w_perp'], (dd[bg] * dd[bg]).double().sum() / len(bg)))
            if prob['stay_w_para'] > 0.0:
                terms.append(('mul', prob['stay_w_para'], (dl[bg] * dl[bg]).double().sum() / len(bg)))
        scalars = _sync_scalars([t for _, _, t in terms])
        idx0 = 0
        if dir_sq is None:
            val = ridge * scalars[0]
            idx0 = 1
        else:
            val = ridge * dir_sq
        for (kind, weight, _), s in zip(terms[idx0:], scalars[idx0:]):
            if kind == 'c_mean_para':
                val += weight * (s * s)
            else:
                val += weight * s
        return val

    if dir_sq is None:
        dir_sq = float((direction * direction).double().sum())

    if prob.get('objective_mode') == 'differential':
        wr, cr, pr = prob['w_rows'], prob['corr_step_rows'], prob['prompt_rows']
        dTw = (prob['w_row_wt'].unsqueeze(0) @ dd[wr].double()).squeeze(0)
        dTc = (prob['c_row_wt'].unsqueeze(0) @ dd[cr].double()).squeeze(0)
        dLw = float((prob['w_row_wt'] * dl[wr].double()).sum())
        dLc = float((prob['c_row_wt'] * dl[cr].double()).sum())
        dT = dTw - dTc
        dL = dLw - dLc
        val = (
            prob['w_perp'] * float((dT * dT).sum())
            + prob['w_para'] * (dL * dL)
            + prob['c_mean_perp'] * float((dTc * dTc).sum())
            + prob['c_mean_para'] * (dLc * dLc)
            + ridge * dir_sq
        )
        if prob.get('per_correct_stock_anchor') and len(cr) > 0:
            n_c = max(prob['n_correct'], 1)
            c_ip, c_il = prob['c_indiv_perp'], prob['c_indiv_para']
            if c_ip > 0.0:
                dTc_indiv = prob['c_pool'] @ dd[cr].double()
                val += c_ip * float((dTc_indiv * dTc_indiv).sum() / n_c)
            if c_il > 0.0:
                dLc_indiv = prob['c_pool'] @ dl[cr].double()
                val += c_il * float((dLc_indiv * dLc_indiv).sum() / n_c)
        if len(cr) > 0:
            val += prob['stay_w_perp'] * float((dd[cr] * dd[cr]).double().sum() / len(cr))
            val += prob['stay_w_para'] * float((dl[cr] * dl[cr]).double().sum() / len(cr))
        if len(pr) > 0:
            val += prob['stay_w_perp'] * float((dd[pr] * dd[pr]).double().sum() / len(pr))
            val += prob['stay_w_para'] * float((dl[pr] * dl[pr]).double().sum() / len(pr))
        return val

    n_w = max(prob['n_wrong'], 1)
    n_s = max(len(prob['stay_rows']), 1)
    w_rows = prob['w_rows']
    sr = prob['stay_rows']

    mean_dd = prob['w_pool'] @ dd[w_rows].double()
    mean_dl = prob['w_pool'] @ dl[w_rows].double()
    return (
        prob['w_perp'] * float((mean_dd * mean_dd).sum() / n_w)
        + prob['w_para'] * float((mean_dl * mean_dl).sum() / n_w)
        + prob['stay_w_perp'] * float((dd[sr] * dd[sr]).double().sum() / n_s)
        + prob['stay_w_para'] * float((dl[sr] * dl[sr]).double().sum() / n_s)
        + ridge * dir_sq
    )


@torch.no_grad()
def _build_zero_state(prob: dict[str, Any], merge0: MergeIO) -> dict[str, Any]:
    """Precompute fold-static zero-start objective and gradient once across all ridge candidates."""
    w_shape = (prob['x'].shape[1], prob['y0'].shape[1])
    zeros = torch.zeros(w_shape, device=prob['x'].device, dtype=torch.float32)
    left0, cache0 = _eval_fast_with_cache(prob, merge0, 0.0, 0.0, capture_cache=True)
    r0 = downhill_direction(prob, merge0, zeros, 0.0, live_cache=cache0)
    g0 = float(r0.norm())
    return dict(merge=merge0, left=left0, r=r0, g0=g0)


@torch.no_grad()
def refine_io(
    prob: dict[str, Any],
    g: torch.Tensor,
    ridge: float,
    basis,
    *,
    start: torch.Tensor | None = None,
    zero_state: dict[str, Any] | None = None,
    w: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Nonlinear preconditioned CG down to the resolution the installed weights can hold.

    Paper 3 Section 5.4 / `ladder.py:refine`: the exact Eq. 8 Gauss-Newton step `along / curve`
    (positive curvature for any ridge > 0, so the step is downhill; Lean spec (d)), halved until the
    exact nonlinear objective decreases in float32, with the combined (A^perp, A^para)
    preconditioner rebuilt whenever a conjugate direction loses descent, fails its line search, or
    after leaving the Stock linearization for the first time.

    Resolution (`io-influence-solver/2`, November 30, 2026). When the matrix's current BF16
    weights `w` are given, the solver's product is `installed = rounded_bf16_exact(w + change)`.
    At `change == 0`, `installed == w` so the realized rounding error `delta_bf16 = installed - (w + change)`
    is identically zero and any step that flips at least one BF16 weight proceeds unimpeded. Once
    `change != 0`, `q_round = directional_curvature(prob, merge, delta_bf16, x @ delta_bf16, ridge)`
    measures the exact Gauss-Newton quadratic energy of the realized BF16 rounding vector (Lean
    spec `gn_quantization_excess_at_optimum`), in the exact same quadratic unit as the step's
    predicted Gauss-Newton decrease `promise = step * (2 * along - step * curve)`. A step whose
    predicted decrease does not exceed `q_round` may still improve an installed weight.
    Small promises trigger an exact regularized installed-objective comparison, not a veto:
    away from stationarity the quadratic rounding energy omits the first-order term. Without `w`, the resolution is the
    float32 change itself (`change + step * direction != change`), preserving 0-ULP parity.
    """
    x, h, y0 = prob['x'], prob['h'], prob['y0']
    device = x.device
    w_shape = (x.shape[1], y0.shape[1])

    change = torch.zeros(w_shape, device=device, dtype=torch.float32)
    y_cur = y0
    if (
        zero_state is not None
        and math.isfinite(ridge)
        and ridge >= 0.0
        and math.copysign(1.0, ridge) > 0.0
        and ridge <= float(np.finfo(np.float32).max)
    ):
        merge = zero_state['merge']
        left = zero_state['left']
        r0 = zero_state['r']
        g0 = zero_state['g0']
    else:
        merge = MergeIO(y_cur, h, g)
        left, cache0 = _eval_fast_with_cache(prob, merge, 0.0, ridge, capture_cache=True)
        r0 = downhill_direction(prob, merge, change, ridge, live_cache=cache0)
        cache0 = None
        g0 = float(r0.norm())

    used_start = False
    start_cache = None
    if start is not None:
        y_st = y0 + x @ start
        m_st = MergeIO(y_st, h, g)
        v_st, cache_st = _eval_fast_with_cache(
            prob, m_st, float((start * start).double().sum()), ridge, capture_cache=True,
        )
        if v_st < left:
            change, y_cur, merge, left = start.clone(), y_st, m_st, v_st
            used_start = True
            start_cache = cache_st
        cache_st = None

    installed = rounded_bf16_exact(w + change) if w is not None else None
    q_round = 0.0
    if installed is not None and used_start:
        d_bf16 = installed - (w + change)
        if bool((d_bf16 != 0.0).any()):
            q_round = directional_curvature(prob, merge, d_bf16, x @ d_bf16, ridge)
        del d_bf16

    def installed_value(weights):
        return eval_fast(prob, MergeIO(x @ weights, h, g), float((weights - w).double().square().sum()), ridge)

    def step_resolves(step_len: float, step_promise: float) -> bool:
        if installed is None:
            return bool((change + step_len * direction != change).any())
        candidate = rounded_bf16_exact(w + (change + step_len * direction))
        if torch.equal(candidate, installed):
            return False
        return (step_promise > q_round or
                np.float32(installed_value(candidate)) < np.float32(installed_value(installed)))

    cur_basis = basis
    denom = cur_basis[0][:, None] * cur_basis[2][None, :] + ridge
    r = downhill_direction(prob, merge, change, ridge, live_cache=start_cache) if used_start else r0
    start_cache = None
    z = closed_with_denom(cur_basis, cur_basis[1].T @ r @ cur_basis[3], denom)
    direction, rz, fresh = z, float((r * z).double().sum()), True
    steps, shortened, restarts = 0, 0, 0
    ended = 'no gradient left'

    while math.isfinite(rz) and rz > 0.0:
        along, dir_sq, ch_sq, ch_dot = _sync_scalars([
            (r * direction).double().sum(),
            (direction * direction).double().sum(),
            (change * change).double().sum(),
            (change * direction).double().sum(),
        ])
        trial, y_trial, value, halved = merge, y_cur, left, False
        trial_cache = None
        step = 0.0
        left_f32 = float(np.float32(left))
        below_resolution = False
        if along > 0.0:
            y_dir = x @ direction
            curve = directional_curvature(prob, merge, direction, y_dir, ridge, dir_sq=dir_sq)
            step = along / curve if math.isfinite(curve) and curve > 0.0 else 0.0
            promise = step * along
            below_resolution = installed is not None and step > 0.0 and not step_resolves(step, promise)
            if step > 0.0 and not below_resolution:
                y_try = y_cur + step * y_dir
                m_try = MergeIO(y_try, h, g)
                v_try, cache_try = _eval_fast_with_cache(
                    prob, m_try, ch_sq + 2.0 * step * ch_dot + step * step * dir_sq, ridge,
                    capture_cache=True,
                )
                v_try_f32 = float(np.float32(v_try))
                while not (v_try_f32 < left_f32) and v_try_f32 != left_f32 and float((step * direction).abs().max()) > 0.0:
                    cache_try = None
                    step *= 0.5
                    halved = True
                    promise = step * (2.0 * along - step * curve)
                    if not step_resolves(step, promise):
                        below_resolution = True
                        break
                    y_try = y_cur + step * y_dir
                    m_try = MergeIO(y_try, h, g)
                    v_try, cache_try = _eval_fast_with_cache(
                        prob, m_try, ch_sq + 2.0 * step * ch_dot + step * step * dir_sq, ridge,
                        capture_cache=True,
                    )
                    v_try_f32 = float(np.float32(v_try))
                if v_try_f32 < left_f32 and not below_resolution:
                    trial, y_trial, value, trial_cache = m_try, y_try, v_try, cache_try
                cache_try = None
        if not (float(np.float32(value)) < left_f32):
            if fresh:
                ended = (
                    'trial does not lower the installed BF16 objective at rounding resolution'
                    if below_resolution and installed is not None else 'no step along the gradient lowers what float32 can state'
                )
                break
            # Conjugate direction lost descent or failed: resync y_cur and rebuild preconditioner (Paper 3 §5.4)
            y_cur = y0 + x @ change
            merge = MergeIO(y_cur, h, g)
            left, cache_res = _eval_fast_with_cache(
                prob, merge, float((change * change).double().sum()), ridge, capture_cache=True,
            )
            if installed is not None:
                d_bf16 = installed - (w + change)
                q_round = directional_curvature(prob, merge, d_bf16, x @ d_bf16, ridge) if bool((d_bf16 != 0.0).any()) else 0.0
                del d_bf16
            del denom
            cur_basis = build_preconditioner(prob, merge)
            denom = cur_basis[0][:, None] * cur_basis[2][None, :] + ridge
            r = downhill_direction(prob, merge, change, ridge, live_cache=cache_res)
            cache_res = None
            z = closed_with_denom(cur_basis, cur_basis[1].T @ r @ cur_basis[3], denom)
            direction, rz, fresh, restarts = z, float((r * z).double().sum()), True, restarts + 1
            continue
        change = change + step * direction
        y_cur, merge, left = y_trial, trial, value
        steps += 1
        shortened += int(halved)
        if installed is not None:
            installed = rounded_bf16_exact(w + change)
        if installed is not None and cur_basis is basis:
            # The supplied basis was computed at Stock, before any accepted nonlinear update.
            trial_cache = None
            y_cur = y0 + x @ change
            merge = MergeIO(y_cur, h, g)
            left, cache_res = _eval_fast_with_cache(
                prob, merge, float((change * change).double().sum()), ridge, capture_cache=True,
            )
            d_bf16 = installed - (w + change)
            q_round = directional_curvature(prob, merge, d_bf16, x @ d_bf16, ridge) if bool((d_bf16 != 0.0).any()) else 0.0
            del d_bf16, denom
            cur_basis = build_preconditioner(prob, merge)
            denom = cur_basis[0][:, None] * cur_basis[2][None, :] + ridge
            r = downhill_direction(prob, merge, change, ridge, live_cache=cache_res)
            cache_res = None
            z = closed_with_denom(cur_basis, cur_basis[1].T @ r @ cur_basis[3], denom)
            direction, rz, fresh, restarts = z, float((r * z).double().sum()), True, restarts + 1
            continue
        if installed is not None:
            d_bf16 = installed - (w + change)
            q_round = directional_curvature(prob, merge, d_bf16, x @ d_bf16, ridge)
            del d_bf16
        r_new = downhill_direction(prob, merge, change, ridge, live_cache=trial_cache)
        trial_cache = None
        z_new = closed_with_denom(cur_basis, cur_basis[1].T @ r_new @ cur_basis[3], denom)
        num_beta, rz_new = _sync_scalars([
            (r_new * (z_new - z)).double().sum(),
            (r_new * z_new).double().sum(),
        ])
        beta = max(0.0, num_beta / max(rz, 1e-30))
        r, z, rz = r_new, z_new, rz_new
        direction, fresh = z + beta * direction, beta == 0.0

    return change, dict(
        steps=steps,
        shortened=shortened,
        restarts=restarts,
        ended=ended,
        grad_ratio=float(r.norm()) / g0 if g0 > 0.0 else 0.0,
        final_objective=left,
        bf16_rounding_energy=q_round if installed is not None else None,
        installed_changed=int((installed != w).sum()) if installed is not None else None,
    )


@torch.no_grad()
def solve_matrix_bf16(
    folds: list[dict[str, Any]],
    full_prob: dict[str, Any],
    w: torch.Tensor,
    g: torch.Tensor,
    *, solver: str = SOLVER,
) -> tuple[torch.Tensor, bool, dict[str, Any]]:
    """Select ridge by 2-fold held-out native BF16 CV, then fit on full_prob & check strict write gate.

    Returns (realized_bf16_w, written, record). Leaving W unchanged competes at every step.
    """
    if solver not in (SOLVER, 'io-influence-solver/1'):
        raise ValueError(f'unknown solver {solver!r}')
    legacy = solver == 'io-influence-solver/1'
    fold_merges = [MergeIO(f['y0'], f['h'], g) for f in folds]
    base_f = [eval_detailed(f, fm) for f, fm in zip(folds, fold_merges)]
    nothing = base_f[0]['data_loss'] + base_f[1]['data_loss']
    base_w_perp = base_f[0]['loss_w_perp'] + base_f[1]['loss_w_perp']
    base_w_para = base_f[0]['loss_w_para'] + base_f[1]['loss_w_para']

    full_before = eval_detailed(full_prob, MergeIO(full_prob['y0'], full_prob['h'], g))

    if nothing <= 0.0:
        return w, False, dict(
            solver=solver,
            selected='no_change_zero_ask',
            written=False,
            ridge_exp=None,
            held_total_ratio=1.0,
            full_before=full_before,
            full_after=full_before,
            candidates_evaluated=0,
        )

    if any(
        f.get('objective_mode') == 'localized'
        and (not f.get('localized_stay_terms', True))
        and (len(f['act_rows']) == 0 or (f['w_perp'] <= 0.0 and f['w_para'] <= 0.0))
        for f in folds
    ):
        return w, False, dict(
            solver=solver,
            selected='no_change_zero_support_fold',
            written=False,
            ridge_exp=None,
            held_total_ratio=1.0,
            full_before=full_before,
            full_after=full_before,
            candidates_evaluated=0,
        )

    fold_bases = [build_preconditioner(f, fm) for f, fm in zip(folds, fold_merges)]
    # Ridge scale from the stiffer of the two folds: a ridge scaled to fold 0 alone left fold 1
    # under-regularized whenever its largest eigenvalue exceeded the first.
    top = max(float(fb[0].max() * fb[2].max()) for fb in (fold_bases[:1] if legacy else fold_bases))
    if not (math.isfinite(top) and top > 0.0):
        return w, False, dict(
            solver=solver,
            selected='no_change_zero_spectrum',
            written=False,
            ridge_exp=None,
            held_total_ratio=1.0,
            full_before=full_before,
            full_after=full_before,
            candidates_evaluated=0,
        )

    fold_zero_states = [_build_zero_state(f, fm) for f, fm in zip(folds, fold_merges)]
    w_norm = float(w.norm())
    limit = float(RIDGE_EXP_LIMIT)
    tried: dict[float, dict[str, Any]] = {}

    def eval_k(k_exp: float) -> float:
        if k_exp not in tried:
            ridge = top * (2.0 ** -k_exp)
            near_changes: list[torch.Tensor | None] = [None, None]
            if tried:
                near_k = min(tried, key=lambda o: abs(o - k_exp))
                near_changes = [c.to(w.device) for c in tried[near_k]['changes']]
            held_total = 0.0
            plain_total = 0.0
            held_w_perp = 0.0
            held_w_para = 0.0
            held_s_total = 0.0
            corr_drifts, corr_mean_drifts, rem_rms_list = [], [], []
            changes_cpu, deltas = [], []
            for fi in (0, 1):
                ch, _ = refine_io(
                    folds[fi], g, ridge, fold_bases[fi],
                    start=near_changes[fi], zero_state=fold_zero_states[fi], w=None if legacy else w,
                )
                w_plain = w + ch
                realized = rounded_bf16_exact(w_plain)
                delta = realized - w
                other = folds[1 - fi]
                # Direct `other['x'] @ realized` avoids `realized - w` subtraction rounding (tube.py:361);
                # unrounded `plain_total` measures BF16 rounding uncertainty (Paper 3 §5.5 / ladder.py:436,442).
                det = eval_detailed(other, MergeIO(other['x'] @ realized, other['h'], g))
                plain_total += eval_fast(other, MergeIO(other['x'] @ w_plain, other['h'], g), 0.0, 0.0)
                held_total += det['data_loss']
                held_w_perp += det['loss_w_perp']
                held_w_para += det['loss_w_para']
                held_s_total += (
                    det['loss_s_perp'] + det['loss_s_para']
                    + det.get('loss_c_mean_perp', 0.0) + det.get('loss_c_mean_para', 0.0)
                    + det.get('loss_c_indiv_perp', 0.0) + det.get('loss_c_indiv_para', 0.0)
                )
                corr_drifts.append(det['corr_turn_drift_rms'])
                corr_mean_drifts.append(det['corr_mean_turn_drift_rms'])
                rem_rms_list.append(det['wrong_turn_rem_rms'])
                changes_cpu.append(ch.cpu())
                deltas.append(delta)
                del ch, w_plain, realized
            norms = [float(d.norm()) for d in deltas]
            h_agree = float((deltas[0] * deltas[1]).double().sum() / (norms[0] * norms[1])) if min(norms) > 0.0 else 0.0
            denom = max(nothing, 1e-18)
            tried[k_exp] = dict(
                changes=changes_cpu,
                ridge=ridge,
                ratio=held_total / denom,
                plain_ratio=plain_total / denom,
                rounding=abs(held_total - plain_total) / denom,
                held_turn_left=held_w_perp / max(base_w_perp, 1e-18) if base_w_perp > 0.0 else 1.0,
                held_gain_left=held_w_para / max(base_w_para, 1e-18) if base_w_para > 0.0 else 1.0,
                held_stay_cost=held_s_total / denom,
                dw_over_w=float(np.mean(norms)) / max(w_norm, 1e-12),
                halves_agree=h_agree,
                cv_corr_drift_rms=float(np.mean(corr_drifts)),
                cv_corr_mean_drift_rms=float(np.mean(corr_mean_drifts)),
                cv_wrong_rem_rms=float(np.mean(rem_rms_list)),
                unchanged=finite_max('fold change norm', *norms) == 0.0,
            )
            del near_changes, deltas
        return tried[k_exp]['ratio']

    # Paper 3 §5.5 BF16-rounding-aware ridge search in powers of 4 (step 2.0), bounded by
    # IEEE float32 epsilon limit (`RIDGE_EXP_LIMIT=23`):
    #   - Always explore weaker ridge k > 0 (2, 4, ..., limit): on wide FFN matrices (e.g. 20f,
    #     d_in = 12,288), top Kronecker eigenmodes (k = 0..14) can carry non-generalizing shared
    #     background variance (ratio > 1.0) while the generalizing multi-rank capability subspace
    #     enters at weaker ridge (k = 16..22). Never let `eval_k(-2.0) < r0` (which is tautological
    #     whenever r0 > 1.0 as dW -> 0) skip `k > 0`, and never abort `k > 0` before a genuine
    #     below-1.0 basin (`_genuinely_improved`) has been entered.
    #   - Once inside a genuine below-1.0 basin, stop walking weaker when loss climbs clearly above
    #     best_ratio + max(rounding_next, best_rounding).
    #   - Also explore stronger ridge k < 0 (-2, -4, ...) if `k > 0` found no genuine below-1.0
    #     basin or if `best_pos_k == 0.0`, whenever `eval_k(-2.0) < r0`.
    def _genuinely_improved(rec: dict[str, Any]) -> bool:
        return (not rec['unchanged']) and ((1.0 - rec['ratio']) > rec['rounding']) and (rec['plain_ratio'] < 1.0)

    r0 = eval_k(0.0)
    k_cur = 0.0
    best_pos_k = 0.0
    while k_cur < limit:
        k_next = min(limit, k_cur + 2.0)
        if k_next == k_cur:
            break
        r_next = eval_k(k_next)
        rec_cur = tried[k_cur]
        rec_next = tried[k_next]
        if r_next < tried[best_pos_k]['ratio']:
            best_pos_k = k_next
        rec_best = tried[best_pos_k]
        if _genuinely_improved(rec_best):
            tol = max(rec_next['rounding'], rec_best['rounding'])
            if r_next >= rec_cur['ratio'] and r_next > rec_best['ratio'] + tol:
                break
        k_cur = k_next

    if (not _genuinely_improved(tried[best_pos_k])) or (best_pos_k == 0.0):
        if eval_k(-2.0) < r0:
            k_cur = -2.0
            while abs(k_cur) < limit and not tried[k_cur]['unchanged']:
                k_next = max(-limit, k_cur - 2.0)
                if k_next == k_cur or not (eval_k(k_next) < eval_k(k_cur)):
                    break
                k_cur = k_next

    best_k = min(tried, key=lambda v: tried[v]['ratio'])
    for off in (-1.0, 1.0):
        cand = best_k + off
        if abs(cand) <= limit:
            eval_k(cand)
    best_k = min(tried, key=lambda v: tried[v]['ratio'])
    for off in (-0.5, 0.5):
        cand = best_k + off
        if abs(cand) <= limit:
            eval_k(cand)
    best_k = min(tried, key=lambda v: tried[v]['ratio'])
    best = tried[best_k]

    # Every ridge tried, in ridge order, as plain scalars (the record and the observer read these).
    candidates = [
        dict(ridge_exp=float(k), ridge=float(rec['ridge']),
             held_total_ratio=float(rec['ratio']), held_plain_ratio=float(rec['plain_ratio']),
             held_rounding=float(rec['rounding']), held_turn_left=float(rec['held_turn_left']),
             held_gain_left=float(rec['held_gain_left']), dw_over_w=float(rec['dw_over_w']),
             halves_agree=float(rec['halves_agree']), unchanged=bool(rec['unchanged']))
        for k, rec in sorted(tried.items())
    ]
    del fold_bases, fold_merges, fold_zero_states
    if not (best['ratio'] < 1.0 and best['plain_ratio'] < 1.0 and not best['unchanged']):
        return w, False, dict(
            solver=solver,
            selected='no_change_held_out_not_improved',
            written=False,
            ridge_exp=float(best_k),
            ridge=float(best['ridge']),
            held_total_ratio=float(best['ratio']),
            held_plain_ratio=float(best['plain_ratio']),
            held_rounding=float(best['rounding']),
            halves_agree_cos=float(best['halves_agree']),
            candidates_evaluated=len(tried),
            candidates=candidates,
            full_before=full_before,
            full_after=full_before,
        )

    # Final fit on full fitting set at held-out ridge, warm-started from mean of the two fold changes
    full_merge = MergeIO(full_prob['y0'], full_prob['h'], g)
    full_basis = build_preconditioner(full_prob, full_merge)
    full_zero_state = _build_zero_state(full_prob, full_merge)
    warm = ((best['changes'][0] + best['changes'][1]) * 0.5).to(w.device)
    final_change, fit_status = refine_io(
        full_prob, g, best['ridge'], full_basis, start=warm, zero_state=full_zero_state, w=None if legacy else w,
    )
    del full_basis, full_zero_state, full_merge, warm
    realized = rounded_bf16_exact(w + final_change)
    delta = realized - w
    full_after = eval_detailed(full_prob, MergeIO(full_prob['x'] @ realized, full_prob['h'], g))

    written = bool((realized != w).any()) and (full_after['data_loss'] < full_before['data_loss'])
    if not written:
        realized = w
        full_after = full_before
        delta_norm = 0.0
        dw_stable_rank = 0.0
    else:
        delta_norm = float(delta.norm())
        gram_dw = delta.double().T @ delta.double()
        gram_dw = (gram_dw + gram_dw.T) * 0.5
        eigs = torch.linalg.eigvalsh(gram_dw).clamp_min(0.0)
        dw_stable_rank = float(eigs.sum() / eigs.max().clamp_min(1e-30))

    record = dict(
        solver=solver,
        selected='accepted_bf16' if written else 'rejected_full_bf16_gate',
        written=bool(written),
        ridge=float(best['ridge']),
        ridge_exp=float(best_k),
        held_total_ratio=float(best['ratio']),
        held_plain_ratio=float(best['plain_ratio']),
        held_rounding=float(best['rounding']),
        held_turn_closed_pct=(1.0 - float(best['held_turn_left'])) * 100.0,
        held_gain_closed_pct=(1.0 - float(best['held_gain_left'])) * 100.0,
        halves_agree_cos=float(best['halves_agree']),
        cv_corr_drift_rms=float(best['cv_corr_drift_rms']),
        cv_corr_mean_drift_rms=float(best['cv_corr_mean_drift_rms']),
        cv_wrong_rem_rms=float(best['cv_wrong_rem_rms']),
        dw_over_w_pct=(delta_norm / max(w_norm, 1e-12)) * 100.0,
        dw_stable_rank=round(dw_stable_rank, 4),
        intended_dw_over_w_pct=(float(final_change.norm()) / max(w_norm, 1e-12)) * 100.0,
        changed_values=int(torch.count_nonzero(realized != w).item()),
        candidates_evaluated=len(tried),
        candidates=candidates,
        fit_status=fit_status,
        full_before=full_before,
        full_after=full_after,
    )
    return realized, written, record
