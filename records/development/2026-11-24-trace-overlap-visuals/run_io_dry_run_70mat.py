"""Read-only 70-matrix per-matrix Eq. 6-8 Input->Output Influence dry run (ZERO tokens, ZERO DTW, ZERO model writes).

Fast exact GPU implementation (incremental `y_cur + step * y_dir` avoids redundant `x @ W` matmuls,
native GPU BF16 rounding, precomputed per-fold Kronecker preconditioner, coarse-to-fine 2-fold
held-out BF16 ridge search). Same exact math as 3rd PDF Eqs. 4-8 extended to complete I/O influence
(orthogonal turn A^perp + radial log-gain A^para).

Writes ONLY `records/development/2026-11-24-trace-overlap-visuals/dry_run_70mat.json`.
Never writes or modifies any GGUF model or declared run directory.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.native_records.native_trace import checkpoint_values
from pipeline.overlap.sent_overlap import matrices
from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit.a2 import NORM_EPSILON
from pipeline.weight_edit.ladder import (
    CORRESPONDENCE,
    DEVICE,
    INPUTS,
    TENSORS,
    closed,
    gram,
    output_action,
    stored,
    weights_of,
)


def load_rows_or_reconstruct_ffn(members, index, tensors, layer: int, kind: str) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Load exact `(x, h)` from input-overlap, or reconstruct missing FFN `x` from exact recorded `state-feedforward-L`."""
    ans_x_path = INPUTS / f'x-{kind}-{layer}.f32'
    if ans_x_path.exists():
        x_np, h_np = stored(members, index, layer, kind)
        return (
            torch.from_numpy(np.ascontiguousarray(x_np)).to(DEVICE),
            torch.from_numpy(np.ascontiguousarray(h_np)).to(DEVICE),
            False,
        )
    if kind != 'feedforward':
        raise FileNotFoundError(f'Missing non-FFN input file: {ans_x_path}')
    # All 10 missing files are answer-step FFN inputs where `state-feedforward-L` + `question-{x,state}-feedforward-L` exist!
    steps_n = sum(m['steps'] for m in members)
    q_n = sum(m['question'] for m in members)
    width = index['width'][f'{kind}-{layer}']
    h_ans_np = np.memmap(INPUTS / f'state-feedforward-{layer}.f32', dtype='<f4', mode='r').reshape(-1, 1536)
    h_q_np = np.memmap(INPUTS / f'question-state-feedforward-{layer}.f32', dtype='<f4', mode='r').reshape(-1, 1536)
    x_q_np = np.memmap(INPUTS / f'question-x-feedforward-{layer}.f32', dtype='<f4', mode='r').reshape(-1, width)
    if h_ans_np.shape[0] != steps_n or h_q_np.shape[0] != q_n or x_q_np.shape[0] != q_n:
        raise ValueError(f'Row count mismatch reconstructing FFN layer {layer}')

    def load_w(name: str, mat: bool) -> torch.Tensor:
        b = tensors[name]
        arr = checkpoint_values(ORIGINAL_MODEL, b)
        arr = arr.reshape(b['shape'][:2], order='F') if mat else arr.ravel()
        return torch.from_numpy(arr.astype('f4').copy()).to(DEVICE)

    fn = load_w(f'blk.{layer}.ffn_norm.weight', mat=False)
    wg = load_w(f'blk.{layer}.ffn_gate.weight', mat=True)
    wu = load_w(f'blk.{layer}.ffn_up.weight', mat=True)

    h_ans = torch.from_numpy(np.ascontiguousarray(h_ans_np)).to(DEVICE)
    # Compute GeGLU in chunks to keep peak VRAM tiny
    x_ans = torch.empty((steps_n, width), device=DEVICE, dtype=torch.float32)
    for start in range(0, steps_n, 4096):
        hc = h_ans[start:start + 4096]
        hn = hc / torch.sqrt((hc * hc).mean(1, keepdim=True) + NORM_EPSILON) * fn
        x_ans[start:start + 4096] = F.gelu(hn @ wg, approximate='tanh') * (hn @ wu)
    del fn, wg, wu
    h_q = torch.from_numpy(np.ascontiguousarray(h_q_np)).to(DEVICE)
    x_q = torch.from_numpy(np.ascontiguousarray(x_q_np)).to(DEVICE)
    return torch.cat([x_ans, x_q], dim=0), torch.cat([h_ans, h_q], dim=0), True

OUT = Path(__file__).resolve().parent / 'dry_run_70mat.json'


def rounded_bf16_gpu(w: torch.Tensor) -> torch.Tensor:
    """Exact IEEE round-to-nearest-even BF16 on GPU (matches ggml_fp32_to_bf16 for normal values)."""
    return w.to(torch.bfloat16).to(torch.float32)


class MergeIO:
    """Exact post-merge unit state d = m/||m|| AND radial log-norm log(||m||) from y = x @ W."""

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
        d = (dy - self.sent * (self.sent * dy).sum(1, keepdim=True) / self.width) / self.rms
        d = self.g * d
        proj = (self.to * d).sum(1, keepdim=True)
        return (d - self.to * proj) / self.size, (proj / self.size)[:, 0]

    def adjoint_both(self, v_perp: torch.Tensor, v_para: torch.Tensor) -> torch.Tensor:
        u = (v_perp - self.to * (self.to * v_perp).sum(1, keepdim=True) + v_para[:, None] * self.to) / self.size
        u = self.g * u
        return (u - self.sent * (self.sent * u).sum(1, keepdim=True) / self.width) / self.rms


def build_preconditioner(x: torch.Tensor, merge: MergeIO, row_weight: torch.Tensor):
    w_scale = row_weight[:, None] * (merge.ratio ** 2)
    inputs = gram(x, w_scale)
    inputs = (inputs + inputs.T) * 0.5
    values, vectors = torch.linalg.eigh(inputs)
    del inputs
    out_w = w_scale * (x * x).sum(1, keepdim=True)
    out_values, out_vectors = torch.linalg.eigh(output_action(merge, out_w))
    return values.clamp(min=0), vectors, out_values.clamp(min=0), out_vectors


def make_fold_data(
    x_all: torch.Tensor,
    h_all: torch.Tensor,
    y0_all: torch.Tensor,
    d0_all: torch.Tensor,
    l0_all: torch.Tensor,
    answer_of: np.ndarray,
    is_answer_step: np.ndarray,
    correct_member: np.ndarray,
    member_mask: np.ndarray,
    target_turn_shift: torch.Tensor,
    target_gain_shift: float,
    w_perp: float,
    w_para: float,
    stay_w_perp: float,
    stay_w_para: float,
):
    row_sel = member_mask[answer_of]
    idx = torch.from_numpy(np.flatnonzero(row_sel)).to(DEVICE)
    x = x_all[idx]
    h = h_all[idx]
    y0 = y0_all[idx]
    d0 = d0_all[idx]
    l0 = l0_all[idx]

    sub_ans = answer_of[row_sel]
    sub_is_step = is_answer_step[row_sel]
    sub_wrong_step = (~correct_member[sub_ans]) & sub_is_step
    sub_stay = ~sub_wrong_step

    wrong_members = np.flatnonzero(member_mask & (~correct_member))
    m_to_local = np.full(len(correct_member), -1, dtype=np.int64)
    m_to_local[wrong_members] = np.arange(len(wrong_members))

    w_rows = torch.from_numpy(np.flatnonzero(sub_wrong_step)).to(DEVICE)
    w_gid = torch.from_numpy(m_to_local[sub_ans[sub_wrong_step]]).to(DEVICE)
    n_wrong = len(wrong_members)
    w_counts = torch.bincount(w_gid, minlength=n_wrong).float().clamp_min(1.0)
    w_inv_counts = (1.0 / w_counts)[w_gid]

    stay_rows = torch.from_numpy(np.flatnonzero(sub_stay)).to(DEVICE)
    corr_step_rows = torch.from_numpy(np.flatnonzero(correct_member[sub_ans] & sub_is_step)).to(DEVICE)

    row_w = torch.zeros(len(idx), device=DEVICE, dtype=torch.float32)
    if len(w_rows) > 0:
        row_w[w_rows] = (w_perp / max(n_wrong, 1)) * w_inv_counts
    if len(stay_rows) > 0:
        row_w[stay_rows] = stay_w_perp / max(len(stay_rows), 1)

    return dict(
        x=x, h=h, y0=y0, d0=d0, l0=l0,
        w_rows=w_rows, w_gid=w_gid, n_wrong=n_wrong, w_inv_counts=w_inv_counts,
        stay_rows=stay_rows, corr_step_rows=corr_step_rows,
        target_turn=target_turn_shift, target_gain=float(target_gain_shift),
        w_perp=float(w_perp), w_para=float(w_para),
        stay_w_perp=float(stay_w_perp), stay_w_para=float(stay_w_para),
        row_w=row_w,
    )


def eval_fast(fd: dict, merge: MergeIO, change_sq: float, ridge: float) -> float:
    """Fast scalar objective evaluation inside CG inner loop."""
    n_w = max(fd['n_wrong'], 1)
    n_s = max(len(fd['stay_rows']), 1)
    w_rows, w_gid, inv_c = fd['w_rows'], fd['w_gid'], fd['w_inv_counts']
    dd_w = merge.to[w_rows] - fd['d0'][w_rows]
    dl_w = merge.log_size[w_rows] - fd['l0'][w_rows]
    mean_dd = torch.zeros((n_w, dd_w.shape[1]), device=DEVICE, dtype=torch.float32)
    mean_dd.index_add_(0, w_gid, dd_w * inv_c[:, None])
    mean_dl = torch.zeros(n_w, device=DEVICE, dtype=torch.float32)
    mean_dl.index_add_(0, w_gid, dl_w * inv_c)
    res_perp = mean_dd - fd['target_turn'][None, :]
    res_para = mean_dl - fd['target_gain']
    sr = fd['stay_rows']
    s_dd = merge.to[sr] - fd['d0'][sr]
    s_dl = merge.log_size[sr] - fd['l0'][sr]
    return (
        fd['w_perp'] * float((res_perp * res_perp).sum().double() / n_w)
        + fd['w_para'] * float((res_para * res_para).sum().double() / n_w)
        + fd['stay_w_perp'] * float((s_dd * s_dd).sum().double() / n_s)
        + fd['stay_w_para'] * float((s_dl * s_dl).sum().double() / n_s)
        + ridge * change_sq
    )


def eval_detailed(fd: dict, merge: MergeIO) -> dict:
    """Detailed held-out diagnostics (called once per BF16 fold evaluation)."""
    n_w = max(fd['n_wrong'], 1)
    n_s = max(len(fd['stay_rows']), 1)
    w_rows, w_gid, inv_c = fd['w_rows'], fd['w_gid'], fd['w_inv_counts']
    dd_w = merge.to[w_rows] - fd['d0'][w_rows]
    dl_w = merge.log_size[w_rows] - fd['l0'][w_rows]
    mean_dd = torch.zeros((n_w, dd_w.shape[1]), device=DEVICE, dtype=torch.float32)
    mean_dd.index_add_(0, w_gid, dd_w * inv_c[:, None])
    mean_dl = torch.zeros(n_w, device=DEVICE, dtype=torch.float32)
    mean_dl.index_add_(0, w_gid, dl_w * inv_c)
    res_perp = mean_dd - fd['target_turn'][None, :]
    res_para = mean_dl - fd['target_gain']
    loss_w_perp = fd['w_perp'] * float((res_perp * res_perp).sum().double() / n_w)
    loss_w_para = fd['w_para'] * float((res_para * res_para).sum().double() / n_w)

    sr = fd['stay_rows']
    s_dd = merge.to[sr] - fd['d0'][sr]
    s_dl = merge.log_size[sr] - fd['l0'][sr]
    loss_s_perp = fd['stay_w_perp'] * float((s_dd * s_dd).sum().double() / n_s)
    loss_s_para = fd['stay_w_para'] * float((s_dl * s_dl).sum().double() / n_s)

    c_rows = fd['corr_step_rows']
    c_dd = merge.to[c_rows] - fd['d0'][c_rows]
    c_dl = merge.log_size[c_rows] - fd['l0'][c_rows]
    return dict(
        data_loss=loss_w_perp + loss_w_para + loss_s_perp + loss_s_para,
        loss_w_perp=loss_w_perp, loss_w_para=loss_w_para,
        loss_s_perp=loss_s_perp, loss_s_para=loss_s_para,
        corr_turn_rms=float(torch.sqrt((c_dd * c_dd).sum(1).double().mean())) if len(c_rows) else 0.0,
        corr_gain_rms=float(torch.sqrt((c_dl * c_dl).double().mean())) if len(c_rows) else 0.0,
        wrong_turn_moved_rms=float(torch.sqrt((mean_dd * mean_dd).sum(1).double().mean())),
        wrong_turn_rem_rms=float(torch.sqrt((res_perp * res_perp).sum(1).double().mean())),
        wrong_gain_moved=float(mean_dl.double().mean()),
    )


def refine_io(fd: dict, g: torch.Tensor, ridge: float, basis,
              start: torch.Tensor | None = None, max_steps: int = 16) -> torch.Tensor:
    """Fast exact nonlinear preconditioned CG using incremental `y_cur + step * y_dir`."""
    x, h, y0 = fd['x'], fd['h'], fd['y0']
    n_w = max(fd['n_wrong'], 1)
    n_s = max(len(fd['stay_rows']), 1)
    w_rows, w_gid, inv_c = fd['w_rows'], fd['w_gid'], fd['w_inv_counts']
    sr = fd['stay_rows']
    n_rows = x.shape[0]
    w_shape = (x.shape[1], y0.shape[1])

    def downhill(merge: MergeIO, change: torch.Tensor) -> torch.Tensor:
        dd_w = merge.to[w_rows] - fd['d0'][w_rows]
        dl_w = merge.log_size[w_rows] - fd['l0'][w_rows]
        mean_dd = torch.zeros((n_w, dd_w.shape[1]), device=DEVICE, dtype=torch.float32)
        mean_dd.index_add_(0, w_gid, dd_w * inv_c[:, None])
        mean_dl = torch.zeros(n_w, device=DEVICE, dtype=torch.float32)
        mean_dl.index_add_(0, w_gid, dl_w * inv_c)
        res_perp = mean_dd - fd['target_turn'][None, :]
        res_para = mean_dl - fd['target_gain']

        v_perp = torch.zeros((n_rows, dd_w.shape[1]), device=DEVICE, dtype=torch.float32)
        v_para = torch.zeros(n_rows, device=DEVICE, dtype=torch.float32)
        v_perp[w_rows] = -(fd['w_perp'] / n_w) * res_perp[w_gid] * inv_c[:, None]
        v_para[w_rows] = -(fd['w_para'] / n_w) * res_para[w_gid] * inv_c
        v_perp[sr] = -(fd['stay_w_perp'] / n_s) * (merge.to[sr] - fd['d0'][sr])
        v_para[sr] = -(fd['stay_w_para'] / n_s) * (merge.log_size[sr] - fd['l0'][sr])
        return x.T @ merge.adjoint_both(v_perp, v_para) - ridge * change

    change = torch.zeros(w_shape, device=DEVICE, dtype=torch.float32)
    y_cur = y0
    merge = MergeIO(y_cur, h, g)
    left = eval_fast(fd, merge, 0.0, ridge)
    g0 = float(downhill(merge, change).norm())

    if start is not None:
        y_st = y0 + x @ start
        m_st = MergeIO(y_st, h, g)
        v_st = eval_fast(fd, m_st, float((start * start).sum().double()), ridge)
        if v_st < left:
            change, y_cur, merge, left = start.clone(), y_st, m_st, v_st

    r = downhill(merge, change)
    z = closed(basis, basis[1].T @ r @ basis[3], ridge)
    direction, rz, fresh = z, float((r * z).sum()), True

    for _ in range(max_steps):
        if not (np.isfinite(rz) and rz > 0):
            break
        along = float((r * direction).sum())
        if along <= 0:
            break
        # Compute y_dir = x @ direction ONCE — reused by both curvature AND line search!
        y_dir = x @ direction
        dd, dl = merge.forward_both(y_dir)
        mean_dd = torch.zeros((n_w, dd.shape[1]), device=DEVICE, dtype=torch.float32)
        mean_dd.index_add_(0, w_gid, dd[w_rows] * inv_c[:, None])
        mean_dl = torch.zeros(n_w, device=DEVICE, dtype=torch.float32)
        mean_dl.index_add_(0, w_gid, dl[w_rows] * inv_c)
        dir_sq = float((direction * direction).sum().double())
        curve = (
            fd['w_perp'] * float((mean_dd * mean_dd).sum().double() / n_w)
            + fd['w_para'] * float((mean_dl * mean_dl).sum().double() / n_w)
            + fd['stay_w_perp'] * float((dd[sr] * dd[sr]).sum().double() / n_s)
            + fd['stay_w_para'] * float((dl[sr] * dl[sr]).sum().double() / n_s)
            + ridge * dir_sq
        )
        step = along / curve if np.isfinite(curve) and curve > 0 else 0.0
        ch_sq = float((change * change).sum().double())
        ch_dot = float((change * direction).sum().double())
        trial, y_trial, value = merge, y_cur, left
        if step > 0:
            for _halve in range(10):
                y_try = y_cur + step * y_dir
                m_try = MergeIO(y_try, h, g)
                v_try = eval_fast(fd, m_try, ch_sq + 2.0 * step * ch_dot + step * step * dir_sq, ridge)
                if v_try < left:
                    trial, y_trial, value = m_try, y_try, v_try
                    break
                step *= 0.5
        if not value < left:
            if fresh:
                break
            z = closed(basis, basis[1].T @ r @ basis[3], ridge)
            direction, rz, fresh = z, float((r * z).sum()), True
            continue
        change = change + step * direction
        y_cur, merge, left = y_trial, trial, value
        r_new = downhill(merge, change)
        if g0 > 0 and float(r_new.norm()) / g0 < 2e-3:
            break
        z_new = closed(basis, basis[1].T @ r_new @ basis[3], ridge)
        beta = max(0.0, float((r_new * (z_new - z)).sum()) / max(rz, 1e-30))
        r, z, rz = r_new, z_new, float((r_new * z_new).sum())
        direction, fresh = z + beta * direction, beta == 0
    return change


def save_summary(results: list[dict], t_start: float, done: bool = False) -> dict:
    acc = [r for r in results if r['accepted']]
    summary = dict(
        format='io-influence-70mat-dry-run/1',
        read_only=True,
        done=bool(done),
        elapsed_seconds=round(time.monotonic() - t_start, 1),
        accepted_matrices=len(acc),
        completed_matrices=len(results),
        total_matrices=70,
        median_dw_over_w_pct=round(float(np.median([r['dw_over_w_pct'] for r in acc] or [0.0])), 4),
        max_dw_over_w_pct=round(float(max((r['dw_over_w_pct'] for r in results), default=0.0)), 4),
        median_turn_closed_pct=round(float(np.median([r['held_turn_closed_pct'] for r in acc] or [0.0])), 2),
        median_gain_closed_pct=round(float(np.median([r['held_gain_closed_pct'] for r in acc] or [0.0])), 2),
        median_halves_cos=round(float(np.median([r['halves_agree_cos'] for r in acc] or [0.0])), 4),
        median_unseen_corr_drift=round(float(np.median([r['unseen_corr_turn_rms'] for r in acc] or [0.0])), 5),
        matrices=results,
    )
    tmp = OUT.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(summary, indent=1) + '\n')
    tmp.replace(OUT)
    return summary


@torch.no_grad()
def main() -> None:
    t_start = time.monotonic()
    members = json.loads((CORRESPONDENCE / 'members.json').read_text())['members']
    index = json.loads((INPUTS / 'index.json').read_text())
    tensors = json.loads(TENSORS.read_text())
    for m, a in zip(members, index['answers']):
        m.update(steps=a['steps'], question=a['question_positions'])

    correct_member = np.array([bool(m['correct']) for m in members])
    half = np.zeros(len(members), dtype=bool)
    for grp in (~correct_member, correct_member):
        half[np.flatnonzero(grp)[::2]] = True

    steps_total = sum(m['steps'] for m in members)
    q_total = sum(m['question'] for m in members)
    answer_of = np.concatenate([
        np.repeat(np.arange(len(members)), [m['steps'] for m in members]),
        np.repeat(np.arange(len(members)), [m['question'] for m in members]),
    ])
    is_answer_step = np.zeros(steps_total + q_total, dtype=bool)
    is_answer_step[:steps_total] = True

    ans_step_gid = torch.from_numpy(answer_of[:steps_total]).to(DEVICE)
    ans_counts = torch.bincount(ans_step_gid, minlength=len(members)).float().clamp_min(1.0)
    ans_inv = (1.0 / ans_counts)[ans_step_gid]
    c_idx = np.flatnonzero(correct_member)
    w_idx = np.flatnonzero(~correct_member)

    order = list(matrices(index['layers']))
    results = []
    if OUT.exists():
        prev = json.loads(OUT.read_text())
        if prev.get('format') == 'io-influence-70mat-dry-run/1' and isinstance(prev.get('matrices'), list):
            results = prev['matrices']
    done_pos = {r['position'] for r in results}
    if not results:
        save_summary(results, t_start, done=False)

    for pos, layer, kind in order:
        if pos in done_pos:
            continue
        t0 = time.monotonic()
        mat_name = f'{layer}{"a" if kind == "attention" else "f"}'
        _, w, g = weights_of(tensors, layer, kind)
        x_all, h_all, reconstructed_x = load_rows_or_reconstruct_ffn(members, index, tensors, layer, kind)

        y0_all = x_all @ w
        base = MergeIO(y0_all, h_all, g)
        d0_all = base.to
        l0_all = base.log_size
        h0_unit = h_all / h_all.norm(dim=1, keepdim=True).clamp_min(1e-12)
        h0_log = torch.log(h_all.norm(dim=1).clamp_min(1e-12))

        turn0 = d0_all[:steps_total] - h0_unit[:steps_total]
        lgain0 = l0_all[:steps_total] - h0_log[:steps_total]

        mean_T = torch.zeros((len(members), 1536), device=DEVICE, dtype=torch.float64)
        mean_T.index_add_(0, ans_step_gid, (turn0 * ans_inv[:, None]).double())
        mean_L = torch.zeros(len(members), device=DEVICE, dtype=torch.float64)
        mean_L.index_add_(0, ans_step_gid, (lgain0 * ans_inv).double())

        T_c, T_w = mean_T[c_idx], mean_T[w_idx]
        L_c, L_w = mean_L[c_idx], mean_L[w_idx]

        delta_T = T_c.mean(0) - T_w.mean(0)
        G_T = float((delta_T * delta_T).sum())
        C_T = float(T_c.var(0, unbiased=True).sum() / len(c_idx) + T_w.var(0, unbiased=True).sum() / len(w_idx))
        gc_T = G_T / max(C_T, 1e-18)
        sig_T = max(0.0, 1.0 - C_T / max(G_T, 1e-18)) if G_T > 2.0 * C_T else 0.0

        delta_L = float(L_c.mean() - L_w.mean())
        G_L = delta_L * delta_L
        C_L = float(L_c.var(unbiased=True) / len(c_idx) + L_w.var(unbiased=True) / len(w_idx))
        gc_L = G_L / max(C_L, 1e-18)
        sig_L = max(0.0, 1.0 - C_L / max(G_L, 1e-18)) if G_L > 2.0 * C_L else 0.0

        target_T = (sig_T * delta_T).float()
        target_L = float(sig_L * delta_L)
        w_perp = (1.0 / max(C_T, 1e-12)) if sig_T > 0.0 else 0.0
        w_para = (1.0 / max(C_L, 1e-12)) if sig_L > 0.0 else 0.0
        stay_w_perp = 1.0 / max(C_T, 1e-12)
        stay_w_para = 1.0 / max(C_L, 1e-12)

        fold_args = (x_all, h_all, y0_all, d0_all, l0_all, answer_of, is_answer_step, correct_member)
        f0 = make_fold_data(*fold_args, half, target_T, target_L, w_perp, w_para, stay_w_perp, stay_w_para)
        f1 = make_fold_data(*fold_args, ~half, target_T, target_L, w_perp, w_para, stay_w_perp, stay_w_para)
        folds = [f0, f1]

        base_d0 = eval_detailed(f0, MergeIO(f0['y0'], f0['h'], g))
        base_d1 = eval_detailed(f1, MergeIO(f1['y0'], f1['h'], g))
        nothing = base_d0['data_loss'] + base_d1['data_loss']
        base_w_perp = base_d0['loss_w_perp'] + base_d1['loss_w_perp']
        base_w_para = base_d0['loss_w_para'] + base_d1['loss_w_para']

        fold_bases = [
            build_preconditioner(f0['x'], MergeIO(f0['y0'], f0['h'], g), f0['row_w']),
            build_preconditioner(f1['x'], MergeIO(f1['y0'], f1['h'], g), f1['row_w']),
        ]
        top = float(fold_bases[0][0].max() * fold_bases[0][2].max())
        w_norm = float(w.norm())
        tried = {}

        def eval_k(k_exp: float) -> float:
            if k_exp not in tried:
                ridge = top * (2.0 ** -k_exp)
                near_changes = [None, None]
                if tried:
                    near_k = min(tried, key=lambda o: abs(o - k_exp))
                    near_changes = [c.to(DEVICE) for c in tried[near_k]['changes']]
                held_total = 0.0
                held_w_perp = 0.0
                held_w_para = 0.0
                held_s_total = 0.0
                corr_t_rms, corr_g_rms = [], []
                w_t_moved, w_t_rem, w_g_moved = [], [], []
                changes_cpu, deltas = [], []
                for fi in (0, 1):
                    ch = refine_io(folds[fi], g, ridge, fold_bases[fi], start=near_changes[fi], max_steps=16)
                    realized = rounded_bf16_gpu(w + ch)
                    delta = realized - w
                    other = folds[1 - fi]
                    m_oth = MergeIO(other['y0'] + other['x'] @ delta, other['h'], g)
                    det = eval_detailed(other, m_oth)
                    held_total += det['data_loss']
                    held_w_perp += det['loss_w_perp']
                    held_w_para += det['loss_w_para']
                    held_s_total += det['loss_s_perp'] + det['loss_s_para']
                    corr_t_rms.append(det['corr_turn_rms'])
                    corr_g_rms.append(det['corr_gain_rms'])
                    w_t_moved.append(det['wrong_turn_moved_rms'])
                    w_t_rem.append(det['wrong_turn_rem_rms'])
                    w_g_moved.append(det['wrong_gain_moved'])
                    changes_cpu.append(ch.cpu())
                    deltas.append(delta)
                    del ch, realized, m_oth
                norms = [float(d.norm()) for d in deltas]
                h_agree = float((deltas[0] * deltas[1]).sum() / (norms[0] * norms[1])) if min(norms) > 0 else 0.0
                tried[k_exp] = dict(
                    changes=changes_cpu,
                    ratio=held_total / max(nothing, 1e-18),
                    held_turn_left=held_w_perp / max(base_w_perp, 1e-18) if base_w_perp > 0 else 1.0,
                    held_gain_left=held_w_para / max(base_w_para, 1e-18) if base_w_para > 0 else 1.0,
                    held_stay_cost=held_s_total / max(nothing, 1e-18),
                    dw_over_w=float(np.mean(norms)) / max(w_norm, 1e-12),
                    halves_agree=h_agree,
                    corr_turn_rms=float(np.mean(corr_t_rms)),
                    corr_gain_rms=float(np.mean(corr_g_rms)),
                    wrong_turn_moved_rms=float(np.mean(w_t_moved)),
                    wrong_turn_rem_rms=float(np.mean(w_t_rem)),
                    wrong_gain_moved=float(np.mean(w_g_moved)),
                    unchanged=max(norms) == 0.0,
                )
                del near_changes, deltas
            return tried[k_exp]['ratio']

        best_k = 0.0
        if nothing > 0 and top > 0:
            # Coarse walk in steps of 2.0, then fine ±1.0 around best!
            r0 = eval_k(0.0)
            way = 2.0 if eval_k(2.0) < r0 else (-2.0 if eval_k(-2.0) < r0 else 0.0)
            k_cur = way
            while way != 0.0 and abs(k_cur) < 28:
                if way < 0 and tried[k_cur]['unchanged']:
                    break
                if not eval_k(k_cur + way) < eval_k(k_cur):
                    break
                k_cur += way
            best_k = min(tried, key=lambda v: tried[v]['ratio'])
            for off in (-1.0, 1.0):
                eval_k(best_k + off)
            best_k = min(tried, key=lambda v: tried[v]['ratio'])
            b = tried[best_k]
            accepted = b['ratio'] < 1.0 and not b['unchanged']
        else:
            b = dict(
                ratio=1.0, held_turn_left=1.0, held_gain_left=1.0, held_stay_cost=0.0,
                dw_over_w=0.0, halves_agree=0.0, corr_turn_rms=0.0, corr_gain_rms=0.0,
                wrong_turn_moved_rms=0.0, wrong_turn_rem_rms=float(target_T.norm()),
                wrong_gain_moved=0.0, unchanged=True,
            )
            accepted = False

        ask_T_rms = float(target_T.norm())
        ask_L = float(target_L)
        row = dict(
            position=pos, layer=layer, kind=kind, matrix=mat_name,
            reconstructed_x=bool(reconstructed_x),
            gc_turn=round(gc_T, 3), sig_turn=round(sig_T, 4), ask_turn_rms=round(ask_T_rms, 5),
            gc_gain=round(gc_L, 3), sig_gain=round(sig_L, 4), ask_gain=round(ask_L, 6),
            accepted=bool(accepted),
            ridge_exp=round(float(best_k), 2) if accepted else None,
            held_total_ratio=round(float(b['ratio']), 5) if accepted else 1.0,
            held_turn_closed_pct=round((1.0 - float(b['held_turn_left'])) * 100.0, 2) if accepted else 0.0,
            held_gain_closed_pct=round((1.0 - float(b['held_gain_left'])) * 100.0, 2) if accepted else 0.0,
            held_stay_cost_ratio=round(float(b['held_stay_cost']), 5) if accepted else 0.0,
            dw_over_w_pct=round(float(b['dw_over_w']) * 100.0, 4) if accepted else 0.0,
            halves_agree_cos=round(float(b['halves_agree']), 4) if accepted else 0.0,
            unseen_corr_turn_rms=round(float(b['corr_turn_rms']), 5) if accepted else 0.0,
            unseen_corr_gain_rms=round(float(b['corr_gain_rms']), 6) if accepted else 0.0,
            unseen_wrong_turn_moved_rms=round(float(b['wrong_turn_moved_rms']), 5) if accepted else 0.0,
            unseen_wrong_turn_rem_rms=round(float(b['wrong_turn_rem_rms']), 5) if accepted else round(ask_T_rms, 5),
            unseen_wrong_gain_moved=round(float(b['wrong_gain_moved']), 6) if accepted else 0.0,
            seconds=round(time.monotonic() - t0, 2),
        )
        results.append(row)
        print(
            f"[{pos:2d}/70 {mat_name:>3}] acc={int(accepted)} tot={row['held_total_ratio']:.4f} "
            f"T_cl={row['held_turn_closed_pct']:+5.1f}% G_cl={row['held_gain_closed_pct']:+5.1f}% "
            f"dW/W={row['dw_over_w_pct']:.3f}% hcos={row['halves_agree_cos']:+.3f} "
            f"c_drift={row['unseen_corr_turn_rms']:.5f} ({row['seconds']:.1f}s)",
            flush=True,
        )
        del x_all, h_all, y0_all, w, g, base, d0_all, l0_all, h0_unit, h0_log, f0, f1, folds, fold_bases, tried
        torch.cuda.empty_cache()
        save_summary(results, t_start, done=False)

    summary = save_summary(results, t_start, done=True)
    print(f"\nDONE! Saved {OUT} in {summary['elapsed_seconds']}s — accepted {summary['accepted_matrices']}/70, "
          f"median dW/W={summary['median_dw_over_w_pct']:.3f}%, median T_closed={summary['median_turn_closed_pct']:.1f}%, "
          f"median G_closed={summary['median_gain_closed_pct']:.1f}%, median halves_cos={summary['median_halves_cos']:.3f}", flush=True)


if __name__ == '__main__':
    main()
