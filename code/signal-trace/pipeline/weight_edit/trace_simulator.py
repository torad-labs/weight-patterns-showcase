"""Frozen fast simulator of computational training on a coupled MergeIO residual network.

What it is for: the active solver (`io_influence_path.py`, `objective_mode='unified_revision'`)
and its open-ended revision loop are exercised end to end in under two seconds on a coupled
nonlinear network small enough that every quantity can also be verified against independent
float64 autograd, before a native run is declared.

The network is `len(weights)` MergeIO blocks in series, matching the transformer's per-merge law:

    x_b = r_b / rms(r_b)              (BF16-rounded input rows)
    y_b = x_b @ W_b                   (W_b holds exact BF16 values)
    m_b = r_b + g_b * y_b / rms(y_b)  ->  turn_b = m_b/|m_b| - r_b/|r_b|,  gain_b = log|m_b| - log|r_b|
    r_{b+1} = m_b

so editing `W_1` shifts the arriving residual stream `h = r` and input `x` of every downstream
block. Block 0 is the never-edited control (`0a`).

Geometry (non-axis-aligned, full `(D-1)`-dimensional clean manifold overlap):
  A seeded orthogonal basis `Q` rotates all `D` coordinates so nothing is axis-aligned. Spotless
  right answers, prompts, and intact wrong steps span the entire `(D-1)`-dimensional hyperplane
  orthogonal to a single unit fault direction `u_fault` (carrying shared step patterns, optional
  style directions, and ambient variation across every non-fault direction). Wrong answers have
  nonzero individual answer-to-answer variation (`wrong_answer_noise > 0`) AND carry a component
  along `u_fault` on `fault_steps`, so their inputs `x_w` have high cosine overlap (~0.85+) with
  clean answers rather than living in a disjoint coordinate half. `W*_b` maps `u_fault^perp` to
  `u_fault^perp`, while stock `W_b = W*_b + defect * outer(u_fault, v_out)` on `fault_blocks`
  couples `u_fault` into the shared pattern subspace.

Everything that decides anything is production code: `localize_cohort_steps`, `make_problem`,
`solve_matrix_bf16`, `evaluate_localized_half0_objective_matrix`,
`summarize_localized_trace_blocks`, and `evaluate_wrong_to_correct_trace_stop_signal`.
Zero tokens, zero text, zero pass cap.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import math
import time
from typing import Any

import numpy as np
import torch

from pipeline.observability.instrumentation import IO_INFLUENCE_TARGETS, instrument
from pipeline.weight_edit import io_influence_experiment as experiment
from pipeline.weight_edit import io_influence_path as core
from pipeline.weight_edit.training_state_client import extract_block_trace_snapshot, extract_layer_update_payload

UNIT_OF_OBSERVATION = 'model_revision'


@dataclass(frozen=True)
class Cohort:
    """Incoming residual rows: every answer's steps (answer-major), then every answer's prompt rows."""
    r0: torch.Tensor
    answer_of: np.ndarray
    is_step: np.ndarray
    correct: np.ndarray
    cv_half: np.ndarray
    steps_per_answer: int
    fault_steps: tuple[int, ...]

    @property
    def steps_total(self) -> int:
        return int(self.is_step.sum())

    @property
    def step_counts(self) -> list[int]:
        return [self.steps_per_answer] * len(self.correct)


def block_names(n_blocks: int) -> list[str]:
    return [f'{b}a' for b in range(n_blocks)]


def forward(weights, gains, r0: torch.Tensor, dtype=torch.float32) -> list[dict[str, torch.Tensor]]:
    """Every block's input rows, arriving stream, raw output, and trace `(turn, gain)`."""
    r = r0.to(dtype)
    blocks = []
    for w, g in zip(weights, gains):
        x = r / torch.sqrt((r * r).mean(1, keepdim=True))
        x = core.rounded_bf16_exact(x.float()).to(dtype)
        y = x @ w.to(dtype)
        merge = core.MergeIO(y, r, g.to(dtype))
        r_norm = r.norm(dim=1, keepdim=True)
        blocks.append(dict(x=x, h=r, y0=y, turn=merge.to - r / r_norm,
                           gain=merge.log_size - torch.log(r_norm[:, 0])))
        r = r + g.to(dtype) * merge.sent
    return blocks


@dataclass
class Simulation:
    cohort: Cohort
    weights: list[torch.Tensor]           # current BF16-valued float32 weights, block order
    gains: list[torch.Tensor]
    spotless: list[torch.Tensor]          # defect-free weights (inspection only; never read by solver)
    device: torch.device
    names: list[str] = field(default_factory=list)
    stock_weights: list[torch.Tensor] = field(default_factory=list)

    def __post_init__(self):
        if not self.names:
            self.names = block_names(len(self.weights))
        if not self.stock_weights:
            self.stock_weights = [w.clone() for w in self.weights]


def make_simulation(
    *,
    seed: int = 0,
    width: int = 16,
    n_blocks: int = 5,
    n_correct: int = 6,
    n_wrong: int = 6,
    steps_per_answer: int = 6,
    prompts_per_answer: int = 2,
    fault_blocks: tuple[int, ...] = (1, 3),
    fault_steps: tuple[int, ...] = (2, 3, 4),
    fault_feature: float = 0.20,
    defect: float = 8.0,
    answer_noise: float = 0.15,
    wrong_answer_noise: float = 0.04,
    ambient_noise: float = 0.04,
    size_noise: float = 0.12,
    isometric_pattern: bool = False,
    style_dims: int = 0,
    style_noise: float = 0.0,
    device: str | torch.device = 'cpu',
) -> Simulation:
    """Seeded cohort and coupled MergeIO stock network with realistic overlapping representations.

    In a rotated orthonormal basis `Q` of `R^width`:
      - Basis columns `0 .. pattern_dims-1` carry shared step computation (`W*_b` acts here).
      - Basis columns `pattern_dims .. pattern_dims+style_dims-1` carry unread style variation
        (turning merges at first order while leaving radial gain near zero to produce stiff
        `w_para / w_perp` ratios up to >1,000x).
      - Remaining columns `.. width-2` carry ambient clean/wrong background variation so clean
        inputs span the full `(width - 1)`-dimensional hyperplane `u_fault^perp`.
      - Column `width - 1` is `u_fault`, excited on `fault_steps` of wrong answers alongside the
        shared pattern coordinates (so `cos(x_wrong, x_clean) ~ 0.85+`), with nonzero per-answer
        variation `wrong_answer_noise > 0` across wrong traces.
    """
    dev = torch.device(device)
    gen = torch.Generator(device='cpu').manual_seed(seed)
    half = width // 2
    pattern_dims = half - style_dims
    if pattern_dims < 2 or width - 1 < pattern_dims + style_dims:
        raise ValueError('width and style_dims must leave >= 2 pattern dims and 1 fault dim')
    ambient_dims = (width - 1) - (pattern_dims + style_dims)

    q_raw = torch.randn((width, width), generator=gen, dtype=torch.float64)
    q_orth, r_qr = torch.linalg.qr(q_raw)
    signs = torch.where(torch.diag(r_qr) >= 0, 1.0, -1.0)
    q_orth = q_orth * signs[None, :]
    fault = q_orth[:, -1]

    n_answers = n_correct + n_wrong
    correct = np.array([i % 2 == 0 for i in range(n_answers)], dtype=bool)
    if int(correct.sum()) != n_correct:
        correct = np.array([i < n_correct for i in range(n_answers)], dtype=bool)
    cv_half = np.zeros(n_answers, dtype=bool)
    for group in (np.flatnonzero(correct), np.flatnonzero(~correct)):
        cv_half[group[::2]] = True

    patterns = torch.randn((steps_per_answer + prompts_per_answer, pattern_dims), generator=gen, dtype=torch.float64)

    def make_row(pattern: torch.Tensor, p_noise: float, sz_spread: float, st_noise: float, amb_noise: float) -> torch.Tensor:
        coords = torch.zeros(width, dtype=torch.float64)
        p = pattern + torch.randn(pattern_dims, generator=gen, dtype=torch.float64) * p_noise
        p = p / p.norm().clamp_min(1e-12) * math.sqrt(width)
        coords[:pattern_dims] = p
        if style_dims > 0 and st_noise > 0.0:
            coords[pattern_dims:pattern_dims + style_dims] = (
                torch.randn(style_dims, generator=gen, dtype=torch.float64) * st_noise * math.sqrt(width)
            )
        if ambient_dims > 0 and amb_noise > 0.0:
            s0 = pattern_dims + style_dims
            coords[s0:width - 1] = torch.randn(ambient_dims, generator=gen, dtype=torch.float64) * amb_noise * math.sqrt(width)
        size = max(0.25, 1.0 + sz_spread * float(torch.randn((), generator=gen, dtype=torch.float64)))
        return (q_orth @ coords) * size

    steps_rows, prompt_rows, ans_steps, ans_prompts = [], [], [], []
    for a in range(n_answers):
        is_c = bool(correct[a])
        scale = 1.0 if is_c else (wrong_answer_noise / max(answer_noise, 1e-30))
        for k in range(steps_per_answer):
            v = make_row(
                patterns[k],
                answer_noise if is_c else wrong_answer_noise,
                size_noise * scale,
                style_noise * scale,
                ambient_noise * (1.0 if is_c else max(scale, 0.5)),
            )
            if (not is_c) and (k in fault_steps):
                v = v + fault_feature * math.sqrt(width) * fault
            steps_rows.append(v)
            ans_steps.append(a)
    for a in range(n_answers):
        for q_idx in range(prompts_per_answer):
            prompt_rows.append(make_row(patterns[steps_per_answer + q_idx], answer_noise, size_noise, style_noise, ambient_noise))
            ans_prompts.append(a)

    r0 = torch.stack(steps_rows + prompt_rows).to(dev)
    is_step = np.zeros(len(steps_rows) + len(prompt_rows), dtype=bool)
    is_step[:len(steps_rows)] = True
    cohort = Cohort(
        r0=r0, answer_of=np.array(ans_steps + ans_prompts), is_step=is_step, correct=correct,
        cv_half=cv_half, steps_per_answer=steps_per_answer, fault_steps=tuple(fault_steps),
    )

    q_pat = q_orth[:, :pattern_dims]
    spotless, weights, gains = [], [], []
    for b in range(n_blocks):
        w_pat = torch.randn((pattern_dims, pattern_dims), generator=gen, dtype=torch.float64) / math.sqrt(pattern_dims)
        if isometric_pattern:
            # Quarter-turns have constant output norm and zero radial projection for
            # every pattern direction. Clean gain spread then comes from measured
            # size/background/BF16 variation, while turn spread remains first-order.
            if pattern_dims % 2:
                raise ValueError('a quarter-turn needs an even pattern dimension')
            w_pat.zero_()
            idx = torch.arange(0, pattern_dims, 2)
            w_pat[idx, idx + 1], w_pat[idx + 1, idx] = 1.0, -1.0
        w_star = q_pat @ w_pat @ q_pat.T
        out_local = torch.randn(pattern_dims, generator=gen, dtype=torch.float64)
        out_dir = q_pat @ (out_local / out_local.norm().clamp_min(1e-12))
        w_stock = w_star + (defect * torch.outer(fault, out_dir) if b in fault_blocks else 0.0)
        spotless.append(core.rounded_bf16_exact(w_star.float().to(dev)))
        weights.append(core.rounded_bf16_exact(w_stock.float().to(dev)))
        gain = (torch.ones(width) if isometric_pattern else
                1.0 + 0.05 * torch.randn(width, generator=gen, dtype=torch.float64))
        gains.append(gain.float().to(dev))
    return Simulation(cohort=cohort, weights=weights, gains=gains, spotless=spotless, device=dev)


def localize(sim: Simulation, stock: list[dict[str, torch.Tensor]]):
    """Production localization of the stock cohort, whole and per fold (strictly fold-isolated)."""
    c = sim.cohort
    n_steps = c.steps_total
    t_all = torch.stack([blk['turn'][:n_steps] for blk in stock], dim=1).cpu().numpy()
    counts = c.step_counts
    loc_full = core.localize_cohort_steps(t_all, counts, c.correct, device=sim.device)
    offs = loc_full['offsets']
    folds = []
    for mask in (c.cv_half, ~c.cv_half):
        members = np.flatnonzero(mask)
        t_fold = np.concatenate([t_all[offs[i][0]:offs[i][1]] for i in members], axis=0)
        folds.append(core.localize_cohort_steps(t_fold, [counts[i] for i in members], c.correct[members],
                                                device=sim.device))
    return loc_full, folds


def block_problems(sim: Simulation, b: int, live: list[dict], stock: list[dict], loc_full, loc_folds, *, unshrunk=True):
    """Unified revision problems for block `b`: two fold-isolated folds and the full cohort."""
    c = sim.cohort
    n_steps = c.steps_total
    orig_t, orig_l = stock[b]['turn'], stock[b]['gain']
    target, mean_t, mean_l = core.compute_stock_target(
        b, b, 'attention', orig_t[:n_steps], orig_l[:n_steps], c.answer_of[:n_steps], c.correct,
        exclude_first_merge_turn=(b == 0),
    )
    blk = live[b]
    common = dict(objective_mode='unified_revision', localized_unshrunk_donor=unshrunk, step_scale=1.0)
    args = (blk['x'], blk['h'], blk['y0'], orig_t, orig_l, mean_t, mean_l, c.answer_of, c.is_step, c.correct)
    f0 = core.make_problem(*args, c.cv_half, target, localized_cohort=loc_folds[0], **common)
    f1 = core.make_problem(*args, ~c.cv_half, target, localized_cohort=loc_folds[1], **common)
    full = core.make_problem(*args, np.ones(len(c.correct), dtype=bool), target, localized_cohort=loc_full, **common)
    return [f0, f1], full


def measure_revision(sim: Simulation, stock: list[dict], current: list[dict], loc_full) -> tuple[list[dict], dict]:
    """Production per-block measurement and whole-model summary of one model revision."""
    n_steps = sim.cohort.steps_total
    per_mat = []
    for b, name in enumerate(sim.names):
        m = core.evaluate_localized_half0_objective_matrix(
            stock[b]['turn'].cpu().numpy(), stock[b]['gain'].cpu().numpy(),
            current[b]['turn'].cpu().numpy(), current[b]['gain'].cpu().numpy(),
            n_steps, loc_full,
            answer_of=sim.cohort.answer_of,
            exclude_merge=(b == 0),
            objective_mode='unified_revision', localized_unshrunk_donor=True,
        )
        m['position'], m['matrix'] = b, name
        per_mat.append(m)
    return per_mat, experiment.summarize_localized_trace_blocks(per_mat, loc_full)


def run_revisions(sim: Simulation, *, client=None, recorder=None, log=None) -> dict[str, Any]:
    """Open-ended model-revision loop governed strictly by `evaluate_wrong_to_correct_trace_stop_signal`."""
    if recorder is None:
        return _run_revisions(sim, client, None, log)
    with instrument(recorder, IO_INFLUENCE_TARGETS, modules={'io_influence_path': core, 'io_influence_experiment': experiment}):
        return _run_revisions(sim, client, recorder, log)


def _run_revisions(sim: Simulation, client, recorder, log) -> dict[str, Any]:
    c = sim.cohort
    stock = forward(sim.stock_weights, sim.gains, c.r0)
    loc_full, loc_folds = localize(sim, stock)
    base_mat, base_summary = measure_revision(sim, stock, forward(sim.weights, sim.gains, c.r0), loc_full)
    initial = float(base_summary['mean_distance_to_correct_answer_trace'])
    if client is not None:
        client.post('training_started', dict(stop_signal_name=experiment.CANONICAL_TRACE_STOP_SIGNAL,
                                             unit_of_observation=UNIT_OF_OBSERVATION, blocks=list(sim.names)))
        client.post('baseline_trace_ready', dict(control_0a_max_abs_turn=0.0, control_0a_max_abs_gain=0.0,
                                                 blocks=extract_block_trace_snapshot(base_mat)))
    state = dict(best=initial, best_observed=None, without_closer=0, best_revision=0)
    revisions = []
    revision = 0
    while True:
        revision += 1
        scope = (recorder.span('training.revision', attributes={'training_step': revision})
                 if recorder is not None else nullcontext({}))
        with scope as span:
            record, per_mat = _one_revision(sim, revision, stock, loc_full, loc_folds, initial, state, client)
            if recorder is not None:
                signal = record['stop_signal']
                span.update(matrices_written=record['matrices_written'], changed_values=record['changed_values'],
                            stop_reason=signal['stop_reason'])
                for key in ('distance_to_correct_answer_trace', 'distance_to_original_wrong_trace',
                            'true_distance_closed_fraction'):
                    recorder.metric(f'native.{key}', float(signal[key]), step=revision)
        revisions.append(record)
        if log is not None:
            log(record)
        if client is not None:
            summary, signal = record['summary'], record['stop_signal']
            client.post('step_trace_measured', dict(
                step=revision, matrices_written=record['matrices_written'],
                total_changed_values=record['changed_values'], best_step=state['best_revision'],
                control_0a_max_abs_turn=float(summary['control_0a_max_abs_turn']),
                control_0a_max_abs_gain=float(summary['control_0a_max_abs_gain']),
                stop_signal=signal, blocks=extract_block_trace_snapshot(per_mat),
            ))
        if record['stop_signal']['should_stop']:
            break
    final = revisions[-1]['stop_signal']
    if client is not None:
        client.post('training_finished', dict(best_step=state['best_revision'], stop_reason=final['stop_reason'],
                                              stop_signal=final))
    return dict(initial_distance_to_correct_answer_trace=initial, baseline_summary=base_summary,
                baseline_per_block=base_mat, revisions=revisions, best_revision=state['best_revision'],
                stop_reason=final['stop_reason'])


def _one_revision(sim, revision, stock, loc_full, loc_folds, initial, state, client):
    c = sim.cohort
    started = time.perf_counter()
    written_blocks, changed_values, solves = 0, 0, []
    for b in range(len(sim.weights)):
        live = forward(sim.weights, sim.gains, c.r0)
        folds, full = block_problems(sim, b, live, stock, loc_full, loc_folds)
        t0 = time.perf_counter()
        realized, written, rec = core.solve_matrix_bf16(folds, full, sim.weights[b], sim.gains[b])
        seconds = time.perf_counter() - t0
        if written:
            sim.weights[b] = realized
            written_blocks += 1
            changed_values += int(rec['changed_values'])
        status = rec.get('fit_status') or {}
        solves.append(dict(
            block=sim.names[b], written=bool(written), seconds=seconds,
            ridge_exp=rec.get('ridge_exp'), held_total_ratio=rec.get('held_total_ratio'),
            candidates=rec.get('candidates_evaluated', 0), ended=status.get('ended'),
            bf16_rounding_energy=status.get('bf16_rounding_energy'),
            w_para_over_w_perp=(full['w_para'] / full['w_perp']) if full['w_perp'] > 0 else 0.0,
        ))
        if client is not None:
            client.post('layer_weights_updated', extract_layer_update_payload(revision, dict(
                position=b, layer=b, kind='attention', matrix=sim.names[b], written=bool(written),
                changed_values=int(rec.get('changed_values', 0)), dw_over_w_pct=rec.get('dw_over_w_pct', 0.0),
                dw_stable_rank=rec.get('dw_stable_rank', 0.0), held_total_ratio=rec.get('held_total_ratio', 1.0),
                path_gap_rms=full.get('path_gap_rms', 0.0), seconds=seconds,
            )))
    per_mat, summary = measure_revision(sim, stock, forward(sim.weights, sim.gains, c.r0), loc_full)
    signal = experiment.evaluate_wrong_to_correct_trace_stop_signal(
        step_trace_summary=summary,
        initial_distance_to_correct_answer_trace=initial,
        best_distance_to_correct_answer_trace=state['best'],
        best_observed_distance=state['best_observed'],
        consecutive_steps_without_getting_closer=state['without_closer'],
        matrices_written=written_blocks,
        total_changed_values=changed_values,
        weights_changed=written_blocks > 0,
    )
    dist = float(summary['mean_distance_to_correct_answer_trace'])
    if signal['eligible_progress'] and dist < state['best']:
        state['best'], state['best_revision'] = dist, revision
    state['best_observed'] = signal['best_observed_distance']
    state['without_closer'] = int(signal['consecutive_steps_without_getting_closer'])
    record = dict(revision=revision, seconds=time.perf_counter() - started, matrices_written=written_blocks,
                  changed_values=changed_values, solves=solves, summary=summary, stop_signal=signal,
                  per_block=[dict(matrix=m['matrix'],
                                  distance_to_correct_answer_trace=float(m['distance_to_correct_answer_trace']),
                                  distance_to_original_wrong_trace=float(m['distance_to_original_wrong_trace']),
                                  right_step_rms=float(m['right_step_rms']))
                             for m in per_mat])
    return record, per_mat


# ---------------------------------------------------------------------------------------------
# Independent float64 reference (parity only): the unified revision loss written directly from
# its mathematical definition and differentiated by PyTorch autograd/JVP.
# ---------------------------------------------------------------------------------------------

def reference_targets(prob: dict[str, Any], stock_turn: torch.Tensor, stock_gain: torch.Tensor, loc: dict,
                      member_rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Spotless reference `(T*_r, L*_r)`: Stock + gamma * (matched spotless donor mean - Stock)."""
    t0 = stock_turn[member_rows].double()
    l0 = stock_gain[member_rows].double()
    n_steps = int(loc['steps_total'])
    donors = np.asarray(loc['donor_global_rows'])
    gamma = torch.as_tensor(np.asarray(loc['gamma'], dtype=np.float64), device=t0.device)
    t_ref, l_ref = t0.clone(), l0.clone()
    t_don = torch.stack([t0[:n_steps][torch.as_tensor(donors[:, j], device=t0.device)] for j in range(donors.shape[1])]).mean(0)
    l_don = torch.stack([l0[:n_steps][torch.as_tensor(donors[:, j], device=t0.device)] for j in range(donors.shape[1])]).mean(0)
    if prob['localized_unshrunk_donor']:
        gamma = (gamma > 0).double()
    t_ref[:n_steps] = torch.lerp(t0[:n_steps], t_don, gamma[:, None])
    l_ref[:n_steps] = torch.lerp(l0[:n_steps], l_don, gamma)
    return t_ref, l_ref


def reference_unified_loss(dw: torch.Tensor, prob: dict[str, Any], g: torch.Tensor, t_ref: torch.Tensor,
                           l_ref: torch.Tensor, ridge: float) -> torch.Tensor:
    """`sum_r omega_r (w_perp |T_r - T*_r|^2 + w_para (L_r - L*_r)^2) + ridge |dW|^2` in float64."""
    x, h, y0 = prob['x'].double(), prob['h'].double(), prob['y0'].double()
    y = y0 + x @ dw
    rms = torch.sqrt((y * y).mean(1, keepdim=True) + core.NORM_EPSILON)
    m = h + g.double() * (y / rms)
    size = m.norm(dim=1, keepdim=True)
    h_norm = h.norm(dim=1, keepdim=True)
    turn = m / size - h / h_norm
    gain = torch.log(size[:, 0]) - torch.log(h_norm[:, 0])
    omega = prob['uni_wt'].double()
    e_t = ((turn - t_ref) ** 2).sum(1)
    e_l = (gain - l_ref) ** 2
    return (omega * (prob['w_perp'] * e_t + prob['w_para'] * e_l)).sum() + ridge * (dw * dw).sum()


def reference_residual(dw: torch.Tensor, prob: dict[str, Any], g: torch.Tensor, t_ref: torch.Tensor,
                       l_ref: torch.Tensor) -> torch.Tensor:
    """Weighted residual vector whose squared norm is the data part of `reference_unified_loss`."""
    x, h, y0 = prob['x'].double(), prob['h'].double(), prob['y0'].double()
    y = y0 + x @ dw
    rms = torch.sqrt((y * y).mean(1, keepdim=True) + core.NORM_EPSILON)
    m = h + g.double() * (y / rms)
    size = m.norm(dim=1, keepdim=True)
    h_norm = h.norm(dim=1, keepdim=True)
    omega = prob['uni_wt'].double()
    r_t = (m / size - h / h_norm - t_ref) * torch.sqrt(omega * prob['w_perp'])[:, None]
    r_l = (torch.log(size[:, 0]) - torch.log(h_norm[:, 0]) - l_ref) * torch.sqrt(omega * prob['w_para'])
    return torch.cat([r_t.reshape(-1), r_l])
