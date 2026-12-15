"""Tests for `trace_simulator.py`: Lean invariants, float64/BF16 parity, model-scale solver, and revision loop.

Run: `OMP_NUM_THREADS=4 python -m unittest pipeline.weight_edit.test_trace_simulator` (ml python).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np
import torch

from pipeline.observability.recorder import Recorder
from pipeline.research_guard import purity_guard
from pipeline.weight_edit import io_influence_experiment as experiment
from pipeline.weight_edit import io_influence_path as core
from pipeline.weight_edit import trace_simulator as ts
from pipeline.weight_edit.a2 import from_bf16, to_bf16
from pipeline.weight_edit.training_state_client import TrainingStateClient

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'tools' / 'observability'))
try:
    from trace_representation_server import TraceRepresentationServer  # noqa: E402
except ModuleNotFoundError:
    TraceRepresentationServer = None  # type: ignore[assignment]

F32 = float(np.finfo(np.float32).eps)
MEASURED_ENDINGS = {
    None,
    'no gradient left',
    'trial does not lower the installed BF16 objective at rounding resolution',
    'no step along the gradient lowers what float32 can state',
}

# Realistic nonzero wrong_answer_noise and overlapping clean manifold on every cohort (no rigging).
DEFAULT_COHORT = dict(seed=0)
STIFF_COHORT = dict(
    seed=1, size_noise=0.0, answer_noise=0.01, wrong_answer_noise=0.003,
    ambient_noise=0.002, style_dims=2, style_noise=0.12,
)
EXTREME_COHORT = dict(seed=0, isometric_pattern=True, size_noise=0.06)
NARROW_COHORT = dict(
    seed=0, size_noise=0.0, answer_noise=0.0001, wrong_answer_noise=0.00003,
    ambient_noise=0.00005, style_dims=4, style_noise=0.025,
)


def _wait_until(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


class SimulatorFixture:
    """One block's unified revision problem on the stock network, with its exact float64 references."""

    def __init__(self, block=1, **kw):
        torch.set_num_threads(4)
        self.sim = ts.make_simulation(**(DEFAULT_COHORT | kw))
        c = self.sim.cohort
        self.stock = ts.forward(self.sim.stock_weights, self.sim.gains, c.r0)
        self.loc, self.loc_folds = ts.localize(self.sim, self.stock)
        self.block = block
        self.folds, self.full = ts.block_problems(self.sim, block, self.stock, self.stock, self.loc, self.loc_folds)
        rows = np.arange(len(c.answer_of))
        self.t_ref, self.l_ref = ts.reference_targets(self.full, self.stock[block]['turn'], self.stock[block]['gain'],
                                                      self.loc, rows)
        self.g = self.sim.gains[block]


class TestLeanStatementsOnProduction(unittest.TestCase):
    def test_a_merge_tangent_orthogonality_adjoint_and_weight_pullback(self):
        """(a) `merge_tangent_orthogonal_to_unit`, `merge_adjoint_exact`, `weight_pullback_exact`."""
        fx = SimulatorFixture()
        gen = torch.Generator().manual_seed(3)
        p = fx.full
        merge = core.MergeIO(p['y0'].double(), p['h'].double(), fx.g.double())
        dy = torch.randn(p['y0'].shape, generator=gen, dtype=torch.float64)
        vp = torch.randn(p['y0'].shape, generator=gen, dtype=torch.float64)
        vl = torch.randn(p['y0'].shape[0], generator=gen, dtype=torch.float64)
        fp, fl = merge.forward_both(dy)
        # Tangent-sphere orthogonality: <to, A_perp dy> == 0 on every row.
        orth = float((merge.to * fp).sum(1).abs().max())
        self.assertLess(orth, 1e-13)
        # At mean(y²) = ε the radial term is half the unprojected derivative, not zero.
        radial = core.MergeIO(torch.full_like(dy, math.sqrt(core.NORM_EPSILON)), p['h'].double(), fx.g.double())
        rp, rl = radial.forward_both(radial.sent)
        actual_dm = radial.size * (rp + radial.to * rl[:, None])
        torch.testing.assert_close(actual_dm, fx.g.double() * radial.sent / (2 * radial.rms))
        # Adjoint exactness: <A_perp dy, v_perp> + (A_para dy) * v_para == <dy, A*(v_perp, v_para)>.
        lhs = float((fp * vp).sum() + (fl * vl).sum())
        rhs = float((dy * merge.adjoint_both(vp, vl)).sum())
        self.assertLess(abs(lhs - rhs), 1e-12 * max(1.0, abs(lhs)))
        # Exact weight pullback: <x dW, U> == <dW, x^T U>_F.
        x = p['x'].double()
        dw = torch.randn((x.shape[1], p['y0'].shape[1]), generator=gen, dtype=torch.float64)
        a = merge.adjoint_both(vp, vl)
        self.assertLess(abs(float(((x @ dw) * a).sum()) - float((dw * (x.T @ a)).sum())), 1e-12 * float(a.abs().sum()))

    def test_b_unified_loss_is_label_free_non_diluted_and_matches_half0_evaluator(self):
        """(b) `unified_zero_discrepancy`, `unified_zero_weight_gradient`, `unified_label_free`, evaluator parity."""
        fx = SimulatorFixture()
        p = fx.full
        omega = p['uni_wt'].cpu().numpy()
        self.assertAlmostEqual(float(omega.sum()), 1.0, delta=1e-14)
        self.assertTrue(bool(np.all(omega > 0.0)))

        # Non-diverging rows sit on their Stock reference with zero residual.
        res_d, res_l = core._unified_residuals(p, core.MergeIO(p['y0'], p['h'], fx.g))
        gamma = np.asarray(fx.loc['gamma'])
        on_ref = np.concatenate([gamma <= 0.0, np.ones(len(p['x']) - len(gamma), dtype=bool)])
        self.assertLess(float(res_d[torch.as_tensor(on_ref)].abs().max()), 1e-7)
        self.assertLess(float(res_l[torch.as_tensor(on_ref)].abs().max()), 1e-7)

        # At gamma == 0 everywhere, loss and weight gradient vanish identically.
        null_loc = dict(fx.loc, gamma=np.zeros_like(gamma))
        null_folds = [dict(lf, gamma=np.zeros_like(np.asarray(lf['gamma']))) for lf in fx.loc_folds]
        _, full0 = ts.block_problems(fx.sim, fx.block, fx.stock, fx.stock, null_loc, null_folds)
        merge0 = core.MergeIO(full0['y0'], full0['h'], fx.g)
        self.assertLess(core.eval_fast(full0, merge0, 0.0, 0.0), 1e-12)
        grad0 = core.downhill_direction(full0, merge0, torch.zeros_like(fx.sim.weights[fx.block]), 0.0)
        self.assertLess(float(grad0.abs().max()), 1e-7)

        # Exact parity between `eval_detailed` and `evaluate_localized_half0_objective_matrix(..., 'unified_revision')`.
        gen = torch.Generator().manual_seed(19)
        dw = torch.randn(fx.sim.weights[fx.block].shape, generator=gen) * 0.05
        merge_cur = core.MergeIO(p['y0'] + p['x'] @ dw, p['h'], fx.g)
        ev = core.eval_detailed(p, merge_cur)
        h_norm = p['h'].norm(dim=1, keepdim=True)
        cur_turn = (merge_cur.to - p['h'] / h_norm).cpu().numpy()
        cur_gain = (merge_cur.log_size - torch.log(h_norm[:, 0])).cpu().numpy()
        h0_ev = core.evaluate_localized_half0_objective_matrix(
            fx.stock[fx.block]['turn'].cpu().numpy(), fx.stock[fx.block]['gain'].cpu().numpy(),
            cur_turn, cur_gain, fx.sim.cohort.steps_total, fx.loc,
            answer_of=fx.sim.cohort.answer_of, objective_mode='unified_revision', localized_unshrunk_donor=True,
        )
        self.assertLessEqual(abs(h0_ev['j_active'] - (ev['loss_w_perp'] + ev['loss_w_para'])), 64 * F32 * max(1.0, ev['data_loss']))
        self.assertLessEqual(abs(h0_ev['j_stay'] - (ev['loss_s_perp'] + ev['loss_s_para'])), 64 * F32 * max(1.0, ev['data_loss']))
        self.assertAlmostEqual(h0_ev['j_stay'], sum(h0_ev['j_stay_' + k] for k in
                                                     ('corr', 'intact', 'prompt', 'bg')))
        self.assertLessEqual(abs(h0_ev['j_total'] - ev['data_loss']), 64 * F32 * max(1.0, ev['data_loss']))

    def test_fractional_localization_reference_is_not_an_unshrunk_donor(self):
        fx = SimulatorFixture()
        loc = dict(fx.loc, gamma=np.asarray(fx.loc['gamma']) / 2)
        _, soft = ts.block_problems(fx.sim, fx.block, fx.stock, fx.stock, loc, fx.loc_folds, unshrunk=False)
        _, full = ts.block_problems(fx.sim, fx.block, fx.stock, fx.stock, loc, fx.loc_folds)
        m = core.MergeIO(soft['y0'], soft['h'], fx.g)
        rd, rl = core._unified_residuals(soft, m)
        fd, fl = core._unified_residuals(full, m)
        gamma = torch.from_numpy(loc['gamma'])
        n = len(gamma)
        torch.testing.assert_close(rd[:n], gamma[:, None] * fd[:n], atol=2e-7, rtol=1e-6)
        torch.testing.assert_close(rl[:n], gamma * fl[:n], atol=2e-7, rtol=1e-6)

    def test_c_coupled_gauss_newton_self_healing_and_shared_drift_visibility(self):
        """(c) `unified_self_heals`, `realizable_drift_has_nonzero_gradient`, `unified_sees_shared_drift`."""
        fx = SimulatorFixture()
        p = fx.full
        # 1. Coupled multi-trace Gauss-Newton step strictly shrinks linearized weighted residual norm.
        dw0 = torch.zeros_like(fx.sim.weights[fx.block], dtype=torch.float64)
        j_mat = torch.autograd.functional.jacobian(
            lambda d: ts.reference_residual(d, p, fx.g, fx.t_ref, fx.l_ref), dw0,
        ).reshape(-1, dw0.numel())
        e_vec = ts.reference_residual(dw0, p, fx.g, fx.t_ref, fx.l_ref)
        lam = 1e-2
        jt_e = j_mat.T @ e_vec
        self.assertGreater(float(jt_e.norm()), 0.0)
        s_vec = torch.linalg.solve(j_mat.T @ j_mat + lam * torch.eye(dw0.numel(), dtype=torch.float64), -jt_e)
        lhs = float(((e_vec + j_mat @ s_vec) ** 2).sum())
        rhs = float((e_vec ** 2).sum() - ((j_mat @ s_vec) ** 2).sum() - 2.0 * lam * (s_vec ** 2).sum())
        self.assertAlmostEqual(lhs, rhs, delta=1e-10 * float((e_vec ** 2).sum()))
        self.assertLess(lhs, float((e_vec ** 2).sum()))

        # 2. Shared drift delta != 0 strictly increases unified loss at reference while difference loss stays 0.
        merge = core.MergeIO(p['y0'], p['h'], fx.g)
        anchored = dict(p, ref_d_f64=merge.to.double(), ref_l_f64=merge.log_size.double())
        self.assertEqual(core.eval_fast(anchored, merge, 0., 0.), 0.)
        # An identical gain shift on every observed row cancels from every pairwise
        # difference but the production absolute-reference loss must charge it.
        shift = 0.125
        shifted = dict(anchored, ref_l_f64=anchored['ref_l_f64'] - shift)
        self.assertAlmostEqual(core.eval_fast(shifted, merge, 0., 0.), p['w_para'] * shift**2)

    def test_d_preconditioner_psd_curvature_pd_and_bf16_quantization_energy(self):
        """(d) `combined_output_psd`, `kronecker_preconditioner_pd`, `gn_positive_definite`, `gn_quantization_excess_at_optimum`."""
        fx = SimulatorFixture()
        p = fx.full
        merge = core.MergeIO(p['y0'], p['h'], fx.g)
        # `combined_output_action` stays PSD even when cl << cp (`cl - cp < 0` on every row).
        cp = torch.full((len(p['x']),), 10.0, dtype=torch.float32)
        cl = torch.full((len(p['x']),), 0.1, dtype=torch.float32)
        b_out = core.combined_output_action(merge, cp, cl)
        min_eig = float(torch.linalg.eigvalsh(b_out).min())
        self.assertGreaterEqual(min_eig, -1e-5)

        basis = core.build_preconditioner(p, merge)
        gen = torch.Generator().manual_seed(5)
        for _ in range(12):
            u = torch.randn(fx.sim.weights[fx.block].shape, generator=gen)
            self.assertGreater(core.directional_curvature(p, merge, u, p['x'] @ u, 1e-6), 0.0)
            denom = basis[0][:, None] * basis[2][None, :] + 1e-4
            z = core.closed_with_denom(basis, basis[1].T @ u @ basis[3], denom)
            self.assertGreater(float((u * z).double().sum()), 0.0)

        # Stationary BF16 quantization gap matches `q_round = directional_curvature(..., delta_bf16)`.
        w = fx.sim.weights[fx.block]
        ridge = float(basis[0].max() * basis[2].max()) * (2.0 ** -6.0)
        ch, st = core.refine_io(p, fx.g, ridge, basis, w=w)
        self.assertIsNotNone(st['bf16_rounding_energy'])
        delta = (w + ch).float().bfloat16().float() - (w + ch)
        _, jdelta = torch.func.jvp(lambda d: ts.reference_residual(d, p, fx.g, fx.t_ref, fx.l_ref),
                                   (ch.double(),), (delta.double(),))
        expected_q = float(jdelta.square().sum() + ridge * delta.double().square().sum())
        self.assertAlmostEqual(st['bf16_rounding_energy'], expected_q, delta=1e-5 * expected_q)

    def test_e_step_level_leave_one_out_spread_and_noncancelling_stop_signal(self):
        """(e) `leave_one_out_spread`, `per_answer_loo_gate_rejects_cancelling_errors`."""
        fx = SimulatorFixture()
        c = fx.sim.cohort
        turn = fx.stock[fx.block]['turn'][:c.steps_total].double().numpy()
        gain = fx.stock[fx.block]['gain'][:c.steps_total].double().numpy()
        donors = np.asarray(fx.loc['donor_global_rows'])
        c_m = fx.loc['c_m']
        n_c = len(c_m)
        t_don = np.mean([turn[donors[:, j]] for j in range(n_c)], axis=0)
        l_don = np.mean([gain[donors[:, j]] for j in range(n_c)], axis=0)
        explicit_t, explicit_l = [], []
        for ci in c_m:
            sw, ew = fx.loc['offsets'][ci]
            row_t, row_l = [], []
            for r in range(sw, ew):
                vals_t = turn[donors[r]]
                vals_l = gain[donors[r]]
                loo_t_r = np.mean([np.sum((vals_t[j] - (vals_t.sum(0) - vals_t[j]) / (n_c - 1)) ** 2) for j in range(n_c)])
                loo_l_r = np.mean([(vals_l[j] - (vals_l.sum() - vals_l[j]) / (n_c - 1)) ** 2 for j in range(n_c)])
                row_t.append(loo_t_r)
                row_l.append(loo_l_r)
            explicit_t.append(np.mean(row_t))
            explicit_l.append(np.mean(row_l))
        self.assertAlmostEqual(fx.full['spread_turn'], float(np.mean(explicit_t)), delta=1e-12 * fx.full['spread_turn'])
        self.assertAlmostEqual(fx.full['spread_gain'], float(np.mean(explicit_l)), delta=1e-12 * fx.full['spread_gain'])

        # Opposite-sign errors whose mean lands on the donor mean are strictly rejected by the stop signal.
        n_steps = c.steps_total
        gamma = np.asarray(fx.loc['gamma'])
        cancelling = [dict(turn=blk['turn'].clone(), gain=blk['gain'].clone()) for blk in fx.stock]
        exact = [dict(turn=blk['turn'].clone(), gain=blk['gain'].clone()) for blk in fx.stock]
        sign = {wi: (1.0 if k % 2 == 0 else -1.0) for k, wi in enumerate(fx.loc['w_m'])}
        for b in range(1, len(cancelling)):
            t, l = fx.stock[b]['turn'], fx.stock[b]['gain']
            mt = torch.stack([t[:n_steps][torch.as_tensor(donors[:, j])] for j in range(n_c)]).mean(0)
            ml = torch.stack([l[:n_steps][torch.as_tensor(donors[:, j])] for j in range(n_c)]).mean(0)
            gap_t = (t[:n_steps] - mt).norm(dim=1).mean()
            for wi in fx.loc['w_m']:
                sw, ew = fx.loc['offsets'][wi]
                rows = torch.as_tensor(sw + np.flatnonzero(gamma[sw:ew] > 0))
                exact[b]['turn'][rows] = mt[rows]
                exact[b]['gain'][rows] = ml[rows]
                cancelling[b]['turn'][rows] = mt[rows] + sign[wi] * gap_t
                cancelling[b]['gain'][rows] = ml[rows]
        init = float(ts.measure_revision(fx.sim, fx.stock, fx.stock, fx.loc)[1]['mean_distance_to_correct_answer_trace'])
        sig_exact = experiment.evaluate_wrong_to_correct_trace_stop_signal(
            step_trace_summary=ts.measure_revision(fx.sim, fx.stock, exact, fx.loc)[1],
            initial_distance_to_correct_answer_trace=init, best_distance_to_correct_answer_trace=init,
            consecutive_steps_without_getting_closer=0, matrices_written=1, total_changed_values=1, weights_changed=True,
        )
        sig_cancel = experiment.evaluate_wrong_to_correct_trace_stop_signal(
            step_trace_summary=ts.measure_revision(fx.sim, fx.stock, cancelling, fx.loc)[1],
            initial_distance_to_correct_answer_trace=init, best_distance_to_correct_answer_trace=init,
            consecutive_steps_without_getting_closer=0, matrices_written=1, total_changed_values=1, weights_changed=True,
        )
        self.assertEqual(sig_exact['stop_reason'], 'wrong_trace_approximated_correct_trace')
        self.assertFalse(sig_cancel['wrong_trace_reached_correct_trace_resolution'])
        self.assertNotEqual(sig_cancel['stop_reason'], 'wrong_trace_approximated_correct_trace')


class TestProductionParityAndScale(unittest.TestCase):
    def test_loss_gradient_and_curvature_match_exact_float64(self):
        """eval_fast, downhill_direction, directional_curvature vs float64 autograd/JVP."""
        fx = SimulatorFixture()
        p = fx.full
        w = fx.sim.weights[fx.block]
        gen = torch.Generator().manual_seed(11)
        for scale in (0.0, 1e-2):
            change = torch.randn(w.shape, generator=gen) * scale
            ridge = 1e-3
            merge = core.MergeIO(p['y0'] + p['x'] @ change, p['h'], fx.g)
            prod = core.eval_fast(p, merge, float((change * change).double().sum()), ridge)
            dw = change.double().requires_grad_(True)
            ref = ts.reference_unified_loss(dw, p, fx.g, fx.t_ref, fx.l_ref, ridge)
            ref.backward()
            ref_val = float(ref.detach())
            self.assertLess(abs(prod - ref_val) / ref_val, 8 * F32)
            down = core.downhill_direction(p, merge, change, ridge).double()
            err = float((down - (-0.5 * dw.grad)).norm() / dw.grad.norm().clamp_min(1e-300))
            self.assertLess(err, 1e-5)
            u = torch.randn(w.shape, generator=gen)
            curve = core.directional_curvature(p, merge, u, p['x'] @ u, ridge)
            _, ju = torch.func.jvp(lambda d: ts.reference_residual(d, p, fx.g, fx.t_ref, fx.l_ref),
                                   (change.double(),), (u.double(),))
            ref_curve = float((ju * ju).sum()) + ridge * float((u.double() ** 2).sum())
            self.assertLess(abs(curve - ref_curve) / ref_curve, 1e-5)

    def test_weight_correction_is_bf16_exact_deterministic_and_scored_like_float64(self):
        """solve_matrix_bf16: installed values are exact BF16, deterministic, and lower exact float64 loss."""
        fx = SimulatorFixture()
        w = fx.sim.weights[fx.block]
        first = core.solve_matrix_bf16(fx.folds, fx.full, w, fx.g)
        second = core.solve_matrix_bf16(fx.folds, fx.full, w, fx.g)
        realized, written, rec = first
        self.assertTrue(written)
        self.assertTrue(torch.equal(realized, second[0]))
        self.assertEqual(rec['candidates'], second[2]['candidates'])
        bits = realized.cpu().numpy()
        np.testing.assert_array_equal(from_bf16(to_bf16(bits.ravel())).reshape(bits.shape).view(np.uint32),
                                      bits.view(np.uint32))
        before = float(ts.reference_unified_loss(torch.zeros_like(w).double(), fx.full, fx.g, fx.t_ref, fx.l_ref, 0.0))
        after = float(ts.reference_unified_loss((realized - w).double(), fx.full, fx.g, fx.t_ref, fx.l_ref, 0.0))
        self.assertLess(after, before)
        prod_after = rec['full_after']['data_loss']
        self.assertLess(abs(prod_after - after) / after, 16 * F32)
        exps = [cand['ridge_exp'] for cand in rec['candidates']]
        self.assertEqual(exps, sorted(exps))
        self.assertIn(rec['ridge_exp'], exps)
        tops = [float(b[0].max() * b[2].max()) for b in (core.build_preconditioner(f, core.MergeIO(f['y0'], f['h'], fx.g))
                                                         for f in fx.folds)]
        self.assertAlmostEqual(rec['ridge'], max(tops) * 2.0 ** -rec['ridge_exp'], delta=1e-9 * rec['ridge'])

    def test_complete_model_revision_traces_match_float64(self):
        """After revisions, float32 network traces match exact float64 network traces."""
        sim = ts.make_simulation(**DEFAULT_COHORT)
        def compare_installed(_revision):
            f32 = ts.forward(sim.weights, sim.gains, sim.cohort.r0, torch.float32)
            # Replay every installed revision independently, including the actual input
            # quantization. Do not propagate a production MergeIO through the oracle.
            r = sim.cohort.r0.float().double()
            for block, w, g in zip(f32, sim.weights, sim.gains):
                x = r / torch.sqrt(r.square().mean(1, keepdim=True))
                x = x.float().bfloat16().double()
                y = x @ w.double()
                m = r + g.double() * y / torch.sqrt(y.square().mean(1, keepdim=True) + core.NORM_EPSILON)
                size = m.norm(dim=1, keepdim=True)
                rn = r.norm(dim=1, keepdim=True)
                torch.testing.assert_close(block['turn'].double(), m / size - r / rn, rtol=0, atol=1e-4)
                torch.testing.assert_close(block['gain'].double(), (size.log() - rn.log())[:, 0], rtol=0, atol=1e-4)
                r = m

        compare_installed(None)
        ts.run_revisions(sim, log=compare_installed)

    def test_high_dimensional_stiff_matrix_stops_at_bf16_resolution_without_hanging(self):
        """Regression for the 2.36M-weight `.any()` bug: a stiff D>=512 matrix ends on `q_round` fast."""
        dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        d_width = 1536 if dev.type == 'cuda' else 256
        n_ans, sp = 12, 24
        r_tot = n_ans * sp
        gen = torch.Generator(device='cpu').manual_seed(7)
        w = core.rounded_bf16_exact((torch.randn((d_width, d_width), generator=gen) * 0.02).to(dev))
        g = (1.0 + 0.05 * torch.randn(d_width, generator=gen)).to(dev)
        x = core.rounded_bf16_exact(torch.randn((r_tot, d_width), generator=gen).to(dev))
        h = (torch.randn((r_tot, d_width), generator=gen) * 0.6).to(dev)
        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        orig_t = m0.to - h / hn
        orig_l = m0.log_size - torch.log(hn[:, 0])
        ans_of = np.repeat(np.arange(n_ans), sp)
        is_step = np.ones(r_tot, dtype=bool)
        correct = np.array([i % 2 == 0 for i in range(n_ans)], dtype=bool)
        for ci in np.flatnonzero(correct):
            orig_l[ci * sp:(ci + 1) * sp] = 0.01 + 1e-4 * torch.randn(sp, generator=gen).to(dev)
        for wi in np.flatnonzero(~correct):
            orig_l[wi * sp:(wi + 1) * sp] = -0.3 + 0.05 * torch.randn(sp, generator=gen).to(dev)
        gamma = np.zeros(r_tot, dtype=np.float64)
        for wi in np.flatnonzero(~correct):
            gamma[wi * sp + 8:wi * sp + 12] = 0.9
        c_m, w_m = list(np.flatnonzero(correct)), list(np.flatnonzero(~correct))
        offsets = [(i * sp, (i + 1) * sp) for i in range(n_ans)]
        donors = np.tile(np.array([ci * sp + 8 for ci in c_m], dtype=np.int64), (r_tot, 1))
        loc = dict(steps_total=r_tot, step_counts=[sp] * n_ans, correct_mask=correct,
                   offsets=offsets, c_m=c_m, w_m=w_m, gamma=gamma, donor_global_rows=donors)
        tgt, mt, ml = core.compute_stock_target(68, 34, 'attention', orig_t, orig_l, ans_of, correct)
        prob = core.make_problem(
            x, h, y0, orig_t, orig_l, mt, ml, ans_of, is_step, correct, np.ones(n_ans, dtype=bool), tgt,
            objective_mode='localized', localized_cohort=loc, localized_stay_terms=False, localized_unshrunk_donor=True,
        )
        self.assertGreater(prob['w_para'] / prob['w_perp'], 500.0)
        basis = core.build_preconditioner(prob, m0)
        top = float(basis[0].max() * basis[2].max())
        t0 = time.perf_counter()
        _, st = core.refine_io(prob, g, top * (2.0 ** -4.0), basis, w=w)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 2.0)
        self.assertEqual(st['ended'], 'trial does not lower the installed BF16 objective at rounding resolution')
        self.assertGreater(st['installed_changed'], 0)


class TestOpenEndedRevisionLoop(unittest.TestCase):
    def test_default_simulation_converges_fast_with_overlapping_inputs_and_streams_revisions(self):
        """Default `make_simulation()` (nonzero wrong_answer_noise, (D-1)-dim clean overlap) converges < 2 s."""
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory() as td:
            srv = TraceRepresentationServer(f'unix://{Path(td) / "trace-state.sock"}') if TraceRepresentationServer is not None else None
            if srv is not None:
                srv.start()
            try:
                recorder = Recorder(Path(td) / 'events.jsonl', {'folder': 'simulator'})
                client = TrainingStateClient(run_name='simulator', endpoint=srv.bound_endpoint) if srv is not None else None
                sim = ts.make_simulation()  # zero overrides: tests true default parameters
                # Verify clean inputs genuinely span (width - 1) dimensions (non-trivial overlap!)
                c = sim.cohort
                clean_step_r0 = c.r0[:c.steps_total][torch.as_tensor(c.correct[c.answer_of[:c.steps_total]])]
                sv = torch.linalg.svdvals(clean_step_r0)
                self.assertEqual(int((sv > 1e-3).sum()), 15)

                originals = {name: getattr(core, name) for name in ('solve_matrix_bf16', 'refine_io', 'make_problem')}
                t0 = time.perf_counter()
                out = ts.run_revisions(sim, client=client, recorder=recorder)
                elapsed = time.perf_counter() - t0
                if client is not None:
                    client.close(flush_timeout=1.5)
                recorder.close()

                self.assertLess(elapsed, 2.0, f'default simulation took {elapsed:.2f}s (> 2.0s)')
                self.assertEqual(out['stop_reason'], 'wrong_trace_approximated_correct_trace')
                distances = [out['initial_distance_to_correct_answer_trace']] + [
                    r['summary']['mean_distance_to_correct_answer_trace'] for r in out['revisions']
                ]
                self.assertTrue(all(b <= a for a, b in zip(distances, distances[1:])), distances)
                last = out['revisions'][-1]
                self.assertGreater(1.0 - distances[-1] / distances[0], 0.65)
                self.assertTrue(last['summary']['protected_traces_preserved'])
                self.assertEqual(last['summary']['control_0a_max_abs_turn'], 0.0)
                self.assertTrue(torch.equal(sim.weights[0], sim.stock_weights[0]))
                self.assertTrue(all(s['ended'] in MEASURED_ENDINGS for r in out['revisions'] for s in r['solves']))

                if srv is not None:
                    self.assertTrue(_wait_until(lambda: srv.store.get_snapshot('simulator')['state'] == 'FINISHED'))
                    snap = srv.store.get_snapshot('simulator')
                    self.assertEqual(snap['unit_of_observation'], ts.UNIT_OF_OBSERVATION)
                    self.assertEqual(snap['blocks'], sim.names)
                    self.assertEqual(len(snap['curves']['model_revisions']), len(out['revisions']))

                events = [json.loads(line) for line in (Path(td) / 'events.jsonl').read_text().splitlines()]
                spans = [e['name'] for e in events if e['event'] == 'span_start']
                for name in ('reference.localize_cohort_steps', 'solver.make_problem', 'solver.solve_matrix_bf16',
                             'solver.refine_io', 'solver.build_preconditioner', 'training.revision'):
                    self.assertIn(name, spans)
                metrics = {e['name'] for e in events if e['event'] == 'metric'}
                self.assertIn('solver.candidate.held_total_ratio', metrics)
                self.assertIn('native.distance_to_correct_answer_trace', metrics)
                for name, original in originals.items():
                    self.assertIs(getattr(core, name), original)
            finally:
                if srv is not None:
                    srv.stop()

    def test_long_traces_do_not_dilute_diverging_step_repair(self):
        """Regression for 98.5% `1/L` stay dilution: 24-step traces with 2 diverging steps still keep ~1/3 active weight."""
        torch.set_num_threads(4)
        sim = ts.make_simulation(
            seed=0, steps_per_answer=24, prompts_per_answer=12, fault_steps=(10, 11),
            fault_feature=0.18, wrong_answer_noise=0.03,
        )
        stock = ts.forward(sim.stock_weights, sim.gains, sim.cohort.r0)
        loc, loc_folds = ts.localize(sim, stock)
        _, full = ts.block_problems(sim, 1, stock, stock, loc, loc_folds)
        div_share = float(full['uni_wt'][full['uni_wrong_row_mask']].sum())
        self.assertGreater(div_share, 0.25, f'diverging share {div_share} suffered 1/L dilution')
        t0 = time.perf_counter()
        out = ts.run_revisions(sim)
        self.assertLess(time.perf_counter() - t0, 2.0)
        self.assertEqual(out['stop_reason'], 'wrong_trace_approximated_correct_trace')

    def test_transient_drift_on_right_traces_self_heals_next_revision(self):
        """(c) A perturbation kicking clean traces away from reference is pulled back by the same branch-free loss."""
        torch.set_num_threads(4)
        sim = ts.make_simulation(**DEFAULT_COHORT)
        ts.run_revisions(sim)
        c = sim.cohort
        stock = ts.forward(sim.stock_weights, sim.gains, c.r0)
        loc, _ = ts.localize(sim, stock)

        def right_drift():
            return [float(m['right_step_rms'])
                    for m in ts.measure_revision(sim, stock, ts.forward(sim.weights, sim.gains, c.r0), loc)[0]]

        settled = right_drift()
        gen = torch.Generator().manual_seed(7)
        # Perturb block 2 along its active input/output pattern subspace so clean traces drift strongly off-reference.
        _, _, vh = torch.linalg.svd(stock[2]['x'], full_matrices=False)
        proj = vh[:4].T @ vh[:4]
        kick = proj @ (torch.randn(sim.weights[2].shape, generator=gen) * 0.35) @ proj
        sim.weights[2] = core.rounded_bf16_exact(sim.weights[2] + kick)
        drifted = right_drift()
        self.assertFalse(ts.measure_revision(sim, stock, ts.forward(sim.weights, sim.gains, c.r0), loc)[1]['protected_traces_preserved'])
        self.assertGreater(drifted[2] - settled[2], 0.20)
        out = ts.run_revisions(sim)
        healed = right_drift()
        for b in range(2, len(healed)):
            self.assertLess(healed[b] - settled[b], 0.25 * (drifted[b] - settled[b]), (b, settled, drifted, healed))
        self.assertTrue(out['revisions'][-1]['summary']['protected_traces_preserved'])

    def test_ill_conditioned_blocks_converge_without_hangs(self):
        """High `w_para / w_perp` blocks (> 50x and > 1000x) converge cleanly with zero hangs."""
        torch.set_num_threads(4)
        for kw, min_ratio in ((STIFF_COHORT, 50.0), (EXTREME_COHORT, 1000.0)):
            sim = ts.make_simulation(**kw)
            t0 = time.perf_counter()
            out = ts.run_revisions(sim)
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 3.0)
            ratios = [s['w_para_over_w_perp'] for s in out['revisions'][0]['solves']]
            self.assertGreater(max(ratios), min_ratio)
            self.assertEqual(out['stop_reason'], 'wrong_trace_approximated_correct_trace')
            solves = [s for r in out['revisions'] for s in r['solves']]
            self.assertTrue(all(s['ended'] in MEASURED_ENDINGS for s in solves))
            closed = 1.0 - (
                out['revisions'][-1]['summary']['mean_distance_to_correct_answer_trace']
                / out['initial_distance_to_correct_answer_trace']
            )
            self.assertGreater(closed, 0.85)

    def test_large_distance_closure_is_not_per_answer_resolution(self):
        out = ts.run_revisions(ts.make_simulation(**NARROW_COHORT))
        last = out['revisions'][-1]['summary']
        self.assertLess(last['mean_distance_to_correct_answer_trace'],
                        0.15 * out['initial_distance_to_correct_answer_trace'])
        self.assertFalse(last['wrong_trace_reached_correct_trace_resolution'])
        self.assertNotEqual(out['stop_reason'], 'wrong_trace_approximated_correct_trace')


class TestSimulatorPurity(unittest.TestCase):
    def test_simulator_has_no_tokens_text_or_pass_cap(self):
        src = (Path(__file__).with_name('trace_simulator.py')).read_text(encoding='utf-8')
        self.assertEqual(purity_guard.scan_python_source(src, 'trace_simulator.py'), [])


if __name__ == '__main__':
    unittest.main()
