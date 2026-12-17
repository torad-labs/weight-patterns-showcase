"""Unit, finite-difference, and regression tests for `io_influence_path.py` and `io_influence_experiment.py`."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from pipeline.paths import ROOT
from pipeline.weight_edit import io_influence_experiment as exp
from pipeline.weight_edit import io_influence_path as core
from pipeline.weight_edit.a2 import from_bf16, to_bf16


class TestIOInfluencePath(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

    def test_bf16_exact_parity_including_subnormals(self) -> None:
        w = torch.randn(64, 32, device=self.device, dtype=torch.float32) * 0.5
        w[0, 0] = 1e-40
        w[0, 1] = -1e-40
        w[0, 2] = 0.0
        w[0, 3] = -0.0
        w[0, 4] = 1.0 + 2.0 ** -8  # exact half-ULP tie-to-even
        core.verify_bf16_parity(w)
        got = core.rounded_bf16_exact(w).cpu().numpy().view(np.uint32)
        ref = from_bf16(to_bf16(w.cpu().numpy().ravel())).reshape(w.shape).view(np.uint32)
        self.assertTrue(np.array_equal(got, ref))

    def test_merge_io_forward_and_adjoint_finite_difference(self) -> None:
        N, d_in, d_out = 24, 16, 32
        x = torch.randn(N, d_in, device=self.device, dtype=torch.float64)
        h = torch.randn(N, d_out, device=self.device, dtype=torch.float64) * 3.0
        w = torch.randn(d_in, d_out, device=self.device, dtype=torch.float64) * 0.2
        g = torch.randn(d_out, device=self.device, dtype=torch.float64).abs() + 0.5
        dy = torch.randn(N, d_out, device=self.device, dtype=torch.float64) * 0.1

        m0 = core.MergeIO(x @ w, h, g)
        dd, dl = m0.forward_both(dy)

        eps = 1e-6
        mp = core.MergeIO(x @ w + eps * dy, h, g)
        mm = core.MergeIO(x @ w - eps * dy, h, g)
        fd_dd = (mp.to - mm.to) / (2 * eps)
        fd_dl = (mp.log_size - mm.log_size) / (2 * eps)

        self.assertLess(float((dd - fd_dd).abs().max()), 1e-7)
        self.assertLess(float((dl - fd_dl).abs().max()), 1e-7)

        v_perp = torch.randn_like(dd)
        v_para = torch.randn_like(dl)
        lhs = float((dd * v_perp).sum() + (dl * v_para).sum())
        rhs = float((dy * m0.adjoint_both(v_perp, v_para)).sum())
        self.assertAlmostEqual(lhs, rhs, places=10)

    def test_combined_output_action_exact_under_1000x_radial_ratio(self) -> None:
        """Regression for Blocker 1: combined (B_perp, B_para) matches exact Jacobian Hessian at 1000x ratio."""
        N, d_out = 10, 16
        y = torch.randn(N, d_out, device=self.device, dtype=torch.float64) * 0.7
        h = torch.randn(N, d_out, device=self.device, dtype=torch.float64) * 2.5
        g = torch.randn(d_out, device=self.device, dtype=torch.float64).abs() + 0.4
        m = core.MergeIO(y, h, g)

        # Test three regimes: 1000x radial dominance, orthogonal-only, radial-only (0a)
        for cp_scale, cl_scale in ((1.0, 1000.0), (1.0, 0.0), (0.0, 500.0), (2.5, 2.5)):
            cp = (torch.rand(N, device=self.device, dtype=torch.float64) + 0.1) * cp_scale
            cl = (torch.rand(N, device=self.device, dtype=torch.float64) + 0.1) * cl_scale
            b_fast = core.combined_output_action(m, cp, cl)
            # Brute-force exact sum_r (cp_r B_perp,r + cl_r B_para,r) via basis probes of forward_both
            eye = torch.eye(d_out, device=self.device, dtype=torch.float64)
            b_ref = torch.zeros((d_out, d_out), device=self.device, dtype=torch.float64)
            for j in range(d_out):
                dy = eye[j].unsqueeze(0).expand(N, -1)
                dd, dl = m.forward_both(dy)  # includes ratio = 1/(size*rms); factor out ratio^2
                inv_r2 = 1.0 / (m.ratio[:, 0] ** 2)
                adj = m.adjoint_both(dd * (cp * inv_r2)[:, None], dl * (cl * inv_r2))
                b_ref[:, j] = adj.sum(0)
            rel_err = float((b_fast - b_ref).norm() / max(float(b_ref.norm()), 1e-12))
            self.assertLess(rel_err, 1e-10)

    def test_downhill_gradient_and_curvature_exactness(self) -> None:
        n_members = 6
        correct_m = np.array([True, True, True, False, False, False])
        steps_per = [8, 10, 7, 9, 11, 8]
        q_per = [4] * n_members
        steps_total = sum(steps_per)
        answer_of = np.concatenate([
            np.repeat(np.arange(n_members), steps_per),
            np.repeat(np.arange(n_members), q_per),
        ])
        is_step = np.zeros(len(answer_of), dtype=bool)
        is_step[:steps_total] = True

        N, d_in, d_out = len(answer_of), 12, 20
        x = torch.randn(N, d_in, device=self.device, dtype=torch.float32)
        h = torch.randn(N, d_out, device=self.device, dtype=torch.float32) * 2.5
        w = torch.randn(d_in, d_out, device=self.device, dtype=torch.float32) * 0.2
        g = torch.randn(d_out, device=self.device, dtype=torch.float32).abs() + 0.3

        w_mask = (~correct_m[answer_of]) & is_step
        x[w_mask, 0] += 2.0
        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        h_n = h.norm(dim=1, keepdim=True)
        orig_T = m0.to - h / h_n
        orig_L = m0.log_size - torch.log(h_n[:, 0])

        target, m_T, m_L = core.compute_stock_target(
            1, 0, 'feedforward', orig_T[:steps_total], orig_L[:steps_total],
            answer_of[:steps_total], correct_m, exclude_first_merge_turn=True,
        )
        h_cur = h + 0.05 * torch.randn_like(h)
        prob = core.make_problem(
            x, h_cur, y0, orig_T, orig_L, m_T, m_L,
            answer_of, is_step, correct_m, np.ones(n_members, dtype=bool), target,
        )

        ridge = 0.25
        change = 0.02 * torch.randn_like(w)
        direction = torch.randn_like(w)
        direction = direction / direction.norm()

        m_at = core.MergeIO(y0 + x @ change, h_cur, g)
        dh = core.downhill_direction(prob, m_at, change, ridge)
        eps = 1e-3
        l_p = core.eval_fast(prob, core.MergeIO(y0 + x @ (change + eps * direction), h_cur, g),
                             float(((change + eps * direction) ** 2).double().sum()), ridge)
        l_m = core.eval_fast(prob, core.MergeIO(y0 + x @ (change - eps * direction), h_cur, g),
                             float(((change - eps * direction) ** 2).double().sum()), ridge)
        fd_slope = (l_p - l_m) / (2 * eps)
        ana_slope = -2.0 * float((dh * direction).double().sum())
        self.assertLess(abs(fd_slope - ana_slope) / max(abs(ana_slope), 1e-6), 2e-3)

        curv = core.directional_curvature(prob, m_at, dh, x @ dh, ridge)
        self.assertGreater(curv, 0.0)
        alpha = float((dh * dh).double().sum()) / curv
        l0 = core.eval_fast(prob, m_at, float((change ** 2).double().sum()), ridge)
        l1 = core.eval_fast(prob, core.MergeIO(y0 + x @ (change + alpha * dh), h_cur, g),
                            float(((change + alpha * dh) ** 2).double().sum()), ridge)
        self.assertLess(l1, l0)

    def test_first_merge_excludes_turn_but_keeps_log_gain(self) -> None:
        correct_m = np.array([True, True, True, False, False, False])
        step_ids = np.repeat(np.arange(6), 10)
        T = torch.randn(60, 16, device=self.device)
        L = torch.randn(60, device=self.device) * 0.1
        T[step_ids >= 3] += 1.5
        L[step_ids >= 3] += 1.0
        target0, _, _ = core.compute_stock_target(0, 0, 'attention', T, L, step_ids, correct_m, exclude_first_merge_turn=True)
        self.assertTrue(target0.turn_excluded_embedding)
        self.assertEqual(target0.sigma_turn, 0.0)
        self.assertEqual(float(target0.delta_turn.norm()), 0.0)
        self.assertGreater(target0.sigma_gain, 0.5)

    def test_refine_converges_under_1000x_ratio_and_is_deterministic(self) -> None:
        """Regression for Blocker 1: CG converges cleanly to <1e-3 grad ratio at C_T/C_L=1000x and repeats bit-for-bit."""
        n_members = 8
        correct_m = np.array([True, False] * 4)
        steps_per = [10] * n_members
        q_per = [4] * n_members
        steps_total = sum(steps_per)
        answer_of = np.concatenate([
            np.repeat(np.arange(n_members), steps_per),
            np.repeat(np.arange(n_members), q_per),
        ])
        is_step = np.zeros(len(answer_of), dtype=bool)
        is_step[:steps_total] = True

        N, d_in, d_out = len(answer_of), 16, 24
        x = torch.randn(N, d_in, device=self.device) * 0.4
        w_step_mask = (~correct_m[answer_of]) & is_step
        x[w_step_mask, 0] = 2.5
        x[~w_step_mask, 0] = 0.0
        h = torch.randn(N, d_out, device=self.device) * 2.0
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 0.3)
        g = torch.ones(d_out, device=self.device)
        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        h_n = h.norm(dim=1, keepdim=True)
        orig_T = m0.to - h / h_n
        orig_L = m0.log_size - torch.log(h_n[:, 0])

        # Force C_T / C_L = 1000x explicitly in MatrixTarget!
        base_t, m_T, m_L = core.compute_stock_target(1, 0, 'feedforward', orig_T[:steps_total], orig_L[:steps_total], answer_of[:steps_total], correct_m)
        target = core.MatrixTarget(
            position=1, layer=0, kind='feedforward',
            gc_turn=5.0, chance_turn=1e-2, sigma_turn=0.8, delta_turn=base_t.delta_turn + 0.02,
            gc_gain=5.0, chance_gain=1e-5, sigma_gain=0.8, delta_gain=0.01, turn_excluded_embedding=False,
        )
        prob = core.make_problem(x, h, y0, orig_T, orig_L, m_T, m_L, answer_of, is_step, correct_m, np.ones(n_members, dtype=bool), target)
        basis = core.build_preconditioner(prob, core.MergeIO(y0, h, g))
        top = float(basis[0].max() * basis[2].max())
        ridge = top * (2.0 ** -12)

        ch1, st1 = core.refine_io(prob, g, ridge, basis)
        ch2, st2 = core.refine_io(prob, g, ridge, basis)
        self.assertLess(st1['grad_ratio'], 1e-3)
        self.assertTrue(torch.equal(ch1, ch2))
        self.assertEqual(st1['steps'], st2['steps'])

    def test_solve_matrix_bf16_walks_past_zero_plateau_and_handles_rejections(self) -> None:
        """Regression for Blocker 2: walks past BF16 unchanged plateau at k=0, 2 and logs ridge_exp on rejection."""
        n_members = 8
        correct_m = np.array([True, False] * 4)
        steps_per = [12] * n_members
        q_per = [4] * n_members
        steps_total = sum(steps_per)
        answer_of = np.concatenate([
            np.repeat(np.arange(n_members), steps_per),
            np.repeat(np.arange(n_members), q_per),
        ])
        is_step = np.zeros(len(answer_of), dtype=bool)
        is_step[:steps_total] = True

        N, d_in, d_out = len(answer_of), 16, 24
        x = torch.randn(N, d_in, device=self.device) * 0.3
        w_step_mask = (~correct_m[answer_of]) & is_step
        x[w_step_mask, 0] = 3.0
        x[~w_step_mask, 0] = 0.0
        h = torch.randn(N, d_out, device=self.device) * 2.0
        # Large weight norm so BF16 ULP is big -> k=0 and k=2 both round to 0 change!
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 2.0 + 4.0)
        g = torch.ones(d_out, device=self.device)

        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        h_n = h.norm(dim=1, keepdim=True)
        orig_T = m0.to - h / h_n
        orig_L = m0.log_size - torch.log(h_n[:, 0])

        target, m_T, m_L = core.compute_stock_target(1, 0, 'feedforward', orig_T[:steps_total], orig_L[:steps_total], answer_of[:steps_total], correct_m)
        # Keep small ask so k=0, 2 definitely round to zero in BF16 while weaker ridge moves and improves!
        small_target = core.MatrixTarget(
            position=1, layer=0, kind='feedforward',
            gc_turn=target.gc_turn, chance_turn=target.chance_turn, sigma_turn=0.5,
            delta_turn=target.delta_turn * 0.5,
            gc_gain=target.gc_gain, chance_gain=target.chance_gain, sigma_gain=0.0,
            delta_gain=0.0, turn_excluded_embedding=False,
        )
        cv_half = np.array([True, True, False, False, True, True, False, False])
        f0 = core.make_problem(x, h, y0, orig_T, orig_L, m_T, m_L, answer_of, is_step, correct_m, cv_half, small_target)
        f1 = core.make_problem(x, h, y0, orig_T, orig_L, m_T, m_L, answer_of, is_step, correct_m, ~cv_half, small_target)
        full_p = core.make_problem(x, h, y0, orig_T, orig_L, m_T, m_L, answer_of, is_step, correct_m, np.ones(n_members, dtype=bool), small_target)

        realized, written, rec = core.solve_matrix_bf16([f0, f1], full_p, w, g)
        self.assertTrue(written)
        self.assertGreater(rec['ridge_exp'], 2.0)  # walked past k=0, 2 plateau!
        self.assertLess(rec['held_total_ratio'], 0.9)
        self.assertLess(rec['full_after']['data_loss'], rec['full_before']['data_loss'])
        core.verify_bf16_parity(realized)

        # Also test zero-ask rejection
        zero_target = core.MatrixTarget(
            position=1, layer=0, kind='feedforward',
            gc_turn=0.5, chance_turn=1.0, sigma_turn=0.0, delta_turn=torch.zeros(d_out, device=self.device),
            gc_gain=0.5, chance_gain=1.0, sigma_gain=0.0, delta_gain=0.0, turn_excluded_embedding=False,
        )
        zf0 = core.make_problem(x, h, y0, orig_T, orig_L, m_T, m_L, answer_of, is_step, correct_m, cv_half, zero_target)
        zf1 = core.make_problem(x, h, y0, orig_T, orig_L, m_T, m_L, answer_of, is_step, correct_m, ~cv_half, zero_target)
        zfull = core.make_problem(x, h, y0, orig_T, orig_L, m_T, m_L, answer_of, is_step, correct_m, np.ones(n_members, dtype=bool), zero_target)
        z_realized, z_written, z_rec = core.solve_matrix_bf16([zf0, zf1], zfull, w, g)
        self.assertFalse(z_written)
        self.assertTrue(torch.equal(z_realized, w))
        self.assertIn('ridge_exp', z_rec)

    def test_differential_gradient_and_curvature_exactness(self) -> None:
        """Exact finite-difference gradient and Eq. 8 Gauss-Newton curvature for `objective_mode='differential'`."""
        n_members = 6
        correct_m = np.array([True, True, True, False, False, False])
        steps_per = [8, 10, 7, 9, 11, 8]
        q_per = [4] * n_members
        steps_total = sum(steps_per)
        answer_of = np.concatenate([
            np.repeat(np.arange(n_members), steps_per),
            np.repeat(np.arange(n_members), q_per),
        ])
        is_step = np.zeros(len(answer_of), dtype=bool)
        is_step[:steps_total] = True

        N, d_in, d_out = len(answer_of), 12, 20
        x = torch.randn(N, d_in, device=self.device, dtype=torch.float32)
        h = torch.randn(N, d_out, device=self.device, dtype=torch.float32) * 2.5
        w = torch.randn(d_in, d_out, device=self.device, dtype=torch.float32) * 0.2
        g = torch.randn(d_out, device=self.device, dtype=torch.float32).abs() + 0.3

        w_mask = (~correct_m[answer_of]) & is_step
        x[w_mask, 0] += 2.0
        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        h_n = h.norm(dim=1, keepdim=True)
        orig_T = m0.to - h / h_n
        orig_L = m0.log_size - torch.log(h_n[:, 0])

        target, m_T, m_L = core.compute_stock_target(
            1, 0, 'feedforward', orig_T[:steps_total], orig_L[:steps_total],
            answer_of[:steps_total], correct_m, exclude_first_merge_turn=True,
        )
        self.assertGreater(target.chance_turn_correct, 0.0)
        self.assertGreater(target.chance_gain_correct, 0.0)
        self.assertLessEqual(target.chance_turn_correct, target.chance_turn)

        h_cur = h + 0.05 * torch.randn_like(h)
        prob = core.make_problem(
            x, h_cur, y0, orig_T, orig_L, m_T, m_L,
            answer_of, is_step, correct_m, np.ones(n_members, dtype=bool), target,
            objective_mode='differential',
        )

        ridge = 0.25
        change = 0.02 * torch.randn_like(w)
        direction = torch.randn_like(w)
        direction = direction / direction.norm()

        m_at = core.MergeIO(y0 + x @ change, h_cur, g)
        dh = core.downhill_direction(prob, m_at, change, ridge)
        eps = 1e-3
        l_p = core.eval_fast(prob, core.MergeIO(y0 + x @ (change + eps * direction), h_cur, g),
                             float(((change + eps * direction) ** 2).double().sum()), ridge)
        l_m = core.eval_fast(prob, core.MergeIO(y0 + x @ (change - eps * direction), h_cur, g),
                             float(((change - eps * direction) ** 2).double().sum()), ridge)
        fd_slope = (l_p - l_m) / (2 * eps)
        ana_slope = -2.0 * float((dh * direction).double().sum())
        self.assertLess(abs(fd_slope - ana_slope) / max(abs(ana_slope), 1e-6), 2e-3)

        curv = core.directional_curvature(prob, m_at, dh, x @ dh, ridge)
        self.assertGreater(curv, 0.0)
        alpha = float((dh * dh).double().sum()) / curv
        l0 = core.eval_fast(prob, m_at, float((change ** 2).double().sum()), ridge)
        l1 = core.eval_fast(prob, core.MergeIO(y0 + x @ (change + alpha * dh), h_cur, g),
                            float(((change + alpha * dh) ** 2).double().sum()), ridge)
        self.assertLess(l1, l0)

    def test_differential_zero_common_mode_cheat_and_nonseparable_noop(self) -> None:
        """Quadratic Stay-Penalty Theorem test: identical inputs across W and C produce ZERO gradient & no-op edit."""
        n_members = 8
        correct_m = np.array([True, False] * 4)
        steps_per = [10] * n_members
        q_per = [4] * n_members
        steps_total = sum(steps_per)
        answer_of = np.concatenate([
            np.repeat(np.arange(n_members), steps_per),
            np.repeat(np.arange(n_members), q_per),
        ])
        is_step = np.zeros(len(answer_of), dtype=bool)
        is_step[:steps_total] = True

        N, d_in, d_out = len(answer_of), 12, 20
        # Construct IDENTICAL (x, h) blocks for W and C members so the matrix has ZERO ability to separate W from C!
        base_x = torch.randn(10, d_in, device=self.device)
        base_h = torch.randn(10, d_out, device=self.device) * 2.0
        base_qx = torch.randn(4, d_in, device=self.device)
        base_qh = torch.randn(4, d_out, device=self.device) * 2.0
        x = torch.cat([base_x.repeat(n_members, 1), base_qx.repeat(n_members, 1)], dim=0)
        h = torch.cat([base_h.repeat(n_members, 1), base_qh.repeat(n_members, 1)], dim=0)
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 0.3)
        g = torch.ones(d_out, device=self.device)
        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        h_n = h.norm(dim=1, keepdim=True)
        orig_T = m0.to - h / h_n
        orig_L = m0.log_size - torch.log(h_n[:, 0])

        # Supply an artificial nonzero target ask even though W and C inputs are identical
        fake_delta = torch.zeros(d_out, device=self.device)
        fake_delta[0] = 0.08
        target = core.MatrixTarget(
            position=1, layer=0, kind='feedforward',
            gc_turn=6.0, chance_turn=1e-3, sigma_turn=0.8, delta_turn=fake_delta,
            gc_gain=6.0, chance_gain=1e-4, sigma_gain=0.8, delta_gain=0.01,
            turn_excluded_embedding=False, chance_turn_correct=5e-4, chance_gain_correct=5e-5,
        )
        m_T = torch.zeros((n_members, d_out), device=self.device)
        m_L = torch.zeros(n_members, device=self.device)

        cv_half = np.array([True, True, False, False, True, True, False, False])
        f0 = core.make_problem(x, h, y0, orig_T, orig_L, m_T, m_L, answer_of, is_step, correct_m, cv_half, target, objective_mode='differential')
        f1 = core.make_problem(x, h, y0, orig_T, orig_L, m_T, m_L, answer_of, is_step, correct_m, ~cv_half, target, objective_mode='differential')
        full_p = core.make_problem(x, h, y0, orig_T, orig_L, m_T, m_L, answer_of, is_step, correct_m, np.ones(n_members, dtype=bool), target, objective_mode='differential')

        # First-order gradient MUST vanish identically when x_W == x_C!
        dh0 = core.downhill_direction(full_p, m0, torch.zeros_like(w), ridge=0.0)
        self.assertLess(float(dh0.abs().max()), 1e-5)

        # And solve_matrix_bf16 MUST automatically decline to edit this non-separable matrix!
        realized, written, rec = core.solve_matrix_bf16([f0, f1], full_p, w, g)
        self.assertFalse(written)
        self.assertTrue(torch.equal(realized, w))

        # Contrast: Pass 1 `'independent'` has a strong NON-ZERO common-mode gradient on the exact same non-separable inputs!
        p1_full = core.make_problem(x, h, y0, orig_T, orig_L, m_T, m_L, answer_of, is_step, correct_m, np.ones(n_members, dtype=bool), target, objective_mode='independent')
        dh_p1 = core.downhill_direction(p1_full, m0, torch.zeros_like(w), ridge=0.0)
        self.assertGreater(float(dh_p1.norm()), 1.0)

    def test_differential_cmean_anchor_blocks_reverse_correct_push(self) -> None:
        """When only C has a distinguishing feature (`x_W = 0, x_C != 0`), 1/C_{T,C} anchor suppresses backward C movement."""
        n_members = 8
        correct_m = np.array([True, False] * 4)
        steps_per = [10] * n_members
        q_per = [4] * n_members
        steps_total = sum(steps_per)
        answer_of = np.concatenate([
            np.repeat(np.arange(n_members), steps_per),
            np.repeat(np.arange(n_members), q_per),
        ])
        is_step = np.zeros(len(answer_of), dtype=bool)
        is_step[:steps_total] = True

        N, d_in, d_out = len(answer_of), 12, 20
        x = torch.zeros(N, d_in, device=self.device)
        c_step_mask = correct_m[answer_of] & is_step
        x[c_step_mask, 0] = 2.0  # feature present ONLY on correct answers (zero on wrong & prompts!)
        x[:, 1:] = 0.05 * torch.randn(N, d_in - 1, device=self.device)
        h = torch.randn(N, d_out, device=self.device) * 2.0
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 0.25)
        g = torch.ones(d_out, device=self.device)
        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        h_n = h.norm(dim=1, keepdim=True)
        orig_T = m0.to - h / h_n
        orig_L = m0.log_size - torch.log(h_n[:, 0])

        target, m_T, m_L = core.compute_stock_target(
            1, 0, 'feedforward', orig_T[:steps_total], orig_L[:steps_total],
            answer_of[:steps_total], correct_m, exclude_first_merge_turn=True,
        )
        # Force a clear turn ask with realistic C_{T,C} = 0.5 * C_T
        fake_delta = torch.zeros(d_out, device=self.device)
        fake_delta[1] = 0.05
        tgt = core.MatrixTarget(
            position=1, layer=0, kind='feedforward',
            gc_turn=6.0, chance_turn=2e-3, sigma_turn=0.8, delta_turn=fake_delta,
            gc_gain=1.0, chance_gain=1e-4, sigma_gain=0.0, delta_gain=0.0,
            turn_excluded_embedding=False, chance_turn_correct=1e-3, chance_gain_correct=5e-5,
        )
        prob_anchored = core.make_problem(
            x, h, y0, orig_T, orig_L, m_T, m_L, answer_of, is_step, correct_m,
            np.ones(n_members, dtype=bool), tgt, objective_mode='differential',
        )
        # Compare against unanchored (`c_mean_perp = 0.0`)
        prob_unanchored = dict(prob_anchored, c_mean_perp=0.0, c_mean_para=0.0)

        basis_a = core.build_preconditioner(prob_anchored, m0)
        ridge = float(basis_a[0].max() * basis_a[2].max()) * (2.0 ** -14)
        ch_a, _ = core.refine_io(prob_anchored, g, ridge, basis_a)
        ch_u, _ = core.refine_io(prob_unanchored, g, ridge, core.build_preconditioner(prob_unanchored, m0))

        det_a = core.eval_detailed(prob_anchored, core.MergeIO(y0 + x @ ch_a, h, g))
        det_u = core.eval_detailed(prob_anchored, core.MergeIO(y0 + x @ ch_u, h, g))
        # Correct-group-mean drift MUST be strictly smaller with the 1/C_{T,C} anchor!
        self.assertLess(det_a['corr_mean_turn_drift_rms'], 0.65 * det_u['corr_mean_turn_drift_rms'])

    def test_differential_refine_converges_under_1000x_ratio_and_is_deterministic(self) -> None:
        """Differential CG converges cleanly to <1e-3 grad ratio at C_T/C_L=1000x and repeats bit-for-bit."""
        n_members = 8
        correct_m = np.array([True, False] * 4)
        steps_per = [10] * n_members
        q_per = [4] * n_members
        steps_total = sum(steps_per)
        answer_of = np.concatenate([
            np.repeat(np.arange(n_members), steps_per),
            np.repeat(np.arange(n_members), q_per),
        ])
        is_step = np.zeros(len(answer_of), dtype=bool)
        is_step[:steps_total] = True

        N, d_in, d_out = len(answer_of), 16, 24
        x = torch.randn(N, d_in, device=self.device) * 0.4
        w_step_mask = (~correct_m[answer_of]) & is_step
        x[w_step_mask, 0] = 2.5
        x[~w_step_mask, 0] = 0.0
        h = torch.randn(N, d_out, device=self.device) * 2.0
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 0.3)
        g = torch.ones(d_out, device=self.device)
        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        h_n = h.norm(dim=1, keepdim=True)
        orig_T = m0.to - h / h_n
        orig_L = m0.log_size - torch.log(h_n[:, 0])

        base_t, m_T, m_L = core.compute_stock_target(
            1, 0, 'feedforward', orig_T[:steps_total], orig_L[:steps_total], answer_of[:steps_total], correct_m,
        )
        target = core.MatrixTarget(
            position=1, layer=0, kind='feedforward',
            gc_turn=5.0, chance_turn=1e-2, sigma_turn=0.8, delta_turn=base_t.delta_turn + 0.02,
            gc_gain=5.0, chance_gain=1e-5, sigma_gain=0.8, delta_gain=0.01,
            turn_excluded_embedding=False, chance_turn_correct=5e-3, chance_gain_correct=5e-6,
        )
        prob = core.make_problem(
            x, h, y0, orig_T, orig_L, m_T, m_L, answer_of, is_step, correct_m,
            np.ones(n_members, dtype=bool), target, objective_mode='differential',
        )
        basis = core.build_preconditioner(prob, core.MergeIO(y0, h, g))
        ridge = float(basis[0].max() * basis[2].max()) * (2.0 ** -12)

        ch1, st1 = core.refine_io(prob, g, ridge, basis)
        ch2, st2 = core.refine_io(prob, g, ridge, basis)
        self.assertLess(st1['grad_ratio'], 1e-3)
        self.assertTrue(torch.equal(ch1, ch2))
        self.assertEqual(st1['steps'], st2['steps'])

    def test_differential_solve_matrix_bf16_end_to_end(self) -> None:
        """End-to-end 2-fold held-out BF16 CV + full fit in differential mode repairs separable signal cleanly."""
        n_members = 8
        correct_m = np.array([True, False] * 4)
        steps_per = [12] * n_members
        q_per = [4] * n_members
        steps_total = sum(steps_per)
        answer_of = np.concatenate([
            np.repeat(np.arange(n_members), steps_per),
            np.repeat(np.arange(n_members), q_per),
        ])
        is_step = np.zeros(len(answer_of), dtype=bool)
        is_step[:steps_total] = True

        N, d_in, d_out = len(answer_of), 16, 24
        x = torch.randn(N, d_in, device=self.device) * 0.3
        w_step_mask = (~correct_m[answer_of]) & is_step
        x[w_step_mask, 0] = 3.0
        x[~w_step_mask, 0] = 0.0
        h = torch.randn(N, d_out, device=self.device) * 2.0
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 0.4)
        g = torch.ones(d_out, device=self.device)

        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        h_n = h.norm(dim=1, keepdim=True)
        orig_T = m0.to - h / h_n
        orig_L = m0.log_size - torch.log(h_n[:, 0])

        target, m_T, m_L = core.compute_stock_target(
            1, 0, 'feedforward', orig_T[:steps_total], orig_L[:steps_total], answer_of[:steps_total], correct_m,
        )
        cv_half = np.array([True, True, False, False, True, True, False, False])
        f0 = core.make_problem(x, h, y0, orig_T, orig_L, m_T, m_L, answer_of, is_step, correct_m, cv_half, target, objective_mode='differential')
        f1 = core.make_problem(x, h, y0, orig_T, orig_L, m_T, m_L, answer_of, is_step, correct_m, ~cv_half, target, objective_mode='differential')
        full_p = core.make_problem(x, h, y0, orig_T, orig_L, m_T, m_L, answer_of, is_step, correct_m, np.ones(n_members, dtype=bool), target, objective_mode='differential')

        realized, written, rec = core.solve_matrix_bf16([f0, f1], full_p, w, g)
        self.assertTrue(written)
        self.assertLess(rec['held_total_ratio'], 0.7)
        self.assertLess(rec['full_after']['data_loss'], rec['full_before']['data_loss'])
        self.assertLess(rec['full_after']['wrong_turn_rem_rms'], 0.5 * rec['full_before']['wrong_turn_rem_rms'])
        self.assertIn('loss_c_mean_perp', rec['full_after'])
        self.assertIn('cv_corr_mean_drift_rms', rec)
        core.verify_bf16_parity(realized)

    def test_iterative_multipass_autograd_and_variable_length_exactness(self) -> None:
        """Pass p>=2 differential + per-correct-answer Stock anchor matches exact float64 autograd & Eq.8 curvature even when response lengths differ from Stock."""
        n_members = 6
        correct_m = np.array([True, True, True, False, False, False])
        # Stock lengths vs Pass-2 newly generated lengths (intentionally DIFFERENT!)
        stock_steps = [8, 10, 7, 9, 11, 8]
        cur_steps = [12, 6, 9, 14, 7, 10]
        q_per = [4] * n_members
        N_st_steps = sum(stock_steps)
        N_cur_steps = sum(cur_steps)

        st_ans_steps = np.repeat(np.arange(n_members), stock_steps)
        cur_ans = np.concatenate([
            np.repeat(np.arange(n_members), cur_steps),
            np.repeat(np.arange(n_members), q_per),
        ])
        cur_is_step = np.zeros(len(cur_ans), dtype=bool)
        cur_is_step[:N_cur_steps] = True

        d_in, d_out = 12, 20
        # Immutable Stock baseline (different length!)
        x_st = torch.randn(N_st_steps, d_in, device=self.device, dtype=torch.float32)
        h_st = torch.randn(N_st_steps, d_out, device=self.device, dtype=torch.float32) * 2.5
        w0 = torch.randn(d_in, d_out, device=self.device, dtype=torch.float32) * 0.2
        g = torch.randn(d_out, device=self.device, dtype=torch.float32).abs() + 0.3
        x_st[~correct_m[st_ans_steps], 0] += 2.0
        m_st = core.MergeIO(x_st @ w0, h_st, g)
        hn_st = h_st.norm(dim=1, keepdim=True)
        st_T = m_st.to - h_st / hn_st
        st_L = m_st.log_size - torch.log(hn_st[:, 0])
        target, stock_m_T, stock_m_L = core.compute_stock_target(
            1, 0, 'feedforward', st_T, st_L, st_ans_steps, correct_m, exclude_first_merge_turn=True,
        )

        # Pass-2 trajectories with DIFFERENT lengths & mutated start weights w_prev
        N_cur = len(cur_ans)
        x_cur = torch.randn(N_cur, d_in, device=self.device, dtype=torch.float32)
        h_cur = torch.randn(N_cur, d_out, device=self.device, dtype=torch.float32) * 2.5
        w_prev = w0 + 0.03 * torch.randn_like(w0)
        y0_cur = x_cur @ w_prev
        m_prev = core.MergeIO(y0_cur, h_cur, g)
        hn_cur = h_cur.norm(dim=1, keepdim=True)
        stay_T = m_prev.to - h_cur / hn_cur
        stay_L = m_prev.log_size - torch.log(hn_cur[:, 0])
        cur_m_T, cur_m_L = core.compute_member_means(
            stay_T[:N_cur_steps], stay_L[:N_cur_steps], cur_ans[:N_cur_steps], n_members,
        )

        h_arr = h_cur + 0.04 * torch.randn_like(h_cur)
        prob = core.make_problem(
            x_cur, h_arr, y0_cur, stay_T, stay_L, stock_m_T, stock_m_L,
            cur_ans, cur_is_step, correct_m, np.ones(n_members, dtype=bool), target,
            step_scale=0.2971, objective_mode='differential',
            cur_member_mean_T=cur_m_T, cur_member_mean_L=cur_m_L,
            per_correct_stock_anchor=True,
        )
        self.assertTrue(prob['per_correct_stock_anchor'])

        # Exact float64 PyTorch autograd parity across EVERY matrix element!
        ridge = 0.2
        change = 0.015 * torch.randn_like(w_prev)
        m_at = core.MergeIO(y0_cur + x_cur @ change, h_arr, g)
        dh_ana = core.downhill_direction(prob, m_at, change, ridge)

        ch_ad = change.double().detach().clone().requires_grad_(True)
        y_ad = y0_cur.double() + x_cur.double() @ ch_ad
        rms_ad = torch.sqrt((y_ad * y_ad).mean(1, keepdim=True) + core.NORM_EPSILON)
        merged_ad = h_arr.double() + g.double() * (y_ad / rms_ad)
        sz_ad = merged_ad.norm(dim=1, keepdim=True).clamp_min(1e-12)
        to_ad = merged_ad / sz_ad
        ls_ad = torch.log(sz_ad[:, 0])
        wr, cr, pr = prob['w_rows'], prob['corr_step_rows'], prob['prompt_rows']
        Tw = (prob['w_row_wt'].unsqueeze(0) @ (to_ad[wr] - prob['h_unit'][wr].double())).squeeze(0)
        Tc = (prob['c_row_wt'].unsqueeze(0) @ (to_ad[cr] - prob['h_unit'][cr].double())).squeeze(0)
        Lw = (prob['w_row_wt'] * (ls_ad[wr] - prob['h_log'][wr].double())).sum()
        Lc = (prob['c_row_wt'] * (ls_ad[cr] - prob['h_log'][cr].double())).sum()
        ecT = (prob['c_pool'] @ (to_ad[cr] - prob['h_unit'][cr].double())) - prob['stock_corr_member_T']
        ecL = (prob['c_pool'] @ (ls_ad[cr] - prob['h_log'][cr].double())) - prob['stock_corr_member_L']
        loss_ad = (
            prob['w_perp'] * ((Tw - Tc - prob['target_diff_T']) ** 2).sum()
            + prob['w_para'] * ((Lw - Lc - prob['target_diff_L']) ** 2)
            + prob['c_mean_perp'] * ((Tc - prob['orig_T_c']) ** 2).sum()
            + prob['c_mean_para'] * ((Lc - prob['orig_L_c']) ** 2)
            + prob['stay_w_perp'] * (ecT ** 2).sum() / prob['n_correct']
            + prob['stay_w_para'] * (ecL ** 2).sum() / prob['n_correct']
            + prob['stay_w_perp'] * ((to_ad[cr] - prob['stay_d_target'][cr].double()) ** 2).sum() / len(cr)
            + prob['stay_w_para'] * ((ls_ad[cr] - prob['stay_l_target'][cr].double()) ** 2).sum() / len(cr)
            + prob['stay_w_perp'] * ((to_ad[pr] - prob['stay_d_target'][pr].double()) ** 2).sum() / len(pr)
            + prob['stay_w_para'] * ((ls_ad[pr] - prob['stay_l_target'][pr].double()) ** 2).sum() / len(pr)
            + ridge * (ch_ad ** 2).sum()
        )
        val_fast = core.eval_fast(prob, m_at, float((change ** 2).double().sum()), ridge)
        val_det = core.eval_detailed(prob, m_at)['data_loss'] + ridge * float((change ** 2).double().sum())
        self.assertAlmostEqual(val_fast, float(loss_ad.item()), places=4)
        self.assertAlmostEqual(val_fast, val_det, places=9)

        (grad_ad,) = torch.autograd.grad(loss_ad, ch_ad)
        dh_ad = -0.5 * grad_ad
        rel_err = float((dh_ana.double() - dh_ad).norm() / dh_ad.norm().clamp_min(1e-12))
        self.assertLess(rel_err, 5e-5)

        # Eq. 8 curvature strictly lowers exact objective along downhill direction
        curv = core.directional_curvature(prob, m_at, dh_ana, x_cur @ dh_ana, ridge)
        self.assertGreater(curv, 0.0)
        alpha = float((dh_ana * dh_ana).double().sum()) / curv
        l1 = core.eval_fast(prob, core.MergeIO(y0_cur + x_cur @ (change + alpha * dh_ana), h_arr, g),
                            float(((change + alpha * dh_ana) ** 2).double().sum()), ridge)
        self.assertLess(l1, val_fast)

    def test_iterative_contraction_and_overshoot_pullback(self) -> None:
        """At eta=0.3: Pass 1 asks 0.3*delta; Pass 2 at 50% closed asks 0.15*delta; Pass 2 at 120% overshoot pulls BACK by -0.06*delta."""
        n_members = 4
        correct_m = np.array([True, True, False, False])
        ans = np.concatenate([np.repeat(np.arange(4), 6), np.repeat(np.arange(4), 2)])
        is_step = np.zeros(len(ans), dtype=bool)
        is_step[:24] = True
        d_in, d_out = 8, 12
        x = torch.randn(len(ans), d_in, device=self.device)
        h = torch.randn(len(ans), d_out, device=self.device) * 2.0
        w = torch.randn(d_in, d_out, device=self.device) * 0.2
        g = torch.ones(d_out, device=self.device)
        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        ot = m0.to - h / hn
        ol = m0.log_size - torch.log(hn[:, 0])
        stock_m_T, stock_m_L = core.compute_member_means(ot[:24], ol[:24], ans[:24], 4)

        delta_vec = torch.zeros(d_out, device=self.device)
        delta_vec[0] = 0.10
        tgt = core.MatrixTarget(
            position=1, layer=0, kind='feedforward',
            gc_turn=6.0, chance_turn=1e-3, sigma_turn=1.0, delta_turn=delta_vec,
            gc_gain=6.0, chance_gain=1e-4, sigma_gain=1.0, delta_gain=0.05,
            turn_excluded_embedding=False, chance_turn_correct=5e-4, chance_gain_correct=5e-5,
        )
        eta = 0.3
        stock_diff_T = (stock_m_T[~correct_m].double().mean(0) - stock_m_T[correct_m].double().mean(0))
        stock_diff_L = float(stock_m_L[~correct_m].double().mean() - stock_m_L[correct_m].double().mean())

        # Pass 1 (cur == stock): target - cur == +eta * delta
        p1 = core.make_problem(
            x, h, y0, ot, ol, stock_m_T, stock_m_L, ans, is_step, correct_m, np.ones(4, dtype=bool), tgt,
            step_scale=eta, objective_mode='differential', cur_member_mean_T=stock_m_T, cur_member_mean_L=stock_m_L,
            per_correct_stock_anchor=True,
        )
        self.assertAlmostEqual(float((p1['target_diff_T'] - stock_diff_T)[0]), 0.03, places=6)
        self.assertAlmostEqual(p1['target_diff_L'] - stock_diff_L, 0.015, places=6)

        # Pass 2 (already closed 50% of delta): target - cur == +0.5 * eta * delta
        cur50_T = stock_m_T.clone(); cur50_T[~correct_m] += 0.5 * delta_vec
        cur50_L = stock_m_L.clone(); cur50_L[~correct_m] += 0.5 * 0.05
        p2 = core.make_problem(
            x, h, y0, ot, ol, stock_m_T, stock_m_L, ans, is_step, correct_m, np.ones(4, dtype=bool), tgt,
            step_scale=eta, objective_mode='differential', cur_member_mean_T=cur50_T, cur_member_mean_L=cur50_L,
            per_correct_stock_anchor=True,
        )
        cur50_diff_T = cur50_T[~correct_m].double().mean(0) - cur50_T[correct_m].double().mean(0)
        self.assertAlmostEqual(float((p2['target_diff_T'] - cur50_diff_T)[0]), 0.015, places=6)

        # Pass 2 (OVERSHOT to 120% of delta): target - cur == -0.2 * eta * delta (automatic pullback!)
        cur120_T = stock_m_T.clone(); cur120_T[~correct_m] += 1.2 * delta_vec
        cur120_L = stock_m_L.clone(); cur120_L[~correct_m] += 1.2 * 0.05
        p_over = core.make_problem(
            x, h, y0, ot, ol, stock_m_T, stock_m_L, ans, is_step, correct_m, np.ones(4, dtype=bool), tgt,
            step_scale=eta, objective_mode='differential', cur_member_mean_T=cur120_T, cur_member_mean_L=cur120_L,
            per_correct_stock_anchor=True,
        )
        cur120_diff_T = cur120_T[~correct_m].double().mean(0) - cur120_T[correct_m].double().mean(0)
        self.assertAlmostEqual(float((p_over['target_diff_T'] - cur120_diff_T)[0]), -0.006, places=6)

    def test_per_correct_stock_anchor_restores_opposite_sign_drift(self) -> None:
        """When two correct answers drifted +v and -v (zero group-mean shift!), per_correct_stock_anchor restores both toward Stock."""
        n_members = 4
        correct_m = np.array([True, True, False, False])
        ans = np.concatenate([np.repeat(np.arange(4), 8), np.repeat(np.arange(4), 2)])
        is_step = np.zeros(len(ans), dtype=bool)
        is_step[:32] = True
        d_in, d_out = 10, 16
        x = torch.randn(len(ans), d_in, device=self.device) * 0.2
        x[ans == 0, 0] = 2.5   # correct answer 0 distinguishing feature
        x[ans == 1, 1] = 2.5   # correct answer 1 distinguishing feature
        h = torch.randn(len(ans), d_out, device=self.device) * 2.0
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 0.25)
        g = torch.ones(d_out, device=self.device)
        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        cur_T = m0.to - h / hn
        cur_L = m0.log_size - torch.log(hn[:, 0])
        cur_m_T, cur_m_L = core.compute_member_means(cur_T[:32], cur_L[:32], ans[:32], 4)

        # Immutable Stock means had opposite-sign +/-v offset on correct 0 vs correct 1 (group mean IDENTICAL!)
        stock_m_T = cur_m_T.clone()
        v = torch.zeros(d_out, device=self.device); v[2] = 0.08
        stock_m_T[0] -= v
        stock_m_T[1] += v
        stock_m_L = cur_m_L.clone()
        tgt = core.MatrixTarget(
            position=1, layer=0, kind='feedforward',
            gc_turn=1.0, chance_turn=1e-3, sigma_turn=0.0, delta_turn=torch.zeros(d_out, device=self.device),
            gc_gain=1.0, chance_gain=1e-4, sigma_gain=0.0, delta_gain=0.0,
            turn_excluded_embedding=False, chance_turn_correct=5e-4, chance_gain_correct=5e-5,
        )
        prob_off = core.make_problem(
            x, h, y0, cur_T, cur_L, stock_m_T, stock_m_L, ans, is_step, correct_m, np.ones(4, dtype=bool), tgt,
            step_scale=0.3, objective_mode='differential', cur_member_mean_T=cur_m_T, cur_member_mean_L=cur_m_L,
            per_correct_stock_anchor=False,
        )
        prob_on = core.make_problem(
            x, h, y0, cur_T, cur_L, stock_m_T, stock_m_L, ans, is_step, correct_m, np.ones(4, dtype=bool), tgt,
            step_scale=0.3, objective_mode='differential', cur_member_mean_T=cur_m_T, cur_member_mean_L=cur_m_L,
            per_correct_stock_anchor=True,
        )
        # Without per_correct_stock_anchor, group mean is 0 and local trust region is 0 -> ZERO gradient!
        self.assertLess(float(core.downhill_direction(prob_off, m0, torch.zeros_like(w), 0.0).abs().max()), 1e-5)
        # With per_correct_stock_anchor, strong restoring gradient reduces individual Stock drift!
        basis = core.build_preconditioner(prob_on, m0)
        ridge = float(basis[0].max() * basis[2].max()) * (2.0 ** -14)
        ch, _ = core.refine_io(prob_on, g, ridge, basis)
        det0 = core.eval_detailed(prob_on, m0)
        det1 = core.eval_detailed(prob_on, core.MergeIO(y0 + x @ ch, h, g))
        # Equal weight on local trust region & per-correct Stock anchor pulls individual drift ~halfway back in 1 pass!
        self.assertGreater(det0['corr_indiv_stock_drift_rms'], 0.05)
        self.assertLess(det1['corr_indiv_stock_drift_rms'], 0.70 * det0['corr_indiv_stock_drift_rms'])

    def test_half0_j_nat_pure_computational_stopping(self) -> None:
        """Purely computational Half-0 J_nat has stay==0 at Stock, drops on clean repair, and rises on correct drift."""
        rng = np.random.default_rng(123)
        M, K, D = 10, 8, 16
        correct_m = np.array([True] * 5 + [False] * 5)
        stock_T = rng.normal(scale=0.01, size=(M, K, D))
        stock_L = rng.normal(scale=0.005, size=(M, K))
        stock_T[correct_m, :, 0] += 0.12
        stock_L[correct_m, :] += 0.04

        ref = core.compute_half0_j_nat_reference(stock_T, stock_L, correct_m, exclude_first_merge_turn=True)
        self.assertEqual(float(ref['sigT'][0]), 0.0)
        jn0 = core.evaluate_half0_j_nat(ref, stock_T, stock_L)
        self.assertAlmostEqual(jn0['stay_T'], 0.0, places=12)
        self.assertAlmostEqual(jn0['stay_L'], 0.0, places=12)
        self.assertGreater(jn0['j_nat'], 0.5)

        # Clean repair: wrong moves halfway toward correct, correct stays untouched -> J_nat drops cleanly!
        clean_T = stock_T.copy(); clean_L = stock_L.copy()
        clean_T[~correct_m, :, 0] += 0.06
        clean_L[~correct_m, :] += 0.02
        jn_clean = core.evaluate_half0_j_nat(ref, clean_T, clean_L)
        self.assertLess(jn_clean['j_nat'], 0.5 * jn0['j_nat'])
        self.assertAlmostEqual(jn_clean['stay_T'], 0.0, places=12)

        # Off-manifold overshoot: correct answers drift opposite signs (+/-0.06) -> J_nat strictly rises above jn_clean!
        bad_T = clean_T.copy(); bad_L = clean_L.copy()
        bad_T[0:2, :, 1] += 0.06
        bad_T[2:5, :, 1] -= 0.06
        jn_bad = core.evaluate_half0_j_nat(ref, bad_T, bad_L)
        self.assertGreater(jn_bad['j_nat'], jn_clean['j_nat'])
        self.assertGreater(jn_bad['stay_cindiv_T'], 4.0)
        # Larger off-manifold drift (+/-0.35) -> J_nat rises strictly above Stock too!
        worse_T = clean_T.copy()
        worse_T[0:2, :, 1] += 0.35
        worse_T[2:5, :, 1] -= 0.35
        jn_worse = core.evaluate_half0_j_nat(ref, worse_T, bad_L)
        self.assertGreater(jn_worse['j_nat'], jn0['j_nat'])

    def test_multipass_refine_1000x_deterministic_and_gguf_readback(self) -> None:
        """Multi-pass CG converges to <1e-3 at 1000x radial ratio, repeats bit-for-bit, and _write_gguf_matrix/matrix_in round-trips bit-exact."""
        n_members = 8
        correct_m = np.array([True, False] * 4)
        ans = np.concatenate([np.repeat(np.arange(n_members), 10), np.repeat(np.arange(n_members), 4)])
        is_step = np.zeros(len(ans), dtype=bool); is_step[:80] = True
        d_in, d_out = 16, 24
        x = torch.randn(len(ans), d_in, device=self.device) * 0.4
        x[(~correct_m[ans]) & is_step, 0] = 2.5
        x[~((~correct_m[ans]) & is_step), 0] = 0.0
        h = torch.randn(len(ans), d_out, device=self.device) * 2.0
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 0.3)
        g = torch.ones(d_out, device=self.device)
        y0 = x @ w; m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        ot, ol = m0.to - h / hn, m0.log_size - torch.log(hn[:, 0])
        base_t, m_T, m_L = core.compute_stock_target(1, 0, 'feedforward', ot[:80], ol[:80], ans[:80], correct_m)
        target = core.MatrixTarget(
            position=1, layer=0, kind='feedforward',
            gc_turn=5.0, chance_turn=1e-2, sigma_turn=0.8, delta_turn=base_t.delta_turn + 0.02,
            gc_gain=5.0, chance_gain=1e-5, sigma_gain=0.8, delta_gain=0.01,
            turn_excluded_embedding=False, chance_turn_correct=5e-3, chance_gain_correct=5e-6,
        )
        prob = core.make_problem(
            x, h, y0, ot, ol, m_T, m_L, ans, is_step, correct_m, np.ones(n_members, dtype=bool), target,
            step_scale=0.2971, objective_mode='differential',
            cur_member_mean_T=m_T, cur_member_mean_L=m_L, per_correct_stock_anchor=True,
        )
        basis = core.build_preconditioner(prob, m0)
        ridge = float(basis[0].max() * basis[2].max()) * (2.0 ** -12)
        ch1, st1 = core.refine_io(prob, g, ridge, basis)
        ch2, st2 = core.refine_io(prob, g, ridge, basis)
        self.assertLess(st1['grad_ratio'], 1e-3)
        self.assertTrue(torch.equal(ch1, ch2))

        # Bit-exact GGUF BF16 write + matrix_in readback (verifies Pass p>=2 starting weight loader!)
        realized = core.rounded_bf16_exact(w + ch1)
        with tempfile.TemporaryDirectory() as td:
            fake_gguf = Path(td) / 'fake.gguf'
            raw_bytes = to_bf16(w.detach().cpu().numpy().ravel(order='F')).tobytes()
            header = b'\x00' * 64
            fake_gguf.write_bytes(header + raw_bytes)
            binding = dict(name='blk.0.ffn_down.weight', native_type='bf16', shape=[d_in, d_out], offset_bytes=64, bytes=len(raw_bytes))
            exp._write_gguf_matrix(fake_gguf, binding, realized)
            loaded = exp.matrix_in(fake_gguf, binding).to(self.device)
            self.assertTrue(torch.equal(loaded, realized))

    def test_first_merge_excludes_turn_on_multipass_anchors(self) -> None:
        """Regression for Reviewer Blocker 1: at 0a (exclude_first_merge_turn=True), Pass p>=2 raw token-embedding turn shifts produce ZERO turn anchor loss/gradient."""
        n_members = 8
        correct_m = np.array([True, False] * 4)
        ans = np.concatenate([np.repeat(np.arange(n_members), 8), np.repeat(np.arange(n_members), 3)])
        is_step = np.zeros(len(ans), dtype=bool); is_step[:64] = True
        d_in, d_out = 10, 16
        x = torch.randn(len(ans), d_in, device=self.device) * 0.4
        h = torch.randn(len(ans), d_out, device=self.device) * 2.0
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 0.3)
        g = torch.ones(d_out, device=self.device)
        y0 = x @ w; m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        cur_T, cur_L = m0.to - h / hn, m0.log_size - torch.log(hn[:, 0])
        cur_m_T, cur_m_L = core.compute_member_means(cur_T[:64], cur_L[:64], ans[:64], n_members)

        # Simulate Pass p>=2 regenerated Half 0 where raw token embeddings shifted 0a's turn on correct answers
        # (leaving radial log-gain and prompts unchanged!)
        stock_m_T = cur_m_T.clone()
        stock_m_T[correct_m, 0] += 0.08
        stock_m_T[0, 1] -= 0.05
        stock_m_L = cur_m_L.clone()
        target0 = core.MatrixTarget(
            position=0, layer=0, kind='attention',
            gc_turn=25.0, chance_turn=1e-4, sigma_turn=0.0, delta_turn=torch.zeros(d_out, device=self.device),
            gc_gain=0.5, chance_gain=1e-4, sigma_gain=0.0, delta_gain=0.0,
            turn_excluded_embedding=True, chance_turn_correct=5e-5, chance_gain_correct=5e-5,
        )
        cv_half = np.array([True, True, False, False, True, True, False, False])
        f0 = core.make_problem(
            x, h, y0, cur_T, cur_L, stock_m_T, stock_m_L, ans, is_step, correct_m, cv_half, target0,
            step_scale=0.2971, objective_mode='differential',
            cur_member_mean_T=cur_m_T, cur_member_mean_L=cur_m_L, per_correct_stock_anchor=True,
        )
        f1 = core.make_problem(
            x, h, y0, cur_T, cur_L, stock_m_T, stock_m_L, ans, is_step, correct_m, ~cv_half, target0,
            step_scale=0.2971, objective_mode='differential',
            cur_member_mean_T=cur_m_T, cur_member_mean_L=cur_m_L, per_correct_stock_anchor=True,
        )
        fp = core.make_problem(
            x, h, y0, cur_T, cur_L, stock_m_T, stock_m_L, ans, is_step, correct_m, np.ones(n_members, dtype=bool), target0,
            step_scale=0.2971, objective_mode='differential',
            cur_member_mean_T=cur_m_T, cur_member_mean_L=cur_m_L, per_correct_stock_anchor=True,
        )
        self.assertEqual(fp['c_mean_perp'], 0.0)
        self.assertEqual(fp['c_indiv_perp'], 0.0)
        self.assertGreater(fp['c_mean_para'], 0.0)
        self.assertGreater(fp['c_indiv_para'], 0.0)
        det = core.eval_detailed(fp, m0)
        self.assertEqual(det['loss_c_mean_perp'], 0.0)
        self.assertEqual(det['loss_c_indiv_perp'], 0.0)
        self.assertLess(float(core.downhill_direction(fp, m0, torch.zeros_like(w), 0.0).abs().max()), 1e-4)
        realized, written, _ = core.solve_matrix_bf16([f0, f1], fp, w, g)
        self.assertFalse(written)
        self.assertTrue(torch.equal(realized, w))

    def test_ridge_search_walks_past_high_ridge_bf16_hump(self) -> None:
        """Regression for Reviewer Blocker 2: walks past high-ridge dominant-mode / BF16 rounding hump at k=0..6 to find deep discriminative basin."""
        n_members = 8
        correct_m = np.array([True, False] * 4)
        ans = np.concatenate([np.repeat(np.arange(n_members), 12), np.repeat(np.arange(n_members), 4)])
        is_step = np.zeros(len(ans), dtype=bool); is_step[:96] = True
        d_in, d_out = 16, 24

        # Dominant high-eigenvalue shared background feature (x[:, 0] ~ 25.0) inflates `top` by ~600x,
        # while the true discriminative wrong-vs-correct feature sits on x[:, 1] (~ 2.0) -> true optimum at weak ridge k >= 8!
        x = torch.randn(len(ans), d_in, device=self.device) * 0.15
        x[:, 0] = 25.0 + 0.5 * torch.randn(len(ans), device=self.device)
        w_mask = (~correct_m[ans]) & is_step
        x[w_mask, 1] = 2.0
        x[~w_mask, 1] = 0.0
        h = torch.randn(len(ans), d_out, device=self.device) * 2.0
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 0.6)
        g = torch.ones(d_out, device=self.device)
        y0 = x @ w; m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        ot, ol = m0.to - h / hn, m0.log_size - torch.log(hn[:, 0])
        base_t, m_T, m_L = core.compute_stock_target(1, 0, 'feedforward', ot[:96], ol[:96], ans[:96], correct_m)
        # Supply a clean separable turn ask so k=0..4 sits inside dominant-mode / BF16 rounding plateau
        # while weak ridge k >= 8 resolves the x[:, 1] discriminative direction!
        ask_vec = torch.zeros(d_out, device=self.device)
        ask_vec[2] = 0.08
        target = core.MatrixTarget(
            position=1, layer=0, kind='feedforward',
            gc_turn=6.0, chance_turn=1e-3, sigma_turn=0.8, delta_turn=ask_vec,
            gc_gain=1.0, chance_gain=max(base_t.chance_gain, 1e-4), sigma_gain=0.0, delta_gain=0.0,
            turn_excluded_embedding=False, chance_turn_correct=5e-4, chance_gain_correct=5e-5,
        )
        # Add realistic upstream arriving drift on h (just like drifted 14a!)
        h_arr = h + 0.02 * torch.randn_like(h)
        cv_half = np.array([True, True, False, False, True, True, False, False])
        f0 = core.make_problem(
            x, h_arr, y0, ot, ol, m_T, m_L, ans, is_step, correct_m, cv_half, target,
            step_scale=0.2971, objective_mode='differential', cur_member_mean_T=m_T, cur_member_mean_L=m_L,
            per_correct_stock_anchor=True,
        )
        f1 = core.make_problem(
            x, h_arr, y0, ot, ol, m_T, m_L, ans, is_step, correct_m, ~cv_half, target,
            step_scale=0.2971, objective_mode='differential', cur_member_mean_T=m_T, cur_member_mean_L=m_L,
            per_correct_stock_anchor=True,
        )
        fp = core.make_problem(
            x, h_arr, y0, ot, ol, m_T, m_L, ans, is_step, correct_m, np.ones(n_members, dtype=bool), target,
            step_scale=0.2971, objective_mode='differential', cur_member_mean_T=m_T, cur_member_mean_L=m_L,
            per_correct_stock_anchor=True,
        )
        realized, written, rec = core.solve_matrix_bf16([f0, f1], fp, w, g)
        self.assertTrue(written)
        self.assertGreaterEqual(rec['ridge_exp'], 8.0)
        self.assertLess(rec['held_total_ratio'], 0.85)
        self.assertLess(rec['held_plain_ratio'], 0.85)
        self.assertGreaterEqual(rec['held_rounding'], 0.0)
        core.verify_bf16_parity(realized)

    def test_compact_half0_io_means_roundtrip_exact_j_nat(self) -> None:
        """Regression for Reviewer Blocker 3: compact half0-io-means.npz reproduces evaluate_half0_j_nat bit-for-bit."""
        rng = np.random.default_rng(99)
        correct_m = np.array([True] * 5 + [False] * 5)
        stock_T = rng.normal(scale=0.01, size=(10, 70, 16))
        stock_L = rng.normal(scale=0.005, size=(10, 70))
        stock_T[correct_m, :, 0] += 0.10
        cur_T = stock_T.copy(); cur_T[~correct_m, :, 0] += 0.04
        cur_L = stock_L.copy()
        ref = core.compute_half0_j_nat_reference(stock_T, stock_L, correct_m, exclude_first_merge_turn=True)
        jn_mem = core.evaluate_half0_j_nat(ref, cur_T, cur_L)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'half0-io-means.npz'
            np.savez(p, ids=np.array([f'a{i}' for i in range(10)]), mean_T=cur_T, mean_L=cur_L, steps=np.full(10, 50))
            z = np.load(p)
            jn_disk = core.evaluate_half0_j_nat(ref, z['mean_T'], z['mean_L'])
        for k, v in jn_mem.items():
            self.assertEqual(v, jn_disk[k])

    def test_trace_stop_requires_individual_fit_coverage_and_preservation(self) -> None:
        # Same donor mean, radically different paths. Include both between-answer and
        # within-answer cancellation; real files feed the scorer and real checkpoint selector.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock, cur = root / 'stock', root / 'edited'
            stock.mkdir()
            cur.mkdir()
            order = [(0, 0, 'attention'), (1, 0, 'feedforward')]
            base = np.array([-.01, .01] + [-1.] * 6 + [0.], dtype='<f4')
            for folder in (stock, cur):
                for _, layer, kind in order:
                    np.zeros((9, 1536), dtype='<f4').tofile(folder / f'turn-{kind}-{layer}.f32')
                    base.tofile(folder / f'gain-{kind}-{layer}.f32')
            for name, wrong, unsupported, damage, c0_drift, success, promote in (
                ('exact', [0.] * 6, False, None, False, True, True),
                # Each clean donor is .02 from the other, not .01 from their mean.
                ('inside clean spread', [.015] * 6, False, None, False, True, True),
                ('outside clean spread', [.025] * 6, False, None, False, False, True),
                ('opposing answers', [-1., -1., .5, .5, .5, .5], False, None, False, False, True),
                ('opposing steps', [-.5, .5] * 3, False, None, False, False, True),
                ('no support', [0.] * 6, True, None, False, False, True),
                # Correct/prompt drift is reported as read-only diagnostic (protected_traces_preserved=False),
                # NEVER a veto gate that blocks checkpoint promotion or stopping (Marcos, Nov 12/15/30).
                ('correct drift diagnostic only', [0.] * 6, False, 0, False, True, True),
                ('prompt drift diagnostic only', [0.] * 6, False, 8, False, True, True),
                # Untouched 0a control violation MUST still block promotion and stopping.
                ('0a control violation', [0.] * 6, False, None, True, False, False),
            ):
                with self.subTest(case=name):
                    g = base.copy()
                    g[2:8] = wrong
                    if damage is not None:
                        g[damage] += 1.
                    g.tofile(cur / 'gain-feedforward-0.f32')
                    g0 = base.copy()
                    if c0_drift:
                        g0[0] += 0.1
                    g0.tofile(cur / 'gain-attention-0.f32')
                    loc = dict(offsets=[(0, 1), (1, 2), (2, 4), (4, 6), (6, 8)],
                               c_m=[0, 1], w_m=[2, 3, 4], gamma=np.r_[0., 0., np.ones(6)],
                               donor_global_rows=np.tile([0, 1], (8, 1)))
                    if unsupported:
                        loc['gamma'][6:] = 0.
                        g[6:8] = base[6:8]
                        g.tofile(cur / 'gain-feedforward-0.f32')
                    summary = exp._evaluate_localized_half0_dirs(stock, cur, order, 8, loc)
                    initial = summary['mean_initial_distance_between_wrong_and_correct']
                    decision = exp.apply_wrong_to_correct_trace_stop_decision(
                        stopping_mode=exp.CANONICAL_TRACE_STOP_SIGNAL, run_dir=root, pass_idx=1,
                        step_trace_summary=summary, initial_distance_to_correct_answer_trace=initial,
                        best_distance_to_correct_answer_trace=initial, best_reached_correct_resolution=False,
                        consecutive_steps_without_getting_closer=0, pass_model=cur/'candidate.gguf',
                        pass_model_sha='edited', pass_edit_doc=dict(matrices_written=1, total_changed_values=1),
                        eval_h0_dir=cur, eval_bg_dir=None, cur_model=stock/'model.gguf', cur_model_sha='stock',
                        cur_eval_h0_dir=None, cur_eval_bg_dir=None, best_pass=0, best_j_loc=initial,
                        best_model_path=None, best_edit_doc=None, improved_over_original_wrong_trace=False)
                    self.assertEqual(decision['stop_signal']['wrong_answers_with_support'], 2 if unsupported else 3)
                    self.assertEqual(decision['stop_signal']['wrong_answers_total'], 3)
                    self.assertFalse(summary['background_preservation_measured'])
                    if damage is not None:
                        self.assertFalse(summary['protected_traces_preserved'])
                    self.assertEqual(decision['stop_signal']['control_0a_exact'], not c0_drift)
                    self.assertEqual(decision['stop_reason'] == exp.CANONICAL_TRACE_STOP_SIGNAL, success)
                    self.assertEqual(decision['best_model_path'], cur/'candidate.gguf' if promote else None)
                    # Control-0a rejection is not a geometric stall: both facts must survive this decision.
                    self.assertEqual(decision['consecutive_steps_without_getting_closer'], 0)
                    self.assertEqual(decision['best_observed_distance'], summary['mean_distance_to_correct_answer_trace'])
                    if name == 'outside clean spread':
                        # An earlier unsafe exact match set the observed minimum, never the eligible best.
                        follow = exp.evaluate_wrong_to_correct_trace_stop_signal(
                            step_trace_summary=summary, initial_distance_to_correct_answer_trace=initial,
                            best_distance_to_correct_answer_trace=initial, best_observed_distance=0.,
                            consecutive_steps_without_getting_closer=1, matrices_written=1,
                            total_changed_values=1, weights_changed=True)
                        self.assertTrue(follow['eligible_progress'])
                        self.assertFalse(follow['step_moved_closer_to_correct_trace'])
                        self.assertEqual(follow['stop_reason'], 'wrong_trace_stopped_getting_closer_to_correct_trace')

    def test_control_rejects_nonfinite_component_before_merging(self):
        turn = np.zeros((2, 3))
        gain = np.zeros(2)
        for source in ('half0', 'background'):
            for channel in ('turn', 'gain'):
                for value in (np.nan, np.inf, -np.inf):
                    with self.subTest(source=source, channel=channel, value=value):
                        half = [turn.copy(), gain.copy()]
                        bg = [turn.copy(), gain.copy()]
                        changed = half if source == 'half0' else bg
                        component = changed[0] if channel == 'turn' else changed[1]
                        component.flat[:2] = [0.5, value]
                        with self.assertRaisesRegex(ValueError, 'Non-finite ' + channel):
                            core.evaluate_localized_half0_objective_matrix(
                                turn, gain, *half, 2, {}, exclude_merge=True,
                                bg_orig_turn=turn, bg_orig_gain=gain, bg_cur_turn=bg[0], bg_cur_gain=bg[1])
        row = core.evaluate_localized_half0_objective_matrix(
            turn, gain, turn, gain, 2, {}, exclude_merge=True,
            bg_orig_turn=turn, bg_orig_gain=gain, bg_cur_turn=turn + .25, bg_cur_gain=gain - .5)
        self.assertEqual((row['max_abs_turn_diff'], row['max_abs_gain_diff']), (.25, .5))

    def test_background_only_nonfinite_0a_cannot_reach_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            stock, edited = Path(tmp) / 'stock', Path(tmp) / 'background'
            stock.mkdir()
            edited.mkdir()
            arrays = {'turn': np.zeros((2, 1536), dtype='<f4'), 'gain': np.zeros(2, dtype='<f4')}
            for channel, data in arrays.items():
                data.tofile(stock / f'{channel}-attention-0.f32')
            for channel in arrays:
                for value in (np.nan, np.inf, -np.inf):
                    with self.subTest(channel=channel, value=value):
                        for name, data in arrays.items():
                            current = data.copy()
                            if name == channel:
                                current.flat[1] = value
                            current.tofile(edited / f'{name}-attention-0.f32')
                        with self.assertRaisesRegex(ValueError, 'Non-finite ' + channel):
                            exp._evaluate_localized_half0_dirs(
                                stock, stock, [(0, 0, 'attention')], 2, {},
                                stock_bg_dir=stock, cur_bg_dir=edited)
                        control = dict(max_abs_turn_diff=0., max_abs_gain_diff=0.)
                        control[f'max_abs_{channel}_diff'] = value
                        with self.assertRaisesRegex(ValueError, 'invalid 0a measurement'):
                            exp.summarize_localized_trace_blocks([control], {})

    def test_background_enrollment_requires_complete_rows_at_every_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            stock, edited, bg_stock, bg_edited = [Path(tmp) / name for name in ('s', 'e', 'bs', 'be')]
            order = [(0, 0, 'attention'), (1, 0, 'feedforward')]
            turn = np.zeros((4, 1536), dtype='<f4')
            gain = np.zeros(4, dtype='<f4')
            loc = dict(offsets=[(i, i + 1) for i in range(4)], c_m=[0, 1], w_m=[2, 3],
                       gamma=np.array([0., 0., 1., 1.]), donor_global_rows=np.tile([0, 1], (4, 1)))
            for folder in (stock, edited, bg_stock, bg_edited):
                folder.mkdir()
                for _, _, kind in order:
                    block = turn.copy()
                    if kind == 'feedforward' and folder in (stock, edited):
                        block[:, 0] = [-1, 1, 6, 6] if folder == stock else [-1, 1, 0, 0]
                    block.tofile(folder / f'turn-{kind}-0.f32')
                    gain.tofile(folder / f'gain-{kind}-0.f32')

            def read(original=bg_stock, current=bg_edited, members=np.arange(4), **kwargs):
                return exp._evaluate_localized_half0_dirs(
                    stock, edited, order, 4, loc, stock_bg_dir=original, cur_bg_dir=current,
                    bg_answer_of=members, **kwargs)

            blocks = []
            summary = read(per_matrix_out=blocks)
            self.assertTrue(summary['background_preservation_measured'])
            self.assertTrue(summary['wrong_trace_reached_correct_trace_resolution'])
            self.assertFalse(read(None, None, None)['background_preservation_measured'])
            for left, right in ((bg_stock, None), (None, bg_edited), (None, None)):
                with self.subTest(left=left, right=right), self.assertRaisesRegex(ValueError, 'directories'):
                    read(left, right, None if left or right else np.arange(4))
            with self.assertRaisesRegex(ValueError, 'background rows'):
                read(members=np.arange(5))
            for folder in (bg_stock, bg_edited):
                for _, _, kind in order:
                    for channel in ('turn', 'gain'):
                        path = folder / f'{channel}-{kind}-0.f32'
                        data = path.read_bytes()
                        for truncated in (b'', data[:len(data)//4], data[:-1], data + b'!'):
                            with self.subTest(folder=folder, kind=kind, channel=channel, size=len(truncated)):
                                path.write_bytes(truncated)
                                with self.assertRaisesRegex(ValueError, 'background rows'):
                                    read()
                        path.write_bytes(data)
            # A single empty Stock control file must not hide either edited background channel.
            (bg_stock / 'turn-attention-0.f32').write_bytes(b'')
            for channel, data in (('turn', turn), ('gain', gain)):
                for value in (np.nan, np.inf, -np.inf):
                    current = data.copy()
                    current.flat[0] = value
                    current.tofile(bg_edited / f'{channel}-attention-0.f32')
                    with self.assertRaisesRegex(ValueError, 'background rows'):
                        read(members=None)
                data.tofile(bg_edited / f'{channel}-attention-0.f32')
            for key in ('block_has_significant_wrong_correct_divergence', 'closer_to_correct_than_wrong_trace',
                        'inside_correct_trace_resolution', 'initial_distance_between_wrong_and_correct',
                        'distance_to_correct_answer_trace', 'distance_to_original_wrong_trace',
                        'remaining_group_gap_over_correct_resolution'):
                for value in (np.nan, np.inf, -np.inf):
                    with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                        exp.summarize_localized_trace_blocks([blocks[0], dict(blocks[1], **{key: value})], loc)

    def test_background_quartet_cannot_be_partial_or_broadcast_at_control(self):
        turn = np.zeros((2, 3))
        gain = np.zeros(2)
        quartet = dict(bg_orig_turn=turn, bg_cur_turn=turn, bg_orig_gain=gain, bg_cur_gain=gain)
        for key, data in quartet.items():
            for invalid in (None, data[:0], data[:1]):
                with self.subTest(key=key, value=invalid), self.assertRaisesRegex(ValueError, '[Bb]ackground'):
                    core.evaluate_localized_half0_objective_matrix(
                        turn, gain, turn, gain, 2, {}, exclude_merge=True, **dict(quartet, **{key: invalid}))

    def test_positive_stop_requires_two_finite_control_measurements(self):
        clean = dict(mean_distance_to_correct_answer_trace=.1, mean_distance_to_original_wrong_trace=1.,
                     wrong_trace_is_closer_to_correct_than_wrong=True,
                     wrong_trace_reached_correct_trace_resolution=True, mean_true_distance_closed_fraction=.9,
                     wrong_answers_total=1, wrong_answers_with_support=1,
                     fraction_of_blocks_closer_to_correct_than_wrong=1.,
                     fraction_of_diverging_blocks_closer_to_correct_than_wrong=1.,
                     fraction_of_diverging_blocks_inside_correct_resolution=1.,
                     max_diverging_remaining_gap_over_correct_resolution=.1,
                     control_0a_max_abs_turn=0., control_0a_max_abs_gain=0.)
        def stop(summary, **changes):
            args = dict(initial_distance_to_correct_answer_trace=1., best_distance_to_correct_answer_trace=.05,
                        consecutive_steps_without_getting_closer=0, matrices_written=1,
                        total_changed_values=1, weights_changed=True)
            return exp.evaluate_wrong_to_correct_trace_stop_signal(step_trace_summary=summary, **(args | changes))

        self.assertEqual(stop(clean)['stop_reason'], exp.CANONICAL_TRACE_STOP_SIGNAL)
        for key in ('wrong_trace_is_closer_to_correct_than_wrong', 'wrong_trace_reached_correct_trace_resolution'):
            for value in (np.nan, np.inf, -np.inf, 1, 'true', None):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    stop(dict(clean, **{key: value}))
        for key in ('mean_distance_to_correct_answer_trace', 'mean_distance_to_original_wrong_trace',
                    'mean_initial_distance_between_wrong_and_correct', 'mean_true_distance_closed_fraction',
                    'max_diverging_remaining_gap_over_correct_resolution',
                    'fraction_of_blocks_closer_to_correct_than_wrong',
                    'fraction_of_diverging_blocks_closer_to_correct_than_wrong',
                    'fraction_of_diverging_blocks_inside_correct_resolution'):
            for value in (np.nan, np.inf, -np.inf):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    stop(dict(clean, **{key: value}))
        for key in ('initial_distance_to_correct_answer_trace', 'best_distance_to_correct_answer_trace',
                    'best_observed_distance', 'weights_changed'):
            for value in (np.nan, np.inf, -np.inf):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    stop(clean, **{key: value})
        for key in ('control_0a_max_abs_turn','control_0a_max_abs_gain'):
            drift = dict(clean, **{key: np.nextafter(0., 1.)})
            self.assertFalse(stop(drift)['control_0a_exact'])
            for value in (None, float('nan'), float('inf'), -float('inf'), -1., False):
                invalid = clean.copy()
                if value is None:
                    del invalid[key]
                else:
                    invalid[key] = value
                with self.subTest(key=key,value=value), self.assertRaisesRegex(ValueError,key):
                    stop(invalid)

    def test_wrong_to_correct_trace_stop_signal_open_ended_and_geometry(self) -> None:
        """Canonical open-ended stop signal (`wrong_trace_approximated_correct_trace`):
        - Zero arbitrary pass limit; runs until wrong trace approximates correct trace, hits BF16 fixed point, or stalls for 2 causal steps.
        - Survives a single-step nonlinear transient dip and promotes recovery.
        - Preserves external/Stock checkpoints and keeps at most two owned pass models on disk.
        - Verifies exact Euclidean geometry (`closer_to_correct_than_wrong_trace`, `inside_correct_trace_resolution`, `0a == 0.0`) on synthetic traces."""
        def _summary(
            dist_corr: float,
            dist_wrong: float,
            init_dist: float = 4.0,
            *,
            closer: bool = False,
            reached_res: bool = False,
            frac_closer: float = 0.0,
            frac_res: float = 0.0,
            max_gap: float = 4.0,
        ) -> dict:
            return dict(
                protected_traces_preserved=True, wrong_answers_with_support=3, wrong_answers_total=3,
                control_0a_max_abs_turn=0.0, control_0a_max_abs_gain=0.0,
                j_total=dist_corr * dist_corr,
                mean_distance_to_correct_answer_trace=dist_corr,
                mean_distance_to_original_wrong_trace=dist_wrong,
                mean_initial_distance_between_wrong_and_correct=init_dist,
                mean_true_distance_closed_fraction=1.0 - dist_corr / init_dist,
                fraction_of_blocks_closer_to_correct_than_wrong=frac_closer,
                fraction_of_diverging_blocks_closer_to_correct_than_wrong=frac_closer,
                fraction_of_diverging_blocks_inside_correct_resolution=frac_res,
                max_diverging_remaining_gap_over_correct_resolution=max_gap,
                wrong_trace_is_closer_to_correct_than_wrong=closer,
                wrong_trace_reached_correct_trace_resolution=reached_res,
            )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            stock_model = td_p / 'stock.gguf'
            stock_model.write_bytes(b'immutable-stock')
            run_dir = td_p / 'run-stop-signal'
            run_dir.mkdir()

            def mk_pass(p: int) -> Path:
                pm = run_dir / f'pass-{p}' / 'model.gguf'
                pm.parent.mkdir(parents=True, exist_ok=True)
                pm.write_bytes(f'pass-{p}-bytes'.encode())
                return pm

            # Reject legacy/unknown stopping modes loudly
            with self.assertRaises(ValueError):
                exp.apply_wrong_to_correct_trace_stop_decision(
                    stopping_mode='stay_ceiling_j_loc', run_dir=run_dir, pass_idx=1,
                    step_trace_summary=_summary(3.0, 1.0),
                    initial_distance_to_correct_answer_trace=4.0,
                    best_distance_to_correct_answer_trace=4.0,
                    best_reached_correct_resolution=False,
                    consecutive_steps_without_getting_closer=0,
                    pass_model=mk_pass(99), pass_model_sha='s99',
                    pass_edit_doc=dict(pass_idx=1, matrices_written=68, total_changed_values=100),
                    eval_h0_dir=None, eval_bg_dir=None,
                    cur_model=stock_model, cur_model_sha='s0', cur_eval_h0_dir=None, cur_eval_bg_dir=None,
                    best_pass=0, best_j_loc=16.0, best_model_path=None, best_edit_doc=None,
                    improved_over_original_wrong_trace=False,
                )

            # 1. Step 1 moves 35% closer (still closer to wrong than correct) -> continues
            #    Step 2 has a 1-step transient dip (worse than Step 1) -> continues (causal interval = 2)
            #    Step 3 recovers past midpoint (closer to correct than wrong, not yet full resolution) -> resets stall to 0, continues
            #    Step 4 reaches full correct-trace resolution -> STOPS with `wrong_trace_approximated_correct_trace`!
            p1, p2, p3, p4 = mk_pass(1), mk_pass(2), mk_pass(3), mk_pass(4)
            self.assertFalse(exp._is_owned_pass_model(stock_model, run_dir))
            self.assertTrue(exp._is_owned_pass_model(p1, run_dir))

            d1 = exp.apply_wrong_to_correct_trace_stop_decision(
                stopping_mode=exp.CANONICAL_TRACE_STOP_SIGNAL, run_dir=run_dir, pass_idx=1,
                step_trace_summary=_summary(2.60, 1.40, closer=False, reached_res=False, frac_closer=0.10, max_gap=2.5),
                initial_distance_to_correct_answer_trace=4.0,
                best_distance_to_correct_answer_trace=4.0,
                best_reached_correct_resolution=False,
                consecutive_steps_without_getting_closer=0,
                pass_model=p1, pass_model_sha='s1',
                pass_edit_doc=dict(pass_idx=1, matrices_written=68, total_changed_values=500),
                eval_h0_dir=None, eval_bg_dir=None,
                cur_model=stock_model, cur_model_sha='s0', cur_eval_h0_dir=None, cur_eval_bg_dir=None,
                best_pass=0, best_j_loc=16.0, best_model_path=None, best_edit_doc=None,
                improved_over_original_wrong_trace=False,
            )
            self.assertFalse(d1['should_stop'])
            self.assertEqual(d1['stop_reason'], 'continuing_toward_correct_trace')
            self.assertEqual(d1['best_pass'], 1)
            self.assertEqual(d1['consecutive_steps_without_getting_closer'], 0)
            self.assertTrue(d1['improved_over_original_wrong_trace'])
            self.assertTrue(stock_model.exists() and p1.exists())

            d2 = exp.apply_wrong_to_correct_trace_stop_decision(
                stopping_mode=exp.CANONICAL_TRACE_STOP_SIGNAL, run_dir=run_dir, pass_idx=2,
                step_trace_summary=_summary(2.75, 1.50, closer=False, reached_res=False, frac_closer=0.15, max_gap=2.6),
                initial_distance_to_correct_answer_trace=4.0,
                best_distance_to_correct_answer_trace=d1['best_distance_to_correct_answer_trace'],
                best_reached_correct_resolution=d1['best_reached_correct_resolution'],
                consecutive_steps_without_getting_closer=d1['consecutive_steps_without_getting_closer'],
                pass_model=p2, pass_model_sha='s2',
                pass_edit_doc=dict(pass_idx=2, matrices_written=67, total_changed_values=450),
                eval_h0_dir=None, eval_bg_dir=None,
                cur_model=d1['cur_model'], cur_model_sha=d1['cur_model_sha'], cur_eval_h0_dir=None, cur_eval_bg_dir=None,
                best_pass=d1['best_pass'], best_j_loc=d1['best_j_loc'], best_model_path=d1['best_model_path'],
                best_edit_doc=d1['best_edit_doc'], improved_over_original_wrong_trace=d1['improved_over_original_wrong_trace'],
            )
            self.assertFalse(d2['should_stop'])
            self.assertEqual(d2['consecutive_steps_without_getting_closer'], 1)
            self.assertEqual(d2['best_pass'], 1)
            self.assertEqual(d2['cur_model'], p2)
            self.assertTrue(p1.exists() and p2.exists())

            d3 = exp.apply_wrong_to_correct_trace_stop_decision(
                stopping_mode=exp.CANONICAL_TRACE_STOP_SIGNAL, run_dir=run_dir, pass_idx=3,
                step_trace_summary=_summary(1.50, 2.50, closer=True, reached_res=False, frac_closer=0.90, frac_res=0.80, max_gap=1.3),
                initial_distance_to_correct_answer_trace=4.0,
                best_distance_to_correct_answer_trace=d2['best_distance_to_correct_answer_trace'],
                best_reached_correct_resolution=d2['best_reached_correct_resolution'],
                consecutive_steps_without_getting_closer=d2['consecutive_steps_without_getting_closer'],
                pass_model=p3, pass_model_sha='s3',
                pass_edit_doc=dict(pass_idx=3, matrices_written=65, total_changed_values=300),
                eval_h0_dir=None, eval_bg_dir=None,
                cur_model=d2['cur_model'], cur_model_sha=d2['cur_model_sha'], cur_eval_h0_dir=None, cur_eval_bg_dir=None,
                best_pass=d2['best_pass'], best_j_loc=d2['best_j_loc'], best_model_path=d2['best_model_path'],
                best_edit_doc=d2['best_edit_doc'], improved_over_original_wrong_trace=d2['improved_over_original_wrong_trace'],
            )
            self.assertFalse(d3['should_stop'])
            self.assertEqual(d3['best_pass'], 3)
            self.assertEqual(d3['consecutive_steps_without_getting_closer'], 0)
            self.assertTrue(d3['stop_signal']['wrong_trace_is_closer_to_correct_than_wrong'])
            self.assertFalse(p1.exists() or p2.exists())  # Superseded owned models unlinked!
            self.assertTrue(p3.exists() and stock_model.exists())

            d4 = exp.apply_wrong_to_correct_trace_stop_decision(
                stopping_mode=exp.CANONICAL_TRACE_STOP_SIGNAL, run_dir=run_dir, pass_idx=4,
                step_trace_summary=_summary(0.90, 3.10, closer=True, reached_res=True, frac_closer=1.0, frac_res=1.0, max_gap=0.72),
                initial_distance_to_correct_answer_trace=4.0,
                best_distance_to_correct_answer_trace=d3['best_distance_to_correct_answer_trace'],
                best_reached_correct_resolution=d3['best_reached_correct_resolution'],
                consecutive_steps_without_getting_closer=d3['consecutive_steps_without_getting_closer'],
                pass_model=p4, pass_model_sha='s4',
                pass_edit_doc=dict(pass_idx=4, matrices_written=60, total_changed_values=200),
                eval_h0_dir=None, eval_bg_dir=None,
                cur_model=d3['cur_model'], cur_model_sha=d3['cur_model_sha'], cur_eval_h0_dir=None, cur_eval_bg_dir=None,
                best_pass=d3['best_pass'], best_j_loc=d3['best_j_loc'], best_model_path=d3['best_model_path'],
                best_edit_doc=d3['best_edit_doc'], improved_over_original_wrong_trace=d3['improved_over_original_wrong_trace'],
            )
            self.assertTrue(d4['should_stop'])
            self.assertEqual(d4['stop_reason'], 'wrong_trace_approximated_correct_trace')
            self.assertEqual(d4['best_pass'], 4)
            self.assertEqual(d4['best_model_path'], p4)
            self.assertTrue(p4.exists() and stock_model.exists())

            # 2. Exact BF16 weight fixed point (`matrices_written == 0` / identical SHA) stops immediately
            p5 = mk_pass(5)
            d_fp = exp.apply_wrong_to_correct_trace_stop_decision(
                stopping_mode=exp.CANONICAL_TRACE_STOP_SIGNAL, run_dir=run_dir, pass_idx=5,
                step_trace_summary=_summary(1.50, 2.50, closer=True, reached_res=False, frac_closer=0.90, max_gap=1.3),
                initial_distance_to_correct_answer_trace=4.0,
                best_distance_to_correct_answer_trace=1.50,
                best_reached_correct_resolution=False,
                consecutive_steps_without_getting_closer=0,
                pass_model=p5, pass_model_sha='s3',
                pass_edit_doc=dict(pass_idx=5, matrices_written=0, total_changed_values=0),
                eval_h0_dir=None, eval_bg_dir=None,
                cur_model=p4, cur_model_sha='s3', cur_eval_h0_dir=None, cur_eval_bg_dir=None,
                best_pass=4, best_j_loc=0.81, best_model_path=p4, best_edit_doc=dict(pass_idx=4),
                improved_over_original_wrong_trace=True,
            )
            self.assertTrue(d_fp['should_stop'])
            self.assertEqual(d_fp['stop_reason'], 'weights_reached_fixed_point_toward_correct_trace')
            self.assertEqual(d_fp['best_pass'], 4)
            self.assertFalse(p5.exists())
            self.assertTrue(p4.exists())

            # 3. Two consecutive steps failing to beat original wrong trace stop cleanly and NEVER promote a worse step
            p6, p7 = mk_pass(6), mk_pass(7)
            dw1 = exp.apply_wrong_to_correct_trace_stop_decision(
                stopping_mode=exp.CANONICAL_TRACE_STOP_SIGNAL, run_dir=run_dir, pass_idx=1,
                step_trace_summary=_summary(4.20, 0.40, closer=False, reached_res=False),
                initial_distance_to_correct_answer_trace=4.0,
                best_distance_to_correct_answer_trace=4.0,
                best_reached_correct_resolution=False,
                consecutive_steps_without_getting_closer=0,
                pass_model=p6, pass_model_sha='sw1',
                pass_edit_doc=dict(pass_idx=1, matrices_written=10, total_changed_values=50),
                eval_h0_dir=None, eval_bg_dir=None,
                cur_model=stock_model, cur_model_sha='s0', cur_eval_h0_dir=None, cur_eval_bg_dir=None,
                best_pass=0, best_j_loc=16.0, best_model_path=None, best_edit_doc=None,
                improved_over_original_wrong_trace=False,
            )
            self.assertFalse(dw1['should_stop'])
            self.assertEqual(dw1['consecutive_steps_without_getting_closer'], 1)
            self.assertIsNone(dw1['best_model_path'])

            dw2 = exp.apply_wrong_to_correct_trace_stop_decision(
                stopping_mode=exp.CANONICAL_TRACE_STOP_SIGNAL, run_dir=run_dir, pass_idx=2,
                step_trace_summary=_summary(4.30, 0.50, closer=False, reached_res=False),
                initial_distance_to_correct_answer_trace=4.0,
                best_distance_to_correct_answer_trace=dw1['best_distance_to_correct_answer_trace'],
                best_reached_correct_resolution=False,
                consecutive_steps_without_getting_closer=dw1['consecutive_steps_without_getting_closer'],
                pass_model=p7, pass_model_sha='sw2',
                pass_edit_doc=dict(pass_idx=2, matrices_written=8, total_changed_values=40),
                eval_h0_dir=None, eval_bg_dir=None,
                cur_model=dw1['cur_model'], cur_model_sha=dw1['cur_model_sha'], cur_eval_h0_dir=None, cur_eval_bg_dir=None,
                best_pass=dw1['best_pass'], best_j_loc=dw1['best_j_loc'], best_model_path=dw1['best_model_path'],
                best_edit_doc=dw1['best_edit_doc'], improved_over_original_wrong_trace=dw1['improved_over_original_wrong_trace'],
            )
            self.assertTrue(dw2['should_stop'])
            self.assertEqual(dw2['stop_reason'], 'wrong_trace_stopped_getting_closer_to_correct_trace')
            self.assertEqual(dw2['best_pass'], 0)
            self.assertIsNone(dw2['best_model_path'])
            self.assertFalse(dw2['improved_over_original_wrong_trace'])
            self.assertFalse(p7.exists())
            self.assertTrue(stock_model.exists())

        # 4. Synthetic tensor geometry check on evaluate_localized_half0_objective_matrix:
        #    0% -> 30% -> 50% (exact midpoint) -> 80% -> 100% linear interpolation toward spotless correct donor trace.
        rng = np.random.default_rng(20261129)
        turns_flat, step_counts, correct_m = self._build_synthetic_localized_traces(
            rng, n_c=5, n_w=5, steps=10, merges=4, d=16,
        )
        loc_full = core.localize_cohort_steps(turns_flat, step_counts, correct_m, device=self.device)
        steps_tot = sum(step_counts)
        ot = turns_flat[:, 2, :].astype(np.float64)
        ol = rng.normal(0.0, 0.02, size=steps_tot).astype(np.float64)
        donors = np.asarray(loc_full['donor_global_rows'], dtype=np.int64)
        t_don = np.mean(ot[donors], axis=1)
        l_don = np.mean(ol[donors], axis=1)
        # Ensure strong systematic divergence on active steps
        gamma = np.asarray(loc_full['gamma'], dtype=np.float64)
        act_mask = gamma > 0.0
        self.assertTrue(bool(act_mask.any()))
        ol[act_mask] = l_don[act_mask] + 0.15

        # Control 0a (`exclude_merge=True`) stays exact 0.0
        m0a = core.evaluate_localized_half0_objective_matrix(
            ot, ol, ot, ol, steps_tot, loc_full, exclude_merge=True,
            localized_stay_terms=False, localized_unshrunk_donor=True,
        )
        self.assertEqual(m0a['max_abs_turn_diff'], 0.0)
        self.assertEqual(m0a['distance_to_correct_answer_trace'], 0.0)
        self.assertFalse(m0a['closer_to_correct_than_wrong_trace'])

        prev_dist = float('inf')
        init_gap_over_res = None
        for frac, expect_closer in ((0.0, False), (0.3, False), (0.5, False), (0.8, True), (1.0, True)):
            ct = ot.copy()
            cl = ol.copy()
            ct[act_mask] = (1.0 - frac) * ot[act_mask] + frac * t_don[act_mask]
            cl[act_mask] = (1.0 - frac) * ol[act_mask] + frac * l_don[act_mask]
            m = core.evaluate_localized_half0_objective_matrix(
                ot, ol, ct, cl, steps_tot, loc_full, exclude_merge=False,
                localized_stay_terms=False, localized_unshrunk_donor=True,
            )
            self.assertAlmostEqual(m['true_distance_closed_fraction'], frac, places=5)
            self.assertAlmostEqual(m['true_turn_distance_closed_fraction'], frac, places=5)
            self.assertEqual(m['closer_to_correct_than_wrong_trace'], expect_closer)
            self.assertLess(m['distance_to_correct_answer_trace'], prev_dist + 1e-12)
            prev_dist = m['distance_to_correct_answer_trace']
            if frac == 0.0:
                init_gap_over_res = m['remaining_group_gap_over_correct_resolution_turn']
                self.assertEqual(m['distance_to_original_wrong_trace'], 0.0)
                self.assertTrue(m['block_has_significant_wrong_correct_divergence'])
                self.assertFalse(m['inside_correct_trace_resolution'])
                self.assertGreater(m['remaining_group_gap_over_correct_resolution'], 2.0)
            elif frac == 0.8:
                assert init_gap_over_res is not None
                self.assertAlmostEqual(
                    m['remaining_group_gap_over_correct_resolution_turn'],
                    0.04 * init_gap_over_res,
                    places=5,
                )
            elif frac == 1.0:
                self.assertAlmostEqual(m['distance_to_correct_answer_trace'], 0.0, places=9)
                self.assertTrue(m['inside_correct_trace_resolution'])

        # 4b. Gain-only diverging block (like real 34a: turn <= 2*C, gain > 2*C) MUST enter
        #     diverging blocks AND keep `remaining_group_gap_over_correct_resolution > 1.0`
        #     whenever gain remains unresolved while turn is resolved!
        ot_gain_only = rng.normal(0.0, 0.05, size=(steps_tot, 16)).astype(np.float64)
        ol_gain_only = rng.normal(0.0, 0.005, size=steps_tot).astype(np.float64)
        ol_gain_only[act_mask] += 0.25
        m_g0 = core.evaluate_localized_half0_objective_matrix(
            ot_gain_only, ol_gain_only, ot_gain_only, ol_gain_only, steps_tot, loc_full,
            exclude_merge=False, localized_stay_terms=False, localized_unshrunk_donor=True,
        )
        self.assertLessEqual(m_g0['initial_group_gap_over_correct_resolution_turn'], 2.0)
        self.assertGreater(m_g0['initial_group_gap_over_correct_resolution_gain'], 2.0)
        self.assertTrue(m_g0['block_has_significant_wrong_correct_divergence'])
        self.assertFalse(m_g0['inside_correct_trace_resolution'])
        self.assertGreater(m_g0['remaining_group_gap_over_correct_resolution'], 1.0)
        # Moving only gain 100% to donor resolves the gain-only diverging block cleanly
        l_don_go = np.mean(ol_gain_only[donors], axis=1)
        cl_go = ol_gain_only.copy()
        cl_go[act_mask] = l_don_go[act_mask]
        m_g1 = core.evaluate_localized_half0_objective_matrix(
            ot_gain_only, ol_gain_only, ot_gain_only, cl_go, steps_tot, loc_full,
            exclude_merge=False, localized_stay_terms=False, localized_unshrunk_donor=True,
        )
        self.assertTrue(m_g1['inside_correct_trace_resolution'])
        self.assertLessEqual(m_g1['remaining_group_gap_over_correct_resolution'], 1.0)
        self.assertTrue(m_g1['closer_to_correct_than_wrong_trace'])
        self.assertAlmostEqual(m_g1['true_turn_distance_closed_fraction'], 0.0, places=5)
        self.assertGreater(m_g1['true_distance_closed_fraction'], 0.5)

        # 5. End-to-end `_evaluate_localized_half0_dirs` + `evaluate_wrong_to_correct_trace_stop_signal` on real .f32 files
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            stock_dir = td_p / 'stock'
            stock_dir.mkdir()
            order = [(0, 0, 'attention'), (1, 0, 'feedforward'), (2, 1, 'attention')]
            full_t = rng.normal(0.0, 0.02, size=(steps_tot, len(order), 1536)).astype(np.float32)
            # Inject strong systematic wrong-vs-correct divergence into blocks 1 and 2 on active steps
            for pos_i in (1, 2):
                full_t[act_mask, pos_i, :16] += 0.35
            loc_3 = core.localize_cohort_steps(full_t, step_counts, correct_m, device=self.device)
            donors_3 = np.asarray(loc_3['donor_global_rows'], dtype=np.int64)
            act_mask_3 = np.asarray(loc_3['gamma'], dtype=np.float64) > 0.0
            self.assertTrue(bool(act_mask_3.any()))
            gains_stock = {}
            for pos_i, layer_i, kind_i in order:
                full_t[:, pos_i, :].astype('<f4').tofile(stock_dir / f'turn-{kind_i}-{layer_i}.f32')
                g_arr = rng.normal(0.0, 0.02, size=steps_tot).astype(np.float32)
                if pos_i > 0:
                    g_arr[act_mask_3] += 0.12
                gains_stock[pos_i] = g_arr
                g_arr.astype('<f4').tofile(stock_dir / f'gain-{kind_i}-{layer_i}.f32')

            s0 = exp._evaluate_localized_half0_dirs(
                stock_dir, stock_dir, order, steps_tot, loc_3,
                localized_stay_terms=False, localized_unshrunk_donor=True,
                save_profile_path=td_p / 'stock-profile.json',
            )
            self.assertEqual(s0['control_0a_max_abs_turn'], 0.0)
            self.assertEqual(s0['control_0a_max_abs_gain'], 0.0)
            self.assertFalse(s0['wrong_trace_is_closer_to_correct_than_wrong'])
            self.assertFalse(s0['wrong_trace_reached_correct_trace_resolution'])
            self.assertEqual(s0['diverging_blocks_count'], 2)

            init_d = s0['mean_distance_to_correct_answer_trace']
            best_d = init_d
            consec = 0
            for step_i, frac, exp_closer, exp_stop, exp_reason in (
                (1, 0.35, False, False, 'continuing_toward_correct_trace'),
                (2, 0.60, True, False, 'continuing_toward_correct_trace'),
                (3, 0.95, True, True, 'wrong_trace_approximated_correct_trace'),
            ):
                cur_dir = td_p / f'step-{step_i}'
                cur_dir.mkdir()
                for pos_i, layer_i, kind_i in order:
                    ot_k = full_t[:, pos_i, :].copy()
                    ol_k = gains_stock[pos_i].copy()
                    if pos_i > 0:
                        t_don_k = np.mean(ot_k[donors_3], axis=1)
                        l_don_k = np.mean(ol_k[donors_3], axis=1)
                        ot_k[act_mask_3] = (1.0 - frac) * ot_k[act_mask_3] + frac * t_don_k[act_mask_3]
                        ol_k[act_mask_3] = (1.0 - frac) * ol_k[act_mask_3] + frac * l_don_k[act_mask_3]
                    ot_k.astype('<f4').tofile(cur_dir / f'turn-{kind_i}-{layer_i}.f32')
                    ol_k.astype('<f4').tofile(cur_dir / f'gain-{kind_i}-{layer_i}.f32')

                prof_path = cur_dir / 'path-profile.json'
                st = exp._evaluate_localized_half0_dirs(
                    stock_dir, cur_dir, order, steps_tot, loc_3,
                    localized_stay_terms=False, localized_unshrunk_donor=True,
                    save_profile_path=prof_path,
                )
                self.assertEqual(st['control_0a_max_abs_turn'], 0.0)
                self.assertEqual(st['wrong_trace_is_closer_to_correct_than_wrong'], exp_closer)
                sig = exp.evaluate_wrong_to_correct_trace_stop_signal(
                    step_trace_summary=st,
                    initial_distance_to_correct_answer_trace=init_d,
                    best_distance_to_correct_answer_trace=best_d,
                    consecutive_steps_without_getting_closer=consec,
                    matrices_written=2,
                    total_changed_values=100,
                    weights_changed=True,
                )
                self.assertEqual(sig['should_stop'], exp_stop)
                self.assertEqual(sig['stop_reason'], exp_reason)
                self.assertTrue(prof_path.is_file())
                prof = json.loads(prof_path.read_text())
                self.assertIn('closer_to_correct_than_wrong_trace', prof['matrices'][1])
                best_d = min(best_d, st['mean_distance_to_correct_answer_trace'])
                consec = sig['consecutive_steps_without_getting_closer']

    def test_projected_local_cmean_autograd_sideways_invariance_and_pullback(self) -> None:
        """`io-influence-path/4` (`projected_local_cmean`): Pass-1 identity, exact sideways invariance, pullback on overshoot, and float64 autograd parity."""
        n_members = 8
        correct_m = np.array([True, False] * 4)
        cur_steps = [11, 9, 8, 12, 7, 10, 9, 8]
        q_per = [3] * n_members
        N_steps = sum(cur_steps)
        ans = np.concatenate([
            np.repeat(np.arange(n_members), cur_steps),
            np.repeat(np.arange(n_members), q_per),
        ])
        is_step = np.zeros(len(ans), dtype=bool); is_step[:N_steps] = True
        d_in, d_out = 10, 16
        x = torch.randn(len(ans), d_in, device=self.device) * 0.4
        h = torch.randn(len(ans), d_out, device=self.device) * 2.5
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 0.25)
        g = torch.randn(d_out, device=self.device).abs() + 0.4
        y0 = x @ w; m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        cur_T, cur_L = m0.to - h / hn, m0.log_size - torch.log(hn[:, 0])
        cur_m_T, cur_m_L = core.compute_member_means(cur_T[:N_steps], cur_L[:N_steps], ans[:N_steps], n_members)

        # Immutable Stock capability direction along axis 0 only
        delta_vec = torch.zeros(d_out, device=self.device); delta_vec[0] = 0.10
        tgt = core.MatrixTarget(
            position=1, layer=0, kind='feedforward',
            gc_turn=6.0, chance_turn=1e-3, sigma_turn=0.8, delta_turn=delta_vec,
            gc_gain=6.0, chance_gain=1e-4, sigma_gain=0.8, delta_gain=0.05,
            turn_excluded_embedding=False, chance_turn_correct=5e-4, chance_gain_correct=5e-5,
        )
        eta = 0.3
        cv_half = np.array([True, True, False, False, True, True, False, False])

        # 1. Pass-1 identity (cur == stock): ask == eta * delta and orig_T_c == stock_T_c
        p1 = core.make_problem(
            x, h, y0, cur_T, cur_L, cur_m_T, cur_m_L, ans, is_step, correct_m, cv_half, tgt,
            step_scale=eta, objective_mode='differential', cur_member_mean_T=cur_m_T, cur_member_mean_L=cur_m_L,
            per_correct_stock_anchor=False, multipass_mode='projected_local_cmean',
        )
        self.assertAlmostEqual(float(p1['ask_diff_T'][0]), 0.03, places=6)
        self.assertAlmostEqual(float(p1['ask_diff_T'][1:].abs().max()), 0.0, places=7)

        # 2. Pass 2 with 40% closed along axis 0 + HUGE orthogonal hesitation wording on wrong (axis 1)
        #    + HUGE single-answer rewording on Fold-0 correct member 0 (axis 2):
        #    ask_diff_T MUST remain strictly parallel to axis 0 with value eta * 0.6 * 0.10 = 0.018!
        stock_m_T = cur_m_T.clone()
        stock_m_T[~correct_m, 0] -= 0.04   # wrong moved +0.04 along delta (40% closed)
        stock_m_T[~correct_m, 1] -= 0.25   # huge orthogonal hesitation wording (axis 1 perp to axis 0!)
        stock_m_T[0, 2] -= 0.15            # huge Fold-0 single correct answer rewording (axis 2!)
        stock_m_L = cur_m_L.clone()
        stock_m_L[~correct_m] -= 0.02      # 40% closed in log-gain
        f0 = core.make_problem(
            x, h, y0, cur_T, cur_L, stock_m_T, stock_m_L, ans, is_step, correct_m, cv_half, tgt,
            step_scale=eta, objective_mode='differential', cur_member_mean_T=cur_m_T, cur_member_mean_L=cur_m_L,
            per_correct_stock_anchor=False, multipass_mode='projected_local_cmean',
        )
        f1 = core.make_problem(
            x, h, y0, cur_T, cur_L, stock_m_T, stock_m_L, ans, is_step, correct_m, ~cv_half, tgt,
            step_scale=eta, objective_mode='differential', cur_member_mean_T=cur_m_T, cur_member_mean_L=cur_m_L,
            per_correct_stock_anchor=False, multipass_mode='projected_local_cmean',
        )
        # Exact sideways invariance & identical shared ask across both CV folds!
        self.assertAlmostEqual(float(f0['ask_diff_T'][0]), 0.018, places=5)
        self.assertAlmostEqual(float(f0['ask_diff_T'][1:].abs().max()), 0.0, places=7)
        self.assertTrue(torch.allclose(f0['ask_diff_T'], f1['ask_diff_T'], atol=1e-7))
        self.assertAlmostEqual(f0['ask_diff_L'], f1['ask_diff_L'], places=7)
        # Zero initial c_mean residual on BOTH folds despite member 0's rewording!
        det_f0 = core.eval_detailed(f0, core.MergeIO(f0['y0'], f0['h'], g))
        self.assertLess(det_f0['loss_c_mean_perp'], 1e-10)
        self.assertLess(det_f0['loss_c_mean_para'], 1e-10)
        self.assertEqual(det_f0['loss_c_indiv_perp'], 0.0)
        det_f1 = core.eval_detailed(f1, core.MergeIO(f1['y0'], f1['h'], g))
        self.assertLess(det_f1['loss_c_mean_perp'], 1e-10)
        self.assertLess(det_f1['loss_c_mean_para'], 1e-10)
        self.assertEqual(det_f1['loss_c_indiv_perp'], 0.0)

        # 3. Overshoot to 120% along axis 0 -> automatic pullback (-0.2 * eta * 0.10 = -0.006)!
        st_over_T = cur_m_T.clone(); st_over_T[~correct_m, 0] -= 0.12
        p_over = core.make_problem(
            x, h, y0, cur_T, cur_L, st_over_T, cur_m_L, ans, is_step, correct_m, np.ones(n_members, dtype=bool), tgt,
            step_scale=eta, objective_mode='differential', cur_member_mean_T=cur_m_T, cur_member_mean_L=cur_m_L,
            per_correct_stock_anchor=False, multipass_mode='projected_local_cmean',
        )
        self.assertAlmostEqual(float(p_over['ask_diff_T'][0]), -0.006, places=5)

        # 4. Exact float64 PyTorch autograd parity & Eq. 8 Gauss-Newton curvature!
        fp = core.make_problem(
            x, h + 0.03 * torch.randn_like(h), y0, cur_T, cur_L, stock_m_T, stock_m_L,
            ans, is_step, correct_m, np.ones(n_members, dtype=bool), tgt,
            step_scale=eta, objective_mode='differential', cur_member_mean_T=cur_m_T, cur_member_mean_L=cur_m_L,
            per_correct_stock_anchor=False, multipass_mode='projected_local_cmean',
        )
        ridge = 0.2
        change = 0.015 * torch.randn_like(w)
        m_at = core.MergeIO(y0 + x @ change, fp['h'], g)
        dh_ana = core.downhill_direction(fp, m_at, change, ridge)
        ch_ad = change.double().detach().clone().requires_grad_(True)
        y_ad = y0.double() + x.double() @ ch_ad
        rms_ad = torch.sqrt((y_ad * y_ad).mean(1, keepdim=True) + core.NORM_EPSILON)
        merged_ad = fp['h'].double() + g.double() * (y_ad / rms_ad)
        sz_ad = merged_ad.norm(dim=1, keepdim=True).clamp_min(1e-12)
        to_ad, ls_ad = merged_ad / sz_ad, torch.log(sz_ad[:, 0])
        wr, cr, pr = fp['w_rows'], fp['corr_step_rows'], fp['prompt_rows']
        Tw = (fp['w_row_wt'].unsqueeze(0) @ (to_ad[wr] - fp['h_unit'][wr].double())).squeeze(0)
        Tc = (fp['c_row_wt'].unsqueeze(0) @ (to_ad[cr] - fp['h_unit'][cr].double())).squeeze(0)
        Lw = (fp['w_row_wt'] * (ls_ad[wr] - fp['h_log'][wr].double())).sum()
        Lc = (fp['c_row_wt'] * (ls_ad[cr] - fp['h_log'][cr].double())).sum()
        loss_ad = (
            fp['w_perp'] * ((Tw - Tc - fp['target_diff_T']) ** 2).sum()
            + fp['w_para'] * ((Lw - Lc - fp['target_diff_L']) ** 2)
            + fp['c_mean_perp'] * ((Tc - fp['orig_T_c']) ** 2).sum()
            + fp['c_mean_para'] * ((Lc - fp['orig_L_c']) ** 2)
            + fp['stay_w_perp'] * ((to_ad[cr] - fp['stay_d_target'][cr].double()) ** 2).sum() / len(cr)
            + fp['stay_w_para'] * ((ls_ad[cr] - fp['stay_l_target'][cr].double()) ** 2).sum() / len(cr)
            + fp['stay_w_perp'] * ((to_ad[pr] - fp['stay_d_target'][pr].double()) ** 2).sum() / len(pr)
            + fp['stay_w_para'] * ((ls_ad[pr] - fp['stay_l_target'][pr].double()) ** 2).sum() / len(pr)
            + ridge * (ch_ad ** 2).sum()
        )
        (grad_ad,) = torch.autograd.grad(loss_ad, ch_ad)
        dh_ad = -0.5 * grad_ad
        self.assertLess(float((dh_ana.double() - dh_ad).norm() / dh_ad.norm().clamp_min(1e-12)), 5e-5)

    def test_j_nat_single_answer_variance_scaling(self) -> None:
        """`single_answer_variance=True` scales `stay_cindiv` by exact `s_c^2 = n_c * C_c` (not `C_T`)."""
        rng = np.random.default_rng(77)
        M, K, D = 12, 6, 12
        correct_m = np.array([True] * 6 + [False] * 6)
        st_T = rng.normal(scale=0.02, size=(M, K, D))
        st_L = rng.normal(scale=0.01, size=(M, K))
        st_T[correct_m, :, 0] += 0.15
        ref_old = core.compute_half0_j_nat_reference(st_T, st_L, correct_m, exclude_first_merge_turn=True, single_answer_variance=False)
        ref_new = core.compute_half0_j_nat_reference(st_T, st_L, correct_m, exclude_first_merge_turn=True, single_answer_variance=True)

        # At Stock, both yield identical J_nat and stay == 0
        jn0_old = core.evaluate_half0_j_nat(ref_old, st_T, st_L)
        jn0_new = core.evaluate_half0_j_nat(ref_new, st_T, st_L)
        self.assertAlmostEqual(jn0_old['j_nat'], jn0_new['j_nat'], places=12)
        self.assertAlmostEqual(jn0_new['stay_T'], 0.0, places=12)

        # Single reworded correct answer (member 0 shifted): stay_cindiv_T must shrink by ~n_c / 2 under s_c^2!
        sh_T = st_T.copy(); sh_T[0, :, 1] += 0.12
        jn_old = core.evaluate_half0_j_nat(ref_old, sh_T, st_L)
        jn_new = core.evaluate_half0_j_nat(ref_new, sh_T, st_L)
        self.assertAlmostEqual(jn_old['stay_cmean_T'], jn_new['stay_cmean_T'], places=12)
        self.assertLess(jn_new['stay_cindiv_T'], 0.4 * jn_old['stay_cindiv_T'])
        self.assertGreater(jn_new['stay_cindiv_T'], 0.0)

    def test_projected_local_cmean_solves_past_fold0_single_answer_rewording(self) -> None:
        """Regression for iter2 Pass-2 deadlock: Fold-0 single-answer rewording stalls `stock_anchored` while `projected_local_cmean` solves cleanly."""
        n_members = 8
        correct_m = np.array([True, False] * 4)
        ans = np.concatenate([np.repeat(np.arange(n_members), 12), np.repeat(np.arange(n_members), 4)])
        is_step = np.zeros(len(ans), dtype=bool); is_step[:96] = True
        d_in, d_out = 16, 24
        x = torch.randn(len(ans), d_in, device=self.device) * 0.25
        w_mask = (~correct_m[ans]) & is_step
        x[w_mask, 0] = 2.8; x[~w_mask, 0] = 0.0
        # Give Fold-0 correct member 0 its own distinguishing feature (simulating reworded expanded-071-h1!)
        x[(ans == 0) & is_step, 1] = 2.5
        h = torch.randn(len(ans), d_out, device=self.device) * 2.0
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 0.35)
        g = torch.ones(d_out, device=self.device)
        y0 = x @ w; m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        cur_T, cur_L = m0.to - h / hn, m0.log_size - torch.log(hn[:, 0])
        cur_m_T, cur_m_L = core.compute_member_means(cur_T[:96], cur_L[:96], ans[:96], n_members)

        # Simulate Pass 2 where member 0 (Fold 0) shifted strongly by +0.18 along axis 2, while capability gap is axis 3
        stock_m_T = cur_m_T.clone()
        stock_m_T[0, 2] -= 0.18
        ask_vec = torch.zeros(d_out, device=self.device); ask_vec[3] = 0.08
        tgt = core.MatrixTarget(
            position=1, layer=0, kind='feedforward',
            gc_turn=6.0, chance_turn=1e-3, sigma_turn=0.8, delta_turn=ask_vec,
            gc_gain=1.0, chance_gain=1e-4, sigma_gain=0.0, delta_gain=0.0,
            turn_excluded_embedding=False, chance_turn_correct=5e-4, chance_gain_correct=5e-5,
        )
        cv_half = np.array([True, True, False, False, True, True, False, False])
        f0 = core.make_problem(
            x, h, y0, cur_T, cur_L, stock_m_T, cur_m_L, ans, is_step, correct_m, cv_half, tgt,
            step_scale=0.3, objective_mode='differential', cur_member_mean_T=cur_m_T, cur_member_mean_L=cur_m_L,
            per_correct_stock_anchor=False, multipass_mode='projected_local_cmean',
        )
        f1 = core.make_problem(
            x, h, y0, cur_T, cur_L, stock_m_T, cur_m_L, ans, is_step, correct_m, ~cv_half, tgt,
            step_scale=0.3, objective_mode='differential', cur_member_mean_T=cur_m_T, cur_member_mean_L=cur_m_L,
            per_correct_stock_anchor=False, multipass_mode='projected_local_cmean',
        )
        fp = core.make_problem(
            x, h, y0, cur_T, cur_L, stock_m_T, cur_m_L, ans, is_step, correct_m, np.ones(n_members, dtype=bool), tgt,
            step_scale=0.3, objective_mode='differential', cur_member_mean_T=cur_m_T, cur_member_mean_L=cur_m_L,
            per_correct_stock_anchor=False, multipass_mode='projected_local_cmean',
        )
        realized, written, rec = core.solve_matrix_bf16([f0, f1], fp, w, g)
        self.assertTrue(written)
        self.assertLess(rec['held_total_ratio'], 0.70)
        self.assertGreater(rec['halves_agree_cos'], 0.50)
        core.verify_bf16_parity(realized)


    def test_discount_correct_variation_keeps_shared_share(self) -> None:
        rng = np.random.default_rng(7)
        n_c, D = 15, 40
        C = rng.normal(size=(n_c, D)) @ np.diag(np.linspace(0.1, 2.0, D)) + 0.3
        gap = rng.normal(size=D)
        kept, info = core.discount_correct_variation(C, gap)
        E = C - C.mean(0)
        _, S, Vt = np.linalg.svd(E, full_matrices=False)
        U = Vt[S > S.max() * max(E.shape) * np.finfo(np.float64).eps]
        self.assertEqual(info['rank'], n_c - 1)
        w_bar = C.mean(0) - gap
        for u in U:
            a = float(u @ gap)
            # the correct answers' mean squared displacement from the wrong mean along u is a^2 + lambda
            msd = float(np.mean(((C - w_bar) @ u) ** 2))
            lam = float(np.mean((E @ u) ** 2))
            self.assertAlmostEqual(msd, a * a + lam, places=10)
            self.assertAlmostEqual(float(u @ kept), a * a / msd * a, places=10)
        # outside the directions of observed correct variation the gap is kept whole
        out = gap - U.T @ (U @ gap)
        self.assertTrue(np.allclose(kept - U.T @ (U @ kept), out, atol=1e-12))
        self.assertAlmostEqual(info['disagree_share'], float((U @ gap) @ (U @ gap)) / float(gap @ gap), places=12)
        self.assertLess(info['kept_share'], 1.0)

    def test_discount_correct_variation_without_variation_is_identity(self) -> None:
        C = np.tile(np.array([0.5, -1.0, 2.0]), (6, 1))
        gap = np.array([0.3, 0.1, -0.2])
        kept, info = core.discount_correct_variation(C, gap)
        self.assertEqual(info['rank'], 0)
        self.assertTrue(np.array_equal(kept, gap))
        self.assertEqual(info['kept_share'], 1.0)

    def test_stock_target_discount_off_is_unchanged_and_on_matches_function(self) -> None:
        correct_m = np.array([True] * 5 + [False] * 5)
        step_ids = np.repeat(np.arange(10), 7)
        T = torch.randn(70, 24, device=self.device, dtype=torch.float32)
        L = torch.randn(70, device=self.device, dtype=torch.float32) * 0.1
        T[step_ids >= 5] += 1.2
        L[step_ids >= 5] += 0.8
        off, m_T, m_L = core.compute_stock_target(3, 1, 'attention', T, L, step_ids, correct_m)
        c_idx, w_idx = np.flatnonzero(correct_m), np.flatnonzero(~correct_m)
        diff_T = (m_T[c_idx].double().mean(0) - m_T[w_idx].double().mean(0))
        self.assertGreater(off.sigma_turn, 0.0)
        self.assertTrue(torch.allclose(off.delta_turn.double(), off.sigma_turn * diff_T, atol=1e-6))
        self.assertEqual(off.turn_kept_share, 1.0)
        on, _, _ = core.compute_stock_target(3, 1, 'attention', T, L, step_ids, correct_m,
                                             correct_variation_discount=True)
        self.assertEqual(on.sigma_turn, off.sigma_turn)
        self.assertEqual(on.chance_turn, off.chance_turn)
        pool = core._deterministic_pool_matrix(step_ids, 10, T.device)
        mT = (pool @ T.double()).cpu().numpy()
        mL = (pool @ L.double()).cpu().numpy()
        kept_T, info = core.discount_correct_variation(mT[c_idx], mT[c_idx].mean(0) - mT[w_idx].mean(0))
        self.assertTrue(np.allclose(on.delta_turn.double().cpu().numpy(), on.sigma_turn * kept_T, atol=1e-6))
        self.assertAlmostEqual(on.turn_kept_share, info['kept_share'], places=6)
        kept_L, _ = core.discount_correct_variation(mL[c_idx][:, None], np.array([mL[c_idx].mean() - mL[w_idx].mean()]))
        self.assertAlmostEqual(on.delta_gain, on.sigma_gain * float(kept_L[0]), places=5)

    def test_j_nat_reference_goal_uses_the_discounted_gap(self) -> None:
        rng = np.random.default_rng(3)
        n, K, D = 12, 4, 16
        T = rng.normal(size=(n, K, D))
        L = rng.normal(size=(n, K)) * 0.1
        correct = np.array([True] * 6 + [False] * 6)
        T[~correct] += 1.0
        L[~correct] -= 0.5
        off = core.compute_half0_j_nat_reference(T, L, correct)
        on = core.compute_half0_j_nat_reference(T, L, correct, correct_variation_discount=True)
        Tc, Tw = T[correct], T[~correct]
        for k in range(K):
            dT = Tc[:, k].mean(0) - Tw[:, k].mean(0)
            kept, _ = core.discount_correct_variation(Tc[:, k], dT)
            self.assertTrue(np.allclose(on['goal_dT'][k], (Tw[:, k].mean(0) - Tc[:, k].mean(0)) + on['sigT'][k] * kept))
            self.assertTrue(np.allclose(off['goal_dT'][k], (Tw[:, k].mean(0) - Tc[:, k].mean(0)) + off['sigT'][k] * dT))
        self.assertTrue(np.array_equal(on['sigT'], off['sigT']))
        # the stay terms do not depend on the goal: Stock's own J_nat stays a pure diff term
        stock_on = core.evaluate_half0_j_nat(on, T, L)
        self.assertEqual(stock_on['stay_T'], 0.0)
        self.assertEqual(stock_on['stay_L'], 0.0)

    def _build_synthetic_localized_traces(self, rng: np.random.Generator, n_c: int = 4, n_w: int = 4, steps: int = 12, merges: int = 5, d: int = 16):
        """Synthetic cohort with:
        - steps 0..3: shared setup
        - steps 4..5: pre-sign causal divergence in merges 1..4 (merge 0 `0a` has ZERO separation here!)
        - steps 6..7: post-sign token echo where merge 0 `0a` AND merges 1..4 both separate strongly
        - steps 8..9: valid shared subtraction present identically in BOTH C and W
        - steps 10..11: shared tail
        """
        m_tot = n_c + n_w
        correct_m = np.array([True] * n_c + [False] * n_w)
        step_counts = [steps] * m_tot
        turns = rng.normal(scale=0.04, size=(m_tot, steps, merges, d)).astype(np.float32)

        # Give each step index s a distinct shared stage signature across merges 1..4 so stage matching is unambiguous
        for s in range(steps):
            turns[:, s, 1:, (4 + s) % d] += 2.60

        # Pre-sign causal divergence at steps 4..5 in merges 1..4 ONLY (`0a` has zero group shift!)
        turns[n_c:, 4, 1:, 0] -= 0.75
        turns[n_c:, 5, 1:, 1] += 0.80
        turns[:n_c, 4, 1:, 0] += 0.75
        turns[:n_c, 5, 1:, 1] -= 0.80

        # Post-sign token echo at steps 6..7 driven linearly by merge 0 (`0a`)!
        echo_dir = np.zeros(d, dtype=np.float32)
        echo_dir[2] = 2.20
        turns[n_c:, 6:8, 0, :] += echo_dir
        turns[:n_c, 6:8, 0, :] -= echo_dir
        for k in range(1, merges):
            turns[:, :, k, :] += 0.85 * turns[:, :, 0, :]

        # Valid shared friction at steps 8..9 in BOTH C and W (identical distribution!)
        turns[:, 8:10, 1:, 3] -= 1.25
        return turns.reshape(-1, merges, d), step_counts, correct_m

    def test_localize_cohort_steps_cancels_postsign_0a_echo_and_spares_shared_operation(self) -> None:
        rng = np.random.default_rng(101)
        turns_flat, step_counts, correct_m = self._build_synthetic_localized_traces(rng)
        loc = core.localize_cohort_steps(turns_flat, step_counts, correct_m, device=self.device)
        self.assertEqual(loc['w_k'][0], 0.0)
        self.assertAlmostEqual(float(loc['w_norm'][1:].sum()), 1.0, places=10)
        self.assertTrue(np.all(loc['gamma'][:4 * 12] == 0.0))

        for wi in range(4, 8):
            sw, ew = loc['offsets'][wi]
            gw = loc['gamma'][sw:ew]
            # Pre-sign causal diverging steps 4 and 5 MUST activate strongly
            self.assertGreater(gw[4], 0.5)
            self.assertGreater(gw[5], 0.5)
            # Post-sign 0a-driven echo (steps 6..7) and shared valid operation (steps 8..9) MUST be zeroed out!
            self.assertEqual(gw[6], 0.0)
            self.assertEqual(gw[7], 0.0)
            self.assertEqual(gw[8], 0.0)
            self.assertEqual(gw[9], 0.0)
            # Context donor matching at steps 4 and 5 maps onto steps 4 and 5 of C donors!
            for st_expected in (4, 5):
                donors_st = loc['donor_global_rows'][sw + st_expected]
                donor_local_steps = [int(d_row % 12) for d_row in donors_st]
                self.assertTrue(all(ds == st_expected for ds in donor_local_steps))

    def test_score_external_steps_with_localizer_uses_zero_eval_labels(self) -> None:
        rng = np.random.default_rng(202)
        fit_flat, fit_counts, fit_c = self._build_synthetic_localized_traces(rng, n_c=6, n_w=6)
        eval_flat, eval_counts, _ = self._build_synthetic_localized_traces(rng, n_c=4, n_w=4)
        scored = core.score_external_steps_with_localizer(
            fit_flat, fit_counts, fit_c, eval_flat, eval_counts, device=self.device, chunk_rows=25,
        )
        fit_loc = scored['fit_loc']
        tau_max_fit_c = max(
            float(fit_loc['z_emerge'][fit_loc['offsets'][ci][0]:fit_loc['offsets'][ci][1]].max())
            for ci in fit_loc['c_m']
        )
        # Unseen correct traces (0..3) stay below fit C empirical max ceiling; unseen wrong traces (4..7) cleanly exceed it!
        c_peaks = [float(scored['z_emerge'][s0:s1].max()) for s0, s1 in scored['eval_offsets'][:4]]
        w_peaks = [float(scored['z_emerge'][s0:s1].max()) for s0, s1 in scored['eval_offsets'][4:]]
        self.assertLess(max(c_peaks), tau_max_fit_c * 1.25)
        self.assertGreater(min(w_peaks), max(c_peaks) * 2.5)
        for wi in range(4, 8):
            s0, s1 = scored['eval_offsets'][wi]
            gw = scored['gamma_all'][s0:s1]
            self.assertGreater(gw[4], 0.5)
            self.assertGreater(gw[5], 0.5)
            self.assertEqual(gw[6], 0.0)
            self.assertEqual(gw[8], 0.0)

    def test_localized_make_problem_enforces_strict_fold_isolation_and_0a_exclusion(self) -> None:
        rng = np.random.default_rng(303)
        turns_flat, step_counts, correct_m = self._build_synthetic_localized_traces(rng, n_c=4, n_w=4, steps=10, merges=4, d=12)
        loc_full = core.localize_cohort_steps(turns_flat, step_counts, correct_m, device=self.device)
        n_members = len(step_counts)
        steps_tot = sum(step_counts)
        ans = np.concatenate([np.repeat(np.arange(n_members), 10), np.repeat(np.arange(n_members), 3)])
        is_step = np.zeros(len(ans), dtype=bool); is_step[:steps_tot] = True
        x = torch.randn(len(ans), 10, device=self.device)
        h = torch.randn(len(ans), 12, device=self.device) * 2.0
        w = core.rounded_bf16_exact(torch.randn(10, 12, device=self.device) * 0.2)
        g = torch.ones(12, device=self.device)
        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        orig_t = m0.to - h / hn
        orig_t[:steps_tot] = torch.from_numpy(turns_flat[:, 1, :]).to(self.device)
        orig_l = m0.log_size - torch.log(hn[:, 0])
        orig_l[:steps_tot] += torch.where(torch.from_numpy(~correct_m[ans[:steps_tot]]).to(self.device), -0.4, 0.4)

        tgt_0a, mT, mL = core.compute_stock_target(0, 0, 'attention', orig_t[:steps_tot], orig_l[:steps_tot], ans[:steps_tot], correct_m)
        cv_half = np.array([True, False, True, False, True, False, True, False])

        # Passing full-cohort localizer into a fold MUST fail loudly!
        with self.assertRaises(ValueError):
            core.make_problem(
                x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, cv_half, tgt_0a,
                objective_mode='localized', localized_cohort=loc_full,
            )

        # Strict fold isolation: perturbing Fold 1 traces changes ZERO bytes of Fold 0 localizer or problem!
        f0_m = np.flatnonzero(cv_half).tolist()
        off = loc_full['offsets']
        t_f0_a = np.concatenate([turns_flat[off[i][0]:off[i][1]] for i in f0_m], axis=0)
        turns_perturbed = turns_flat.copy()
        for i in np.flatnonzero(~cv_half):
            turns_perturbed[off[i][0]:off[i][1]] *= -7.5
            turns_perturbed[off[i][0]:off[i][1]] += 3.3
        t_f0_b = np.concatenate([turns_perturbed[off[i][0]:off[i][1]] for i in f0_m], axis=0)
        loc_f0_a = core.localize_cohort_steps(t_f0_a, [10] * len(f0_m), correct_m[f0_m], device=self.device)
        loc_f0_b = core.localize_cohort_steps(t_f0_b, [10] * len(f0_m), correct_m[f0_m], device=self.device)
        self.assertTrue(np.array_equal(loc_f0_a['gamma'], loc_f0_b['gamma']))
        self.assertTrue(np.array_equal(loc_f0_a['donor_global_rows'], loc_f0_b['donor_global_rows']))

        # At 0a (`position == 0`), BOTH turn and gain asks & c_mean anchors are 0 -> `no_change_zero_ask` at Stock!
        orig_t_stock = m0.to - h / hn
        orig_l_stock = m0.log_size - torch.log(hn[:, 0])
        f0_0a = core.make_problem(
            x, h, y0, orig_t_stock, orig_l_stock, mT, mL, ans, is_step, correct_m, cv_half, tgt_0a,
            objective_mode='localized', localized_cohort=loc_f0_a,
        )
        f1_m = np.flatnonzero(~cv_half).tolist()
        loc_f1 = core.localize_cohort_steps(
            np.concatenate([turns_flat[off[i][0]:off[i][1]] for i in f1_m], axis=0),
            [10] * len(f1_m), correct_m[f1_m], device=self.device,
        )
        f1_0a = core.make_problem(
            x, h, y0, orig_t_stock, orig_l_stock, mT, mL, ans, is_step, correct_m, ~cv_half, tgt_0a,
            objective_mode='localized', localized_cohort=loc_f1,
        )
        fp_0a = core.make_problem(
            x, h, y0, orig_t_stock, orig_l_stock, mT, mL, ans, is_step, correct_m, np.ones(n_members, dtype=bool), tgt_0a,
            objective_mode='localized', localized_cohort=loc_full,
        )
        self.assertEqual(fp_0a['sigma_turn'], 0.0)
        self.assertEqual(fp_0a['sigma_gain'], 0.0)
        self.assertEqual(fp_0a['w_perp'], 0.0)
        self.assertEqual(fp_0a['w_para'], 0.0)
        self.assertEqual(fp_0a['stay_w_perp'], 0.0)
        self.assertEqual(fp_0a['stay_w_para'], 0.0)
        self.assertEqual(fp_0a['c_mean_perp'], 0.0)
        self.assertEqual(fp_0a['c_mean_para'], 0.0)
        _, wr_0a, rec_0a = core.solve_matrix_bf16([f0_0a, f1_0a], fp_0a, w, g)
        self.assertFalse(wr_0a)
        self.assertEqual(rec_0a['selected'], 'no_change_zero_ask')
        self.assertEqual(rec_0a['candidates_evaluated'], 0)
        self.assertEqual(rec_0a.get('changed_values', 0), 0)

    def test_localized_downhill_direction_matches_float64_autograd_and_descends(self) -> None:
        rng = np.random.default_rng(404)
        turns_flat, step_counts, correct_m = self._build_synthetic_localized_traces(rng, n_c=4, n_w=4, steps=12, merges=4, d=16)
        loc_full = core.localize_cohort_steps(turns_flat, step_counts, correct_m, device=self.device)
        n_members = len(step_counts)
        steps_tot = sum(step_counts)
        ans = np.concatenate([np.repeat(np.arange(n_members), 12), np.repeat(np.arange(n_members), 4)])
        is_step = np.zeros(len(ans), dtype=bool); is_step[:steps_tot] = True
        d_in, d_out = 14, 16
        x = torch.randn(len(ans), d_in, device=self.device) * 0.4
        h = torch.randn(len(ans), d_out, device=self.device) * 2.2
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 0.3)
        g = torch.linspace(0.8, 1.3, d_out, device=self.device)
        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        orig_t = (m0.to - h / hn).clone()
        orig_t[:steps_tot] = torch.from_numpy(turns_flat[:, 2, :]).to(self.device)
        orig_l = (m0.log_size - torch.log(hn[:, 0])).clone()
        orig_l[:steps_tot] += torch.where(torch.from_numpy(~correct_m[ans[:steps_tot]]).to(self.device), -0.35, 0.35)
        tgt, mT, mL = core.compute_stock_target(2, 1, 'attention', orig_t[:steps_tot], orig_l[:steps_tot], ans[:steps_tot], correct_m)

        prob = core.make_problem(
            x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, np.ones(n_members, dtype=bool), tgt,
            step_scale=1.0, objective_mode='localized', localized_cohort=loc_full,
        )
        self.assertGreater(prob['sigma_turn'], 0.0)
        self.assertGreater(prob['sigma_gain'], 0.0)
        self.assertAlmostEqual(prob['w_perp'], 1.0 / prob['single_trace_var_turn'], places=12)
        self.assertAlmostEqual(prob['w_para'], 1.0 / prob['single_trace_var_gain'], places=12)
        self.assertGreater(prob['single_trace_var_turn'], prob['chance_turn'])

        ch = torch.randn(d_in, d_out, device=self.device, dtype=torch.float32) * 0.05
        ridge = 0.03
        m_ch = core.MergeIO(y0 + x @ ch, h, g)
        dh_ana = core.downhill_direction(prob, m_ch, ch, ridge)

        # Exact float64 PyTorch autograd check of `eval_fast`!
        ch_ad = ch.detach().double().requires_grad_(True)
        y_ad = y0.double() + x.double() @ ch_ad
        rms_ad = torch.sqrt((y_ad * y_ad).mean(1, keepdim=True) + core.NORM_EPSILON)
        merged_ad = h.double() + g.double() * (y_ad / rms_ad)
        sz_ad = merged_ad.norm(dim=1, keepdim=True)
        to_ad = merged_ad / sz_ad
        ls_ad = torch.log(sz_ad[:, 0])
        ar, ws, cr, pr = prob['act_rows'], prob['w_stay_rows'], prob['corr_step_rows'], prob['prompt_rows']
        Tc_ad = (prob['c_row_wt'].unsqueeze(0) @ (to_ad[cr] - prob['h_unit'][cr].double())).squeeze(0)
        Lc_ad = (prob['c_row_wt'] * (ls_ad[cr] - prob['h_log'][cr].double())).sum()
        loss_ad = (
            prob['w_perp'] * (prob['act_wt'] * ((to_ad[ar] - prob['act_d_target'].double()) ** 2).sum(1)).sum()
            + prob['w_para'] * (prob['act_wt'] * ((ls_ad[ar] - prob['act_l_target'].double()) ** 2)).sum()
            + prob['c_mean_perp'] * ((Tc_ad - prob['orig_T_c']) ** 2).sum()
            + prob['c_mean_para'] * ((Lc_ad - prob['orig_L_c']) ** 2)
            + prob['stay_w_perp'] * ((to_ad[ws] - prob['stay_d_target'][ws].double()) ** 2).sum() / len(ws)
            + prob['stay_w_para'] * ((ls_ad[ws] - prob['stay_l_target'][ws].double()) ** 2).sum() / len(ws)
            + prob['stay_w_perp'] * ((to_ad[cr] - prob['stay_d_target'][cr].double()) ** 2).sum() / len(cr)
            + prob['stay_w_para'] * ((ls_ad[cr] - prob['stay_l_target'][cr].double()) ** 2).sum() / len(cr)
            + prob['stay_w_perp'] * ((to_ad[pr] - prob['stay_d_target'][pr].double()) ** 2).sum() / len(pr)
            + prob['stay_w_para'] * ((ls_ad[pr] - prob['stay_l_target'][pr].double()) ** 2).sum() / len(pr)
            + ridge * (ch_ad * ch_ad).sum()
        )
        ev_f32 = core.eval_fast(prob, m_ch, float((ch * ch).double().sum()), ridge)
        self.assertLess(abs(float(loss_ad.item()) - ev_f32) / max(abs(float(loss_ad.item())), 1.0), 1e-5)
        (grad_ad,) = torch.autograd.grad(loss_ad, ch_ad)
        dh_ad = -0.5 * grad_ad
        self.assertLess(float((dh_ana.double() - dh_ad).norm() / dh_ad.norm().clamp_min(1e-12)), 5e-5)

        basis = core.build_preconditioner(prob, core.MergeIO(y0, h, g))
        ch_opt, st_opt = core.refine_io(prob, g, ridge, basis)
        self.assertLess(st_opt['final_objective'], core.eval_fast(prob, core.MergeIO(y0, h, g), 0.0, ridge))

    def test_localized_solve_matrix_bf16_recovers_multirank_update_and_preserves_intact_steps(self) -> None:
        """Two distinct diverging stages along orthogonal input/output axes yield BF16 `dw_stable_rank > 1.5` while preserving intact steps."""
        torch.manual_seed(505)
        rng = np.random.default_rng(505)
        n_c, n_w, steps, merges, d_in, d_out = 6, 6, 12, 4, 16, 20
        m_tot = n_c + n_w
        correct_m = np.array([True] * n_c + [False] * n_w)
        step_counts = [steps] * m_tot
        ans = np.concatenate([np.repeat(np.arange(m_tot), steps), np.repeat(np.arange(m_tot), 4)])
        steps_tot = m_tot * steps
        is_step = np.zeros(len(ans), dtype=bool); is_step[:steps_tot] = True

        x = torch.randn(len(ans), d_in, device=self.device) * 0.08
        h = torch.zeros(len(ans), d_out, device=self.device)
        h[:, 10] = 3.0
        h += torch.randn(len(ans), d_out, device=self.device) * 0.03
        w = torch.eye(d_in, d_out, device=self.device, dtype=torch.float32) * 0.30
        w[0, :] = 0.0; w[0, 6] = 0.30
        w[1, :] = 0.0; w[1, 7] = 0.30
        w[2, :] = 0.0; w[2, 2] = 0.30
        w[3, :] = 0.0; w[3, 3] = 0.30
        w = core.rounded_bf16_exact(w)
        g = torch.ones(d_out, device=self.device)

        # Give each step s its own well-conditioned baseline input axis `4 + s` (`4..15`), strictly orthogonal to handles 0..3!
        x[:, :4] = 0.0
        for s in range(steps):
            x[s::steps, 4 + s] = 2.0
        for p_off in range(4):
            x[steps_tot + p_off::4, 4 + p_off] = 2.0

        # Physically self-consistent Stock setup:
        #   - Wrong traces activate x[:, 0] at steps 3..4 and x[:, 1] at steps 7..8 (orthogonal input handles)
        #   - Correct traces activate x[:, 2] at steps 3..4 (producing turn on axis 2) and x[:, 3] at steps 7..8 (axis 3)
        for wi in range(n_c, m_tot):
            x[wi * steps + 3:wi * steps + 5, 4:] = 0.0
            x[wi * steps + 7:wi * steps + 9, 4:] = 0.0
            x[wi * steps + 3, 0] = 2.5
            x[wi * steps + 4, 0] = 2.5
            x[wi * steps + 7, 1] = 2.5
            x[wi * steps + 8, 1] = 2.5
        for ci in range(n_c):
            x[ci * steps + 3:ci * steps + 5, 4:] = 0.0
            x[ci * steps + 7:ci * steps + 9, 4:] = 0.0
            x[ci * steps + 3, 2] = 2.5
            x[ci * steps + 4, 2] = 2.5
            x[ci * steps + 7, 3] = 2.5
            x[ci * steps + 8, 3] = 2.5

        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        orig_t = (m0.to - h / hn).clone()
        orig_l = (m0.log_size - torch.log(hn[:, 0])).clone()

        # Construct 4-merge turn tensor where merges 1..3 carry strong stage signatures + the exact Stock merge turn
        turns_m = np.repeat(orig_t[:steps_tot].detach().cpu().numpy()[:, None, :], merges, axis=1).reshape(m_tot, steps, merges, d_out).copy()
        turns_m[:, :, 0, :] = rng.normal(scale=0.02, size=(m_tot, steps, d_out)).astype(np.float32)
        for s in range(steps):
            turns_m[:, s, 0, (12 + s) % d_out] += 1.00
            turns_m[:, s, 1:, (8 + s) % d_out] += 2.20
        turns_flat = turns_m.reshape(-1, merges, d_out)

        loc_full = core.localize_cohort_steps(turns_flat, step_counts, correct_m, device=self.device)
        cv_half = np.array([True, False] * 6)
        off = loc_full['offsets']
        f0_m, f1_m = np.flatnonzero(cv_half).tolist(), np.flatnonzero(~cv_half).tolist()
        loc_f0 = core.localize_cohort_steps(np.concatenate([turns_flat[off[i][0]:off[i][1]] for i in f0_m]), [steps] * 6, correct_m[f0_m], device=self.device)
        loc_f1 = core.localize_cohort_steps(np.concatenate([turns_flat[off[i][0]:off[i][1]] for i in f1_m]), [steps] * 6, correct_m[f1_m], device=self.device)

        tgt, mT, mL = core.compute_stock_target(2, 1, 'attention', orig_t[:steps_tot], orig_l[:steps_tot], ans[:steps_tot], correct_m)
        f0 = core.make_problem(x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, cv_half, tgt, objective_mode='localized', localized_cohort=loc_f0)
        f1 = core.make_problem(x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, ~cv_half, tgt, objective_mode='localized', localized_cohort=loc_f1)
        fp = core.make_problem(x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, np.ones(m_tot, dtype=bool), tgt, objective_mode='localized', localized_cohort=loc_full)

        realized, written, rec = core.solve_matrix_bf16([f0, f1], fp, w, g)
        self.assertTrue(written)
        self.assertGreater(rec['dw_stable_rank'], 1.5)
        self.assertLess(rec['held_total_ratio'], 0.65)
        self.assertLess(rec['full_after']['intact_wrong_turn_drift_rms'], 0.015)
        self.assertLess(rec['full_after']['corr_turn_drift_rms'], 0.015)

    def test_localized_two_way_donor_row_mean_identity(self) -> None:
        """Verify that mean over active wrong traces of `tc_i` equals mean over C donors of `donor_stage_T[j]`."""
        rng = np.random.default_rng(606)
        turns_flat, step_counts, correct_m = self._build_synthetic_localized_traces(rng, n_c=5, n_w=4, steps=11, merges=4, d=10)
        loc = core.localize_cohort_steps(turns_flat, step_counts, correct_m, device=self.device)
        t_steps = torch.from_numpy(turns_flat[:, 1, :]).double()
        donors = loc['donor_global_rows']
        gamma = loc['gamma']
        off = loc['offsets']
        n_c = len(loc['c_m'])

        t_donors = sum(t_steps[torch.from_numpy(donors[:, j])] for j in range(n_c)) / float(n_c)
        tc_per_w = []
        act_rows, act_wt = [], []
        for wi in loc['w_m']:
            sw, ew = off[wi]
            gw = gamma[sw:ew]
            act = np.flatnonzero(gw > 0.0)
            if len(act):
                wt = gw[act] / float(gw[act].sum())
                tc_per_w.append((torch.from_numpy(wt)[:, None] * t_donors[sw + act]).sum(0))
                act_rows.extend((sw + act).tolist())
                act_wt.extend(wt.tolist())
        act_wt_t = torch.tensor(act_wt, dtype=torch.float64) / float(len(tc_per_w))
        donor_stage = torch.stack([
            (act_wt_t[:, None] * t_steps[torch.from_numpy(donors[act_rows, j])]).sum(0)
            for j in range(n_c)
        ])
        self.assertTrue(torch.allclose(torch.stack(tc_per_w).mean(0), donor_stage.mean(0), atol=1e-14, rtol=1e-14))

    def test_ridge_search_survives_dominant_mode_worsening_hump_above_one(self) -> None:
        """Regression for Reviewer R1 (`20f`): when `eval_k(-2.0) < eval_k(0.0)` because `r0 > 1.0` AND
        `k = 0..8` rises across a fold-disagreeing dominant mode (`1.12 -> 1.26 > 1.0` in both BF16
        and FP32), `solve_matrix_bf16` must neither trap in `k < 0` nor abort at `k = 2..4`, finding
        the generalizing multi-rank basin at `k >= 10` (`ratio < 0.45`, `dw_stable_rank > 1.5`)."""
        torch.manual_seed(707)
        d_in, d_out, n = 16, 16, 48
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 0.15)
        wm = w.clone()
        wm[:3, :] = 0.0
        w = core.rounded_bf16_exact(wm)
        g = torch.ones(d_out, device=self.device) * 1.2
        x = torch.zeros(n, d_in, device=self.device)
        for i in range(n):
            x[i, 3 + (i % 13)] = 1.0
        h = torch.zeros(n, d_out, device=self.device)
        h[:, 15] = 4.0
        for r in range(8):
            x[r, 3:] = 0.0
            x[r, 0] = 20.0 if (r % 2 == 0) else -20.0
        x[0:2, 1] = 0.8
        x[2:4, 2] = 0.8
        x[4:6, 1] = 0.8
        x[6:8, 2] = 0.8
        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)

        def mk_fold(act_r: list[int], opp_sign: float) -> dict:
            ar = torch.tensor(act_r, device=self.device, dtype=torch.long)
            wt = torch.full((len(act_r),), 1.0 / len(act_r), device=self.device, dtype=torch.float64)
            td = m0.to[ar].clone()
            for idx in range(len(act_r)):
                td[idx, 0] += 0.15 * opp_sign * (1.0 if idx % 2 == 0 else -1.0)
            if len(act_r) == 4:
                td[0:2, 1] += 0.45
                td[2:4, 2] += 0.45
            else:
                td[[0, 1, 4, 5], 1] += 0.45
                td[[2, 3, 6, 7], 2] += 0.45
            td = td / td.norm(dim=1, keepdim=True)
            ws = torch.arange(16, 32, device=self.device, dtype=torch.long)
            cr = torch.arange(8, 16, device=self.device, dtype=torch.long)
            pr = torch.arange(32, 48, device=self.device, dtype=torch.long)
            sr = torch.cat([ws, cr, pr])
            rwp = torch.zeros(n, device=self.device)
            rwp[ar] = (100.0 * wt).float()
            rwp[sr] = 10.0 / len(sr)
            rwl = torch.zeros(n, device=self.device)
            rwl[ar] = (10.0 * wt).float()
            rwl[sr] = 10.0 / len(sr)
            cwt = torch.full((len(cr),), 1.0 / len(cr), device=self.device, dtype=torch.float64)
            hn = h.norm(dim=1, keepdim=True)
            return dict(
                objective_mode='localized', x=x, x_sq=(x * x).sum(1), h=h, y0=y0,
                h_unit=h / hn, h_log=torch.log(hn[:, 0]),
                stay_d_target=m0.to.clone(), stay_l_target=m0.log_size.clone(),
                act_rows=ar, act_wt=wt, act_wt_f32=wt.float(),
                act_d_target=td, act_l_target=m0.log_size[ar].clone(),
                w_stay_rows=ws, corr_step_rows=cr, prompt_rows=pr, stay_rows=sr,
                n_wrong=4, n_wrong_active=4, n_correct=8,
                c_row_wt=cwt, c_row_wt_f32=cwt.float(),
                orig_T_c=(cwt.unsqueeze(0) @ (m0.to[cr] - (h / hn)[cr]).double()).squeeze(0),
                orig_L_c=float((cwt * (m0.log_size[cr] - torch.log(hn[cr, 0])).double()).sum()),
                w_perp=100.0, w_para=0.0, c_mean_perp=10.0, c_mean_para=0.0,
                stay_w_perp=10.0, stay_w_para=10.0, row_w_perp=rwp, row_w_para=rwl,
            )

        f0 = mk_fold([0, 1, 2, 3], +1.0)
        f1 = mk_fold([4, 5, 6, 7], -1.0)
        fp = mk_fold([0, 1, 2, 3, 4, 5, 6, 7], 0.0)

        bases = [core.build_preconditioner(f, core.MergeIO(f['y0'], f['h'], g)) for f in (f0, f1)]
        top = float(bases[0][0].max() * bases[0][2].max())
        noth = sum(core.eval_detailed(f, core.MergeIO(f['y0'], f['h'], g))['data_loss'] for f in (f0, f1))

        def eval_ratio(k_val: float) -> tuple[float, float]:
            ch0, _ = core.refine_io(f0, g, top * (2.0 ** -k_val), bases[0])
            ch1, _ = core.refine_io(f1, g, top * (2.0 ** -k_val), bases[1])
            hr = (
                core.eval_detailed(f1, core.MergeIO(f1['x'] @ core.rounded_bf16_exact(w + ch0), f1['h'], g))['data_loss']
                + core.eval_detailed(f0, core.MergeIO(f0['x'] @ core.rounded_bf16_exact(w + ch1), f0['h'], g))['data_loss']
            ) / noth
            hp = (
                core.eval_fast(f1, core.MergeIO(f1['x'] @ (w + ch0), f1['h'], g), 0.0, 0.0)
                + core.eval_fast(f0, core.MergeIO(f0['x'] @ (w + ch1), f0['h'], g), 0.0, 0.0)
            ) / noth
            return hr, hp

        r_neg2, _ = eval_ratio(-2.0)
        r0, p0 = eval_ratio(0.0)
        r2, p2 = eval_ratio(2.0)
        self.assertGreater(r0, 1.05)
        self.assertLess(r_neg2, r0)   # Both R1 traps active simultaneously!
        self.assertGreater(r2, r0)
        self.assertGreater(p2, p0)

        _, written, rec = core.solve_matrix_bf16([f0, f1], fp, w, g)
        self.assertTrue(written)
        self.assertGreaterEqual(rec['ridge_exp'], 10.0)
        self.assertLess(rec['held_total_ratio'], 0.50)
        self.assertGreater(rec['dw_stable_rank'], 1.5)

    def test_localized_step_scale_contracts_ask_preserving_stay_and_0a(self) -> None:
        """Scaling `step_scale` in `objective_mode='localized'` contracts active turn/gain asks linearly
        while leaving all staying targets, variance weights (`1/S_loc`, `1/C_loc`, `1/C_c`), and `0a` zero-ask invariant."""
        rng = np.random.default_rng(808)
        turns_flat, step_counts, correct_m = self._build_synthetic_localized_traces(rng, n_c=4, n_w=4, steps=10, merges=4, d=12)
        loc_full = core.localize_cohort_steps(turns_flat, step_counts, correct_m, device=self.device)
        n_members = len(step_counts)
        steps_tot = sum(step_counts)
        ans = np.concatenate([np.repeat(np.arange(n_members), 10), np.repeat(np.arange(n_members), 3)])
        is_step = np.zeros(len(ans), dtype=bool); is_step[:steps_tot] = True
        x = torch.randn(len(ans), 10, device=self.device) * 0.3
        h = torch.randn(len(ans), 12, device=self.device) * 2.0
        w = core.rounded_bf16_exact(torch.randn(10, 12, device=self.device) * 0.25)
        g = torch.ones(12, device=self.device)
        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        orig_t = (m0.to - h / hn).clone()
        orig_t[:steps_tot] = torch.from_numpy(turns_flat[:, 1, :]).to(self.device)
        orig_l = (m0.log_size - torch.log(hn[:, 0])).clone()
        orig_l[:steps_tot] += torch.where(torch.from_numpy(~correct_m[ans[:steps_tot]]).to(self.device), -0.3, 0.3)
        tgt, mT, mL = core.compute_stock_target(2, 1, 'attention', orig_t[:steps_tot], orig_l[:steps_tot], ans[:steps_tot], correct_m)
        eta = 0.297071129707113
        p1 = core.make_problem(x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, np.ones(n_members, dtype=bool), tgt, step_scale=1.0, objective_mode='localized', localized_cohort=loc_full)
        p_eta = core.make_problem(x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, np.ones(n_members, dtype=bool), tgt, step_scale=eta, objective_mode='localized', localized_cohort=loc_full)
        self.assertGreater(p1['ask_turn_rms'], 0.0)
        self.assertAlmostEqual(p_eta['ask_turn_rms'] / p1['ask_turn_rms'], eta, places=6)
        self.assertAlmostEqual(p_eta['ask_gain'] / p1['ask_gain'], eta, places=6)
        self.assertEqual(p_eta['w_perp'], p1['w_perp'])
        self.assertEqual(p_eta['stay_w_perp'], p1['stay_w_perp'])
        self.assertEqual(p_eta['c_mean_perp'], p1['c_mean_perp'])
        self.assertTrue(torch.equal(p_eta['stay_d_target'], p1['stay_d_target']))
        self.assertTrue(torch.equal(p_eta['stay_l_target'], p1['stay_l_target']))

    def test_localized_multipass_damped_residual_and_overshoot_pullback(self) -> None:
        """io-influence-path/7: start-of-pass `(cur_turn_all, cur_gain_all)` reproduces Pass 1 when cur==orig,
        contracts remaining ask toward immutable Stock goal, pulls back on overshoot, and keeps staying pinned to Stock."""
        rng = np.random.default_rng(707)
        turns_flat, step_counts, correct_m = self._build_synthetic_localized_traces(rng, n_c=4, n_w=4, steps=10, merges=4, d=12)
        loc_full = core.localize_cohort_steps(turns_flat, step_counts, correct_m, device=self.device)
        n_members = len(step_counts)
        steps_tot = sum(step_counts)
        ans = np.concatenate([np.repeat(np.arange(n_members), 10), np.repeat(np.arange(n_members), 3)])
        is_step = np.zeros(len(ans), dtype=bool); is_step[:steps_tot] = True
        x = torch.randn(len(ans), 10, device=self.device) * 0.3
        h = torch.randn(len(ans), 12, device=self.device) * 2.0
        w = core.rounded_bf16_exact(torch.randn(10, 12, device=self.device) * 0.25)
        g = torch.ones(12, device=self.device)
        y0 = x @ w; m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        orig_t = (m0.to - h / hn).clone()
        orig_t[:steps_tot] = torch.from_numpy(turns_flat[:, 1, :]).to(self.device)
        orig_l = (m0.log_size - torch.log(hn[:, 0])).clone()
        orig_l[:steps_tot] += torch.where(torch.from_numpy(~correct_m[ans[:steps_tot]]).to(self.device), -0.3, 0.3)
        tgt, mT, mL = core.compute_stock_target(2, 1, 'attention', orig_t[:steps_tot], orig_l[:steps_tot], ans[:steps_tot], correct_m)
        all_m = np.ones(n_members, dtype=bool)
        eta = 0.31008

        p_pass1_none = core.make_problem(x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, all_m, tgt, step_scale=eta, objective_mode='localized', localized_cohort=loc_full)
        p_pass1_cur = core.make_problem(x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, all_m, tgt, step_scale=eta, objective_mode='localized', localized_cohort=loc_full, cur_turn_all=orig_t, cur_gain_all=orig_l)
        self.assertAlmostEqual(p_pass1_none['ask_turn_rms'], p_pass1_cur['ask_turn_rms'], places=6)
        self.assertTrue(torch.allclose(p_pass1_none['act_d_target'], p_pass1_cur['act_d_target'], atol=1e-6))

        # Simulate Pass 2: active steps moved 60% of the way to immutable Stock goal, while correct drifted slightly
        p_full_goal = core.make_problem(x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, all_m, tgt, step_scale=1.0, objective_mode='localized', localized_cohort=loc_full)
        ar = p_full_goal['act_rows']
        goal_t_act = p_full_goal['act_d_target'] - p_full_goal['h_unit'][ar]
        goal_l_act = p_full_goal['act_l_target'] - p_full_goal['h_log'][ar]
        cur_t_60 = orig_t.clone(); cur_l_60 = orig_l.clone()
        cur_t_60[ar] = orig_t[ar] + 0.6 * (goal_t_act - orig_t[ar])
        cur_l_60[ar] = orig_l[ar] + 0.6 * (goal_l_act - orig_l[ar])
        cur_t_60[p_full_goal['corr_step_rows']] += 0.05  # drifted correct rows MUST still anchor to Stock orig_t!
        p_pass2 = core.make_problem(x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, all_m, tgt, step_scale=eta, objective_mode='localized', localized_cohort=loc_full, cur_turn_all=cur_t_60, cur_gain_all=cur_l_60)
        self.assertAlmostEqual(p_pass2['ask_turn_rms'] / p_pass1_none['ask_turn_rms'], 0.4, places=5)
        self.assertTrue(torch.equal(p_pass2['stay_d_target'], p_pass1_none['stay_d_target']))

        # Simulate overshoot (150% past goal): ask flips sign and pulls back toward Stock goal!
        cur_t_over = orig_t.clone(); cur_l_over = orig_l.clone()
        cur_t_over[ar] = orig_t[ar] + 1.5 * (goal_t_act - orig_t[ar])
        cur_l_over[ar] = orig_l[ar] + 1.5 * (goal_l_act - orig_l[ar])
        p_over = core.make_problem(x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, all_m, tgt, step_scale=eta, objective_mode='localized', localized_cohort=loc_full, cur_turn_all=cur_t_over, cur_gain_all=cur_l_over)
        delta_over = (p_over['act_d_target'] - p_over['h_unit'][ar]) - cur_t_over[ar]
        delta_p1 = (p_pass1_none['act_d_target'] - p_pass1_none['h_unit'][ar]) - orig_t[ar]
        self.assertLess(float((delta_over * delta_p1).sum()), 0.0)
        self.assertAlmostEqual(p_over['ask_turn_rms'] / p_pass1_none['ask_turn_rms'], 0.5, places=5)

    def test_localized_background_staying_anchor_gradient_curvature_and_control_0a(self) -> None:
        """io-influence-path/7: ordinary-text `bg_rows` staying anchor matches exact float64 autograd
        gradient and float64 Gauss-Newton JVP curvature, stays zero-weight at 0a (Control C1)."""
        torch.manual_seed(708)
        rng = np.random.default_rng(708)
        turns_flat, step_counts, correct_m = self._build_synthetic_localized_traces(rng, n_c=4, n_w=4, steps=10, merges=4, d=12)
        loc_full = core.localize_cohort_steps(turns_flat, step_counts, correct_m, device=self.device)
        n_members = len(step_counts); steps_tot = sum(step_counts)
        ans = np.concatenate([np.repeat(np.arange(n_members), 10), np.repeat(np.arange(n_members), 3)])
        is_step = np.zeros(len(ans), dtype=bool); is_step[:steps_tot] = True
        d_in, d_out = 10, 12
        x = torch.randn(len(ans), d_in, device=self.device) * 0.3
        h = torch.randn(len(ans), d_out, device=self.device) * 2.0
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 0.25)
        g = torch.ones(d_out, device=self.device)
        y0 = x @ w; m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        orig_t = (m0.to - h / hn).clone()
        orig_t[:steps_tot] = torch.from_numpy(turns_flat[:, 1, :]).to(self.device)
        orig_l = (m0.log_size - torch.log(hn[:, 0])).clone()
        # Drifted Pass-2 h and current turns
        h_p2 = h + 0.05 * torch.randn_like(h)
        cur_t = orig_t + 0.03 * torch.randn_like(orig_t)
        cur_l = orig_l + 0.01 * torch.randn_like(orig_l)

        # 4 synthetic background prompts (12 tokens each)
        bg_ans = np.repeat(np.arange(4), 12)
        bg_mask = np.array([True, False, True, False])
        bg_x = torch.randn(len(bg_ans), d_in, device=self.device) * 0.4
        bg_h = torch.randn(len(bg_ans), d_out, device=self.device) * 2.0
        bg_y0 = bg_x @ w; bg_m0 = core.MergeIO(bg_y0, bg_h, g)
        bg_hn = bg_h.norm(dim=1, keepdim=True)
        bg_ot = (bg_m0.to - bg_h / bg_hn).clone() + 0.02 * torch.randn(len(bg_ans), d_out, device=self.device)
        bg_ol = (bg_m0.log_size - torch.log(bg_hn[:, 0])).clone()

        tgt, mT, mL = core.compute_stock_target(2, 1, 'attention', orig_t[:steps_tot], orig_l[:steps_tot], ans[:steps_tot], correct_m)
        prob = core.make_problem(
            x, h_p2, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, np.ones(n_members, dtype=bool), tgt,
            step_scale=0.40, objective_mode='localized', localized_cohort=loc_full,
            cur_turn_all=cur_t, cur_gain_all=cur_l,
            bg_x_all=bg_x, bg_h_all=bg_h, bg_y0_all=bg_y0, bg_orig_turn_all=bg_ot, bg_orig_gain_all=bg_ol,
            bg_answer_of=bg_ans, bg_member_mask=bg_mask,
        )
        self.assertEqual(len(prob['bg_rows']), 24)
        dw = torch.randn(d_in, d_out, device=self.device) * 0.01
        ridge = 0.1
        m_cur = core.MergeIO(prob['y0'] + prob['x'] @ dw, prob['h'], g)
        grad_neg_half = core.downhill_direction(prob, m_cur, dw, ridge=ridge)
        direction = torch.randn_like(dw)
        direction = direction / direction.norm()

        # Exact float64 PyTorch autograd + Gauss-Newton JVP parity
        x64 = prob['x'].double(); h64 = prob['h'].double(); y064 = prob['y0'].double(); g64 = g.double()
        ar, ws, cr, pr, bg = prob['act_rows'], prob['w_stay_rows'], prob['corr_step_rows'], prob['prompt_rows'], prob['bg_rows']
        act_wt = prob['act_wt'].double()
        act_dt, act_lt = prob['act_d_target'].double(), prob['act_l_target'].double()
        stay_dt, stay_lt = prob['stay_d_target'].double(), prob['stay_l_target'].double()
        c_wt = prob['c_row_wt'].double()
        cm_t, cm_l = prob['orig_T_c'].double(), float(prob['orig_L_c'])
        hu64, hl64 = prob['h_unit'].double(), prob['h_log'].double()

        def _merge_f64(dw_var: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            y = y064 + x64 @ dw_var
            rms = torch.sqrt((y * y).mean(dim=1, keepdim=True) + 1e-6)
            a = (y / rms) * g64
            u = h64 + a
            un = u.norm(dim=1, keepdim=True).clamp_min(1e-12)
            return u / un, torch.log(un[:, 0])

        def _loss_f64(dw_var: torch.Tensor) -> torch.Tensor:
            to, ls = _merge_f64(dw_var)
            val = ridge * (dw_var * dw_var).sum()
            if len(ar) > 0:
                if prob['w_perp'] > 0.0:
                    val = val + prob['w_perp'] * (act_wt * ((to[ar] - act_dt) ** 2).sum(dim=1)).sum()
                if prob['w_para'] > 0.0:
                    val = val + prob['w_para'] * (act_wt * ((ls[ar] - act_lt) ** 2)).sum()
            for idx_g in (ws, cr, pr, bg):
                if len(idx_g) > 0:
                    val = val + prob['stay_w_perp'] * ((to[idx_g] - stay_dt[idx_g]) ** 2).sum() / len(idx_g)
                    val = val + prob['stay_w_para'] * ((ls[idx_g] - stay_lt[idx_g]) ** 2).sum() / len(idx_g)
            if len(cr) > 0:
                if prob['c_mean_perp'] > 0.0:
                    rc_t = (c_wt.unsqueeze(0) @ (to[cr] - hu64[cr])).squeeze(0) - cm_t
                    val = val + prob['c_mean_perp'] * (rc_t * rc_t).sum()
                if prob['c_mean_para'] > 0.0:
                    rc_l = (c_wt * (ls[cr] - hl64[cr])).sum() - cm_l
                    val = val + prob['c_mean_para'] * (rc_l * rc_l)
            return val

        dw64 = dw.double().requires_grad_(True)
        (auto_g,) = torch.autograd.grad(_loss_f64(dw64), dw64)
        ana_g = -2.0 * grad_neg_half.double()
        rel_grad_err = float((ana_g - auto_g).norm() / auto_g.norm().clamp_min(1e-12))
        self.assertLess(rel_grad_err, 1e-5)

        _, (j_to, j_ls) = torch.autograd.functional.jvp(_merge_f64, (dw.double(),), (direction.double(),))
        gn_ref = ridge * float((direction.double() ** 2).sum())
        if len(ar) > 0:
            if prob['w_perp'] > 0.0:
                gn_ref += prob['w_perp'] * float((act_wt * (j_to[ar] ** 2).sum(dim=1)).sum())
            if prob['w_para'] > 0.0:
                gn_ref += prob['w_para'] * float((act_wt * (j_ls[ar] ** 2)).sum())
        for idx_g in (ws, cr, pr, bg):
            if len(idx_g) > 0:
                gn_ref += prob['stay_w_perp'] * float((j_to[idx_g] ** 2).sum() / len(idx_g))
                gn_ref += prob['stay_w_para'] * float((j_ls[idx_g] ** 2).sum() / len(idx_g))
        if len(cr) > 0:
            if prob['c_mean_perp'] > 0.0:
                d_ct = (c_wt.unsqueeze(0) @ j_to[cr]).squeeze(0)
                gn_ref += prob['c_mean_perp'] * float((d_ct * d_ct).sum())
            if prob['c_mean_para'] > 0.0:
                d_cl = float((c_wt * j_ls[cr]).sum())
                gn_ref += prob['c_mean_para'] * (d_cl * d_cl)

        curv = core.directional_curvature(prob, m_cur, direction, prob['x'] @ direction, ridge=ridge)
        rel_curv_err = abs(curv - gn_ref) / max(abs(gn_ref), 1e-12)
        self.assertLess(rel_curv_err, 1e-5)
        det = core.eval_detailed(prob, m_cur)
        self.assertGreater(det['bg_turn_drift_rms'], 0.0)

        # Control C1: at merge 0a (turn_excluded_embedding=True), bg_rows gets 0.0 weight and nothing moves!
        tgt0, _, _ = core.compute_stock_target(0, 0, 'attention', orig_t[:steps_tot], orig_l[:steps_tot], ans[:steps_tot], correct_m, exclude_first_merge_turn=True)
        p0 = core.make_problem(
            x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, np.ones(n_members, dtype=bool), tgt0,
            step_scale=0.40, objective_mode='localized', localized_cohort=loc_full,
            bg_x_all=bg_x, bg_h_all=bg_h, bg_y0_all=bg_y0, bg_orig_turn_all=bg_ot, bg_orig_gain_all=bg_ol,
            bg_answer_of=bg_ans, bg_member_mask=bg_mask,
        )
        self.assertEqual(p0['stay_w_perp'], 0.0)
        self.assertEqual(core.eval_fast(p0, core.MergeIO(p0['y0'], p0['h'], g), 0.0, 0.0), 0.0)

    def test_evaluate_localized_half0_objective_matrix_invariants(self) -> None:
        """Purely computational realized Half-0 objective `evaluate_localized_half0_objective_matrix`:
        zero stay at Stock, strictly decreases toward Stock goal, penalizes right/bg drift, zero at excluded 0a."""
        rng = np.random.default_rng(709)
        turns_flat, step_counts, correct_m = self._build_synthetic_localized_traces(rng, n_c=4, n_w=4, steps=10, merges=4, d=12)
        loc_full = core.localize_cohort_steps(turns_flat, step_counts, correct_m, device=self.device)
        steps_tot = sum(step_counts)
        orig_t = np.vstack([turns_flat[:, 1, :], rng.normal(scale=0.2, size=(24, 12)).astype(np.float32)])
        orig_l = rng.normal(scale=0.05, size=(steps_tot + 24,)).astype(np.float32)
        bg_ot = rng.normal(scale=0.2, size=(20, 12)).astype(np.float32)
        bg_ol = rng.normal(scale=0.05, size=(20,)).astype(np.float32)

        r_stock = core.evaluate_localized_half0_objective_matrix(
            orig_t, orig_l, orig_t, orig_l, steps_tot, loc_full,
            bg_orig_turn=bg_ot, bg_orig_gain=bg_ol, bg_cur_turn=bg_ot, bg_cur_gain=bg_ol,
        )
        self.assertEqual(r_stock['j_stay'], 0.0)
        self.assertEqual(r_stock['active_sq_err_closed_pct'], 0.0)
        self.assertEqual(r_stock['bg_step_rms'], 0.0)
        self.assertGreater(r_stock['j_active'], 0.0)

        # Move ONLY active wrong steps halfway toward matched C donors -> j_total drops, j_stay stays 0!
        cur_t = orig_t.copy()
        act_idx = np.flatnonzero(loc_full['gamma'] > 0.0)
        donors = loc_full['donor_global_rows'][act_idx]
        t_don = np.mean(orig_t[:steps_tot][donors], axis=1)
        cur_t[act_idx] = orig_t[act_idx] + 0.5 * (t_don - orig_t[act_idx])
        r_mid = core.evaluate_localized_half0_objective_matrix(
            orig_t, orig_l, cur_t, orig_l, steps_tot, loc_full,
            bg_orig_turn=bg_ot, bg_orig_gain=bg_ol, bg_cur_turn=bg_ot, bg_cur_gain=bg_ol,
        )
        self.assertLess(r_mid['j_total'], r_stock['j_total'])
        self.assertEqual(r_mid['j_stay'], 0.0)
        self.assertGreater(r_mid['active_sq_err_closed_pct'], 60.0)

        # Drift background -> j_stay_bg > 0 and bg_step_rms > 0
        r_bg = core.evaluate_localized_half0_objective_matrix(
            orig_t, orig_l, cur_t, orig_l, steps_tot, loc_full,
            bg_orig_turn=bg_ot, bg_orig_gain=bg_ol, bg_cur_turn=bg_ot + 0.1, bg_cur_gain=bg_ol,
        )
        self.assertGreater(r_bg['j_stay_bg'], 0.0)
        self.assertGreater(r_bg['bg_step_rms'], 0.0)
        self.assertGreater(r_bg['j_total'], r_mid['j_total'])

        # Excluded 0a reports exact 0.0 objective + exact max_abs_diff
        r_0a = core.evaluate_localized_half0_objective_matrix(orig_t, orig_l, orig_t, orig_l, steps_tot, loc_full, exclude_merge=True)
        self.assertEqual(r_0a['j_total'], 0.0)
        self.assertEqual(r_0a['max_abs_turn_diff'], 0.0)

    def test_split_passed_with_bg_matches_separate_passed_order(self) -> None:
        """Combined `passed(fit + bg)` splits back into exact `[answers, questions]` order for fit and bg."""
        fit_m = [dict(id='f0', steps=3, question=2), dict(id='f1', steps=4, question=1)]
        bg_m = [dict(id='b0', steps=2, question=3), dict(id='b1', steps=5, question=2)]
        # Synthetic per-member answer & question rows tagged with unique integer IDs
        fa = [np.full((m['steps'], 4), 100 + i, dtype=np.float32) for i, m in enumerate(fit_m)]
        ba = [np.full((m['steps'], 4), 200 + i, dtype=np.float32) for i, m in enumerate(bg_m)]
        fq = [np.full((m['question'], 4), 300 + i, dtype=np.float32) for i, m in enumerate(fit_m)]
        bq = [np.full((m['question'], 4), 400 + i, dtype=np.float32) for i, m in enumerate(bg_m)]
        comb = np.concatenate(fa + ba + fq + bq, axis=0)
        expected_fit = np.concatenate(fa + fq, axis=0)
        expected_bg = np.concatenate(ba + bq, axis=0)
        got_fit, got_bg = exp._split_passed_with_bg(comb, fit_m, bg_m)
        self.assertTrue(np.array_equal(got_fit, expected_fit))
        self.assertTrue(np.array_equal(got_bg, expected_bg))

    def test_run_a_and_b_builder_mode_dispatch_and_clean60_cohort_loading(self) -> None:
        """Single-pass `/6` is selected when `iterative` is False/absent (never driven by `max_passes`);
        `iterative=True` or `stopping_mode='wrong_trace_approximated_correct_trace'` dispatches to
        open-ended `iterative_localized` (`/7`); legacy free-gen modes are rejected."""
        from pipeline.weight_edit.io_influence_ops import matrices
        decl_a = dict(
            parameters=dict(step_scale=dict(value=1.0)),
            rule=dict(
                objective_mode='localized',
                cohort_source='studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json',
                cohort_tokens_source='studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-observe-tokens.json',
                localized_stay_terms=True,
                localized_unshrunk_donor=False,
            ),
        )
        self.assertEqual(exp._select_builder_mode(decl_a), 'single_pass')

        decl_b2 = dict(
            parameters=dict(step_scale=dict(value=1.0)),
            rule=dict(
                objective_mode='localized',
                cohort_source='studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json',
                cohort_tokens_source='studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-observe-tokens.json',
                localized_stay_terms=False,
                localized_unshrunk_donor=True,
            ),
        )
        self.assertEqual(exp._select_builder_mode(decl_b2), 'single_pass')

        decl_v7_iter = dict(
            parameters=dict(step_scale=dict(value=0.4)),
            rule=dict(
                objective_mode='localized',
                iterative=True,
                stopping_mode=exp.CANONICAL_TRACE_STOP_SIGNAL,
                cohort_source='studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json',
            ),
        )
        self.assertEqual(exp._select_builder_mode(decl_v7_iter), 'iterative_localized')

        decl_v7_by_signal = dict(
            parameters=dict(step_scale=dict(value=0.4)),
            rule=dict(
                objective_mode='localized',
                stopping_mode=exp.CANONICAL_TRACE_STOP_SIGNAL,
            ),
        )
        self.assertEqual(exp._select_builder_mode(decl_v7_by_signal), 'iterative_localized')

        with self.assertRaises(ValueError):
            exp._select_builder_mode(dict(parameters=dict(), rule=dict(objective_mode='differential', iterative=True)))
        with self.assertRaises(ValueError):
            exp._select_builder_mode(dict(parameters=dict(), rule=dict(objective_mode='differential', per_correct_stock_anchor=True)))
        with self.assertRaises(ValueError):
            exp._select_builder_mode(dict(parameters=dict(), rule=dict(objective_mode='localized', stopping_mode='stay_ceiling_j_loc')))
        with self.assertRaises(ValueError):
            exp._select_builder_mode(dict(
                parameters=dict(),
                rule=dict(objective_mode='localized', iterative=False, stopping_mode=exp.CANONICAL_TRACE_STOP_SIGNAL),
            ))

        members, idx = exp.load_cohort(decl_a)
        self.assertEqual(len(members), 60)
        order = list(matrices(idx['layers']))
        self.assertEqual(len(order), 70)
        fit_m, unseen_m = exp.split_halves(members)
        self.assertEqual(len(fit_m), 30)
        self.assertEqual(len(unseen_m), 30)
        self.assertEqual(sum(1 for m in fit_m if m['correct']), 15)
        self.assertEqual(sum(1 for m in unseen_m if m['correct']), 15)
        bg = exp.load_background_anchor(dict(rule=dict(
            background_anchor_source='studies/04-round-2-overlap/inputs/clean-60-v2/background-anchor-8.json',
        )))
        self.assertEqual(len(bg), 8)
        self.assertEqual(exp.load_background_anchor(decl_a), [])
        self.assertTrue(hasattr(exp, 'math') and exp.math.isfinite(1.0))

    def test_localized_unbraked_b1_and_unshrunk_b2_autograd_jvp_zero_support_and_bf16(self) -> None:
        """End-to-end Run B1 (`stay=False`) & Run B2 (`stay=False, unshrunk=True`):
        exact float64 autograd gradient + Gauss-Newton JVP parity, `eval_fast == eval_detailed == evaluate_localized_half0_objective_matrix`,
        passive drift reporting, `n_w_act==1` stability, zero-support fold refusal, `0a==0.0`, and BF16 realized objective improvement."""
        torch.manual_seed(801)
        rng = np.random.default_rng(801)
        n_c, n_w, steps, d_in, d_out = 4, 4, 10, 14, 12
        n_members = n_c + n_w
        turns_flat, step_counts, correct_m = self._build_synthetic_localized_traces(rng, n_c=n_c, n_w=n_w, steps=steps, merges=4, d=d_out)
        loc_full = core.localize_cohort_steps(turns_flat, step_counts, correct_m, device=self.device)
        steps_tot = sum(step_counts)
        q_counts = [3] * n_members
        ans = np.concatenate([
            np.repeat(np.arange(n_members), step_counts),
            np.repeat(np.arange(n_members), q_counts),
        ])
        is_step = np.zeros(len(ans), dtype=bool)
        is_step[:steps_tot] = True

        x = core.rounded_bf16_exact(torch.randn(len(ans), d_in, device=self.device) * 0.4)
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 0.15)
        g = torch.ones(d_out, device=self.device) + 0.1 * torch.randn(d_out, device=self.device)
        h = torch.randn(len(ans), d_out, device=self.device) * 2.0
        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        orig_t = (m0.to - h / hn).clone()
        orig_t[:steps_tot] = torch.from_numpy(turns_flat[:, 1, :]).to(self.device)
        orig_l = (m0.log_size - torch.log(hn[:, 0])).clone()
        # Inject tiny weak gain signal so standard mode gates gain out (G_L <= 2 C_L) while B2 still targets it!
        orig_l[:steps_tot] += 1e-4 * torch.randn(steps_tot, device=self.device)

        tgt, mT, mL = core.compute_stock_target(2, 1, 'attention', orig_t[:steps_tot], orig_l[:steps_tot], ans[:steps_tot], correct_m)
        all_mask = np.ones(n_members, dtype=bool)

        for label, stay_flag, unshrunk_flag in (('B1', False, False), ('B2', False, True)):
            prob = core.make_problem(
                x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, all_mask, tgt,
                step_scale=1.0, objective_mode='localized', localized_cohort=loc_full,
                localized_stay_terms=stay_flag, localized_unshrunk_donor=unshrunk_flag,
            )
            self.assertEqual(prob['stay_w_perp'], 0.0, msg=label)
            self.assertEqual(prob['stay_w_para'], 0.0, msg=label)
            self.assertEqual(prob['c_mean_perp'], 0.0, msg=label)
            self.assertEqual(prob['c_mean_para'], 0.0, msg=label)
            if unshrunk_flag:
                self.assertEqual(prob['sigma_turn'], 1.0)
                self.assertEqual(prob['sigma_gain'], 1.0)
                self.assertGreater(prob['w_perp'], 0.0)
                self.assertGreater(prob['w_para'], 0.0)
                # Raw donor target check (no gamma shrinkage!)
                donors = loc_full['donor_global_rows'][prob['act_rows'].cpu().numpy()]
                t_don = orig_t[:steps_tot].double()[torch.from_numpy(donors).to(self.device)].mean(dim=1)
                expected_d = prob['h_unit'][prob['act_rows']] + t_don.float()
                self.assertLess(float((prob['act_d_target'] - expected_d).abs().max()), 1e-6)

            dw = torch.randn(d_in, d_out, device=self.device) * 0.02
            ridge = 0.05
            m_cur = core.MergeIO(prob['y0'] + prob['x'] @ dw, prob['h'], g)
            ef = core.eval_fast(prob, m_cur, 0.0, 0.0)
            det = core.eval_detailed(prob, m_cur)
            self.assertAlmostEqual(ef, det['data_loss'], places=6)
            self.assertEqual(det['loss_s_perp'], 0.0)
            self.assertEqual(det['loss_s_para'], 0.0)
            self.assertEqual(det['loss_c_mean_perp'], 0.0)
            self.assertEqual(det['loss_c_mean_para'], 0.0)
            # Passive drift metrics remain measured and strictly positive under non-zero dw!
            self.assertGreater(det['corr_turn_drift_rms'], 0.0)
            self.assertGreater(det['intact_wrong_turn_drift_rms'], 0.0)
            self.assertGreater(det['prompt_turn_drift_rms'], 0.0)

            # Parity between eval_detailed and evaluate_localized_half0_objective_matrix
            cur_t_np = (m_cur.to - prob['h_unit']).detach().cpu().numpy()
            cur_l_np = (m_cur.log_size - prob['h_log']).detach().cpu().numpy()
            orig_t_np = orig_t.detach().cpu().numpy()
            orig_l_np = orig_l.detach().cpu().numpy()
            j_mat = core.evaluate_localized_half0_objective_matrix(
                orig_t_np, orig_l_np, cur_t_np, cur_l_np, steps_tot, loc_full,
                localized_stay_terms=stay_flag, localized_unshrunk_donor=unshrunk_flag,
            )
            self.assertEqual(j_mat['j_stay'], 0.0)
            self.assertAlmostEqual(j_mat['j_total'], j_mat['j_active'], places=10)
            self.assertAlmostEqual(j_mat['j_active'], det['data_loss'], places=4)
            self.assertGreater(j_mat['right_step_rms'], 0.0)

            # Float64 PyTorch autograd gradient & Gauss-Newton JVP curvature parity
            grad_neg_half = core.downhill_direction(prob, m_cur, dw, ridge=ridge)
            direction = torch.randn_like(dw)
            direction = direction / direction.norm()
            x64, h64, y064, g64 = prob['x'].double(), prob['h'].double(), prob['y0'].double(), g.double()
            ar = prob['act_rows']
            act_wt = prob['act_wt'].double()
            act_dt, act_lt = prob['act_d_target'].double(), prob['act_l_target'].double()

            def _merge_f64(dw_var: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                y = y064 + x64 @ dw_var
                rms = torch.sqrt((y * y).mean(dim=1, keepdim=True) + 1e-6)
                u = h64 + (y / rms) * g64
                un = u.norm(dim=1, keepdim=True).clamp_min(1e-12)
                return u / un, torch.log(un[:, 0])

            def _loss_f64(dw_var: torch.Tensor) -> torch.Tensor:
                to, ls = _merge_f64(dw_var)
                val = ridge * (dw_var * dw_var).sum()
                if prob['w_perp'] > 0.0:
                    val = val + prob['w_perp'] * (act_wt * ((to[ar] - act_dt) ** 2).sum(dim=1)).sum()
                if prob['w_para'] > 0.0:
                    val = val + prob['w_para'] * (act_wt * ((ls[ar] - act_lt) ** 2)).sum()
                return val

            dw64 = dw.double().requires_grad_(True)
            (auto_g,) = torch.autograd.grad(_loss_f64(dw64), dw64)
            ana_g = -2.0 * grad_neg_half.double()
            self.assertLess(float((ana_g - auto_g).norm() / auto_g.norm().clamp_min(1e-12)), 1e-5, msg=label)

            _, (j_to, j_ls) = torch.autograd.functional.jvp(_merge_f64, (dw.double(),), (direction.double(),))
            gn_ref = ridge * float((direction.double() ** 2).sum())
            if prob['w_perp'] > 0.0:
                gn_ref += prob['w_perp'] * float((act_wt * (j_to[ar] ** 2).sum(dim=1)).sum())
            if prob['w_para'] > 0.0:
                gn_ref += prob['w_para'] * float((act_wt * (j_ls[ar] ** 2)).sum())
            curv = core.directional_curvature(prob, m_cur, direction, prob['x'] @ direction, ridge=ridge)
            self.assertLess(abs(curv - gn_ref) / max(abs(gn_ref), 1e-12), 1e-5, msg=label)

        # Control C1: merge 0a stays algebraically zero-ask even under B2 (`localized_unshrunk_donor=True`)!
        tgt0, _, _ = core.compute_stock_target(0, 0, 'attention', orig_t[:steps_tot], orig_l[:steps_tot], ans[:steps_tot], correct_m, exclude_first_merge_turn=True)
        p0_b2 = core.make_problem(
            x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, all_mask, tgt0,
            step_scale=1.0, objective_mode='localized', localized_cohort=loc_full,
            localized_stay_terms=False, localized_unshrunk_donor=True,
        )
        self.assertEqual(p0_b2['sigma_turn'], 0.0)
        self.assertEqual(p0_b2['sigma_gain'], 0.0)
        self.assertEqual(p0_b2['w_perp'], 0.0)
        self.assertEqual(p0_b2['w_para'], 0.0)
        real_0a, wr_0a, rec_0a = core.solve_matrix_bf16([p0_b2, p0_b2], p0_b2, w, g)
        self.assertFalse(wr_0a)
        self.assertEqual(rec_0a['selected'], 'no_change_zero_ask')
        self.assertTrue(torch.equal(real_0a, w))

        # Single-active-trace fold (`n_w_act == 1`) under B2 must remain finite with zero NaN
        loc_one = dict(loc_full)
        gamma_one = np.zeros_like(loc_full['gamma'])
        first_w = loc_full['w_m'][0]
        sw, ew = loc_full['offsets'][first_w]
        gamma_one[sw:ew] = loc_full['gamma'][sw:ew]
        loc_one['gamma'] = gamma_one
        p_one = core.make_problem(
            x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, all_mask, tgt,
            step_scale=1.0, objective_mode='localized', localized_cohort=loc_one,
            localized_stay_terms=False, localized_unshrunk_donor=True,
        )
        self.assertEqual(p_one['n_wrong_active'], 1)
        self.assertTrue(math.isfinite(p_one['w_perp']) and p_one['w_perp'] > 0.0)
        self.assertTrue(math.isfinite(p_one['w_para']) and p_one['w_para'] > 0.0)

        # Zero-support fold under `localized_stay_terms=False` returns `no_change_zero_support_fold` symmetrically
        loc_empty = dict(loc_full)
        loc_empty['gamma'] = np.zeros_like(loc_full['gamma'])
        p_empty = core.make_problem(
            x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, all_mask, tgt,
            step_scale=1.0, objective_mode='localized', localized_cohort=loc_empty,
            localized_stay_terms=False, localized_unshrunk_donor=True,
        )
        p_nonempty = core.make_problem(
            x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, all_mask, tgt,
            step_scale=1.0, objective_mode='localized', localized_cohort=loc_full,
            localized_stay_terms=False, localized_unshrunk_donor=True,
        )
        for pair in ([p_empty, p_nonempty], [p_nonempty, p_empty]):
            r_z, wr_z, rec_z = core.solve_matrix_bf16(pair, p_nonempty, w, g)
            self.assertFalse(wr_z)
            self.assertEqual(rec_z['selected'], 'no_change_zero_support_fold')
            self.assertTrue(torch.equal(r_z, w))

        # Full BF16 2-fold solve under B2 strictly lowers realized BF16 unshrunk donor objective
        cv_half = np.zeros(n_members, dtype=bool)
        for grp in (~correct_m, correct_m):
            cv_half[np.flatnonzero(grp)[::2]] = True
        off = loc_full['offsets']
        f0_m = [i for i in range(n_members) if cv_half[i]]
        f1_m = [i for i in range(n_members) if not cv_half[i]]
        loc_f0 = core.localize_cohort_steps(np.concatenate([turns_flat[off[i][0]:off[i][1]] for i in f0_m], 0), [step_counts[i] for i in f0_m], correct_m[f0_m], device=self.device)
        loc_f1 = core.localize_cohort_steps(np.concatenate([turns_flat[off[i][0]:off[i][1]] for i in f1_m], 0), [step_counts[i] for i in f1_m], correct_m[f1_m], device=self.device)
        # Align orig_t to exact current Stock MergeIO on intact steps while keeping clean divergent active gap
        orig_t_s = (m0.to - h / hn).clone()
        orig_t_s[:steps_tot] = (m0.to[:steps_tot] - h[:steps_tot] / hn[:steps_tot]).clone()
        act_mask = torch.from_numpy(loc_full['gamma'] > 0.0).to(self.device)
        x_sig = x.clone()
        x_sig[:steps_tot][act_mask] += 1.2 * torch.ones(1, d_in, device=self.device)
        x_sig = core.rounded_bf16_exact(x_sig)
        y0_s = x_sig @ w
        m0_s = core.MergeIO(y0_s, h, g)
        orig_t_s = (m0_s.to - h / hn).clone()
        orig_l_s = (m0_s.log_size - torch.log(hn[:, 0])).clone()
        # Shift correct donors coherently along output dim 0 so a shared multi-row weight move closes both folds
        for ci in loc_full['c_m']:
            sc, ec = off[ci]
            orig_t_s[sc:ec, 0] += 0.35
            orig_l_s[sc:ec] += 0.08
        tgt_s, mTs, mLs = core.compute_stock_target(2, 1, 'attention', orig_t_s[:steps_tot], orig_l_s[:steps_tot], ans[:steps_tot], correct_m)
        pf0 = core.make_problem(x_sig, h, y0_s, orig_t_s, orig_l_s, mTs, mLs, ans, is_step, correct_m, cv_half, tgt_s, step_scale=1.0, objective_mode='localized', localized_cohort=loc_f0, localized_stay_terms=False, localized_unshrunk_donor=True)
        pf1 = core.make_problem(x_sig, h, y0_s, orig_t_s, orig_l_s, mTs, mLs, ans, is_step, correct_m, ~cv_half, tgt_s, step_scale=1.0, objective_mode='localized', localized_cohort=loc_f1, localized_stay_terms=False, localized_unshrunk_donor=True)
        pfull = core.make_problem(x_sig, h, y0_s, orig_t_s, orig_l_s, mTs, mLs, ans, is_step, correct_m, all_mask, tgt_s, step_scale=1.0, objective_mode='localized', localized_cohort=loc_full, localized_stay_terms=False, localized_unshrunk_donor=True)
        real_b2, wr_b2, rec_b2 = core.solve_matrix_bf16([pf0, pf1], pfull, w, g)
        self.assertTrue(wr_b2)
        self.assertLess(rec_b2['full_after']['data_loss'], rec_b2['full_before']['data_loss'])
        self.assertEqual(rec_b2['full_after']['loss_s_perp'], 0.0)
        self.assertEqual(rec_b2['full_after']['loss_c_mean_perp'], 0.0)
        self.assertTrue(torch.equal(real_b2, core.rounded_bf16_exact(real_b2)))

    def test_reused_baseline_content_integrity_catches_tamper_and_skip_eval_prose(self) -> None:
        """Content-bound baseline reuse detects a 1-byte tamper in any `.f32` file, and `--skip-eval` prose reports `not evaluated`."""
        import hashlib
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / 'baseline'
            bdir.mkdir()
            fit_members = [dict(id='m0', steps=2, question=1), dict(id='m1', steps=2, question=1)]
            order = [(0, 0, 'attention'), (1, 0, 'ffn')]
            model_sha = 'a' * 64
            files_sha = {}
            files_bytes = {}
            for _, layer_i, kind_i in order:
                t_arr = np.zeros((6, 1536), dtype='<f4')
                g_arr = np.zeros((6,), dtype='<f4')
                tf = bdir / f'turn-{kind_i}-{layer_i}.f32'
                gf = bdir / f'gain-{kind_i}-{layer_i}.f32'
                t_arr.tofile(tf)
                g_arr.tofile(gf)
                for f in (tf, gf):
                    files_sha[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
                    files_bytes[f.name] = f.stat().st_size
            idx_path = bdir / 'index.json'
            idx_path.write_text(json.dumps(dict(model_sha256=model_sha, members=['m0', 'm1'])))
            idx_sha = hashlib.sha256(idx_path.read_bytes()).hexdigest()
            agg = hashlib.sha256(''.join(f'{k}:{files_sha[k]}\n' for k in sorted(files_sha)).encode()).hexdigest()
            man_path = Path(td) / 'manifest.json'
            man_path.write_text(json.dumps(dict(
                model_sha256=model_sha, members=['m0', 'm1'], index_sha256=idx_sha,
                file_count=len(files_sha), files_digest_sha256=agg,
                files_sha256=files_sha, files_bytes=files_bytes,
            )))

            integ = exp._verify_baseline_dir_integrity(
                bdir, fit_members, order, expected_model_sha256=model_sha, manifest_path=man_path, require_manifest=True,
            )
            self.assertTrue(integ['manifest_verified'])
            self.assertFalse(integ['independent_reproduction'])
            self.assertEqual(integ['mode'], 'reused_baseline_content_integrity')
            self.assertEqual(integ['files'], 4)

            # Missing manifest when require_manifest=True MUST raise ValueError!
            with self.assertRaises(ValueError):
                exp._verify_baseline_dir_integrity(
                    bdir, fit_members, order, expected_model_sha256=model_sha, manifest_path=None, require_manifest=True,
                )

            # Unexpected extra .f32 file in baseline dir MUST raise ValueError!
            extra_f = bdir / 'extra-rogue.f32'
            extra_f.write_bytes(b'\x00' * 16)
            with self.assertRaises(ValueError):
                exp._verify_baseline_dir_integrity(
                    bdir, fit_members, order, expected_model_sha256=model_sha, manifest_path=man_path, require_manifest=True,
                )
            extra_f.unlink()

            # Flip 1 byte in one .f32 file -> MUST raise ValueError!
            target_f = bdir / 'gain-attention-0.f32'
            raw = bytearray(target_f.read_bytes())
            raw[0] ^= 0x01
            target_f.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                exp._verify_baseline_dir_integrity(
                    bdir, fit_members, order, expected_model_sha256=model_sha, manifest_path=man_path, require_manifest=True,
                )

        # Public edition: the streams are private. Verify the actual manifest
        # and that absence of the payload cannot be reported as a verified baseline.
        clean_decl = dict(
            model_sha256='6a737131362433969a148503c92ef28cf7cf80648ac8ec74af19413a331b575c',
            rule=dict(
                cohort_source='studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json',
                cohort_tokens_source='studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-observe-tokens.json',
                reuse_stock_half0_baseline=True,
                stock_half0_reference_baseline='studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/baseline',
                stock_half0_baseline_manifest='studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-half0-baseline-sha256.json',
            ),
        )
        c_mem, c_idx = exp.load_cohort(clean_decl)
        c_fit, _ = exp.split_halves(c_mem)
        from pipeline.weight_edit.io_influence_ops import matrices
        receipt = json.loads((ROOT / clean_decl["rule"]["stock_half0_baseline_manifest"]).read_text())
        self.assertEqual(receipt["file_count"], 140)
        self.assertEqual(len(receipt["files_sha256"]), 140)
        self.assertEqual(set(receipt["files_sha256"]), set(receipt["files_bytes"]))
        self.assertEqual(receipt["index_sha256"], "a86589f27f14316351f2d9da4b2d591ab1942c420161d96c590264493bb7159c")
        if not (ROOT / receipt["baseline_dir"] / "index.json").exists():
            with self.assertRaisesRegex(ValueError, "Missing Stock baseline index"):
                exp._resolve_reused_stock_half0_baseline(clean_decl, c_fit, list(matrices(c_idx["layers"])))
        else:
            _, b_sha, c_integ = exp._resolve_reused_stock_half0_baseline(clean_decl, c_fit, list(matrices(c_idx['layers'])))
            self.assertTrue(c_integ["manifest_verified"])
            self.assertFalse(c_integ["independent_reproduction"])
            self.assertEqual(c_integ["files"], 140)
            self.assertEqual(b_sha, receipt["index_sha256"])
        decl_no_man = dict(clean_decl, rule={k: v for k, v in clean_decl['rule'].items() if k != 'stock_half0_baseline_manifest'})
        with self.assertRaises(ValueError):
            exp._resolve_reused_stock_half0_baseline(decl_no_man, c_fit, list(matrices(c_idx['layers'])))

        # `--skip-eval` result prose MUST explicitly state `not evaluated` and B2 prose names `achieved localized donor fit`
        pred_s, what_s = exp._build_result_prose(
            edit_doc=dict(matrices_written=69, matrices_declared=70, total_changed_values=1234, step_scale=1.0),
            ident_doc=None,
            declaration=dict(rule=dict(objective_mode='localized', localized_stay_terms=False, localized_unshrunk_donor=True)),
            builder_mode='single_pass',
            skip_eval=True,
        )
        self.assertIn('not evaluated', pred_s)
        self.assertIn('not evaluated', what_s)
        self.assertIn('achieved localized donor fit', what_s)
        self.assertNotIn('evaluated 100% on identical tokens', what_s)

        # Verify `build_pass` accepts custom declaration cohort_source via load_cohort(declaration) (AST/source check + signature)
        import inspect
        bp_src = inspect.getsource(exp.build_pass)
        self.assertIn('load_cohort(declaration)', bp_src)
        self.assertIn('localized_stay_terms=localized_stay_terms', bp_src)
        self.assertIn('localized_unshrunk_donor=localized_unshrunk_donor', bp_src)

        # Verify `compare_identical_token_dirs` distinguishes reused baseline content integrity from independent reproduction
        cit_src = inspect.getsource(exp.compare_identical_token_dirs)
        self.assertIn('orig_half0_dir.resolve() == stock_half0_ref_dir.resolve()', cit_src)
        self.assertIn('reused_baseline_content_integrity', cit_src)

    def test_starting_gguf_copy_verifies_sha256_and_mlflow_preserves_distinct_reference_and_baseline_hashes(self) -> None:
        """Starting GGUF copy verifies exact bytes against declared hash (catching a late-byte tamper),
        and detached matrix traces keep `reference_sha256` distinct from `baseline_index_sha256`."""
        import hashlib
        import inspect
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / 'stock.gguf'
            dst = Path(td) / 'sub' / 'model.partial'
            payload = bytearray(b'GGUF-header' + b'\x00' * 4096 + b'layer34-weights')
            src.write_bytes(bytes(payload))
            good_sha = hashlib.sha256(bytes(payload)).hexdigest()

            got = exp._copy_and_verify_model_gguf(src, dst, good_sha, label='test Stock GGUF')
            self.assertEqual(got, good_sha)
            self.assertTrue(dst.is_file())
            self.assertEqual(dst.read_bytes(), bytes(payload))

            # Flip 1 byte at the very end (simulating a late-layer tamper that leaves 0a unchanged!)
            payload[-1] ^= 0x01
            src.write_bytes(bytes(payload))
            dst_bad = Path(td) / 'sub' / 'bad.partial'
            with self.assertRaises(ValueError):
                exp._copy_and_verify_model_gguf(src, dst_bad, good_sha, label='test Stock GGUF')
            self.assertFalse(dst_bad.exists())

        # Confirm build_pass & build_iterative_localized_passes verify GGUF on copy and never overwrite reference_sha256
        exp_src = inspect.getsource(exp)
        self.assertNotIn('reference_sha256=baseline_sha', exp_src)
        self.assertIn('baseline_index_sha256=baseline_sha', exp_src)
        self.assertIn('_copy_and_verify_model_gguf(', inspect.getsource(exp.build_pass))
        self.assertIn('_copy_and_verify_model_gguf(', inspect.getsource(exp.build_iterative_localized_passes))

        # Runtime Recorder check: detached pass.matrix span preserves invocation `reference_sha256`
        # AND records distinct `baseline_index_sha256` + cohort hashes without overwriting!
        from pipeline.observability import Recorder
        with tempfile.TemporaryDirectory() as td:
            ev_path = Path(td) / 'events.jsonl'
            rec = Recorder(ev_path, attributes=dict(
                reference_sha256='tok' * 21 + 't',
                target_source_sha256='tgt' * 21 + 'g',
                cohort_source_sha256='coh' * 21 + 'c',
                cohort_tokens_source_sha256='tok' * 21 + 't',
            ))
            with rec.span('research.invocation'):
                with rec.context(training_step=1, matrix='0f', baseline_index_sha256='bas' * 21 + 'b'):
                    with rec.span('pass.matrix', detached=True):
                        pass
            rec.close()
            starts = [json.loads(ln) for ln in ev_path.read_text().splitlines() if json.loads(ln)['event'] == 'span_start']
            mat_start = next(s for s in starts if s['name'] == 'pass.matrix')
            attrs = mat_start['attributes']
            self.assertEqual(attrs['reference_sha256'], 'tok' * 21 + 't')
            self.assertEqual(attrs['baseline_index_sha256'], 'bas' * 21 + 'b')
            self.assertEqual(attrs['cohort_source_sha256'], 'coh' * 21 + 'c')
            self.assertEqual(attrs['cohort_tokens_source_sha256'], 'tok' * 21 + 't')
            self.assertEqual(attrs['target_source_sha256'], 'tgt' * 21 + 'g')

        # Confirm MLflow exporter promotes cohort & baseline hashes distinctly alongside reference_sha256
        exporter_path = Path(__file__).resolve().parents[4] / 'tools/box-image/bin/wp_trace_export.py'
        import runpy
        tags = runpy.run_path(str(exporter_path))["trace_tags"](mat_start, {"attributes": {}})
        for field in ('reference_sha256', 'target_source_sha256', 'cohort_source_sha256', 'cohort_tokens_source_sha256', 'baseline_index_sha256'):
            self.assertEqual(tags["wp_"+field], attrs[field])

    def test_localized_three_line_path_telemetry_invariants(self) -> None:
        """Pure-computation 3-line path telemetry (Wrong Stock, Live Edited, Correct Stock) satisfies exact geometric invariants."""
        rng = np.random.default_rng(777)
        turns_flat, step_counts, correct_m = self._build_synthetic_localized_traces(rng, n_c=4, n_w=4, steps=12, merges=4, d=16)
        loc_full = core.localize_cohort_steps(turns_flat, step_counts, correct_m, device=self.device)
        n_members = len(step_counts)
        steps_tot = sum(step_counts)
        ans = np.concatenate([np.repeat(np.arange(n_members), 12), np.repeat(np.arange(n_members), 4)])
        is_step = np.zeros(len(ans), dtype=bool)
        is_step[:steps_tot] = True
        d_in, d_out = 12, 16
        x = torch.randn(len(ans), d_in, device=self.device) * 0.4
        h = torch.randn(len(ans), d_out, device=self.device) * 2.0
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 0.25)
        g = torch.ones(d_out, device=self.device)
        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        orig_t = (m0.to - h / hn).clone()
        orig_t[:steps_tot] = torch.from_numpy(turns_flat[:, 2, :]).to(self.device)
        orig_l = (m0.log_size - torch.log(hn[:, 0])).clone()
        tgt, mT, mL = core.compute_stock_target(2, 1, 'attention', orig_t[:steps_tot], orig_l[:steps_tot], ans[:steps_tot], correct_m)

        prob = core.make_problem(
            x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, np.ones(n_members, dtype=bool), tgt,
            step_scale=1.0, objective_mode='localized', localized_cohort=loc_full,
        )
        self.assertGreater(prob['path_gap_rms'], 0.05)

        class _FakeMerge:
            def __init__(self, to_mat: torch.Tensor, log_sz: torch.Tensor):
                self.to = to_mat
                self.log_size = log_sz

        # 1. Exact Stock state -> Live Model overlaps Stock Wrong (0.0), Live Correct overlaps Stock Correct (1.0)
        to_stock = prob['h_unit'] + orig_t
        ls_stock = prob['h_log'] + orig_l
        ev_stock = core.eval_detailed(prob, _FakeMerge(to_stock, ls_stock))
        self.assertAlmostEqual(ev_stock['path_wrong_proj'], 0.0, places=6)
        self.assertAlmostEqual(ev_stock['path_wrong_sq_closed_pct'], 0.0, places=5)
        self.assertAlmostEqual(ev_stock['path_wrong_orth_rms'], 0.0, places=6)
        self.assertAlmostEqual(ev_stock['path_corr_proj'], 1.0, places=6)
        self.assertAlmostEqual(ev_stock['path_net_sep_closed'], 0.0, places=6)

        # 2. Exact donor match on active Wrong rows with Correct pinned -> proj=1.0, closed=100%, orth=0.0, net=1.0
        to_exact = to_stock.clone()
        ar = prob['act_rows']
        to_exact[ar] = prob['h_unit'][ar] + prob['act_donor_T'].float()
        ev_exact = core.eval_detailed(prob, _FakeMerge(to_exact, ls_stock))
        self.assertAlmostEqual(ev_exact['path_wrong_proj'], 1.0, places=5)
        self.assertAlmostEqual(ev_exact['path_wrong_sq_closed_pct'], 100.0, places=3)
        self.assertAlmostEqual(ev_exact['path_wrong_orth_rms'], 0.0, places=4)
        self.assertAlmostEqual(ev_exact['path_corr_proj'], 1.0, places=5)
        self.assertAlmostEqual(ev_exact['path_net_sep_closed'], 1.0, places=5)

        # 3. Uniform shared shift (moving BOTH Wrong and Correct by +0.5 * mean_gap) -> net_sep_closed == 0.0!
        shift_vec = 0.5 * prob['act_gap_T'].mean(0).float()
        to_shared = to_stock.clone()
        to_shared[:steps_tot] = to_shared[:steps_tot] + shift_vec
        ev_shared = core.eval_detailed(prob, _FakeMerge(to_shared, ls_stock))
        self.assertGreater(ev_shared['path_wrong_proj'], 0.1)
        self.assertAlmostEqual(ev_shared['path_net_sep_closed'], 0.0, places=4)

        # 4. Pure orthogonal drift on active Wrong rows -> proj=0.0, orth_rms > 0, sq_closed < 0
        gap_unit = prob['act_gap_T'] / prob['act_gap_T'].norm(dim=1, keepdim=True).clamp_min(1e-12)
        rand_v = torch.randn_like(gap_unit)
        orth_v = rand_v - (rand_v * gap_unit).sum(1, keepdim=True) * gap_unit
        orth_v = 0.25 * orth_v / orth_v.norm(dim=1, keepdim=True).clamp_min(1e-12)
        to_orth = to_stock.clone()
        to_orth[ar] = to_orth[ar] + orth_v.float()
        ev_orth = core.eval_detailed(prob, _FakeMerge(to_orth, ls_stock))
        self.assertAlmostEqual(ev_orth['path_wrong_proj'], 0.0, places=4)
        self.assertAlmostEqual(ev_orth['path_wrong_orth_rms'], 0.25, places=3)
        self.assertLess(ev_orth['path_wrong_sq_closed_pct'], 0.0)

        # 5. Half-0 matrix evaluator agrees with Stock & Exact invariants
        o_t_np = orig_t.cpu().numpy()
        o_l_np = orig_l.cpu().numpy()
        res_s = core.evaluate_localized_half0_objective_matrix(o_t_np, o_l_np, o_t_np, o_l_np, steps_tot, loc_full)
        self.assertAlmostEqual(res_s['path_gap_rms'], prob['path_gap_rms'], places=5)
        self.assertAlmostEqual(res_s['active_along_matched_gap'], 0.0, places=6)
        self.assertAlmostEqual(res_s['path_corr_proj'], 1.0, places=6)
        self.assertAlmostEqual(res_s['path_net_sep_closed'], 0.0, places=6)

    def test_localized_live_differential_autograd_grad_and_jvp_parity(self) -> None:
        """Run C (`localized_live_differential=True`) matches float64 autograd gradient & JVP across all flag combos."""
        rng = np.random.default_rng(911)
        turns_flat, step_counts, correct_m = self._build_synthetic_localized_traces(rng, n_c=4, n_w=4, steps=12, merges=4, d=14)
        loc_full = core.localize_cohort_steps(turns_flat, step_counts, correct_m, device=self.device)
        n_members = len(step_counts)
        steps_tot = sum(step_counts)
        ans = np.concatenate([np.repeat(np.arange(n_members), 12), np.repeat(np.arange(n_members), 4)])
        is_step = np.zeros(len(ans), dtype=bool)
        is_step[:steps_tot] = True
        d_in, d_out = 10, 14

        torch.manual_seed(911)
        x = torch.randn(len(ans), d_in, device=self.device) * 0.45
        h = torch.randn(len(ans), d_out, device=self.device) * 2.0
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 0.25)
        g = torch.ones(d_out, device=self.device) * 1.15
        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        orig_t = (m0.to - h / hn).clone()
        orig_t[:steps_tot] = torch.from_numpy(turns_flat[:, 2, :]).to(self.device)
        orig_l = (m0.log_size - torch.log(hn[:, 0])).clone()
        orig_l[:steps_tot] += torch.where(
            torch.from_numpy(correct_m[ans[:steps_tot]]).to(self.device),
            torch.tensor(0.08, device=self.device),
            torch.tensor(-0.08, device=self.device),
        )
        cur_t = orig_t + torch.randn_like(orig_t) * 0.02
        cur_l = orig_l + torch.randn_like(orig_l) * 0.01
        tgt, mT, mL = core.compute_stock_target(2, 1, 'attention', orig_t[:steps_tot], orig_l[:steps_tot], ans[:steps_tot], correct_m)

        # Reject non-localized mode AND unanchored localized_stay_terms=False (reverse-correct-push cheat)
        with self.assertRaises(ValueError):
            core.make_problem(
                x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, np.ones(n_members, dtype=bool), tgt,
                objective_mode='differential', localized_live_differential=True,
            )
        with self.assertRaises(ValueError):
            core.make_problem(
                x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, np.ones(n_members, dtype=bool), tgt,
                objective_mode='localized', localized_cohort=loc_full,
                localized_stay_terms=False, localized_live_differential=True,
            )
        with self.assertRaises(ValueError):
            core.evaluate_localized_half0_objective_matrix(
                orig_t.cpu().numpy(), orig_l.cpu().numpy(), orig_t.cpu().numpy(), orig_l.cpu().numpy(),
                steps_tot, loc_full, localized_stay_terms=False, localized_live_differential=True,
            )

        change = torch.randn(d_in, d_out, device=self.device) * 0.04
        direction = torch.randn(d_in, d_out, device=self.device) * 0.05
        ridge = 0.75

        for stay_flag, unsh_flag, use_cur, ss in (
            (True, False, False, 1.0),
            (True, True, False, 1.0),
            (True, False, True, 0.5),
            (True, True, True, 0.5),
        ):
            prob = core.make_problem(
                x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, np.ones(n_members, dtype=bool), tgt,
                step_scale=ss, objective_mode='localized', localized_cohort=loc_full,
                cur_turn_all=cur_t if use_cur else None, cur_gain_all=cur_l if use_cur else None,
                localized_stay_terms=stay_flag, localized_unshrunk_donor=unsh_flag,
                localized_live_differential=True,
            )
            merge = core.MergeIO(y0 + x @ change, h, g)
            got_down = core.downhill_direction(prob, merge, change, ridge)
            got_curve = core.directional_curvature(prob, merge, direction, x @ direction, ridge)
            ev_det = core.eval_detailed(prob, merge)
            ev_f = core.eval_fast(prob, merge, float((change * change).double().sum()), ridge)
            self.assertAlmostEqual(ev_det['data_loss'] + ridge * float((change * change).double().sum()), ev_f, places=6)

            # Float64 autograd reference for exact gradient & Gauss-Newton JVP
            xd = x.double()
            hd = h.double()
            y0d = y0.double()
            gd = g.double()
            ch_d = change.double().clone().detach().requires_grad_(True)
            ar, ur = prob['act_rows'], prob['donor_unique_rows']
            dp = prob['donor_pool_f64']
            ws, cr, pr = prob['w_stay_rows'], prob['corr_step_rows'], prob['prompt_rows']
            h_unit_d = prob['h_unit'].double()
            h_log_d = prob['h_log'].double()

            def _merge_dl(ch_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                y_t = y0d + xd @ ch_t
                rms = torch.sqrt((y_t * y_t).mean(1, keepdim=True) + core.NORM_EPSILON)
                merged = hd + gd * (y_t / rms)
                sz = merged.norm(dim=1, keepdim=True).clamp_min(1e-12)
                return merged / sz, torch.log(sz[:, 0])

            def _loss_fn(ch_t: torch.Tensor) -> torch.Tensor:
                d_to, l_sz = _merge_dl(ch_t)
                tot = ridge * (ch_t * ch_t).sum()
                t_act = d_to[ar] - h_unit_d[ar]
                t_c = dp @ (d_to[ur] - h_unit_d[ur])
                ed = (t_act - t_c) - prob['act_diff_T_target']
                l_act = l_sz[ar] - h_log_d[ar]
                l_c = dp @ (l_sz[ur] - h_log_d[ur])
                el = (l_act - l_c) - prob['act_diff_L_target']
                if prob['w_perp'] > 0.0:
                    tot = tot + prob['w_perp'] * (prob['act_wt'] * (ed * ed).sum(1)).sum()
                if prob['w_para'] > 0.0:
                    tot = tot + prob['w_para'] * (prob['act_wt'] * (el * el)).sum()
                if prob['stay_w_perp'] > 0.0:
                    ec_t = t_c - prob['act_donor_T']
                    tot = tot + prob['stay_w_perp'] * (prob['act_wt'] * (ec_t * ec_t).sum(1)).sum()
                if prob['stay_w_para'] > 0.0:
                    ec_l = l_c - prob['act_donor_L_stock']
                    tot = tot + prob['stay_w_para'] * (prob['act_wt'] * (ec_l * ec_l)).sum()
                if len(ws) > 0 and prob['stay_w_perp'] > 0.0:
                    tot = tot + prob['stay_w_perp'] * ((d_to[ws] - prob['stay_d_target'][ws].double()) ** 2).sum() / len(ws)
                if len(ws) > 0 and prob['stay_w_para'] > 0.0:
                    tot = tot + prob['stay_w_para'] * ((l_sz[ws] - prob['stay_l_target'][ws].double()) ** 2).sum() / len(ws)
                if len(cr) > 0:
                    if prob['c_mean_perp'] > 0.0:
                        tc_m = (prob['c_row_wt'].unsqueeze(0) @ (d_to[cr] - h_unit_d[cr])).squeeze(0)
                        tot = tot + prob['c_mean_perp'] * ((tc_m - prob['orig_T_c']) ** 2).sum()
                    if prob['c_mean_para'] > 0.0:
                        lc_m = (prob['c_row_wt'] * (l_sz[cr] - h_log_d[cr])).sum()
                        tot = tot + prob['c_mean_para'] * ((lc_m - prob['orig_L_c']) ** 2)
                    if prob['stay_w_perp'] > 0.0:
                        tot = tot + prob['stay_w_perp'] * ((d_to[cr] - prob['stay_d_target'][cr].double()) ** 2).sum() / len(cr)
                    if prob['stay_w_para'] > 0.0:
                        tot = tot + prob['stay_w_para'] * ((l_sz[cr] - prob['stay_l_target'][cr].double()) ** 2).sum() / len(cr)
                if len(pr) > 0 and prob['stay_w_perp'] > 0.0:
                    tot = tot + prob['stay_w_perp'] * ((d_to[pr] - prob['stay_d_target'][pr].double()) ** 2).sum() / len(pr)
                if len(pr) > 0 and prob['stay_w_para'] > 0.0:
                    tot = tot + prob['stay_w_para'] * ((l_sz[pr] - prob['stay_l_target'][pr].double()) ** 2).sum() / len(pr)
                return tot

            ref_val = _loss_fn(ch_d)
            ref_grad = torch.autograd.grad(ref_val, ch_d)[0]
            ref_down = -0.5 * ref_grad
            rel_grad_err = float((got_down.double() - ref_down).norm() / ref_down.norm().clamp_min(1e-12))
            self.assertLess(rel_grad_err, 5e-6, f'grad mismatch for stay={stay_flag}, unsh={unsh_flag}, cur={use_cur}: {rel_grad_err}')

            # Exact JVP Gauss-Newton curvature check
            dir_d = direction.double()
            (_, _), (dd_ref, dl_ref) = torch.autograd.functional.jvp(_merge_dl, (change.double(),), (dir_d,))
            ref_curve = ridge * float((dir_d * dir_d).sum())
            dd_c_r = dp @ dd_ref[ur]
            dl_c_r = dp @ dl_ref[ur]
            if prob['w_perp'] > 0.0:
                dd_diff_r = dd_ref[ar] - dd_c_r
                ref_curve += prob['w_perp'] * float((prob['act_wt'] * (dd_diff_r * dd_diff_r).sum(1)).sum())
            if prob['w_para'] > 0.0:
                dl_diff_r = dl_ref[ar] - dl_c_r
                ref_curve += prob['w_para'] * float((prob['act_wt'] * (dl_diff_r * dl_diff_r)).sum())
            if prob['stay_w_perp'] > 0.0:
                ref_curve += prob['stay_w_perp'] * float((prob['act_wt'] * (dd_c_r * dd_c_r).sum(1)).sum())
            if prob['stay_w_para'] > 0.0:
                ref_curve += prob['stay_w_para'] * float((prob['act_wt'] * (dl_c_r * dl_c_r)).sum())
            if len(ws) > 0 and prob['stay_w_perp'] > 0.0:
                ref_curve += prob['stay_w_perp'] * float((dd_ref[ws] ** 2).sum() / len(ws))
            if len(ws) > 0 and prob['stay_w_para'] > 0.0:
                ref_curve += prob['stay_w_para'] * float((dl_ref[ws] ** 2).sum() / len(ws))
            if len(cr) > 0:
                if prob['c_mean_perp'] > 0.0:
                    ref_curve += prob['c_mean_perp'] * float(((prob['c_row_wt'].unsqueeze(0) @ dd_ref[cr]).squeeze(0) ** 2).sum())
                if prob['c_mean_para'] > 0.0:
                    ref_curve += prob['c_mean_para'] * float(((prob['c_row_wt'] * dl_ref[cr]).sum()) ** 2)
                if prob['stay_w_perp'] > 0.0:
                    ref_curve += prob['stay_w_perp'] * float((dd_ref[cr] ** 2).sum() / len(cr))
                if prob['stay_w_para'] > 0.0:
                    ref_curve += prob['stay_w_para'] * float((dl_ref[cr] ** 2).sum() / len(cr))
            if len(pr) > 0 and prob['stay_w_perp'] > 0.0:
                ref_curve += prob['stay_w_perp'] * float((dd_ref[pr] ** 2).sum() / len(pr))
            if len(pr) > 0 and prob['stay_w_para'] > 0.0:
                ref_curve += prob['stay_w_para'] * float((dl_ref[pr] ** 2).sum() / len(pr))
            rel_curve_err = abs(got_curve - ref_curve) / max(abs(ref_curve), 1e-12)
            self.assertLess(rel_curve_err, 5e-6, f'JVP curvature mismatch for stay={stay_flag}, unsh={unsh_flag}: {rel_curve_err}')

    def test_localized_live_differential_shared_shift_cancellation_and_parity(self) -> None:
        """Verify exact shared-shift invariance, Stock parity with /6, 0a==0.0 control, and Half-0 evaluator parity."""
        rng = np.random.default_rng(912)
        turns_flat, step_counts, correct_m = self._build_synthetic_localized_traces(rng, n_c=4, n_w=4, steps=12, merges=4, d=14)
        loc_full = core.localize_cohort_steps(turns_flat, step_counts, correct_m, device=self.device)
        n_members = len(step_counts)
        steps_tot = sum(step_counts)
        ans = np.concatenate([np.repeat(np.arange(n_members), 12), np.repeat(np.arange(n_members), 4)])
        is_step = np.zeros(len(ans), dtype=bool)
        is_step[:steps_tot] = True
        d_in, d_out = 10, 14

        torch.manual_seed(912)
        x = torch.randn(len(ans), d_in, device=self.device) * 0.45
        h = torch.randn(len(ans), d_out, device=self.device) * 2.0
        w = core.rounded_bf16_exact(torch.randn(d_in, d_out, device=self.device) * 0.25)
        g = torch.ones(d_out, device=self.device)
        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        orig_t = (m0.to - h / hn).clone()
        orig_t[:steps_tot] = torch.from_numpy(turns_flat[:, 2, :]).to(self.device)
        orig_l = (m0.log_size - torch.log(hn[:, 0])).clone()
        tgt, mT, mL = core.compute_stock_target(2, 1, 'attention', orig_t[:steps_tot], orig_l[:steps_tot], ans[:steps_tot], correct_m)

        prob_v6 = core.make_problem(
            x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, np.ones(n_members, dtype=bool), tgt,
            step_scale=1.0, objective_mode='localized', localized_cohort=loc_full,
            localized_live_differential=False,
        )
        prob_rc = core.make_problem(
            x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, np.ones(n_members, dtype=bool), tgt,
            step_scale=1.0, objective_mode='localized', localized_cohort=loc_full,
            localized_live_differential=True,
        )

        # 1. Exact Stock initial parity with /6
        self.assertAlmostEqual(prob_rc['ask_turn_rms'], prob_v6['ask_turn_rms'], places=7)
        self.assertAlmostEqual(prob_rc['ask_gain'], prob_v6['ask_gain'], places=7)

        class _FakeMerge:
            def __init__(self, to_mat: torch.Tensor, log_sz: torch.Tensor):
                self.to = to_mat
                self.log_size = log_sz

        to_stock = prob_rc['h_unit'] + orig_t
        ls_stock = prob_rc['h_log'] + orig_l
        ev_v6_0 = core.eval_detailed(prob_v6, _FakeMerge(to_stock, ls_stock))
        ev_rc_0 = core.eval_detailed(prob_rc, _FakeMerge(to_stock, ls_stock))
        self.assertAlmostEqual(ev_rc_0['loss_w_perp'], ev_v6_0['loss_w_perp'], places=5)
        self.assertAlmostEqual(ev_rc_0['data_loss'], ev_v6_0['data_loss'], places=5)

        # 2. Exact algebraic shared-shift invariance: shifting ALL steps by +u leaves Run C active loss UNCHANGED,
        #    while frozen /6 falsely rewards the shared shift!
        shift_u = 0.5 * prob_rc['act_gap_T'].mean(0).float()
        to_shared = to_stock.clone()
        to_shared[:steps_tot] = to_shared[:steps_tot] + shift_u
        ev_v6_sh = core.eval_detailed(prob_v6, _FakeMerge(to_shared, ls_stock))
        ev_rc_sh = core.eval_detailed(prob_rc, _FakeMerge(to_shared, ls_stock))
        self.assertLess(ev_v6_sh['loss_w_perp'], ev_v6_0['loss_w_perp'] * 0.95)
        self.assertAlmostEqual(ev_rc_sh['loss_w_perp'], ev_rc_0['loss_w_perp'], places=5)

        # 3. Exact Half-0 evaluator parity with eval_detailed (including shared shift and asymmetric edit)
        t_cur = orig_t.clone()
        t_cur[:steps_tot] += shift_u
        t_cur[prob_rc['act_rows']] += 0.3 * prob_rc['act_gap_T'].float()
        l_cur = orig_l.clone()
        l_cur[prob_rc['act_rows']] += 0.02
        ev_rc_cur = core.eval_detailed(prob_rc, _FakeMerge(prob_rc['h_unit'] + t_cur, prob_rc['h_log'] + l_cur))
        h0_rc = core.evaluate_localized_half0_objective_matrix(
            orig_t.cpu().numpy(), orig_l.cpu().numpy(),
            t_cur.cpu().numpy(), l_cur.cpu().numpy(),
            steps_tot, loc_full,
            localized_live_differential=True,
        )
        # Two float32 evaluation paths of one loss agree to float32 resolution at its own magnitude
        # (an absolute 1e-5 is below float32's spacing once the loss is in the hundreds).
        f32_tol = 64 * float(np.finfo(np.float32).eps)
        for h0_value, ev_value in ((h0_rc['j_active'], ev_rc_cur['loss_w_perp'] + ev_rc_cur['loss_w_para']),
                                   (h0_rc['j_total'], ev_rc_cur['data_loss'])):
            self.assertLessEqual(abs(h0_value - ev_value), f32_tol * max(1.0, abs(ev_value)))

        # 4. Control 0a (turn_excluded_embedding=True) stays strictly zero ask / no_change_zero_ask
        tgt_0a, _, _ = core.compute_stock_target(
            0, 0, 'attention', orig_t[:steps_tot], orig_l[:steps_tot], ans[:steps_tot], correct_m,
            exclude_first_merge_turn=True,
        )
        prob_0a = core.make_problem(
            x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, np.ones(n_members, dtype=bool), tgt_0a,
            step_scale=1.0, objective_mode='localized', localized_cohort=loc_full,
            localized_live_differential=True,
        )
        _, written_0a, rec_0a = core.solve_matrix_bf16([prob_0a, prob_0a], prob_0a, w, g)
        self.assertFalse(written_0a)
        self.assertEqual(rec_0a['selected'], 'no_change_zero_ask')

    def test_localized_live_differential_suppresses_shared_feature_correct_drift(self) -> None:
        """Head-to-head BF16 solve: when active W and matched C donors share a strong early-layer input feature,
        Run C (`localized_live_differential=True`) cancels shared drift and yields lower matched-donor C drift
        and higher net separation closure than frozen `/6`."""
        rng = np.random.default_rng(915)
        torch.manual_seed(915)
        n_c, n_w, steps, merges, d_in, d_out = 6, 6, 12, 4, 16, 16
        m_tot = n_c + n_w
        step_counts = [steps] * m_tot
        correct_m = np.array([True] * n_c + [False] * n_w, dtype=bool)
        steps_tot = m_tot * steps
        ans = np.concatenate([np.repeat(np.arange(m_tot), steps), np.repeat(np.arange(m_tot), 4)])
        is_step = np.zeros(len(ans), dtype=bool)
        is_step[:steps_tot] = True

        x = torch.zeros(len(ans), d_in, device=self.device)
        for s in range(steps):
            x[s::steps, 4 + s] = 1.5
        for p_off in range(4):
            x[steps_tot + p_off::4, 4 + p_off] = 1.5

        # At steps 4..5, BOTH wrong and correct share a large common incoming feature x[:, 0] = 3.0
        # (modeling an early non-separable layer 8a-14f), while wrong also carries a discriminative
        # feature x[:, 1] = 1.2 and correct carries x[:, 2] = 1.2.
        for wi in range(n_c, m_tot):
            x[wi * steps + 4:wi * steps + 6, 4:] = 0.0
            x[wi * steps + 4:wi * steps + 6, 0] = 3.0
            x[wi * steps + 4:wi * steps + 6, 1] = 1.2
        for ci in range(n_c):
            x[ci * steps + 4:ci * steps + 6, 4:] = 0.0
            x[ci * steps + 4:ci * steps + 6, 0] = 3.0
            x[ci * steps + 4:ci * steps + 6, 2] = 1.2

        h = torch.zeros(len(ans), d_out, device=self.device)
        h[:, 15] = 3.0
        h += torch.randn(len(ans), d_out, device=self.device) * 0.02
        w = torch.eye(d_in, d_out, device=self.device, dtype=torch.float32) * 0.25
        w[0, :] = 0.0; w[0, 0] = 0.25
        w[1, :] = 0.0; w[1, 6] = 0.40
        w[2, :] = 0.0; w[2, 7] = 0.40
        w = core.rounded_bf16_exact(w)
        g = torch.ones(d_out, device=self.device)

        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        hn = h.norm(dim=1, keepdim=True)
        orig_t = (m0.to - h / hn).clone()
        orig_l = (m0.log_size - torch.log(hn[:, 0])).clone()

        turns_m = np.repeat(orig_t[:steps_tot].detach().cpu().numpy()[:, None, :], merges, axis=1).reshape(m_tot, steps, merges, d_out).copy()
        turns_m[:, :, 0, :] = rng.normal(scale=0.02, size=(m_tot, steps, d_out)).astype(np.float32)
        for s in range(steps):
            turns_m[:, s, 0, (10 + s) % d_out] += 1.00
            turns_m[:, s, 1:, (8 + s) % d_out] += 2.00
        turns_flat = turns_m.reshape(-1, merges, d_out)

        loc_full = core.localize_cohort_steps(turns_flat, step_counts, correct_m, device=self.device)
        cv_half = np.array([True, False] * 6)
        off = loc_full['offsets']
        f0_m, f1_m = np.flatnonzero(cv_half).tolist(), np.flatnonzero(~cv_half).tolist()
        loc_f0 = core.localize_cohort_steps(np.concatenate([turns_flat[off[i][0]:off[i][1]] for i in f0_m]), [steps] * 6, correct_m[f0_m], device=self.device)
        loc_f1 = core.localize_cohort_steps(np.concatenate([turns_flat[off[i][0]:off[i][1]] for i in f1_m]), [steps] * 6, correct_m[f1_m], device=self.device)
        tgt, mT, mL = core.compute_stock_target(2, 1, 'attention', orig_t[:steps_tot], orig_l[:steps_tot], ans[:steps_tot], correct_m)

        # Compare stay-anchored (`localized_stay_terms=True`) frozen /6 vs Run C (live differential +
        # matched-donor anchor) on the exact same shared-feature problem.
        out = {}
        for name, live_diff in (('v6_frozen', False), ('run_c_live_diff', True)):
            f0 = core.make_problem(
                x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, cv_half, tgt,
                objective_mode='localized', localized_cohort=loc_f0,
                localized_stay_terms=True, localized_live_differential=live_diff,
            )
            f1 = core.make_problem(
                x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, ~cv_half, tgt,
                objective_mode='localized', localized_cohort=loc_f1,
                localized_stay_terms=True, localized_live_differential=live_diff,
            )
            fp = core.make_problem(
                x, h, y0, orig_t, orig_l, mT, mL, ans, is_step, correct_m, np.ones(m_tot, dtype=bool), tgt,
                objective_mode='localized', localized_cohort=loc_full,
                localized_stay_terms=True, localized_live_differential=live_diff,
            )
            for version in ('io-influence-solver/1', core.SOLVER):
                realized, written, rec = core.solve_matrix_bf16([f0, f1], fp, w, g, solver=version)
                self.assertTrue(written, f'{name} should write')
                self.assertEqual(rec['solver'], version)
                mat = core.MergeIO(x @ realized, h, g)
                donor = fp['act_donor_indices']
                # Squaring BEFORE averaging measures donor motion even when different
                # rows move in opposite directions or orthogonally to the path axis.
                drift = (mat.to - m0.to)[donor].square().sum(-1).mean(1)
                out[name, version] = rec['full_after'], float((fp['act_wt'] * drift).sum())

        v6_fa = out['v6_frozen', 'io-influence-solver/1'][0]
        rc_fa = out['run_c_live_diff', 'io-influence-solver/1'][0]
        # Run C cancels shared feature x[:, 0] algebraically AND pins matched C donors directly,
        # cutting matched-donor drift (`|path_corr_proj - 1|`) and whole-C drift strictly below /6
        # while achieving positive net separation closure.
        self.assertLess(abs(rc_fa['path_corr_proj'] - 1.0), abs(v6_fa['path_corr_proj'] - 1.0))
        self.assertLess(rc_fa['corr_turn_drift_rms'], v6_fa['corr_turn_drift_rms'])
        self.assertGreater(rc_fa['path_net_sep_closed'], 0.25)

        # The new optimizer is not the archived Run C solver. Compare actual
        # matched-donor movement, not just its signed projection onto one axis.
        v6, v6_drift = out['v6_frozen', core.SOLVER]
        rc, rc_drift = out['run_c_live_diff', core.SOLVER]
        self.assertLess(rc_drift, v6_drift)
        self.assertLess(rc['corr_turn_drift_rms'], v6['corr_turn_drift_rms'])
        self.assertGreater(rc['path_net_sep_closed'], 0.25)

    def test_evaluate_localized_half0_exclude_merge_and_dir_summary_parity(self) -> None:
        """Regression for Reviewer Blockers 1 & 3: exclude_merge=True key parity, save_profile_path on 0a,
        and exact j_stay decomposition including j_stay_donor in _evaluate_localized_half0_dirs."""
        import tempfile
        from pipeline.weight_edit import io_influence_experiment as exp

        rng = np.random.default_rng(921)
        turns_flat, step_counts, correct_m = self._build_synthetic_localized_traces(rng, n_c=4, n_w=4, steps=12, merges=4, d=1536)
        loc_full = core.localize_cohort_steps(turns_flat, step_counts, correct_m, device=self.device)
        steps_tot = sum(step_counts)
        rows_tot = steps_tot + 8

        o_t = np.zeros((rows_tot, 1536), dtype=np.float32)
        o_t[:steps_tot] = turns_flat[:, 2, :]
        o_t[steps_tot:] = rng.normal(scale=0.1, size=(8, 1536)).astype(np.float32)
        o_l = rng.normal(scale=0.05, size=(rows_tot,)).astype(np.float32)

        c_t = o_t.copy()
        c_t[:steps_tot] += rng.normal(scale=0.02, size=(steps_tot, 1536)).astype(np.float32)
        c_l = o_l + rng.normal(scale=0.005, size=(rows_tot,)).astype(np.float32)

        # 1. Exact key-set parity between exclude_merge=True and exclude_merge=False
        ex_res = core.evaluate_localized_half0_objective_matrix(
            o_t, o_l, o_t, o_l, steps_tot, loc_full, exclude_merge=True, localized_live_differential=True,
        )
        in_res = core.evaluate_localized_half0_objective_matrix(
            o_t, o_l, c_t, c_l, steps_tot, loc_full, exclude_merge=False, localized_live_differential=True,
        )
        self.assertEqual(set(ex_res.keys()), set(in_res.keys()))
        self.assertEqual(ex_res['path_corr_proj'], 1.0)
        self.assertEqual(ex_res['j_stay_donor'], 0.0)
        self.assertGreater(in_res['j_stay_donor'], 0.0)

        # 2. _evaluate_localized_half0_dirs with save_profile_path succeeds on 0a + 0f and sums stay terms exactly
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            stock_d = td_p / 'stock'
            cur_d = td_p / 'cur'
            stock_d.mkdir()
            cur_d.mkdir()
            order = [(0, 0, 'attention'), (1, 0, 'feedforward')]
            for pos, layer, kind in order:
                o_t.astype('<f4').tofile(stock_d / f'turn-{kind}-{layer}.f32')
                o_l.astype('<f4').tofile(stock_d / f'gain-{kind}-{layer}.f32')
                (o_t if pos == 0 else c_t).astype('<f4').tofile(cur_d / f'turn-{kind}-{layer}.f32')
                (o_l if pos == 0 else c_l).astype('<f4').tofile(cur_d / f'gain-{kind}-{layer}.f32')
            prof_p = td_p / 'path-profile.json'
            summary = exp._evaluate_localized_half0_dirs(
                stock_d, cur_d, order, steps_tot, loc_full,
                localized_live_differential=True, save_profile_path=prof_p,
            )
            self.assertTrue(prof_p.exists())
            prof = json.loads(prof_p.read_text())
            self.assertEqual(len(prof['matrices']), 2)
            self.assertEqual(prof['matrices'][0]['matrix'], '0a')
            self.assertEqual(prof['matrices'][0]['path_corr_proj'], 1.0)
            self.assertIn('j_stay_donor', summary)
            self.assertGreater(summary['j_stay_donor'], 0.0)
            stay_sum = (
                summary['j_c_mean'] + summary['j_stay_donor'] + summary['j_stay_corr']
                + summary['j_stay_intact'] + summary['j_stay_prompt'] + summary['j_stay_bg']
            )
            self.assertAlmostEqual(summary['j_stay'], stay_sum, places=10)

    def test_unified_revision_unseen_failures_and_result_prose(self) -> None:
        """Regression for Reviewer Launch Blocker 1: `unified_revision` enforces all unseen Half-1 failure
        checks in `failures_only` and records `localized_unshrunk_donor` in `_build_result_prose`."""
        from pipeline.weight_edit import io_influence_experiment as exp

        def _fake_ident(sq_closed: float, along: float, wc_obs: float, right_rms: float, act_rms: float) -> dict:
            return dict(
                control_0a=dict(max_abs_turn_diff=0.0, max_abs_gain_diff=0.0),
                per_matrix=[
                    dict(matrix='0a', gain_gap_over_chance=0.0, gain_gap=0.0,
                         half1=dict(localized=dict(active_wrong_sq_err_closed_pct=0.0), wrong=dict(gain_move=0.0))),
                    dict(matrix='0f', gain_gap_over_chance=3.0, gain_gap=0.1,
                         half1=dict(localized=dict(active_wrong_sq_err_closed_pct=sq_closed), wrong=dict(gain_move=0.05))),
                ],
                summary_matrices_1_69=dict(
                    half1={
                        'wrong:gain_along_where_gap_over_2x_chance': dict(median=0.5),
                        'right:gain_along_where_gap_over_2x_chance': dict(median=0.02),
                        'closure_of_own_separation': dict(median=0.25),
                        'right:step_rms_move_over_turn': dict(median=right_rms),
                    },
                ),
                localized_step_summary_matrices_1_69=dict(
                    half1=dict(
                        active_wrong_sq_err_closed_pct=dict(median=sq_closed),
                        active_wrong_gain_sq_err_closed_pct=dict(median=12.0),
                        active_wrong_along_matched_gap=dict(median=along),
                        active_wrong_step_rms_move_over_turn=dict(median=act_rms),
                    ),
                ),
                word_conditioned_test=dict(half1=dict(observed=wc_obs, p_greater=0.0001 if wc_obs > 0 else 0.9)),
            )

        rule = dict(objective_mode='unified_revision', localized_unshrunk_donor=True)
        bad_ident = _fake_ident(sq_closed=-2.5, along=-0.03, wc_obs=-0.01, right_rms=0.15, act_rms=0.10)
        bad_fails = exp._collect_unseen_half1_failures(
            rule, bad_ident, is_iter_loc=True, cohort_rel='clean-60-v2-cohort.json',
        )
        joined_bad = '\n'.join(bad_fails)
        self.assertIn('Unseen Half-1 localized closure non-positive', joined_bad)
        self.assertIn('Word-conditioned unseen half1 test non-positive', joined_bad)
        self.assertIn('Unseen Half-1 right_step_rms (0.15) >= active_wrong_step_rms (0.1)', joined_bad)

        good_ident = _fake_ident(sq_closed=32.0, along=0.35, wc_obs=0.04, right_rms=0.03, act_rms=0.18)
        good_fails = exp._collect_unseen_half1_failures(
            rule, good_ident, is_iter_loc=True, cohort_rel='clean-60-v2-cohort.json',
        )
        self.assertEqual(len(good_fails), 1)  # gain movement summary line only

        edit_doc = dict(
            passes_executed=2, best_pass=2, stop_reason='wrong_trace_approximated_correct_trace',
            stock_distance_to_correct_answer_trace=3.75048, best_distance_to_correct_answer_trace=1.20,
            stock_j_loc=0.760102, best_j_loc=0.25,
            matrices_written=68, matrices_declared=70, total_changed_values=123456, step_scale=1.0,
            stop_signal_name=exp.CANONICAL_TRACE_STOP_SIGNAL,
        )
        _, what_changes = exp._build_result_prose(
            edit_doc=edit_doc, ident_doc=good_ident, declaration=dict(rule=rule),
            builder_mode='iterative_localized', skip_eval=False,
        )
        self.assertIn('objective_mode=unified_revision, localized_unshrunk_donor=True', what_changes)


if __name__ == '__main__':
    unittest.main()
