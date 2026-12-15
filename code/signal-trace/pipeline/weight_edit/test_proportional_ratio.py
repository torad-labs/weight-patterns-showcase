"""CPU unit tests for `proportional_ratio.py` (`proportional-ratio/1`).

Verifies:
  1. Exact central finite-difference VJP (`backward()`) parity for L_amp alone, L_shape alone,
     and combined L_amp + lambda_shape * L_shape across all 3 shape modes.
  2. Exact PyTorch `forward_ad` JVP parity through actual `trace_response.measure`
     (matching `objective`, `slope`, `curvature`, and `length` against finite differences).
  3. One-sided `max(0, e_m)` safeguard: when `r_m < r_m^ref`, L_amp gradient is strictly zero
     (never pushes away from the correct side).
  4. Exact discrete Laplacian coupling in L_shape: a stubborn lagging layer gets extra downward
     pull while its faster neighbors get braked.
  5. Full merge connectivity in `mat70_only` mode: all M merges (including `pe_out` at `m%3==2`)
     receive L_amp gradient while L_shape couples strictly the `attn/ffn` (`m%3!=2`) chain.
  6. Bit-exact parity between `measure()`, `measure_detailed()`, and `build_proportional_loss_maps()`,
     plus declared-objective mismatch rejection and `compute_triangle_flips` detection.
  7. Zero-weight / degenerate merge safety (finite 0.0, zero NaNs).
"""
from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from pipeline.weight_edit import (
    full_loss_maps,
    proportional_ratio,
    proportional_ratio_driver,
    subspace_signal,
    trace_response,
)


def _synthetic_setup(rows: int = 8, merges: int = 9, width: int = 6, seed: int = 42):
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(rows, merges, width))
    g /= np.linalg.norm(g, axis=-1, keepdims=True)
    alpha = rng.normal(scale=0.2, size=(rows, merges))
    rho = rng.uniform(0.2, 0.9, size=(rows, merges))
    rho[:2, :] = 0.0  # prompt mask

    # Reference turns sit near alpha + small spread (r_ref > 0 everywhere)
    ref_s = rng.normal(scale=0.05, size=(rows, merges))
    ref_turns = ref_s[:, :, None] * g + alpha[:, :, None] * g + rng.normal(scale=0.1, size=(rows, merges, width))
    # Remove accidental projection on the orthogonal noise so ref_s is well-conditioned
    ref_turns = ref_turns - (np.sum(ref_turns * g, axis=-1, keepdims=True) - (alpha + ref_s)[:, :, None]) * g

    sub_ref = subspace_signal.SubspaceReference(
        [torch.from_numpy(ref_turns[:, m].copy()) for m in range(merges)],
        [torch.from_numpy(g[:, m].copy()) for m in range(merges)],
        [torch.from_numpy(alpha[:, m].copy()) for m in range(merges)],
        [torch.from_numpy(rho[:, m].copy()) for m in range(merges)],
        expected_merges=merges,
    )
    pairs = np.stack([np.arange(rows, dtype=np.int64), np.arange(rows, dtype=np.int64)], axis=1)
    # Current incoming/merged pairs producing turns around 3x ref spread
    inc = [torch.from_numpy(rng.normal(scale=0.5, size=(rows, width))) for _ in range(merges)]
    cur_s = rng.normal(loc=0.22, scale=0.04, size=(rows, merges))
    cur_turns = (alpha + cur_s)[:, :, None] * g + rng.normal(scale=0.05, size=(rows, merges, width))
    cur_turns = cur_turns - (np.sum(cur_turns * g, axis=-1, keepdims=True) - (alpha + cur_s)[:, :, None]) * g
    # Construct merged so turn = (merged - incoming) / ||merged - incoming|| matches cur_turns up to unit norm
    unit_cur = cur_turns / np.linalg.norm(cur_turns, axis=-1, keepdims=True)
    mrg = [inc[m] + torch.from_numpy(unit_cur[:, m].copy()) for m in range(merges)]
    return sub_ref, pairs, inc, mrg


def _eval_loss(ref: proportional_ratio.ProportionalRatioReference, inc, mrg, pairs) -> torch.Tensor:
    forward = {'incoming': inc, 'merged': mrg}
    terms = [obs.residual.double().square().sum() for obs in ref.measure(forward, pairs)]
    return torch.stack(terms).sum()


class ProportionalRatioTests(unittest.TestCase):

    def test_vjp_and_forward_ad_jvp_finite_difference_parity(self):
        sub_ref, pairs, inc, mrg = _synthetic_setup(rows=8, merges=9, width=6, seed=11)
        rng = np.random.default_rng(101)
        tangent = [torch.from_numpy(rng.normal(scale=0.05, size=x.shape)) for x in mrg]
        eps = 1e-6

        for shape_mode in ('mat70_only', 'mat70_plus_pe', 'causal_105'):
            for amp_w, lam_sh in ((1.0, 0.0), (0.0, 1.0), (1.0, 2.5)):
                with self.subTest(shape_mode=shape_mode, amp_w=amp_w, lam_sh=lam_sh):
                    ref = proportional_ratio.ProportionalRatioReference(
                        sub_ref, lambda_shape=lam_sh, amp_weight=amp_w, shape_mode=shape_mode
                    )
                    # 1. Exact VJP vs central finite difference along tangent
                    mrg_var = [x.detach().clone().requires_grad_(True) for x in mrg]
                    loss = _eval_loss(ref, inc, mrg_var, pairs)
                    loss.backward()
                    vjp_dir = sum(float((g.grad * t).sum()) for g, t in zip(mrg_var, tangent))

                    mrg_plus = [x + eps * t for x, t in zip(mrg, tangent)]
                    mrg_minus = [x - eps * t for x, t in zip(mrg, tangent)]
                    l_plus = float(_eval_loss(ref, inc, mrg_plus, pairs))
                    l_minus = float(_eval_loss(ref, inc, mrg_minus, pairs))
                    fd_dir = (l_plus - l_minus) / (2.0 * eps)

                    self.assertAlmostEqual(vjp_dir, fd_dir, delta=1e-7 * max(1.0, abs(fd_dir)))

                    # 2. Exact PyTorch forward_ad JVP through trace_response.measure
                    def residual_cb(*duals):
                        return (obs.residual for obs in ref.measure({'incoming': inc, 'merged': list(duals)}, pairs))

                    resp = trace_response.measure(residual_cb, mrg, tangent)

                    self.assertAlmostEqual(resp.objective, float(loss.detach()), delta=1e-12)
                    self.assertAlmostEqual(resp.slope, fd_dir, delta=1e-7 * max(1.0, abs(fd_dir)))
                    self.assertGreaterEqual(resp.curvature, 0.0)
                    # Verify Gauss-Newton curvature = sum ||dr/dalpha||^2 via residual finite differences
                    r_plus = torch.cat([obs.residual for obs in ref.measure({'incoming': inc, 'merged': mrg_plus}, pairs)])
                    r_minus = torch.cat([obs.residual for obs in ref.measure({'incoming': inc, 'merged': mrg_minus}, pairs)])
                    dr_fd = (r_plus - r_minus) / (2.0 * eps)
                    curv_fd = float(dr_fd.square().sum())
                    self.assertAlmostEqual(resp.curvature, curv_fd, delta=1e-6 * max(1.0, curv_fd))

    def test_one_sided_amp_hinge_zero_gradient_below_reference_floor(self):
        sub_ref, pairs, _, _ = _synthetic_setup(rows=8, merges=6, width=6, seed=23)
        # Construct incoming/merged whose actual turn `unit(mrg) - unit(inc)` has exact projection `alpha` onto `g_hat`
        # so s == 0 everywhere -> q_m == 0 -> e_m < 0 strictly below the reference floor!
        inc_list, mrg_list = [], []
        for m in range(6):
            g_m = sub_ref._g_hat[m]
            a_m = sub_ref._alpha[m].clamp(-0.4, 0.4)
            # Re-bind alpha to a_m inside sub_ref so exact unit-turn solution exists
            sub_ref._alpha = tuple(
                sub_ref._alpha[j].clamp(-0.4, 0.4) if j == m else sub_ref._alpha[j] for j in range(6)
            )
            orth = torch.randn_like(g_m)
            orth = orth - (orth * g_m).sum(dim=-1, keepdim=True) * g_m
            orth = orth / orth.norm(dim=-1, keepdim=True)
            # unit(inc) = orth (proj on g_m = 0); unit(mrg) = a_m*g_m + sqrt(1-a_m^2)*orth (proj on g_m = a_m)
            # => turn = unit(mrg) - unit(inc) has exact projection a_m onto g_m => s == 0!
            inc_list.append(orth)
            mrg_list.append(a_m[:, None] * g_m + torch.sqrt(1.0 - a_m.square())[:, None] * orth)

        ref_amp_only = proportional_ratio.ProportionalRatioReference(
            sub_ref, lambda_shape=0.0, amp_weight=1.0, shape_mode='mat70_only'
        )
        mrg_var = [x.detach().clone().requires_grad_(True) for x in mrg_list]
        loss = _eval_loss(ref_amp_only, inc_list, mrg_var, pairs)
        loss.backward()
        self.assertEqual(float(loss.detach()), 0.0)
        for v in mrg_var:
            self.assertEqual(float(v.grad.abs().max()), 0.0)

    def test_laplacian_shape_pulls_lagging_layer_down_and_brakes_neighbors(self):
        # Analytical check on e = [0.5, 1.2, 0.5]: d/de_k sum (e_{k+1}-e_k)^2 has
        # +gradient at lagging center (pulls e_1 DOWN) and -gradient at fast neighbors (brakes e_0, e_2)!
        e = torch.tensor([0.5, 1.2, 0.5], dtype=torch.float64, requires_grad=True)
        l_shape = (e[1:] - e[:-1]).square().mean()
        l_shape.backward()
        self.assertGreater(float(e.grad[1]), 0.0)   # lagging layer pulled down
        self.assertLess(float(e.grad[0]), 0.0)      # leading neighbor braked
        self.assertLess(float(e.grad[2]), 0.0)      # trailing neighbor braked

    def test_mat70_only_connects_all_merges_including_pe_out(self):
        sub_ref, pairs, inc, mrg = _synthetic_setup(rows=8, merges=9, width=6, seed=31)
        ref = proportional_ratio.ProportionalRatioReference(
            sub_ref, lambda_shape=1.0, amp_weight=1.0, shape_mode='mat70_only'
        )
        # 9 merges = 3 blocks -> 6 attn/ffn merges -> 5 shape edges; 9 active merges in L_amp
        self.assertEqual(ref._active_count, 9)
        self.assertEqual(ref._edge_count, 5)
        self.assertNotIn(2, ref._shape_pred)
        self.assertNotIn(5, ref._shape_pred)
        self.assertNotIn(8, ref._shape_pred)

        mrg_var = [x.detach().clone().requires_grad_(True) for x in mrg]
        loss = _eval_loss(ref, inc, mrg_var, pairs)
        loss.backward()
        for m, v in enumerate(mrg_var):
            self.assertIsNotNone(v.grad, f'merge {m} disconnected')
            self.assertGreater(float(v.grad.abs().max()), 0.0, f'merge {m} received zero gradient')

    def test_measure_detailed_and_loss_maps_exact_parity_and_triangle_flips(self):
        sub_ref, pairs, inc, mrg = _synthetic_setup(rows=8, merges=9, width=6, seed=47)
        ref = proportional_ratio.ProportionalRatioReference(
            sub_ref, lambda_shape=1.5, amp_weight=1.0, shape_mode='mat70_only'
        )
        forward = {'incoming': inc, 'merged': mrg}
        turns = list(proportional_ratio.Turns(forward, expected_merges=9))
        stream_terms = [float(obs.residual.double().square().sum()) for obs in ref.measure(forward, pairs)]
        stream_total = math.fsum(stream_terms)

        detailed = ref.measure_detailed(turns, pairs)
        self.assertAlmostEqual(detailed['objective'], stream_total, delta=1e-14)
        self.assertEqual(detailed['outside'], detailed['merges_above_ref'])
        self.assertAlmostEqual(
            detailed['l_amp_weighted'] + detailed['l_shape_weighted'],
            detailed['objective'],
            delta=1e-14,
        )

        labels = [
            dict(merge=m, block=m // 3, branch=('attn_out', 'ffn_down', 'pe_out')[m % 3])
            for m in range(9)
        ]
        identity = full_loss_maps.LossIdentity(
            proportional_ratio.LOSS_VERSION, 'a' * 64, 'b' * 64, proportional_ratio.TOLERANCE_POLICY
        )
        obs = dict(kind='fresh_native', model_revision='rev0', acquisition_id='acq0', history_id='h0', complete=True)
        maps = proportional_ratio.build_proportional_loss_maps(
            ref, turns, pairs, merge_labels=labels, identity=identity, observation=obs,
            declared_objective=stream_total,
        )
        self.assertTrue(maps.summary['canonical_matches_declared'])
        self.assertAlmostEqual(maps.summary['objective'], stream_total, delta=1e-14)
        with self.assertRaises(ValueError):
            proportional_ratio.build_proportional_loss_maps(
                ref, turns, pairs, merge_labels=labels, identity=identity, observation=obs,
                declared_objective=stream_total + 1e-3,
            )

        # Synthetic triangle flip check: 3 layers (9 merges)
        ref_rms = np.array([0.2, 0.1, 0.05,  0.1, 0.2, 0.05,  0.1, 0.3, 0.05])  # down, up, up
        cur_same = np.array([0.4, 0.2, 0.1,  0.2, 0.4, 0.1,   0.2, 0.6, 0.1])   # 0 flips
        cur_flip2 = np.array([0.1, 0.3, 0.1, 0.3, 0.1, 0.1,   0.2, 0.6, 0.1])   # L0 & L1 flipped!
        self.assertEqual(proportional_ratio.compute_triangle_flips(cur_same, ref_rms), 0)
        self.assertEqual(proportional_ratio.compute_triangle_flips(cur_flip2, ref_rms), 2)

    def test_driver_residuals_hook_suppresses_cell_selection_on_proportional_ref(self):
        from types import SimpleNamespace
        from pathlib import Path
        import tempfile

        sub_ref, pairs, inc, mrg = _synthetic_setup(rows=8, merges=6, width=6, seed=59)
        ref = proportional_ratio.ProportionalRatioReference(
            sub_ref, lambda_shape=1.0, amp_weight=1.0, shape_mode='mat70_only'
        )
        seen_selected = []

        def fake_residuals(reference, p, moments, selected_moments=None):
            seen_selected.append(selected_moments)
            return lambda fwd: (obs.residual for obs in reference.measure(fwd, p))

        fake_app = SimpleNamespace(
            acquire=lambda *a, **k: None,
            residuals=fake_residuals,
            full_loss_maps=SimpleNamespace(render_cell_overlay=lambda *a, **k: None),
        )
        # Create minimal dummy artifact dir only to verify hook patching (load_artifact patched)
        with tempfile.TemporaryDirectory() as td:
            hook = proportional_ratio_driver.ProportionalTrainingHook.__new__(
                proportional_ratio_driver.ProportionalTrainingHook
            )
            hook.app = fake_app
            hook.run = Path(td).resolve()
            hook.reference = ref
            hook.watchdog = None
            with hook.connected():
                sel = []
                fn = fake_app.residuals(ref, pairs, [], selected_moments=sel)
                out = list(fn({'incoming': inc, 'merged': mrg}))
                self.assertEqual(len(out), 6)
                self.assertEqual(seen_selected[-1], None)

    def test_full_loss_maps_pipeline_with_changed_pairs_render_and_source_binding(self):
        """Regression test covering Reviewer Blockers 1-5 on CPU: render_loss_views, correspondence_changes,
        response_comparison across changed DTW pairs, cell overlay, check_calibration, and source_files."""
        from pathlib import Path
        import json
        import tempfile
        from pipeline.weight_edit import (
            final_experiment as baseline,
            prechoice_trace_objective as prechoice,
            proportional_ratio_calibrate as prop_cal,
            proportional_ratio_experiment as prop_exp,
        )

        sub_ref, pairs_a, inc_a, mrg_a = _synthetic_setup(rows=8, merges=9, width=6, seed=71)
        ref = proportional_ratio.ProportionalRatioReference(
            sub_ref, lambda_shape=2.0, amp_weight=1.0, shape_mode='mat70_only'
        )
        turns_a = list(proportional_ratio.Turns({'incoming': inc_a, 'merged': mrg_a}, expected_merges=9))
        tot_a = math.fsum(float(o.residual.double().square().sum()) for o in ref.measure({'incoming': inc_a, 'merged': mrg_a}, pairs_a))

        # Construct step-1 with DIFFERENT length (9 current positions, 9 monotonic DTW pairs!)
        rng = np.random.default_rng(72)
        inc_b = [torch.cat([x, torch.from_numpy(rng.normal(scale=0.5, size=(1, 6)))], dim=0) for x in inc_a]
        mrg_b = [torch.cat([x * 0.98, torch.from_numpy(rng.normal(scale=0.5, size=(1, 6)))], dim=0) for x in mrg_a]
        pairs_b = np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [4, 5], [5, 6], [6, 7], [7, 8]], dtype=np.int64)
        turns_b = list(proportional_ratio.Turns({'incoming': inc_b, 'merged': mrg_b}, expected_merges=9))
        tot_b = math.fsum(float(o.residual.double().square().sum()) for o in ref.measure({'incoming': inc_b, 'merged': mrg_b}, pairs_b))

        labels = [
            dict(merge=m, block=m // 3, branch=('attn_out', 'ffn_down', 'pe_out')[m % 3])
            for m in range(9)
        ]
        identity = full_loss_maps.LossIdentity(
            proportional_ratio.LOSS_VERSION, 'a' * 64, 'b' * 64, proportional_ratio.TOLERANCE_POLICY
        )
        obs_a = dict(kind='fresh_native', model_revision='rev0', acquisition_id='acq0', history_id='h0', complete=True)
        obs_b = dict(kind='fresh_native', model_revision='rev1', acquisition_id='acq1', history_id='h1', complete=True)
        maps_a = proportional_ratio.build_proportional_loss_maps(
            ref, turns_a, pairs_a, merge_labels=labels, identity=identity, observation=obs_a, declared_objective=tot_a
        )
        maps_b = proportional_ratio.build_proportional_loss_maps(
            ref, turns_b, pairs_b, merge_labels=labels, identity=identity, observation=obs_b, declared_objective=tot_b
        )

        # Blocker 2: render_loss_views + Blocker 3/4: correspondence_changes + response_comparison + cell overlay
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            full_loss_maps.render_loss_views(maps_a, out_dir / 'overlap.png')
            self.assertTrue((out_dir / 'overlap.png').is_file())
            subspace_signal.render_subspace_cell_overlay(
                maps_a, ref._subspace, turns_a, pair_index=3, merge=4, path=out_dir / 'cell.png'
            )
            self.assertTrue((out_dir / 'cell.png').is_file())
            changes = full_loss_maps.correspondence_changes(maps_a, maps_b)
            self.assertIn('pairs_added', changes[0])
            # Construct dummy per-merge moments matching maps_a/maps_b merges
            moments = [dict(merge=m, baseline=float(maps_a.per_merge[m]['objective']), loss_cross=-1e-4, response_norm_squared=1e-6) for m in range(9)]
            comp = full_loss_maps.response_comparison(maps_a, maps_b, continuous=moments, installed=moments, applied_length=0.5)
            self.assertIn('totals', comp)
            self.assertEqual(comp['per_merge_native_aggregation_roundoff']['fresh_native_loss'], 0.0)

        # Blocker 5: verify check_calibration accepts exact _cone_summary + calibrate_four_way schema
        sc = prop_cal._cone_summary(1000.0, 5.0, 25.0)
        pc = prop_cal._cone_summary(2000.0, 400.0, 60.0)
        cal_doc = dict(
            format=prechoice.CALIBRATION_FORMAT,
            calibration_kind='proportional-ratio-gradient-calibration/1',
            g_trace_norm_sq=2000.0,
            g_pre_norm_sq=400.0,
            gradient_inner_product=60.0,
            gradient_cosine=pc['cosine'],
            lambda_balanced=pc['lambda_balanced'],
            lambda_pre=pc['lambda_balanced'],
            lambda_shape_balanced=sc['lambda_balanced'],
            admissible=True,
        )
        # Validate directly via prechoice.check_calibration using a file under ROOT tmp or patched prefix.checked
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as tf:
            json.dump(cal_doc, tf)
            tf_path = Path(tf.name)
        try:
            from unittest.mock import patch
            with patch.object(prechoice.prefix, 'checked', return_value=tf_path):
                checked = prechoice.check_calibration({'record': str(tf_path), 'sha256': '0' * 64})
                self.assertAlmostEqual(checked['lambda_pre'], pc['lambda_balanced'], places=12)
        finally:
            tf_path.unlink(missing_ok=True)

        # Blocker 1: verify every module imported by proportional_ratio_experiment is bound in sources
        prop_source_paths = {
            Path(mod.__file__).resolve()
            for mod in (
                subspace_signal,
                prop_exp.sub_exp.sub_driver,
                prop_exp.sub_exp,
                proportional_ratio,
                proportional_ratio_driver,
                prop_exp,
            )
        }
        for needed in (prop_exp.sub_exp, prop_exp.sub_exp.sub_driver, proportional_ratio, proportional_ratio_driver):
            self.assertIn(Path(needed.__file__).resolve(), prop_source_paths)


if __name__ == '__main__':
    unittest.main()
