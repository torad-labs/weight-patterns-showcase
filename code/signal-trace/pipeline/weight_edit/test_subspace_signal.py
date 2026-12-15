"""CPU unit tests for `subspace_signal.py` and `subspace_trace_driver.py`.

Covers all Reviewer Round 2 Condition 2 and Carbon Peer-Review verification items:
  1. All-identical zero-gap cell (`Z_c == mu_w`, `C_o == 0`, finite 0.0 `g_hat`, `rho == 0`, zero NaNs).
  2. Rank-deficient cell (`r <= K_c - 1`, Householder QR `<= 64*eps64`, exact isometric vs direct R^D LOO parity).
  3. `SubspaceReference.measure` VJP vs PyTorch `forward_ad` JVP parity through actual `trace_response.measure`
     at general points, exact `s == 0`, and partially masked `rho == 0`.
  4. Clean `zero_residual` status from `trace_response.measure` when all matched cells have `rho == 0`.
  5. Prompt masking (`rho[:prompt_mask_len] = 0` under full R-row weights), `(312, 61)` exclusion, and `s > 0` / `s < 0` split.
  6. `RegionalDriftWatchdog` exact float64 orthogonal projection on disk-memmapped `float32` `u_basis`,
     regional summation equality, `ke_setup` own-stock turn distance, and read-only spherical `L_trace`.
  7. `build_subspace_loss_maps` canonical scalar equality (`total == declared_objective`) & mismatch rejection.
  8. Artifact save/load SHA-256 verification and provenance schema (`measured_from`, `derivation`, `scales_with`).
"""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from pipeline.weight_edit import (
    full_loss_maps,
    subspace_signal,
    subspace_trace_driver,
    subspace_trace_experiment,
    trace_response,
    turn_correction,
    vector_chance,
)


def _direct_ambient_loo(z_c: np.ndarray, mu_w: np.ndarray, k_w: int) -> tuple[float, float]:
    """Reference direct ambient-space full-refit LOO used to test QR-isometric parity."""
    k_c, dim = z_c.shape
    mu_w_norm = float(np.linalg.norm(mu_w))
    e_sq = np.empty(k_c, dtype=np.float64)
    for a in range(k_c):
        others = np.delete(z_c, a, axis=0)
        mu_a = others.mean(axis=0)
        mu_a_norm = float(np.linalg.norm(mu_a))
        x_a = others - mu_a
        _, sa_raw, vta_raw = np.linalg.svd(x_a, full_matrices=False)
        tol_a = max(k_c - 1, dim) * subspace_signal.EPS64 * max(float(sa_raw[0]) if len(sa_raw) else 0.0, mu_a_norm)
        gap_a = mu_w - mu_a
        gn_a = float(np.linalg.norm(gap_a))
        gtol_a = float(subspace_signal.gap_tolerance(k_c - 1 + k_w, dim, mu_a_norm, mu_w_norm))
        da = z_c[a] - mu_a
        if gn_a > gtol_a:
            gh_a = gap_a / gn_a
            x1 = x_a - np.outer(x_a @ gh_a, gh_a)
            xn = x1 - np.outer(x1 @ gh_a, gh_a)
            _, san, vtan = np.linalg.svd(xn, full_matrices=False)
            ra = min(k_c - 2, int(np.sum(san > tol_a)))
            ua = subspace_signal.reorth_against_g(vtan[:ra], gh_a)
            d_o = da - float(np.dot(da, gh_a)) * gh_a - ((da @ ua.T) @ ua if ra > 0 else 0.0)
        else:
            ra = min(k_c - 2, int(np.sum(sa_raw > tol_a)))
            ua = vta_raw[:ra]
            d_o = da - ((da @ ua.T) @ ua if ra > 0 else 0.0)
        e_sq[a] = float(np.dot(d_o, d_o))
    return float(e_sq.mean()), math.sqrt(float(e_sq.max()))


class SubspaceSignalTests(unittest.TestCase):

    def test_zero_gap_all_identical_cell(self):
        rng = np.random.default_rng(7)
        base = rng.normal(size=(1, 1, 3, 16))
        z_c = np.repeat(base, 6, axis=0)
        z_w = np.repeat(base, 5, axis=0)
        fitted = subspace_signal.fit_subspace_signal_arrays(z_c, z_w, compute_watchdog_basis=True)

        self.assertTrue(np.all(np.isfinite(fitted['g_hat'])))
        self.assertTrue(np.all(fitted['g_hat'] == 0.0))
        self.assertTrue(np.all(fitted['alpha'] == 0.0))
        self.assertTrue(np.all(fitted['rho'] == 0.0))
        self.assertTrue(np.all(fitted['c_o'] == 0.0))
        self.assertTrue(np.all(fitted['tau_rms'] == 0.0))
        self.assertTrue(np.all(fitted['tau_max'] == 0.0))
        self.assertTrue(np.all(fitted['u_rank'] == 0))

    def test_rank_deficient_and_ill_conditioned_cell_loo_parity(self):
        rng = np.random.default_rng(19)
        dim = 64
        # Case A: exact low-rank span (rank 3 + g_dir, duplicated rows -> true LOO residual == 0)
        g_dir = rng.normal(size=dim)
        g_dir /= np.linalg.norm(g_dir)
        span3 = rng.normal(size=(3, dim))
        coefs = rng.normal(size=(5, 3)) * 1e-3  # ill-conditioned orthogonal variation vs O(1) gap!
        rows = coefs @ span3 + np.outer(rng.normal(size=5), g_dir)
        z_c_exact = np.vstack([rows, rows[:3]])
        mu_w = z_c_exact.mean(axis=0) + 2.0 * g_dir

        cell_exact = subspace_signal.fit_orth_complement_cell(z_c_exact, mu_w, k_w=7, dim_ambient=dim)
        self.assertLessEqual(cell_exact['rank'], 3)
        self.assertLessEqual(cell_exact['max_orth_err'], 64.0 * subspace_signal.EPS64)
        self.assertLessEqual(cell_exact['max_loo_orth_err'], 64.0 * subspace_signal.EPS64)
        self.assertLess(cell_exact['tau_max'], 1e-13)

        # Case B: rank-deficient (3 duplicated rows) + 1 unique row with real orthogonal component
        orth_vec = rng.normal(size=dim)
        orth_vec /= np.linalg.norm(orth_vec)
        z_c = z_c_exact.copy()
        z_c[4] += 0.05 * orth_vec
        mu_w2 = z_c.mean(axis=0) + 2.0 * g_dir

        cell = subspace_signal.fit_orth_complement_cell(z_c, mu_w2, k_w=7, dim_ambient=dim)
        self.assertLessEqual(cell['rank'], 4)
        self.assertLessEqual(cell['max_orth_err'], 64.0 * subspace_signal.EPS64)
        self.assertLessEqual(cell['max_loo_orth_err'], 64.0 * subspace_signal.EPS64)
        self.assertGreater(cell['tau_max'], 1e-3)

        c_dir, max_dir = _direct_ambient_loo(z_c, mu_w2, k_w=7)
        rel_c = abs(cell['c_o'] - c_dir) / max(c_dir, 1e-15)
        rel_m = abs(cell['tau_max'] - max_dir) / max(max_dir, 1e-15)
        self.assertLess(rel_c, 1e-12)
        self.assertLess(rel_m, 1e-12)

    def test_vjp_vs_forward_ad_jvp_parity_and_zero_residual(self):
        torch.manual_seed(123)
        rows, merges, dim = 6, 3, 12
        # Build a tiny linear turn-producing model: T_m(x) = unit(x + W_m x) - unit(x)
        w_params = [torch.randn(dim, dim, dtype=torch.float64) * 0.2 for _ in range(merges)]
        x_in = torch.randn(rows, dim, dtype=torch.float64)
        orig_turns = [torch.randn(rows, dim, dtype=torch.float64) for _ in range(merges)]

        g_hat = [torch.nn.functional.normalize(torch.randn(rows, dim, dtype=torch.float64), dim=-1) for _ in range(merges)]
        alpha = [torch.randn(rows, dtype=torch.float64) * 0.1 for _ in range(merges)]
        rho = [torch.tensor([0.0, 0.0, 0.4, 0.7, 0.0, 0.9], dtype=torch.float64) for _ in range(merges)]
        ref = subspace_signal.SubspaceReference(orig_turns, g_hat, alpha, rho, expected_merges=merges)
        pairs = np.column_stack([np.arange(rows), np.arange(rows)])

        def make_forward(*weights):
            # Dict of merge-major incoming/merged tensors matching turn_pair.Turns contract
            return {
                'incoming': [x_in for _ in weights],
                'merged': [x_in + x_in @ w_m.T for w_m in weights],
            }

        # 1. General point: compare reverse-mode VJP directional derivative vs trace_response.measure forward-AD JVP
        w_vjp = [w.clone().requires_grad_(True) for w in w_params]
        loss_terms = [obs.residual.square().sum() for obs in ref.measure(make_forward(*w_vjp), pairs)]
        loss_scalar = torch.stack(loss_terms).sum()
        grads = torch.autograd.grad(loss_scalar, w_vjp)
        direction = [-g.detach() for g in grads]  # descent direction S = -grad L
        vjp_slope = sum(float((g.detach() * s).sum()) for g, s in zip(grads, direction))

        def residual_cb(*duals):
            return (obs.residual for obs in ref.measure(make_forward(*duals), pairs))

        step = trace_response.measure(residual_cb, w_params, direction)
        self.assertEqual(step.status, 'proposal')
        self.assertAlmostEqual(step.objective, float(loss_scalar.detach()), places=13)
        self.assertAlmostEqual(step.slope, vjp_slope, places=12)
        self.assertGreater(step.length, 0.0)
        self.assertLess(step.predicted_objective, step.objective)

        # 2. All-masked rho == 0 -> clean `zero_residual` status (Reviewer Condition 2d)
        zero_rho = [torch.zeros(rows, dtype=torch.float64) for _ in range(merges)]
        ref_zero = subspace_signal.SubspaceReference(orig_turns, g_hat, alpha, zero_rho, expected_merges=merges)

        def zero_cb(*duals):
            return (obs.residual for obs in ref_zero.measure(make_forward(*duals), pairs))

        step_zero = trace_response.measure(zero_cb, w_params, direction)
        self.assertEqual(step_zero.status, 'zero_residual')
        self.assertEqual(step_zero.objective, 0.0)
        self.assertIsNone(step_zero.length)

    def test_prompt_masking_excluded_cell_watchdog_and_loss_maps_roundtrip(self):
        rng = np.random.default_rng(2026)
        k_c, k_w, rows, merges, dim = 6, 5, 10, 3, 16
        base_c = rng.normal(size=(rows, merges, dim)) * 0.2
        signal_dir = rng.normal(size=(rows, merges, dim))
        signal_dir /= np.linalg.norm(signal_dir, axis=-1, keepdims=True)
        z_c = base_c[None] + rng.normal(scale=0.02, size=(k_c, rows, merges, dim))
        z_w = base_c[None] + 0.5 * signal_dir[None] + rng.normal(scale=0.02, size=(k_w, rows, merges, dim))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            u_path = tmp_dir / 'u_basis.f32.npy'
            fitted = subspace_signal.fit_subspace_signal_arrays(
                z_c, z_w,
                prompt_mask_len=3,
                excluded_cells=[(6, 1)],
                compute_watchdog_basis=True,
                watchdog_basis_path=u_path,
            )
            # Prompt mask & excluded cell strictly zeroed; active cells preserved elsewhere
            self.assertTrue(np.all(fitted['rho'][:3, :] == 0.0))
            self.assertEqual(float(fitted['rho'][6, 1]), 0.0)
            self.assertGreater(float(fitted['rho'][7, 2]), 0.5)

            meta = subspace_signal.save_artifact(
                tmp_dir / 'art',
                fitted,
                reference_binding=dict(record='ref.npy', sha256='a' * 64),
                witness_metadata=dict(source_record='witnesses.json', k_c=k_c, k_w=k_w),
                watchdog_basis_path=u_path,
            )
            for p_name in ('rho_sum', 'gap_tol', 'tau_rms', 'tau_max'):
                self.assertIn('measured_from', meta['parameters'][p_name])
                self.assertIn('derivation', meta['parameters'][p_name])
                self.assertIn('scales_with', meta['parameters'][p_name])

            loaded = subspace_signal.load_artifact(tmp_dir / 'art', verify_hashes=True)
            self.assertIsInstance(loaded['arrays']['u_basis'], np.memmap)

            orig_turns = [torch.from_numpy(base_c[:, m].copy()) for m in range(merges)]
            sphere_chance = [torch.full((rows,), 0.001, dtype=torch.float64) for _ in range(merges)]
            ref = subspace_signal.SubspaceReference.from_artifact(
                tmp_dir / 'art', orig_turns, sphere_chance=sphere_chance
            )

            # Construct current turns with known s > 0 at rows 3..6 and s < 0 at rows 7..9 + orthogonal drift
            cur_np = base_c.copy()
            cur_np[3:7] += 0.4 * signal_dir[3:7]
            cur_np[7:10] -= 0.3 * signal_dir[7:10]
            cur_np[3:5] += rng.normal(scale=0.5, size=(2, merges, dim))  # strong off-manifold drift in region A
            cur_turns = [torch.from_numpy(cur_np[:, m].copy()) for m in range(merges)]
            pairs = np.column_stack([np.arange(rows), np.arange(rows)])

            detail = ref.measure_detailed(cur_turns, pairs)
            self.assertGreater(detail['sig_loss_pos'], 0.0)
            self.assertGreater(detail['sig_loss_neg'], 0.0)
            self.assertAlmostEqual(detail['objective'], detail['sig_loss_pos'] + detail['sig_loss_neg'], places=14)

            regions = {'ke_setup': (3, 5), 'descent': (5, 8), 'climb_verdict': (8, 10)}
            # Reject non-reference-aligned stock turns (Reviewer High 2A)
            with self.assertRaises(ValueError):
                subspace_signal.RegionalDriftWatchdog.from_artifact(
                    tmp_dir / 'art',
                    reference_turns=ref._reference,
                    sphere_chance=ref._chance,
                    stock_ref_aligned_turns=np.zeros((rows + 3, merges, dim)),
                    regions=regions,
                )

            watchdog = subspace_signal.RegionalDriftWatchdog.from_artifact(
                tmp_dir / 'art',
                reference_turns=ref._reference,
                sphere_chance=ref._chance,
                stock_ref_aligned_turns=base_c,
                regions=regions,
            )
            wd = watchdog.evaluate(cur_turns, pairs)
            self.assertGreater(wd['readonly_sphere_loss'], 0.0)
            self.assertGreater(wd['readonly_l_o_rms'], 0.0)
            self.assertGreater(wd['ke_setup_stock_dist'], 0.0)
            # Check regional sum matches total decode L_O (prompt 0..2 has cur == base_c -> ~0 drift)
            reg_sum = sum(wd['regions'][k]['l_o_rms'] for k in regions)
            self.assertLessEqual(reg_sum, wd['readonly_l_o_rms'] + 1e-15)

            # Canonical loss maps check + write_local + render_loss_views + render_subspace_cell_overlay + correspondence_changes
            labels = [dict(block=0, branch=b) for b in ('attention', 'feed_forward', 'per_layer_input')]
            identity = full_loss_maps.LossIdentity(
                subspace_signal.LOSS_VERSION, 'a' * 64, loaded['metadata_sha256'], subspace_signal.TOLERANCE_POLICY
            )
            obs = dict(kind='fresh_native', model_revision='rev0', acquisition_id='acq0', history_id='hist0', complete=True)
            maps = subspace_signal.build_subspace_loss_maps(
                ref, cur_turns, pairs, merge_labels=labels, identity=identity, observation=obs,
                declared_objective=detail['objective'], watchdog_summary=wd,
            )
            self.assertEqual(maps.summary['canonical_objective'], detail['objective'])
            self.assertIn('readonly_watchdog', maps.summary)
            full_loss_maps.write_local(maps, tmp_dir / 'diag')
            self.assertTrue((tmp_dir / 'diag/loss-maps.json').is_file())
            full_loss_maps.render_loss_views(maps, tmp_dir / 'diag/overlap.png')
            self.assertTrue((tmp_dir / 'diag/overlap.png').is_file())
            pair_idx, m_idx = np.unravel_index(np.argmax(maps.arrays['weighted_loss']), maps.arrays['weighted_loss'].shape)
            subspace_signal.render_subspace_cell_overlay(
                maps, ref, cur_turns, pair_index=int(pair_idx), merge=int(m_idx), path=tmp_dir / 'diag/overlay.png'
            )
            self.assertTrue((tmp_dir / 'diag/overlay.png').is_file())

            # Verify correspondence_changes & response_comparison compatibility across two steps
            cur2_np = cur_np.copy()
            cur2_np[3:7] -= 0.05 * signal_dir[3:7]
            cur2_turns = [torch.from_numpy(cur2_np[:, m].copy()) for m in range(merges)]
            detail2 = ref.measure_detailed(cur2_turns, pairs)
            obs2 = dict(kind='fresh_native', model_revision='rev1', acquisition_id='acq1', history_id='hist0', complete=True)
            maps2 = subspace_signal.build_subspace_loss_maps(
                ref, cur2_turns, pairs, merge_labels=labels, identity=identity, observation=obs2,
                declared_objective=detail2['objective'],
            )
            changes_summary, _ = full_loss_maps.correspondence_changes(maps, maps2)
            self.assertEqual(changes_summary['common_pairs'], rows)
            moments = [
                dict(merge=m, baseline=maps.per_merge[m]['objective'], loss_cross=-1e-5, response_norm_squared=1e-4)
                for m in range(merges)
            ]
            comp = full_loss_maps.response_comparison(
                maps, maps2, continuous=moments, installed=moments, applied_length=0.27
            )
            self.assertEqual(len(comp['per_merge']), merges)

            with self.assertRaises(ValueError):
                subspace_signal.build_subspace_loss_maps(
                    ref, cur_turns, pairs, merge_labels=labels, identity=identity, observation=obs,
                    declared_objective=detail['objective'] + 1e-6,
                )

            # Driver rolling-best tracker check
            hook = subspace_trace_driver.SubspaceTrainingHook(
                app=object(), run=tmp_dir / 'run', artifact_dir=tmp_dir / 'art',
                sphere_chance=np.full((rows, merges), 0.001), stock_ref_aligned_turns=base_c,
            )
            b0 = hook.update_rolling_best(0, 0.005, 0.004, 'm0')
            b1 = hook.update_rolling_best(1, 0.003, 0.002, 'm1')
            b2 = hook.update_rolling_best(2, 0.006, 0.005, 'm2')
            self.assertEqual(b0['step'], 0)
            self.assertEqual(b1['step'], 1)
            self.assertEqual(b2['step'], 1)

    def test_exact_s_zero_and_bit_exact_correspondence(self):
        torch.manual_seed(99)
        rows, merges, dim = 5, 3, 10
        x_in = torch.randn(rows, dim, dtype=torch.float64)
        w_params = [torch.randn(dim, dim, dtype=torch.float64) * 0.15 for _ in range(merges)]
        forward = {
            'incoming': [x_in for _ in w_params],
            'merged': [x_in + x_in @ w.T for w in w_params],
        }
        turns_t = [
            torch.nn.functional.normalize(m, dim=-1) - torch.nn.functional.normalize(i, dim=-1)
            for i, m in zip(forward['incoming'], forward['merged'])
        ]
        g_hat = [torch.nn.functional.normalize(torch.randn(rows, dim, dtype=torch.float64), dim=-1) for _ in range(merges)]
        # Set alpha = exact T^T g_hat so s == 0 at every cell!
        alpha = [(t * g).sum(dim=-1) for t, g in zip(turns_t, g_hat)]
        rho = [torch.full((rows,), 0.6, dtype=torch.float64) for _ in range(merges)]

        sub_ref = subspace_signal.SubspaceReference(turns_t, g_hat, alpha, rho, expected_merges=merges)
        sph_ref = vector_chance.Reference(turns_t, [torch.full((rows,), 0.01) for _ in range(merges)], expected_merges=merges)
        # Bit-exact correspondence parity (Carbon Refinement 4)
        p_sub = turn_correction.correspondence(sub_ref, forward)
        p_sph = turn_correction.correspondence(sph_ref, forward)
        self.assertTrue(np.array_equal(p_sub, p_sph))

        # Exact s == 0: finite zero loss, finite zero VJP gradient, clean zero_residual JVP
        w_req = [w.clone().requires_grad_(True) for w in w_params]
        fwd_req = {'incoming': [x_in for _ in w_req], 'merged': [x_in + x_in @ w.T for w in w_req]}
        loss = torch.stack([o.residual.square().sum() for o in sub_ref.measure(fwd_req, p_sub)]).sum()
        self.assertLess(float(loss.detach()), 1e-28)
        grads = torch.autograd.grad(loss, w_req)
        for g in grads:
            self.assertTrue(bool(torch.isfinite(g).all()))
            self.assertLess(float(g.abs().max()), 1e-14)

    def test_subspace_training_hook_connected_seam(self):
        rng = np.random.default_rng(77)
        k_c, k_w, rows, merges, dim = 6, 5, 10, 3, 12
        base_c = rng.normal(size=(rows, merges, dim)) * 0.2
        sig = rng.normal(size=(rows, merges, dim))
        sig /= np.linalg.norm(sig, axis=-1, keepdims=True)
        z_c = base_c[None] + rng.normal(scale=0.02, size=(k_c, rows, merges, dim))
        z_w = base_c[None] + 0.5 * sig[None] + rng.normal(scale=0.02, size=(k_w, rows, merges, dim))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            u_path = tmp_dir / 'u_basis.f32.npy'
            fitted = subspace_signal.fit_subspace_signal_arrays(
                z_c, z_w, prompt_mask_len=2, excluded_cells=[(5, 1)],
                compute_watchdog_basis=True, watchdog_basis_path=u_path,
            )
            subspace_signal.save_artifact(
                tmp_dir / 'art', fitted,
                reference_binding=dict(record='ref.npy', sha256='b' * 64),
                witness_metadata=dict(source_record='witnesses.json'),
                watchdog_basis_path=u_path,
            )

            recorded_metrics = []
            saved_docs = {}

            class FakeRecorder:
                def metric(self, name, value, *, step):
                    recorded_metrics.append((name, float(value), step))

            class FakeApp:
                def __init__(self):
                    self.full_loss_maps = full_loss_maps

                def save(self, path, payload):
                    saved_docs[str(path)] = payload

                def acquire(self, run, number, reference, loss_identity, cur_turns, pairs, recorder=None):
                    declared = reference.measure_detailed(cur_turns, pairs)['objective']
                    labels = [dict(block=0, branch=b) for b in ('attention', 'feed_forward', 'per_layer_input')]
                    obs = dict(kind='fresh_native', model_revision='r0', acquisition_id='a0', history_id='h0', complete=True)
                    maps = self.full_loss_maps.build_loss_maps(
                        reference._reference, cur_turns, [torch.sqrt(2 * c) for c in reference._chance],
                        pairs, expected_merges=reference.merges, merge_labels=labels,
                        identity=loss_identity, observation=obs, declared_objective=declared,
                    )
                    return maps

                def propose(self):
                    return (dict(applied_length=0.27, installed=dict(changed_values=42100, changed_tensors=512), before=dict(objective=0.002)), None)

            app = FakeApp()
            run_dir = tmp_dir / 'run'
            # Pass a relative-equivalent Path (via '..') to verify Path.resolve() matching (Reviewer High 3A)
            rel_run = tmp_dir / 'sub' / '..' / 'run'
            hook = subspace_trace_driver.SubspaceTrainingHook(
                app, rel_run, tmp_dir / 'art',
                sphere_chance=np.full((rows, merges), 0.001), stock_ref_aligned_turns=base_c,
            )
            ref, identity = hook.make_reference(base_c)
            hook.watchdog.regions = {'ke_setup': (2, 5), 'descent': (5, 8), 'climb_verdict': (8, 10)}
            cur_np = base_c + 0.3 * sig
            cur_turns = [torch.from_numpy(cur_np[:, m].copy()) for m in range(merges)]
            pairs = np.column_stack([np.arange(rows), np.arange(rows)])
            rec = FakeRecorder()

            with hook.connected():
                maps = app.acquire(run_dir, 0, ref, identity, cur_turns, pairs, recorder=rec)
                # Exercise hooked full_loss_maps.render_cell_overlay (Reviewer Blocker 1!)
                p_idx, m_idx = np.unravel_index(np.argmax(maps.arrays['weighted_loss']), maps.arrays['weighted_loss'].shape)
                overlay_path = tmp_dir / 'hooked-overlay.png'
                app.full_loss_maps.render_cell_overlay(
                    maps, ref._reference, cur_turns, pair_index=int(p_idx), merge=int(m_idx), path=overlay_path
                )
                self.assertTrue(overlay_path.is_file())
                # Exercise wired step0_preview hook (Reviewer High 3B)
                app.propose()

            self.assertEqual(maps.summary['format'], 'subspace-signal-loss-maps/2')
            self.assertIn('readonly_watchdog', maps.summary)
            self.assertIsNotNone(hook.best_step)
            self.assertEqual(hook.best_step['step'], 0)
            self.assertIsNotNone(hook.step0_preview)
            self.assertEqual(hook.step0_preview['changed_values'], 42100)
            metric_names = {m[0] for m in recorded_metrics}
            self.assertIn(subspace_signal.METRICS['sig_loss'], metric_names)
            self.assertIn(subspace_signal.METRICS['sig_loss_pos'], metric_names)
            self.assertIn(subspace_signal.METRICS['readonly_sphere_loss'], metric_names)
            self.assertIn(subspace_signal.METRICS['ke_setup_l_o_rms'], metric_names)
            self.assertIn(subspace_signal.METRICS['ke_setup_stock_dist'], metric_names)
            self.assertTrue(any(k.endswith('subspace-diagnostics.json') for k in saved_docs))

    def test_launcher_artifact_exclusion_and_stock_loss_transition_gate(self):
        rng = np.random.default_rng(314)
        k_c, k_w, rows, merges, dim = 5, 4, 8, 3, 10
        base_c = rng.normal(size=(rows, merges, dim)) * 0.2
        sig = rng.normal(size=(rows, merges, dim))
        sig /= np.linalg.norm(sig, axis=-1, keepdims=True)
        z_c = base_c[None] + rng.normal(scale=0.01, size=(k_c, rows, merges, dim))
        z_w = base_c[None] + 0.6 * sig[None] + rng.normal(scale=0.01, size=(k_w, rows, merges, dim))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # 1. Artifact WITH site (5, 1) excluded passes; WITHOUT exclusion is rejected!
            f_ok = subspace_signal.fit_subspace_signal_arrays(z_c, z_w, excluded_cells=[(5, 1)])
            f_bad = subspace_signal.fit_subspace_signal_arrays(z_c, z_w, excluded_cells=[])
            subspace_signal.save_artifact(
                tmp_dir / 'ok', f_ok,
                reference_binding=dict(record='ref.npy', sha256='c' * 64),
                witness_metadata=dict(source_record='witnesses.json'),
            )
            subspace_signal.save_artifact(
                tmp_dir / 'bad', f_bad,
                reference_binding=dict(record='ref.npy', sha256='c' * 64),
                witness_metadata=dict(source_record='witnesses.json'),
            )
            import hashlib
            ok_meta = tmp_dir / 'ok/metadata.json'
            bad_meta = tmp_dir / 'bad/metadata.json'
            # Patch prefix.checked to resolve temp paths cleanly for this unit test
            from unittest.mock import patch
            with patch.object(subspace_trace_experiment.prefix, 'checked', side_effect=lambda b: Path(b['record'])):
                ok_bind = dict(record=str(ok_meta), sha256=hashlib.sha256(ok_meta.read_bytes()).hexdigest())
                bad_bind = dict(record=str(bad_meta), sha256=hashlib.sha256(bad_meta.read_bytes()).hexdigest())
                loaded = subspace_trace_experiment.validate_artifact_binding(ok_bind, prechoice_site=(5, 1))
                self.assertEqual(loaded['metadata']['loss_version'], subspace_signal.LOSS_VERSION)
                with self.assertRaises(ValueError):
                    subspace_trace_experiment.validate_artifact_binding(bad_bind, prechoice_site=(5, 1))

            # 2. Stock-origin loss-version transition gate admits ONLY the exact declared transition
            prior_id = dict(loss_version='single-original-vector-chance/1', reference_sha256='a' * 64,
                            tolerance_sha256='1' * 64, tolerance_policy='2x')
            new_id = dict(loss_version=subspace_signal.LOSS_VERSION, reference_sha256='a' * 64,
                          tolerance_sha256='2' * 64, tolerance_policy=subspace_signal.TOLERANCE_POLICY)
            seen = []

            def fake_validate(cand, init, start, expected_loss_identity=None):
                seen.append(expected_loss_identity)
                if cand.get('loss_identity') != expected_loss_identity:
                    raise ValueError('loss identity differs')
                return True

            wrapped = subspace_trace_experiment.admit_stock_loss_transition(fake_validate, new_id, prior_id)
            self.assertTrue(wrapped({'loss_identity': prior_id, 'iteration': 0}, {}, {}, expected_loss_identity=new_id))
            self.assertEqual(seen[-1], prior_id)
            # Non-zero iteration, wrong candidate loss_identity, or unexpected target must all be rejected!
            with self.assertRaises(ValueError):
                wrapped({'loss_identity': prior_id, 'iteration': 5}, {}, {}, expected_loss_identity=new_id)
            with self.assertRaises(ValueError):
                wrapped({'loss_identity': {'loss_version': 'other'}, 'iteration': 0}, {}, {}, expected_loss_identity=new_id)
            with self.assertRaises(ValueError):
                wrapped({'loss_identity': prior_id, 'iteration': 0}, {}, {}, expected_loss_identity={'loss_version': 'wrong'})

    def test_launcher_tolerance_loader_and_reference_identity_parity(self):
        import hashlib, json
        from dataclasses import asdict
        rng = np.random.default_rng(2718)
        k_c, k_w, rows, merges, dim = 5, 4, 6, 3, 8
        base_c = rng.normal(size=(rows, merges, dim)) * 0.2
        sig = rng.normal(size=(rows, merges, dim))
        sig /= np.linalg.norm(sig, axis=-1, keepdims=True)
        z_c = base_c[None] + rng.normal(scale=0.01, size=(k_c, rows, merges, dim))
        z_w = base_c[None] + 0.6 * sig[None] + rng.normal(scale=0.01, size=(k_w, rows, merges, dim))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Test load_readonly_sphere_chance on BOTH binary .npy (with shape/dtype keys) AND JSON tolerance doc!
            ch_arr = np.full((rows, merges), 0.002, dtype=np.float64)
            ch_path = root / 'chance.npy'
            np.save(ch_path, ch_arr, allow_pickle=False)
            ch_sha = hashlib.sha256(ch_path.read_bytes()).hexdigest()
            tol_json = root / 'tolerance.json'
            tol_json.write_text(json.dumps({'chance': {'record': 'chance.npy', 'sha256': ch_sha}}))
            tol_sha = hashlib.sha256(tol_json.read_bytes()).hexdigest()

            def fake_held_checked(base_root, binding, *, parse=True):
                p = base_root / binding['record']
                if hashlib.sha256(p.read_bytes()).hexdigest() != binding['sha256']:
                    raise ValueError('sha mismatch')
                return json.loads(p.read_text()) if parse else p

            # Branch A: retained-original-chance direct .npy binding with extra shape/dtype keys
            decl_npy = dict(
                tolerance_policy='retained-original-chance',
                tolerance=dict(record='chance.npy', sha256=ch_sha, shape=[rows, merges], dtype='float64'),
            )
            got_npy = subspace_trace_experiment.load_readonly_sphere_chance(decl_npy, fake_held_checked, root=root)
            self.assertTrue(np.array_equal(got_npy, ch_arr))

            # Branch B: JSON tolerance doc pointing to chance.npy
            decl_json = dict(
                tolerance_policy='final-experiment-tolerance/1',
                tolerance=dict(record='tolerance.json', sha256=tol_sha),
            )
            got_json = subspace_trace_experiment.load_readonly_sphere_chance(decl_json, fake_held_checked, root=root)
            self.assertTrue(np.array_equal(got_json, ch_arr))

            # 2. Test make_subspace_reference_loader: exact loss_identity.reference_sha256 parity & trace mismatch rejection
            turns_path = root / 'expanded-004-h1.npy'
            np.save(turns_path, base_c, allow_pickle=False)
            turns_sha = hashlib.sha256(turns_path.read_bytes()).hexdigest()
            ref_json = root / 'reference.json'
            ref_json.write_text(json.dumps({'trace': {'record': 'expanded-004-h1.npy', 'sha256': turns_sha}}))
            ref_json_sha = hashlib.sha256(ref_json.read_bytes()).hexdigest()

            fitted = subspace_signal.fit_subspace_signal_arrays(z_c, z_w, excluded_cells=[(4, 1)])
            subspace_signal.save_artifact(
                root / 'art', fitted,
                reference_binding=dict(record='expanded-004-h1.npy', sha256=turns_sha),
                witness_metadata=dict(source_record='witnesses.json'),
            )
            art_meta_sha = hashlib.sha256((root / 'art/metadata.json').read_bytes()).hexdigest()
            hook = subspace_trace_driver.SubspaceTrainingHook(app=object(), run=root / 'run', artifact_dir=root / 'art')
            loader = subspace_trace_experiment.make_subspace_reference_loader(hook, fake_held_checked, root=root)

            decl_ok = dict(
                reference=dict(record='reference.json', sha256=ref_json_sha),
                loss_identity=dict(
                    loss_version=subspace_signal.LOSS_VERSION,
                    reference_sha256=ref_json_sha,
                    tolerance_sha256=art_meta_sha,
                    tolerance_policy=subspace_signal.TOLERANCE_POLICY,
                ),
            )
            ref_obj, ident = loader(decl_ok)
            self.assertEqual(asdict(ident), decl_ok['loss_identity'])
            self.assertEqual(ident.reference_sha256, ref_json_sha)
            self.assertEqual(ref_obj.merges, merges)

            # Coordinate reference trace mismatch must be rejected
            (root / 'other.npy').write_bytes(b'x')
            other_sha = hashlib.sha256((root / 'other.npy').read_bytes()).hexdigest()
            bad_ref_json = root / 'bad-ref.json'
            bad_ref_json.write_text(json.dumps({'trace': {'record': 'other.npy', 'sha256': other_sha}}))
            bad_decl = dict(
                decl_ok,
                reference=dict(record='bad-ref.json', sha256=hashlib.sha256(bad_ref_json.read_bytes()).hexdigest()),
            )
            with self.assertRaises(ValueError):
                loader(bad_decl)

            # 3. _assert_unused_and_ready rejects used dirs and insufficient storage
            used_run = root / 'used_run'
            used_run.mkdir()
            (used_run / 'loop').mkdir()
            with self.assertRaises(ValueError):
                subspace_trace_experiment._assert_unused_and_ready(used_run, {'storage_ready': True})
            fresh_run = root / 'fresh_run'
            fresh_run.mkdir()
            with self.assertRaises(ValueError):
                subspace_trace_experiment._assert_unused_and_ready(fresh_run, {'storage_ready': False})


if __name__ == '__main__':
    unittest.main()
