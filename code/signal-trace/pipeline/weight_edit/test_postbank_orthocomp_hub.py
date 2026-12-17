"""Unit tests for Phase VI-B pure-computation orthogonal-complement receiver rotations
and vocabulary-free operational-axis contrast (`postbank_orthocomp_hub.py`, `Theorems o1..o7`)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "code/signal-trace") not in sys.path:
    sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.weight_edit.a2 import from_bf16, to_bf16
from pipeline.weight_edit import postbank_orthocomp_hub as ohub
from pipeline.weight_edit import postbank_receiver_hub as hub


def _sample_arch() -> hub.ArchitectureSpec:
    arch_path = ROOT / "studies/04-round-2-overlap/runs/functional-layout-original/source-records/architecture.json"
    return hub.ArchitectureSpec.from_record(json.loads(arch_path.read_text(encoding="utf-8")))


class TestPostBankOrthoCompHub(unittest.TestCase):
    def test_o1_overlapping_planes_overwrite_domain1_while_preserving_norm(self) -> None:
        d = 32
        s1 = np.zeros((d, d))
        s1[0, 1], s1[1, 0] = 0.9, -0.9
        r1, ar1, u1, _ = hub.subspace_cayley(s1, top_planes=2)
        self.assertEqual(ar1, 2)

        # Overlapping Domain-2 plane `(1, 2)` shares coordinate `1` with `U_1`:
        s2_ov = np.zeros((d, d))
        s2_ov[1, 2], s2_ov[2, 1] = 1.4, -1.4
        r2_ov, _, u2_ov, _ = hub.subspace_cayley(s2_ov, top_planes=2)

        pcos = ohub.subspace_principal_cosines(u1, u2_ov)
        self.assertGreater(float(np.max(pcos)), 0.7)
        # Global norm is preserved (`||R_2 R_1 x|| == ||x||`), YET `R_2` fails to commute and overwrites `U_1`:
        rng = np.random.default_rng(7)
        x = rng.standard_normal((10, d))
        self.assertTrue(np.allclose(np.linalg.norm((r2_ov @ r1 @ x.T).T, axis=-1), np.linalg.norm(x, axis=-1), atol=1e-12))
        self.assertGreater(float(np.linalg.norm(r2_ov @ r1 - r1 @ r2_ov)), 0.5)
        self.assertGreater(float(np.linalg.norm(u1.T @ (r2_ov @ r1 @ x.T - r1 @ x.T))), 0.5)

    def test_o2_o3_o4_orthocomp_projection_annihilates_u1_and_commutes_at_100x_dose(self) -> None:
        arch = _sample_arch()
        rng = np.random.default_rng(42)
        for layer, d_h in ((23, 256), (24, 512), (25, 256)):
            raw1 = rng.standard_normal((d_h, d_h))
            skew1 = 0.5 * (raw1 - raw1.T)
            p1 = hub.subspace_rotation_plan(arch, layer, 3, 0.8 * skew1, top_planes=4)
            u1 = ohub.active_rotation_basis(p1.rotation)
            self.assertEqual(u1.shape, (d_h, 8))
            self.assertTrue(np.allclose(u1.T @ u1, np.eye(8), atol=1e-12))

            q_perp = ohub.complement_orthonormal_basis(u1, d_h)
            self.assertEqual(q_perp.shape, (d_h, d_h - 8))
            self.assertLessEqual(float(np.linalg.norm(u1.T @ q_perp)), 1e-13)
            self.assertTrue(np.allclose(q_perp.T @ q_perp, np.eye(d_h - 8), atol=1e-12))

            # Extreme overlapping Domain-2 generator at 100x dose!
            raw2 = rng.standard_normal((d_h, d_h)) + 25.0 * (u1 @ rng.standard_normal((8, d_h)))
            skew2 = 100.0 * 0.5 * (raw2 - raw2.T)
            a_perp = ohub.project_skew_orthogonal_complement(skew2, u1)
            self.assertTrue(np.allclose(a_perp, -a_perp.T, atol=1e-12))
            self.assertLessEqual(float(np.linalg.norm(a_perp @ u1)), 1e-11)
            self.assertLessEqual(float(np.linalg.norm(u1.T @ a_perp)), 1e-11)

            p2 = ohub.orthocomp_rotation_plan(arch, layer, 3, skew2, u1, top_planes=4)
            u2 = ohub.active_rotation_basis(p2.rotation)
            self.assertEqual(u2.shape[1], 8)
            pcos = ohub.subspace_principal_cosines(u1, u2)
            self.assertLessEqual(float(np.max(pcos)), 1e-12)
            # Pointwise identity on `U_1` and exact commutation `R_2 R_1 == R_1 R_2` at 100x dose!
            self.assertLessEqual(float(np.linalg.norm(p2.rotation @ u1 - u1)), 1e-12)
            self.assertLessEqual(float(np.linalg.norm(p2.rotation @ p1.rotation - p1.rotation @ p2.rotation)), 1e-12)

            # Composed plan has active_rank == 16 (`8 + 8`), det == +1, identity complement:
            comp = hub.compose_rotation_plans(p2, p1, arch)
            self.assertEqual(comp.active_rank, 16)
            self.assertEqual(comp.complement_action, "identity")
            hub.check_so(comp.rotation, d_h)

    def test_o5_fit_orthocomp_bivector_cayley_gram_matches_base_when_unlocked_and_decouples_when_locked(self) -> None:
        rng = np.random.default_rng(11)
        n_obs, d_h = 10, 64
        g = rng.standard_normal((n_obs, d_h))
        q = rng.standard_normal((n_obs, d_h))
        x_cov = rng.standard_normal((120, d_h))
        cov_q = (x_cov.T @ x_cov) / len(x_cov)
        contrasts = np.eye(n_obs)
        tasks = np.array([0] * 5 + [1] * 5)
        targets = rng.standard_normal(n_obs)
        train = np.array([0, 1, 2, 5, 6, 7])

        # 1. Exact bit-parity with `hub.fit_bivector_cayley_gram` when `locked_bases` is empty/None:
        base_res = hub.fit_bivector_cayley_gram(
            {"h0": (g, q)}, contrasts, tasks, targets, train, ridge=0.5,
            query_covariances={"h0": cov_q}, top_planes=3, dose=1.5,
        )
        ortho_empty = ohub.fit_orthocomp_bivector_cayley_gram(
            {"h0": (g, q)}, contrasts, tasks, targets, train, ridge=0.5,
            locked_bases={"h0": np.zeros((d_h, 0))},
            query_covariances={"h0": cov_q}, top_planes=3, dose=1.5,
        )
        self.assertTrue(np.allclose(base_res["prediction"], ortho_empty["prediction"], atol=1e-12))
        self.assertTrue(np.allclose(base_res["rotation"]["h0"], ortho_empty["rotation"]["h0"], atol=1e-12))

        # 2. Strict `U_1` annihilation & held-out fold-leakage rejection when `locked_bases` is active:
        u1, _ = np.linalg.qr(rng.standard_normal((d_h, 6)), mode="reduced")
        ortho_locked = ohub.fit_orthocomp_bivector_cayley_gram(
            {"h0": (g, q)}, contrasts, tasks, targets, train, ridge=0.5,
            locked_bases={"h0": u1},
            query_covariances={"h0": cov_q}, top_planes=3, dose=2.0,
        )
        rot_l = ortho_locked["rotation"]["h0"]
        hub.check_so(rot_l, d_h)
        self.assertLessEqual(float(np.linalg.norm(rot_l @ u1 - u1)), 1e-12)
        self.assertLessEqual(float(np.linalg.norm(ortho_locked["skew"]["h0"] @ u1)), 1e-12)

        # Shared-observation leakage across train/val split must raise ValueError:
        bad_c = np.eye(n_obs)
        bad_c[3, 0] = 1.0  # row 3 (held out) shares obs 0 with row 0 (train)!
        with self.assertRaises(ValueError):
            ohub.fit_orthocomp_bivector_cayley_gram(
                {"h0": (g, q)}, bad_c, tasks, targets, train, ridge=0.5, locked_bases={"h0": u1},
            )

    def test_o6_vocabulary_free_operational_axis_unmasks_nuisance_swallowed_deficits(self) -> None:
        rng = np.random.default_rng(99)
        n_c, n_w, dim = 8, 8, 128
        # True operational separation along coordinate 0 (`+1.5` Clean vs `-1.5` Wrong = gap `3.0`),
        # while coordinates `1..127` carry huge cross-problem nuisance variance (`sigma = 1.2` -> `sqrt(127)*1.2 ~ 13.5 >> 3.0`)!
        z_c = np.zeros((n_c, dim))
        z_c[:, 0] = 1.5 + 0.12 * rng.standard_normal(n_c)
        z_c[:, 1:] = 1.2 * rng.standard_normal((n_c, dim - 1))

        z_w = np.zeros((n_w, dim))
        z_w[:, 0] = -1.5 + 0.20 * rng.standard_normal(n_w)
        z_w[:, 1:] = 1.2 * rng.standard_normal((n_w, dim - 1))

        states = np.vstack([z_c, z_w])
        corr = np.array([True] * n_c + [False] * n_w)

        # Full-space LOO radius masks 100% of wrong states relative to clean centroid!
        c_mean = np.mean(z_c, axis=0)
        loo_fac = (n_c / (n_c - 1)) ** 2
        r_full_loo = np.sqrt(loo_fac * np.mean(np.sum((z_c - c_mean[None, :]) ** 2, axis=-1)))
        d_full_w = np.linalg.norm(z_w - c_mean[None, :], axis=-1)
        self.assertGreaterEqual(int(np.sum(d_full_w <= r_full_loo)), 4)

        # Vocabulary-free equal-class operational axis unmasks 8/8 wrong states while keeping clean spread tight!
        op_fit = ohub.fit_vocabulary_free_operational_axis(states, corr, np.arange(len(states)))
        u_op = op_fit["u_op"]
        self.assertAlmostEqual(float(np.linalg.norm(u_op)), 1.0, places=12)
        w_gaps = op_fit["mu_clean_op"] - (z_w @ u_op)
        self.assertTrue(np.all(w_gaps > op_fit["r_op_loo"]))

    def test_o7_bf16_composition_diagnostics_and_strict_purity_guard(self) -> None:
        arch = _sample_arch()
        rng = np.random.default_rng(123)
        stock_bits = {}
        first_plans, second_plans, comp_plans = [], [], []
        for layer, block in arch.hub().items():
            w_raw = rng.standard_normal(block.shape).astype(np.float32) * 0.05
            stock_bits[f"blk.{layer}.attn_q.weight"] = to_bf16(w_raw)
            for head in range(block.heads):
                s1 = rng.standard_normal((block.d, block.d))
                s1 = 0.4 * 0.5 * (s1 - s1.T)
                p1 = hub.subspace_rotation_plan(arch, layer, head, s1, top_planes=2)
                u1 = ohub.active_rotation_basis(p1.rotation)
                s2 = rng.standard_normal((block.d, block.d))
                s2 = 0.8 * 0.5 * (s2 - s2.T)
                p2 = ohub.orthocomp_rotation_plan(arch, layer, head, s2, u1, top_planes=2)
                first_plans.append(p1)
                second_plans.append(p2)
                comp_plans.append(hub.compose_rotation_plans(p2, p1, arch))

        def _apply(plans):
            cur = {k: from_bf16(v).astype(np.float32) for k, v in stock_bits.items()}
            bits = {k: v.copy() for k, v in stock_bits.items()}
            for pl in plans:
                tn = f"blk.{pl.layer}.attn_q.weight"
                b = pl.install_proposal(arch, cur[tn])[tn]
                bits[tn] = b
                cur[tn] = from_bf16(b).astype(np.float32)
            return bits

        b1 = _apply(first_plans)
        bc = _apply(comp_plans)
        diag = ohub.orthocomp_composition_diagnostics(first_plans, second_plans, arch, b1, bc)
        self.assertEqual(diag["global_max_principal_cos"], 0.0)
        self.assertLessEqual(diag["max_commutator_fro_err"], 1e-12)
        self.assertLessEqual(diag["max_pre_bf16_u1_drift"], 1e-12)
        self.assertLess(diag["mean_post_bf16_u1_overwrite_pct"], 0.5)

        proc = subprocess.run(
            [sys.executable, str(ROOT / "code/signal-trace/pipeline/research_guard/purity_guard.py"), "--strict"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

    def test_o8_experiment_entrypoint_enforces_declaration_gate(self) -> None:
        import tempfile
        from pipeline.weight_edit import postbank_orthocomp_experiment as oexp

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(Exception):
                oexp.run_postbank_orthocomp_experiment(Path(tmp))


if __name__ == "__main__":
    unittest.main()
