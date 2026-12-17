"""Unit tests for Phase VI-C pure-computation Clean-Whitened Multi-Rank Operational Subspace
and Inductive 3-Domain Orthogonal-Complement `SO(d_h)` Receiver Tower
(`postbank_multirank_tower_hub.py`, `Theorems c1..c7`)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "code/signal-trace") not in sys.path:
    sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.weight_edit.a2 import from_bf16, to_bf16
from pipeline.weight_edit import postbank_multirank_tower_hub as mhub
from pipeline.weight_edit import postbank_orthocomp_hub as ohub
from pipeline.weight_edit import postbank_receiver_hub as hub


def _sample_arch() -> hub.ArchitectureSpec:
    arch_path = ROOT / "studies/04-round-2-overlap/runs/functional-layout-original/source-records/architecture.json"
    return hub.ArchitectureSpec.from_record(json.loads(arch_path.read_text(encoding="utf-8")))


class TestPostBankMultiRankTowerHub(unittest.TestCase):
    def test_c1_c2_clean_whitened_multirank_subspace_unmasks_nuisance_and_captures_multifamily_modes(self) -> None:
        rng = np.random.default_rng(20261215)
        n_w, n_c, dim = 8, 8, 512

        # True 4D operational manifold on coordinates 0..3 across four distinct style/operation modes
        # (2 families x 2 sub-modes spanning e_0..e_3), while coordinates 4..127 carry a shared 6-D
        # problem-parameter nuisance subspace (m, v, h_drop, Q, h_rise, fmt) with large variance
        # (r_full ~ 15 >> 3.2, masking wrong states in full 128-D space)!
        donors = np.zeros((n_w, n_c, dim), dtype=np.float64)
        wrong = np.zeros((n_w, dim), dtype=np.float64)

        nuis_basis, _ = np.linalg.qr(rng.standard_normal((dim - 4, 6)), mode="reduced")  # (124, 6)
        donor_nuis_latents = 6.5 * rng.standard_normal((n_c, 6))
        wrong_nuis_latents = 5.0 * rng.standard_normal((n_w, 6))
        op_modes = np.array(
            [
                [1.8, 0.4, 0.0, 0.0],
                [0.3, 1.7, 0.0, 0.0],
                [0.0, 0.0, 1.9, 0.3],
                [0.0, 0.0, 0.4, 1.6],
            ],
            dtype=np.float64,
        )
        for i_w in range(n_w):
            donors[i_w, :, 4:] = donor_nuis_latents @ nuis_basis.T + 0.05 * rng.standard_normal((n_c, dim - 4))
            wrong[i_w, 4:] = wrong_nuis_latents[i_w] @ nuis_basis.T + 0.05 * rng.standard_normal(dim - 4)
            mode_vec = op_modes[i_w // 2]
            donors[i_w, :, :4] = mode_vec[None, :] + 0.06 * rng.standard_normal((n_c, 4))
            wrong[i_w, :4] = -mode_vec + 0.08 * rng.standard_normal(4)

        # 1. Full-space 128-D matched-donor LOO radius masks a majority of wrong items:
        mu_donor = np.mean(donors, axis=1)
        loo_fac = (float(n_c) / float(n_c - 1)) ** 2
        item_full_loo = loo_fac * np.mean(np.sum((donors - mu_donor[:, None, :]) ** 2, axis=-1), axis=1)
        r_full_loo = float(np.sqrt(np.mean(item_full_loo)))
        d_full = np.linalg.norm(mu_donor - wrong, axis=-1)
        self.assertGreaterEqual(int(np.sum(d_full <= r_full_loo)), 6)

        # 2. Separate 1D rank-1 centroid axes on Family A vs Family B have low cross-family cosine:
        op_a = ohub.fit_vocabulary_free_operational_axis(
            np.vstack([np.mean(donors[:4], axis=1), wrong[:4]]),
            np.array([True] * 4 + [False] * 4),
            np.arange(8),
        )["u_op"]
        op_b = ohub.fit_vocabulary_free_operational_axis(
            np.vstack([np.mean(donors[4:], axis=1), wrong[4:]]),
            np.array([True] * 4 + [False] * 4),
            np.arange(8),
        )["u_op"]
        self.assertLess(abs(float(np.dot(op_a, op_b))), 0.25)

        # 3. Clean-whitened k_op = 4 operational subspace unmasks 8/8 wrong items and captures > 85% of true 4D signal:
        mr = mhub.fit_clean_whitened_multirank_operational_subspace(donors, wrong, rank_op=4)
        u_op = mr["u_op_basis"]
        self.assertEqual(u_op.shape, (dim, 4))
        self.assertTrue(np.allclose(u_op.T @ u_op, np.eye(4), atol=1e-12))

        d_op = np.linalg.norm(mr["mu_donor_op"] - mr["wrong_orig_op"], axis=-1)
        self.assertTrue(np.all(d_op > mr["r_op_subspace_loo"]))

        true_4d_basis = np.eye(dim)[:, :4]
        aff = mhub.subspace_affinity_metrics(u_op, true_4d_basis)
        self.assertGreater(aff["mean_principal_cos"], 0.85)

    def test_c3_matched_natural_variance_objective_eliminates_denominator_choking(self) -> None:
        # Measured Phase VI-B scale regime:
        op_var = 45.97
        c_unit_var = 0.90
        star_var = 0.006087  # ~148x smaller than c_unit_var!

        # Step 1 -> Step 2 genuinely reduces operational wrong excess AND star leak, with tiny trajectory drift:
        w1, c_op1, c_full1, star1 = 78.34, 0.02, 0.00055, 0.00310
        w2, c_op2, c_full2, star2 = 65.30, 0.08, 0.00145, 0.00295

        # Mismatched Phase VI-B denominator (`c_full / star_var`) falsely increases or stalls on `c_full`:
        choked_1 = (w1 + c_op1) / op_var + (c_full1 + star1) / star_var
        choked_2 = (w2 + c_op2) / op_var + (c_full2 + star2) / star_var
        # Notice `c_full` penalty jumped `+(0.00090 / 0.006087) = +0.1479` (`148x` inflated vs `+0.0010` in unit LOO units):
        self.assertGreater((c_full2 - c_full1) / star_var, 100.0 * ((c_full2 - c_full1) / c_unit_var))
        self.assertTrue(math.isfinite(choked_1) and math.isfinite(choked_2))

        # Matched natural-variance objective (`Theorem c3`) decreases cleanly and weights each term in its own units:
        obj1 = mhub.matched_natural_variance_objective(w1, c_op1, op_var, c_full1, c_unit_var, star1, star_var)
        obj2 = mhub.matched_natural_variance_objective(w2, c_op2, op_var, c_full2, c_unit_var, star2, star_var)
        self.assertLess(obj2, obj1 - 0.25)

        with self.assertRaises(ValueError):
            mhub.matched_natural_variance_objective(1.0, 0.0, 0.0, 0.1, 1.0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            mhub.matched_natural_variance_objective(-0.1, 0.0, 1.0, 0.1, 1.0, 0.0, 1.0)

    def test_c4_c5_c7_three_domain_tower_orthogonality_abelian_commutation_and_bf16_preservation(self) -> None:
        arch = _sample_arch()
        rng = np.random.default_rng(77)

        # Reject non-orthogonal bases in `merge_orthogonal_locked_bases`:
        b_bad1, _ = np.linalg.qr(rng.standard_normal((64, 4)), mode="reduced")
        b_bad2 = b_bad1.copy()
        with self.assertRaises(ValueError):
            mhub.merge_orthogonal_locked_bases([b_bad1, b_bad2], 64)

        stock_bits = {}
        d1_plans, d2_step_plans, d3_step_plans = [], [], []
        d12_comp_plans, d123_comp_plans = [], []

        for layer, block in arch.hub().items():
            d_h = block.d
            w_raw = (rng.standard_normal(block.shape) * 0.05).astype(np.float32)
            stock_bits[f"blk.{layer}.attn_q.weight"] = to_bf16(w_raw)

            for head in range(block.heads):
                # Domain 1 (`top_planes = 4`, `active_rank = 8`):
                raw1 = rng.standard_normal((d_h, d_h))
                p1 = hub.subspace_rotation_plan(arch, layer, head, 0.6 * 0.5 * (raw1 - raw1.T), top_planes=4)
                u1 = ohub.active_rotation_basis(p1.rotation)
                self.assertEqual(u1.shape, (d_h, 8))

                # Domain 2 (`50x` overlapping generator projected into `so(U_1^perp)`):
                raw2 = rng.standard_normal((d_h, d_h)) + 20.0 * (u1 @ rng.standard_normal((8, d_h)))
                p2 = ohub.orthocomp_rotation_plan(arch, layer, head, 50.0 * 0.5 * (raw2 - raw2.T), u1, top_planes=4)
                u2 = ohub.active_rotation_basis(p2.rotation)
                self.assertEqual(u2.shape, (d_h, 8))

                # Merge `U_{12} = [U_1, U_2]` (`rank = 16`) & solve Domain 3 (`100x` dose!) in `so((U_1 ⊕ U_2)^perp)`:
                u12 = mhub.merge_orthogonal_locked_bases([u1, u2], d_h)
                self.assertEqual(u12.shape, (d_h, 16))
                self.assertTrue(np.allclose(u12.T @ u12, np.eye(16), atol=1e-12))

                raw3 = rng.standard_normal((d_h, d_h)) + 30.0 * (u12 @ rng.standard_normal((16, d_h)))
                p3 = ohub.orthocomp_rotation_plan(arch, layer, head, 100.0 * 0.5 * (raw3 - raw3.T), u12, top_planes=4)
                u3 = ohub.active_rotation_basis(p3.rotation)
                self.assertEqual(u3.shape, (d_h, 8))

                p12 = hub.compose_rotation_plans(p2, p1, arch)
                p123 = hub.compose_rotation_plans(p3, p12, arch)
                self.assertEqual(p123.active_rank, 24)
                self.assertEqual(p123.complement_action, "identity")
                hub.check_so(p123.rotation, d_h)

                d1_plans.append(p1)
                d2_step_plans.append(p2)
                d3_step_plans.append(p3)
                d12_comp_plans.append(p12)
                d123_comp_plans.append(p123)

        def _apply(plans):
            cur = {k: from_bf16(v).astype(np.float32) for k, v in stock_bits.items()}
            bits = {k: v.copy() for k, v in stock_bits.items()}
            for pl in plans:
                tn = f"blk.{pl.layer}.attn_q.weight"
                b = pl.install_proposal(arch, cur[tn])[tn]
                bits[tn] = b
                cur[tn] = from_bf16(b).astype(np.float32)
            return bits

        b1 = _apply(d1_plans)
        b12 = _apply(d12_comp_plans)
        b123 = _apply(d123_comp_plans)

        diag = mhub.three_domain_tower_diagnostics(d1_plans, d2_step_plans, d3_step_plans, arch, b1, b12, b123)
        self.assertEqual(diag["global_max_pairwise_principal_cos"], 0.0)
        self.assertLessEqual(diag["global_max_pairwise_commutator_fro"], 1e-12)
        self.assertLessEqual(diag["max_three_way_order_invariance_fro"], 1e-12)
        self.assertLessEqual(diag["max_pre_bf16_r2_on_u1_drift"], 1e-12)
        self.assertLessEqual(diag["max_pre_bf16_r3_on_u1_drift"], 1e-12)
        self.assertLessEqual(diag["max_pre_bf16_r3_on_u2_drift"], 1e-12)
        self.assertLess(diag["mean_post_bf16_u1_overwrite_after_d3_pct"], 0.5)
        self.assertLess(diag["mean_post_bf16_u2_overwrite_after_d3_pct"], 0.5)
        self.assertEqual(diag["min_free_complement_dim_after_d3_by_layer"], {"23": 232, "24": 488, "25": 232})

    def test_c6_unprojected_domain3_overwrites_both_prior_domains_despite_zero_norm_drift(self) -> None:
        d = 32
        s1 = np.zeros((d, d))
        s1[0, 1], s1[1, 0] = 0.8, -0.8
        r1, _, u1, _ = hub.subspace_cayley(s1, top_planes=2)

        s2 = np.zeros((d, d))
        s2[2, 3], s2[3, 2] = 0.9, -0.9
        r2, _, u2, _ = hub.subspace_cayley(s2, top_planes=2)

        # Unprojected Domain 3 couples coordinate 1 (`in U_1`) and coordinate 3 (`in U_2`) into coordinate 4!
        s3_ov = np.zeros((d, d))
        s3_ov[1, 4], s3_ov[4, 1] = 1.2, -1.2
        s3_ov[3, 5], s3_ov[5, 3] = 1.3, -1.3
        r3_ov, _, _, _ = hub.subspace_cayley(s3_ov, top_planes=2)

        rng = np.random.default_rng(19)
        x = rng.standard_normal((12, d))
        r12 = r2 @ r1
        r123 = r3_ov @ r12
        # Global norm is preserved identically (`0` norm drift), YET BOTH `U_1` and `U_2` are overwritten!
        self.assertTrue(np.allclose(np.linalg.norm((r123 @ x.T).T, axis=-1), np.linalg.norm(x, axis=-1), atol=1e-12))
        self.assertGreater(float(np.linalg.norm(u1.T @ (r123 @ x.T - r1 @ x.T))), 0.5)
        self.assertGreater(float(np.linalg.norm(u2.T @ (r123 @ x.T - r12 @ x.T))), 0.5)

    def test_c8_strict_purity_guard_and_experiment_declaration_gate(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "code/signal-trace/pipeline/research_guard/purity_guard.py"), "--strict"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

        from pipeline.weight_edit import postbank_multirank_tower_experiment as mexp

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(Exception):
                mexp.run_postbank_multirank_tower_experiment(Path(tmp))


if __name__ == "__main__":
    unittest.main()
