"""Unit tests for Phase VI-D pure-computation Same-History-Damped Multi-Rank Operational
Subspace, Exact Pythagorean 3-Domain `SO(d_h)` Tower Audit, and Shared Relational Eigenplane
Diagnostics (`postbank_samehistory_tower_hub.py`, `Theorems d1..d7`)."""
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

from pipeline.weight_edit import postbank_multirank_tower_hub as mhub
from pipeline.weight_edit import postbank_orthocomp_hub as ohub
from pipeline.weight_edit import postbank_receiver_hub as hub
from pipeline.weight_edit import postbank_samehistory_tower_hub as shub


def _sample_arch() -> hub.ArchitectureSpec:
    arch_path = ROOT / "studies/04-round-2-overlap/runs/functional-layout-original/source-records/architecture.json"
    return hub.ArchitectureSpec.from_record(json.loads(arch_path.read_text(encoding="utf-8")))


class TestPostBankSameHistoryTowerHub(unittest.TestCase):
    def test_d1_same_history_objective_rejects_overrotated_dose_admitted_by_cross_wording_variance(self) -> None:
        # Measured Phase VI-C Physics Half-0 scales:
        op_var = 37.5775526
        c_unit_loo_var = 0.8305548  # cross-wording / cross-donor Clean LOO variance
        star_ref_var = 0.0060868    # same-history / same-perturbation reference variance (~136.45x smaller)

        stock_w_op = 187.2636
        stock_star = 0.0108917
        stock_same = shub.same_history_multirank_operational_objective(
            stock_w_op, 0.0, op_var, 0.0, star_ref_var, stock_star
        )
        stock_cross = mhub.matched_natural_variance_objective(
            stock_w_op, 0.0, op_var, 0.0, c_unit_loo_var, stock_star, star_ref_var
        )
        self.assertAlmostEqual(stock_same, stock_cross, places=12)

        # Over-rotated Step-1 candidate (`R1c` `dose = 4.0`): `clean_drift_sq = 0.03954`:
        over_w_op, over_c_op, over_c_full, over_star = 70.2762, 4.10, 0.03954, 0.00720
        cross_over = mhub.matched_natural_variance_objective(
            over_w_op, over_c_op, op_var, over_c_full, c_unit_loo_var, over_star, star_ref_var
        )
        same_over = shub.same_history_multirank_operational_objective(
            over_w_op, over_c_op, op_var, over_c_full, star_ref_var, over_star
        )
        # Cross-wording falsely admits `dose = 4.0` (`cross_over < stock`), while same-history rejects it!
        self.assertLess(cross_over, stock_cross - 2.0)
        self.assertGreater(same_over, stock_same + 2.5)

        # Variance inflation audit verifies Theorem d1's exact closed-form gap identity:
        inf_aud = shub.variance_inflation_audit(over_c_full, c_unit_loo_var, star_ref_var)
        self.assertGreater(inf_aud["cross_over_same_variance_ratio"], 135.0)
        self.assertAlmostEqual(same_over - cross_over, inf_aud["under_penalization_gap"], places=12)
        self.assertLessEqual(inf_aud["closed_form_identity_abs_err"], 1e-12)

        with self.assertRaises(ValueError):
            shub.same_history_multirank_operational_objective(1.0, 0.0, 0.0, 0.1, star_ref_var)
        with self.assertRaises(ValueError):
            shub.same_history_multirank_operational_objective(1.0, 0.0, op_var, -0.01, star_ref_var)
        with self.assertRaises(ValueError):
            shub.variance_inflation_audit(0.01, 0.0, star_ref_var)

    def test_d2_multirank_op_subspace_descends_under_same_history_damping_where_rank1_stalls(self) -> None:
        # Surgical step (`clean_drift_sq = 0.0030`, matching R1's `0.003318` < P5 ceiling):
        v_op = 25.0
        v_same = 0.006
        d_same = 0.003  # penalty = 0.003 / 0.006 = +0.50

        # Rank-1 captures only 9.0 units of operational squared reduction (`-9/25 = -0.36`, net `+0.14` -> stalls!):
        obj0_r1 = shub.same_history_multirank_operational_objective(40.0, 0.0, v_op, 0.0, v_same, 0.0)
        obj1_r1 = shub.same_history_multirank_operational_objective(31.0, 0.0, v_op, d_same, v_same, 0.0)
        self.assertGreater(obj1_r1, obj0_r1)

        # Multi-rank k_op=4 captures 9.0 + 16.0 = 25.0 units (`-25/25 = -1.00`, net `-0.50` -> strict descent!):
        obj0_mr = shub.same_history_multirank_operational_objective(100.0, 0.0, v_op, 0.0, v_same, 0.0)
        obj1_mr = shub.same_history_multirank_operational_objective(75.0, 0.0, v_op, d_same, v_same, 0.0)
        self.assertAlmostEqual((obj1_mr - obj0_mr) - (obj1_r1 - obj0_r1), -16.0 / v_op, places=12)
        self.assertLess(obj1_mr, obj0_mr - 0.45)

    def test_d3_pythagorean_tower_drift_identity_holds_for_orthocomp_and_fails_for_unprojected(self) -> None:
        arch = _sample_arch()
        rng = np.random.default_rng(20261216)
        d1_plans, d2_plans, d3_perp_plans, d3_unproj_plans = [], [], [], []
        probe_q = {}

        for layer, block in arch.hub().items():
            d_h = block.d
            for head in range(block.heads):
                s1 = rng.standard_normal((d_h, d_h))
                p1 = hub.subspace_rotation_plan(arch, layer, head, 0.55 * 0.5 * (s1 - s1.T), top_planes=4)
                u1 = ohub.active_rotation_basis(p1.rotation)

                s2 = rng.standard_normal((d_h, d_h)) + 15.0 * (u1 @ rng.standard_normal((u1.shape[1], d_h)))
                p2 = ohub.orthocomp_rotation_plan(arch, layer, head, 1.2 * 0.5 * (s2 - s2.T), u1, top_planes=4)
                u2 = ohub.active_rotation_basis(p2.rotation)

                u12 = mhub.merge_orthogonal_locked_bases([u1, u2], d_h)
                s3 = rng.standard_normal((d_h, d_h)) + 20.0 * (u12 @ rng.standard_normal((u12.shape[1], d_h)))
                skew3 = 1.4 * 0.5 * (s3 - s3.T)
                p3_perp = ohub.orthocomp_rotation_plan(arch, layer, head, skew3, u12, top_planes=4)
                p3_unproj = hub.subspace_rotation_plan(arch, layer, head, skew3, top_planes=4)

                d1_plans.append(p1)
                d2_plans.append(p2)
                d3_perp_plans.append(p3_perp)
                d3_unproj_plans.append(p3_unproj)
                probe_q[(layer, head)] = rng.standard_normal((6, d_h))

        aud_perp = shub.pythagorean_tower_drift_audit(d1_plans, d2_plans, d3_perp_plans, arch, probe_q)
        self.assertLessEqual(aud_perp["max_linearization_cross_term_fro"], 1e-12)
        self.assertLessEqual(aud_perp["max_pythagorean_fro_sq_abs_err"], 1e-11)
        self.assertLessEqual(aud_perp["max_probe_query_pythagorean_rel_err"], 1e-12)
        self.assertGreaterEqual(aud_perp["tower_fro_sq_total"], aud_perp["d1_fro_sq_total"])

        aud_unproj = shub.pythagorean_tower_drift_audit(d1_plans, d2_plans, d3_unproj_plans, arch, probe_q)
        self.assertGreater(aud_unproj["max_linearization_cross_term_fro"], 0.1)

    def test_d4_d5_shared_relational_eigenplane_audit_and_kar_role_nullspace(self) -> None:
        arch = _sample_arch()
        rng = np.random.default_rng(91)
        phys_p, sym_p, dna_p, dna_kar_p = [], [], [], []

        for layer, block in arch.hub().items():
            d_h = block.d
            for head in range(block.heads):
                # Shared relational plane (0, 1) between Physics and DNA (`cos ~ 1`), plus role-leak axis `e_2`:
                k_role = np.zeros((d_h, 1))
                k_role[2, 0] = 1.0
                s_phys = np.zeros((d_h, d_h))
                s_phys[0, 1], s_phys[1, 0] = 0.8, -0.8
                p_ph = hub.subspace_rotation_plan(arch, layer, head, s_phys, top_planes=1)

                # Raw DNA shares `(0, 1)` AND leaks onto `k_role = e_2`:
                s_dna = s_phys.copy()
                s_dna[0, 2], s_dna[2, 0] = 0.5, -0.5
                p_dn = hub.subspace_rotation_plan(arch, layer, head, s_dna, top_planes=2)

                # KAR-projected DNA annihilates `k_role` while preserving shared `(0, 1)` plane (`Theorem d5`):
                p_dk = ohub.orthocomp_rotation_plan(arch, layer, head, s_dna, k_role, top_planes=2)
                self.assertLessEqual(float(np.linalg.norm(p_dk.rotation @ k_role - k_role)), 1e-12)

                s_sym = rng.standard_normal((d_h, d_h))
                u1 = ohub.active_rotation_basis(p_ph.rotation)
                p_sy = ohub.orthocomp_rotation_plan(arch, layer, head, 0.5 * (s_sym - s_sym.T), u1, top_planes=1)

                phys_p.append(p_ph)
                sym_p.append(p_sy)
                dna_p.append(p_dn)
                dna_kar_p.append(p_dk)

        rel_aud = shub.shared_relational_eigenplane_audit(phys_p, sym_p, dna_p, dna_kar_p, arch)
        self.assertAlmostEqual(rel_aud["phys_vs_dna"]["global_max_principal_cos"], 1.0, places=6)
        self.assertAlmostEqual(rel_aud["phys_vs_dna_kar"]["global_max_principal_cos"], 1.0, places=6)
        self.assertEqual(rel_aud["sym_vs_dna_kar"]["global_max_principal_cos"], 0.0)

    def test_d8_strict_purity_guard_and_phase6d_declaration_gate(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "code/signal-trace/pipeline/research_guard/purity_guard.py"), "--strict"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

        from pipeline.weight_edit import postbank_samehistory_tower_experiment as sexp

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(Exception):
                sexp.run_postbank_samehistory_tower_experiment(Path(tmp))


if __name__ == "__main__":
    unittest.main()
