import json
from pathlib import Path
import unittest

import numpy as np

from pipeline.weight_edit import postbank_receiver_hub as hub


class Gate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[4]
        record = root / "studies/04-round-2-overlap/runs/functional-layout-original/source-records/architecture.json"
        cls.arch = hub.ArchitectureSpec.from_record(json.loads(record.read_text()))

    def test_architecture_and_orientation(self):
        self.assertEqual([(a.d,a.bank) for a in self.arch.hub().values()],[(256,13),(512,14),(256,13)])
        with self.assertRaises(ValueError):
            hub.check_so(np.diag([1.,-1.]),2)
        with self.assertRaises(ValueError):
            hub.procrustes(self.arch,24,1,np.eye(256),np.eye(256))
        x = np.eye(256)[:15]
        fit = hub.procrustes(self.arch,23,0,x,x)
        self.assertEqual(fit.rank,15)
        with self.assertRaises(ValueError):
            fit.install_proposal(self.arch,np.zeros((2048,1536)))
        x = np.eye(512)
        plan = hub.procrustes(self.arch,24,3,x,x)
        copy = plan.install_proposal(self.arch,np.ones((4096,1536),np.float32))
        self.assertTrue((copy["blk.24.attn_q.weight"] == 0x3f80).all())

    def test_rotation_preserves_outside_head_bits(self):
        plan = hub.RotationPlan(23,1,256,np.eye(256))
        weight = np.ones((2048,1536),np.float32)
        weight[0,0] = 1.001
        with self.assertRaisesRegex(ValueError,"BF16 source"):
            plan.install_proposal(self.arch,weight)
        weight[0,0] = weight[-1,-1] = -0.
        original = hub.to_bf16(weight)
        rotation = hub.RotationPlan(23,1,256,-np.eye(256))
        bits, = rotation.install_proposal(self.arch,weight).values()
        self.assertEqual(bits.dtype,np.uint16)
        np.testing.assert_array_equal(bits[:256],original[:256])
        np.testing.assert_array_equal(bits[512:],original[512:])
        self.assertTrue(np.all(bits[256:512] != original[256:512]))

    def test_symmetric_indefinite_covariance_is_not_a_gram(self):
        eye = np.eye(2)
        with self.assertRaisesRegex(ValueError,"indefinite"):
            hub.regularized_action(eye,eye,eye,[[1.,2.],[2.,1.]],.2,1.,"zero")

    def test_identical_class_means_with_positive_variance(self):
        with self.assertRaisesRegex(ValueError,"unidentified"):
            hub.balanced_fit([[-1.],[1.],[-2.],[2.]],[1,1,-1,-1],np.arange(4))

    def test_real_symbolic_fitting_manifest_is_one_component(self):
        root = Path(__file__).resolve().parents[4]
        folder = root/"records/development/2026-12-14-second-domain-symbolic-postbank"
        rows = json.loads((folder/"symbolic_half0_fit_manifest.json").read_text())["half0_records"]
        usable = [r for r in rows if r["scores"]["ended"] and int(r["t_m3_fork"]) >= 0
                  and int(r["events"]["op2"]) >= 0 and int(r["events"]["op4"]) >= 0]
        templates = [r["template"] for r in usable]
        squares = [r["square_id"] for r in usable]
        self.assertEqual((len(usable),len(set(squares)),len(set(templates))),(23,6,4))
        full = {(s,t) for s in squares for t in templates}
        self.assertEqual(full-set(zip(squares,templates)),{("dd3-ves-h0-g2","b2y")})
        with self.assertRaisesRegex(ValueError,"no disjoint partition"):
            list(hub.split_grouped_families(templates,squares,n_folds=2))

    def test_commutators(self):
        gen = np.zeros((4,4))
        gen[0,1],gen[1,0] = .3,-.3
        r = hub.cayley(gen)
        x = np.array([[.671,.281,.2,.8]])
        args = (x,np.arange(1.,5.),self.arch.norm_eps,np.array([0.,1.]),np.array([1.,0.]))
        self.assertTrue(all(v > 0 for v in hub.commutators(r,*args).values()))
        np.testing.assert_allclose(hub.cayley(-gen) @ r,np.eye(4),atol=1e-12)
        self.assertTrue(all(v == 0 for v in hub.commutators(np.eye(4),*args).values()))

    def test_grouping_and_no_leak(self):
        templates = [0,0,1,2,2,3]
        squares = [0,1,1,2,3,3]
        for train,test in hub.grouped_folds(templates,squares):
            for v in (templates,squares):
                self.assertFalse(set(np.array(v)[train]) & set(np.array(v)[test]))
            x = np.array([[3.],[1.],[1.]]*2)
            args = ([1,-1,-1]*2,train)
            center,axis,gram,scale = hub.balanced_fit(x,*args)
            x[test] += 5000
            self.assertEqual((center.item(),axis.item(),gram.item(),scale),(2,1,1,1))
            self.assertEqual(hub.balanced_fit(x,*args)[3],scale)
        with self.assertRaises(ValueError):
            list(hub.grouped_folds([1,1],[2,3]))

    def test_retain_residual_and_bf16(self):
        p,x = np.eye(2),np.array([[1.,0.]])
        args = (p,p,x,p,.2,1.)
        zero,retain = (hub.regularized_action(*args,m) for m in ("zero","retain"))
        np.testing.assert_allclose(retain["delta"]-zero["delta"],np.diag([.1/1.6,.1/.6]))
        np.testing.assert_allclose(zero["delta"],np.diag([1/1.6,0.]))
        self.assertGreater(retain["rounding"],0)
        self.assertEqual(retain["pre"],retain["post"])  # first coordinate exactly representable
        inexact = hub.regularized_action(p,p,x,p,.17,1.,"retain")
        self.assertNotEqual(inexact["pre"],inexact["post"])
        self.assertEqual(zero["changed"],1)

    def test_all_prefix_bits(self):
        keys = [i.to_bytes(2,"little") for i in range(135)]
        def read(k, change=None):
            return {name:np.array([change if name == "13v" and k == keys[-1] and change is not None else 0.])
                    for name in ("13k","13v","14k","14v","0a")}
        pos = lambda k: read(k,1.)
        audit = hub.audit_installed(keys,read,lambda k:read(k,-0.),pos)
        self.assertFalse(audit["ok"])
        self.assertEqual(audit["fields"]["13v"],dict(bits=1,max_abs=0.))
        self.assertTrue(hub.audit_installed(keys,read,read,pos)["ok"])
        with self.assertRaises(ValueError):
            hub.audit_installed(keys,read,read,read)
        with self.assertRaises(ValueError):
            hub.audit_installed(keys,read,lambda k:read(k,np.nan),pos)

    def test_terminal_states(self):
        def stop(**kwargs):
            args = dict(closer=True, resolved=False, improved_over_initial=True, improved_over_best=False, changed=1, stale=1, control=0)
            return hub.classify_iterative_stop(**(args|kwargs))
        self.assertEqual(stop(exhausted=True),"step_budget_exhausted")
        self.assertEqual(stop(resolved=True,exhausted=True),"wrong_trace_approximated_correct_trace")
        self.assertIn("fixed_point",stop(changed=0))
        self.assertIn("stopped_getting",stop(stale=2,improved_over_initial=False))
        self.assertIn("continuing",stop())
        with self.assertRaises(ValueError):
            stop(control=1e-16)

    def test_initial_improvement_is_not_a_new_best(self):
        args = dict(control=0, closer=True, improved_over_initial=True, changed=1, stale=2)
        stop = hub.classify_iterative_stop
        self.assertIn("approximated",stop(**args,resolved=True,improved_over_best=False))
        self.assertIn("stopped_getting",stop(**args,resolved=False,improved_over_best=False))
        self.assertIn("continuing",stop(**args,resolved=False,improved_over_best=True))

    def test_task_gram_held_observations_cannot_change_fit(self):
        x = np.arange(18,dtype=float).reshape(9,2)+1
        g = np.eye(9)
        c = np.zeros((6,9))
        c[:3,:3] = np.eye(3)
        for i in range(3):
            c[3+i,3+2*i:5+2*i] = [1,-1]
        y = np.arange(6.)
        def fit():
            return hub.fit_task_gram({"Q":(g,x)},c,[0]*3+[1]*3,y,[0,1,3,4],.1)
        a = fit()
        x[[2,7,8]] *= 100
        y[[2,5]] += 100
        b = fit()
        self.assertEqual(a["scales"],b["scales"])
        np.testing.assert_allclose(a["delta"]["Q"],b["delta"]["Q"])
        np.testing.assert_allclose(c @ ((g @ b["delta"]["Q"])*x).sum(1),b["prediction"])
        c[5,0] = 1
        with self.assertRaises(ValueError):
            fit()

    def test_installed_spectrum_and_orientation(self):
        x = np.eye(256)
        x[0,0] = -1
        plan = hub.procrustes(self.arch,23,1,np.eye(256),x)
        w = np.zeros((2048,1536),np.float32)
        w[256:512,:256] = x
        stats = hub.rotation_diagnostics(plan,self.arch,w)
        self.assertAlmostEqual(stats["determinant"],1)
        self.assertEqual(stats["spectrum_drift"],0)
        self.assertEqual(stats["reverse_changed"],0)

    def test_native_entrypoints_cannot_skip_declaration_check(self):
        from unittest.mock import patch
        from pipeline.weight_edit import harmony_experiment as h
        from pipeline.weight_edit import layerwise_harmony_experiment as l
        from pipeline.weight_edit import layerwise_harmony_stars_experiment as s
        for module, entry in ((h,h.run_harmony_experiment),(l,l.run_layerwise_harmony_experiment),
                              (s,s.run_layerwise_harmony_stars_experiment)):
            with patch.object(module,"check_native_run",side_effect=ValueError("verification failed")) as verify:
                with self.assertRaisesRegex(ValueError,"verification failed"):
                    entry(Path("undeclared"))
                verify.assert_called_once()
                with self.assertRaises(TypeError):
                    entry(Path("undeclared"),skip_verify=True)
