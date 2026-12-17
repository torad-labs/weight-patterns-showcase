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

    def test_lowrank_subspace_cayley_fixes_unobserved_complement_and_commutes_with_isotropic_norm(self):
        rng = np.random.default_rng(7)
        u_basis,_ = np.linalg.qr(rng.standard_normal((256,6)))
        s4 = np.zeros((4,4))
        s4[0,1],s4[1,0] = .6,-.6
        s4[2,3],s4[3,2] = -.25,.25
        # Add a 3rd tiny plane to verify top_planes=2 truncates cleanly to active_rank=4
        s6 = np.zeros((6,6))
        s6[:4,:4] = s4
        s6[4,5],s6[5,4] = .05,-.05
        skew = u_basis @ s6 @ u_basis.T
        plan = hub.subspace_rotation_plan(self.arch,23,2,skew,top_planes=2)
        self.assertEqual((plan.rank,plan.active_rank,plan.complement_action),(256,4,"identity"))
        # Unobserved orthogonal complement `u_basis[:, 4:]` and all remaining 252 dimensions are fixed identically!
        comp = np.eye(256) - u_basis[:,:4] @ u_basis[:,:4].T
        np.testing.assert_allclose((plan.rotation - np.eye(256)) @ comp,0.0,atol=1e-12)
        # Under Gemma 4 E2B's isotropic scalar `attn_q_norm.weight` (`0.9921875 * 1`), `rms_gain` commutator is 0!
        x = rng.standard_normal((5,256)).astype(np.float64)
        iso_gain = np.full(256,0.9921875,dtype=np.float64)
        ang = rng.uniform(-.4,.4,size=128)
        comm = hub.commutators(plan.rotation,x,iso_gain,self.arch.norm_eps,np.cos(ang),np.sin(ang))
        self.assertLess(comm["rms_gain"],1e-12)
        self.assertGreater(comm["rope"],0.0)

    def test_rope_planar_cayley_commutes_with_both_isotropic_norm_and_rope(self):
        rng = np.random.default_rng(11)
        angles = np.zeros(256,dtype=np.float64)
        angles[[0,5,17,99]] = [0.4,-0.35,0.2,-0.5]
        plan = hub.planar_rotation_plan(self.arch,24,5,angles)
        self.assertEqual((plan.rank,plan.active_rank,plan.complement_action),(512,8,"identity"))
        x = rng.standard_normal((4,512)).astype(np.float64)
        iso_gain = np.full(512,1.0234375,dtype=np.float64)
        pos_ang = rng.uniform(-.8,.8,size=256)
        comm = hub.commutators(plan.rotation,x,iso_gain,self.arch.norm_eps,np.cos(pos_ang),np.sin(pos_ang))
        self.assertLess(comm["rms_gain"],1e-12)
        self.assertLess(comm["rope"],1e-12)

    def test_bivector_and_planar_gram_held_observations_cannot_change_fit_and_first_order_matches(self):
        rng = np.random.default_rng(19)
        q = rng.standard_normal((9,6))
        g = rng.standard_normal((9,6))
        c = np.zeros((6,9))
        c[:3,:3] = np.eye(3)
        for i in range(3):
            c[3+i,3+2*i:5+2*i] = [1,-1]
        y = np.array([.4,-.3,.25,.1,-.15,.2])
        train = [0,1,3,4]
        a_biv = hub.fit_bivector_cayley_gram({"H":(g,q)},c,[0]*3+[1]*3,y,train,.1,top_planes=2)
        a_pln = hub.fit_rope_planar_gram({"H":(g,q)},c,[0]*3+[1]*3,y,train,.1)
        # First-order linearized response `2 <g, A q>` matches `prediction` on all unperturbed rows!
        lin_biv = c @ np.sum(g*(q @ (2.0*a_biv["skew"]["H"]).T),axis=1)
        np.testing.assert_allclose(lin_biv,a_biv["prediction"],atol=1e-12)
        ang = a_pln["angles"]["H"]
        dq_pln = np.hstack([-2.0*ang[None,:]*q[:,3:], 2.0*ang[None,:]*q[:,:3]])
        lin_pln = c @ np.sum(g*dq_pln,axis=1)
        np.testing.assert_allclose(lin_pln,a_pln["prediction"],atol=1e-12)
        # Perturb held-out rows massively — training fit, scales, and rotations must be bit-identical!
        q2,g2,y2 = q.copy(),g.copy(),y.copy()
        q2[[2,7,8]] *= 250.0
        g2[[2,7,8]] -= 99.0
        y2[[2,5]] += 500.0
        b_biv = hub.fit_bivector_cayley_gram({"H":(g2,q2)},c,[0]*3+[1]*3,y2,train,.1,top_planes=2)
        b_pln = hub.fit_rope_planar_gram({"H":(g2,q2)},c,[0]*3+[1]*3,y2,train,.1)
        self.assertEqual(a_biv["scales"],b_biv["scales"])
        self.assertEqual(a_pln["scales"],b_pln["scales"])
        np.testing.assert_allclose(a_biv["rotation"]["H"],b_biv["rotation"]["H"],atol=1e-15)
        np.testing.assert_allclose(a_pln["rotation"]["H"],b_pln["rotation"]["H"],atol=1e-15)

    def test_orthogonal_domain_composition_and_wrong_head_null(self):
        s_phys = np.zeros((256,256))
        s_phys[0,1],s_phys[1,0] = .5,-.5
        s_sym = np.zeros((256,256))
        s_sym[2,3],s_sym[3,2] = -.4,.4
        p1 = hub.subspace_rotation_plan(self.arch,25,0,s_phys,top_planes=1)
        p2 = hub.subspace_rotation_plan(self.arch,25,0,s_sym,top_planes=1)
        p12 = hub.compose_rotation_plans(p2,p1,self.arch)
        p21 = hub.compose_rotation_plans(p1,p2,self.arch)
        np.testing.assert_allclose(p12.rotation,p21.rotation,atol=1e-14)
        self.assertEqual(p12.active_rank,4)
        nulls = hub.wrong_head_null_plans([p12],self.arch,shift=1)
        self.assertEqual(nulls[0].head,1)
        np.testing.assert_array_equal(nulls[0].rotation,p12.rotation)
        with self.assertRaises(ValueError):
            hub.wrong_head_null_plans([p12],self.arch,shift=8)

    def test_balanced_disjoint_symbolic_submanifest_passes_two_fold_split(self):
        root = Path(__file__).resolve().parents[4]
        folder = root/"records/development/2026-12-14-second-domain-symbolic-postbank"
        rows = json.loads((folder/"symbolic_half0_fit_manifest.json").read_text())["half0_records"]
        f0_sq = {"dd3-run-h0-g1","dd3-vol-h0-g1","dd3-ves-h0-g2"}
        f1_sq = {"dd3-run-h0-g2","dd3-vol-h0-g2","dd3-ves-h0-g1"}
        sub = [
            r for r in rows
            if r["scores"]["ended"] and int(r["t_m3_fork"]) >= 0
            and int(r["events"]["op2"]) >= 0 and int(r["events"]["op4"]) >= 0
            and ((r["square_id"] in f0_sq and r["template"] in {"b1y","b1n"})
                 or (r["square_id"] in f1_sq and r["template"] in {"b2y","b2n"}))
        ]
        self.assertEqual(len(sub),12)
        folds = list(hub.split_grouped_families([r["template"] for r in sub],[r["square_id"] for r in sub],n_folds=2))
        self.assertEqual([len(tr) for tr,_ in folds],[6,6])

    def test_native_entrypoints_cannot_skip_declaration_check(self):
        from unittest.mock import patch
        from pipeline.weight_edit import harmony_experiment as h
        from pipeline.weight_edit import layerwise_harmony_experiment as l
        from pipeline.weight_edit import layerwise_harmony_stars_experiment as s
        from pipeline.weight_edit import postbank_rotational_experiment as p
        for module, entry in ((h,h.run_harmony_experiment),(l,l.run_layerwise_harmony_experiment),
                              (s,s.run_layerwise_harmony_stars_experiment),
                              (p,p.run_postbank_rotational_experiment)):
            with patch.object(module,"check_native_run",side_effect=ValueError("verification failed")) as verify:
                with self.assertRaisesRegex(ValueError,"verification failed"):
                    entry(Path("undeclared"))
                verify.assert_called_once()
                with self.assertRaises(TypeError):
                    entry(Path("undeclared"),skip_verify=True)

    def test_classify_iterative_stop_rejects_nonbooleans_and_nonfinite_and_reaches_stale2(self):
        # Round-4 strict boolean/numeric type guards:
        for bad_kwargs in (
            dict(control=False,closer=True,resolved=True,improved_over_initial=True,improved_over_best=True,changed=10,stale=0),
            dict(control=float("nan"),closer=True,resolved=True,improved_over_initial=True,improved_over_best=True,changed=10,stale=0),
            dict(control=0.0,closer=1,resolved=True,improved_over_initial=True,improved_over_best=True,changed=10,stale=0),
            dict(control=0.0,closer=float("nan"),resolved=True,improved_over_initial=True,improved_over_best=True,changed=10,stale=0),
            dict(control=0.0,closer=True,resolved=True,improved_over_initial=True,improved_over_best=True,changed=True,stale=0),
            dict(control=0.0,closer=True,resolved=True,improved_over_initial=True,improved_over_best=False,changed=10,stale=True),
        ):
            with self.assertRaises(ValueError):
                hub.classify_iterative_stop(**bad_kwargs)
        # Non-improving excursion with changed > 0 continues at stale=1 and halts at stale=2:
        self.assertEqual(
            hub.classify_iterative_stop(
                control=0.0,closer=True,resolved=False,improved_over_initial=True,improved_over_best=False,changed=120,stale=1,
            ),
            "continuing_toward_correct_trace",
        )
        self.assertEqual(
            hub.classify_iterative_stop(
                control=0.0,closer=True,resolved=False,improved_over_initial=True,improved_over_best=False,changed=120,stale=2,
            ),
            "wrong_trace_stopped_getting_closer_to_correct_trace",
        )
        # True 0-bit BF16 quantization fixed point halts as fixed point:
        self.assertEqual(
            hub.classify_iterative_stop(
                control=0.0,closer=True,resolved=False,improved_over_initial=True,improved_over_best=False,changed=0,stale=1,
            ),
            "weights_reached_fixed_point_toward_correct_trace",
        )

    def test_recorder_contract_and_gguf_scale34_and_isotropy(self):
        import re
        import tempfile
        from pipeline.observability.recorder import FORMAT as OBS_FORMAT, Recorder
        from pipeline.paths import ORIGINAL_MODEL
        from pipeline.weight_edit import io_influence_experiment as exp
        from pipeline.weight_edit import postbank_rotational_experiment as pre

        # 1. Verify Recorder span/metric/close events match wp_trace_export schema without mlflow runtime dependency:
        metric_re = re.compile(r"^(native|solver|proposal|reference|ops|system)\.[A-Za-z0-9_.-]+$")
        allowed_events = {"session_start","span_start","span_end","metric","session_end"}
        with tempfile.TemporaryDirectory() as td:
            ev_path = Path(td)/"events.jsonl"
            rec = Recorder(ev_path,attributes={"run.name":"test-rot","method.hub_layers":"23,24,25","method.top_planes":4})
            with rec.context(training_step=1,arm="R1"), rec.span("solver.postbank_step",attributes={"arm":"R1","domain":"physics"}) as out:
                out["stop_state"] = "continuing_toward_correct_trace"
                rec.metric("native.joint_obj",0.125,step=1,attributes={"arm":"R1"})
                rec.metric("solver.cv_mse",0.042,step=1,attributes={"arm":"R1"})
                rec.metric("proposal.changed_bf16_entries",1024,step=1,attributes={"arm":"R1"})
            rec.metric("ops.elapsed_seconds",1.5,step=0)
            rec.close("FINISHED")
            parsed = [json.loads(ln) for ln in ev_path.read_text(encoding="utf-8").strip().splitlines()]
            self.assertGreaterEqual(len(parsed),8)
            for row in parsed:
                self.assertEqual(row["format"],OBS_FORMAT)
                self.assertIn(row["event"],allowed_events)
                if row["event"] == "metric":
                    self.assertRegex(row["name"],metric_re)
            self.assertEqual(parsed[0]["attributes"]["method.hub_layers"],"23,24,25")
            self.assertEqual(parsed[-1]["event"],"session_end")
            self.assertEqual(parsed[-1]["status"],"FINISHED")

        # 2. Verify GGUF `blk.34.layer_output_scale.weight` (`0.1669921875`, NOT `1.0`) and isotropic `attn_q_norm`:
        if ORIGINAL_MODEL.is_file() and exp.TENSORS.is_file():
            tmeta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
            s34 = float(pre._read_f32_1d_gguf(ORIGINAL_MODEL,tmeta,"blk.34.layer_output_scale.weight")[0])
            self.assertAlmostEqual(s34,0.1669921875,places=7)
            for l,expected_gain in ((23,0.9921875),(24,1.0234375),(25,0.9921875)):
                qn = pre._read_f32_1d_gguf(ORIGINAL_MODEL,tmeta,f"blk.{l}.attn_q_norm.weight")
                self.assertEqual(float(np.max(qn)-np.min(qn)),0.0)
                self.assertAlmostEqual(float(qn[0]),expected_gain,places=7)
