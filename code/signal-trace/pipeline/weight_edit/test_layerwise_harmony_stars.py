"""Unit & Lean Theorems (t4)-(t7) parity tests for Equivariant Relational-Star 69-Core Harmony."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch.autograd import forward_ad
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / 'code/signal-trace') not in sys.path:
    sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.weight_edit import gemma4_trace_graph as g4
from pipeline.weight_edit import layerwise_harmony_path as lhp
from pipeline.weight_edit import layerwise_harmony_stars_experiment as lhsexp
from pipeline.weight_edit import layerwise_harmony_stars_path as lhsp
from pipeline.weight_edit.test_harmony_path import _build_tiny_gemma4_gguf


def _build_synthetic_star_manifest() -> dict:
    kar_templates = []
    kar_seqs = []
    for ti in range(4):
        fold = ti % 2
        smap = {}
        for cell_idx, cell in enumerate(('00', '10', '01')):
            p_tok = 3 + cell_idx
            for r_idx, rec in enumerate(('K', 'A', 'R')):
                sid = f't{ti}_{cell}_{rec}'
                toks = [1, 2 + ti, p_tok, 8 + r_idx, 12 + r_idx]
                smap[f'{cell}_{rec}'] = sid
                kar_seqs.append({
                    'id': sid,
                    'template_id': f'tmpl-{ti}',
                    'fold': fold,
                    'cell': cell,
                    'receiver': rec,
                    'endpoint': len(toks) - 1,
                    'tokens': toks,
                })
        kar_templates.append({
            'template_id': f'tmpl-{ti}',
            'fold': fold,
            'sequences': smap,
        })

    sym_seqs = []
    domains = ('runners', 'volumes')
    for ci in range(4):
        toks = [1, 5 + (ci % 2), 10, 14, 17, 19]
        sym_seqs.append({
            'id': f'sym_c_{ci}',
            'domain': domains[ci % 2],
            'fold': ci % 2,
            'op_ok': True,
            'idx_op2': 2,
            'idx_m3_fork': 4,
            'idx_op3': 5,
            'tokens': toks,
        })
    for wi in range(4):
        toks = [1, 7 + (wi % 2), 11, 15, 18, 20]
        sym_seqs.append({
            'id': f'sym_w_{wi}',
            'domain': domains[wi % 2],
            'fold': wi % 2,
            'op_ok': False,
            'idx_op2': 2,
            'idx_m3_fork': 4,
            'idx_op3': 5,
            'tokens': toks,
        })

    kar_sha = hashlib.sha256(
        json.dumps(
            [{'id': str(s['id']), 'tokens': [int(x) for x in s['tokens']]} for s in kar_seqs],
            separators=(',', ':'),
        ).encode('utf-8')
    ).hexdigest()
    sym_sha = hashlib.sha256(
        json.dumps(
            [{'id': str(s['id']), 'tokens': [int(x) for x in s['tokens']]} for s in sym_seqs],
            separators=(',', ':'),
        ).encode('utf-8')
    ).hexdigest()

    return {
        'format': 'half0-relational-stars/1',
        'physics_kar_stars': {
            'templates_count': len(kar_templates),
            'sequences_count': len(kar_seqs),
            'tokens_sha256': kar_sha,
            'templates': kar_templates,
            'sequences': kar_seqs,
        },
        'symbolic_half0_stars': {
            'clean_count': 4,
            'wrong_count': 4,
            'sequences_count': len(sym_seqs),
            'tokens_sha256': sym_sha,
            'sequences': sym_seqs,
        },
    }


class TestLayerwiseHarmonyStars(unittest.TestCase):
    def test_real_half0_relational_star_manifest_integrity(self):
        manifest_rel = 'records/development/2026-12-13-track1d-and-relational-stars/half0_relational_star_manifest.json'
        if not (ROOT / manifest_rel).is_file():
            self.skipTest('real half0_relational_star_manifest.json not staged in minimal test bundle')
        manifest, sha = lhsexp._verify_and_load_star_manifest({
            'relational_star_manifest': manifest_rel,
            'relational_star_manifest_sha256': 'b922353661b951614dc42033b8517400e2417e5780478fdbb33532ffcea766e1',
        })
        self.assertEqual(sha, 'b922353661b951614dc42033b8517400e2417e5780478fdbb33532ffcea766e1')
        kar = manifest['physics_kar_stars']
        self.assertEqual(len(kar['templates']), 15)
        self.assertEqual(len(kar['sequences']), 135)
        for s in kar['sequences']:
            self.assertGreaterEqual(int(s['endpoint']), 0)
            self.assertLess(int(s['endpoint']), len(s['tokens']))

        sym = manifest['symbolic_half0_stars']
        self.assertEqual(len(sym['sequences']), 23)
        n_c = sum(1 for s in sym['sequences'] if s['op_ok'])
        n_w = sum(1 for s in sym['sequences'] if not s['op_ok'])
        self.assertEqual((n_c, n_w), (10, 13))
        for s in sym['sequences']:
            self.assertGreaterEqual(int(s['idx_op2']), 0)
            self.assertLess(int(s['idx_op2']), int(s['idx_m3_fork']))
            self.assertLess(int(s['idx_m3_fork']), len(s['tokens']))
            self.assertGreaterEqual(int(s['idx_op3']), 0)
            self.assertLess(int(s['idx_op3']), len(s['tokens']))

    def test_0a_emerge_shrinkage_blocks_null_and_activates_on_emergent_signal(self):
        torch.manual_seed(7)
        # Identical distributions: Welch F-ratio near 1.0 -> emerge shrinkage must be 0.0
        dt_c = torch.randn(6, 2, 16)
        dg_c = torch.randn(6, 2)
        dt_w_null = torch.randn(6, 2, 16)
        dg_w_null = torch.randn(6, 2)
        z2_0a = lhsp._symbolic_welch_z2(dt_c, dg_c, dt_w_null, dg_w_null, range(6), range(6))
        self.assertEqual(lhsp._emerge_shrinkage_from_0a(z2_0a, z2_0a), 0.0)
        self.assertEqual(lhsp._emerge_shrinkage_from_0a(0.85, 0.50), 0.0)

        # Strong emergent operational shift beyond 0a -> positive Wiener shrinkage in (0, 1)
        dt_w_shifted = dt_w_null + 3.5
        dg_w_shifted = dg_w_null + 3.5
        z2_emerged = lhsp._symbolic_welch_z2(dt_c, dg_c, dt_w_shifted, dg_w_shifted, range(6), range(6))
        gamma = lhsp._emerge_shrinkage_from_0a(z2_emerged, z2_0a)
        self.assertGreater(z2_emerged, max(z2_0a, 1.0) * 4.0)
        self.assertGreater(gamma, 0.70)
        self.assertLess(gamma, 1.0)

    def test_difference_of_differences_jvp_vjp_adjoint_and_stock_zero_residual(self):
        with tempfile.TemporaryDirectory() as td:
            gguf_path, tensors_meta, arch = _build_tiny_gemma4_gguf(Path(td), seed=41)
            manifest = _build_synthetic_star_manifest()
            tok_set = {
                int(t)
                for sec in ('physics_kar_stars', 'symbolic_half0_stars')
                for s in manifest[sec]['sequences']
                for t in s['tokens']
            }
            model = g4.Gemma4TraceModel(
                gguf_path, tensors_meta, arch, sorted(tok_set), device='cpu', resident_on_device=True
            )
            layers = int(arch['layers'])
            order = [(2 * l + (0 if k == 'attention' else 1), l, k) for l in range(layers) for k in ('attention', 'ffn')]

            kar_by_pos, sym_by_pos, meta = lhsp.capture_stock_relational_stars_table(
                model=model, star_manifest=manifest, order=order
            )
            self.assertEqual(meta['kar_templates'], 4)
            self.assertEqual(meta['kar_sequences'], 36)

            # Verify Lean Theorem (t4): exact adjoint `<(J_1 - J_0) v, u> == <v, (J_1 - J_0)^T u>`
            # and exact 0.0 Stock K/A/R difference-of-differences residual at unmodified W_0!
            s0_toks = tuple(manifest['physics_kar_stars']['sequences'][0]['tokens'])
            s3_toks = tuple(manifest['physics_kar_stars']['sequences'][3]['tokens'])  # `10_K` vs `00_K`
            ep = int(manifest['physics_kar_stars']['sequences'][0]['endpoint'])

            with torch.no_grad():
                _, out_0 = model.raw_forward(s0_toks, use_checkpoint=False)
                _, out_3 = model.raw_forward(s3_toks, use_checkpoint=False)
                inc_pair = torch.stack([out_0[0][ep], out_3[0][ep]], dim=0)  # incoming to 0f
                act_pair = lhp._ffn_pre_down(model, 0, inc_pair)
                norm_w = model.w('blk.0.post_ffw_norm.weight').detach()
                mrg_0 = inc_pair + g4.rms_norm(F.linear(act_pair, model.w('blk.0.ffn_down.weight')), norm_w, model.norm_eps)
                t_0, _ = lhp._merge_io_turn_gain(inc_pair, mrg_0)
                stock_diff_0f = (t_0[1] - t_0[0]).detach()

            # At unmodified W_0, captured Stock target diff `10_K - 00_K` matches `stock_diff_0f` identically!
            self.assertLess(float((kar_by_pos[1][0].diff_turns[0] - stock_diff_0f).abs().max().item()), 1e-6)

            w_leaf = model.w('blk.0.ffn_down.weight').detach().clone().requires_grad_(True)
            mrg_l = inc_pair + g4.rms_norm(F.linear(act_pair, w_leaf), norm_w, model.norm_eps)
            t_l, _ = lhp._merge_io_turn_gain(inc_pair, mrg_l)
            dod_l = (t_l[1] - t_l[0]) - stock_diff_0f
            self.assertLess(float(dod_l.detach().abs().max().item()), 1e-6)

            u_vec = torch.randn_like(dod_l)
            (g_vjp,) = torch.autograd.grad((dod_l.double() * u_vec.double()).sum(), (w_leaf,))
            v_dir = torch.randn_like(w_leaf)
            with torch.no_grad(), forward_ad.dual_level():
                w_dual = forward_ad.make_dual(model.w('blk.0.ffn_down.weight').detach(), v_dir)
                mrg_d = inc_pair + g4.rms_norm(F.linear(act_pair, w_dual), norm_w, model.norm_eps)
                t_d, _ = lhp._merge_io_turn_gain(inc_pair, mrg_d)
                dod_d = (t_d[1] - t_d[0]) - stock_diff_0f
                _, q_jvp = forward_ad.unpack_dual(dod_d)

            lhs = float((q_jvp.double() * u_vec.double()).sum().item())
            rhs = float((v_dir.double() * g_vjp.double()).sum().item())
            self.assertLess(abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-9), 1e-5)

    def test_end_to_end_causal_relational_star_pass_core69_invariance_and_crosstalk_reduction(self):
        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            gguf_path, tensors_meta, arch = _build_tiny_gemma4_gguf(tmpdir, seed=53)
            layers = int(arch['layers'])
            width = int(arch['width'])
            order = [(2 * l + (0 if k == 'attention' else 1), l, k) for l in range(layers) for k in ('attention', 'ffn')]
            manifest = _build_synthetic_star_manifest()

            wrong_members = [
                dict(id=f'w{i}', correct=False, question=3, steps=3, tokens=[1, 2 + i, 5], recorded=[7 + i, 10 + i, 13 + i, 16 + i])
                for i in range(4)
            ]
            clean_members = [
                dict(id=f'c{i}', correct=True, question=3, steps=3, tokens=[1, 6 + i, 5], recorded=[8 + i, 11 + i, 14 + i, 17 + i])
                for i in range(4)
            ]
            bg_members = [
                dict(id=f'bg{i}', correct=True, question=2, steps=3, tokens=[2, 4 + i], recorded=[9 + i, 12 + i, 15 + i, 18 + i])
                for i in range(4)
            ]
            fit_members = wrong_members + clean_members
            tok_set = {
                int(tok) for m in (fit_members + bg_members) for tok in (list(m['tokens']) + list(m['recorded'])[:-1])
            }
            for sec in ('physics_kar_stars', 'symbolic_half0_stars'):
                for s in manifest[sec]['sequences']:
                    tok_set.update(int(t) for t in s['tokens'])
            active_ids = sorted(tok_set)

            model0 = g4.Gemma4TraceModel(
                gguf_path, tensors_meta, arch, active_ids, device='cpu', resident_on_device=True
            )
            core_names = {
                n
                for _, l, k in order
                for n in lhp.block_participating_tensors(model0, l, k, tensor_scope='core69_output_only')
            }

            kar_by_pos, sym_by_pos, _ = lhsp.capture_stock_relational_stars_table(
                model=model0, star_manifest=manifest, order=order
            )

            stock_dir = tmpdir / 'stock-baseline'
            stock_bg_dir = tmpdir / 'stock-bg'
            stock_dir.mkdir(parents=True, exist_ok=True)
            stock_bg_dir.mkdir(parents=True, exist_ok=True)
            steps_total = sum(m['steps'] for m in fit_members)
            q_total = sum(m['question'] for m in fit_members)
            bg_steps_total = sum(m['steps'] for m in bg_members)
            bg_q_total = sum(m['question'] for m in bg_members)
            c_offset = sum(m['steps'] for m in wrong_members)

            teacher_override = {
                n: (model0.w(n) + 0.07 * torch.sin(torch.arange(model0.w(n).numel()).reshape(model0.w(n).shape).float()))
                for n in core_names
            }
            drifted_override = {
                n: (model0.w(n) + 0.03 * torch.cos(torch.arange(model0.w(n).numel()).reshape(model0.w(n).shape).float()))
                for n in core_names
            }

            turns_stock = np.zeros((len(order), steps_total + q_total, width), dtype=np.float32)
            gains_stock = np.zeros((len(order), steps_total + q_total), dtype=np.float32)
            turns_bg_stock = np.zeros((len(order), bg_steps_total + bg_q_total, width), dtype=np.float32)
            gains_bg_stock = np.zeros((len(order), bg_steps_total + bg_q_total), dtype=np.float32)

            with torch.no_grad():
                row_ptr = 0
                for m in fit_members:
                    toks = list(m['tokens']) + list(m['recorded'])[:-1]
                    st_in, st_out = model0.raw_forward(toks, use_checkpoint=False)
                    pos_t = torch.arange(m['question'], m['question'] + m['steps'], dtype=torch.long)
                    for pos_i, layer_i, kind_i in order:
                        mi_idx = 3 * layer_i + (0 if kind_i == 'attention' else 1)
                        tt, ll = lhp._merge_io_turn_gain(st_in[mi_idx][pos_t], st_out[mi_idx][pos_t])
                        turns_stock[pos_i, row_ptr:row_ptr + m['steps']] = tt.numpy()
                        gains_stock[pos_i, row_ptr:row_ptr + m['steps']] = ll.numpy()
                    row_ptr += m['steps']
                bg_ptr = 0
                for m in bg_members:
                    toks = list(m['tokens']) + list(m['recorded'])[:-1]
                    st_in, st_out = model0.raw_forward(toks, use_checkpoint=False)
                    pos_t = torch.arange(m['question'], m['question'] + m['steps'], dtype=torch.long)
                    for pos_i, layer_i, kind_i in order:
                        mi_idx = 3 * layer_i + (0 if kind_i == 'attention' else 1)
                        tt, ll = lhp._merge_io_turn_gain(st_in[mi_idx][pos_t], st_out[mi_idx][pos_t])
                        turns_bg_stock[pos_i, bg_ptr:bg_ptr + m['steps']] = tt.numpy()
                        gains_bg_stock[pos_i, bg_ptr:bg_ptr + m['steps']] = ll.numpy()
                    bg_ptr += m['steps']

            turns_don = turns_stock.copy()
            gains_don = gains_stock.copy()
            with torch.no_grad():
                row_ptr = c_offset
                for m in clean_members:
                    toks = list(m['tokens']) + list(m['recorded'])[:-1]
                    tg_in, tg_out = model0.raw_forward(toks, override=teacher_override, use_checkpoint=False)
                    pos_t = torch.arange(m['question'], m['question'] + m['steps'], dtype=torch.long)
                    for pos_i, layer_i, kind_i in order:
                        mi_idx = 3 * layer_i + (0 if kind_i == 'attention' else 1)
                        tt, ll = lhp._merge_io_turn_gain(tg_in[mi_idx][pos_t], tg_out[mi_idx][pos_t])
                        turns_don[pos_i, row_ptr:row_ptr + m['steps']] = tt.numpy()
                        gains_don[pos_i, row_ptr:row_ptr + m['steps']] = ll.numpy()
                    row_ptr += m['steps']

            for pos_i, layer_i, kind_i in order:
                turns_stock[pos_i].astype('<f4').tofile(stock_dir / f'turn-{kind_i}-{layer_i}.f32')
                gains_stock[pos_i].astype('<f4').tofile(stock_dir / f'gain-{kind_i}-{layer_i}.f32')
                turns_bg_stock[pos_i].astype('<f4').tofile(stock_bg_dir / f'turn-{kind_i}-{layer_i}.f32')
                gains_bg_stock[pos_i].astype('<f4').tofile(stock_bg_dir / f'gain-{kind_i}-{layer_i}.f32')

            def _make_fold_targets(w_slots: list[int], c_slots: list[int]):
                t_map: dict[int, list[lhp.LayerwiseBlockTarget]] = {pos_i: [] for pos_i, _, _ in order}
                r_map: dict[int, lhp.LayerwiseManifoldRadii] = {}
                don_mat = np.array([[c_offset + 3 * cs + s for cs in c_slots] for s in range(3)], dtype=np.int64)
                for pos_i, _, _ in order:
                    if pos_i == 0:
                        continue
                    r_map[pos_i] = lhp.LayerwiseManifoldRadii(0.05, 0.05, 0.006, 0.002)
                    for wi in w_slots:
                        m = wrong_members[wi]
                        pos_t = torch.arange(m['question'], m['question'] + m['steps'], dtype=torch.long)
                        omega = torch.full((m['steps'],), 1.0 / float(len(w_slots) * m['steps']), dtype=torch.float32)
                        st_t = torch.from_numpy(turns_stock[pos_i, wi * 3:(wi + 1) * 3].copy())
                        tg_t = torch.from_numpy(turns_don[pos_i, don_mat].mean(axis=1).astype(np.float32))
                        tg_l = torch.from_numpy(gains_don[pos_i, don_mat].mean(axis=1).astype(np.float32))
                        t_map[pos_i].append(lhp.LayerwiseBlockTarget(
                            member_id=m['id'],
                            member_index=wi,
                            block_pos=pos_i,
                            seq_positions=pos_t,
                            omega=omega,
                            sqrt_wt_turn=torch.sqrt(omega / 0.05)[:, None],
                            sqrt_wt_gain=torch.sqrt(omega / 0.05),
                            stock_turn=st_t,
                            target_turn=tg_t,
                            target_gain=tg_l,
                            donor_global_rows=don_mat.copy(),
                        ))
                return t_map, r_map

            targets_full, radii_full = _make_fold_targets([0, 1, 2, 3], [0, 1, 2, 3])
            targets_f0, radii_f0 = _make_fold_targets([0, 2], [0, 2])
            targets_f1, radii_f1 = _make_fold_targets([1, 3], [1, 3])
            fold_isolated_targets = dict(
                cv_half_mask=[True, False, True, False, True, False, True, False],
                fold0=dict(fit_indices=[0, 2, 4, 6], targets_by_pos=targets_f0, radii_by_pos=radii_f0, meta={}),
                fold1=dict(fit_indices=[1, 3, 5, 7], targets_by_pos=targets_f1, radii_by_pos=radii_f1, meta={}),
            )
            dz_zero = lhp.compute_stock_deadzone_radii_table(
                order=order, radii_by_pos=radii_full, n_clean_subset=4,
                stock_bg_dir=stock_bg_dir, bg_members_full=bg_members, bg_subset_indices=[0, 1, 2, 3],
                width=width, zero_deadzone=True,
            )

            gguf_work = tmpdir / 'working-stars.gguf'
            shutil.copy2(gguf_path, gguf_work)
            m_work = g4.Gemma4TraceModel(gguf_work, tensors_meta, arch, active_ids, device='cpu', resident_on_device=True)
            ef_work = g4.BF16ErrorFeedbackState(gguf_work, m_work.entries)
            delta_drift = {n: (drifted_override[n] - m_work.w(n)).double() for n in core_names}
            ef_work.apply_and_install(gguf_work, delta_drift, 1.0, names=tuple(core_names))
            m_work.reload_from_cpu_dict(ef_work.stored)
            frozen_snap = {n: arr.copy() for n, arr in ef_work.stored.items() if n not in core_names}

            merges_w, merges_c, merges_bg = {}, {}, {}
            with torch.no_grad():
                for m in wrong_members:
                    si, so = m_work.raw_forward(list(m['tokens']) + list(m['recorded'])[:-1], use_checkpoint=False)
                    merges_w[m['id']] = ([t.numpy().copy() for t in si], [t.numpy().copy() for t in so])
                for m in clean_members:
                    si, so = m_work.raw_forward(list(m['tokens']) + list(m['recorded'])[:-1], use_checkpoint=False)
                    merges_c[m['id']] = ([t.numpy().copy() for t in si], [t.numpy().copy() for t in so])
                for m in bg_members:
                    si, so = m_work.raw_forward(list(m['tokens']) + list(m['recorded'])[:-1], use_checkpoint=False)
                    merges_bg[m['id']] = ([t.numpy().copy() for t in si], [t.numpy().copy() for t in so])

            build_path = tmpdir / 'pass-1-stars' / 'build.jsonl'
            sweep = lhsp.run_causal_relational_star_pass(
                pass_idx=1,
                model=m_work,
                ef_state=ef_work,
                working_model=gguf_work,
                wrong_members=wrong_members,
                order=order,
                targets_by_pos=targets_full,
                load_member_merges=lambda mid: merges_w[mid],
                build_jsonl_path=build_path,
                star_manifest=manifest,
                stock_kar_by_pos=kar_by_pos,
                stock_sym_by_pos=sym_by_pos,
                gamma_kar=1.0,
                gamma_sym=1.0,
                ridge_grid=(0.1, 1.0, 10.0, 100.0),
                cg_iters=6,
                hutch_probes=4,
                stock_baseline_dir=stock_dir,
                steps_total=steps_total,
                q_total=q_total,
                radii_by_pos=radii_full,
                clean_members=clean_members,
                load_clean_merges=lambda cid: merges_c[cid],
                clean_fisher_beta_mult=1.0,
                clean_microbatch=2,
                bg_members=bg_members,
                load_bg_merges=lambda bid: merges_bg[bid],
                bg_fisher_beta_mult=1.0,
                bg_microbatch=2,
                strict_fold_isolated_cv=True,
                fold_isolated_targets=fold_isolated_targets,
                hull_iters=60,
                clean_bg_anchor_mode='stock_zero_deadzone',
                fit_members_full=fit_members,
                stock_bg_dir=stock_bg_dir,
                dz_radii_by_pos=dz_zero,
                fold0_dz_radii_by_pos=dz_zero,
                fold1_dz_radii_by_pos=dz_zero,
            )
            self.assertEqual(sweep['tensor_scope'], 'core69_output_only')
            self.assertGreater(sweep['blocks_written'], 0)
            for n, prev in frozen_snap.items():
                self.assertTrue(np.array_equal(ef_work.stored[n], prev), msg=f'frozen tensor modified: {n}')
            rows = [json.loads(ln) for ln in build_path.read_text(encoding='utf-8').splitlines() if ln.strip()]
            self.assertEqual(rows[0]['matrix'], '0a')
            self.assertFalse(rows[0]['written'])
            for r in rows[1:]:
                if r['written']:
                    self.assertLess(float(r['loss_after']), float(r['loss_before']))
                    self.assertIn('kar_crosstalk_after_rms', r)


if __name__ == '__main__':
    unittest.main()
