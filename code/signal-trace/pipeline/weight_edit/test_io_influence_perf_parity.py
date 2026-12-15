"""Qualification & bit-exact parity tests for Rank 1-4 solver and stream-reader speedups.

Verifies Reviewer's performance-audit qualification contract (`records/development/2026-11-29-solver-performance-audit/README.md`):
  - Rank 1 (`StreamRows` + `passed`): uint32 bit-identical extraction across 1D/2D/3D shapes,
    all axes (0, 1, 2), shuffled/noncontiguous positions, split records, within-record and
    cross-record duplicate/conflicting rows (signed zeros, subnormals, infinities, NaN payloads),
    bounds/truncation/negative-index errors, `passed()` error cleanup, and mmap lifetime safety.
  - Rank 4 (`_read_turn_prefix`): uint32 bit-identical prefix loading with full-file size validation.
  - Rank 2 & Rank 3 (`closed_with_denom`, grouped scalar syncs, `live_cache`, `zero_state`,
    `solve_matrix_bf16`): 0-ULP bit-identity between cached and uncached paths (including `-0.0`
    and `> FLT_MAX` ridge guards and rejected warm starts), non-vacuous Mode A/B1/B2/C FP32 solver
    vs pure FP64 autograd gradient (< 5e-7) & JVP (< 1e-7) plus FP64-on-merge objective (<= 1e-8),
    and end-to-end `solve_matrix_bf16` coverage (A, A+bg, B1, B2, C, C+bg, 0a control, zero-support,
    rejected CV, determinism, and exact column-major BF16 GGUF bytes).
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from pipeline.acquisition.export_stream_traces import StreamRows
from pipeline.weight_edit import io_influence_experiment as exp
from pipeline.weight_edit import io_influence_ops as ops
from pipeline.weight_edit import io_influence_path as core
from pipeline.weight_edit.a2 import from_bf16, to_bf16


def _write_synthetic_stream(
    root: Path,
    specs: list[tuple[str, tuple[int, ...], int, list[int], np.ndarray]],
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    recs = []
    for label, shape, axis, positions, bits_u4 in specs:
        bits = np.asarray(bits_u4, dtype='<u4').ravel()
        assert bits.size == int(np.prod(shape))
        off = len(buf)
        buf.extend(bits.tobytes())
        recs.append(dict(
            label=label,
            shape=list(shape),
            token_axis=axis,
            positions=list(positions),
            offset_bytes=off,
            values=int(bits.size),
            native_type='f32',
            operation='TEST',
            source_names=[],
        ))
    (root / 'stream.f32').write_bytes(buf)
    (root / 'stream.jsonl').write_text('\n'.join(json.dumps(r) for r in recs) + '\n')


def _naive_reference_rows(source: Path, label: str, positions: list[int]) -> np.ndarray:
    data = np.memmap(source / 'stream.f32', dtype='<f4', mode='r')
    rows = {}
    for line in (source / 'stream.jsonl').read_text().splitlines():
        r = json.loads(line)
        if r['label'] != label or r['values'] == 0:
            continue
        for idx, p in enumerate(r['positions']):
            rows[p] = (r['offset_bytes'] // 4, r['values'], tuple(r['shape']), r['token_axis'], idx)
    out = []
    for p in positions:
        o, c, sh, ax, idx = rows[p]
        t = data[o:o + c].reshape(sh, order='F')
        out.append(np.take(t, idx, axis=ax).ravel(order='F'))
    res = np.stack(out)
    data._mmap.close()
    return res


class TestRank1StreamReaderParity(unittest.TestCase):
    def test_block_reader_uint32_exact_across_1d_2d_3d_axes_shuffled_splits_and_special_bits(self) -> None:
        rng = np.random.default_rng(77)
        special = np.array(
            [0x00000000, 0x80000000, 0x00000001, 0x007fffff, 0x7f800000, 0xff800000, 0x7fc00001, 0x7f800001],
            dtype='<u4',
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b1 = rng.integers(0, 2**32, size=64 * 40, dtype='<u4')
            b1[:len(special)] = special
            b2a = rng.integers(0, 2**32, size=64 * 20, dtype='<u4')
            b2b = rng.integers(0, 2**32, size=64 * 20, dtype='<u4')
            b3 = rng.integers(0, 2**32, size=8 * 16 * 12, dtype='<u4')
            b3[:len(special)] = special
            b4 = rng.integers(0, 2**32, size=14 * 6 * 8, dtype='<u4')
            b4[:len(special)] = special
            b5 = rng.integers(0, 2**32, size=6 * 8 * 12, dtype='<u4')
            b5[:len(special)] = special
            b1d = rng.integers(0, 2**32, size=15, dtype='<u4')
            b1d[:len(special)] = special
            # Within-record duplicate identical position (pos 3 repeated at row 4)
            b_inrec = rng.integers(0, 2**32, size=16 * 5, dtype='<u4').reshape((16, 5), order='F')
            b_inrec[:, 4] = b_inrec[:, 3]
            # Cross-record duplicate identical row for label_a position 5
            dup_col5 = b1.reshape((64, 40), order='F')[:, 5].copy()
            specs = [
                ('label_a', (64, 40), 1, list(range(40)), b1),
                ('label_a', (64, 1), 1, [5], dup_col5),
                ('label_split', (64, 20), 1, list(range(0, 40, 2)), b2a),
                ('label_split', (64, 20), 1, list(range(1, 40, 2)), b2b),
                ('label_ax1_3d', (8, 16, 12), 1, list(reversed(range(16))), b3),
                ('label_ax0_3d', (14, 6, 8), 0, [7, 2, 13, 0, 5, 1, 9, 3, 12, 4, 8, 6, 10, 11], b4),
                ('label_ax2_3d', (6, 8, 12), 2, [11, 0, 5, 3, 9, 1, 7, 2, 10, 4, 8, 6], b5),
                ('label_1d', (15,), 0, list(reversed(range(15))), b1d),
                ('label_inrec_dup', (16, 5), 1, [0, 1, 2, 3, 3], b_inrec.ravel(order='F')),
            ]
            _write_synthetic_stream(root, specs)

            for label, pos_list in (
                ('label_a', list(range(40))),
                ('label_split', list(range(40))),
                ('label_ax1_3d', list(range(16))),
                ('label_ax0_3d', list(range(14))),
                ('label_ax2_3d', list(range(12))),
                ('label_1d', list(range(15))),
                ('label_inrec_dup', [0, 1, 2, 3]),
            ):
                ref = _naive_reference_rows(root, label, pos_list)
                q = len(pos_list) // 3
                dst = list(range(len(pos_list) - q, len(pos_list))) + list(range(0, len(pos_list) - q))
                expected = np.concatenate([ref[q:], ref[:q]], axis=0)

                sr = StreamRows(root, set(pos_list))
                out = np.empty((len(pos_list), sr.metadata[label]['width']), dtype='<f4', order='C')
                sr.copy_positions_into(label, pos_list, out, dst)
                owned_v0 = sr.values(label, pos_list[0])
                sr.close()

                self.assertTrue(out.flags.c_contiguous)
                self.assertTrue(np.array_equal(out.view('<u4'), expected.view('<u4')), f'mismatch on {label}')
                self.assertTrue(np.array_equal(owned_v0.view('<u4'), ref[0].view('<u4')))

    def test_block_reader_error_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. Cross-record conflicting duplicate differing ONLY by signed zero (+0.0 vs -0.0)
            d_conf = Path(td) / 'conflict'
            z_pos = np.zeros(16, dtype='<u4')
            z_neg = np.zeros(16, dtype='<u4')
            z_neg[0] = 0x80000000
            _write_synthetic_stream(d_conf, [
                ('lbl', (16, 1), 1, [0], z_pos),
                ('lbl', (16, 1), 1, [0], z_neg),
            ])
            with self.assertRaisesRegex(ValueError, 'Conflicting native rows'):
                StreamRows(d_conf, {0})

            # 2. Within-record conflicting duplicate differing ONLY by NaN payload (0x7fc00001 vs 0x7fc00002)
            d_nan = Path(td) / 'conflict_nan'
            nan_cols = np.zeros((16, 2), dtype='<u4', order='F')
            nan_cols[0, 0] = 0x7fc00001
            nan_cols[0, 1] = 0x7fc00002
            _write_synthetic_stream(d_nan, [('lbl', (16, 2), 1, [0, 0], nan_cols.ravel(order='F'))])
            with self.assertRaisesRegex(ValueError, 'Conflicting native rows'):
                StreamRows(d_nan, {0})

            # 3. Truncated stream.f32
            d_trunc = Path(td) / 'trunc'
            _write_synthetic_stream(d_trunc, [('lbl', (16, 2), 1, [0, 1], np.zeros(32, dtype='<u4'))])
            (d_trunc / 'stream.f32').write_bytes(b'\x00' * 16)
            with self.assertRaisesRegex(ValueError, 'Invalid or truncated'):
                StreamRows(d_trunc, {0, 1})

            # 4. Missing position & negative/OOB dst_indices
            d_miss = Path(td) / 'miss'
            _write_synthetic_stream(d_miss, [('lbl', (16, 2), 1, [0, 1], np.zeros(32, dtype='<u4'))])
            sr = StreamRows(d_miss, {0, 1, 2})
            try:
                out = np.empty((3, 16), dtype='<f4', order='C')
                with self.assertRaisesRegex(ValueError, 'Missing native row'):
                    sr.copy_positions_into('lbl', [0, 1, 2], out, [0, 1, 2])
                with self.assertRaisesRegex(ValueError, 'out of bounds'):
                    sr.copy_positions_into('lbl', [0, 1], out, [-2, -1])
                with self.assertRaisesRegex(ValueError, 'out of bounds'):
                    sr.copy_positions_into('lbl', [0, 1], out, [0, 3])
            finally:
                sr.close()

    def test_passed_preallocated_multi_member_assembly_and_error_cleanup(self) -> None:
        rng = np.random.default_rng(123)
        members = [
            dict(id='m0', tokens=[1, 2, 3], recorded=[4, 5, 6, 7], question=3, steps=4),
            dict(id='m1', tokens=[1, 2], recorded=[8, 9, 10], question=2, steps=3),
            dict(id='m2', tokens=[1, 2, 3, 4, 5], recorded=[11, 12], question=5, steps=2),
        ]
        wanted = ['attn_norm-0', 'inp_scaled', 'attn_norm-0']
        raw_payloads: dict[tuple[str, str], np.ndarray] = {}

        def fake_observe(_model, _cases, raw_dir, *_args):
            for m in members:
                cnt = m['question'] + m['steps']
                specs = []
                for lbl, w in (('attn_norm-0', 24), ('inp_scaled', 16)):
                    bits = rng.integers(0, 2**32, size=w * cnt, dtype='<u4')
                    bits[:4] = [0x00000000, 0x80000000, 0x00000001, 0x7fc00001]
                    raw_payloads[(m['id'], lbl)] = bits.reshape((w, cnt), order='F').T.copy()
                    specs.append((lbl, (w, cnt), 1, list(range(cnt)), bits))
                _write_synthetic_stream(Path(raw_dir) / m['id'], specs)

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            # 1. Empty members refused BEFORE observe runs
            with mock.patch('pipeline.acquisition.run_a_observation.run') as mock_obs:
                with self.assertRaisesRegex(ValueError, 'at least one member'):
                    ops.passed(run_dir / 'dummy.gguf', run_dir, 'empty', ['attn_norm-0'], [])
                mock_obs.assert_not_called()

            # 2. If observe raises, cases.json is still cleaned up
            with mock.patch('pipeline.acquisition.run_a_observation.run', side_effect=RuntimeError('boom')):
                with self.assertRaisesRegex(RuntimeError, 'boom'):
                    ops.passed(run_dir / 'dummy.gguf', run_dir, 'fail_obs', ['attn_norm-0'], members)
            self.assertFalse((run_dir / 'passes' / 'fail_obs-cases.json').exists())

            # 3. Full multi-member assembly including non-aliased duplicate wanted label
            with mock.patch('pipeline.acquisition.run_a_observation.run', side_effect=fake_observe):
                got = ops.passed(run_dir / 'dummy.gguf', run_dir, 'p0', wanted, members)
            self.assertIsNot(got[0], got[2])
            for lbl, arr in zip(wanted, got):
                exp_ans = [raw_payloads[(m['id'], lbl)][m['question']:] for m in members]
                exp_q = [raw_payloads[(m['id'], lbl)][:m['question']] for m in members]
                expected_u4 = np.concatenate(exp_ans + exp_q, axis=0)
                self.assertTrue(arr.flags.c_contiguous)
                self.assertEqual(arr.dtype, np.dtype('<f4'))
                self.assertTrue(np.array_equal(arr.view('<u4'), expected_u4))
            self.assertFalse((run_dir / 'passes' / 'p0-cases.json').exists())
            for m in members:
                self.assertFalse((run_dir / 'passes' / 'p0' / m['id']).exists())


class TestRank4PrefixReadParity(unittest.TestCase):
    def test_read_turn_prefix_exact_and_validates_full_file(self) -> None:
        rng = np.random.default_rng(9)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'turn-attention-0.f32'
            bits = rng.integers(0, 2**32, size=17 * 1536, dtype='<u4')
            bits[:4] = [0, 0x80000000, 1, 0x7fc00001]
            p.write_bytes(bits.tobytes())

            for n_rows in (0, 1, 11, 17):
                got = exp._read_turn_prefix(p, n_rows, expected_total_rows=17)
                ref = np.fromfile(p, dtype='<f4').reshape(-1, 1536)[:n_rows]
                self.assertTrue(np.array_equal(got.view('<u4'), ref.view('<u4')))

            with self.assertRaisesRegex(ValueError, 'rows 17 != expected 18'):
                exp._read_turn_prefix(p, 11, expected_total_rows=18)
            with self.assertRaisesRegex(ValueError, 'out of range'):
                exp._read_turn_prefix(p, 18, expected_total_rows=17)
            with self.assertRaisesRegex(ValueError, 'out of range'):
                exp._read_turn_prefix(p, -1, expected_total_rows=17)

            p_bad = Path(td) / 'bad.f32'
            p_bad.write_bytes(b'\x00' * 100)
            with self.assertRaisesRegex(ValueError, 'not divisible'):
                exp._read_turn_prefix(p_bad, 1)


class TestRank2And3SolverBitExactAndAutogradParity(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        if self.device.type == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

    def _build_fixture(
        self,
        seed: int,
        *,
        d_in: int = 24,
        d_out: int = 16,
        nm: int = 8,
        sp: int = 10,
        qp: int = 4,
        signal_turn: float = 0.65,
        signal_gain: float = 0.35,
        with_bg: bool = False,
        exclude_0a: bool = False,
    ):
        g_gen = torch.Generator(device='cpu').manual_seed(seed)
        n_steps, n_q = nm * sp, nm * qp
        n_rows = n_steps + n_q
        correct = np.array([i % 2 == 0 for i in range(nm)], dtype=bool)
        ans_of = np.concatenate([np.repeat(np.arange(nm), sp), np.repeat(np.arange(nm), qp)])
        is_ans = np.zeros(n_rows, dtype=bool)
        is_ans[:n_steps] = True
        cv_half = np.zeros(nm, dtype=bool)
        for grp in (~correct, correct):
            cv_half[np.flatnonzero(grp)[::2]] = True

        w = core.rounded_bf16_exact((torch.randn((d_in, d_out), generator=g_gen) * 0.1).to(self.device))
        g = (torch.ones(d_out) + 0.05 * torch.randn(d_out, generator=g_gen)).to(self.device)
        x = core.rounded_bf16_exact((torch.randn((n_rows, d_in), generator=g_gen) * 0.4).to(self.device))
        h = (torch.randn((n_rows, d_out), generator=g_gen) * 1.5).to(self.device)
        # Plant low-rank input feature on wrong active steps so 2-fold CV generalizes & BF16 writes
        sig_in = torch.randn((d_in, 2), generator=g_gen).to(self.device)
        for m in range(nm):
            if not correct[m]:
                s0, s1 = m * sp + 3, m * sp + 7
                x[s0:s1] = core.rounded_bf16_exact(
                    x[s0:s1] + 1.2 * (torch.ones((4, 2), device=self.device) @ sig_in.T) / math.sqrt(d_in)
                )
        y0 = x @ w
        m0 = core.MergeIO(y0, h, g)
        hu = h / h.norm(dim=1, keepdim=True).clamp_min(1e-12)
        hl = torch.log(h.norm(dim=1).clamp_min(1e-12))
        orig_t = (m0.to - hu).clone()
        orig_l = (m0.log_size - hl).clone()
        for m in range(nm):
            if correct[m]:
                orig_t[m * sp:(m + 1) * sp, :4] += signal_turn
                orig_l[m * sp:(m + 1) * sp] += signal_gain

        def _mk_loc(member_ids: list[int], active: bool = True) -> dict:
            sub_n = len(member_ids) * sp
            offsets = [(i * sp, (i + 1) * sp) for i in range(len(member_ids))]
            c_m = [i for i, mid in enumerate(member_ids) if correct[mid]]
            w_m = [i for i, mid in enumerate(member_ids) if not correct[mid]]
            gamma = np.zeros(sub_n, dtype=np.float64)
            donors = np.zeros((sub_n, len(c_m)), dtype=np.int64)
            for i in range(len(member_ids)):
                for k in range(sp):
                    for j, ci in enumerate(c_m):
                        donors[i * sp + k, j] = ci * sp + ((k + j) % sp)
                if active and i in w_m:
                    gamma[i * sp + 3:i * sp + 7] = np.linspace(0.6, 1.0, 4)
            return dict(
                offsets=offsets,
                steps_total=sub_n,
                correct_mask=correct[member_ids],
                c_m=c_m,
                w_m=w_m,
                gamma=gamma,
                donor_global_rows=donors,
                tau_emerge=0.3,
                C_emerge=0.05,
            )

        bg_kw: dict = {}
        if with_bg:
            nb = 4
            b_rows = nb * 6
            bg_x = core.rounded_bf16_exact((torch.randn((b_rows, d_in), generator=g_gen) * 0.3).to(self.device))
            bg_h = (torch.randn((b_rows, d_out), generator=g_gen) * 1.5).to(self.device)
            bg_y0 = bg_x @ w
            bm0 = core.MergeIO(bg_y0, bg_h, g)
            bhu = bg_h / bg_h.norm(dim=1, keepdim=True).clamp_min(1e-12)
            bhl = torch.log(bg_h.norm(dim=1).clamp_min(1e-12))
            bg_kw = dict(
                bg_x_all=bg_x,
                bg_h_all=bg_h,
                bg_y0_all=bg_y0,
                bg_orig_turn_all=(bm0.to - bhu).clone(),
                bg_orig_gain_all=(bm0.log_size - bhl).clone(),
                bg_answer_of=np.repeat(np.arange(nb), 6),
                bg_cv_half=np.array([i % 2 == 0 for i in range(nb)], dtype=bool),
                bg_all_mask=np.ones(nb, dtype=bool),
            )

        tgt, m_T, m_L = core.compute_stock_target(
            0 if exclude_0a else 4, 0 if exclude_0a else 2, 'attention',
            orig_t[:n_steps], orig_l[:n_steps], ans_of[:n_steps], correct,
            exclude_first_merge_turn=exclude_0a,
        )
        return dict(
            w=w, g=g, x=x, h=h, y0=y0, orig_t=orig_t, orig_l=orig_l,
            m_T=m_T, m_L=m_L, ans_of=ans_of, is_ans=is_ans, correct=correct,
            cv_half=cv_half, tgt=tgt, mk_loc=_mk_loc, bg_kw=bg_kw,
        )

    def _make_problems(self, fx: dict, *, active_f0: bool = True, active_f1: bool = True, **flags):
        nm = len(fx['correct'])
        f0_ids = np.flatnonzero(fx['cv_half']).tolist()
        f1_ids = np.flatnonzero(~fx['cv_half']).tolist()
        all_ids = list(range(nm))
        bg = fx['bg_kw']

        def _bg_for(mask_key: str) -> dict:
            if not bg:
                return {}
            return dict(
                bg_x_all=bg['bg_x_all'], bg_h_all=bg['bg_h_all'], bg_y0_all=bg['bg_y0_all'],
                bg_orig_turn_all=bg['bg_orig_turn_all'], bg_orig_gain_all=bg['bg_orig_gain_all'],
                bg_answer_of=bg['bg_answer_of'], bg_member_mask=bg[mask_key],
            )

        common = dict(step_scale=1.0, objective_mode='localized', **flags)
        f0 = core.make_problem(
            fx['x'], fx['h'], fx['y0'], fx['orig_t'], fx['orig_l'], fx['m_T'], fx['m_L'],
            fx['ans_of'], fx['is_ans'], fx['correct'], fx['cv_half'], fx['tgt'],
            localized_cohort=fx['mk_loc'](f0_ids, active=active_f0),
            **_bg_for('bg_cv_half'), **common,
        )
        f1_bg = dict(_bg_for('bg_cv_half'))
        if bg:
            f1_bg['bg_member_mask'] = ~bg['bg_cv_half']
        f1 = core.make_problem(
            fx['x'], fx['h'], fx['y0'], fx['orig_t'], fx['orig_l'], fx['m_T'], fx['m_L'],
            fx['ans_of'], fx['is_ans'], fx['correct'], ~fx['cv_half'], fx['tgt'],
            localized_cohort=fx['mk_loc'](f1_ids, active=active_f1),
            **f1_bg, **common,
        )
        full = core.make_problem(
            fx['x'], fx['h'], fx['y0'], fx['orig_t'], fx['orig_l'], fx['m_T'], fx['m_L'],
            fx['ans_of'], fx['is_ans'], fx['correct'], np.ones(nm, dtype=bool), fx['tgt'],
            localized_cohort=fx['mk_loc'](all_ids, active=(active_f0 or active_f1)),
            **_bg_for('bg_all_mask'), **common,
        )
        return [f0, f1], full

    def test_all_four_modes_autograd_parity_and_cache_bit_identity(self) -> None:
        """Non-vacuous Mode A/B1/B2/C qualification: asserts w_perp > 0, w_para > 0, steps > 0,
        0-ULP cache/uncached bit-identity, FP64-on-merge objective <= 1e-8, FP32 grad < 5e-7 and
        JVP < 1e-7 vs pure FP64 autograd, plus -0.0 and > FLT_MAX ridge guards."""
        modes = (
            ('A', dict(localized_stay_terms=True, localized_unshrunk_donor=False, localized_live_differential=False)),
            ('B1', dict(localized_stay_terms=False, localized_unshrunk_donor=False, localized_live_differential=False)),
            ('B2', dict(localized_stay_terms=False, localized_unshrunk_donor=True, localized_live_differential=False)),
            ('C', dict(localized_stay_terms=True, localized_unshrunk_donor=False, localized_live_differential=True)),
        )
        for idx, (name, flags) in enumerate(modes):
            fx = self._build_fixture(500 + idx, with_bg=flags['localized_stay_terms'])
            _, prob = self._make_problems(fx, **flags)
            w, g = fx['w'], fx['g']

            # Blocker 1 guard: every mode MUST have strictly positive Turn & Gain weights (never vacuous!)
            self.assertGreater(prob['w_perp'], 0.0, f'{name}: w_perp must be > 0')
            self.assertGreater(prob['w_para'], 0.0, f'{name}: w_para must be > 0')

            g_gen = torch.Generator(device='cpu').manual_seed(600 + idx)
            change = (torch.randn(w.shape, generator=g_gen) * 0.05).to(self.device)
            direction = (torch.randn(w.shape, generator=g_gen) * 0.04).to(self.device)
            ridge = 0.03125
            merge = core.MergeIO(prob['y0'] + prob['x'] @ change, prob['h'], g)

            # 1. Exact 0-ULP bit-identity of cached vs uncached solver primitives
            v_uncached = core.eval_fast(prob, merge, float((change * change).double().sum()), ridge)
            v_cached, lcache = core._eval_fast_with_cache(prob, merge, float((change * change).double().sum()), ridge, capture_cache=True)
            self.assertEqual(v_uncached, v_cached, f'{name}: eval_fast bit mismatch')

            grad_uncached = core.downhill_direction(prob, merge, change, ridge)
            grad_cached = core.downhill_direction(prob, merge, change, ridge, live_cache=lcache)
            self.assertTrue(torch.equal(grad_uncached, grad_cached), f'{name}: downhill_direction cache bit mismatch')
            # Wrong-prob cache must be ignored cleanly
            grad_wrong_prob = core.downhill_direction(prob, merge, change, ridge, live_cache=dict(lcache, prob={}))
            self.assertTrue(torch.equal(grad_uncached, grad_wrong_prob))

            y_dir = prob['x'] @ direction
            dir_sq = float((direction * direction).double().sum())
            c_uncached = core.directional_curvature(prob, merge, direction, y_dir, ridge)
            c_cached = core.directional_curvature(prob, merge, direction, y_dir, ridge, dir_sq=dir_sq)
            self.assertEqual(c_uncached, c_cached, f'{name}: directional_curvature dir_sq bit mismatch')

            basis = core.build_preconditioner(prob, merge)
            core_mat = basis[1].T @ grad_uncached @ basis[3]
            denom = basis[0][:, None] * basis[2][None, :] + ridge
            self.assertTrue(torch.equal(ops.closed(basis, core_mat, ridge), ops.closed_with_denom(basis, core_mat, denom)))

            # 2. Bit-identical refine_io with zero_state across zero start, accepted warm start, and rejected warm start
            zs = core._build_zero_state(prob, core.MergeIO(prob['y0'], prob['h'], g))
            for st_tag, st in (('zero', None), ('warm', change * 0.1), ('rejected_huge', change * 20.0)):
                ch1, st1 = core.refine_io(prob, g, ridge, basis, start=st)
                ch2, st2 = core.refine_io(prob, g, ridge, basis, start=st, zero_state=zs)
                self.assertTrue(torch.equal(ch1, ch2), f'{name}/{st_tag}: refine_io zero_state bit mismatch')
                self.assertEqual(st1, st2, f'{name}/{st_tag}: refine_io status mismatch')
                if st_tag == 'zero':
                    self.assertGreater(st1['steps'], 0, f'{name}: refine_io must take > 0 CG steps')
                realized = core.rounded_bf16_exact(w + ch1)
                core.verify_bf16_parity(w + ch1)
                b1 = to_bf16((w + ch1).detach().cpu().numpy().ravel(order='F'))
                b2 = to_bf16((w + ch2).detach().cpu().numpy().ravel(order='F'))
                self.assertTrue(np.array_equal(b1, b2))
                self.assertTrue(np.array_equal(realized.detach().cpu().numpy().ravel(order='F').view(np.uint32), from_bf16(b1).view(np.uint32)))

            # 3. IEEE-754 edge ridges (-0.0 and > FLT_MAX) stay bit-exact with zero_state fallback
            for edge_ridge in (-0.0, 1e40):
                ch_a, st_a = core.refine_io(prob, g, edge_ridge, basis)
                ch_b, st_b = core.refine_io(prob, g, edge_ridge, basis, zero_state=zs)
                self.assertTrue(torch.equal(ch_a, ch_b), f'{name}: edge ridge {edge_ridge} change mismatch')
                self.assertEqual(st_a['steps'], st_b['steps'])
                self.assertEqual(math.copysign(1.0, st_a['final_objective']), math.copysign(1.0, st_b['final_objective']))

            # 4. Honest FP64 autograd qualification (FP64-on-merge objective <= 1e-8; FP32 grad < 5e-7, JVP < 1e-7)
            x_d, h_d, y0_d, g_d = prob['x'].double(), prob['h'].double(), prob['y0'].double(), g.double()
            ch_d = change.double().detach().requires_grad_(True)
            hu_d, hl_d = prob['h_unit'].double(), prob['h_log'].double()
            ar, ws, cr, pr, bg = prob['act_rows'], prob['w_stay_rows'], prob['corr_step_rows'], prob['prompt_rows'], prob['bg_rows']

            def _merge_dl(c_mat: torch.Tensor):
                y = y0_d + x_d @ c_mat
                rms = torch.sqrt((y * y).mean(1, keepdim=True) + core.NORM_EPSILON)
                m = h_d + g_d * (y / rms)
                sz = m.norm(dim=1, keepdim=True).clamp_min(1e-12)
                return m / sz, torch.log(sz[:, 0])

            def _loss_on_dl(d_to: torch.Tensor, l_sz: torch.Tensor, c_mat: torch.Tensor):
                tot = ridge * (c_mat * c_mat).sum()
                if len(ar) > 0:
                    if flags['localized_live_differential']:
                        ur, dp = prob['donor_unique_rows'], prob['donor_pool_f64']
                        t_c = dp @ (d_to[ur] - hu_d[ur])
                        l_c = dp @ (l_sz[ur] - hl_d[ur])
                        ed = ((d_to[ar] - hu_d[ar]) - t_c) - prob['act_diff_T_target']
                        el = ((l_sz[ar] - hl_d[ar]) - l_c) - prob['act_diff_L_target']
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
                    else:
                        if prob['w_perp'] > 0.0:
                            ed = d_to[ar] - prob['act_d_target'].double()
                            tot = tot + prob['w_perp'] * (prob['act_wt'] * (ed * ed).sum(1)).sum()
                        if prob['w_para'] > 0.0:
                            el = l_sz[ar] - prob['act_l_target'].double()
                            tot = tot + prob['w_para'] * (prob['act_wt'] * (el * el)).sum()
                for rows_grp in (ws, cr, pr, bg):
                    if len(rows_grp) > 0:
                        if prob['stay_w_perp'] > 0.0:
                            tot = tot + prob['stay_w_perp'] * ((d_to[rows_grp] - prob['stay_d_target'][rows_grp].double()) ** 2).sum() / len(rows_grp)
                        if prob['stay_w_para'] > 0.0:
                            tot = tot + prob['stay_w_para'] * ((l_sz[rows_grp] - prob['stay_l_target'][rows_grp].double()) ** 2).sum() / len(rows_grp)
                if len(cr) > 0:
                    if prob['c_mean_perp'] > 0.0:
                        tc = (prob['c_row_wt'].unsqueeze(0) @ (d_to[cr] - hu_d[cr])).squeeze(0)
                        tot = tot + prob['c_mean_perp'] * ((tc - prob['orig_T_c']) ** 2).sum()
                    if prob['c_mean_para'] > 0.0:
                        lc = (prob['c_row_wt'] * (l_sz[cr] - hl_d[cr])).sum()
                        tot = tot + prob['c_mean_para'] * ((lc - prob['orig_L_c']) ** 2)
                return tot

            # Objective on the same MergeIO outputs matches FP64 reference <= 1e-8
            ref_val_on_merge = float(_loss_on_dl(merge.to.double(), merge.log_size.double(), change.double()))
            rel_obj = abs(v_cached - ref_val_on_merge) / max(abs(ref_val_on_merge), 1e-12)
            self.assertLessEqual(rel_obj, 1e-8, f'{name}: eval_fast vs fp64-on-merge rel_err={rel_obj}')

            ref_val = _loss_on_dl(*_merge_dl(ch_d), ch_d)
            ref_down = -0.5 * torch.autograd.grad(ref_val, ch_d)[0]
            rel_grad_f32 = float((grad_cached.double() - ref_down).norm() / ref_down.norm().clamp_min(1e-12))
            self.assertLess(rel_grad_f32, 5e-7, f'{name}: fp32 grad rel_err={rel_grad_f32}')

            dir_d = direction.double()
            (_, _), (dd_r, dl_r) = torch.autograd.functional.jvp(_merge_dl, (change.double(),), (dir_d,))
            ref_curve = ridge * float((dir_d * dir_d).sum())
            if len(ar) > 0:
                if flags['localized_live_differential']:
                    ur, dp = prob['donor_unique_rows'], prob['donor_pool_f64']
                    dd_c, dl_c = dp @ dd_r[ur], dp @ dl_r[ur]
                    if prob['w_perp'] > 0.0:
                        ref_curve += prob['w_perp'] * float((prob['act_wt'] * ((dd_r[ar] - dd_c) ** 2).sum(1)).sum())
                    if prob['w_para'] > 0.0:
                        ref_curve += prob['w_para'] * float((prob['act_wt'] * ((dl_r[ar] - dl_c) ** 2)).sum())
                    if prob['stay_w_perp'] > 0.0:
                        ref_curve += prob['stay_w_perp'] * float((prob['act_wt'] * (dd_c ** 2).sum(1)).sum())
                    if prob['stay_w_para'] > 0.0:
                        ref_curve += prob['stay_w_para'] * float((prob['act_wt'] * (dl_c ** 2)).sum())
                else:
                    if prob['w_perp'] > 0.0:
                        ref_curve += prob['w_perp'] * float((prob['act_wt'] * (dd_r[ar] ** 2).sum(1)).sum())
                    if prob['w_para'] > 0.0:
                        ref_curve += prob['w_para'] * float((prob['act_wt'] * (dl_r[ar] ** 2)).sum())
            for rows_grp in (ws, cr, pr, bg):
                if len(rows_grp) > 0:
                    if prob['stay_w_perp'] > 0.0:
                        ref_curve += prob['stay_w_perp'] * float((dd_r[rows_grp] ** 2).sum() / len(rows_grp))
                    if prob['stay_w_para'] > 0.0:
                        ref_curve += prob['stay_w_para'] * float((dl_r[rows_grp] ** 2).sum() / len(rows_grp))
            if len(cr) > 0:
                if prob['c_mean_perp'] > 0.0:
                    ref_curve += prob['c_mean_perp'] * float(((prob['c_row_wt'].unsqueeze(0) @ dd_r[cr]).squeeze(0) ** 2).sum())
                if prob['c_mean_para'] > 0.0:
                    ref_curve += prob['c_mean_para'] * float(((prob['c_row_wt'] * dl_r[cr]).sum()) ** 2)
            rel_curve_f32 = abs(c_cached - ref_curve) / max(abs(ref_curve), 1e-12)
            self.assertLess(rel_curve_f32, 1e-7, f'{name}: fp32 JVP rel_err={rel_curve_f32}')

    def test_solve_matrix_bf16_all_modes_bg_zero_support_controls_and_determinism(self) -> None:
        """End-to-end `solve_matrix_bf16` qualification across A, A+bg, B1, B2, C, C+bg,
        0a control, B1 zero-support, rejected CV, repeated-call determinism, and exact BF16 bytes."""
        scenarios = (
            ('A', False, dict(localized_stay_terms=True, localized_unshrunk_donor=False, localized_live_differential=False)),
            ('A_bg', True, dict(localized_stay_terms=True, localized_unshrunk_donor=False, localized_live_differential=False)),
            ('B1', False, dict(localized_stay_terms=False, localized_unshrunk_donor=False, localized_live_differential=False)),
            ('B2', False, dict(localized_stay_terms=False, localized_unshrunk_donor=True, localized_live_differential=False)),
            ('C', False, dict(localized_stay_terms=True, localized_unshrunk_donor=False, localized_live_differential=True)),
            ('C_bg', True, dict(localized_stay_terms=True, localized_unshrunk_donor=False, localized_live_differential=True)),
        )
        for idx, (name, with_bg, flags) in enumerate(scenarios):
            fx = self._build_fixture(700 + idx, with_bg=with_bg)
            folds, full = self._make_problems(fx, **flags)
            self.assertGreater(full['w_perp'], 0.0, f'{name}: non-vacuous w_perp')
            w1, wr1, rec1 = core.solve_matrix_bf16(folds, full, fx['w'], fx['g'])
            w2, wr2, rec2 = core.solve_matrix_bf16(folds, full, fx['w'], fx['g'])
            self.assertEqual(wr1, wr2, f'{name}: nondeterministic write flag')
            self.assertTrue(torch.equal(w1, w2), f'{name}: nondeterministic realized weights')
            self.assertEqual(rec1['selected'], rec2['selected'])
            self.assertEqual(rec1['ridge_exp'], rec2['ridge_exp'])
            self.assertEqual(rec1['candidates_evaluated'], rec2['candidates_evaluated'])
            self.assertGreater(rec1['candidates_evaluated'], 0)
            core.verify_bf16_parity(w1)
            b1 = to_bf16(w1.detach().cpu().numpy().ravel(order='F'))
            self.assertTrue(np.array_equal(w1.detach().cpu().numpy().ravel(order='F').view(np.uint32), from_bf16(b1).view(np.uint32)))

        # Control 0a -> exact no_change_zero_ask & unchanged bytes
        fx_0a = self._build_fixture(801, exclude_0a=True)
        folds_0a, full_0a = self._make_problems(fx_0a, localized_stay_terms=True, localized_live_differential=True)
        w0, wr0, rec0 = core.solve_matrix_bf16(folds_0a, full_0a, fx_0a['w'], fx_0a['g'])
        self.assertFalse(wr0)
        self.assertEqual(rec0['selected'], 'no_change_zero_ask')
        self.assertTrue(torch.equal(w0, fx_0a['w']))

        # Mode B1 with zero active support on fold 1 -> no_change_zero_support_fold
        fx_zs = self._build_fixture(802)
        folds_zs, full_zs = self._make_problems(fx_zs, active_f0=True, active_f1=False, localized_stay_terms=False)
        w_zs, wr_zs, rec_zs = core.solve_matrix_bf16(folds_zs, full_zs, fx_zs['w'], fx_zs['g'])
        self.assertFalse(wr_zs)
        self.assertEqual(rec_zs['selected'], 'no_change_zero_support_fold')
        self.assertTrue(torch.equal(w_zs, fx_zs['w']))

        # Noise-only signal (tiny turn/gain shift) -> held-out CV rejects write cleanly
        fx_rej = self._build_fixture(803, signal_turn=0.0, signal_gain=0.0)
        folds_rej, full_rej = self._make_problems(fx_rej, localized_stay_terms=True, localized_unshrunk_donor=True)
        w_rj, wr_rj, rec_rj = core.solve_matrix_bf16(folds_rej, full_rej, fx_rej['w'], fx_rej['g'])
        self.assertFalse(wr_rj)
        self.assertEqual(rec_rj['selected'], 'no_change_held_out_not_improved')
        self.assertTrue(torch.equal(w_rj, fx_rej['w']))


if __name__ == '__main__':
    unittest.main()
