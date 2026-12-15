"""Unit & Lean Sections (i)-(j) parity tests for Layer-by-Layer Full-Block Harmony."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch.autograd import forward_ad
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))
sys.path.insert(0, str(ROOT / 'tools/observability'))

from pipeline.weight_edit import gemma4_trace_graph as g4
from pipeline.weight_edit import layerwise_harmony_path as lhp
from pipeline.weight_edit import layerwise_harmony_experiment as lhexp
from pipeline.weight_edit.test_harmony_path import _build_tiny_gemma4_gguf
try:
    import splice_visual_feed as svf
except ModuleNotFoundError:
    svf = None  # type: ignore[assignment]


class TestLayerwiseHarmony(unittest.TestCase):
    def test_real_gemma4_block_partition_523_disjoint_and_0a_untouched(self):
        tensors = json.loads((ROOT / 'studies/04-round-2-overlap/runs/sent-overlap/wrong-inputs/tensors.json').read_text())
        arch_path = ROOT / 'records/development/2026-11-12-path-forward/torch-forward/architecture.json'
        if not arch_path.is_file():
            arch_path = ROOT / 'studies/04-round-2-overlap/runs/functional-layout-original/source-records/architecture.json'
        arch = json.loads(arch_path.read_text())
        entries = g4.classify_inventory(tensors, arch, [1, 2, 10, 42])

        class _StubModel:
            def __init__(self):
                self.layers = int(arch['layers'])
                self.keys_from = self.layers - int(arch['layers_sharing_keys'])
                self.entry_by_name = {e.name: e for e in entries}

        stub = _StubModel()
        # 0a must be empty so Control C1 (0a == 0.0) holds identically!
        self.assertEqual(lhp.block_participating_tensors(stub, 0, 'attention'), ())

        seen: list[str] = []
        for l in range(stub.layers):
            for kind in ('attention', 'feedforward'):
                blk = lhp.block_participating_tensors(stub, l, kind)
                if l == 0 and kind == 'attention':
                    self.assertEqual(len(blk), 0)
                elif kind in ('ffn', 'feedforward'):
                    self.assertEqual(len(blk), 5)
                elif l < stub.keys_from:
                    self.assertEqual(len(blk), 12)  # 4 bridge + 8 attention
                else:
                    self.assertEqual(len(blk), 9)   # 4 bridge + 5 shared-KV attention
                seen.extend(blk)

        # Strictly disjoint across all 69 editable blocks, 523 total layer tensors!
        self.assertEqual(len(seen), 523)
        self.assertEqual(len(set(seen)), 523)
        eligible_names = {e.name for e in entries if e.eligible}
        leftover = eligible_names - set(seen)
        expected_untouched = {
            'token_embd.weight',
            'per_layer_token_embd.weight',
            'per_layer_model_proj.weight',
            'per_layer_proj_norm.weight',
            'blk.0.attn_norm.weight',
            'blk.0.attn_q.weight',
            'blk.0.attn_k.weight',
            'blk.0.attn_v.weight',
            'blk.0.attn_q_norm.weight',
            'blk.0.attn_k_norm.weight',
            'blk.0.attn_output.weight',
            'blk.0.post_attention_norm.weight',
            'blk.34.inp_gate.weight',
            'blk.34.proj.weight',
            'blk.34.post_norm.weight',
        }
        self.assertEqual(leftover, expected_untouched)

    def test_attention_at_positions_matches_full_attention_and_gradients(self):
        with tempfile.TemporaryDirectory() as td:
            gguf_path, tensors_meta, arch = _build_tiny_gemma4_gguf(Path(td), seed=23)
            tokens = [1, 4, 7, 11, 15, 3, 9, 2]
            model = g4.Gemma4TraceModel(
                gguf_path, tensors_meta, arch, sorted(set(tokens)), device='cpu', resident_on_device=True
            )
            positions = torch.tensor([2, 5, 7], dtype=torch.long)
            length = len(tokens)
            torch.manual_seed(5)
            x = torch.randn(length, arch['width'], dtype=torch.float32)

            for layer in (1, 2):  # layer 1 = KV producer (< keys_from), layer 2 = shared-KV consumer
                names = [
                    f'blk.{layer}.attn_norm.weight',
                    f'blk.{layer}.attn_q.weight',
                    f'blk.{layer}.attn_q_norm.weight',
                    f'blk.{layer}.attn_output.weight',
                    f'blk.{layer}.post_attention_norm.weight',
                ]
                if layer < model.keys_from:
                    names.extend([
                        f'blk.{layer}.attn_k.weight',
                        f'blk.{layer}.attn_v.weight',
                        f'blk.{layer}.attn_k_norm.weight',
                    ])

                leaves_full = {n: model.w(n).detach().clone().requires_grad_(True) for n in names}
                leaves_sub = {n: model.w(n).detach().clone().requires_grad_(True) for n in names}

                if layer < model.keys_from:
                    k_f, v_f = model.keys(layer, x, length, leaves_full)
                    k_s, v_s = model.keys(layer, x, length, leaves_sub)
                else:
                    with torch.no_grad():
                        k_c, v_c = model.keys(model.keys_of(layer), x, length)
                    k_f, v_f = k_c, v_c
                    k_s, v_s = k_c, v_c

                out_full = model.attention(layer, x, length, k_f, v_f, leaves_full).index_select(0, positions)
                out_sub = model.attention_at_positions(
                    layer, x.index_select(0, positions), positions, length, k_s, v_s, leaves_sub
                )
                self.assertLess(float((out_full - out_sub).abs().max().item()), 1e-6)

                # Reverse-mode VJP parity
                u = torch.randn_like(out_sub)
                g_full = torch.autograd.grad((out_full * u).sum(), tuple(leaves_full[n] for n in names))
                g_sub = torch.autograd.grad((out_sub * u).sum(), tuple(leaves_sub[n] for n in names))
                for gf, gs in zip(g_full, g_sub):
                    self.assertLess(float((gf - gs).abs().max().item()), 1e-5)

                # Forward-mode JVP adjoint parity: <J v, u> == <v, J^T u>
                v_dirs = {n: torch.randn_like(model.w(n)) for n in names}
                with torch.no_grad(), forward_ad.dual_level():
                    duals = {n: forward_ad.make_dual(model.w(n).detach(), v_dirs[n]) for n in names}
                    if layer < model.keys_from:
                        kd, vd = model.keys(layer, x, length, duals)
                    else:
                        kd, vd = k_c, v_c
                    out_d = model.attention_at_positions(
                        layer, x.index_select(0, positions), positions, length, kd, vd, duals
                    )
                    _, q_d = forward_ad.unpack_dual(out_d)
                lhs = float((q_d.double() * u.double()).sum().item())
                rhs = float(sum((v_dirs[n].double() * gs.double()).sum().item() for n, gs in zip(names, g_sub)))
                self.assertLess(abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-9), 1e-5)

    def test_floored_metric_prevents_ridge_collapse_and_preserves_invariance(self):
        # Lean Theorem (i4): zero/tiny curvature tensor gets floored to eps_bf16^2 * median_h!
        avg_curv = {'t_big': 100.0, 't_mid': 4.0, 't_tiny': 1e-12, 't_zero': 0.0}
        names = ('t_big', 't_mid', 't_tiny', 't_zero')
        metric, median_h, h_floor = lhp._floored_metric_from_curvatures(avg_curv, names)
        self.assertGreater(h_floor, 0.0)
        self.assertAlmostEqual(h_floor, (lhp.BF16_EPS ** 2) * median_h, places=15)
        for n in names:
            self.assertGreater(metric[n], 0.0)
            self.assertLessEqual(metric[n], 1.0 / h_floor + 1e-12)
            # Ridge term lam / D_i >= lam * h_floor strictly positive even when h_i == 0!
            self.assertGreaterEqual(1.0 / metric[n], h_floor - 1e-12)
        # Active tensors above floor keep exact 1 / h_i (exact Lean i3 invariance!)
        self.assertAlmostEqual(metric['t_big'], 1.0 / 100.0, places=12)
        self.assertAlmostEqual(metric['t_mid'], 1.0 / 4.0, places=12)
        self.assertAlmostEqual(metric['t_zero'], 1.0 / h_floor, places=12)

    def test_causal_layerwise_pass_end_to_end_and_live_feed_contract(self):
        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            gguf_path, tensors_meta, arch = _build_tiny_gemma4_gguf(tmpdir, seed=31)
            layers = arch['layers']
            order = [(2 * l + (0 if k == 'attention' else 1), l, k) for l in range(layers) for k in ('attention', 'ffn')]

            # 4 synthetic wrong members with fixed token histories
            wrong_members = [
                dict(id=f'w{i}', tokens=[1, 2 + i, 5], recorded=[7 + i, 10 + i, 13 + i, 16 + i])
                for i in range(4)
            ]
            active_ids = sorted({
                int(tok) for m in wrong_members for tok in (list(m['tokens']) + list(m['recorded'])[:-1])
            })
            model = g4.Gemma4TraceModel(
                gguf_path, tensors_meta, arch, active_ids, device='cpu', resident_on_device=True
            )
            ef_state = g4.BF16ErrorFeedbackState(gguf_path, model.entries)

            # Snapshot Control C1 (0a + token_embd) bytes before sweep
            c0_before = {
                n: ef_state.stored[n].copy()
                for n in ('token_embd.weight', 'blk.0.attn_q.weight', 'blk.0.attn_output.weight')
            }

            # Build synthetic native merges (exact raw_forward) + perturbed "correct" target turns/gains!
            merges_by_id: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
            targets_by_pos: dict[int, list[lhp.LayerwiseBlockTarget]] = {pos_i: [] for pos_i, _, _ in order}
            # Create a slightly perturbed "teacher" model to produce realizable target turns/gains!
            teacher_override = {
                e.name: (model.w(e.name) + 0.03 * torch.sin(torch.arange(model.w(e.name).numel()).reshape(model.w(e.name).shape).float()))
                for e in model.entries
                if e.eligible and not e.name.startswith('blk.0.attn') and e.name != 'token_embd.weight'
            }
            with torch.no_grad():
                for wi, m in enumerate(wrong_members):
                    toks = list(m['tokens']) + list(m['recorded'])[:-1]
                    st_in, st_out = model.raw_forward(toks, use_checkpoint=False)
                    tg_in, tg_out = model.raw_forward(toks, override=teacher_override, use_checkpoint=False)
                    merges_by_id[m['id']] = (
                        [t.numpy().copy() for t in st_in],
                        [t.numpy().copy() for t in st_out],
                    )
                    pos_t = torch.tensor([3, 4, 5], dtype=torch.long)
                    omega = torch.full((len(pos_t),), 1.0 / float(len(wrong_members) * len(pos_t)), dtype=torch.float32)
                    for pos_i, layer_i, kind_i in order:
                        if pos_i == 0:
                            continue
                        mi_idx = 3 * layer_i + (0 if kind_i == 'attention' else 1)
                        st_turn, _ = lhp._merge_io_turn_gain(st_in[mi_idx][pos_t], st_out[mi_idx][pos_t])
                        tg_turn, tg_gain = lhp._merge_io_turn_gain(tg_in[mi_idx][pos_t], tg_out[mi_idx][pos_t])
                        targets_by_pos[pos_i].append(lhp.LayerwiseBlockTarget(
                            member_id=m['id'],
                            member_index=wi,
                            block_pos=pos_i,
                            seq_positions=pos_t,
                            omega=omega,
                            sqrt_wt_turn=torch.sqrt(omega / 0.1)[:, None],
                            sqrt_wt_gain=torch.sqrt(omega / 0.1),
                            stock_turn=st_turn,
                            target_turn=tg_turn,
                            target_gain=tg_gain,
                        ))

            # Measure initial full-model squared turn discrepancy against teacher targets
            def _eval_full_turn_sq():
                tot = 0.0
                with torch.no_grad():
                    for wi, m in enumerate(wrong_members):
                        toks = list(m['tokens']) + list(m['recorded'])[:-1]
                        c_in, c_out = model.raw_forward(toks, use_checkpoint=False)
                        for pos_i, layer_i, kind_i in order:
                            if pos_i == 0:
                                continue
                            mi_idx = 3 * layer_i + (0 if kind_i == 'attention' else 1)
                            bt = targets_by_pos[pos_i][wi]
                            ct, _ = lhp._merge_io_turn_gain(c_in[mi_idx][bt.seq_positions], c_out[mi_idx][bt.seq_positions])
                            tot += float(((ct - bt.target_turn).square().sum(dim=-1) * bt.omega).sum().item())
                return tot

            err_before = _eval_full_turn_sq()
            streamed_callbacks: list[tuple[int, str]] = []
            build_path = tmpdir / 'pass-1' / 'build.jsonl'
            sweep = lhp.run_causal_layerwise_pass(
                pass_idx=1,
                model=model,
                ef_state=ef_state,
                working_model=gguf_path,
                wrong_members=wrong_members,
                order=order,
                targets_by_pos=targets_by_pos,
                load_member_merges=lambda mid: merges_by_id[mid],
                build_jsonl_path=build_path,
                on_block_done=lambda p, name, _r: streamed_callbacks.append((p, name)),
                cg_iters=6,
                hutch_probes=4,
            )
            err_after = _eval_full_turn_sq()

            # 1. All 8 blocks streamed live left-to-right!
            self.assertEqual([name for _, name in streamed_callbacks], ['0a', '0f', '1a', '1f', '2a', '2f', '3a', '3f'])
            self.assertGreater(sweep['blocks_written'], 0)
            self.assertLess(sweep['max_error_feedback_conservation_err'], 1e-12)
            # 2. Real BF16-installed full-model trace discrepancy strictly dropped!
            self.assertLess(err_after, err_before)
            # 3. Control C1 (0a + token_embd) remained strictly untouched!
            for n, prev in c0_before.items():
                self.assertTrue(np.array_equal(ef_state.stored[n], prev))
            # 4. Streamed build.jsonl is directly readable by canonical splice_visual_feed (`native_live`)!
            rows = [json.loads(ln) for ln in build_path.read_text(encoding='utf-8').splitlines() if ln.strip()]
            self.assertEqual(len(rows), 8)
            if svf is not None:
                by_mat = {r['matrix']: r for r in rows}
                series = svf.extract_path_series(
                    tmpdir,
                    lp=dict(phase='pass_1_building', current_pass=1, completed_matrices=5, matrices=rows[:5]),
                    build_rows=rows[:5],
                    by_mat={k: by_mat[k] for k in ['0a', '0f', '1a', '1f', '2a']},
                    ident=None,
                    pass_profile=None,
                    step_scale=1.0,
                )
                self.assertEqual(series['source'], 'native_live')
                self.assertEqual(series['n_done'], 5)

    def test_stop_signal_enforces_0a_control_and_no_protection_veto(self):
        base_summary = dict(
            wrong_answers_with_support=15,
            wrong_answers_total=15,
            mean_distance_to_correct_answer_trace=0.20,
            mean_distance_to_original_wrong_trace=0.60,
            mean_true_distance_closed_fraction=0.75,
            wrong_trace_is_closer_to_correct_than_wrong=True,
            fraction_of_blocks_closer_to_correct_than_wrong=0.95,
            fraction_of_diverging_blocks_closer_to_correct_than_wrong=1.0,
            fraction_of_diverging_blocks_inside_correct_resolution=1.0,
            max_diverging_remaining_gap_over_correct_resolution=0.85,
            wrong_trace_reached_correct_trace_resolution=True,
            control_0a_max_abs_turn=0.0,
            control_0a_max_abs_gain=0.0,
            protected_traces_preserved=False,  # read-only diagnostic — MUST NOT veto stopping!
        )
        sig = lhexp.evaluate_layerwise_stop_signal(
            step_trace_summary=base_summary,
            initial_distance_to_correct=0.80,
            best_distance_to_correct=0.40,
            best_observed_distance=0.40,
            consecutive_without_closer=0,
            total_changed_values=1000,
            blocks_written=65,
            identical_tokens_verified=True,
        )
        self.assertTrue(sig['should_stop'])
        self.assertEqual(sig['stop_reason'], 'wrong_trace_approximated_correct_trace')

        # Nonzero 0a must hard-fail Control C1!
        bad_0a = dict(base_summary, control_0a_max_abs_turn=0.002)
        with self.assertRaises(ValueError):
            lhexp.evaluate_layerwise_stop_signal(
                step_trace_summary=bad_0a,
                initial_distance_to_correct=0.80,
                best_distance_to_correct=0.40,
                best_observed_distance=0.40,
                consecutive_without_closer=0,
                total_changed_values=1000,
                blocks_written=65,
                identical_tokens_verified=True,
            )

    def test_convex_hull_projection_lean_j1_j2_variational_inequality(self):
        # Lean Theorems (j1) & (j2): variational inequality, Pythagorean beat over centroid,
        # exact fixed point on conv(C), and firm non-expansiveness (<p1-p2, x1-x2> >= ||p1-p2||^2).
        torch.manual_seed(1234)
        n_batch, k_don, dim = 12, 7, 32
        donors = torch.randn(n_batch, k_don, dim, dtype=torch.float64)
        x1 = torch.randn(n_batch, dim, dtype=torch.float64) * 2.0
        x2 = x1 + 0.5 * torch.randn(n_batch, dim, dtype=torch.float64)

        p1 = lhp.project_convex_hull_batch(donors, x1, iters=120)
        p2 = lhp.project_convex_hull_batch(donors, x2, iters=120)

        # 1. Variational inequality: <x1 - p1, d_k - p1> <= 0 for every donor vertex d_k
        vi = ((x1 - p1).unsqueeze(1) * (donors - p1.unsqueeze(1))).sum(dim=-1)
        self.assertLess(float(vi.max().item()), 1e-6)

        # 2. Lean (j1) Pythagorean bound vs centroid cbar: ||x - cbar||^2 >= ||x - p||^2 + ||p - cbar||^2
        cbar = donors.mean(dim=1)
        lhs = (x1 - cbar).square().sum(dim=-1)
        rhs = (x1 - p1).square().sum(dim=-1) + (p1 - cbar).square().sum(dim=-1)
        self.assertTrue(bool((lhs + 1e-6 >= rhs).all().item()))
        self.assertGreater(float((p1 - cbar).square().sum(dim=-1).mean().item()), 0.1)

        # 3. Lean (j2) fixed point on conv(C): random convex combination projects to itself
        w_rand = torch.rand(n_batch, k_don, dtype=torch.float64)
        w_rand = w_rand / w_rand.sum(dim=-1, keepdim=True)
        y_in = torch.bmm(w_rand.unsqueeze(1), donors).squeeze(1)
        p_in = lhp.project_convex_hull_batch(donors, y_in, iters=120)
        self.assertLess(float((p_in - y_in).norm(dim=-1).max().item()), 1e-6)

        # 4. Lean (j2) firm non-expansiveness: ||p1 - p2||^2 <= <p1 - p2, x1 - x2> and 1-Lipschitz
        dp = p1 - p2
        dx = x1 - x2
        self.assertTrue(bool((dp.square().sum(dim=-1) <= (dp * dx).sum(dim=-1) + 1e-5).all().item()))
        self.assertTrue(bool((dp.norm(dim=-1) <= dx.norm(dim=-1) + 1e-5).all().item()))

    def test_manifold_tube_targets_lean_j3_exact_equivalence(self):
        # Lean Theorem (j3): exact zero residual inside resolution ball r, exact boundary landing outside.
        torch.manual_seed(77)
        donors_t = torch.zeros((3, 4, 8), dtype=torch.float32)
        donors_t[:, 0, 0] = 1.0
        donors_t[:, 1, 0] = -1.0
        donors_t[:, 2, 1] = 1.0
        donors_t[:, 3, 1] = -1.0
        donors_l = torch.tensor([[-0.2, 0.0, 0.1, 0.2]] * 3, dtype=torch.float32)

        # Row 0: strictly inside convex hull; Row 1: distance 0.2 (< r=0.5); Row 2: distance 1.5 (> r=0.5)
        x_t = torch.zeros((3, 8), dtype=torch.float32)
        x_t[0, 0] = 0.2
        x_t[1, 2] = 0.2
        x_t[2, 2] = 1.5
        # Gain: Row 0 inside [-0.3, 0.3], Row 1 inside, Row 2 outside (+0.9 -> boundary +0.3)
        x_l = torch.tensor([0.05, 0.25, 0.90], dtype=torch.float32)

        t_tube, l_tube, diag = lhp.compute_manifold_tube_targets(
            x_t, x_l, donors_t, donors_l, r_hull_turn=0.5, r_hull_gain=0.1, hull_iters=80
        )
        # Rows 0 & 1 inside turn tube => residual strictly 0!
        self.assertLess(float((x_t[0] - t_tube[0]).norm().item()), 1e-6)
        self.assertLess(float((x_t[1] - t_tube[1]).norm().item()), 1e-6)
        # Row 2 outside turn tube => target lands strictly at distance r_hull_turn = 0.5 from p=(0..0)!
        self.assertAlmostEqual(float(t_tube[2].norm().item()), 0.5, places=5)
        self.assertAlmostEqual(float((x_t[2] - t_tube[2]).norm().item()), 1.0, places=5)
        # Gain: Rows 0 & 1 untouched, Row 2 clamped to max(donors_l) + r_hull_gain = 0.2 + 0.1 = 0.3!
        self.assertAlmostEqual(float(l_tube[0].item()), 0.05, places=6)
        self.assertAlmostEqual(float(l_tube[1].item()), 0.25, places=6)
        self.assertAlmostEqual(float(l_tube[2].item()), 0.30, places=6)
        self.assertAlmostEqual(diag['tube_active_turn_frac'], 1.0 / 3.0, places=3)
        self.assertAlmostEqual(diag['tube_active_gain_frac'], 1.0 / 3.0, places=3)

    def test_gpu_preview_fast_matches_cpu_preview_0ulp(self):
        with tempfile.TemporaryDirectory() as td:
            gguf_path, tensors_meta, arch = _build_tiny_gemma4_gguf(Path(td), seed=99)
            model = g4.Gemma4TraceModel(
                gguf_path, tensors_meta, arch, [1, 2, 3], device='cpu', resident_on_device=True
            )
            ef = g4.BF16ErrorFeedbackState(gguf_path, model.entries)
            names = [
                'blk.1.ffn_norm.weight',  # F32
                'blk.1.ffn_gate.weight',  # BF16
                'blk.1.ffn_down.weight',  # BF16
                'blk.0.layer_output_scale.weight',  # F32 scalar
            ]
            torch.manual_seed(55)
            dirs_cpu = {n: 0.02 * torch.randn(model.w(n).shape, dtype=torch.float64) for n in names}
            # Seed non-zero remainders to verify exact `stored + remainder + alpha * d` parity
            for n in names:
                ef.remainder[n] = (1e-4 * torch.randn(model.w(n).shape, dtype=torch.float64)).numpy()

            devices = [torch.device('cpu')]
            if torch.cuda.is_available():
                devices.append(torch.device('cuda'))

            for dev in devices:
                ref = ef.preview_tensors(dirs_cpu, 0.75, names=names, device=dev)
                bpr = ef.pin_block_base_plus_rem(names, dev)
                dirs_dev = {n: dirs_cpu[n].to(device=dev, dtype=torch.float64) for n in names}
                fast = ef.preview_tensors_fast(bpr, dirs_dev, 0.75, names=names)
                for n in names:
                    self.assertTrue(
                        torch.equal(ref[n].cpu(), fast[n].cpu()),
                        f'0-ULP mismatch on {n} ({dev}): max_diff={(ref[n]-fast[n]).abs().max().item()}',
                    )

            # Also verify disk-backed F64 remainder_dir matches in-RAM BF16ErrorFeedbackState to 0 ULP!
            ef_mem = g4.BF16ErrorFeedbackState(gguf_path, model.entries)
            gguf_disk = Path(td) / 'copy_disk.gguf'
            gguf_disk.write_bytes(gguf_path.read_bytes())
            ef_disk = g4.BF16ErrorFeedbackState(gguf_disk, model.entries, remainder_dir=Path(td) / 'ef-rem')
            ef_mem.apply_and_install(gguf_path, dirs_cpu, 0.5, names=names)
            ef_disk.apply_and_install(gguf_disk, dirs_cpu, 0.5, names=names)
            # Second step checks exact remainder readback & accumulation!
            ef_mem.apply_and_install(gguf_path, dirs_cpu, 0.25, names=names)
            ef_disk.apply_and_install(gguf_disk, dirs_cpu, 0.25, names=names)
            self.assertEqual(gguf_path.read_bytes(), gguf_disk.read_bytes())
            for n in names:
                self.assertTrue(np.array_equal(ef_mem.stored[n], ef_disk.stored[n]))
                self.assertTrue(np.array_equal(ef_mem._get_remainder(n), ef_disk._get_remainder(n)))

    def test_clean_fisher_manifold_tube_end_to_end_lean_j5(self):
        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            gguf_path, tensors_meta, arch = _build_tiny_gemma4_gguf(tmpdir, seed=41)
            layers = arch['layers']
            width = arch['width']
            order = [(2 * l + (0 if k == 'attention' else 1), l, k) for l in range(layers) for k in ('attention', 'ffn')]

            wrong_members = [
                dict(id=f'w{i}', question=3, steps=3, tokens=[1, 2 + i, 5], recorded=[7 + i, 10 + i, 13 + i, 16 + i])
                for i in range(4)
            ]
            clean_members = [
                dict(id=f'c{i}', question=3, steps=3, tokens=[2, 3 + i, 6], recorded=[8 + i, 11 + i, 14 + i, 17 + i])
                for i in range(4)
            ]
            fit_members = wrong_members + clean_members
            active_ids = sorted({
                int(tok) for m in fit_members for tok in (list(m['tokens']) + list(m['recorded'])[:-1])
            })
            model = g4.Gemma4TraceModel(
                gguf_path, tensors_meta, arch, active_ids, device='cpu', resident_on_device=True
            )
            ef_state = g4.BF16ErrorFeedbackState(gguf_path, model.entries)
            c0_before = {
                n: ef_state.stored[n].copy()
                for n in ('token_embd.weight', 'blk.0.attn_q.weight', 'blk.0.attn_output.weight')
            }

            # Synthetic stock baseline directory for `manifold_tube` donor lookups
            stock_dir = tmpdir / 'stock-baseline'
            stock_dir.mkdir(parents=True, exist_ok=True)
            steps_total = sum(m['steps'] for m in fit_members)
            q_total = sum(m['question'] for m in fit_members)
            teacher_override = {
                e.name: (model.w(e.name) + 0.04 * torch.sin(torch.arange(model.w(e.name).numel()).reshape(model.w(e.name).shape).float()))
                for e in model.entries
                if e.eligible and not e.name.startswith('blk.0.attn') and e.name != 'token_embd.weight'
            }

            merges_w: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
            merges_c: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
            turns_stock = np.zeros((len(order), steps_total + q_total, width), dtype=np.float32)
            gains_stock = np.zeros((len(order), steps_total + q_total), dtype=np.float32)
            # Clean donor rows sit at indices [12..23] in stock_dir!
            c_offset = sum(m['steps'] for m in wrong_members)
            with torch.no_grad():
                row_ptr = 0
                for mi, m in enumerate(wrong_members):
                    toks = list(m['tokens']) + list(m['recorded'])[:-1]
                    st_in, st_out = model.raw_forward(toks, use_checkpoint=False)
                    merges_w[m['id']] = ([t.numpy().copy() for t in st_in], [t.numpy().copy() for t in st_out])
                    pos_t = torch.arange(m['question'], m['question'] + m['steps'], dtype=torch.long)
                    for pos_i, layer_i, kind_i in order:
                        mi_idx = 3 * layer_i + (0 if kind_i == 'attention' else 1)
                        tt, ll = lhp._merge_io_turn_gain(st_in[mi_idx][pos_t], st_out[mi_idx][pos_t])
                        turns_stock[pos_i, row_ptr:row_ptr + m['steps']] = tt.numpy()
                        gains_stock[pos_i, row_ptr:row_ptr + m['steps']] = ll.numpy()
                    row_ptr += m['steps']
                for ci, m in enumerate(clean_members):
                    toks = list(m['tokens']) + list(m['recorded'])[:-1]
                    st_in, st_out = model.raw_forward(toks, use_checkpoint=False)
                    tg_in, tg_out = model.raw_forward(toks, override=teacher_override, use_checkpoint=False)
                    merges_c[m['id']] = ([t.numpy().copy() for t in st_in], [t.numpy().copy() for t in st_out])
                    pos_t = torch.arange(m['question'], m['question'] + m['steps'], dtype=torch.long)
                    for pos_i, layer_i, kind_i in order:
                        mi_idx = 3 * layer_i + (0 if kind_i == 'attention' else 1)
                        # Make spotless clean donor turns sit around teacher's turns so wrong steps lie outside hull!
                        tt, ll = lhp._merge_io_turn_gain(tg_in[mi_idx][pos_t], tg_out[mi_idx][pos_t])
                        turns_stock[pos_i, row_ptr:row_ptr + m['steps']] = tt.numpy()
                        gains_stock[pos_i, row_ptr:row_ptr + m['steps']] = ll.numpy()
                    row_ptr += m['steps']

            for pos_i, layer_i, kind_i in order:
                turns_stock[pos_i].astype('<f4').tofile(stock_dir / f'turn-{kind_i}-{layer_i}.f32')
                gains_stock[pos_i].astype('<f4').tofile(stock_dir / f'gain-{kind_i}-{layer_i}.f32')

            targets_by_pos: dict[int, list[lhp.LayerwiseBlockTarget]] = {pos_i: [] for pos_i, _, _ in order}
            radii_by_pos: dict[int, lhp.LayerwiseManifoldRadii] = {}
            donor_rows_mat = np.array([[c_offset + 3 * c + s for c in range(len(clean_members))] for s in range(3)], dtype=np.int64)
            for pos_i, layer_i, kind_i in order:
                if pos_i == 0:
                    continue
                radii_by_pos[pos_i] = lhp.LayerwiseManifoldRadii(
                    spread_t=0.1,
                    spread_l=0.1,
                    r_hull_turn=0.005,
                    r_hull_gain=0.005,
                )
                for wi, m in enumerate(wrong_members):
                    pos_t = torch.arange(m['question'], m['question'] + m['steps'], dtype=torch.long)
                    omega = torch.full((m['steps'],), 1.0 / float(len(wrong_members) * m['steps']), dtype=torch.float32)
                    st_t = torch.from_numpy(turns_stock[pos_i, wi * 3:(wi + 1) * 3].copy())
                    tg_t = torch.from_numpy(turns_stock[pos_i, donor_rows_mat].mean(axis=1).astype(np.float32))
                    tg_l = torch.from_numpy(gains_stock[pos_i, donor_rows_mat].mean(axis=1).astype(np.float32))
                    targets_by_pos[pos_i].append(lhp.LayerwiseBlockTarget(
                        member_id=m['id'],
                        member_index=wi,
                        block_pos=pos_i,
                        seq_positions=pos_t,
                        omega=omega,
                        sqrt_wt_turn=torch.sqrt(omega / 0.1)[:, None],
                        sqrt_wt_gain=torch.sqrt(omega / 0.1),
                        stock_turn=st_t,
                        target_turn=tg_t,
                        target_gain=tg_l,
                        donor_global_rows=donor_rows_mat.copy(),
                    ))

            build_path = tmpdir / 'pass-1' / 'build.jsonl'
            sweep = lhp.run_causal_layerwise_pass(
                pass_idx=1,
                model=model,
                ef_state=ef_state,
                working_model=gguf_path,
                wrong_members=wrong_members,
                order=order,
                targets_by_pos=targets_by_pos,
                load_member_merges=lambda mid: merges_w[mid],
                build_jsonl_path=build_path,
                cg_iters=6,
                hutch_probes=4,
                target_mode='manifold_tube',
                stock_baseline_dir=stock_dir,
                steps_total=steps_total,
                q_total=q_total,
                radii_by_pos=radii_by_pos,
                clean_members=clean_members,
                load_clean_merges=lambda cid: merges_c[cid],
                clean_fisher_beta_mult=1.0,
                clean_microbatch=2,
                hull_iters=60,
            )

            self.assertEqual(sweep['target_mode'], 'manifold_tube')
            self.assertTrue(sweep['clean_fisher_enabled'])
            self.assertGreater(sweep['blocks_written'], 0)
            self.assertGreater(sweep['median_beta_eff'], 0.0)
            self.assertTrue(math.isfinite(sweep['median_beta_eff']))
            self.assertLess(sweep['max_error_feedback_conservation_err'], 1e-12)
            # Control C1 untouched!
            for n, prev in c0_before.items():
                self.assertTrue(np.array_equal(ef_state.stored[n], prev))
            # Written rows carry Lean (j) & Clean-Fisher diagnostics (beta_eff, best_cv_wrong, best_cv_clean, tube_active_any_frac)
            rows = [json.loads(ln) for ln in build_path.read_text(encoding='utf-8').splitlines() if ln.strip()]
            written_rows = [r for r in rows if r.get('written')]
            self.assertGreater(len(written_rows), 0)
            for r in written_rows:
                self.assertGreater(float(r['beta_eff']), 0.0)
                self.assertIn('best_cv_wrong', r)
                self.assertIn('best_cv_clean', r)
                self.assertIn('tube_active_any_frac', r)
                self.assertGreaterEqual(float(r['post_corr_drift_rms']), 0.0)

    def test_real_gemma4_core69_output_only_scope_disjoint_and_0a_untouched(self):
        tensors = json.loads((ROOT / 'studies/04-round-2-overlap/runs/sent-overlap/wrong-inputs/tensors.json').read_text())
        arch_path = ROOT / 'records/development/2026-11-12-path-forward/torch-forward/architecture.json'
        if not arch_path.is_file():
            arch_path = ROOT / 'studies/04-round-2-overlap/runs/functional-layout-original/source-records/architecture.json'
        arch = json.loads(arch_path.read_text())
        entries = g4.classify_inventory(tensors, arch, [1, 2, 10, 42])

        class _StubModel:
            def __init__(self):
                self.layers = int(arch['layers'])
                self.keys_from = self.layers - int(arch['layers_sharing_keys'])
                self.entry_by_name = {e.name: e for e in entries}

        stub = _StubModel()
        with self.assertRaises(ValueError):
            lhp.block_participating_tensors(stub, 1, 'attention', tensor_scope='invalid_scope')

        self.assertEqual(
            lhp.block_participating_tensors(stub, 0, 'attention', tensor_scope='core69_output_only'),
            (),
        )
        seen: list[str] = []
        for l in range(stub.layers):
            for kind in ('attention', 'feedforward'):
                blk = lhp.block_participating_tensors(stub, l, kind, tensor_scope='core69_output_only')
                if l == 0 and kind == 'attention':
                    self.assertEqual(blk, ())
                elif kind == 'attention':
                    self.assertEqual(blk, (f'blk.{l}.attn_output.weight',))
                else:
                    self.assertEqual(blk, (f'blk.{l}.ffn_down.weight',))
                seen.extend(blk)

        self.assertEqual(len(seen), 69)
        self.assertEqual(len(set(seen)), 69)
        for name in seen:
            self.assertTrue(name.endswith('.attn_output.weight') or name.endswith('.ffn_down.weight'))
            self.assertNotEqual(name, 'blk.0.attn_output.weight')

    def test_core69_precache_zero_ulp_primal_vjp_jvp_parity(self):
        with tempfile.TemporaryDirectory() as td:
            gguf_path, tensors_meta, arch = _build_tiny_gemma4_gguf(Path(td), seed=71)
            tokens = [1, 4, 7, 11, 15, 3, 9, 2]
            model = g4.Gemma4TraceModel(
                gguf_path, tensors_meta, arch, sorted(set(tokens)), device='cpu', resident_on_device=True
            )
            positions = torch.tensor([2, 5, 7], dtype=torch.long)
            length = len(tokens)
            torch.manual_seed(73)
            x = torch.randn(length, arch['width'], dtype=torch.float32)

            # 1. FFN pre-down parity (primal, VJP, JVP)
            x_sub = x.index_select(0, positions)
            down_name = 'blk.1.ffn_down.weight'
            w_post_ffw = model.w('blk.1.post_ffw_norm.weight').detach()
            act_sub = lhp._ffn_pre_down(model, 1, x_sub).detach()

            w_leaf1 = (model.w(down_name) + 0.03 * torch.randn_like(model.w(down_name))).detach().requires_grad_(True)
            w_leaf2 = w_leaf1.detach().clone().requires_grad_(True)
            out_full = model.feed_forward(1, x_sub, {down_name: w_leaf1})
            out_fast = g4.rms_norm(F.linear(act_sub, w_leaf2), w_post_ffw, model.norm_eps)
            self.assertLess(float((out_full - out_fast).abs().max().item()), 1e-7)

            v_cot = torch.randn_like(out_full)
            (g_full,) = torch.autograd.grad((out_full.double() * v_cot.double()).sum(), (w_leaf1,))
            (g_fast,) = torch.autograd.grad((out_fast.double() * v_cot.double()).sum(), (w_leaf2,))
            self.assertLess(float((g_full - g_fast).abs().max().item()), 1e-7)

            d_tan = torch.randn_like(w_leaf1.detach())
            with torch.no_grad(), forward_ad.dual_level():
                dual_w = forward_ad.make_dual(w_leaf1.detach(), d_tan)
                p1, t1 = forward_ad.unpack_dual(model.feed_forward(1, x_sub, {down_name: dual_w}))
                p2, t2 = forward_ad.unpack_dual(g4.rms_norm(F.linear(act_sub, dual_w), w_post_ffw, model.norm_eps))
                self.assertLess(float((p1 - p2).abs().max().item()), 1e-7)
                self.assertLess(float((t1 - t2).abs().max().item()), 1e-7)

            # 2. Attention pre-output parity (primal, VJP, JVP)
            k_l, v_l = model.keys(1, x, length)
            ao_name = 'blk.1.attn_output.weight'
            w_post_attn = model.w('blk.1.post_attention_norm.weight').detach()
            mx_sub = lhp._attn_pre_output_at_positions(model, 1, x_sub, positions, length, k_l, v_l).detach()

            ao_leaf1 = (model.w(ao_name) + 0.03 * torch.randn_like(model.w(ao_name))).detach().requires_grad_(True)
            ao_leaf2 = ao_leaf1.detach().clone().requires_grad_(True)
            a_full = model.attention_at_positions(1, x_sub, positions, length, k_l, v_l, {ao_name: ao_leaf1})
            a_fast = g4.rms_norm(F.linear(mx_sub, ao_leaf2), w_post_attn, model.norm_eps)
            self.assertLess(float((a_full - a_fast).abs().max().item()), 1e-7)

            v_acot = torch.randn_like(a_full)
            (ga_full,) = torch.autograd.grad((a_full.double() * v_acot.double()).sum(), (ao_leaf1,))
            (ga_fast,) = torch.autograd.grad((a_fast.double() * v_acot.double()).sum(), (ao_leaf2,))
            self.assertLess(float((ga_full - ga_fast).abs().max().item()), 1e-7)

            da_tan = torch.randn_like(ao_leaf1.detach())
            with torch.no_grad(), forward_ad.dual_level():
                dual_ao = forward_ad.make_dual(ao_leaf1.detach(), da_tan)
                pa1, ta1 = forward_ad.unpack_dual(
                    model.attention_at_positions(1, x_sub, positions, length, k_l, v_l, {ao_name: dual_ao})
                )
                pa2, ta2 = forward_ad.unpack_dual(g4.rms_norm(F.linear(mx_sub, dual_ao), w_post_attn, model.norm_eps))
                self.assertLess(float((pa1 - pa2).abs().max().item()), 1e-7)
                self.assertLess(float((ta1 - ta2).abs().max().item()), 1e-7)

    def test_core69_prose_bg_fisher_and_strict_fold_isolated_cv_lean_m7(self):
        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            gguf_path, tensors_meta, arch = _build_tiny_gemma4_gguf(tmpdir, seed=89)
            layers = arch['layers']
            width = arch['width']
            order = [(2 * l + (0 if k == 'attention' else 1), l, k) for l in range(layers) for k in ('attention', 'ffn')]

            wrong_members = [
                dict(id=f'w{i}', correct=False, question=3, steps=3, tokens=[1, 2 + i, 5], recorded=[7 + i, 10 + i, 13 + i, 16 + i])
                for i in range(4)
            ]
            clean_members = [
                dict(id=f'c{i}', correct=True, question=3, steps=3, tokens=[2, 3 + i, 6], recorded=[8 + i, 11 + i, 14 + i, 17 + i])
                for i in range(4)
            ]
            bg_members = [
                dict(id=f'bg{i}', question=2, steps=3, tokens=[3, 4 + i], recorded=[9 + i, 12 + i, 15 + i, 18 + i])
                for i in range(4)
            ]
            fit_members = wrong_members + clean_members
            all_seq = fit_members + bg_members
            active_ids = sorted({
                int(tok) for m in all_seq for tok in (list(m['tokens']) + list(m['recorded'])[:-1])
            })
            model = g4.Gemma4TraceModel(
                gguf_path, tensors_meta, arch, active_ids, device='cpu', resident_on_device=True
            )
            ef_state = g4.BF16ErrorFeedbackState(gguf_path, model.entries)

            core_names = {
                n
                for _, l, k in order
                for n in lhp.block_participating_tensors(model, l, k, tensor_scope='core69_output_only')
            }
            self.assertEqual(len(core_names), 2 * layers - 1)
            frozen_before = {
                n: arr.copy()
                for n, arr in ef_state.stored.items()
                if n not in core_names
            }
            self.assertGreater(len(frozen_before), 10)

            stock_dir = tmpdir / 'stock-baseline'
            stock_dir.mkdir(parents=True, exist_ok=True)
            steps_total = sum(m['steps'] for m in fit_members)
            q_total = sum(m['question'] for m in fit_members)
            teacher_override = {
                n: (model.w(n) + 0.05 * torch.sin(torch.arange(model.w(n).numel()).reshape(model.w(n).shape).float()))
                for n in core_names
            }

            merges_w: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
            merges_c: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
            merges_bg: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
            turns_stock = np.zeros((len(order), steps_total + q_total, width), dtype=np.float32)
            gains_stock = np.zeros((len(order), steps_total + q_total), dtype=np.float32)
            c_offset = sum(m['steps'] for m in wrong_members)
            with torch.no_grad():
                row_ptr = 0
                for m in wrong_members:
                    toks = list(m['tokens']) + list(m['recorded'])[:-1]
                    st_in, st_out = model.raw_forward(toks, use_checkpoint=False)
                    merges_w[m['id']] = ([t.numpy().copy() for t in st_in], [t.numpy().copy() for t in st_out])
                    pos_t = torch.arange(m['question'], m['question'] + m['steps'], dtype=torch.long)
                    for pos_i, layer_i, kind_i in order:
                        mi_idx = 3 * layer_i + (0 if kind_i == 'attention' else 1)
                        tt, ll = lhp._merge_io_turn_gain(st_in[mi_idx][pos_t], st_out[mi_idx][pos_t])
                        turns_stock[pos_i, row_ptr:row_ptr + m['steps']] = tt.numpy()
                        gains_stock[pos_i, row_ptr:row_ptr + m['steps']] = ll.numpy()
                    row_ptr += m['steps']
                for m in clean_members:
                    toks = list(m['tokens']) + list(m['recorded'])[:-1]
                    st_in, st_out = model.raw_forward(toks, use_checkpoint=False)
                    tg_in, tg_out = model.raw_forward(toks, override=teacher_override, use_checkpoint=False)
                    merges_c[m['id']] = ([t.numpy().copy() for t in st_in], [t.numpy().copy() for t in st_out])
                    pos_t = torch.arange(m['question'], m['question'] + m['steps'], dtype=torch.long)
                    for pos_i, layer_i, kind_i in order:
                        mi_idx = 3 * layer_i + (0 if kind_i == 'attention' else 1)
                        tt, ll = lhp._merge_io_turn_gain(tg_in[mi_idx][pos_t], tg_out[mi_idx][pos_t])
                        turns_stock[pos_i, row_ptr:row_ptr + m['steps']] = tt.numpy()
                        gains_stock[pos_i, row_ptr:row_ptr + m['steps']] = ll.numpy()
                    row_ptr += m['steps']
                for m in bg_members:
                    toks = list(m['tokens']) + list(m['recorded'])[:-1]
                    st_in, st_out = model.raw_forward(toks, use_checkpoint=False)
                    merges_bg[m['id']] = ([t.numpy().copy() for t in st_in], [t.numpy().copy() for t in st_out])

            for pos_i, layer_i, kind_i in order:
                turns_stock[pos_i].astype('<f4').tofile(stock_dir / f'turn-{kind_i}-{layer_i}.f32')
                gains_stock[pos_i].astype('<f4').tofile(stock_dir / f'gain-{kind_i}-{layer_i}.f32')

            # Check canonical_half0_cv_fold_mask alternating split (Fold 0 = w0,w2,c0,c2; Fold 1 = w1,w3,c1,c3)
            cv_mask = lhp.canonical_half0_cv_fold_mask(fit_members)
            self.assertEqual([bool(x) for x in cv_mask], [True, False, True, False, True, False, True, False])

            def _make_fold_targets(w_slots: list[int], c_slots: list[int]):
                t_map: dict[int, list[lhp.LayerwiseBlockTarget]] = {pos_i: [] for pos_i, _, _ in order}
                r_map: dict[int, lhp.LayerwiseManifoldRadii] = {}
                don_mat = np.array([[c_offset + 3 * cs + s for cs in c_slots] for s in range(3)], dtype=np.int64)
                for pos_i, _, _ in order:
                    if pos_i == 0:
                        continue
                    r_map[pos_i] = lhp.LayerwiseManifoldRadii(
                        spread_t=0.1,
                        spread_l=0.1,
                        r_hull_turn=0.004,
                        r_hull_gain=0.004,
                    )
                    for wi in w_slots:
                        m = wrong_members[wi]
                        pos_t = torch.arange(m['question'], m['question'] + m['steps'], dtype=torch.long)
                        omega = torch.full((m['steps'],), 1.0 / float(len(w_slots) * m['steps']), dtype=torch.float32)
                        st_t = torch.from_numpy(turns_stock[pos_i, wi * 3:(wi + 1) * 3].copy())
                        tg_t = torch.from_numpy(turns_stock[pos_i, don_mat].mean(axis=1).astype(np.float32))
                        tg_l = torch.from_numpy(gains_stock[pos_i, don_mat].mean(axis=1).astype(np.float32))
                        t_map[pos_i].append(lhp.LayerwiseBlockTarget(
                            member_id=m['id'],
                            member_index=wi,
                            block_pos=pos_i,
                            seq_positions=pos_t,
                            omega=omega,
                            sqrt_wt_turn=torch.sqrt(omega / 0.1)[:, None],
                            sqrt_wt_gain=torch.sqrt(omega / 0.1),
                            stock_turn=st_t,
                            target_turn=tg_t,
                            target_gain=tg_l,
                            donor_global_rows=don_mat.copy(),
                        ))
                return t_map, r_map

            targets_full, radii_full = _make_fold_targets([0, 1, 2, 3], [0, 1, 2, 3])
            targets_f0, radii_f0 = _make_fold_targets([0, 2], [0, 2])
            targets_f1, radii_f1 = _make_fold_targets([1, 3], [1, 3])
            # Verify zero cross-fold clean donor rows in Fold 0 and Fold 1!
            f0_clean_rows = {c_offset + 3 * cs + s for cs in (0, 2) for s in range(3)}
            f1_clean_rows = {c_offset + 3 * cs + s for cs in (1, 3) for s in range(3)}
            self.assertTrue(f0_clean_rows.isdisjoint(f1_clean_rows))
            for bt in targets_f0[1]:
                self.assertTrue(set(bt.donor_global_rows.reshape(-1).tolist()).issubset(f0_clean_rows))
            for bt in targets_f1[1]:
                self.assertTrue(set(bt.donor_global_rows.reshape(-1).tolist()).issubset(f1_clean_rows))

            fold_isolated_targets = dict(
                cv_half_mask=[bool(x) for x in cv_mask],
                fold0=dict(fit_indices=[0, 2, 4, 6], targets_by_pos=targets_f0, radii_by_pos=radii_f0, meta={}),
                fold1=dict(fit_indices=[1, 3, 5, 7], targets_by_pos=targets_f1, radii_by_pos=radii_f1, meta={}),
            )

            build_path = tmpdir / 'pass-1' / 'build.jsonl'
            sweep = lhp.run_causal_layerwise_pass(
                pass_idx=1,
                model=model,
                ef_state=ef_state,
                working_model=gguf_path,
                wrong_members=wrong_members,
                order=order,
                targets_by_pos=targets_full,
                load_member_merges=lambda mid: merges_w[mid],
                build_jsonl_path=build_path,
                cg_iters=6,
                hutch_probes=4,
                target_mode='manifold_tube',
                tensor_scope='core69_output_only',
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
            )

            self.assertEqual(sweep['tensor_scope'], 'core69_output_only')
            self.assertTrue(sweep['clean_fisher_enabled'])
            self.assertTrue(sweep['bg_fisher_enabled'])
            self.assertTrue(sweep['strict_fold_isolated_cv'])
            self.assertGreater(sweep['blocks_written'], 0)
            self.assertGreater(sweep['median_beta_eff'], 0.0)
            self.assertGreater(sweep['median_beta_bg_eff'], 0.0)
            self.assertEqual(sweep['median_norm_scale_dw_share'], 0.0)
            self.assertEqual(sweep['max_norm_scale_dw_share'], 0.0)
            self.assertLess(sweep['max_error_feedback_conservation_err'], 1e-12)

            # EVERY non-core tensor (0a, token_embd, ALL PLE inp_gate/proj/post_norm, ALL 1D norms & scales, ALL Q/K/V/gate/up) untouched!
            for n, prev in frozen_before.items():
                self.assertTrue(np.array_equal(ef_state.stored[n], prev), msg=f'frozen tensor modified: {n}')

            rows = [json.loads(ln) for ln in build_path.read_text(encoding='utf-8').splitlines() if ln.strip()]
            written_rows = [r for r in rows if r.get('written')]
            self.assertGreater(len(written_rows), 0)
            for r in written_rows:
                self.assertEqual(int(r['tensors_in_block']), 1)
                self.assertEqual(int(r['tensors_changed']), 1)
                self.assertGreater(float(r['beta_eff']), 0.0)
                self.assertGreater(float(r['beta_bg_eff']), 0.0)
                self.assertIn('best_cv_bg', r)
                self.assertGreaterEqual(float(r['post_bg_drift_rms']), 0.0)

    def test_stock_deadzone_moreau_gradient_nan_safety_and_majorization_lean_r9(self):
        torch.manual_seed(20261212)
        d_dim = 32
        n_rows = 24
        st_t = torch.randn(n_rows, d_dim, dtype=torch.float64) * 0.25
        st_l = torch.randn(n_rows, dtype=torch.float64) * 0.08
        r_t = 0.05
        r_l = 0.015
        swt = 0.42
        swl = 1.15

        # 1. Exact zero primal & NaN-free zero autograd gradient at dt == 0 and strictly inside ball.
        t_in = (st_t + torch.randn_like(st_t) * 0.002).detach().clone().requires_grad_(True)
        l_in = (st_l + torch.randn_like(st_l) * 0.001).detach().clone().requires_grad_(True)
        # Force row 0 to be bit-exact dt == 0, dl == 0!
        with torch.no_grad():
            t_in[0].copy_(st_t[0])
            l_in[0].copy_(st_l[0])
        et_zero, el_zero = lhp.apply_stock_deadzone_turn_gain(t_in, l_in, st_t, st_l, r_t, r_l, swt, swl)
        self.assertEqual(float(et_zero.abs().max().item()), 0.0)
        self.assertEqual(float(el_zero.abs().max().item()), 0.0)
        gt_zero, gl_zero = torch.autograd.grad(0.5 * (et_zero.square().sum() + el_zero.square().sum()), (t_in, l_in))
        self.assertTrue(bool(torch.isfinite(gt_zero).all().item()))
        self.assertTrue(bool(torch.isfinite(gl_zero).all().item()))
        self.assertEqual(float(gt_zero.abs().max().item()), 0.0)
        self.assertEqual(float(gl_zero.abs().max().item()), 0.0)

        # 2. Moreau chain-rule VJP parity: autograd(0.5*||e^dz(W)||^2) == J_unc^T e^dz(W_base) == finite diff.
        w_mat = torch.randn(16, 20, dtype=torch.float64, requires_grad=True)
        x_in = torch.randn(n_rows, 20, dtype=torch.float64)
        proj_p = torch.randn(d_dim, 16, dtype=torch.float64)
        inc = torch.randn(n_rows, d_dim, dtype=torch.float64) * 3.0

        def _fwd(w_arg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            mrg = inc + (x_in @ w_arg.T) @ proj_p.T
            return lhp._merge_io_turn_gain(inc, mrg)

        t1, l1 = _fwd(w_mat)
        et1, el1 = lhp.apply_stock_deadzone_turn_gain(t1, l1, st_t, st_l, r_t, r_l, swt, swl)
        g_direct, = torch.autograd.grad(0.5 * (et1.square().sum() + el1.square().sum()), w_mat)

        with torch.no_grad():
            t0, l0 = _fwd(w_mat.detach())
            et0, el0 = lhp.apply_stock_deadzone_turn_gain(t0, l0, st_t, st_l, r_t, r_l, swt, swl)
        w2 = w_mat.detach().clone().requires_grad_(True)
        tu, lu = _fwd(w2)
        g_moreau, = torch.autograd.grad(((tu * swt) * et0).sum() + ((lu * swl) * el0).sum(), w2)
        self.assertLess(float((g_direct - g_moreau).abs().max().item()), 1e-13)

        v_dir = torch.randn_like(w_mat.detach())
        v_dir = v_dir / v_dir.norm()
        eps = 1e-7
        with torch.no_grad():
            tp, lp = _fwd(w_mat.detach() + eps * v_dir)
            ep_t, ep_l = lhp.apply_stock_deadzone_turn_gain(tp, lp, st_t, st_l, r_t, r_l, swt, swl)
            tm, lm = _fwd(w_mat.detach() - eps * v_dir)
            em_t, em_l = lhp.apply_stock_deadzone_turn_gain(tm, lm, st_t, st_l, r_t, r_l, swt, swl)
            fd = (
                0.5 * (ep_t.square().sum() + ep_l.square().sum())
                - 0.5 * (em_t.square().sum() + em_l.square().sum())
            ) / (2.0 * eps)
        self.assertLess(abs(float((g_moreau * v_dir).sum().item() - fd.item())), 1e-6)

        # 3. Universal 1-smooth quadratic majorization across Euclidean ball boundaries (Lean deadzone_sq_majorized).
        u_pts = st_t[:1] + torch.randn(256, d_dim, dtype=torch.float64) * 0.06
        du_pts = torch.randn(256, d_dim, dtype=torch.float64) * 0.06
        v_pts = st_l[0] + torch.randn(256, dtype=torch.float64) * 0.02
        dv_pts = torch.randn(256, dtype=torch.float64) * 0.02
        e_u0, e_v0 = lhp.apply_stock_deadzone_turn_gain(
            u_pts, v_pts, st_t[:1].expand_as(u_pts), st_l[:1].expand_as(v_pts), r_t, r_l, swt, swl
        )
        e_u1, e_v1 = lhp.apply_stock_deadzone_turn_gain(
            u_pts + du_pts, v_pts + dv_pts, st_t[:1].expand_as(u_pts), st_l[:1].expand_as(v_pts), r_t, r_l, swt, swl
        )
        maj_t = (e_u0 + du_pts * swt).square().sum(dim=-1) - e_u1.square().sum(dim=-1)
        maj_l = (e_v0 + dv_pts * swl).square() - e_v1.square()
        self.assertGreaterEqual(float(maj_t.min().item()), -1e-13)
        self.assertGreaterEqual(float(maj_l.min().item()), -1e-13)

    def test_stock_loo_deadzone_radii_and_multipass_restoring_pull_lean_r9ab(self):
        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            gguf_path, tensors_meta, arch = _build_tiny_gemma4_gguf(tmpdir, seed=103)
            layers = arch['layers']
            width = arch['width']
            order = [(2 * l + (0 if k == 'attention' else 1), l, k) for l in range(layers) for k in ('attention', 'ffn')]

            wrong_members = [
                dict(id=f'w{i}', correct=False, question=3, steps=3, tokens=[1, 2 + i, 5], recorded=[7 + i, 10 + i, 13 + i, 16 + i])
                for i in range(4)
            ]
            clean_members = [
                dict(id=f'c{i}', correct=True, question=3, steps=3, tokens=[2, 3 + i, 6], recorded=[8 + i, 11 + i, 14 + i, 17 + i])
                for i in range(4)
            ]
            bg_members = [
                dict(id=f'bg{i}', question=2, steps=3, tokens=[3, 4 + i], recorded=[9 + i, 12 + i, 15 + i, 18 + i])
                for i in range(4)
            ]
            fit_members = wrong_members + clean_members
            all_seq = fit_members + bg_members
            active_ids = sorted({
                int(tok) for m in all_seq for tok in (list(m['tokens']) + list(m['recorded'])[:-1])
            })
            model0 = g4.Gemma4TraceModel(
                gguf_path, tensors_meta, arch, active_ids, device='cpu', resident_on_device=True
            )
            core_names = {
                n
                for _, l, k in order
                for n in lhp.block_participating_tensors(model0, l, k, tensor_scope='core69_output_only')
            }

            stock_dir = tmpdir / 'stock-baseline'
            stock_bg_dir = tmpdir / 'stock-bg'
            stock_dir.mkdir(parents=True, exist_ok=True)
            stock_bg_dir.mkdir(parents=True, exist_ok=True)
            steps_total = sum(m['steps'] for m in fit_members)
            q_total = sum(m['question'] for m in fit_members)
            bg_steps_total = sum(m['steps'] for m in bg_members)
            bg_q_total = sum(m['question'] for m in bg_members)

            teacher_override = {
                n: (model0.w(n) + 0.08 * torch.sin(torch.arange(model0.w(n).numel()).reshape(model0.w(n).shape).float()))
                for n in core_names
            }
            # Deliberately perturb clean/bg pass-start state slightly away from Stock W0 to test Pass-2 restoring pull!
            drifted_override = {
                n: (model0.w(n) + 0.04 * torch.cos(torch.arange(model0.w(n).numel()).reshape(model0.w(n).shape).float()))
                for n in core_names
            }

            turns_stock = np.zeros((len(order), steps_total + q_total, width), dtype=np.float32)
            gains_stock = np.zeros((len(order), steps_total + q_total), dtype=np.float32)
            turns_bg_stock = np.zeros((len(order), bg_steps_total + bg_q_total, width), dtype=np.float32)
            gains_bg_stock = np.zeros((len(order), bg_steps_total + bg_q_total), dtype=np.float32)
            c_offset = sum(m['steps'] for m in wrong_members)

            with torch.no_grad():
                row_ptr = 0
                for m in wrong_members:
                    toks = list(m['tokens']) + list(m['recorded'])[:-1]
                    st_in, st_out = model0.raw_forward(toks, use_checkpoint=False)
                    pos_t = torch.arange(m['question'], m['question'] + m['steps'], dtype=torch.long)
                    for pos_i, layer_i, kind_i in order:
                        mi_idx = 3 * layer_i + (0 if kind_i == 'attention' else 1)
                        tt, ll = lhp._merge_io_turn_gain(st_in[mi_idx][pos_t], st_out[mi_idx][pos_t])
                        turns_stock[pos_i, row_ptr:row_ptr + m['steps']] = tt.numpy()
                        gains_stock[pos_i, row_ptr:row_ptr + m['steps']] = ll.numpy()
                    row_ptr += m['steps']
                for m in clean_members:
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

            # Write immutable Pass-0 Stock clean + bg baselines to disk, then overwrite wrong-target donor rows with teacher targets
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
                    r_map[pos_i] = lhp.LayerwiseManifoldRadii(
                        spread_t=0.05,
                        spread_l=0.05,
                        r_hull_turn=0.006,
                        r_hull_gain=0.002,
                    )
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

            dz_full = lhp.compute_stock_deadzone_radii_table(
                order=order, radii_by_pos=radii_full, n_clean_subset=4,
                stock_bg_dir=stock_bg_dir, bg_members_full=bg_members, bg_subset_indices=[0, 1, 2, 3], width=width,
            )
            dz_f0 = lhp.compute_stock_deadzone_radii_table(
                order=order, radii_by_pos=radii_f0, n_clean_subset=2,
                stock_bg_dir=stock_bg_dir, bg_members_full=bg_members, bg_subset_indices=[0, 2], width=width,
            )
            dz_f1 = lhp.compute_stock_deadzone_radii_table(
                order=order, radii_by_pos=radii_f1, n_clean_subset=2,
                stock_bg_dir=stock_bg_dir, bg_members_full=bg_members, bg_subset_indices=[1, 3], width=width,
            )
            self.assertAlmostEqual(dz_full[1].r_dz_clean_turn, 0.006 / 2.0, places=9)
            self.assertAlmostEqual(dz_f0[1].r_dz_clean_turn, 0.006 / (2.0 ** 0.5), places=9)
            self.assertGreater(dz_full[1].r_dz_bg_turn, 0.0)

            # Start from drifted Pass-2 state (drifted_override installed) and verify Stock-Dead-Zone engages restoring pull!
            gguf_dz = tmpdir / 'working-dz.gguf'
            import shutil
            shutil.copy2(gguf_path, gguf_dz)
            m_dz = g4.Gemma4TraceModel(gguf_dz, tensors_meta, arch, active_ids, device='cpu', resident_on_device=True)
            ef_dz = g4.BF16ErrorFeedbackState(gguf_dz, m_dz.entries)
            delta_drift = {n: (drifted_override[n] - m_dz.w(n)).double() for n in core_names}
            ef_dz.apply_and_install(gguf_dz, delta_drift, 1.0, names=tuple(core_names))
            m_dz.reload_from_cpu_dict(ef_dz.stored)
            frozen_snap = {n: arr.copy() for n, arr in ef_dz.stored.items() if n not in core_names}

            merges_w2, merges_c2, merges_bg2 = {}, {}, {}
            with torch.no_grad():
                for m in wrong_members:
                    si, so = m_dz.raw_forward(list(m['tokens']) + list(m['recorded'])[:-1], use_checkpoint=False)
                    merges_w2[m['id']] = ([t.numpy().copy() for t in si], [t.numpy().copy() for t in so])
                for m in clean_members:
                    si, so = m_dz.raw_forward(list(m['tokens']) + list(m['recorded'])[:-1], use_checkpoint=False)
                    merges_c2[m['id']] = ([t.numpy().copy() for t in si], [t.numpy().copy() for t in so])
                for m in bg_members:
                    si, so = m_dz.raw_forward(list(m['tokens']) + list(m['recorded'])[:-1], use_checkpoint=False)
                    merges_bg2[m['id']] = ([t.numpy().copy() for t in si], [t.numpy().copy() for t in so])

            build_dz = tmpdir / 'pass-2-dz' / 'build.jsonl'
            sweep_dz = lhp.run_causal_layerwise_pass(
                pass_idx=2,
                model=m_dz,
                ef_state=ef_dz,
                working_model=gguf_dz,
                wrong_members=wrong_members,
                order=order,
                targets_by_pos=targets_full,
                load_member_merges=lambda mid: merges_w2[mid],
                build_jsonl_path=build_dz,
                cg_iters=6,
                hutch_probes=4,
                target_mode='manifold_tube',
                tensor_scope='core69_output_only',
                stock_baseline_dir=stock_dir,
                steps_total=steps_total,
                q_total=q_total,
                radii_by_pos=radii_full,
                clean_members=clean_members,
                load_clean_merges=lambda cid: merges_c2[cid],
                clean_fisher_beta_mult=1.0,
                clean_microbatch=2,
                bg_members=bg_members,
                load_bg_merges=lambda bid: merges_bg2[bid],
                bg_fisher_beta_mult=1.0,
                bg_microbatch=2,
                strict_fold_isolated_cv=True,
                fold_isolated_targets=fold_isolated_targets,
                hull_iters=60,
                clean_bg_anchor_mode='stock_loo_deadzone',
                fit_members_full=fit_members,
                stock_bg_dir=stock_bg_dir,
                dz_radii_by_pos=dz_full,
                fold0_dz_radii_by_pos=dz_f0,
                fold1_dz_radii_by_pos=dz_f1,
            )
            self.assertEqual(sweep_dz['clean_bg_anchor_mode'], 'stock_loo_deadzone')
            self.assertGreater(sweep_dz['dz_restoring_blocks'], 0)
            for n, prev in frozen_snap.items():
                self.assertTrue(np.array_equal(ef_dz.stored[n], prev), msg=f'frozen tensor modified: {n}')
            rows_dz = [json.loads(ln) for ln in build_dz.read_text(encoding='utf-8').splitlines() if ln.strip()]
            self.assertTrue(any(float(r.get('loss_before_clean_dz', 0.0)) > 0.0 for r in rows_dz))

            # Track I-D (`stock_zero_deadzone`, Lean t1-t3): zero dead-zone radii `(0, 0, 0, 0)` exert immediate
            # restoring pull even on sub-r_dz clean/bg drift where `stock_loo_deadzone` has zero inside-ball residual!
            dz_zero = lhp.compute_stock_deadzone_radii_table(
                order=order, radii_by_pos=radii_full, n_clean_subset=4,
                stock_bg_dir=stock_bg_dir, bg_members_full=bg_members, bg_subset_indices=[0, 1, 2, 3],
                width=width, zero_deadzone=True,
            )
            for pos_i, _, _ in order:
                self.assertEqual(dz_zero[pos_i], lhp.StockDeadZoneRadii(0.0, 0.0, 0.0, 0.0))

            gguf_zdz = tmpdir / 'working-zdz.gguf'
            shutil.copy2(gguf_path, gguf_zdz)
            m_zdz = g4.Gemma4TraceModel(gguf_zdz, tensors_meta, arch, active_ids, device='cpu', resident_on_device=True)
            ef_zdz = g4.BF16ErrorFeedbackState(gguf_zdz, m_zdz.entries)
            # Install a tiny sub-r_dz drift (0.002 * cos, inside r_dz_clean_turn = 0.003 at early blocks!)
            sub_rdz_delta = {
                n: (0.002 * torch.cos(torch.arange(m_zdz.w(n).numel()).reshape(m_zdz.w(n).shape).double()))
                for n in core_names
            }
            ef_zdz.apply_and_install(gguf_zdz, sub_rdz_delta, 1.0, names=tuple(core_names))
            m_zdz.reload_from_cpu_dict(ef_zdz.stored)
            merges_wz, merges_cz, merges_bgz = {}, {}, {}
            with torch.no_grad():
                for m in wrong_members:
                    si, so = m_zdz.raw_forward(list(m['tokens']) + list(m['recorded'])[:-1], use_checkpoint=False)
                    merges_wz[m['id']] = ([t.numpy().copy() for t in si], [t.numpy().copy() for t in so])
                for m in clean_members:
                    si, so = m_zdz.raw_forward(list(m['tokens']) + list(m['recorded'])[:-1], use_checkpoint=False)
                    merges_cz[m['id']] = ([t.numpy().copy() for t in si], [t.numpy().copy() for t in so])
                for m in bg_members:
                    si, so = m_zdz.raw_forward(list(m['tokens']) + list(m['recorded'])[:-1], use_checkpoint=False)
                    merges_bgz[m['id']] = ([t.numpy().copy() for t in si], [t.numpy().copy() for t in so])

            build_zdz = tmpdir / 'pass-2-zdz' / 'build.jsonl'
            sweep_zdz = lhp.run_causal_layerwise_pass(
                pass_idx=2,
                model=m_zdz,
                ef_state=ef_zdz,
                working_model=gguf_zdz,
                wrong_members=wrong_members,
                order=order,
                targets_by_pos=targets_full,
                load_member_merges=lambda mid: merges_wz[mid],
                build_jsonl_path=build_zdz,
                ridge_grid=(0.1, 1.0, 10.0, 100.0),
                cg_iters=6,
                hutch_probes=4,
                target_mode='manifold_tube',
                tensor_scope='core69_output_only',
                stock_baseline_dir=stock_dir,
                steps_total=steps_total,
                q_total=q_total,
                radii_by_pos=radii_full,
                clean_members=clean_members,
                load_clean_merges=lambda cid: merges_cz[cid],
                clean_fisher_beta_mult=1.0,
                clean_microbatch=2,
                bg_members=bg_members,
                load_bg_merges=lambda bid: merges_bgz[bid],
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
            self.assertEqual(sweep_zdz['clean_bg_anchor_mode'], 'stock_zero_deadzone')
            self.assertGreater(sweep_zdz['dz_restoring_blocks'], 0)
            for n, prev in frozen_snap.items():
                self.assertTrue(np.array_equal(ef_zdz.stored[n], prev), msg=f'frozen tensor modified: {n}')
            rows_zdz = [json.loads(ln) for ln in build_zdz.read_text(encoding='utf-8').splitlines() if ln.strip()]
            self.assertEqual(rows_zdz[0]['matrix'], '0a')
            self.assertFalse(rows_zdz[0]['written'])
            for r in rows_zdz[1:]:
                self.assertEqual(float(r.get('r_dz_clean_turn', 0.0)), 0.0)
                self.assertEqual(float(r.get('r_dz_bg_turn', 0.0)), 0.0)
            self.assertTrue(any(float(r.get('clean_dz_active_frac', 0.0)) == 1.0 for r in rows_zdz[1:]))


if __name__ == '__main__':
    unittest.main()
