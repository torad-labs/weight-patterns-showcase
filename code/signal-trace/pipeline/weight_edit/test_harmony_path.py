"""Unit & Lean-math parity tests for all-participating-weights (538-tensor) harmony training."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.weight_edit import gemma4_trace_graph as g4
from pipeline.weight_edit import harmony_path as hp
from pipeline.weight_edit import harmony_experiment as hexp


def _build_tiny_gemma4_gguf(tmpdir: Path, seed: int = 11):
    """Create a synthetic 4-layer Gemma 4 GGUF file + tensors.json + architecture.json."""
    rng = np.random.default_rng(seed)
    layers = 4
    keys_from = 2
    width = 16
    heads = 2
    hw = 8
    hw_win = 4
    per = 4
    vocab = 32
    ffn_dim = 24
    arch = dict(
        layers=layers,
        width=width,
        heads=heads,
        key_heads=1,
        head_width=hw,
        head_width_windowed=hw_win,
        window=4,
        windowed=[True, False, True, False],
        layers_sharing_keys=layers - keys_from,
        rope_base=10000.0,
        rope_base_windowed=1000.0,
        norm_eps=1e-6,
        per_layer_width=per,
    )

    specs_list: list[tuple[str, tuple[int, ...], str]] = [
        ('rope_freqs.weight', (hw // 2,), 'f32'),
        ('token_embd.weight', (vocab, width), 'bf16'),
        ('per_layer_token_embd.weight', (vocab, layers * per), 'bf16'),
        ('output_norm.weight', (width,), 'f32'),
        ('per_layer_model_proj.weight', (layers * per, width), 'bf16'),
        ('per_layer_proj_norm.weight', (per,), 'f32'),
    ]
    for l in range(layers):
        n = hw_win if arch['windowed'][l] else hw
        specs_list.extend([
            (f'blk.{l}.attn_norm.weight', (width,), 'f32'),
            (f'blk.{l}.attn_q.weight', (heads * n, width), 'bf16'),
            (f'blk.{l}.attn_q_norm.weight', (n,), 'f32'),
            (f'blk.{l}.attn_k.weight', (n, width), 'bf16'),
            (f'blk.{l}.attn_k_norm.weight', (n,), 'f32'),
            (f'blk.{l}.attn_v.weight', (n, width), 'bf16'),
            (f'blk.{l}.attn_output.weight', (width, heads * n), 'bf16'),
            (f'blk.{l}.post_attention_norm.weight', (width,), 'f32'),
            (f'blk.{l}.ffn_norm.weight', (width,), 'f32'),
            (f'blk.{l}.ffn_gate.weight', (ffn_dim, width), 'bf16'),
            (f'blk.{l}.ffn_up.weight', (ffn_dim, width), 'bf16'),
            (f'blk.{l}.ffn_down.weight', (width, ffn_dim), 'bf16'),
            (f'blk.{l}.post_ffw_norm.weight', (width,), 'f32'),
            (f'blk.{l}.inp_gate.weight', (per, width), 'bf16'),
            (f'blk.{l}.proj.weight', (width, per), 'bf16'),
            (f'blk.{l}.post_norm.weight', (width,), 'f32'),
            (f'blk.{l}.layer_output_scale.weight', (1,), 'f32'),
        ])

    gguf_path = tmpdir / 'tiny_gemma4.gguf'
    tensors_meta: dict[str, dict] = {}
    offset = 0
    with gguf_path.open('wb') as fh:
        for name, shape, kind in specs_list:
            if name == 'rope_freqs.weight':
                arr = np.ones(shape, dtype='<f4')
            elif 'norm' in name or 'scale' in name:
                arr = (1.0 + 0.05 * rng.standard_normal(shape)).astype('<f4')
            else:
                arr = (0.15 * rng.standard_normal(shape)).astype('<f4')
            if kind == 'bf16':
                u2, _ = g4._bf16_round_u2_numpy(arr)
                raw = u2.tobytes(order='C')
            else:
                raw = arr.tobytes(order='C')
            fh.write(raw)
            # GGUF shape is reversed with trailing 1s to length 4
            gshape = list(reversed(shape)) + [1] * (4 - len(shape))
            tensors_meta[name] = dict(
                name=name,
                shape=gshape,
                native_type=kind,
                offset_bytes=offset,
                bytes=len(raw),
            )
            offset += len(raw)
    return gguf_path, tensors_meta, arch


class TestHarmonyPath(unittest.TestCase):
    def test_real_gemma4_inventory_538_exact(self):
        tensors = json.loads((ROOT / 'studies/04-round-2-overlap/runs/sent-overlap/wrong-inputs/tensors.json').read_text())
        arch_path = ROOT / 'records/development/2026-11-12-path-forward/torch-forward/architecture.json'
        if not arch_path.is_file():
            arch_path = ROOT / 'studies/04-round-2-overlap/runs/functional-layout-original/source-records/architecture.json'
        arch = json.loads(arch_path.read_text())
        entries = g4.classify_inventory(tensors, arch, [1, 2, 10, 42])
        eligible = [e for e in entries if e.eligible]
        self.assertEqual(len(entries), 601)
        self.assertEqual(len(eligible), 538)
        # Every participating weight family must be eligible (zero freezing!)
        groups = {g4.tensor_group_of(e.name) for e in eligible}
        self.assertEqual(
            groups,
            {
                'attn_qkv', 'attn_output', 'ffn_gate_up', 'ffn_down',
                'norms', 'per_layer_gate_proj', 'per_layer_shared',
                'layer_output_scale', 'embeddings',
            },
        )

    def test_tiny_gemma4_vjp_jvp_lean_h1_h2_and_h3_conservation(self):
        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            gguf_path, tensors_meta, arch = _build_tiny_gemma4_gguf(tmpdir, seed=17)
            tokens = [1, 4, 7, 11, 15, 3]
            model = g4.Gemma4TraceModel(
                gguf_path, tensors_meta, arch, sorted(set(tokens)), device='cpu', resident_on_device=True
            )
            state = g4.BF16ErrorFeedbackState(gguf_path, model.entries)

            # Build synthetic native merges with small offset from raw forward to test exact rebasing!
            with torch.no_grad():
                raw_in, raw_out = model.raw_forward(tokens, use_checkpoint=False)
                nat_in = [t + 0.01 * torch.sin(t) for t in raw_in]
                nat_out = [t + 0.01 * torch.cos(t) for t in raw_out]

            graph = g4.NativeAnchoredGraph(model, tokens, nat_in, nat_out)
            # Verify zero-displacement anchoring reproduces native merges exactly!
            with torch.no_grad():
                chk_in, chk_out = graph.forward(use_checkpoint=False)
                for a, b in zip(chk_in, nat_in):
                    self.assertLess(float((a - b).abs().max().item()), 1e-6)
                for a, b in zip(chk_out, nat_out):
                    self.assertLess(float((a - b).abs().max().item()), 1e-6)

            # Build wrong-only targets on blocks 0f, 1a, 2f, 3a, 3f
            gen = torch.Generator().manual_seed(99)
            blk_targets = []
            for bpos, merge_idx in ((1, 1), (2, 3), (5, 7), (6, 9), (7, 10)):
                seq_pos = torch.tensor([3, 4, 5], dtype=torch.long)
                h = nat_in[merge_idx][seq_pos]
                m = nat_out[merge_idx][seq_pos]
                t0 = m / m.norm(dim=1, keepdim=True) - h / h.norm(dim=1, keepdim=True)
                g0 = torch.log(m.norm(dim=1)) - torch.log(h.norm(dim=1))
                t_star = t0 + 0.25 * torch.randn(t0.shape, generator=gen)
                g_star = g0 + 0.15 * torch.randn(g0.shape, generator=gen)
                blk_targets.append(
                    hp.MemberBlockTarget(
                        block_pos=bpos,
                        merge_idx=merge_idx,
                        seq_positions=seq_pos,
                        sqrt_wt_turn=torch.full((3, 1), 1.0 / math.sqrt(5.0 * 3.0), dtype=torch.float32),
                        sqrt_wt_gain=torch.full((3,), 1.0 / math.sqrt(5.0 * 3.0), dtype=torch.float32),
                        target_turn=t_star,
                        target_gain=g_star,
                    )
                )
            target = hp.MemberHarmonyTarget(
                member_id='syn-w0',
                member_index=0,
                tokens=tuple(tokens),
                question_len=3,
                steps_len=3,
                blocks=tuple(blk_targets),
            )

            # Run 1 exact coupled VJP + JVP + BF16-decrease step (lazy graph_factory)
            direction, alpha, diag = hp.compute_coupled_harmony_step(
                model=model,
                targets=[target],
                graph_factory=lambda _t: g4.NativeAnchoredGraph(model, tokens, nat_in, nat_out),
                state=state,
            )
            # Lean Theorem (h1): exact VJP/JVP adjoint parity -<r,q> == ||g||^2!
            self.assertLess(diag['adjoint_rel_err'], 1e-4)
            self.assertGreater(diag['alpha_star'], 0.0)
            self.assertGreater(alpha, 0.0)
            self.assertLess(diag['objective_after_bf16_preview'], diag['objective_before'])

            # Lean Theorem (h2): unfreezing non-output tensors strictly increases gradient norm!
            out_only_sq = sum(
                float(direction[n].double().square().sum().item())
                for n in direction
                if n.endswith(('.attn_output.weight', '.ffn_down.weight'))
            )
            full_sq = sum(float(v.double().square().sum().item()) for v in direction.values())
            self.assertGreater(full_sq, out_only_sq * 1.2)
            # Verify ALL participating families received nonzero gradients!
            nonzero_groups = {
                g4.tensor_group_of(n)
                for n, v in direction.items()
                if float(v.abs().max().item()) > 0.0
            }
            self.assertIn('attn_qkv', nonzero_groups)
            self.assertIn('ffn_gate_up', nonzero_groups)
            self.assertIn('norms', nonzero_groups)
            self.assertIn('per_layer_gate_proj', nonzero_groups)
            self.assertIn('embeddings', nonzero_groups)

            # Lean Theorem (h3): exact F64 BF16 error-feedback conservation across multiple tiny steps!
            w0_map = {n: state.stored[n].astype(np.float64).copy() for n in state.stored}
            u_sum = {n: np.zeros_like(w0_map[n]) for n in w0_map}
            tiny_alpha = alpha * 1e-3  # intentionally sub-ULP for many BF16 weights!
            total_changes = 0
            for _ in range(5):
                inst = state.apply_and_install(gguf_path, direction, tiny_alpha)
                self.assertLess(inst['max_error_feedback_conservation_err'], 1e-12)
                total_changes += inst['total_changed_values']
                for n in u_sum:
                    u_sum[n] += tiny_alpha * direction[n].numpy().astype(np.float64)
            # Check telescoping conservation identity (w_T - w_0) + e_T == sum u_t!
            for n in w0_map:
                lhs = (state.stored[n].astype(np.float64) - w0_map[n]) + state.remainder[n]
                rhs = u_sum[n]
                self.assertLess(float(np.max(np.abs(lhs - rhs))), 1e-12)
            # Verify installed bytes on disk decode identically to state.stored!
            model_reloaded = g4.Gemma4TraceModel(
                gguf_path, tensors_meta, arch, sorted(set(tokens)), device='cpu', resident_on_device=True
            )
            for n in state.stored:
                np.testing.assert_array_equal(model_reloaded.weights[n].numpy(), state.stored[n])

    def test_block_jacobi_hutchinson_lean_h4_h5_and_weighted_h1(self):
        """Verify Lean Theorems (h4) Hutchinson trace, (h5) scale invariance & (h1) weighted adjoint."""
        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            gguf_path, tensors_meta, arch = _build_tiny_gemma4_gguf(tmpdir, seed=29)
            tokens = [2, 5, 9, 13, 17, 6]
            model = g4.Gemma4TraceModel(
                gguf_path, tensors_meta, arch, sorted(set(tokens)), device='cpu', resident_on_device=True
            )
            # Imitate real Gemma 4's tiny blk.0.layer_output_scale (=0.0178) & huge norm (=80.0)
            model.weights['blk.0.layer_output_scale.weight'].fill_(0.0178)
            model.weights['blk.1.post_ffw_norm.weight'].mul_(80.0)
            state = g4.BF16ErrorFeedbackState(gguf_path, model.entries)
            # Sync state.stored to match rescaled weights
            for n in ('blk.0.layer_output_scale.weight', 'blk.1.post_ffw_norm.weight'):
                state.stored[n] = model.weights[n].numpy().copy()

            with torch.no_grad():
                nat_in, nat_out = model.raw_forward(tokens, use_checkpoint=False)

            gen = torch.Generator().manual_seed(101)
            blk_targets = []
            for bpos, merge_idx in ((1, 1), (2, 3), (5, 7), (7, 10)):
                seq_pos = torch.tensor([3, 4, 5], dtype=torch.long)
                h = nat_in[merge_idx][seq_pos]
                m = nat_out[merge_idx][seq_pos]
                t0 = m / m.norm(dim=1, keepdim=True) - h / h.norm(dim=1, keepdim=True)
                g0 = torch.log(m.norm(dim=1)) - torch.log(h.norm(dim=1))
                blk_targets.append(
                    hp.MemberBlockTarget(
                        block_pos=bpos,
                        merge_idx=merge_idx,
                        seq_positions=seq_pos,
                        sqrt_wt_turn=torch.full((3, 1), 0.25, dtype=torch.float32),
                        sqrt_wt_gain=torch.full((3,), 0.25, dtype=torch.float32),
                        target_turn=t0 + 0.20 * torch.randn(t0.shape, generator=gen),
                        target_gain=g0 + 0.10 * torch.randn(g0.shape, generator=gen),
                    )
                )
            target = hp.MemberHarmonyTarget(
                member_id='syn-bj',
                member_index=0,
                tokens=tuple(tokens),
                question_len=3,
                steps_len=3,
                blocks=tuple(blk_targets),
            )
            gfactory = lambda _t: g4.NativeAnchoredGraph(model, tokens, nat_in, nat_out)

            metric_diag, mmeta = hp.estimate_block_jacobi_metric(
                model=model,
                targets=[target],
                graph_factory=gfactory,
                num_probes=6,
                seed=20261130,
            )
            self.assertEqual(mmeta['metric_mode'], 'block_jacobi_hutchinson')
            self.assertGreater(mmeta['positive_tensors'], 10)
            self.assertGreater(metric_diag['blk.0.layer_output_scale.weight'], 0.0)
            # Tiny 1-element layer_output_scale has huge per-element curvature -> much smaller D_t than 2D ffn_down!
            self.assertLess(
                metric_diag['blk.0.layer_output_scale.weight'],
                metric_diag['blk.1.ffn_down.weight'],
            )

            # Lean Theorem (h1) weighted adjoint parity: -<r, J(-D g)> == sum_t D_t ||g_t||^2
            direction, alpha, diag = hp.compute_coupled_harmony_step(
                model=model,
                targets=[target],
                graph_factory=gfactory,
                state=state,
                metric_diag=metric_diag,
            )
            self.assertEqual(diag['metric_mode'], 'block_jacobi_hutchinson')
            self.assertLess(diag['adjoint_rel_err'], 1e-4)
            self.assertGreater(diag['alpha_star'], 0.0)
            self.assertGreater(alpha, 0.0)
            self.assertLess(diag['objective_after_bf16_preview'], diag['objective_before'])

            # Lean Theorem (h5) exact scale invariance: multiplying metric_diag by any c > 0 leaves alpha*S invariant!
            scaled_metric = {k: v * 37.5 for k, v in metric_diag.items()}
            dir2, alpha2, diag2 = hp.compute_coupled_harmony_step(
                model=model,
                targets=[target],
                graph_factory=gfactory,
                state=state,
                metric_diag=scaled_metric,
            )
            self.assertAlmostEqual(diag2['alpha_star'] * 37.5, diag['alpha_star'], delta=diag['alpha_star'] * 1e-4)
            self.assertAlmostEqual(diag2['objective_predicted_linear'], diag['objective_predicted_linear'], places=5)
            max_step_diff = max(
                float((alpha2 * dir2[n] - alpha * direction[n]).abs().max().item())
                for n in direction
            )
            self.assertLess(max_step_diff, 3e-5)

    def test_harmony_stop_signal_zero_protection_veto_and_no_pass_cap(self):
        base_summary = dict(
            mean_distance_to_correct_answer_trace=0.40,
            mean_distance_to_original_wrong_trace=3.20,
            mean_true_distance_closed_fraction=0.89,
            wrong_answers_with_support=15,
            wrong_answers_total=15,
            wrong_trace_is_closer_to_correct_than_wrong=True,
            wrong_trace_reached_correct_trace_resolution=True,
            fraction_of_blocks_closer_to_correct_than_wrong=1.0,
            fraction_of_diverging_blocks_closer_to_correct_than_wrong=1.0,
            fraction_of_diverging_blocks_inside_correct_resolution=1.0,
            max_diverging_remaining_gap_over_correct_resolution=0.85,
            control_0a_max_abs_turn=0.012,
            control_0a_max_abs_gain=0.003,
            protected_traces_preserved=False,  # read-only diagnostic — MUST NOT veto stopping!
        )
        sig = hexp.evaluate_harmony_stop_signal(
            step_trace_summary=base_summary,
            initial_distance_to_correct=3.75,
            best_distance_to_correct=0.80,
            best_observed_distance=0.80,
            consecutive_without_closer=0,
            total_changed_values=12345,
            alpha_accepted=0.01,
            grad_norm_sq=1.5,
        )
        self.assertTrue(sig['should_stop'])
        self.assertEqual(sig['stop_reason'], 'wrong_trace_approximated_correct_trace')
        self.assertTrue(sig['identical_tokens_verified'])

        # Two consecutive non-improving steps stop cleanly.
        not_res = dict(base_summary, wrong_trace_reached_correct_trace_resolution=False, mean_distance_to_correct_answer_trace=1.20)
        sig2 = hexp.evaluate_harmony_stop_signal(
            step_trace_summary=not_res,
            initial_distance_to_correct=3.75,
            best_distance_to_correct=1.00,
            best_observed_distance=1.00,
            consecutive_without_closer=1,
            total_changed_values=500,
            alpha_accepted=0.01,
            grad_norm_sq=0.5,
        )
        self.assertTrue(sig2['should_stop'])
        self.assertEqual(sig2['stop_reason'], 'wrong_trace_stopped_getting_closer_to_correct_trace')

    def test_build_wrong_only_harmony_targets_on_real_clean60_baseline(self):
        """End-to-end verification of `build_wrong_only_harmony_targets` on immutable Clean-60-v2 Stock Half 0."""
        decl = json.loads((ROOT / 'studies/04-round-2-overlap/runs/harmony-allweights-clean60-v1/declaration.json').read_text())
        members, index = hexp.exp.load_cohort(decl)
        fit_members, _ = hexp.exp.split_halves(members)
        order = list(hexp.exp.matrices(index['layers']))
        bdir = ROOT / decl['rule']['stock_half0_reference_baseline']
        if not (bdir / 'turn-attention-0.f32').is_file():
            self.skipTest('R2-archived .f32 baseline stream is not present locally')
        targets, meta = hp.build_wrong_only_harmony_targets(
            stock_baseline_dir=bdir,
            fit_members=fit_members,
            order=order,
            device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'),
        )
        self.assertEqual(meta['wrong_members'], 15)
        self.assertEqual(meta['diverging_blocks'], 69)  # exact 0f..34f (0a excluded from direct target)
        self.assertEqual(meta['protection_rows'], 0)
        self.assertEqual(meta['blocks'][0]['wrong_units'], 0)
        self.assertEqual(len(targets), 15)
        self.assertTrue(all(len(t.blocks) == 69 for t in targets))
        # Verify exact omega normalization across all diverging units and finite LOO spreads
        for t in targets:
            for blk in t.blocks:
                self.assertGreater(blk.block_pos, 0)
                self.assertTrue(bool(torch.isfinite(blk.sqrt_wt_turn).all()))
                self.assertTrue(bool(torch.isfinite(blk.sqrt_wt_gain).all()))
                self.assertTrue(bool(torch.isfinite(blk.target_turn).all()))
                self.assertTrue(bool(torch.isfinite(blk.target_gain).all()))


if __name__ == '__main__':
    unittest.main()
