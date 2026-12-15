"""Open-ended Layer-by-Layer Full-Block Harmony training runner (Lean Sections a-j).

Strictly computation-only (zero tokens, zero vocab, zero answer-text parsing, zero DTW,
zero pass caps, zero frozen weights inside editable blocks, zero separate protection terms):
  - Executes the causal layer-by-layer forward sweep (`0a -> 0f -> 1a -> 1f -> ... -> 34a -> 34f`)
    from `layerwise_harmony_path.py`:
      * `0a` and `token_embd` stay untouched (`0a == 0.0` exact Control C1).
      * Every editable block `0f..34f` unfreezes ALL its participating weights (523 disjoint
        layer weights across all 69 editable blocks: Q/K/V/O, gate/up/down, all layer RMSNorms,
        per-layer input bridges `inp_gate/proj/post_norm`, and `layer_output_scale`).
      * Floored Block-Jacobi curvature metric (Lean i4: `D_t = 1 / max(h_t, eps_bf16^2 * median_h)`)
        + 2-fold CV ridge selection + `D`-preconditioned Gauss-Newton PCG (Lean i2/i3) +
        unconditional BF16-installed line search + exact F64 BF16 error feedback (Lean h3).
      * Streams every completed block live to `pass-<p>/build.jsonl` and `live-progress.json`
        so canonical `tools/observability/splice_path_card.py` (port 8793) visibly sweeps
        left-to-right per layer in real time!
      * Re-anchors `NativeAnchoredGraph` from fresh native `observe-stream` traces at every
        pass boundary (zero cross-pass rebase drift).
  - Runs open-ended until the canonical computational-trace stop signal triggers:
    `wrong_trace_approximated_correct_trace`, true zero-change fixed point, or two consecutive
    causal passes without getting closer to the spotless correct answer trace.
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / 'code/signal-trace') not in sys.path:
    sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.native_records.run_declaration import check_native_run, digest
from pipeline.observability.recorder import Recorder
from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit.a2 import save
from pipeline.weight_edit import harmony_experiment as hexp
from pipeline.weight_edit import io_influence_experiment as exp
from pipeline.weight_edit.gemma4_trace_graph import (
    BF16ErrorFeedbackState,
    Gemma4TraceModel,
)
from pipeline.weight_edit.layerwise_harmony_path import (
    CLEAN_BG_ANCHOR_MODES,
    DEFAULT_RIDGE_GRID,
    TENSOR_SCOPES,
    LayerwiseManifoldRadii,
    StockDeadZoneRadii,
    block_participating_tensors,
    build_layerwise_wrong_only_targets,
    build_strict_fold_isolated_targets,
    compute_stock_deadzone_radii_table,
    run_causal_layerwise_pass,
)

FORMAT = 'layerwise-harmony/1'
CANONICAL_STOP_SIGNAL = 'wrong_trace_approximated_correct_trace'
CONSECUTIVE_NON_IMPROVING_BEFORE_STOP = 2


def _mmap_member_merges(
    path: Path,
    layers: int,
    seq_len: int,
    width: int = 1536,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Open one member's compact native merges on NVMe via read-only memmap (zero heap copy)."""
    n_planes = 1 + (layers - 1) + 3 * layers
    arr = np.memmap(path, dtype='<f4', mode='r', shape=(n_planes, seq_len, width))
    idx = 0
    inp0 = arr[idx]; idx += 1
    l_outs = [arr[idx + l] for l in range(layers - 1)]; idx += (layers - 1)
    attn_outs = [arr[idx + l] for l in range(layers)]; idx += layers
    pe_ins = [arr[idx + l] for l in range(layers)]; idx += layers
    pe_outs = [arr[idx + l] for l in range(layers)]
    nat_in: list[np.ndarray] = []
    nat_out: list[np.ndarray] = []
    for l in range(layers):
        h_a = inp0 if l == 0 else l_outs[l - 1]
        m_a, m_f, m_p = attn_outs[l], pe_ins[l], pe_outs[l]
        nat_in.extend((h_a, m_a, m_f))
        nat_out.extend((m_a, m_f, m_p))
    return nat_in, nat_out


def _capture_residual_chunked(
    *,
    model_path: Path,
    run_dir: Path,
    tag: str,
    members: list[dict],
    layers: int,
    keep_merges_for_ids: set[str] | None = None,
    keep_merges_dir: Path | None = None,
    chunk_size: int = 5,
) -> tuple[
    dict[str, tuple[list[np.ndarray], list[np.ndarray]]],
    dict[str, tuple[Path, int]],
    bool,
]:
    """Run `capture_residual_batch` in bounded chunks so peak transient disk stays ~3 GiB.

    Verifies every chunk's Control C1 token-history SHA-256 identically against the expected
    canonical token digest for that chunk.
    """
    keep_ids = keep_merges_for_ids or set()
    if keep_ids and keep_merges_dir is not None:
        if keep_merges_dir.exists():
            shutil.rmtree(keep_merges_dir, ignore_errors=True)
        keep_merges_dir.mkdir(parents=True, exist_ok=True)
    all_turns: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    all_merge_files: dict[str, tuple[Path, int]] = {}
    all_tokens_ok = True
    for ci in range(0, len(members), chunk_size):
        chunk = members[ci:ci + chunk_size]
        expected_chunk_sha = hexp.canonical_tokens_sha256(chunk)
        chunk_keep = keep_ids & {str(m['id']) for m in chunk}
        chunk_dir = (keep_merges_dir / f'c{ci}') if (chunk_keep and keep_merges_dir is not None) else None
        chunk_tag = f'{tag}-c{ci}'
        rev = 0
        while (run_dir / 'passes' / f'{chunk_tag}.stderr.log').exists() or (run_dir / 'passes' / chunk_tag).exists():
            rev += 1
            chunk_tag = f'{tag}-r{rev}-c{ci}'
        turns_c, files_c, obs_sha = hexp.capture_residual_batch(
            model_path=model_path,
            run_dir=run_dir,
            tag=chunk_tag,
            members=chunk,
            layers=layers,
            keep_merges_for_ids=chunk_keep,
            keep_merges_dir=chunk_dir,
        )
        if obs_sha != expected_chunk_sha:
            all_tokens_ok = False
        all_turns.update(turns_c)
        all_merge_files.update(files_c)
    return all_turns, all_merge_files, all_tokens_ok


def evaluate_layerwise_stop_signal(
    *,
    step_trace_summary: dict[str, Any],
    initial_distance_to_correct: float,
    best_distance_to_correct: float,
    best_observed_distance: float,
    consecutive_without_closer: int,
    total_changed_values: int,
    blocks_written: int,
    identical_tokens_verified: bool = True,
    identical_tokens_sha256: str | None = None,
) -> dict[str, Any]:
    """Open-ended computational-trace stop signal with strict Control C1 (`0a == 0.0`) & zero protection veto."""
    c0_turn = float(step_trace_summary.get('control_0a_max_abs_turn', 0.0))
    c0_gain = float(step_trace_summary.get('control_0a_max_abs_gain', 0.0))
    if not identical_tokens_verified:
        raise ValueError('Control C1 failed: input token-history SHA-256 mismatch')
    if max(c0_turn, c0_gain) > 1e-5:
        raise ValueError(f'Control C1 failed: 0a moved (turn={c0_turn:.6e}, gain={c0_gain:.6e})')

    dist_to_correct = float(step_trace_summary['mean_distance_to_correct_answer_trace'])
    dist_to_wrong = float(step_trace_summary['mean_distance_to_original_wrong_trace'])
    init_dist = float(initial_distance_to_correct)
    if not (math.isfinite(dist_to_correct) and math.isfinite(dist_to_wrong)):
        raise ValueError(f'non-finite trace distances: correct={dist_to_correct}, wrong={dist_to_wrong}')

    effective_best = min(float(best_distance_to_correct), init_dist)
    observed_best = min(float(best_observed_distance), effective_best)
    step_moved_closer = bool(dist_to_correct < observed_best)
    eligible_progress = bool(dist_to_correct < effective_best)
    next_consec = 0 if step_moved_closer else int(consecutive_without_closer) + 1
    next_best_observed = min(dist_to_correct, observed_best)

    closer_than_wrong = bool(step_trace_summary['wrong_trace_is_closer_to_correct_than_wrong'])
    reached_res = bool(step_trace_summary['wrong_trace_reached_correct_trace_resolution'])
    true_closed = float(step_trace_summary['mean_true_distance_closed_fraction'])
    truly_stalled = (int(blocks_written) <= 0) or (int(total_changed_values) <= 0)

    if reached_res and closer_than_wrong and (dist_to_correct < init_dist):
        should_stop = True
        stop_reason = CANONICAL_STOP_SIGNAL
    elif truly_stalled:
        should_stop = True
        stop_reason = 'weights_reached_fixed_point_toward_correct_trace'
    elif next_consec >= CONSECUTIVE_NON_IMPROVING_BEFORE_STOP:
        should_stop = True
        stop_reason = 'wrong_trace_stopped_getting_closer_to_correct_trace'
    else:
        should_stop = False
        stop_reason = 'continuing_toward_correct_trace'

    return dict(
        stop_signal_name=CANONICAL_STOP_SIGNAL,
        trace_resolution_version=exp.TRACE_RESOLUTION_VERSION,
        wrong_answers_with_support=int(step_trace_summary['wrong_answers_with_support']),
        wrong_answers_total=int(step_trace_summary['wrong_answers_total']),
        distance_to_correct_answer_trace=round(dist_to_correct, 6),
        distance_to_original_wrong_trace=round(dist_to_wrong, 6),
        initial_distance_between_wrong_and_correct=round(init_dist, 6),
        true_distance_closed_fraction=round(true_closed, 6),
        wrong_trace_is_closer_to_correct_than_wrong=closer_than_wrong,
        fraction_of_blocks_closer_to_correct_than_wrong=round(
            float(step_trace_summary['fraction_of_blocks_closer_to_correct_than_wrong']), 6
        ),
        fraction_of_diverging_blocks_closer_to_correct_than_wrong=round(
            float(step_trace_summary['fraction_of_diverging_blocks_closer_to_correct_than_wrong']), 6
        ),
        fraction_of_diverging_blocks_inside_correct_resolution=round(
            float(step_trace_summary['fraction_of_diverging_blocks_inside_correct_resolution']), 6
        ),
        max_diverging_remaining_gap_over_correct_resolution=round(
            float(step_trace_summary['max_diverging_remaining_gap_over_correct_resolution']), 6
        ),
        wrong_trace_reached_correct_trace_resolution=reached_res,
        identical_tokens_verified=bool(identical_tokens_verified),
        identical_tokens_sha256=identical_tokens_sha256,
        control_0a_max_abs_turn=round(c0_turn, 6),
        control_0a_max_abs_gain=round(c0_gain, 6),
        protected_traces_preserved=bool(step_trace_summary.get('protected_traces_preserved', True)),
        eligible_progress=eligible_progress,
        best_observed_distance=next_best_observed,
        step_moved_closer_to_correct_trace=step_moved_closer,
        consecutive_steps_without_getting_closer=next_consec,
        weights_changed=int(total_changed_values) > 0,
        should_stop=should_stop,
        stop_reason=stop_reason,
    )


def run_layerwise_harmony_experiment(
    run_dir: Path,
    *,
    skip_verify: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute a declared open-ended Layer-by-Layer Full-Block Harmony training run."""
    run = Path(run_dir).resolve()
    decl_path = run / 'declaration.json'
    if not skip_verify:
        check_native_run(run, decl_path)
    decl = json.loads(decl_path.read_text(encoding='utf-8'))
    rule = decl.get('rule') or {}

    tensor_scope = str(rule.get('tensor_scope', 'full_block_523'))
    if tensor_scope not in TENSOR_SCOPES:
        raise ValueError(f'unknown tensor_scope: {tensor_scope!r} (expected one of {TENSOR_SCOPES})')
    if rule.get('freeze_any_block_weight', False) and tensor_scope == 'full_block_523':
        raise ValueError('layerwise_harmony_experiment forbids freezing weights inside full_block_523 blocks')
    if rule.get('protection_terms_enabled', False):
        raise ValueError('layerwise_harmony_experiment forbids separate protection terms')

    members, index = exp.load_cohort(decl)
    fit_members, _unseen_members = exp.split_halves(members)
    bg_members = exp.load_background_anchor(decl)
    tensors = json.loads(exp.TENSORS.read_text(encoding='utf-8'))
    arch_rel = rule.get('architecture_json')
    arch_path = (ROOT / arch_rel) if arch_rel else hexp.DEFAULT_ARCHITECTURE
    architecture = json.loads(arch_path.read_text(encoding='utf-8'))
    layers = int(architecture['layers'])
    width = int(architecture['width'])
    order = list(exp.matrices(index['layers']))

    stock_baseline_dir, baseline_index_sha, baseline_integrity = exp._resolve_reused_stock_half0_baseline(
        decl, fit_members, order
    )

    wrong_members = [m for m in fit_members if not bool(m['correct'])]
    right_members = [m for m in fit_members if bool(m['correct'])]
    expected_w_sha = hexp.canonical_tokens_sha256(wrong_members)
    expected_c_sha = hexp.canonical_tokens_sha256(right_members)
    expected_fit_sha = hexp.canonical_tokens_sha256(fit_members)
    expected_bg_sha = hexp.canonical_tokens_sha256(bg_members) if bg_members else ''

    ridge_grid = tuple(float(x) for x in rule.get('ridge_grid', DEFAULT_RIDGE_GRID))
    cg_iters = int(rule.get('cg_iters', 8))
    hutch_probes = int(rule.get('hutchinson_probes', 8))
    hutch_seed_base = int(rule.get('hutchinson_seed', 20261201))
    target_mode = str(rule.get('target_mode', 'point_mean'))
    clean_fisher_enabled = bool(rule.get('clean_fisher_enabled', False))
    clean_fisher_beta_mult = float(rule.get('clean_fisher_beta_mult', 1.0))
    clean_microbatch = int(rule.get('clean_microbatch', 5))
    background_fisher_enabled = bool(rule.get('background_fisher_enabled', False))
    background_fisher_beta_mult = float(rule.get('background_fisher_beta_mult', 1.0))
    background_microbatch = int(rule.get('background_microbatch', 4))
    strict_fold_isolated_cv = bool(rule.get('strict_fold_isolated_cv', False))
    clean_bg_anchor_mode = str(rule.get('clean_bg_anchor_mode', 'pass_recentered'))
    if clean_bg_anchor_mode not in CLEAN_BG_ANCHOR_MODES:
        raise ValueError(f'unknown clean_bg_anchor_mode: {clean_bg_anchor_mode!r} (expected {CLEAN_BG_ANCHOR_MODES})')
    if clean_bg_anchor_mode in ('stock_loo_deadzone', 'stock_zero_deadzone') and target_mode != 'manifold_tube':
        raise ValueError(f'clean_bg_anchor_mode={clean_bg_anchor_mode!r} requires target_mode="manifold_tube"')
    if background_fisher_enabled and not bg_members:
        raise ValueError('background_fisher_enabled=True requires rule.background_anchor_source')
    hull_iters = int(rule.get('hull_iters', 80))
    hull_loo_stride = int(rule.get('hull_loo_stride', 5))
    run_format = str(
        rule.get('method')
        or (
            'layerwise-harmony/6'
            if clean_bg_anchor_mode == 'stock_zero_deadzone'
             else (
                'layerwise-harmony/4'
                if clean_bg_anchor_mode == 'stock_loo_deadzone'
                else (
                    'layerwise-harmony/3'
                    if (tensor_scope == 'core69_output_only' or background_fisher_enabled or strict_fold_isolated_cv)
                    else ('layerwise-harmony/2' if (target_mode == 'manifold_tube' or clean_fisher_enabled) else FORMAT)
                )
            )
        )
    )

    recorder = Recorder(
        run / 'observability' / 'events.jsonl',
        attributes={
            'run.name': run.name,
            'method.format': run_format,
            'method.family': 'layerwise-fullblock-harmony',
            'method.target_mode': target_mode,
            'method.tensor_scope': tensor_scope,
            'method.clean_bg_anchor_mode': clean_bg_anchor_mode,
            'method.clean_fisher_enabled': clean_fisher_enabled,
            'method.background_fisher_enabled': background_fisher_enabled,
            'method.strict_fold_isolated_cv': strict_fold_isolated_cv,
            'cohort.source': str(rule.get('cohort_source', 'clean-60-v2')),
            'model.original_sha256': digest(ORIGINAL_MODEL),
            'control.tokens_sha256': expected_fit_sha,
            'control.bg_tokens_sha256': expected_bg_sha,
            'control.zero_protection': True,
            'control.zero_block_freeze': tensor_scope == 'full_block_523',
            'control.0a_untouched': True,
        },
    )
    t_run_start = time.monotonic()

    try:
        # 1. Build wrong-only Clean-60-v2 localized computational targets (ZERO protection terms).
        fit_counts = [int(m['steps']) for m in fit_members]
        steps_total = sum(fit_counts)
        q_total = sum(int(m['question']) for m in fit_members)
        correct_fit = np.array([bool(m['correct']) for m in fit_members], dtype=bool)
        answer_of = np.concatenate([
            np.repeat(np.arange(len(fit_members)), fit_counts),
            np.repeat(np.arange(len(fit_members)), [int(m['question']) for m in fit_members]),
        ])

        t_all = np.empty((steps_total, len(order), width), dtype=np.float32)
        for pos_i, layer_i, kind_i in order:
            t_path = stock_baseline_dir / f'turn-{kind_i}-{layer_i}.f32'
            t_arr = np.memmap(t_path, dtype='<f4', mode='r', shape=(steps_total + q_total, width))
            t_all[:, pos_i, :] = np.asarray(t_arr[:steps_total], dtype=np.float32)
        loc_full = exp.core.localize_cohort_steps(t_all, fit_counts, correct_fit, device=exp.DEVICE)
        del t_all

        radii_by_pos: dict[int, LayerwiseManifoldRadii] = {}
        targets_by_pos, target_meta = build_layerwise_wrong_only_targets(
            stock_baseline_dir=stock_baseline_dir,
            fit_members=fit_members,
            order=order,
            device=exp.DEVICE,
            loc_full=loc_full,
            compute_manifold_radii=(target_mode == 'manifold_tube'),
            radii_out=radii_by_pos if target_mode == 'manifold_tube' else None,
            hull_loo_stride=hull_loo_stride,
            hull_iters=hull_iters,
        )
        fold_isolated_targets: dict[str, Any] | None = None
        if strict_fold_isolated_cv:
            fold_isolated_targets = build_strict_fold_isolated_targets(
                stock_baseline_dir=stock_baseline_dir,
                fit_members=fit_members,
                order=order,
                device=exp.DEVICE,
                compute_manifold_radii=(target_mode == 'manifold_tube'),
                hull_loo_stride=hull_loo_stride,
                hull_iters=hull_iters,
            )
            target_meta['strict_fold_isolated_cv'] = True
            target_meta['fold0_meta'] = {
                k: v for k, v in fold_isolated_targets['fold0']['meta'].items() if k != 'block_stats'
            }
            target_meta['fold1_meta'] = {
                k: v for k, v in fold_isolated_targets['fold1']['meta'].items() if k != 'block_stats'
            }
        save(run / 'harmony-targets-meta.json', target_meta)

        bg_answer_of = (
            np.concatenate([
                np.repeat(np.arange(len(bg_members)), [int(m['steps']) for m in bg_members]),
                np.repeat(np.arange(len(bg_members)), [int(m['question']) for m in bg_members]),
            ])
            if (background_fisher_enabled and bg_members)
            else None
        )

        # Measure exact Stock (Pass 0) initial distance to spotless correct answer trace.
        stock_summary = exp._evaluate_localized_half0_dirs(
            stock_baseline_dir,
            stock_baseline_dir,
            order,
            steps_total,
            loc_full,
            answer_of=answer_of,
            objective_mode='unified_revision',
            localized_stay_terms=False,
            localized_unshrunk_donor=True,
            localized_live_differential=False,
        )
        init_dist = float(stock_summary['mean_distance_to_correct_answer_trace'])
        recorder.metric('native.distance_to_correct_answer_trace', init_dist, step=0)
        hexp.emit_system_metrics(recorder, step=0)

        # 2. Prepare working GGUF inside run_dir/working/ (best.gguf written lazily on first improvement).
        working_dir = run / 'working'
        working_dir.mkdir(parents=True, exist_ok=True)
        working_model = working_dir / 'current.gguf'
        best_model = working_dir / 'best.gguf'
        ef_rem_dir = working_dir / 'ef-remainder'
        resuming_state = bool(resume and working_model.exists())
        if not resuming_state:
            shutil.copy2(ORIGINAL_MODEL, working_model)
            shutil.rmtree(ef_rem_dir, ignore_errors=True)

        wrong_ids = {str(m['id']) for m in wrong_members}
        right_ids = {str(m['id']) for m in right_members}
        bg_ids = {str(m['id']) for m in bg_members}
        token_members = list(fit_members if clean_fisher_enabled else wrong_members)
        if background_fisher_enabled and bg_members:
            token_members.extend(bg_members)
        active_token_ids = sorted({
            int(tok) for m in token_members for tok in (list(m['tokens']) + list(m['recorded'])[:-1])
        })

        model = Gemma4TraceModel(
            working_model,
            tensors,
            architecture,
            active_token_ids,
            device=exp.DEVICE,
        )
        ef_state = BF16ErrorFeedbackState(working_model, model.entries, remainder_dir=ef_rem_dir)
        editable_tensor_count = sum(
            len(block_participating_tensors(model, layer_i, kind_i, tensor_scope=tensor_scope))
            for _, layer_i, kind_i in order
        )

        step_history: list[dict[str, Any]] = []
        best_step = 0
        best_dist = init_dist
        best_observed_dist = init_dist
        consecutive_without_closer = 0
        pass_idx = 0
        pending_eval_rows: list[dict[str, Any]] | None = None

        if resuming_state:
            pass_dirs = sorted(
                (p for p in run.glob('pass-*') if p.is_dir() and p.name.split('-', 1)[1].isdigit()),
                key=lambda p: int(p.name.split('-', 1)[1]),
            )
            for pdir in pass_dirs:
                pnum = int(pdir.name.split('-', 1)[1])
                jloc_p = pdir / 'half0-jloc.json'
                sh_p = pdir / 'step-harmony.json'
                build_p = pdir / 'build.jsonl'
                if jloc_p.exists():
                    jd = json.loads(jloc_p.read_text(encoding='utf-8'))
                    shd = json.loads(sh_p.read_text(encoding='utf-8')) if sh_p.exists() else {}
                    ss = jd.get('stop_signal') or {}
                    dist_p = float(jd['mean_distance_to_correct_answer_trace'])
                    if dist_p < best_dist:
                        best_dist = dist_p
                        best_step = pnum
                    best_observed_dist = float(ss.get('best_observed_distance', min(best_observed_dist, dist_p)))
                    consecutive_without_closer = int(ss.get('consecutive_steps_without_getting_closer', 0))
                    step_history.append(dict(
                        pass_idx=pnum,
                        model_sha256=jd.get('model_sha256'),
                        dist_to_correct=dist_p,
                        closed_pct=round(float(ss.get('true_distance_closed_fraction', 0.0)) * 100.0, 2),
                        sq_closed_pct=round(float(jd.get('median_active_sq_err_closed_pct', 0.0)), 2),
                        res_inside=int(jd.get('diverging_blocks_inside_correct_resolution_count', 0)),
                        res_total=int(jd.get('diverging_blocks_count', 0)),
                        right_rms=round(float(jd.get('median_right_step_rms', 0.0)), 5),
                        control_0a_turn=float(ss.get('control_0a_max_abs_turn', 0.0)),
                        blocks_written=int(jd.get('matrices_written', 0)),
                        tensors_changed=int(jd.get('tensors_changed', 0)),
                        med_dw_pct=float(shd.get('median_block_dw_pct', 0.0)),
                        max_dw_pct=float(shd.get('max_tensor_dw_pct', 0.0)),
                        max_tensor=shd.get('max_tensor_name'),
                        med_rho=float(shd.get('median_trust_ratio_rho', 0.0)),
                        med_ns_share=float((shd.get('sweep') or {}).get('median_norm_scale_dw_share', 0.0)),
                        med_beta_eff=float((shd.get('sweep') or {}).get('median_beta_eff', 0.0)),
                        med_beta_bg_eff=float((shd.get('sweep') or {}).get('median_beta_bg_eff', 0.0)),
                        dz_restoring_blocks=int((shd.get('sweep') or {}).get('dz_restoring_blocks', 0)),
                        intact_rms=round(float(jd.get('median_intact_wrong_step_rms', 0.0)), 5),
                        bg_rms=round(float(jd.get('median_bg_step_rms', 0.0)), 5),
                        stop_reason=ss.get('stop_reason', 'continuing_toward_correct_trace'),
                        step_seconds=float(shd.get('step_seconds', 0.0)),
                    ))
                    pass_idx = pnum
                elif build_p.exists():
                    brows = [json.loads(ln) for ln in build_p.read_text(encoding='utf-8').splitlines() if ln.strip()]
                    if len(brows) >= len(order) - 1:
                        pending_eval_rows = brows
                        pass_idx = pnum - 1
                        break

        def _write_live_progress(
            phase: str,
            *,
            cur_pass: int,
            best_p: int,
            completed_matrices: int = 0,
            matrices: list[dict[str, Any]] | None = None,
            done: bool = False,
            status: str = 'running',
        ) -> None:
            payload = dict(
                run=run.name,
                format=run_format,
                status=status,
                phase=phase,
                done=done,
                current_pass=cur_pass,
                best_pass=best_p,
                completed_matrices=completed_matrices,
                total_matrices=len(order),
                matrices=matrices if matrices is not None else [],
                passes=step_history,
                updated_at_ct=hexp.now_ct(),
            )
            save(run / 'live-progress.json', payload)

        print(
            f'[layerwise-harmony] Started {run.name} | scope={tensor_scope} mode={target_mode} '
            f'anchor={clean_bg_anchor_mode} '
            f'clean_fisher={clean_fisher_enabled} ({clean_fisher_beta_mult}) '
            f'bg_fisher={background_fisher_enabled} ({background_fisher_beta_mult}) '
            f'strict_fold_cv={strict_fold_isolated_cv} | editable_tensors={editable_tensor_count} '
            f'(0a + token_embd untouched -> C1=0.0, resident_gpu={model.resident_on_device}) | '
            f'wrong={len(wrong_members)} clean={len(right_members) if clean_fisher_enabled else 0} '
            f'bg={len(bg_members) if background_fisher_enabled else 0} | '
            f'target_blocks={target_meta["diverging_blocks"]} | units={target_meta["total_trajectory_units"]} | '
            f'protection_rows=0 | stock_dist={init_dist:.6f} | tokens_sha={expected_fit_sha[:12]}',
            flush=True,
        )

        # 3. Capture Pass-0 native merges onto NVMe (skip if resuming into pending eval).
        merges_scratch_dir = working_dir / 'cur-wrong-merges'
        clean_merges_scratch_dir = working_dir / 'cur-clean-merges'
        bg_merges_scratch_dir = working_dir / 'cur-bg-merges'
        cur_wrong_merge_files: dict[str, tuple[Path, int]] = {}
        cur_clean_merge_files: dict[str, tuple[Path, int]] = {}
        cur_bg_merge_files: dict[str, tuple[Path, int]] = {}
        stock_bg_dir: Path | None = (run / 'baseline-bg') if (background_fisher_enabled and bg_members) else None
        if stock_bg_dir is not None and resuming_state and not (stock_bg_dir / 'index.json').exists():
            bg_orig_turns, _, obs_bg_orig_ok = _capture_residual_chunked(
                model_path=ORIGINAL_MODEL,
                run_dir=run,
                tag='baseline-bg-orig',
                members=bg_members,
                layers=layers,
                keep_merges_for_ids=set(),
                keep_merges_dir=None,
                chunk_size=4,
            )
            if not obs_bg_orig_ok:
                raise ValueError('Control C1 baseline-bg token digest mismatch')
            hexp.write_half0_eval_dir(
                out_dir=stock_bg_dir,
                model_sha256=digest(ORIGINAL_MODEL),
                fit_members=bg_members,
                order=order,
                turns_by_member=bg_orig_turns,
            )
            del bg_orig_turns

        if pending_eval_rows is None:
            _write_live_progress(f'pass{pass_idx}_capturing_native_merges', cur_pass=pass_idx, best_p=best_step)
            with recorder.span('native.capture_wrong_merges', attributes={'training_step': pass_idx}):
                _, cur_wrong_merge_files, obs_w0_ok = _capture_residual_chunked(
                    model_path=working_model,
                    run_dir=run,
                    tag=f'step{pass_idx}-wrong-merges',
                    members=wrong_members,
                    layers=layers,
                    keep_merges_for_ids=wrong_ids,
                    keep_merges_dir=merges_scratch_dir,
                )
                if not obs_w0_ok:
                    raise ValueError(f'Control C1 Step-{pass_idx} wrong token digest mismatch')
                if clean_fisher_enabled:
                    _, cur_clean_merge_files, obs_c0_ok = _capture_residual_chunked(
                        model_path=working_model,
                        run_dir=run,
                        tag=f'step{pass_idx}-clean-merges',
                        members=right_members,
                        layers=layers,
                        keep_merges_for_ids=right_ids,
                        keep_merges_dir=clean_merges_scratch_dir,
                    )
                    if not obs_c0_ok:
                        raise ValueError(f'Control C1 Step-{pass_idx} clean token digest mismatch')
                if background_fisher_enabled and bg_members:
                    bg_t0, cur_bg_merge_files, obs_bg0_ok = _capture_residual_chunked(
                        model_path=working_model,
                        run_dir=run,
                        tag=f'step{pass_idx}-bg-merges',
                        members=bg_members,
                        layers=layers,
                        keep_merges_for_ids=bg_ids,
                        keep_merges_dir=bg_merges_scratch_dir,
                        chunk_size=4,
                    )
                    if not obs_bg0_ok:
                        raise ValueError(f'Control C1 Step-{pass_idx} background token digest mismatch')
                    if stock_bg_dir is not None and not (stock_bg_dir / 'index.json').exists():
                        hexp.write_half0_eval_dir(
                            out_dir=stock_bg_dir,
                            model_sha256=digest(ORIGINAL_MODEL),
                            fit_members=bg_members,
                            order=order,
                            turns_by_member=bg_t0,
                        )
                    del bg_t0
        else:
            print(
                f'[layerwise-harmony] RESUMING {run.name}: Pass {pass_idx + 1} already completed '
                f'{len(pending_eval_rows)}/{len(order)} blocks in build.jsonl; evaluating '
                f'working/current.gguf natively before Pass {pass_idx + 2}!',
                flush=True,
            )

        dz_radii_by_pos: dict[int, StockDeadZoneRadii] | None = None
        fold0_dz_radii_by_pos: dict[int, StockDeadZoneRadii] | None = None
        fold1_dz_radii_by_pos: dict[int, StockDeadZoneRadii] | None = None
        if clean_bg_anchor_mode in ('stock_loo_deadzone', 'stock_zero_deadzone'):
            is_zero_dz = clean_bg_anchor_mode == 'stock_zero_deadzone'
            dz_radii_by_pos = compute_stock_deadzone_radii_table(
                order=order,
                radii_by_pos=radii_by_pos,
                n_clean_subset=len(right_members),
                stock_bg_dir=stock_bg_dir,
                bg_members_full=bg_members,
                bg_subset_indices=list(range(len(bg_members))),
                width=width,
                zero_deadzone=is_zero_dz,
            )
            target_meta['clean_bg_anchor_mode'] = clean_bg_anchor_mode
            target_meta['stock_deadzone_radii'] = [
                dict(
                    position=pos_i,
                    r_dz_clean_turn=round(dz_radii_by_pos[pos_i].r_dz_clean_turn, 6),
                    r_dz_clean_gain=round(dz_radii_by_pos[pos_i].r_dz_clean_gain, 6),
                    r_dz_bg_turn=round(dz_radii_by_pos[pos_i].r_dz_bg_turn, 6),
                    r_dz_bg_gain=round(dz_radii_by_pos[pos_i].r_dz_bg_gain, 6),
                )
                for pos_i, _, _ in order
            ]
            if strict_fold_isolated_cv:
                assert fold_isolated_targets is not None
                n_c_f0 = len([ci for ci in range(len(right_members)) if ci % 2 == 0])
                n_c_f1 = len([ci for ci in range(len(right_members)) if ci % 2 == 1])
                bg_f0 = [bi for bi in range(len(bg_members)) if bi % 2 == 0]
                bg_f1 = [bi for bi in range(len(bg_members)) if bi % 2 == 1]
                fold0_dz_radii_by_pos = compute_stock_deadzone_radii_table(
                    order=order,
                    radii_by_pos=fold_isolated_targets['fold0']['radii_by_pos'],
                    n_clean_subset=n_c_f0,
                    stock_bg_dir=stock_bg_dir,
                    bg_members_full=bg_members,
                    bg_subset_indices=bg_f0,
                    width=width,
                    zero_deadzone=is_zero_dz,
                )
                fold1_dz_radii_by_pos = compute_stock_deadzone_radii_table(
                    order=order,
                    radii_by_pos=fold_isolated_targets['fold1']['radii_by_pos'],
                    n_clean_subset=n_c_f1,
                    stock_bg_dir=stock_bg_dir,
                    bg_members_full=bg_members,
                    bg_subset_indices=bg_f1,
                    width=width,
                    zero_deadzone=is_zero_dz,
                )
            save(run / 'harmony-targets-meta.json', target_meta)

        stop_signal: dict[str, Any] = {}

        while True:
            pass_idx += 1
            t_pass = time.monotonic()
            pass_dir = run / f'pass-{pass_idx}'
            pass_dir.mkdir(parents=True, exist_ok=True)
            hexp.emit_system_metrics(recorder, step=pass_idx)

            with recorder.context(training_step=pass_idx), recorder.span('training.layerwise_harmony_pass'):
                if pending_eval_rows is not None:
                    live_rows = pending_eval_rows
                    pending_eval_rows = None
                    ed_rows = [r for r in live_rows if int(r.get('position', 0)) > 0]
                    ns_vals = [float(r.get('norm_scale_dw_share', 0.0)) for r in ed_rows if r.get('written')]
                    sweep_diag = dict(
                        pass_idx=pass_idx,
                        blocks_written=sum(1 for r in ed_rows if r.get('written')),
                        dz_restoring_blocks=sum(
                            1 for r in ed_rows
                            if float(r.get('loss_before_clean_dz', 0.0)) > 0.0 or float(r.get('loss_before_bg_dz', 0.0)) > 0.0
                        ),
                        total_tensors_changed=sum(int(r.get('tensors_changed', 0)) for r in ed_rows),
                        total_changed_values=sum(int(r.get('changed_values', 0)) for r in ed_rows),
                        max_error_feedback_conservation_err=0.0,
                        median_norm_scale_dw_share=round(float(np.median(ns_vals)), 4) if ns_vals else 0.0,
                        max_norm_scale_dw_share=round(float(max(ns_vals)), 4) if ns_vals else 0.0,
                        pass_seconds=round(sum(float(r.get('block_seconds', 0.0)) for r in ed_rows), 2),
                        resumed_from_build_jsonl_blocks=len(live_rows),
                    )
                else:
                    def _load_merges(mid: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
                        mpath, seq_len = cur_wrong_merge_files[mid]
                        return _mmap_member_merges(mpath, layers, seq_len, width)

                    def _load_clean_merges(mid: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
                        mpath, seq_len = cur_clean_merge_files[mid]
                        return _mmap_member_merges(mpath, layers, seq_len, width)

                    def _load_bg_merges(mid: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
                        mpath, seq_len = cur_bg_merge_files[mid]
                        return _mmap_member_merges(mpath, layers, seq_len, width)

                    live_rows = []

                    def _on_block_done(pos_i: int, mat_name: str, row: dict[str, Any]) -> None:
                        live_rows.append(row)
                        if pos_i % 4 == 0:
                            gc.collect()
                        _write_live_progress(
                            f'pass_{pass_idx}_building',
                            cur_pass=pass_idx,
                            best_p=best_step,
                            completed_matrices=len(live_rows),
                            matrices=live_rows,
                        )
                        if pos_i > 0:
                            extra = ''
                            if clean_fisher_enabled:
                                extra += f' bc={row.get("beta_eff", 0.0):.2f} cdr={row.get("post_corr_drift_rms", 0.0):.4f}'
                            if background_fisher_enabled:
                                extra += f' bbg={row.get("beta_bg_eff", 0.0):.2f} bgdr={row.get("post_bg_drift_rms", 0.0):.4f}'
                            if target_mode == 'manifold_tube':
                                extra += f' tube={row.get("tube_active_any_frac", 0.0)*100:.0f}%'
                            if clean_bg_anchor_mode in ('stock_loo_deadzone', 'stock_zero_deadzone'):
                                extra += f' cdz={row.get("clean_dz_active_frac", 0.0)*100:.0f}%'
                            print(
                                f'  [P{pass_idx} {pos_i + 1:2d}/{len(order)} {mat_name:>3s}] '
                                f'pre={row["pre_path_wrong_proj"]:+.3f} -> post={row["post_path_wrong_proj"]:+.3f} '
                                f'(sq={row["post_path_sq_closed_pct"]:+6.1f}%) | '
                                f'dW/W={row["dw_over_w_pct"]:.3f}% max={row["max_tensor_dw_over_w_pct"]:.3f}% '
                                f'ns={row["norm_scale_dw_share"]:.2f} | '
                                f'lam={row["best_lam"]} rho={row["trust_ratio_rho"]}{extra} '
                                f'chg={row["tensors_changed"]}/{row["tensors_in_block"]} '
                                f'({row["block_seconds"]:.1f}s)',
                                flush=True,
                            )

                    _write_live_progress(
                        f'pass_{pass_idx}_building',
                        cur_pass=pass_idx,
                        best_p=best_step,
                        completed_matrices=0,
                        matrices=[],
                    )
                    with recorder.span('solver.layerwise_causal_sweep'):
                        sweep_diag = run_causal_layerwise_pass(
                            pass_idx=pass_idx,
                            model=model,
                            ef_state=ef_state,
                            working_model=working_model,
                            wrong_members=wrong_members,
                            order=order,
                            targets_by_pos=targets_by_pos,
                            load_member_merges=_load_merges,
                            build_jsonl_path=pass_dir / 'build.jsonl',
                            on_block_done=_on_block_done,
                            ridge_grid=ridge_grid,
                            cg_iters=cg_iters,
                            hutch_probes=hutch_probes,
                            hutch_seed_base=hutch_seed_base,
                            target_mode=target_mode,
                            tensor_scope=tensor_scope,
                            stock_baseline_dir=stock_baseline_dir,
                            steps_total=steps_total,
                            q_total=q_total,
                            radii_by_pos=radii_by_pos if target_mode == 'manifold_tube' else None,
                            clean_members=right_members if clean_fisher_enabled else None,
                            load_clean_merges=_load_clean_merges if clean_fisher_enabled else None,
                            clean_fisher_beta_mult=clean_fisher_beta_mult,
                            clean_microbatch=clean_microbatch,
                            bg_members=bg_members if background_fisher_enabled else None,
                            load_bg_merges=_load_bg_merges if background_fisher_enabled else None,
                            bg_fisher_beta_mult=background_fisher_beta_mult,
                            bg_microbatch=background_microbatch,
                            strict_fold_isolated_cv=strict_fold_isolated_cv,
                            fold_isolated_targets=fold_isolated_targets,
                            hull_iters=hull_iters,
                            clean_bg_anchor_mode=clean_bg_anchor_mode,
                            fit_members_full=fit_members,
                            stock_bg_dir=stock_bg_dir,
                            dz_radii_by_pos=dz_radii_by_pos,
                            fold0_dz_radii_by_pos=fold0_dz_radii_by_pos,
                            fold1_dz_radii_by_pos=fold1_dz_radii_by_pos,
                        )
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                cur_sha = digest(working_model)

                # Fresh native observe-stream on Half 0 (15 W + 15 C):
                #   1. Evaluates real edited GGUF with zero linearization error,
                #   2. Verifies Control C1 (tokens SHA + 0a == 0.0),
                #   3. Replaces `cur_wrong_merge_files` on NVMe so Pass p+1 re-anchors cleanly!
                _write_live_progress(
                    f'pass_{pass_idx}_observing_native_half0',
                    cur_pass=pass_idx,
                    best_p=best_step,
                    completed_matrices=len(order),
                    matrices=live_rows,
                )
                # Release Pass p's NVMe merges before fresh capture to bound peak disk footprint.
                shutil.rmtree(merges_scratch_dir, ignore_errors=True)
                shutil.rmtree(clean_merges_scratch_dir, ignore_errors=True)
                shutil.rmtree(bg_merges_scratch_dir, ignore_errors=True)
                eval_bg_dir: Path | None = None
                with recorder.span('native.capture_half0'):
                    w_turns, cur_wrong_merge_files, obs_w_ok = _capture_residual_chunked(
                        model_path=working_model,
                        run_dir=run,
                        tag=f'step{pass_idx}-w15',
                        members=wrong_members,
                        layers=layers,
                        keep_merges_for_ids=wrong_ids,
                        keep_merges_dir=merges_scratch_dir,
                    )
                    c_turns, cur_clean_merge_files, obs_c_ok = _capture_residual_chunked(
                        model_path=working_model,
                        run_dir=run,
                        tag=f'step{pass_idx}-c15',
                        members=right_members,
                        layers=layers,
                        keep_merges_for_ids=right_ids if clean_fisher_enabled else set(),
                        keep_merges_dir=clean_merges_scratch_dir if clean_fisher_enabled else None,
                    )
                    obs_bg_ok = True
                    if background_fisher_enabled and bg_members:
                        bg_turns, cur_bg_merge_files, obs_bg_ok = _capture_residual_chunked(
                            model_path=working_model,
                            run_dir=run,
                            tag=f'step{pass_idx}-bg8',
                            members=bg_members,
                            layers=layers,
                            keep_merges_for_ids=bg_ids,
                            keep_merges_dir=bg_merges_scratch_dir,
                            chunk_size=4,
                        )
                        eval_bg_dir = hexp.write_half0_eval_dir(
                            out_dir=pass_dir / 'eval-bg',
                            model_sha256=cur_sha,
                            fit_members=bg_members,
                            order=order,
                            turns_by_member=bg_turns,
                        )
                        del bg_turns
                    tokens_ok = bool(obs_w_ok and obs_c_ok and obs_bg_ok)
                    if not tokens_ok:
                        raise ValueError(f'Control C1 token-history digest mismatch at Pass {pass_idx}')
                    all_turns = w_turns | c_turns
                    eval_h0_dir = hexp.write_half0_eval_dir(
                        out_dir=pass_dir / 'eval-half0',
                        model_sha256=cur_sha,
                        fit_members=fit_members,
                        order=order,
                        turns_by_member=all_turns,
                    )
                    del w_turns, c_turns, all_turns

                per_mat_eval: list[dict] = []
                with recorder.span('native.evaluate_half0_trace'):
                    step_summary = exp._evaluate_localized_half0_dirs(
                        stock_baseline_dir,
                        eval_h0_dir,
                        order,
                        steps_total,
                        loc_full,
                        stock_bg_dir=stock_bg_dir if eval_bg_dir is not None else None,
                        cur_bg_dir=eval_bg_dir,
                        answer_of=answer_of,
                        bg_answer_of=bg_answer_of if eval_bg_dir is not None else None,
                        objective_mode='unified_revision',
                        localized_stay_terms=False,
                        localized_unshrunk_donor=True,
                        localized_live_differential=False,
                        save_profile_path=pass_dir / 'path-profile.json',
                        per_matrix_out=per_mat_eval,
                    )
                shutil.rmtree(eval_h0_dir, ignore_errors=True)
                if eval_bg_dir is not None:
                    shutil.rmtree(eval_bg_dir, ignore_errors=True)

                stop_signal = evaluate_layerwise_stop_signal(
                    step_trace_summary=step_summary,
                    initial_distance_to_correct=init_dist,
                    best_distance_to_correct=best_dist,
                    best_observed_distance=best_observed_dist,
                    consecutive_without_closer=consecutive_without_closer,
                    total_changed_values=int(sweep_diag['total_changed_values']),
                    blocks_written=int(sweep_diag['blocks_written']),
                    identical_tokens_verified=tokens_ok,
                    identical_tokens_sha256=expected_fit_sha,
                )
                dist_now = float(step_summary['mean_distance_to_correct_answer_trace'])
                best_observed_dist = float(stop_signal['best_observed_distance'])
                consecutive_without_closer = int(stop_signal['consecutive_steps_without_getting_closer'])

                if dist_now < best_dist:
                    best_dist = dist_now
                    best_step = pass_idx
                    shutil.copy2(working_model, best_model)

                pass_secs = round(time.monotonic() - t_pass, 2)
                max_blk_dw = max((float(r.get('max_tensor_dw_over_w_pct', 0.0)) for r in live_rows), default=0.0)
                max_blk_row = max(live_rows, key=lambda r: float(r.get('max_tensor_dw_over_w_pct', 0.0)), default={})
                med_blk_dw = float(np.median([float(r.get('dw_over_w_pct', 0.0)) for r in live_rows if r.get('written')])) if sweep_diag['blocks_written'] > 0 else 0.0
                med_rho = float(np.median([float(r['trust_ratio_rho']) for r in live_rows if r.get('written') and r.get('trust_ratio_rho') is not None])) if sweep_diag['blocks_written'] > 0 else 0.0

                jloc_doc = dict(
                    pass_idx=pass_idx,
                    model_sha256=cur_sha,
                    matrices_written=int(sweep_diag['blocks_written']),
                    tensors_changed=int(sweep_diag['total_tensors_changed']),
                    total_changed_values=int(sweep_diag['total_changed_values']),
                    stop_signal=stop_signal,
                    **step_summary,
                )
                save(pass_dir / 'half0-jloc.json', jloc_doc)
                save(
                    pass_dir / 'step-harmony.json',
                    dict(
                        pass_idx=pass_idx,
                        timestamp_ct=hexp.now_ct(),
                        model_sha256=cur_sha,
                        step_seconds=pass_secs,
                        sweep={k: v for k, v in sweep_diag.items() if k != 'block_records'},
                        median_block_dw_pct=round(med_blk_dw, 4),
                        max_tensor_dw_pct=round(max_blk_dw, 4),
                        max_tensor_name=max_blk_row.get('max_tensor_name'),
                        median_trust_ratio_rho=round(med_rho, 4),
                        stop_signal=stop_signal,
                    ),
                )

                step_history.append(dict(
                    pass_idx=pass_idx,
                    model_sha256=cur_sha,
                    dist_to_correct=dist_now,
                    closed_pct=round(float(stop_signal['true_distance_closed_fraction']) * 100.0, 2),
                    sq_closed_pct=round(float(step_summary['median_active_sq_err_closed_pct']), 2),
                    res_inside=int(step_summary['diverging_blocks_inside_correct_resolution_count']),
                    res_total=int(step_summary['diverging_blocks_count']),
                    right_rms=round(float(step_summary['median_right_step_rms']), 5),
                    control_0a_turn=float(stop_signal['control_0a_max_abs_turn']),
                    blocks_written=int(sweep_diag['blocks_written']),
                    tensors_changed=int(sweep_diag['total_tensors_changed']),
                    med_dw_pct=round(med_blk_dw, 4),
                    max_dw_pct=round(max_blk_dw, 4),
                    max_tensor=max_blk_row.get('max_tensor_name'),
                    med_rho=round(med_rho, 4),
                    med_ns_share=float(sweep_diag['median_norm_scale_dw_share']),
                    med_beta_eff=float(sweep_diag.get('median_beta_eff', 0.0)),
                    med_beta_bg_eff=float(sweep_diag.get('median_beta_bg_eff', 0.0)),
                    dz_restoring_blocks=int(sweep_diag.get('dz_restoring_blocks', 0)),
                    intact_rms=round(float(step_summary.get('median_intact_wrong_step_rms', 0.0)), 5),
                    bg_rms=round(float(step_summary.get('median_bg_step_rms', 0.0)), 5),
                    stop_reason=stop_signal['stop_reason'],
                    step_seconds=pass_secs,
                ))
                _write_live_progress(
                    f'pass_{pass_idx}_done',
                    cur_pass=pass_idx,
                    best_p=best_step,
                    completed_matrices=len(order),
                    matrices=live_rows,
                )

                recorder.metric('native.distance_to_correct_answer_trace', dist_now, step=pass_idx)
                recorder.metric('native.distance_to_original_wrong_trace', float(stop_signal['distance_to_original_wrong_trace']), step=pass_idx)
                recorder.metric('native.true_distance_closed_fraction', float(stop_signal['true_distance_closed_fraction']), step=pass_idx)
                recorder.metric('native.median_active_sq_err_closed_pct', float(step_summary['median_active_sq_err_closed_pct']), step=pass_idx)
                recorder.metric('native.diverging_blocks_inside_resolution_frac', float(stop_signal['fraction_of_diverging_blocks_inside_correct_resolution']), step=pass_idx)
                recorder.metric('native.median_right_step_rms', float(step_summary['median_right_step_rms']), step=pass_idx)
                recorder.metric('native.median_intact_wrong_step_rms', float(step_summary['median_intact_wrong_step_rms']), step=pass_idx)
                recorder.metric('native.median_prompt_step_rms', float(step_summary['median_prompt_step_rms']), step=pass_idx)
                if background_fisher_enabled:
                    recorder.metric('native.median_bg_step_rms', float(step_summary.get('median_bg_step_rms', 0.0)), step=pass_idx)
                recorder.metric('native.control_0a_max_abs_turn', float(stop_signal['control_0a_max_abs_turn']), step=pass_idx)
                recorder.metric('solver.blocks_written', float(sweep_diag['blocks_written']), step=pass_idx)
                recorder.metric('solver.tensors_changed', float(sweep_diag['total_tensors_changed']), step=pass_idx)
                recorder.metric('solver.median_block_dw_pct', med_blk_dw, step=pass_idx)
                recorder.metric('solver.max_tensor_dw_pct', max_blk_dw, step=pass_idx)
                recorder.metric('solver.median_trust_ratio_rho', med_rho, step=pass_idx)
                recorder.metric('solver.median_norm_scale_dw_share', float(sweep_diag['median_norm_scale_dw_share']), step=pass_idx)
                recorder.metric('solver.median_beta_eff', float(sweep_diag.get('median_beta_eff', 0.0)), step=pass_idx)
                if background_fisher_enabled:
                    recorder.metric('solver.median_beta_bg_eff', float(sweep_diag.get('median_beta_bg_eff', 0.0)), step=pass_idx)
                if clean_bg_anchor_mode == 'stock_loo_deadzone':
                    recorder.metric('solver.dz_restoring_blocks', float(sweep_diag.get('dz_restoring_blocks', 0)), step=pass_idx)
                recorder.metric('ops.step_seconds', pass_secs, step=pass_idx)
                hexp.emit_system_metrics(recorder, step=pass_idx)

                bg_msg = f' bg_diag={float(step_summary.get("median_bg_step_rms", 0.0)):.4f}' if background_fisher_enabled else ''
                dz_msg = f' dz_blks={int(sweep_diag.get("dz_restoring_blocks", 0))}' if clean_bg_anchor_mode == 'stock_loo_deadzone' else ''
                print(
                    f'[Pass {pass_idx}] dist={dist_now:.4f} (orig={init_dist:.4f}, '
                    f'closed={float(stop_signal["true_distance_closed_fraction"])*100:+.1f}%, '
                    f'sq={float(step_summary["median_active_sq_err_closed_pct"]):+.1f}%, '
                    f'res={step_summary["diverging_blocks_inside_correct_resolution_count"]}/{step_summary["diverging_blocks_count"]}) | '
                    f'0a={float(stop_signal["control_0a_max_abs_turn"]):.6f} | '
                    f'right_diag={float(step_summary["median_right_step_rms"]):.4f} '
                    f'intact_diag={float(step_summary["median_intact_wrong_step_rms"]):.4f}{bg_msg} | '
                    f'blks={sweep_diag["blocks_written"]}/69{dz_msg} chg={sweep_diag["total_tensors_changed"]}/{editable_tensor_count} '
                    f'med_dW={med_blk_dw:.3f}% max={max_blk_dw:.3f}% ({max_blk_row.get("max_tensor_name")}) '
                    f'rho={med_rho:.3f} bc={float(sweep_diag.get("median_beta_eff", 0.0)):.2f} '
                    f'bbg={float(sweep_diag.get("median_beta_bg_eff", 0.0)):.2f} '
                    f'ns={sweep_diag["median_norm_scale_dw_share"]:.2f} '
                    f'({pass_secs:.1f}s) -> {stop_signal["stop_reason"]}',
                    flush=True,
                )

                if bool(stop_signal['should_stop']):
                    break

        # Free transient NVMe scratch merges once open-ended training finishes.
        shutil.rmtree(merges_scratch_dir, ignore_errors=True)
        shutil.rmtree(clean_merges_scratch_dir, ignore_errors=True)
        shutil.rmtree(bg_merges_scratch_dir, ignore_errors=True)

        best_row = next((s for s in step_history if s['pass_idx'] == best_step), step_history[-1] if step_history else {})
        closed_best = (1.0 - best_dist / max(init_dist, 1e-12)) * 100.0
        result = dict(
            format=run_format,
            target_mode=target_mode,
            tensor_scope=tensor_scope,
            clean_bg_anchor_mode=clean_bg_anchor_mode,
            clean_fisher_enabled=clean_fisher_enabled,
            clean_fisher_beta_mult=clean_fisher_beta_mult,
            background_fisher_enabled=background_fisher_enabled,
            background_fisher_beta_mult=background_fisher_beta_mult,
            strict_fold_isolated_cv=strict_fold_isolated_cv,
            completed_at_ct=hexp.now_ct(),
            run_name=run.name,
            total_seconds=round(time.monotonic() - t_run_start, 2),
            editable_layer_tensors=editable_tensor_count,
            frozen_block_tensors=0 if tensor_scope == 'full_block_523' else (523 - editable_tensor_count),
            protection_rows=0,
            identical_tokens_sha256=expected_fit_sha,
            background_tokens_sha256=expected_bg_sha or None,
            baseline_integrity=baseline_integrity,
            initial_distance_to_correct_answer_trace=round(init_dist, 6),
            best_step=best_step,
            best_distance_to_correct_answer_trace=round(best_dist, 6),
            best_model_path=str(best_model.relative_to(ROOT)) if best_model.exists() else None,
            best_model_sha256=digest(best_model) if best_model.exists() else None,
            final_step=pass_idx,
            final_stop_signal=stop_signal,
            steps=step_history,
            prediction_vs_result=dict(
                best_step=best_step,
                initial_distance_to_correct=round(init_dist, 6),
                best_distance_to_correct=round(best_dist, 6),
                best_distance_closed_pct=round(closed_best, 2),
                best_right_rms=float(best_row.get('right_rms', 0.0)),
                best_bg_rms=float(best_row.get('bg_rms', 0.0)),
                best_max_dw_pct=float(best_row.get('max_dw_pct', 0.0)),
                p1_closed_gt_60pct=bool(closed_best > 60.0),
                p2_peak_tensor_dw_lt_10pct=bool(float(best_row.get('max_dw_pct', 999.0)) < 10.0),
                c1_0a_exact_zero=bool(float(best_row.get('control_0a_turn', 1.0)) <= 1e-5),
                stop_reason=str(stop_signal.get('stop_reason', '')),
            ),
            failures_only=dict(
                non_improving_steps=[
                    s for idx_s, s in enumerate(step_history)
                    if idx_s > 0 and s['dist_to_correct'] >= min(x['dist_to_correct'] for x in step_history[:idx_s])
                ],
                max_tensor_dw_pct_seen=max((float(s.get('max_dw_pct', 0.0)) for s in step_history), default=0.0),
                max_right_rms_seen=max((float(s.get('right_rms', 0.0)) for s in step_history), default=0.0),
                max_bg_rms_seen=max((float(s.get('bg_rms', 0.0)) for s in step_history), default=0.0),
            ),
            what_this_changes=(
                f'Layer-by-layer Harmony training (scope={tensor_scope}, {editable_tensor_count} disjoint layer tensors, '
                f'clean_fisher={clean_fisher_enabled}, bg_fisher={background_fisher_enabled}, '
                f'strict_fold_isolated_cv={strict_fold_isolated_cv}, 0a == 0.0 exact) ran {pass_idx} open-ended '
                f'causal passes on Clean-60-v2 Half 0, moving distance_to_correct {init_dist:.4f} -> {best_dist:.4f} '
                f'({closed_best:+.1f}% at Pass {best_step}, peak tensor dW/W={best_row.get("max_dw_pct", 0.0):.3f}%) '
                f'before stopping on {stop_signal.get("stop_reason")}.'
            ),
        )
        _write_live_progress('complete', cur_pass=pass_idx, best_p=best_step, completed_matrices=len(order), done=True, status='complete')
        save(run / 'result.json', result)
        recorder.close(status='FINISHED', stop_reason=str(stop_signal.get('stop_reason', 'finished')))
        print(f'[layerwise-harmony] COMPLETE: best_pass={best_step} best_dist={best_dist:.6f} stop={stop_signal.get("stop_reason")}', flush=True)
        return result
    except BaseException as err:
        try:
            lp_file = run / 'live-progress.json'
            if lp_file.is_file():
                lp_doc = json.loads(lp_file.read_text(encoding='utf-8'))
                lp_doc['status'] = 'failed'
                lp_doc['phase'] = f'failed ({type(err).__name__}): {lp_doc.get("phase", "error")}'
                lp_doc['updated_at_ct'] = hexp.now_ct()
                save(lp_file, lp_doc)
        except Exception:
            pass
        recorder.close(status='FAILED', error=type(err).__name__)
        raise


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('usage: python layerwise_harmony_experiment.py <run_dir> [--resume]')
    resume = '--resume' in sys.argv[2:]
    run_layerwise_harmony_experiment(Path(sys.argv[1]), resume=resume)


if __name__ == '__main__':
    main()
