"""Open-ended all-participating-weights (538-tensor) harmony training experiment runner.

Strictly computation-only (zero tokens, zero vocab, zero answer-text parsing, zero DTW,
zero pass caps, zero frozen participating weights, zero separate protection terms or
protection veto gates):
  - Updates ALL 538 participating Gemma 4 E2B tensors simultaneously in harmony
    (Q/K/V/O, gate/up/down, all RMS norms, per-layer-input gates/projections, layer output
    scales, and active rows of shared embedding tables) via `harmony_path` +
    `gemma4_trace_graph` (exact Lean Sections (a)-(h) math).
  - Pure Euclidean VJP (`g = J^T r`) + exact forward-mode JVP step length
    (`alpha* = -<r, q> / ||q||^2`) + exact F64 BF16 error-feedback conservation
    (`w_{t+1} + e_{t+1} = w_t + e_t + alpha * S`).
  - Streams canonical `pass-<p>/path-profile.json`, `pass-<p>/half0-jloc.json`,
    `pass-<p>/build.jsonl`, and `pass-<p>/step-harmony.json` for live 3-trace visualization
    on canonical `tools/observability/splice_path_card.py` (port 8793) and emits MLflow
    training + `system/*` hardware metrics via `pipeline.observability`.
  - Runs open-ended until the computational-trace stop signal triggers:
    `wrong_trace_approximated_correct_trace`, true zero-step fixed point, or two consecutive
    causal steps without getting closer to the spotless correct answer trace.
"""
from __future__ import annotations

from datetime import datetime
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / 'code/signal-trace') not in sys.path:
    sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.acquisition.export_stream_traces import StreamRows
from pipeline.acquisition.run_a_observation import run as observe
from pipeline.native_records.run_declaration import check_native_run, digest
from pipeline.observability.recorder import Recorder
from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit.a2 import save
from pipeline.weight_edit import io_influence_experiment as exp
from pipeline.weight_edit import io_influence_path as core
from pipeline.weight_edit.gemma4_trace_graph import (
    BF16ErrorFeedbackState,
    Gemma4TraceModel,
    NativeAnchoredGraph,
)
from pipeline.weight_edit.harmony_path import (
    build_wrong_only_harmony_targets,
    compute_coupled_harmony_step,
    estimate_block_jacobi_metric,
)

FORMAT = 'harmony-allweights/1'
CANONICAL_STOP_SIGNAL = 'wrong_trace_approximated_correct_trace'
CONSECUTIVE_NON_IMPROVING_BEFORE_STOP = 2
DEFAULT_ARCHITECTURE = ROOT / 'studies/04-round-2-overlap/runs/functional-layout-original/source-records/architecture.json'
RESIDUAL_STREAM_LABELS = '((attn_out|pe_in|pe_out|l_out)-[0-9]+|inp_scaled)'


def now_ct() -> str:
    return datetime.now(ZoneInfo('America/Chicago')).isoformat()


def canonical_tokens_sha256(members: list[dict]) -> str:
    """Compute canonical SHA-256 of fixed conditional input token histories for Control C1."""
    payload = [
        dict(id=str(m['id']), tokens=[int(t) for t in list(m['tokens']) + list(m['recorded'])[:-1]])
        for m in sorted(members, key=lambda x: str(x['id']))
    ]
    raw = json.dumps(payload, separators=(',', ':'), sort_keys=True).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def emit_system_metrics(recorder: Recorder, *, step: int) -> dict[str, float]:
    """Sample live GPU/VRAM/power/CPU/RAM/disk hardware metrics and emit `system.*` to MLflow."""
    sampled: dict[str, float] = {}
    try:
        out = subprocess.check_output(
            [
                'nvidia-smi',
                '--id=0',
                '--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu',
                '--format=csv,noheader,nounits',
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
        parts = [float(p.strip()) for p in out.split(',')]
        if len(parts) >= 5:
            sampled['system.gpu_util_pct'] = parts[0]
            sampled['system.gpu_vram_used_gib'] = round(parts[1] / 1024.0, 4)
            sampled['system.gpu_vram_total_gib'] = round(parts[2] / 1024.0, 4)
            sampled['system.gpu_power_watts'] = round(parts[3], 2)
            sampled['system.gpu_temp_c'] = parts[4]
    except Exception:
        pass

    try:
        load1, _, _ = os.getloadavg()
        cpus = os.cpu_count() or 1
        sampled['system.cpu_load1_pct'] = round((load1 / float(cpus)) * 100.0, 2)
    except Exception:
        pass

    try:
        meminfo = {}
        for line in Path('/proc/meminfo').read_text(encoding='utf-8').splitlines():
            k, rest = line.split(':', 1)
            meminfo[k.strip()] = float(rest.strip().split()[0])
        if 'MemTotal' in meminfo and 'MemAvailable' in meminfo:
            tot_gib = meminfo['MemTotal'] / (1024.0 * 1024.0)
            used_gib = (meminfo['MemTotal'] - meminfo['MemAvailable']) / (1024.0 * 1024.0)
            sampled['system.ram_used_gib'] = round(used_gib, 4)
            sampled['system.ram_total_gib'] = round(tot_gib, 4)
    except Exception:
        pass

    try:
        st = os.statvfs(str(ROOT))
        free_gib = (st.f_bavail * st.f_frsize) / (1024.0 ** 3)
        sampled['system.disk_free_gib'] = round(free_gib, 4)
    except Exception:
        pass

    for k, v in sampled.items():
        recorder.metric(k, v, step=step)
    return sampled


def _read_label_matrix(sr: StreamRows, label: str, positions: list[int]) -> np.ndarray:
    """Fast contiguous extraction of `label` across `positions` via `StreamRows.copy_positions_into`."""
    width = int(sr.metadata[label]['width'])
    buf = np.empty((len(positions), width), dtype='<f4', order='C')
    sr.copy_positions_into(label, positions, buf, list(range(len(positions))))
    return buf


def _load_member_merges(path: Path, layers: int, seq_len: int, width: int = 1536) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Read one member's compact native merges `(inp0, l_outs, attn_outs, pe_ins, pe_outs)` from NVMe."""
    n_planes = 1 + (layers - 1) + 3 * layers
    arr = np.fromfile(path, dtype='<f4').reshape(n_planes, seq_len, width)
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


def capture_residual_batch(
    *,
    model_path: Path,
    run_dir: Path,
    tag: str,
    members: list[dict],
    layers: int,
    keep_merges_for_ids: set[str] | None = None,
    keep_merges_dir: Path | None = None,
) -> tuple[
    dict[str, tuple[list[np.ndarray], list[np.ndarray]]],
    dict[str, tuple[Path, int]],
    str,
]:
    """Run one identical-token native `observe-stream` residual capture for `members`.

    Returns `(turns_by_member, merge_files_by_member, observed_tokens_sha256)`.
    Spills kept member merges to `keep_merges_dir` on NVMe (~540 MB/member) so 48 GB hosts
    never hold 8+ GiB of native merges in RAM simultaneously.
    """
    keep_ids = keep_merges_for_ids or set()
    if keep_ids and keep_merges_dir is not None:
        if keep_merges_dir.exists():
            shutil.rmtree(keep_merges_dir, ignore_errors=True)
        keep_merges_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = run_dir / 'passes' / tag
    cases_path = run_dir / 'passes' / f'{tag}-cases.json'
    cases_path.parent.mkdir(parents=True, exist_ok=True)
    cases_payload = [
        dict(
            id=str(m['id']),
            tokens=[int(t) for t in list(m['tokens']) + list(m['recorded'])[:-1]],
            max_tokens=1,
            stream_labels=RESIDUAL_STREAM_LABELS,
        )
        for m in members
    ]
    cases_path.write_text(json.dumps(cases_payload), encoding='utf-8')
    obs_hash_items: list[dict[str, Any]] = []

    turns_by_member: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    merge_files_by_member: dict[str, tuple[Path, int]] = {}

    # Release cached PyTorch allocator blocks before spawning llama.cpp observe-stream.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    try:
        observe(model_path, cases_path, raw_dir, 0, 'conditional', 'capture', 'residual', run_dir / 'declaration.json')
        for m, c_in in zip(members, cases_payload):
            mid = str(m['id'])
            expected_len = len(c_in['tokens'])
            res_doc = json.loads((raw_dir / mid / 'result.json').read_text(encoding='utf-8'))
            if int(res_doc.get('prompt_tokens', -1)) != expected_len:
                raise ValueError(
                    f'Control C1 token-length mismatch for {mid}: '
                    f'observe-stream read {res_doc.get("prompt_tokens")} != expected {expected_len}'
                )
            obs_hash_items.append(dict(id=mid, tokens=c_in['tokens']))

            positions = list(range(expected_len))
            sr = StreamRows(raw_dir / mid, set(positions))
            try:
                inp0 = _read_label_matrix(sr, 'inp_scaled', positions)
                l_outs = [_read_label_matrix(sr, f'l_out-{l}', positions) for l in range(layers - 1)]
                attn_outs = [_read_label_matrix(sr, f'attn_out-{l}', positions) for l in range(layers)]
                pe_ins = [_read_label_matrix(sr, f'pe_in-{l}', positions) for l in range(layers)]
                pe_outs = [_read_label_matrix(sr, f'pe_out-{l}', positions) for l in range(layers)]
            finally:
                sr.close()
            shutil.rmtree(raw_dir / mid, ignore_errors=True)

            if mid in keep_ids and keep_merges_dir is not None:
                mpath = keep_merges_dir / f'{mid}.f32'
                with mpath.open('wb') as mfh:
                    inp0.tofile(mfh)
                    for arr in l_outs:
                        arr.tofile(mfh)
                    for arr in attn_outs:
                        arr.tofile(mfh)
                    for arr in pe_ins:
                        arr.tofile(mfh)
                    for arr in pe_outs:
                        arr.tofile(mfh)
                merge_files_by_member[mid] = (mpath, expected_len)

            t_list: list[np.ndarray] = []
            g_list: list[np.ndarray] = []
            for l in range(layers):
                h_a = inp0 if l == 0 else l_outs[l - 1]
                m_a = attn_outs[l]
                m_f = pe_ins[l]

                ha64 = h_a.astype(np.float64)
                ma64 = m_a.astype(np.float64)
                mf64 = m_f.astype(np.float64)
                nha = np.maximum(np.linalg.norm(ha64, axis=1, keepdims=True), 1e-12)
                nma = np.maximum(np.linalg.norm(ma64, axis=1, keepdims=True), 1e-12)
                nmf = np.maximum(np.linalg.norm(mf64, axis=1, keepdims=True), 1e-12)

                t_list.append((ma64 / nma - ha64 / nha).astype('<f4'))
                g_list.append((np.log(nma[:, 0]) - np.log(nha[:, 0])).astype('<f4'))
                t_list.append((mf64 / nmf - ma64 / nma).astype('<f4'))
                g_list.append((np.log(nmf[:, 0]) - np.log(nma[:, 0])).astype('<f4'))

            turns_by_member[mid] = (t_list, g_list)
    finally:
        if cases_path.exists():
            cases_path.unlink()
        shutil.rmtree(raw_dir, ignore_errors=True)

    obs_sha = hashlib.sha256(
        json.dumps(sorted(obs_hash_items, key=lambda x: x['id']), separators=(',', ':'), sort_keys=True).encode('utf-8')
    ).hexdigest()
    return turns_by_member, merge_files_by_member, obs_sha


def write_half0_eval_dir(
    *,
    out_dir: Path,
    model_sha256: str,
    fit_members: list[dict],
    order: list[tuple[int, int, str]],
    turns_by_member: dict[str, tuple[list[np.ndarray], list[np.ndarray]]],
) -> Path:
    """Write canonical Half-0 `turn-{kind}-{layer}.f32` & `gain-{kind}-{layer}.f32` stacked `[ans..., q...]`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_total = sum(int(m['steps']) for m in fit_members)
    q_total = sum(int(m['question']) for m in fit_members)
    total_rows = steps_total + q_total

    for pos_i, layer_i, kind_i in order:
        t_buf = np.empty((total_rows, 1536), dtype='<f4')
        g_buf = np.empty((total_rows,), dtype='<f4')
        ans_cur = 0
        q_cur = steps_total
        for m in fit_members:
            mid = str(m['id'])
            q_len = int(m['question'])
            s_len = int(m['steps'])
            t_seq = turns_by_member[mid][0][pos_i]
            g_seq = turns_by_member[mid][1][pos_i]
            t_buf[q_cur:q_cur + q_len] = t_seq[:q_len]
            g_buf[q_cur:q_cur + q_len] = g_seq[:q_len]
            t_buf[ans_cur:ans_cur + s_len] = t_seq[q_len:q_len + s_len]
            g_buf[ans_cur:ans_cur + s_len] = g_seq[q_len:q_len + s_len]
            ans_cur += s_len
            q_cur += q_len
        t_buf.tofile(out_dir / f'turn-{kind_i}-{layer_i}.f32')
        g_buf.tofile(out_dir / f'gain-{kind_i}-{layer_i}.f32')

    save(
        out_dir / 'index.json',
        dict(
            format='harmony-half0-eval/1',
            model_sha256=model_sha256,
            members=[m['id'] for m in fit_members],
            matrices=[dict(layer=l, kind=k, rows=total_rows) for _, l, k in order],
        ),
    )
    return out_dir


def evaluate_harmony_stop_signal(
    *,
    step_trace_summary: dict,
    initial_distance_to_correct: float,
    best_distance_to_correct: float,
    best_observed_distance: float,
    consecutive_without_closer: int,
    total_changed_values: int,
    alpha_accepted: float,
    grad_norm_sq: float,
    identical_tokens_verified: bool = True,
    identical_tokens_sha256: str | None = None,
) -> dict[str, Any]:
    """Open-ended computational-trace stop signal for all-participating-weights harmony training.

    Zero pass limits, zero frozen-0a requirement (0a moves freely as a participating layer;
    identical tokens are verified directly by SHA-256 of fixed input token histories), and
    zero protection veto gates (right/intact/prompt drift logged read-only).
    """
    if not identical_tokens_verified:
        raise ValueError('Control C1 failed: input token-history SHA-256 mismatch')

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
    truly_stalled = (float(grad_norm_sq) <= 0.0) or (float(alpha_accepted) <= 0.0 and int(total_changed_values) <= 0)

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
        control_0a_max_abs_turn=round(float(step_trace_summary.get('control_0a_max_abs_turn', 0.0)), 6),
        control_0a_max_abs_gain=round(float(step_trace_summary.get('control_0a_max_abs_gain', 0.0)), 6),
        protected_traces_preserved=bool(step_trace_summary.get('protected_traces_preserved', True)),
        eligible_progress=eligible_progress,
        best_observed_distance=next_best_observed,
        step_moved_closer_to_correct_trace=step_moved_closer,
        consecutive_steps_without_getting_closer=next_consec,
        weights_changed=int(total_changed_values) > 0,
        should_stop=should_stop,
        stop_reason=stop_reason,
    )


def run_harmony_experiment(run_dir: Path, *, skip_verify: bool = False) -> dict[str, Any]:
    """Execute a declared open-ended all-538-tensor harmony training run."""
    run = Path(run_dir).resolve()
    decl_path = run / 'declaration.json'
    if not skip_verify:
        check_native_run(run, decl_path)
    decl = json.loads(decl_path.read_text(encoding='utf-8'))
    rule = decl.get('rule') or {}

    if rule.get('freeze_any_participating_weight', False):
        raise ValueError('harmony_experiment forbids freezing any participating weight')
    if rule.get('protection_terms_enabled', False):
        raise ValueError('harmony_experiment forbids separate protection terms')

    members, index = exp.load_cohort(decl)
    fit_members, _unseen_members = exp.split_halves(members)
    tensors = json.loads(exp.TENSORS.read_text(encoding='utf-8'))
    arch_rel = rule.get('architecture_json')
    arch_path = (ROOT / arch_rel) if arch_rel else DEFAULT_ARCHITECTURE
    architecture = json.loads(arch_path.read_text(encoding='utf-8'))
    layers = int(architecture['layers'])
    order = list(exp.matrices(index['layers']))

    stock_baseline_dir, baseline_index_sha, baseline_integrity = exp._resolve_reused_stock_half0_baseline(
        decl, fit_members, order
    )

    wrong_members = [m for m in fit_members if not bool(m['correct'])]
    right_members = [m for m in fit_members if bool(m['correct'])]
    expected_w_sha = canonical_tokens_sha256(wrong_members)
    expected_c_sha = canonical_tokens_sha256(right_members)
    expected_fit_sha = canonical_tokens_sha256(fit_members)

    recorder = Recorder(
        run / 'observability' / 'events.jsonl',
        attributes={
            'run.name': run.name,
            'run.format': FORMAT,
            'model.sha256': decl['model_sha256'],
            'baseline.index_sha256': baseline_index_sha,
            'tokens.half0_sha256': expected_fit_sha,
        },
    )

    t_run_start = time.monotonic()
    try:
        emit_system_metrics(recorder, step=0)

        # Build Half-0 localizer once & reuse it in build_wrong_only_harmony_targets.
        correct_fit = np.array([bool(m['correct']) for m in fit_members], dtype=bool)
        fit_counts = [int(m['steps']) for m in fit_members]
        steps_total = sum(fit_counts)
        q_total = sum(int(m['question']) for m in fit_members)
        answer_of = np.concatenate([
            np.repeat(np.arange(len(fit_members)), fit_counts),
            np.repeat(np.arange(len(fit_members)), [int(m['question']) for m in fit_members]),
        ])

        t_h0 = np.empty((steps_total, len(order), 1536), dtype=np.float32)
        for pos_i, layer_i, kind_i in order:
            t_h0[:, pos_i, :] = exp._read_turn_prefix(
                stock_baseline_dir / f'turn-{kind_i}-{layer_i}.f32',
                steps_total,
                expected_total_rows=steps_total + q_total,
            )
        loc_full = core.localize_cohort_steps(t_h0, fit_counts, correct_fit, device=exp.DEVICE)
        del t_h0
        torch.cuda.empty_cache()

        targets, target_meta = build_wrong_only_harmony_targets(
            stock_baseline_dir=stock_baseline_dir,
            fit_members=fit_members,
            order=order,
            device=exp.DEVICE,
            loc_full=loc_full,
        )
        save(run / 'harmony-targets-meta.json', target_meta)

        # Stock reference profile (Step 0) for live 3-trace visualizer on port 8793.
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
            save_profile_path=run / 'stock-path-profile.json',
        )
        init_dist = float(stock_summary['mean_distance_to_correct_answer_trace'])
        (run / 'pass-0').mkdir(parents=True, exist_ok=True)
        shutil.copy2(run / 'stock-path-profile.json', run / 'pass-0' / 'path-profile.json')

        def _write_live_progress(
            phase: str,
            *,
            cur_pass: int = 0,
            best_p: int = 0,
            done: bool = False,
            status: str = 'running',
        ) -> None:
            save(
                run / 'live-progress.json',
                dict(
                    format=FORMAT,
                    run=run.name,
                    status=status,
                    done=bool(done),
                    phase=phase,
                    current_pass=int(cur_pass),
                    best_pass=int(best_p),
                    updated_ct=now_ct(),
                ),
            )

        _write_live_progress('step0_capturing_baseline_merges', cur_pass=0, best_p=0)

        # Prepare working GGUF copy and initialize 538-tensor model + F64 error-feedback state.
        working_dir = run / 'working'
        working_dir.mkdir(parents=True, exist_ok=True)
        working_model = working_dir / 'model.gguf'
        best_model = run / 'best_model.gguf'
        exp._copy_and_verify_model_gguf(ORIGINAL_MODEL, working_model, decl['model_sha256'], label='Stock -> working')

        wrong_ids = {str(m['id']) for m in wrong_members}
        active_token_ids = sorted({
            int(tok) for m in wrong_members for tok in (list(m['tokens']) + list(m['recorded'])[:-1])
        })

        model = Gemma4TraceModel(
            working_model,
            tensors,
            architecture,
            active_token_ids,
            device=exp.DEVICE,
        )
        ef_state = BF16ErrorFeedbackState(working_model, model.entries)

        print(
            f'[harmony] Started {run.name} | eligible={len(model.eligible_names)} tensors '
            f'(resident_gpu={model.resident_on_device}) | wrong_members={len(targets)} | '
            f'target_blocks={target_meta["diverging_blocks"]} | units={target_meta["total_trajectory_units"]} | '
            f'protection_rows=0 | stock_dist={init_dist:.6f} | tokens_sha={expected_fit_sha[:12]}',
            flush=True,
        )

        merges_scratch_dir = working_dir / 'cur-wrong-merges'
        # Capture Step-0 native merges for the 15 wrong answers onto NVMe so Step 1 can anchor immediately.
        with recorder.span('native.capture_wrong_merges', attributes={'training_step': 0}):
            _, cur_wrong_merge_files, obs_w0_sha = capture_residual_batch(
                model_path=working_model,
                run_dir=run,
                tag='step0-wrong-merges',
                members=wrong_members,
                layers=layers,
                keep_merges_for_ids=wrong_ids,
                keep_merges_dir=merges_scratch_dir,
            )
            if obs_w0_sha != expected_w_sha:
                raise ValueError(f'Control C1 Step-0 wrong token digest mismatch: {obs_w0_sha} != {expected_w_sha}')

        # Optional Step-0 Lean (h4/h5) Block-Jacobi diagonal Gauss-Newton curvature calibration.
        harmony_metric = str(rule.get('harmony_metric', 'euclidean'))
        if harmony_metric not in ('euclidean', 'block_jacobi_hutchinson'):
            raise ValueError(f'unsupported harmony_metric: {harmony_metric}')
        metric_diag: dict[str, float] | None = None
        metric_meta: dict[str, Any] = dict(metric_mode='euclidean')
        if harmony_metric == 'block_jacobi_hutchinson':
            num_probes = int(rule.get('hutchinson_probes', 4))
            hutch_seed = int(rule.get('hutchinson_seed', 20261130))

            def _make_step0_graph(t_obj):
                mpath, seq_len = cur_wrong_merge_files[t_obj.member_id]
                nat_in_np, nat_out_np = _load_member_merges(mpath, layers, seq_len, int(architecture['width']))
                return NativeAnchoredGraph(
                    model,
                    t_obj.tokens,
                    [torch.from_numpy(a) for a in nat_in_np],
                    [torch.from_numpy(a) for a in nat_out_np],
                )

            _write_live_progress('step0_calibrating_block_jacobi_curvature', cur_pass=0, best_p=0)
            with recorder.span('solver.calibrate_block_jacobi', attributes={'training_step': 0}):
                metric_diag, metric_meta = estimate_block_jacobi_metric(
                    model=model,
                    targets=targets,
                    graph_factory=_make_step0_graph,
                    num_probes=num_probes,
                    seed=hutch_seed,
                )
            save(run / 'harmony-metric.json', metric_meta)
            gs = metric_meta['group_summary']
            grp_str = ' '.join(f'{k}={v["median_D"]:.2e}' for k, v in sorted(gs.items()))
            print(
                f'[harmony] Block-Jacobi calibrated ({num_probes} probes x {len(targets)} answers = '
                f'{metric_meta["effective_samples_per_shared_tensor"]} eff samples, '
                f'{metric_meta["seconds"]:.1f}s, dyn_range={metric_meta["dynamic_range_ratio"]:.2e}) | '
                f'med D: {grp_str}',
                flush=True,
            )

        best_step = 0
        best_dist = init_dist
        best_observed_dist = init_dist
        consecutive_without_closer = 0
        step_history: list[dict[str, Any]] = []
        pass_idx = 0
        stop_signal: dict[str, Any] = {}

        while True:
            pass_idx += 1
            t_step = time.monotonic()
            pass_dir = run / f'pass-{pass_idx}'
            pass_dir.mkdir(parents=True, exist_ok=True)
            emit_system_metrics(recorder, step=pass_idx)

            with recorder.context(training_step=pass_idx), recorder.span('training.harmony_step'):
                # Lazy per-answer NVMe-backed NativeAnchoredGraph factory (~28.6 GiB peak host RAM!).
                def _make_graph(t_obj):
                    mpath, seq_len = cur_wrong_merge_files[t_obj.member_id]
                    nat_in_np, nat_out_np = _load_member_merges(mpath, layers, seq_len, int(architecture['width']))
                    return NativeAnchoredGraph(
                        model,
                        t_obj.tokens,
                        [torch.from_numpy(a) for a in nat_in_np],
                        [torch.from_numpy(a) for a in nat_out_np],
                    )

                # 1. Compute exact coupled 538-tensor VJP + JVP + nonlinear BF16 verification.
                # Keep cur_pass at the last completed pass on disk so port 8793 keeps displaying
                # the completed 70/70 blue curve while showing the active phase of pass_idx.
                completed_pass = max(0, pass_idx - 1)
                _write_live_progress(f'pass_{pass_idx}_solving_538_vjp_jvp', cur_pass=completed_pass, best_p=best_step)
                with recorder.span('solver.harmony_vjp_jvp'):
                    direction_cpu, alpha, step_diag = compute_coupled_harmony_step(
                        model=model,
                        targets=targets,
                        graph_factory=_make_graph,
                        state=ef_state,
                        metric_diag=metric_diag,
                    )
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # 2. Install ALL 538 tensors into working GGUF with exact F64 error-feedback.
                _write_live_progress(f'pass_{pass_idx}_installing_538_weights', cur_pass=completed_pass, best_p=best_step)
                with recorder.span('weights.install_all_538'):
                    install_diag = ef_state.apply_and_install(working_model, direction_cpu, alpha)
                    model.reload_from_cpu_dict(ef_state.stored)
                del direction_cpu
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                cur_sha = digest(working_model)

                # 3. Capture fresh native Half-0 residual traces in 2 bounded batches (15 W + 15 C),
                #    spilling the 15 W native merges directly to NVMe for the next step and verifying Control C1!
                _write_live_progress(f'pass_{pass_idx}_observing_native_half0', cur_pass=completed_pass, best_p=best_step)
                with recorder.span('native.capture_half0'):
                    w_turns, cur_wrong_merge_files, obs_w_sha = capture_residual_batch(
                        model_path=working_model,
                        run_dir=run,
                        tag=f'step{pass_idx}-w15',
                        members=wrong_members,
                        layers=layers,
                        keep_merges_for_ids=wrong_ids,
                        keep_merges_dir=merges_scratch_dir,
                    )
                    c_turns, _, obs_c_sha = capture_residual_batch(
                        model_path=working_model,
                        run_dir=run,
                        tag=f'step{pass_idx}-c15',
                        members=right_members,
                        layers=layers,
                        keep_merges_for_ids=set(),
                    )
                    tokens_ok = (obs_w_sha == expected_w_sha) and (obs_c_sha == expected_c_sha)
                    if not tokens_ok:
                        raise ValueError(
                            f'Control C1 token-history digest mismatch at Step {pass_idx}: '
                            f'w={obs_w_sha[:12]} (exp {expected_w_sha[:12]}), '
                            f'c={obs_c_sha[:12]} (exp {expected_c_sha[:12]})'
                        )
                    all_turns = w_turns | c_turns
                    eval_h0_dir = write_half0_eval_dir(
                        out_dir=pass_dir / 'eval-half0',
                        model_sha256=cur_sha,
                        fit_members=fit_members,
                        order=order,
                        turns_by_member=all_turns,
                    )
                    del w_turns, c_turns, all_turns

                # 4. Evaluate canonical Half-0 localized computational trace metrics & write port-8793 profile.
                per_mat_eval: list[dict] = []
                with recorder.span('native.evaluate_half0_trace'):
                    step_summary = exp._evaluate_localized_half0_dirs(
                        stock_baseline_dir,
                        eval_h0_dir,
                        order,
                        steps_total,
                        loc_full,
                        answer_of=answer_of,
                        objective_mode='unified_revision',
                        localized_stay_terms=False,
                        localized_unshrunk_donor=True,
                        localized_live_differential=False,
                        save_profile_path=pass_dir / 'path-profile.json',
                        per_matrix_out=per_mat_eval,
                    )
                shutil.rmtree(eval_h0_dir, ignore_errors=True)

                # 5. Evaluate open-ended computational-trace stop signal.
                stop_signal = evaluate_harmony_stop_signal(
                    step_trace_summary=step_summary,
                    initial_distance_to_correct=init_dist,
                    best_distance_to_correct=best_dist,
                    best_observed_distance=best_observed_dist,
                    consecutive_without_closer=consecutive_without_closer,
                    total_changed_values=int(install_diag['total_changed_values']),
                    alpha_accepted=float(alpha),
                    grad_norm_sq=float(step_diag.get('grad_norm_sq', 0.0)),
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

                step_secs = round(time.monotonic() - t_step, 2)
                jloc_doc = dict(
                    pass_idx=pass_idx,
                    model_sha256=cur_sha,
                    matrices_written=int(install_diag['tensors_changed']),
                    total_changed_values=int(install_diag['total_changed_values']),
                    stop_signal=stop_signal,
                    **step_summary,
                )
                save(pass_dir / 'half0-jloc.json', jloc_doc)
                save(
                    pass_dir / 'step-harmony.json',
                    dict(
                        pass_idx=pass_idx,
                        timestamp_ct=now_ct(),
                        model_sha256=cur_sha,
                        step_seconds=step_secs,
                        solver=step_diag,
                        install=install_diag,
                        stop_signal=stop_signal,
                    ),
                )
                # Write lightweight build.jsonl (70 rows) so splice_visual_feed.py shows 70/70 complete.
                with (pass_dir / 'build.jsonl').open('w', encoding='utf-8') as fh:
                    for pos_i, layer_i, kind_i in order:
                        m = per_mat_eval[pos_i]
                        row = dict(
                            pass_idx=pass_idx,
                            position=pos_i,
                            layer=layer_i,
                            kind=kind_i,
                            matrix=m['matrix'],
                            written=True,
                            path_gap_rms=round(float(m['path_gap_rms']), 5),
                            post_path_wrong_proj=round(float(m['active_along_matched_gap']), 4),
                            post_path_sq_closed_pct=round(float(m['active_sq_err_closed_pct']), 2),
                            post_corr_drift_rms=round(float(m['right_step_rms']), 5),
                            dw_over_w_pct=install_diag['total_dw_over_w_pct'],
                            changed_values=install_diag['total_changed_values'],
                        )
                        fh.write(json.dumps(row) + '\n')
                _write_live_progress(f'pass_{pass_idx}_done', cur_pass=pass_idx, best_p=best_step)

                # Emit structured MLflow metrics for this step.
                recorder.metric('native.distance_to_correct_answer_trace', dist_now, step=pass_idx)
                recorder.metric('native.distance_to_original_wrong_trace', float(stop_signal['distance_to_original_wrong_trace']), step=pass_idx)
                recorder.metric('native.true_distance_closed_fraction', float(stop_signal['true_distance_closed_fraction']), step=pass_idx)
                recorder.metric('native.median_active_sq_err_closed_pct', float(step_summary['median_active_sq_err_closed_pct']), step=pass_idx)
                recorder.metric('native.diverging_blocks_inside_resolution_frac', float(stop_signal['fraction_of_diverging_blocks_inside_correct_resolution']), step=pass_idx)
                recorder.metric('native.median_right_step_rms', float(step_summary['median_right_step_rms']), step=pass_idx)
                recorder.metric('native.median_intact_wrong_step_rms', float(step_summary['median_intact_wrong_step_rms']), step=pass_idx)
                recorder.metric('native.median_prompt_step_rms', float(step_summary['median_prompt_step_rms']), step=pass_idx)
                recorder.metric('solver.objective_before', float(step_diag.get('objective_before', 0.0)), step=pass_idx)
                recorder.metric('solver.objective_after_preview', float(step_diag.get('objective_after_bf16_preview', 0.0)), step=pass_idx)
                recorder.metric('solver.alpha_star', float(step_diag.get('alpha_star', 0.0)), step=pass_idx)
                recorder.metric('solver.alpha_accepted', float(alpha), step=pass_idx)
                recorder.metric('solver.adjoint_rel_err', float(step_diag.get('adjoint_rel_err', 0.0)), step=pass_idx)
                recorder.metric('solver.total_dw_over_w_pct', float(install_diag['total_dw_over_w_pct']), step=pass_idx)
                recorder.metric('solver.max_tensor_dw_over_w_pct', float(install_diag['max_tensor_dw_over_w_pct']), step=pass_idx)
                recorder.metric('ops.step_seconds', step_secs, step=pass_idx)
                emit_system_metrics(recorder, step=pass_idx)

                step_history.append(dict(
                    pass_idx=pass_idx,
                    model_sha256=cur_sha,
                    dist_to_correct=dist_now,
                    closed_pct=round(float(stop_signal['true_distance_closed_fraction']) * 100.0, 2),
                    sq_closed_pct=round(float(step_summary['median_active_sq_err_closed_pct']), 2),
                    res_inside=int(step_summary['diverging_blocks_inside_correct_resolution_count']),
                    res_total=int(step_summary['diverging_blocks_count']),
                    right_rms=round(float(step_summary['median_right_step_rms']), 5),
                    tot_dw_pct=install_diag['total_dw_over_w_pct'],
                    max_dw_pct=install_diag['max_tensor_dw_over_w_pct'],
                    max_tensor=install_diag['max_tensor_name'],
                    tensors_changed=install_diag['tensors_changed'],
                    alpha=alpha,
                    backtracks=step_diag.get('backtracks', 0),
                    adjoint_rel_err=step_diag.get('adjoint_rel_err', 0.0),
                    stop_reason=stop_signal['stop_reason'],
                    step_seconds=step_secs,
                ))
                print(
                    f'[Step {pass_idx}] dist={dist_now:.4f} (orig={init_dist:.4f}, '
                    f'closed={float(stop_signal["true_distance_closed_fraction"])*100:+.1f}%, '
                    f'sq={float(step_summary["median_active_sq_err_closed_pct"]):+.1f}%, '
                    f'res={step_summary["diverging_blocks_inside_correct_resolution_count"]}/{step_summary["diverging_blocks_count"]}) | '
                    f'right_diag={float(step_summary["median_right_step_rms"]):.4f} | '
                    f'dW/W={install_diag["total_dw_over_w_pct"]:.3f}% max={install_diag["max_tensor_dw_over_w_pct"]:.3f}% '
                    f'({install_diag["max_tensor_name"]}) chg={install_diag["tensors_changed"]}/538 | '
                    f'adj_err={step_diag.get("adjoint_rel_err", 0.0):.2e} bt={step_diag.get("backtracks", 0)} '
                    f'({step_secs:.1f}s) -> {stop_signal["stop_reason"]}',
                    flush=True,
                )

                if bool(stop_signal['should_stop']):
                    break

        best_row = next((s for s in step_history if s['pass_idx'] == best_step), step_history[-1] if step_history else {})
        closed_best = (1.0 - best_dist / max(init_dist, 1e-12)) * 100.0
        result = dict(
            format=FORMAT,
            completed_at_ct=now_ct(),
            run_name=run.name,
            total_seconds=round(time.monotonic() - t_run_start, 2),
            eligible_tensors=len(model.eligible_names),
            frozen_participating_tensors=0,
            protection_rows=0,
            identical_tokens_sha256=expected_fit_sha,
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
                p1_closed_gt_50pct=bool(closed_best > 50.0),
                p2_peak_tensor_dw_lt_6pct=bool(float(best_row.get('max_dw_pct', 999.0)) < 6.0),
                c1_identical_tokens_verified=bool(stop_signal.get('identical_tokens_verified', False)),
                stop_reason=str(stop_signal.get('stop_reason', '')),
            ),
            failures_only=dict(
                non_improving_steps=[
                    s for idx_s, s in enumerate(step_history)
                    if idx_s > 0 and s['dist_to_correct'] >= min(x['dist_to_correct'] for x in step_history[:idx_s])
                ],
                max_adjoint_rel_err=max((float(s.get('adjoint_rel_err', 0.0)) for s in step_history), default=0.0),
                max_tensor_dw_pct_seen=max((float(s.get('max_dw_pct', 0.0)) for s in step_history), default=0.0),
                max_right_rms_seen=max((float(s.get('right_rms', 0.0)) for s in step_history), default=0.0),
            ),
            what_this_changes=(
                f'All-538-tensor zero-freeze zero-protection harmony training ran {pass_idx} open-ended '
                f'steps on Clean-60-v2 Half 0, moving distance_to_correct {init_dist:.4f} -> {best_dist:.4f} '
                f'({closed_best:+.1f}% at step {best_step}, peak tensor dW/W={best_row.get("max_dw_pct", 0.0):.3f}%) '
                f'before stopping on {stop_signal.get("stop_reason")}. Post-run unseen Half-1 and 90-question '
                f'native evaluation follow separately on best_model.gguf.'
            ),
        )
        _write_live_progress('complete', cur_pass=pass_idx, best_p=best_step, done=True, status='complete')
        save(run / 'result.json', result)
        recorder.close(status='FINISHED', stop_reason=str(stop_signal.get('stop_reason', 'finished')))
        print(f'[harmony] COMPLETE: best_step={best_step} best_dist={best_dist:.6f} stop={stop_signal.get("stop_reason")}', flush=True)
        return result
    except BaseException as err:
        recorder.close(status='FAILED', error=type(err).__name__)
        raise


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('usage: python harmony_experiment.py <run_dir>')
    run_harmony_experiment(Path(sys.argv[1]))


if __name__ == '__main__':
    main()
