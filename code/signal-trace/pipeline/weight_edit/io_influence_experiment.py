"""Declared computation-only experiment runner for `io-influence-path/6` and `io-influence-path/7`.

Composes `io_influence_path.py`, DTW-free `io_influence_ops.py` (`passed`, `weights_of`,
`labels_of`, `matrix_in`), and `pipeline.observability.recorder.Recorder`
(`weight-patterns-observability/1`, `research-operations/1`).

Strict token-purity & zero-leakage guarantees:
  - Zero GGUF vocabulary reading, zero answer-text parsing, zero verdict scoring,
    zero free-generation word chasing, and zero DTW imports (enforced by
    `pipeline/research_guard/purity_guard.py` via `verify_round2.py`).
  - Fitting Half (`Half 0`, 15 wrong + 15 correct) supplies Stock I/O localization,
    targets, and all 70 per-matrix BF16 solves with internal 2-fold held-out BF16 CV.
  - Unseen Held-Out Half (`Half 1`, 15 wrong + 15 correct) NEVER enters localization,
    targets, variance, gradients, ridge choice, or pass selection; evaluated ONLY on
    identical tokens after the sealed BF16 model is built.
  - `reserved-40b` and no-fit panels are never opened or referenced.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch

from pipeline.native_records.native_trace import checkpoint_values
from pipeline.native_records.run_declaration import check_native_run, digest
from pipeline.observability.instrumentation import IO_INFLUENCE_TARGETS, instrument
from pipeline.observability.recorder import Recorder
from pipeline.paths import ORIGINAL_MODEL, ROOT, ROUND_TWO_RUNS
from pipeline.weight_edit import io_influence_path as core
from pipeline.weight_edit.a2 import save, to_bf16
from pipeline.weight_edit.a2_pattern import KINDS, WIDE
from pipeline.weight_edit.io_influence_ops import (
    CORRESPONDENCE,
    DEVICE,
    INPUTS,
    TENSORS,
    labels_of,
    matrices,
    matrix_in,
    passed,
    weights_of,
)
from pipeline.weight_edit.training_state_client import (
    TrainingStateClient,
    extract_block_trace_snapshot,
    extract_layer_update_payload,
)

OPERATION = 'io-influence-path-pass'
# Canonical computational-trace stop signal (November 29, 2026).
# Arbitrary step/pass limits must NEVER exist in this algorithm: iterative training runs
# open-endedly until the wrong answer's computational trace approximates the spotless
# correct answer's computational trace (closer to correct than to original wrong and
# inside the correct trace's natural resolution) or physically stops getting closer.
CANONICAL_TRACE_STOP_SIGNAL = 'wrong_trace_approximated_correct_trace'
STOPPING_MODES = (CANONICAL_TRACE_STOP_SIGNAL,)
TRACE_RESOLUTION_VERSION = 2  # per-answer RMS against matched clean leave-one-out variation
# Minimum causal observation-and-reaction interval from round-2-method.json (2 consecutive
# steps with zero reduction in distance to the correct answer trace confirm a genuine stall
# rather than a single-step nonlinear cascade transient).
CONSECUTIVE_NON_IMPROVING_STEPS_BEFORE_STOP = 2
CT = ZoneInfo('America/Chicago')


def now_ct() -> str:
    return datetime.now(CT).isoformat()


def load_cohort(declaration: dict | None = None) -> tuple[list[dict], dict]:
    """Load the 60 answers with prompt & recorded tokens (default: Old Cohort 60; optional custom cohort_source)."""
    rule = (declaration or {}).get('rule') or {}
    cohort_rel = rule.get('cohort_source')
    if cohort_rel:
        tokens_rel = rule.get('cohort_tokens_source')
        if not tokens_rel:
            raise ValueError('rule.cohort_source requires rule.cohort_tokens_source')
        c_rows = json.loads((ROOT / str(cohort_rel)).read_text())
        t_rows = {r['id']: r for r in json.loads((ROOT / str(tokens_rel)).read_text())}
        members: list[dict] = []
        for row in c_rows:
            tr = t_rows[row['id']]
            toks = [int(x) for x in tr['tokens']]
            rec = [int(x) for x in tr['recorded_tokens']]
            q_pos = int(tr['question_positions'])
            steps = int(tr['steps'])
            if len(toks) != q_pos + 1 or len(rec) != steps:
                raise ValueError(f"{row['id']}: custom cohort token counts disagree with question/step counts")
            members.append(dict(
                id=row['id'],
                correct=bool(row['correct']),
                half=int(row['half']),
                steps=steps,
                question=q_pos,
                tokens=toks,
                recorded=rec,
                expected=row['expected'],
                parameters=row.get('parameters'),
                layout=row.get('layout'),
            ))
        return members, dict(layers=list(range(35)), cohort_source=str(cohort_rel))

    members = json.loads((CORRESPONDENCE / 'members.json').read_text())['members']
    index = json.loads((INPUTS / 'index.json').read_text())
    if [m['id'] for m in members] != [a['id'] for a in index['answers']]:
        raise ValueError('Correspondence members differ from recorded input-overlap answers')
    wide = {m['id']: m for m in json.loads((WIDE / 'members.json').read_text())}
    for m, a in zip(members, index['answers']):
        wm = wide[m['id']]
        m.update(
            steps=a['steps'],
            question=a['question_positions'],
            tokens=wm['tokens'],
            recorded=wm['recorded_tokens'],
            expected=wm['expected'],
            correct=bool(m['correct']),
        )
        if len(m['tokens']) != m['question'] + 1 or len(m['recorded']) != m['steps']:
            raise ValueError(f"{m['id']}: recorded row counts disagree with token counts")
    return members, index


def load_background_anchor(declaration: dict | None = None) -> list[dict]:
    """Load ordinary-text training background staying prompts (disjoint from held-out ordinary spillover prompts)."""
    bg_rel = ((declaration or {}).get('rule') or {}).get('background_anchor_source')
    if not bg_rel:
        return []
    rows = json.loads((ROOT / str(bg_rel)).read_text())
    out: list[dict] = []
    for row in rows:
        toks = [int(x) for x in row['tokens']]
        rec = [int(x) for x in row['recorded']]
        q_pos = int(row['question'])
        steps = int(row['steps'])
        if len(toks) != q_pos + 1 or len(rec) != steps:
            raise ValueError(f"{row['id']}: background anchor token counts disagree")
        out.append(dict(id=row['id'], tokens=toks, recorded=rec, question=q_pos, steps=steps))
    return out


def split_halves(members: list[dict]) -> tuple[list[dict], list[dict]]:
    """Deterministic split: honors explicit `half` (0/1) if present on all members, else alternating even/odd."""
    if members and all('half' in m for m in members):
        fit_members = [m for m in members if int(m['half']) == 0]
        unseen_members = [m for m in members if int(m['half']) == 1]
        return fit_members, unseen_members
    correct = np.array([m['correct'] for m in members])
    half0_mask = np.zeros(len(members), dtype=bool)
    for grp in (~correct, correct):
        half0_mask[np.flatnonzero(grp)[::2]] = True
    fit_members = [m for m, flag in zip(members, half0_mask) if flag]
    unseen_members = [m for m, flag in zip(members, half0_mask) if not flag]
    return fit_members, unseen_members


def _split_passed_with_bg(
    arr: np.ndarray,
    fit_members: list[dict],
    bg_members: list[dict],
) -> tuple[np.ndarray, np.ndarray]:
    """Split a combined `passed(..., fit_members + bg_members)` array into exact `(fit_rows, bg_rows)` matching
    individual `passed(..., fit_members)` and `passed(..., bg_members)` row order (`[answers..., questions...]`)."""
    n_fit_s = sum(int(m['steps']) for m in fit_members)
    n_bg_s = sum(int(m['steps']) for m in bg_members)
    n_fit_q = sum(int(m['question']) for m in fit_members)
    n_bg_q = sum(int(m['question']) for m in bg_members)
    if arr.shape[0] != n_fit_s + n_bg_s + n_fit_q + n_bg_q:
        raise ValueError(f'Combined passed rows {arr.shape[0]} != expected {n_fit_s + n_bg_s + n_fit_q + n_bg_q}')
    if not bg_members:
        return arr, arr[:0]
    fit_part = np.concatenate([arr[:n_fit_s], arr[n_fit_s + n_bg_s : n_fit_s + n_bg_s + n_fit_q]], axis=0)
    bg_part = np.concatenate([arr[n_fit_s : n_fit_s + n_bg_s], arr[n_fit_s + n_bg_s + n_fit_q:]], axis=0)
    return fit_part, bg_part


def _write_gguf_matrix(model_path: Path, binding: dict, realized: torch.Tensor) -> None:
    """Write exact `ggml_fp32_to_bf16` column-major bytes into `model_path` at `binding['offset_bytes']`."""
    stored_bits = to_bf16(realized.detach().cpu().numpy().ravel(order='F'))
    if stored_bits.nbytes != int(binding['bytes']):
        raise ValueError(f"{binding['name']}: byte size {stored_bits.nbytes} != {binding['bytes']}")
    with model_path.open('r+b') as fh:
        fh.seek(int(binding['offset_bytes']))
        if len(fh.read(int(binding['bytes']))) != stored_bits.nbytes:
            raise ValueError(f"{binding['name']}: short read at GGUF offset")
        fh.seek(int(binding['offset_bytes']))
        fh.write(stored_bits.tobytes())
        fh.flush()


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + '\n')
    tmp.replace(path)


def _read_background(folder: Path, kind: str, layer: int, rows: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Read the complete enrolled capture, including prompt rows and control 0a."""
    def read(channel: str, width: int, expected: int | None) -> np.ndarray:
        path = folder / f'{channel}-{kind}-{layer}.f32'
        with path.open('rb') as stream:
            size = os.fstat(stream.fileno()).st_size
            count, remainder = divmod(size, width * 4)
            if not count or remainder or (expected is not None and count != expected):
                raise ValueError(f'Invalid background rows in {path.name}: {size} bytes, expected {expected} rows')
            data = np.fromfile(stream, dtype='<f4')
        if data.size != count * width:
            raise ValueError(f'Incomplete background read: {path.name}')
        return data

    turn = read('turn', 1536, rows).reshape(-1, 1536)
    return turn, read('gain', 1, len(turn))


def _read_turn_prefix(
    path: Path,
    n_rows: int,
    *,
    expected_total_rows: int | None = None,
    width: int = 1536,
) -> np.ndarray:
    """Read only the leading `n_rows` answer rows from a `<f4` turn file after full-file size validation."""
    row_bytes = 4 * width
    fsize = path.stat().st_size
    if fsize % row_bytes != 0:
        raise ValueError(f'{path}: byte size {fsize} is not divisible by {row_bytes}')
    total_rows = fsize // row_bytes
    if expected_total_rows is not None and total_rows != expected_total_rows:
        raise ValueError(f'{path}: rows {total_rows} != expected {expected_total_rows}')
    if n_rows < 0 or n_rows > total_rows:
        raise ValueError(f'{path}: prefix rows {n_rows} out of range for total {total_rows}')
    if n_rows == 0:
        return np.empty((0, width), dtype='<f4')
    arr = np.fromfile(path, dtype='<f4', count=n_rows * width)
    if arr.size != n_rows * width:
        raise ValueError(f'{path}: short read {arr.size} != expected {n_rows * width}')
    return arr.reshape(n_rows, width)


def weights_of_from_model(model_path: Path, tensors: dict, layer: int, kind: str) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Load current BF16 matrix W from `model_path` (e.g. M^{(p-1)}) and its RMSNorm scale g."""
    binding = tensors[f'blk.{layer}.{KINDS[kind][1]}.weight']
    g_binding = tensors[f'blk.{layer}.{KINDS[kind][2]}.weight']
    g = torch.from_numpy(checkpoint_values(model_path, g_binding).astype('f4').ravel()).to(DEVICE)
    w = matrix_in(model_path, binding)
    return binding, w, g


def _select_builder_mode(declaration: dict) -> str:
    """Select `'single_pass'` (`io-influence-path/6`) vs `'iterative_localized'` (`io-influence-path/7`).

    Iterative mode is selected strictly by `rule.iterative is True` or
    `rule.stopping_mode == 'wrong_trace_approximated_correct_trace'` (requiring
    `objective_mode == 'localized'` on identical tokens). Rejects retired/unknown
    `stopping_mode` values and conflicting `iterative=False` + canonical stop-signal flags.
    """
    rule = declaration.get('rule') or {}
    obj_mode = str(rule.get('objective_mode', 'independent'))
    if obj_mode not in core.OBJECTIVE_MODES:
        raise ValueError(f'Unknown objective_mode {obj_mode!r}; expected one of {core.OBJECTIVE_MODES}')
    if bool(rule.get('per_correct_stock_anchor', False)):
        raise ValueError('Legacy non-localized `per_correct_stock_anchor` loop is retired')
    raw_stopping_mode = rule.get('stopping_mode')
    if raw_stopping_mode is not None and str(raw_stopping_mode) not in STOPPING_MODES:
        raise ValueError(
            f'Unsupported stopping_mode {raw_stopping_mode!r}; expected {CANONICAL_TRACE_STOP_SIGNAL!r}'
        )
    if rule.get('iterative') is False and raw_stopping_mode == CANONICAL_TRACE_STOP_SIGNAL:
        raise ValueError(
            'Conflicting rule flags: iterative=False cannot be combined with '
            f'stopping_mode={CANONICAL_TRACE_STOP_SIGNAL!r}'
        )
    explicit_iter = bool(rule.get('iterative', False)) or (
        raw_stopping_mode == CANONICAL_TRACE_STOP_SIGNAL
    )
    if explicit_iter:
        if obj_mode not in core.LOCALIZED_COHORT_MODES:
            raise ValueError(
                'Legacy non-localized free-generation multi-pass loops are retired; '
                'iterative execution requires objective_mode="localized" or "unified_revision" on identical tokens.'
            )
        return 'iterative_localized'
    if obj_mode == 'unified_revision':
        raise ValueError(
            'objective_mode="unified_revision" is a model-revision objective: it runs in the '
            f'open-ended loop under stopping_mode={CANONICAL_TRACE_STOP_SIGNAL!r}, not as a single pass.'
        )
    return 'single_pass'


def _verify_baseline_dir_integrity(
    baseline_dir: Path,
    fit_members: list[dict],
    order: list[tuple[int, int, str]],
    *,
    expected_model_sha256: str,
    manifest_path: Path | None = None,
    require_manifest: bool = False,
) -> dict:
    """Verify full byte-level SHA-256 content integrity of a reused Stock baseline directory.

    Checks `index.json` metadata/digest, exact `.f32` directory inventory (refusing missing OR
    unexpected extra `.f32` files) and byte sizes across all 70 matrices (140 `.f32` files),
    and—when `manifest_path` is provided (mandatory when `require_manifest=True`)—verifies every
    single `.f32` file's SHA-256 digest against the frozen read-only manifest. Never claims
    independent reproduction.
    """
    bdir = baseline_dir.resolve()
    if require_manifest and manifest_path is None:
        raise ValueError(
            'Reusing a Stock baseline requires an explicit manifest (`rule.stock_half0_baseline_manifest`) '
            'binding all 140 `.f32` SHA-256 digests'
        )
    index_path = bdir / 'index.json'
    if not index_path.is_file():
        raise ValueError(f'Missing Stock baseline index manifest {index_path}')
    bdoc = json.loads(index_path.read_text())
    expected_ids = [m['id'] for m in fit_members]
    if bdoc.get('model_sha256') != expected_model_sha256:
        raise ValueError(
            f'Stock Half-0 baseline index model_sha256 {bdoc.get("model_sha256")} '
            f'disagrees with declaration {expected_model_sha256}'
        )
    if bdoc.get('members') != expected_ids:
        raise ValueError('Stock Half-0 baseline index members disagree with Half-0 fit_members')

    expected_rows = sum(int(m['steps']) + int(m['question']) for m in fit_members)
    files_sha: dict[str, str] = {}
    files_bytes: dict[str, int] = {}
    for _, layer_i, kind_i in order:
        for what, width in (('turn', 1536), ('gain', 1)):
            fname = f'{what}-{kind_i}-{layer_i}.f32'
            fpath = bdir / fname
            if not fpath.is_file():
                raise ValueError(f'Missing baseline array {fname} in {bdir}')
            exp_bytes = expected_rows * width * 4
            got_bytes = fpath.stat().st_size
            if got_bytes != exp_bytes:
                raise ValueError(f'{fpath}: byte size {got_bytes} != expected {exp_bytes} ({expected_rows} rows)')
            files_sha[fname] = digest(fpath)
            files_bytes[fname] = got_bytes

    present_f32 = {p.name for p in bdir.glob('*.f32')}
    extra_f32 = sorted(present_f32 - set(files_sha.keys()))
    if extra_f32:
        raise ValueError(f'Unexpected extra `.f32` file(s) in {bdir}: {", ".join(extra_f32[:5])}')

    index_sha = digest(index_path)
    agg_digest = hashlib.sha256(
        ''.join(f'{k}:{files_sha[k]}\n' for k in sorted(files_sha)).encode('utf-8')
    ).hexdigest()

    manifest_verified = False
    manifest_sha = None
    manifest_rel = None
    if manifest_path is not None:
        mpath = manifest_path.resolve()
        if not mpath.is_file():
            raise ValueError(f'Missing stock_half0_baseline_manifest {mpath}')
        mdoc = json.loads(mpath.read_text())
        if mdoc.get('model_sha256') != expected_model_sha256:
            raise ValueError('Baseline content manifest model_sha256 disagrees with declaration')
        if mdoc.get('members') != expected_ids:
            raise ValueError('Baseline content manifest members disagree with Half-0 fit_members')
        if mdoc.get('index_sha256') != index_sha:
            raise ValueError(
                f'Baseline index.json SHA-256 mismatch: expected {mdoc.get("index_sha256")}, got {index_sha}'
            )
        exp_map = mdoc.get('files_sha256') or {}
        if len(exp_map) != len(files_sha) or set(exp_map.keys()) != set(files_sha.keys()):
            raise ValueError(
                f'Baseline content manifest file set mismatch ({len(exp_map)} vs {len(files_sha)})'
            )
        mismatched = [k for k, v in files_sha.items() if exp_map.get(k) != v]
        if mismatched:
            raise ValueError(
                f'Reused baseline content SHA-256 mismatch on {len(mismatched)} file(s): {", ".join(mismatched[:5])}'
            )
        if mdoc.get('files_digest_sha256') != agg_digest:
            raise ValueError(
                f'Baseline content manifest files_digest_sha256 mismatch: '
                f'expected {mdoc.get("files_digest_sha256")}, got {agg_digest}'
            )
        exp_bytes_map = mdoc.get('files_bytes')
        if exp_bytes_map is not None:
            size_bad = [k for k, v in files_bytes.items() if exp_bytes_map.get(k) != v]
            if size_bad:
                raise ValueError(f'Reused baseline byte-size mismatch on {len(size_bad)} file(s): {", ".join(size_bad[:5])}')
        manifest_verified = True
        manifest_sha = digest(mpath)
        manifest_rel = str(mpath.relative_to(ROOT)) if mpath.is_relative_to(ROOT) else str(mpath)

    return dict(
        mode='reused_baseline_content_integrity',
        independent_reproduction=False,
        baseline_dir=str(bdir.relative_to(ROOT)) if bdir.is_relative_to(ROOT) else str(bdir),
        files=len(files_sha),
        manifest_verified=manifest_verified,
        manifest_path=manifest_rel,
        manifest_sha256=manifest_sha,
        index_sha256=index_sha,
        files_digest_sha256=agg_digest,
    )


def _resolve_reused_stock_half0_baseline(
    declaration: dict,
    fit_members: list[dict],
    order: list[tuple[int, int, str]],
) -> tuple[Path, str, dict]:
    """Resolve and manifest-verify a reused Stock Half-0 baseline declared in `declaration['rule']`."""
    rule = declaration.get('rule') or {}
    has_custom_cohort = bool(rule.get('cohort_source'))
    ref_rel = rule.get(
        'stock_half0_reference_baseline',
        None if has_custom_cohort else 'studies/04-round-2-overlap/runs/io-influence-path-iter1/baseline',
    )
    if not ref_rel:
        raise ValueError('rule.reuse_stock_half0_baseline=True with custom cohort_source requires rule.stock_half0_reference_baseline')
    manifest_rel = rule.get('stock_half0_baseline_manifest')
    if not manifest_rel:
        raise ValueError(
            'rule.reuse_stock_half0_baseline=True requires rule.stock_half0_baseline_manifest '
            'binding all 140 `.f32` content SHA-256 digests'
        )
    baseline_dir = (ROOT / str(ref_rel)).resolve()
    manifest_path = (ROOT / str(manifest_rel)).resolve()
    integrity = _verify_baseline_dir_integrity(
        baseline_dir,
        fit_members,
        order,
        expected_model_sha256=declaration['model_sha256'],
        manifest_path=manifest_path,
        require_manifest=True,
    )
    return baseline_dir, str(integrity['index_sha256']), integrity


def _copy_and_verify_model_gguf(src: Path, dst: Path, expected_sha256: str, *, label: str = 'starting GGUF') -> str:
    """Copy `src` to `dst` while streaming SHA-256 and verifying copied bytes match `expected_sha256`.

    Raises ValueError (removing `dst`) on any byte mismatch so editing NEVER begins on
    an unverified GGUF copy — including when a Stock Half-0 baseline is reused.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with src.open('rb') as fin, dst.open('wb') as fout:
        while True:
            chunk = fin.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            fout.write(chunk)
    actual_sha = h.hexdigest()
    if actual_sha != expected_sha256:
        dst.unlink(missing_ok=True)
        raise ValueError(
            f'{label} SHA-256 mismatch while copying {src} -> {dst}: '
            f'expected {expected_sha256}, got {actual_sha}'
        )
    return actual_sha


def acquire_same_mode_baseline(
    run: Path,
    fit_members: list[dict],
    tensors: dict,
    order: list[tuple[int, int, str]],
    recorder: Recorder,
    *,
    model_path: Path = ORIGINAL_MODEL,
    expected_model_sha256: str | None = None,
    folder: Path | None = None,
    tag_prefix: str = 'baseline',
) -> tuple[Path, str]:
    """Acquire exact same-mode (`passed`) baseline `(turn, gain)` for `fit_members` on `model_path`."""
    folder = folder if folder is not None else (run / 'baseline')
    manifest = folder / 'index.json'
    if manifest.exists():
        raise ValueError(f'Refusing to reuse existing baseline manifest {manifest}; declare a fresh run folder')
    model_sha = digest(model_path)
    if expected_model_sha256 is not None and model_sha != expected_model_sha256:
        raise ValueError(
            f'Baseline capture model {model_path} SHA-256 {model_sha} disagrees with declared {expected_model_sha256}'
        )
    folder.mkdir(parents=True, exist_ok=True)
    layers = sorted({layer for _, layer, _ in order})
    report = []
    with recorder.span('pass.baseline', attributes={'input.members': len(fit_members), 'input.layers': len(layers), 'input.tag': tag_prefix}) as out:
        for start in range(0, len(layers), 5):
            grp = layers[start:start + 5]
            wanted = [lbl for layer in grp for kind in KINDS for lbl in labels_of(layer, kind)]
            t0 = time.monotonic()
            rows = dict(zip(wanted, passed(model_path, run, f'{tag_prefix}-{grp[0]}', wanted, fit_members)))
            secs = round(time.monotonic() - t0, 2)
            for layer in grp:
                for kind in KINDS:
                    _, w, g = weights_of_from_model(model_path, tensors, layer, kind)
                    x_lbl, h_lbl = labels_of(layer, kind)
                    # `passed()` evaluates all tokens in one batch; native CUDA `ggml_mul_mat`
                    # rounds multi-token inputs to BF16 before multiplying (tube.py:multiplied).
                    x = core.rounded_bf16_exact(torch.from_numpy(np.ascontiguousarray(rows[x_lbl])).to(DEVICE))
                    h = torch.from_numpy(np.ascontiguousarray(rows[h_lbl])).to(DEVICE)
                    with torch.no_grad():
                        m = core.MergeIO(x @ w, h, g)
                        h_norm = h.norm(dim=1, keepdim=True).clamp_min(1e-12)
                        orig_turn = (m.to - h / h_norm).cpu().numpy().astype('<f4')
                        orig_gain = (m.log_size - torch.log(h_norm[:, 0])).cpu().numpy().astype('<f4')
                    orig_turn.tofile(folder / f'turn-{kind}-{layer}.f32')
                    orig_gain.tofile(folder / f'gain-{kind}-{layer}.f32')
                    report.append(dict(layer=layer, kind=kind, rows=int(orig_turn.shape[0]), pass_seconds=secs))
                    del x, h, w, g, m, h_norm, orig_turn, orig_gain
                    torch.cuda.empty_cache()
            del rows
        out['output.matrices'] = len(report)
    save(manifest, dict(format='io-influence-baseline/1', model_sha256=model_sha, members=[m['id'] for m in fit_members], matrices=report))
    return folder, digest(manifest)


def build_pass(
    run: Path,
    declaration: dict,
    recorder: Recorder,
    state_client: TrainingStateClient | None = None,
) -> tuple[Path, str]:
    """Run the complete single-pass 70-matrix path-order BF16 build on Half 0 (`io-influence-path/6`)."""
    members, index = load_cohort(declaration)
    fit_members, unseen_members = split_halves(members)
    bg_members = load_background_anchor(declaration)
    tensors = json.loads(TENSORS.read_text())
    order = list(matrices(index['layers']))
    rule = declaration.get('rule') or {}
    step_scale = float(declaration['parameters']['step_scale']['value'])
    exclude_first_turn = bool(rule.get('exclude_first_merge_turn', True))
    objective_mode = str(rule.get('objective_mode', 'independent'))
    if objective_mode not in core.OBJECTIVE_MODES:
        raise ValueError(f'Unknown objective_mode {objective_mode!r}; expected one of {core.OBJECTIVE_MODES}')
    localized_stay_terms = bool(rule.get('localized_stay_terms', True))
    localized_unshrunk_donor = bool(rule.get('localized_unshrunk_donor', False))
    localized_live_differential = bool(rule.get('localized_live_differential', False))
    if (not localized_stay_terms or localized_unshrunk_donor or localized_live_differential) and objective_mode != 'localized':
        raise ValueError(
            'localized_stay_terms=False, localized_unshrunk_donor=True, and '
            'localized_live_differential=True require objective_mode="localized"'
        )
    if bg_members and (objective_mode != 'localized' or not localized_stay_terms):
        raise ValueError('background_anchor_source requires objective_mode="localized" with localized_stay_terms=True')
    if localized_live_differential and not localized_stay_terms:
        raise ValueError(
            'localized_live_differential=True requires localized_stay_terms=True '
            '(matched-donor Stock anchor prevents the unanchored reverse-correct-push cheat)'
        )

    model_final = run / 'model' / f'{run.name}.gguf'
    partial = model_final.with_suffix('.partial')
    log_path = run / 'build.jsonl'
    if model_final.exists() or partial.exists() or log_path.exists():
        raise ValueError('Refusing to overwrite or silently resume existing model/build artifacts')
    done_rows: list[dict] = []
    # Verify exact starting GGUF bytes against declaration['model_sha256'] while copying to `partial`
    # BEFORE any baseline capture or weight edit begins (eliminating late-layer silent mismatch).
    _copy_and_verify_model_gguf(ORIGINAL_MODEL, partial, declaration['model_sha256'], label='Stock ORIGINAL_MODEL')

    reuse_baseline = bool(rule.get('reuse_stock_half0_baseline', False))
    baseline_integrity: dict | None = None
    if reuse_baseline:
        baseline_dir, baseline_sha, baseline_integrity = _resolve_reused_stock_half0_baseline(declaration, fit_members, order)
    else:
        baseline_dir, baseline_sha = acquire_same_mode_baseline(
            run, fit_members, tensors, order, recorder,
            model_path=partial, expected_model_sha256=declaration['model_sha256'],
        )

    stock_bg_dir: Path | None = None
    if bg_members:
        stock_bg_dir, _ = acquire_same_mode_baseline(
            run, bg_members, tensors, order, recorder,
            model_path=partial, expected_model_sha256=declaration['model_sha256'],
            folder=run / 'baseline-bg', tag_prefix='baseline-bg',
        )

    # Row-to-member indexing over Half 0 (answer steps first, then question positions, matching `passed`)
    correct_fit = np.array([m['correct'] for m in fit_members], dtype=bool)
    steps_total = sum(int(m['steps']) for m in fit_members)
    q_total = sum(int(m['question']) for m in fit_members)
    answer_of = np.concatenate([
        np.repeat(np.arange(len(fit_members)), [int(m['steps']) for m in fit_members]),
        np.repeat(np.arange(len(fit_members)), [int(m['question']) for m in fit_members]),
    ])
    is_answer_step = np.zeros(steps_total + q_total, dtype=bool)
    is_answer_step[:steps_total] = True

    # Internal 2-fold split inside Half 0 (alternating: Fold 0 = 8W+8C, Fold 1 = 7W+7C)
    cv_half = np.zeros(len(fit_members), dtype=bool)
    for grp in (~correct_fit, correct_fit):
        cv_half[np.flatnonzero(grp)[::2]] = True
    all_fit_mask = np.ones(len(fit_members), dtype=bool)

    bg_answer_of = (
        np.concatenate([
            np.repeat(np.arange(len(bg_members)), [int(m['steps']) for m in bg_members]),
            np.repeat(np.arange(len(bg_members)), [int(m['question']) for m in bg_members]),
        ]) if bg_members else None
    )
    bg_cv_half = np.array([i % 2 == 0 for i in range(len(bg_members))], dtype=bool) if bg_members else None
    all_bg_mask = np.ones(len(bg_members), dtype=bool) if bg_members else None

    loc_f0 = loc_f1 = loc_full = localization_summary = None
    if objective_mode == 'localized':
        t_loc = time.monotonic()
        t_h0 = np.empty((steps_total, len(order), 1536), dtype=np.float32)
        for pos_i, layer_i, kind_i in order:
            t_h0[:, pos_i, :] = _read_turn_prefix(
                baseline_dir / f'turn-{kind_i}-{layer_i}.f32',
                steps_total,
                expected_total_rows=steps_total + q_total,
            )
        fit_counts = [int(m['steps']) for m in fit_members]
        loc_full = core.localize_cohort_steps(t_h0, fit_counts, correct_fit, device=DEVICE)
        h0_off = loc_full['offsets']
        f0_m = [i for i in range(len(fit_members)) if cv_half[i]]
        f1_m = [i for i in range(len(fit_members)) if not cv_half[i]]
        t_f0 = np.concatenate([t_h0[h0_off[i][0]:h0_off[i][1]] for i in f0_m], axis=0)
        loc_f0 = core.localize_cohort_steps(t_f0, [fit_counts[i] for i in f0_m], correct_fit[f0_m], device=DEVICE)
        del t_f0
        t_f1 = np.concatenate([t_h0[h0_off[i][0]:h0_off[i][1]] for i in f1_m], axis=0)
        loc_f1 = core.localize_cohort_steps(t_f1, [fit_counts[i] for i in f1_m], correct_fit[f1_m], device=DEVICE)
        del t_h0, t_f1
        torch.cuda.empty_cache()

        top_k_idx = np.argsort(-loc_full['w_k'])[:10].tolist()
        active_w_members = sum(
            1 for wi in loc_full['w_m']
            if bool((loc_full['gamma'][h0_off[wi][0]:h0_off[wi][1]] > 0.0).any())
        )
        localization_summary = dict(
            seconds=round(time.monotonic() - t_loc, 2),
            tau_emerge_full=round(float(loc_full['tau_emerge']), 6),
            tau_emerge_fold0=round(float(loc_f0['tau_emerge']), 6),
            tau_emerge_fold1=round(float(loc_f1['tau_emerge']), 6),
            c_emerge_full=round(float(loc_full['C_emerge']), 6),
            active_steps_full=int((loc_full['gamma'] > 0.0).sum()),
            active_steps_fold0=int((loc_f0['gamma'] > 0.0).sum()),
            active_steps_fold1=int((loc_f1['gamma'] > 0.0).sum()),
            steps_total_full=int(steps_total),
            active_wrong_members_full=int(active_w_members),
            wrong_members_full=int(len(loc_full['w_m'])),
            bg_members=len(bg_members),
            localized_stay_terms=bool(localized_stay_terms),
            localized_unshrunk_donor=bool(localized_unshrunk_donor),
            localized_live_differential=bool(localized_live_differential),
            top10_snr_merges=[
                dict(
                    position=int(k),
                    matrix=f'{order[k][1]}{"a" if order[k][2] == "attention" else "f"}',
                    snr_sq=round(float(loc_full['w_k'][k]), 4),
                    weight=round(float(loc_full['w_norm'][k]), 5),
                )
                for k in top_k_idx if k > 0
            ],
        )
        recorder.metric('reference.tau_emerge_full', float(loc_full['tau_emerge']), step=0)
        recorder.metric('reference.active_steps_full', int(localization_summary['active_steps_full']), step=0)
        print(
            f"[LOCALIZE Half-0] tau_full={loc_full['tau_emerge']:.4f} "
            f"(f0={loc_f0['tau_emerge']:.4f}, f1={loc_f1['tau_emerge']:.4f}) | "
            f"active_steps={localization_summary['active_steps_full']}/{steps_total} "
            f"across {active_w_members}/{len(loc_full['w_m'])} W traces | "
            f"stay={localized_stay_terms} unshrunk={localized_unshrunk_donor} live_diff={localized_live_differential} ({localization_summary['seconds']}s)",
            flush=True,
        )

    if state_client is not None:
        state_client.post('training_started', dict(
            iterative=False,
            objective_mode=objective_mode,
            step_scale=step_scale,
            stop_signal_name=CANONICAL_TRACE_STOP_SIGNAL,
            blocks=[f'{layer_i}{"a" if kind_i == "attention" else "f"}' for _, layer_i, kind_i in order],
        ))
        state_client.post('baseline_trace_ready', dict(
            control_0a_max_abs_turn=0.0,
            control_0a_max_abs_gain=0.0,
            blocks=[],
        ))

    combined_members = fit_members + bg_members
    for position, layer, kind in order:
        mat_name = f'{layer}{"a" if kind == "attention" else "f"}'
        t0 = time.monotonic()
        with recorder.context(training_step=position, matrix=mat_name, layer=layer, kind=kind, baseline_index_sha256=baseline_sha):
            with recorder.span('pass.matrix', attributes={'input.position': position, 'input.matrix': mat_name}, detached=True) as sp_out:
                binding, w, g = weights_of_from_model(partial, tensors, layer, kind)
                # Load exact same-mode original baseline (T^0, L^0) for Half 0
                orig_turn = torch.from_numpy(
                    np.fromfile(baseline_dir / f'turn-{kind}-{layer}.f32', dtype='<f4').reshape(-1, 1536)
                ).to(DEVICE)
                orig_gain = torch.from_numpy(
                    np.fromfile(baseline_dir / f'gain-{kind}-{layer}.f32', dtype='<f4')
                ).to(DEVICE)

                bg_ot = bg_ol = None
                if stock_bg_dir is not None:
                    bt, bl = _read_background(stock_bg_dir, kind, layer, len(bg_answer_of))
                    bg_ot, bg_ol = torch.from_numpy(bt).to(DEVICE), torch.from_numpy(bl).to(DEVICE)

                target, orig_m_T, orig_m_L = core.compute_stock_target(
                    position, layer, kind,
                    orig_turn[:steps_total], orig_gain[:steps_total],
                    answer_of[:steps_total], correct_fit,
                    exclude_first_merge_turn=exclude_first_turn,
                )

                # Native `llama.cpp` forward pass on the CURRENT working model (with all earlier edits 0..k-1!)
                with recorder.span('acquisition.passed', attributes={'input.members': len(combined_members)}):
                    x_comb_np, h_comb_np = passed(partial, run, f'm{position:02d}-{mat_name}', labels_of(layer, kind), combined_members)
                x_fit_np, x_bg_np = _split_passed_with_bg(x_comb_np, fit_members, bg_members)
                h_fit_np, h_bg_np = _split_passed_with_bg(h_comb_np, fit_members, bg_members)
                del x_comb_np, h_comb_np

                x_all = core.rounded_bf16_exact(torch.from_numpy(np.ascontiguousarray(x_fit_np)).to(DEVICE))
                h_all = torch.from_numpy(np.ascontiguousarray(h_fit_np)).to(DEVICE)
                del x_fit_np, h_fit_np
                with torch.no_grad():
                    y0_all = x_all @ w

                bg_x = bg_h = bg_y0 = None
                if bg_members:
                    bg_x = core.rounded_bf16_exact(torch.from_numpy(np.ascontiguousarray(x_bg_np)).to(DEVICE))
                    bg_h = torch.from_numpy(np.ascontiguousarray(h_bg_np)).to(DEVICE)
                    with torch.no_grad():
                        bg_y0 = bg_x @ w
                del x_bg_np, h_bg_np

                f0 = core.make_problem(
                    x_all, h_all, y0_all, orig_turn, orig_gain, orig_m_T, orig_m_L,
                    answer_of, is_answer_step, correct_fit, cv_half, target,
                    step_scale=step_scale, objective_mode=objective_mode,
                    localized_cohort=loc_f0,
                    bg_x_all=bg_x, bg_h_all=bg_h, bg_y0_all=bg_y0,
                    bg_orig_turn_all=bg_ot, bg_orig_gain_all=bg_ol,
                    bg_answer_of=bg_answer_of, bg_member_mask=bg_cv_half,
                    localized_stay_terms=localized_stay_terms,
                    localized_unshrunk_donor=localized_unshrunk_donor,
                    localized_live_differential=localized_live_differential,
                )
                f1 = core.make_problem(
                    x_all, h_all, y0_all, orig_turn, orig_gain, orig_m_T, orig_m_L,
                    answer_of, is_answer_step, correct_fit, ~cv_half, target,
                    step_scale=step_scale, objective_mode=objective_mode,
                    localized_cohort=loc_f1,
                    bg_x_all=bg_x, bg_h_all=bg_h, bg_y0_all=bg_y0,
                    bg_orig_turn_all=bg_ot, bg_orig_gain_all=bg_ol,
                    bg_answer_of=bg_answer_of, bg_member_mask=(~bg_cv_half if bg_cv_half is not None else None),
                    localized_stay_terms=localized_stay_terms,
                    localized_unshrunk_donor=localized_unshrunk_donor,
                    localized_live_differential=localized_live_differential,
                )
                full_p = core.make_problem(
                    x_all, h_all, y0_all, orig_turn, orig_gain, orig_m_T, orig_m_L,
                    answer_of, is_answer_step, correct_fit, all_fit_mask, target,
                    step_scale=step_scale, objective_mode=objective_mode,
                    localized_cohort=loc_full,
                    bg_x_all=bg_x, bg_h_all=bg_h, bg_y0_all=bg_y0,
                    bg_orig_turn_all=bg_ot, bg_orig_gain_all=bg_ol,
                    bg_answer_of=bg_answer_of, bg_member_mask=all_bg_mask,
                    localized_stay_terms=localized_stay_terms,
                    localized_unshrunk_donor=localized_unshrunk_donor,
                    localized_live_differential=localized_live_differential,
                )

                realized, written, rec = core.solve_matrix_bf16([f0, f1], full_p, w, g)

                if written:
                    if position == 0 or not any(r['written'] for r in done_rows):
                        core.verify_bf16_parity(realized)
                    with recorder.span('weights.install', attributes={'input.tensor': binding['name'], 'input.changed_values': rec['changed_values']}):
                        _write_gguf_matrix(partial, binding, realized)

                secs = round(time.monotonic() - t0, 2)
                if objective_mode == 'localized':
                    gc_turn_val = float(full_p['gc_turn'])
                    sig_turn_val = float(full_p['sigma_turn'])
                    gc_gain_val = float(full_p['gc_gain'])
                    sig_gain_val = float(full_p['sigma_gain'])
                    ask_turn_rms = float(full_p['ask_turn_rms'])
                    ask_gain_val = float(full_p['ask_gain'])
                else:
                    gc_turn_val = float(target.gc_turn)
                    sig_turn_val = float(target.sigma_turn)
                    gc_gain_val = float(target.gc_gain)
                    sig_gain_val = float(target.sigma_gain)
                    ask_turn_rms = float((step_scale * target.delta_turn).norm())
                    ask_gain_val = float(step_scale * target.delta_gain)
                fb, fa = rec['full_before'], rec['full_after']
                fit_st = rec.get('fit_status') or {}
                stay_only = bool(sig_turn_val == 0.0 and sig_gain_val == 0.0)
                row = dict(
                    position=position, layer=layer, kind=kind, matrix=mat_name,
                    tensor=binding['name'], written=bool(written), selected=rec['selected'],
                    stay_only_correction=stay_only,
                    gc_turn=round(gc_turn_val, 3), sigma_turn=round(sig_turn_val, 4),
                    gc_gain=round(gc_gain_val, 3), sigma_gain=round(sig_gain_val, 4),
                    ask_turn_rms=round(ask_turn_rms, 5),
                    ask_gain=round(ask_gain_val, 6),
                    pre_wrong_turn_rem_rms=round(float(fb['wrong_turn_rem_rms']), 5),
                    post_wrong_turn_rem_rms=round(float(fa['wrong_turn_rem_rms']), 5),
                    pre_corr_drift_rms=round(float(fb['corr_turn_drift_rms']), 5),
                    post_corr_drift_rms=round(float(fa['corr_turn_drift_rms']), 5),
                    **(dict(
                        pre_intact_wrong_drift_rms=round(float(fb.get('intact_wrong_turn_drift_rms', 0.0)), 5),
                        post_intact_wrong_drift_rms=round(float(fa.get('intact_wrong_turn_drift_rms', 0.0)), 5),
                        pre_bg_drift_rms=round(float(fb.get('bg_turn_drift_rms', 0.0)), 5),
                        post_bg_drift_rms=round(float(fa.get('bg_turn_drift_rms', 0.0)), 5),
                        path_gap_rms=round(float(fa.get('path_gap_rms', fb.get('path_gap_rms', 0.0))), 5),
                        pre_path_wrong_proj=round(float(fb.get('path_wrong_proj', 0.0)), 4),
                        post_path_wrong_proj=round(float(fa.get('path_wrong_proj', 0.0)), 4),
                        pre_path_sq_closed_pct=round(float(fb.get('path_wrong_sq_closed_pct', 0.0)), 2),
                        post_path_sq_closed_pct=round(float(fa.get('path_wrong_sq_closed_pct', 0.0)), 2),
                        post_path_orth_rms=round(float(fa.get('path_wrong_orth_rms', 0.0)), 5),
                        pre_path_corr_proj=round(float(fb.get('path_corr_proj', 1.0)), 4),
                        post_path_corr_proj=round(float(fa.get('path_corr_proj', 1.0)), 4),
                        post_path_net_sep_closed=round(float(fa.get('path_net_sep_closed', 0.0)), 4),
                    ) if objective_mode == 'localized' else {}),
                    pre_corr_mean_drift_rms=round(float(fb.get('corr_mean_turn_drift_rms', 0.0)), 5),
                    post_corr_mean_drift_rms=round(float(fa.get('corr_mean_turn_drift_rms', 0.0)), 5),
                    pre_prompt_drift_rms=round(float(fb['prompt_turn_drift_rms']), 5),
                    post_prompt_drift_rms=round(float(fa['prompt_turn_drift_rms']), 5),
                    pre_data_loss=round(float(fb['data_loss']), 5),
                    post_data_loss=round(float(fa['data_loss']), 5),
                    post_loss_c_mean_perp=round(float(fa.get('loss_c_mean_perp', 0.0)), 5),
                    post_loss_c_mean_para=round(float(fa.get('loss_c_mean_para', 0.0)), 5),
                    post_loss_s_perp=round(float(fa['loss_s_perp']), 5),
                    post_loss_s_para=round(float(fa['loss_s_para']), 5),
                    held_total_ratio=round(float(rec.get('held_total_ratio', 1.0)), 5),
                    held_turn_closed_pct=round(float(rec.get('held_turn_closed_pct', 0.0)), 2),
                    held_gain_closed_pct=round(float(rec.get('held_gain_closed_pct', 0.0)), 2),
                    cv_corr_drift_rms=round(float(rec.get('cv_corr_drift_rms', fb['corr_turn_drift_rms'])), 5),
                    cv_corr_mean_drift_rms=round(float(rec.get('cv_corr_mean_drift_rms', fb.get('corr_mean_turn_drift_rms', 0.0))), 5),
                    cv_wrong_rem_rms=round(float(rec.get('cv_wrong_rem_rms', fb['wrong_turn_rem_rms'])), 5),
                    dw_over_w_pct=round(float(rec.get('dw_over_w_pct', 0.0)), 4),
                    dw_stable_rank=round(float(rec.get('dw_stable_rank', 0.0)), 4),
                    halves_agree_cos=round(float(rec.get('halves_agree_cos', 0.0)), 4),
                    changed_values=int(rec.get('changed_values', 0)),
                    ridge_exp=rec.get('ridge_exp'),
                    candidates_evaluated=int(rec.get('candidates_evaluated', 0)),
                    fit_steps=int(fit_st.get('steps', 0)),
                    fit_restarts=int(fit_st.get('restarts', 0)),
                    fit_grad_ratio=round(float(fit_st.get('grad_ratio', 0.0)), 6),
                    fit_ended=fit_st.get('ended'),
                    seconds=secs,
                )
                with log_path.open('a', encoding='utf-8') as fh:
                    fh.write(json.dumps(row) + '\n')
                done_rows.append(row)
                if state_client is not None:
                    state_client.post('layer_weights_updated', extract_layer_update_payload(1, row))

                # Record scalar MLflow metrics (never raw arrays or text)
                recorder.metric('solver.held_total_ratio', float(row['held_total_ratio']), step=position)
                recorder.metric('solver.dw_over_w_pct', float(row['dw_over_w_pct']), step=position)
                recorder.metric('solver.dw_stable_rank', float(row['dw_stable_rank']), step=position)
                recorder.metric('solver.halves_agree_cos', float(row['halves_agree_cos']), step=position)
                recorder.metric('solver.fit_steps', int(row['fit_steps']), step=position)
                recorder.metric('solver.fit_grad_ratio', float(row['fit_grad_ratio']), step=position)
                recorder.metric('proposal.pre_wrong_turn_rem_rms', float(row['pre_wrong_turn_rem_rms']), step=position)
                recorder.metric('proposal.post_wrong_turn_rem_rms', float(row['post_wrong_turn_rem_rms']), step=position)
                recorder.metric('proposal.pre_corr_drift_rms', float(row['pre_corr_drift_rms']), step=position)
                recorder.metric('proposal.post_corr_drift_rms', float(row['post_corr_drift_rms']), step=position)
                recorder.metric('proposal.pre_corr_mean_drift_rms', float(row['pre_corr_mean_drift_rms']), step=position)
                recorder.metric('proposal.post_corr_mean_drift_rms', float(row['post_corr_mean_drift_rms']), step=position)
                recorder.metric('ops.matrix_seconds', float(secs), step=position)
                recorder.metric('ops.changed_values', int(row['changed_values']), step=position)
                sp_out['output.written'] = bool(written)
                sp_out['output.held_total_ratio'] = float(row['held_total_ratio'])
                sp_out['output.dw_over_w_pct'] = float(row['dw_over_w_pct'])

                print(
                    f"[{position:2d}/70 {mat_name:>3}] wr={int(written)} tot={row['held_total_ratio']:.4f} "
                    f"pre_rem={row['pre_wrong_turn_rem_rms']:.4f}->post={row['post_wrong_turn_rem_rms']:.4f} "
                    f"c_drift={row['pre_corr_drift_rms']:.4f}->{row['post_corr_drift_rms']:.4f} "
                    f"dW/W={row['dw_over_w_pct']:.3f}% sr={row['dw_stable_rank']:.1f} hcos={row['halves_agree_cos']:+.3f} "
                    f"cg={row['fit_steps']}st/{row['fit_restarts']}r gr={row['fit_grad_ratio']:.4f} ({secs:.1f}s)",
                    flush=True,
                )
                del x_all, h_all, y0_all, bg_x, bg_h, bg_y0, bg_ot, bg_ol
                del w, g, orig_turn, orig_gain, target, orig_m_T, orig_m_L, f0, f1, full_p, realized, rec
                gc.collect()
                torch.cuda.empty_cache()

    partial.rename(model_final)
    model_sha = digest(model_final)
    if objective_mode == 'localized':
        pass_fmt = core.FORMAT_V6
    elif objective_mode == 'differential':
        pass_fmt = core.FORMAT_V2
    else:
        pass_fmt = core.FORMAT
    edit_doc = dict(
        format=pass_fmt, solver=core.SOLVER,
        objective_mode=objective_mode,
        localized_stay_terms=bool(localized_stay_terms),
        localized_unshrunk_donor=bool(localized_unshrunk_donor),
        localized_live_differential=bool(localized_live_differential),
        cohort_source=rule.get('cohort_source'),
        step_scale=step_scale,
        reused_stock_half0_baseline=bool(reuse_baseline),
        reused_baseline_content_integrity=baseline_integrity,
        **(dict(localization_summary=localization_summary) if localization_summary is not None else {}),
        background_anchor_members=[m['id'] for m in bg_members],
        model=str(model_final.relative_to(run)),
        model_sha256=model_sha,
        original_model_sha256=declaration['model_sha256'],
        baseline_index_sha256=baseline_sha,
        baseline_files_digest_sha256=baseline_integrity['files_digest_sha256'] if baseline_integrity else None,
        matrices_declared=len(order),
        matrices_written=sum(1 for r in done_rows if r['written']),
        total_changed_values=sum(int(r['changed_values']) for r in done_rows),
        fitting_members=[m['id'] for m in fit_members],
        unseen_members=[m['id'] for m in unseen_members],
        matrices=done_rows,
    )
    save(run / 'edit.json', edit_doc)
    if state_client is not None:
        state_client.post('training_finished', dict(
            best_step=1,
            model_sha256=model_sha,
            matrices_written=edit_doc['matrices_written'],
            total_changed_values=edit_doc['total_changed_values'],
            stop_reason='single_pass_completed',
        ))
    return model_final, baseline_sha


def _compute_cumulative_weight_diff(
    final_model: Path,
    tensors: dict,
    order: list[tuple[int, int, str]],
) -> tuple[int, int, list[dict]]:
    """Measure exact cumulative BF16 weight changes vs ORIGINAL_MODEL across all 70 matrices."""
    total_changed = 0
    mats_changed = 0
    rows: list[dict] = []
    for position, layer, kind in order:
        mat_name = f'{layer}{"a" if kind == "attention" else "f"}'
        binding, w0, _ = weights_of_from_model(ORIGINAL_MODEL, tensors, layer, kind)
        w1 = matrix_in(final_model, binding)
        changed = int(torch.count_nonzero(w1 != w0).item())
        if changed > 0:
            dw = (w1 - w0).float()
            dw_frob_sq = float((dw * dw).double().sum())
            dw_pct = float(math.sqrt(dw_frob_sq) / max(float(w0.float().norm()), 1e-12)) * 100.0
            s1 = float(torch.linalg.matrix_norm(dw, ord=2))
            dw_sr = float(dw_frob_sq / max(s1 * s1, 1e-30))
            del dw
        else:
            dw_pct = 0.0
            dw_sr = 0.0
        total_changed += changed
        if changed > 0:
            mats_changed += 1
        rows.append(dict(
            position=position, layer=layer, kind=kind, matrix=mat_name,
            tensor=binding['name'], cumulative_changed_values=changed,
            cumulative_dw_over_w_pct=round(dw_pct, 4),
            cumulative_dw_stable_rank=round(dw_sr, 4),
        ))
        del w0, w1
    torch.cuda.empty_cache()
    return total_changed, mats_changed, rows


def _is_owned_pass_model(path: Path | None, run_dir: Path) -> bool:
    """True iff `path` lives inside `run_dir` (never True for Stock or an external checkpoint)."""
    return path is not None and path.resolve().is_relative_to(run_dir.resolve())


def _format_trace_summary_for_json(summary: dict) -> dict:
    """Serialize trace summary values while preserving exact booleans and integer counts."""
    out: dict = {}
    for k, v in summary.items():
        if isinstance(v, bool):
            out[k] = bool(v)
        elif isinstance(v, int):
            out[k] = int(v)
        else:
            out[k] = round(float(v), 6)
    return out


def _control_measurement(row: dict, key: str) -> int | float | np.floating:
    value = row.get(key)
    if (isinstance(value, bool) or not isinstance(value, (int, float, np.floating))
            or not math.isfinite(value) or value < 0):
        raise ValueError(f'Missing or invalid 0a measurement: {key}')
    return value


def _predicate(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f'Expected boolean trace predicate: {name}')
    return value


def _finite_value(value: object, name: str) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
            or not math.isfinite(value)):
        raise ValueError(f'Invalid or non-finite trace measurement: {name}')
    return float(value)


def evaluate_wrong_to_correct_trace_stop_signal(
    *,
    step_trace_summary: dict,
    initial_distance_to_correct_answer_trace: float,
    best_distance_to_correct_answer_trace: float,
    best_observed_distance: float | None = None,
    consecutive_steps_without_getting_closer: int,
    matrices_written: int,
    total_changed_values: int,
    weights_changed: bool,
) -> dict:
    """Evaluate the canonical computational-trace stop signal (`wrong_trace_approximated_correct_trace`).

    WHY THIS EXISTS AND MUST NEVER BE REPLACED BY A PASS COUNT CAP:
      Training has four constants (November 29, 2026):
        1. The computational trace of the wrong answer (original model).
        2. The computational trace of the fully correct answer (spotless correct cohort).
        3. The current step's computational trace moving from wrong toward correct.
        4. This stop signal, derived strictly from how well (3) approximates (2) relative to (1).

      There is NO arbitrary pass limit (`max_passes` is forbidden) and NO separate token-protection
      veto gate (`protected_traces_preserved` is a read-only diagnostic only; Nov 12/15/30).
      The open-ended training loop stops ONLY when Control C1 (`0a == 0.0`) holds and one of three
      purely computational wrong-to-correct trace conditions holds:
        - `wrong_trace_approximated_correct_trace`:
            The edited wrong answer trace is strictly closer to the spotless correct answer trace
            than to the original wrong answer trace, and every localized wrong answer is supported and
            inside matched clean-to-clean resolution on every divergent block (with `0a == 0.0`).
        - `weights_reached_fixed_point_toward_correct_trace`:
            Zero matrices or zero BF16 weight values changed on this step (exact discrete fixed point).
        - `wrong_trace_stopped_getting_closer_to_correct_trace`:
            Distance from the current wrong answer trace to the spotless correct answer trace failed
            to decrease below the best achieved distance for two consecutive steps (the minimum causal
            observation-and-reaction interval from round-2-method.json, allowing single-step nonlinear
            transients to recover without stopping prematurely).
    """
    def measurement(key: str) -> float:
        return _finite_value(step_trace_summary.get(key), key)

    dist_to_correct = measurement('mean_distance_to_correct_answer_trace')
    dist_to_wrong = measurement('mean_distance_to_original_wrong_trace')
    init_dist = _finite_value(initial_distance_to_correct_answer_trace, 'initial_distance_to_correct_answer_trace')
    best = _finite_value(best_distance_to_correct_answer_trace, 'best_distance_to_correct_answer_trace')
    if best_observed_distance is not None:
        best_observed_distance = _finite_value(best_observed_distance, 'best_observed_distance')
    if 'mean_initial_distance_between_wrong_and_correct' in step_trace_summary:
        measurement('mean_initial_distance_between_wrong_and_correct')
    effective_best = min(best, init_dist)
    controls = ('control_0a_max_abs_turn', 'control_0a_max_abs_gain')
    turn, gain = (_control_measurement(step_trace_summary, key) for key in controls)
    control_0a_exact = turn == gain == 0.0
    preserved_diag = bool(step_trace_summary.get('protected_traces_preserved', True))
    observed_best = effective_best if best_observed_distance is None else min(best_observed_distance, effective_best)
    step_moved_closer = bool(dist_to_correct < observed_best)
    eligible_progress = bool(control_0a_exact and dist_to_correct < effective_best)
    next_consecutive_without_closer = 0 if step_moved_closer else int(consecutive_steps_without_getting_closer) + 1

    closer_than_wrong = _predicate(step_trace_summary.get('wrong_trace_is_closer_to_correct_than_wrong'),
                                   'wrong_trace_is_closer_to_correct_than_wrong')
    reached_resolution = _predicate(step_trace_summary.get('wrong_trace_reached_correct_trace_resolution'),
                                    'wrong_trace_reached_correct_trace_resolution')
    true_distance_closed = measurement('mean_true_distance_closed_fraction')
    _predicate(weights_changed, 'weights_changed')
    weights_did_not_change = (int(matrices_written) <= 0) or (int(total_changed_values) <= 0) or (not weights_changed)

    if control_0a_exact and reached_resolution and closer_than_wrong and (dist_to_correct < init_dist):
        should_stop = True
        stop_reason = 'wrong_trace_approximated_correct_trace'
    elif weights_did_not_change:
        should_stop = True
        stop_reason = 'weights_reached_fixed_point_toward_correct_trace'
    elif next_consecutive_without_closer >= CONSECUTIVE_NON_IMPROVING_STEPS_BEFORE_STOP:
        should_stop = True
        stop_reason = 'wrong_trace_stopped_getting_closer_to_correct_trace'
    else:
        should_stop = False
        stop_reason = 'continuing_toward_correct_trace'

    return dict(
        stop_signal_name=CANONICAL_TRACE_STOP_SIGNAL,
        trace_resolution_version=TRACE_RESOLUTION_VERSION,
        wrong_answers_with_support=int(step_trace_summary['wrong_answers_with_support']),
        wrong_answers_total=int(step_trace_summary['wrong_answers_total']),
        distance_to_correct_answer_trace=round(dist_to_correct, 6),
        distance_to_original_wrong_trace=round(dist_to_wrong, 6),
        initial_distance_between_wrong_and_correct=round(init_dist, 6),
        true_distance_closed_fraction=round(true_distance_closed, 6),
        wrong_trace_is_closer_to_correct_than_wrong=closer_than_wrong,
        fraction_of_blocks_closer_to_correct_than_wrong=round(
            measurement('fraction_of_blocks_closer_to_correct_than_wrong'), 6
        ),
        fraction_of_diverging_blocks_closer_to_correct_than_wrong=round(
            measurement('fraction_of_diverging_blocks_closer_to_correct_than_wrong'), 6
        ),
        fraction_of_diverging_blocks_inside_correct_resolution=round(
            measurement('fraction_of_diverging_blocks_inside_correct_resolution'), 6
        ),
        max_diverging_remaining_gap_over_correct_resolution=round(
            measurement('max_diverging_remaining_gap_over_correct_resolution'), 6
        ),
        wrong_trace_reached_correct_trace_resolution=reached_resolution,
        control_0a_exact=control_0a_exact,
        protected_traces_preserved=preserved_diag,
        eligible_progress=eligible_progress,
        best_observed_distance=min(dist_to_correct, observed_best),
        step_moved_closer_to_correct_trace=step_moved_closer,
        consecutive_steps_without_getting_closer=next_consecutive_without_closer,
        weights_changed=not weights_did_not_change,
        should_stop=should_stop,
        stop_reason=stop_reason,
    )


def apply_wrong_to_correct_trace_stop_decision(
    *,
    stopping_mode: str,
    run_dir: Path,
    pass_idx: int,
    step_trace_summary: dict,
    initial_distance_to_correct_answer_trace: float,
    best_distance_to_correct_answer_trace: float,
    best_observed_distance: float | None = None,
    best_reached_correct_resolution: bool,
    consecutive_steps_without_getting_closer: int,
    pass_model: Path,
    pass_model_sha: str,
    pass_edit_doc: dict,
    eval_h0_dir: Path | None,
    eval_bg_dir: Path | None,
    cur_model: Path,
    cur_model_sha: str,
    cur_eval_h0_dir: Path | None,
    cur_eval_bg_dir: Path | None,
    best_pass: int,
    best_j_loc: float,
    best_model_path: Path | None,
    best_edit_doc: dict | None,
    improved_over_original_wrong_trace: bool,
) -> dict:
    """Apply the computational-trace stop signal, update selected best checkpoint, and clean superseded owned GGUFs.

    Guarantees:
      - External models (original model or checkpoints outside `run_dir`) are NEVER unlinked.
      - Neither the returned `best_model_path` nor the returned `cur_model` is unlinked while active,
        keeping disk usage bounded to at most two owned working GGUF files regardless of step count.
      - Best checkpoint selection tracks the preservation-eligible model closest to the spotless correct answer trace
        (smallest `mean_distance_to_correct_answer_trace`, or first checkpoint achieving full
        correct-trace resolution across all diverging blocks when strictly closer than original wrong).
    """
    if stopping_mode != CANONICAL_TRACE_STOP_SIGNAL:
        raise ValueError(
            f'Unsupported stopping_mode {stopping_mode!r}; active iterative training uses '
            f'only the canonical computational-trace stop signal {CANONICAL_TRACE_STOP_SIGNAL!r}'
        )

    prev_cur = cur_model
    prev_best = best_model_path
    stop_signal = evaluate_wrong_to_correct_trace_stop_signal(
        step_trace_summary=step_trace_summary,
        initial_distance_to_correct_answer_trace=initial_distance_to_correct_answer_trace,
        best_distance_to_correct_answer_trace=best_distance_to_correct_answer_trace,
        best_observed_distance=best_observed_distance,
        consecutive_steps_without_getting_closer=consecutive_steps_without_getting_closer,
        matrices_written=int(pass_edit_doc.get('matrices_written', 0)),
        total_changed_values=int(pass_edit_doc.get('total_changed_values', 0)),
        weights_changed=(str(pass_model_sha) != str(cur_model_sha)),
    )

    cur_dist = float(step_trace_summary['mean_distance_to_correct_answer_trace'])
    promote_for_distance = stop_signal['eligible_progress']
    promote_for_first_resolution = (
        bool(stop_signal['control_0a_exact'])
        and bool(stop_signal['wrong_trace_reached_correct_trace_resolution'])
        and bool(stop_signal['wrong_trace_is_closer_to_correct_than_wrong'])
        and (cur_dist < float(initial_distance_to_correct_answer_trace))
        and (not bool(best_reached_correct_resolution))
    )
    if promote_for_distance or promote_for_first_resolution:
        best_pass = pass_idx
        best_distance_to_correct_answer_trace = cur_dist
        best_j_loc = float(step_trace_summary.get('j_total', cur_dist))
        best_model_path = pass_model
        best_edit_doc = pass_edit_doc
        improved_over_original_wrong_trace = True
        if bool(stop_signal['wrong_trace_reached_correct_trace_resolution']):
            best_reached_correct_resolution = True

    if not bool(stop_signal['should_stop']):
        cur_model = pass_model
        cur_model_sha = pass_model_sha
        cur_eval_h0_dir = eval_h0_dir
        cur_eval_bg_dir = eval_bg_dir

    keep = {p.resolve() for p in (best_model_path, cur_model) if p is not None}
    for cand in (prev_cur, prev_best, pass_model):
        if cand is not None and cand.resolve() not in keep and _is_owned_pass_model(cand, run_dir) and cand.exists():
            cand.unlink()

    return dict(
        best_observed_distance=stop_signal['best_observed_distance'],
        cur_model=cur_model,
        cur_model_sha=cur_model_sha,
        cur_eval_h0_dir=cur_eval_h0_dir,
        cur_eval_bg_dir=cur_eval_bg_dir,
        best_pass=best_pass,
        best_distance_to_correct_answer_trace=best_distance_to_correct_answer_trace,
        best_reached_correct_resolution=best_reached_correct_resolution,
        best_j_loc=best_j_loc,
        best_model_path=best_model_path,
        best_edit_doc=best_edit_doc,
        improved_over_original_wrong_trace=improved_over_original_wrong_trace,
        consecutive_steps_without_getting_closer=int(stop_signal['consecutive_steps_without_getting_closer']),
        stop_signal=stop_signal,
        should_stop=bool(stop_signal['should_stop']),
        stop_reason=str(stop_signal['stop_reason']),
    )


def _evaluate_localized_half0_dirs(
    stock_h0_dir: Path,
    cur_h0_dir: Path,
    order: list[tuple[int, int, str]],
    steps_total: int,
    loc_full: dict,
    *,
    stock_bg_dir: Path | None = None,
    cur_bg_dir: Path | None = None,
    answer_of: np.ndarray | None = None,
    bg_answer_of: np.ndarray | None = None,
    objective_mode: str = 'localized',
    localized_stay_terms: bool = True,
    localized_unshrunk_donor: bool = False,
    localized_live_differential: bool = False,
    save_profile_path: Path | None = None,
    per_matrix_out: list[dict] | None = None,
) -> dict:
    """Evaluate exact Stock-normalized realized Half-0 + training-background localized trace metrics across all 70 merges."""
    if (stock_bg_dir is None) != (cur_bg_dir is None) or (bg_answer_of is not None and stock_bg_dir is None):
        raise ValueError('Background requires both Stock and edited directories')
    bg_rows = len(bg_answer_of) if bg_answer_of is not None else None
    per_mat: list[dict] = []
    for position, layer, kind in order:
        ot = np.fromfile(stock_h0_dir / f'turn-{kind}-{layer}.f32', dtype='<f4').reshape(-1, 1536)
        ol = np.fromfile(stock_h0_dir / f'gain-{kind}-{layer}.f32', dtype='<f4')
        ct = np.fromfile(cur_h0_dir / f'turn-{kind}-{layer}.f32', dtype='<f4').reshape(-1, 1536)
        cl = np.fromfile(cur_h0_dir / f'gain-{kind}-{layer}.f32', dtype='<f4')
        bg_ot = bg_ol = bg_ct = bg_cl = None
        if stock_bg_dir is not None and cur_bg_dir is not None:
            bg_ot, bg_ol = _read_background(stock_bg_dir, kind, layer, bg_rows)
            bg_rows = len(bg_ot)  # Keep the same row count across blocks even without a member map.
            bg_ct, bg_cl = _read_background(cur_bg_dir, kind, layer, bg_rows)
        m_res = core.evaluate_localized_half0_objective_matrix(
            ot, ol, ct, cl, steps_total, loc_full,
            bg_orig_turn=bg_ot, bg_orig_gain=bg_ol, bg_cur_turn=bg_ct, bg_cur_gain=bg_cl,
            answer_of=answer_of, bg_answer_of=bg_answer_of,
            exclude_merge=(position == 0),
            objective_mode=objective_mode,
            localized_stay_terms=localized_stay_terms,
            localized_unshrunk_donor=localized_unshrunk_donor,
            localized_live_differential=localized_live_differential,
        )
        m_res['position'] = int(position)
        m_res['matrix'] = f'{layer}{"a" if kind == "attention" else "f"}'
        per_mat.append(m_res)
    summary = summarize_localized_trace_blocks(per_mat, loc_full)
    if per_matrix_out is not None:
        per_matrix_out.extend(per_mat)

    if save_profile_path is not None:
        profile_doc = dict(
            format='io-influence-path-profile/2',
            rms_channels=['turn', 'log_gain'],
            control_0a_max_abs_turn=float(per_mat[0]['max_abs_turn_diff']),
            control_0a_max_abs_gain=float(per_mat[0]['max_abs_gain_diff']),
            matrices=[
                dict(
                    position=int(m['position']),
                    matrix=str(m['matrix']),
                    path_gap_rms=round(float(m['path_gap_rms']), 5),
                    path_wrong_proj=round(float(m['active_along_matched_gap']), 4),
                    path_wrong_sq_closed_pct=round(float(m['active_sq_err_closed_pct']), 2),
                    path_wrong_orth_rms=round(float(m['path_wrong_orth_rms']), 5),
                    path_corr_proj=round(float(m['path_corr_proj']), 4),
                    path_net_sep_closed=round(float(m['path_net_sep_closed']), 4),
                    right_step_rms=round(float(m['right_step_rms']), 5),
                    intact_wrong_step_rms=round(float(m['intact_wrong_step_rms']), 5),
                    prompt_step_rms=round(float(m['prompt_step_rms']), 5),
                    bg_step_rms=round(float(m['bg_step_rms']), 5),
                    distance_to_correct_answer_trace=round(float(m['distance_to_correct_answer_trace']), 5),
                    distance_to_original_wrong_trace=round(float(m['distance_to_original_wrong_trace']), 5),
                    initial_distance_between_wrong_and_correct=round(float(m['initial_distance_between_wrong_and_correct']), 5),
                    turn_distance_to_correct_answer_trace=round(float(m['turn_distance_to_correct_answer_trace']), 5),
                    turn_distance_to_original_wrong_trace=round(float(m['turn_distance_to_original_wrong_trace']), 5),
                    true_distance_closed_fraction=round(float(m['true_distance_closed_fraction']), 5),
                    true_turn_distance_closed_fraction=round(float(m['true_turn_distance_closed_fraction']), 5),
                    closer_to_correct_than_wrong_trace=bool(m['closer_to_correct_than_wrong_trace']),
                    remaining_group_gap_over_correct_resolution_turn=round(
                        float(m['remaining_group_gap_over_correct_resolution_turn']), 5
                    ),
                    remaining_group_gap_over_correct_resolution_gain=round(
                        float(m['remaining_group_gap_over_correct_resolution_gain']), 5
                    ),
                    remaining_group_gap_over_correct_resolution=round(
                        float(m['remaining_group_gap_over_correct_resolution']), 5
                    ),
                    block_has_significant_wrong_correct_divergence=bool(
                        m['block_has_significant_wrong_correct_divergence']
                    ),
                    inside_correct_trace_resolution=bool(m['inside_correct_trace_resolution']),
                    wrong_answer_resolution=m['wrong_answer_resolution'],
                    correct_answer_preservation=m['correct_answer_preservation'],
                    protected_group_preservation=m['protected_group_preservation'],
                    protected_traces_preserved=m['protected_traces_preserved'],
                )
                for m in per_mat
            ],
        )
        _atomic_json(save_profile_path, profile_doc)

    return summary


def summarize_localized_trace_blocks(per_mat: list[dict], loc_full: dict) -> dict:
    """Whole-model trace summary from per-block `core.evaluate_localized_half0_objective_matrix` rows.

    `per_mat[0]` is the never-edited control merge; the rest are the edited blocks in path order.
    This is the summary `evaluate_wrong_to_correct_trace_stop_signal` reads, shared by the native
    runner and `trace_simulator.py` so both stop on exactly the same computation.
    """
    tail = per_mat[1:]
    c0 = per_mat[0]
    turn = _control_measurement(c0, 'max_abs_turn_diff')
    gain = _control_measurement(c0, 'max_abs_gain_diff')
    if not tail:
        raise ValueError('Expected an edited trace block after control 0a')
    for block in tail:
        for key in ('block_has_significant_wrong_correct_divergence', 'closer_to_correct_than_wrong_trace',
                    'inside_correct_trace_resolution'):
            _predicate(block.get(key), key)
        for key in ('distance_to_correct_answer_trace', 'distance_to_original_wrong_trace',
                    'initial_distance_between_wrong_and_correct', 'remaining_group_gap_over_correct_resolution'):
            _finite_value(block.get(key), key)
    diverging_tail = [m for m in tail if m['block_has_significant_wrong_correct_divergence']]
    checked_tail = diverging_tail if diverging_tail else tail

    mean_dist_to_correct = float(np.mean([m['distance_to_correct_answer_trace'] for m in tail]))
    mean_dist_to_wrong = float(np.mean([m['distance_to_original_wrong_trace'] for m in tail]))
    mean_init_dist = float(np.mean([m['initial_distance_between_wrong_and_correct'] for m in tail]))
    mean_true_dist_closed = (
        1.0 - (mean_dist_to_correct / mean_init_dist) if mean_init_dist > 1e-12 else 0.0
    )

    blocks_closer = sum(1 for m in tail if m['closer_to_correct_than_wrong_trace'])
    div_blocks_closer = sum(1 for m in checked_tail if m['closer_to_correct_than_wrong_trace'])
    div_blocks_inside_res = sum(1 for m in checked_tail if m['inside_correct_trace_resolution'])
    frac_blocks_closer = float(blocks_closer) / float(max(len(tail), 1))
    frac_div_closer = float(div_blocks_closer) / float(max(len(checked_tail), 1))
    frac_div_inside_res = float(div_blocks_inside_res) / float(max(len(checked_tail), 1))

    div_rem_gaps = [float(m['remaining_group_gap_over_correct_resolution']) for m in checked_tail]
    max_div_rem_gap = core.finite_max('diverging resolution gap', *div_rem_gaps) if div_rem_gaps else 0.0
    med_div_rem_gap = float(np.median(div_rem_gaps)) if div_rem_gaps else 0.0

    wrong_closer_than_wrong = bool(
        (mean_dist_to_correct < mean_dist_to_wrong) and (frac_div_closer > 0.5)
    )
    wrong_reached_resolution = bool(
        wrong_closer_than_wrong and bool(diverging_tail)
        and (div_blocks_closer == len(checked_tail))
        and (div_blocks_inside_res == len(checked_tail))
    )

    return dict(
        trace_resolution_version=TRACE_RESOLUTION_VERSION,
        background_preservation_measured=all(m.get('background_measured') is True for m in per_mat),
        protected_traces_preserved=(turn == gain == 0.0
                                    and all(m['protected_traces_preserved'] for m in tail)),
        blocks_outside_preservation_count=sum(not m['protected_traces_preserved'] for m in tail),
        wrong_answers_with_support=sum(a['active_steps'] > 0 for a in tail[0]['wrong_answer_resolution']),
        wrong_answers_total=len(loc_full['w_m']),
        control_0a_max_abs_turn=turn,
        control_0a_max_abs_gain=gain,
        j_total=float(np.mean([m['j_total'] for m in tail])),
        j_active=float(np.mean([m['j_active'] for m in tail])),
        j_stay=float(np.mean([m['j_stay'] for m in tail])),
        j_c_mean=float(np.mean([m['j_c_mean'] for m in tail])),
        j_stay_donor=float(np.mean([m['j_stay_donor'] for m in tail])),
        j_stay_corr=float(np.mean([m['j_stay_corr'] for m in tail])),
        j_stay_intact=float(np.mean([m['j_stay_intact'] for m in tail])),
        j_stay_prompt=float(np.mean([m['j_stay_prompt'] for m in tail])),
        j_stay_bg=float(np.mean([m['j_stay_bg'] for m in tail])),
        median_active_sq_err_closed_pct=float(np.median([m['active_sq_err_closed_pct'] for m in tail])),
        median_active_along_matched_gap=float(np.median([m['active_along_matched_gap'] for m in tail])),
        median_path_gap_rms=float(np.median([m['path_gap_rms'] for m in tail])),
        median_path_wrong_orth_rms=float(np.median([m['path_wrong_orth_rms'] for m in tail])),
        median_path_corr_proj=float(np.median([m['path_corr_proj'] for m in tail])),
        median_path_net_sep_closed=float(np.median([m['path_net_sep_closed'] for m in tail])),
        median_right_step_rms=float(np.median([m['right_step_rms'] for m in tail])),
        median_intact_wrong_step_rms=float(np.median([m['intact_wrong_step_rms'] for m in tail])),
        median_prompt_step_rms=float(np.median([m['prompt_step_rms'] for m in tail])),
        median_bg_step_rms=float(np.median([m['bg_step_rms'] for m in tail])),
        mean_distance_to_correct_answer_trace=mean_dist_to_correct,
        mean_distance_to_original_wrong_trace=mean_dist_to_wrong,
        mean_initial_distance_between_wrong_and_correct=mean_init_dist,
        median_turn_distance_to_correct_answer_trace=float(
            np.median([m['turn_distance_to_correct_answer_trace'] for m in tail])
        ),
        median_turn_distance_to_original_wrong_trace=float(
            np.median([m['turn_distance_to_original_wrong_trace'] for m in tail])
        ),
        median_true_distance_closed_fraction=float(
            np.median([m['true_distance_closed_fraction'] for m in tail])
        ),
        median_true_turn_distance_closed_fraction=float(
            np.median([m['true_turn_distance_closed_fraction'] for m in tail])
        ),
        mean_true_distance_closed_fraction=float(mean_true_dist_closed),
        diverging_blocks_count=int(len(diverging_tail)),
        checked_blocks_count=int(len(checked_tail)),
        blocks_closer_to_correct_than_wrong_count=int(blocks_closer),
        diverging_blocks_closer_to_correct_than_wrong_count=int(div_blocks_closer),
        diverging_blocks_inside_correct_resolution_count=int(div_blocks_inside_res),
        fraction_of_blocks_closer_to_correct_than_wrong=float(frac_blocks_closer),
        fraction_of_diverging_blocks_closer_to_correct_than_wrong=float(frac_div_closer),
        fraction_of_diverging_blocks_inside_correct_resolution=float(frac_div_inside_res),
        max_diverging_remaining_gap_over_correct_resolution=float(max_div_rem_gap),
        median_diverging_remaining_gap_over_correct_resolution=float(med_div_rem_gap),
        wrong_trace_is_closer_to_correct_than_wrong=bool(wrong_closer_than_wrong),
        wrong_trace_reached_correct_trace_resolution=bool(wrong_reached_resolution),
    )


def build_iterative_localized_passes(
    run: Path,
    declaration: dict,
    recorder: Recorder,
    state_client: TrainingStateClient | None = None,
) -> tuple[Path, str]:
    """Iterative multi-pass localized identical-token BF16 path edit (`io-influence-path/7`)."""
    members, index = load_cohort(declaration)
    fit_members, unseen_members = split_halves(members)
    bg_members = load_background_anchor(declaration)
    tensors = json.loads(TENSORS.read_text())
    order = list(matrices(index['layers']))
    rule = declaration.get('rule') or {}

    step_scale = float(declaration['parameters']['step_scale']['value'])
    if not (0.0 < step_scale <= 1.0):
        raise ValueError(f'step_scale must be in (0, 1], got {step_scale}')
    exclude_first_turn = bool(rule.get('exclude_first_merge_turn', True))
    stopping_mode = str(rule.get('stopping_mode', CANONICAL_TRACE_STOP_SIGNAL))
    if stopping_mode not in STOPPING_MODES:
        raise ValueError(
            f'Unknown stopping_mode {stopping_mode!r}; expected {CANONICAL_TRACE_STOP_SIGNAL!r}'
        )
    localized_stay_terms = bool(rule.get('localized_stay_terms', True))
    localized_unshrunk_donor = bool(rule.get('localized_unshrunk_donor', False))
    localized_live_differential = bool(rule.get('localized_live_differential', False))
    # `unified_revision`: one branch-free loss over every trace of the revision against the spotless
    # reference, read from the live current model (the localized flags do not apply to it).
    objective_mode = str(rule.get('objective_mode', 'localized'))
    if objective_mode == 'unified_revision' and step_scale != 1.0:
        raise ValueError('unified_revision requires step_scale=1')
    if objective_mode not in core.LOCALIZED_COHORT_MODES:
        raise ValueError(f'iterative execution requires objective_mode in {core.LOCALIZED_COHORT_MODES}')
    if bg_members and not localized_stay_terms:
        raise ValueError('background_anchor_source cannot be supplied when localized_stay_terms=False')
    if localized_live_differential and not localized_stay_terms:
        raise ValueError(
            'localized_live_differential=True requires localized_stay_terms=True '
            '(matched-donor Stock anchor prevents the unanchored reverse-correct-push cheat)'
        )

    model_final = run / 'model' / f'{run.name}.gguf'
    if model_final.exists() or (run / 'edit.json').exists():
        raise ValueError('Refusing to overwrite existing iterative localized run artifacts')
    model_final.parent.mkdir(parents=True, exist_ok=True)

    # 1. Immutable Stock Half-0 baseline + optional Stock ordinary-text background baseline
    reuse_baseline = bool(rule.get('reuse_stock_half0_baseline', False))
    baseline_integrity: dict | None = None
    if reuse_baseline:
        stock_baseline_dir, baseline_sha, baseline_integrity = _resolve_reused_stock_half0_baseline(declaration, fit_members, order)
    else:
        stock_baseline_dir, baseline_sha = acquire_same_mode_baseline(
            run, fit_members, tensors, order, recorder,
            model_path=ORIGINAL_MODEL, expected_model_sha256=declaration['model_sha256'],
            folder=run / 'baseline', tag_prefix='baseline-h0',
        )

    stock_bg_dir: Path | None = None
    if bg_members:
        stock_bg_dir, _ = acquire_same_mode_baseline(
            run, bg_members, tensors, order, recorder,
            model_path=ORIGINAL_MODEL, expected_model_sha256=declaration['model_sha256'],
            folder=run / 'baseline-bg', tag_prefix='baseline-bg',
        )

    correct_fit = np.array([m['correct'] for m in fit_members], dtype=bool)
    steps_total = sum(int(m['steps']) for m in fit_members)
    q_total = sum(int(m['question']) for m in fit_members)
    answer_of = np.concatenate([
        np.repeat(np.arange(len(fit_members)), [int(m['steps']) for m in fit_members]),
        np.repeat(np.arange(len(fit_members)), [int(m['question']) for m in fit_members]),
    ])
    is_answer_step = np.zeros(steps_total + q_total, dtype=bool)
    is_answer_step[:steps_total] = True

    cv_half = np.zeros(len(fit_members), dtype=bool)
    for grp in (~correct_fit, correct_fit):
        cv_half[np.flatnonzero(grp)[::2]] = True
    all_fit_mask = np.ones(len(fit_members), dtype=bool)

    bg_answer_of = (
        np.concatenate([
            np.repeat(np.arange(len(bg_members)), [int(m['steps']) for m in bg_members]),
            np.repeat(np.arange(len(bg_members)), [int(m['question']) for m in bg_members]),
        ]) if bg_members else None
    )
    bg_cv_half = np.array([i % 2 == 0 for i in range(len(bg_members))], dtype=bool) if bg_members else None
    all_bg_mask = np.ones(len(bg_members), dtype=bool) if bg_members else None

    # 2. Strictly fold-isolated Stock Emergent localizers (computed ONCE on immutable Stock Half 0)
    t_loc = time.monotonic()
    t_h0 = np.empty((steps_total, len(order), 1536), dtype=np.float32)
    for pos_i, layer_i, kind_i in order:
        t_h0[:, pos_i, :] = _read_turn_prefix(
            stock_baseline_dir / f'turn-{kind_i}-{layer_i}.f32',
            steps_total,
            expected_total_rows=steps_total + q_total,
        )
    fit_counts = [int(m['steps']) for m in fit_members]
    loc_full = core.localize_cohort_steps(t_h0, fit_counts, correct_fit, device=DEVICE)
    h0_off = loc_full['offsets']
    f0_m = [i for i in range(len(fit_members)) if cv_half[i]]
    f1_m = [i for i in range(len(fit_members)) if not cv_half[i]]
    t_f0 = np.concatenate([t_h0[h0_off[i][0]:h0_off[i][1]] for i in f0_m], axis=0)
    loc_f0 = core.localize_cohort_steps(t_f0, [fit_counts[i] for i in f0_m], correct_fit[f0_m], device=DEVICE)
    del t_f0
    t_f1 = np.concatenate([t_h0[h0_off[i][0]:h0_off[i][1]] for i in f1_m], axis=0)
    loc_f1 = core.localize_cohort_steps(t_f1, [fit_counts[i] for i in f1_m], correct_fit[f1_m], device=DEVICE)
    del t_h0, t_f1
    torch.cuda.empty_cache()

    top_k_idx = np.argsort(-loc_full['w_k'])[:10].tolist()
    active_w_members = sum(
        1 for wi in loc_full['w_m']
        if bool((loc_full['gamma'][h0_off[wi][0]:h0_off[wi][1]] > 0.0).any())
    )
    localization_summary = dict(
        seconds=round(time.monotonic() - t_loc, 2),
        tau_emerge_full=round(float(loc_full['tau_emerge']), 6),
        tau_emerge_fold0=round(float(loc_f0['tau_emerge']), 6),
        tau_emerge_fold1=round(float(loc_f1['tau_emerge']), 6),
        c_emerge_full=round(float(loc_full['C_emerge']), 6),
        active_steps_full=int((loc_full['gamma'] > 0.0).sum()),
        active_steps_fold0=int((loc_f0['gamma'] > 0.0).sum()),
        active_steps_fold1=int((loc_f1['gamma'] > 0.0).sum()),
        steps_total_full=int(steps_total),
        active_wrong_members_full=int(active_w_members),
        wrong_members_full=int(len(loc_full['w_m'])),
        bg_members=len(bg_members),
        localized_stay_terms=bool(localized_stay_terms),
        localized_unshrunk_donor=bool(localized_unshrunk_donor),
        localized_live_differential=bool(localized_live_differential),
        top10_snr_merges=[
            dict(
                position=int(k),
                matrix=f'{order[k][1]}{"a" if order[k][2] == "attention" else "f"}',
                snr_sq=round(float(loc_full['w_k'][k]), 4),
                weight=round(float(loc_full['w_norm'][k]), 5),
            )
            for k in top_k_idx if k > 0
        ],
    )
    recorder.metric('reference.tau_emerge_full', float(loc_full['tau_emerge']), step=0)
    recorder.metric('reference.active_steps_full', int(localization_summary['active_steps_full']), step=0)

    # 3. Step 0 (Original Wrong Answer Trace) baseline measurement against Spotless Correct Answer Trace
    if state_client is not None:
        state_client.post('training_started', dict(
            iterative=True,
            objective_mode=objective_mode,
            localized_stay_terms=bool(localized_stay_terms),
            localized_unshrunk_donor=bool(localized_unshrunk_donor),
            localized_live_differential=bool(localized_live_differential),
            step_scale=step_scale,
            stop_signal_name=stopping_mode,
            blocks=[f'{layer_i}{"a" if kind_i == "attention" else "f"}' for _, layer_i, kind_i in order],
        ))
    stock_per_mat: list[dict] = []
    stock_j_loc = _evaluate_localized_half0_dirs(
        stock_baseline_dir, stock_baseline_dir, order, steps_total, loc_full,
        stock_bg_dir=stock_bg_dir, cur_bg_dir=stock_bg_dir,
        answer_of=answer_of, bg_answer_of=bg_answer_of,
        objective_mode=objective_mode,
        localized_stay_terms=localized_stay_terms,
        localized_unshrunk_donor=localized_unshrunk_donor,
        localized_live_differential=localized_live_differential,
        save_profile_path=run / 'stock-path-profile.json',
        per_matrix_out=stock_per_mat,
    )
    stock_j_val = float(stock_j_loc['j_total'])
    stock_distance_to_correct = float(stock_j_loc['mean_distance_to_correct_answer_trace'])
    if not math.isfinite(stock_j_val) or not math.isfinite(stock_distance_to_correct):
        raise ValueError(
            f'Non-finite Step 0 original wrong trace measurement: '
            f'j_total={stock_j_val}, distance_to_correct_answer_trace={stock_distance_to_correct}'
        )
    recorder.metric('native.half0_j_loc_total', stock_j_val, step=0)
    recorder.metric('native.half0_j_loc_active', float(stock_j_loc['j_active']), step=0)
    recorder.metric('native.half0_j_loc_stay', float(stock_j_loc['j_stay']), step=0)
    recorder.metric('native.half0_distance_to_correct_trace', stock_distance_to_correct, step=0)
    recorder.metric('native.half0_distance_to_original_wrong_trace', 0.0, step=0)
    recorder.metric('native.half0_true_distance_closed_fraction', 0.0, step=0)
    recorder.metric('native.half0_fraction_closer_to_correct_than_wrong', 0.0, step=0)
    recorder.metric('native.half0_wrong_trace_closer_to_correct', 0, step=0)
    recorder.metric('native.half0_wrong_trace_reached_resolution', 0, step=0)
    recorder.metric('native.half0_active_sq_closed_pct', 0.0, step=0)
    recorder.metric('native.half0_right_step_rms', 0.0, step=0)
    recorder.metric('native.half0_bg_step_rms', 0.0, step=0)
    print(
        f"[Step 0 Original Wrong Trace] distance_to_correct={stock_distance_to_correct:.4f} | "
        f"diverging_blocks={stock_j_loc['diverging_blocks_count']}/69, "
        f"max_signed_group_gap_over_resolution={stock_j_loc['max_diverging_remaining_gap_over_correct_resolution']:.2f}x, "
        f"wrong_answers_with_support={stock_j_loc['wrong_answers_with_support']}/{stock_j_loc['wrong_answers_total']}, "
        f"background_measured={stock_j_loc['background_preservation_measured']}, "
        f"active_steps={localization_summary['active_steps_full']}/{steps_total}, "
        f"step_scale={step_scale:.6f}, stop_signal={stopping_mode}",
        flush=True,
    )

    pass_history: list[dict] = [dict(pass_idx=0, label='stock', **_format_trace_summary_for_json(stock_j_loc))]
    cur_model = ORIGINAL_MODEL
    cur_model_sha = declaration['model_sha256']
    cur_eval_h0_dir: Path | None = None
    cur_eval_bg_dir: Path | None = None

    best_pass = 0
    best_distance_to_correct = stock_distance_to_correct
    best_observed_distance = stock_distance_to_correct
    best_reached_correct_resolution = False
    best_j_loc = stock_j_val
    best_model_path: Path | None = None
    best_edit_doc: dict | None = None
    improved_over_original_wrong_trace = False
    consecutive_steps_without_getting_closer = 0
    latest_stop_signal: dict | None = None
    passes_executed = 0
    stop_reason = 'continuing_toward_correct_trace'

    if state_client is not None:
        state_client.post('baseline_trace_ready', dict(
            initial_distance_to_correct_answer_trace=round(stock_distance_to_correct, 6),
            control_0a_max_abs_turn=float(stock_j_loc['control_0a_max_abs_turn']),
            control_0a_max_abs_gain=float(stock_j_loc['control_0a_max_abs_gain']),
            blocks=extract_block_trace_snapshot(stock_per_mat),
        ))
    combined_members = fit_members + bg_members

    # Open-ended loop driven strictly by the computational-trace stop signal (NO arbitrary step cap).
    pass_idx = 0
    while True:
        pass_idx += 1
        passes_executed = pass_idx
        pass_dir = run / f'pass-{pass_idx}'
        pass_dir.mkdir(parents=True, exist_ok=True)
        pass_partial = pass_dir / 'model.partial'
        pass_model = pass_dir / 'model.gguf'
        pass_log = pass_dir / 'build.jsonl'
        _copy_and_verify_model_gguf(cur_model, pass_partial, cur_model_sha, label=f'pass-{pass_idx} starting GGUF')
        done_rows: list[dict] = []

        for position, layer, kind in order:
            mat_name = f'{layer}{"a" if kind == "attention" else "f"}'
            t0 = time.monotonic()
            global_step = (pass_idx - 1) * len(order) + position
            with recorder.context(
                training_step=global_step, pass_idx=pass_idx, matrix=mat_name,
                layer=layer, kind=kind, baseline_index_sha256=baseline_sha,
            ):
                with recorder.span(
                    'pass.matrix',
                    attributes={'input.pass_idx': pass_idx, 'input.position': position, 'input.matrix': mat_name},
                    detached=True,
                ) as sp_out:
                    binding, w, g = weights_of_from_model(pass_partial, tensors, layer, kind)
                    orig_turn = torch.from_numpy(
                        np.fromfile(stock_baseline_dir / f'turn-{kind}-{layer}.f32', dtype='<f4').reshape(-1, 1536)
                    ).to(DEVICE)
                    orig_gain = torch.from_numpy(
                        np.fromfile(stock_baseline_dir / f'gain-{kind}-{layer}.f32', dtype='<f4')
                    ).to(DEVICE)

                    if cur_eval_h0_dir is not None:
                        cur_turn = torch.from_numpy(
                            np.fromfile(cur_eval_h0_dir / f'turn-{kind}-{layer}.f32', dtype='<f4').reshape(-1, 1536)
                        ).to(DEVICE)
                        cur_gain = torch.from_numpy(
                            np.fromfile(cur_eval_h0_dir / f'gain-{kind}-{layer}.f32', dtype='<f4')
                        ).to(DEVICE)
                    else:
                        cur_turn = cur_gain = None

                    bg_ot = bg_ol = None
                    if stock_bg_dir is not None:
                        bt, bl = _read_background(stock_bg_dir, kind, layer, len(bg_answer_of))
                        bg_ot, bg_ol = torch.from_numpy(bt).to(DEVICE), torch.from_numpy(bl).to(DEVICE)

                    target, orig_m_T, orig_m_L = core.compute_stock_target(
                        position, layer, kind,
                        orig_turn[:steps_total], orig_gain[:steps_total],
                        answer_of[:steps_total], correct_fit,
                        exclude_first_merge_turn=exclude_first_turn,
                    )

                    with recorder.span('acquisition.passed', attributes={'input.members': len(combined_members)}):
                        x_comb_np, h_comb_np = passed(
                            pass_partial, run, f'p{pass_idx}-m{position:02d}-{mat_name}',
                            labels_of(layer, kind), combined_members,
                        )
                    x_fit_np, x_bg_np = _split_passed_with_bg(x_comb_np, fit_members, bg_members)
                    h_fit_np, h_bg_np = _split_passed_with_bg(h_comb_np, fit_members, bg_members)
                    del x_comb_np, h_comb_np

                    x_all = core.rounded_bf16_exact(torch.from_numpy(np.ascontiguousarray(x_fit_np)).to(DEVICE))
                    h_all = torch.from_numpy(np.ascontiguousarray(h_fit_np)).to(DEVICE)
                    del x_fit_np, h_fit_np
                    with torch.no_grad():
                        y0_all = x_all @ w

                    bg_x = bg_h = bg_y0 = None
                    if bg_members:
                        bg_x = core.rounded_bf16_exact(torch.from_numpy(np.ascontiguousarray(x_bg_np)).to(DEVICE))
                        bg_h = torch.from_numpy(np.ascontiguousarray(h_bg_np)).to(DEVICE)
                        with torch.no_grad():
                            bg_y0 = bg_x @ w
                    del x_bg_np, h_bg_np

                    f0 = core.make_problem(
                        x_all, h_all, y0_all, orig_turn, orig_gain, orig_m_T, orig_m_L,
                        answer_of, is_answer_step, correct_fit, cv_half, target,
                        step_scale=step_scale, objective_mode=objective_mode, localized_cohort=loc_f0,
                        cur_turn_all=cur_turn, cur_gain_all=cur_gain,
                        bg_x_all=bg_x, bg_h_all=bg_h, bg_y0_all=bg_y0,
                        bg_orig_turn_all=bg_ot, bg_orig_gain_all=bg_ol,
                        bg_answer_of=bg_answer_of, bg_member_mask=bg_cv_half,
                        localized_stay_terms=localized_stay_terms,
                        localized_unshrunk_donor=localized_unshrunk_donor,
                        localized_live_differential=localized_live_differential,
                    )
                    f1 = core.make_problem(
                        x_all, h_all, y0_all, orig_turn, orig_gain, orig_m_T, orig_m_L,
                        answer_of, is_answer_step, correct_fit, ~cv_half, target,
                        step_scale=step_scale, objective_mode=objective_mode, localized_cohort=loc_f1,
                        cur_turn_all=cur_turn, cur_gain_all=cur_gain,
                        bg_x_all=bg_x, bg_h_all=bg_h, bg_y0_all=bg_y0,
                        bg_orig_turn_all=bg_ot, bg_orig_gain_all=bg_ol,
                        bg_answer_of=bg_answer_of, bg_member_mask=(~bg_cv_half if bg_cv_half is not None else None),
                        localized_stay_terms=localized_stay_terms,
                        localized_unshrunk_donor=localized_unshrunk_donor,
                        localized_live_differential=localized_live_differential,
                    )
                    full_p = core.make_problem(
                        x_all, h_all, y0_all, orig_turn, orig_gain, orig_m_T, orig_m_L,
                        answer_of, is_answer_step, correct_fit, all_fit_mask, target,
                        step_scale=step_scale, objective_mode=objective_mode, localized_cohort=loc_full,
                        cur_turn_all=cur_turn, cur_gain_all=cur_gain,
                        bg_x_all=bg_x, bg_h_all=bg_h, bg_y0_all=bg_y0,
                        bg_orig_turn_all=bg_ot, bg_orig_gain_all=bg_ol,
                        bg_answer_of=bg_answer_of, bg_member_mask=all_bg_mask,
                        localized_stay_terms=localized_stay_terms,
                        localized_unshrunk_donor=localized_unshrunk_donor,
                        localized_live_differential=localized_live_differential,
                    )

                    realized, written, rec = core.solve_matrix_bf16([f0, f1], full_p, w, g)

                    if written:
                        if position == 0 or not any(r['written'] for r in done_rows):
                            core.verify_bf16_parity(realized)
                        with recorder.span('weights.install', attributes={'input.tensor': binding['name'], 'input.changed_values': rec['changed_values']}):
                            _write_gguf_matrix(pass_partial, binding, realized)

                    secs = round(time.monotonic() - t0, 2)
                    fb, fa = rec['full_before'], rec['full_after']
                    fit_st = rec.get('fit_status') or {}
                    row = dict(
                        pass_idx=pass_idx, position=position, layer=layer, kind=kind, matrix=mat_name,
                        tensor=binding['name'], written=bool(written), selected=rec['selected'],
                        gc_turn=round(float(full_p['gc_turn']), 3), sigma_turn=round(float(full_p['sigma_turn']), 4),
                        gc_gain=round(float(full_p['gc_gain']), 3), sigma_gain=round(float(full_p['sigma_gain']), 4),
                        ask_turn_rms=round(float(full_p['ask_turn_rms']), 5),
                        ask_gain=round(float(full_p['ask_gain']), 6),
                        pre_wrong_turn_rem_rms=round(float(fb['wrong_turn_rem_rms']), 5),
                        post_wrong_turn_rem_rms=round(float(fa['wrong_turn_rem_rms']), 5),
                        pre_corr_drift_rms=round(float(fb['corr_turn_drift_rms']), 5),
                        post_corr_drift_rms=round(float(fa['corr_turn_drift_rms']), 5),
                        pre_intact_wrong_drift_rms=round(float(fb.get('intact_wrong_turn_drift_rms', 0.0)), 5),
                        post_intact_wrong_drift_rms=round(float(fa.get('intact_wrong_turn_drift_rms', 0.0)), 5),
                        pre_prompt_drift_rms=round(float(fb['prompt_turn_drift_rms']), 5),
                        post_prompt_drift_rms=round(float(fa['prompt_turn_drift_rms']), 5),
                        pre_bg_drift_rms=round(float(fb.get('bg_turn_drift_rms', 0.0)), 5),
                        post_bg_drift_rms=round(float(fa.get('bg_turn_drift_rms', 0.0)), 5),
                        path_gap_rms=round(float(fa.get('path_gap_rms', fb.get('path_gap_rms', 0.0))), 5),
                        pre_path_wrong_proj=round(float(fb.get('path_wrong_proj', 0.0)), 4),
                        post_path_wrong_proj=round(float(fa.get('path_wrong_proj', 0.0)), 4),
                        pre_path_sq_closed_pct=round(float(fb.get('path_wrong_sq_closed_pct', 0.0)), 2),
                        post_path_sq_closed_pct=round(float(fa.get('path_wrong_sq_closed_pct', 0.0)), 2),
                        post_path_orth_rms=round(float(fa.get('path_wrong_orth_rms', 0.0)), 5),
                        pre_path_corr_proj=round(float(fb.get('path_corr_proj', 1.0)), 4),
                        post_path_corr_proj=round(float(fa.get('path_corr_proj', 1.0)), 4),
                        post_path_net_sep_closed=round(float(fa.get('path_net_sep_closed', 0.0)), 4),
                        pre_data_loss=round(float(fb['data_loss']), 5),
                        post_data_loss=round(float(fa['data_loss']), 5),
                        held_total_ratio=round(float(rec.get('held_total_ratio', 1.0)), 5),
                        held_turn_closed_pct=round(float(rec.get('held_turn_closed_pct', 0.0)), 2),
                        held_gain_closed_pct=round(float(rec.get('held_gain_closed_pct', 0.0)), 2),
                        cv_corr_drift_rms=round(float(rec.get('cv_corr_drift_rms', fb['corr_turn_drift_rms'])), 5),
                        cv_wrong_rem_rms=round(float(rec.get('cv_wrong_rem_rms', fb['wrong_turn_rem_rms'])), 5),
                        dw_over_w_pct=round(float(rec.get('dw_over_w_pct', 0.0)), 4),
                        dw_stable_rank=round(float(rec.get('dw_stable_rank', 0.0)), 4),
                        halves_agree_cos=round(float(rec.get('halves_agree_cos', 0.0)), 4),
                        changed_values=int(rec.get('changed_values', 0)),
                        ridge_exp=rec.get('ridge_exp'),
                        fit_steps=int(fit_st.get('steps', 0)),
                        fit_restarts=int(fit_st.get('restarts', 0)),
                        seconds=secs,
                    )
                    with pass_log.open('a', encoding='utf-8') as fh:
                        fh.write(json.dumps(row) + '\n')
                    done_rows.append(row)
                    if state_client is not None:
                        state_client.post('layer_weights_updated', extract_layer_update_payload(pass_idx, row))

                    recorder.metric('solver.held_total_ratio', float(row['held_total_ratio']), step=global_step)
                    recorder.metric('solver.dw_over_w_pct', float(row['dw_over_w_pct']), step=global_step)
                    recorder.metric('solver.dw_stable_rank', float(row['dw_stable_rank']), step=global_step)
                    recorder.metric('solver.halves_agree_cos', float(row['halves_agree_cos']), step=global_step)
                    recorder.metric('proposal.post_wrong_turn_rem_rms', float(row['post_wrong_turn_rem_rms']), step=global_step)
                    recorder.metric('proposal.post_corr_drift_rms', float(row['post_corr_drift_rms']), step=global_step)
                    recorder.metric('proposal.post_bg_drift_rms', float(row['post_bg_drift_rms']), step=global_step)
                    recorder.metric('ops.matrix_seconds', float(secs), step=global_step)
                    sp_out['output.written'] = bool(written)
                    sp_out['output.held_total_ratio'] = float(row['held_total_ratio'])

                    print(
                        f"[Step {pass_idx} {position:2d}/70 {mat_name:>3}] wr={int(written)} tot={row['held_total_ratio']:.4f} "
                        f"rem={row['pre_wrong_turn_rem_rms']:.4f}->{row['post_wrong_turn_rem_rms']:.4f} "
                        f"c={row['post_corr_drift_rms']:.4f} bg={row['post_bg_drift_rms']:.4f} "
                        f"dW/W={row['dw_over_w_pct']:.3f}% sr={row['dw_stable_rank']:.1f} ({secs:.1f}s)",
                        flush=True,
                    )
                    del x_all, h_all, y0_all, bg_x, bg_h, bg_y0, bg_ot, bg_ol
                    del w, g, orig_turn, orig_gain, cur_turn, cur_gain, target, orig_m_T, orig_m_L, f0, f1, full_p, realized
                    gc.collect()
                    torch.cuda.empty_cache()

        pass_partial.rename(pass_model)
        pass_model_sha = digest(pass_model)
        for old_dir in (cur_eval_h0_dir, cur_eval_bg_dir):
            if old_dir is not None and old_dir.exists():
                for f32 in old_dir.glob('*.f32'):
                    f32.unlink()

        pass_edit_doc = dict(
            format=core.FORMAT_V7, solver=core.SOLVER,
            pass_idx=pass_idx,
            step_scale=step_scale,
            objective_mode=objective_mode,
            localized_stay_terms=bool(localized_stay_terms),
            localized_unshrunk_donor=bool(localized_unshrunk_donor),
            localized_live_differential=bool(localized_live_differential),
            stopping_mode=stopping_mode,
            model_sha256=pass_model_sha,
            start_model_sha256=cur_model_sha,
            matrices_declared=len(order),
            matrices_written=sum(1 for r in done_rows if r['written']),
            total_changed_values=sum(int(r['changed_values']) for r in done_rows),
            matrices=done_rows,
        )
        save(pass_dir / 'edit.json', pass_edit_doc)

        # 4. Identical-token purely computational Half-0 + training-background check for Pass p
        eval_step = pass_idx * len(order)
        step_per_mat: list[dict] = []
        with recorder.context(pass_idx=pass_idx, model_sha256=pass_model_sha, baseline_index_sha256=baseline_sha):
            eval_h0_dir, _ = acquire_same_mode_baseline(
                run, fit_members, tensors, order, recorder,
                model_path=pass_model, folder=pass_dir / 'eval-half0', tag_prefix=f'p{pass_idx}-eval-h0',
            )
            eval_bg_dir = None
            if bg_members:
                eval_bg_dir, _ = acquire_same_mode_baseline(
                    run, bg_members, tensors, order, recorder,
                    model_path=pass_model, folder=pass_dir / 'eval-bg', tag_prefix=f'p{pass_idx}-eval-bg',
                )

            jl = _evaluate_localized_half0_dirs(
                stock_baseline_dir, eval_h0_dir, order, steps_total, loc_full,
                stock_bg_dir=stock_bg_dir, cur_bg_dir=eval_bg_dir,
                answer_of=answer_of, bg_answer_of=bg_answer_of,
                objective_mode=objective_mode,
                localized_stay_terms=localized_stay_terms,
                localized_unshrunk_donor=localized_unshrunk_donor,
                localized_live_differential=localized_live_differential,
                save_profile_path=pass_dir / 'path-profile.json',
                per_matrix_out=step_per_mat,
            )
            if not math.isfinite(float(jl['j_total'])) or not math.isfinite(float(jl['j_stay'])):
                raise ValueError(f"Pass {pass_idx} produced non-finite Half-0 J_loc: {jl}")
            if jl['control_0a_max_abs_turn'] != 0.0 or jl['control_0a_max_abs_gain'] != 0.0:
                raise ValueError(f"Pass {pass_idx} Control C1 failed at 0a: {jl['control_0a_max_abs_turn']}, {jl['control_0a_max_abs_gain']}")

            recorder.metric('native.half0_j_loc_total', float(jl['j_total']), step=eval_step)
            recorder.metric('native.half0_j_loc_active', float(jl['j_active']), step=eval_step)
            recorder.metric('native.half0_j_loc_stay', float(jl['j_stay']), step=eval_step)
            recorder.metric('native.half0_distance_to_correct_trace', float(jl['mean_distance_to_correct_answer_trace']), step=eval_step)
            recorder.metric('native.half0_distance_to_original_wrong_trace', float(jl['mean_distance_to_original_wrong_trace']), step=eval_step)
            recorder.metric('native.half0_true_distance_closed_fraction', float(jl['mean_true_distance_closed_fraction']), step=eval_step)
            recorder.metric('native.half0_fraction_closer_to_correct_than_wrong', float(jl['fraction_of_diverging_blocks_closer_to_correct_than_wrong']), step=eval_step)
            recorder.metric('native.half0_wrong_trace_closer_to_correct', int(bool(jl['wrong_trace_is_closer_to_correct_than_wrong'])), step=eval_step)
            recorder.metric('native.half0_wrong_trace_reached_resolution', int(bool(jl['wrong_trace_reached_correct_trace_resolution'])), step=eval_step)
            recorder.metric('native.half0_active_sq_closed_pct', float(jl['median_active_sq_err_closed_pct']), step=eval_step)
            recorder.metric('native.half0_right_step_rms', float(jl['median_right_step_rms']), step=eval_step)
            recorder.metric('native.half0_intact_wrong_step_rms', float(jl['median_intact_wrong_step_rms']), step=eval_step)
            recorder.metric('native.half0_prompt_step_rms', float(jl['median_prompt_step_rms']), step=eval_step)
            recorder.metric('native.half0_bg_step_rms', float(jl['median_bg_step_rms']), step=eval_step)
            recorder.metric('native.half0_matrices_written', int(pass_edit_doc['matrices_written']), step=eval_step)

        dec = apply_wrong_to_correct_trace_stop_decision(
            stopping_mode=stopping_mode,
            run_dir=run,
            pass_idx=pass_idx,
            step_trace_summary=jl,
            initial_distance_to_correct_answer_trace=stock_distance_to_correct,
            best_distance_to_correct_answer_trace=best_distance_to_correct,
            best_observed_distance=best_observed_distance,
            best_reached_correct_resolution=best_reached_correct_resolution,
            consecutive_steps_without_getting_closer=consecutive_steps_without_getting_closer,
            pass_model=pass_model,
            pass_model_sha=pass_model_sha,
            pass_edit_doc=pass_edit_doc,
            eval_h0_dir=eval_h0_dir,
            eval_bg_dir=eval_bg_dir,
            cur_model=cur_model,
            cur_model_sha=cur_model_sha,
            cur_eval_h0_dir=cur_eval_h0_dir,
            cur_eval_bg_dir=cur_eval_bg_dir,
            best_pass=best_pass,
            best_j_loc=best_j_loc,
            best_model_path=best_model_path,
            best_edit_doc=best_edit_doc,
            improved_over_original_wrong_trace=improved_over_original_wrong_trace,
        )
        cur_model = dec['cur_model']
        cur_model_sha = dec['cur_model_sha']
        cur_eval_h0_dir = dec['cur_eval_h0_dir']
        cur_eval_bg_dir = dec['cur_eval_bg_dir']
        best_observed_distance = dec['best_observed_distance']
        best_pass = dec['best_pass']
        best_distance_to_correct = dec['best_distance_to_correct_answer_trace']
        best_reached_correct_resolution = dec['best_reached_correct_resolution']
        best_j_loc = dec['best_j_loc']
        best_model_path = dec['best_model_path']
        best_edit_doc = dec['best_edit_doc']
        improved_over_original_wrong_trace = dec['improved_over_original_wrong_trace']
        consecutive_steps_without_getting_closer = dec['consecutive_steps_without_getting_closer']
        latest_stop_signal = dec['stop_signal']
        should_stop = dec['should_stop']
        stop_reason = dec['stop_reason']
        recorder.metric('native.half0_wrong_answers_with_support', jl['wrong_answers_with_support'], step=eval_step)
        recorder.metric('native.half0_protected_traces_preserved', int(jl['protected_traces_preserved']), step=eval_step)
        recorder.metric('native.half0_eligible_progress', int(latest_stop_signal['eligible_progress']), step=eval_step)

        pass_entry = dict(
            pass_idx=pass_idx,
            model_sha256=pass_model_sha,
            matrices_written=pass_edit_doc['matrices_written'],
            total_changed_values=pass_edit_doc['total_changed_values'],
            stop_signal=latest_stop_signal,
            **_format_trace_summary_for_json(jl),
        )
        pass_history.append(pass_entry)
        save(pass_dir / 'half0-jloc.json', pass_entry)
        print(
            f"[STEP {pass_idx} COMPLETE] dist_to_correct={jl['mean_distance_to_correct_answer_trace']:.4f} "
            f"(orig={stock_distance_to_correct:.4f}) vs dist_to_wrong={jl['mean_distance_to_original_wrong_trace']:.4f} | "
            f"true_dist_closed={jl['mean_true_distance_closed_fraction'] * 100.0:+.1f}%, "
            f"closer_to_correct={jl['wrong_trace_is_closer_to_correct_than_wrong']} "
            f"({jl['diverging_blocks_closer_to_correct_than_wrong_count']}/{jl['checked_blocks_count']}), "
            f"inside_resolution={jl['diverging_blocks_inside_correct_resolution_count']}/{jl['checked_blocks_count']}, "
            f"wrong_answers_with_support={jl['wrong_answers_with_support']}/{jl['wrong_answers_total']}, "
            f"protected_traces_preserved={jl['protected_traces_preserved']}, stop_signal={stop_reason}, 0a=0.0",
            flush=True,
        )

        if state_client is not None:
            state_client.post('step_trace_measured', dict(
                step=pass_idx,
                model_sha256=pass_model_sha,
                matrices_written=pass_edit_doc['matrices_written'],
                total_changed_values=pass_edit_doc['total_changed_values'],
                best_step=best_pass,
                control_0a_max_abs_turn=float(jl['control_0a_max_abs_turn']),
                control_0a_max_abs_gain=float(jl['control_0a_max_abs_gain']),
                stop_signal=latest_stop_signal,
                summary=_format_trace_summary_for_json(jl),
                blocks=extract_block_trace_snapshot(step_per_mat),
            ))
        if should_stop:
            for d_clean in (eval_h0_dir, eval_bg_dir):
                if d_clean is not None and d_clean.exists():
                    for f32 in d_clean.glob('*.f32'):
                        f32.unlink()
            break

    # Clean up trailing temporary eval .f32 arrays
    for old_dir in (cur_eval_h0_dir, cur_eval_bg_dir):
        if old_dir is not None and old_dir.exists():
            for f32 in old_dir.glob('*.f32'):
                f32.unlink()

    if best_model_path is None:
        if _is_owned_pass_model(cur_model, run) and cur_model.exists():
            cur_model.unlink()
        _copy_and_verify_model_gguf(ORIGINAL_MODEL, model_final, declaration['model_sha256'], label='Stock fallback GGUF')
        best_pass = 0
        best_distance_to_correct = stock_distance_to_correct
        best_j_loc = stock_j_val
        improved_over_original_wrong_trace = False
        best_matrices: list[dict] = []
        best_pass_mats_written = 0
        best_pass_changed_vals = 0
    else:
        assert best_edit_doc is not None
        if cur_model.resolve() != best_model_path.resolve() and _is_owned_pass_model(cur_model, run) and cur_model.exists():
            cur_model.unlink()
        if _is_owned_pass_model(best_model_path, run):
            best_model_path.rename(model_final)
        else:
            _copy_and_verify_model_gguf(best_model_path, model_final, declaration['model_sha256'], label='selected GGUF')
        best_matrices = best_edit_doc['matrices']
        best_pass_mats_written = best_edit_doc['matrices_written']
        best_pass_changed_vals = best_edit_doc['total_changed_values']
    model_sha = digest(model_final)
    cum_changed, cum_mats, cum_by_mat = _compute_cumulative_weight_diff(model_final, tensors, order)

    edit_doc = dict(
        format=core.FORMAT_V7, solver=core.SOLVER,
        objective_mode=objective_mode,
        localized_stay_terms=bool(localized_stay_terms),
        localized_unshrunk_donor=bool(localized_unshrunk_donor),
        localized_live_differential=bool(localized_live_differential),
        cohort_source=rule.get('cohort_source'),
        stopping_mode=stopping_mode,
        stop_signal_name=CANONICAL_TRACE_STOP_SIGNAL,
        step_scale=step_scale,
        passes_executed=passes_executed,
        best_pass=best_pass,
        stop_reason=stop_reason,
        improved_over_original_wrong_trace=bool(improved_over_original_wrong_trace),
        improved_over_stock_j_loc=bool(best_pass > 0 and best_j_loc < stock_j_val),
        stock_distance_to_correct_answer_trace=round(stock_distance_to_correct, 6),
        best_distance_to_correct_answer_trace=round(float(best_distance_to_correct), 6),
        final_stop_signal=latest_stop_signal,
        stock_j_loc=round(stock_j_val, 6),
        best_j_loc=round(float(best_j_loc), 6),
        reused_stock_half0_baseline=bool(reuse_baseline),
        reused_baseline_content_integrity=baseline_integrity,
        localization_summary=localization_summary,
        background_anchor_members=[m['id'] for m in bg_members],
        pass_history=pass_history,
        model=str(model_final.relative_to(run)),
        model_sha256=model_sha,
        original_model_sha256=declaration['model_sha256'],
        baseline_index_sha256=baseline_sha,
        baseline_files_digest_sha256=baseline_integrity['files_digest_sha256'] if baseline_integrity else None,
        matrices_declared=len(order),
        matrices_written=cum_mats,
        total_changed_values=cum_changed,
        best_pass_matrices_written=best_pass_mats_written,
        best_pass_changed_values=best_pass_changed_vals,
        fitting_members=[m['id'] for m in fit_members],
        unseen_members=[m['id'] for m in unseen_members],
        cumulative_by_matrix=cum_by_mat,
        matrices=best_matrices,
    )
    save(run / 'edit.json', edit_doc)
    if state_client is not None:
        state_client.post('training_finished', dict(
            best_step=best_pass,
            stop_reason=stop_reason,
            stop_signal=latest_stop_signal,
            model_sha256=model_sha,
            matrices_written=cum_mats,
            total_changed_values=cum_changed,
        ))
    return model_final, baseline_sha


def _wrong_coef_ols(y: np.ndarray, p0: np.ndarray, wrong: np.ndarray) -> np.ndarray:
    """OLS coefficient of `wrong` in `y ~ 1 + p0 + wrong` (`y`: `[..., n]`)."""
    x_mat = np.column_stack([np.ones_like(p0), p0])
    resid = wrong - x_mat @ np.linalg.lstsq(x_mat, wrong, rcond=None)[0]
    return (y @ resid) / float(resid @ resid)


def _permuted_label_residuals(p0: np.ndarray, wrong: np.ndarray, rng: np.random.Generator, n_perm: int) -> np.ndarray:
    """Residuals of within-half permuted `wrong` labels on `[1, p0]`, normalized by `1 / ||r||^2`."""
    x_mat = np.column_stack([np.ones_like(p0), p0])
    perm_labels = np.stack([rng.permutation(wrong) for _ in range(n_perm)], axis=1)
    resid = perm_labels - x_mat @ np.linalg.lstsq(x_mat, perm_labels, rcond=None)[0]
    return resid / (resid * resid).sum(0)


def compare_identical_token_dirs(
    orig_half0_dir: Path,
    orig_half1_dir: Path,
    edit_half0_dir: Path,
    edit_half1_dir: Path,
    *,
    edit_model_rel: str,
    edit_model_sha256: str,
    stock_half0_ref_dir: Path | None = None,
    stock_half0_baseline_manifest: Path | None = None,
    expected_model_sha256: str | None = None,
    permutations: int = 9999,
    declaration: dict | None = None,
) -> dict:
    """100% computation-only identical-token comparison (global, word-conditioned, and localized step-level).

    Both models read the exact same tokens (`prompt + original recorded_tokens[:-1]`).
    Verifies mandatory controls BEFORE reporting outcome summaries:
      - C1 (`control_0a`): `0a` (`position == 0`) max abs turn and gain difference == 0.0 across all 60 answers & prompts.
      - C2:
          * When `orig_half0_dir` is a distinct fresh capture from `stock_half0_ref_dir`, performs an independent
            140-file byte comparison (`control_half0_reproduces_iter1_baseline`, `independent_reproduction=True`).
          * When `orig_half0_dir` reuses `stock_half0_ref_dir` directly (same resolved path), NEVER compares the
            folder to itself as "independent reproduction"; instead runs full 140-file SHA-256 content verification
            and reports it explicitly under `reused_baseline_content_integrity` (`independent_reproduction=False`).
    Also scores step-level localized movement on both halves using Stock Half 0's frozen localizer
    (`core.localize_cohort_steps` on `Half 0` and `core.score_external_steps_with_localizer` on `Half 1`,
    reading ZERO `Half 1` labels when computing `z_emerge` or donor matching!).
    """
    members, index = load_cohort(declaration)
    halves = dict(zip(('half0', 'half1'), split_halves(members)))
    order = list(matrices(index['layers']))
    dirs = {
        'original': {'half0': orig_half0_dir, 'half1': orig_half1_dir},
        'edited': {'half0': edit_half0_dir, 'half1': edit_half1_dir},
    }
    meta = {}
    for half, mem in halves.items():
        steps = np.array([m['steps'] for m in mem], dtype=np.int64)
        meta[half] = dict(
            steps=steps,
            total=int(steps.sum()),
            rows=int(steps.sum() + sum(m['question'] for m in mem)),
            ans=np.repeat(np.arange(len(mem)), steps),
            right=np.array([m['correct'] for m in mem], dtype=bool),
        )

    def _read_arr(who: str, half: str, what: str, layer: int, kind: str) -> np.ndarray:
        p = dirs[who][half] / f'{what}-{kind}-{layer}.f32'
        arr = np.fromfile(p, dtype='<f4')
        arr = arr.reshape(-1, 1536) if what == 'turn' else arr
        if arr.shape[0] != meta[half]['rows']:
            raise ValueError(f"{p}: rows {arr.shape[0]} != expected {meta[half]['rows']}")
        return arr

    def _ans_means(arr: np.ndarray, half: str) -> np.ndarray:
        m = meta[half]
        out = np.zeros((len(m['steps']),) + arr.shape[1:], dtype=np.float64)
        np.add.at(out, m['ans'], arr[:m['total']].astype(np.float64))
        return out / m['steps'].reshape((-1,) + (1,) * (arr.ndim - 1))

    reproduce = {}
    reused_integrity = None
    if stock_half0_ref_dir is not None:
        if not stock_half0_ref_dir.exists():
            raise ValueError(f'Declared stock_half0_ref_dir does not exist: {stock_half0_ref_dir}')
        if orig_half0_dir.resolve() == stock_half0_ref_dir.resolve():
            exp_msha = expected_model_sha256 or (declaration or {}).get('model_sha256')
            if exp_msha is None:
                exp_msha = json.loads((orig_half0_dir / 'index.json').read_text())['model_sha256']
            reused_integrity = _verify_baseline_dir_integrity(
                orig_half0_dir,
                halves['half0'],
                order,
                expected_model_sha256=exp_msha,
                manifest_path=stock_half0_baseline_manifest,
                require_manifest=True,
            )
        else:
            ref_files = sorted(stock_half0_ref_dir.glob('*.f32'))
            if len(ref_files) != 2 * len(order):
                raise ValueError(
                    f'Reference baseline {stock_half0_ref_dir} has {len(ref_files)} `.f32` files, '
                    f'expected {2 * len(order)}'
                )
            for ref_f in ref_files:
                mine = orig_half0_dir / ref_f.name
                a = np.fromfile(ref_f, dtype='<f4')
                b = np.fromfile(mine, dtype='<f4') if mine.exists() else None
                reproduce[ref_f.name] = dict(
                    identical=bool(b is not None and digest(ref_f) == digest(mine)),
                    max_abs_diff=None if b is None or a.shape != b.shape else float(np.abs(a - b).max()),
                )

    # Precompute frozen Stock Half-0 localization & out-of-sample Half-1 scoring (ZERO Half-1 labels read in localizer!)
    t_orig_h0 = np.empty((meta['half0']['total'], len(order), 1536), dtype=np.float32)
    t_orig_h1 = np.empty((meta['half1']['total'], len(order), 1536), dtype=np.float32)
    for pos_i, layer_i, kind_i in order:
        t_orig_h0[:, pos_i, :] = _read_turn_prefix(
            dirs['original']['half0'] / f'turn-{kind_i}-{layer_i}.f32',
            meta['half0']['total'],
            expected_total_rows=meta['half0']['rows'],
        )
        t_orig_h1[:, pos_i, :] = _read_turn_prefix(
            dirs['original']['half1'] / f'turn-{kind_i}-{layer_i}.f32',
            meta['half1']['total'],
            expected_total_rows=meta['half1']['rows'],
        )

    ext_h1 = core.score_external_steps_with_localizer(
        t_orig_h0, meta['half0']['steps'].tolist(), meta['half0']['right'],
        t_orig_h1, meta['half1']['steps'].tolist(), device=DEVICE,
    )
    loc_h0 = ext_h1['fit_loc']
    del t_orig_h0, t_orig_h1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tau_h0 = float(loc_h0['tau_emerge'])
    loc_eval_meta = {}
    for half, offsets_h, gamma_raw, z_emerge_h, donors_h in (
        ('half0', loc_h0['offsets'], loc_h0['gamma'], loc_h0['z_emerge'], loc_h0['donor_global_rows']),
        ('half1', ext_h1['eval_offsets'], ext_h1['gamma_all'], ext_h1['z_emerge'], ext_h1['donor_fit_rows']),
    ):
        right_h = meta[half]['right']
        w_indices = np.flatnonzero(~right_h).tolist()
        act_rows_l, act_wt_l, intact_w_l, corr_l = [], [], [], []
        n_w_act_h = 0
        for mi, (sm, em) in enumerate(offsets_h):
            if right_h[mi]:
                corr_l.extend(range(sm, em))
            else:
                gw = gamma_raw[sm:em]
                act_loc = np.flatnonzero(gw > 0.0)
                intact_loc = np.flatnonzero(gw <= 0.0)
                intact_w_l.extend((sm + intact_loc).tolist())
                if len(act_loc) > 0:
                    n_w_act_h += 1
                    g_sum = float(gw[act_loc].sum())
                    act_rows_l.extend((sm + act_loc).tolist())
                    act_wt_l.extend((gw[act_loc] / g_sum).tolist())
        act_wt_arr = np.asarray(act_wt_l, dtype=np.float64)
        if n_w_act_h > 0 and act_wt_arr.size > 0:
            act_wt_arr = act_wt_arr / float(n_w_act_h)
        # Note: `loc_h0['gamma']` is masked to 0 on correct traces; check raw `z_emerge > tau_emerge` directly!
        c_false_alarm_traces = sum(
            1 for mi in np.flatnonzero(right_h).tolist()
            if bool((z_emerge_h[offsets_h[mi][0]:offsets_h[mi][1]] > tau_h0).any())
        )
        loc_eval_meta[half] = dict(
            act_rows=np.asarray(act_rows_l, dtype=np.int64),
            act_wt=act_wt_arr,
            intact_w_rows=np.asarray(intact_w_l, dtype=np.int64),
            corr_rows=np.asarray(corr_l, dtype=np.int64),
            donors=donors_h,  # ALWAYS indices into Stock Half 0's C traces!
            n_wrong_active_traces=int(n_w_act_h),
            n_wrong_total_traces=len(w_indices),
            n_correct_traces_above_tau=int(c_false_alarm_traces),
        )

    rng = np.random.default_rng(0)
    rows, moves, word_pos = [], {'half0': [], 'half1': []}, {}
    for position, layer, kind in order:
        rec = dict(position=position, matrix=f'{layer}{kind[0]}')
        o = {h: _read_arr('original', h, 'turn', layer, kind) for h in ('half0', 'half1')}
        e = {h: _read_arr('edited', h, 'turn', layer, kind) for h in ('half0', 'half1')}
        og = {h: _read_arr('original', h, 'gain', layer, kind) for h in ('half0', 'half1')}
        eg = {h: _read_arr('edited', h, 'gain', layer, kind) for h in ('half0', 'half1')}

        rec['max_abs_turn_diff'] = core.finite_max(
            'turn difference', *(np.abs(e[h] - o[h]).max() for h in ('half0', 'half1')))
        rec['max_abs_gain_diff'] = core.finite_max(
            'gain difference', *(np.abs(eg[h] - og[h]).max() for h in ('half0', 'half1')))

        mo = {h: _ans_means(o[h], h) for h in ('half0', 'half1')}
        me = {h: _ans_means(e[h], h) for h in ('half0', 'half1')}
        mog = {h: _ans_means(og[h], h) for h in ('half0', 'half1')}
        meg = {h: _ans_means(eg[h], h) for h in ('half0', 'half1')}

        r0 = meta['half0']['right']
        w_bar = mo['half0'][~r0].mean(0)
        g_vec = mo['half0'][r0].mean(0) - w_bar
        gg = float(g_vec @ g_vec)
        gr, gw = mog['half0'][r0], mog['half0'][~r0]
        gl = float(gr.mean() - gw.mean())
        rec['gap_norm'] = gg ** 0.5
        rec['gain_gap'] = gl
        rec['gain_gap_over_chance'] = gl ** 2 / float(gr.var(ddof=1) / len(gr) + gw.var(ddof=1) / len(gw))

        o_h0_steps = o['half0'][:meta['half0']['total']].astype(np.float64)
        og_h0_steps = og['half0'][:meta['half0']['total']].astype(np.float64)

        for h in ('half0', 'half1'):
            m, right = meta[h], meta[h]['right']
            wrong = (~right).astype(np.float64)
            pos_o = (mo[h] - w_bar) @ g_vec / gg
            pos_e = (me[h] - w_bar) @ g_vec / gg
            a = pos_e - pos_o
            if position == 0:
                word_pos[h] = pos_o.copy()
            p0 = word_pos[h]
            moves[h].append(a)
            sep = float(pos_o[right].mean() - pos_o[~right].mean())
            d = e[h][:m['total']].astype(np.float64) - o[h][:m['total']].astype(np.float64)
            dq = e[h][m['total']:].astype(np.float64) - o[h][m['total']:].astype(np.float64)
            ref = o[h][:m['total']].astype(np.float64)
            ref_g = og[h][:m['total']].astype(np.float64)
            ed_g = eg[h][:m['total']].astype(np.float64)
            along_step = d @ g_vec / (gg ** 0.5)
            hr = dict(
                original_wrong_position=float(pos_o[~right].mean()),
                original_right_position=float(pos_o[right].mean()),
                original_separation=sep,
                gap_share_beyond_words=float(_wrong_coef_ols(pos_o, p0, wrong) / (-sep)) if position else None,
                prompt_move_along=float((dq @ g_vec / gg).mean()),
                prompt_rms_move_over_turn=float(
                    np.sqrt((dq ** 2).sum(1).mean() / (o[h][m['total']:].astype(np.float64) ** 2).sum(1).mean())
                ),
            )
            for grp, sel in (('wrong', ~right), ('right', right)):
                st = np.isin(m['ans'], np.flatnonzero(sel))
                per_ans_twd = [float((along_step[m['ans'] == i] > 0).mean()) for i in np.flatnonzero(sel)]
                hr[grp] = dict(
                    along=float(a[sel].mean()),
                    gain_move=float((meg[h][sel] - mog[h][sel]).mean()),
                    mean_move_over_gap=float(np.linalg.norm((me[h][sel] - mo[h][sel]).mean(0)) / (gg ** 0.5)),
                    step_rms_move_over_turn=float(np.sqrt((d[st] ** 2).sum(1).mean() / (ref[st] ** 2).sum(1).mean())),
                    step_share_toward=float((along_step[st] > 0).mean()),
                    answer_share_toward=float(np.mean(per_ans_twd)),
                    step_energy_along=float((along_step[st] ** 2).sum() / max((d[st] ** 2).sum(), 1e-300)),
                )
            hr['wrong_minus_right_along'] = hr['wrong']['along'] - hr['right']['along']
            hr['closure_of_own_separation'] = hr['wrong_minus_right_along'] / sep
            hr['wrong_along_over_own_separation'] = hr['wrong']['along'] / sep
            hr['wrong_extra_move_at_fixed_words'] = float(_wrong_coef_ols(a, p0, wrong)) if position else None
            hr['move_per_word_position'] = (
                float(np.linalg.lstsq(np.column_stack([np.ones_like(p0), p0, wrong]), a, rcond=None)[0][1])
                if position else None
            )
            wo, we, co = mo[h][~right].mean(0), me[h][~right].mean(0), mo[h][right].mean(0)
            own = co - wo
            hr['wrong']['remaining_own_gap'] = float(np.linalg.norm(co - we) / np.linalg.norm(own))
            hr['wrong']['along_own_gap'] = float((we - wo) @ own / (own @ own))

            # Localized step-level identical-token metrics (scored strictly via frozen Half-0 Stock localizer!)
            lm = loc_eval_meta[h]
            ar_idx, ar_wt = lm['act_rows'], lm['act_wt']
            iw_idx = lm['intact_w_rows']
            if len(ar_idx) > 0:
                act_donors = lm['donors'][ar_idx]  # [n_act, n_c], rows in Stock Half-0 C
                t_donor_act = np.zeros((len(ar_idx), 1536), dtype=np.float64)
                l_donor_act = np.zeros(len(ar_idx), dtype=np.float64)
                for j_loc in range(act_donors.shape[1]):
                    t_donor_act += o_h0_steps[act_donors[:, j_loc]]
                    l_donor_act += og_h0_steps[act_donors[:, j_loc]]
                t_donor_act /= float(max(act_donors.shape[1], 1))
                l_donor_act /= float(max(act_donors.shape[1], 1))
                gap_act = t_donor_act - ref[ar_idx]
                err_before_sq = float((ar_wt * ((ref[ar_idx] - t_donor_act) ** 2).sum(1)).sum())
                err_after_sq = float((ar_wt * ((e[h][:m['total']].astype(np.float64)[ar_idx] - t_donor_act) ** 2).sum(1)).sum())
                proj_num = float((ar_wt * (d[ar_idx] * gap_act).sum(1)).sum())
                act_along = proj_num / max(err_before_sq, 1e-30)
                act_closed_pct = (1.0 - err_after_sq / max(err_before_sq, 1e-30)) * 100.0
                g_err_before_sq = float((ar_wt * ((ref_g[ar_idx] - l_donor_act) ** 2)).sum())
                g_err_after_sq = float((ar_wt * ((ed_g[ar_idx] - l_donor_act) ** 2)).sum())
                act_gain_closed_pct = (1.0 - g_err_after_sq / max(g_err_before_sq, 1e-30)) * 100.0
                act_rms_over_turn = float(
                    np.sqrt((ar_wt * (d[ar_idx] ** 2).sum(1)).sum() / max((ar_wt * (ref[ar_idx] ** 2).sum(1)).sum(), 1e-30))
                )
            else:
                act_along = 0.0
                act_closed_pct = 0.0
                act_gain_closed_pct = 0.0
                act_rms_over_turn = 0.0
            intact_w_rms_over_turn = (
                float(np.sqrt((d[iw_idx] ** 2).sum(1).mean() / max((ref[iw_idx] ** 2).sum(1).mean(), 1e-30)))
                if len(iw_idx) > 0 else 0.0
            )
            hr['localized'] = dict(
                active_wrong_along_matched_gap=act_along,
                active_wrong_sq_err_closed_pct=act_closed_pct,
                active_wrong_gain_sq_err_closed_pct=act_gain_closed_pct,
                active_wrong_step_rms_move_over_turn=act_rms_over_turn,
                intact_wrong_step_rms_move_over_turn=intact_w_rms_over_turn,
                active_over_intact_wrong_move_ratio=(
                    act_rms_over_turn / max(intact_w_rms_over_turn, 1e-30) if intact_w_rms_over_turn > 0.0 else 0.0
                ),
            )
            rec[h] = hr
        rows.append(rec)

    def _stat(vals: list[float | None]) -> dict:
        clean = [float(v) for v in vals if v is not None]
        return dict(
            median=float(np.median(clean)),
            q1=float(np.percentile(clean, 25)),
            q3=float(np.percentile(clean, 75)),
            matrices=len(clean),
        )

    edited_rows = rows[1:]
    gain_ok = [r for r in edited_rows if r['gain_gap_over_chance'] > 2.0]
    summary, tests, loc_summary = {}, {}, {}
    for h in ('half0', 'half1'):
        s = {
            k: _stat([r[h][k] for r in edited_rows]) for k in (
                'original_separation', 'gap_share_beyond_words', 'prompt_move_along', 'prompt_rms_move_over_turn',
                'wrong_minus_right_along', 'closure_of_own_separation', 'wrong_along_over_own_separation',
                'wrong_extra_move_at_fixed_words', 'move_per_word_position',
            )
        }
        for grp in ('wrong', 'right'):
            for k in ('along', 'mean_move_over_gap', 'step_rms_move_over_turn', 'step_share_toward', 'answer_share_toward', 'step_energy_along'):
                s[f'{grp}:{k}'] = _stat([r[h][grp][k] for r in edited_rows])
            s[f'{grp}:gain_along_where_gap_over_2x_chance'] = _stat([r[h][grp]['gain_move'] / r['gain_gap'] for r in gain_ok])
        s['wrong:remaining_own_gap'] = _stat([r[h]['wrong']['remaining_own_gap'] for r in edited_rows])
        s['wrong:along_own_gap'] = _stat([r[h]['wrong']['along_own_gap'] for r in edited_rows])
        summary[h] = s

        loc_summary[h] = dict(
            active_wrong_traces=loc_eval_meta[h]['n_wrong_active_traces'],
            wrong_total_traces=loc_eval_meta[h]['n_wrong_total_traces'],
            correct_traces_above_tau=loc_eval_meta[h]['n_correct_traces_above_tau'],
            active_steps=int(len(loc_eval_meta[h]['act_rows'])),
            intact_wrong_steps=int(len(loc_eval_meta[h]['intact_w_rows'])),
            **{
                lk: _stat([r[h]['localized'][lk] for r in edited_rows])
                for lk in (
                    'active_wrong_along_matched_gap',
                    'active_wrong_sq_err_closed_pct',
                    'active_wrong_gain_sq_err_closed_pct',
                    'active_wrong_step_rms_move_over_turn',
                    'intact_wrong_step_rms_move_over_turn',
                    'active_over_intact_wrong_move_ratio',
                )
            },
        )

        right = meta[h]['right']
        wrong = (~right).astype(np.float64)
        a_mat = np.stack(moves[h][1:])
        x_mat = np.column_stack([np.ones_like(word_pos[h]), word_pos[h]])
        resid = wrong - x_mat @ np.linalg.lstsq(x_mat, wrong, rcond=None)[0]
        observed = a_mat @ resid / float(resid @ resid)
        null = a_mat @ _permuted_label_residuals(word_pos[h], wrong, rng, permutations)
        tests[h] = dict(
            statistic='median over matrices 1-69 of the wrong-answer coefficient in move ~ 1 + 0a position + wrong',
            observed=float(np.median(observed)),
            p_greater=float(((np.median(null, 0) >= np.median(observed)).sum() + 1) / (permutations + 1)),
            p_two_sided=float(((np.abs(np.median(null, 0)) >= abs(np.median(observed))).sum() + 1) / (permutations + 1)),
            permutations=int(permutations),
        )

    return dict(
        format='identical-token-comparison/3',
        models=dict(
            original=str(ORIGINAL_MODEL.relative_to(ROOT)),
            edited=edit_model_rel,
            edited_sha256=edit_model_sha256,
        ),
        environment=dict(torch=torch.__version__, cuda=torch.version.cuda),
        isotropic_step_energy=1.0 / 1536.0,
        control_0a=dict(
            max_abs_turn_diff=rows[0]['max_abs_turn_diff'],
            max_abs_gain_diff=rows[0]['max_abs_gain_diff'],
        ),
        control_half0_reproduces_iter1_baseline=(
            dict(
                independent_reproduction=True,
                files=len(reproduce),
                identical=sum(v['identical'] for v in reproduce.values()),
                differing={k: v for k, v in reproduce.items() if not v['identical']},
            ) if reproduce else None
        ),
        reused_baseline_content_integrity=reused_integrity,
        gain_matrices_over_2x_chance=[r['matrix'] for r in gain_ok],
        word_conditioned_test=tests,
        summary_matrices_1_69=summary,
        localized_step_summary_matrices_1_69=loc_summary,
        per_matrix=rows,
    )


def evaluate_identical_tokens(
    run: Path,
    model_path: Path,
    orig_half0_dir: Path,
    declaration: dict,
    recorder: Recorder,
    *,
    eval_step: int = 70,
) -> dict:
    """Capture same-mode identical-token traces on Half 0 & Half 1 for `model_path` and verify C1 + C2/integrity."""
    members, index = load_cohort(declaration)
    fit_members, unseen_members = split_halves(members)
    tensors = json.loads(TENSORS.read_text())
    order = list(matrices(index['layers']))
    rule = declaration.get('rule') or {}
    has_custom_cohort = bool(rule.get('cohort_source'))

    ident_root = run / 'identical-tokens'
    edit_h0 = ident_root / 'edited' / 'half0'
    edit_h1 = ident_root / 'edited' / 'half1'

    ref_orig_h1_rel = rule.get(
        'stock_half1_identical_tokens_dir',
        None if has_custom_cohort else 'studies/04-round-2-overlap/runs/io-influence-iter3-identical-tokens/original/half1',
    )
    orig_h1_cand = (ROOT / str(ref_orig_h1_rel)).resolve() if ref_orig_h1_rel else None
    if orig_h1_cand is not None and (orig_h1_cand / 'index.json').exists():
        h1_manifest_rel = rule.get('stock_half1_baseline_manifest')
        h1_manifest_path = (ROOT / str(h1_manifest_rel)).resolve() if h1_manifest_rel else None
        _verify_baseline_dir_integrity(
            orig_h1_cand,
            unseen_members,
            order,
            expected_model_sha256=declaration['model_sha256'],
            manifest_path=h1_manifest_path,
        )
        orig_h1 = orig_h1_cand
    else:
        orig_h1 = ident_root / 'original' / 'half1'
        acquire_same_mode_baseline(
            run, unseen_members, tensors, order, recorder,
            model_path=ORIGINAL_MODEL, expected_model_sha256=declaration['model_sha256'],
            folder=orig_h1, tag_prefix='orig-half1',
        )

    acquire_same_mode_baseline(
        run, fit_members, tensors, order, recorder,
        model_path=model_path, folder=edit_h0, tag_prefix='edited-half0',
    )
    acquire_same_mode_baseline(
        run, unseen_members, tensors, order, recorder,
        model_path=model_path, folder=edit_h1, tag_prefix='edited-half1',
    )

    stock_ref_rel = rule.get(
        'stock_half0_reference_baseline',
        None if has_custom_cohort else 'studies/04-round-2-overlap/runs/io-influence-path-iter1/baseline',
    )
    stock_ref_dir = (ROOT / str(stock_ref_rel)).resolve() if stock_ref_rel else None
    manifest_rel = rule.get('stock_half0_baseline_manifest')
    manifest_path = (ROOT / str(manifest_rel)).resolve() if manifest_rel else None
    perms = int(declaration.get('parameters', {}).get('permutations', {}).get('value', 9999))

    doc = compare_identical_token_dirs(
        orig_half0_dir, orig_h1, edit_h0, edit_h1,
        edit_model_rel=str(model_path.relative_to(ROOT)),
        edit_model_sha256=digest(model_path),
        stock_half0_ref_dir=stock_ref_dir,
        stock_half0_baseline_manifest=manifest_path,
        expected_model_sha256=declaration['model_sha256'],
        permutations=perms,
        declaration=declaration,
    )
    c1 = doc['control_0a']
    if c1['max_abs_turn_diff'] != 0.0 or c1['max_abs_gain_diff'] != 0.0:
        raise ValueError(f"Control C1 failed at 0a: {c1}")
    c2 = doc['control_half0_reproduces_iter1_baseline']
    integ = doc['reused_baseline_content_integrity']
    if bool(rule.get('reuse_stock_half0_baseline', False)):
        if integ is None or integ.get('manifest_verified') is not True or integ.get('independent_reproduction') is not False or integ.get('files') != 140:
            raise ValueError(f"Reused Stock Half-0 baseline requires full verified 140-file manifest integrity: {integ}")
    elif stock_ref_dir is not None:
        if c2 is None or c2.get('independent_reproduction') is not True or c2['files'] != 140 or c2['identical'] != 140:
            raise ValueError(f"Control C2 failed on Stock Half-0 independent baseline parity: {c2}")

    save(run / 'identical-tokens-evaluation.json', doc)
    for split_key, h_key in (('fitted_half0', 'half0'), ('unseen_half1', 'half1')):
        s_h = doc['summary_matrices_1_69'][h_key]
        l_h = doc['localized_step_summary_matrices_1_69'][h_key]
        recorder.metric(f'native.ident_{split_key}_wrong_along', float(s_h['wrong:along']['median']), step=eval_step)
        recorder.metric(f'native.ident_{split_key}_wrong_extra_fixed_words', float(s_h['wrong_extra_move_at_fixed_words']['median']), step=eval_step)
        recorder.metric(f'native.ident_{split_key}_closure_own_sep', float(s_h['closure_of_own_separation']['median']), step=eval_step)
        recorder.metric(f'native.ident_{split_key}_right_step_rms', float(s_h['right:step_rms_move_over_turn']['median']), step=eval_step)
        recorder.metric(f'native.ident_{split_key}_active_sq_closed_pct', float(l_h['active_wrong_sq_err_closed_pct']['median']), step=eval_step)
        recorder.metric(f'native.ident_{split_key}_active_gain_sq_closed_pct', float(l_h['active_wrong_gain_sq_err_closed_pct']['median']), step=eval_step)
        recorder.metric(f'native.ident_{split_key}_active_along_matched', float(l_h['active_wrong_along_matched_gap']['median']), step=eval_step)
    return doc


def _build_result_prose(
    *,
    edit_doc: dict,
    ident_doc: dict | None,
    declaration: dict,
    builder_mode: str,
    skip_eval: bool,
) -> tuple[str, str]:
    """Construct honest `prediction_vs_result` and `what_this_changes` strings (explicit when evaluation skipped)."""
    rule = declaration.get('rule') or {}
    is_iter_loc = (builder_mode == 'iterative_localized')
    obj_mode = str(rule.get('objective_mode', 'independent'))
    stay_terms = bool(rule.get('localized_stay_terms', True))
    unshrunk = bool(rule.get('localized_unshrunk_donor', False))
    live_diff = bool(rule.get('localized_live_differential', False))

    parts: list[str] = []
    if is_iter_loc:
        parts.append(
            f"Executed {edit_doc['passes_executed']} open-ended localized trace steps "
            f"(selected step {edit_doc['best_pass']}, stop_signal={edit_doc['stop_reason']}, "
            f"distance_to_correct_answer_trace "
            f"{edit_doc.get('stock_distance_to_correct_answer_trace', edit_doc['stock_j_loc']):.3f}->"
            f"{edit_doc.get('best_distance_to_correct_answer_trace', edit_doc['best_j_loc']):.3f})."
        )
    parts.append(
        f"Wrote {edit_doc['matrices_written']}/{edit_doc['matrices_declared']} matrices "
        f"({edit_doc['total_changed_values']:,} BF16 values changed)."
    )
    if ident_doc is not None:
        l_h1 = ident_doc['localized_step_summary_matrices_1_69']['half1']
        s_h1 = ident_doc['summary_matrices_1_69']['half1']
        wc_h1 = ident_doc['word_conditioned_test']['half1']
        parts.append(
            f"Identical-tokens UNSEEN Half 1 (0a={ident_doc['control_0a']['max_abs_turn_diff']:.1f}): "
            f"active_sq_closed={l_h1['active_wrong_sq_err_closed_pct']['median']:+.2f}%, "
            f"active_gain_sq_closed={l_h1['active_wrong_gain_sq_err_closed_pct']['median']:+.2f}%, "
            f"active_along={l_h1['active_wrong_along_matched_gap']['median']:+.4f}, "
            f"word_cond_extra={wc_h1['observed']:+.4f} (p={wc_h1['p_greater']:.4f}), "
            f"closure_own_sep={s_h1['closure_of_own_separation']['median']:+.4f}, "
            f"right_step_rms={s_h1['right:step_rms_move_over_turn']['median']:.5f}."
        )
    else:
        reason = ' (--skip-eval)' if skip_eval else ''
        parts.append(f'Identical-tokens evaluation: not evaluated{reason}.')

    mode_desc = f'objective_mode={obj_mode}'
    if obj_mode == 'localized':
        mode_desc += (
            f', localized_stay_terms={stay_terms}, localized_unshrunk_donor={unshrunk}, '
            f'localized_live_differential={live_diff}'
        )
        if unshrunk:
            mode_desc += ' [achieved localized donor fit, not a whole-trace ceiling]'
    elif obj_mode == 'unified_revision':
        mode_desc += f', localized_unshrunk_donor={unshrunk}'
    if is_iter_loc:
        mode_desc += (
            f', iterative step_scale={edit_doc["step_scale"]}, '
            f'stop_signal={edit_doc.get("stop_signal_name", CANONICAL_TRACE_STOP_SIGNAL)}'
        )
    else:
        mode_desc += f', single-pass step_scale={edit_doc["step_scale"]}'

    if ident_doc is not None:
        eval_desc = 'evaluated 100% on identical tokens across Half 0 and strictly unseen Half 1.'
    else:
        eval_desc = '(identical-tokens evaluation: not evaluated).'

    what_this_changes = (
        f'Declared native BF16 70-matrix path-order execution of zero-token, zero-DTW '
        f'per-matrix Input->Output influence ({mode_desc}) on Half 0 {eval_desc}'
    )
    return ' '.join(parts), what_this_changes


def _collect_unseen_half1_failures(
    rule: dict,
    ident_doc: dict,
    *,
    is_iter_loc: bool,
    cohort_rel: str | None,
) -> list[str]:
    """Collect purely computational unseen Half-1 failure lines from `ident_doc`."""
    failures: list[str] = []
    pm_1_69 = ident_doc['per_matrix'][1:]
    neg_act = [
        f"{r['matrix']}({r['half1']['localized']['active_wrong_sq_err_closed_pct']:+.2f}%)"
        for r in pm_1_69
        if r['half1']['localized']['active_wrong_sq_err_closed_pct'] < 0.0
    ]
    if neg_act:
        failures.append(
            f"Unseen Half-1 active_wrong_sq_err_closed_pct < 0 ({len(neg_act)}/69 matrices): {', '.join(neg_act)}"
        )
    gain_2x = [r for r in pm_1_69 if r['gain_gap_over_chance'] > 2.0]
    neg_gain = [
        f"{r['matrix']}({r['half1']['wrong']['gain_move'] / r['gain_gap']:+.3f})"
        for r in gain_2x
        if (r['half1']['wrong']['gain_move'] / r['gain_gap']) < 0.0
    ]
    s_h1 = ident_doc['summary_matrices_1_69']['half1']
    l_h1 = ident_doc['localized_step_summary_matrices_1_69']['half1']
    wc_h1 = ident_doc['word_conditioned_test']['half1']
    failures.append(
        f"Gain movement where gain_gap_over_chance > 2 ({len(gain_2x)} matrices): "
        f"unseen wrong gain_along median={s_h1['wrong:gain_along_where_gap_over_2x_chance']['median']:+.6f}, "
        f"right gain_along median={s_h1['right:gain_along_where_gap_over_2x_chance']['median']:+.6f}"
        + (f"; negative wrong gain_along ({len(neg_gain)}): {', '.join(neg_gain)}" if neg_gain else "; 0 negative")
    )
    is_old_cohort_single_loc = (
        rule.get('objective_mode') == 'localized'
        and (not is_iter_loc)
        and (not cohort_rel)
    )
    if is_old_cohort_single_loc:
        if (
            l_h1['active_wrong_sq_err_closed_pct']['median'] <= 1.5915776608255938
            or l_h1['active_wrong_along_matched_gap']['median'] <= 0.01584477537646023
        ):
            failures.append(
                f"Prediction P1 failed: active_wrong_sq_err_closed_pct.median={l_h1['active_wrong_sq_err_closed_pct']['median']} "
                f"or active_wrong_along_matched_gap.median={l_h1['active_wrong_along_matched_gap']['median']}"
            )
        if wc_h1['observed'] <= 0.0:
            failures.append(
                f"Prediction P4 failed: word_conditioned_test.half1 observed={wc_h1['observed']} (p_greater={wc_h1['p_greater']})"
            )
    elif rule.get('objective_mode') in core.LOCALIZED_COHORT_MODES:
        if (
            l_h1['active_wrong_sq_err_closed_pct']['median'] <= 0.0
            or l_h1['active_wrong_along_matched_gap']['median'] <= 0.0
        ):
            failures.append(
                f"Unseen Half-1 localized closure non-positive: "
                f"sq_err_closed_pct={l_h1['active_wrong_sq_err_closed_pct']['median']}, "
                f"along={l_h1['active_wrong_along_matched_gap']['median']}"
            )
        if wc_h1['observed'] <= 0.0:
            failures.append(
                f"Word-conditioned unseen half1 test non-positive: observed={wc_h1['observed']} (p_greater={wc_h1['p_greater']})"
            )
        r_med = s_h1['right:step_rms_move_over_turn']['median']
        a_med = l_h1['active_wrong_step_rms_move_over_turn']['median']
        if not (r_med < a_med):
            failures.append(
                f"Unseen Half-1 right_step_rms ({r_med}) >= active_wrong_step_rms ({a_med})"
            )
    return failures


def run_experiment(
    run_dir: Path,
    *,
    state_socket: str | None = None,
    skip_eval: bool = False,
) -> dict:
    run = run_dir.resolve()
    if not run.is_relative_to(ROUND_TWO_RUNS):
        raise ValueError('Declared run must live inside studies/04-round-2-overlap/runs/')
    declaration = check_native_run(run, run / 'declaration.json')
    if declaration.get('operation') != OPERATION:
        raise ValueError(f'Expected operation={OPERATION!r}, got {declaration.get("operation")!r}')
    if declaration.get('whole_build_review', {}).get('accepted') is not True:
        raise ValueError('Independent whole-build review must be accepted before execution')

    rule = declaration.get('rule') or {}
    if rule.get('identical_tokens_evaluation') is False:
        raise ValueError('Active runner enforces 100% identical-token computation-only evaluation (identical_tokens_evaluation cannot be False)')
    builder_mode = _select_builder_mode(declaration)
    is_iter_loc = (builder_mode == 'iterative_localized')

    # Refuse silent restart over an already-started run folder (TRACING.md:133)
    existing = [
        p for p in (
            run / 'observability' / 'events.jsonl',
            run / 'build.jsonl',
            run / 'edit.json',
            run / 'result.json',
            run / 'model' / f'{run.name}.partial',
            run / 'model' / f'{run.name}.gguf',
            run / 'baseline' / 'index.json',
            run / 'baseline-bg' / 'index.json',
            run / 'identical-tokens',
            *sorted(run.glob('pass-*')),
        ) if p.exists()
    ]
    if existing:
        names = ', '.join(str(p.relative_to(run)) for p in existing)
        raise ValueError(f'Refusing silent restart over existing run artifacts ({names}); declare a fresh run folder')

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def _handle_sigterm(_signum, _frame):
        raise KeyboardInterrupt('SIGTERM received')

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    target_source_sha = digest(ROOT / declaration['target_source'])
    # Bind the actual active cohort/reference digest on the Recorder when using a custom cohort (e.g. Clean-60-v2)
    cohort_rel = rule.get('cohort_source')
    tokens_rel = rule.get('cohort_tokens_source')
    cohort_sha = digest(ROOT / str(cohort_rel)) if cohort_rel else None
    cohort_tokens_sha = digest(ROOT / str(tokens_rel)) if tokens_rel else None
    active_reference_sha = cohort_tokens_sha or target_source_sha

    rec_attrs = dict(
        project='weight-patterns',
        folder=run.name,
        operation=OPERATION,
        declaration_sha256=digest(run / 'declaration.json'),
        original_model_sha256=declaration['model_sha256'],
        reference_sha256=active_reference_sha,
        target_source_sha256=target_source_sha,
    )
    if cohort_sha is not None:
        rec_attrs['cohort_source_sha256'] = cohort_sha
    if cohort_tokens_sha is not None:
        rec_attrs['cohort_tokens_source_sha256'] = cohort_tokens_sha

    recorder = Recorder(run / 'observability' / 'events.jsonl', attributes=rec_attrs)
    state_client = TrainingStateClient(run_name=run.name, endpoint=state_socket)
    status = 'FINISHED'
    try:
        # Every run traces its solver and evaluation boundaries by default (`IO_INFLUENCE_TARGETS`);
        # this module is passed by object because under `python -m` it is `__main__`.
        own_module = sys.modules[__name__]
        with instrument(recorder, IO_INFLUENCE_TARGETS,
                        modules={'io_influence_path': core, 'io_influence_experiment': own_module}), \
                recorder.span('research.invocation', attributes={'input.run': run.name, 'input.builder_mode': builder_mode}):
            if is_iter_loc:
                model_path, baseline_sha = build_iterative_localized_passes(
                    run, declaration, recorder, state_client=state_client,
                )
            else:
                model_path, baseline_sha = build_pass(
                    run, declaration, recorder, state_client=state_client,
                )
            edit_doc = json.loads((run / 'edit.json').read_text())
            ident_doc = None
            eval_step = int(edit_doc.get('passes_executed', 1)) * 70 + 1 if is_iter_loc else 70

            if not skip_eval:
                if bool(rule.get('reuse_stock_half0_baseline', False)):
                    ref_rel = rule.get(
                        'stock_half0_reference_baseline',
                        None if cohort_rel else 'studies/04-round-2-overlap/runs/io-influence-path-iter1/baseline',
                    )
                    orig_h0_dir = (ROOT / str(ref_rel)).resolve()
                else:
                    orig_h0_dir = run / 'baseline'
                with recorder.context(model_sha256=edit_doc['model_sha256'], baseline_index_sha256=baseline_sha):
                    ident_doc = evaluate_identical_tokens(
                        run, model_path, orig_h0_dir, declaration, recorder, eval_step=eval_step,
                    )

            failures_only: list[str] = []
            if is_iter_loc:
                if not edit_doc.get('improved_over_original_wrong_trace', False):
                    failures_only.append(
                        f"Wrong answer computational trace did not move closer to the spotless correct answer trace "
                        f"({edit_doc.get('best_distance_to_correct_answer_trace')} vs original "
                        f"{edit_doc.get('stock_distance_to_correct_answer_trace')})"
                    )
                best_ph = next(
                    (ph for ph in edit_doc.get('pass_history', []) if ph.get('pass_idx') == edit_doc.get('best_pass')),
                    None,
                )
                selected_sig = (
                    best_ph.get('stop_signal')
                    if (best_ph is not None and isinstance(best_ph.get('stop_signal'), dict))
                    else (edit_doc.get('final_stop_signal') or {})
                )
                selected_closer = (
                    bool(best_ph.get('wrong_trace_is_closer_to_correct_than_wrong', False))
                    if best_ph is not None
                    else bool(selected_sig.get('wrong_trace_is_closer_to_correct_than_wrong', False))
                )
                if (best_ph is not None or selected_sig) and not selected_closer:
                    sel_d_corr = (
                        best_ph.get('mean_distance_to_correct_answer_trace')
                        if best_ph is not None
                        else selected_sig.get('distance_to_correct_answer_trace')
                    )
                    sel_d_wrong = (
                        best_ph.get('mean_distance_to_original_wrong_trace')
                        if best_ph is not None
                        else selected_sig.get('distance_to_original_wrong_trace')
                    )
                    failures_only.append(
                        f"Selected step {edit_doc.get('best_pass')} (stopped: {edit_doc.get('stop_reason')}) "
                        f"did not cross closer to the correct answer trace than to the original wrong trace "
                        f"(distance_to_correct={sel_d_corr} vs distance_to_original_wrong={sel_d_wrong})"
                    )
                if best_ph is not None:
                    if best_ph.get('control_0a_max_abs_turn') != 0.0 or best_ph.get('control_0a_max_abs_gain') != 0.0:
                        failures_only.append(
                            f"Selected pass {edit_doc.get('best_pass')} Control C1 failed at 0a: "
                            f"{best_ph.get('control_0a_max_abs_turn')}, {best_ph.get('control_0a_max_abs_gain')}"
                        )
                    if edit_doc.get('background_anchor_members'):
                        failures_only.append(
                            f"Selected pass {edit_doc.get('best_pass')} Half-0 ordinary background anchor diagnostic: "
                            f"bg_step_rms={best_ph.get('median_bg_step_rms', 0.0):.5f}, "
                            f"j_stay_bg={best_ph.get('j_stay_bg', 0.0):.5f}"
                        )
            rejected_mats = [r['matrix'] for r in edit_doc['matrices'] if not r['written']]
            if rejected_mats:
                failures_only.append(f"Rejected by BF16 gate ({len(rejected_mats)} matrices): {', '.join(rejected_mats)}")
            high_drift = [f"{r['matrix']}({r['pre_corr_drift_rms']:.4f})" for r in edit_doc['matrices'] if r['pre_corr_drift_rms'] > 0.02]
            if high_drift:
                failures_only.append(f"Pre-edit Half-0 correct turn drift > 0.02 ({len(high_drift)} matrices): {', '.join(high_drift)}")

            if ident_doc is None:
                failures_only.append('Identical-tokens evaluation skipped (--skip-eval): unseen Half 1 not evaluated')
            else:
                failures_only.extend(
                    _collect_unseen_half1_failures(
                        rule, ident_doc, is_iter_loc=is_iter_loc, cohort_rel=cohort_rel,
                    )
                )

            pred_vs_res, what_changes = _build_result_prose(
                edit_doc=edit_doc,
                ident_doc=ident_doc,
                declaration=declaration,
                builder_mode=builder_mode,
                skip_eval=skip_eval,
            )

            result = dict(
                format='io-influence-path-result/2' if is_iter_loc else 'io-influence-path-result/1',
                completed_at=now_ct(),
                run=run.name,
                builder_mode=builder_mode,
                objective_mode=rule.get('objective_mode', 'independent'),
                localized_stay_terms=bool(rule.get('localized_stay_terms', True)),
                localized_unshrunk_donor=bool(rule.get('localized_unshrunk_donor', False)),
                localized_live_differential=bool(rule.get('localized_live_differential', False)),
                cohort_source=cohort_rel,
                cohort_source_sha256=cohort_sha,
                cohort_tokens_source_sha256=cohort_tokens_sha,
                evaluation_status='evaluated_identical_tokens' if ident_doc is not None else 'not_evaluated',
                model_sha256=edit_doc['model_sha256'],
                baseline_index_sha256=baseline_sha,
                baseline_files_digest_sha256=edit_doc.get('baseline_files_digest_sha256'),
                reused_baseline_content_integrity=edit_doc.get('reused_baseline_content_integrity'),
                matrices_written=edit_doc['matrices_written'],
                matrices_declared=edit_doc['matrices_declared'], solver=core.SOLVER,
                total_changed_values=edit_doc['total_changed_values'],
                iterative_summary=(
                    dict(
                        stopping_mode=edit_doc.get('stopping_mode', CANONICAL_TRACE_STOP_SIGNAL),
                        stop_signal_name=edit_doc.get('stop_signal_name', CANONICAL_TRACE_STOP_SIGNAL),
                        step_scale=edit_doc['step_scale'],
                        passes_executed=edit_doc['passes_executed'],
                        best_pass=edit_doc['best_pass'],
                        stop_reason=edit_doc['stop_reason'],
                        improved_over_original_wrong_trace=edit_doc.get(
                            'improved_over_original_wrong_trace',
                            edit_doc.get('improved_over_stock_j_loc', False),
                        ),
                        stock_distance_to_correct_answer_trace=edit_doc.get('stock_distance_to_correct_answer_trace'),
                        best_distance_to_correct_answer_trace=edit_doc.get('best_distance_to_correct_answer_trace'),
                        final_stop_signal=edit_doc.get('final_stop_signal'),
                        improved_over_stock_j_loc=edit_doc['improved_over_stock_j_loc'],
                        stock_j_loc=edit_doc['stock_j_loc'],
                        best_j_loc=edit_doc['best_j_loc'],
                        background_anchor_members=edit_doc.get('background_anchor_members', []),
                        pass_history=edit_doc['pass_history'],
                    ) if is_iter_loc else None
                ),
                identical_tokens_evaluation=(
                    dict(
                        control_0a=ident_doc['control_0a'],
                        control_half0_reproduces_iter1_baseline=ident_doc['control_half0_reproduces_iter1_baseline'],
                        reused_baseline_content_integrity=ident_doc['reused_baseline_content_integrity'],
                        word_conditioned_test=ident_doc['word_conditioned_test'],
                        summary_matrices_1_69=ident_doc['summary_matrices_1_69'],
                        localized_step_summary_matrices_1_69=ident_doc['localized_step_summary_matrices_1_69'],
                    ) if ident_doc else None
                ),
                prediction_vs_result=pred_vs_res,
                failures_only=failures_only,
                what_this_changes=what_changes,
            )
            save(run / 'result.json', result)
            return result
    except KeyboardInterrupt as exc:
        status = 'KILLED'
        if state_client.state not in ('FINISHED', 'FAILED'):
            state_client.post('training_failed', dict(error=f'KILLED: {exc}'))
        raise
    except BaseException as exc:
        status = 'FAILED'
        if state_client.state not in ('FINISHED', 'FAILED'):
            state_client.post('training_failed', dict(error=f'{type(exc).__name__}: {exc}'))
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        state_client.close()
        recorder.close(status=status)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument(
        '--state-socket',
        type=str,
        default=None,
        help='Optional socket endpoint (unix:///path.sock or tcp://127.0.0.1:8794) for standalone trace representation server',
    )
    parser.add_argument('--skip-eval', action='store_true')
    args = parser.parse_args()
    endpoint = args.state_socket or os.environ.get('WP_TRACE_SOCKET')
    res = run_experiment(args.run, state_socket=endpoint, skip_eval=args.skip_eval)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == '__main__':
    main()
