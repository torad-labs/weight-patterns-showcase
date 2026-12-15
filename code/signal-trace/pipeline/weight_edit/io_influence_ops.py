"""Pure numerical, GGUF-loading, and residual-stream capture helpers for `io-influence-path`.

Extracted from `ladder.py` so the active computation-only path solver (`io_influence_path.py`)
and experiment runner (`io_influence_experiment.py`) have ZERO direct or transitive imports of
historical DTW (`complete_overlap` / `distance_path`), vocab decoding, or answer-text parsing.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
import torch

from pipeline.acquisition.export_stream_traces import StreamRows
from pipeline.native_records.native_trace import checkpoint_values
from pipeline.paths import ORIGINAL_MODEL, ROUND_TWO_RUNS
from pipeline.weight_edit.a2_pattern import KINDS

INPUTS = ROUND_TWO_RUNS / 'input-overlap' / 'inputs'
TENSORS = ROUND_TWO_RUNS / 'sent-overlap' / 'wrong-inputs' / 'tensors.json'
CORRESPONDENCE = ROUND_TWO_RUNS / 'trace-overlap-complete-registered'
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
EPS = float(torch.finfo(torch.float32).eps)


def matrices(layers) -> list[tuple[int, int, str]]:
    """The 70 matrices in path order: `(position, layer, kind)` (pure order helper, zero alignment imports)."""
    return [(2 * n + offset, layer, kind) for n, layer in enumerate(layers) for kind, (*_rest, offset) in KINDS.items()]


def labels_of(layer: int, kind: str) -> tuple[str, str]:
    """Return `(matrix_input_label, incoming_residual_label)` for `(layer, kind)`."""
    matrix_input, _, _, incoming, *_rest = KINDS[kind]
    state = ('inp_scaled' if layer == 0 else f'l_out-{layer - 1}') if incoming is None else f'{incoming}-{layer}'
    return f'{matrix_input}-{layer}', state


def passed(model: Path, run: Path, name: str, wanted: list[str], members: list[dict]) -> list[np.ndarray]:
    """Run identical-token native `observe-stream` projection capture for `members`.

    Returns each wanted stream tensor stacked over `[all answer steps..., all question positions...]`.
    """
    from pipeline.acquisition.run_a_observation import run as observe

    if not members:
        raise ValueError('passed requires at least one member')
    raw = run / 'passes' / name
    cases = run / 'passes' / f'{name}-cases.json'
    cases.parent.mkdir(parents=True, exist_ok=True)
    cases.write_text(json.dumps([
        dict(id=m['id'], tokens=m['tokens'] + m['recorded'][:-1], max_tokens=1, stream_labels='|'.join(wanted))
        for m in members
    ]))
    total_answer = sum(int(m['steps']) for m in members)
    total_question = sum(int(m['question']) for m in members)
    total_rows = total_answer + total_question
    unique_wanted = list(dict.fromkeys(wanted))
    outputs: dict[str, np.ndarray] = {}
    ans_cursor = 0
    q_cursor = total_answer
    try:
        observe(model, cases, raw, 0, 'conditional', 'capture', 'projection', run / 'declaration.json')
        for m in members:
            q_len = int(m['question'])
            s_len = int(m['steps'])
            count = q_len + s_len
            positions = list(range(count))
            dst_indices = list(range(q_cursor, q_cursor + q_len)) + list(range(ans_cursor, ans_cursor + s_len))
            stream = StreamRows(raw / m['id'], set(positions))
            try:
                for label in unique_wanted:
                    if label not in stream.metadata:
                        raise ValueError(f'Missing native row {label} at 0')
                    width = int(stream.metadata[label]['width'])
                    buf = outputs.get(label)
                    if buf is None:
                        buf = np.empty((total_rows, width), dtype='<f4', order='C')
                        outputs[label] = buf
                    elif buf.shape[1] != width:
                        raise ValueError(f'Changed native width for {label}: {width} != {buf.shape[1]}')
                    stream.copy_positions_into(label, positions, buf, dst_indices)
            finally:
                stream.close()
            shutil.rmtree(raw / m['id'])
            ans_cursor += s_len
            q_cursor += q_len
    finally:
        if cases.exists():
            cases.unlink()
    seen: set[str] = set()
    result: list[np.ndarray] = []
    for label in wanted:
        if label in seen:
            result.append(outputs[label].copy())
        else:
            seen.add(label)
            result.append(outputs[label])
    return result


def gram(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Compute `x.T @ diag(scale) @ x` in memory-bounded row blocks."""
    out = torch.zeros((x.shape[1], x.shape[1]), device=x.device)
    for start in range(0, x.shape[0], 8192):
        block = x[start:start + 8192]
        out += block.T @ (scale[start:start + 8192] * block)
    return out


def closed(basis: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], core: torch.Tensor, ridge: float) -> torch.Tensor:
    """Apply closed-form Kronecker inverse preconditioner `(values (x) out_values + ridge)^-1`."""
    values, vectors, out_values, out_vectors = basis
    return vectors @ (core / (values[:, None] * out_values[None, :] + ridge)) @ out_vectors.T


def closed_with_denom(
    basis: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    core: torch.Tensor,
    denom: torch.Tensor,
) -> torch.Tensor:
    """Apply closed-form Kronecker inverse using a precomputed `(values (x) out_values + ridge)` denominator."""
    _, vectors, _, out_vectors = basis
    return vectors @ (core / denom) @ out_vectors.T


def matrix_in(model: Path, binding: dict) -> torch.Tensor:
    """Load matrix `binding` from GGUF `model` into float32 on `DEVICE`."""
    return torch.from_numpy(
        checkpoint_values(model, binding).reshape(binding['shape'][:2], order='F').astype('f4')
    ).to(DEVICE)


def weights_of(tensors: dict, layer: int, kind: str) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Load Stock `(binding, W, g)` for `(layer, kind)` from `ORIGINAL_MODEL`."""
    binding = tensors[f'blk.{layer}.{KINDS[kind][1]}.weight']
    g = torch.from_numpy(
        checkpoint_values(ORIGINAL_MODEL, tensors[f'blk.{layer}.{KINDS[kind][2]}.weight']).astype('f4').ravel()
    ).to(DEVICE)
    w = torch.from_numpy(
        checkpoint_values(ORIGINAL_MODEL, binding).reshape(binding['shape'][:2], order='F').astype('f4')
    ).to(DEVICE)
    return binding, w, g


def first_direction(raw: Path, exported: Path) -> None:
    """Save unit direction of the state before merge 0 (`start.npy`)."""
    index = json.loads((exported / 'index.json').read_text())
    stream = StreamRows(raw, index['input_positions'])
    rows = np.stack([stream.values(index['connections'][0]['incoming'], p) for p in index['input_positions']]).astype('f8')
    stream.close()
    np.save(exported / 'start.npy', (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype('f4'))
