"""Export all recorded residual turns while retaining native matrix-input provenance.

Goal: let overlap analysis follow every actual recorded residual merge at every
natural prediction. Missing inputs or disconnected source names must fail, and
the native stream remains the authority for projection inputs and components.
"""
import argparse
import json
import math
from pathlib import Path
import re

import numpy as np

from pipeline.native_records.run_declaration import check_native_run, digest


class StreamRows:
    """Index native rows by recorded token position without copying the tensor file."""

    def __init__(self, source, positions):
        self.source = Path(source)
        self.data = np.memmap(self.source/'stream.f32', dtype='<f4', mode='r')
        self.rows = {}
        self.metadata = {}
        self._label_records = {}
        wanted = set(positions)
        with (self.source/'stream.jsonl').open() as records:
            for line in records:
                r = json.loads(line)
                shape, axis = tuple(r['shape']), r['token_axis']
                offset, count = r['offset_bytes'], r['values']
                if (axis < 0 or axis >= len(shape) or len(r['positions']) != shape[axis]
                        or math.prod(shape) != count or offset % 4
                        or offset < 0 or offset//4 + count > self.data.size):
                    raise ValueError('Invalid or truncated native stream tensor')
                # Prefill microbatches without requested logits legitimately
                # expose an empty result_norm. They supply no token rows.
                if count == 0:
                    continue
                label = r['label']
                width = count // shape[axis]
                old = self.metadata.setdefault(label, dict(width=width,
                    native_type=r['native_type'], operation=r['operation']))
                if old['width'] != width or old['native_type'] != r['native_type']:
                    raise ValueError(f'Changed native shape/type for {label}')
                offset_f4 = offset // 4
                rec_rows = []
                rec_positions = []
                block_u4 = None
                for row, position in enumerate(r['positions']):
                    if position not in wanted:
                        continue
                    entry = (offset_f4, count, shape, axis, row, r['operation'], r['source_names'])
                    key = (label, position)
                    if key in self.rows:
                        if block_u4 is None:
                            block_u4 = self._record_block_u4(offset_f4, count, shape, axis)
                        if not np.array_equal(self._values_u4(self.rows[key]), block_u4[row]):
                            raise ValueError(f'Conflicting native rows: {key}')
                        self.rows[key] = entry
                    else:
                        self.rows[key] = entry
                        rec_rows.append(row)
                        rec_positions.append(position)
                if rec_rows:
                    self._label_records.setdefault(label, []).append(
                        (offset_f4, count, shape, axis, rec_rows, rec_positions)
                    )

    def _record_block_u4(self, offset, count, shape, axis):
        width = count // shape[axis]
        raw_u4 = self.data[offset:offset+count].view('<u4')
        return np.moveaxis(raw_u4.reshape(shape, order='F'), axis, -1).reshape(width, shape[axis], order='F').T

    def _values_u4(self, entry):
        offset, count, shape, axis, row = entry[:5]
        tensor_u4 = self.data[offset:offset+count].view('<u4').reshape(shape, order='F')
        slicer = [slice(None)] * len(shape)
        slicer[axis] = row
        return tensor_u4[tuple(slicer)].ravel(order='F')

    def _values(self, entry):
        return np.array(self._values_u4(entry), copy=True).view('<f4')

    def values(self, label, position):
        try:
            return self._values(self.rows[label, position])
        except KeyError as error:
            raise ValueError(f'Missing native row {label} at {position}') from error

    def copy_positions_into(self, label, positions, out, dst_indices):
        """Copy bit-identical raw uint32 rows for `label` at `positions` into `out[dst_indices]`.

        Reads each matching native record once as a block view and copies maximal contiguous
        runs directly into the preallocated C-order output buffer without per-row `np.take`
        or intermediate stacks. Preserves signed zeros, subnormals, infinities, and NaN payloads.
        """
        if len(positions) != len(dst_indices):
            raise ValueError('positions and dst_indices must have the same length')
        if not positions:
            return
        if label not in self.metadata:
            raise ValueError(f'Missing native row {label} at {positions[0]}')
        width = int(self.metadata[label]['width'])
        if out.dtype != np.dtype('<f4') or out.ndim != 2 or out.shape[1] != width:
            raise ValueError(f'Invalid output buffer for {label}: shape={out.shape} dtype={out.dtype} expected=(*, {width}) <f4')
        n_out = out.shape[0]
        pos_to_dsts = {}
        for pos, dst in zip(positions, dst_indices):
            if dst < 0 or dst >= n_out:
                raise ValueError(f'Destination row {dst} out of bounds for output buffer with {n_out} rows')
            if (label, pos) not in self.rows:
                raise ValueError(f'Missing native row {label} at {pos}')
            pos_to_dsts.setdefault(pos, []).append(dst)
        out_u4 = out.view('<u4')
        for offset, count, shape, axis, rec_rows, rec_positions in self._label_records.get(label, ()):
            pairs = []
            for src_row, pos in zip(rec_rows, rec_positions):
                dsts = pos_to_dsts.get(pos)
                if dsts is not None:
                    for dst_row in dsts:
                        pairs.append((src_row, dst_row))
            if not pairs:
                continue
            block_u4 = self._record_block_u4(offset, count, shape, axis)
            # Emit maximal contiguous runs where both src and dst increment by +1;
            # fall back to indexed scatter for scattered/shuffled singletons.
            scatter_src = []
            scatter_dst = []
            i = 0
            n_pairs = len(pairs)
            while i < n_pairs:
                s0, d0 = pairs[i]
                j = i + 1
                while j < n_pairs and pairs[j][0] == s0 + (j - i) and pairs[j][1] == d0 + (j - i):
                    j += 1
                run_len = j - i
                if run_len >= 2 or (run_len == 1 and n_pairs == 1):
                    out_u4[d0:d0 + run_len] = block_u4[s0:s0 + run_len]
                else:
                    scatter_src.append(s0)
                    scatter_dst.append(d0)
                i = j
            if scatter_src:
                out_u4[np.asarray(scatter_dst, dtype=np.intp)] = block_u4[np.asarray(scatter_src, dtype=np.intp)]

    def close(self):
        self.data._mmap.close()


def connections(stream):
    layers = sorted(int(m.group(1)) for label in stream.metadata
                    if (m := re.fullmatch(r'l_out-(\d+)', label)))
    if not layers or layers != list(range(layers[-1]+1)):
        raise ValueError('Missing contiguous layer exits in native stream')
    result = []
    for layer in layers:
        incoming = 'inp_scaled' if layer == 0 else f'l_out-{layer-1}'
        specs = [
            ('attention', incoming, f'attn_post_norm-{layer}', f'attn_out-{layer}'),
            ('feedforward', f'attn_out-{layer}', f'ffn_post_norm-{layer}', f'pe_in-{layer}'),
            ('per_layer_embedding', f'pe_in-{layer}', f'per_layer_embd_out-{layer}', f'pe_out-{layer}'),
        ]
        for kind, incoming, branch, merged in specs:
            for name in [incoming, branch, merged]:
                if name not in stream.metadata:
                    raise ValueError(f'Missing connected tensor {name}')
            result.append(dict(layer=layer, kind=kind, incoming=incoming,
                               branch=branch, merged=merged, layer_exit=f'l_out-{layer}'))
    return result


def export_case(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('Never overwrite an exported trace')
    result = json.loads((source/'result.json').read_text())
    steps = result['steps']
    positions = [r['input_position'] for r in steps]
    if not positions or len(set(positions)) != len(positions):
        raise ValueError('Natural decisions need distinct recorded input positions')
    stream = StreamRows(source, positions)
    try:
        path = connections(stream)
        width = stream.metadata[path[0]['incoming']]['width']
        shape = (len(positions), len(path), width)
        output.mkdir(parents=True)
        turns = np.lib.format.open_memmap(output/'turns.npy', mode='w+', dtype='f4', shape=shape)
        norms = np.lib.format.open_memmap(output/'norms.npy', mode='w+', dtype='f8', shape=shape[:2]+(2,))
        verified = 0
        for decision, position in enumerate(positions):
            for merge, edge in enumerate(path):
                x, branch, y = [stream.values(edge[key], position) for key in ['incoming', 'branch', 'merged']]
                record = stream.rows[edge['merged'], position]
                if record[5] != 'ADD' or sorted(record[6]) != sorted([edge['incoming'], edge['branch']]):
                    raise ValueError(f"Disconnected source names for {edge['merged']} at {position}")
                if x.size != width or branch.size != width or y.size != width:
                    raise ValueError('Residual width changed along the path')
                if not np.array_equal(np.add(x, branch).view('u4'), y.view('u4')):
                    raise ValueError(f"Native ADD does not reconstruct at {edge['merged']}, {position}")
                x, y = x.astype('f8'), y.astype('f8')
                nx, ny = np.linalg.norm(x), np.linalg.norm(y)
                if not (nx > 0 and ny > 0 and np.isfinite(nx+ny)):
                    raise ValueError('Undefined residual direction or size')
                turns[decision, merge] = y/ny - x/nx
                norms[decision, merge] = nx, ny
                verified += 1
        turns.flush()
        norms.flush()
        native_inputs = {label: meta for label, meta in stream.metadata.items()
                         if label.startswith(('attn_norm-', 'ffn_norm-', 'ffn_geglu-', 'kqv_out-'))}
        for label in native_inputs:
            if any((label, p) not in stream.rows for p in positions):
                raise ValueError(f'Missing matrix input {label}')
        exported = dict(case=result['id'], predictions=len(positions), input_positions=positions,
            shape=list(shape), connections=path, verified_add_rows=verified,
            native_inputs=native_inputs,
            definition='unit(merged) - unit(incoming), separately at every recorded merge and natural prediction; norms are native-vector L2 norms',
            retention='Reduced projection stream. Native matrix inputs remain in the source stream, not reconstructed from the turns.',
            source=str(source), source_result_sha256=digest(source/'result.json'),
            source_events_sha256=digest(source/'stream.jsonl'), source_values_sha256=digest(source/'stream.f32'),
            vector_sha256=digest(output/'turns.npy'), norms_sha256=digest(output/'norms.npy'))
        (output/'index.json').write_text(json.dumps(exported, indent=2)+'\n')
        return exported
    finally:
        stream.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--declaration', type=Path, required=True)
    args = parser.parse_args()
    check_native_run(args.output, args.declaration)
    record = export_case(args.source, args.output)
    print(json.dumps({key: record[key] for key in ['case', 'shape', 'verified_add_rows']}))
