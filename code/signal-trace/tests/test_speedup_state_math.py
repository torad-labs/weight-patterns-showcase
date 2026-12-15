"""Bit parity with serial arithmetic through the CPU update and trace paths."""
from contextlib import contextmanager
from dataclasses import astuple
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.autograd import forward_ad

from pipeline.weight_edit import (
    full_graph, full_parameters, full_state, native_key_anchor, native_key_driver,
    prechoice_trace_driver, prechoice_trace_objective, trace_response, turn_pair, vector_chance,
)
from pipeline.weight_edit.a2 import to_bf16
from pipeline.weight_edit import final_experiment as baseline
from tests.test_final_experiment import sample
from tests.test_full_graph import made


@contextmanager
def serial_torch():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def bits(value):
    return value.detach().cpu().contiguous().numpy().tobytes()


def serial_turn(a, y):
    a, y = a.double().cpu(), y.double().cpu()
    return y / torch.linalg.vector_norm(y, dim=-1, keepdim=True) - (
        a / torch.linalg.vector_norm(a, dim=-1, keepdim=True))


def serial_outside(delta, chance, mass):
    distance = torch.linalg.vector_norm(delta, dim=-1)
    radius = (2 * chance).sqrt()
    active = distance > radius
    denominator = torch.where(distance > 0, distance, torch.ones_like(distance))
    shrink = torch.where(active, 1 - radius / denominator, torch.zeros_like(distance))
    shrink = torch.where(chance == 0, torch.ones_like(shrink), shrink)
    return delta * shrink[:, None] * mass.sqrt()[:, None], active


class StateMathParity(unittest.TestCase):
    def test_tiled_accumulation_keeps_native_remainder_displacement_and_receipt_bits(self):
        rng = np.random.default_rng(71)
        n = 1_048_576 + 31
        for kind in ('bf16', 'f32'):
            with self.subTest(kind=kind):
                base = rng.normal(size=n).astype('<f4')
                if kind == 'bf16':
                    base = full_state.decode(to_bf16(base).tobytes(), kind)
                rem = rng.normal(scale=2**-20, size=n).astype('<f4')
                delta = rng.normal(scale=2**-9, size=n).astype('<f4')
                edge = slice(1_048_576 - 3, 1_048_576 + 3)
                base[edge] = [1., 1 + 2**-7, 0., -0., 0., -1.]
                rem[edge] = [0., 0., 2**-149, -2**-149, 0., 0.]
                delta[edge] = [2**-8, 2**-8, 0., 0., -0., 2**-29]
                expected = base.astype(np.float64) + rem
                expected += delta.astype(np.float64)
                wanted = expected.astype('<f4')
                native = to_bf16(wanted).tobytes() if kind == 'bf16' else wanted.tobytes()
                stored = full_state.decode(native, kind)
                residual = ((wanted if kind == 'bf16' else expected) - stored).astype('<f4')
                displacement = stored.astype(np.float64) - base
                receipt = {}
                raw, model, kept, dx, exact = full_state.accumulate(base, rem, delta, 1., kind, receipt=receipt)
                self.assertEqual(raw, native)
                for actual, wanted in [(model, stored), (kept, residual), (dx, displacement),
                                       (dx.astype('<f4'), displacement.astype('<f4'))]:
                    self.assertEqual(actual.tobytes(), wanted.tobytes())
                self.assertEqual(exact, np.array_equal(displacement.astype('<f4'), displacement))
                self.assertEqual(receipt, dict(
                    requested_nonzero_entries=np.count_nonzero(expected != base),
                    fresh_direction_nonzero_entries=np.count_nonzero(delta),
                    remainder_before_squared=np.einsum('i,i->', rem, rem, dtype=np.float64)))
        delta[-1] = np.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            full_state.accumulate(base, rem, delta, 1., 'f32')

    def test_retained_sparse_and_dense_chunks_install_bitwise_without_resyncing_unchanged(self):
        specs = (full_state.TensorSpec('norm', (4,), 'f32', 0),
                 full_state.TensorSpec('table', (3, 2), 'bf16', 16, sparse_rows=True))
        original = np.ones(4, '<f4').tobytes() + to_bf16(np.ones(6, '<f4')).tobytes()
        selections = {'norm': None, 'table': (0, 2)}
        directions = {'norm': np.array([2**-28, -2**-28, .25, .5], '<f4'),
                      'table': np.array([[2**-20, -2**-20], [.125, -.125]], '<f4')}
        snapshots = []
        with tempfile.TemporaryDirectory() as temp:
            for fast in (False, True):
                path = Path(temp) / f'state-{fast}.json'
                with tempfile.TemporaryFile() as model:
                    model.write(original)
                    model.flush()
                    fd = model.fileno()
                    state = full_state.FullState(fd, specs, model_identity=0, base_identity='fixture',
                                                 chunk_elements=2, journal=path)
                    syncs = []
                    def sync(name, start, values):
                        syncs.append((name, start, values.tobytes()))
                    begin = dict(expected_identity=0, next_identity=1, sync=sync)
                    with patch.object(state, '_persist', wraps=state._persist) as persist:
                        if fast:
                            with state.retain_preview(directory=temp) as saved:
                                for name, direction in directions.items():
                                    list(state.preview(name, direction, 1., rows=selections[name], retained=saved))
                                self.assertEqual(os.pread(fd, len(original), 0), original)
                                state.begin(selections, **begin, sync_unchanged=False)
                                state.install_previewed(saved)
                                self.assertEqual(json.loads(path.read_text())['status'], 'installing')
                        else:
                            state.begin(selections, **begin)
                            for name, direction in directions.items():
                                for chunk in state.preview(name, direction, 1., rows=selections[name]):
                                    state.install(chunk)
                        receipt = state.finish()
                        self.assertEqual(persist.call_count, 2)
                    snapshots.append((os.pread(fd, len(original), 0), receipt,
                                      [state.remainder(name, rows).tobytes() for name, rows in selections.items()]))
                    if fast:
                        self.assertEqual([(n, start) for n, start, _ in syncs], [('norm', 2), ('table', 4)])
            self.assertEqual(*snapshots)

    def test_retained_changed_chunk_refuses_stale_source_and_persists_partial_receipt(self):
        with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryFile() as model:
            os.pwrite(model.fileno(), np.ones(2, '<f4').tobytes(), 0)
            path = Path(temp) / 'state.json'
            state = full_state.FullState(model.fileno(), [full_state.TensorSpec('x', (2,), 'f32', 0)],
                                         model_identity=0, base_identity=0, chunk_elements=1, journal=path)
            with state.retain_preview(directory=temp) as saved:
                list(state.preview('x', np.ones(2, '<f4'), 1., retained=saved))
                state.begin({'x': None}, expected_identity=0, next_identity=1, sync=lambda *args: None,
                            sync_unchanged=False)
                os.pwrite(model.fileno(), np.array([4.], '<f4').tobytes(), 4)
                with self.assertRaisesRegex(ValueError, 'source span changed'):
                    state.install_previewed(saved)
            result = json.loads(path.read_text())
            self.assertEqual(result['status'], 'incomplete')
            self.assertEqual(result['model_identity'], 0)
            self.assertEqual(result['transition']['committed']['x']['chunks'], 1)
            self.assertEqual(os.pread(model.fileno(), 8, 0), np.array([2., 4.], '<f4').tobytes())
            intents = path.with_name(path.name + '.native-writes.jsonl').read_text().splitlines()
            self.assertEqual([json.loads(line) for line in intents],
                             [dict(iteration=1, name='x', start=0, end=1)])

    def test_clean_finish_removes_native_write_intents_but_abort_preserves_them(self):
        with tempfile.TemporaryDirectory() as temp:
            for finish in (True, False):
                with self.subTest(finish=finish), tempfile.TemporaryFile() as model:
                    journal = Path(temp) / f'state-{finish}.json'
                    intent = journal.with_name(journal.name + '.native-writes.jsonl')
                    os.pwrite(model.fileno(), np.ones(1, '<f4').tobytes(), 0)
                    state = full_state.FullState(model.fileno(), [full_state.TensorSpec('x', (1,), 'f32', 0)],
                                                 model_identity=0, base_identity=0, chunk_elements=1, journal=journal)
                    state.begin({'x': None}, expected_identity=0, next_identity=1, sync=lambda *args: None)
                    [chunk] = state.preview('x', np.ones(1, '<f4'), 1.)
                    state.install(chunk)
                    self.assertEqual(json.loads(intent.read_text()), dict(iteration=1, name='x', start=0, end=1))
                    if finish:
                        state.finish()
                        self.assertEqual(json.loads(journal.read_text())['status'], 'complete')
                        self.assertFalse(intent.exists())
                        # No changed bytes in the next aborted step: no stale intent.
                        state.begin({'x': None}, expected_identity=1, next_identity=2, sync=lambda *args: None)
                        [chunk] = state.preview('x', np.zeros(1, '<f4'), 1.)
                        state.install(chunk)
                        state.abort()
                        self.assertFalse(intent.exists())
                    else:
                        state.abort()
                        self.assertEqual(json.loads(journal.read_text())['status'], 'incomplete')
                        self.assertEqual(json.loads(intent.read_text())['iteration'], 1)

    def test_legacy_remainder_import_invalidates_an_old_preview_at_the_same_native_identity(self):
        with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryFile() as model:
            root = Path(temp)
            os.pwrite(model.fileno(), to_bf16(np.ones(1, '<f4')).tobytes(), 0)
            spec = full_state.TensorSpec('x', (1,), 'bf16', 0)
            state = full_state.FullState(model.fileno(), [spec], model_identity=0, base_identity=0,
                                         chunk_elements=1)
            payload = np.array([2**-20], '<f4').tobytes()
            (root / 'legacy.f32').write_bytes(payload)
            legacy = dict(model_identity=0, update=0, weight_state='complete', pending_install=None,
                          inventory=[dict(name='x')], accumulator=dict(
                              format='bf16-fp32-remainder/1', file='legacy.f32',
                              bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
                              dtype='<f4', model_identity=0, iteration=0, complete=True,
                              layout=[dict(name='x', shape=[1], offset_bytes=0, bytes=len(payload))]))
            with state.retain_preview(directory=root) as saved:
                list(state.preview('x', np.zeros(1, '<f4'), 1., retained=saved))
                state.import_legacy_remainders(legacy, root)
                state.begin({'x': None}, expected_identity=0, next_identity=1, sync=lambda *args: None,
                            sync_unchanged=False)
                with self.assertRaisesRegex(ValueError, 'another source state'):
                    state.install_previewed(saved)
            self.assertEqual(state.remainder('x').tobytes(), payload)
            self.assertEqual(state.status, 'incomplete')

    def test_retained_preview_uses_no_temp_files_protects_readonly_remainders_and_rejects_tampered_patch(self):
        with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryFile() as model:
            scratch = Path(temp) / 'scratch'
            scratch.mkdir()
            original = to_bf16(np.array([1., 2., 3., 4.], '<f4')).tobytes()
            os.pwrite(model.fileno(), original, 0)
            spec = full_state.TensorSpec('x', (4,), 'bf16', 0)
            state = full_state.FullState(model.fileno(), [spec], model_identity=0, base_identity=0,
                                         chunk_elements=4)
            # Sparse changed patch (1 of 4 entries changes) and dense changed patch (all 4 change)
            for label, direction in (('sparse_patch', np.array([.25, 0., 0., 0.], '<f4')),
                                     ('dense_patch', np.array([.25, .25, .25, .25], '<f4'))):
                with self.subTest(label=label):
                    os.pwrite(model.fileno(), original, 0)
                    st = full_state.FullState(model.fileno(), [spec], model_identity=0, base_identity=0,
                                              chunk_elements=4)
                    with st.retain_preview(directory=scratch) as saved:
                        self.assertFalse(hasattr(saved, 'file'))
                        list(st.preview('x', direction, 1., retained=saved))
                        self.assertEqual(list(scratch.iterdir()), [])
                        self.assertFalse(saved.chunks[0].remainder.flags.writeable)
                        with self.assertRaises(ValueError):
                            saved.chunks[0].remainder[0] = .125
                        # Tamper with native patch bytes/values; endpoint_digest must reject it
                        if isinstance(saved.chunks[0].patch, tuple):
                            pos, vals = saved.chunks[0].patch
                            self.assertFalse(pos.flags.writeable)
                            self.assertFalse(vals.flags.writeable)
                            bad_vals = vals.copy()
                            bad_vals[0] ^= 1
                            saved.chunks[0].patch = (pos, bad_vals)
                        else:
                            bad = bytearray(saved.chunks[0].patch)
                            bad[0] ^= 1
                            saved.chunks[0].patch = bytes(bad)
                        st.begin({'x': None}, expected_identity=0, next_identity=1,
                                 sync=lambda *args: None, sync_unchanged=False)
                        with self.assertRaisesRegex(ValueError, 'endpoint differs'):
                            st.install_previewed(saved)
                        self.assertEqual(list(scratch.iterdir()), [])
                    self.assertEqual(os.pread(model.fileno(), len(original), 0), original)
                    self.assertEqual(st.status, 'incomplete')
            # Closed or already-consumed previews cannot be reused
            with state.retain_preview() as saved:
                list(state.preview('x', np.array([.25, 0., 0., 0.], '<f4'), 1., retained=saved))
                state.begin({'x': None}, expected_identity=0, next_identity=1,
                            sync=lambda *args: None, sync_unchanged=False)
                state.install_previewed(saved)
                state.finish()
                state.begin({'x': None}, expected_identity=1, next_identity=2,
                            sync=lambda *args: None, sync_unchanged=False)
                with self.assertRaisesRegex(ValueError, 'closed or already consumed'):
                    state.install_previewed(saved)
            self.assertEqual(state.status, 'incomplete')
            self.assertEqual(list(scratch.iterdir()), [])

    def test_retained_zero_direction_signed_zero_and_subnormal_remainders_match_unretained_bitwise(self):
        specs = (
            full_state.TensorSpec('dense_single', (4,), 'bf16', 0),
            full_state.TensorSpec('dense_multi', (4,), 'f32', 8),
            full_state.TensorSpec('dense_absent_zero', (4,), 'bf16', 24),
            full_state.TensorSpec('table', (3, 2), 'bf16', 32, sparse_rows=True),
        )
        original = (
            to_bf16(np.array([1., 0., -0., 2.], '<f4')).tobytes()
            + np.array([0., -0., 1., -1.], '<f4').tobytes()
            + to_bf16(np.array([1., 2., 3., 4.], '<f4')).tobytes()
            + to_bf16(np.array([1., 2., 0., -0., 3., 4.], '<f4')).tobytes()
        )
        selections = {'dense_single': None, 'dense_multi': None, 'dense_absent_zero': None, 'table': (0, 1, 2)}
        # Step 1 directions include subnormals, -0.0, +0.0 -> -0.0 transition, and zero-direction
        step1_dirs = {
            'dense_single': np.array([2**-20, -2**-149, 0., 0.], '<f4'),
            'dense_multi': np.array([-2**-149, 0., 2**-28, -2**-28], '<f4'),
            'dense_absent_zero': np.zeros(4, '<f4'),
            'table': np.array([[2**-20, 0.], [0., -2**-149], [0., 0.]], '<f4'),
        }
        # Step 2: zero direction over existing subnormal, -0.0, and normal remainders
        step2_dirs = {
            'dense_single': np.zeros(4, '<f4'),
            'dense_multi': np.zeros(4, '<f4'),
            'dense_absent_zero': np.zeros(4, '<f4'),
            'table': np.zeros((3, 2), '<f4'),
        }
        snapshots = []
        with tempfile.TemporaryDirectory() as temp:
            for retained_mode in (False, True):
                root = Path(temp) / f'mode-{retained_mode}'
                root.mkdir()
                scratch = root / 'scratch'
                scratch.mkdir()
                journal = root / 'working-state.json'
                with tempfile.TemporaryFile() as model:
                    model.write(original)
                    model.flush()
                    fd = model.fileno()
                    state = full_state.FullState(fd, specs, model_identity=0, base_identity='fixture',
                                                 chunk_elements=2, journal=journal)
                    # Seed an explicit -0.0 remainder in dense_single to verify +0.0+(-0.0)=+0.0 is NOT skipped
                    state.remainders['dense_single'] = np.array([0., -0., 2**-149, -2**-149], '<f4')
                    state.remainders['table'] = {0: np.array([2**-20, -0.], '<f4')}
                    receipts = []
                    for step_idx, dirs in enumerate((step1_dirs, step2_dirs), start=1):
                        if retained_mode:
                            with state.retain_preview(scratch) as saved:
                                for name, direction in dirs.items():
                                    list(state.preview(name, direction, 1., rows=selections[name], retained=saved))
                                self.assertEqual(list(scratch.iterdir()), [])
                                if step_idx == 1:
                                    # dense_absent_zero had no existing remainder and all-+0.0 result -> remainder=None
                                    absent_chunks = [c for c in saved.chunks if c.name == 'dense_absent_zero']
                                    self.assertTrue(all(c.remainder is None and c.remainder_mode == 'zero'
                                                        for c in absent_chunks))
                                    # dense_single[0:2] had -0.0 flipped to +0.0 -> must NOT be skipped
                                    ds_first = next(c for c in saved.chunks
                                                    if c.name == 'dense_single' and c.start == 0)
                                    self.assertIsNotNone(ds_first.remainder)
                                else:
                                    # Step 2: unchanged zero-direction chunks skip retaining a remainder array
                                    self.assertTrue(all(c.remainder is None and c.remainder_mode == 'unchanged'
                                                        for c in saved.chunks if c.name == 'dense_absent_zero'))
                                state.begin(selections, expected_identity=step_idx - 1, next_identity=step_idx,
                                            sync=lambda *args: None, sync_unchanged=False)
                                state.install_previewed(saved)
                                self.assertEqual(saved.chunks, [])
                                self.assertEqual(list(scratch.iterdir()), [])
                        else:
                            state.begin(selections, expected_identity=step_idx - 1, next_identity=step_idx,
                                        sync=lambda *args: None)
                            for name, direction in dirs.items():
                                for chunk in state.preview(name, direction, 1., rows=selections[name]):
                                    state.install(chunk)
                        receipts.append(state.finish())
                    ckpt = root / 'ckpt'
                    state.checkpoint(ckpt)
                    snapshots.append((
                        os.pread(fd, len(original), 0),
                        receipts,
                        journal.read_text(),
                        {name: state.remainder(name, rows).tobytes() for name, rows in selections.items()},
                        (ckpt / 'state.json').read_text(),
                        (ckpt / 'native.bin').read_bytes(),
                        (ckpt / 'remainder.f32').read_bytes(),
                    ))
            self.assertEqual(*snapshots)

    def test_retained_preview_releases_references_and_swaps_exclusive_dense_remainder_zero_copy(self):
        import weakref
        with tempfile.TemporaryFile() as model:
            original = to_bf16(np.ones(8, '<f4')).tobytes()
            os.pwrite(model.fileno(), original, 0)
            spec = full_state.TensorSpec('w', (2, 4), 'bf16', 0)
            state = full_state.FullState(model.fileno(), [spec], model_identity=0, base_identity=0,
                                         chunk_elements=8)
            old_rem = np.full((2, 4), 2**-20, dtype='<f4')
            old_freed = []
            weakref.finalize(old_rem, old_freed.append, True)
            state.remainders['w'] = old_rem
            del old_rem

            # 1. Exclusive full-tensor dense chunk is moved zero-copy into state.remainders
            with state.retain_preview() as saved:
                list(state.preview('w', np.full((2, 4), 2**-19, '<f4'), 1., retained=saved))
                rem_ptr = saved.chunks[0].remainder.__array_interface__['data'][0]
                state.begin({'w': None}, expected_identity=0, next_identity=1,
                            sync=lambda *args: None, sync_unchanged=False)
                state.install_previewed(saved)
                self.assertEqual(saved.chunks, [])
                state.finish()
            self.assertEqual(state.remainders['w'].shape, (2, 4))
            self.assertTrue(state.remainders['w'].flags.writeable)
            self.assertEqual(state.remainders['w'].__array_interface__['data'][0], rem_ptr)
            self.assertEqual(old_freed, [True])

            # 2. External Chunk reference prevents zero-copy aliasing (keeps caller's array read-only)
            with state.retain_preview() as saved:
                held_chunks = list(state.preview('w', np.full((2, 4), 2**-19, '<f4'), 1., retained=saved))
                held_ptr = held_chunks[0].remainder.__array_interface__['data'][0]
                state.begin({'w': None}, expected_identity=1, next_identity=2,
                            sync=lambda *args: None, sync_unchanged=False)
                state.install_previewed(saved)
                state.finish()
            self.assertFalse(held_chunks[0].remainder.flags.writeable)
            self.assertTrue(state.remainders['w'].flags.writeable)
            self.assertNotEqual(state.remainders['w'].__array_interface__['data'][0], held_ptr)
            del held_chunks

            # 3. Exiting without install_previewed clears chunks and releases retained remainder memory
            rem_freed = []
            with state.retain_preview() as saved:
                list(state.preview('w', np.full((2, 4), 2**-19, '<f4'), 1., retained=saved))
                weakref.finalize(saved.chunks[0].remainder, rem_freed.append, True)
            self.assertEqual(saved.chunks, [])
            self.assertEqual(rem_freed, [True])

    def test_retained_preview_reuses_paged_remainders_in_place_without_store_growth(self):
        from pipeline.weight_edit import group_disk_state, host_pages
        specs = (
            full_state.TensorSpec('dense_bf16', (2, 4), 'bf16', 0),
            full_state.TensorSpec('dense_f32', (2, 2), 'f32', 16),
            full_state.TensorSpec('table', (3, 2), 'bf16', 32, sparse_rows=True),
        )
        original = (
            to_bf16(np.array([1., 2., -1., 0.5, 1.5, -2., 0.25, 4.], '<f4')).tobytes()
            + np.array([1., -1., 0.5, 2.], '<f4').tobytes()
            + to_bf16(np.array([1., 2., 3., 4., 5., 6.], '<f4')).tobytes()
        )
        selections = {'dense_bf16': None, 'dense_f32': None, 'table': (0, 2)}
        step_directions = [
            {
                'dense_bf16': np.full((2, 4), 2**-18 * (step + 1), '<f4')
                              + np.array([[.25 if step == 1 else 0., 0., 0., 0.], [0., 0., 0., -.125]], '<f4'),
                'dense_f32': np.full((2, 2), 2**-27 * (step + 1), '<f4'),
                'table': np.array([[2**-19, -2**-19], [.125 * (step == 2), 0.]], '<f4'),
            }
            for step in range(3)
        ]
        snapshots = []
        with tempfile.TemporaryDirectory() as temp:
            for paged in (False, True):
                with tempfile.TemporaryFile() as model:
                    model.write(original)
                    model.flush()
                    fd = model.fileno()
                    state = full_state.FullState(fd, specs, model_identity=0, base_identity='fixture',
                                                 chunk_elements=8)
                    state.remainders['dense_bf16'] = np.full((2, 4), 2**-20, dtype='<f4')
                    state.remainders['dense_f32'] = np.full((2, 2), -2**-28, dtype='<f4')
                    store = None
                    try:
                        if paged:
                            store = host_pages.Store(Path(temp), 'paged-remainders')
                            group_disk_state.page_state(state, store)
                            initial_size = store.size
                            initial_addresses = len(store.addresses)
                            self.assertGreater(initial_size, 0)
                            self.assertEqual(initial_addresses, 2)
                            # Verify _owns_ram rejects reshaped mmap-backed Store arrays
                            self.assertFalse(full_state._owns_ram(state.remainders['dense_bf16']))
                            self.assertFalse(full_state._owns_ram(state.remainders['dense_f32']))
                        receipts = []
                        for step_idx, dirs in enumerate(step_directions, start=1):
                            if paged:
                                with state.retain_preview() as saved:
                                    for name, direction in dirs.items():
                                        list(state.preview(name, direction, 1., rows=selections[name],
                                                           retained=saved))
                                    state.begin(selections, expected_identity=step_idx - 1, next_identity=step_idx,
                                                sync=lambda *args: None, sync_unchanged=False)
                                    state.install_previewed(saved)
                                receipts.append(state.finish())
                                self.assertEqual(store.size, initial_size)
                                self.assertEqual(len(store.addresses), initial_addresses)
                            else:
                                state.begin(selections, expected_identity=step_idx - 1, next_identity=step_idx,
                                            sync=lambda *args: None)
                                for name, direction in dirs.items():
                                    for chunk in state.preview(name, direction, 1., rows=selections[name]):
                                        state.install(chunk)
                                receipts.append(state.finish())
                        snapshots.append((
                            os.pread(fd, len(original), 0),
                            receipts,
                            {name: state.remainder(name, rows).tobytes() for name, rows in selections.items()},
                        ))
                    finally:
                        if store is not None:
                            store.close()
        self.assertEqual(*snapshots)


class ResponseMathParity(unittest.TestCase):
    def test_checked_and_prevalidated_responses_skip_only_positive_zero_tangents(self):
        with serial_torch():
            weights = (torch.tensor([1., -2.]), torch.tensor([2., 3.]), torch.tensor([-1., 1.]))
            directions = (torch.zeros(2), torch.tensor([-.5, 0.]), torch.tensor([-0., 0.]))
            observed = []
            def residual(a, b, c):
                observed.append(tuple(forward_ad.unpack_dual(w).tangent is None for w in (a, b, c)))
                return a * b + c
            expected = trace_response.measure(residual, weights, directions)
            for finite in (True, False):
                actual = trace_response.measure(residual, weights, directions, verify_finite=finite,
                                                skip_zero_tangents=True)
                self.assertEqual(astuple(actual), astuple(expected))
                self.assertEqual(observed[-1], (True, False, False))
            bad = torch.zeros(1_048_576 + 3)
            bad[-1] = torch.inf
            with self.assertRaisesRegex(ValueError, 'finite'):
                trace_response.measure(lambda x: x[:1], [bad], [torch.zeros_like(bad)])
            with self.assertRaisesRegex(ValueError, 'finite'):
                trace_response.measure(lambda x: bad, [bad], [torch.zeros_like(bad)], verify_finite=False)
            # Omitting a tangent is not generally equivalent at a singular
            # derivative, even when all supplied operands are finite.
            with self.assertRaisesRegex(ValueError, 'finite'):
                trace_response.measure(lambda a, b: a.sqrt() + b,
                    [torch.zeros(1), torch.ones(1)], [torch.zeros(1), -torch.ones(1)])

    def test_parallel_row_turn_and_vector_excess_keep_primal_jvp_and_vjp_bits(self):
        with serial_torch():
            rng = torch.Generator().manual_seed(33)
            size = (129, 1536)
            a, y, da, dy = [torch.randn(size, generator=rng) for _ in range(4)]
            chance = torch.rand(size[0], generator=rng).double() / 3
            chance[::7] = 0.
            mass = torch.full_like(chance, 1. / size[0])
            fixed = serial_turn(a, y).roll(1, dims=0)
            def evaluate(x, z, parallel):
                if parallel:
                    [turn] = turn_pair.turns({'incoming': [x], 'merged': [z]}, expected_merges=1)
                    outside = vector_chance.outside(turn - fixed, chance, mass)
                    return turn, outside.residual, outside.outside
                turn = serial_turn(x, z)
                r, active = serial_outside(turn - fixed, chance, mass)
                return turn, r, active

            observed = []
            for parallel in (False, True):
                with forward_ad.dual_level():
                    duals = evaluate(forward_ad.make_dual(a, da), forward_ad.make_dual(y, dy), parallel)
                    output = [bits(p) for t in duals for p in forward_ad.unpack_dual(t) if p is not None]
                x, z = a.clone().requires_grad_(), y.clone().requires_grad_()
                _, r, _ = evaluate(x, z, parallel)
                self.assertEqual(torch.get_num_threads(), 1)
                loss = r.square().sum()
                output.extend(bits(t) for t in (loss, *torch.autograd.grad(loss, (x, z))))
                observed.append(output)
            self.assertEqual(*observed)


    def test_parallel_gradient_inventory_keeps_single_tensor_sums_and_fsum_exact(self):
        with serial_torch():
            rng = torch.Generator().manual_seed(44)
            controls = [torch.randn(257, 1536, generator=rng) * 2**-50 for _ in range(3)]
            for value in controls:
                value[0, :4] = torch.tensor([2**-149, -(2**-149), -0., 0.])
            weights = dict(zip(('x', 'y', 'z'), (torch.ones_like(c) for c in controls), strict=True))
            class Graph:
                w = weights
                leaves = tuple(weights)
                parameter_rows = {}

                def forward(self, _):
                    return tuple(self.w.values())

            def objective(current):
                return torch.stack([(w * c).sum() for w, c in zip(current, controls, strict=True)]).sum(), {}

            direction, _, norm, reports = full_graph._derivative(Graph(), (), objective)
            squares = []
            for name, control in zip(weights, controls, strict=True):
                expected = float(control.double().square().sum())
                self.assertEqual(bits(direction[name]), bits(-control), name)
                self.assertEqual(struct.pack('d', reports[name]['norm_squared']), struct.pack('d', expected))
                self.assertEqual(reports[name]['nonzero_entries'], int(control.count_nonzero()))
                squares.append(expected)
            self.assertEqual(struct.pack('d', norm), struct.pack('d', math.fsum(squares)))


class CpuTransferBackend:
    """Only the CUDA boundary is faked; copies and both AD modes use real CPU Torch."""
    device = torch.device('cuda:9')

    def __init__(self):
        self.operations = []
        self.on_copy_stream = False
        self.fail_copy = False
        self.copy_stream = SimpleNamespace(record_event=self.record_event)
        self.compute_stream = SimpleNamespace(wait_event=lambda event: self.operations.append(('wait', event)))

    def record_event(self):
        event = SimpleNamespace()
        event.synchronize = lambda: self.operations.append(('sync', event))
        self.operations.append(('event', event))
        return event

    @contextmanager
    def stream(self, stream):
        assert stream is self.copy_stream
        self.on_copy_stream = True
        try:
            yield
        finally:
            self.on_copy_stream = False

    @contextmanager
    def installed(self):
        real_to, real_empty = torch.Tensor.to, torch.empty

        def to(tensor, *args, **kwargs):
            if kwargs.get('device', args[0] if args else None) != self.device:
                return real_to(tensor, *args, **kwargs)
            asynchronous = kwargs.get('non_blocking', False)
            assert asynchronous == self.on_copy_stream
            self.operations.append(('copy', asynchronous))
            if asynchronous and self.fail_copy:
                raise RuntimeError('asynchronous copy failed')
            # CUDA .to allocates a fresh operand, even for a same-dtype input.
            return real_to(tensor, device='cpu', dtype=kwargs['dtype'], copy=True)

        def empty(*args, **kwargs):
            if kwargs.pop('pin_memory', False):
                self.operations.append(('pin', args[0], kwargs['dtype']))
            return real_empty(*args, **kwargs)

        def record_stream(tensor, stream):
            assert stream is self.compute_stream
            self.operations.append(('lifetime', tensor.data_ptr()))

        with (patch.object(torch.cuda, 'Stream', return_value=self.copy_stream),
              patch.object(torch.cuda, 'stream', self.stream),
              patch.object(torch.cuda, 'current_stream', return_value=self.compute_stream),
              patch.object(torch.Tensor, 'to', to),
              patch.object(torch.Tensor, 'record_stream', record_stream),
              patch.object(torch, 'empty', empty)):
            yield

    def model(self, weights, *, layers):
        # Exercise the real view and staged traversal without building Gemma.
        model = full_parameters.ParameterModel.__new__(full_parameters.ParameterModel)
        model.device, model.layers, model.weights = self.device, layers, weights
        model._view = full_parameters._DeviceWeights(model)
        model._layer_prefetch = full_parameters._LayerPrefetch(model)
        return model


class LayerPrefetchTests(unittest.TestCase):
    def test_every_layer_is_prefetched_once_with_correct_events_bits_and_buffer_reuse(self):
        backend = CpuTransferBackend()
        norm = lambda layer: f'blk.{layer}.attn_norm.weight'
        gate = lambda layer: f'blk.{layer}.ffn_gate.weight'
        leaf = torch.tensor([-0., .625, -.125, 2.], requires_grad=True)
        tangent = torch.tensor([0., -.125, 2**-149, -.5])
        strided = torch.arange(6, dtype=torch.float32).view(2, 3).T
        incompatible = torch.zeros_like(strided, memory_format=torch.contiguous_format)
        with backend.installed(), forward_ad.dual_level():
            weights = {norm(0): forward_ad.make_dual(leaf, tangent), gate(0): torch.ones(2),
                       norm(1): torch.tensor([.25]), gate(1): strided, 'blk.1.proj.weight': incompatible,
                       norm(2): torch.tensor([-.25, 1.]), gate(2): torch.tensor([-.125, 2.], dtype=torch.bfloat16),
                       norm(3): torch.tensor([-.5, .25, 1.]), 'output_norm.weight': torch.ones(1)}
            unpack = forward_ad.unpack_dual

            def with_strided_tangent(tensor):
                # make_dual normally fixes mismatched strides. Cover the
                # defensive noncontiguous-tangent path at the unpack boundary.
                return (tensor, strided) if tensor is incompatible else unpack(tensor)

            model = backend.model(weights, layers=4)
            prefetch = model._layer_prefetch
            key = ('attn_norm.weight', 'primal')
            with patch.object(forward_ad, 'unpack_dual', with_strided_tangent), model.staged_layers() as layers:
                self.assertEqual(set(prefetch.next), {norm(0), gate(0)})
                event0, bank0 = prefetch.events[0], prefetch.banks[0][key]
                self.assertEqual(backend.operations, [
                    ('pin', 4, torch.float32), ('copy', True),
                    ('pin', 4, torch.float32), ('copy', True),
                    ('pin', 2, torch.float32), ('copy', True), ('event', event0),
                ])
                self.assertEqual(next(layers), 0)
                event1, bank1 = prefetch.events[1], prefetch.banks[1][key]
                before = len(backend.operations)
                primal, dual = unpack(model.w[norm(0)])
                self.assertEqual(bits(primal), bits(leaf))
                self.assertEqual(bits(dual), bits(tangent))
                self.assertEqual(backend.operations[before:],
                                 [('wait', event0), ('lifetime', primal.data_ptr()), ('lifetime', dual.data_ptr())])
                before = len(backend.operations)
                repeated, repeated_dual = unpack(model.w[norm(0)])
                self.assertEqual(bits(repeated), bits(primal))
                self.assertEqual(bits(repeated_dual), bits(dual))
                self.assertEqual(backend.operations[before:], [('copy', False)])
                self.assertEqual(bits(model.w[gate(0)]), bits(weights[gate(0)]))
                before = len(backend.operations)
                self.assertEqual(next(layers), 1)
                self.assertEqual(backend.operations[before], ('sync', event0))
                self.assertIs(prefetch.banks[0][key], bank0)
                self.assertEqual(prefetch.banks[0][('ffn_gate.weight', 'primal')].dtype, torch.bfloat16)
                self.assertEqual(set(prefetch.ready), {norm(1)})
                for name in (gate(1), 'blk.1.proj.weight', 'output_norm.weight'):
                    before = len(backend.operations)
                    self.assertEqual(bits(model.w[name]), bits(weights[name]))
                    self.assertEqual(backend.operations[before:], [('copy', False)])
                before = len(backend.operations)
                self.assertEqual(bits(model.w[norm(1)]), bits(weights[norm(1)]))
                self.assertEqual(backend.operations[before], ('wait', event1))
                self.assertEqual(next(layers), 2)
                self.assertIsNot(prefetch.banks[1][key], bank1)
                self.assertEqual(bits(model.w[norm(2)]), bits(weights[norm(2)]))
                self.assertEqual(bits(model.w[gate(2)]), bits(weights[gate(2)].float()))
                self.assertEqual(next(layers), 3)
                self.assertEqual(bits(model.w[norm(3)]), bits(weights[norm(3)]))
                self.assertEqual(list(layers), [])
                self.assertEqual(bits(primal), bits(leaf))  # old device operand survived bank reuse
                [gradient] = torch.autograd.grad(primal.sum() + repeated.sum(), leaf)
                self.assertEqual(bits(gradient), bits(torch.full_like(leaf, 2.)))
            self.assertEqual((prefetch.ready, prefetch.next), ({}, {}))
            before = len(backend.operations)
            self.assertEqual(bits(model.w[gate(2)]), bits(weights[gate(2)].float()))
            self.assertEqual(backend.operations[before:], [('copy', False)])

    def test_replacing_candidate_mapping_discards_old_device_operands(self):
        backend = CpuTransferBackend()
        names = [f'blk.{i}.attn_norm.weight' for i in range(2)]
        source = {name: torch.tensor([float(i)]) for i, name in enumerate(names)}
        replacement = {name: value + 5 for name, value in source.items()}
        with backend.installed():
            model = backend.model(source, layers=2)
            with model.staged_layers() as layers:
                self.assertEqual(next(layers), 0)
                model.set_weights(replacement)
                for layer, name in enumerate(names):
                    if layer:
                        self.assertEqual(next(layers), layer)
                    before = len(backend.operations)
                    self.assertEqual(bits(model.w[name]), bits(replacement[name]))
                    self.assertEqual(backend.operations[before:], [('copy', False)])
            with model.staged_layers() as layers:
                self.assertEqual(next(layers), 0)
                self.assertEqual(bits(model.w[names[0]]), bits(replacement[names[0]]))

    def test_mid_traversal_copy_error_keeps_event_and_discards_all_staged_operands(self):
        backend = CpuTransferBackend()
        weights = {f'blk.{i}.attn_norm.weight': torch.tensor([float(i)]) for i in range(3)}
        with backend.installed():
            model = backend.model(weights, layers=3)
            prefetch = model._layer_prefetch
            with self.assertRaisesRegex(RuntimeError, 'asynchronous copy failed'):
                with model.staged_layers() as layers:
                    self.assertEqual(next(layers), 0)
                    self.assertTrue(prefetch.ready and prefetch.next)
                    backend.fail_copy = True
                    next(layers)
            interrupted = prefetch.events[0]
            self.assertEqual(backend.operations[-1], ('event', interrupted))
            self.assertEqual((prefetch.ready, prefetch.next), ({}, {}))
            self.assertFalse(backend.on_copy_stream)
            backend.fail_copy = False
            before = len(backend.operations)
            with self.assertRaisesRegex(RuntimeError, 'layer computation failed'):
                with model.staged_layers() as layers:
                    self.assertEqual(backend.operations[before], ('sync', interrupted))
                    next(layers)
                    raise RuntimeError('layer computation failed')
            self.assertEqual((prefetch.ready, prefetch.next), ({}, {}))


class DriverReuseTests(unittest.TestCase):
    def test_prechoice_driver_uses_turn_hook_and_retains_legacy_registration_signature(self):
        run = Path('fixture')
        native, pairs, cached = object(), object(), (object(),)
        cell = dict(member='fixture', operation='downhill_prechoice', role='failing', source_event=1,
                    merge=0, event=1, signed_error=.5, raw_squared_error=.25, weighted_loss=.125)
        registered = SimpleNamespace(receipt={'accepted': True},
                                     measure=lambda _: dict(corroborated=1, cells=[cell]))
        app = SimpleNamespace(held=SimpleNamespace(turn_correction=SimpleNamespace(
            measurement=lambda *args: dict(objective=.25))),
            propose=lambda: None, residuals=lambda: None, full_graph=SimpleNamespace(weight_gradient=None),
            save=lambda *args: None)

        def acquire(run, number, case, recorder=None):
            measured = app.held.turn_correction.measurement(None, native, pairs)
            return native, pairs, None, measured, None, {}, True, None

        def legacy(current, *, prompt_events, full_trace_pairs):
            self.assertIs(current, native)
            self.assertEqual(prompt_events, 2)
            self.assertIs(full_trace_pairs, pairs)
            return registered

        def from_cache(current, *, prompt_events, full_trace_pairs, precomputed_turns):
            self.assertIs(precomputed_turns, cached)
            return legacy(current, prompt_events=prompt_events, full_trace_pairs=full_trace_pairs)

        def current_turns(current):
            self.assertIs(current, native)
            return cached

        app.acquire = acquire
        for enabled, register in ((False, legacy), (True, from_cache)):
            with self.subTest(reuse=enabled):
                if enabled:
                    app.current_turns_for = current_turns
                training = prechoice_trace_driver.Training(app, run, dict(policy={}),
                                                          SimpleNamespace(register=register))
                with training.connected():
                    result = app.acquire(run, 0, dict(tokens=[2, 3]))
                self.assertEqual(result[3]['combined_differentiated_objective'], .375)
                self.assertIs(app.acquire, acquire)

    def test_native_key_driver_uses_matching_raw_index_hook_or_unmodified_wrap(self):
        raw, native, wrapped = Path('fixture/raw'), object(), object()
        records = [dict(label='Kcur_pos-0')]
        app = SimpleNamespace(factory=SimpleNamespace(capture=None),
                              held=SimpleNamespace(states_reading=None, raw_forward=None),
                              full_graph=SimpleNamespace(Graph=lambda model, history, native: model))

        def graph_for(model, state, history, native, raw, declaration):
            return app.full_graph.Graph(model, history, native)

        def legacy(model, tokens, source, folder):
            self.assertIs(model, wrapped)
            self.assertEqual(tokens, (2, 3))
            self.assertIs(source, native)
            self.assertIs(folder, raw)
            return 'anchored'

        def from_cache(model, tokens, source, folder, *, stream_records):
            self.assertIs(stream_records, records)
            return legacy(model, tokens, source, folder)

        def current_records(folder):
            self.assertIs(folder, raw)
            return records

        app.graph_for = graph_for
        for enabled, wrap in ((False, legacy), (True, from_cache)):
            with self.subTest(reuse=enabled):
                if enabled:
                    app.current_k_stream_records = current_records
                with patch.object(native_key_anchor, 'wrap', wrap), native_key_driver.connected(app, {'card': 9}):
                    self.assertEqual(app.graph_for(wrapped, None, (2, 3), native, raw, {}), 'anchored')
                self.assertIs(app.graph_for, graph_for)


class BlockFixtureParity(unittest.TestCase):
    def test_35_block_whole_trace_and_prechoice_vjp_match_serial_directions_and_norms(self):
        with serial_torch(), tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            app = baseline.controller(baseline.MEASURED)
            fixture = made(root)
            fixture.a['final_logit_softcapping'] = 30.
            _, specs = app.state_specs(fixture.tensors, fixture.a)
            with open(fixture.file, 'r+b') as file:
                state = full_state.FullState(file.fileno(), specs, model_identity=0, base_identity=0,
                                             chunk_elements=max(x.size for x in specs if not x.sparse_rows))
                history, _, model, native = sample(app, fixture, state)
                staged = full_parameters.ParameterModel(fixture, history, device='cpu', pinned_prefetch=True,
                                                        row_ids=model.parameter_rows)
                with torch.no_grad():
                    old = model.forward(history, again=False)
                    new = staged.forward(history, again=False)
                self.assertEqual([bits(t) for t in old['merged']], [bits(t) for t in new['merged']])
                graph = full_graph.Graph(staged, history, native)
                turns = [serial_turn(a, y) for a, y in zip(native['incoming'], native['merged'], strict=True)]
                wanted = [t + .01 for t in turns]
                chance = [torch.zeros(len(t), dtype=torch.float64) for t in turns]
                reference = vector_chance.Reference(wanted, chance, expected_merges=105)
                pairs = np.array([(i, i) for i in range(len(history))])
                registry = prechoice_trace_objective.Objective.__new__(prechoice_trace_objective.Objective)
                registry.__dict__.update(member='fixture', operation='downhill_prechoice', role='failing',
                    reference_position=1, merge=61, target_projection=.01, lambda_pre=.001,
                    width=staged.width, axis=torch.eye(staged.width, dtype=torch.float64)[0],
                    matcher_policy=None, stage={'phase': 'numeric', 'offset': 0})
                queries = []
                def register(query, policy):
                    queries.append(query.copy())
                    return {'accepted': True, 'pairs': [(0, 0)]}
                registry.matcher = SimpleNamespace(register=register)
                first = registry.register(native, prompt_events=2, full_trace_pairs=pairs)
                cached = registry.register(native, prompt_events=2, full_trace_pairs=pairs,
                                           precomputed_turns=turns)
                self.assertEqual(queries[0].tobytes(), queries[1].tobytes())
                self.assertEqual(first.receipt, cached.receipt)
                self.assertTrue(cached.accepted)
                axis = cached.axis
                before = cached.measure(native)
                optimized = prechoice_trace_driver.weight_gradient(
                    graph, history, reference, pairs, cached, {'prechoice_objective': before})
                weights = tuple(graph.w[name] for name in graph.leaves)
                predicted = graph.forward(history)
                mass = torch.full_like(chance[0], 1. / (105 * len(history)))
                index = torch.arange(len(history))
                losses = []
                for a, y, original, bound in zip(predicted['incoming'], predicted['merged'],
                                                  wanted, chance, strict=True):
                    delta = serial_turn(a, y)[index] - original[index]
                    losses.append(serial_outside(delta, bound[index], mass)[0].square().sum())
                # The pre-choice cell is a separate pullback, not a reference
                # into the existing whole-trace normalization graph.
                pre_turn = serial_turn(predicted['incoming'][61][1:2], predicted['merged'][61][1:2])
                term = (((pre_turn[0] * axis).sum() - .01) * math.sqrt(.001)).square()
                self.assertEqual(struct.pack('d', optimized.before['objective']),
                                 struct.pack('d', math.fsum(float(x.detach()) for x in losses) + float(term.detach())))
                expected = torch.autograd.grad(torch.stack([*losses, term]).sum(), weights, allow_unused=True)
                norms = []
                for name, weight, g in zip(graph.leaves, weights, expected, strict=True):
                    raw = torch.zeros_like(weight) if g is None else g
                    norms.append(float(raw.double().square().sum()))
                    self.assertEqual(bits(optimized.direction[name]), bits(-raw), name)
                    self.assertEqual(optimized.diagnostics[name]['gradient_was_none'], g is None, name)
                    self.assertEqual(optimized.diagnostics[name]['nonzero_entries'], int(raw.count_nonzero()), name)
                    self.assertEqual(struct.pack('d', optimized.diagnostics[name]['norm_squared']),
                                     struct.pack('d', norms[-1]), name)
                self.assertEqual(struct.pack('d', optimized.norm_squared), struct.pack('d', math.fsum(norms)))
                zeros = {name: torch.zeros_like(value) for name, value in graph.leaves.items()}
                zeros['blk.34.ffn_down.weight'][0, 0] = -1.
                def residual(f):
                    return (o.residual for o in reference.measure(f, pairs))
                self.assertEqual(full_graph.directional_response(graph, history, zeros, residual),
                    full_graph.directional_response(graph, history, zeros, residual,
                                                    verify_finite=False, skip_zero_tangents=True))

                # Compare both ways of installing the same 35-block proposal,
                # including the callback's shared sparse/dense derivative leaves.
                _, _, hashes = app.preview(state, graph, optimized.direction, 1.)
                selections = {name: graph.parameter_rows.get(name) for name in graph.leaves}
                with tempfile.TemporaryFile() as legacy:
                    os.pwrite(legacy.fileno(), Path(fixture.file).read_bytes(), 0)
                    reference_state = full_state.FullState(
                        legacy.fileno(), specs, model_identity=0, base_identity=0,
                        chunk_elements=state.chunk_elements)
                    legacy_receipt = app.install(reference_state, model, graph, optimized.direction,
                                                 1., hashes, 1)
                    with state.retain_preview(directory=root) as saved:
                        for name, direction in optimized.direction.items():
                            for _ in state.preview(name, direction.numpy(), 1., rows=selections[name],
                                                   retained=saved):
                                pass
                        state.begin(selections, expected_identity=0, next_identity=1, sync_unchanged=False,
                                    sync=lambda n, i, v: app.sync_parameter(staged, state, n, i, v))
                        state.install_previewed(saved)
                    self.assertEqual(state.finish(), legacy_receipt)
                    self.assertEqual(Path(fixture.file).read_bytes(),
                                     os.pread(legacy.fileno(), os.fstat(legacy.fileno()).st_size, 0))
                    for name, rows in selections.items():
                        self.assertEqual(state.remainder(name, rows).tobytes(),
                                         reference_state.remainder(name, rows).tobytes(), name)
                        self.assertEqual(bits(staged.weights[name]), bits(model.weights[name]), name)

    def test_native_key_and_shared_call_readers_share_an_ordered_stream_without_reopening_json(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = SimpleNamespace(keys_from=1, head=lambda _: 2,
                tensors={'blk.0.attn_k.weight': {'shape': [16, 2, 1, 1]}},
                attention_calls={0: [{'call': 0, 'microbatch': 0, 'positions': [0, 1]}]})
            records = [
                dict(label='inp_scaled', positions=[0, 1], native_type='f32', shape=[2, 2, 1, 1],
                     microbatch_count=2),
                dict(label='Kcur_pos-0', name='Kcur_pos-0', call=0, microbatch=0, positions=[0, 1],
                     microbatch_count=2, microbatch_start=0, token_axis=2, operation='ROPE',
                     position_basis='materialized microbatch order', shape=[2, 1, 2, 1],
                     values=4, offset_bytes=0, native_type='f32'),
            ]
            (root / 'stream.f32').write_bytes(np.array([.25, -0., .125, -.75], '<f4').tobytes())
            index = root / 'stream.jsonl'
            index.write_text(''.join(json.dumps(row) + '\n' for row in records))
            keys = native_key_anchor.load_native_keys(root, model, 2)
            shared = full_parameters.shared_calls_from_index(index, events=2, width=2)
            index.rename(index.with_suffix('.unused'))
            reused = native_key_anchor.load_native_keys(root, model, 2, stream_records=records)
            self.assertEqual(bits(keys[0]), bits(reused[0]))
            self.assertEqual(shared, full_parameters.shared_calls_from_index(
                index, events=2, width=2, stream_records=records))
