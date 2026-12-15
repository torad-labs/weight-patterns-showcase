"""Typed native state for the Final Experiment; no controller or automatic resume.

The caller owns a writable working GGUF/memfd, preloaded from its declared base.
Shapes are resident/output-major C order (GGUF dimensions reversed after dropping
trailing singleton dimensions). Embedding directions use sorted unique physical
row IDs. Preview is read-only and can feed the coefficient-one installed JVP;
installation can stream the same chunks or consume an in-memory retained preview.

A transaction cannot supply a fresh model until every planned native span and its
derivative-model callback completed. Failure preserves the actual partial state,
marked incomplete; recovery is explicit from a complete exit checkpoint only.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import sys

import numpy as np

from . import cpu_workers

FORMAT = 'full-native-state/1'
_TILE_ELEMENTS = 1_048_576


dense_allocator = None  # optional callable(shape, dtype=...) -> writable array


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _write(fd, offset, raw):
    view = memoryview(raw).cast('B')
    while view:
        n = os.pwrite(fd, view, offset)
        if n <= 0:
            raise OSError('native write made no progress')
        offset += n
        view = view[n:]


def _write_changed(fd, offset, before, raw, *, differing=None):
    """Write the pages of raw that differ from before, the bytes the file holds at offset.

    A step changes few stored values (about 22,000 of 1.9 billion on November 19, 2026), so most
    pages of a span already hold their new bytes, and writing the span whole sent the model file
    to the disk again at every step.
    """
    if differing is None:
        differing = np.flatnonzero(np.frombuffer(before, dtype=np.uint8) != np.frombuffer(raw, dtype=np.uint8))
    if not differing.size:
        return
    pages = np.unique((offset + differing.astype(np.int64, copy=False)) // mmap.PAGESIZE)
    for run in np.split(pages, np.flatnonzero(np.diff(pages) != 1) + 1):
        low = max(offset, int(run[0]) * mmap.PAGESIZE)
        high = min(offset + len(raw), (int(run[-1]) + 1) * mmap.PAGESIZE)
        _write(fd, low, memoryview(raw)[low - offset:high - offset])


def _read(fd, offset, size):
    pieces = []
    while size:
        part = os.pread(fd, size, offset)
        if not part:
            raise ValueError('native payload is truncated')
        pieces.append(part)
        size -= len(part)
        offset += len(part)
    return b''.join(pieces)


def _digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _empty_receipt(spec):
    return dict(name=spec.name, native_type=spec.native_type, shape=spec.shape,
                complete=False, chunks=0, elements=0, changed_entries=0,
                requested_nonzero_entries=0, fresh_direction_nonzero_entries=0,
                displacement_squared=0., remainder_squared=0., remainder_before_squared=0.,
                remainder_after_squared=0.,
                displacement_dtype='float64', exact_in_f32=True)


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple
    native_type: str
    offset_bytes: int
    sparse_rows: bool = False
    aliases: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, 'shape', tuple(self.shape))
        object.__setattr__(self, 'aliases', tuple(self.aliases))
        if (not self.name or not self.shape or any(type(n) is not int or n <= 0 for n in self.shape)
                or self.native_type not in ('bf16', 'f32') or type(self.offset_bytes) is not int
                or self.offset_bytes < 0 or (self.sparse_rows and len(self.shape) != 2)):
            raise ValueError('invalid typed native tensor specification')

    @classmethod
    def from_binding(cls, binding, *, sparse_rows=False, aliases=()):
        dimensions = list(binding['shape'])
        while len(dimensions) > 1 and dimensions[-1] == 1:
            dimensions.pop()
        result = cls(binding['name'], tuple(reversed(dimensions)), binding['native_type'],
                     binding['offset_bytes'], sparse_rows, tuple(aliases))
        if binding['bytes'] != result.nbytes:
            raise ValueError('native tensor byte count differs from dtype/shape')
        return result

    @property
    def size(self):
        return math.prod(self.shape)

    @property
    def itemsize(self):
        return 2 if self.native_type == 'bf16' else 4

    @property
    def nbytes(self):
        return self.size * self.itemsize


def decode(raw, native_type):
    if native_type == 'bf16':
        bits = np.frombuffer(raw, dtype='<u2').astype('<u4')
        np.left_shift(bits, 16, out=bits)
        return bits.view('<f4')
    if native_type == 'f32':
        return np.frombuffer(raw, dtype='<f4').copy()
    raise ValueError('unsupported native type')


def _bf16_round_u4(values):
    """Same ggml RNE/flush bits as a2.to_bf16, returning uint32 with low-16 BF16 bits."""
    bits = np.ascontiguousarray(values, dtype='<f4').view('<u4')
    rounded = bits.copy()
    tie = np.right_shift(bits, 16)
    np.bitwise_and(tie, 1, out=tie)
    np.add(rounded, tie, out=rounded)
    del tie
    np.add(rounded, np.uint32(0x7fff), out=rounded)
    np.right_shift(rounded, 16, out=rounded)
    subnormal = (bits & np.uint32(0x7f800000)) == 0
    np.bitwise_and(rounded, np.uint32(0x8000), out=rounded, where=subnormal)
    del subnormal
    return rounded


def _bf16_bytes(values):
    """Same ggml RNE/flush bits as a2.to_bf16, without U64 array temporaries.

    The final uint16 result depends only on the low32 bits of the rounded sum:
    a uint32 carry discarded here would also be discarded by the old uint16 cast.
    Neither the caller's F32 values nor their bit view is modified.
    """
    return _bf16_round_u4(values).astype('<u2').tobytes(order='C')


def _einsum_sq(values):
    return float(np.einsum('i,i->', values, values, dtype=np.float64))


def accumulate(base, remainder, direction, length, native_type, *, receipt=None):
    """F64 recurrence with the original F32/BF16 conversion and receipt order."""
    if (not math.isfinite(length) or length < 0 or native_type not in ('bf16', 'f32')
            or any(not isinstance(v, np.ndarray) or v.dtype != np.dtype('<f4')
                   or v.shape != base.shape for v in (base, remainder, direction))):
        raise ValueError('finite matching F32 operands and nonnegative finite length required')
    report = receipt is not None
    if base.size <= _TILE_ELEMENTS:
        (raw_tile, stored, residual, delta64, exact), requested, fresh = _accumulate_tile(
            base, remainder, direction, length, native_type, report)
        raw = raw_tile.tobytes(order='C') if isinstance(raw_tile, np.ndarray) else raw_tile
        result = raw, stored, residual, delta64, exact
        rem_before_sq = _einsum_sq(remainder.reshape(-1)) if report else 0.
    else:
        flat = tuple(v.ravel() for v in (base, remainder, direction))
        stored, residual = (np.empty(base.shape, '<f4') for _ in range(2))
        delta64 = np.empty(base.shape, np.float64)
        native = np.empty(base.size, '<u2') if native_type == 'bf16' else None
        targets = tuple(v.reshape(-1) for v in (stored, residual, delta64))
        errors = np.geterr()

        def run(span):
            with np.errstate(**errors):
                (raw_tile, *values, exact), requested, fresh = _accumulate_tile(
                    *(v[span] for v in flat), length, native_type, report)
            for target, value in zip(targets, values):
                target[span] = value
            if native is not None:
                native[span] = raw_tile
            return exact, requested, fresh

        exact, requested, fresh = True, 0, 0
        workers = cpu_workers.WORKERS
        stride = _TILE_ELEMENTS // workers
        # Share one 8 MiB F64 tile across workers. Eight whole tiles in flight
        # would overflow the shared L3 once each tile has its two F64 operands.
        for start in range(0, base.size, _TILE_ELEMENTS):
            end = min(start + _TILE_ELEMENTS, base.size)
            spans = (slice(i, min(i + stride, end)) for i in range(start, end, stride))
            values = list(cpu_workers.pool().map(run, spans)) if workers > 1 else list(map(run, spans))
            for tile_exact, tile_requested, tile_fresh in values:
                exact &= tile_exact
                requested += tile_requested
                fresh += tile_fresh
        if report and workers > 1:
            # Do not sum tile subtotals: preserve the original einsum reduction.
            f_rem = cpu_workers.pool().submit(_einsum_sq, remainder.reshape(-1))
            raw = (stored if native is None else native).tobytes()
            rem_before_sq = f_rem.result()
        else:
            raw = (stored if native is None else native).tobytes()
            rem_before_sq = _einsum_sq(remainder.reshape(-1)) if report else 0.
        result = raw, stored, residual, delta64, exact
    if report:
        receipt.update(requested_nonzero_entries=requested, fresh_direction_nonzero_entries=fresh,
                       remainder_before_squared=rem_before_sq)
    return result


def _accumulate_tile(base, remainder, direction, length, native_type, report):
    if not all(np.isfinite(v).all() for v in (base, remainder, direction)):
        raise ValueError('finite matching F32 operands and nonnegative finite length required')
    with np.errstate(over='ignore', invalid='ignore'):
        wanted = base.astype(np.float64)
        wanted += remainder
        scaled = direction.astype(np.float64)
        scaled *= length
        wanted += scaled
        del scaled
        if not np.isfinite(wanted).all():
            raise ValueError('nonfinite native endpoint or remainder')
        requested = int(np.count_nonzero(wanted != base)) if report else 0
        fresh = int(np.count_nonzero(direction)) if report else 0
        wanted32 = wanted.astype('<f4')
        if native_type == 'bf16':
            del wanted
            rounded = _bf16_round_u4(wanted32)
            raw = rounded.astype('<u2')
            np.left_shift(rounded, 16, out=rounded)
            stored = rounded.view('<f4').reshape(base.shape)
            residual = wanted32 - stored
        else:
            stored = wanted32
            raw = stored.tobytes(order='C')
            np.subtract(wanted, stored, out=wanted)
            residual = wanted.astype('<f4')
            del wanted
    if not all(np.isfinite(v).all() for v in (stored, residual)):
        raise ValueError('nonfinite native endpoint or remainder')
    delta64 = stored.astype(np.float64)
    np.subtract(delta64, base, out=delta64)
    with np.errstate(over='ignore', invalid='ignore'):
        delta32 = delta64.astype('<f4')
    return (raw, stored, residual, delta64, bool(np.array_equal(delta32, delta64))), requested, fresh


@dataclass
class Chunk:
    name: str
    start: int                 # flattened physical native tensor index
    before: bytes
    raw: bytes
    stored: np.ndarray
    remainder: np.ndarray
    displacement: np.ndarray   # F64 endpoint subtraction, not a fitted direction
    exact_in_f32: bool
    source_identity: str
    requested_nonzero_entries: int
    fresh_direction_nonzero_entries: int
    remainder_before_squared: float


@dataclass
class _SavedChunk:
    name: str
    start: int
    count: int
    remainder: np.ndarray | None
    remainder_mode: str
    source_digest: bytes | None
    endpoint_digest: bytes | None
    patch: tuple | bytes | None
    numbers: tuple


def _sha256_digest(data):
    return hashlib.sha256(data).digest()


def _chunk_numbers(chunk, changed):
    return (int(np.count_nonzero(chunk.displacement)) if changed else 0,
            chunk.requested_nonzero_entries, chunk.fresh_direction_nonzero_entries,
            chunk.remainder_before_squared,
            float(np.dot(chunk.displacement, chunk.displacement)) if changed else 0.,
            float(np.einsum('i,i->', chunk.remainder, chunk.remainder, dtype=np.float64)),
            chunk.exact_in_f32)


def _remainder_matches_existing(owner, chunk):
    """Return 'unchanged' or 'zero' when no retained remainder array is needed, else 'array'.

    Compares raw <u4 bit patterns so -0.0 vs +0.0 and subnormals stay bit-exact.
    """
    spec = owner.specs[chunk.name]
    existing = owner.remainders.get(spec.name)
    rem_bits = chunk.remainder.view('<u4')
    if spec.sparse_rows:
        row, column = divmod(chunk.start, spec.shape[1])
        if existing is not None and row in existing:
            if np.array_equal(rem_bits, existing[row][column:column + len(rem_bits)].view('<u4')):
                return 'unchanged'
            return 'array'
    elif existing is not None:
        if np.array_equal(rem_bits, existing.reshape(-1)[chunk.start:chunk.start + len(rem_bits)].view('<u4')):
            return 'unchanged'
        return 'array'
    return 'zero' if not np.any(rem_bits) else 'array'


def _owns_ram(array):
    while not array.flags.owndata:
        if not isinstance(array.base, np.ndarray):
            return False
        array = array.base
    return True


def _build_patch(before, raw, raw_bytes):
    different = raw != before
    idx_dtype = np.uint32 if len(raw) <= 0xFFFFFFFF else np.uint64
    changed_bytes = int(np.count_nonzero(different))
    if changed_bytes * (np.dtype(idx_dtype).itemsize + 1) < len(raw):
        positions = np.flatnonzero(different).astype(idx_dtype, copy=False)
        values = raw[positions].copy()
        positions.flags.writeable = False
        values.flags.writeable = False
        return positions, values
    return raw_bytes  # a dense update costs no more than one native endpoint


class _RetainedPreview:
    """In-memory retained preview: read-only F32 remainders and compact native byte patches."""
    def __init__(self, owner, directory=None):
        self.owner = owner
        self.source = _identity(owner.model_identity), owner.iteration, owner._remainder_revision
        self.chunks = []
        self._closed = False
        self._consumed = False

    def __enter__(self):
        return self

    def close(self):
        self._closed = True
        self.chunks.clear()

    def __exit__(self, *exc):
        self.close()

    def _check(self, owner):
        if self._closed or self._consumed:
            raise ValueError('retained preview is closed or already consumed')
        if self.owner is not owner or self.source != (
                _identity(owner.model_identity), owner.iteration, owner._remainder_revision):
            raise ValueError('retained preview belongs to another source state')

    def _append(self, chunk):
        changed = chunk.raw != chunk.before
        source_digest = endpoint_digest = patch = None
        if changed:
            raw = np.frombuffer(chunk.raw, dtype=np.uint8)
            before = np.frombuffer(chunk.before, dtype=np.uint8)
            if cpu_workers.WORKERS > 1 and len(chunk.raw) >= 65_536:
                pool = cpu_workers.pool()
                f_src = pool.submit(_sha256_digest, chunk.before)
                f_end = pool.submit(_sha256_digest, chunk.raw)
                f_rem = pool.submit(_einsum_sq, chunk.remainder)
                f_dot = pool.submit(np.dot, chunk.displacement, chunk.displacement)
                f_cnt = pool.submit(np.count_nonzero, chunk.displacement)
                patch = _build_patch(before, raw, chunk.raw)
                source_digest, endpoint_digest = f_src.result(), f_end.result()
                numbers = (int(f_cnt.result()), chunk.requested_nonzero_entries,
                           chunk.fresh_direction_nonzero_entries, chunk.remainder_before_squared,
                           float(f_dot.result()), f_rem.result(), chunk.exact_in_f32)
            else:
                source_digest = _sha256_digest(chunk.before)
                endpoint_digest = _sha256_digest(chunk.raw)
                numbers = _chunk_numbers(chunk, True)
                patch = _build_patch(before, raw, chunk.raw)
            remainder_mode = 'array'
        else:
            numbers = _chunk_numbers(chunk, False)
            remainder_mode = (_remainder_matches_existing(self.owner, chunk)
                              if chunk.fresh_direction_nonzero_entries == 0 else 'array')
        if remainder_mode == 'array':
            remainder = np.ascontiguousarray(chunk.remainder, dtype='<f4')
            remainder.flags.writeable = False
        else:
            remainder = None
        self.chunks.append(_SavedChunk(
            chunk.name, chunk.start, len(chunk.stored), remainder, remainder_mode,
            source_digest, endpoint_digest, patch, numbers))


class FullState:
    """One owner of native state, sparse/dense remainders and transition receipts.

    Native fd remains caller-owned. chunk_elements is an operational memory bound,
    supplied by the caller, never a training parameter. sync(name,start,values)
    must copy each installed flattened physical span into the derivative model.
    The journal records begin, finish and caught failures. The adjacent
    .native-writes.jsonl records changed-span write intents for hard-stop
    diagnosis at the matching iteration, never for resume.
    Use complete=False while bootstrapping a seed before restore_legacy; naming
    the saved317 identity must not prematurely claim its overrides are installed.
    """
    def __init__(self, fd, specs, *, model_identity, base_identity, iteration=0,
                 chunk_elements, journal=None, complete=True):
        self.fd, self.chunk_elements = fd, chunk_elements
        if type(chunk_elements) is not int or chunk_elements <= 0:
            raise ValueError('positive chunk capacity required')
        self.specs, self.names = {}, {}
        for spec in specs:
            if spec.name in self.specs:
                raise ValueError('duplicate physical tensor')
            self.specs[spec.name] = spec
            for name in (spec.name, *spec.aliases):
                if name in self.names:
                    raise ValueError('duplicate alias or physical name')
                self.names[name] = spec.name
        spans = sorted((s.offset_bytes, s.offset_bytes + s.nbytes) for s in self.specs.values())
        if (not spans or spans[-1][1] > os.fstat(fd).st_size
                or any(a[1] > b[0] for a, b in zip(spans, spans[1:]))):
            raise ValueError('canonical native spans must be disjoint and inside working model')
        self.inventory = [asdict(s) for s in self.specs.values()]
        self.inventory_identity = _identity(self.inventory)
        self.model_identity, self.base_identity = model_identity, base_identity
        self.iteration, self.status, self.transition = iteration, 'complete' if complete else 'uninitialized', None
        self.remainders = {}     # absent dense or absent row means exactly zero
        self._remainder_revision = 0
        self._native_writes = None
        self.journal = None if journal is None else Path(journal)
        if self.journal is not None and self.journal.exists():
            raise ValueError('existing transition journal requires explicit recovery, never overwrite')
        self._persist()

    def receipt(self):
        return dict(format=FORMAT, status=self.status, iteration=self.iteration,
                    model_identity=self.model_identity, base_identity=self.base_identity,
                    inventory_identity=self.inventory_identity, transition=self.transition)

    def rebind_complete_identity(self, next_identity, *, iteration=0, provenance):
        """Name a new controller baseline without changing native/remainder bytes."""
        if (self.status != 'complete' or type(iteration) is not int or iteration < 0
                or next_identity == self.model_identity or not isinstance(provenance, dict)
                or not provenance):
            raise ValueError('identity handoff requires a complete state and explicit provenance')
        _identity(next_identity)
        _identity(provenance)
        self.transition = dict(kind='identity-handoff', source_identity=self.model_identity,
                               source_iteration=self.iteration, next_identity=next_identity,
                               iteration=iteration, provenance=provenance,
                               native_and_remainder_bytes_unchanged=True)
        self.model_identity, self.iteration = next_identity, iteration
        self._persist()
        return self.receipt()

    def _persist(self):
        if self.journal is not None:
            temporary = self.journal.with_name(self.journal.name + '.next')
            temporary.write_text(json.dumps(self.receipt(), indent=2) + '\n')
            os.replace(temporary, self.journal)

    def _rows(self, spec, rows):
        if not spec.sparse_rows:
            if rows is not None:
                raise ValueError('dense tensor does not accept row selection')
            return None
        values = np.asarray(rows)
        if (values.ndim != 1 or (len(values) and values.dtype.kind not in 'iu') or np.any(values < 0)
                or np.any(values >= spec.shape[0]) or np.any(values[1:] <= values[:-1])):
            raise ValueError('sparse rows must be sorted unique in-range integer IDs')
        return tuple(int(v) for v in values)

    def required_rows(self, name, current_rows):
        """Current gradient rows plus retained rows needing their zero-S recurrence."""
        spec = self.specs[self.names[name]]
        if not spec.sparse_rows:
            raise ValueError('row inventory is only for sparse tables')
        rows = self._rows(spec, current_rows)
        return tuple(sorted(set(rows) | set(self.remainders.get(spec.name, {}))))

    def expand_rows(self, name, direction, current_rows):
        """Expand compact graph directions; dormant retained rows have S=0."""
        spec = self.specs[self.names[name]]
        current = self._rows(spec, current_rows)
        if (not isinstance(direction, np.ndarray) or direction.dtype != np.dtype('<f4')
                or direction.shape != (len(current), spec.shape[1])):
            raise ValueError('compact table direction differs from current graph rows')
        rows = self.required_rows(name, current)
        expanded = np.zeros((len(rows), spec.shape[1]), dtype='<f4')
        positions = {r: i for i, r in enumerate(rows)}
        for i, r in enumerate(current):
            expanded[positions[r]] = direction[i]
        return expanded, rows

    def _ranges(self, spec, rows):
        if rows is None:
            yield 0, spec.size
        else:
            for row in rows:
                yield row * spec.shape[1], (row + 1) * spec.shape[1]

    def remainder(self, name, rows=None):
        spec = self.specs[self.names[name]]
        rows = self._rows(spec, rows)
        value = self.remainders.get(spec.name)
        if rows is None:
            return np.zeros(spec.shape, dtype='<f4') if value is None else value.copy()
        return np.stack([np.zeros(spec.shape[1], dtype='<f4') if value is None or r not in value
                         else value[r].copy() for r in rows]) if rows else np.empty((0, spec.shape[1]), dtype='<f4')

    def _remainder_span(self, spec, start, count):
        value = self.remainders.get(spec.name)
        if value is None:
            return np.zeros(count, dtype='<f4')
        if not spec.sparse_rows:
            return value.reshape(-1)[start:start + count]
        row, column = divmod(start, spec.shape[1])
        if column + count > spec.shape[1]:
            raise ValueError('sparse chunk crosses physical row')
        return np.zeros(count, dtype='<f4') if row not in value else value[row][column:column + count]

    def retain_preview(self, directory=None):
        """Keep one source's proposals in memory for installation without a second recurrence.

        Use as a context manager and pass it as `retained=` on each preview.
        The optional `directory` parameter is kept for API compatibility; no
        temporary files are written to disk. Closing discards any unconsumed capture.
        """
        if self.status != 'complete':
            raise ValueError('retained preview requires a complete source state')
        return _RetainedPreview(self, directory)

    def preview(self, name, direction, length, *, rows=None, retained=None):
        """Stream read-only proposals at source identity, including zero directions.

        Consume immediately, or append to a retained preview for installation
        after the installed-displacement JVP. When `retained` is supplied,
        yielded `Chunk.remainder` arrays are marked read-only (`writeable = False`)
        to guarantee zero-copy ownership safety. Caller must finish all
        source-state derivative work before installing. No other writer may use
        the descriptor.
        """
        if self.status not in ('complete', 'installing'):
            raise ValueError('preview requires a complete source state')
        if retained is not None:
            if self.status != 'complete':
                raise ValueError('capture all retained chunks before beginning installation')
            retained._check(self)
        spec = self.specs[self.names[name]]
        selected = self._rows(spec, rows)
        expected = spec.shape if selected is None else (len(selected), spec.shape[1])
        if (not isinstance(direction, np.ndarray) or direction.dtype != np.dtype('<f4')
                or direction.shape != expected):
            raise ValueError('direction differs from declared dense/compact-row layout')
        source = _identity(self.model_identity)
        flat, cursor = direction.reshape(-1), 0
        for begin, end in self._ranges(spec, selected):
            for start in range(begin, end, self.chunk_elements):
                count = min(self.chunk_elements, end - start)
                before = _read(self.fd, spec.offset_bytes + start * spec.itemsize, count * spec.itemsize)
                base = decode(before, spec.native_type)
                part = flat[cursor:cursor + count]
                numbers = {}
                result = accumulate(base, self._remainder_span(spec, start, count),
                                    part, length, spec.native_type, receipt=numbers)
                cursor += count
                chunk = Chunk(spec.name, start, before, *result, source, **numbers)
                del base, result
                if retained is not None:
                    retained._append(chunk)
                yield chunk
                del chunk

    def begin(self, selections, *, expected_identity, next_identity, sync, sync_unchanged=True):
        """Selections must name every canonical tensor; sparse zero rows may be [].

        Aliases cannot form a second update. An explicit empty sparse selection is
        an acknowledgement of no consumed rows, not omission of that parameter.
        Set sync_unchanged=False when the derivative model already holds the source
        bytes. The default retains the original callback for every selected span.
        """
        if (self.status != 'complete' or expected_identity != self.model_identity
                or set(selections) != set(self.specs) or not callable(sync)
                or next_identity == expected_identity):
            raise ValueError('complete explicit inventory, source identity and synchronizer required')
        plans = {name: self._rows(spec, selections[name]) for name, spec in self.specs.items()}
        if any(spec.sparse_rows and set(self.remainders.get(name, {})) - set(plans[name])
               for name, spec in self.specs.items()):
            raise ValueError('sparse installation must include retained rows with zero direction if dormant')
        self._plans, self._seen, self._sync = plans, {n: [] for n in self.specs}, sync
        self._next_identity = next_identity
        self._sync_unchanged = sync_unchanged
        self.transition = dict(source_identity=self.model_identity, next_identity=next_identity,
                               iteration=self.iteration + 1, selections=plans,
                               committed={n: _empty_receipt(s) for n, s in self.specs.items()}, in_progress=None)
        self.status = 'installing'
        try:
            self._persist()
        except BaseException:
            self.abort()
            raise

    def abort(self):
        """Persist the actual partial receipt; no rollback or automatic resume."""
        if self.status == 'installing':
            self.status = 'incomplete'
            try:
                self._persist()
            finally:
                self._close_native_writes()

    def _mark_native_write(self):
        # Keep the hard-stop location without rewriting the full JSON receipt.
        # The adjacent log holds at most one step; match its records by iteration.
        if self.journal is None:
            return
        if self._native_writes is None:
            self._native_writes = self._native_write_path().open('wb', buffering=0)
        intent = dict(iteration=self.transition['iteration'], **self.transition['in_progress'])
        data = (json.dumps(intent, separators=(',', ':')) + '\n').encode()
        if self._native_writes.write(data) != len(data):
            raise OSError('incomplete native write intent')

    def _native_write_path(self):
        return self.journal.with_name(self.journal.name + '.native-writes.jsonl')

    def _close_native_writes(self):
        if self._native_writes is not None:
            self._native_writes.close()
            self._native_writes = None

    def _span(self, name, start, count):
        spec = self.specs[name]
        end = start + count
        if spec.sparse_rows:
            row, column = divmod(start, spec.shape[1])
            in_plan = row in self._plans[name] and column + count <= spec.shape[1]
        else:
            in_plan = 0 <= start and end <= spec.size
        if (not in_plan or count <= 0 or any(start < b and end > a for a, b in self._seen[name])):
            raise ValueError('invalid, overlapping or undeclared installation chunk')
        return spec

    def install(self, chunk):
        """Install one previewed chunk; any exception keeps the state incomplete."""
        if self.status != 'installing':
            raise ValueError('chunk belongs to another or incomplete source state')
        try:
            if chunk.source_identity != _identity(self.model_identity):
                raise ValueError('chunk belongs to another or incomplete source state')
            start, count = chunk.start, len(chunk.stored)
            spec = self._span(chunk.name, start, count)
            changed = chunk.raw != chunk.before
            if (chunk.stored.dtype != np.dtype('<f4') or chunk.remainder.dtype != np.dtype('<f4')
                    or chunk.stored.ndim != 1 or chunk.remainder.shape != chunk.stored.shape
                    or len(chunk.raw) != count * spec.itemsize or len(chunk.before) != len(chunk.raw)
                    or not np.isfinite(chunk.remainder).all()
                    or chunk.displacement.shape != chunk.stored.shape):
                raise ValueError('invalid, overlapping or undeclared installation chunk')
            stored = None
            if changed or self._sync_unchanged:
                source = decode(chunk.before, spec.native_type)
                stored = decode(chunk.raw, spec.native_type) if changed else source
                if (not np.isfinite(stored).all() or stored.tobytes() != chunk.stored.tobytes()
                        or not np.array_equal(chunk.displacement, stored.astype(np.float64) - source)):
                    raise ValueError('invalid, overlapping or undeclared installation chunk')
                offset = spec.offset_bytes + start * spec.itemsize
                if _read(self.fd, offset, len(chunk.before)) != chunk.before:
                    raise ValueError('native source span changed after preview')
            elif np.any(chunk.displacement):
                raise ValueError('unchanged native bytes cannot have a displacement')
            self._install_span(spec, start, chunk.remainder, stored, chunk.before, chunk.raw,
                               _chunk_numbers(chunk, changed))
        except BaseException:
            self.abort()
            raise

    def install_previewed(self, retained):
        """Apply an entire retained preview for this transaction, without a second recurrence."""
        if self.status != 'installing':
            raise ValueError('no active installation')
        try:
            retained._check(self)
            chunks = retained.chunks
            retained.chunks = []
            retained._consumed = True
            for idx in range(len(chunks)):
                chunk = chunks[idx]
                chunks[idx] = None
                name, start, count = chunk.name, chunk.start, chunk.count
                remainder, remainder_mode = chunk.remainder, chunk.remainder_mode
                source_digest, endpoint_digest, patch, numbers = (
                    chunk.source_digest, chunk.endpoint_digest, chunk.patch, chunk.numbers)
                chunk = None
                spec = self._span(name, start, count)
                before = raw = stored = differing = None
                if source_digest is not None or self._sync_unchanged:
                    size = count * spec.itemsize
                    offset = spec.offset_bytes + start * spec.itemsize
                    before = raw = _read(self.fd, offset, size)
                    if source_digest is not None:
                        parallel = cpu_workers.WORKERS > 1 and size >= 65_536
                        f_src = cpu_workers.pool().submit(_sha256_digest, before) if parallel else None
                        if isinstance(patch, tuple):
                            positions, values = patch
                            raw_buf = bytearray(before)
                            np.frombuffer(raw_buf, dtype=np.uint8)[positions] = values
                            raw = bytes(raw_buf)
                            del raw_buf
                            differing = positions
                        elif isinstance(patch, bytes):
                            raw = patch
                        else:
                            if f_src is not None:
                                f_src.result()
                            raise ValueError('retained native endpoint differs from preview')
                        src_actual = f_src.result() if f_src is not None else _sha256_digest(before)
                        if src_actual != source_digest:
                            raise ValueError('native source span changed after preview')
                        if parallel:
                            f_end = cpu_workers.pool().submit(_sha256_digest, raw)
                            stored = decode(raw, spec.native_type)
                            if f_end.result() != endpoint_digest:
                                raise ValueError('retained native endpoint differs from preview')
                        else:
                            if _sha256_digest(raw) != endpoint_digest:
                                raise ValueError('retained native endpoint differs from preview')
                            stored = decode(raw, spec.native_type)
                    else:
                        stored = decode(raw, spec.native_type)
                take_remainder = (
                    remainder_mode == 'array'
                    and not spec.sparse_rows
                    and start == 0
                    and count == spec.size
                    and dense_allocator is None
                    and type(self.remainders) is dict
                    and remainder.flags.owndata
                    and sys.getrefcount(remainder) == 2
                )
                self._install_span(spec, start, remainder, stored, before, raw, numbers,
                                   count=count, remainder_mode=remainder_mode,
                                   take_remainder=take_remainder, differing=differing)
                remainder = None
        except BaseException:
            self.abort()
            raise

    def _install_span(self, spec, start, remainder, stored, before, raw, numbers, *,
                      count=None, remainder_mode='array', take_remainder=False, differing=None):
        if count is None:
            count = len(remainder)
        name, end = spec.name, start + count
        self.transition['in_progress'] = dict(name=name, start=start, end=end)
        if raw != before:
            self._mark_native_write()
            offset = spec.offset_bytes + start * spec.itemsize
            _write_changed(self.fd, offset, before, raw, differing=differing)
            if _read(self.fd, offset, len(raw)) != raw:
                raise OSError('native span readback differs')
        if stored is not None:
            self._sync(name, start, stored)
        if remainder_mode == 'unchanged':
            pass
        elif remainder_mode == 'zero':
            if spec.sparse_rows:
                rows = self.remainders.setdefault(name, {})
                row, column = divmod(start, spec.shape[1])
                if row not in rows:
                    rows[row] = np.zeros(spec.shape[1], dtype='<f4')
                else:
                    rows[row][column:column + count] = 0.
            else:
                existing = self.remainders.get(name)
                if existing is None:
                    if dense_allocator is not None:
                        existing = dense_allocator(spec.shape, dtype='<f4')
                        existing.fill(0.)
                    else:
                        existing = np.zeros(spec.shape, dtype='<f4')
                    self.remainders[name] = existing
                else:
                    existing.reshape(-1)[start:end] = 0.
        elif spec.sparse_rows:
            rows = self.remainders.setdefault(name, {})
            row, column = divmod(start, spec.shape[1])
            if row not in rows:
                rows[row] = np.zeros(spec.shape[1], dtype='<f4')
            rows[row][column:column + count] = remainder
        else:
            existing = self.remainders.get(name)
            if take_remainder and (existing is None or _owns_ram(existing)):
                remainder.flags.writeable = True
                self.remainders[name] = np.reshape(remainder, spec.shape, copy=False)
            else:
                if existing is None:
                    if dense_allocator is not None:
                        existing = dense_allocator(spec.shape, dtype='<f4')
                        existing.fill(0.)
                    else:
                        existing = np.zeros(spec.shape, dtype='<f4')
                    self.remainders[name] = existing
                existing.reshape(-1)[start:end] = remainder
        self._seen[name].append((start, end))
        receipt = self.transition['committed'][name]
        receipt['chunks'] += 1
        receipt['elements'] += count
        for key, value in zip(('changed_entries', 'requested_nonzero_entries', 'fresh_direction_nonzero_entries',
                               'remainder_before_squared', 'displacement_squared', 'remainder_squared'),
                              numbers[:6]):
            receipt[key] += value
        receipt['remainder_after_squared'] = receipt['remainder_squared']
        receipt['exact_in_f32'] &= numbers[6]
        self.transition['in_progress'] = None

    def finish(self):
        if self.status != 'installing':
            raise ValueError('no finishable installation')
        try:
            for name, spec in self.specs.items():
                actual = iter(sorted(self._seen[name]))
                for begin, end in self._ranges(spec, self._plans[name]):
                    while begin < end:
                        a, b = next(actual, (None, None))
                        if a != begin:
                            raise ValueError('installation has a missing span')
                        begin = b
        except BaseException:
            self.abort()
            raise
        self.status = 'complete'
        for receipt in self.transition['committed'].values():
            receipt['complete'] = True
        previous = self.model_identity
        self.iteration += 1
        self.model_identity = self._next_identity
        try:
            self._persist()
        except BaseException:
            self.iteration -= 1
            self.model_identity = previous
            for receipt in self.transition['committed'].values():
                receipt['complete'] = False
            self.status = 'installing'
            self.abort()
            raise
        self._close_native_writes()
        if self.journal is not None:
            self._native_write_path().unlink(missing_ok=True)
        return self.receipt()

    def import_legacy_remainders(self, record, folder, *, _restoring=False):
        """Extend a complete saved317 BF16/F32 remainder state without resetting it.

        Caller first restores the matching native overrides/base seed and supplies
        that exact legacy model_identity. The old layout, payload hash and shape
        are checked; only those saved slots are populated, all new slots stay zero.
        """
        saved = record['accumulator']
        if (self.status != ('restoring' if _restoring else 'complete') or self.remainders or record.get('weight_state') != 'complete'
                or record.get('pending_install') is not None or not saved.get('complete')
                or saved.get('format') != 'bf16-fp32-remainder/1' or saved.get('dtype') != '<f4'
                or saved['model_identity'] != record['model_identity']
                or record['model_identity'] != self.model_identity or saved['iteration'] != record['update']):
            raise ValueError('legacy accumulator is incomplete or belongs to another state')
        path = _payload(folder, saved['file'])
        if path.stat().st_size != saved['bytes'] or _digest(path) != saved['sha256']:
            raise ValueError('legacy remainder payload hash/size differs')
        cursor, seen, loaded = 0, set(), {}
        with path.open('rb') as stream:
            for row in saved['layout']:
                spec = self.specs[row['name']]
                if (spec.name in seen or spec.sparse_rows or spec.native_type != 'bf16'
                        or list(spec.shape) != row['shape'] or row['offset_bytes'] != cursor
                        or row['bytes'] != spec.size * 4):
                    raise ValueError('legacy remainder layout differs')
                value = np.frombuffer(stream.read(row['bytes']), dtype='<f4').copy().reshape(spec.shape)
                if not np.isfinite(value).all():
                    raise ValueError('legacy remainder is nonfinite')
                loaded[spec.name] = value
                cursor += row['bytes']
                seen.add(spec.name)
        if cursor != saved['bytes'] or seen != {v['name'] for v in record['inventory']}:
            raise ValueError('legacy remainder inventory is incomplete')
        self.remainders = loaded
        self._remainder_revision += 1

    def restore_legacy(self, record, folder, *, expected_base_seed, sync):
        """Apply the original saved317 sparse BF16 overrides to its verified seed.

        The caller supplies a native memfd already loaded from expected_base_seed.
        The saved override payload is raw native uint16, in physical flat order;
        matching remainders are validated before any native write. New slots keep
        the native seed bytes and zero remainder. This is explicit, never resume.
        """
        if record['base_seed'] != expected_base_seed or self.base_identity != expected_base_seed or not callable(sync):
            raise ValueError('legacy override seed differs from the declared native seed')
        if self.iteration != record['update']:
            raise ValueError('legacy local iteration differs')
        if self.status not in ('complete', 'uninitialized'):
            raise ValueError('legacy restoration requires an explicit clean bootstrap state')
        self.status = 'restoring'
        self._persist()
        try:
            return self._restore_legacy(record, folder, sync=sync)
        except BaseException:
            self.status = 'incomplete'
            self._persist()
            raise

    def _restore_legacy(self, record, folder, *, sync):
        self.import_legacy_remainders(record, folder, _restoring=True)
        saved = record['overrides']
        path = _payload(folder, saved['file'])
        if _digest(path) != saved['sha256']:
            raise ValueError('legacy native override hash differs')
        with np.load(path, allow_pickle=False) as archive:
            expected_keys = {f'{kind}_{i}' for i in range(len(record['inventory'])) for kind in ('index', 'value')}
            if set(archive.files) != expected_keys:
                raise ValueError('legacy override array inventory differs')
            # Validate every array before the first write. Do not retain all70.
            for i, row in enumerate(record['inventory']):
                spec = self.specs[row['name']]
                indexes, values = archive[f'index_{i}'], archive[f'value_{i}']
                if (spec.native_type != 'bf16' or indexes.dtype != np.dtype('<i8')
                        or values.dtype != np.dtype('<u2') or indexes.ndim != 1
                        or values.shape != indexes.shape or len(indexes) != row['entries']
                        or np.any(indexes < 0) or np.any(indexes >= spec.size)
                        or np.any(indexes[1:] <= indexes[:-1])
                        or not np.isfinite(decode(values.tobytes(), 'bf16')).all()):
                    raise ValueError('invalid legacy sparse native overrides')
            self.status = 'restoring'
            self._persist()
            try:
                for i, row in enumerate(record['inventory']):
                    spec = self.specs[row['name']]
                    indexes, values = archive[f'index_{i}'], archive[f'value_{i}']
                    # Coalesce sorted index runs; bounded by chunk_elements.
                    cursor = 0
                    while cursor < len(indexes):
                        end = cursor + 1
                        while (end < len(indexes) and end - cursor < self.chunk_elements
                               and indexes[end] == indexes[end - 1] + 1):
                            end += 1
                        start = int(indexes[cursor])
                        raw = values[cursor:end].tobytes()
                        offset = spec.offset_bytes + start * spec.itemsize
                        _write(self.fd, offset, raw)
                        if _read(self.fd, offset, len(raw)) != raw:
                            raise OSError('legacy native override readback differs')
                        sync(spec.name, start, decode(raw, spec.native_type))
                        cursor = end
                self.status = 'complete'
                self._persist()
            except BaseException:
                self.status = 'incomplete'
                self._persist()
                raise

    @classmethod
    def restore(cls, fd, folder, *, specs, expected_base_identity, expected_model_identity,
                chunk_elements, sync, journal=None):
        """Explicit restore of a complete typed checkpoint onto its declared base.

        Validates all payload hashes/layout/finite values before the first native
        write. A failing native write or derivative callback leaves journal state
        incomplete. The supplied descriptor's bytes outside eligible spans must
        already be the verified declared base, established by the controller.
        """
        folder, specs = Path(folder), tuple(specs)
        record = json.loads((folder / 'state.json').read_text())
        inventory = [asdict(s) for s in specs]
        if (record.get('format') != FORMAT or not record.get('complete')
                or record.get('status') != 'complete' or not callable(sync)
                or record['base_identity'] != expected_base_identity
                or record['model_identity'] != expected_model_identity
                or _identity(record['inventory']) != _identity(inventory)
                or record['inventory_identity'] != _identity(inventory)):
            raise ValueError('checkpoint identity/inventory is incomplete or differs')
        self = cls(fd, specs, model_identity=expected_model_identity,
                   base_identity=expected_base_identity, iteration=record['iteration'],
                   chunk_elements=chunk_elements)  # no ready journal before validation
        if journal is not None and Path(journal).exists():
            raise ValueError('restore requires a new journal; preserve the existing partial record')
        paths = {}
        for kind in ('native', 'remainder'):
            info = record[kind]
            path = _payload(folder, info['file'])
            if path.stat().st_size != info['bytes'] or _digest(path) != info['sha256']:
                raise ValueError('checkpoint payload hash/size differs')
            paths[kind] = path
        if [r['name'] for r in record['layout']] != list(self.specs):
            raise ValueError('checkpoint physical layout inventory differs')
        at, rat = 0, 0
        with paths['native'].open('rb') as native, paths['remainder'].open('rb') as remaining:
            for row in record['layout']:
                spec = self.specs[row['name']]
                if row['offset_bytes'] != at or row['bytes'] != spec.nbytes:
                    raise ValueError('checkpoint native layout differs')
                for begin in range(0, spec.size, chunk_elements):
                    count = min(chunk_elements, spec.size - begin)
                    if not np.isfinite(decode(native.read(count * spec.itemsize), spec.native_type)).all():
                        raise ValueError('checkpoint native tensor is nonfinite')
                at += spec.nbytes
                info = row['remainder']
                if info['kind'] == 'zero':
                    continue
                ids = self._rows(spec, info['rows']) if spec.sparse_rows else None
                count = spec.size if ids is None else len(ids) * spec.shape[1]
                if (info['kind'] != ('rows' if spec.sparse_rows else 'dense')
                        or info['offset_bytes'] != rat or info['bytes'] != count * 4):
                    raise ValueError('checkpoint remainder layout differs')
                if ids is None:
                    # A controller may supply file-backed storage so a restored dense
                    # remainder is read once, straight into place, never held in RAM.
                    value = (dense_allocator or np.empty)(spec.shape, dtype='<f4')
                    view = memoryview(value).cast('B')
                    if remaining.readinto(view) != len(view) or not np.isfinite(value).all():
                        raise ValueError('invalid dense remainder')
                    self.remainders[spec.name] = value
                else:
                    values = {}
                    for r in ids:
                        value = np.frombuffer(remaining.read(spec.shape[1] * 4), dtype='<f4').copy()
                        if len(value) != spec.shape[1] or not np.isfinite(value).all():
                            raise ValueError('invalid sparse remainder')
                        values[r] = value
                    self.remainders[spec.name] = values
                rat += info['bytes']
        if at != record['native']['bytes'] or rat != record['remainder']['bytes']:
            raise ValueError('checkpoint has unaccounted payload bytes')
        self.journal = None if journal is None else Path(journal)
        self.status = 'restoring'
        self.transition = dict(restored_from=str(folder), in_progress=None)
        self._persist()
        try:
            with paths['native'].open('rb') as native:
                for row in record['layout']:
                    spec = self.specs[row['name']]
                    for begin in range(0, spec.size, chunk_elements):
                        count = min(chunk_elements, spec.size - begin)
                        raw = native.read(count * spec.itemsize)
                        offset = spec.offset_bytes + begin * spec.itemsize
                        self.transition['in_progress'] = dict(name=spec.name, start=begin)
                        self._persist()
                        _write(fd, offset, raw)
                        if _read(fd, offset, len(raw)) != raw:
                            raise OSError('restored native span differs')
                        sync(spec.name, begin, decode(raw, spec.native_type))
            self.status, self.transition = 'complete', record.get('transition')
            self._persist()
            return self
        except BaseException:
            self.status = 'incomplete'
            self._persist()
            raise

    def checkpoint(self, folder):
        """Explicit exit/handoff only. Saves all eligible native bytes, no whole GGUF.

        Outside bytes are supplied by the declared base_identity on recovery.
        Incomplete checkpoints preserve evidence but are refused for recovery.
        A manifest is published last; an interrupted payload write is not complete.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        native_path, remainder_path = folder / 'native.bin', folder / 'remainder.f32'
        layout, at, rat = [], 0, 0
        with native_path.open('xb') as native, remainder_path.open('xb') as remaining:
            for name, spec in self.specs.items():
                row = dict(name=name, offset_bytes=at, bytes=spec.nbytes)
                for begin in range(0, spec.size, self.chunk_elements):
                    count = min(self.chunk_elements, spec.size - begin)
                    native.write(_read(self.fd, spec.offset_bytes + begin * spec.itemsize, count * spec.itemsize))
                at += spec.nbytes
                value = self.remainders.get(name)
                row['remainder'] = dict(kind='zero')
                if value is not None:
                    ids = sorted(value) if spec.sparse_rows else None
                    row['remainder'] = dict(kind='rows' if spec.sparse_rows else 'dense',
                                            offset_bytes=rat, rows=ids)
                    arrays = (value[r] for r in ids) if ids is not None else (value,)
                    for array in arrays:
                        remaining.write(memoryview(np.ascontiguousarray(array, dtype='<f4')).cast('B'))
                        rat += array.nbytes
                    row['remainder']['bytes'] = rat - row['remainder']['offset_bytes']
                layout.append(row)
            native.flush(); os.fsync(native.fileno())
            remaining.flush(); os.fsync(remaining.fileno())
        result = dict(self.receipt(), inventory=self.inventory, layout=layout,
                      complete=self.status == 'complete', native=dict(file=native_path.name, bytes=at, sha256=_digest(native_path)),
                      remainder=dict(file=remainder_path.name, bytes=rat, sha256=_digest(remainder_path)))
        path = folder / 'state.json'
        with path.open('x') as f:
            json.dump(result, f, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
        return result


def _payload(folder, name):
    if Path(name).name != name:
        raise ValueError('payload must be beside its checkpoint')
    return Path(folder) / name
