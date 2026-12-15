"""Synthetic CPU row layout probe; no file I/O, model, experiment or accelerator."""
from statistics import median
from time import perf_counter_ns
import numpy as np


def rows_old(a, axis):
    return np.stack([np.take(a, p, axis=axis).ravel(order="F")
                     for p in range(a.shape[axis])])


def rows_block(a, axis):
    # Remaining axes in their original order; F-flatten exactly as _values does.
    v = np.moveaxis(a, axis, -1).reshape(-1, a.shape[axis], order="F").T
    out = np.empty(v.shape, dtype=a.dtype, order="C")
    out[:] = v
    return out


def timed(fn, a, axis):
    times = []
    for _ in range(5):
        t = perf_counter_ns()
        fn(a, axis)
        times.append((perf_counter_ns() - t) / 1e6)
    return median(times)


if __name__ == "__main__":
    rng = np.random.default_rng(21)
    print("NumPy", np.__version__, "median milliseconds / block")
    for shape, axis in [((1536, 1), 1), ((1536, 64), 1), ((1536, 256), 1),
                        ((24, 64, 64), 1), ((64, 24, 64), 0)]:
        bits = rng.integers(0, 2**32, np.prod(shape), dtype=np.uint32)
        bits[:6] = [0, 0x80000000, 1, 0x7fc00001, 0x7f800000, 0xff800000]
        a = bits.view(np.float32).reshape(shape, order="F")
        before, after = rows_old(a, axis), rows_block(a, axis)
        assert np.array_equal(before.view(np.uint32), after.view(np.uint32))
        print(shape, axis, f"take/stack={timed(rows_old, a, axis):.4f}",
              f"block/copy={timed(rows_block, a, axis):.4f}", "bytes=equal")
