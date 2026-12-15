import errno
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch.autograd import forward_ad

from pipeline.weight_edit import host_pages


class HostPagesTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.folder = Path(self.temporary.name)
        self.store = host_pages.Store(self.folder, 'fixture')

    def tearDown(self):
        self.store.close()
        self.temporary.cleanup()

    def test_released_arrays_read_back_their_exact_bytes(self):
        values = np.random.default_rng(0).standard_normal((300, 70)).astype('<f4')
        values[0, 0], values[0, 1] = -0., np.float32(1e-42)   # signed zero and a subnormal keep their bits
        first, second = self.store.array(values.shape), self.store.array((5,), '<f8')
        np.copyto(first, values)
        second[:] = np.arange(5)
        host_pages.release(first, second)
        self.assertEqual(first.tobytes(), values.tobytes())
        self.assertEqual(second.tolist(), [0., 1., 2., 3., 4.])
        self.store.release()
        first[1, 1] = 7.
        host_pages.release(first)
        values[1, 1] = 7.
        self.assertEqual(first.tobytes(), values.tobytes())
        # Each array starts on its own page of the one file, so letting one go never touches another.
        self.assertEqual(host_pages.location(first), (self.store.path.name, 0))
        self.assertEqual(host_pages.location(second)[1] % host_pages.PAGE, 0)
        self.assertEqual(self.store.path.stat().st_size, self.store.size)

    def test_fresh_arrays_are_zero_and_empty_ones_need_no_file(self):
        self.assertFalse(self.store.array((4, 4)).any())
        empty = self.store.array((0, 3))
        self.assertEqual(empty.shape, (0, 3))
        self.assertIsNone(host_pages.location(empty))
        self.assertEqual(self.store.size, host_pages.PAGE)

    def test_ordinary_memory_is_left_alone(self):
        value, tensor = np.arange(6.), torch.arange(6.)
        host_pages.release(value, tensor, None, 'text')
        host_pages.prefetch(value, tensor)
        self.assertIsNone(host_pages.location(value))
        self.assertIsNone(host_pages.location(tensor))
        self.assertEqual(value.tolist(), tensor.tolist())

    def test_views_and_tensors_are_found_inside_their_array(self):
        tensor = self.store.tensor((6, 4))
        tensor.copy_(torch.arange(24.).view(6, 4))
        view = tensor[2:5, 1:]
        self.assertEqual(host_pages.location(view.numpy()), (self.store.path.name, 2 * 4 * 4 + 4))
        self.assertEqual(host_pages.location(view), (self.store.path.name, 0))   # a tensor is found by its storage
        host_pages.release(view)
        host_pages.prefetch(tensor)
        self.assertEqual(tensor.flatten().tolist(), list(range(24)))

    def test_a_reset_store_keeps_arrays_already_handed_out(self):
        old = self.store.array((3,))
        old[:] = (1., 2., 3.)
        path = self.store.path
        self.store.reset()
        self.assertFalse(path.exists())
        self.assertNotEqual(self.store.path, path)
        self.assertEqual(self.store.size, 0)
        host_pages.release(old)   # no longer the store's, so nothing happens
        self.assertIsNone(host_pages.location(old))
        self.assertEqual(old.tolist(), [1., 2., 3.])
        new = self.store.array((3,))
        self.assertFalse(new.any())
        self.assertEqual(old.tolist(), [1., 2., 3.])

    def test_the_file_is_the_sum_of_its_arrays_whole_pages_in_any_order(self):
        sizes = [(3,), (host_pages.PAGE // 4 + 1,), (0, 7), (host_pages.PAGE // 4,), (5, 1000)]
        arrays = [self.store.array(shape) for shape in sizes]
        arrays[-1][-1, -1] = 5.
        host_pages.release(*arrays)
        wanted = host_pages.file_bytes(a.nbytes for a in arrays)
        self.assertEqual(wanted, (1 + 2 + 0 + 1 + 5) * host_pages.PAGE)
        self.assertEqual((self.store.size, self.store.path.stat().st_size), (wanted, wanted))
        self.assertEqual(wanted, host_pages.file_bytes(a.nbytes for a in reversed(arrays)))
        self.assertEqual(host_pages.location(arrays[1]), (self.store.path.name, host_pages.PAGE))
        self.assertEqual(float(arrays[-1][-1, -1]), 5.)

    def test_more_arrays_than_the_default_descriptor_limit_can_be_open(self):
        arrays = [self.store.array((1,)) for _ in range(1100)]
        arrays[-1][0] = 3.
        self.store.release()
        self.assertEqual(float(arrays[-1][0]), 3.)

    def test_forward_mode_duals_keep_and_release_both_file_backed_parts(self):
        weight, step = self.store.tensor((4, 3)), self.store.tensor((4, 3))
        weight.copy_(torch.arange(12.).view(4, 3))
        step.fill_(.5)
        with forward_ad.dual_level():
            dual = forward_ad.make_dual(weight, step)
            primal, tangent = forward_ad.unpack_dual(dual)
            # Neither part is copied: the dual is the two stored arrays.
            self.assertEqual(host_pages.location(primal), host_pages.location(weight))
            self.assertEqual(host_pages.location(tangent), host_pages.location(step))
            host_pages.release(dual)
            moved = forward_ad.unpack_dual(dual.to(torch.float64) * 2)
            self.assertEqual(moved.primal.flatten().tolist(), [2. * n for n in range(12)])
            self.assertEqual(moved.tangent.flatten().tolist(), [1.] * 12)
        host_pages.release(weight, step)
        self.assertEqual(weight.flatten().tolist(), list(range(12)))

    def test_a_released_page_stays_cached_and_an_ordinary_read_of_the_file_sees_it(self):
        values = (np.arange(3 * host_pages.PAGE) % 251).astype('<u1').reshape(3, -1)
        self.store.array((7,))   # an array before it, so the one read sits at an offset in the file
        stored = self.store.array(values.shape, '<u1')
        np.copyto(stored, values)
        host_pages.release(stored)
        _, offset = host_pages.location(stored)
        # A read that may not wait for the disk: it is answered only from the page cache. The changed
        # pages were never forced to the file, and other code reading the file still gets them.
        cached = bytearray(values.nbytes)
        try:
            count = os.preadv(self.store.fd, [cached], offset, os.RWF_NOWAIT)
        except BlockingIOError:
            self.fail('a released page left the page cache')
        except OSError as error:
            if error.errno != errno.EOPNOTSUPP:
                raise
            self.skipTest('this filesystem answers no read that may not wait')
        self.assertEqual((count, bytes(cached)), (values.nbytes, values.tobytes()))
        self.assertEqual(self.store.path.read_bytes()[offset:offset + values.nbytes], values.tobytes())
        self.assertEqual(stored.tobytes(), values.tobytes())

    def test_sync_leaves_values_and_released_arrays_as_they_were(self):
        stored = self.store.array((5, 3))
        stored[:] = np.arange(15, dtype='<f4').reshape(5, 3)
        host_pages.release(stored)
        self.store.sync()
        self.assertEqual(stored.tolist(), np.arange(15, dtype='<f4').reshape(5, 3).tolist())
        self.assertEqual(os.fstat(self.store.fd).st_size, self.store.size)


if __name__ == '__main__':
    unittest.main()
