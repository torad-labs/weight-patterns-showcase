"""Synthetic law checks. No checkpoint, cohort, or answer text."""
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay import merge_io, sources, crossed, ROLES, ROUTES, pack_late
from measures import cells, effects, role_gap, exchange, factorial, summarize


class ReceiverControl(unittest.TestCase):
    def test_angle_and_radial_motion_are_different_channels(self):
        x = torch.tensor([[3., 4.], [3., 4.], [0., 0.]])
        y = torch.tensor([[6., 8.], [-4., 3.], [0., 0.]])
        t = merge_io(x, y)
        self.assertTrue(torch.equal(t[:, -2:], torch.tensor([[5., 10.], [5., 5.], [0., 0.]])))
        self.assertTrue(torch.equal(t[0, :2], torch.zeros(2)))
        self.assertAlmostEqual(float(t[0, 2]), np.log(2), places=6)
        self.assertTrue(torch.allclose(t[1, :3], torch.tensor([-1.4, -.2, 0.])))
        self.assertTrue(torch.equal(t[2], torch.zeros(5)))

    def test_sources_use_same_cue_both_banks_keys_and_values(self):
        x = torch.arange(16)[:, None]
        kv = {i: tuple((1000*i + 100*j + x[:, None] * 5 + torch.arange(5)[None, :, None])
                       for j in (0, 1)) for i in (13, 14)}
        for mask in range(8):
            h, banks = sources(x, kv, format(mask, '03b'), 2)
            for row in range(16):
                self.assertEqual(int(h[row]), row if mask & 4 else row % 4)
                for bank in kv:
                    for j in range(2):
                        for p in range(5):
                            other = row if mask & (2 if p < 2 else 1) else row % 4
                            self.assertEqual(banks[bank][j][row,p], kv[bank][j][other,p])

    def test_unclamped_donors_are_reciprocal_and_clamp_ends_after_26(self):
        # A tiny nonlinear model. Every layer writes a different function of
        # the live state; returned writes distinguish donors from residuals.
        class Block:
            src = 13
            def read(self, x, bank):
                return bank[0].sum(1), None, None, None
            def ffn(self, a): return a.sin()
            def exit(self, b, side): return b + side
        x = torch.arange(16, dtype=torch.float32)[:,None] + 1
        kv = {i: (x[:, None].expand(-1, 3, -1), torch.zeros(16, 3, 1)) for i in (13, 14)}
        states = {code: sources(x, kv, owner, 1) for code, owner in ROLES.items()}
        for l in range(20, 28):
            prior = {k: a.clone() for k, (a, _) in states.items()}
            z, writes = crossed(Block(), l, states, torch.ones_like(x))
            for spec in ('010','111'):
                for key, donor, owner in [('H'+spec,'000',spec), ('I'+spec,spec,'000')]:
                    raw = prior[key] + states[owner][1][13][0].sum(1)
                    self.assertTrue(torch.equal(writes[key], writes[donor] if l <= 26 else raw.sin()))
                    self.assertTrue(torch.equal(states[key][0], (raw + writes[key]) + 1))
                    self.assertTrue(torch.equal(z[key][1], merge_io(raw, raw + writes[key])))
        a = np.stack([np.stack([v.numpy() for v in z[key]]) for key in ROUTES], axis=1)
        late = pack_late(a)
        self.assertEqual(late.shape[1], 136)
        for i, key in enumerate(ROUTES):
            self.assertTrue(np.array_equal(cells(late, i), a[:, i].reshape(2,4,4,-1)))

    def test_full_coordinate_change_is_not_a_change_in_length(self):
        from measures import metrics, readout
        # The A drop edge rotates and K translates. Edge lengths are fixed.
        def fixture(axis):
            q = np.zeros((70,16,5),dtype='f4')
            q[:,1+4,axis] = q[:,1+12,axis] = 1.
            q[:,2+8,2] = q[:,2+12,2] = -1.
            q[:,0::4,0] = axis
            # Both original corners and a copy of each mixed route
            return dict(early=q[:40],late=np.concatenate([q[40:]]+[q[40:,4:]]*10,1))
        actual = metrics(fixture(1),fixture(0))
        self.assertEqual(actual['111__change_G_turn'][0],0)
        self.assertEqual(actual['111__delta_G_turn'][0],np.sqrt(2.))
        self.assertEqual(actual['010__delta_level_turn'][0,0,0],1.)
        self.assertFalse(actual['010__delta_turn'][:,0].any())
        lines,counts = readout(actual)
        self.assertEqual(counts['111']['turn']['A_drop_both'],70)
        self.assertEqual(counts['010']['gain']['R_rise_both'],30)
        self.assertEqual(lines['factorial']['G'].shape,(30,7,4))

    def test_offsets_edges_and_interactions_do_not_alias(self):
        a = np.zeros((2,4,4,2))
        a[0,:,1,0] = [5, 8, 5, 10]
        a[0,:,2,1] = [7, 7, 9, 9]
        a[1] = a[0] + np.arange(4)[None,:,None] + np.arange(4)[:,None,None]
        np.testing.assert_array_equal(role_gap(a), [[3, 2], [3, 2]])
        E = effects(a)
        np.testing.assert_array_equal(E[0,1,:4,0], [3,5,0,2])
        np.testing.assert_array_equal(E[0,1,4:,0], [5,2,3])
        np.testing.assert_array_equal(E[0,2,:4,1], [0,0,2,2])
        q = summarize(a)
        self.assertEqual(q['gram'][0,1,0,1], 15)
        np.testing.assert_array_equal(q['gain'][0,2,:4], [0,0,2,2])
        np.testing.assert_array_equal(q['turn'][0,1,:4], [3,5,0,2])
        np.testing.assert_array_equal(exchange(2,10,6,7), [8,4,5,4,-1])
        c = {format(i,'03b'): i*i for i in range(8)}
        np.testing.assert_array_equal(factorial(c), [16,4,1,16,8,4,0])
        self.assertEqual(sum(factorial(c)), 49)


if __name__ == '__main__':
    unittest.main()
