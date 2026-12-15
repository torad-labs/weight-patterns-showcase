"""A whole-trace loss on fixed original computation coordinates, with no tokens."""
import unittest

import torch

from pipeline.weight_edit import agreement_loss as loss

F = torch.float64


def trace(values):
    return torch.tensor(values, dtype=F).reshape(len(values), 1, -1)


def anchor(current, lower, upper, pairs, supported=None):
    return loss.anchor_loss(current, lower, upper, torch.tensor(pairs, dtype=torch.long), supported=supported, chunk=1)


class AgreementLossTests(unittest.TestCase):
    def test_successful_variation_does_not_hide_a_shared_component(self):
        bank = loss.original_bounds(torch.tensor([[[[0., -10., 1.]]], [[[0., 10., 1.]]], [[[0., 0., 1.]]]], dtype=F))
        lower, upper, supported = bank.excluding(None)
        current = trace([[2, 0, 1]]).requires_grad_()
        r = anchor(current, lower, upper, [[0, 0]], supported)
        self.assertAlmostEqual(loss.trace_loss([r]).item(), 4)
        self.assertFalse(r['agrees'])

    def test_inside_the_measured_band_has_zero_request(self):
        current = trace([[1, 3]]).requires_grad_()
        r = anchor(current, trace([[0, 2]]), trace([[2, 4]]), [[0, 0]])
        loss.trace_loss([r]).backward()
        self.assertTrue(r['agrees'])
        assert current.grad is not None
        self.assertEqual(current.grad.abs().sum().item(), 0)

    def test_one_recipient_is_excluded_without_rebuilding_the_band(self):
        bank = loss.original_bounds(torch.tensor([[[[0., 8.]]], [[[2., 6.]]], [[[4., 4.]]]], dtype=F))
        lower, upper, supported = bank.excluding(0)
        torch.testing.assert_close(lower, trace([[2, 4]]))
        torch.testing.assert_close(upper, trace([[4, 6]]))
        self.assertTrue(supported.all())

    def test_one_remaining_witness_is_unresolved_not_agreement(self):
        bank = loss.original_bounds(torch.tensor([[[[0., 0.]]], [[[1., 1.]]]], dtype=F))
        lower, upper, supported = bank.excluding(0)
        r = anchor(trace([[1, 1]]), lower, upper, [[0, 0]], supported)
        self.assertFalse(r['agrees'])
        self.assertEqual(r['supported_mass'], 0)
        with self.assertRaisesRegex(ValueError, 'supported'):
            loss.trace_loss([r])

    def test_duplicate_current_representation_does_not_change_reference_mass(self):
        ref = trace([[0, 0]])
        one = trace([[2, 3]]).requires_grad_()
        split = trace([[2, 3], [2, 3]]).requires_grad_()
        a = loss.trace_loss([anchor(one, ref, ref, [[0, 0]])])
        b = loss.trace_loss([anchor(split, ref, ref, [[0, 0], [0, 1]])])
        self.assertAlmostEqual(a.item(), b.item())
        a.backward()
        b.backward()
        assert one.grad is not None and split.grad is not None
        torch.testing.assert_close(one.grad[0], split.grad.sum(0))

    def test_many_to_one_does_not_average_away_reference_disagreement(self):
        current = trace([[0, 0]])
        ref = trace([[-1, 0], [1, 0]])
        r = anchor(current, ref, ref, [[0, 0], [1, 0]])
        self.assertAlmostEqual(loss.trace_loss([r]).item(), 1)
        self.assertEqual(r['outside_reference_events'], 2)

    def test_missing_reference_mass_does_not_become_a_comparable_whole_trace_loss(self):
        current = trace([[2, 0]])
        ref = trace([[0, 0], [0, 0]])
        r = anchor(current, ref, ref, [[0, 0]])
        self.assertAlmostEqual(r['supported_mass'], 0.5)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            loss.trace_loss([r])
        self.assertFalse(r['agrees'])
        self.assertEqual(r['missing_reference_events'], 1)

    def test_missing_current_computation_prevents_agreement(self):
        current = trace([[0, 0], [20, 0]])
        ref = trace([[0, 0]])
        r = anchor(current, ref, ref, [[0, 0]])
        self.assertEqual(r['numerator'].item(), 0)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            loss.trace_loss([r])
        self.assertEqual(r['missing_current_events'], 1)
        self.assertFalse(r['agrees'])

    def test_every_supplied_component_enters_the_one_loss(self):
        r = anchor(trace([[2, 3]]), trace([[0, 0]]), trace([[0, 0]]), [[0, 0]])
        self.assertAlmostEqual(loss.trace_loss([r]).item(), 13)

    def test_reference_axes_are_equally_weighted_not_pooled_by_length(self):
        current = trace([[2, 0], [2, 0]])
        a = anchor(current, trace([[0, 0]]), trace([[0, 0]]), [[0, 0], [0, 1]])
        b = anchor(current, trace([[1, 0], [1, 0]]), trace([[1, 0], [1, 0]]), [[0, 0], [1, 1]])
        self.assertAlmostEqual(loss.trace_loss([a, b]).item(), 2.5)

    def test_native_anchor_has_native_value_and_torch_derivative(self):
        x = torch.tensor([2.], dtype=F, requires_grad=True)
        y = loss.native_anchor(x.square(), torch.tensor([4.], dtype=F), torch.tensor([3.], dtype=F))
        self.assertEqual(y.item(), 3)
        y.backward()
        assert x.grad is not None
        self.assertEqual(x.grad.item(), 4)

    def test_full_graph_gradient_matches_split_observable_backpropagation(self):
        x = torch.tensor([[0.3, 1.2], [1.1, -0.2]], dtype=F)
        def forward(w):
            incoming = torch.softmax(x @ w @ x.T, -1) @ x
            outgoing = incoming + torch.tanh(incoming @ w)
            return outgoing.unsqueeze(1)
        ref = torch.zeros((2, 1, 2), dtype=F)
        pairs = [[0, 0], [1, 1]]
        w = torch.tensor([[0.6, -0.1], [0.2, 0.7]], dtype=F, requires_grad=True)
        z = forward(w)
        direct = torch.autograd.grad(loss.trace_loss([anchor(z, ref, ref, pairs)]), w)[0]
        w2 = w.detach().clone().requires_grad_()
        z2 = forward(w2)
        detached = z2.detach().requires_grad_()
        cotangent = torch.autograd.grad(loss.trace_loss([anchor(detached, ref, ref, pairs)]), detached)[0]
        split = torch.autograd.grad((z2 * cotangent).sum(), w2)[0]
        torch.testing.assert_close(split, direct, atol=1e-12, rtol=1e-12)
        self.assertTrue(torch.autograd.gradcheck(lambda q: loss.trace_loss([anchor(forward(q), ref, ref, pairs)]), (w,)))

    def test_nonfinite_and_invalid_intervals_are_not_closed(self):
        with self.assertRaisesRegex(ValueError, 'finite'):
            anchor(trace([[float('nan'), 0]]), trace([[0, 0]]), trace([[1, 1]]), [[0, 0]])
        with self.assertRaisesRegex(ValueError, 'lower'):
            anchor(trace([[0, 0]]), trace([[1, 1]]), trace([[0, 0]]), [[0, 0]])


if __name__ == '__main__':
    unittest.main()
