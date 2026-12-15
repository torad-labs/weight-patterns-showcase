"""Finite witnesses: one covarying nuisance and two requests for different vector actions."""
import unittest
import torch


class TestAction(unittest.TestCase):
    def test_exact_innovation_and_metric_minimum(self):
        from action import conditional
        d = torch.float64
        x = torch.tensor([[1,1,0,0],[1,0,1,0]],dtype=d)
        c = torch.tensor([[1,0,0,0]],dtype=d)
        u = torch.tensor([[1,2],[-1,3]],dtype=d)
        m = torch.tensor([[2,1,0,0],[1,3,0,1],[0,0,2,0],[0,1,0,2]],dtype=d)
        dw = conditional(x,u,m,c)
        # For fixed first three rows, 2 w4 + w2 = 0 at the minimum.
        want = torch.tensor([[0,0],[1,2],[-1,3],[-.5,-1]],dtype=d)
        torch.testing.assert_close(dw,want)
        torch.testing.assert_close(c @ dw, torch.zeros_like(c @ dw))
        torch.testing.assert_close(x @ dw, u)

    def test_same_input_cannot_be_updated_and_held(self):
        from action import conditional
        x = torch.eye(2,dtype=torch.float64)
        with self.assertRaises(torch.linalg.LinAlgError):
            conditional(x[:1],x[:1],x,x[:1])

    def test_queries_correct_only_the_unexplained_residual(self):
        from action import coupled
        # g_o and g_q coincide on row one. A second row demands q alone.
        o = torch.tensor([[1.],[0.]],dtype=torch.float64)
        q = torch.tensor([[1.],[1.]],dtype=torch.float64)
        b = torch.tensor([1.,2.],dtype=torch.float64)
        a,z = coupled(o,q,b)
        # Unique least squares solution for identity regularization:
        # 2a + z = 1, a + 3z = 3.
        torch.testing.assert_close(a,torch.zeros_like(a))
        torch.testing.assert_close(z,torch.ones_like(z))


if __name__=='__main__':
    unittest.main()
