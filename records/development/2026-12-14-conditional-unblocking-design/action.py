"""Synthetic linear algebra only, with simulator input rows. Never opens a model."""
import torch


def conditional(x, requests, metric, controls):
    """M-minimum row map, for independent request and control rows only."""
    xx = torch.linalg.solve(metric,x.T)
    if controls is not None:
        cc = torch.linalg.solve(metric,controls.T)
        xx = xx - cc @ torch.linalg.solve(controls @ cc,controls @ xx)
    return xx @ torch.linalg.solve(x @ xx, requests)


def coupled(o, q, b):
    """Unit-ridge normal equation in metric coordinates, tiny exact witness only."""
    a = o.T @ o + torch.eye(o.shape[1],dtype=o.dtype)
    cross = o.T @ q
    d = q.T @ q + torch.eye(q.shape[1],dtype=q.dtype)
    alone = torch.linalg.solve(a,o.T @ b)
    t = torch.linalg.solve(a,cross)
    z = torch.linalg.solve(d-cross.T@t,q.T@b-cross.T@alone)
    return alone-t@z,z
