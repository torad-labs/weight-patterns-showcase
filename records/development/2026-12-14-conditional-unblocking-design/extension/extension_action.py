"""Row-coordinate extension of the fixed intervention, not a learned target."""
import torch


def retain(x, controls, proposal):
    rows = torch.cat([x,controls])
    error = torch.cat([torch.zeros_like(x @ proposal), -(controls @ proposal)])
    return proposal + rows.T @ torch.linalg.solve(rows @ rows.T, error)
