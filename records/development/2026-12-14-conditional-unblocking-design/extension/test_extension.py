"""The experiment changes only the unobserved component of the proposal."""
import torch
from extension_action import retain

# First coordinate is the requested action, second is intact; third unseen.
x,c=torch.eye(3,dtype=torch.float64)[:2].split(1)
d=torch.tensor([[3.,4.],[5.,6.],[7.,8.]],dtype=torch.float64)
z=retain(x,c,d)
torch.testing.assert_close(z,torch.tensor([[3.,4.],[0.,0.],[7.,8.]],dtype=torch.float64))
print("unseen component retained, fitting controls null, requested action unchanged")
