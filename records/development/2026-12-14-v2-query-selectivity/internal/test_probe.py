"""Examples with known output-side, input-side and missing-late support."""
import torch
from probe import support, inspect_space, round_radius, mask
x=torch.tensor([[1.,0.],[0.,2.]],dtype=torch.float64)
e=torch.tensor([[1.,0.]],dtype=torch.float64)
empty=support(e*0)
assert empty.shape==(2,0)
u=support(e)
s=inspect_space(x,torch.zeros_like(x),u,u)
assert s['joint_sq']==1 and s['gap']>0
assert inspect_space(x,torch.zeros_like(x),empty,u)['joint_sq']==0
assert inspect_space(x,3*torch.ones_like(x),u,u)['gap']<0
z=torch.tensor([-2.,0.,.5,1.],dtype=torch.float64)
r=round_radius(z)
assert r[0]>1/128 and r[3]>1/256 and r[2]<1/256 and r[1]>0
assert torch.equal(mask(torch.arange(4),4,2),torch.tensor([
    [1,0,0,0],[1,1,0,0],[0,1,1,0],[0,0,1,1]],dtype=torch.bool))
print('two-sided energy, missing span, rounding witness and causal window passed')
