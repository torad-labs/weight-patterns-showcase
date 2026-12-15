"""Local probe: no masks touch A; both backgrounds and both anchors matter."""
import torch
from probe import paired_masks, order, describe
q=torch.arange(4*8,dtype=torch.float64).reshape(4,8,1)
both=paired_masks(q,0)
assert both.shape==(2,256,4,8,1)
assert torch.equal(both[0,0],q) and torch.equal(both[1,0],q)
assert torch.equal(both[0,-1],q[[0,0,2,2]])
assert torch.equal(both[1,-1],q[[1,1,3,3]])
assert torch.equal(paired_masks(q,1)[0,-1],q[[0,1,0,1]])
assert torch.equal(both[0,2,:,1],q[[0,0,2,2],1])
assert torch.equal(both[0,2,:,0],q[:,0])
v=torch.tensor([[0.],[2.],[3.],[4.]])
assert order(v).tolist()==[1.,1.]
# Low passes but the other background reverses.
v=torch.tensor([[0.],[2.],[3.],[1.]])
assert order(v).tolist()==[1.,-1.]
m=torch.ones(2,256,2)
m[:,0]=-1
m[1,1,0]=-1
m[:,:,1]=0.
assert describe(m)['min_count'] is None
m[:,:,1]=1.
ans=describe(m)
assert ans['min_count']==1 and ans['minimal_masks']==[2,4,8,16,32,64,128]
print("four corners, head indexing, ties, two anchors and unequal backgrounds passed")
