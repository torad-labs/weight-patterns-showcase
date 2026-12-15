from probe import complete, anchors, margins
import torch
rows=[[4,5,6],[7,5,6],[4,5,8]]
assert complete(rows,0,2)==[[4,5,6],[7,5,6],[4,5,8],[7,5,8]]
assert rows[0]==[4,5,6]
bad=[[4,5,6],[7,8,6],[4,5,8]]
try:
    complete(bad,0,2)
except ValueError:
    pass
else:
    raise AssertionError('an unrelated slot changed')
x=torch.arange(16)
# 00,10,01,11: fix drop high by choosing 10,10,11,11 per receiver.
assert anchors(x,0,1).tolist()==[1,1,3,3,5,5,7,7,9,9,11,11,13,13,15,15]
assert anchors(x,1,0).tolist()==[0,1,0,1,4,5,4,5,8,9,8,9,12,13,12,13]
t=torch.tensor([0.,2.,3.,4.,0.,3.,2.,4.]).view(8,1)
assert margins(t).tolist()==[[[-1.,-1.],[-1.,-1.]]]
print('two independent changes, both anchors and role order checked')
