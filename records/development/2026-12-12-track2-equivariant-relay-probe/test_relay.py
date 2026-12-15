"""Behavioral contracts for offline arithmetic, not a model training test."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from graph import split_effects, histories, keyed_mix

class Tests(unittest.TestCase):
    def test_query_and_direct_sum_with_nonlinear_interaction(self):
        x,y,a,b=[torch.tensor([[float(k)]]) for k in [1,3,2,-1]]
        f=lambda z:z*z
        v=split_effects(x,y,a,b,f)
        self.assertTrue(torch.equal(v['read']+v['direct']+v['carry'],y+b+f(y+b)-x-a-f(x+a)))
        self.assertEqual(v['interaction'].item(),-12)
        self.assertEqual(v['read_first'].item(),-12)
        self.assertEqual(v['direct_first'].item(),16)
        for t in split_effects(x,x,a,a,f).values():self.assertEqual(t.item(),0.)

    def test_multiple_histories_share_only_identical_causal_prefixes(self):
        ids=[[2,3,5],[2,3,8],[2,8,5],[2,3]]
        ind,last,rows,pos=histories(ids)
        self.assertEqual(len(rows),6)
        self.assertEqual(len(set(last.tolist())),4)
        for i,h in enumerate(ids):
            self.assertEqual(rows[ind[i,:len(h)]].tolist(),h)
            self.assertEqual(pos[last[i]].item(),len(h)-1)

    def test_masked_reads_ignore_padding_and_preserve_signed_kernel(self):
        k=torch.tensor([[[1.,0.],[0.,1.],[9.,9.]]])
        v=torch.tensor([[[1.,0.],[0.,1.],[9.,9.]]])
        q=torch.tensor([[[2.,0.],[0.,2.]]])
        mix,scores=keyed_mix(q,k,v,torch.tensor([1]))
        torch.testing.assert_close(mix.view(2,2),torch.softmax(torch.eye(2)*2,dim=1))
        self.assertTrue(torch.isneginf(scores[:,:,-1]).all())
if __name__=='__main__':unittest.main()
