"""Read-only, batched prefix arithmetic. No answers, logits or training; CPU only."""
import numpy as np
import torch
import torch.nn.functional as F
from record import read,ARCH
from pipeline.weight_edit.gemma4_trace_graph import apply_rope,rms_norm,gelu_exact

layout=read(ARCH)
H=layout['layers'][0]['heads']
D=layout['width']
SOURCES=(13,14)
EDGES=((13,15),(14,19),(15,16),(16,17),(19,24))
READERS=range(13,25)
ALT=('c1','c2')
OUT={'attn_output','ffn_down'}
INNER={'attn_k','attn_v','attn_q','ffn_gate','ffn_up'}

def histories(ids):
    # A trie: each distinct causal prefix has one residual row. Pad to gather
    # keys for a batched causal read; never consume a padded result.
    mapping={};rows=[];pos=[];last=[]
    idx=torch.zeros((len(ids),max(map(len,ids))),dtype=torch.long)
    for i,seq in enumerate(ids):
        route=[];parent=-1
        for j,num in enumerate(seq):
            pair=parent,num
            if pair not in mapping:
                mapping[pair]=len(rows);rows.append(num);pos.append(j)
            parent=mapping[pair];route.append(parent)
        idx[i,:len(seq)]=torch.tensor(route)
        last.append(parent)
    return idx,torch.tensor(last),torch.tensor(rows),torch.tensor(pos)

def tensor(p,k,i=...):
    t=p.ts[k+'.weight']
    if t.tensor_type.name=='F32':return torch.from_numpy(np.array(t.data[i],dtype='<f4',copy=True))
    assert t.tensor_type.name=='BF16'
    return torch.from_numpy(np.array(t.data.view('<u2')[i],copy=True)).view(torch.bfloat16).float()

def split_effects(x,y,a,b,f):
    """Cross incoming x/y with attention a/b. f returns a branch write, not x+f."""
    f00,f10,f01,f11=f(torch.cat([x+a,y+a,x+b,y+b])).chunk(4)
    first=b-a+f01-f00;last=b-a+f11-f10
    direct0=f10-f00;direct1=f11-f01
    return dict(carry=y-x,read_first=first,read_last=last,direct_first=direct0,
                direct_last=direct1,interaction=direct1-direct0,
                read=(first+last)*.5,direct=(direct0+direct1)*.5,
                output=(y-x)+(b-a)+(f11-f00),read_write=b-a)

def keyed_mix(q,k,v,end):
    scores=(q@k.transpose(-2,-1)).masked_fill(torch.arange(k.shape[1])[None,None,:]>end[:,None,None],-torch.inf)
    return (scores.softmax(-1)@v).flatten(1),scores

def unit(x):return F.normalize(x,dim=-1)
def io(x,y):
    return torch.cat((unit(y)-unit(x),torch.log(norm(y)/norm(x))[:,None]),1)
def norm(x):return torch.linalg.vector_norm(x,dim=-1)

class Prefix:
    def __init__(self,p,ids):
        self.index,self.last,self.ids,self.pos=histories(ids)
        assert self.index.shape[1]<=layout['sliding_window']
        # Use one owner's history for each unique row. Padding belongs to row 0;
        # column zero is always the first real row.
        ix=self.index.flatten()
        self.owner=torch.from_numpy(np.unique(ix.numpy(),return_index=True)[1])
        self.end=self.pos[self.last]
        self.u,self.rev=torch.unique(self.ids,return_inverse=True)
        self.embed=tensor(p,'token_embd',self.u.numpy())*np.sqrt(D)
        self.shared=tensor(p,'per_layer_model_proj')
        self.gain=tensor(p,'per_layer_proj_norm')
        self.per=tensor(p,'per_layer_token_embd',self.u.numpy())
        self.n=self.per.shape[1]//len(layout['layers'])
        self.rope=tensor(p,'rope_freqs')
        self.scale=[float(p.gg.fields['gemma4.rope.freq_base'+s].contents()) for s in ('','_swa')]
        self.eps=p.eps
    def side(self,l,all_rows):
        sl=slice(l*self.n,(l+1)*self.n)
        a=F.linear(self.embed,self.shared[sl])*(D**-.5)
        y=(rms_norm(a,self.gain,self.eps)+self.per[:,sl]*(self.n**.5))*(2**-.5)
        return y[self.rev if all_rows else self.rev[self.last]]
    def rotate(self,q,pos,l):
        n=q.shape[-1]
        local=layout['layers'][l]['windowed']
        base=torch.tensor(self.scale[int(local)],dtype=q.dtype)
        theta=pos[:,None]*(base.pow(-2.0/n)**torch.arange(n//2,dtype=q.dtype))
        if not local:theta=theta/self.rope
        if q.ndim==3:theta=theta[:,None,:]
        return apply_rope(q,theta.cos(),theta.sin())
    def all_mix(self,q,k,v):
        idx=self.index
        # Dense attention within a history, never across prompts. One head group
        # of histories at a time to bound the padded attention workspace.
        out=torch.empty((idx.numel(),H*q.shape[-1]),dtype=q.dtype)
        for a in range(0,len(idx),H):
            ii=idx[a:a+H]
            Q=q[ii].transpose(1,2)
            K=k[ii][:,None].expand(-1,H,-1,-1)
            V=v[ii][:,None].expand_as(K)
            mix=F.scaled_dot_product_attention(Q,K,V,is_causal=True,scale=1.)
            out[a*idx.shape[1]:(a+len(ii))*idx.shape[1]]=mix.transpose(1,2).reshape(-1,H*q.shape[-1])
        return out[self.owner]

class Layer:
    def __init__(self,h,l,p,other,mode):
        self.h,self.l=h,l
        self.src=layout['layers'][l]['source']
        def get(k):
            active=k in OUT or (mode=='inner' and k in INNER)
            return tensor(other if active and mode!='stock' else p,f'blk.{l}.{k}')
        self.A,self.Q,self.gq,self.O,self.go=[get(k) for k in
            ('attn_norm','attn_q','attn_q_norm','attn_output','post_attention_norm')]
        if self.src==l:
            self.K,self.gk,self.V=[get(k) for k in ('attn_k','attn_k_norm','attn_v')]
        self.fa,self.G,self.U,self.F,self.gf=[get(k) for k in
            ('ffn_norm','ffn_gate','ffn_up','ffn_down','post_ffw_norm')]
        self.gate,self.proj,self.gp,self.scale=[get(k) for k in ('inp_gate','proj','post_norm','layer_output_scale')]
    def bank(self,x):
        hn=rms_norm(x,self.A,self.h.eps)
        k=self.h.rotate(rms_norm(F.linear(hn,self.K),self.gk,self.h.eps),self.h.pos,self.l)
        v=rms_norm(F.linear(hn,self.V),None,self.h.eps)
        # Native bank representation, shared by every later local/global reader.
        return k.half().float(),v.half().float()
    def query(self,x,pos):
        h=rms_norm(x,self.A,self.h.eps)
        q=F.linear(h,self.Q).view(len(x),H,-1)
        return self.h.rotate(rms_norm(q,self.gq,self.h.eps),pos,self.l)
    def write(self,m,other=None):
        return rms_norm(F.linear(m,self.O if other is None else other),self.go,self.h.eps)
    def ffn(self,a):
        h=rms_norm(a,self.fa,self.h.eps)
        return rms_norm(F.linear(gelu_exact(F.linear(h,self.G))*F.linear(h,self.U),self.F),self.gf,self.h.eps)
    def exit(self,b,side):
        return (b+rms_norm(F.linear(gelu_exact(F.linear(b,self.gate))*side,self.proj),self.gp,self.h.eps))*self.scale
    def read(self,x,kv):
        q=self.query(x,self.h.end)
        mix,sc=keyed_mix(q,*kv,self.h.end)
        return self.write(mix),mix,sc,q

def forward(h,p,mode,other=None):
    """After block 13 compute block 14's bank, then only the final position.
    Blocks 15 onward cannot consume other residual positions, only these banks."""
    x=h.embed[h.rev]
    banks={};states={};control=None
    for l in range(max(READERS)+1):
        L=Layer(h,l,p,other,mode)
        if l<=14:
            k,v=L.bank(x)
            if l in SOURCES:banks[l]=(k[h.index],v[h.index])
        if l<14:
            q=L.query(x,h.pos)
            mix=h.all_mix(q,k,v)
            a=L.write(mix)
            side=h.side(l,True)
            ff=L.ffn(x+a)
            if l==0:control=a[h.last].clone()
            if l==13:
                end=h.last
                states[l]=dict(x=x[end],mix=mix[end],a=a[end],f=ff[end],side=side[end],q=q[end])
        else:
            if l==14:x=x[h.last]
            a,mix,sc,q=L.read(x,banks[L.src])
            side=h.side(l,False)
            ff=L.ffn(x+a)
            states[l]=dict(x=x,mix=mix,a=a,f=ff,side=side,q=q)
            if l==24:states[l]['scores']=sc
        x=L.exit(x+a+ff,side)
        del L
    return states,banks,control
