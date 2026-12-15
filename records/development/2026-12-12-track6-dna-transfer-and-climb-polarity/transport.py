"""Computation-only regional substitutions and complete crossed X20 inputs."""
import sys,time,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study6 import H,V,GRAPH,ROOT,II,stage,read,save,reopen
from replay5 import choice,maps,archive,O,F,END
from graph import torch,np,layout,histories,Layer,Prefix,D,H as HEADS,tensor,F as fn

WINDOW=layout['sliding_window']
def masks():return [*range(64),'add24','drop24']
def active(m,i,t):return choice(str(m),i,O if t=='O' else F)=='best'
def routes():
    # X source, bank source, receiving weight mask, donor mask for clamped writes, window.
    rows={}
    for b in (0,62):
        rows[f'{b}.X']=(b+1,b,b,None,None)
        rows[f'{b}.K']=(b,b+1,b,None,None)
        rows[f'{b}.mid_on']=(b,b,b,b+1,'mid')
        rows[f'{b}.mid_off']=(b+1,b+1,b+1,b,'mid')
    for w in ('mid','late'):
        rows['full.'+w+'_on']=(0,0,0,63,w)
        rows['full.'+w+'_off']=(63,63,63,0,w)
    return rows

def local_mask(pos,width):
    diff=pos[:,None]-pos[None,:]
    return (diff>=0)&(diff<width)

class History:
    """Deduplicate causal positions, using one maximal parent history per branch.
    Never truncate long branches: local causal band only on windowed readers.
    """
    rotate=Prefix.rotate
    side=Prefix.side
    def __init__(self,p,ids):
        index,self.last,self.ids,self.pos=histories(ids)
        self.index=index;self.end=self.pos[self.last]
        parents=set()
        for row,seq in zip(index,ids):parents.update(row[:len(seq)-1].tolist())
        self.maximal=torch.tensor([i for i,x in enumerate(self.last.tolist()) if x not in parents])
        self.route=index[self.maximal]
        self.owner=torch.from_numpy(np.unique(self.route.numpy(),return_index=True)[1])
        assert torch.equal(self.route.flatten()[self.owner],torch.arange(len(self.ids)))
        self.u,self.rev=torch.unique(self.ids,return_inverse=True)
        self.embed=tensor(p,'token_embd',self.u.numpy())*np.sqrt(D)
        self.shared=tensor(p,'per_layer_model_proj');self.gain=tensor(p,'per_layer_proj_norm')
        self.per=tensor(p,'per_layer_token_embd',self.u.numpy());self.n=self.per.shape[1]//END
        self.rope=tensor(p,'rope_freqs')
        self.scale=[float(p.gg.fields['gemma4.rope.freq_base'+s].contents()) for s in ('','_swa')]
        self.eps=p.eps
        n=index.shape[1];delta=self.end[:,None]-torch.arange(n)
        self.mask={True:((delta<0)|(delta>=WINDOW))[:,None,:],False:(delta<0)[:,None,:]}
        self.band=local_mask(torch.arange(n),WINDOW) if n>WINDOW else None

    def mix_all(self,l,q,k,v):
        mask=self.band if layout['layers'][l.l]['windowed'] else None
        idx=self.route
        out=torch.empty((idx.numel(),HEADS*q.shape[-1]),dtype=q.dtype)
        for j in range(0,len(idx),HEADS):
            ri=idx[j:j+HEADS]
            Q=q[ri].transpose(1,2)
            K=k[ri][:,None].expand(-1,HEADS,-1,-1)
            V=v[ri][:,None].expand_as(K)
            y=fn.scaled_dot_product_attention(Q,K,V,attn_mask=mask,is_causal=mask is None,scale=1.)
            out[j*idx.shape[1]:(j+len(ri))*idx.shape[1]]=y.transpose(1,2).reshape(-1,out.shape[-1])
        return out[self.owner]
    def read(self,l,x,banks):
        k,v=banks[l.src]
        scores=l.query(x,self.end)@k.transpose(1,2)
        scores.masked_fill_(self.mask[layout['layers'][l.l]['windowed']],-torch.inf)
        return l.write((scores.softmax(-1)@v).flatten(1))

def early(h,packs,mask):
    x=h.embed[h.rev];banks={}
    for n in range(20):
        l=Layer(h,n,packs['stock'],packs['best'] if mask==3 else None,'stock' if mask!=3 else 'alt')
        if mask in (1,2):
            l=next(maps(l,packs,n,[str(mask)]))[1]
        if n<=14:
            k,v=l.bank(x)
            if n in (13,14):banks[n]=(k[h.index],v[h.index])
        if n<14:
            a=l.write(h.mix_all(l,l.query(x,h.pos),k,v))
            if n==0:zero=a[h.last]
        else:
            if n==14:x=x[h.last]
            a=h.read(l,x,banks)
        x=l.exit(x+a+l.ffn(x+a),h.side(n,n<14))
    return x,banks,zero

def post(h,packs,prefix):
    jobs={m:(m if isinstance(m,int) else (0 if m=='add24' else 63),
             m if isinstance(m,int) else (0 if m=='add24' else 63),m,None,None) for m in masks()}
    jobs.update(routes());labels=list(jobs)
    states={t:prefix[a%4][0] for t,(a,*_) in jobs.items()}
    mid={t:torch.zeros_like(v) for t,v in states.items()}
    late=dict(mid);arr={}
    for i in range(20,END):
        base=Layer(h,i,packs['stock'],None,'stock')
        layers={(active(k,i,'O'),active(k,i,'F')):v for k,v in maps(base,packs,i,['0','21','42','63'])}
        side=h.side(i,False);writes={}
        for t,(a,b,m,other,hold) in jobs.items():
            if i<27 and type(t)==int and t>=16:
                prev=t%16
                states[t]=states[prev];mid[t]=mid[prev];late[t]=late[prev];writes[t]=writes[prev]
                continue
            l=layers[active(m,i,'O'),active(m,i,'F')]
            x=states[t];u=h.read(l,x,prefix[b%4][1])
            fixed=(hold=='mid' and i<=26) or (hold=='late' and 29<=i<=33)
            f=writes[other] if fixed else l.ffn(x+u)
            states[t]=l.exit(x+u+f,side)
            writes[t]=f
            mid[t]=(mid[t]+f if i<=26 else mid[t])*l.scale
            late[t]=(late[t]+f if 29<=i<=33 else late[t])*l.scale
        if i in (26,34):
            arr['exit'+str(i)]=torch.stack([states[t] for t in labels])
    for name,data in (('mid',mid),('late',late)):
        for t,(_,_,_,other,hold) in routes().items():
            if hold==name:assert torch.equal(data[t],data[other])
        arr[name]=torch.stack([data[t] for t in labels])
    return arr

def groups(histories0):
    # Bound the attention and map workspace using the previous admitted trace panel size.
    capacity=read(II/'inputs.json')['ids']
    limit=sum(map(len,capacity))
    group=[]
    for i in sorted(range(len(histories0)),key=lambda i:len(histories0[i])):
        n=len(histories0[i])
        if group and (len(group)+1)*n>limit:
            yield group;group=[]
        group.append(i)
    if group:yield group

def run(family):
    start=time.monotonic();rows=read(H/(family+'-ids.json'))
    p=reopen('stock');tags=['best','current'];revised={t:reopen(t) for t in tags}
    partitions=[];order=[];pieces={t:[] for t in tags}
    for group in groups(rows):
        order.extend(group);h=History(p,[rows[i] for i in group])
        original=early(h,dict(stock=p),0);prior=None
        for t in tags:
            packs=dict(stock=p,best=revised[t])
            prefix=[original]+[early(h,packs,m) for m in (1,2,3)]
            assert all(torch.equal(v[2],original[2]) for v in prefix)
            arms=post(h,packs,prefix)
            arms['X20']=torch.stack([v[0] for v in prefix])
            arms['control']=original[2]
            if prior is not None:
                for k in arms:assert torch.equal(prior[k][0],arms[k][0])
            prior=arms;pieces[t].append(arms)
            del prefix
            print(family,len(order),len(rows),t,round(time.monotonic()-start,1),flush=True)
        partitions.append(dict(count=len(group),unique=len(h.ids),maximum=int(h.end.max())+1))
    ix=torch.argsort(torch.tensor(order))
    for t in tags:
        def joined(k):
            if k=='control':return torch.cat([a[k] for a in pieces[t]])[ix]
            return torch.cat([a[k] for a in pieces[t]],dim=1)[:,ix]
        archive(H/(family+'-'+t+'.npz'),{k:joined(k) for k in pieces[t][0]})
    save(H/(family+'-internal.json'),dict(arms=[str(k) for k in [*masks(),*routes()]],
        routes=routes(),partitions=partitions,control_exact=True,cross_checkpoint_stock_exact=True,
        seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

if __name__=='__main__':
    key=sys.argv[1]
    paths=[Path(__file__),H/'test_compare.py',V/'replay5.py',II/'inputs.json',H/'contexts.md',H/(key+'-ids.json'),
           ROOT/'dependencies/llama.cpp-f089c9c/src/llama-hparams.h',*GRAPH]
    with stage('replay-'+key,paths),torch.inference_mode():run(key)
