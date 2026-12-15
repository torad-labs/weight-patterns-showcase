"""Exact finite endpoint crossings on recorded input histories. Never installs weights."""
import sys,time,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from record import H,P,N,G,R,S,J,FAMILIES,study,Pack,read,save
from graph import torch,np,Prefix,Layer,EDGES,READERS,SOURCES,H as heads,split_effects,tensor,keyed_mix,norm
from collections import defaultdict

def margin(sc,ii,slots):
    a,b=slots.T
    return sc[ii,:,a]-sc[ii,:,b]

def distribution(x):
    return np.percentile(x,[0,25,50,75,100]).tolist()

def describe(values,pairs):
    a,b=pairs.T
    def n(x):return (x*x).sum(-1)
    dd={k:v[b].double()-v[a].double() for k,v in values.items()}
    out={k:n(v).numpy() for k,v in dd.items()}
    out['read_direct_dot']=(dd['read']*dd['direct']).sum(1).numpy()
    out['read_output_dot']=(dd['read']*dd['output']).sum(1).numpy()
    out['direct_output_dot']=(dd['direct']*dd['output']).sum(1).numpy()
    return out

def summarize(out,ii):
    def l(k):return np.sqrt(out[k][ii].sum())
    def r(k,j):return float(l(k)/l(j)) if l(j)>0 else None
    x,y=out['read'][ii],out['direct'][ii]
    return dict(n=len(ii),read_L2=float(l('read')),direct_L2=float(l('direct')),
        read_over_direct=r('read','direct'),read_first_over_direct_last=r('read_first','direct_last'),
        read_last_over_direct_first=r('read_last','direct_first'),
        read_bigger=int(sum(x>y)),read_write_over_direct=r('read_write','direct'),
        interaction_over_direct=r('interaction','direct'),read_over_total=r('read','output'),
        direct_over_total=r('direct','output'),carry_over_total=r('carry','output'),
        read_dot_direct_cos=float(out['read_direct_dot'][ii].sum()/(l('read')*l('direct'))) if l('read')*l('direct') else None,
        query_change_L2=float(l('query')),score_change_L2=float(l('score')))

def run(ev):
    begin=time.monotonic()
    panel=read(H/'inputs.json')
    pairs=np.array([z[2:] for z in panel['pairs']])
    groups=defaultdict(list)
    for i,row in enumerate(panel['pairs']):groups[row[0]].append(i)
    p=Pack('stock')
    h=Prefix(p,panel['ids'])
    other={'c1':Pack('harmony_v1'),'c2':Pack('harmony_v2')}
    with np.load(H/'frame.npz',allow_pickle=False) as raw:
        banks={s:tuple(torch.from_numpy(raw[tag+str(s)]).float()[h.index] for tag in ['k','v']) for s in SOURCES}
        x=torch.from_numpy(raw['x13']);m13=torch.from_numpy(raw['mix13'])
    index=[i for i,v in enumerate(panel['slots']) if v]
    ii=torch.tensor(index)
    slots=lambda k:torch.tensor([panel['slots'][i][k] for i in index])
    p2index=[i for i,n in enumerate(panel['names']) if n.startswith('p2/') and n.endswith('/base')]
    ni=torch.tensor(p2index)
    names=[panel['names'][i].split('/')[1] for i in p2index]
    def archived(m):
        with np.load(P/('results/tensors_'+m+'.npz'),allow_pickle=False) as raw:
            return torch.from_numpy(np.stack([raw['z0_pf__'+n][16] for n in names])).float()
    modes=defaultdict(dict)
    pairs_energy={};levels={};summary={};gaps={};identities={}
    for l in READERS:
        L=Layer(h,l,p,None,'stock')
        side=h.side(l,False)
        kv=banks[L.src]
        if l==13:
            mix=m13;a=L.write(mix)
        else:a,mix,sc,q=L.read(x,kv)
        if l==24:gaps['base']=margin(sc,ii,slots('rules')).double().numpy()
        ff=L.ffn(x+a)
        z=x+a+ff
        nxt=L.exit(z,side)
        # Already perturbed writes propagate through every intervening nonlinear branch.
        for key,(y,r) in list(modes[l].items()):
            b,_,changed,q1=L.read(y,kv)
            if r!=l:
                modes[l+1][key]=(L.exit(y+b+L.ffn(y+b),side),r)
                continue
            v=split_effects(x,y,a,b,L.ffn)
            # Mixed and single displacements use identical units at the receiver.
            err=(v['carry']+v['read']+v['direct']-v['output']).abs().max()
            v['query']=(q1-q).flatten(1)
            mask=torch.arange(sc.shape[2])[None,None,:]<=h.end[:,None,None]
            d=torch.where(mask,changed-sc,0.)
            v['score']=torch.where(mask,d-d.sum(2,keepdim=True)/(h.end+1)[:,None,None],0.).flatten(1)
            identities[key]=float(err)
            if l==24:gaps[key]=margin(changed,ii,slots('rules')).double().numpy()
            if key=='D1_end':
                # Empirical O16-only anchor. The two starts below use the *same* archived
                # pre-PLE frame, rather than subtracting GPU from reconstructed CPU states.
                sy=rebase
                aa,_,_,_=L.read(sy,kv)
                sv=split_effects(sy[ni],y[ni],aa[ni],b[ni],L.ffn)
                levels[key]={t:norm(val).tolist() for t,val in sv.items()}
                continue
            if key.startswith('exchange_') and key!='exchange_self':
                kk=ii
            else:kk=slice(None)
            levels[key]={t:norm(val[kk]).tolist() for t,val in v.items()}
            if key=='exchange_self':
                assert all(float(z.abs().max())==0 for z in v.values())
                continue
            vals=describe(v,pairs)
            for k,u in vals.items():pairs_energy[key+'__'+k]=u
            summary[key]={name:summarize(vals,idx) for name,idx in groups.items()
                          if not key.startswith('exchange') or name.split('/')[0] in FAMILIES}
        del modes[l]
        for start,target in EDGES:
            if l!=start:continue
            for tag,w in other.items():
                # Read just this actual homologous projection on the exact same mixture.
                a1=L.write(mix,tensor(w,f'blk.{l}.attn_output'))
                y=L.exit(x+a1+L.ffn(x+a1),side)
                modes[l+1][f'{tag}_{l}_{target}']=(y,target)
        if l==16:
            z0=z.clone();z0[ni]=archived('stock')
            z1=z.clone();z1[ni]=archived('d1')
            rebase=L.exit(z0,side)
            modes[l+1]['D1_end']=(L.exit(z1,side),17)
        if l==19:
            # Same signed mass × value exchange as the previously executed intervention.
            facts=slots('facts')
            j,k=facts.T
            pr=sc[ii].softmax(2)
            delta=(pr[torch.arange(len(ii)),:,j]-pr[torch.arange(len(ii)),:,k])[:,:,None]*(kv[1][ii,j]-kv[1][ii,k])[:,None,:]
            for arm,sel in [('pro',[0,1,4]),('anti',[5,6,7]),('both',[0,1,4,5,6,7]),('self',[])]:
                u=mix.clone().reshape(len(mix),heads,-1)
                for head in sel:u[ii,head]-=delta[:,head]
                att=L.write(u.flatten(1))
                y=L.exit(x+att+L.ffn(x+att),side)
                modes[20]['exchange_'+arm]=(y,24)
        x=nxt
        del L
    # Relative drift scale from replaying the original unmodified sender again.
    assert np.array_equal(gaps['exchange_self'],gaps['base'])
    with (H/'contrasts.npz').open('xb') as fp:
        np.savez(fp,**pairs_energy,**{'gap__'+k:v for k,v in gaps.items()},gap_indices=np.array(index))
    save(H/'effects.json',dict(squared_contrasts='contrasts.npz',units='residual write Euclidean; q and centered scores separate',
        summary=summary,levels=levels,base_p2_ids=names,maximum_abs_split_error=identities,
        seconds=time.monotonic()-begin,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print('edges',len(summary),'max absolute identity residual',max(identities.values()),flush=True)

if __name__=='__main__':
    with study('receivers',[Path(__file__),G,H/'graph.py',H/'inputs.json',H/'frame.npz',H/'inventory.json',
        P/'results/tensors_d1.npz',P/'results/tensors_stock.npz',N/'exchange.py',N/'exchange.md',
        R/'repair-memory-use/d1-reanalysis.json']) as ev,torch.inference_mode():run(ev)
