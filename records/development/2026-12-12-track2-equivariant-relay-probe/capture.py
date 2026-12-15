"""Reduce existing prompt-only computations. Preserves neither logits nor answer sequences."""
from pathlib import Path
import sys,time,resource,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from record import H,P,N,G,R,S,J,T6,FAMILIES,study,Pack,read,save
from graph import torch,np,Prefix,forward,io,READERS,H as nheads,SOURCES
def rel(x,y):
    return float(np.linalg.norm(x.astype(float)-y)/np.linalg.norm(y))
def text(stage,t0):
    print(stage,round(time.monotonic()-t0,2),'s',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'KiB',flush=True)

def inventory(p,edits):
    digest=hashlib.sha256()
    changed={m:{} for m in edits}
    for l in range(35):
        for name in ('attn_output','ffn_down'):
            nm=f'blk.{l}.{name}.weight'
            x=p.ts[nm].data
            digest.update(nm.encode()+b'\0')
            digest.update(x.data)
            for m,u in edits.items():
                changed[m][nm]=int(np.count_nonzero(x.view('<u2')!=u.ts[nm].data.view('<u2')))
    assert digest.hexdigest()==read(T6)['stock_core70_bf16_sha256']
    observed=read(J/'carbon_test2_full70_rescue_and_composition.json')['arms']
    for m,arm in [('c1','hv1_70mat_raw'),('c2','hv2_70mat_only')]:
        assert changed[m]['blk.0.attn_output.weight']==0
        assert sum(changed[m].values())==observed[arm]['write']['changed_bf16_values']
    return dict(stock_core_digest=digest.hexdigest(),changes=changed)

def calibrate(panel,h,z):
    names=panel['names']; result={}
    # Original raw Stock taps from the earlier single-property experiments.
    for dom in FAMILIES:
        obs=[];recon=[];orig=[];cur=[]
        for i,name in enumerate(names):
            family,_,key=name.partition('/')
            if family!=dom:continue
            with np.load(N/'native'/dom/'joined'/(key+'.npz'),allow_pickle=False) as f:
                for l in READERS:
                    obs.append(f[f'w{l}_end'])
                    recon.append(z[l]['a'][i].numpy())
                orig.append(f['l24_end_rules'])
                a,b=panel['slots'][i]['rules']
                score=z[24]['scores'][i]
                cur.append((score[:,a]-score[:,b]).numpy())
        orig,cur=np.stack(orig),np.stack(cur)
        result[dom]=dict(write_relative_error=rel(np.stack(recon),np.stack(obs)),
                        gap_relative_error=rel(cur,orig),sum_sign_match=int(np.sum((cur.sum(1)*orig.sum(1))>0)),
                        cases=len(cur))
    with np.load(P/'results/tensors_stock.npz',allow_pickle=False) as f:
        saved=[];current=[];real=[];cpu=[]
        units={t['config']['id']:10*t['config']['m'] for t in read(P/'p2_remote_bundle.json')['panel']}
        for i,name in enumerate(names):
            if not name.startswith('p2/') or not name.endswith('/base'):continue
            key=name.split('/')[1]
            for l in READERS:
                v=z[l]
                x=v['x']+v['a']
                cur=x+v['f']
                saved.append(f['z0_pf__'+key][l])
                current.append(cur[i].numpy())
                for tag,prefix in [('plus_d','rd_pf__'),('plus_Q','rq_pf__')]:
                    j=names.index('p2/'+key+'/'+tag)
                    inc=units[key]
                    real.append(f[prefix+key][l]*inc)
                    turn=io(x[[i,j]],cur[[i,j]])[:,:-1]
                    cpu.append((turn[1]-turn[0]).numpy())
        cpu,real=map(np.stack,(cpu,real))
        result['physics']=dict(pre_ple_relative_error=rel(np.stack(current),np.stack(saved)),
            ffn_difference_relative_error=rel(cpu,real),ffn_difference_cosine=float(
            np.vdot(cpu,real)/np.linalg.norm(cpu)/np.linalg.norm(real)),comparisons=len(real))
    return result

def compact(z):
    group={}
    for k in ('attention','ffn','query','write','ffn_write'):
        rows=[]
        for l in READERS:
            d=z[l];a=d['x']+d['a']
            if k=='attention':vec=io(d['x'],a)
            elif k=='ffn':vec=io(a,a+d['f'])
            elif k=='write':vec=d['a']
            elif k=='ffn_write':vec=d['f']
            else:vec=d['q'].flatten(1)
            rows.append(vec.numpy())
        group[k]=rows
    return group

def summarize(z,ref,indices,pairs):
    out={}
    for k,values in z.items():
        allv={label:[] for label in ['level','r','change','dd','along','step_dot']}
        for source,base in zip(values,ref[k]):
            u=source.astype(np.float64);v=base[indices].astype(np.float64)
            a,b=pairs.T
            r=u[b]-u[a];r0=v[b]-v[a]
            d=u-v;col=lambda x,y:np.einsum('nd,nd->n',x,y)
            for name,y in [('level',col(u,u)),('r',col(r,r)),('change',col(d,d)),
                           ('dd',col(r-r0,r-r0)),('along',col(r,r0)),('step_dot',col(d[a],d[b]))]:
                allv[name].append(y)
        for tag,y in allv.items():out[k+'_'+tag]=np.stack(y,axis=1)
    return out

def arrays(file,**values):
    with (H/file).open('xb') as f:np.savez(f,**values)

@torch.inference_mode()
def main():
    t0=time.monotonic()
    deps=[Path(__file__),H/'graph.py',H/'inputs.json',H/'test_relay.py',G,T6,
          P/'p2_remote_bundle.json',P/'results/tensors_stock.npz',
          J/'carbon_test2_full70_rescue_and_composition.json',J/'carbon_test2_full70_carrier_rescue_and_composition.py',
          J/'carbon_test5_round3a_counterexamples_and_scope.py',R/'stock-natural-memory-regulation/weights-read.json']
    for family in FAMILIES:deps.extend(sorted((N/'native'/family/'joined').glob('*.npz')))
    with study('read',deps) as ev:
        panel=read(H/'inputs.json')
        p=Pack('stock')
        edits={'c1':Pack('harmony_v1'),'c2':Pack('harmony_v2')}
        inv=inventory(p,edits)
        text('pack read',t0)
        save(H/'inventory.json',inv)
        names=panel['names'];full=Prefix(p,panel['ids'])
        print('distinct causal rows',len(full.ids),flush=True)
        metrics={};states=None
        for mode in ('stock','c2','c1','inner'):
            with ev.span('research.invocation',attributes={'phase_name':'fixed_history','model_slice':mode}):
                # Keep the whole batch shape fixed for the exact control.
                indices=list(range(len(names)))
                hist=full
                v,banks,c0=forward(hist,p,mode,edits.get(mode,edits['c2']))
                text(mode,t0)
                if mode=='stock':
                    control=c0.clone()
                    save(H/'calibration.json',calibrate(panel,hist,v))
                    # Reference banks, one read-only copy per distinct prefix.
                    frame={'x13':v[13]['x'].numpy(),'mix13':v[13]['mix'].numpy()}
                    for l in SOURCES:
                        for tag,arr in zip(('k','v'),banks[l]):
                            frame[tag+str(l)]=arr.flatten(0,1)[hist.owner].half().numpy()
                    arrays('frame.npz',**frame)
                    del frame
                    states=compact(v)
                else:torch.testing.assert_close(c0,control[indices],rtol=0,atol=0)
                mapping={ix:j for j,ix in enumerate(indices)}
                matches=[i for i,(_,_,a,b) in enumerate(panel['pairs']) if a in mapping and b in mapping]
                pairs=np.array([[mapping[x] for x in panel['pairs'][i][2:]] for i in matches])
                tab=summarize(states if mode=='stock' else compact(v),states,indices,pairs)
                tab['indices']=np.array(indices);tab['pairs']=np.array(matches)
                for key,val in tab.items():metrics[mode+'_'+key]=val
                # Raw endpoint contrasts retained for a separate pooled clean-set diagnostic.
                acts=np.stack([io(v[l]['x']+v[l]['a'],v[l]['x']+v[l]['a']+v[l]['f']).numpy() for l in READERS],1)
                metrics[mode+'_ffn_io']=acts[[j for j,i in enumerate(indices) if names[i].startswith('p2/')]]
                del v,banks,hist,tab
        arrays('readouts.npz',**metrics)
        text('done',t0)
if __name__=='__main__':main()
