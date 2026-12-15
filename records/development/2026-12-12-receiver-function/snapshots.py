"""Fixed post-FFN boundary: state x frozen displacement x receiving map."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'studies/04-round-2-overlap/runs/receiver-state-function'))
from readback import (np, RUN, Pack, read, save, admit, rms, roundbf, gelu, identity, ratio, mag,
                      stats, norm, cos, records)
P=HERE.parent/'2026-12-02-faraday-p2-probe'
C=HERE.parent/'2026-12-02-stage4-crossdomain-primitive-organization'
SYMBOL=HERE.parent/'2026-12-02-stage3-primitive-double-dissociation/step3b_half0_prefork_op.npz'
MODELS=('stock','d1','a2_path','subspace_v2','harmony_v1','harmony_v2')
RECEIVERS=('stock','harmony_v1','harmony_v2')
LAYERS=(16,19,20,21)
MODES={'smooth':identity,'bf16_operands':roundbf}

def spatial(x):
    return x-x.mean(0)

def profile(data):
    result={}
    for site in ('pf','sc'):
        r={}
        stock=data['stock']
        for name,pack in data.items():
            a=stock['z0_'+site]
            y=pack['z0_'+site]
            d=y-a
            rows=[]
            for l in range(a.shape[1]):
                src=a[:,l];dst=y[:,l];s=d[:,l]
                original=spatial(src);new=spatial(dst)
                row=dict(layer=l, displacement_over_stock=ratio(s,src),
                    common_energy_share=ratio(np.broadcast_to(s.mean(0),s.shape),s)**2 if mag(s) else None,
                    spread_over_stock=ratio(new,original),
                    contrast_cos=float(cos(original.ravel(),new.ravel())),
                    contrast_along_stock=float((new*original).sum()/(original**2).sum()),
                    relative_centered_change=ratio(spatial(s),original))
                for k in ('rd_','rq_'):
                    prev=stock[k+site][:,l];next_=pack[k+site][:,l]
                    row[k[:2]]=dict(strength_over_stock=ratio(next_,prev),
                        paired_cos=stats(cos(prev,next_)),
                        pooled_cos=float(cos(prev.ravel(),next_.ravel())))
                rows.append(row)
            r[name]=rows
        result[site]=r
    return result

class Reader:
    def __init__(self,p,l):
        self.p=p
        self.G,self.O,self.g=[p.w(l,k) for k in ('inp_gate','proj','post_norm')]
        self.scale=p.w(l,'layer_output_scale').item()
        self.A,self.Q,self.gq=[p.w(l+1,k) for k in ('attn_norm','attn_q','attn_q_norm')]
        n=len(self.G)
        self.sl=slice(n*l,n*(l+1))
        self.shared=p.fetch('per_layer_model_proj',self.sl)
        self.shared_gain=p.fetch('per_layer_proj_norm')

    def side(self,word,cast):
        p=self.p
        e=p.fetch('token_embd',word)*np.sqrt(p.width)
        v=self.shared@cast(e)/np.sqrt(p.width)
        private=p.fetch('per_layer_token_embd',(word,self.sl))*np.sqrt(len(self.G))
        return (v/rms(v,p.eps)*self.shared_gain+private)/np.sqrt(2)

    def branch(self,x,side,cast):
        v=cast(gelu(cast(x)@self.G.T)*side)@self.O.T
        return v/rms(v,self.p.eps)*self.g

    def query(self,z,cast):
        a=z/rms(z,self.p.eps)*self.A
        q=(cast(a)@self.Q.T).reshape(len(a),self.p.heads,-1)
        return (q/rms(q,self.p.eps)*self.gq).reshape(len(a),-1)

    def delta(self,x,s,word,cast):
        # Only s is transplanted; the recipient supplies the baseline PLE write in both arms.
        y=np.concatenate((x,x+s))
        p0,p1=np.split(self.branch(y,self.side(word,cast),cast),2)
        z=(x+p0)*self.scale
        amp=s*self.scale
        a,b,skip=np.split(self.query(np.concatenate((z,(x+s+p1)*self.scale,z+amp)),cast),3)
        return {'branch':p1-p0,'exit':(s+p1-p0)*self.scale,'query':b-a,'skip_query':skip-a}

def calibration(p,word):
    reader=Reader(p,21)
    folder=RUN/'stock-distributed-regulation'
    with np.load(folder/'fixed-inputs.npz',allow_pickle=False) as I, np.load(folder/'fixed-writes.npz',allow_pickle=False) as O:
        names=[k for k in I.files if k.endswith('per_layer21')]
        values=[]
        for key in names:
            a,u,v=I[key]
            values.extend((a,a+u,a+v,a+u+v))
        y=np.array(values,dtype='f4').astype(float)
        ref=np.stack([O[k] for k in names]).astype(float)
    out={}
    for mode,cast in MODES.items():
        est=reader.branch(y,reader.side(word,cast),cast).reshape(ref.shape)
        out[mode]=dict(n=len(y),branch_relative_error=ratio(est-ref,ref))
        for group in ('full_195','depth'):
            i=[j for j,k in enumerate(names) if group in k]
            dif=lambda x:x[i,1:,:]-x[i,:1,:]
            out[mode][group]=dict(relative_signal_error=ratio(dif(est)-dif(ref),dif(ref)),
                cosine=stats(cos(dif(est),dif(ref))))
    return out

def paired(a,b):
    return dict(cos=stats(cos(a,b)),ratio=stats(norm(b)/norm(a)),relative_change=stats(norm(b-a)/norm(a)))

def responses(packs,data,words,keys):
    out={};raw={}
    for l in LAYERS:
        readers={k:Reader(p,l) for k,p in packs.items()}
        for site,word in words.items():
            key=f'{site}_{l}'
            y={k:m['z0_'+site][:,l] for k,m in data.items()}
            # This is the NET effect at the saved boundary, not a cell of the edit matrix.
            pulse=y['d1']-y['stock']
            assert np.all(norm(pulse)>0)
            raw[key+'__signal']=norm(pulse)
            log={'d1_signal':stats(norm(pulse)), 'over_stock':stats(norm(pulse)/norm(y['stock']))}
            resp={}
            for mode,cast in MODES.items():
                resp[mode]={}
                for rec,R in readers.items():
                    for state in RECEIVERS:
                        arm=rec+'/'+state
                        vals=R.delta(y[state],pulse,word,cast)
                        resp[mode][arm]=vals
                        raw[key+'__'+mode+'__'+arm.replace('/','_')+'__query_norm']=norm(vals['query'])
                d=resp[mode]
                origin=d['stock/stock']
                comparisons={}
                for rec in RECEIVERS[1:]:
                    for a,b,label in [('stock/stock','stock/'+rec,'state_only'),
                                      ('stock/stock',rec+'/stock','weights_only'),
                                      ('stock/stock',rec+'/'+rec,'both'),
                                      (rec+'/stock',rec+'/'+rec,'state_under_own'),
                                      ('stock/'+rec,rec+'/'+rec,'weights_on_own_state')]:
                        views={k:paired(d[a][k],d[b][k]) for k in origin}
                        name=rec+'_'+label
                        comparisons[name]=views
                        for k in origin:
                            raw[key+'__'+mode+'__'+name+'__'+k+'_cos']=cos(d[a][k],d[b][k])
                for rec in RECEIVERS:
                    v=d[rec+'/'+rec]
                    comparisons[rec+'_skip_vs_full']=paired(v['skip_query'],v['query'])
                    comparisons[rec+'_branch_over_input']=stats(norm(v['branch'])/norm(pulse))
                log[mode]=comparisons
            log['precision']={arm:paired(v['query'],resp['bf16_operands'][arm]['query'])
                              for arm,v in resp['smooth'].items()}
            # Change only the actual per-layer side input, not residual, write or receiver.
            other=words['pf' if site=='sc' else 'sc']
            R=readers['stock']
            v0=resp['smooth']['stock/stock']
            v1=R.delta(y['stock'],pulse,other,identity)
            log['side_input_only']={k:paired(v0[k],v1[k]) for k in v0}
            out[key]=log
    with (HERE/'pulse-by-case.npz').open('xb') as f:
        np.savez_compressed(f,case_ids=np.array(keys),**raw)
    return out

def common_read():
    # Use only the actual frozen symbolic matrix action for a signed comparison, never its factors.
    names,X,_,_,_=records()
    with np.load(SYMBOL,allow_pickle=False) as z:
        W=z['op__blk.19.attn_output.weight'].astype(float)
    sy=X@W.T
    S=Pack('stock');w0=S.w(19,'attn_output')
    base=X@w0.T
    results={}
    for name in ('harmony_v1','harmony_v2','iter1','iter3'):
        delta=X@(Pack(name).w(19,'attn_output')-w0).T
        groups={}
        for role in ('speed','depth','prompt'):
            m=np.array([r[1]==role for r in names])
            groups[role]=dict(signed_cos=stats(cos(sy[m],delta[m])),
                              action_over_base=stats(norm(delta[m])/norm(base[m])),
                              centered_cos=float(cos(spatial(sy[m]).ravel(),spatial(delta[m]).ravel())))
        results[name]=dict(by_event=groups,cosines=cos(sy,delta).tolist())
    return dict(rows=names,comparisons=results)

def main(ev):
    bundle=read(P/'p2_remote_bundle.json')
    keys=[r['config']['id'] for r in bundle['panel']]
    last={r['arms']['no_hint']['base']['chat_tokens'][-1] for r in bundle['panel']}
    assert len(last)==1
    words={'pf':last.pop(),'sc':bundle['scaffold_tokens'][-1]}
    data={}
    with ev.span('research.invocation',attributes={'phase_name':'archived_full_width_profiles'}):
        for model in MODELS:
            with np.load(P/'results'/f'tensors_{model}.npz',allow_pickle=False) as f:
                data[model]={k:np.stack([f[k+'__'+case] for case in keys]).astype(float)
                             for k in ('z0_pf','z0_sc','rd_pf','rd_sc','rq_pf','rq_sc')}
        paths=profile(data)
        before={site:float(np.max(np.abs(data['d1']['z0_'+site][:,:16]-data['stock']['z0_'+site][:,:16]))) for site in words}
    packs={s:Pack(s) for s in RECEIVERS}
    with ev.span('research.invocation',attributes={'phase_name':'frozen_map_reception'}):
        check=calibration(packs['stock'],words['pf'])
        resp=responses(packs,data,words,keys)
        signed=common_read()
    save(HERE/'profiles.json',dict(cases=keys,pre16_d1_control=before,profiles=paths))
    save(HERE/'responses.json',dict(cases=keys,calibration=check,receivers=resp))
    save(HERE/'same-read.json',signed)
    print('pre16 D1 max abs',before,'calibration',check)
    for site in words:
        print(site,'layer: spread ratio, contrast cosine, depth and friction magnitude ratios')
        for name,rows in paths[site].items():
            print(name,[(l,*[round(v,3) for v in (r['spread_over_stock'],r['contrast_cos'],r['rd']['strength_over_stock'],r['rq']['strength_over_stock'])]) for l,r in enumerate(rows) if l in (14,16,19,20,21,34)])

if __name__=='__main__':
    ev=admit(HERE,'snapshots')
    ok=False
    try:
        main(ev)
        ok=True
    finally:ev.close('FINISHED' if ok else 'FAILED')
