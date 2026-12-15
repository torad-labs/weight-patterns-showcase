"""Post-hoc exact input-geometry control and paired archived labels."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from snapshots import (P,C,Reader,Pack,RECEIVERS,MODELS,MODES,LAYERS,read,save,admit,
                       ratio,cos,norm,np,spatial,stats)
from readback import sha

def views(reader,x,w,cast):
    shape=x.shape[:-1]
    x=x.reshape(-1,x.shape[-1])
    branch=reader.branch(x,reader.side(w,cast),cast)
    exit_=(x+branch)*reader.scale
    return {k:v.reshape(*shape,-1) for k,v in (
        ('branch',branch),('exit',exit_),('query',reader.query(exit_,cast)),
        ('skip_only_query',reader.query(x*reader.scale,cast)))}

def compare(x,y,pairs):
    X=spatial(x); Y=spatial(y)
    a,b=pairs.T
    return dict(spread=ratio(Y,X),change=ratio(Y-X,X),
        alignment=float(cos(X.ravel(),Y.ravel())),
        twins_alignment=cos(x[a]-x[b],y[a]-y[b]).tolist(),
        twins_change=(norm((y[a]-y[b])-(x[a]-x[b]))/norm(x[a]-x[b])).tolist())

def outcomes(ids):
    labels={}
    for ck in MODELS:
        rows=read(P/'results'/f'result_{ck}.json')['problems']
        assert ids==[r['id'] for r in rows]
        labels[ck]=[r['behavioral']['base'] for r in rows]
    def join(stock,edited):
        out=[]
        for pid,s,t in zip(ids,stock,edited):
            assert (s['truth_avail'],s['truth_req'])==(t['truth_avail'],t['truth_req'])
            kind=(('not_exact_both','became_exact'),('lost_exact','exact_both'))[int(s['exact'])][int(t['exact'])]
            out.append(dict(case=pid,kind=kind,prior=s,after=t))
        return out
    joined={k:join(labels['stock'],v) for k,v in labels.items() if k!='stock'}
    stage4=read(C/'stage4b_zone_isolation_results.json')
    def arms(v):
        rows=v['physics_p2_1792']['problems']
        assert [r['id'] for r in rows]==ids
        return [{k:x for k,x in row.items() if k!='tail_220'} for row in rows]
    independent={k:join(arms(stage4['stock']),arms(v)) for k,v in stage4.items() if k!='stock'}
    stage1=read(C.parent/'2026-12-02-stage1b-relational-and-ple-ablation/stage1b2_ple_mask_p2_results.json')
    def base(k):
        rows=stage1['checkpoints'][k]['problems']
        assert ids==[r['id'] for r in rows]
        return [{s:v for s,v in r['arms']['base'].items() if s!='tail_240'} for r in rows]
    ple=join(base('harmony_v2_archived'),base('harmony_v2_no_ple'))
    save(HERE/'paired-outcomes.json',dict(P2=joined,stage4=independent,stage1b_harmony_v2_to_no_ple=ple))

def main():
    b=read(P/'p2_remote_bundle.json')
    panel=b['panel']
    ids=[x['config']['id'] for x in panel]
    pairs=np.array([(ids.index(r['config']['parent']),i) for i,r in enumerate(panel) if r['config'].get('parent')])
    for i,j in pairs:
        a,c=[panel[k]['config'] for k in (i,j)]
        assert all(a[k]==c[k] for k in ('m','v','drop','loss','rise'))
        tok=[np.asarray(panel[k]['arms']['no_hint']['base']['chat_tokens']) for k in (i,j)]
        assert len(np.flatnonzero(tok[0]!=tok[1]))==1
    outcomes(ids)
    words={'pf':panel[0]['arms']['no_hint']['base']['chat_tokens'][-1],'sc':b['scaffold_tokens'][-1]}
    packs={k:Pack(k) for k in RECEIVERS}
    data={}
    for k in ('stock','d1','harmony_v1','harmony_v2'):
        with np.load(P/'results'/f'tensors_{k}.npz',allow_pickle=False) as f:
            data[k]={s:np.stack([f[f'z0_{s}__{i}'] for i in ids]).astype(float) for s in words}
    rows={}
    for l in LAYERS:
        readers={k:Reader(p,l) for k,p in packs.items()}
        for site,w in words.items():
            states={k:r[site][:,l] for k,r in data.items()}
            x=states.pop('stock')
            for mode,cast in MODES.items():
                ref=views(readers['stock'],x,w,cast)
                for name,y in states.items():
                    s=y-x
                    translated=x[None,:,:]+s[:,None,:]
                    dest=views(readers['stock'],translated,w,cast)
                    vary=views(readers['stock'],y,w,cast)
                    own=views(readers[name],y,w,cast) if name!='d1' else vary
                    tag=f'{name}/{site}/{l}/{mode}'
                    row=dict(max_input_contrast_error=float(np.max(np.abs(
                        translated-translated[:,:1]-(x-x[:1])))),
                        baseline_geometry=compare(x,y,pairs),outputs={})
                    for k,r in ref.items():
                        t=[compare(r,v,pairs) for v in dest[k]]
                        row['outputs'][k]=dict(fixed_by_sender=t,actual_state_only=compare(r,vary[k],pairs),
                            actual_state_and_map=compare(r,own[k],pairs),
                            fixed_median={m:float(np.median([v[m] for v in t])) for m in ('change','spread','alignment')})
                    # Each twin supplies its observed displacement unchanged to both states.
                    i,j=pairs.T
                    fixed={}
                    for k in ('branch','exit','query'):
                        t=dest[k]-ref[k][None,:,:]
                        df=np.concatenate([t[i,i],t[j,j]])
                        dc=np.concatenate([t[i,j],t[j,i]])
                        fixed[k]=dict(own_other_cos=cos(df,dc).tolist(),other_over_own=(norm(dc)/norm(df)).tolist())
                    row.update(twin_exchange=fixed,
                        twin_source_cos=cos(s[i],s[j]).tolist(),twin_source_ratio=(norm(s[j])/norm(s[i])).tolist(),
                        twin_source_relative_change=(norm(s[j]-s[i])/norm(s[i])).tolist())
                    rows[tag]=row
                    if l==20:
                        q=row['outputs']['query']
                        print(tag,'fixed shift: exit/query/no branch; actual state then map; alignment',
                            *[round(row['outputs'][k]['fixed_median']['change'],4) for k in ('exit','query','skip_only_query')],
                            *[round(q[t]['change'],4) for t in ('actual_state_only','actual_state_and_map')],
                            round(q['fixed_median']['alignment'],5))
    save(HERE/'translations.json',dict(ids=ids,pairs=pairs.tolist(),rows=rows))

if __name__=='__main__':
    for f,digest in read(HERE/'translation-bindings.json').items():
        assert sha(HERE/f)==digest
    ev=admit(HERE,'translations');ok=False
    try:
        with ev.span('research.invocation',attributes={'phase_name':'uniform_shift_and_twin_exchange'}):
            main()
        ok=True
    finally:ev.close('FINISHED' if ok else 'FAILED')
