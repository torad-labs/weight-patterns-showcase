"""Post hoc: does the exact same translation change a fixed value's downstream influence?"""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from snapshots import P, Reader, Pack, MODES, read, save, np, admit, RUN, ratio, cos, norm, stats
from readback import sha, rms, mag
SOURCE=RUN/'stock-natural-memory-regulation'
NAMES=('d1','harmony_v1','harmony_v2')

def inputs():
    b=read(P/'p2_remote_bundle.json')
    keys=[p['config']['id'] for p in b['panel']]
    last,={p['arms']['no_hint']['base']['chat_tokens'][-1] for p in b['panel']}
    shifts={}
    for k in ('stock',*NAMES):
        with np.load(P/'results'/f'tensors_{k}.npz',allow_pickle=False) as data:
            a=np.stack([data['z0_pf__'+i][20] for i in keys]).astype(float)
            if k=='stock': base=a
            else:shifts[k]=a-base
    with np.load(RUN/'stock-distributed-regulation/baseline.npz',allow_pickle=False) as f:
        ids=f['ids'].tolist()
        rows={k:x.astype(float) for k,x in zip(f['taps'],f['rows'].transpose(1,0,2))}
    cases=read(SOURCE/'native-checks.json')['cases']
    banks=[]
    for name in ids:
        with np.load(SOURCE/'baseline'/(name+'.npz'),allow_pickle=False) as z:
            banks.append(tuple(z[k+'-13'].astype(np.float16).astype(float)
                               for k in ('Kcur_pos','Vcur_normed')))
    return keys,last,shifts,ids,rows,cases,banks

def rot(x,t):
    a,b=np.split(x,2,axis=-1)
    return np.concatenate([a*np.cos(t)-b*np.sin(t),b*np.cos(t)+a*np.sin(t)],axis=-1)

def describe(r0,r1):
    return dict(absolute_before=norm(r0).tolist(),absolute_after=norm(r1).tolist(),
                relative_change=(norm(r1-r0)/norm(r0)).tolist(),
                same_direction_cos=cos(r1,r0).tolist(),gain=(norm(r1)/norm(r0)).tolist(),
                pooled_change=ratio(r1-r0,r0))

def main():
    keys,word,shifts,ids,rows,cases,banks=inputs()
    x=rows['pe_in-20']
    S=Pack('stock'); R=Reader(S,20)
    wo=S.w(21,'attn_output');gn=S.w(21,'post_attention_norm')
    d=len(R.gq);h=S.heads
    omega=float(S.gg.fields['gemma4.rope.freq_base_swa'].contents())**(-2*np.arange(d//2)/d)
    phases=np.array([cases[c]['n']-1 for c in ids])[:,None,None]*omega
    positions=np.array([cases[c]['n'] for c in ids])
    assert len(set(positions))==2 and max(positions)<int(S.gg.fields['gemma4.attention.sliding_window'].contents())
    assert read(SOURCE/'weights-read.json')['layers'][21]['source']==13
    def emit(z):
        return z/rms(z,S.eps)*gn
    report={}; tables={}
    for mode,cast in MODES.items():
        side=R.side(word,cast)
        def states(a):
            v=a.reshape(-1,S.width)
            br=R.branch(v,side,cast)
            return ((v+br)*R.scale).reshape(a.shape)
        z=states(x);qs=rot(R.query(z,cast).reshape(len(x),h,d),phases)
        qa=[qs[None,:,:,:]]
        labels=['base']
        signal_id=[-1]
        shift_owner=[-1]
        summaries={}
        for name,s in shifts.items():
            y=x[None,:,:]+s[:,None,:]
            full=states(y)
            frozen=z[None,:,:]+s[:,None,:]*R.scale
            for arm,a in [('full',full),('held_branch',frozen)]:
                q=rot(R.query(a.reshape(-1,S.width),cast).reshape(len(s),len(x),h,d),phases)
                qa.append(q);labels.extend([name+'/'+arm]*len(s))
                signal_id.extend(range(len(s)));shift_owner.extend([-1]*len(s))
                if arm!='full':continue
                actual=q-qs
                # Use each realized post-RoPE shift as-is on all other queries.
                for i in range(len(x)):
                    uniform=qs[None,:,:,:]+actual[:,i:i+1]
                    qa.append(uniform)
                    labels.extend([name+'/same_query_shift']*len(s))
                    signal_id.extend(range(len(s)));shift_owner.extend([i]*len(s))
                summaries[name]=dict(max_input_difference_error=float(np.abs((y-y[:,:1])-(x-x[:1])).max()),
                    displacement_over_baseline=stats(norm(s)[:,None]/norm(x)[None,:]),
                    query_displacement_over_base=stats(norm(actual.reshape(len(s),len(x),-1))/norm(qs.reshape(len(x),-1))))
        qa=np.concatenate(qa)
        nat=[]
        arrays={k:[] for k in ('output','depth','speed')}
        prob_error=[]
        uniform_errors=[]
        for i,c in enumerate(ids):
            K,V=banks[i]
            score=qa[:,i]@K.T
            w=np.exp(score-score.max(axis=-1,keepdims=True))
            w/=w.sum(axis=-1,keepdims=True)
            raw=(w@V).reshape(len(qa),-1)@wo.T
            A=emit(raw)
            nat.append(A[0])
            arrays['output'].append(A)
            for axis,flip in (('speed',2),('depth',1)):
                j=cases[c]['slots'][axis]
                assert cases[ids[i^flip]]['slots'][axis]==j
                dv=banks[i^flip][1][j]-V[j]
                byhead=(wo.reshape(S.width,h,d)@dv).T
                # Value-only replacement at fixed keys; use exact head coefficients.
                effect=emit(raw+w[:,:,j]@byhead)-A
                arrays[axis].append(effect)
                rival=np.argmax(np.where(np.arange(len(K))==j,-np.inf,score[0]),axis=-1)
                direct=(qa[:,i]-qa[0,i])*(K[j]-K[rival])
                diff=score[:,:,j]-score[:,np.arange(h),rival]
                prob_error.append(float(np.max(np.abs(diff-diff[:1]-direct.sum(axis=-1)))))
            m=np.array([s.endswith('/same_query_shift') for s in labels])
            uniform_errors.append(float(np.max(np.abs((qa[m,i]-qa[m,0])-(qs[i]-qs[0])))))
        checks=dict(ple_output_error=ratio(z-rows['l_out-20'],rows['l_out-20']),
                    attention_write_error=ratio(np.stack(nat)-rows['attn_post_norm-21'],rows['attn_post_norm-21']),
                    score_difference_error=max(prob_error),shared_query_displacement_error=max(uniform_errors))
        report[mode]=dict(checks=checks,full=summaries,results={})
        print(mode,checks)
        la=np.array(labels); owner=np.array(shift_owner)
        for axis,arr in arrays.items():
            T=np.stack(arr,axis=1)
            base=T[0]
            group={}
            for label in sorted(set(labels)-{'base'}):
                rowsel=np.where(la==label)[0]
                targets=T[rowsel]
                source=np.broadcast_to(base,targets.shape)
                valid=np.ones(targets.shape[:2],bool)
                if label.endswith('/same_query_shift'):
                    # Other physical inputs in the same wording: same rotary phase.
                    valid=(owner[rowsel,None]!=np.arange(len(ids))[None,:]) & (
                           positions[owner[rowsel],None]==positions[None,:])
                changes=norm(targets-source)/norm(source)
                angles=cos(source,targets)
                gains=norm(targets)/norm(source)
                key=mode+'__'+label.replace('/','__')+'__'+axis
                tables[key+'__relative_change']=changes
                tables[key+'__cos']=angles
                tables[key+'__strength']=gains
                group[label]=dict(comparisons=int(valid.sum()),pooled_relative_change=ratio((targets-source)[valid],source[valid]),
                     relative_change=stats(changes[valid]),gain=stats(gains[valid]),cosine=stats(angles[valid]))
            report[mode]['results'][axis]=dict(original_norms=norm(base).tolist(),arms=group)
            tables[mode+'__'+axis+'__base']=base
            if axis!='output':
                for name in NAMES:
                    key=mode+'__'+name+'__full__'+axis
                    tables[key+'__displacements']=T[la==name+'/full']-base
            print(axis,'pooled relative changes: full/held branch/same query shift')
            for name in NAMES:
                print(name,[round(group[name+'/'+tag]['pooled_relative_change'],4) for tag in ('full','held_branch','same_query_shift')])
    precision={}
    private=[k for k in tables if k.endswith(('__displacements','__base'))]
    for k in private:
        if k.startswith('smooth'):
            a,b=tables[k],tables[k.replace('smooth','bf16_operands')]
            precision[k[8:]]=dict(relative_error=ratio(a-b,a),direction=stats(cos(a,b)))
    for k in private:del tables[k]
    save(HERE/'memory.json',dict(cases=ids,sender_order=keys,readings=report,precision=precision))
    with (HERE/'memory-metrics.npz').open('xb') as f:np.savez_compressed(f,**tables)

if __name__=='__main__':
    for f,digest in read(HERE/'memory-bindings.json').items():
        assert sha(HERE/f)==digest
    ev=admit(HERE,'memory_use');ok=False
    try:
        with ev.span('research.invocation',attributes={'phase_name':'read_fixed_value_under_translation'}):
            main()
        ok=True
    finally:ev.close('FINISHED' if ok else 'FAILED')
