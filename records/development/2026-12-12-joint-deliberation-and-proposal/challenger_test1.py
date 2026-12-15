"""Round 1B. Archived states/labels, local read-only packs; no native execution or edits."""
from pathlib import Path
import sys, json
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DEV=HERE.parent
S=DEV/'2026-12-12-stage5-io-separation-and-invocation'
P=DEV/'2026-12-02-faraday-p2-probe'
B=DEV/'2026-12-02-stage1b-relational-and-ple-ablation'
C=DEV/'2026-12-02-stage4-crossdomain-primitive-organization'
T=DEV/'2026-12-12-receiver-function'
sys.path.insert(0,str(T))
from snapshots import Reader, Pack, read, save, rms, roundbf, identity, SYMBOL, RUN
from readback import Recorder, sha, check_native_run
models=['stock','harmony_v1','harmony_v2']
def local(ext):return HERE/('challenger_test1'+ext)
def bind():
    paths=[local(e) for e in ('.py','.lean','_lean.txt','_declaration.json','_fields.json')]
    paths.extend([S/'stage5b_uv_chimera_results.json',S/'stage5c_receiving_organization_results.json',
      S/'stage5b_uv_chimera_recombination.py',S/'stage5c_receiving_organization_and_transplant.py',
      C/'stage4b_zone_isolation_results.json',C/'stage4c_part2_nonceiling_results.json',
      B/'stage1b2_ple_mask_p2_results.json',B/'run_stage1b2_ple_mask_p2.py',SYMBOL,
      P/'p2_remote_bundle.json',P/'run_p2_remote.py',T/'snapshots.py',RUN/'receiver-state-function/models.json',
      RUN/'receiver-state-function/declaration.json',RUN/'stock-natural-memory-regulation/weights-read.json'])
    paths.extend(P/'results'/('tensors_'+m+'.npz') for m in models)
    paths.extend(ROOT/q for q in read(RUN/'receiver-state-function/source-bindings.json') if
      Path(q).name in ['recorder.py','readback.py','replay.py','read_panel.py','gguf_reader.py','run_declaration.py','gemma4.cpp'])
    save(local('_bindings.json'),{str(q.relative_to(ROOT)):sha(q) for q in paths})

def positions(p,h,lag,s):
    d=h.shape[-1]
    omega=float(p.gg.fields['gemma4.rope.freq_base'+('_swa' if s==13 else '')].contents())**(-2*np.arange(d//2)/d)
    if s==14:omega/=p.fetch('rope_freqs')
    ang=np.asarray(lag)[:,None]*omega
    a,b=np.split(h,2,-1)
    return np.concatenate([a*np.cos(ang)-b*np.sin(ang),b*np.cos(ang)+a*np.sin(ang)],-1)

def taps(model,bundle):
    with np.load(P/'results'/('tensors_'+model+'.npz'),allow_pickle=False) as z:
        return np.array([[z['z0_'+site+'__'+p['config']['id']] for p in bundle['panel']]
                         for site in ['pf','sc']],float)

def frames(p,side,x,words,loc,cast):
    # Same saved pre-PLE inputs, change only the three branch maps where requested.
    # The side vector itself and the layer scale remain those of the host.
    layout=read(RUN/'stock-natural-memory-regulation/weights-read.json')['layers']
    banks={};queries=[]
    for l in [12,13,*range(14,34)]:
        peer=Reader(p,l)
        branch=peer if p is side else Reader(side,l)
        jj=[0,1] if l<14 else [1]
        exits=[]
        for i in jj:
            a=x[i,:,l]
            b=branch.branch(a,peer.side(words[i],cast),cast)
            exits.append((a+b)*peer.scale)
        if l<14:
            s=l+1
            k=[]
            for v in exits:
                h=cast(v/rms(v,p.eps)*peer.A)@p.w(s,'attn_k').T
                k.append(h/rms(h,p.eps)*p.w(s,'attn_k_norm'))
            ks=[positions(p,h,pos,s) for h,pos in zip(k,loc)]
            if cast is roundbf:ks=[a.astype(np.float16).astype(float) for a in ks]
            banks[s]=ks[0]-ks[1]
        else:
            s=layout[l+1]['source']
            h=peer.query(exits[0],cast).reshape(len(x[0]),p.heads,-1)
            q=positions(p,h.reshape(-1,h.shape[-1]),np.repeat(loc[1],p.heads),s).reshape(h.shape)
            queries.append((s,q))
    return banks,queries

def compare(base,candidate,ids):
    kb,qb=base; kc,qc=candidate
    ds=[]
    for (s,q),(t,w) in zip(qb,qc):
        assert s==t
        def dot(a,b):return np.einsum('nhd,nd->nh',a,b)
        ref=dot(q,kb[s])
        both=dot(w,kc[s])-ref
        qonly=dot(w-q,kb[s]);konly=dot(q,kc[s]-kb[s]);mix=dot(w-q,kc[s]-kb[s])
        ds.append(np.stack([ref,both,qonly,konly,mix,both-qonly-konly-mix],-1))
    x=np.stack(ds,1)
    def summarize(v):
        vals=np.sqrt(np.mean(v**2,axis=(0,1,2)))
        return dict(zip(['reference','change','q_only','k_only','interaction','identity_error'],vals.tolist()))
    return dict(all=summarize(x),banks={s:summarize(x[:,[i for i,(t,_) in enumerate(qb) if t==s]]) for s in kb},
                per_case=dict(zip(ids,np.sqrt(np.mean(x[:,:,:,1]**2,axis=(1,2))).tolist())))

def rownorm(a):return np.linalg.norm(a,axis=-1)
def ratio(a,b):return float(np.linalg.norm(a)/np.linalg.norm(b))
def norm_deriv(x,d,eps):
    r=rms(x,eps)
    return (d-x*(d*x).mean(-1,keepdims=True)/(r*r))/r

def null_probe(p,x,words):
    # Best case for a direct clamp: bypass the preceding normalizer and
    # any 13a→13f interaction. Inject the actual gain-scaled null at pe_in.
    a=Reader(p,13);an=p.w(14,'attn_norm')
    k=p.w(14,'attn_k')*an;v=p.w(14,'attn_v')*an
    bank=np.vstack([k,v]);side=np.concatenate([np.tile(a.side(w,identity),(len(x[0]),1)) for w in words])
    z=x[:,:,13].reshape(-1,p.width)
    gate=z@a.G.T
    c=np.sqrt(2/np.pi)
    t=np.tanh(c*gate*(1+.044715*gate**2))
    y=(.5*gate*(1+t)*side)@a.O.T
    slope=.5*(1+t+gate*(1-t**2)*c*(1+3*.044715*gate**2))
    z14=(z+a.g*y/rms(y,p.eps))*a.scale
    def project(d):
        dx=(a.G@d)*slope*side
        b=norm_deriv(y,dx@a.O.T,p.eps)*a.g
        def downstream(u):
            dr=norm_deriv(z14,u*a.scale,p.eps)
            h=z14/rms(z14,p.eps)
            return np.hstack([norm_deriv(h@k.T,dr@k.T,p.eps)*p.w(14,'attn_k_norm'),
                              norm_deriv(h@v.T,dr@v.T,p.eps)])
        return (d@bank.T,b@bank.T,downstream(d),downstream(d+b))
    result={}
    with np.load(SYMBOL,allow_pickle=False) as source:
        for suffix,part,post in [('a','attn_output','post_attention_norm'),('f','ffn_down','post_ffw_norm')]:
            g=p.w(13,post)
            w=source['op__blk.13.'+part+'.weight'].astype(float)
            vals,left=np.linalg.eigh(w@w.T)
            u=left[:,-1]
            A=bank*g
            _,sv,vt=np.linalg.svd(A,full_matrices=False)
            n=u-vt.T@(vt@u)
            length=float(rownorm(n));n/=length
            nominal=project(u*g);test=project(n*g)
            delta=rownorm(test[3]);base=rownorm(nominal[3])
            result['13'+suffix]=dict(retained=length,sv_min=float(sv[-1]),direct=ratio(test[0],nominal[0]),
                normalized_without_ple=ratio(test[2],nominal[3]),normalized_after_ple=ratio(test[3],nominal[3]),
                derivative_norm_by_position=delta.tolist(),nominal_norm_by_position=base.tolist(),
                relative_range=[float(min(delta/base)),float(max(delta/base))],
                k_ratio=ratio(test[3][:,:len(k)],nominal[3][:,:len(k)]),
                v_ratio=ratio(test[3][:,len(k):],nominal[3][:,len(k):]))
    return result

def outcomes():
    b=read(S/'stage5b_uv_chimera_results.json')['arms']
    c=read(S/'stage5c_receiving_organization_results.json')['arms']
    stock=read(C/'stage4b_zone_isolation_results.json')['stock']['physics_p2_1792']['problems']
    stock_arith=read(C/'stage4c_part2_nonceiling_results.json')['stock']['per_case']
    def arith(records):return {t['id']:t['exact'] for t in records if t['domain']=='nonframe_3digit_alternating_arith'}
    ar=arith(stock_arith)
    base={t['id']:t['exact'] for t in stock}
    def paired(ref,alt):
        assert ref.keys()==alt.keys()
        return {name:[k for k in ref if (bool(ref[k]),bool(alt[k]))==pair] for name,pair in
                [('kept',(True,True)),('gained',(False,True)),('lost',(True,False)),('neither',(False,False))]}
    arms={}
    fields=read(local('_fields.json'))['readings']
    unresolved=[]
    for nm,row in {**b,**c}.items():
        if nm.endswith('reference'):continue
        pub={};recheck={};changes=[]
        for t in row['physics_p2_1792']['problems']:
            key=t['id']
            pub[key]=recheck[key]=t['exact']
            if t['ended'] and any(t[f] is None for f in ('avail','req','verdict')):
                unresolved.append((nm,key[:6]))
                triple=fields[nm][key[:6]]
                recheck[key]=triple==[t['truth_'+f] for f in ('avail','req','verdict')]
                if recheck[key]!=pub[key]:changes.append(key)
        ops=row['symbolic_unseen_half1']
        arms[nm]=dict(physics_published=sum(pub.values()),physics_audit=sum(recheck.values()),
            changed=changes,physics_pairs=paired(base,recheck),arithmetic=paired(ar,arith(row['dna_and_arith']['per_case'])),
            operation=ops['M_op_ok'],task_exact=ops['task_exact'])
    assert sorted(unresolved)==sorted((k,i) for k,d in fields.items() for i in d)
    controls={}
    for nm,item in read(B/'stage1b2_ple_mask_p2_results.json')['checkpoints'].items():
        rows={x['id']:x['arms']['base']['exact'] for x in item['problems']}
        controls[nm]=dict(count=sum(rows.values()),pairs=paired(base,rows))
    return dict(arms=arms,stock_p2=sum(base.values()),stock_arith=sum(ar.values()),stage1b=controls)

def main(ev):
    bundle=read(P/'p2_remote_bundle.json')
    ids=[v['config']['id'] for v in bundle['panel']]
    chat=[v['arms']['no_hint']['base']['chat_tokens'] for v in bundle['panel']]
    last,={z[-1] for z in chat}
    words=[last,bundle['scaffold_tokens'][-1]]
    pos=np.array([len(z)-1 for z in chat])
    loc=[pos,pos+len(bundle['scaffold_tokens'])]
    packs={k:Pack(k) for k in models}
    states={m:taps(m,bundle) for m in models}
    with ev.span('research.invocation',attributes={'phase_name':'direct_null_through_side_branch'}):
        out=dict(ids=ids,null=null_probe(packs['stock'],states['stock'],words))
    for name,cast in [('smooth',identity),('rounded',roundbf)]:
        with ev.span('research.invocation',attributes={'phase_name':name}):
            def calc(k,side):return frames(packs[k],packs[side],states[k],words,loc,cast)
            orig=calc('stock','stock')
            h2=calc('harmony_v2','harmony_v2')
            local_ple=calc('harmony_v2','stock')
            out[name]=dict(h1=compare(orig,calc('harmony_v1','harmony_v1'),ids),
                           h2=compare(orig,h2,ids),h2_local_ple=compare(orig,local_ple,ids),
                           local_effect=compare(h2,local_ple,ids))
    with ev.span('research.invocation',attributes={'phase_name':'external_outcome_join'}):
        out['audit']=outcomes()
    save(local('_results.json'),out)

if __name__=='__main__':
    if sys.argv[1:]==['bind']:bind()
    else:
        src=RUN/'receiver-state-function'
        check_native_run(src,src/'declaration.json')
        for q,h in read(local('_bindings.json')).items():assert sha(ROOT/q)==h,q
        ev=Recorder(local('_events.jsonl'),dict(project='weight-patterns',run=HERE.name,
          operation='challenger-frame-and-null',phase_name='archive_comparison',
          declaration_sha256=sha(local('_declaration.json')),source_bindings_sha256=sha(local('_bindings.json')),
          reference_model_sha256=read(src/'models.json')['stock']['sha256']))
        ok=False
        try:main(ev);ok=True
        finally:ev.close('FINISHED' if ok else 'FAILED')
