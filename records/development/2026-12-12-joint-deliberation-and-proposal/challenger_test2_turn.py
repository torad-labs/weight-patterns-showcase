"""Reanalyse recorded Half-0 turns; no generator, training or weight materialization."""
import sys
from pathlib import Path
import time
import resource
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from challenger_test1 import ROOT, RUN, Recorder, check_native_run, read, save, sha

BASE=RUN/'io-influence-path-clean60-multipass'
CLEAN=RUN.parent/'inputs/clean-60-v2'
WE=ROOT/'code/signal-trace/pipeline/weight_edit'
SRC=RUN/'receiver-state-function'
FROZEN=CLEAN/'clean-60-v2-half0-baseline-sha256.json'
RIDGE=.0015  # Tested simulator setting, not a recommended choice.

def local(s):return HERE/('challenger_test2'+s)
def sources():
    old=read(HERE/'challenger_test1_bindings.json')
    return [local(e) for e in ['_turn.py','.lean','_lean.txt','_declaration.json','_test.py']]+[
        HERE/'challenger_test1.py',HERE/'simulate_influence_organization.py',
        HERE/'carbon_test3_round2a_challenges_and_stars.py',
        ROOT/'spec/lean/InfluenceOrganization.lean',
        WE/'io_influence_path.py',WE/'io_influence_experiment.py',WE/'io_influence_ops.py',
        WE/'a2.py',WE/'a2_pattern.py',ROOT/'code/signal-trace/pipeline/research_guard/verify_round2.py',
        SRC/'declaration.json',SRC/'models.json',
        *[ROOT/q for q in old if Path(q).name in {'readback.py','snapshots.py','read_panel.py','replay.py',
                                                   'recorder.py','run_declaration.py','gguf_reader.py'}]]

def record(name,paths,run):
    dest=local(name+'_bindings.json')
    if sys.argv[1:]==['bind']:
        save(dest,{str(p.relative_to(ROOT)):sha(p) for p in paths})
        return
    check_native_run(SRC,SRC/'declaration.json')
    binding=read(dest)
    assert set(binding)=={str(p.relative_to(ROOT)) for p in paths}
    for q,h in binding.items():assert sha(ROOT/q)==h,q
    ev=Recorder(local(name+'_events.jsonl'),dict(project='weight-patterns',run=HERE.name,
        operation='challenger-quiet'+name,phase_name='archive_comparison',
        declaration_sha256=sha(local('_declaration.json')),source_bindings_sha256=sha(dest),
        reference_model_sha256=read(SRC/'models.json')['stock']['sha256']))
    ok=False
    try:
        run(ev)
        ok=True
    finally:
        ev.close('FINISHED' if ok else 'FAILED')
        print('maxRSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)

def operator_for(X,fraction):
    """Row-action: P=λ(M+λI)^−1, M=XᵀX/n. Use the smaller Gram."""
    n,d=X.shape
    lam=fraction*(X*X).sum()/d  # n cancels between Gram and ridge
    if n<d:
        return np.eye(d)-X.T@np.linalg.solve(X@X.T+lam*np.eye(n),X)
    return np.linalg.solve(X.T@X+lam*np.eye(d),lam*np.eye(d))

def contrasts(T,loc):
    cstarts=np.array([loc['offsets'][j][0] for j in loc['c_m']])
    members=[]; spread=[];counts=[]
    for i in loc['w_m']:
        s,e=loc['offsets'][i]
        active=s+np.flatnonzero(loc['gamma'][s:e]>0)
        ix=active[active>s]
        donors=loc['donor_global_rows'][ix]
        valid=donors>cstarts
        keep=valid.any(axis=1)
        ix,donors,valid=ix[keep],donors[keep],valid[keep]
        counts.append(dict(member=int(i),active=len(active),usable=len(ix),
                           pairs=int(valid.sum()),possible=len(active)*len(cstarts)))
        if not len(ix):continue
        weight=loc['gamma'][ix].astype(float)
        weight/=weight.sum()
        rows,cols=np.nonzero(valid)
        take=donors[rows,cols]
        cd=T[take].astype(float)-T[take-1]
        mean=np.zeros((len(ix),T.shape[1]))
        np.add.at(mean,rows,cd)
        count=valid.sum(1)
        mean/=count[:,None]
        wd=T[ix].astype(float)-T[ix-1]
        members.append(weight@(mean-wd))
        spread.append((cd-mean[rows])*np.sqrt(weight[rows]/count[rows])[:,None])
    return np.array(members),np.vstack(spread)/np.sqrt(len(spread)),counts

def agreement(D,spread,P):
    A=D@P
    a,b=A
    dot=lambda x,y:float(x@y)
    length=np.linalg.norm
    n=length(A)
    noise=length(spread@P)
    return dict(one_cross=dot(a,D[1]),two_cross=dot(a,b),
                cosine=dot(a,b)/float(length(a)*length(b)),
                pooled_contrast=float(n),donor_dispersion=float(noise),
                left_in_filtered_space=float(length(A-A@P)/n),
                contrast_over_dispersion=float(n/noise),
                trace=float(np.trace(P)),trace_squared=float((P*P).sum()))

def check_data():
    manifest=read(FROZEN)
    b=BASE/'baseline'
    assert sha(b/'index.json')==manifest['index_sha256']
    assert manifest['model_sha256']==read(SRC/'models.json')['stock']['sha256']
    assert set(manifest['files_sha256'])=={p.name for p in b.glob('*.f32')}
    for nm,digest in manifest['files_sha256'].items():
        assert sha(b/nm)==digest,nm
    index=read(b/'index.json')
    bgindex=read(BASE/'baseline-bg/index.json')
    assert bgindex['model_sha256']==index['model_sha256']==manifest['model_sha256']
    # Metadata only; no token, answer or parameter fields enter the arithmetic.
    rows=[(x['id'],x['steps'],x['correct'],x['question_positions']) for x in
          read(CLEAN/'clean-60-v2-observe-tokens.json') if x['half']==0]
    bg=read(CLEAN/'background-anchor-8.json')
    assert [r[0] for r in rows]==index['members']==manifest['members']
    assert [r['id'] for r in bg]==bgindex['members']
    files=[]
    for h,g in zip(index['matrices'],bgindex['matrices'],strict=True):
        l,k=h['layer'],h['kind']
        assert (g['layer'],g['kind'])==(l,k)
        assert h['rows']==sum(r[1]+r[3] for r in rows)
        assert g['rows']==sum(r['question']+r['steps'] for r in bg)
        files.append((str(l)+k[0],f'turn-{k}-{l}.f32'))
    assert files[0][0]=='0a' and len(files)==2*len({h['layer'] for h in index['matrices']})
    return rows,[r['steps'] for r in bg],files,len(manifest['files_sha256'])

def readsite(path):
    return np.memmap(path,dtype='<f4',mode='r').reshape(-1,1536)

def fold(rows,files,which):
    import torch
    from pipeline.weight_edit.io_influence_path import localize_cohort_steps
    flags=np.array([r[2] for r in rows])
    take=sorted(i for f in [True,False] for i in np.flatnonzero(flags==f)[which::2])
    offsets=np.cumsum([0]+[r[1] for r in rows])
    ix=np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in take])
    # One fold in memory. Contiguous [step,dim] per merge, as the CPU localizer consumes it.
    mat=np.empty((len(files),len(ix),1536),np.float32)
    for k,(_,file) in enumerate(files):mat[k]=readsite(BASE/'baseline'/file)[ix]
    loc=localize_cohort_steps(mat.transpose(1,0,2),[rows[i][1] for i in take],flags[take],
                              device=torch.device('cpu'))
    return ix,loc,[rows[i][0] for i in take]

def site(folds,lengths,file):
    t=readsite(BASE/'baseline'/file)
    bg=readsite(BASE/'baseline-bg'/file)[:sum(lengths)].astype(float)
    bgchunks=np.split(bg,np.cumsum(lengths)[:-1])
    X=np.vstack([np.diff(chunk,axis=0) for chunk in bgchunks]+[.5*bg])
    sets=[contrasts(t[ix],loc) for ix,loc,_ in folds]
    D=np.stack([a.mean(0) for a,_,_ in sets])
    spread=np.vstack([s for _,s,_ in sets])
    I=np.eye(D.shape[1])
    P=operator_for(X,RIDGE)
    results={label:agreement(D,spread,A) for label,A in
          [('unfiltered',I),('simulator',P),('reversed',P[::-1,::-1]),('trace',operator_for(X,1.))]}
    return dict(views=results,background_rows=len(X),
                lambda_sim=float(RIDGE*np.mean(X*X))),[s[2] for s in sets]

def run(ev):
    import torch
    start=time.monotonic()
    with ev.span('research.invocation',attributes={'phase_name':'frozen_trace_inventory'}):
        rows,lengths,files,n=check_data()
    folds=[]
    for i in range(2):
        with ev.span('research.invocation',attributes={'phase_name':'fold_isolated_localization','fold':i}):
            folds.append(fold(rows,files,i))
            print('fold',i,'elapsed',round(time.monotonic()-start,1),flush=True)
    data={}; detail=[]
    with ev.span('research.invocation',attributes={'phase_name':'ordinary_transition_contrast'}):
        for name,file in files:
            data[name],counts=site(folds,lengths,file)
            if not detail:detail=counts
            else:assert detail==counts
    info=[]
    for i,((_,loc,names),counts) in enumerate(zip(folds,detail)):
        info.append(dict(fold=i,members=names,threshold=loc['tau_emerge'],rows=counts))
    base=[v['views'] for k,v in data.items() if k!='0a']
    summary={}
    for label in base[0]:
        def values(field,key=label):return np.array([v[key][field] for v in base])
        def retention(field):return float(values(field).sum()/values(field,'unfiltered').sum())
        summary[label]=dict(
            positive_cross=int(sum(values('two_cross')>0)),
            median_cosine=float(np.median(values('cosine'))),
            pooled_one_cross_fraction=retention('one_cross'),
            pooled_two_cross_fraction=retention('two_cross'),
            median_contrast_retained=float(np.median(values('pooled_contrast')/values('pooled_contrast','unfiltered'))),
            median_dispersion_retained=float(np.median(values('donor_dispersion')/values('donor_dispersion','unfiltered'))),
            median_relative_contrast=float(np.median(values('contrast_over_dispersion')/values('contrast_over_dispersion','unfiltered'))),
            relative_improved=int(sum(values('contrast_over_dispersion')>values('contrast_over_dispersion','unfiltered'))),
            median_left=float(np.median(values('left_in_filtered_space'))),
            median_effective_energy_width=float(np.median(values('trace_squared'))))
    save(local('_turns.json'),dict(frozen_files=n,folds=info,torch=torch.__version__,numpy=np.__version__,
         excluded_control='0a',summary=summary,sites=data,seconds=time.monotonic()-start))
    print(summary,flush=True)

if __name__=='__main__':
    paths=sources()+[FROZEN,CLEAN/'clean-60-v2-observe-tokens.json',CLEAN/'background-anchor-8.json',
                    BASE/'declaration.json',BASE/'baseline-bg/index.json',*sorted((BASE/'baseline-bg').glob('turn-*.f32'))]
    record('',paths,run)
