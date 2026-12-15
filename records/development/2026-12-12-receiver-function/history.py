"""Retrospective join of already qualified native comparisons. No model or decoding."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'studies/04-round-2-overlap/runs/receiver-state-function'))
from readback import np, ROOT, admit, read, save, stats
BASE=ROOT/'studies/03-round-1-single-pair-edits'
A,B,C,D=[BASE/n/'run' for n in ('A-weight-edit','B-selective-footprint','C-connected-preservation','D-background-sensitivity')]
STAGES=['projection_out-16','attn_post_norm-16','l_out-16','l_out-24','l_out-34','result_norm']
CASES=('block-changed','sled-changed','block-base','block-m4-changed')

def index(lst):
    return {row['id']:row for row in lst if row['id'] in CASES}

def matrix(pair):
    pred=pair['predictions']
    n=pair['boundary']['eligible']
    assert len(pred)==n
    assert [p['step'] for p in pred]==list(range(n))
    mm=[{m['name']:m for m in p['measures']} for p in pred]
    assert all(m['kqv_out-16']['absolute']==0 for m in mm)
    return dict(pos=np.array([p['position'] for p in pred]),
        **{field:np.array([[m[k][field] for k in STAGES] for m in mm]) for field in
            ('absolute','relative','originalNorm','editedNorm')})

def main():
    docs=[index(read(path)) for path in (A/'cases.json',B/'candidate-cases.json',C/'candidate-cases.json',D/'candidate-cases.json')]
    b=index(read(B/'candidate-traces.json')['cases'])
    c=index(read(C/'connected-traces.json')['cases'])
    d=index(read(D/'candidate-index.json')['cases'])
    grades=[index(read(p)['rows']) for p in (B/'candidate-assessment.json',C/'assessment.json',D/'candidate-assessment.json')]
    account={}
    tables={}
    for name in CASES:
        ids=docs[0][name]['tokens']
        assert all(r[name]['tokens']==ids for r in docs)
        assert len({g[name]['original']['contentSha256'] for g in grades})==1
        pairs={(p['left'],p['right']):p for p in c[name]['pairs']}
        raw={'A':pairs['original','A'],'C':pairs['original','C'],'D1':d[name]['pairs'][0]}
        if name in b: raw['B']=b[name]
        whole={k:matrix(p) for k,p in raw.items()}
        tri=matrix(pairs['A','C'])
        n=min(len(m['pos']) for m in whole.values())
        assert len(tri['pos'])>=n
        for k,m in whole.items():
            assert np.array_equal(m['pos'][:n],np.arange(len(ids)-1,len(ids)-1+n))
            assert np.array_equal(m['originalNorm'][:n],whole['A']['originalNorm'][:n])
        a=whole['A']['absolute'][:n]; cc=whole['C']['absolute'][:n]
        assert np.array_equal(tri['originalNorm'][:n],whole['A']['editedNorm'][:n])
        assert np.array_equal(tri['editedNorm'][:n],whole['C']['editedNorm'][:n])
        ac=tri['absolute'][:n]
        angle=(a*a+cc*cc-ac*ac)/(2*a*cc)
        assert np.isfinite(angle).all()
        tables[name+'__A_C_displacement_cos']=angle
        points={'first':0,'last_common':n-1}
        if name=='block-changed':points['design']=235
        entry=dict(n=n,shared_prompt_length=len(ids),boundary={k:r['boundary'] for k,r in raw.items()},
            angles_by_stage={k:stats(angle[:,i]) for i,k in enumerate(STAGES)},
            anchor_cos={event:angle[ix].tolist() for event,ix in points.items()},
            chain_grades=dict(original=grades[-1][name]['original']['correctNumericalChainAndConclusion'],
                **{k:g[name]['candidate']['correctNumericalChainAndConclusion'] for k,g in zip(('B','C','D1'),grades)}),
            arms={})
        for k,m in whole.items():
            t=m['relative'][:n]
            tables[name+'__'+k+'__relative']=t
            tables[name+'__'+k+'__absolute']=m['absolute'][:n]
            entry['arms'][k]=dict(median_relative=np.median(t,axis=0).tolist(),
                anchor_relative={event:t[ix].tolist() for event,ix in points.items()},
                anchor_absolute={event:m['absolute'][ix].tolist() for event,ix in points.items()},
                rank_fraction_at_last_common=(t<=t[-1]).mean(0).tolist(),
                max_relative=t.max(0).tolist(),peak_step=t.argmax(0).tolist())
        if 'B' in whole:
            x=whole['B']['relative'][:n]
            entry['B_ge_D1_counts']=(x>=whole['D1']['relative'][:n]).sum(0).tolist()
        account[name]=entry
    # All 12 additional controls: identify how common a large final-state effect is without changed answers.
    controls={}
    for c0 in read(D/'candidate-index.json')['cases']:
        if c0['id'] in CASES:continue
        pair=c0['pairs'][0]
        assert pair['boundary']['divergence'] is None
        m=matrix(pair)['relative']
        controls[c0['id']]=dict(group=c0['group'],n=len(m),median=np.median(m,axis=0).tolist(),peak=m.max(0).tolist())
    save(HERE/'timeline.json',dict(stage_order=STAGES,matched=account,unchanged_D1_controls=controls))
    with (HERE/'timeline.npz').open('xb') as f:np.savez_compressed(f,**tables)
    for name,row in account.items():
        print(name,row['n'],row['chain_grades'])
        for k,v in row['arms'].items():
            print(k, 'median',np.round(np.array(v['median_relative'])[[0,-1]]*100,4),'at shared end %',np.round(np.array(v['anchor_relative']['last_common'])*100,4),'design %',np.round(np.array(v['anchor_relative'].get('design',[]))*100,4))
        print('AC cos end',np.round(row['anchor_cos']['last_common'],4),'B>=D',row.get('B_ge_D1_counts'))

if __name__=='__main__':
    ev=admit(HERE,'history')
    ok=False
    try:
        with ev.span('research.invocation',attributes={'phase_name':'native_history_join'}):main()
        ok=True
    finally:ev.close('FINISHED' if ok else 'FAILED')
