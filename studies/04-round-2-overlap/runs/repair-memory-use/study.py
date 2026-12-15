"""Shared research records. No grading in the activation reader."""
from pathlib import Path
import hashlib, json, sys
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent; ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT/'code/signal-trace'))
from pipeline.native_records.run_declaration import check_native_run
from pipeline.observability.recorder import Recorder
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):
    with Path(p).open('x') as f:json.dump(x,f,allow_nan=False,indent=1);f.write('\n')
D=read(HERE/'declaration.json'); MODELS={k:ROOT/v for k,v in D['models'].items()}
def admit(stage):
    check_native_run(HERE,HERE/'declaration.json')
    for r in read(HERE/(stage+'-bindings.json')):
        assert sha(ROOT/r['path'])==r['sha256'],r['path']
def recorder(stage):
    return Recorder(HERE/'observability'/stage/'events.jsonl',dict(project='weight-patterns',run=HERE.name,operation='repair-memory-use-'+stage,phase_name=stage,model_sha256=D['digests']['iter3'],reference_model_sha256=D['digests']['stock'],declaration_sha256=sha(HERE/'declaration.json')))
def cohort():
    w={r['id']:r for r in read(RUNS/'wide-overlap/members.json')}
    audits={s:{a['id']:a for a in read(RUNS/f'io-influence-path-{s}/fresh-evaluation.json')['descriptive_physics_audit']['answers']} for s in ('iter1','iter3')}
    items={};histories={}
    for c in D['discovery']+D['behavior']:
        a=w[c];pr=list(a['tokens']);seqs=[a['recorded_tokens']];src={};outcomes={}
        for s in audits:
            row=audits[s][c];assert row['split']=='fitted_half0' and bool(row['originally_correct'])==bool(a['judged']['complete'])
            f,=(RUNS/f'io-influence-path-{s}'/'own').glob('*/'+c+'/result.json')
            case=read(f.with_name('case.json'));obj=read(f)
            assert pr==case['tokens'] and c==obj['id']==case['id'] and len(pr)==obj['prompt_tokens']
            assert len(obj['tokens'])==row['edited_steps']
            seqs.append(obj['tokens']);src[s]={'result':str(f.relative_to(ROOT)),'sha256':sha(f),'case_sha256':sha(f.with_name('case.json'))}
            outcomes[s]={k:row[k] for k in ('originally_correct','complete_ok','avail_ok','req_ok','verdict_ok','stopped_limit')}
        n=min(map(len,seqs)); n=next((j for j in range(n) if len({v[j] for v in seqs})!=1),n)
        identical=all(v==seqs[0] for v in seqs)
        # On an identical ended trace the last emitted ID is not a consumed input.
        consumed=n-int(n>0 and any(n==len(v) for v in seqs))
        ids=pr+seqs[0][:consumed]
        assert all(pr+v[:consumed]==ids for v in seqs)
        items[c]=dict(parameters=a['parameters'],expected=a['expected'],stock_judgment=a['judged'],historical=outcomes,sources=src,prompt_length=len(pr),shared_generated_consumed=consumed,identical_to_end=identical,prefix_len=len(ids),max_tokens=a['max_tokens'],prefix_sha256=hashlib.sha256(np.asarray(ids,'<i4').tobytes()).hexdigest())
        histories[c]=(pr,ids)
    assert not ({tuple(sorted(items[c]['parameters'].items())) for c in D['discovery']} & {tuple(sorted(items[c]['parameters'].items())) for c in D['behavior']})
    return items,histories
