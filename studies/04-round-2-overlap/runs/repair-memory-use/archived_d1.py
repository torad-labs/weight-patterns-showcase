"""Read historical records only. No model, prediction, or evaluation data are generated."""
import hashlib,json,statistics
from pathlib import Path
H=Path(__file__).resolve().parent;root=H.parents[3]
d=root/'studies/03-round-1-single-pair-edits/D-background-sensitivity/run'
a=d.parents[1]/'A-weight-edit/run'
def j(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def index(rows):return {v['id']:v for v in rows}
def common(x,y):return next((n for n,(i,j) in enumerate(zip(x,y)) if i!=j),min(len(x),len(y)))
files=[d/(k+'.json') for k in ('native-applied','candidate-index','candidate-assessment','candidate-native-summary','candidate-cases','candidate-design')]+[a/'cases.json',a/'original-plain.stdout.jsonl']
patch=j(files[0]);assert patch['tensor']=='blk.16.attn_output.weight' and patch['bytes_changed_outside_target']==0
ix=j(files[1]);assess=index(j(files[2])['rows']);old=index(map(json.loads,(a/'original-plain.stdout.jsonl').read_text().splitlines()));cases=index(j(a/'cases.json'));newcases=index(j(d/'candidate-cases.json'))
summary=index(j(files[3])['cases'])
picked=[];total=0
for c in ix['cases']:
    name=c['id'];pair,=c['pairs'];assert pair['arm']=='D'
    pred=pair['predictions'];assert len(pred)==pair['boundary']['eligible']==summary[name]['boundary']['eligible']
    obs=[{m['name']:m for m in p['measures']} for p in pred];n=len(obs);total+=n
    eq=sum(m['kqv_out-16']['absolute']==0 for m in obs);change=sum(m['projection_out-16']['absolute']>0 for m in obs)
    row=dict(case=name,decisions=n,identical_mixed_value_inputs=eq,changed_projected_writes=change,
             max_input_displacement=max(m['kqv_out-16']['absolute'] for m in obs),
             median_relative_write_change=statistics.median(m['projection_out-16']['relative'] for m in obs),
             fork=pair['boundary']['divergence'],last_absolute_position=pred[-1]['position'],
             last_relative_write_change=obs[-1]['projection_out-16']['relative'])
    if name in ('block-base','block-changed','sled-changed','block-m4-changed'):
        result=d/'candidate-plain'/name/'result.json';files.append(result);new=j(result);baseline=old[name];ar=assess[name]
        assert cases[name]['tokens']==newcases[name]['tokens']==j(result.with_name('case.json'))['tokens']
        files.append(result.with_name('case.json'))
        assert common(baseline['tokens'],new['tokens'])==pair['boundary']['common']
        for src,v in [('original',baseline),('candidate',new)]:
            assert hashlib.sha256(v['content'].encode()).hexdigest()==ar[src]['contentSha256']
        row.update(original_grade=ar['original']['notes'],D1_grade=ar['candidate']['notes'],original_chain=ar['original']['correctNumericalChainAndConclusion'],D1_chain=ar['candidate']['correctNumericalChainAndConclusion'],matched_prompt_ids=len(cases[name]['tokens']))
    picked.append(row)
new=[v for v in assess.values() if v['group']=='physics-new']
out=dict(scope='New join of existing native capture measurements; not a new GPU run or a reread of the deleted bulk vectors.',patch=patch,measured_decisions=total,cases=picked,previously_correct_old28_identical=sum(x['population']=='old28' and bool(x['original']['correctNumericalChainAndConclusion']) and x['identicalTokens'] for x in assess.values()),four_extra_physics={x['id']:[x['original']['correctNumericalChainAndConclusion'],x['candidate']['correctNumericalChainAndConclusion']] for x in new},sources={str(p.relative_to(root)):sha(p) for p in files})
with (H/'d1-reanalysis.json').open('x') as f:json.dump(out,f,indent=1)
print(total,sum(r['identical_mixed_value_inputs'] for r in picked),sum(r['changed_projected_writes'] for r in picked))
for r in picked[:4]:print(r['case'],r['decisions'],r['median_relative_write_change'],r['last_relative_write_change'])
