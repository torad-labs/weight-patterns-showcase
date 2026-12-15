"""Summarize the private CPU jobs without pooling different machines' trajectories."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from join6 import H,PACKS,read,save,stage,get,sha,audit_natural,transitions,first_difference
from contrasts6 import compare
R=H/'remote'
ARMS=['0','63','1','62','8','32']

def load(k):return read(R/(k+'.json'))

def main():
    archive=get('archive');base=get('fresh-fields');events=get('natural-events')['events']
    src={k:get('fresh-'+k)['rows'] for k in PACKS}
    audit=load('natural-audit')
    rows={k:load('continuation-'+k)['rows'] for k in ARMS}
    traces={**src,'early':get('continuation-1')['rows']}
    old={'0':'stock','63':'best','1':'early'}
    fields={};controls={};gains={}
    for m,item in rows.items():
        assert list(item)==list(rows['0']) and set(item)==set(base['stock'])
        fields[m]={k:{f:v for f,v in y.items() if f not in ('ids','content')} for k,y in item.items()}
        gains[m]={d:transitions(archive[d],rows['0'],item) for d in ('physics','index')}
        if m in old:
            comparison={}
            for k,a in item.items():
                b=traces[old[m]][k]
                comparison[k]=dict(same_ids=a['ids']==b['ids'],first_difference=first_difference(a['ids'],b['ids']),
                    same_fields=all(a.get(key)==(b if m=='1' else base[old[m]][k]).get(key) for key in
                                    ('ended','exact','avail','req','verdict','got_num','got_verdict')))
            controls[m]=comparison
    original={t:{d:transitions(archive[d],base['stock'],base[t]) for d in ('physics','index')} for t in PACKS}
    detail={t:audit_natural(events,audit,t,archive,original,src,rows if t=='best' else {}) for t in ('best','current')}
    # Compare each shared decision exactly once even when two event labels identify it.
    aligned={}
    for m,table in detail['best']['hybrid_common'].items():
        uniq={}
        for r in table:
            event=events[r['event']]
            k=event['index']
            assert uniq.setdefault(k,r['match'])==r['match']
        aligned[m]=dict(distinct=len(uniq),same=sum(uniq.values()),mismatch=[k for k,v in uniq.items() if not v])
    groups={}
    for tag in ('best','current'):
        grouped={}
        for i,e in enumerate(events):
            if e['event'].startswith('fork.') and e['source']!=tag:continue
            grouped.setdefault(e['source']+'/'+e['event'],[]).append(i)
        groups[tag]={k:compare([events[i] for i in ii],[audit['rows'][tag][i] for i in ii],audit['labels']) for k,ii in grouped.items()}
    save(R/'natural-comparisons.json',groups)
    out=dict(status='Completed off-host. Native, original CPU, and matched worker continuation results remain separate.',
        resumed=['replay-natural','audit-natural','tables-natural','continuation-62','continuation-8','continuation-32','assembly'],
        calibration_repeats=['0','63','1'],cpu_environment=load('remote-receipt'),inputs_sha256={str(k.relative_to(H)):sha(k) for k in files},
        earlier_record='initial-result.json',reported_fields=fields,within_worker=gains,vs_original_cpu=controls,
        matched_history_alignment=aligned,role_and_fork_tables=detail,stage_seconds={k:load('continuation-'+k)['seconds'] for k in ARMS},
        natural_replay=load('natural-internal'),audit_accounting_error=audit['maximum_projection_error'],
        role_groups_sha256=sha(R/'natural-comparisons.json'))
    save(R/'result.json',out)
    print('measured CPU comparisons',[(m,gains[m]['physics']['exact'],gains[m]['index']['exact']) for m in ARMS])
    print('alignment',aligned)
    for tag,report in detail.items():print(tag,report['calibration'])

files=[Path(__file__),H/'join6.py',H/'contrasts6.py',H/'offhost.json',H/'kit.json',H/'initial-result.json',
       *(H/(k+'.json') for k in ('archive','natural-events','fresh-fields','fresh-stock','fresh-best','fresh-current','continuation-1')),
       *(R/(k+'.json') for k in ('remote-receipt','natural-audit','natural-internal')),
       *(R/('continuation-'+m+'.json') for m in ARMS)]
if __name__=='__main__':
    with stage('remote-assembly',files):main()
