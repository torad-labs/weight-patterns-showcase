"""Matched outcome reductions for the fixed Store and conditional replays."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evidence import H,read,save,study
import numpy as np
PLUS,MINUS=900,753

def group(arms,tag,ix):
    base=arms[tag+'/live']
    pos=[base['row'].index(i) for i in ix]
    length=lambda v:float(np.linalg.norm(v))
    out={}
    for name,z in arms.items():
        if name.rsplit('/',1)[0]!=tag:continue
        key=name.rsplit('/',1)[1]
        assert z['row']==base['row']
        val={k:np.array(v)[pos] for k,v in z.items()}
        row={k:dict(signed=v.tolist(),norm=length(v)) for k,v in val.items()
             if k in ('change','fixed_denom_change','late','mid','late_fixed','mid_fixed')}
        row.update(winners=val['winner'].tolist(),plus=int(sum(val['winner']==PLUS)),
                   minus=int(sum(val['winner']==MINUS)),late_norm=length(val['late_l2']))
        out[key]=row
    return out

def shifts(panel,nat,arms):
    names=panel['names'];raw=[nat[n] for n in names]
    cases={};labels=[]
    for d,f in panel['roles']:
        assert raw[f]['original']==MINUS
        key=names[d].split('/')[0]
        a,b=raw[d]['margin'],raw[f]['margin']
        c,e=raw[d]['native'],raw[f]['native']
        cases[key]=dict(down=a,friction=b,contrast=a-b,native_contrast=c-e,
             interval=[-a,-b],native_interval=[-c,-e],failed=raw[d]['original']==MINUS)
        labels.append(key)
    wrong=[k for k in labels if cases[k]['failed']]
    def shared(field):
        return [max(cases[k][field][0] for k in wrong),min(cases[k][field][1] for k in wrong)]
    summary={}
    for tag,r in arms.items():
        if not tag.split('/')[1].startswith(('add','donor')):continue
        assert r['row']==list(range(len(raw)))
        item={};won=[];lost=[];floss=[]
        for key,(d,f) in zip(labels,panel['roles']):
            before=cases[key]
            okd=r['winner'][d]==PLUS;okf=r['winner'][f]==MINUS
            if not okf:floss.append(key)
            if before['failed'] and okd and okf:won.append(key)
            if not before['failed'] and not (okd and okf):lost.append(key)
            y,z=r['change'][d],r['change'][f]
            item[key]=dict(down_change=y,friction_change=z,contrast_change=y-z,
                down=r['margin'][d],friction=r['margin'][f],down_plus=okd,friction_minus=okf)
        summary[tag]=dict(unlocked=won,lost=lost,friction_lost=floss,detail=item,
            median_abs_contrast_change=float(np.median([abs(item[k]['contrast_change']) for k in wrong])))
    return dict(natural=cases,failures=wrong,common_interval=shared('interval'),
                native_common_interval=shared('native_interval'),conditions=summary)

def main():
    panel=read(H/'panel.json')
    nat=read(H/'natural.json')['cases']
    arms=read(H/'audit.json')['conditions']
    subjects=np.array(panel['speed_pairs']).flatten().tolist()
    valid=[i for i,k in enumerate(panel['names']) if k.endswith('/descent')]
    controls=[j for i,j in panel['roles']]
    info=read(H/'sites.json')
    per={}
    for n,site in info['sites'].items():
        per[n]={}
        for label in site['post_norm_change']:
            name=n+'/'+label
            if label.startswith('role_'):
                per[n][label]={key:group(arms,name,ix) for key,ix in [('descent',valid),('friction',controls)]}
            else:
                per[n][label]={'cross':group(arms,name,subjects)}
    extra=read(H/'closure-results.json')['conditions']
    closure={}
    for tag,arm in extra.items():
        if not tag.endswith('/live'):continue
        label=tag.rsplit('/',1)[0]
        closure[label]=dict(indices=arm['row'],conditions=group(extra,label,arm['row']))
    result=dict(names=panel['names'],cross_indices=subjects,descent=valid,friction=controls,
        slot_comparison=closure,slot_details='closure-results.json',
        calibration=dict(matches=sum(x['first']==x['original'] for x in nat.values()),
             max_error=max(abs(x['error']) for x in nat.values()),
             median_error=float(np.median([abs(x['error']) for x in nat.values()]))),
        shifts=shifts(panel,nat,arms),d1=read(H/'d1.json'),readers=per,original=nat,
        full='audit.json',controls=read(H/'arms.json')['self_residual'],geometry='sites.json')
    save(H/'result.json',result)
if __name__=='__main__':
    with study('summary',[Path(__file__),*[H/(k+'.json') for k in
        ['panel','audit','natural','d1','arms','sites','closure','closure-results']]]):main()
