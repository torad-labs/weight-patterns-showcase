"""Join the independent historical and CPU comparisons, never choose a checkpoint."""
from pathlib import Path
import sys,collections
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study6 import H,V,PACKS,stage,read,save,sha

MASKS=['1','62','8','32']
def get(s):return read(H/(s+'.json'))
def first_difference(x,y):return next((i for i,(a,b) in enumerate(zip(x,y)) if a!=b),None)

def transitions(keys,x,y):
    new=[k for k in keys if not x[k]['exact'] and y[k]['exact']]
    lost=[k for k in keys if x[k]['exact'] and not y[k]['exact']]
    return dict(exact=sum(y[k]['exact'] for k in keys),new=new,lost=lost,
        kept=[k for k in keys if x[k]['exact'] and y[k]['exact']],
        new_from_completed=[k for k in new if x[k]['ended']],
        lost_to_cutoff=[k for k in lost if not y[k]['ended']],
        cutoff=[k for k in keys if not y[k]['ended']])

def audit_natural(meta,audit,tag,archive,generated,src,arms):
    labels=audit['labels'];rows=audit['rows'][tag]
    at=lambda k:labels.index(str(k))
    decisions=[];fork=[];matches=collections.defaultdict(list);replayed={k:[] for k in arms}
    for i,(q,r) in enumerate(zip(meta,rows,strict=True)):
        name=q['name'];ev=q['event'];source=q['source'];j=q['step']
        if ev.startswith('fork.') and source!=tag:continue
        if source not in ('stock',tag):continue
        u=src[source][name]['ids'];y=r['first']
        if ev.startswith('fork.'):
            assert u[j]==q['a'] and src['stock'][name]['ids'][j]==q['b']
            matches['fork_stock'].append(y[0]==q['b'])
            matches['fork_revision'].append(y[63]==q['a'])
        else:
            assert u[j]==q['recorded']
            matches['natural_'+source].append(y[0 if source=='stock' else 63]==q['recorded'])
        # The outcome of a hybrid on its own path is a validation only if this entire prefix agrees.
        for m,x in arms.items():
            h=x[name]['ids']
            if len(h)>j and h[:j]==u[:j]:
                replayed[m].append(dict(event=i,name=name,step=j,match=h[j]==y[int(m)]))
        d=dict(index=i,name=name,event=ev,source=source,step=j,ids=[q['a'],q['b']],
            first={t:y[at(t)] for t in [0,1,62,8,32,63,'add24','drop24',*labels[66:]]},
            margins=[r['margin'][k] for k in (0,63)],change=r['change'],
            mean_toggle=[r['toggles'][str(1<<b)]['mean'] for b in range(6)],
            early_insert=r['toggles']['1']['insert'],early_present=r['toggles']['1']['present'],
            present24=r['present24'],early_X=r['margin'][at('0.X')]-r['margin'][0],
            early_K=r['margin'][at('0.K')]-r['margin'][0],mid_held=r['margin'][at('full.mid_off')]-r['margin'][0],
            late_held=r['margin'][at('full.late_off')]-r['margin'][0],
            changed_first=y[63]!=y[0])
        if ev.startswith('fork.'):fork.append(d)
        else:decisions.append(d)
    groups={}
    for s in ('stock',tag):
        for key in sorted({q['event'] for q in decisions}):
            z=[q for q in decisions if q['event']==key and q['source']==s]
            if not z:continue
            groups[s+'/'+key]=dict(n=len(z),change=float(np.mean([q['change'] for q in z])),
                   increase=sum(q['change']>0 for q in z),
                   toggles=np.mean([q['mean_toggle'] for q in z],0).tolist(),
                   first_changes=[q['name'] for q in z if q['changed_first']])
    forks={}
    for dom in ('physics','index'):
        for kind,ids in [('all',archive[dom]),('archive_gain',archive['sets'][tag][dom+'_gain']),
                         ('cpu_gain',generated[tag][dom]['new']),('archive_loss',archive['sets'][tag][dom+'_loss'])]:
            cases=[q for q in fork if q['name'] in ids]
            if not cases:continue
            forks[dom+'/'+kind]=dict(n=len(cases),names=[q['name'] for q in cases],
                 revised_choice={m:[q['name'] for q in cases if q['first'][m]==q['ids'][0]] for m in cases[0]['first']},
                 toggles=np.mean([q['mean_toggle'] for q in cases],0).tolist())
    return dict(groups=groups,forks=forks,first_divergences=fork,decisions=decisions,
        calibration={k:dict(n=len(v),same=sum(v)) for k,v in matches.items()},hybrid_common=replayed)

def main():
    archive=get('archive');fresh=get('fresh-fields')
    cpu={k:get('fresh-'+k)['rows'] for k in PACKS}
    arms={k:get('continuation-'+k)['rows'] for k in MASKS}
    base=fresh['stock'];ids=['physics','index']
    contrasts={};control={}
    for t,z in {**fresh,**arms}.items():
        contrasts[t]={k:transitions(archive[k],base,z) for k in ids}
        if t in fresh:
            control[t]={d:dict(fields_equal=sum(z[k]['fields_agree'] for k in archive[d]),
                same_tail=sum(z[k]['matches_tail'] for k in archive[d]),exact_ids=[k for k in archive[d] if z[k]['exact']])
                for d in ids}
    natural=get('natural-events')['events'];ad=get('natural-audit')
    detail={t:audit_natural(natural,ad,t,archive,contrasts,cpu,arms if t=='best' else {}) for t in ('best','current')}
    tracked={name:{t:{k:r.get(k) for k in ('exact','ended','avail','req','verdict','got_num','got_verdict','climb_add','sub_err') if k in r}
       for t,rows in {**fresh,**arms}.items() for r in [rows[name]]} for name in base}
    fixed=get('fixed-comparisons')
    small={t:dict(paired=v['paired'],groups={k:dict(before=x['before']['mean'],after=x['after']['mean'],change=x['delta'],
           mean_toggle=[x['toggles'][str(1<<i)]['mean']['mean'] for i in range(6)],O24_on=x['O24_on']['mean'],
           first=x['first'],cross={m:d['mean'] for m,d in x['paths'].items()}) for k,x in v['groups'].items()})
           for t,v in fixed.items()}
    out=dict(scope='Retrospective archived transitions, controlled and fresh CPU histories, Pass 2 whole-path comparisons only.',
             model_hashes={k:v[1] for k,v in PACKS.items()},archive_sets=archive['sets'],cpu=contrasts,case_fields=tracked,
             cpu_vs_archive=control,mask_order=['early O','early F','middle O','middle F','late O','late F'],
             fixed=small,natural=detail,artifacts={p.name:sha(p) for p in SOURCES if p.parent==H})
    print('primary',[(k,v['index']['exact'],v['physics']['exact']) for k,v in contrasts.items()])
    for t,q in detail.items():
        print(t,'calibration',q['calibration'],'hybrid',[ (k,len(v),sum(q['match'] for q in v)) for k,v in q['hybrid_common'].items()])
    save(H/'result.json',out)

SOURCES=[Path(__file__),H/'test_join.py',H/'archive.json',H/'fresh-fields.json',H/'reviewed.json',H/'forks.json',
        *(H/('continuation-'+m+'.json') for m in MASKS),*(H/('fresh-'+k+'.json') for k in PACKS),
        *(H/(k+'-'+f+'.json') for k in ('fixed','natural') for f in ('audit','comparisons','events','internal'))]
if __name__=='__main__':
    with stage('assembly',SOURCES):main()
