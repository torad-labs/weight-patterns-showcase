"""Archive-only, terminate the paired measurement at each first unequal prediction."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evidence import H,U,D1,read,save,sha,study
EVENTS={'block-changed':[(151,205),(166,222)],'block-base':[(151,205),(166,222)],
        'sled-changed':[],'block-m4-changed':[(175,223)]}

def measure(p,mode):
    z=p[mode];v={q['id']:q['logit'] for q in z['top']}
    m={t['name']:t for t in p['measures']}
    assert m['kqv_out-16']['absolute']==0
    return dict(step=z['step'],selected=z['selected'],plus=v[900],minus=v[753],
        margin=v[900]-v[753],relative_change={k:a['relative'] for k,a in m.items()})

def main():
    src=D1/'candidate-index.json'; old=D1.parents[1]/'A-weight-edit/run/cases.json'
    new=D1/'candidate-cases.json';e=U/'d1-reanalysis.json'
    with study('d1',[Path(__file__),src,old,new,e]):
        d=read(e)
        for f in (src,old,new):assert sha(f)==d['sources'][str(f.relative_to(D1.parents[3]))]
        tables=[{z['id']:z for z in read(f)} for f in [old,new]]
        observations={q['case']:q for q in d['cases']}
        raw={r['id']:r for r in read(src)['cases']}
        results={}
        for key,events in EVENTS.items():
            assert tables[0][key]['tokens']==tables[1][key]['tokens']
            row,=raw[key]['pairs']
            p=row['predictions'];lim=row['boundary']['common']
            assert all(i['original']['selected']==i['edited']['selected'] for i in p[:lim])
            assert len(p)==observations[key]['decisions']
            item=dict(shared_consumed=lim,first_fork=row['boundary']['divergence'],comparisons=[])
            for a,b in events:
                assert b<lim
                vals={}
                for source in ('original','edited'):
                    x=measure(p[a],source);y=measure(p[b],source)
                    assert x['selected']==900 and y['selected']==753
                    vals[source]=dict(descent=x,friction=y,contrast=x['margin']-y['margin'])
                vals['change']=vals['edited']['contrast']-vals['original']['contrast']
                item['comparisons'].append(vals)
            results[key]=item
        save(H/'d1.json',dict(units='stored native scores (after softcap)',cases=results))
        print({k:[x['change'] for x in v['comparisons']] for k,v in results.items()})
if __name__=='__main__':main()
