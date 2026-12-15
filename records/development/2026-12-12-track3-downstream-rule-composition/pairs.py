"""External paired summaries. Preserve all native and reconstructed disagreements."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from evidence import HERE,DOM,read,save,study

def average(x):return float(np.mean(x))
def delta(x):return x[:,1]-x[:,0]

def pair_stats(m,choice):
    l,r=m.T
    one,two=choice.T
    return dict(n=len(l),left=average(l),right=average(r),center=average(m),slope=average(r-l),
                invert=int(sum(r<l)),ties=int(sum(r==l)),
                north_signs=int(sum((l<0)&(r>0))),south_signs=int(sum((l>0)&(r<0))),
                north_pairs=int(sum((one=='west')&(two=='east'))),
                south_pairs=int(sum((one=='east')&(two=='west'))),
                west_both=int(sum((one=='west')&(two=='west'))),
                east_both=int(sum((one=='east')&(two=='east'))),
                east=int(np.sum(choice=='east')),other=int(np.sum(choice=='other')))

def score(data,info,geo):
    names=info['names']
    lr=np.array(info['left_right']).reshape(2,-1,2)
    groups=info['groups'].copy()
    keys=groups['all']
    rows=data['rows']
    groups['north_success']=[key for key,ix in zip(keys,lr[0])
        if all(rows[j]['original']==rows[j]['expected'] for j in ix)]
    assert len(groups['north_success'])==6
    for n in range(2):
        goal=['west','east'] if n==0 else ['east','west']
        assert all([rows[i]['expected'] for i in u]==goal for u in lr[n])
    result={}
    contrasts={}
    for tag,v in data['arms'].items():
        m=np.array(v['margin'])[lr]
        # Signed right-minus-left in each i,u,o,v; average both u and v at fixed i,o.
        contrasts[tag]={dom:delta(m[index]).reshape(2,2,2,2).mean((1,3)).tolist()
                        for index,dom in enumerate(DOM)}
    with np.load(HERE/'trajectory.npz',allow_pickle=False) as z:
        geometry={k:z[k].astype(float) for k in ['x24','a24','slot_raw','swap_effect','end24','end34','final']}
    for label,subset in groups.items():
        sel=[keys.index(k) for k in subset]
        pairs=lr[:,sel]
        out={}
        native=np.asarray([r['original'] for r in rows])[pairs]
        for name,v in data['arms'].items():
            m=np.array(v['margin'])[pairs]
            c=np.array(v['first'])[pairs]
            out[name]={dom:dict(**pair_stats(m[n],c[n]),
                         changed_vs_self=int((c[n]!=native[n]).sum()),
                         equal_partner=int((c[n]==native[1-n]).sum()))
                       for n,dom in enumerate(DOM)}
        part={}
        for k,w in data['partition'].items():
            x=np.array(w)[pairs]
            part[k]=dict(north_center=average(x[0]),south_center=average(x[1]),
                north_slope=average(delta(x[0])),south_slope=average(delta(x[1])),
                center_change=average(x[1]-x[0]),
                slope_change=average(delta(x[1])-delta(x[0])))
        base=out['cube_0000']
        for dom in DOM:
            for kind in ('center','slope'):
                assert np.isclose(sum(v[dom+'_'+kind] for v in part.values()),base[dom][kind],
                      rtol=0,atol=2*data['maximum_abs_accounting_error']+np.finfo(float).eps*len(part))
        geo_pair={}
        for k,v in geometry.items():
            q=v[pairs]
            n,s=q[:,:,1]-q[:,:,0]
            length=np.linalg.norm
            geo_pair[k]=dict(north=length(n),south=length(s),norm_ratio=length(s)/length(n),
                          cosine=(n*s).sum()/length(n)/length(s))
        observed={dom:dict(both=int(np.sum(np.all(native[n]==np.array([r['expected'] for r in rows])[pairs[n]],axis=1))),
                      east=int(np.sum(native[n]=='east'))) for n,dom in enumerate(DOM)}
        result[label]=dict(ids=subset,arms=out,accounting=part,geometry=geo_pair,original=observed)
    points={}
    for k,ix in zip(keys,lr.transpose(1,0,2)):
        points[k]={dom:dict(ids=[names[j] for j in xx],
             native=[rows[j]['original'] for j in xx],expected=[rows[j]['expected'] for j in xx],
             preference=[info['required_native_gaps'][j] for j in xx],
             arms={tag:dict(first=[v['first'][j] for j in xx],margin=[v['margin'][j] for j in xx])
                   for tag,v in data['arms'].items()}) for dom,xx in zip(DOM,ix)}
    return dict(groups=result,by_pair=points,crossed_by_presentation=contrasts,
            calibration=geo['calibration'],condition_count=len(data['arms']),
            source_sets={'primary':'external.json','slot_and_donor':'followup.json','head_controls':'head-choices.json'},
            slots='slots.json',donors='donors.json',heads='heads.json',
            original_matches=data['matched'],original_mismatches=data['mismatch'],
            maximum_abs_accounting_error=data['maximum_abs_accounting_error'],
            controls=read(HERE/'crossings.json')['controls'],
            slope='pre-softcap east minus west on right request minus that on left request',
            center='mean pre-softcap east minus west on both requests',
            interventions='crossings.json',measurements='trajectory.npz',external='external.json')

if __name__=='__main__':
    paths=[Path(__file__),HERE/'test_pairs.py',*[HERE/(n+'.json') for n in
           ['panel','crossings','geometry','external']],HERE/'trajectory.npz']
    paths.extend([HERE/(s+'.json') for s in ['followup','head-choices','heads','slots','donors']])
    paths.extend([HERE/'Assignment.lean',HERE/'assignment-proof.txt',HERE/'assignment-plan.md'])
    with study('pairs',paths):
        data=read(HERE/'external.json')
        for key in ['followup','head-choices']:
            extra=read(HERE/(key+'.json'))['arms']
            assert not (data['arms'].keys() & extra.keys())
            data['arms'].update(extra)
        r=score(data,read(HERE/'panel.json'),read(HERE/'geometry.json'))
        save(HERE/'result.json',r)
        print({k:len(v['ids']) for k,v in r['groups'].items()},'natural arm matches',r['original_matches'])
