"""Matched, signed finite differences only. No fitting, threshold or arm ranking."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study5 import H,II,III,IV,N,ROOT,FAMILIES,study,save,read,sha
from crossing import AXES,KEYS,profile

def rms(x):
    return float(np.mean(np.asarray(x,dtype=float)**2)**.5)

def factorial(v):
    # Subset expansion anchored at the unaltered network.
    v=np.asarray(v,dtype=float)
    terms=v.copy()
    for i in range(6):
        b=1<<i
        for m in range(64):
            if m&b:terms[m]-=terms[m^b]
    x=terms.copy()
    for i in range(6):
        b=1<<i
        for m in range(64):
            if m&b:x[m]+=x[m^b]
    def marginal(m):
        a=v[m]-v[0];b=v[63]-v[63^m]
        return dict(insert=a.tolist(),remove=b.tolist(),context_change=(b-a).tolist())
    def partition(bits):
        q=factorial_small(v,bits)
        return {str(k):u.tolist() for k,u in q.items()}
    return dict(terms={str(i):a.tolist() for i,a in enumerate(terms)},
        maximum_reconstruction_error=float(abs(x-v).max()),
        marginals={str(i):marginal(i) for i in (1,2,4,8,16,32,3,12,48,21,42)},
        windows=partition([3,12,48]),families=dict(O=(v[21]-v[0]).tolist(),F=(v[42]-v[0]).tolist(),
        interaction=(v[63]-v[21]-v[42]+v[0]).tolist()))

def factorial_small(v,bits):
    terms={0:v[0]}
    for bit in bits:
        for key in list(terms):
            m=key|bit
            terms[m]=v[m]-sum(x for j,x in terms.items() if j&m==j)
    return terms

def components(x,roles):
    d,f=np.asarray(roles).T
    return dict(common=((x[d]+x[f])/2).tolist(),contrast=(x[d]-x[f]).tolist())

def compass(base,winner,margin,expected,pairs,names):
    a,b=pairs.T
    was=(base==expected)[pairs].all(1)
    now=(winner==expected)[pairs].all(1)
    selected=lambda cond:np.array(names)[cond].tolist()
    return dict(center=((margin[a]+margin[b])/2).tolist(),slope=(margin[b]-margin[a]).tolist(),
        correct=int((winner==expected).sum()),both=selected(now),lost=selected(was&~now),gained=selected(~was&now),
        flips=np.flatnonzero(winner!=base).tolist(),losses=np.flatnonzero((winner!=expected)&(base==expected)).tolist(),
        gains=np.flatnonzero((winner==expected)&(base!=expected)).tolist())

def symbolic(panel,labels):
    names=panel['names'];bindings=read(II/'crossing-bindings.json')
    native=[]
    for family in FAMILIES:
        path=N/'evaluation'/(family+'-exchange.json')
        assert sha(path)==bindings[str(path.relative_to(ROOT))]
        z=read(path)
        native.extend(z[k]['original']['gap'] for k in KEYS)
    native=np.asarray(native,dtype=float)
    prior=read(II/'geometry.json')['action_gap']['base']
    prior=np.asarray([prior[k] for k in names])
    with np.load(H/'symbolic.npz',allow_pickle=False) as data:gaps=data['gap'].astype(float)
    natural=gaps[labels.index('0')]
    def profiles(summed):
        a=summed.reshape(len(FAMILIES),*AXES)
        return {family:profile(x) for family,x in zip(FAMILIES,a)}
    old=profiles(native.sum(-1));stock=profiles(natural.sum(-1));cpu=profiles(prior)
    ref=read(II/'crossing.json')
    def field(prof,k='binding'):
        return np.array([prof[d][k] for d in FAMILIES]).reshape(len(FAMILIES),-1)
    for family in FAMILIES:
        for k in ('binding','order'):
            np.testing.assert_allclose(old[family][k],ref[family]['profiles']['base'][k])
    cal=dict(native=old,prior_cpu=cpu,native_head_gaps=native.tolist(),
             stock_minus_native_B=(field(stock)-field(old)).tolist(),
             stock_minus_previous_cpu_B=(field(stock)-field(cpu)).tolist(),
             raw_stock_minus_previous_cpu=(natural.sum(-1)-prior).tolist(),
             head_rms_error=rms(natural-native),summed_rms_error=rms((natural-native).sum(-1)),
             native_sign_agree=int(((natural.sum(-1)>0)==(native.sum(-1)>0)).sum()))
    rows={};b=[]
    for t,g in zip(labels,gaps):
        r=profiles(g.sum(-1));delta=field(r)-field(stock);b.append(field(r).flatten())
        y=g.sum(-1)
        rows[t]=dict(families=r,delta_B=delta.tolist(),delta_order=(field(r,'order')-field(stock,'order')).tolist(),
                     gap=y.tolist(),gap_flips=np.array(names)[(y>0)!=(natural.sum(-1)>0)].tolist(),
                     B_rms=rms(delta),B_max=float(abs(delta).max()),gap_delta_rms=rms((g-natural).sum(-1)))
    return dict(calibration=cal,arms=rows,factorial=factorial(b[:64]))

def compass_table(ext,labels,symbol,panel):
    c=read(III/'panel.json');old=read(III/'external.json')
    rows=old['rows'];codes=ext['codes']
    names=c['names'];ix=panel['compass_indices']
    assert names==[panel['symbolic']['names'][i] for i in ix]
    native=np.array([codes[r['original']] for r in rows]);truth=np.array([codes[r['expected']] for r in rows])
    prior=np.array(old['arms']['cube_0000']['first_id'])
    stock=np.array(ext['compass']['0']['winner'])
    pairs=np.array(c['left_right'])
    table={};margin=[]
    for label in labels:
        q=ext['compass'][label];winner=np.array(q['winner']);m=np.array(q['margin']);margin.append(m)
        r={};gap=np.array(symbol['arms'][label]['gap'])[ix]
        for i,dom in enumerate(('north','south')):
            start=i*32;s=slice(start,start+32);p=pairs[i*16:(i+1)*16]-start
            out=compass(stock[s],winner[s],m[s],truth[s],p,c['groups']['all'])
            out['flipped_names']=np.array(names[s])[out['flips']].tolist()
            pref=symbol['arms'][label]['families'][dom]
            assert names[start].startswith(dom+'/')
            mask=np.array([1 if (int(k[1])^int(k[2])^int(k[4]))==0 else -1 for k in KEYS])
            good=(gap[s]*mask>0).reshape(16,2).all(1)
            assert int(good.sum())==pref['both_positive']
            out['valid_preferences']=np.array(c['groups']['all'])[good].tolist()
            out['valid_and_both']=sorted(set(out['valid_preferences'])&set(out['both']))
            out['native_both']=np.array(c['groups']['all'])[(native[s]==truth[s])[p].all(1)].tolist()
            out['slope_mean']=float(np.mean(out['slope']));out['center_mean']=float(np.mean(out['center']))
            out['direction_ok']=int(((1-2*i)*np.array(out['slope'])>0).sum())
            out['fixed_joint']={k:[out['center'][int(k,2)],out['slope'][int(k,2)]] for k in c['groups']['joint_pref']}
            r[dom]=out
        table[label]=r
    return dict(names=names,expected=truth.tolist(),observed=native.tolist(),pairs=pairs.tolist(),contexts=c['groups'],
        stock_native_mismatch=np.array(names)[stock!=native].tolist(),stock_prior_mismatch=np.array(names)[stock!=prior].tolist(),
        prior_margin_error=float(abs(np.array(old['arms']['cube_0000']['margin'])-margin[0]).max()),
        arms=table,factorial=factorial(margin[:64]))

def phys_table(ext,panel,labels):
    names=panel['names'];roles=panel['roles']
    old=read(IV/'natural.json')['cases'];arch=read(IV/'observed.json')
    stock=ext['slices']['0'];sw=np.array(stock['winner']);plus=ext['physics_ids']['plus'];minus=ext['physics_ids']['minus']
    d=np.array([i for i,n in enumerate(names) if n.endswith('/descent')])
    f=np.array([i for i,n in enumerate(names) if n.endswith('/friction')])
    truth=np.array([plus if n.endswith('/descent') else minus for n in names])
    native=np.array([arch[n]['selected'] for n in names])
    assert all(arch[n]['input_position']==len(panel['ids'][i])-1 for i,n in enumerate(names))
    assert len(roles)==len(f)
    paired=np.asarray(roles);wrong=sw[paired[:,0]]!=plus
    nonfit=~np.asarray(panel['fitting_id'])[paired[:,0]]
    groups={'all':np.ones(len(paired),dtype=bool),'failed':wrong,'intact':~wrong,
            'nonfitting_ID':nonfit,'failed_nonfitting_ID':wrong&nonfit,'fitting_ID':~nonfit}
    def summary(tag,row,ref):
        w=np.array(row['winner']);orig=np.array(ref['winner']);y=np.array(row['margin'])
        delta=y-np.array(ref['margin'])
        np.testing.assert_array_equal(delta,row['change'])
        def select(test):return np.array(names)[test].tolist()
        pair=components(y,roles);change=components(delta,roles)
        def means(ix):
            dd,ff=delta[paired[ix]].T
            return dict(n=len(dd),d=float(dd.mean()),f=float(ff.mean()),contrast=float((dd-ff).mean()),
                        common=float(((dd+ff)/2).mean()),positive_d=int(sum(dd>0)),positive_f=int(sum(ff>0)),
                        positive_contrast=int(sum(dd>ff)),same_direction=int(sum(dd*ff>0)))
        return dict(D_correct=int((w[d]==plus).sum()),F_correct=int((w[f]==minus).sum()),
             other=select((w!=plus)&(w!=minus)),gain=select((orig!=truth)&(w==truth)),loss=select((orig==truth)&(w!=truth)),
             pairs=pair,delta=change,groups={k:means(ix) for k,ix in groups.items()})
    modes={t:summary(t,r,stock) for t,r in ext['slices'].items()}
    ix={'stock':'0','best':'63','current':'current'}
    past=read(IV/'routing.json')['conditions']
    routes={};err=[];diff=[]
    for t,r in ext['exchanges'].items():
        tag,name=t.split('/',1);base=ext['slices'][ix[tag]]
        v=summary(t,r,base)
        if name.startswith('cross/'):
            # Always orient a crossed condition relative to Stock as well as recipient.
            v['relative_to_stock']=(np.array(r['margin'])-np.array(stock['margin'])).tolist()
        elif name!='self':
            if tag=='stock':
                err.extend(np.abs(np.array(r['margin'])-past[name]['margin']))
                diff.extend(np.array(r['winner'])!=past[name]['winner'])
            v['effect_minus_stock']=(np.array(r['change'])-np.array(ext['exchanges']['stock/'+name]['change'])).tolist()
        routes[t]=v
    y=np.array([ext['slices'][t]['margin'] for t in labels[:64]])
    cal=dict(stock_native_mismatch=np.array(names)[native!=sw].tolist(),
             capped_error=(np.array(stock['capped'])-[old[n]['native'] for n in names]).tolist(),
             prior_margin_error=float(abs(np.array(stock['margin'])-[old[n]['margin'] for n in names]).max()),
             prior_swap_max_abs_error=float(max(err)),prior_swap_winner_mismatch=int(sum(diff)),swap_n=len(err),
             max_accounting_error=ext['maximum_accounting_error'])
    return dict(names=names,roles=roles,fitting_id=panel['fitting_id'],expected=truth.tolist(),observed=native.tolist(),
                calibration=cal,arms=modes,exchanges=routes,factorial=factorial(y))

def main():
    panel=read(H/'panel.json');labels=read(H/'factorial.json')['labels'];ext=read(H/'external.json')
    assert labels[:64]==list(map(str,range(64)))
    sym=symbolic(panel['symbolic'],labels)
    physics=phys_table(ext,panel['physics'],labels)
    compass0=compass_table(ext,labels,sym,panel)
    print('Stock controls',physics['calibration'],sym['calibration']['native_sign_agree'],compass0['stock_native_mismatch'])
    for t in ('0','3','12','48','21','42','63','current'):
        print(t,physics['arms'][t]['D_correct'],physics['arms'][t]['F_correct'],physics['arms'][t]['groups']['failed'],
              sym['arms'][t]['B_rms'],[compass0['arms'][t][k]['correct'] for k in ('north','south')])
    save(H/'contrasts.json',dict(physics=physics,symbolic=sym,compass=compass0))
if __name__=='__main__':
    paths=[Path(__file__),H/'test_analysis.py',II/'geometry.json',II/'crossing.py',II/'crossing.json',
           II/'crossing-bindings.json',III/'external.json',III/'panel.json',IV/'observed.json',IV/'natural.json',IV/'routing.json',
           *(H/f for f in ('panel.json','symbolic.npz','external.json','factorial.json')),
           *(N/'evaluation'/(d+'-exchange.json') for d in FAMILIES)]
    with study('contrasts',paths):main()
