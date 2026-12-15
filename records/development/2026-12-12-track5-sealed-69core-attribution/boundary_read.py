"""Audit the fixed crossings independently; off/on comparisons share the same other weights."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study5 import H,II,III,IV,G,study,read,save,reopen,FAMILIES
from analyze5 import components,factorial_small,rms,compass
from crossing import profile,AXES
from external5 import head,torch,np,PLUS,MINUS

def main():
    p=reopen('stock');info=read(H/'boundary.json')['jobs']
    panel=read(H/'panel.json');ref=read(H/'external.json');co=read(H/'contrasts.json')
    def rows(part,field):
        with np.load(H/('boundary-'+part+'.npz'),allow_pickle=False) as z:return z[field]
    data=rows('physics','x');sym=rows('symbolic','x')[:,panel['compass_indices']]
    gap=rows('symbolic','gap').astype(float).sum(-1)
    phy=head(p,data,(PLUS,MINUS));com=head(p,sym,tuple(ref['codes'][d] for d in ['east','west']))
    c=co['compass'];pairs=np.array(c['pairs']);truth=np.asarray(c['expected']);pr=co['physics']
    d=np.array([i for i,k in enumerate(pr['names']) if k.endswith('/descent')]);f=np.setdiff1d(np.arange(len(pr['names'])),d)
    failed=np.array([i for i,j in pr['roles'] if pr['observed'][i]!=PLUS]);fi=np.array([dict(pr['roles'])[i] for i in failed])
    result={}
    for i,(b,m) in enumerate(info['physics']):
        off=info['physics'].index([b,0])
        delta=phy['margin'][i]-phy['margin'][off]
        win=phy['winner'][i];base=phy['winner'][off]
        if m in (0,7):
            old=ref['slices'][str(b+int(m==7))]
            assert np.array_equal(win,old['winner']) and np.array_equal(phy['margin'][i],old['margin'])
        result.setdefault(b,{})[m]=dict(physics={k:v[i].tolist() for k,v in phy.items()},
             delta=delta.tolist(),pair=components(delta,pr['roles']),mean_failed_D=float(delta[failed].mean()),
             mean_matched_F=float(delta[fi].mean()),D_correct=int((win[d]==PLUS).sum()),F_correct=int((win[f]==MINUS).sum()),
             flips=np.array(pr['names'])[base!=win].tolist(),other=int(((win!=MINUS)&(win!=PLUS)).sum()))
    for i,(b,m) in enumerate(info['symbolic']):
        off=info['symbolic'].index([b,0])
        r=result[b][m];win=com['winner'][i]
        if m in (0,7):
            old=ref['compass'][str(b+int(m==7))]
            assert np.array_equal(win,old['winner']) and np.array_equal(com['margin'][i],old['margin'])
        r['compass']={k:v[i].tolist() for k,v in com.items()}
        r['gap']=gap[i].tolist()
        r['families']={k:profile(y) for k,y in zip(FAMILIES,gap[i].reshape(4,*AXES))}
        get=lambda row:np.array([row['families'][k]['binding'] for k in FAMILIES]).flatten()
        r['delta_B']=(get(r)-get(result[b][0])).tolist()
        r['rms_B']=rms(r['delta_B'])
        for a,dom in enumerate(('north','south')):
            sl=slice(a*32,(a+1)*32)
            r[dom]=compass(com['winner'][off,sl],win[sl],com['margin'][i,sl],truth[sl],
                           pairs[a*16:a*16+16]-a*32,c['contexts']['all'])
    effects={}
    for b,arms in result.items():
        def terms(v):return {k:x.tolist() for k,x in factorial_small(np.asarray(v),[1,2,4]).items()}
        effects[b]=dict(physics=terms([arms[m]['physics']['margin'] for m in range(8)]),
                        compass=terms([arms[m]['compass']['margin'] for m in range(8)]),
                        binding=terms([arms[m]['delta_B'] for m in range(8)]))
        print('early F/suffix mask',b,'(mean D, D correct, F correct, compass correct)')
        for m,r in arms.items():
            print(m,round(r['mean_failed_D'],3),r['D_correct'],r['F_correct'],
                  [r[d]['correct'] for d in ('north','south')] if m<8 else 'mid exchange')
    save(H/'boundary-effects.json',dict(arms=result,effects=effects))
if __name__=='__main__':
    files=[Path(__file__),H/'boundary-plan.md',H/'analyze5.py',H/'external5.py',II/'crossing.py',II/'graph.py',G,
           IV/'terminal.py',IV/'evidence.py',*(H/k for k in ('boundary.json','boundary-physics.npz','boundary-symbolic.npz',
           'panel.json','contrasts.json','external.json'))]
    with study('boundary-read',files),torch.inference_mode():main()
