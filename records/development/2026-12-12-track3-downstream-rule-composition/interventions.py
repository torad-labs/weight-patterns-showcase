"""Frozen last-position causal crosses. No vocabulary or behavioral fields."""
from pathlib import Path
import time,resource,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from compass import (HERE,II,G,Pack,study,read,save,torch,np,BITS,BLOCKS,layout,product,
                     Prefix,Layer,tensor,function,rms_norm,action,align,nr,SOURCES)

def select(x,which):
    if which=='other':return x.roll(len(BITS),0)
    if which=='cue':return x[torch.arange(len(x))^1]
    assert which=='own'
    return x

def designs():
    late=set(BLOCKS[1:])
    arms={}
    for x,a,l,g in product((0,1),repeat=4):
        d={}
        if x:d['x']='other'
        if a:d['a']='other'
        bank={n for n in late if (l if layout['layers'][n]['source']==13 else g)}
        if bank:d['bank']=bank
        arms[f'cube_{x}{a}{l}{g}']=d
    for k in ('rule_swap','slot_other','slot_cue','cue','recompute','other_bank','other_query'):
        arms['at24_'+k]={'a':k}
    arms['cue_x']={'x':'cue'}
    arms['cue_banks']={'bank':late,'donor':'cue'}
    arms['cue_all']={'x':'cue','a':'cue','bank':late,'donor':'cue'}
    for tag in ('keys','values','heading','rest'):
        arms['late_'+tag]={'bank':late,'piece':tag}
    for n in BLOCKS[1:]:
        arms['bank_'+str(n)]={'bank':{n}}
        if n!=BLOCKS[-1]:
            arms['through_'+str(n)]={'bank':{j for j in late if j<=n}}
            arms['after_'+str(n)]={'bank':{j for j in late if j>n}}
    for group in ('a','f','p','af','ap','fp','afp'):
        arms['fixed_'+group]={k+'_fix':(late if k=='a' else set(BLOCKS)) for k in group}
    for branch in 'afp':
        for n in (BLOCKS[1:] if branch=='a' else BLOCKS):
            for donor in ['other','cue']:
                arms[f'{donor}_{branch}{n}']={branch+'_fix':{n},'donor':donor}
    arms['fixed_everything']={**arms['fixed_afp'],'x':'other','a':'other'}
    arms['fixed_self']={**arms['fixed_afp'],'donor':'own'}
    return arms

def bank_views(kv,heading):
    k,v=kv
    u,w=[select(x,'other') for x in kv]
    mask=(torch.arange(k.shape[1])==heading)[None,:,None]
    return {'own':kv,'other':(u,w),'keys':(u,v),'values':(k,w),
            'cue':tuple(select(x,'cue') for x in kv),
            'heading':(torch.where(mask,u,k),torch.where(mask,w,v)),
            'rest':(torch.where(mask,k,u),torch.where(mask,v,w))}

def cross(l,h,st,banks,x,d):
    n=l.l
    who=d.get('donor','other')
    ref=lambda key:select(st[key+str(n)],who)
    if n==24:
        how=d.get('a','own')
        if how in ('rule_swap','slot_cue','slot_other'):a=st[how]
        elif how in ('recompute','other_query','other_bank'):
            z=select(x,'other') if how=='other_query' else x
            a=l.read(z,banks['other' if how=='other_bank' else 'own'])[0]
        else:a=select(st['a24'],how)
    elif n in d.get('a_fix',()):a=ref('a')
    else:
        source=d.get('piece',who) if n in d.get('bank',()) else 'own'
        a=l.read(x,banks[source])[0]
    mid=x+a
    f=ref('f') if n in d.get('f_fix',()) else l.ffn(mid)
    z=mid+f
    p=ref('p') if n in d.get('p_fix',()) else function(l,z,h)
    return (z+p)*l.scale

def compare(y,base,info):
    ix=np.asarray(info['left_right']); half=len(BITS)
    out={}
    for dom,k in [('north',0),('south',half)]:
        u=ix[k//2:(k+half)//2]
        target=u^half
        w=action(y,u);v=action(base,u);goal=action(base,target)
        denom=nr(base[u]-base[target])
        out[dom]=dict(action_cos_self=align(w,v),action_cos_partner=align(w,goal),
            action_norm_ratio=nr(w)/nr(v),action_change=nr(w-v),
            distance_to_self=nr(y[u]-base[u])/denom,
            distance_to_partner=nr(y[u]-base[target])/denom)
    return out

def run():
    start=time.monotonic()
    info=read(HERE/'panel.json')
    p=Pack('stock')
    h=Prefix(p,info['ids'])
    assert len(set(info['ids'][i][-1] for i in range(len(h.end))))==1
    with np.load(HERE/'trajectory.npz',allow_pickle=False) as z:
        st={k:torch.from_numpy(z[k]) for k in z.files}
    banks={s:bank_views(tuple(st[a+str(s)].float() for a in 'kv'),info['heading_slot']) for s in SOURCES}
    arms=designs()
    states={tag:select(st['x24'],d.get('x','own')) for tag,d in arms.items()}
    scales={}
    for n in BLOCKS:
        l=Layer(h,n,p,None,'stock')
        side=h.side(n,False)
        scales[n]=float(l.scale)
        for tag,d in arms.items():
            states[tag]=cross(l,side,st,banks[l.src],states[tag],d)
        print(n,len(arms),round(time.monotonic()-start,2),flush=True)
    gain=tensor(p,'output_norm')
    final={tag:rms_norm(x,gain,h.eps) for tag,x in states.items()}
    checks={}
    for tag,donor in [('cube_0000','own'),('fixed_self','own'),('at24_recompute','own'),
                      ('cube_1111','other'),('fixed_everything','other'),('cue_all','cue')]:
        diff=(final[tag]-select(st['final'],donor)).abs()
        checks[tag]=float(diff.max())
        assert checks[tag]==0,(tag,checks[tag])
    with (HERE/'endpoints.npz').open('xb') as f:np.savez(f,**{tag:y.numpy() for tag,y in final.items()})
    base=st['final'].numpy().astype(float)
    summary={tag:compare(y.numpy().astype(float),base,info) for tag,y in final.items()}
    save(HERE/'crossings.json',dict(controls=checks,scales=scales,
        arms={tag:{k:sorted(v) if isinstance(v,set) else v for k,v in d.items()} for tag,d in arms.items()},
        geometry=summary,seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(checks,flush=True)

if __name__=='__main__':
    paths=[Path(__file__),HERE/'test_crossing.py',HERE/'crossings.md',HERE/'compass.py',II/'graph.py',
           G,HERE/'panel.json',HERE/'trajectory.npz',HERE/'geometry.json']
    with study('crossings',paths),torch.inference_mode():run()
