"""Factorial frozen-weight replay. No readout, vocabulary or observed results."""
import sys,time,resource
from pathlib import Path
from copy import copy
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study5 import H,II,G,O,F,names,key,PACKS,study,reopen,read,save
from graph import torch,np,Layer,Prefix,forward,tensor,SOURCES,layout

SPECIAL={'21':(21,),'24':(24,),'both':(21,24)}
NATURAL={'0':'stock','63':'best','current':'current'}
END=len(layout['layers'])

def design():
    return [str(i) for i in range(64)]+[p+k for p in ('add','drop') for k in SPECIAL]+['current']

def choice(label,i,t):
    if not i and t==O:return 'stock'
    if label=='current':return label
    if label.isdigit():
        bit=(0 if i<20 else 2 if i<27 else 4)+(t==F)
        on=int(label)&(1<<bit)
    else:
        drop=label.startswith('drop')
        on=drop ^ (t==O and i in SPECIAL[label[4 if drop else 3:]])
    return 'best' if on else 'stock'

def maps(base,packs,i,arms):
    # Layer's Q/K/V, gains, gate/up, side and scales are all bit-identical.
    views={};loaded={}
    for tag in arms:
        pair=(choice(tag,i,O),choice(tag,i,F))
        if pair not in views:
            layer=copy(base)
            for t,src in zip((O,F),pair):
                if src=='stock':continue
                if (src,t) not in loaded:loaded[src,t]=tensor(packs[src],f'blk.{i}.{t}')
                setattr(layer,'O' if t==O else 'F',loaded[src,t])
            views[pair]=layer
        yield tag,views[pair]

def archive(file,arrays):
    with file.open('xb') as stream:
        np.savez(stream,**{k:v.numpy() if torch.is_tensor(v) else v for k,v in arrays.items()})

def early(h,packs,label):
    s=packs['stock']
    refs=SimpleNamespace(ts={key(i,t):packs[choice(label,i,t)].ts[key(i,t)] for i in range(25) for t in (O,F)})
    st,banks,control=forward(h,s,'outputs',refs)
    return st[20]['x'],banks,control,st[24]['scores']

def rules_gap(scores,slots):
    ix=torch.arange(len(slots))
    return scores[ix,:,slots[:,0]]-scores[ix,:,slots[:,1]]

def prefix_label(label):
    if label=='current':return label
    if label.isdigit():return str(int(label)&3)
    return '3' if label.startswith('drop') else '0'

def middle_label(label):
    return str(int(label)&15) if label.isdigit() else label

def propagate(h,packs,states,banks,arms,slots,natural,segment,save_physics):
    # Identical row shapes for every condition, including null interventions.
    for i in segment:
        base=Layer(h,i,packs['stock'],None,'stock')
        side=h.side(i,False)
        for tag,l in maps(base,packs,i,arms):
            state=states[tag]
            x=state['x'];a,_,sc,_=l.read(x,banks[l.src])
            if i==24:
                state['gap']=rules_gap(sc,slots) if slots is not None else None
                state['sc_check']=sc if tag==middle_label(arms[0]) else None
            f=l.ffn(x+a)
            state['x']=l.exit(x+a+f,side)
            if save_physics:
                for name,write in [('mid',f if i<=26 else 0),('late',f if 29<=i<=33 else 0),
                                   ('reads',a if i>=25 else 0),('carry',0)]:
                    state[name]=(state[name]+write)*l.scale
                if tag==natural.get('tag'):
                    natural['a'+str(i)]=a;natural['f'+str(i)]=f
                    natural['x'+str(i)]=x

def panel_run(packs,panel,section,start):
    physics=section=='physics'
    h=Prefix(packs['stock'],panel['ids'])
    slots=None if physics else torch.tensor(panel['rules'])
    result={};control=None;check=[];labels=design()
    for prefix,canonical in [('0','0'),('1',None),('2',None),('3','63'),('current','current')]:
        full=[t for t in labels if prefix_label(t)==prefix]
        mids=list(dict.fromkeys(map(middle_label,full)))
        # The ordinary forward path also independently covers the first
        # middle branch. On prefix 3 use the full selected path for parity.
        ref=canonical or prefix
        x,banks,zero,scores=early(h,packs,ref)
        if control is None:control=zero
        assert torch.equal(control,zero)
        memo={'tag':middle_label(canonical)} if canonical else {}
        if physics and canonical:
            for src in SOURCES:
                for k,u in zip('kv',banks[src]):memo[k+str(src)]=u.half()
        seed={'x':x}
        if physics:seed.update(carry=x,mid=torch.zeros_like(x),late=torch.zeros_like(x),reads=torch.zeros_like(x))
        states={t:dict(seed) for t in mids}
        first=middle_label(ref);mids.remove(first);mids.insert(0,first)
        propagate(h,packs,states,banks,mids,slots,memo,range(20,27),physics)
        assert torch.equal(scores,states[first]['sc_check'])
        for t in mids:del states[t]['sc_check']
        suffix={t:dict(states[middle_label(t)]) for t in full}
        memo['tag']=canonical
        propagate(h,packs,suffix,banks,full,slots,memo,range(27,END),physics)
        result.update(suffix)
        if physics and canonical:
            del memo['tag']
            archive(H/(NATURAL[canonical]+'-frame.npz'),memo)
        print(section,prefix,len(full),'branches',round(time.monotonic()-start,2),flush=True)
        check.append(dict(prefix=prefix,branches=len(full),identical_0a=True,identical_Q24=True))
        del banks,memo,scores
    assert set(result)==set(labels)
    arrays={k:torch.stack([result[t][k] for t in labels]) for k in result['0'] if result['0'][k] is not None}
    arrays['control']=control
    if not physics:
        for t in labels:
            assert torch.equal(result[t]['gap'],result[middle_label(t)]['gap'])
        assert torch.equal(result['0']['gap'],result['add24']['gap'])
        assert torch.equal(result['63']['gap'],result['drop24']['gap'])
    else:
        for t in labels:assert torch.equal(result[t]['mid'],result[middle_label(t)]['mid'])
    archive(H/(section+'.npz'),arrays)
    return dict(trials=check,unique_rows=len(h.ids),rows=len(h.end),max_length=int(h.end.max())+1)

def main():
    start=time.monotonic();p=read(H/'panel.json')
    packs={k:reopen(k) for k in PACKS}
    detail={k:panel_run(packs,p[k],k,start) for k in ('physics','symbolic')}
    save(H/'factorial.json',dict(labels=design(),detail=detail,sites={
        t:[k for k in names() if choice(t,int(k.split('.')[1]),k.split('.')[2])!='stock'] for t in design()},
        seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':
    with study('factorial',[Path(__file__),H/'test_slices.py',H/'panel.json',II/'graph.py',G]),torch.inference_mode():main()
