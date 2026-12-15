"""Identify actual forks, reviewed operation locations and report positions outside replay."""
import sys,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contexts import Panel
from study6 import H,TOKEN,PACKS,stage,read,save

def before(ids,tok,offset):
    # Find the original token boundary, without re-encoding a decoded prefix.
    lo=0;hi=len(ids)
    while lo<hi:
        m=(lo+hi)//2
        if len(tok.decode(ids[:m],skip_special_tokens=False))<offset:lo=m+1
        else:hi=m
    assert len(tok.decode(ids[:lo],skip_special_tokens=False))==offset
    return lo

def main():
    p=Panel();tok=p.tokenizer;src=read(H/'archive.json');prompts=read(H/'prompts.json')
    fields=read(H/'fresh-fields.json');marks=read(H/'reviewed.json')
    fresh={k:read(H/('fresh-'+k+'.json'))['rows'] for k in PACKS}
    forks={}
    for k,prompt in prompts.items():
        pre=prompt['ids']
        def name(t):return t+'/'+k
        for t in ('best','current'):
            a=fresh['stock'][k]['ids'];b=fresh[t][k]['ids']
            i=next((u for u,(v,w) in enumerate(zip(a,b)) if v!=w),None)
            if i is None:
                forks[name(t)]=dict(different=False,equal=a==b)
                continue
            assert a[:i]==b[:i]
            p.add(k,'fork.'+t,pre+a[:i],b[i],a[i],source=t,step=i)
            forks[name(t)]=dict(different=True,step=i,stock=a[i],revision=b[i],
                stock_piece=tok.decode([a[i]],skip_special_tokens=False),
                revision_piece=tok.decode([b[i]],skip_special_tokens=False))
        for t in PACKS:
            row=fields[t][k];text=row['content'];ids=fresh[t][k]['ids']
            short=k[2].upper()+k[4:6] if k.startswith('p2') else k
            for role,i in marks.get(t,{}).get(short,{}).items():
                actual=ids[i]
                if role=='ke':
                    p.number(k,'natural.ke',pre+ids[:i],src['physics'][k]['truth']['ke'],18,source=t,step=i,recorded=actual)
                elif k in src['physics']:
                    sign=tok.decode([actual],skip_special_tokens=False)
                    assert sign.strip() in ('+','-','−'),(k,i,sign)
                    blank=sign[:-1]
                    other=p.one(blank+('+' if sign.strip()!='+' else '-'))
                    pos,neg=(actual,other) if sign.strip()=='+' else (other,actual)
                    p.add(k,'natural.'+role,pre+ids[:i],pos,neg,source=t,step=i,recorded=actual)
                else:
                    z=src['index'][k]
                    digit=tok.decode([actual],skip_special_tokens=False)
                    assert digit.isdigit() and len(digit)==1
                    goal=z['shifted'] if role=='shift' else z['position']
                    foil=z['tag'] if role=='shift' else z['foil']
                    p.number(k,'natural.'+role,pre+ids[:i],goal,foil,source=t,step=i,recorded=actual)
                    if digit!=str(goal)[0] and digit!=str(foil)[0]:
                        p.add(k,'observed.'+role,pre+ids[:i],p.one(str(goal)[0]),actual,source=t,step=i,recorded=actual)
            if k not in src['index']:continue
            hits=list(re.finditer(r'^[*\t ]*RC Position[*\t ]*[:=][*\t $]*(-?\d[\d,]*)[*\t $\.]*$',text,re.I|re.M))
            if not hits:continue
            z=src['index'][k]
            for kind,hit in [('first',hits[0]),('last',hits[-1])]:
                i=before(ids,tok,hit.start(1));actual=ids[i]
                assert text[:hit.start(1)]==tok.decode(ids[:i],skip_special_tokens=False)
                assert tok.decode([actual],skip_special_tokens=False)==hit.group(1)[0]
                p.number(k,'report.'+kind,pre+ids[:i],z['position'],z['foil'],source=t,step=i,recorded=actual)
                if kind=='first':
                    v=src['rows']['stock'][k].get('got_num')
                    if v is not None and v!=z['position']:
                        p.number(k,'report.vs-archived',pre+ids[:i],z['position'],v,source=t,step=i,recorded=actual)
    p.emit('natural');save(H/'forks.json',forks)

if __name__=='__main__':
    paths=[Path(__file__),H/'contexts.py',TOKEN,H/'archive.json',H/'prompts.json',H/'fresh-fields.json',
        H/'reviewed.json',H/'natural-plan.md',H/'locate.py',*(H/('fresh-'+k+'.json') for k in PACKS)]
    with stage('natural',paths):main()
