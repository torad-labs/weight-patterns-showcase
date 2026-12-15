"""Exploratory only: which edge reaches the only coincident corner?"""
from pathlib import Path
import hashlib
import json

H=Path(__file__).resolve().parent
sources={}
def read(path):
    data=path.read_bytes()
    sources[str(path.relative_to(H.parent))]=hashlib.sha256(data).hexdigest()
    return json.loads(data)

def main():
    manifest=read(H.parent/'2026-12-13-track1d-and-relational-stars/half0_relational_star_manifest.json')['physics_kar_stars']
    templates={v['template_index']:v for v in manifest['templates']}
    ids=read(H/'transfer/declaration.json')['template_indices']
    data=read(H/'transfer/result.json')['arms']
    # 00,10,01,11. From the common low endpoint, drop ends at 10 and
    # rise at 01. From high, drop ends at 01 and rise at 10.
    incident=((1,2),(2,1))
    out={}
    for arm,v in data.items():
        out[arm]={}
        for channel in ('turn','gain'):
            group=out[arm][channel]={}
            for j,k in enumerate(ids,1):
                t=templates[k]
                drops=[t['drop_base_m'],t['drop_pert_m']]
                rises=[t['rise_base_m'],t['rise_pert_m']]
                equal=[i for i in range(4) if drops[i%2]==rises[i//2]]
                kind=['none','one','two'][len(equal)]
                g=group.setdefault(kind,dict(ids=[],both=[],ties=0,failures=[],eligible=[0,0],wrong=[0,0]))
                g['ids'].append(k)
                margins=v[channel][j]
                if min(m for z in margins for m in z)>0:
                    g['both'].append(k)
                for role,pair in enumerate(margins):
                    for bg,m in enumerate(pair):
                        # At A the unintended edge is rise, at R it is drop.
                        hit=int(incident[bg][1-role] in equal)
                        if kind=='one':
                            g['eligible'][hit]+=1
                            g['wrong'][hit]+=int(m<0)
                        g['ties']+=int(m==0)
                        if m<0:
                            g['failures'].append([k,'AR'[role],bg,m,hit])
    report=dict(sources=sources,scope='Post-hoc; not a selection rule or independent trials. eligible and wrong: unintended edge misses vs touches the unique equal-height cell.',observations=out)
    with (H/'coincidence.json').open('x')as f:
        json.dump(report,f,allow_nan=False,indent=1)
    for arm,channels in out.items():
        for ch,groups in channels.items():
            g=groups['one']
            print(arm,ch,[(k,len(z['both']),len(z['ids']),z['ties'])for k,z in groups.items()],g['eligible'],g['wrong'])
            if ch=='turn':print(g['failures'])

if __name__=='__main__':
    main()
