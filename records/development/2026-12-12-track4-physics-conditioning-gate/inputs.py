"""Curation only. No response content is used by the replay."""
import sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evidence import H,U,ROOT,W,read,save,study,sha
import numpy as np

# Zero-based, externally inspected, first symbolic operators. No search for signs.
events={'expanded-045-h1':(141,201),'expanded-029-h1':(141,204),
        'discovery-05-channel-h1':(141,201),'discovery-01-channel-h1':(141,195),
        'expanded-042-h3':(207,288),'expanded-034-h3':(207,288),
        'expanded-020-h1':(154,226),'expanded-087-h3':(141,None),
        'discovery-06-channel-h1':(151,205),'expanded-095-h1':(142,223)}
def source(c):return (ROOT/c['sources']['iter1']['result']).with_name('case.json')
def main():
    co=read(U/'cohort.json')
    assert co.keys()==events.keys()
    paths=[Path(__file__),U/'cohort.json',U/'historical-audit.md',U/'study.py']
    for k,v in co.items():paths.extend([source(v),W/k/'result.json'])
    with study('inputs',paths):
        ids=[];names=[];records={};partners=[]
        for k,(d,f) in events.items():
            v=co[k];src=source(v);prompt=read(src);orig=read(W/k/'result.json')
            assert sha(src)==v['sources']['iter1']['case_sha256']
            assert orig['id']==prompt['id']==k and len(prompt['tokens'])==orig['prompt_tokens']==173
            assert all(v['historical'][m]['originally_correct']==v['stock_judgment']['complete'] for m in ['iter1','iter3'])
            history=prompt['tokens']+orig['tokens']
            assert hashlib.sha256(np.array(history[:v['prefix_len']],'<i4').tobytes()).hexdigest()==v['prefix_sha256']
            for tag,n in [('descent',d),('friction',f)]:
                if n is None:continue
                i=k+'/'+tag
                j=173+n
                r=orig['steps'][n]
                assert j-1==r['input_position'] and history[j]==r['selected'] in (900,753)
                top={str(x['id']):x['logit'] for x in r['top'] if x['id'] in [900,753]}
                assert len(top)==2
                ids.append(history[:j]);names.append(i)
                records[i]=dict(step=n,input_position=j-1,top=top,selected=r['selected'],shape=v['parameters'])
            if f is not None:partners.append([names.index(k+'/descent'),names.index(k+'/friction')])
        pair=[[names.index(k+'/descent') for k in list(events)[j:j+2]] for j in (0,2,4)]
        for a,b in pair:
            assert len(ids[a])==len(ids[b]) and np.flatnonzero(np.array(ids[a][:173])!=ids[b][:173]).tolist()==[20]
        assert all(x[160]==ids[0][160] and x[162]==ids[0][162] and x[166]==ids[0][166] for x in ids)
        save(H/'panel.json',dict(ids=ids,names=names,roles=partners,speed_pairs=pair,
             slots=dict(speed=20,descent=160,friction=162,climb=166,initial=158)))
        save(H/'observed.json',records)
        print(len(names),len(partners),pair,max(map(len,ids)))
if __name__=='__main__':main()
