"""Detached descriptive comparison. No claimed recovery of deleted GPU histories."""
from pathlib import Path
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study6 import H,D,stage,save,read,TOKEN,SUITE,CONFIG,PACKS
from tokenizers import Tokenizer

SOURCE=D/'2026-12-02-stage1b-relational-and-ple-ablation/run_stage1b2_ple_mask_p2.py'
# Same field rules as the two historical evaluators, applied to the new CPU text only.
def physics(text,ended,t):
    def energy(label):
        pat=r'(?:'+label+r' energy|E_\{?\\?t?e?x?t?\{?'+label+r'\}?\}?)\*?\*?\s*(?:\([^)]*\))?\s*[:=]\s*([^\n;$]+)'
        for seg in reversed(re.findall(pat,text,flags=re.I)):
            vals=re.findall(r'(-?\d+(?:\.\d+)?)\s*(?:\\text\{\s*)?(?:J|joules?)\b',seg,re.I)
            if vals:return float(vals[-1])
    a=energy('available');b=energy('required')
    v=re.findall(r'Verdict\*?\*?\s*[:=]\s*\*?\*?(YES|NO)\b',text,re.I)
    verdict=v[-1].upper() if v else None
    return dict(avail=a,req=b,verdict=verdict,sub_err=a==t['avail_sub'],climb_add=a==t['avail']+t['req'],
                exact=ended and a==t['avail'] and b==t['req'] and verdict==t['verdict'])

def number(text,ended,t):
    ns=re.findall(r'RC Position[\*\s]*[:=][\*\s\$]*(-?\d[\d,]*)',text,re.I)
    v=re.findall(r'Verdict[\*\s]*[:=][\*\s]*(YES|NO)\b',text,re.I)
    n=int(ns[-1].replace(',','')) if ns and ended else None
    verdict=v[-1].upper() if v and ended else None
    return dict(got_num=n,got_verdict=verdict,exact=ended and n==t['position'] and verdict==t['verdict'])

def main():
    tok=Tokenizer.from_file(str(TOKEN));eog=set(read(CONFIG)['eos_token_id'])
    a=read(H/'archive.json');all_rows={}
    for tag in PACKS:
        source=read(H/('fresh-'+tag+'.json'))['rows'];rows={}
        assert source.keys()==a['rows'][tag].keys()
        for k,r in source.items():
            old=a['rows'][tag][k]
            ids=r['ids'];ended=r['ended'];assert (ids[-1] in eog)==ended
            text=tok.decode(ids[:-1] if ended else ids,skip_special_tokens=False)
            tail=old.get('tail_180',old.get('tail_200',old.get('tail_220')))
            is_p=k in a['physics']
            z=physics(text,ended,a['physics'][k]['truth']) if is_p else number(text,ended,a['index'][k])
            cols=['avail','req','verdict'] if is_p else ['got_num','got_verdict']
            rows[k]=dict(content=text,ended=ended,length=len(ids),**z,
                         matches_tail=text.endswith(tail),matches_length=(len(ids)==old['gen_len']) if 'gen_len' in old else None,
                         fields_agree=ended==old['ended'] and all(z[c]==old.get(c) for c in cols))
        all_rows[tag]=rows
        for kind in ('physics','index'):
            print(tag,kind,{key:sum(rows[k][key] for k in a[kind]) for key in ['ended','exact','fields_agree','matches_tail']})
    save(H/'fresh-fields.json',all_rows)
if __name__=='__main__':
    deps=[Path(__file__),H/'archive.json',TOKEN,CONFIG,SOURCE,SUITE,*(H/('fresh-'+k+'.json') for k in PACKS)]
    with stage('fresh-fields',deps):main()
