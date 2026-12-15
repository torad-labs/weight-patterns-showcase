"""Freeze old development histories, not outcomes, for internal replay."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study5 import ROOT,H,II,III,IV,N,FAMILIES,read,sha,save,study
from crossing import KEYS
sys.path.insert(0,str(IV))
from closure import positions

panels=[N/'panel'/(k+'.json') for k in FAMILIES]
receipts=[II/'crossing-bindings.json',II/'read-bindings.json',III/'pairs-bindings.json',IV/'exchange-bindings.json']
old=[II/'inputs.json',III/'panel.json',IV/'panel.json',II/'crossing.py',IV/'closure.py',*panels]
def main():
    bindings={k:v for r in receipts for k,v in read(r).items()}
    for p in old:assert bindings[str(p.relative_to(ROOT))]==sha(p),p
    prior,cases,phys=map(read,old[:3])
    _,j,k,*_=positions(phys)
    phys['later']=j.tolist();phys['earlier']=k.tolist()
    ids=read(H/'inventory.json')['half0_ids']
    phys['fitting_id']=[n.split('/')[0] in ids for n in phys['names']]
    sym=dict(names=[],ids=[],rules=[])
    for dom,p in zip(FAMILIES,panels):
        raws=read(p);assert list(raws)==KEYS
        for b,row in raws.items():
            name=dom+'/'+b
            i=prior['names'].index(name);x=row['inputs']['body']
            assert row['bits']==b and x['ids']==prior['ids'][i] and x['positions']==prior['slots'][i]
            sym['names'].append(name);sym['ids'].append(x['ids']);sym['rules'].append(x['positions']['rules'])
    ci=[sym['names'].index(n) for n in cases['names']]
    for field in ('ids','rules'):assert [sym[field][i] for i in ci]==cases[field]
    assert len(phys['names'])==19 and len(sym['names'])==128 and len(ci)==64
    print('physics',len(phys['names']),'fitting ID rows',[n for n,i in zip(phys['names'],phys['fitting_id']) if i])
    print('symbolic',len(sym['names']),'compass',len(ci))
    save(H/'panel.json',dict(physics=phys,symbolic=sym,compass_indices=ci))
if __name__=='__main__':
    with study('panel',[Path(__file__),*receipts,*old,*(IV/f for f in ('evidence.py','physics.py','paths.py')),II/'graph.py']):main()
