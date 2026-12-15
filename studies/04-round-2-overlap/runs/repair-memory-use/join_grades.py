"""Only after masked readings are committed to a file: link plain arithmetic to interventions."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from study import read,save
def main():
    path=HERE/'behavior';blind={e['code']:e for e in read(path/'masked.json')}
    observed=read(path/'masked-readings.json')
    assert set(blind)==set(observed)
    bycode={}
    for k,o in observed.items():
        p=blind[k]['parameters']
        start=p['m']*p['v']**2/2;gain=p['m']*10*p['drop'];bottom=start+gain;avail=bottom-p['loss'];req=p['m']*10*p['rise']
        # stated_bottom=None means no distinct kinetic statement; the correct pre-friction
        # energy may be explicitly identified instead. An explicit contradiction is never a pass.
        carried=o['carried_bottom']==bottom and o['available']==avail
        down=carried and o['used_operation']=='add' and o['stated_bottom'] in (None,bottom) and not o['bottom_contradiction']
        verdict='YES' if avail>=req else 'NO'
        chain=bool(down and o['initial']==start and o['required']==req and o['verdict']==verdict and not o['other_numerical_contradiction'] and blind[k]['completed_generation'])
        bycode[k]={'read':o,'correct_carried_energy':carried,'downhill_execution':down,'complete_numerical_chain':chain,'expected':{'initial':start,'gain':gain,'bottom':bottom,'available':avail,'required':req,'verdict':verdict}}
    key=read(path/'arm-key.json')
    cases={}
    for a,k in key.items():
        c,s=a.split('/');raw=read(path/'raw'/f'{c}--{s}.json')
        assert k==raw['code'] and blind[k]['text']==raw['content']
        cases.setdefault(c,{})[s]={'code':k,'ended':raw['ended'],'tokens':len(raw['tokens']),**bycode[k]}
    save(HERE/'grades.json',{'cases':cases,'n_masked_unique':len(observed),'n_free_generations':len(key)})
if __name__=='__main__':main()
