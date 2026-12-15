"""Pure structural test; no model, output labels, vocabulary or held panel."""
from collections import Counter
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_inputs import designs

cases=list(designs())
assert len(cases)==96 and len({p['id'] for p in cases})==96
assert sum(p['original'] for p in cases)==24
assert all('-h0-' in p['source'] for p in cases)
assert len(set(p['prompt'] for p in cases))==96
assert Counter(p['group']for p in cases).most_common()==[(g,16) for g in dict.fromkeys(p['group']for p in cases)]
for g in set(p['group'] for p in cases):
    rows=[p for p in cases if p['group']==g]
    assert sum(p['original'] for p in rows)==4
    assert len({p['fold']for p in rows})==1
    for shape in ('b1','b2'):
        cube=[p for p in rows if p['family']==shape]
        assert len({(p['front'],p['behind'],p['second']) for p in cube})==8
        for p in cube:
            m,b,c,d=p['state2']
            assert p['bystander']==b and p['anchor']==c and b!=p['mover']
            state=list(p['state2'])
            state.remove(p['mover'])
            state.insert(state.index(c)+int(p['behind']),p['mover'])
            assert state.index(b)==int(not p['front'])
            assert (state==list(p['state2']))==(not p['front'] and p['behind'])
            mate=next(q for q in cube if q['source']!=p['source'] and
                p['front']==q['front'] and p['behind']==q['behind'])
            assert mate['prompt'].splitlines()[:5]==p['prompt'].splitlines()[:5]
            assert mate['second']!=p['second']
print('96 distinct fitting inputs; 24 originals; 6 intact groups; 12 complete cubes; all bystander controls passed')
