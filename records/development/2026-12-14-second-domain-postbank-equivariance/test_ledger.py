"""Synthetic, detached evaluation record. No model or generated text."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ledger import paired, partners

old={'a':True,'b':True,'c':False,'d':False}
new={'a':True,'b':False,'c':True,'d':False}
assert paired(old,new)=={'kept':['a'],'gained':['c'],'lost':['b'],'neither':['d']}
ix={'i':('a','b'),'j':('c','d')}
assert partners(old,new,ix)=={'kept':[],'gained':[],'lost':['i'],'neither':['j']}
for damaged in (dict(a=True),dict(new,d=None),dict(new,d=1),dict(new,e=False)):
    try:
        paired(old,damaged)
    except ValueError:
        continue
    raise AssertionError('missing or ambiguous observations were treated as outcomes')
print('equal totals with turnover, complete pairs and missing observations passed')
