"""Index actual decision candidates for per-history reading; never parse a sign from a score."""
import sys,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study6 import H,read,TOKEN
from tokenizers import Tokenizer

def snippets(ids,tok,kind):
    if kind=='physics':
        matches=['+','-','−']
        for i,x in enumerate(ids):
            s=tok.decode([x],skip_special_tokens=False)
            if s.strip() in matches:
                left=tok.decode(ids[:i],skip_special_tokens=False)
                right=tok.decode(ids[i:i+20],skip_special_tokens=False)
                print(i,repr(left[-60:]+ '│'+right[:60]))
    else:
        for i,x in enumerate(ids):
            s=tok.decode([x],skip_special_tokens=False)
            if not s.isdigit():continue
            left=tok.decode(ids[:i],skip_special_tokens=False)
            if left[-1:].isdigit():continue
            tail=left[-70:]
            if re.search(r'(?:\b(?:position|index|tagged|RC|original|result|located|becomes|now|moves|shifted)\b.*|[=→])[\s$*:]*$',tail,re.I):
                right=tok.decode(ids[i:i+12],skip_special_tokens=False)
                print(i,repr(tail[-55:]+'│'+right[:32]))

if __name__=='__main__':
    tok=Tokenizer.from_file(str(TOKEN))
    for tag in sys.argv[1].split(','):
        rows=read(H/('fresh-'+tag+'.json'))['rows']
        for k,r in rows.items():
            if any(k.startswith(j) for j in sys.argv[2:]):
                print(tag,k,len(r['ids']),r['ended'])
                snippets(r['ids'],tok,'index' if k.startswith('dna') else 'physics')
