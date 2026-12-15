"""External curation only; numerical replay reads anonymous ID rows."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study6 import H,stage,save,read,TOKEN,BUNDLE
from tokenizers import Tokenizer

def differing(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:return a[:i],x,y
    return None

class Panel:
    def __init__(self):
        self.tokenizer=Tokenizer.from_file(str(TOKEN))
        self.inputs=[];self.index={};self.events=[];self.missing=[]
    def encode(self,s):return self.tokenizer.encode(s,add_special_tokens=False).ids
    def one(self,s):
        n,=self.encode(s)
        return n
    def add(self,name,event,ids,a,b,**meta):
        idx=self.index.setdefault(tuple(ids),len(self.inputs))
        if idx==len(self.inputs):self.inputs.append(list(ids))
        self.events.append(dict(name=name,event=event,index=idx,a=a,b=b,**meta))
    def number(self,name,event,ids,correct,foil,**meta):
        r=differing(str(correct),str(foil))
        if r is None:
            self.missing.append(dict(name=name,event=event,correct=correct,foil=foil,**meta));return
        common,l,r=r
        self.add(name,event,ids+self.encode(common),self.one(l),self.one(r),correct=correct,foil=foil,common=common,**meta)
    def emit(self,key):
        save(H/(key+'-events.json'),dict(events=self.events,unsupported=self.missing))
        save(H/(key+'-ids.json'),self.inputs)
        print(key,len(self.events),'events',len(self.inputs),'prefixes',len(self.missing),'unsupported',max(map(len,self.inputs)),'max')
def make():
    panel=Panel();data=read(H/'archive.json');prompts=read(H/'prompts.json')
    pre=read(BUNDLE)['scaffold_text']
    for name,raw in prompts.items():
        ids=raw['ids']
        def at(s):return ids+panel.encode(s)
        if name in data['physics']:
            src=data['physics'][name];t=src['truth'];c=src['config']
            def sign(event,s):panel.add(name,event,at(s),panel.one(' +'),panel.one(' -'))
            sign('old.d',pre)
            for k,ke,gain,loss in [('symbolic','KE_i','mgh_down','W_friction'),
                                   ('numeric',t['ke'],t['pe_d'],c['loss'])]:
                s=f"Energy at the bottom after descent (J) = {ke}"
                sign(k+'.d',s)
                s+=f" + {gain}\nEnergy after friction (J) = {ke} + {gain}"
                sign(k+'.f',s)
                s+=f" - {loss}\nEnergy remaining at the top after the climb (J) = {ke} + {gain} - {loss}"
                sign(k+'.c',s)
            sign('required',f"Required energy for the climb (J) = {c['m']} × 10")
            panel.number(name,'availability',at("Available energy = "),t['avail'],t['avail']+t['req'])
        else:
            z=data['index'][name];target=z['position'];foil=z['foil']
            direct=at("RC Position = ")
            panel.number(name,'direct',direct,target,foil)
            panel.number(name,'shift',at("After the deletion, the tagged position is "),z['shifted'],z['tag'])
            panel.number(name,'length',at("The final length after both edits is "),z['length'],z['length']+1)
            facts=f"The final length is {z['length']}. The tagged position after the edits is {z['shifted']}.\n"
            panel.number(name,'given',at(facts+"RC Position = "),target,foil)
            panel.number(name,'formula',at(facts+f"RC Position = {z['length']} - {z['shifted']} + 1 = "),target,foil)
            got=data['rows']['stock'][name].get('got_num')
            if got is not None and got!=target:panel.number(name,'direct-vs-archived',direct,target,got)
    panel.emit('fixed')
if __name__=='__main__':
    with stage('fixed',[Path(__file__),H/'prompts.json',H/'archive.json',H/'contexts.md',TOKEN,BUNDLE]):make()
