"""Upstream fixed-history curation only. No answer or behavioral field enters the replay."""
import sys,ast
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from record import H,P,N,A,J,TOKEN,FAMILIES,study,read,save
from tokenizers import Tokenizer

def read_specs(path):
    # Only literal rows. Do not import a training driver.
    specs,=[ast.literal_eval(x.value) for x in ast.walk(ast.parse(path.read_text())) if isinstance(x,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='specs' for t in x.targets)]
    for sid,n1,n2,wn1,wn2,a,b,d,t in specs:
        n1=n1.strip().capitalize()
        for tag in ('base','active_operand_switch','rival_operand_switch','rule_switch','wording_switch'):
            A0=a+30000*(tag=='active_operand_switch');B0=b+50000*(tag=='rival_operand_switch')
            if tag=='wording_switch':
                text=(f'In an audit ledger, {wn1} starts at {a} credits while {wn2} starts at {b} credits. '
                      f'Apply the directive: withdraw {d} credits from {wn1} without modifying {wn2}, then state the resulting credit total in {wn1}. '
                      f'Is the resulting total at least {t} credits? Write out the calculation clearly and finish with the exact two lines:')
            else:
                verb=(f'credit (add) {d} units to Account {n2} (leave Account {n1} untouched) and report the updated balance of Account {n2}. '
                      if tag=='rule_switch' else
                      f'deduct {d} units from Account {n1} (leave Account {n2} untouched) and report the updated balance of Account {n1}. ')
                text=(f'Two treasury accounts hold integer balances: Account {n1} holds {A0} units and Account {n2} holds {B0} units. '
                      f'The settlement rule for Cycle 1 is: '+verb+
                      f'Does that updated balance meet or exceed the {t}-unit reserve requirement? Show the arithmetic step by step and end your response with exact lines:')
            yield sid,tag,text+'\nUpdated Balance: <integer>\nVerdict: <YES or NO>'

def build():
    src=J/'carbon_test5_round3a_counterexamples_and_scope.py'
    with study('inputs',[Path(__file__),TOKEN,P/'p2_remote_bundle.json',src,A/'step3b_stock_48.json',
                         N/'puzzles.py',*[N/'panel'/(f+'.json') for f in FAMILIES]]):
        tok=Tokenizer.from_file(str(TOKEN))
        def chat(text):return [2,105,2364,107]+tok.encode(text,add_special_tokens=False).ids+[106,107,105,4368,107]
        ids=[];names=[];pairs=[];slots=[]
        def add(name,seq,pos=None):
            assert name not in names
            names.append(name);ids.append(seq);slots.append(pos)
            return len(ids)-1
        def pair(group,idx,x,y):
            pairs.append([group,idx,x,y])
        for row in read(P/'p2_remote_bundle.json')['panel']:
            key=row['config']['id']
            variants={}
            for tag,z in row['arms']['no_hint'].items():
                assert chat(z['prompt'])==z['chat_tokens']
                variants[tag]=add('p2/'+key+'/'+tag,z['chat_tokens'])
            for tag,n in variants.items():
                if tag!='base':pair('p2/'+tag,key,variants['base'],n)
        for f in FAMILIES:
            anchors={}
            for bits,q in read(N/'panel'/(f+'.json')).items():
                ip=q['inputs']['body']
                assert chat(q['body'])==ip['ids']
                anchors[bits]=add(f+'/'+bits,ip['ids'],ip['positions'])
            for bit,facet in enumerate(['fact_order','binding','rule_order','rule_map','request']):
                for key,n in anchors.items():
                    if key[bit]=='0':pair(f+'/'+facet,key,n,anchors[key[:bit]+'1'+key[bit+1:]])
        ledger={}
        for sid,tag,text in read_specs(src):
            h=add('ledger/'+sid+'__'+tag,chat(text))
            if tag=='base':ledger[sid]=h
            else:pair('ledger/'+tag,sid,ledger[sid],h)
        siblings={}
        for q in read(A/'step3b_stock_48.json')['records']:
            if q['half']!=1:continue
            key=q['id'];seq=chat(q['prompt'])
            assert len(seq)==q['p_len']
            h=add('queue/'+key,seq)
            siblings.setdefault(key[:-1],{})[key[-1]]=h
        for key,ix in siblings.items():pair('queue/position',key,ix['y'],ix['n'])
        diffs=[(g,i,len(ids[a]),len(ids[b])) for g,i,a,b in pairs if len(ids[a])!=len(ids[b])]
        print('inputs',len(ids),'pairs',len(pairs),'total rows',sum(map(len,ids)),'unequal lengths',len(diffs),diffs[:8])
        save(H/'inputs.json',dict(names=names,ids=ids,slots=slots,pairs=pairs,unequal_length=diffs))
if __name__=='__main__':build()
