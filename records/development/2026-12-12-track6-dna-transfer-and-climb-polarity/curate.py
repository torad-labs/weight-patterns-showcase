"""Recover only archived outcome fields and original inputs, not unavailable continuations."""
import sys,ast
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study6 import H,S4,S4B,S4C,SUITE,E,EVAL,III,TOKEN,CONFIG,P,BUNDLE,stage,save,read,sha,ROOT
from tokenizers import Tokenizer

def index_items():
    # Parse the source literals, not imports, launcher or generated files.
    src=ast.parse(SUITE.read_text())
    fn=next(n for n in src.body if isinstance(n,ast.FunctionDef) and n.name=='build_nonceiling_suite')
    specs=next(ast.literal_eval(s.value) for s in fn.body if isinstance(s,ast.Assign) and
               isinstance(s.targets[0],ast.Name) and s.targets[0].id=='dna_specs')
    loop=next(n for n in fn.body if isinstance(n,ast.For) and isinstance(n.iter,ast.Name) and n.iter.id=='dna_specs')
    fields=next(s.value.values for s in loop.body if isinstance(s,ast.Assign) and s.targets[0].id=='prompt')
    for name,seq,tpos,dpos,tail,thr in specs:
        assert dpos<tpos
        args=dict(tpos=tpos,dpos=dpos,tail=tail,thr=thr,orig_base=seq[tpos-1],spaced=' '.join(seq))
        text=''.join(f.value if isinstance(f,ast.Constant) else str(args[f.value.id]) for f in fields)
        length=len(seq)-1+len(tail);tag=tpos-1;target=length-tag+1
        yield name,text,dict(start=len(seq),tag=tpos,delete=dpos,extra=len(tail),threshold=thr,
                             shifted=tag,length=length,position=target,foil=target-1,verdict='YES' if target<=thr else 'NO')

def main():
    assert sha(TOKEN)==read(III/'external-bindings.json')[str(TOKEN.relative_to(ROOT))]
    tok=Tokenizer.from_file(str(TOKEN));bundle=read(BUNDLE)
    def chat(s):return [2,105,2364,107]+tok.encode(s,add_special_tokens=False).ids+[106,107,105,4368,107]
    x=read(E/'summary.json')['cross_domain_90_prompts']
    records={'stock':(read(S4B)['stock']['physics_p2_1792'],read(S4C)['stock']['per_case'])}
    for tag,model in [('best','best_pass2'),('current','final_pass4')]:
        a=x[model];records[tag]=(a['physics_p2_1792'],a['dna_and_arith']['per_case'])
    panel={};index={};physics={}
    for p,trial in zip(bundle['panel'],read(P/'protocol.json')['panel'],strict=True):
        c=p['config'];name=c['id'];arm=p['arms']['no_hint']['base'];assert trial['config']==c
        assert arm['prompt']==trial['arms']['base']['prompt'] and arm['truth']==trial['arms']['base']['truth']
        ids=chat(arm['prompt']);assert ids==arm['chat_tokens']
        panel[name]=dict(ids=ids,external_limit=1792)
        physics[name]=dict(config=c,truth=arm['truth'])
    for name,text,fields in index_items():
        panel[name]=dict(ids=chat(text),external_limit=1408);index[name]=fields
    assert len(index)==10 and len(physics)==16
    out={};counts={}
    for tag,(ph,other) in records.items():
        p={r['id']:r for r in ph['problems']}
        d={r['id']:r for r in other if r['domain']=='antiparallel_dna_indel_frame'}
        assert p.keys()==physics.keys() and d.keys()==index.keys()
        for k,r in p.items():
            t=physics[k]['truth']
            assert r['sub_err']==(r['avail']==t['avail_sub'])
            assert r['climb_add']==(r['avail']==t['avail']+t['req'])
            assert r['exact']==(r['ended'] and r['avail']==t['avail'] and r['req']==t['req'] and r['verdict']==t['verdict'])
        for k,r in d.items():
            t=index[k];assert t['position']==r['truth_num'] and t['foil']==r['bug_num']
            assert r['exact']==(r['ended'] and r.get('got_num')==t['position'] and r.get('got_verdict')==t['verdict'])
        out[tag]={**p,**d}
        def ids(rows,field):return [k for k,r in rows.items() if r[field]]
        counts[tag]={field:ids(p,field) for field in ['exact','climb_add','sub_err','req_err']}
        counts[tag]['index_exact']=ids(d,'exact')
        for domain,rset in [('physics',p),('index',d)]:
            for movement,u,v in [('gain',False,True),('loss',True,False)]:
                counts[tag][domain+'_'+movement]=[k for k,r in rset.items() if out['stock'][k]['exact']==u and r['exact']==v]
        counts[tag]['flagged_losses']=sorted(set(counts[tag]['physics_loss'])&set(counts[tag]['climb_add']))
        print(tag,{k:len(v) for k,v in counts[tag].items()})
    save(H/'archive.json',dict(rows=out,sets=counts,physics=physics,index=index))
    save(H/'prompts.json',panel)
if __name__=='__main__':
    paths=[Path(__file__),S4B,S4C,SUITE,E/'summary.json',E/'eval_track1a_v3.py',EVAL,BUNDLE,P/'protocol.json',
           III/'external-bindings.json',TOKEN,CONFIG,S4/'stage4b_split_instrument_zones.py',ROOT/'code/signal-trace/recorder/observe_stream.cpp']
    with stage('archive',paths):main()
