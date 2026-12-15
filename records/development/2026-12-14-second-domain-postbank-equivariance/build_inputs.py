"""Offline stimulus curation only. Never import either historic runner or grader."""
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SOURCE=HERE.parent/'2026-12-02-stage3-primitive-double-dissociation/step3a_v3_bystander_panel.py'
STARS=HERE.parent/'2026-12-13-track1d-and-relational-stars/half0_relational_star_manifest.json'
TOK=ROOT/'models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json'

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def render(expr,env):
    """Read just the literal prompt templates, simple names and their indices."""
    if isinstance(expr,ast.Constant):
        return expr.value
    if isinstance(expr,ast.Name):
        return env[expr.id]
    if isinstance(expr,ast.Subscript):
        return render(expr.value,env)[render(expr.slice,env)]
    if isinstance(expr,ast.FormattedValue) and expr.format_spec is None and expr.conversion==-1:
        return str(render(expr.value,env))
    if isinstance(expr,ast.JoinedStr):
        return ''.join(render(v,env)for v in expr.values)
    raise ValueError(type(expr).__name__)

def designs():
    tree=ast.parse(SOURCE.read_text())
    fn,=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name=='build_bystander_48_panel']
    literals={n.targets[0].id:ast.literal_eval(n.value)for n in fn.body
              if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)
              and n.targets[0].id in ('templates','domains','ord_words')}
    # Preserve the source's one capitalization correction before encoding.
    fix,=[n for n in fn.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Subscript)]
    parent=render(fix.targets[0].value,literals)
    parent[ast.literal_eval(fix.targets[0].slice)]=ast.literal_eval(fix.value)
    prompts=sorted((stmt for stmt in ast.walk(fn) if isinstance(stmt,ast.Assign)
                     and isinstance(stmt.targets[0],ast.Name) and stmt.targets[0].id=='prompt'),key=lambda s:s.lineno)
    for (domain,groups),prompt in zip(literals['domains'],prompts,strict=True):
        for index,(names,half) in enumerate(groups,1):
            if half!=0:
                continue
            group=f'dd3-{domain[:3]}-h0-g{index}'
            for tpl,i,j,k,s,t,b,p in literals['templates']:
                source=f'{group}-{tpl}'
                state=list(names)
                state[i-1],state[i]=state[i],state[i-1]
                state.remove(names[j])
                state.insert(state.index(names[k]),names[j])
                mover,by,anchor,last=state
                assert (mover,by,anchor)==(names[s],names[b],names[t])
                for front in (True,False):
                    who=mover if front else last
                    env=dict(grp=names,x1=names[i],x2=names[j],y2=names[k],x3=who,y3=anchor,
                             ask_p=by,pask=p,ord_words=literals['ord_words'])
                    for behind in (True,False):
                        body=render(prompt.value,env)
                        after,before={'runners':('immediately behind','immediately in front of'),
                                      'volumes':('immediately to the right of','immediately to the left of'),
                                      'vessels':('immediately behind','immediately ahead of')}[domain]
                        if not behind:
                            assert body.count(after)==1
                            body=body.replace(after,before)
                        original=front and behind
                        key=source if original else f'{source}-f{int(front)}b{int(behind)}'
                        yield dict(id=key,source=source,group=group,fold=group,family=tpl[:-1],
                                   state2=state,bystander=by,mover=who,anchor=anchor,prompt=body,
                                   original=original,front=front,behind=behind,second=p==2)

def historical(ids):
    old=json.loads(STARS.read_bytes())['symbolic_half0_stars']['sequences']
    existing={z['source_id']:z for z in old}
    assert len(old)==len(existing) and set(existing)<=ids
    report={'absent':sorted(ids-set(existing)),'present':len(existing)}
    for name,key in [('partner',lambda s:s[:-1]),('roster',lambda s:s.rsplit('-',1)[0])]:
        groups=defaultdict(list)
        for s,v in existing.items():
            groups[key(s)].append(v)
        report[name+'_fold_splits']=sorted(k for k,g in groups.items() if len({r['fold'] for r in g})>1)
        if name=='partner':
            complete=[t for t in groups.values() if len(t)==2]
            report['complete_pairs']=len(complete)
            for field in ('op_ok','task_exact'):
                report[field]=dict(rows=sum(z[field] for z in old),
                    pairs_by_number_correct=dict(Counter(sum(z[field]for z in g)for g in complete)))
    return existing,report

def generate():
    import tokenizers
    enc=tokenizers.Tokenizer.from_file(str(TOK))
    design=list(designs())
    old,report=historical({x['id'] for x in design if x['original']})
    numeric=[]
    for i,row in enumerate(design):
        # Same chat framing as the original Stage 3A-v3 producer.
        a=[2,105,2364,107]+enc.encode(row['prompt'],add_special_tokens=False).ids+[106,107,105,4368,107]
        if row['id'] in old:
            r=old[row['id']]
            assert a==r['tokens'][:r['prompt_tokens']],row['id']
        numeric.append(a)
    # Do not include outcomes, old event locations or human-facing case IDs in the numerical file.
    assert len(numeric)==len({tuple(a)for a in numeric})==96
    original=[i for i,row in enumerate(design)if row['original']]
    by_group=defaultdict(list)
    for i,row in enumerate(design):
        by_group[row['group']].append(i)
    folds=[dict(held=ii,fit=[i for i in original if i not in ii]) for ii in by_group.values()]
    for fold in folds:
        assert len(fold['held'])==16 and len(fold['fit'])==20
        assert not {design[i]['group'] for i in fold['fit']} & {design[j]['group']for j in fold['held']}
    assert sorted(i for f in folds for i in f['held'])==list(range(len(numeric)))
    data={'rows':numeric,'original':original,'folds':folds}
    index=[{k:x[k]for k in ('id','group','family','original','front','behind','second')}for x in design]
    report.update(tokenizers=tokenizers.__version__,source_sha256={str(p.relative_to(ROOT)):digest(p)
                  for p in [SOURCE,TOK,STARS,HERE/'build_inputs.py',HERE/'Roles.lean',HERE/'scope.md']},
                  checked_original_inputs=len(old),fit_candidates=len(original),
                  derived_controls=len(numeric)-len(original),distinct_groups=len(folds),
                  rule='Derived inputs are diagnostics only. No history or outcome is inferred for a missing entry.')
    for name,content in [('inputs.json',data),('index.json',index),('inventory.json',report)]:
        with (HERE/name).open('x')as f:
            json.dump(content,f,indent=None if name=='inputs.json' else 2,allow_nan=False)
            f.write('\n')
        if name!='inventory.json':
            report[name]=digest(HERE/name)
    print(json.dumps(report,indent=1))

if __name__=='__main__':
    generate()
