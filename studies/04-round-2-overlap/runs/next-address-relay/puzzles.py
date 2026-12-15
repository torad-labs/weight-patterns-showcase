"""Upfront task curation only. Positional indexes are experimental annotations."""
from itertools import product

FAMILIES = {
    'number': (('Ann','Bob'),('red','blue'),('red','blue'),('add','subtract'),
               ('7','3'),'Start at 5. Reply with just the final number.'),
    'north': (('Max','Sam'),('gold','silver'),('gold','silver'),('left','right'),
              ('west','east'),'Facing north, make one turn. Reply with the final compass direction only.'),
    'south': (('Max','Sam'),('gold','silver'),('gold','silver'),('left','right'),
              ('east','west'),'Facing south, make one turn. Reply with the final compass direction only.'),
    'capital': (('Tom','Ben'),('France','Japan'),('Paris','Tokyo'),('reverse','keep'),
                ('TAC','CAT'),"Use the capital of the traveler's country. Start with CAT. Reply with only the resulting letters.")
}

def problems(family):
    people,labels,aliases,actions,answers,head=FAMILIES[family]
    for i,u,o,v,j in product(range(2),repeat=5):
        rules=[]
        facts=[]
        for row in range(2):
            feature=row^o
            action=actions[feature^v]
            who=people[row^i]
            tag=labels[row^i^u]
            if family=='number':
                rule=f'For {aliases[feature]}, {action} 2.'
                fact=f'{who} has {tag}.'
            elif family=='capital':
                rule=f'In {aliases[feature]}, {action} the letters.'
                fact=f'{who} visits {tag}.'
            else:
                rule=f'{aliases[feature]} means turn {action}.'
                fact=f'{who} wears {tag}.'
            rules.append((rule,aliases[feature],action))
            facts.append((fact,who,tag))
        cue=('Traveler' if family=='capital' else 'Player' if family=='number' else 'Pilot')+': '+people[j]
        source='\n'.join([x[0] for x in facts]+[cue])
        body='\n'.join([head]+[x[0] for x in rules]+[source])
        # Independent lookup through the written table, not a model prediction.
        fact=[x[1] for x in facts].index(people[j])
        key=aliases[labels.index(facts[fact][2])]
        row=[x[1] for x in rules].index(key)
        act=actions.index(rules[row][2])
        yield dict(bits=''.join(map(str,(i,u,o,v,j))),rules=rules,facts=facts,body=body,source_only=source,
                   truth=dict(fact=fact,row=row,action=act,answer=answers[act]))

def curate(family,encode):
    def ids(text):
        return [2,105,2364,107]+encode(text)+[106,107,105,4368,107]
    def field(text,line,marker):
        a=text.index(line)+line.index(marker)
        end=encode(text[:a+len(marker)])
        assert encode(text)[:len(end)]==end, (line,marker)
        return len(end)+3
    data={}
    for z in problems(family):
        inputs={}
        for kind in ('body','source_only'):
            text=z[kind]
            ix={'facts':[field(text,t,y) for t,x,y in z['facts']],
                'owners':[field(text,t,x) for t,x,y in z['facts']]}
            if kind=='body':
                ix.update(rules=[field(text,t,y) for t,x,y in z['rules']],
                          aliases=[field(text,t,x) for t,x,y in z['rules']])
            tokens=ids(text)
            inputs[kind]=dict(ids=tokens,positions=ix,cue=len(tokens)-6,end=len(tokens)-1)
        data[z['bits']]=dict(z,inputs=inputs)
    for key,x in data.items():
        for kind,c in x['inputs'].items():
            other=data[key[:-1]+str(1-int(key[-1]))]['inputs'][kind]
            assert c['positions']==other['positions'] and c['cue']==other['cue']
            assert [i for i,(a,b) in enumerate(zip(c['ids'],other['ids'])) if a!=b]==[c['cue']]
    return data
