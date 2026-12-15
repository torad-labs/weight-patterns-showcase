"""Join the pre-existing numerical forecasts, independently supplied field grades, and CPU contrasts."""
from pathlib import Path
from collections import Counter
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from record import HERE, read, save, stage
from score import counts, paired

def count(x):return int(np.count_nonzero(x))
def bounds(x):return dict(min=float(min(x)),median=float(np.median(x)),max=float(max(x)))

def summarize(f,grades):
    rows=read(HERE/'panel'/(f+'.json'))
    observed=read(HERE/'evaluation'/(f+'.json'))
    ex=read(HERE/'evaluation'/(f+'-exchange.json'))
    y=np.array([1-2*z['truth']['row'] for z in rows.values()])
    def grade(k,d):
        value=grades[f][d['text']]
        answer=rows[k]['truth']['answer']
        opposite=rows[k[:-1]+str(1-int(k[-1]))]['truth']['answer']
        return 'correct' if value==answer else 'alternative' if value==opposite else 'unresolved' if value is None else 'other'
    def arr(fn):return np.array([fn(ex[k]) for k in rows])
    def mark(a):
        return np.array([grade(k,a[k]) for k in rows])
    status=mark(observed)
    assert list(rows)==list(ex) and all(z['match'] for z in ex.values())
    result=dict(fields=dict(Counter(status)),n=len(y),matched_original=count(arr(lambda v:v['match'])),
                mixture_error=bounds(arr(lambda v:v['mixture_error'])),original_gap_error=bounds(arr(lambda v:v['original_gap_error'])),
                original_mass_error=bounds(arr(lambda v:v['original_mass_error'])))
    details={k:dict(expected=z['truth'],response=observed[k]['text'],status=g) for (k,z),g in zip(rows.items(),status)}
    info=read(HERE/'analysis'/(f+'.json'))
    data=np.load(HERE/'analysis'/(f+'.npz'))
    actual=data['joined_19_end_actual']
    mass=data['joined_19_end_mass']
    prior=data['joined_19_end_prior']
    result['at_sender']=counts(prior,y)
    result['at_receiver']=counts(actual,y)
    result['prior_to_receiver']=dict(Counter(('right' if a>0 else 'miss')+'->'+('right' if b>0 else 'miss')
                                            for a,b in zip(prior*y,actual*y)))
    result['prior_miss_receiver_right_by_status']=dict(Counter(status[(prior*y<0)&(actual*y>0)]))
    groups={'pro':[0,1,4],'anti':[5,6,7],'both':[0,1,4,5,6,7]}
    for part in ('split','joined'):
        prediction=np.load(HERE/'predictions'/f/(part+'.npz'))
        g=prediction['19_end_path']
        pred=g.sum((1,2))
        result[part]={e:info[part]['19_'+e] for e in ['cue','end']}
        result[part]['sender_1_6']={e:{h:counts(prediction['19_'+e+'_path'][:,h].sum(1),y) for h in (1,6)}
                                    for e in ('cue','end')}
        result[part]['by_status']={s:dict(n=count(status==s),required=count((status==s)&(pred*y>0)),
                                      later_right=count((status==s)&(actual*y>0))) for s in set(status)}
        result[part]['paired_assignment_controls']={}
        for index,role in enumerate(['fact_order','assignment','rule_order','action_assignment','query']):
            # Does the prediction switch when the required action (or row) switches?
            flip=np.arange(len(y))^(1<<(4-index))
            a=pred*y>0
            result[part]['paired_assignment_controls'][role]=count(a&a[flip])//2
        for i,k in enumerate(rows):
            details[k][part]=float(pred[i]*y[i])
            details[k].update(prior=float(prior[i]*y[i]),receiver=float(actual[i]*y[i]))
    result['causal']={}
    changes={}
    for arm in [*groups,'self']:
        a=arr(lambda v:v['branches'][arm]['gap'])
        m=arr(lambda v:v['branches'][arm]['mass'])
        new=mark({k:v['branches'][arm]['field'] for k,v in ex.items()})
        diff=arr(lambda v:v['original']['gap'])-a
        changes[arm]=gap=diff.sum(1)
        md=mass-(m[:,:,0]-m[:,:,1]).sum(1)
        stats=dict(gap_loss=bounds(gap*y),mass_loss=bounds(md*y),reduced=count(gap*y>0),increased=count(gap*y<0),
                   mass_reduced=count(md*y>0),mass_increased=count(md*y<0),
                   changed_preference=count(actual*a.sum(1)<0),post_correct=count(a.sum(1)*y>0),
                   original_to_arm=dict(Counter(x+'->'+z for x,z in zip(status,new))),
                   fields=dict(Counter(new)),changes=count(status!=new),mixture=bounds(arr(lambda v:v['branches'][arm]['mixture_change'])),
                   response=bounds(arr(lambda v:v['branches'][arm]['query_change'])))
        if arm!='self':
            for part in ('split','joined'):
                with np.load(HERE/'predictions'/f/(part+'.npz')) as z:
                    path=z['19_end_path'][:,groups[arm],:].sum(1)
                p=path.sum(1)
                stats[part]=dict(toward_required=count(p*y>0),signed_change=count(p*gap>0),
                                 sign_by_receiver=[int(i) for i in (path*diff>0).sum(0)],
                                 mass_change=count(p*md>0),pred_gap=bounds(p*y))
        for i,k in enumerate(rows):
            details[k][arm]=dict(status=new[i],loss=float(gap[i]*y[i]),response=ex[k]['branches'][arm]['field']['text'])
        result['causal'][arm]=stats
    result['combined_smaller']=count(abs(changes['both'])<abs(changes['pro']))
    result['interaction']=bounds((changes['both']-changes['pro']-changes['anti'])*y)
    save(HERE/'analysis'/(f+'-cases.json'),details)
    return result

if __name__=='__main__':
    with stage(sys.argv[1]) as ev:
        grades=read(HERE/'evaluation/field-grades.json')
        result={f:summarize(f,grades) for f in sys.argv[2:]}
        save(HERE/'analysis/summary.json',result)
        for f,y in result.items():
            print(f,y['fields'],y['at_sender'],y['at_receiver'])
            ev.metric(f+'_n',y['n'])
