"""A one-site right-action probe. Run via the source-bound controller on synthetic arrays only."""
import json
import math
import resource
import time
import torch
import numpy as np
from action import conditional


def rms(z):
    return float(z.square().sum()/len(z))**0.5


def run():
    started = time.perf_counter()
    n = 1536
    count = 70
    b = 26
    sim = make_simulation(width=n,n_blocks=count,n_correct=15,n_wrong=15,fault_blocks=(b,))
    c = sim.cohort
    stock = forward(sim.weights,sim.gains,c.r0)
    reference = forward(sim.spotless,sim.gains,c.r0)
    y = stock[b]['x'].double()
    # The generator exposes its one planted output direction for this instrument.
    # It does not infer a direction from a real model or the evaluation set.
    u, = planted
    w = sim.weights[b].double()
    blind = -torch.outer(w@u,u)
    answer = c.answer_of
    correct = c.correct[answer]
    active = c.is_step & ~correct & np.isin(np.arange(len(answer))%c.steps_per_answer,c.fault_steps)
    groups = {'active':active, 'clean':c.is_step & correct,
              'intact':c.is_step & ~correct & ~active, 'prompt':~c.is_step}
    assert np.all(sum(map(lambda mask: mask.astype(int),groups.values()))==1)
    result = dict(rows=len(answer),default_seed=0,site=b,merges=count,width=n,
                  threads=torch.get_num_threads(),torch=torch.__version__,numpy=np.__version__,folds=[])
    intervals = {'at':slice(b,b+1),'later':slice(b+1,None)}

    def score(rows,baseline,mask):
        stats = {}
        for name,sl in intervals.items():
            block = {}
            for channel in ('turn','gain'):
                ss = [(x[channel][mask].double()-y0[channel][mask].double()).square().sum().item()
                      for x,y0 in zip(rows[sl],baseline[sl],strict=True)]
                block[channel] = math.sqrt(sum(ss)/(len(ss)*int(mask.sum())))
            stats[name] = block
        return stats

    for choice in (True,False):
        fit = c.cv_half[answer]==choice
        f = {k:y[fit&t] for k,t in groups.items()}
        x = f['active']
        control = torch.cat([f['clean'],f['intact'],f['prompt']])
        identity = torch.eye(n,dtype=torch.float64)
        moment = sum(f[k].T@f[k]/len(f[k]) for k in ('clean','intact','prompt'))/3
        metric = moment + identity*(moment.trace()/n)
        desired = x@blind
        rec = dict(fitting_rows={k:len(v)for k,v in f.items()},
                   held_rows={k:int((~fit&t).sum())for k,t in groups.items()},
                   raw_request_rms=rms(desired),candidate={})
        variants = {'unchanged':torch.zeros_like(w), 'blind':blind}
        for name,m in [('identity',identity),('moment',metric)]:
            variants[name] = conditional(x,desired,m,None)
            variants[name+'_joint_null'] = conditional(x,desired,m,control)
            variants[name+'_intact_null'] = conditional(x,desired,m,f['intact'])
        rec['all_null_metric_difference'] = float((variants['identity_joint_null'] -
                                                  variants['moment_joint_null']).abs().max())
        rec['intact_null_metric_difference'] = float((variants['identity_intact_null'] -
                                                     variants['moment_intact_null']).abs().max())
        for name,d in variants.items():
            proposal = list(sim.weights)
            proposal[b] = core.rounded_bf16_exact((w+d).float())
            actual = proposal[b].double()-w
            rows = forward(proposal,sim.gains,c.r0)
            ctl = [float((rows[0][t]-stock[0][t]).abs().max()) for t in ('turn','gain')]
            assert ctl == [0.,0.]
            values = dict(control0a=ctl,
                          fitting_action_errors=[rms(x@g-desired) for g in (d,actual)],
                          fitting_controls=[rms(control@g) for g in (d,actual)],
                          held_request_error=rms(y[~fit&active]@(actual-blind)),
                          installed_frob=float(actual.norm()))
            for k,t in groups.items():
                baseline = reference if k=='active' else stock
                values[k] = score(rows,baseline,~fit&t)
            rec['candidate'][name] = values
            del rows
        result['folds'].append(rec)
    result['seconds'] = time.perf_counter()-started
    result['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(result,allow_nan=False))


with torch.inference_mode():
    run()
