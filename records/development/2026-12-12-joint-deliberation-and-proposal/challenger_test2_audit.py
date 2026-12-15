"""Descriptive checks of prior reports. No external scores enter any trace calculation."""
import ast
from pathlib import Path
import numpy as np
from challenger_test2_turn import HERE,read

C=HERE.parent/'2026-12-02-stage4-crossdomain-primitive-organization'
S=HERE.parent/'2026-12-02-stage3-primitive-double-dissociation'
SRC_AR=C/'stage4c_part2_nonceiling_probe.py'
STOCK_AR=C/'stage4c_part2_nonceiling_results.json'
STOCK_SYM=S/'step3b_stock_48.json'
CT2=HERE/'carbon_test2_full70_rescue_and_composition.json'
CT3=HERE/'carbon_test3_round2a_results.json'
DEV=HERE/'carbon_test3_partA_dev_controls_and_counterexamples.json'
SIM=HERE/'simulate_influence_organization_results.json'
FILES=[SRC_AR,STOCK_AR,STOCK_SYM,CT2,CT3,DEV,SIM,C/'stage4b_zone_isolation_results.json',
       HERE.parent/'2026-12-12-stage5-io-separation-and-invocation/stage5b_uv_chimera_recombination.py',
       HERE/'carbon_test2_full70_carrier_rescue_and_composition.py']

def pair_bounds(s,a,n):
    lower=max(0,s+a-n)
    upper=min(s,a)
    return dict(gained=[a-upper,a-lower],lost=[s-upper,s-lower],kept=[lower,upper])

def interaction(s,u,v,both):
    return both-u-v+s

def doses():
    d=read(DEV)['challenge2_magnitude_control_half0_dev']['per_matrix']
    def calc(k):
        v=d[k]
        b,s,a,t=[v['bf16_'+q] for q in ['bg_rms_filt','bg_rms_scalar_bg','active_contrast_rms_filt',
                                        'active_contrast_rms_scalar_bg']]
        assert min(b,s,a,t)>0,(k,b,s,a,t)
        return dict(background=b/s,active=a/t,selectivity=(a/b)/(t/s),
                    float_gain=v['f32_active_gain_filt_over_scalar_bg_x'],
                    changed_filtered=v['bf16_changed_entries_filt'],changed_scaled=v['bf16_changed_entries_scalar_bg'])
    by={k:calc(k) for k in d}
    out={}
    for group,keys in [('peer_l_ge_1',[k for k in by if int(k[:-1])>=1]),('all_saved',list(by))]:
        stat={}
        for metric in ('background','active','selectivity','float_gain'):
            v=np.array([by[k][metric] for k in keys])
            stat[metric]=dict(five=np.percentile(v,[0,25,50,75,100]).tolist(),above_one=int(sum(v>1)))
        out[group]=dict(n=len(keys),stats=stat,
           changed={m:sum(by[k][m] for k in keys) for m in ['changed_filtered','changed_scaled']})
    return dict(summary=out,by_matrix=by)

def simulation():
    doc=read(SIM)
    vals={}
    for name,entry in doc['five_seed_mean'].items():
        rows=[doc['per_seed'][str(i)][name] for i in doc['seeds']]
        means={k:round(sum(r[k] for r in rows)/len(rows),2) for k in entry}
        vals[name]=dict(mean=means,stored=entry,by_seed=[
            [r['unseen_capA_functional_acc_pct'],r['unseen_capB_functional_acc_pct'],r['unseen_bg_survival_pct']]
            for r in rows])
    return vals

def external():
    c2,c3=read(CT2)['arms'],read(CT3)['arms']
    stock=read(STOCK_SYM)
    h1=[r for r in stock['records'] if r['half']==1]
    ref=stock['summary_half1']
    assert ref==c2['stock_reference']['symbolic_unseen_half1']==c3['stock_reference']['symbolic_unseen_half1']
    assert ref==read(C/'stage4b_zone_isolation_results.json')['stock']['symbolic_half1']
    for k,field in [('task_exact','task_exact'),('M_op_ok','op_ok')]:
        assert sum(bool(r['scores'][field]) for r in h1)==ref[k]
    arms={'stock':c3['stock_reference'],'core':c2['hv2_70mat_only'],
          'symbolic':c3['sym_clean_z23_standalone'],'core_joint':c2['composed_hv2_70_plus_sym_clean'],
          'nonple':c3['hv2_433_no_ple_standalone'],'whitened':c3['sym_xwhite_z23_standalone'],
          'wide_joint':c3['composed_hv2_433_plus_sym_xwhite'],
          'filtered':c2['hv1_70mat_carrier_filtered'],'scaled':c3['hv1_70mat_scalar_bg_matched']}
    a={k:v['symbolic_unseen_half1'] for k,v in arms.items()}
    bounds={};effects={}
    for k in ['task_exact','M_op_ok']:
        v={t:r[k] for t,r in a.items()}
        bounds[k]=pair_bounds(v['stock'],v['nonple'],ref['n'])
        effects[k]={name:interaction(v['stock'],v[x],v[y],v[z]) for name,x,y,z in
           [('A','core','symbolic','core_joint'),('B','nonple','whitened','wide_joint')]}
    # Read only the integer literals, not code execution or a second grading pass.
    hard,=[ast.literal_eval(node.value) for node in ast.walk(ast.parse(SRC_AR.read_text()))
           if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='hard_ar' for t in node.targets)]
    truth={i:(u*v,x*y,r*s,thr) for i,u,v,x,y,r,s,thr in hard}
    arithmetic={}
    for k,row in arms.items():
        records=read(STOCK_AR)['stock']['per_case'] if k=='stock' else row['dna_and_arith']['per_case']
        results={}
        for t in records:
            if t['id'] not in truth:continue
            i=t['id']; x,y,z,h=truth[i]; value=x-y+z
            assert value==t['truth_num']
            v=t.get('got_num')
            check=('YES' if v>h else 'NO') if v is not None else None
            assert bool(t['exact'])==(t['ended'] and v==value and t.get('got_verdict')==check)
            results[i]=dict(ended=t['ended'],exact=t['exact'],number=v,expected=value,
                  error=v-value if v is not None else None,own_comparison=check is not None and check==t.get('got_verdict'))
        assert results.keys()==truth.keys()
        split={n:[i for i in results if (arithmetic['stock']['rows'][i]['exact'],results[i]['exact'])==p]
               for n,p in [('kept',(True,True)),('gained',(False,True)),('lost',(True,False)),('neither',(False,False))]} if k!='stock' else {}
        arithmetic[k]=dict(rows=results,transitions=split,
                 correct=sum(t['exact'] for t in results.values()),
                 own_comparison=sum(t['own_comparison'] for t in results.values()))
    return dict(stock_exact_ids=[r['id'] for r in h1 if r['scores']['task_exact']],symbolic=a,
                count_scale_interaction=effects,nonple_symbolic_bounds=bounds,
                arithmetic_products_and_threshold=truth,arithmetic=arithmetic)
