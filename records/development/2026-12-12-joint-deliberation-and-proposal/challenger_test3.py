"""Audit recorded fields only. Neither training code nor any model driver is imported."""
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median,mean
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PIPE=ROOT/'code/signal-trace/pipeline'
SYS=PIPE/'weight_edit'
STAGE3=HERE.parent/'2026-12-02-stage3-primitive-double-dissociation'
STAGE4=HERE.parent/'2026-12-02-stage4-crossdomain-primitive-organization'
TABLE=HERE/'carbon_test5_round3a_results.json'
SCRIPT=HERE/'carbon_test5_round3a_counterexamples_and_scope.py'
SIM=HERE/'carbon_test5b_simulator_gtube_ablation.json'
LEAN=ROOT/'spec/lean/InfluenceOrganization.lean'
def local(end):return HERE/('challenger_test3'+end)
def read(path):return json.loads(path.read_text())
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def literals(path,variable):
    row,=[n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.Assign)
          and any(isinstance(t,ast.Name) and t.id==variable for t in n.targets)]
    return ast.literal_eval(row.value)

def by_id(rows):
    d={x['id']:x for x in rows}
    assert len(d)==len(rows)
    return d

def transition(a,b):
    a,b=set(a),set(b)
    return dict(keep=sorted(a&b),gain=sorted(b-a),lose=sorted(a-b))

def queue_summary(panel,rows):
    assert panel.keys()==rows.keys()
    peers=defaultdict(list)
    valid={};correct=[];order_ok=[];consistent=[];bad_perm=[];unresolved=[]
    low=lambda order:[v.lower() for v in order]
    for key,r in panel.items():
        g=(r['domain'],tuple(r['names']),tuple(r['ops']),r['ask_p'])
        peers[g].append(key)
        z=rows[key]
        a=low(z['got_ord'] or [])
        if z['ended'] and sorted(a)==sorted(low(r['names'])):valid[key]=a
        elif z['ended']:bad_perm.append(key)
        live=None
        ask=r['ask_p'].lower()
        if z['ended'] and len(a)==4 and ask in a and z['got_verd'] in ('YES','NO'):
            live=(a.index(ask)+1==r['pos_ask'])==(z['got_verd']=='YES')
        else:unresolved.append(key)
        if live:consistent.append(key)
        op=bool(z['ended'] and a==low(r['truth']['st3_true']))
        task=bool(op and live)
        if op:order_ok.append(key)
        if task:correct.append(key)
        for field,v in [('time_live',live),('op_ok',op),('task_exact',task)]:
            if field in z:assert z[field]==v,(key,field,z[field],v)
    pairs=[];different=[];both=[];same_wrong=[];both_order=[];unpaired=[]
    for twin in peers.values():
        a,b=sorted(twin)
        assert panel[a]['truth']['st3_true']==panel[b]['truth']['st3_true']
        assert panel[a]['pos_ask']!=panel[b]['pos_ask']
        pp=[a,b];pairs.append(pp)
        if a not in valid or b not in valid:unpaired.append(pp)
        elif valid[a]!=valid[b]:different.append(pp)
        elif a not in order_ok:same_wrong.append(pp)
        if a in correct and b in correct:both.append(pp)
        if a in order_ok and b in order_ok:both_order.append(pp)
    return dict(task=sorted(correct),order=sorted(order_ok),consistent=len(consistent),
         valid_consistency=len(panel)-len(unresolved),missing_consistency=unresolved,invalid_permutation=bad_perm,
         consistent_wrong_order=sorted(set(consistent)-set(order_ok)),
         correct_order_failed_task=sorted(set(order_ok)-set(correct)),pair_count=len(pairs),
         both_exact=both,both_order=both_order,different_orders=different,same_wrong_order=same_wrong,
         missing_pair=unpaired)

def ledger(rows):
    panel=by_id(rows)
    expected={};full=[];err={};cut=[];offset=[];zero=[];groups=[]
    for sid,_,_,_,_,a,b,d,t in literals(SCRIPT,'specs'):
        variants=dict(base=a-d,active_operand_switch=a+30000-d,rival_operand_switch=a-d,
                      rule_switch=b+d,wording_switch=a-d)
        for variant,v in variants.items():
            key=sid+'__'+variant
            r=panel[key];expected[key]=v
            truth='YES' if v>=t else 'NO'
            assert (v,truth)==(r['truth_balance'],r['truth_verdict'])
            ok=r['ended'] and v==r['stated_balance']
            assert ok==r['exact_quantity_ok']
            if not r['ended']:cut.append(key)
            elif not ok:err[key]=r['stated_balance']-v
            if ok and truth==r['stated_verdict']:full.append(key)
        if all(sid+'__'+k in full for k in variants):groups.append(sid)
        x,y,z=[panel[sid+'__'+k] for k in ('base','active_operand_switch','rival_operand_switch')]
        if x['ended'] and not x['exact_quantity_ok']:
            if y['ended'] and y['stated_balance']-x['stated_balance']==30000:offset.append(sid)
            if z['ended'] and z['stated_balance']==x['stated_balance']:zero.append(sid)
    assert panel.keys()==expected.keys()
    return dict(full=len(full),rule_flags=sum(r['rule_selected_ok'] for r in rows),
        ended_rule_flags=sum(r['ended'] and r['rule_selected_ok'] for r in rows),cutoff=cut,
        numeric_errors=err,whole_groups=groups,active_correct_shift_wrong_base=offset,rival_zero_wrong_base=zero)

def dose(D):
    def series(k,m):return {site:r[k][m] for site,r in D.items()}
    out={}
    scalar='postBF16_scalar_matched'
    base=series(scalar,'selectivity_active_over_bg')
    for nm,row in next(iter(D.values())).items():
        if not isinstance(row,dict):continue
        ratios=series(nm,'postBF16_bg_ratio_vs_Pin')
        sel=series(nm,'selectivity_active_over_bg')
        cs=series(nm,'signed_clean_direction_cosine')
        ratio=[sel[k]/base[k] for k in D]
        out[nm]=dict(bg_ratio=[min(ratios.values()),median(ratios.values()),max(ratios.values())],
            unequal_as_printed={k:v for k,v in ratios.items() if v!=1},
            worst_site=max(ratios,key=lambda s:abs(ratios[s]-1)),
            different_RMS=sum(c!=D[k]['right_Pin_only']['postBF16_bg_rms'] for k,c in series(nm,'postBF16_bg_rms').items()),
            median_paired_selectivity=median(ratio),better=sum(v>1 for v in ratio),
            below=[k for k in D if sel[k]<base[k]],ratio_25a=sel['25a']/base['25a'],
            median_cos=median(cs.values()),positive=sum(v>0 for v in cs.values()),
            median_signed_projection=median(series(nm,'signed_clean_direction_proj').values()),
            changed=sum(series(nm,'changed_bf16_entries').values()))
    a,b='right_Pin_only','both_Pout_Pin_postBF16_matched'
    out['right_beats_both']={m:sum(r[a][m]>r[b][m] for r in D.values()) for m in
        ['selectivity_active_over_bg','signed_clean_direction_cosine','signed_clean_direction_proj']}
    return out

def recurring(m):
    sites=m['per_site_70']
    prior=read(HERE/'challenger_test2_turns.json')['sites']
    assert sites.keys()==prior.keys()
    tot={}
    for k in sites['0a']:
        v={s:row[k] for s,row in sites.items() if s!='0a'}
        t=sum(z['a_dot_b'] for z in v.values())
        tot[k]=dict(cross=t,negative=[s for s,z in v.items() if z['a_dot_b']<=0],
            one_side=sum(z['one_side_Pout_dot'] for z in v.values())/t)
    tot['old_to_new_max_printed_abs_diff']=max(abs(z['raw_dT']['a_dot_b']-prior[s]['views']['unfiltered']['two_cross']) for s,z in sites.items())
    raw=tot['raw_dT']['cross']
    tot['cross_terms_over_raw']=1-(tot['beyond_0a_dT']['cross']+tot['nuisance_0a_echo_only']['cross'])/raw
    tot['combined_residual_over_raw']=tot['beyond_0a_and_pos_dT']['cross']/raw
    return tot

def compare_external(arms):
    base=arms['stock_conditional_30']['stock_reference_ids']
    panel=by_id([r for r in read(STAGE3/'step3b_stock_48.json')['records'] if r['half']==1])
    stock=queue_summary(panel,{k:r['scores'] for k,r in panel.items()})
    assert stock['task']==sorted(base['symbolic_half1_task_exact_ids_7'])
    assert stock['order']==sorted(base['symbolic_half1_op_ok_ids_9'])
    p0=base['physics_p2_exact_ids_8'];a0=base['arith3d_exact_ids_6']
    prev=read(HERE/'challenger_test2_results.json')['external']['arithmetic']['stock']['rows']
    assert sorted(a0)==sorted(k for k,r in prev.items() if r['exact'])
    assert sorted(p0)==sorted(r['id'] for r in read(STAGE4/'stage4b_zone_isolation_results.json')['stock']['physics_p2_1792']['problems'] if r['exact'])
    arithmetic={k:(a*b-c*d+e*f,t) for k,a,b,c,d,e,f,t in literals(STAGE4/'stage4c_part2_nonceiling_probe.py','hard_ar')}
    out={'stock':dict(queue=stock,ledger=ledger(arms['stock_conditional_30']['conditional_30']['per_case_30']))}
    for k,r in arms.items():
        if k=='stock_conditional_30':continue
        sy=r['symbolic_unseen_half1'];rows=by_id(sy['per_case_24'])
        q=queue_summary(panel,rows)
        for kind in ('task','order'):
            p=transition(stock[kind],q[kind])
            q[kind+'_transitions']=p
            reported=sy[('task' if kind=='task' else 'op')+'_transitions_vs_stock']
            assert p=={a:sorted(reported[b+'_ids']) for a,b in [('keep','kept'),('gain','new'),('lose','lost')]}
        q['new_order_that_fails_task']=sorted(set(q['order_transitions']['gain'])-set(q['task']))
        q['gains_from_already_correct_order']=sorted(set(q['task_transitions']['gain'])&set(stock['order']))
        assert (len(q['task']),len(q['order']),q['consistent'],q['valid_consistency'])==(sy['task_exact'],sy['M_op_ok'],sy['M_time_live'],sy['M_time_denom'])
        # The five missing raw triples have unambiguous terminal fields in tail_200.
        tails={'p2a-03':(10,90,'NO'),'p2a-04':(35,150,'NO'),'p2a-05':(32,80,'NO'),
               'p2a-07':(174,150,'YES'),'p2a-08':(139,200,'NO')}
        phys=by_id(r['physics_p2_1792']['problems']);p2=[];used=[]
        for key,row in phys.items():
            fields=tuple(row[n] for n in ('avail','req','verdict'))
            if None in fields:
                assert k=='quiet_star_201matrices'
                fields=tails[key[:6]];used.append(key[:6])
            if row['ended'] and fields==tuple(row['truth_'+n] for n in ('avail','req','verdict')):p2.append(key)
        if used:assert sorted(used)==sorted(tails)
        pa=r['physics_p2_dollar_safe_audit']
        assert set(p2)==set(pa['kept_ids']+pa['new_ids'])
        ar=by_id([t for t in r['dna_and_arith']['per_case'] if t['id'] in arithmetic])
        assert ar.keys()==arithmetic.keys()
        good=[];cut=[];errors={}
        for key,(n,threshold) in arithmetic.items():
            t=ar[key];assert t['truth_num']==n
            if not t['ended']:cut.append(key)
            elif t['got_num']==n and t['got_verdict']==('YES' if n>threshold else 'NO'):good.append(key)
            else:errors[key]=t['got_num']-n
        assert sorted(good)==sorted(k for k,t in ar.items() if t['exact'])
        out[k]=dict(queue=q,ledger=ledger(r['conditional_30']['per_case_30']),physics=transition(p0,p2),
                    arithmetic=transition(a0,good),arithmetic_cutoffs=cut,arithmetic_errors=errors)
    return out

def simulator():
    doc=read(SIM); out={}
    for name,row in doc['mean_5_seeds'].items():
        samples=[doc['per_seed'][str(i)][name] for i in doc['seeds']]
        recomputed={k:mean(v[k.removeprefix('mean_')] for v in samples) for k in row}
        out[name]=dict(recomputed=recomputed,max_diff_printed=max(abs(row[k]-v) for k,v in recomputed.items()),
            a_b_bg=[[v['unseen_capA_functional_acc_pct'],v['unseen_capB_functional_acc_pct'],v['unseen_bg_survival_pct']] for v in samples])
    return out

def main():
    sys.path.insert(0,str(PIPE.parent))
    from pipeline.observability.recorder import Recorder
    paths=[TABLE,SCRIPT,SIM,SIM.with_suffix('.py'),LEAN,STAGE3/'step3b_stock_48.json',STAGE3/'step3b_fit_half0.py',
       STAGE4/'stage4c_part2_nonceiling_probe.py',STAGE4/'stage4b_zone_isolation_results.json',
       PIPE/'observability/recorder.py',SYS/'layerwise_harmony_path.py',SYS/'io_influence_experiment.py',
       HERE/'challenger_test2_turns.json',HERE/'challenger_test2_results.json',HERE/'simulate_influence_organization.py',
       HERE/'challenger_test2_bindings.json',HERE/'challenger_test2_audit_bindings.json',
       *[local(s) for s in ['.py','.lean','_declaration.json','_checks.txt','_test.py']]]
    sources={str(p.relative_to(ROOT)):sha(p) for p in paths}
    run=Recorder(local('_events.jsonl'),dict(project='weight-patterns',run=HERE.name,
        operation='challenger-convergence',phase_name='archive_comparison',
        declaration_sha256=sha(local('_declaration.json')),source_bindings_sha256=hashlib.sha256(
            json.dumps(sources,sort_keys=True).encode()).hexdigest()))
    ok=False
    try:
        doc=read(TABLE)
        with run.span('research.invocation',attributes={'phase_name':'evidence_coherence'}):
            old={**read(HERE/'challenger_test2_bindings.json'),**read(HERE/'challenger_test2_audit_bindings.json')}
            mismatch={s:[h,sha(ROOT/s)] for s,h in old.items() if sha(ROOT/s)!=h}
            out=dict(sources=sources,previous_source_changes=mismatch,
                recurrence=recurring(doc['part1_nuisance_challenge_half0_recurrence']),
                dose=dose(doc['part2_post_bf16_matched_dose_2x2']['per_matrix_69']),simulator=simulator())
        with run.span('research.invocation',attributes={'phase_name':'case_pair_reconciliation'}):
            arms=doc['live_generation_arms']
            out['external']=compare_external(arms)
            scope=doc['part4_controlled_scope_training']
            out['scope']={}
            for key,meta in scope.items():
                if not key.startswith('quiet_star'):continue
                w=arms[key]['write_info']
                assert w['changed_bf16_values']==meta['total_bf16_entries_changed']
                assert w['tensors_written']==meta['matrices_modified']
                out['scope'][key]=dict(last=meta['passes'][-1],reason=meta['stop_reason'],
                     matched_counts=[w['changed_bf16_values'],w['tensors_written']])
        with local('_results.json').open('x') as f:json.dump(out,f,indent=1,allow_nan=False)
        ok=True
    finally:run.close('FINISHED' if ok else 'FAILED')
if __name__=='__main__':main()
