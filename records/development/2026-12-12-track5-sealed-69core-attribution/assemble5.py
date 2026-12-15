"""Compact decision tables backed by the complete row and interaction records."""
import sys
from pathlib import Path
import numpy as np
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study5 import H,ROOT,SEAL,read,save,sha,study
from analyze5 import rms

def statistics(y):
    return dict(n=int(y.size),positive=int((y>0).sum()),negative=int((y<0).sum()),
                min=float(y.min()),max=float(y.max()),mean=float(y.mean()))

def compile_results():
    get=lambda name:read(H/(name+'.json'))
    inv=get('inventory');fac=get('factorial');x=get('external');r=get('contrasts')
    p=r['physics'];c=r['compass'];s=r['symbolic'];labels=fac['labels']
    d=np.array([i for i,n in enumerate(p['names']) if n.endswith('/descent')])
    paired,fric=np.array(p['roles']).T
    fail=np.array(p['observed'])[paired]!=x['physics_ids']['plus']
    fd=paired[fail];ff=fric[fail]
    level=np.array([x['slices'][t]['margin'] for t in labels])
    decision=np.array([x['slices'][t]['winner'] for t in labels])
    toggles={}
    for b in [1,2,4,8,16,32]:
        off=np.array([m for m in range(64) if not (m&b)])
        delta=level[off+b]-level[off]
        def stats(idx):
            return dict(correct_downhill_counts=dict(Counter(p['arms'][str(t)]['D_correct'] for t in idx)),
                        plus_per_downhill=(decision[idx][:,d]==x['physics_ids']['plus']).sum(0).tolist())
        toggles[b]=dict(off=stats(off),on=stats(off+b),all_downhill=statistics(delta[:,d]),
             friction=statistics(delta[:,fric]),contrast=statistics(delta[:,paired]-delta[:,fric]),
             failed_d=statistics(delta[:,fd]),failed_f=statistics(delta[:,ff]))
    masks={};detail={}
    for t in labels:
        a=p['arms'][t];z=s['arms'][t];u=c['arms'][t];w=x['slices'][t]
        masks[t]=dict(D=a['D_correct'],F=a['F_correct'],gain=a['gain'],loss=a['loss'],
            mean_failed=a['groups']['failed'],mean_without_overlap=a['groups']['failed_nonfitting_ID'],
            B_delta_rms=z['B_rms'],B_positive=sum(g['binding_positive'] for g in z['families'].values()),
            order_delta_rms=rms(z['delta_order']),gap_flips=z['gap_flips'],
            compass={k:dict(correct=v['correct'],complete=v['both'],flips=v['flipped_names'],
                 lost=v['lost'],gained=v['gained'],valid=v['valid_preferences']) for k,v in u.items()})
        if t in ('0','1','63','current'):
            detail[t]=dict(winner=w['winner'],margin=w['margin'],delta=w['change'],groups=a['groups'],
                calibration_of_friction=statistics(np.array(w['x_fixed'])[fric]),
                projections_on_failed_pairs={k:[float(np.array(w[k])[i].mean()) for i in (fd,ff)]
                    for k in ('change','x_fixed','mid_fixed','late_fixed','reads_fixed','carry_fixed',
                              'mid_actual','late_actual','denominator_ratio')})
    screen={}
    for k,row in x['exchanges'].items():
        s0=p['exchanges'][k]
        screen[k]=dict(D=s0['D_correct'],F=s0['F_correct'],gain=s0['gain'],loss=s0['loss'],
            delta=row['change'],failed_pair_means=s0['groups']['failed'],
            late_fixed_on_failed=float(np.array(row['late_fixed'])[fd].mean()))
    boundary={}
    for b,v in get('boundary-effects')['arms'].items():
        boundary[b]={}
        for m,z in v.items():
            u=dict(D=z['D_correct'],F=z['F_correct'],flips=z['flips'],mean_failed_D=z['mean_failed_D'],mean_failed_F=z['mean_matched_F'])
            if 'compass' in z:
                u.update(B_delta_rms=z['rms_B'],compass={a:dict(correct=z[a]['correct'],flips=z[a]['flips']) for a in ('north','south')})
            boundary[b][m]=u
    with np.load(H/'physics.npz',allow_pickle=False) as data:
        v=data['x'].astype(float)
        geometry={k:dict(delta_from_stock=float(np.linalg.norm(v[i]-v[0]))) for i,k in enumerate(labels)}
        norm=float(np.linalg.norm(v[63]-v[0]))
        coupling=dict(windows_relative=float(np.linalg.norm(v[63]-v[3]-v[12]-v[48]+2*v[0])/norm),
                      families_relative=float(np.linalg.norm(v[63]-v[21]-v[42]+v[0])/norm))
    cal=s['calibration']
    return dict(scope='Retrospective CPU attribution, fixed historical development histories, not free generation or selection.',
       files=inv['files'],seal=dict(selected=SEAL['best_step'],final=SEAL['final_step'],stop=SEAL['steps'][-1]['stop_reason']),
       tensor_count=len(inv['tensors']),eligible=len(inv['scope']),changes={k:dict(maps=len(v),entries=sum(v.values()))
       for k,v in inv['changed_bf16_entries'].items()},physics_names=p['names'],role_order=p['roles'],fitting_ID=p['fitting_id'],
       physics_controls=p['calibration'],compass_native_mismatch=c['stock_native_mismatch'],
       B_controls=dict(native_sign_agree=cal['native_sign_agree'],vs_native_rms=rms(cal['stock_minus_native_B']),
                       vs_prior_cpu_rms=rms(cal['stock_minus_previous_cpu_B'])),
       mask_bits={'1':'early O','2':'early F','4':'middle O','8':'middle F','16':'late O','32':'late F'},
       masks=masks,checkpoints_and_early_O=detail,paired_mask_toggles=toggles,
       physics_windows_means={k:float(np.array(w)[fd].mean()) for k,w in p['factorial']['windows'].items()},
       geometry=geometry,coupling=coupling,routes=screen,post_factorial_boundary=boundary,
       full_tables={k:sha(H/k) for k in TABLES})
TABLES=['inventory.json','weights-read.json','panel.json','factorial.json','routes.json','external.json',
        'contrasts.json','boundary.json','boundary-effects.json']
if __name__=='__main__':
    with study('assembly',[Path(__file__),H/'analyze5.py',H/'physics.npz',*(H/k for k in TABLES)]):
        result=compile_results()
        save(H/'result.json',result)
        print('masks, routes, boundary backgrounds',len(result['masks']),len(result['routes']),len(result['post_factorial_boundary']))
