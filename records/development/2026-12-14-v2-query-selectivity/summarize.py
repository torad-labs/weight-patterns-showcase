"""Recombine returned observations only. No calls to the model or historical grader."""
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent
receipts={}

def read(f):
    raw=(H/f).read_bytes()
    receipts[f]=hashlib.sha256(raw).hexdigest()
    return json.loads(raw)

def changes(x,y):
    return dict(kept=sorted(x&y),gain=sorted(y-x),loss=sorted(x-y))

def energy(data):
    layers=data['layers']
    total=sum(z['installed_sq']for z in layers.values())
    def fraction(field, names):
        return sum(layers[l][field]for l in names)/total
    out=dict(squared_norm=total,changed=sum(z['changed']for z in layers.values()),
        shares={l:z['installed_sq']/total for l,z in layers.items()},
        late=fraction('installed_sq',('25','26')),best_rank15=fraction('best_rank_n_sq',layers),support={})
    for site in ('peak','trough'):
        out['support'][site]={}
        for kind in ('turn','bank','union'):
            group=out['support'][site][kind]={}
            for unit in ('raw','moment'):
                vals=[z['comparisons'][site][kind][unit] for z in layers.values()]
                group[unit]={k:sum(x[k+'_sq']for x in vals)/total for k in ('input','output','joint')}
                group[unit].update(box_gap=sum(x['gap']for x in vals),positive_layers=sum(x['gap']>0 for x in vals))
    return out

def templates(data,indices,star):
    # Templates 1..14 are confirmations. Template 0 in these arrays is
    # the original frozen square as a batch-schedule control, not counted.
    out={}
    for arm,u in data['arms'].items():
        report=out[arm]={}
        for channel in ('turn','gain'):
            natural=u[channel]
            assert len(natural)==len(indices)+1
            actual=[{j for j,t in zip(indices,natural[1:],strict=True) if min(t[i])>0} for i in (0,1)]
            a,r=actual
            stats=report[channel]=dict(A=sorted(a),R=sorted(r),both=sorted(a&r))
            for axis in ('drop','rise'):
                trials=u['crossed'][axis]
                recs=stats[axis]=[]
                for h in range(8):
                    # Agreement under BOTH anchor choices on BOTH backgrounds.
                    pair=[item[channel][h]for item in trials]
                    ok=[{j for row,j in enumerate(indices,1) if min(pair[t][row][i][k]
                              for t in (0,1)for k in (0,1))>0} for i in (0,1)]
                    ca,cr=ok
                    # Compare to the previous schedule at the same singleton.
                    control=star['sites']['24a/live']['clamp'][arm][axis][channel]['raw']
                    err=max(abs(pair[t][0][1][k]-control[t][1<<h][k])for t in (0,1)for k in (0,1))
                    recs.append(dict(head=h,A=sorted(ca),R=sorted(cr),both_R_only=sorted(a&cr),
                       both_unconditional=sorted(ca&cr),R_effect=changes(r,cr),A_effect=changes(a,ca),
                       joint_effect=changes(a&r,a&cr),discovery_repeat_error=err,
                       discovery_repeat=[pair[t][0][1]for t in (0,1)]))
    return out

def main():
    star=read('star/result.json')
    internal=read('internal/result.json')
    tr=read('transfer/result.json')
    indices=read('transfer/declaration.json')['template_indices']
    grade=read('paired.json')
    result=dict(scope='Observed query operators only; no trained model, no generation, no selected candidate.',
        four_mate={tag:{route:obs['counts'][route]for route in ('111','010')}for tag,obs in star['by_model'].items()},
        energy=energy(internal),transfer=templates(tr,indices,star),
        historical={k:{g:{t:len(ids)for t,ids in row.items()}for g,row in grade[k].items()}
                    for k in ('stock_v2','stock_wrong_vs_v2','zero_retain')},sha256=receipts)
    with (H/'summary.json').open('x') as f:
        json.dump(result,f,indent=1,allow_nan=False)
    for arm,obs in result['transfer'].items():
        for ch,vs in obs.items():
            print(arm,ch,'natural A,R,both',*[vs[k]for k in ('A','R','both')])
            for axis in ('drop','rise'):
                print(axis,'R, joint R-only, joint both changed',
                    [tuple(len(z[k])for k in ('R','both_R_only','both_unconditional'))for z in vs[axis]])
                print('H7',vs[axis][7])

if __name__=='__main__':
    main()
