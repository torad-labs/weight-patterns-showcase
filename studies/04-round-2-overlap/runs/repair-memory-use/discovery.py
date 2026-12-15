"""Native 2x2 query/bank crosses. Decisions and answer words never enter these measures."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from study import *
sys.path.insert(0,str(RUNS/'stock-natural-memory-regulation'))
from capture import Prefix, Pack, taps
from types import SimpleNamespace
LAY=(15,16,19)
Q=[f'Qcur_pos-{l}' for l in LAY]; A=[f'attn_post_norm-{l}' for l in LAY]
BANK=[f'{m}-{l}' for l in [13,14] for m in ['Kcur_pos','Vcur_normed']]
BOUND='l_out-14'
def norm(x):return float(np.linalg.norm(x))
def field(v,dx,raw):
    aa=float(dx@dx); vv=float(v@v); ab=float(v@dx)
    return dict(length=vv**.5,target_length=aa**.5,baseline_length=norm(raw),along=ab/aa if aa else None,cosine=ab/(aa*vv)**.5 if aa and vv else None)
def main(reader):
    admit('source')
    for s,p in MODELS.items():assert sha(p)==D['digests'][s],s
    items,hist=cohort();save(HERE/'cohort.json',items)
    # Validate the query maps, all per-token side inputs, output head and all other non-edit tensors against actual GGUFs.
    p=Pack(reader);from gguf import GGUFReader
    audits={}
    for s in ['iter1','iter3']:
        g=GGUFReader(str(MODELS[s]),'r'); tt={t.name:t for t in g.tensors};assert tt.keys()==p.ts.keys()
        changed=[];same=[]
        for name,base in p.ts.items():
            other=tt[name];assert other.tensor_type==base.tensor_type and np.array_equal(other.shape,base.shape)
            yes=np.array_equal(base.data.reshape(-1).view('u1'),other.data.reshape(-1).view('u1'))
            (same if yes else changed).append(name)
        assert all(k.endswith(('.ffn_down.weight','.attn_output.weight')) for k in changed) and changed
        audits[s]=dict(changed=changed,bit_identical=same)
        del tt,g
    save(HERE/'weight-identity.json',audits)
    out=HERE/'native';out.mkdir();ev=recorder('discovery');ok=False
    try:
        m=max(items[c]['prefix_len'] for c in D['discovery'])
        def engine(s):
            geom=SimpleNamespace(path=MODELS[s],wt=p.wt,width=p.width)
            return Prefix(geom,4,m)
        keep=BANK+Q+A+[BOUND]
        for s in MODELS:
            e=engine(s)
            try:
                for c in D['discovery']:
                    with ev.span('research.invocation',attributes={'phase_name':'unpatched_common_history','checkpoint':s,'case':c}):
                        v=e.run(hist[c][1],{})
                        with (out/f'{s}_{c}.npz').open('xb') as f:np.savez(f,**{k:v[k] for k in keep})
                        assert all(np.isfinite(v[k]).all() for k in keep)
            finally:e.api.nr_close()
        e=engine('stock');results=[]
        try:
            for c in D['discovery']:
                ids=hist[c][1];sites={'last_prompt':items[c]['prompt_length']-1,'last_shared':len(ids)-1,'shared_predictions':slice(items[c]['prompt_length']-1,None)}
                with np.load(out/f'stock_{c}.npz') as b:S={k:b[k] for k in b.files}
                # Same-state clamp must give exactly the unpatched writes.
                noop=e.run(ids,{k:S[k] for k in BANK+Q+[BOUND]})
                assert all(np.array_equal(noop[k],S[k]) for k in keep),c
                for s in ['iter1','iter3']:
                    with np.load(out/f'{s}_{c}.npz') as v:R={k:v[k] for k in v.files}
                    with ev.span('research.invocation',attributes={'phase_name':'fixed_query_bank_factorial','case':c,'donor':s}):
                        def cross(keys,qs):
                            z=e.run(ids,{k:keys[k] for k in BANK}|{k:qs[k] for k in Q}|{BOUND:S[BOUND]})
                            return {k:z[k] for k in A}
                        q=cross(S,R);b=cross(R,S);qb=cross(R,R)
                        up=e.run(ids,{A[0]:R[A[0]]})
                        assert all(np.array_equal(up[k],S[k]) for k in BANK+[BOUND,Q[0]]),c
                        for label,where in sites.items():
                            def f(d,k):return d[k][where].astype('float64').reshape(-1)
                            row=dict(case=c,revision=s,position=label,measurements={})
                            for j,(ak,qk) in enumerate(zip(A,Q)):
                                old=f(S,ak);joint=f(qb,ak)-old;native=f(R,ak)-old
                                read_,stored=f(q,ak)-old,f(b,ak)-old
                                row['measurements'][str(LAY[j])]={'query':field(read_,joint,old),'bank':field(stored,joint,old),'interaction':field(joint-read_-stored,joint,old),'local_output_weights':field(native-joint,native,old),'natural_write':field(native,native,old),'query_representation':field(f(R,qk)-f(S,qk),f(R,qk)-f(S,qk),f(S,qk))}
                            k=Q[1];row['block15_write_to_query16']=field(f(up,k)-f(S,k),f(R,k)-f(S,k),f(S,k))
                            k=A[1];row['block15_write_to_write16']=field(f(up,k)-f(S,k),f(R,k)-f(S,k),f(S,k))
                            row['stored_and_boundary']={k:field(f(R,k)-f(S,k),f(R,k)-f(S,k),f(S,k)) for k in BANK+[BOUND]}
                            results.append(row)
            save(HERE/'geometry.json',{'controls':'Own-bank, own-query, own-boundary reinstatement byte-exact on every retained source/reader on every row. Block-15-only cross left upstream unchanged.','rows':results})
        finally:e.api.nr_close()
        ok=True
    finally:ev.close('FINISHED' if ok else 'FAILED')
if __name__=='__main__':main(Path(sys.argv[1]))

