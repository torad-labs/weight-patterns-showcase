"""Full-file and per-tensor receipts. No treatment by last-pass write count."""
from pathlib import Path
import hashlib,sys,time,resource
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study5 import H,ROOT,Frozen,PACKS,receipt,SEAL,INDEX,study,read,save,sha,names,key,O,F
def main():
    begin=time.monotonic()
    files={}
    for tag,(p,expected) in PACKS.items():
        before=receipt(p)
        d=sha(p)
        assert d==expected and before==receipt(p),tag
        files[tag]=dict(path=str(p.relative_to(ROOT)),sha256=d,receipt=before)
        print('sealed',tag,d,flush=True)
    assert sha(INDEX)==SEAL['baseline_integrity']['index_sha256']
    packs={t:Frozen(t) for t in PACKS};s=packs['stock']
    assert all(p.ts.keys()==s.ts.keys() for p in packs.values())
    scope=set(names())
    assert len(scope)==SEAL['editable_layer_tensors'] and scope<=s.ts.keys()
    rows={};diffs={m:{} for m in ['best','current','current_vs_best']}
    for k,orig in s.ts.items():
        row=dict(shape=orig.shape.tolist(),type=orig.tensor_type.name,bytes=int(orig.data.nbytes))
        for tag,model in packs.items():
            t=model.ts[k]
            assert np.array_equal(orig.shape,t.shape) and orig.tensor_type==t.tensor_type
            row[tag]=hashlib.sha256(t.data).hexdigest()
        for tag in diffs:
            a,b=('current','best') if tag=='current_vs_best' else (tag,'stock')
            if row[a]!=row[b]:
                assert k in scope and row['type']=='BF16',k
                x,y=packs[a].ts[k].data,packs[b].ts[k].data
                diffs[tag][k]=int(np.count_nonzero(x.view('<u2')!=y.view('<u2')))
        rows[k]=row
    for tag,(p,digest) in PACKS.items():assert receipt(p)==files[tag]['receipt']
    print('tensor count',len(rows),'eligible',len(scope))
    for tag,d in diffs.items():
        print(tag,len(d),sum(d.values()),{k:d.get(k,0) for k in [key(21,O),key(24,O),key(24,F),key(26,F)]})
    save(H/'inventory.json',dict(files=files,tensors=rows,scope=sorted(scope),changed_bf16_entries=diffs,
        excluded_tensors=len(rows)-len(scope),half0_ids=read(INDEX)['members'],
        seconds=time.monotonic()-begin,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':
    with study('inventory',[Path(__file__),INDEX]):main()
