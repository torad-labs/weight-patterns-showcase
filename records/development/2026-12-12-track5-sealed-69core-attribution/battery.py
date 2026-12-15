"""Small-Gram spectra and exact BF16 output-map contrasts. One site at a time."""
from pathlib import Path
import sys,time,resource
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study5 import H,ARCH,study,reopen,read,save,names,key,O,F

def matrix(p,k):
    b=p.ts[k].data.view('<u2')
    return (b.astype('<u4')<<16).view('<f4')

def axes(v):
    live=v[v>0]
    return dict(zero=int((v==0).sum()),min_live=float(live.min()) if len(live) else None,
                median=float(np.median(v)),max=float(v.max()),maximum_index=int(v.argmax()),
                distinct=int(len(np.unique(v))))

def norms(x):
    row=np.sqrt(np.einsum('ij,ij->i',x,x,dtype=np.float64))
    col=np.sqrt(np.einsum('ij,ij->j',x,x,dtype=np.float64))
    return dict(fro=float(np.linalg.norm(row)),row=axes(row),column=axes(col))

def cos(x,y):
    v=np.einsum('ij,ij->',x,y,dtype=np.float64)
    den=np.sqrt(np.einsum('ij,ij->',x,x,dtype=np.float64)*np.einsum('ij,ij->',y,y,dtype=np.float64))
    return float(v/den) if den else None

def spectrum(x):
    if not np.any(x):return None
    x=x.astype(float)
    g=x.T@x if x.shape[1]<x.shape[0] else x@x.T
    v=np.linalg.eigvalsh(g)[::-1].clip(min=0)
    p=v[v>0]/v.sum()
    return dict(shape=list(x.shape),energy=v.tolist(),erank=float(np.exp(-p@np.log(p))),
                first=float(p[0]),first16=float(p[:16].sum()))

def heads(x,n):
    a=np.split(x,n,axis=1)
    return dict(fro=[norms(v)['fro'] for v in a],
                sibling_cos=[[cos(y,z) for z in a] for y in a])

def main():
    start=time.monotonic();out={};layout=read(ARCH)
    inv=read(H/'inventory.json')
    p,b,c=(reopen(k) for k in ('stock','best','current'))
    for k in names():
        l=int(k.split('.')[1]);t=k.split('.')[2]
        w=matrix(p,k);db=matrix(b,k)-w;dc=matrix(c,k)-w
        row=out[k]=dict(stock=norms(w),cos_best_current=cos(db,dc),
                         cos_best_increment=cos(db,dc-db),increment=norms(dc-db))
        n=layout['layers'][l]['heads']
        if t==O:row['stock_heads']=heads(w,n)
        for tag,x in [('best',db),('current',dc)]:
            r=row[tag]=norms(x)
            r['ratio']=r['fro']/row['stock']['fro']
            r['cos_stock_delta']=cos(w,x)
            r['entries']=inv['changed_bf16_entries'][tag].get(k,0)
            if t==O:
                r['heads']=heads(x,n)
                if l in (21,24):
                    r['spectra']=[spectrum(v) for v in np.split(x,n,axis=1)]
                    if 'stock_spectra' not in row:row['stock_spectra']=[spectrum(v) for v in np.split(w,n,axis=1)]
            elif l in (24,26):
                r['spectrum']=spectrum(x)
        del w,db,dc,x
    for tag in ('best','current'):
        a=sorted(((v[tag]['ratio'],k) for k,v in out.items()),reverse=True)
        print(tag,'largest',a[:4], 'zero',sum(r==0 for r,k in a))
    save(H/'weights-read.json',dict(tensors=out,seconds=time.monotonic()-start,
         peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':
    with study('battery',[Path(__file__)]):main()
