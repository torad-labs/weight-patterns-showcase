"""Read the learned head directions for the actual measured value differences, not query ranks."""
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from capture import Pack,LAYERS,BANK,AXES,name,key,bf,read,savej

def main(reader,out):
    p=Pack(reader); ck=read(out/"native-checks.json")["cases"]; cases={};pooled={}
    with np.load(out/"by-position.npz",allow_pickle=False) as rows:
        for l in LAYERS:
            s=BANK[l];h=p.heads;W=bf(p.wt(l,"attn_output")).astype(float).reshape(p.width,h,-1)
            gain=p.g(l,"post_attention_norm");mat=key("Vcur_normed",s)
            for i in range(8):
                case=name(i)
                for axis,flip in AXES.items():
                    j=ck[case]["slots"][axis]
                    with np.load(out/"baseline"/(case+".npz")) as b,np.load(out/"baseline"/(name(i^flip)+".npz")) as m:
                        dv=m[mat][j].astype(np.float16).astype(float)-b[mat][j].astype(np.float16).astype(float)
                    P=(W@dv).T*gain
                    gram=P@P.T; e=np.maximum(np.linalg.eigvalsh(gram)[::-1],0);e/=e.sum()
                    H=rows[f"heads/{case}/{axis}/{l}"];keep=1-H[:,:h];old=H[:,h:2*h];new=old*keep
                    amp=old**2*gram.diagonal();nextamp=new**2*gram.diagonal()
                    arms=old@P; plus=new@P
                    den=(arms**2).sum(axis=1);k=np.divide((arms*plus).sum(axis=1),den,out=np.zeros(len(arms)),where=den!=0)
                    rem=((plus-k[:,None]*arms)**2).sum(axis=1); energy=(plus**2).sum(axis=1)
                    w=np.minimum(amp.sum(1),nextamp.sum(1));switch=amp.argmax(1)!=nextamp.argmax(1)
                    tag=f"{case}/{axis}/{l}"
                    cases[tag]=dict(top1_projection_energy=float(e[0]),participation_ratio=float(1/(e@e)),
                                    head_projection_norm=np.sqrt(gram.diagonal()).tolist(),
                                    gram=gram.tolist(),weight_on_leading_head_changes=float(w@switch/w.sum()) if w.sum() else None)
                    pooled.setdefault(l,[]).append([sum(rem),sum(energy),sum(w*switch),sum(w)])
        raw={}
        for l,stats in pooled.items():
            rem,n,sw,w=np.sum(stats,axis=0)
            raw[l]=dict(non_scalar_projected_fraction_rms=float(np.sqrt(rem/n)),weight_on_leading_head_changes=float(sw/w))
    savej(out/"head-directions.json",dict(scope="Pre-output-RMS, including the learned coordinate gain; 'leading' is the largest individual squared contribution, not a fraction of the signed sum.",cases=cases,pooled=raw))
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else HERE)
