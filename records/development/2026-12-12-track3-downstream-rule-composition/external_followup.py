"""Output audit of the two exploratory series only, after states were saved."""
import sys,time,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from external import HERE,II,G,study,torch,np,Pack,tensor,read,save,first_choices
def run():
    begin=time.monotonic()
    labels=read(HERE/'external.json')['codes']
    reverse={i:k for k,i in labels.items()}
    p=Pack('stock')
    extras={}
    for name in ('slot','donor'):
        with np.load(HERE/(name+'-states.npz'),allow_pickle=False) as f:
            extras.update({k:f[k] for k in f.files})
    keys=list(extras)
    x=torch.from_numpy(np.stack(list(extras.values())))
    ids,best,cap=first_choices(p,x.flatten(0,1))
    w=tensor(p,'token_embd',[labels['east'],labels['west']]).double()
    scores=(x.double()@w.T).numpy()
    output={}
    for j,k in enumerate(keys):
        i=ids.reshape(x.shape[:2])[j]
        output[k]=dict(first_id=i.tolist(),first=[reverse.get(int(v),'other') for v in i],
                       east=scores[j,:,0].tolist(),west=scores[j,:,1].tolist(),
                       maximum=best.reshape(x.shape[:2])[j].tolist(),
                       margin=(scores[j,:,0]-scores[j,:,1]).tolist())
    save(HERE/'followup.json',dict(arms=output,cap=cap,seconds=time.monotonic()-begin,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print('additional conditions',len(keys),flush=True)
if __name__=='__main__':
    with study('followup',[Path(__file__),HERE/'external.py',II/'graph.py',G,
         HERE/'external.json',HERE/'slot-states.npz',HERE/'donor-states.npz',
         HERE/'slots.json',HERE/'donors.json']),torch.inference_mode():run()
