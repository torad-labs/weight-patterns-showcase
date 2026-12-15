"""External audit of head complement endpoints; no vocabulary is decoded."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from external import HERE,II,G,study,read,save,Pack,first_choices,tensor,torch,np

def main():
    start=time.monotonic()
    labels=read(HERE/'external.json')['codes']
    reverse={i:k for k,i in labels.items()}
    with np.load(HERE/'head-states.npz',allow_pickle=False) as f:
        keys=f.files
        x=torch.from_numpy(np.stack([f[k] for k in keys]))
    p=Pack('stock')
    ids,best,cap=first_choices(p,x.flatten(0,1))
    scores=(x.double()@tensor(p,'token_embd',[labels['east'],labels['west']]).double().T).numpy()
    out={}
    for j,k in enumerate(keys):
        i=ids.reshape(x.shape[:2])[j]
        out[k]=dict(first_id=i.tolist(),first=[reverse.get(int(q),'other') for q in i],
                    maximum=best.reshape(x.shape[:2])[j].tolist(),east=scores[j,:,0].tolist(),
                    west=scores[j,:,1].tolist(),margin=(scores[j,:,0]-scores[j,:,1]).tolist())
    save(HERE/'head-choices.json',dict(arms=out,cap=cap,seconds=time.monotonic()-start))
if __name__=='__main__':
    with study('head-choices',[Path(__file__),HERE/'external.py',II/'graph.py',G,HERE/'external.json',
            HERE/'head-states.npz',HERE/'heads.json']),torch.inference_mode():main()
