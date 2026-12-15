"""Rigid per-head frame control. All rotations are fixed by actual query pairs, not fitted."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from memory import inputs, rot, Pack, Reader, MODES, np, rms, stats, save, sha, read, admit, ratio
from readback import norm, unit, cos

def plane(q,y):
    u=np.broadcast_to(unit(q),y.shape)
    v=unit(y)
    a=(u*v).sum(-1,keepdims=True)
    z=v-u*a
    b=norm(z)[...,None]
    assert np.all(b>0)
    return u,z/b,np.arctan2(b,a)

def turn(x,u,v,theta):
    # x (..., H, D), or key list with the rotation indexed by head.
    du=(x*u).sum(-1,keepdims=True)
    dv=(x*v).sum(-1,keepdims=True)
    a=np.cos(theta)-1
    b=np.sin(theta)
    return x+u*(a*du-b*dv)+v*(b*du+a*dv)

def gram(x):
    return np.einsum('ihd,jhd->hij',x,x)

def main():
    sources,word,shifts,ids,rows,cases,banks=inputs()
    p=Pack('stock'); r=Reader(p,20)
    x=rows['pe_in-20']; h=p.heads; d=len(r.gq)
    freq=float(p.gg.fields['gemma4.rope.freq_base_swa'].contents())
    phase=np.array([cases[c]['n']-1 for c in ids])[:,None,None]*freq**(-2*np.arange(d//2)/d)
    wo=p.w(21,'attn_output'); g=p.w(21,'post_attention_norm')
    positions=np.array([cases[c]['n'] for c in ids])
    def att(raw):return raw/rms(raw,p.eps)*g
    def emit(scores,V,byhead):
        ex=np.exp(scores-scores.max(-1,keepdims=True))
        prob=ex/ex.sum(-1,keepdims=True)
        raw=(prob@V).reshape(len(prob),-1)@wo.T
        A=att(raw)
        return {axis:att(raw+prob[:,:,j]@M)-A for axis,(j,M) in byhead.items()}
    arms=[(key,key) for key in shifts]+[('harmony_v1','harmony_v2'),('harmony_v2','harmony_v1')]
    output={};store={};targets=[]
    for mode,cast in MODES.items():
        side=r.side(word,cast)
        def fetch(t):
            a=t.reshape(-1,p.width)
            q=r.query((a+r.branch(a,side,cast))*r.scale,cast)
            return rot(q.reshape(*t.shape[:-1],h,d),phase)
        q=fetch(x)
        frames={m:plane(q,fetch(x[None]+s[:,None])) for m,s in shifts.items()}
        result={}; output[mode]=result
        # Definition order within every arm: receiver, anchor, displacement.
        controls={'max_gram_error':0.,'max_joint_score_error':0.,'max_joint_signal_error':0.}
        for m,ang in arms:
            u,v,_=frames[m]; theta=frames[ang][2];label=m+'__angle_'+ang
            reads={'speed':[], 'depth':[]}
            for i,c in enumerate(ids):
                K,V=banks[i]
                byhead={}
                for axis,flip in [('speed',2),('depth',1)]:
                    j=cases[c]['slots'][axis]
                    dv=banks[i^flip][1][j]-V[j]
                    byhead[axis]=(j,(wo.reshape(p.width,h,d)@dv).T)
                group=np.where(positions==positions[i])[0]
                others=group[group!=i]
                scores=q[i]@K.T
                test=[scores]; joint=[scores]
                for j in others:
                    params=u[:,j],v[:,j],theta[:,j]
                    queries=turn(q[group,None],*params)
                    mapped=queries[list(group).index(i)]
                    # The one KV head has one physical memory. Co-rotation is
                    # a per-reader change of coordinates for its dot products only.
                    test.extend(mapped@K.T)
                    proj_u=K@u[:,j].transpose(0,2,1)
                    proj_v=K@v[:,j].transpose(0,2,1)
                    du=(mapped*u[:,j]).sum(-1)
                    dv=(mapped*v[:,j]).sum(-1)
                    a=(np.cos(theta[:,j,:,0])-1);b=np.sin(theta[:,j,:,0])
                    both=(mapped@K.T+((a*du+b*dv)[:,None,:]*proj_u+
                                      (a*dv-b*du)[:,None,:]*proj_v).transpose(0,2,1))
                    joint.extend(both)
                    if mode=='smooth' and (m,ang)==arms[0]:
                        targets.extend((i,int(j),k) for k in range(len(sources)))
                    newgram=np.einsum('ishd,jshd->shij',queries,queries)
                    err=np.max(abs(newgram-gram(q[group])))
                    controls['max_gram_error']=max(controls['max_gram_error'],float(err))
                scoreset=np.stack(test+joint[1:])
                controls['max_joint_score_error']=max(controls['max_joint_score_error'],float(np.max(abs(np.stack(joint)-scores))))
                writes=emit(scoreset,V,byhead)
                for axis,M in writes.items():
                    baseline=M[:1];changed=M[1:len(test)];paired=M[len(test):]
                    controls['max_joint_signal_error']=max(controls['max_joint_signal_error'],float(norm(paired-baseline).max()))
                    reads[axis].append((np.broadcast_to(baseline,changed.shape),changed))
            arm={'plane':m,'angles':ang,'degrees_per_head':stats(np.degrees(theta))}
            for axis,items in reads.items():
                base,y=(np.concatenate(z) for z in zip(*items))
                change=norm(y-base)/norm(base)
                direction=cos(y,base);gain=norm(y)/norm(base)
                arm[axis]=dict(n=len(y),pooled_relative_change=ratio(y-base,base),
                               relative_change=stats(change),direction=stats(direction),gain=stats(gain),
                               n_weaker=int((gain<1).sum()),n_stronger=int((gain>1).sum()))
                store[mode+'__'+label+'__'+axis]=np.column_stack((change,direction,gain))
            result[label]=arm
            print(mode,label,*(round(arm[ax]['pooled_relative_change'],5) for ax in ('depth','speed')))
        result['controls']=controls
        print(mode,controls)
    save(HERE/'frame.json',dict(cases=ids,sources=sources,results=output,
          row_index='zero-based receiver, anchor, source',columns=['relative change','cosine','length ratio']))
    with (HERE/'frame-metrics.npz').open('xb') as f:np.savez_compressed(f,index=np.array(targets),**store)

if __name__=='__main__':
    for f,digest in read(HERE/'frame-bindings.json').items():
        assert sha(HERE/f)==digest
    for f,digest in read(HERE/'memory-bindings.json').items():
        assert sha(HERE/f)==digest
    ev=admit(HERE,'frame');ok=False
    try:
        with ev.span('research.invocation',attributes={'phase_name':'rigid_frame_control'}):main()
        ok=True
    finally:ev.close('FINISHED' if ok else 'FAILED')
