"""Match FFN write rows to attention query input columns in the same residual basis."""
import numpy as np
from common import COORDS, bf, ranks, descending, describe, compare

def row_col_norms(words, axis):
    # Row tiles bound peak memory; tile size does not change the sampled population.
    vec = np.zeros(words.shape[1-axis], dtype=np.float64)
    for i in range(0,len(words),64):
        rows = bf(words[i:i+64])
        if axis == 1:
            vec[i:i+len(rows)] = np.einsum("ij,ij->i",rows,rows,dtype=np.float64)
        else:
            vec += np.einsum("ij,ij->j",rows,rows,dtype=np.float64)
    return np.sqrt(vec)

def corr_by_shift(writes, reads):
    # An entire donor layer is shifted, preserving coordinate identity, layer
    # marginals and the common outlier coordinates. Zero-rank-variance rows
    # have no within-layer rank association.
    def standardized(tab):
        mat=np.stack([ranks(v) for v in tab])
        mat-=mat.mean(axis=1,keepdims=True)
        norm=np.linalg.norm(mat,axis=1,keepdims=True)
        return np.divide(mat,norm,out=np.zeros_like(mat),where=norm!=0)
    x,y=standardized(writes),standardized(reads)
    def series(a,b):
        den=np.linalg.norm(a)*np.linalg.norm(b)
        return [float(np.sum(a*np.roll(b,-j,axis=0))/den) if den else None for j in range(len(a))]
    return {"all_ranks":series(x,y),"remove_persistent_coordinate_mean":
            series(x-x.mean(axis=0),y-y.mean(axis=0))}

def run(p, out):
    rows,raw,gamma,qnorm,readgain=[],[],[],[],[]
    for i in range(p.n):
        down, q = p.wt(i,"ffn_down"),p.wt(i,"attn_q")
        w=row_col_norms(down,1);col=row_col_norms(q,0)
        g=np.abs(p.g(i,"post_ffw_norm")); ag=np.abs(p.g(i,"attn_norm"))
        qr=ag*col
        raw.append(w);gamma.append(g);qnorm.append(col);readgain.append(ag)
        D=bf(down[np.array(COORDS)]).astype(float)
        Q=bf(q[:,np.array(COORDS)]).astype(float).T
        def pair(v):
            m=v@v.T;ev=np.linalg.eigvalsh(m)[::-1]
            return {"cos":compare(v[0],v[1])["cosine"],"singular_values":np.sqrt(np.maximum(ev,0)).tolist(),
                    "top_energy_fraction":float(ev[0]/ev.sum())}
        rows.append(dict(layer=i, down_shape=list(down.shape),q_shape=list(q.shape),
                         raw_winner=int(np.argmax(w)),raw_winner_ties=int(sum(w==w.max())),
                         quietest_post=list(map(int,np.flatnonzero(g==g.min()))),
                         max_effective_query_col=int(np.argmax(qr)),
                         zero_down_rows=int(sum(w==0)),zero_query_cols=int(sum(col==0)),
                         zero_post_gains=int(sum(g==0)),zero_query_input_gains=int(sum(ag==0)),
                         largest_exact_post_gain_tie=int(np.unique(g,return_counts=True)[1].max()),
                         down_pair=pair(D),query_pair=pair(Q)))
    W,G,Q,A=map(np.stack,(raw,gamma,qnorm,readgain)); R=A*Q
    np.savez_compressed(out/"coordinate-weight-norms.npz",raw_down_row=W,post_ffn_gain_abs=G,
                        raw_query_col=Q,attn_input_gain_abs=A)
    for i, rec in enumerate(rows):
        keys=set(COORDS)|{rec["raw_winner"]}|set(rec["quietest_post"])
        rec["coordinates"]={}
        for j in sorted(keys):
            a=dict(raw_down=float(W[i,j]),raw_down_rank=descending(W[i],j),
                   post_gain=float(G[i,j]),small_post_gain_rank=float(ranks(G[i])[j]),
                   gain_times_row_rank=descending(W[i]*G[i],j))
            if i+1<len(rows):
                a.update(next_gain=float(A[i+1,j]),next_gain_rank=descending(A[i+1],j),
                         next_raw_q_rank=descending(Q[i+1],j),
                         next_gain_times_q_rank=descending(R[i+1],j),
                         next_gain_times_q_over_median=float(R[i+1,j]/np.median(R[i+1])))
            rec["coordinates"][str(j)]=a
    # Counterfactual pairings: each of the 34 receiver layers is used exactly once per shift.
    win=np.argmax(W[:-1],axis=1)
    nxt=np.stack([p.width+1-ranks(x) for x in R[1:]])
    win_ranks={str(lag):[float(nxt[(i+lag)%len(win),j]) for i,j in enumerate(win)] for lag in range(len(win))}
    return dict(model_layers=p.n,width=p.width,head_count=p.heads,rank_one_is="largest unless labeled small",
                census=rows,raw_winner_to_query_rank_by_circular_shift=win_ranks,
                shift_zero_is_true_neighbor=True, shift_one_is_next_receiver_in_circular_order=True,
                compare_offsets={"low_post_vs_effective_query":corr_by_shift(-G[:-1],R[1:]),
                                 "high_raw_row_vs_effective_query":corr_by_shift(W[:-1],R[1:])})
