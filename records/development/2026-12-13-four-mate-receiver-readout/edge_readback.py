"""Exploratory readback of existing short columns only. No new replay or selection."""
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
result = json.loads((HERE/'result.json').read_bytes())
sites = result['path_index']['merges']
cells = ['00','10','01','11']
# Indices into the saved seven effects. Effect 5 is the interaction, NOT
# the 10-to-01 diagonal. Use both measured diagonals and no fitted axis.
pairs = {0:('00','10'),1:('01','11'),2:('00','01'),3:('10','11'),4:('00','11'),6:('10','01')}


def at(mask):
    return [site for site, ok in zip(sites[-len(mask):],mask,strict=True) if ok]


def order(e):
    # All comparisons are strict and within the same merge.
    return at((e[:,1,0]>e[:,1,2]) & (e[:,1,1]>e[:,1,3]) &
              (e[:,2,2]>e[:,2,0]) & (e[:,2,3]>e[:,2,1]))


def geometry(a, route):
    e = a[route+'__turn']
    gain = abs(a[route+'__gain'])
    out = dict(predicted=order(e),gain_predicted=order(gain),roles={})
    for i,role in enumerate('KARV'):
        v = e[-30:,i,:]
        isolated = {}
        margins = {}
        for c in cells:
            incident = [j for j,p in pairs.items() if c in p]
            opposite = [j for j,p in pairs.items() if c not in p]
            assert len(incident)==len(opposite)==3
            gap = v[:,incident].min(1) - v[:,opposite].max(1)
            isolated[c] = at(gap>0)
            margins[c] = gap.tolist()
        out['roles'][role] = dict(
            both_edges_touching_01_longer=at(np.minimum(v[:,1],v[:,2])>np.maximum(v[:,0],v[:,3])),
            separated=isolated, separation_margin=margins)
    return out


def transfer(a, route):
    # Importing a corner does not guarantee the original G vector returned.
    # Compare distances to the actual G, not differences of lengths.
    y,h,i = [a[k+'__G'][-16:,:-1] for k in (route,'H'+route,'I'+route)]
    length = lambda v: np.linalg.norm(v,axis=-1)
    return dict(held_smaller=at(length(h)<length(y)),
                import_nearer=at(length(y-i)<length(y-h)),
                import_nearer_than_base=at(length(y-i)<length(y)),
                median_lengths=[float(np.median(length(u))) for u in (y,h,i,y-h,y-i)],
                distance_to_held=length(y-h).tolist(),distance_to_import=length(y-i).tolist())


report = dict(scope='Exploratory after the frozen readout. Order is pre-specified; six-distance corner separation and matched vector comparisons are descriptive follow-ups.',
              source_result_summary_sha256=result['summary_sha256'], sites=sites[-30:], late_sites=sites[-16:],
              pair_index=pairs, transfer_columns=['full','held','imported','full-held','full-imported'],
              models={})
for k,m in result['models'].items():
    with np.load(HERE/'data'/(k+'-metrics.npz'),allow_pickle=False) as a:
        row = {c:geometry(a,c) for c in ['111',*result['path_index']['routes']]}
        for c,g in row.items():
            for ch,name in [('turn','predicted'),('gain','gain_predicted')]:
                assert len(g[name]) == m['report']['order'][c][ch]['both']
        record = dict(routes=row,transfer={c:transfer(a,c) for c in ('111','010')})
        for ch in ('turn','gain'):
            levels = abs(a['111__delta_level_'+ch][:,:,0])
            edges = abs(a['111__delta_'+ch][:,0,:4])
            record['K_'+ch] = dict(levels=np.median(levels,axis=0).tolist(),
                                  edges=np.median(edges,axis=0).tolist(),
                                  min_level_gt_max_edge=at(levels.min(1)>edges.max(1)))
        report['models'][k] = record
        print(k, 'T:',row['010']['predicted'], 'K:',len(record['K_turn']['min_level_gt_max_edge']),
              '111/010 import nearer:',[(len(u['import_nearer']),len(u['import_nearer_than_base']),
                                        [round(x,7) for x in u['median_lengths']]) for u in record['transfer'].values()])
with (HERE/'edge_readback.json').open('x') as f:
    json.dump(report,f,separators=(',',':'),allow_nan=False)
