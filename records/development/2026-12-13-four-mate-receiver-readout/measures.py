"""Lossless contrast definitions and FP64 readouts; last coordinate is log gain."""
import numpy as np
from replay import ROUTES, CORNERS, PAIRS


def cells(late, i):
    """Return [merge, cell, role, component]. Mixed 00 is the verified base."""
    if i == 0:
        data = late[:, :16]
    else:
        begin = 16 + (i - 1)*12
        data = np.concatenate((late[:, :4], late[:, begin:begin+12]), axis=1)
    return data.reshape(len(data), 4, 4, data.shape[-1])


def views(capture):
    """Full signed T and L coordinates; two raw norms are kept in the source."""
    late = capture['late']
    for i, tag in enumerate(ROUTES):
        v = cells(late, i)
        if i == 0:
            early = capture['early']
            v = np.concatenate((early.reshape(len(early),4,4,-1), v))
        yield tag, v[..., :-2].astype(np.float64)


def effects(a):
    b,d,r,j = a.transpose(1,0,2,3)
    return np.stack((d-b,j-r,r-b,j-d,j-b,j-d-r+b,d-r), axis=2)


def role_gap(a):
    return (a[:,1,1] - a[:,2,1]) - (a[:,1,2] - a[:,2,2])


def exchange(b,m,h,i):
    return np.stack([m-b, m-h, i-b, h-b, (m-h)-(i-b)])


def factorial(c):
    b,s,p,ps,x,xs,xp,t = (c[k] for k in CORNERS)
    return np.stack([x-b, p-b, s-b, xp-x-p+b, xs-x-s+b, ps-p-s+b,
                     t-xp-xs-ps+x+p+s-b])


def norm(z):
    return np.linalg.norm(z[..., :-1], axis=-1)


def summarize(a):
    e = effects(a)
    t = e[:,:,:4,:-1]
    g = role_gap(a)
    return dict(turn=norm(e), gram=t @ t.swapaxes(-1,-2), gain=e[..., -1],
                abs_gain=np.abs(e[..., -1]), level_turn=norm(a), level_gain=a[..., -1],
                level_abs_gain=np.abs(a[..., -1]), G_turn=norm(g), G_gain=g[..., -1],
                G_abs_gain=np.abs(g[..., -1]))


def vectors(capture):
    """Reconstruct the exact derived arrays from the compact original levels."""
    routes = dict(views(capture))
    c = {k:v[-30:] for k,v in routes.items()}
    c['000'] = np.broadcast_to(c['111'][:,:1], c['111'].shape)
    for k,v in routes.items():
        yield k, v, effects(v), role_gap(v)
    for k in PAIRS:
        z = exchange(c['000'], c[k], c['H'+k], c['I'+k])
        yield 'write'+k, z, None, np.stack([role_gap(a) for a in z])
    z = factorial(c)
    yield 'factorial', z, None, np.stack([role_gap(a) for a in z])


def metrics(capture, reference):
    # Preserve vector differences AND differences of scalar summaries. In
    # general ||u-v|| is not ||u||-||v||. The raw levels encode both.
    result = {}
    for current, stock in zip(vectors(capture), vectors(reference), strict=True):
        name, a, edges, gap = current
        tag, b, edges0, gap0 = stock
        assert name == tag
        def table(x,g):
            if name in ROUTES:
                return summarize(x)
            return dict(turn=norm(x), gain=x[..., -1], abs_gain=np.abs(x[..., -1]),
                        G_turn=norm(g), G_gain=g[..., -1], G_abs_gain=np.abs(g[..., -1]))
        now = table(a,gap)
        old = table(b,gap0)
        diff = table(a-b,gap-gap0)
        if name in ROUTES:
            # Direct difference of the two response vectors, not subtraction
            # after reducing to norms. Promote the levels before either change.
            q = edges-edges0
            t = q[:,:,:4,:-1]
            diff.update(turn=norm(q), gain=q[..., -1], abs_gain=np.abs(q[..., -1]),
                        gram=t @ t.swapaxes(-1,-2), G_turn=norm(gap-gap0),
                        G_gain=(gap-gap0)[..., -1], G_abs_gain=np.abs((gap-gap0)[..., -1]))
        for k in now:
            result[name+'__'+k] = now[k]
            result[name+'__delta_'+k] = diff[k]
            result[name+'__change_'+k] = now[k]-old[k]
        if name in ROUTES:
            result[name+'__G'] = gap
            result[name+'__delta_G'] = gap-gap0
    assert all(np.isfinite(x).all() and x.dtype == np.float64 for x in result.values())
    return result


def ordering(e):
    """For each merge, compare like backgrounds (low/low then high/high)."""
    a, r = e[:,1,:4], e[:,2,:4]
    da = a[:,:2] - a[:,2:4]
    dr = r[:,2:4] - r[:,:2]
    return np.stack([da,dr], -1)


def counts(x):
    along = (x>0).all(-1)
    reverse = (x<0).all(-1)
    return dict(merges=len(x),both=along.all(1).sum().item(),
                low=along[:,0].sum().item(),high=along[:,1].sum().item(),
                reversed_both=reverse.all(1).sum().item(),
                A_drop_both=(x[:,:,0]>0).all(1).sum().item(),
                R_rise_both=(x[:,:,1]>0).all(1).sum().item(),
                tied_edge_comparisons=(x==0).sum().item())


def readout(m):
    """Small dashboard columns plus all-depth descriptive counts. No gates."""
    curves = {}
    summary = {}
    for tag in ROUTES:
        part = lambda k: m[tag+'__'+k]
        turn, gain = part('turn'), part('gain')
        summary[tag] = dict(turn=counts(ordering(turn)), gain=counts(ordering(abs(gain))))
        curves[tag] = {
            'G': np.stack([part('G_turn'),part('G_gain'),part('delta_G_turn'),part('delta_G_gain')],-1),
            'K': np.stack([part('delta_level_turn')[:,:,0],part('delta_level_gain')[:,:,0]],-1),
            'edges_T': turn[:,:,:4], 'edges_L': gain[:,:,:4],
        }
    for tag in ('write111','write010','factorial'):
        curves[tag] = {'G':np.stack([m[tag+'__'+k].T for k in
                                     ('G_turn','G_gain','delta_G_turn','delta_G_gain')],-1)}
    return curves, summary
