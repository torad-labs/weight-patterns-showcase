"""One sealed pack. Observe normalized merges; never compute a terminal prediction."""
import numpy as np
import torch

CUT = 173
BOUNDARY = 20
LAST_WRITE = 26
BANKS = (13, 14)
CORNERS = tuple(format(i,'03b') for i in range(8))
PAIRS = ('111', '010')
SWAPS = {k + c: ('000' if k == 'I' else c) for c in PAIRS for k in ('H', 'I')}
ROLES = {**{c:c for c in CORNERS}, **SWAPS}  # route -> recipient's own XPS
ROUTES = ('111',) + CORNERS[1:7] + tuple(SWAPS)


def merge_io(h, y):
    # Columns: full turn, signed log gain, raw incoming and outgoing norms.
    norms = [v.norm(dim=-1, keepdim=True) for v in (h, y)]
    nh, ny = [n.clamp_min(1e-12) for n in norms]
    return torch.cat([y / ny - h / nh, ny.log() - nh.log(), *norms], -1)


def base(v):
    return v[:4].repeat((4,) + (1,) * (v.ndim - 1))


def sources(x, banks, bits, cut):
    # The padded columns past the inclusive endpoint are masked by Layer.read.
    def split(v):
        p = v[:, :cut]
        s = v[:, cut:]
        return torch.cat([p if bits[1] == '1' else base(p),
                          s if bits[2] == '1' else base(s)], 1)
    return (x if bits[0] == '1' else base(x),
            {i: tuple(split(v) for v in banks[i]) for i in BANKS})


def crossed(layer, n, states, side):
    # Both exchanges read the unclamped corner's actual normalized branch,
    # never a residual difference or the instantaneous write of another hybrid.
    out, writes = {}, {}
    for route in ROLES:
        x, banks = states[route]
        a = x + layer.read(x, banks[layer.src])[0]
        if route in SWAPS and n <= LAST_WRITE:
            donor = '000' if route[0] == 'H' else route[1:]
            f = writes[donor].clone()
        else:
            f = layer.ffn(a)
        writes[route] = f
        y = a + f
        out[route] = (merge_io(x, a), merge_io(a, y))
        states[route] = (layer.exit(y, side), banks)
    return out, writes


def pack_late(rows):
    # Rows are [merge,route,16,channel]. Only the natural route carries 00.
    m, r, _, d = rows.shape
    return np.concatenate([rows[:,0], rows[:,1:,4:].reshape(m, (r-1)*12, d)], axis=1)


def move(obj, device):
    for key, value in vars(obj).items():
        if torch.is_tensor(value):
            setattr(obj, key, value.to(device))
    return obj


def run(pack, rows, device):
    from graph import Prefix, Layer, D, layout
    assert D == 1536 and len(layout['layers']) == 35
    h = move(Prefix(pack, rows), device)
    assert len(h.ids) == 596 and h.index.shape == (16,177)
    assert h.end.tolist() == [176,175,175,174]*4
    assert torch.equal(h.index.flatten()[h.owner], torch.arange(len(h.ids),device=device))
    assert torch.equal(h.end, base(h.end))
    return propagate(pack, h, Layer, device)


def propagate(pack, h, Layer, device):
    banks, early, late, writes = {}, [], [], []
    # Identity residuals, by merge and input. No comparison threshold.
    control = {}
    def compare(label, a, b):
        # Separately preserve maximum discrepancy and number of unequal floats.
        err = (a - b).abs().flatten(1)
        bad = (a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).flatten(1)
        control.setdefault(label, []).append(torch.stack((err.amax(1),bad.sum(1).float()), -1))

    x = h.embed[h.rev]
    with torch.device(device):
        for n in range(35):
            # Load one layer at a time; original BF16 -> FP32 expansion on CPU.
            with torch.device('cpu'):
                layer = move(Layer(h, n, pack, None, 'stock'), device)
            if n <= 14:
                k, v = layer.bank(x)
                if n in BANKS:
                    banks[n] = (k[h.index], v[h.index])
            if n < 14:
                a_write = layer.write(h.all_mix(layer.query(x, h.pos), k, v))
                ix = h.last
                if n == 0:
                    a0 = a_write[ix].clone()
            else:
                if n == 14:
                    x = x[h.last]
                ix = slice(None)
                if n == BOUNDARY:
                    x20 = x.clone()
                    for i, pair in banks.items():
                        for label, v0 in zip(('k','v'),pair):
                            p = v0[:, :CUT]
                            ref = p[::4].repeat_interleave(4, dim=0)
                            compare(f'common_{i}_{label}', p, ref)
                            assert torch.equal(p.contiguous().view(torch.int32), ref.contiguous().view(torch.int32))
                    parts = {c: sources(x, banks, c, CUT) for c in CORNERS}
                    states = {k: parts[bits] for k,bits in ROLES.items()}
                a_write = layer.read(x, banks[layer.src])[0]
            a = x + a_write
            f = layer.ffn(a)
            y = a + f
            side = h.side(n, n < 14)
            natural = (merge_io(x[ix], a[ix]), merge_io(a[ix], y[ix]))
            x = layer.exit(y, side)
            if n < BOUNDARY:
                early.extend(natural)
                continue
            compare('endpoint_side', side, base(side))
            obs, ff = crossed(layer, n, states, side)
            compare('exit_111', states['111'][0], x)
            compare('exit_000', states['000'][0], base(x))
            for m in range(2):
                t = natural[m]
                for c, ref in [('111', t),('000', base(t))]:
                    compare('turn_'+c, obs[c][m][:,:-3], ref[:,:-3])
                    compare('gain_'+c, obs[c][m][:,-3:-2], ref[:,-3:-2])
                    compare('norms_'+c, obs[c][m][:,-2:], ref[:,-2:])
                for c in ROUTES[1:]:
                    compare('base_'+c, obs[c][m][:4], t[:4])
                late.append(torch.stack([t] + [obs[k][m] for k in ROUTES[1:]]))
            if n <= LAST_WRITE:
                compare('natural_write', ff['111'], f)
                compare('base_write', ff['000'], base(f))
                for key in SWAPS:
                    compare('donor_'+key, ff[key], ff['000' if key[0]=='H' else key[1:]])
                writes.append(torch.stack([ff[k] for k in ROLES]))
    def array(z):
        return z.detach().cpu().numpy()
    capture = dict(early=array(torch.stack(early)), late=pack_late(array(torch.stack(late))),
                   a0=array(a0), x20=array(x20), writes=array(torch.stack(writes)))
    assert capture['early'].shape == (40,16,1539)
    assert capture['late'].shape == (30,136,1539)
    assert capture['writes'].shape == (7,12,16,1536)
    for k, v in control.items():
        capture['check_'+k] = array(torch.stack(v))
    assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in capture.values())
    return capture
