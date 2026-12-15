"""Read-only facts the P2 prompt templates depend on. No GPU, no weights loaded (vocab only).

Run:  /workspace/envs/ml/bin/python -I tokenizer_facts.py   (from the weight-patterns repo root)

Uses torad-llama.cpp `build-engine12` (the `build-cpu` and `build-campaign` llama-tokenize builds
segfault on this GGUF; the Vulkan b9784 build also works but enumerates GPUs).
"""
import os
import re
import subprocess

T = '/workspace/Documents/dev/infra/torad-llama.cpp/build-engine12/bin/llama-tokenize'
M = 'models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf'
ENV = dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(T))


def tok(s):
    r = subprocess.run([T, '-m', M, '-p', s, '--no-bos'], capture_output=True, text=True, env=ENV)
    out = []
    for line in r.stdout.splitlines():
        m = re.match(r"\s*(\d+) -> '(.*)'$", line)
        if m:
            out.append((int(m.group(1)), m.group(2)))
    return out


print('== fragments (token count | text | pieces)')
for s in [' 13 J', ' 33 J', ' 53 J', ' 2 m', ' 3 m', ' 4 m', ' 8 m/s', ' 10 m/s',
          ' block', ' cart', 'loses 33 J', 'gains 33 J', 'dissipates 33 J', 'supplies 33 J',
          ' Ramp 4', ' Ramp 7']:
    p = tok(s)
    print(f'{len(p):2d} | {s!r:20s} | ' + ' '.join(repr(t) for _, t in p))

# The handoff's fitted question (section 6): m = 2 kg, g = 10, v = 8 m/s.  K_avail = K0 + m*g*d - Q, K_req = m*g*H
m, g, v = 2, 10, 8
K0 = m * v * v // 2


def kavail(d, Q):
    return K0 + m * g * d - Q


def kreq(H):
    return m * g * H


print('\n== centred factorial grid, K_avail (J) by (d metres down, Q joules lost); K0 =', K0)
ds, Qs, Hs = (2, 3, 4), (13, 33, 53), (1, 2, 3, 5)
print('      ' + ''.join(f'Q={Q:<6d}' for Q in Qs))
for d in ds:
    print(f'd={d}   ' + ''.join(f'{kavail(d, Q):<8d}' for Q in Qs))
print('iso-K_avail=91 set (same total, different components):',
      [(d, Q) for d in ds for Q in Qs if kavail(d, Q) == 91])
print('K_req by H:', {H: kreq(H) for H in Hs})
print('verdict flips at (d=3,Q=33): K_avail =', kavail(3, 33),
      '->', {H: ('YES' if kavail(3, 33) >= kreq(H) else 'NO') for H in Hs})

frame = 'The block of mass 2 kg starts at 8 m/s, descends {d} m, loses {Q} J on the way, then climbs {H} m.'
base = dict(d=3, Q=33, H=2)
bt = [t for _, t in tok(frame.format(**base))]
print('\n== every single-number edit of the centre (d=3,Q=33,H=2): token count and positions that differ')
print('centre tokens:', len(bt))
for key, vals in (('d', (2, 4)), ('Q', (13, 53)), ('H', (1, 3, 5))):
    for val in vals:
        cfg = dict(base, **{key: val})
        ct = [t for _, t in tok(frame.format(**cfg))]
        diff = [i for i, (a, b) in enumerate(zip(bt, ct)) if a != b]
        print(f'{key}={val}: len {len(ct)} (same={len(ct) == len(bt)}), differs at positions {diff}')
for name, f2 in (('block->cart', frame.replace('block', 'cart')), ('loses->gains', frame.replace('loses', 'gains'))):
    ct = [t for _, t in tok(f2.format(**base))]
    diff = [i for i, (a, b) in enumerate(zip(bt, ct)) if a != b]
    print(f'{name}: len {len(ct)} (same={len(ct) == len(bt)}), differs at positions {diff}')
