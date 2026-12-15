"""How much of iter3's trace movement, and of the right/wrong gap itself, goes with the words the answers contain.

0a, the first attention matrix, was never written in iter3's lineage (`written: false`, `changed_values: 0` in
io-influence-path-iter1/pass-1 and iter3/pass-2..4 edit.json). With its weights unchanged, its turn on a step
depends only on the tokens in the context, so an answer's position at 0a is a reading of its words. This compares
every other matrix's position and movement with 0a's, from the trace page's data (trace-lines.json, built from
wide-overlap/exported for the original model and io-influence-path-iter3/own-traces for the retrained one, both
free generation). Positions: 0 = Half-0 original wrong mean, 1 = Half-0 original right mean, per matrix.
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
d = json.loads((HERE.parent / '2026-11-24-trace-overlap-visuals/trace-lines.json').read_text())
A = d['answers']
po = np.array([a['pos_orig'] for a in A]); pe = np.array([a['pos_edit'] for a in A]); mv = pe - po
right = np.array([a['originally_correct'] for a in A]); unseen = np.array([a['split'] == 'unseen_half1' for a in A])
r = lambda x, y: float(np.corrcoef(x, y)[0, 1])
out = {}
g = d['groups']
for split in ('unseen_half1', 'fitted_half0'):
    m = np.array(g[f'{split}:edit_wrong']['pos']) - np.array(g[f'{split}:orig_wrong']['pos'])
    out[f'{split}:wrong_group_move'] = dict(at_0a=float(m[0]), median_1_69=float(np.median(m[1:])))
rk = np.array([r(po[:, 0], po[:, k]) for k in range(1, 70)])
out['original_position_corr_with_0a_60_answers'] = dict(median=float(np.median(rk)), q1=float(np.percentile(rk, 25)),
                                                        q3=float(np.percentile(rk, 75)), min=float(rk.min()))
for name, sel in (('unseen_wrong', unseen & ~right), ('fitted_wrong', ~unseen & ~right), ('unseen_right', unseen & right), ('all_60', np.ones(len(A), bool))):
    rm = np.array([r(mv[sel, 0], mv[sel, k]) for k in range(1, 70)])
    out[f'move_corr_with_0a_move:{name}'] = dict(median=float(np.median(rm)), q1=float(np.percentile(rm, 25)), q3=float(np.percentile(rm, 75)),
                                                 with_mean_move_1_69=r(mv[sel, 0], mv[sel, 1:].mean(1)))
(HERE / 'result.json').write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
