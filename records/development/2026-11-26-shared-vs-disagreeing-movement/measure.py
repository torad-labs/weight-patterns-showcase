"""Of iter3's movement toward the right answers, how much went along directions the
right answers share and how much along directions where they disagree.

Computation only: per-matrix turn means, the same ones the iter3 trace page shows
(`../2026-11-24-trace-overlap-visuals/build_trace_lines.py`, `answer_means`). No token,
no answer text; right and wrong are the original model's two groups.

For each weight matrix k (0a is left out, as in the run: its turn target is zero):
  C       Half-0 original right answers' turns (15 x 1536), c0 their mean, w0 the
          Half-0 original wrong answers' mean, g = c0 - w0 the gap the method targets.
  U       orthonormal basis of span{c_i - c0}: every direction in which the 15 right
          answers differ from each other (rank <= 14). Its numerical rank uses NumPy's
          `matrix_rank` tolerance (S.max * max(M, N) * eps), a float-precision bound.
  g_d     U U^T g, the part of the gap lying in directions where right answers disagree:
          there the right-answer mean is a mixture that depends on which right answers
          carry a piece. g_s = g - g_d is the part every right answer has alike.
  Delta   mean edited turn minus mean original turn of a group (wrong or right) in a split.
  progress along a part p:  <Delta, p> / ||p||^2  (1 = moved the whole of that part).
  energy split of Delta into four orthogonal parts: along g_s, along g_d, other
  directions where right answers disagree, everything else.
Control, on Half-0 only: V spans the directions in which the 15 Half-0 wrong answers
differ from each other. If the gap's share in V matches its share in U, and U holds most
of the wrong answers' own spread, then U is the variation all answers have from question
to question, not something particular to right answers.
A piece of wrong computation that every right answer carries is invisible here: it is
not a disagreement among right answers.

Distances to goal points (added November 26 for io-influence-path-shared-gap, declared before
that run): for each split's wrong group, the distance of its original and edited mean turn to
three fixed Half-0 points, per matrix and pooled as sqrt(sum after^2 / sum before^2):
  c0               the Half-0 right-answer mean;
  w0 + sigma*g     the undiscounted J_nat goal (iter3's);
  w0 + sigma*kept  the discounted J_nat goal (io-influence-path-shared-gap's), with sigma and
                   kept from the runner's own `compute_half0_j_nat_reference` on these means.

Usage: measure.py [run folder]   (default io-influence-path-iter3, written to result.json;
any other run is written to result-<run>.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '2026-11-24-trace-overlap-visuals'))
from build_trace_lines import M70, NAMES, ROOT, RUN as DEFAULT_RUN, STOCK, answer_means  # noqa: E402
sys.path.insert(0, str(ROOT / 'code/signal-trace'))
from pipeline.weight_edit import io_influence_path as core  # noqa: E402

# Discounted J_nat(Stock), the declared stay_ceiling of io-influence-path-shared-gap
# (records/development/2026-11-26-shared-vs-disagreeing-movement/derived-parameters.json).
STOCK_J_NAT = {False: 4.050020, True: 2.252572}


def main() -> None:
    RUN = (ROOT / sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_RUN
    EDIT = RUN / 'own-traces'
    OUT = HERE / ('result.json' if RUN == DEFAULT_RUN else f'result-{RUN.name}.json')
    audit = json.loads((RUN / 'fresh-evaluation.json').read_text())
    comp = audit['computational_trace']
    rows = comp['answers']
    n = len(rows)
    oT = np.zeros((n, 70, 1536)); eT = np.zeros((n, 70, 1536)); oL = np.zeros((n, 70))
    for i, r in enumerate(rows):
        oT[i], oL[i] = answer_means(STOCK / r['id'])
        eT[i], _ = answer_means(EDIT / r['id'])
        print(i + 1, r['id'], flush=True)
    correct = np.array([r['originally_correct'] for r in rows])
    fit = np.array([r['split'] == 'fitted_half0' for r in rows])
    c0_all = oT[fit & correct].mean(0)

    # The means must reproduce the run's own recorded before/after distances.
    for split, mask in (('unseen_half1', ~fit), ('fitted_half0', fit)):
        w = mask & ~correct
        db = np.abs(np.sqrt(((oT[w].mean(0) - c0_all) ** 2).sum(-1)) - comp[split]['before_rms_70']).max()
        da = np.abs(np.sqrt(((eT[w].mean(0) - c0_all) ** 2).sum(-1)) - comp[split]['after_rms_70']).max()
        if db > 1e-4 or da > 1e-4:
            raise SystemExit(f'{split}: recomputed means differ from the recorded evaluation')

    # Goal points from the runner's own J_nat reference; its J_nat(Stock) must reproduce the declared values.
    goals = {}
    for flag in (False, True):
        ref = core.compute_half0_j_nat_reference(oT[fit], oL[fit], correct[fit], exclude_first_merge_turn=True,
                                                 single_answer_variance=True, correct_variation_discount=flag)
        jn = core.evaluate_half0_j_nat(ref, oT[fit], oL[fit])['j_nat']
        if abs(jn - STOCK_J_NAT[flag]) > 1e-4:
            raise SystemExit(f'J_nat(Stock) discount={flag}: {jn} does not reproduce {STOCK_J_NAT[flag]}')
        goals['w0_sigma_kept' if flag else 'w0_sigma_g'] = ref['Tc0_mean'] + ref['goal_dT']
    goals['c0'] = c0_all
    distances = {}
    for split, mask in (('unseen_half1', ~fit), ('fitted_half0', fit)):
        w = mask & ~correct
        for name, point in goals.items():
            before = ((oT[w].mean(0) - point)[1:] ** 2).sum(-1)
            after = ((eT[w].mean(0) - point)[1:] ** 2).sum(-1)
            distances[f'{split}:{name}'] = dict(
                pooled_after_over_before=float(np.sqrt(after.sum() / before.sum())),
                median_after_over_before=float(np.median(np.sqrt(after / before))),
                after_over_before_69=np.sqrt(after / before).round(5).tolist(),
            )

    cells = {}
    per_matrix = []
    for k in range(1, 70):
        C = oT[fit & correct][:, k, :]
        c0 = C.mean(0)
        w0 = oT[fit & ~correct][:, k, :].mean(0)
        g = c0 - w0
        Cc = C - c0
        rank = int(np.linalg.matrix_rank(Cc))
        U = np.linalg.svd(Cc, full_matrices=False)[2][:rank].T          # 1536 x rank
        g_d = U @ (U.T @ g); g_s = g - g_d
        Wc = oT[fit & ~correct][:, k, :] - w0
        V = np.linalg.svd(Wc, full_matrices=False)[2][:int(np.linalg.matrix_rank(Wc))].T
        row = dict(matrix=NAMES[k], rank=rank, gap_sq=float(g @ g),
                   gap_disagree_share=float(g_d @ g_d / (g @ g)),
                   gap_wrong_disagree_share=float(((V.T @ g) ** 2).sum() / (g @ g)),
                   wrong_spread_in_U=float(((Wc @ U) ** 2).sum() / (Wc ** 2).sum()),
                   U_V_overlap=float(((U.T @ V) ** 2).sum() / min(U.shape[1], V.shape[1])))
        for split, mask in (('unseen_half1', ~fit), ('fitted_half0', fit)):
            for grp, sel in (('wrong', mask & ~correct), ('right', mask & correct)):
                D = eT[sel][:, k, :].mean(0) - oT[sel][:, k, :].mean(0)
                DD = float(D @ D)
                in_U = float(((U.T @ D) ** 2).sum())
                e_s = float((D @ g_s) ** 2 / (g_s @ g_s))
                e_d = float((D @ g_d) ** 2 / (g_d @ g_d))
                row[f'{split}:{grp}'] = dict(
                    move_sq=DD,
                    progress=float(D @ g / (g @ g)),
                    progress_shared=float(D @ g_s / (g_s @ g_s)),
                    progress_disagree=float(D @ g_d / (g_d @ g_d)),
                    dot_shared=float(D @ g_s), dot_disagree=float(D @ g_d),
                    energy=dict(along_shared_gap=e_s, along_disagree_gap=e_d,
                                other_disagree=in_U - e_d, other=DD - in_U - e_s),
                )
        per_matrix.append(row)

    gs_sq = np.array([r['gap_sq'] * (1 - r['gap_disagree_share']) for r in per_matrix])
    gd_sq = np.array([r['gap_sq'] * r['gap_disagree_share'] for r in per_matrix])
    summary = dict(
        gap_disagree_share_pooled=float(gd_sq.sum() / (gs_sq.sum() + gd_sq.sum())),
        gap_disagree_share_median=float(np.median([r['gap_disagree_share'] for r in per_matrix])),
        rank_min=min(r['rank'] for r in per_matrix), rank_max=max(r['rank'] for r in per_matrix),
        control_gap_wrong_disagree_share_median=float(np.median([r['gap_wrong_disagree_share'] for r in per_matrix])),
        control_wrong_spread_in_U_median=float(np.median([r['wrong_spread_in_U'] for r in per_matrix])),
        control_U_V_overlap_median=float(np.median([r['U_V_overlap'] for r in per_matrix])),
    )
    for split in ('unseen_half1', 'fitted_half0'):
        for grp in ('wrong', 'right'):
            key = f'{split}:{grp}'
            cs = [r[key] for r in per_matrix]
            tot = sum(c['move_sq'] for c in cs)
            summary[key] = dict(
                progress_median=float(np.median([c['progress'] for c in cs])),
                progress_shared_median=float(np.median([c['progress_shared'] for c in cs])),
                progress_disagree_median=float(np.median([c['progress_disagree'] for c in cs])),
                progress_shared_pooled=float(sum(c['dot_shared'] for c in cs) / gs_sq.sum()),
                progress_disagree_pooled=float(sum(c['dot_disagree'] for c in cs) / gd_sq.sum()),
                energy_pooled={p: float(sum(c['energy'][p] for c in cs) / tot)
                               for p in ('along_shared_gap', 'along_disagree_gap', 'other_disagree', 'other')},
            )
    OUT.write_text(json.dumps(dict(
        format='shared-vs-disagreeing/1', run=str(RUN.relative_to(ROOT)),
        model_sha256=audit['model_sha256'], reference='Half-0 original-model right answers (15)',
        matrices='1..69 (0a left out: its turn target is zero)',
        summary=summary, distances=distances, per_matrix=per_matrix), indent=1))
    print(json.dumps(summary, indent=1))
    print(json.dumps({k: {m: v[m] for m in ('pooled_after_over_before', 'median_after_over_before')}
                      for k, v in distances.items()}, indent=1))


if __name__ == '__main__':
    main()
