"""Numbers for `io-influence-path-shared-gap`, derived from the original model's Half-0 traces.

The run is iter3's construction (`io-influence-path/4`) with one change, `correct_variation_discount`:
at every matrix the target's gap keeps, along each direction in which the Half-0 right answers differ,
only the share of their displacement from the wrong mean that they all share
(`io_influence_path.discount_correct_variation`). Two declared numbers depend on the target and are
derived here again; the rest are iter3's, independent of it.

  stay_ceiling  J_nat(Stock) under the discounted goal: Stock's stay terms are zero, so it is
                diff_T(0) + diff_L(0), computed by the runner's own functions from the same natural
                Half-0 traces (`wide-overlap/exported`). The undiscounted value must reproduce iter1's
                recorded 4.050020, which checks that the inputs and functions are the ones the runs used.
  max_passes    iter3's formula ceil(log(sqrt(median_k C_T/G_T)) / log(1 - eta * c_closed)) with G_T the
                squared norm of the discounted gap at each matrix (k = 1..69), from the Stock same-mode
                Half-0 baseline (`io-influence-path-iter1/baseline`, the one iter3 resumed on), eta and
                c_closed exactly as iter3 measured them from `io-influence-path-pass2`.

Zero tokens and zero answer text: only the original groups' computation. Writes derived-parameters.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from pipeline.paths import ROOT
from pipeline.weight_edit import io_influence_experiment as exp
from pipeline.weight_edit import io_influence_path as core
from pipeline.overlap.sent_overlap import matrices

HERE = Path(__file__).resolve().parent
RUNS = ROOT / 'studies/04-round-2-overlap/runs'
BASELINE = RUNS / 'io-influence-path-iter1/baseline'
PASS2 = RUNS / 'io-influence-path-pass2/edit.json'
ITER1_EDIT = RUNS / 'io-influence-path-iter1/edit.json'
ETA = 0.297071129707113  # iter3's step_scale, measured from io-influence-path-pass2 (its declaration)


def main() -> None:
    members, index = exp.load_cohort()
    fit, _ = exp.split_halves(members)
    correct = np.array([m['correct'] for m in fit], dtype=bool)

    # stay_ceiling: J_nat(Stock) on natural Half-0 traces, with and without the discount.
    nat_T, nat_L, _ = exp.collect_io_for_members(exp.WIDE / 'exported', fit)
    out = {}
    for flag in (False, True):
        ref = core.compute_half0_j_nat_reference(nat_T, nat_L, correct, exclude_first_merge_turn=True,
                                                 single_answer_variance=True, correct_variation_discount=flag)
        out[flag] = core.evaluate_half0_j_nat(ref, nat_T, nat_L)
    recorded = json.loads(ITER1_EDIT.read_text())['stock_j_nat']
    if abs(out[False]['j_nat'] - recorded) > 1e-4:
        raise SystemExit(f'undiscounted J_nat(Stock) {out[False]["j_nat"]} does not reproduce iter1 {recorded}')

    # max_passes: per-matrix C_T and discounted G_T on the same-mode Stock baseline.
    steps = [m['steps'] for m in fit]
    total = sum(steps)
    ans = np.repeat(np.arange(len(fit)), steps)
    rows = []
    for position, layer, kind in matrices(index['layers']):
        t = torch.from_numpy(np.fromfile(BASELINE / f'turn-{kind}-{layer}.f32', dtype='<f4').reshape(-1, 1536)[:total].copy())
        g = torch.from_numpy(np.fromfile(BASELINE / f'gain-{kind}-{layer}.f32', dtype='<f4')[:total].copy())
        tgt, _, _ = core.compute_stock_target(position, layer, kind, t, g, ans, correct,
                                              exclude_first_merge_turn=True, correct_variation_discount=True)
        G = tgt.gc_turn * tgt.chance_turn
        rows.append(dict(position=position, matrix=f'{layer}{kind[0]}', C_T=tgt.chance_turn, G_T=G,
                         G_T_kept=G * tgt.turn_kept_share, turn_kept_share=tgt.turn_kept_share,
                         turn_disagree_share=tgt.turn_disagree_share, gain_kept_share=tgt.gain_kept_share,
                         sigma_turn=tgt.sigma_turn))
    sel = [r for r in rows if r['position'] >= 1]
    ratio_whole = float(np.median([r['C_T'] / r['G_T'] for r in sel]))
    ratio_kept = float(np.median([r['C_T'] / r['G_T_kept'] for r in sel]))
    p2 = json.loads(PASS2.read_text())['matrices']
    c_closed = float(np.median([m['held_turn_closed_pct'] / 100.0 for m in p2 if m['position'] >= 1]))
    passes_whole = math.log(math.sqrt(ratio_whole)) / math.log(1.0 - ETA * c_closed)
    passes_kept = math.log(math.sqrt(ratio_kept)) / math.log(1.0 - ETA * c_closed)

    doc = dict(
        format='derived-parameters/1',
        inputs=dict(natural=str((exp.WIDE / 'exported').relative_to(ROOT)), baseline=str(BASELINE.relative_to(ROOT)),
                    pass2=str(PASS2.relative_to(ROOT)), iter1_edit=str(ITER1_EDIT.relative_to(ROOT))),
        stay_ceiling=dict(value=round(out[True]['j_nat'], 6), diff_T=out[True]['diff_T'], diff_L=out[True]['diff_L'],
                          stay_T=out[True]['stay_T'], stay_L=out[True]['stay_L'],
                          undiscounted_check=dict(value=out[False]['j_nat'], iter1_recorded=recorded)),
        max_passes=dict(value=int(math.ceil(passes_kept)), unrounded=passes_kept,
                        median_C_over_G_kept=ratio_kept, median_C_over_G_whole=ratio_whole,
                        c_closed=c_closed, eta=ETA,
                        undiscounted_check=dict(unrounded=passes_whole, value=int(math.ceil(passes_whole)))),
        target=dict(median_turn_kept_share=float(np.median([r['turn_kept_share'] for r in sel])),
                    median_turn_disagree_share=float(np.median([r['turn_disagree_share'] for r in sel])),
                    median_gain_kept_share=float(np.median([r['gain_kept_share'] for r in rows]))),
        per_matrix=rows,
    )
    (HERE / 'derived-parameters.json').write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: v for k, v in doc.items() if k != 'per_matrix'}, indent=1))


if __name__ == '__main__':
    main()
