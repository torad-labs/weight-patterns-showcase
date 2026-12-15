"""Read-only diagnosis of the NARROW_COHORT simulator fixture in 8186727c8. No native data."""
import ast
import json
import platform
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from pipeline.weight_edit import trace_simulator as ts

core = ts.core
source = Path(ts.__file__).with_name('test_trace_simulator.py')
decl = next(x for x in ast.parse(source.read_text()).body if isinstance(x, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == 'NARROW_COHORT' for t in x.targets))
fixture = {kw.arg: ast.literal_eval(kw.value) for kw in decl.value.keywords}
torch.set_num_threads(4)  # the published CPU measurement
sim = ts.make_simulation(**fixture)
stock = ts.forward(sim.stock_weights, sim.gains, sim.cohort.r0)
loc, _ = ts.localize(sim, stock)
solves = []
solve = core.solve_matrix_bf16


def observe(*args, **kwargs):
    # Retain the two fitted proposals only for replaying an otherwise admissible
    # ridge. The tap forwards unchanged inputs and outputs and is never installed
    # in production. The frozen solver doesn't retain these arrays in its record.
    tried = None
    refine = core.refine_io

    def tap(*a, **kw):
        nonlocal tried
        caller = sys._getframe(1)
        if tried is None and caller.f_code.co_name == 'eval_k':
            tried = caller.f_locals['tried']
        return refine(*a, **kw)

    with patch.object(core, 'refine_io', tap):
        realized, written, rec = solve(*args, **kwargs)
    candidates = rec.get('candidates', [])
    admissible = [c for c in candidates if not c['unchanged'] and
                  c['held_total_ratio'] < 1 and c['held_plain_ratio'] < 1]
    alternate = None
    if rec['selected'] == 'no_change_held_out_not_improved' and admissible:
        c = min(admissible, key=lambda item: item['held_total_ratio'])
        folds, full, w, g = args
        m = core.MergeIO(full['y0'], full['h'], g)
        changes = tried[c['ridge_exp']]['changes']
        warm = (changes[0] + changes[1]) * 0.5
        update, _ = refine(full, g, c['ridge'], core.build_preconditioner(full, m),
                           start=warm.to(w.device), zero_state=core._build_zero_state(full, m), w=w)
        new_w = core.rounded_bf16_exact(w + update)
        after = core.eval_detailed(full, core.MergeIO(full['x'] @ new_w, full['h'], g))['data_loss']
        changed = int(torch.count_nonzero(new_w != w))
        alternate = dict(ridge_exp=c['ridge_exp'], held_rounded=c['held_total_ratio'],
                         held_plain=c['held_plain_ratio'], held_rounding=c['held_rounding'],
                         full_before=rec['full_before']['data_loss'], full_after=after,
                         changed_values=changed, passes_full_gate=bool(changed and after < rec['full_before']['data_loss']))
        idx = len(solves) % len(sim.names)
        weights = list(sim.weights)
        weights[idx] = new_w
        am = measure(weights, sim.cohort.r0)
        alternate.update(whole_distance=am['distance'], reached=am['reached'], preserved=am['preservation'])
    changed = [c for c in candidates if not c['unchanged']]
    solves.append(dict(block=sim.names[len(solves) % len(sim.names)], selected=rec['selected'],
                       changed_values=rec.get('changed_values', 0), searched=len(candidates),
                       changed_fold_proposals=len(changed),
                       rounded_improves=sum(c['held_total_ratio'] < 1 for c in changed),
                       plain_improves=sum(c['held_plain_ratio'] < 1 for c in changed),
                       both_improve=sum(c['held_total_ratio'] < 1 and c['held_plain_ratio'] < 1 for c in changed),
                       best_changed_rounded=min((c['held_total_ratio'] for c in changed), default=None),
                       best_changed_plain=min((c['held_plain_ratio'] for c in changed), default=None),
                       selected_held_rounded=rec.get('held_total_ratio'), selected_held_plain=rec.get('held_plain_ratio'),
                       selected_ridge_exp=rec.get('ridge_exp'), alternate_admissible=alternate,
                       full_before=rec['full_before']['data_loss'], full_after=rec['full_after']['data_loss']))
    return realized, written, rec


def measure(weights, incoming):
    current = ts.forward(weights, sim.gains, incoming)
    blocks, summary = ts.measure_revision(sim, stock, current, loc)
    records = []
    for b, block in enumerate(blocks[1:], start=1):
        wrong = block['wrong_answer_resolution']
        ratios = [np.asarray(x['remaining_rms']) / x['clean_loo_rms'] for x in wrong if x['active_steps']]
        turn_required = block['initial_group_gap_over_correct_resolution_turn'] > 2
        gain_required = block['initial_group_gap_over_correct_resolution_gain'] > 2
        # Independent necessary condition: turn = out_unit - in_unit. A possible out_unit
        # cannot have norm greater than one, even at the implementation's clamp.
        h = current[b]['h'].double().numpy()
        in_unit = h / np.linalg.norm(h, axis=1, keepdims=True)
        t_ref = stock[b]['turn'].double().numpy()[loc['donor_global_rows']].mean(axis=1)
        unit_floor = np.maximum(np.linalg.norm(in_unit[:len(t_ref)] + t_ref, axis=1) - 1, 0)
        floor_ratios = []
        for row in wrong:
            if row['active_steps']:
                i, j = loc['offsets'][row['answer_index']]
                g = np.asarray(loc['gamma'][i:j], dtype=np.float64)
                floor_ratios.append(float(np.sqrt(np.average(unit_floor[i:j] ** 2, weights=g)) / row['clean_loo_rms'][0]))
        records.append(dict(block=sim.names[b], turn_required=turn_required, gain_required=gain_required,
                            resolved=sum(x['resolved'] for x in wrong), supported=len(ratios),
                            turn_outside=sum(bool(x[0] > 1) for x in ratios),
                            gain_outside=sum(bool(x[1] > 1) for x in ratios),
                            largest_rms_over_clean=np.max(ratios, axis=0).tolist(),
                            turn_lower_bound_outside=sum(x > 1 for x in floor_ratios),
                            largest_turn_lower_bound_over_clean=max(floor_ratios),
                            clean_preserved=sum(x['preserved'] for x in block['correct_answer_preservation'])))
    return dict(distance=summary['mean_distance_to_correct_answer_trace'],
                reached=summary['wrong_trace_reached_correct_trace_resolution'],
                preservation=summary['protected_traces_preserved'], blocks=records)


with patch.object(core, 'solve_matrix_bf16', side_effect=observe):
    out = ts.run_revisions(sim)

# Intervention on inputs only, never read by the fit. Keep weights, draws,
# original stock localization, donors and radii fixed.
no_feature = ts.make_simulation(**fixture, fault_feature=0.)
assert all(torch.equal(a, b) for a, b in zip(sim.stock_weights, no_feature.stock_weights))
assert all(torch.equal(a, b) for a, b in zip(sim.spotless, no_feature.spotless))
clean = torch.from_numpy(sim.cohort.correct[sim.cohort.answer_of])
assert torch.equal(sim.cohort.r0[clean], no_feature.cohort.r0[clean])

# A feasibility witness, not a training rule. Try a single adjacent BF16 value
# in the last (worst turn-error) matrix; keep the same candidate on both folds.
# No other block or input changes. Searching fitting rows proves existence only.
if '--one-ulp' in sys.argv:
    live = ts.forward(sim.weights, sim.gains, sim.cohort.r0)
    _, fold_loc = ts.localize(sim, stock)
    b = len(sim.weights) - 1
    folds, full = ts.block_problems(sim, b, live, stock, loc, fold_loc)
    w, g = sim.weights[b], sim.gains[b]
    def loss(p, v):
        return core.eval_detailed(p, core.MergeIO(p['x'] @ v, p['h'], g))['data_loss']
    probs = folds + [full]
    base = np.array([loss(p, w) for p in probs])
    base_d = out['revisions'][-1]['summary']['mean_distance_to_correct_answer_trace']
    acceptable = []
    for sign in (-1., 1.):
        bf = w.to(torch.bfloat16)
        adjacent = torch.nextafter(bf, torch.full_like(bf, sign * float('inf'))).float()
        for i in range(w.numel()):
            new = w.clone()
            new.view(-1)[i] = adjacent.view(-1)[i]
            ls = np.array([loss(p, new) for p in probs])
            if np.all(ls < base):
                acceptable.append((max(ls / base), i, new.view(-1)[i].item(), ls.tolist()))
    witness = None
    for _, i, value, ls in sorted(acceptable):
        new = w.clone()
        new.view(-1)[i] = value
        weights = list(sim.weights)
        weights[b] = new
        m = measure(weights, sim.cohort.r0)
        if m['distance'] < base_d:
            witness = dict(row=i // w.shape[1], col=i % w.shape[1], before_value=w.view(-1)[i].item(),
                           after_value=value, losses_after=ls, distance_after=m['distance'],
                           reached=m['reached'], preservation=m['preservation'])
            break
    print(json.dumps(dict(source_commit='8186727c8', arch=platform.machine(), block=sim.names[b],
                          base_distance=base_d, losses_before=base.tolist(), neighbors_checked=2*w.numel(),
                          lower_on_both_folds_and_full=len(acceptable), witness=witness,
                          skipped_candidates=[s for s in solves[-len(sim.names):] if s['alternate_admissible']]),
                     indent=2, allow_nan=False))
    sys.exit(0)

print(json.dumps(dict(source_commit='8186727c8', python=sys.version.split()[0], arch=platform.machine(),
                      torch=str(torch.__version__), numpy=np.__version__, fixture=fixture,
                      initial_distance=out['initial_distance_to_correct_answer_trace'],
                      revisions=[dict(distance=r['summary']['mean_distance_to_correct_answer_trace'],
                                      matrices_written=r['matrices_written'], changed_values=r['changed_values'],
                                      stop=r['stop_signal']['stop_reason'],
                                      solves=solves[k*len(sim.names):(k+1)*len(sim.names)])
                                 for k, r in enumerate(out['revisions'])],
                      learned=measure(sim.weights, sim.cohort.r0),
                      planted_defect_removed=measure(sim.spotless, sim.cohort.r0),
                      planted_defect_and_input_feature_removed=measure(sim.spotless, no_feature.cohort.r0)),
                 indent=2, allow_nan=False))
