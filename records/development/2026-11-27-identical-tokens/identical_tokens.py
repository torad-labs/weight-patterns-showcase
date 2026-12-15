"""iter3 against the original model on identical tokens, matrix by matrix, with 0a as the control.

    identical_tokens.py capture <run folder>   GPU: both models read every answer's own original tokens
    identical_tokens.py compare <run folder>   CPU: the comparison, written to <run>/result-measure.json

Why: the free-generation trace measure moves with the words an answer generates. 0a, never edited in iter3's lineage,
moved as much as the edited matrices (records/development/2026-11-27-text-in-the-trace). Here the original model and
iter3 (pass 4, the selected model) read the same tokens: each of the 60 answers' prompt plus the words the original
model generated for it. A matrix's turn then differs between the two models only through the weights, so 0a must not
move at all, and whatever moves at the edited matrices is the edit's doing.

Capture uses the runner's own same-mode reading (`io_influence_experiment.acquire_same_mode_baseline`, the reading
every iter3 pass fitted on): per matrix, the turn unit(out) - unit(in) and log-gain at every answer step, then every
prompt position. Each model reads Half 0 and Half 1 separately, exactly as the runner read Half 0, so the original's
Half-0 reading must reproduce io-influence-path-iter1/baseline byte for byte.

Compare reads only those captures. Zero answer text, zero token judgments: tokens only feed the models.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from pipeline.native_records.run_declaration import check_native_run, digest
from pipeline.observability.recorder import Recorder
from pipeline.overlap.sent_overlap import matrices
from pipeline.paths import ORIGINAL_MODEL, ROOT
from pipeline.weight_edit import io_influence_experiment as exp
from pipeline.weight_edit.ladder import TENSORS

ITER3 = ROOT / 'studies/04-round-2-overlap/runs/io-influence-path-iter3/model/io-influence-path-iter3.gguf'
ITER3_SHA = 'e9a158f5878030ef302d440f0df17eabb474a16a63a2fbf64baacb0cc5c21694'  # iter3 edit.json model_sha256 = pass 4
STOCK_HALF0 = ROOT / 'studies/04-round-2-overlap/runs/io-influence-path-iter1/baseline'
FREE_GENERATION = ROOT / 'records/development/2026-11-27-text-in-the-trace/result.json'
WIDTH = 1536
MODELS = ('original', 'iter3')
HALVES = ('half0', 'half1')


def capture(run: Path) -> None:
    declaration = check_native_run(run, run / 'declaration.json')
    if digest(ORIGINAL_MODEL) != declaration['model_sha256']:
        raise SystemExit('original model differs from the declaration')
    if digest(ITER3) != ITER3_SHA:
        raise SystemExit('iter3 model differs from its edit.json')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    members, index = exp.load_cohort()
    halves = dict(zip(HALVES, exp.split_halves(members)))
    tensors = json.loads(TENSORS.read_text())
    order = list(matrices(index['layers']))
    recorder = Recorder(run / 'observability' / 'events.jsonl', attributes=dict(
        project='weight-patterns', folder=run.name, operation='identical-token-comparison',
        declaration_sha256=digest(run / 'declaration.json'), original_model_sha256=declaration['model_sha256']))
    status = 'FINISHED'
    try:
        for name, path in (('original', ORIGINAL_MODEL), ('iter3', ITER3)):
            for half in HALVES:
                folder = run / name / half
                if (folder / 'index.json').exists():
                    continue  # a finished reading is kept; a stopped one needs its passes/<tag> folder removed (observe refuses it)
                print(f'{exp.now_ct()} reading {name} {half}', flush=True)
                exp.acquire_same_mode_baseline(run, halves[half], tensors, order, recorder,
                                               model_path=path, folder=folder, tag_prefix=f'{name}-{half}')
    except BaseException:
        status = 'FAILED'
        raise
    finally:
        recorder.close(status)
    print(f'{exp.now_ct()} capture complete', flush=True)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


PERMUTATIONS = 9999  # p-value resolution 1/(PERMUTATIONS + 1) = 1e-4; a precision, not a gate


def _wrong_coef(y, p0, wrong):
    """OLS coefficient of the wrong-answer indicator in y ~ 1 + p0 + wrong (y: [..., n])."""
    X = np.column_stack([np.ones_like(p0), p0])
    r = wrong - X @ np.linalg.lstsq(X, wrong, rcond=None)[0]  # the label with the word reading taken out
    return (y @ r) / (r @ r)


def _permuted_residuals(p0, wrong, rng):
    """Residuals of within-half permuted labels on [1, p0], one column per permutation."""
    X = np.column_stack([np.ones_like(p0), p0])
    L = np.stack([rng.permutation(wrong) for _ in range(PERMUTATIONS)], axis=1)
    R = L - X @ np.linalg.lstsq(X, L, rcond=None)[0]
    return R / (R * R).sum(0)


def compare(run: Path) -> dict:
    """Every position is on the trace page's axis for that matrix: g = Half-0 original right mean minus wrong mean
    of per-answer mean turns, 0 = Half-0 original wrong mean, 1 = Half-0 original right mean. Half 0 is the half
    pass 1 fitted on these same rows, so its numbers read back the fit; only Half 1 bears on carrying over."""
    members, index = exp.load_cohort()
    halves = dict(zip(HALVES, exp.split_halves(members)))
    order = list(matrices(index['layers']))
    meta = {}
    for half, mem in halves.items():
        steps = np.array([m['steps'] for m in mem])
        meta[half] = dict(steps=steps, total=int(steps.sum()), rows=int(steps.sum() + sum(m['question'] for m in mem)),
                          ans=np.repeat(np.arange(len(mem)), steps), right=np.array([m['correct'] for m in mem]))

    def read(name, half, what, layer, kind):
        a = np.fromfile(run / name / half / f'{what}-{kind}-{layer}.f32', dtype='<f4')
        a = a.reshape(-1, WIDTH) if what == 'turn' else a
        if a.shape[0] != meta[half]['rows']:
            raise SystemExit(f'{name} {half} {what}-{kind}-{layer}: rows {a.shape[0]} != {meta[half]["rows"]}')
        return a

    def means(x, half):  # per-answer mean over its answer steps (float64), as the runner's target takes them
        m = meta[half]
        out = np.zeros((len(m['steps']),) + x.shape[1:])
        np.add.at(out, m['ans'], x[:m['total']].astype('f8'))
        return out / m['steps'].reshape((-1,) + (1,) * (x.ndim - 1))

    # Control 2: the original's Half-0 reading against io-influence-path-iter1/baseline (pass 1's fitting rows).
    reproduce = {}
    for f in sorted(STOCK_HALF0.glob('*.f32')):
        mine = run / 'original' / 'half0' / f.name
        a, b = np.fromfile(f, dtype='<f4'), np.fromfile(mine, dtype='<f4') if mine.exists() else None
        reproduce[f.name] = dict(identical=bool(b is not None and _sha(f) == _sha(mine)),
                                 max_abs_diff=None if b is None or a.shape != b.shape else float(np.abs(a - b).max()))

    rng = np.random.default_rng(0)
    rows, moves, word_pos = [], {h: [] for h in HALVES}, {}
    for position, layer, kind in order:
        rec = dict(position=position, matrix=f'{layer}{kind[0]}')
        o = {h: read('original', h, 'turn', layer, kind) for h in HALVES}
        e = {h: read('iter3', h, 'turn', layer, kind) for h in HALVES}
        og = {h: read('original', h, 'gain', layer, kind) for h in HALVES}
        eg = {h: read('iter3', h, 'gain', layer, kind) for h in HALVES}
        # Control 1: the largest difference anywhere, answer steps and prompt positions.
        rec['max_abs_turn_diff'] = float(max(np.abs(e[h] - o[h]).max() for h in HALVES))
        rec['max_abs_gain_diff'] = float(max(np.abs(eg[h] - og[h]).max() for h in HALVES))
        mo = {h: means(o[h], h) for h in HALVES}
        me = {h: means(e[h], h) for h in HALVES}
        mog = {h: means(og[h], h) for h in HALVES}
        meg = {h: means(eg[h], h) for h in HALVES}
        r0 = meta['half0']['right']
        w_bar = mo['half0'][~r0].mean(0)
        g = mo['half0'][r0].mean(0) - w_bar
        gg = float(g @ g)
        gr, gw = mog['half0'][r0], mog['half0'][~r0]
        gl = float(gr.mean() - gw.mean())
        rec['gap_norm'] = gg ** 0.5
        rec['gain_gap'] = gl
        rec['gain_gap_over_chance'] = gl ** 2 / float(gr.var(ddof=1) / len(gr) + gw.var(ddof=1) / len(gw))
        for h in HALVES:
            m, right = meta[h], meta[h]['right']
            wrong = (~right).astype('f8')
            pos_o = (mo[h] - w_bar) @ g / gg
            pos_e = (me[h] - w_bar) @ g / gg
            a = pos_e - pos_o  # each answer's move along the axis, same tokens
            if position == 0:
                word_pos[h] = pos_o.copy()  # 0a reads the words only, and C1 makes it the same in both models
            p0 = word_pos[h]
            moves[h].append(a)
            sep = float(pos_o[right].mean() - pos_o[~right].mean())  # this half's own original separation along g
            d = e[h][:m['total']].astype('f8') - o[h][:m['total']].astype('f8')
            dq = e[h][m['total']:].astype('f8') - o[h][m['total']:].astype('f8')
            ref = o[h][:m['total']].astype('f8')
            along_step = d @ g / gg ** 0.5
            hr = dict(
                original_wrong_position=float(pos_o[~right].mean()), original_right_position=float(pos_o[right].mean()),
                original_separation=sep,
                gap_share_beyond_words=float(_wrong_coef(pos_o, p0, wrong) / (-sep)) if position else None,
                prompt_move_along=float((dq @ g / gg).mean()),
                prompt_rms_move_over_turn=float(np.sqrt((dq ** 2).sum(1).mean() / (o[h][m['total']:].astype('f8') ** 2).sum(1).mean())),
            )
            for grp, sel in (('wrong', ~right), ('right', right)):
                st = np.isin(m['ans'], np.flatnonzero(sel))
                per_answer_toward = [float((along_step[m['ans'] == i] > 0).mean()) for i in np.flatnonzero(sel)]
                hr[grp] = dict(
                    along=float(a[sel].mean()),
                    gain_move=float((meg[h][sel] - mog[h][sel]).mean()),
                    mean_move_over_gap=float(np.linalg.norm((me[h][sel] - mo[h][sel]).mean(0)) / gg ** 0.5),
                    step_rms_move_over_turn=float(np.sqrt((d[st] ** 2).sum(1).mean() / (ref[st] ** 2).sum(1).mean())),
                    step_share_toward=float((along_step[st] > 0).mean()),
                    answer_share_toward=float(np.mean(per_answer_toward)),
                    step_energy_along=float((along_step[st] ** 2).sum() / max((d[st] ** 2).sum(), 1e-300)),
                )
            hr['wrong_minus_right_along'] = hr['wrong']['along'] - hr['right']['along']
            hr['closure_of_own_separation'] = hr['wrong_minus_right_along'] / sep        # 1 - edited separation / original
            hr['wrong_along_over_own_separation'] = hr['wrong']['along'] / sep
            hr['wrong_extra_move_at_fixed_words'] = float(_wrong_coef(a, p0, wrong)) if position else None
            hr['move_per_word_position'] = (float(np.linalg.lstsq(np.column_stack([np.ones_like(p0), p0, wrong]), a, rcond=None)[0][1])
                                            if position else None)
            wo, we, co = mo[h][~right].mean(0), me[h][~right].mean(0), mo[h][right].mean(0)
            own = co - wo
            hr['wrong']['remaining_own_gap'] = float(np.linalg.norm(co - we) / np.linalg.norm(own))
            hr['wrong']['along_own_gap'] = float((we - wo) @ own / (own @ own))
            rec[h] = hr
        rows.append(rec)
        print(rec['matrix'], rec['max_abs_turn_diff'], round(rec['half0']['wrong']['along'], 4), round(rec['half1']['wrong']['along'], 4),
              rec['half1']['wrong_extra_move_at_fixed_words'], flush=True)

    def stat(vals):
        vals = [v for v in vals if v is not None]
        return dict(median=float(np.median(vals)), q1=float(np.percentile(vals, 25)), q3=float(np.percentile(vals, 75)), matrices=len(vals))

    edited = rows[1:]
    gain_ok = [r for r in edited if r['gain_gap_over_chance'] > 2]  # the runner's own gate for a gain target
    summary, tests = {}, {}
    for h in HALVES:
        s = {k: stat([r[h][k] for r in edited]) for k in (
            'original_separation', 'gap_share_beyond_words', 'prompt_move_along', 'prompt_rms_move_over_turn', 'wrong_minus_right_along',
            'closure_of_own_separation', 'wrong_along_over_own_separation', 'wrong_extra_move_at_fixed_words', 'move_per_word_position')}
        for grp in ('wrong', 'right'):
            for k in ('along', 'mean_move_over_gap', 'step_rms_move_over_turn', 'step_share_toward', 'answer_share_toward', 'step_energy_along'):
                s[f'{grp}:{k}'] = stat([r[h][grp][k] for r in edited])
            s[f'{grp}:gain_along_where_gap_over_2x_chance'] = stat([r[h][grp]['gain_move'] / r['gain_gap'] for r in gain_ok])
        s['wrong:remaining_own_gap'] = stat([r[h]['wrong']['remaining_own_gap'] for r in edited])
        s['wrong:along_own_gap'] = stat([r[h]['wrong']['along_own_gap'] for r in edited])
        summary[h] = s
        # Joint permutation over matrices 1-69: one label permutation applied to every matrix at once.
        right = meta[h]['right']
        wrong = (~right).astype('f8')
        A = np.stack(moves[h][1:])  # [69, n]
        X = np.column_stack([np.ones_like(word_pos[h]), word_pos[h]])
        r = wrong - X @ np.linalg.lstsq(X, wrong, rcond=None)[0]
        observed = A @ r / (r @ r)
        null = A @ _permuted_residuals(word_pos[h], wrong, rng)  # [69, P]
        tests[h] = dict(
            statistic='median over matrices 1-69 of the wrong-answer coefficient in move ~ 1 + 0a position + wrong',
            observed=float(np.median(observed)),
            p_greater=float(((np.median(null, 0) >= np.median(observed)).sum() + 1) / (PERMUTATIONS + 1)),
            p_two_sided=float(((np.abs(np.median(null, 0)) >= abs(np.median(observed))).sum() + 1) / (PERMUTATIONS + 1)),
            permutations=PERMUTATIONS)
    doc = dict(
        format='identical-token-comparison/2',
        models=dict(original=str(ORIGINAL_MODEL.relative_to(ROOT)), iter3=str(ITER3.relative_to(ROOT)), iter3_sha256=ITER3_SHA),
        environment=dict(torch=torch.__version__, cuda=torch.version.cuda),
        reading_notes=[
            'Half 0 is the half pass 1 fitted on these rows: its numbers read the installed fit back; only Half 1 bears on carrying over.',
            'iter3 passes 2-4 fitted on the model reading its own regenerated words, so the original Half-0 reading is pass 1\'s fitting reading only.',
            'Positions use the Half-0 axis; Half 1\'s own original separation along it is reported, and *_over_own_separation divides by it.',
            'free_generation_for_comparison is on the natural-capture axis (wide-overlap/exported); this run\'s axis comes from the same-mode reading.',
            '0a position is a shallow linear reading of the words, so gap_share_beyond_words is an upper bound on what lies beyond them.',
            'step_energy_along for a direction chosen at random is 1/1536.'],
        isotropic_step_energy=1 / WIDTH,
        control_0a=dict(max_abs_turn_diff=rows[0]['max_abs_turn_diff'], max_abs_gain_diff=rows[0]['max_abs_gain_diff']),
        control_half0_reproduces_iter1_baseline=dict(files=len(reproduce), identical=sum(v['identical'] for v in reproduce.values()),
                                                     differing={k: v for k, v in reproduce.items() if not v['identical']}),
        free_generation_for_comparison=json.loads(FREE_GENERATION.read_text()),
        gain_matrices_over_2x_chance=[r['matrix'] for r in gain_ok],
        word_conditioned_test=tests,
        summary_matrices_1_69=summary,
        per_matrix=rows,
    )
    (run / 'result-measure.json').write_text(json.dumps(doc, indent=1))
    return doc


if __name__ == '__main__':
    command, folder = sys.argv[1], Path(sys.argv[2]).resolve()
    if command == 'capture':
        capture(folder)
    elif command == 'compare':
        out = compare(folder)
        print(json.dumps({k: out[k] for k in ('control_0a', 'control_half0_reproduces_iter1_baseline', 'word_conditioned_test')}, indent=1))
        print(json.dumps(out['summary_matrices_1_69'], indent=1))
    else:
        raise SystemExit(__doc__)
