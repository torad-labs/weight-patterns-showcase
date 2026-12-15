"""Per-matrix trace lines for the iter3 viewer: original wrong, original correct, retrained.

Reads the same recordings the fresh evaluation read (`wide-overlap/exported` for the
original model, `io-influence-path-iter3/own-traces` for the retrained Pass-4 model),
averages each answer's per-step turn T_k and log-gain L_k over its generated steps
exactly as `collect_io_for_members` does, and writes `trace-lines.json`.

Two literal trace values per weight matrix (35 layers x attention/feed-forward = 70):
  gain L_k   = mean over steps of log(||out|| / ||in||): how much the matrix grows the signal.
  turn T_k   = mean over steps of unit(out) - unit(in) (1536 numbers), shown as its
               position on the Half-0 original wrong->correct axis:
               pos = <T - w0, c0 - w0> / ||c0 - w0||^2  (0 = wrong answers, 1 = correct answers),
               plus its distance off that axis.
The axis is the evaluation's own fixed reference (Half-0 original-model means).
Nothing here reads tokens or answer text. Each answer's group (right or wrong) is the
original model's group, the one sorting the method uses; the run's text-based outcome
audit is not read.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / 'studies/04-round-2-overlap'
RUN = STUDY / 'runs/io-influence-path-iter3'
STOCK = STUDY / 'runs/wide-overlap/exported'
EDIT = RUN / 'own-traces'
OUT = Path(__file__).resolve().parent / 'trace-lines.json'
M70 = [3 * L + o for L in range(35) for o in (0, 1)]
NAMES = [f'{L}{"a" if o == 0 else "f"}' for L in range(35) for o in (0, 1)]


def answer_means(d: Path) -> tuple[np.ndarray, np.ndarray]:
    T = np.load(d / 'turns.npy', mmap_mode='r')
    mT = np.asarray(T[:, M70, :], dtype=np.float64).mean(0)
    nm = np.load(d / 'norms.npy')[:, M70, :]
    mL = np.log(np.maximum(nm[:, :, 1], 1e-12) / np.maximum(nm[:, :, 0], 1e-12)).mean(0)
    return mT, mL


def main() -> None:
    audit = json.loads((RUN / 'fresh-evaluation.json').read_text())
    comp = audit['computational_trace']
    rows = comp['answers']
    ids = [r['id'] for r in rows]
    n = len(ids)
    oT = np.zeros((n, 70, 1536)); oL = np.zeros((n, 70))
    eT = np.zeros((n, 70, 1536)); eL = np.zeros((n, 70))
    for i, q in enumerate(ids):
        oT[i], oL[i] = answer_means(STOCK / q)
        eT[i], eL[i] = answer_means(EDIT / q)
        print(i + 1, q, flush=True)

    correct = np.array([r['originally_correct'] for r in rows])
    fit = np.array([r['split'] == 'fitted_half0' for r in rows])
    c0, w0 = oT[fit & correct].mean(0), oT[fit & ~correct].mean(0)
    gap = c0 - w0
    gsq = (gap ** 2).sum(-1)

    def pos(T: np.ndarray) -> np.ndarray:
        return ((T - w0) * gap).sum(-1) / gsq

    def off(T: np.ndarray) -> np.ndarray:
        p = pos(T)[..., None]
        return np.sqrt(((T - w0 - p * gap) ** 2).sum(-1)) / np.sqrt(gsq)

    # Check: reproduce the evaluation's own before/after numbers from these means.
    for split, mask in (('unseen_half1', ~fit), ('fitted_half0', fit)):
        w = mask & ~correct
        before = np.sqrt(((oT[w].mean(0) - c0) ** 2).sum(-1))
        after = np.sqrt(((eT[w].mean(0) - c0) ** 2).sum(-1))
        ref = comp[split]
        db = np.abs(before - np.array(ref['before_rms_70'])).max()
        da = np.abs(after - np.array(ref['after_rms_70'])).max()
        print(f'{split}: max |before - recorded| = {db:.2e}, max |after - recorded| = {da:.2e}')
        if db > 1e-4 or da > 1e-4:
            raise SystemExit('recomputed means differ from the recorded evaluation')

    def r(a: np.ndarray, k: int = 5) -> list:
        return np.round(a, k).tolist()

    answers = []
    for i, row in enumerate(rows):
        answers.append(dict(
            id=row['id'], split=row['split'], originally_correct=bool(row['originally_correct']),
            gain_orig=r(oL[i]), gain_edit=r(eL[i]),
            pos_orig=r(pos(oT[i]), 4), pos_edit=r(pos(eT[i]), 4),
            off_orig=r(off(oT[i]), 4), off_edit=r(off(eT[i]), 4),
        ))

    groups = {}
    for split, mask in (('unseen_half1', ~fit), ('fitted_half0', fit)):
        for label, sel, arrT, arrL in (
            ('orig_wrong', mask & ~correct, oT, oL), ('orig_correct', mask & correct, oT, oL),
            ('edit_wrong', mask & ~correct, eT, eL), ('edit_correct', mask & correct, eT, eL),
        ):
            gT = arrT[sel].mean(0)
            groups[f'{split}:{label}'] = dict(
                n=int(sel.sum()), gain=r(arrL[sel].mean(0)), gain_sd=r(arrL[sel].std(0, ddof=1)),
                pos=r(pos(gT), 4), off=r(off(gT), 4),
            )
    OUT.write_text(json.dumps(dict(
        format='trace-lines/1', run=str(RUN.relative_to(ROOT)), model_sha256=audit['model_sha256'],
        matrices=NAMES, reference='Half-0 original-model wrong (0) and correct (1) means',
        groups=groups, answers=answers,
    )))
    print('wrote', OUT)


if __name__ == '__main__':
    main()
