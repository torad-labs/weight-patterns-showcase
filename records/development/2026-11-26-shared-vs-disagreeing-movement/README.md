# Shared and disagreeing directions in iter3's movement

November 26, 2026, CT. Marcos's point: right answers are not right in every piece, so approximating the right answers' computation also approximates the pieces some of them carry. This record measures, from computation only, how much of the gap iter3 approximates and how much of its movement lies in directions where the right answers disagree among themselves, the directions where such pieces would show (`journal/2026-11-26-approximation-not-correction.md`, Open).

`measure.py` reads the same per-answer turn means as the trace page (`../2026-11-24-trace-overlap-visuals/build_trace_lines.py`), reproduces the run's recorded before/after distances, and writes `result.json`. No token and no answer text is read. Right and wrong are the original model's two groups. Matrices 1 to 69; 0a is left out because the run's turn target there is zero.

## What is measured

At each matrix, the gap is g = c0 − w0, the Half-0 (trained-on) original right-answer mean minus the wrong-answer mean: the gap the method targets. The 15 Half-0 right answers differ from each other in 14 directions, the span of their deviations from c0. The part of the gap in those directions is the **disagreeing part**: there the right-answer mean is a mixture that depends on which right answers carry a piece. The rest of the gap is the **shared part**: the 15 right answers have it alike.

For each group's movement (edited mean turn minus original mean turn), the record gives:
- **Progress** along each part: the fraction of that part the movement covered.
- **Energy split** into four orthogonal pieces: along the shared part, along the disagreeing part, other directions where the right answers disagree, and everything else.

Pooled over matrices: progress is pooled as Σ⟨Δ, p⟩ / Σ‖p‖², and the energy split is a share of Σ‖Δ‖².

## Results

**The gap:** 44% of the gap's energy lies in directions where the trained-on right answers disagree. The per-matrix median is 49%, and the quartiles are 42% and 53%.

**Control: these are mostly directions every answer varies in.** All of this uses Half-0 only.
- 55% (median) of the gap lies in the 14 directions where the 15 Half-0 wrong answers differ from each other.
- The right answers' 14 directions hold 44% (median) of the wrong answers' own spread.
- The two sets of directions overlap 27% (mean squared cosine). Two unrelated sets of 14 directions in 1,536 dimensions would overlap about 14/1536 = 0.9%.

So most of the disagreeing directions are question-to-question variation that both groups have, not something particular to right answers.

**Movement of the wrong answers:**

| Questions | Progress, shared part | Progress, disagreeing part | Energy: shared / disagreeing / other disagreeing / other |
|---|---|---|---|
| Trained on (Half 0) | 51% | 26% | 49% / 11% / 13% / 27% |
| Never trained on (Half 1) | 63% | 68% | 34% / 32% / 12% / 23% |

Attention and feed-forward matrices show the same pattern. The medians of shared and disagreeing progress are:
- Attention: 0.54 and 0.28 on trained questions, 0.58 and 0.69 on unseen ones.
- Feed-forward: 0.48 and 0.21 on trained questions, 0.55 and 0.69 on unseen ones.

**Movement of the right answers was small.**
- On trained questions the progress was −0.01 along the shared part and +0.06 along the disagreeing part.
- On unseen questions it was +0.09 and +0.10.
- 56% to 66% of their movement energy lies off the gap, outside the disagreeing directions.

## What it means

- Nearly half of the gap iter3 approximates lies in directions where the right answers' average depends on which right answers are in the group. That is where Marcos's concern lives.
- On the questions it trained on, the edit went only half as far along that half of the gap as along the shared half. On questions it never trained on, it went equally far along both. So 32% of the unseen wrong answers' movement energy is along the disagreeing part.
- With 15 answers per group, this measurement cannot separate two cases: a wrong piece that some right answers carry, and right answers that differ because their questions differ. The control says most of the disagreeing directions are the second kind.
- A piece of wrong computation that every right answer carries is invisible here, because the right answers don't disagree on it.
- "Shared" here means only that these 15 right answers don't differ along it. With more right answers, more directions would show disagreement, so the shared part is an upper bound.
- The current objective (November 18, `round-2-method.json`) asks for the correct/wrong difference with within-correct variation discounted. iter3 scales the whole gap by one number per matrix (`io_influence_path.py`, `compute_stock_target`), so this 44% stays in its target.
