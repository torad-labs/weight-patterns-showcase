# iter3 against the original on identical tokens, November 27, 2026

Marcos looked at the trace page and said the retrained model's trace looked wrong. It was: the page read each model
on the words it generated itself, and the first attention matrix 0a, never edited, moved as much as the edited
matrices (`../2026-11-27-text-in-the-trace/README.md`). Here both models read the same tokens, each of the 60
answers' prompt plus the words the original model generated, so a matrix's turn can differ only through the weights.
Run: `studies/04-round-2-overlap/runs/io-influence-iter3-identical-tokens` (declaration, `result.json`,
`result-measure.json`). Script: `identical_tokens.py`. Independent review before any number was read:
`records/retrospectives/2026-11-27-independent-identical-tokens-review.md` (YES with required changes, applied).

## The controls held

- 0a: the largest difference between the two models over every position of all 60 answers is 0.0, for the turn and
  the log-gain. The reading now sees the weights and nothing else.
- The original model's reading of the 30 fitted answers is byte-identical to the one iter3's first pass fitted on
  (`io-influence-path-iter1/baseline`), all 140 files.

## What the weights did

Positions are on the trace page's axis for each matrix: 0 is the fitted half's original wrong-answer mean, 1 its
right-answer mean. Medians over the 69 edited matrices.

| | free generation (page) | identical tokens |
|---|---:|---:|
| unseen wrong answers' move | +0.626 | **+0.181** |
| fitted wrong answers' move | +0.372 | +0.170 |
| 0a, never edited | +0.630 / +0.248 | 0.000 |

- About 70% of the move the page showed on unseen answers came with the words the edited model generated.
- What remains is real and selective. Wrong answers move toward the right answers at every edited matrix, in both
  halves; per step they move 2.3 to 3.2 times more than the right answers; the prompt positions barely move
  (+0.003). On the unseen half it closes 21% of that half's own right/wrong separation.
- It is narrow: 16% of the per-step movement lies along the axis, and in the full turn the unseen wrong mean is
  still 0.84 of its original distance from the right mean.

## How much of it is the words

The axis itself is mostly words, even with the tokens fixed. Each answer's position at 0a is a reading of its words
alone. Holding it fixed:

- At the median matrix 81% (fitted half) and 62% (unseen half) of the right/wrong separation is what 0a's reading
  predicts. Wrong answers are longer; length alone explains about 41% (review, section 3).
- The move follows the words: answers whose words read more like the wrong group's move more, whatever their
  correctness.
- Beyond the words, wrong answers still move more than right answers with the same reading: +0.076 on the unseen
  half (permutation over all matrices at once, p = 0.0001) and +0.046 on the fitted half (p = 0.0011), 59% and 37%
  of the wrong-minus-right move. The fitted half reads back pass 1's own fit; the unseen half is the evidence.

The part of the gap beyond the words lies in layers 9 to 18 (more than 0.3 of the gap on both halves at 2a, 9a, 10f,
11a, 11f, 13a, 16a, 16f, 17a, 17f, 18a, 18f, 26a, 32a). The move beyond the words is largest at 15a, 17a, 18a, 17f,
20f, 26a, 27a and 21a. 0a is a shallow reading of the words, so "beyond the words" is an upper bound.

## What it changes

- Every io-influence number read in free generation (J_nat and the pass it selected, the fresh evaluations, the trace
  page) carries the words. A model is measured on identical tokens from here.
- The edits do move wrong computation toward right computation and that carries to unseen answers, but most of what
  they were trained toward is the wording and length of wrong answers. The next target to consider keeps only the part
  of the gap the words do not predict, on identical tokens.

The captures (33 GB, regenerable in 30 minutes) stay in the run folder while the next step uses them.

Reproduce: `PYTHONPATH=code/signal-trace uv run -q --with torch --with numpy --with mlflow-skinny==3.18.0 python
records/development/2026-11-27-identical-tokens/identical_tokens.py compare <run folder>`.
