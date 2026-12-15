# independent review: iter3 against the original on identical tokens, November 27, 2026 (about 3:10 AM CT)

**Verdict: YES with required changes.** `compare()` computes what the declaration says. I found no indexing,
dtype or sign bug, and both controls are the right ones. But the axis `g` that every "along" number is projected
onto is still mostly the answers' words and length, even in this same-mode reading. Holding the tokens fixed
makes the *move* the weights' doing. It does not make the *direction* a computation direction. Before anyone
says "the weights moved the wrong answers' computation toward the right answers'", the comparison needs the four
additions under Required changes. None of them needs a new capture.

Reviewed (sha256):
- `records/development/2026-11-27-identical-tokens/identical_tokens.py` `cc5a1063…a599d` (matches the declaration)
- `studies/04-round-2-overlap/runs/io-influence-iter3-identical-tokens/declaration.json`
- `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py` `c3b334f4…fec598` (matches)
- `code/signal-trace/pipeline/weight_edit/ladder.py` `99a28aeb…7079e` (matches)
- `code/signal-trace/pipeline/weight_edit/io_influence_path.py` `041d77ac…ceabc` (not bound by the declaration; see L4)
- `records/development/2026-11-27-text-in-the-trace/{README.md,check.py,result.json}`

I did not touch the running capture. The one thing I read in its folder was
`passes/original-half0-0/execution.json`, read-only, to compare the card and the binary with iter1's. Every
number below comes from iter1's Half-0 baseline (`io-influence-path-iter1/baseline`), which is the original
model's same-mode reading that C2 requires this run to reproduce byte for byte. That makes it the same `g` that
`compare()` will compute for Half 0. The script that produced the numbers is in the appendix.

## 1. Does `compare()` compute what the declaration says?

Yes.
- **Row layout.** `ladder.passed` (ladder.py:142) feeds `tokens + recorded[:-1]`. It returns every answer's
  answer rows in member order, then every answer's prompt rows (ladder.py:155). Answer step s sits at position
  `question + s`, so step 0 is the prompt's last token. `meta` (identical_tokens.py:89–90) uses the same split, and
  `x[:total]` takes the answer rows only, which is the same thing `build_pass` feeds `compute_stock_target`
  (io_influence_experiment.py:300–304, 371–375).
- **Means and gap.** `means()` (:96–100) is an equal-weight per-answer mean in float64. I recomputed G/C (the
  squared gap over its sampling chance) with the same layout on iter1's baseline, and it matches the `gc_turn`
  recorded in iter1's `edit.json` at all 70 matrices (largest difference 5e-4, which is the 3-decimal rounding of
  the recorded value). So the layout, the halves and `g` are the runner's own.
- **Projections.** `g = c̄ − w̄` (:126–127), `along = <move, g>/|g|²` (:144), `along_step = d·g/|g|` (:137),
  `remaining_own_gap` and `along_own_gap` (:152–153) are all as declared. `order[0]` is `(0, 0, 'attention')`
  (`sent_overlap.matrices`, with layers starting at 0), so `rows[0]` is 0a, and `med(k0=1)` covers matrices 1–69.
- **Gain.** `gain_along = gmove/gl` (:145) has the correct sign for either sign of `gl`. Its problem is the size
  of `gl` (M3).
- Small issues: the gain files' row count is never checked (:116 checks the turn files only), and the comment at
  :65–66 says a stopped capture resumes, but it cannot. `observe` refuses an existing `passes/<tag>` folder
  (run_a_observation.py:89).

## 2. The controls

**C1 (0a exactly unchanged) is right, and it is sufficient for what it checks.** 0a reads `kqv_out-0`, and the
state it adds to is `inp_scaled` (ladder.py:116–121, a2_pattern.py:26). Both depend only on the token embeddings
and layer 0's norm, Q, K and V. None of those are edited: the lineage writes only `attn_output` and `ffn_down`,
and iter3's `cumulative_by_matrix` shows 0a as the one matrix with 0 changed values. Every answer and prompt row
is compared, and 0a at position t attends to every token up to t, so a difference in any single token would show
up. C1 therefore proves the tokens and everything upstream are identical. It is trivially expected to pass and
says nothing about downstream determinism. C2 is the check for that.

**C2 (byte-identical Half-0 recapture) should pass for good reasons.** The same card is used (RTX 5080
`GPU-b6d3869b…`, driver 615.71.09), the same observer binary (`0b4ea036…`), and the same environment
(`GGML_CUDA_DISABLE_FUSION=1`). `acquire_same_mode_baseline` and `MergeIO` / `rounded_bf16_exact` are identical
to iter1's bound version (commit a90c12911, which I diffed). The batch is also the same: the same 30 members in
the same order and the same 5-layer label groups. That matters because llama.cpp with fusion off, plus
single-stream cuBLAS at identical shapes, gives the same bits from run to run.

The one source of a harmless failure is that torch is unpinned (`uv run --with torch`). If cuBLAS changed, the
turns recomputed in torch would differ while the engine rows stayed identical. The uv cache holds only
torch 2.15.0 (Nov 22), so this risk is low. C2 covers Half 0 on the original model only. Half 1 and iter3 have
no reproduction check, but they run through the same code path.

Wording: C2's "the reading iter3's lineage fitted on" is true for pass 1 only. Passes 2–4 fitted on the current
model reading its **own regenerated words** (io_influence_experiment.py:1043–1046, `cur_fit_members`).

## 3. What is still not the weights' doing

The move `d` is the weights' doing. The axis `g` is mostly words and answer length, and that holds in this
same-mode reading as well, not only in free generation. Measured on the Half-0 axis that `compare()` will build,
over matrices 1–69:

| quantity (original model, Half 0, same-mode) | min | q1 | median | q3 | max |
|---|---|---|---|---|---|
| gap / chance (G/C); **0a, pure words: 2.998** | 2.29 | 2.95 | 3.35 | 3.75 | 5.95 |
| within-group corr of answer position with 0a position | 0.76 | 0.91 | 0.93 | 0.95 | 0.99 |
| within-wrong-group corr of position with log(answer steps) | −0.95 | −0.92 | −0.90 | −0.88 | −0.82 |
| share of the gap along g **not** predicted by 0a (label coeff. in p_k ~ 1 + p_0a + label) | −0.27 | 0.02 | **0.19** | 0.29 | 0.61 |
| same, net of log length only | 0.36 | 0.50 | 0.59 | 0.64 | 0.82 |

What these numbers say:
- The gap at 0a passes the runner's own 2×-chance gate (3.0). The only reason it is not a target is the
  position-0 exclusion (io_influence_path.py:389–393). So the gate does not tell a word gap from a computation gap.
- At the median matrix, about 81% of the right/wrong separation along `g` is what layer 0's reading of the words
  predicts. At 27 of 69 matrices the part 0a does not predict is under 0.1. Length alone accounts for about 41%,
  because wrong answers are longer and 3 of them stop at the 768-step cut-off.
- The part beyond 0a is concentrated in the middle layers: share > 0.3 at 2a, 9a, 10f, 11a, 11f, 13a, 16a, 16f,
  17a, 17f, 18a, 18f, 26a and 32a. With 30 answers, a single matrix's interval is about ±0.12 (bootstrap 5–95%:
  17f 0.35–0.59, 12f 0.12–0.47, 0f −0.16 to 0.07).

So a positive "along" on identical tokens can mean that the edit changes how the model processes long, wordy,
wrong-type context so that it resembles short right-type context. The edit was trained toward exactly this axis
(`delta_turn = sigma·gap`, io_influence_path.py:415), and the wrong answers in Half 1 have the same word and length
signature, so this would carry to Half 1 without any repair of the computation at the decision.

**A quantity that separates the two, from the same captures.** The original's 0a per-answer position
`p0_i = <mo_0a[i] − w̄_0a, g_0a>/|g_0a|²` is a reading of the words only, and by C1 it is identical in both models.
For each matrix k and each half:
1. **Word-conditioned move.** Take `a_i = <me_k[i] − mo_k[i], g_k>/|g_k|²` and fit OLS `a ~ 1 + p0 + label`.
   The label coefficient is the move that separates wrong from right at a fixed word reading: the weights acting
   on correctness. The `p0` coefficient is the move that follows the words. Add a within-half label-permutation
   null for the label coefficient. Half 1 is the evidence. Half 0 is in-sample (M2).
2. **Gap composition.** Fit `p_k ~ 1 + p0 + label` on the original's per-answer positions (the table's fourth
   row), per matrix, on Half 0, and replicate it on Half 1 with the Half-0 axes. Report it next to every "along"
   so the reader can see how much of that matrix's axis is words.

Use the scalar form, not the vector form. In 1536 dimensions with 30 answers, the vector coefficients `B` and `C`
(where `g = B + C` exactly) are dominated by noise: `|C|²/|g|²` comes out at 0.7–0.96 while `cos(C, g)` is near
zero. The projection onto `g` is stable.

The limit of this method: 0a is a shallow, linear reading of the words. Word meaning that 0a cannot see still
counts as "label", so the label share is an upper bound on what lies beyond the words.

## Findings by severity

**H1 (interpretation). The axis is words and length (section 3).** Reading "along > 0" as "toward the right
answers' computation" is not supported until the word-conditioned move is reported. The free-generation finding
showed the words entering through the generated text. This shows they also sit in the axis itself.

**H2. No differential, so a common shift cannot be told from a selective move.** `along` for the wrong group
alone (:144) rises equally if the edit adds the same vector to every row. Report `along_wrong − along_right` per
half, plus the closure of the edited gap, `1 − <c̄'_h − w̄'_h, g>/<c̄_h − w̄_h, g>` (primes mark iter3). Also report
the prompt rows' move along `g` (`dq·g/|g|²`, only its rms is computed at :154). The prompts share one template,
so a large move along `g` there is a shift that does not depend on the context.

**M1. Half 1 is on the wrong scale.** `along` is in units of Half 0's gap. On the trace page, Half 1's own
original separation along `g` is 0.72 at the median matrix (quartiles 0.65–0.76). So the free-generation +0.626
already closes about 87% of Half 1's gap along `g`, not 63%. Report the original's Half-1 group positions and the
move as a fraction of Half 1's own separation along `g`.

**M2. Half 0 is a readback of the fit.** On identical tokens, Half 0 uses the rows, tokens and reading that pass
1's solver fitted. P2 (move > 0 on Half 0) therefore checks that the fit is still installed after passes 2–4. It
does not test the hypothesis. Say so in the result. Only Half 1 bears on generalization.

**M3. `gain_along` divides by a gap that is at chance.** `sigma_gain = 0` (gap ≤ 2× chance) at 29 of 70
matrices in iter1 pass 1, with gc_gain as low as 0.0. The ratio (:145) explodes there, and the median over 1–69
mixes them in. Summarize gain only where `gc_gain > 2`, the runner's own gate, and report `gmove` and `gl` raw.

**L1.** The fit asked for `sigma_turn·g`, not `g` (median sigma 0.70, iter1 `edit.json`). Report
`along / sigma_turn` as the share of the ask that was reached.
**L2.** The step statistics (:147–149) pool steps, so long answers weigh more, and length is confounded with
group (H1). Report the per-answer-weighted version alongside. For `step_energy_along`, give the isotropic
baseline 1/1536 ≈ 6.5e-4.
**L3.** C2 is a boolean (:106). Report the largest absolute difference per file too, so a failure says how large
it is. Record the torch and CUDA versions in the capture.
**L4.** The declaration does not bind `io_influence_path.py` (`MergeIO` and `rounded_bf16_exact` define the
measured turn), `run_a_observation.py` or the observer binary. I checked that they are unchanged since iter1. Bind
them.
**L5.** `free_generation_for_comparison` (P1's +0.6259) is on the natural-capture axis (`wide-overlap/exported`),
while this run's `g` comes from the conditional reading. The definition is the same and the reading differs. Say
so wherever P1 is read.
**L6.** The gain row count is unchecked (:116), and the resume comment is wrong (:65–66; run_a_observation.py:89).

## Required changes before conclusions are reported (compare-side only; no new capture)
1. Word-conditioned move per matrix and half: the label and `p0` coefficients of `a ~ 1 + p0 + label`, with a
   within-half permutation null (H1).
2. Gap composition per matrix (the share not predicted by 0a), on Half 0 and replicated on Half 1, reported next
   to `along` (H1).
3. The differential `along_wrong − along_right`, the closure of the edited gap, and the prompt rows' move along
   `g` (H2).
4. Half-1 group positions and the move as a fraction of Half 1's own separation along `g`. Gain summarized only
   where `gc_gain > 2` (M1, M3).

Also state in the result that Half 0 is a readback of the fit (M2). L1–L6 are recommended.

## Appendix: how the section 1 and 3 numbers were computed (CPU, iter1 baseline, read-only)

```python
import json, numpy as np
R = 'studies/04-round-2-overlap/runs/'
members = json.load(open(R+'trace-overlap-complete-registered/members.json'))['members']
index = json.load(open(R+'input-overlap/inputs/index.json'))
for m, a in zip(members, index['answers']): m.update(steps=a['steps'], correct=bool(m['correct']))
c = np.array([m['correct'] for m in members]); h0 = np.zeros(60, bool)
for grp in (~c, c): h0[np.flatnonzero(grp)[::2]] = True          # split_halves
mem = [m for m, f in zip(members, h0) if f]
steps = np.array([m['steps'] for m in mem]); right = np.array([m['correct'] for m in mem])
total, starts = int(steps.sum()), np.r_[0, np.cumsum(steps)[:-1]]
lab, ls = right.astype(float), np.log(steps)
def mT(layer, kind):  # per-answer mean turn over answer rows, the layout of ladder.passed
    T = np.fromfile(R+f'io-influence-path-iter1/baseline/turn-{kind}-{layer}.f32', '<f4').reshape(-1, 1536)[:total].astype('f8')
    return np.add.reduceat(T, starts, axis=0) / steps[:, None]
def label_coef(y, covs):
    X = np.column_stack([np.ones(30)] + covs + [lab]); return np.linalg.lstsq(X, y, rcond=None)[0][-1]
p0 = None
for L in range(35):
    for kind in ('attention', 'feedforward'):
        M = mT(L, kind); g = M[right].mean(0) - M[~right].mean(0); G = g @ g
        C = M[right].var(0, ddof=1).sum()/15 + M[~right].var(0, ddof=1).sum()/15   # chance, as compute_stock_target
        p = (M - M[~right].mean(0)) @ g / G                                           # page position
        if p0 is None: p0 = p.copy()                                                  # 0a
        print(L, kind, G/C, label_coef(p, [p0]), label_coef(p, [ls]), np.corrcoef(p[~right], ls[~right])[0, 1])
```
