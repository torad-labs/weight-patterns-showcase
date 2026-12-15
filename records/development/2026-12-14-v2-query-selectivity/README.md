# V2 solves the noun pairs without restoring the four-mate ordering

**The saved query change alters the response to height, but did not make the required-energy receiver prefer the rise on both backgrounds.** On the frozen fitting-side square V2 passed the joint turn test at **0/70** natural merges, just like Stock. With prompt memory isolated, both passed at the **same five** merges. The only single-head fix at 24a on that square rescued **no additional V2 template** out of 14. On the broader comparison, every reversed turn preference in a square with one equal-height corner favored the edge touching that corner.

December 14, 2026 · Read-only CPU replay of Stock and the [saved V2 operator set](../2026-12-14-v-subspace-unblocking-and-coupling/README.md). [Measurements](summary.json) · [Methods, controls and receipts](methods.md) · [Paired historical outcomes](paired.json). No weights were written to a model, no training, new generation or held-panel intervention.

## One word in the historical result matters: *kept*

For the 15 Clean-60-v2 Half-1 questions originally labeled wrong, all four cases where V2 reported the climb requirement plus one descent gain already had **correct available energy on same-card Stock**. Two already made the height error. The other two were complete Stock successes. **Neither of those two new errors was the price of fixing availability on that same question.**

| Variable on those 15 | Same-card Stock | V2 | Kept | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| Available energy A | 5 | 14 | 5 | 9 | 0 |
| Required energy R | 11 | 11 | 9 | 2 | 2 |
| Complete final fields | 3 | 10 | 1 | 9 | 2 |

| A / R expected, joules | Stock → V2 | Interpretation |
|---|---|---|
| 83 / 120 | 83 / 120 → 83 / 160 | New +40 in R |
| 146 / 80 | 146 / 80 → 146 / 120 | New +40 in R |
| 190 / 200 | 190 / 280 → 190 / 280 | Persistent +80 |
| 294 / 300 | 294 / 420 → 294 / 420 | Persistent +120 |

All 15 V2 verdicts were right. The subtraction signature fell **8 → 0** on the same-card wrong subset, not 15 → 0; 15 describes the original curated cohort. The remaining A miss (755.8 instead of 871) cannot be explained by using 9.8 alone: 576 + 8 × 9.8 × 4 − 25 = 864.6. These are archived final fields, not decoded causal histories. Fixing just the four R cases would reach **23/30**, not exceed it.

V2 retained all nine same-card physics successes and added four (13/16), including both sides of all four noun pairs. But stable aggregate scores do not imply zero regression. It lost two complete Clean cases overall and gained fourteen; on the synthetic index task it kept three, gained one and lost one. Symbolic execution kept three, gained five and lost three. The 18 verifiable ordinary items passed; one separate ordinary response (`gen-coding`) hit the length limit. [Question-by-question ledger](paired.json), not cross-hardware comparisons.

## What changed at the three readers

A and R are independently prompted receiver contexts. In the 00,10,01,11 height square, compare drop with rise at both settings of the other height. The A margin is drop response length minus rise response length; R uses the opposite difference. Positive means the predicted preference. Both receivers must pass both comparisons. G is the vector difference of their 10-versus-01 changes. Measurements below are **turn × 10⁶**, full path. ΔG is the length of the vector change, not a difference of lengths.

| Reader | ‖G‖ Stock → V2 | ‖ΔG‖ | V2 A low / high | Stock R low / high | V2 R low / high |
|---|---:|---:|---:|---:|---:|
| 22a | 4811 → 4842 | 183 | 467 / 765 | 1330 / −477 | 1363 / −483 |
| 23a | 4855 → 4948 | 220 | −223 / 49 | 1710 / 7 | 1684 / −8 |
| 24a | 15811 → 16503 | 1296 | 1783 / 1866 | 11235 / −792 | 12021 / −426 |

At **24a**, V2 narrowed the unfavorable R margin by about 46% but did not reverse it. Isolating the new query map on the original inputs moved that margin from −792 to −688. Changing only the entering residual yielded −594, only the stored bank −723, and all three −426. These finite effects need not add. At **23a** the local query change alone increased Stock's small positive high-background R margin to +28; changing only the entering state took it to −30. The intact V2 result was −8. The tiny sign change is schedule-sensitive in scale; the A comparison failed regardless.

**A query-only change can change what is stored.** Bank 13 was identical. In bank 14 the largest absolute difference was 0.023865 in keys and 0.583984 in values, despite frozen K/V weights. The earlier layer-13 reader changes inputs to bank formation at 14. This distinguishes the local map from the effect of a shared-weight intervention on preceding positions.

With only prompt memory changed at the 20a crossing, Stock and V2 both passed at 22a, 23a, 24a, 24f and 32a. V2's R high margins at 22a/23a/24a were +353/+538/+3095 there. On natural paths, that R comparison was positive at just one of 70 Stock merges and zero V2 merges. The signed gain of G at 24a changed from +25.75 to +20.98 in the same micro-units; gain is not turn. [Raw edges, K drift, crossings and controls](star/result.json).

## A minimal local condition, not a repair

At R, replace selected heads' queries by their actual **same-rise** queries with drop held fixed. Keep each recipient's full memory, incoming state and other heads. Require success with drop anchored at the low value **and** at the high value. Compare all 256 subsets per site against the reverse control (hold rise instead). The available-energy receiver isn't touched. This is an activation crossing requiring a paired history, not a deployable router.

| Site | Smallest passing R subsets, V2 | Passing subsets /256 | Reverse control /256 | Does untouched A qualify? |
|---|---|---:|---:|---|
| 22a | H1 or H6 alone | 212 | 0 | Yes |
| 23a | H0, H1, H2, H3, H5 or H7 alone | 248 | 0 | **No** |
| 24a | H7 alone | 161 | 0 | Yes |

**24a H7** was the only successful singleton there in both models. Under the two anchors it moved V2's high R margin from −426 to **+5033 and +950**. All 128 masks containing H7 passed in V2, but so did 33 without it. H7 is sufficient in this restricted test, not necessary. Stock also passed with H7; the intervention did not discover a head unique to V2. It did not restore the separate gain ordering. At 22a the weakest passing anchor for H1 and H6 cleared zero by only 9 and 10 micro-units respectively.

### The head did not transfer. The pattern of errors was more informative.

I fixed 24a H7 before testing the [other 14 fitting-side templates](transfer/question.json). Each had two recorded single-height changes. I combined them for the missing fourth corner, excluded the original source, and required the same two-background result under both anchors. The original square repeated exactly for the singleton margins. The other templates are a check of the observation on additional inputs, not an independent assessment of V2 training.

| Turn at 24a | R natural → R with H7 drop fixed | Both roles, A untouched | R with rise fixed instead |
|---|---:|---:|---:|
| Stock | 10 → 11 | 6 → 7 | 9 |
| V2 | **11 → 11** | **8 → 8** | 9 |

In V2 the R-only crossing rescued **none** of the three failed R orderings. With drop fixed low it corrected one of them (template 12), but the other anchor reversed it. Applying the same change unconditionally to A lost one previously passing A (template 13). Across all eight single heads, none gained a V2 R success under both anchors. H7 also lost one gain-channel R success. The locally sufficient condition is not a demonstrated way to preserve the 14 historical A successes. [Results](transfer/result.json) · [Set changes for every head](summary.json).

**Exploratory finding:** the failures clustered where two height values can coincide. Consider the four height combinations in each square, before any clamp.

| Equal-height corners | Templates | Stock passes both roles | V2 passes both roles |
|---|---:|---:|---:|
| None | 6 | 6 | 6 |
| Exactly one | 7 | 0 | 1 |
| Two | 1 | 0 | 1 |

On the seven squares with one such corner, each receiver makes two comparisons. In 14 comparisons the *other* quantity's edge touches that corner; in 14 it does not. **All six V2 reversals and all eight Stock reversals favored an edge touching the equal-height corner.** None favored the other quantity when its edge missed that corner. For example, template 12 varies drop 3→4 and rise 4→5. From (3,4), the R response to moving the drop to (4,4) exceeded the response to moving the rise to (3,5). The opposite background gave the expected preference.

This pattern is in **turn**, not a universal law: gain had two reversals even on comparisons where the unintended edge missed the corner. The number ranges, particular digits, equality and ordering of the heights covary; the comparisons share prompts and checkpoints. The available evidence does not distinguish repeated-number effects from an error binding a quantity to its role. It also doesn't link a particular reversal to a generated height-sum error. [Post-hoc comparison](coincidence.py) · [Per-template margins and counts](coincidence.json).

## Could the internal change through layer 24 generate V2?

**Not by direct differentiation of that observation, and not in either tested subspace.** An observation ending at 24 has zero derivative with respect to Q25 and Q26. Those two matrices contain **48.25%** of V2's squared Frobenius change, Q25 alone 46.93%. Q13 carries another 26.99%. These are change sizes, not causal shares of the improvement. This leaves room for a later computation that *uses* an earlier signal, but not the identity of that signal with the full edit.

I used fitting histories only, located events using the existing computation-only Emergent rule over 0a and 21a–24f, and compared two internal observations: how the attention and feed-forward turns change from 21 to 24, and how the retrieved mixtures differ from context-matched clean examples at each reader. I formed the query-output and query-input spaces before comparing them to V2. No token scores or operator-defined event positions. A history's *trough* is a negative control for its *peak*. [Derivation and assumptions](methods.md) · [Layer spectra and results](internal/result.json).

| Raw peak subspace | Output side alone | Input side alone | Both sides |
|---|---:|---:|---:|
| Turn change | 8.898% | 0.505% | 0.059% |
| Bank mixture | 28.370% | 0.505% | 0.135% |
| Combined | 31.744% | 0.505% | **0.160%** |
| Combined, trough control | 35.678% | 0.595% | **0.229%** |

Percentages are of installed squared change. The two-sided comparison allows *any* coefficients within those spaces. Even the stronger descriptive comparison with input-moment scaling (using the historical ridge) covered just **0.236%**, versus **0.461%** at the trough. Restricting the comparison to layers 13–24 gave 0.304% and 0.482%. The best rank-15 approximation chosen retrospectively **from V2 itself** retained 97.90% across the matrices. Rank alone is not the bottleneck.

The discrepancy is not explained by final weight rounding. For each layer the component outside the combined space exceeded what its corresponding FP32 → BF16 rounding box permits, using the separating test in the [methods](methods.md). This is a numerical exclusion for these specific bases. It does **not** rule out different event localization, later internal signals, other input metrics, or a different update that repairs the same behavior. V2 itself used a vocabulary readout and operator-defined timing; its reported stopping point is not a computation-only convergence result.

## What this means for conditioning

The most promising distinction here is **when to invoke the change**, not which sign or head to reinforce everywhere. The two new requirement errors were both on complete Stock successes. In the subspace comparison, a sizable fraction of the output directions was accessible but the input states chosen at the strongest internal divergence did worse than the negative control. The nominal peak can mark the consequence of a failure instead of the point where changing retrieval would prevent it. That is a hypothesis, not a time-ordering result.

One correction to the interpretation of the earlier [conditional design](../2026-12-14-conditional-unblocking-design/README.md): the real V1 comparison is informative but **not an isolated replication**. [The implementation](../2026-12-14-v-subspace-unblocking-and-coupling/run_v_subspace_unblocking_and_coupling.py), lines 989–1055, solves two soft systems. At fixed ridge their difference is proportional to the proposal times the inverse regularized moment, generally **not** zero on observed examples. The selected ridge and scale also changed (0.05 and 2.0 versus 0.02 and 1.5). The 25.12% statistic is a relative difference between maps at the Retain ridge, not measured energy in an unseen orthogonal complement. Retain gained on the symbolic and index panels, but complete Clean cases fell 17 → 16. It would be premature to credit only the extension.

[Full procedure and failure receipts](methods.md) · [Summary computation](summarize.py) · [Three declared comparisons](scope.md)
