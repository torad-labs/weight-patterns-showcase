# Round 2B — Does the filter preserve the change we need?

**Recommendation: do not advance §3.5 unchanged.** Separate three questions: *where a change fires*, *what it changes there*, and *whether the resulting computation still uses the right fact*. The first is measurable here. The second has a concrete target inconsistency. The last is still open. Nothing below is a new loss, stop condition or authorization to train.

[Scope](challenger_test2_declaration.json) · [controls](challenger_test2_conditional.json) · [turns](challenger_test2_turns.json) · [dose, cases, simulator and conditional responses](challenger_test2_results.json) · [weight census](challenger_test2_weights-read.md) · [Lean](challenger_test2.lean) · kernel output

## 1. The proposed “projector” asks for two different answers

For a nonnegative second moment M, the response of P = λ(M+λI)⁻¹ to an eigenmode of energy m is p = λ/(m+λ). With λ positive, P has full rank. Wherever m > 0, 0 < p < 1. This is *soft shrinkage*, not a projector, a nullspace or inverse-square-root whitening. P and I−P both use the same coordinate. In the input parameterization ΘP the set of reachable real updates is unchanged. Isotropic ridge in Θ changes their cost. It does not constrain their effect to zero.

The distinction matters even without BF16, nonlinearities or an imperfect solve. The [simulator](simulate_influence_organization.py#L614-L638) builds a transition goal, then [scores the unfiltered transition against that goal](simulate_influence_organization.py#L697-L715). Let s be the Stock transition, x the live one, c a fixed matched clean center and r the radius **in filtered coordinates**. In one mode the raw goal is

    g(x) = (1−p)s + clip(px, pc−r, pc+r).

* **Inside** the ball, g(x)−x = (1−p)(s−x). A perfectly good live transition gets pulled back toward Stock. A fixed point in that mode must equal Stock.
* **Outside**, take p(s−c) > r. Even hitting g(s) exactly leaves excess p(g(s)−c)−r = (1−p)[p(s−c)−r] > 0. Refreshing the target with P and c fixed now gives the same goal again. With r=0 and p=½, Stock 2 and clean 0 lead to 1; the next target is still 1. This is a counterexample, not a hyperparameter choice.
* In many dimensions, an inside fixed point requires (I−P)(x−s)=0. Movement then lies in the *exact* null of M. For a genuinely hard orthogonal split, that is just the designated movable subspace; for full-rank M it is empty except for zero. Even a single clean donor suffices for the outside counterexample, so replacing the weighted center by a hull does not fix the algebra. Moving the donor or recomputing P can change the trajectory; this is not a prediction that every solver stalls.

The [ten checked identities](challenger_test2.lean) cover modal algebra including projection overlap, clipping, gating and comparison arithmetic. They do not prove the model or optimizer. The simulator uses a kernel-weighted mean of four donors, **not** a nearest point in their hull, a scaled radius and a further left filter on raw O/down writes. Its outputs are post-branch residuals ([forward](simulate_influence_organization.py#L237-L273)), not the 70 per-merge unit turns of the proposed application. A post-normalization turn coordinate does not have the same action as a raw pre-normalization output coordinate. For example, an invisible raw component can still enter the denominator.

An isotropic ridge has a coherent numerical motivation: for a scalar response εθ, the inverse-curvature cancellation occurs in θ, not necessarily in εθ. In the simple un-floored diagonal model the step in θ scales as 1/ε while the realized response stays finite. The large claimed raw-weight blow-up is not established by that algebra or isolated by the saved simulator comparisons. No matched quiet/diagonal-only ablation is in the five-seed file.

## 2. Does background variance contain a repeatable difference?

[CPU calculation](challenger_test2_turn.py). Only the recorded **Stock Clean-60-v2 Half 0** turns enter the comparison; no response text, operand labels or generated output. The 140 frozen baseline files are checked against the original [manifest](../../../studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-half0-baseline-sha256.json). Alternate separately within W and C in the recorded order, as in §3.3. Run the unchanged [computational localizer](../../../code/signal-trace/pipeline/weight_edit/io_influence_path.py#L220-L417) independently on each fold. There is no global localization passed between them. Both cohorts and both masks are development data.

At each active wrong step use **T(t)−T(t−1)**, not a raw layer subtraction. Use the same difference at each of its context-matched clean donor rows. Exclude only missing within-answer predecessors. Take clean minus wrong, equal available donors, localizer γ weights normalized within each wrong history, then equal weight per supported history. This gives vectors a and b in the two folds at each merge. Keep donor variation as the equally aggregated within-step mean squared distance of individual clean transitions from that step's mean. This mean is a contrast for the audit, not a training target.

Fit no directions to answer outcomes. Build M from all within-answer adjacent turn changes and half-amplitude raw turns of the **eight existing ordinary background answers** (inventory); no training or evaluation row contributes to M. This uses the simulator's relative amplitudes and ridge on real output units, not its padded synthetic background or the proposed as-yet unspecified background+intact mixture. The reversed control reverses the background coordinate order, preserving the entire eigenvalue spectrum. Trace ridge uses λ=tr(M)/D as a sensitivity reading, not a selected replacement.

The signed product a·b measures recurrence in original units. (Pa)·b measures the part of one fold's requested motion that follows the other; (Pa)·(Pb) measures what both retain. Sum over non-control merges **before** dividing by the unfiltered sum. Also report median cosines, norm retention, and the change in the ratio of contrast norm to clean dispersion. “Left” is ‖P(I−P)D‖/‖PD‖ for D stacking both fold means: the fraction of projected distance remaining after exactly fitting the zero-radius blended center once. It is an algebraic readout, not an installed step. Controls and individual sites are in the JSON. No count treats layers or steps as independent samples.


The CPU localizations gave **24 and 63** active rows (192 and 441 valid donor pairs), not 266 from the larger, differently localized full group. Fold 0 had **no** active row on `stylew-d1-4m-8v-26q-5r`; it contributes neither zero nor an invented window. That leaves seven supported W histories per fold, from 8W+8C and 7W+7C. All 70 sites and all available donors were used. Each background matrix had 5,336 rows and 1,536 coordinates.

| Reading on the 69 editable sites | Positive a·b after both | Median cosine | One side / original | Both sides / original | Median norm retained | Median relative contrast / dispersion | Median left |
|---|---:|---:|---:|---:|---:|---:|---:|
| No filter | 67 | .237 | 100% | 100% | 100% | 1 | 0% |
| Simulator λ = .0015 tr(M)/D | 66 | .213 | **1.14%** | **.160%** | 4.18% | **1.006×** | **69.56%** |
| Same spectrum, coordinates reversed | 62 | .221 | 12.76% | 8.46% | 20.88% | .986× | 39.51% |
| λ = tr(M)/D | 67 | .229 | 52.25% | 37.50% | 67.00% | 1.002× | 26.23% |

The unfiltered sum was .140934 in squared turn units, with one-side .001609 and two-side .000225 at simulator strength. The one-side product was smaller than reversal at 64/69 sites. It retained 1.09% on attention and 1.16% on feed-forward sites separately. The unfiltered negative sites were 0f and 1a; 32a joined them under filtering. The excluded, never-edited 0a control had cosine −.115 before and −.153 after. This is a between-cohort contrast, **not** a change in 0a weights or a test of C1 drift.

**The important qualification:** clean donor dispersion shrank almost as much (median retention 4.35%). Contrast relative to dispersion improved on only 37/69 sites, ranging from .796× at 21a to 1.129× at 24a. In other words, most of the *directional recurrence in original units* sits in modes that the ordinary background occupies, yet a much smaller signal still points consistently. This is neither evidence of removing 99% of a capability nor evidence of isolating it. A simple common rescaling could be harmless if applied consistently to both a distance and a tolerance. The mixed raw target in §1 does **not** have that invariance. The trace-scale comparison is sensitivity, not a selected recipe.

Localization and context matching can themselves produce a common contrast. A repeated member difference can still carry wording or position, especially with the same task family. This is why the reversed control and the first-read diagnostic are reported, not certification that the remaining direction is the task.

## 3. Is quiet invocation portable?

[Full measurement and weight tables](challenger_test2_weights-read.md). Direct byte comparison of Stock and Harmony v2 finds **519 changed tensors**: 102 side-branch tensors, 201 transformation matrices and **216** other gain/scale tensors. Removing the changed side tensors yields 417, not 433. The proposed transformation count 201 is correct; the competing scope is **69 movable matrices**, not 70, with 0a untouched. Going from that core to the non-side checkpoint changes **132 other matrices and 216 gains/scales at once**. A dense matrix can fire broadly; a diagonal gain still multiplies a state-dependent input.

On eight archived Stock prefixes, replay only the existing query-map difference at the three recorded readers, with the Stock input, Stock gains and same actual FP16 keys. Compare changing only local input/query gains, then both. No fitted direction. Read every causal position and subtract per-row constants from attention scores. In these **24 dependent reader/history comparisons**, the Q-only shift exceeded the direct gain-only shift in all 24 (median ratio 112×). This says nothing about changes to the earlier states or keys.

Now act on those same query inputs with the simulated right-hand filter before applying the existing difference. Build the filter from one wording and test the effect on both. With the recipient physical configuration left out of both groups, the residual score change was **20.5× larger** with the other wording's filter than with its own (13.1×–33.5×; all 24). The ratio was 31.6× when including the same configuration. Total variation of the attention probabilities gives the same ordering. **But the other-wording effect was only 0.99% of the unfiltered Q-only change at median**, below the smooth/native mismatch. This is a coverage problem in the analytic calculation, not measured harmful native shear. The backgrounds have fewer rows than columns. No key changes, causal arithmetic inference or new universal anchor follow.

### A previously measured scope control

The [Stage 1B controller](../2026-12-02-stage1b-relational-and-ple-ablation/run_stage1b2_ple_mask_p2.py#L293-L314) already reverted the side branch **and** norms/scales post hoc. Join its [retained cases](../2026-12-02-stage1b-relational-and-ple-ablation/stage1b2_ple_mask_p2_results.json) and [matched Stock transitions](challenger_test1_results.json) before attributing the 417-versus-core result to gains.

| P2 base arm | Kept of Stock's 8 | New | Lost | Total |
|---|---:|---:|---:|---:|
| core only | 5 | A06 | 3 | 6 |
| matrices only | 2 | A05 A07 B03 C02 C03 C04 | 6 | 8 |
| non-side incl. gains | 3 | A05 A07 B03 C02 C03 C04 | 5 | 9 |

All six new base successes, **and substantial damage**, already occur in the matrices-only arm. The one additional success with gains is A03, a **retention**: 100 available in both, 150 required becomes 90. The matrices-only 8/16 is not Stock preservation. Sensitivity also goes both ways: the +depth versions of B03 and C02 are exact only without gains; +friction C04 only with them. The matrices-only +depth C04 field is missing and its tail empty; do not infer the number. These are dependent historical terminal summaries, not fresh independent tests or proof about training from scratch.

## 4. Is the side branch invisible to continuous sensitivity?

No. The [affine theorem](../../../spec/lean/InfluenceOrganization.lean#L344-L370) is a valid existence counterexample for Au+B e. The [actual third branch](../../../code/signal-trace/pipeline/weight_edit/gemma4_trace_graph.py#L485-L494) is N(O[gelu(Gx) ⊙ e]). At fixed e, its differential along d contains

    DN · O [gelu′(Gx) ⊙ (Gd) ⊙ e].

Zero derivative **of e** does not eliminate multiplication **by e**. In fact this is another conditional interaction. A weight derivative is also different from an upstream state derivative.

Using all 16 archived Stock pre-side block-13 prompt endpoints, with the corresponding scaffold-minus-prompt tangent held fixed, replacing only the three side maps with v2 maps at the same prompt side input changed the branch differential by **57.34%** of its Stock norm, or **3.16%** of the residual-plus-branch differential. Keeping the maps Stock and switching only the side input to the recorded scaffold-end one changed the differential by **182.82%** of branch or **10.08%** of residual-plus-branch. For v2 maps, the corresponding figures are 255.96% and 9.76%. Analytic and CPU autodiff products agreed within 6.7e−16 relative error. This is an isolated smooth boundary with a strong change of event, not evidence of memorization or its behavioral role.

The [peer probe](carbon_test3_round2a_challenges_and_stars.py#L618-L651) perturbs **both** pre and active positions directly, and averages late turns. It does not isolate pre-to-active transfer. The side swap takes consecutive positions starting at index 4 of the next history, not equivalent events. The reported .9945 is a mean cosine of responses to **one direction**, not similarity of whole Jacobians or “99.45% blind.” It corresponds to ≈.105 RMS chord distance between normalized responses. The direction is selected for a clean-versus-wrong mean difference in a four-axis subspace. Positive projection does not establish correct operand transmission, nor identify a rival. In the [fold window code](carbon_test3_round2a_challenges_and_stars.py#L493-L551), a nonlocalizing history can still receive a fallback window; onset, percentiles and row truncation also enter. My narrower conclusion: the measured sensitivity does not suffice to predict the different outcomes. **Where the response fails is not identified.**

## 5. The background match does not survive installation

[Part A](carbon_test3_partA_dev_controls_and_counterexamples.json) · [calculation](carbon_test3_round2a_challenges_and_stars.py#L335-L453) · [audit](challenger_test2_audit.py) · [actual filtered arm](carbon_test2_full70_rescue_and_composition.json) · [actual scalar arm](carbon_test3_round2a_results.json).

* The scalar is computed on **unrounded** deltas. 93.76× is the median **float** active-contrast ratio across 68 matrices (the `l >= 1` test also omits 0f). This is an active response versus the subsampled intact mean, not correct-direction closure.
* On **all 69** stored per-matrix records, divide the actual BF16 filtered measure by the scalar measure **within the same Part A calculation**, then take medians. Background **176.13×** (range 7.05–2,843), active **678.64×**, selectivity **4.87×**. The last is median of paired (active/background) ratios, not the quotient of the two medians. Using just the peer's 68 gives 176.19×, 681.68× and 4.86×. At 25a the selectivity ratio is **.341×**, not a win.
* The input values were printed to five decimals. Allowing ±.000005 in each printed measure puts the all-site background median between 165.46× and 178.29×, and selectivity between 4.32× and 5.96×. Even the smallest background ratio exceeds 7.03×. 68/69 selectivity point estimates exceed one; 67 unambiguously do at that precision.
* The [live filter source](carbon_test2_full70_carrier_rescue_and_composition.py#L101-L118) samples every **second** background position starting at 4. [Part A](carbon_test3_round2a_challenges_and_stars.py#L259-L270) takes every **third**, despite the provenance text. The all-site Part A changed counts are 79,851,520 / 382,122. The live write records report 78,629,588 / 382,085. Thus Part A is **not** a measurement of a precisely matched live pair. I do not infer the source of every changed-entry difference.

A directionally selective intervention remains plausible. The observed live difference is not controlled for installed dose. Small global matrix rounding residuals in a composition likewise cannot rule out a change on a particular receiving input. [Theorem m6](../../../spec/lean/InfluenceOrganization.lean#L467-L486) assumes exact cross-annihilation at the same inputs, not finite attenuation on Stock and downstream use of revised inputs.

## 6. What actually transferred?

### Queue ordering

[Stage 3 per-case Stock](../2026-12-02-stage3-primitive-double-dissociation/step3b_stock_48.json), [Stage 4](../2026-12-02-stage4-crossdomain-primitive-organization/stage4b_zone_isolation_results.json), [Test 2](carbon_test2_full70_rescue_and_composition.json) and [Test 3](carbon_test3_round2a_results.json) agree. The latter references are reused, not four independent baselines.

| 24 questions | Full task | Operation | Verdict consistent with own order |
|---|---:|---:|---:|
| Stock | **7** | **9** | 18/24 |
| core | 7 | 8 | 17/21 |
| symbolic | 7 | 10 | 18/24 |
| core + symbolic | **11** | **14** | 19/23 |
| non-side incl. gains | **10** | **11** | 18/23 |
| cross-whitened symbolic | 7 | 9 | 16/23 |
| non-side + cross-whitened | 7 | 7 | 21/24 |

The non-side change is **+3 full and +2 operation**, not a doubling. The final column counts only valid readings. A shift from 7 to 10 permits **3–10 gains and 0–7 losses**. There is no recoverable list of “five new cases” in these records. The [evaluator](../2026-12-12-stage5-io-separation-and-invocation/stage5b_uv_chimera_recombination.py#L130-L139) reduces the symbolic rows to a summary, then [removes its temporary directory](../2026-12-12-stage5-io-separation-and-invocation/stage5b_uv_chimera_recombination.py#L225-L228). The existing Stock IDs are in the audit; no join was manufactured and no answers were regenerated.

Joint − first − second + Stock is **+4 full / +5 operation** for A, **−3 / −4** for B. The +4 in §3.2 for operation is improvement over the better standalone, not the interaction. The positive A interaction survives. The comparison A versus B changes *both* the physics scope and the symbolic component. It cannot assign the reversal to gains, memory, whitening or rounding alone. Likewise Z2 changes more than memory; [Round 1B](challenger_test1.md) showed its direct null is not a functional clamp.

### Three-digit arithmetic

The [problem definitions](../2026-12-02-stage4-crossdomain-primitive-organization/stage4c_part2_nonceiling_probe.py#L197-L225) give three products and a threshold. Recompute the integers independently. Compare to the [Stock rows](../2026-12-02-stage4-crossdomain-primitive-organization/stage4c_part2_nonceiling_results.json) and to the saved fields and 180-character endings. The core retained all six original successes and gained 02. The non-side arm retained **none of those six**, but still gained 02. The same six lost cases explain the 7→1 gap between those scopes. Each of the ten non-side responses ended and made the **correct comparison for the number it actually reported**.

| Lost Stock case | Correct → reported | What the ending establishes |
|---|---|---|
| har-01 | 93,209 → 193,209 | 141,375 + 51,834 is added correctly; incoming subtotal +100,000. |
| har-05 | 169,951 → 209,951 | 130,004 + 79,947 is added correctly; incoming subtotal +40,000. |
| har-06 | 169,470 → 179,470 | Correct operands 289,674 − 192,136 produce 107,538 instead of 97,538; +71,932 is correct. |
| har-07 | 161,508 → 171,408 | The visible last addend 66,342 should be 66,442. The subtotal is truncated. |
| har-08 | 183,552 → 283,552 | Correct operands 296,022 − 196,566 produce 199,456 instead of 99,456; +84,096 is correct. |
| har-09 | 193,994 → 193,984 | Correct 114,882 + 79,112 is added incorrectly. |

Four of six losses have a wrong incoming subtotal followed by a correct addition. In two we see the exact wrong subtraction with both operands right. This is much more specific than “math collapsed”: **some failures change place value during a calculation the model did select**. It is not proof of a particular borrow circuit. The identity of the lost tasks distinguishes lost arithmetic from a broken final comparison; the records do not distinguish gains from other revised matrices on those tasks. Even the core composition's apparently unchanged 6/10 swaps out 07 for 02.

## 7. The simulator claim uses a favorable seed

[Saved results](simulate_influence_organization_results.json) agree with the per-seed means on recomputation. Each seed evaluates 24 examples per set. “Function” is the simulation's oracle cosine > .70 and squared full-state error < .45 of Stock, not native task success; “survival” means mean relative drift < .06, not execution of arithmetic ([actual thresholds](simulate_influence_organization.py#L396-L454)). The printed metrics average rounded per-seed percentages.

| Synthetic regime | A function | B function | Background survival |
|---|---:|---:|---:|
| Run C analogue | .84% | 0% | **75.02%** |
| Proposed A | 8.34% | .84% | **49.18%** |
| Composed A+B | **5.00%** | **15.02%** | **16.68%** |

The 20.8% / 66.7% composition is **seed 42 only**. Both outcomes are zero on seeds 41 and 45. A alone scores 0, 33.3, 4.2, 4.2, 0% across the five seeds. No standalone B evaluation is retained to establish B retention. The simulator does not show better background survival than its Run C analogue. It also changes target, tensor scope, regularization, [pass allocation](simulate_influence_organization.py#L559-L570), inner steps and line search together. This does not isolate the effect of the ridge.


## What I would ask of the joint proposal

1. **Separate weighting from admissibility.** If the independent claim is “inside tolerance means no further request,” demonstrate that an inside live transition stays fixed under target refresh. Test the one-mode example first. Keep soft input conditioning as a separate hypothesis. Do not use one soft matrix as complementary exact ownership of both output parts. Do not assume that all directions shared with ordinary tasks are disposable.
2. **Separate what to compute from how to reach it.** At matched histories, vary one real dependency while leaving a rival fixed, then reverse their roles on an equivalent task. Forecast the effect on the later operation *before* looking at the receiving read. Include the negative cases: a sign can be transmitted without winning, and winning a read does not guarantee execution. Contrast a rule switch with a wording-only switch. Preserve the original [next-address study's closed panels](../../../studies/04-round-2-overlap/runs/next-address-relay/request.md); use distinct development material for any future challenge. A direction learned to separate correct/incorrect traces is not itself evidence of the operands it transports.
3. **Separate scope from co-adaptation.** The first scope comparison should hold assignment, target, control, budget and histories fixed. Untouched 0a in both; report the matrix-only and gain-only explanations separately. Compare actual post-rounding action on exactly the same contexts, breakdown on different wordings, and paired full-task retention and gains. Do not infer mediation from a severed checkpoint. These are tests of a proposal, not new training, a loss, a preservation veto or an instruction to change the canonical method.

This round uses only host-local archive diagnostics. No weight files, production sources, simulator, original result records or held-out model evaluations were changed. [Turn bindings](challenger_test2_bindings.json) · [audit bindings](challenger_test2_audit_bindings.json) · turn log · audit log · [diagnostic tests](challenger_test2_test.py).
