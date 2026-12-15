# Round 3B — What survives the partner question?

**Convergence:** take the 69 movable output matrices as the first comparison, not a safe model. Retain unfiltered admissibility, right-side conditioning and isotropic damping as distinct hypotheses. Put clean/background response curvature on the comparison sheet, not in the conclusions. **Neither endpoint demonstrated selective repair.**

[Scope](challenger_test3_declaration.json) · [audit](challenger_test3.py) · [paired IDs and numeric checks](challenger_test3_results.json) · [tests](challenger_test3_test.py) · [six exact examples](challenger_test3.lean) · Lean output, including the current peer source · local events. The two primary records are [Test 5](carbon_test5_round3a_results.json) and [Test 5B](carbon_test5b_simulator_gtube_ablation.json). This is a retrospective audit. I did not execute either peer driver, train, change a weight, generate answers or inspect sealed data.

## 1. A state can be right twice and still not be used

The [queue design](../2026-12-02-stage3-primitive-double-dissociation/step3a_v3_bystander_panel.py#L86-L155) gives 12 pairs. Within a pair the initial order, three moves, queried member and correct final order are identical. Only the queried position changes. Correct behavior therefore requires the **same order** and **opposite decisions**. I grouped by the supplied problem, not by the success flags, then recomputed final order, consistency with that stated order, and full correctness from the reported fields and [Stock truth](../2026-12-02-stage3-primitive-double-dissociation/step3b_stock_48.json). This is a check on the [external grader](../2026-12-02-stage3-primitive-double-dissociation/step3b_fit_half0.py#L60-L101), not a computational training criterion.

| Arm | Full /24 | Kept + gained (lost) | Both orders right /12 | Both questions right /12 | Different valid orders /12 | Consistent verdict on **wrong** order |
|---|---:|---:|---:|---:|---:|---:|
| Stock | 7 | 7 + 0 (0) | 3 | 1 | 4 | 11 |
| Harmony v2, 417 non-side | 10 | 5 + 5 (2) | 4 | 3 | 5 | 8 |
| Harmony v2, 201 matrices | 8 | 4 + 4 (3) | 3 | 2 | 4 | 10 |
| Quiet 69 | 10 | 5 + 5 (2) | 4 | **3** | **6** | 11 |
| Quiet 201 | 4 | 1 + 3 (6) | 3 | **0** | 5 | 10 |

One pair lacks two ended valid orders in each historical variant and Quiet 201. ID-level task and order turnovers match the new records. The historical rows were obtained by **rerunning**, not recovering earlier missing transcripts. Total = kept + gained = Stock + gained − lost; do not subtract losses from kept again.

**The most informative failure is a new correct ordering that never becomes an answer.** Quiet 201 acquired seven orders Stock missed; five still failed the full task. Six of its ten correct orders had an incorrect verdict. All six said NO when the answer was YES. In `dd3-vol-h1-g3-b1y` and `…-b1n`, the same correct order (Album, Chart, Brief, Draft) is reported twice, with NO twice. Only the second is correct. This is consistent with failed use of the computed result, not proof of a failure at a particular layer. A position or verdict bias is a competing explanation: **all 12 first-position questions require YES and all 12 second-position questions require NO**. The model gave NO on 20 of 23 completed questions. The task does not distinguish that bias from reading an earlier state. “M_time” means consistency with the stated order, not a temporal mechanism.

**A second confound goes in the other direction.** Quiet 69 solved 7 runners, 3 volume and 0 vessel questions. All three fully successful pairs are runners. The [conditioning sample](carbon_test5_round3a_counterexamples_and_scope.py#L1398-L1407) includes the first eight ended Symbolic Half-0 prefixes (through 112 generated inputs); **all eight are runners**, on different names. No Symbolic Half-1 example enters that fit, but the optimizer is not blind to this task family. 21/24 internally consistent verdicts include 11 on wrong orders. The 69 result warrants testing conditional reuse; it does **not** establish pure physics-to-queue transfer or robust preservation of routing. Repeatedly evaluated panels are development evidence.

## 2. A response can be right while the level is wrong

The [ledger design](carbon_test5_round3a_counterexamples_and_scope.py#L711-L832) has six families × five variants. The arithmetic was recomputed from the integer literals. “Rule” is a pattern for a displayed equation, not proof of completed execution. The [routine](carbon_test5_round3a_counterexamples_and_scope.py#L835-L900) does not require termination for this flag and can accept an additional opposite operation on the same account.

| Arm | Rule flags | Ended with rule | Full answers | Whole families |
|---|---:|---:|---:|---:|
| Stock | 30 | 30 | 30 | 6/6 |
| Both historical variants, each | 30 | 29 | 28 | 4/6 |
| Quiet 69 | 30 | 30 | 30 | 6/6 |
| Quiet 201 | 30 | 30 | 26 | 4/6 |

- Both historical `cond06__active_operand_switch` rows have `ended=false`, no verdict and a repeated subtraction in the retained tail. The extracted 654108 is the **input**. This is noncompletion, not a completed +88,479 balance error. Each variant's other miss (03 active) is +60,000.
- Quiet 201 on 05 gave 435,567 / 465,567 / 435,567 instead of 435,557 / 465,557 / 435,557. Its active shift (+30,000) and rival shift (0) are **both exactly right**. The paraphrase restored the right level. Its fourth miss, 03 active, was +40,000. That is 4×10⁴, not itself a power of ten. These are digit-scale discrepancies in **two** families, not four independent diagnoses of a borrowing mechanism. The same side of the threshold can preserve a verdict.
- The account and operation change together on the rule switch. The [routing probe](carbon_test5_round3a_counterexamples_and_scope.py#L975-L1072) averages attention over three final positions, heads, matched positions and 20 readers. Its 24/30 matches a constant first-account forecast. The stored data contain per-variant means and a total, not 30 signed margins; “0/6 flips” cannot be independently reconstructed. A positive mean with a failed forecast does not locate the later decision, or show that no earlier computation resolved it.

**This matters for the proposed transition itself.** For any offset e, (active+e)−(reference+e) is unchanged. Moving only the reference by −d also gives the same measured change as moving the active term by d. The [checked examples](challenger_test3.lean) establish this ambiguity, not that it caused the ledger errors. In a future diagnostic read the two endpoints separately on the same histories; distinguish a changed operation from a moving baseline. Keep the absolute input→output relationship and the canonical full-path trace as independent observations. Do not turn the arithmetic, a verdict or this paired test into a loss.

## 3. Scope and collateral effects

The [historical 69 output-only rows](carbon_test2_full70_rescue_and_composition.json) retained the six original arithmetic successes and gained 02. Both newly evaluated historical variants using all 201 matrices kept **zero**, gained only 02, and had identical signed numeric errors on all nine misses. Thus gains were **not necessary** for those failures. Subject to comparable replay, restoring the other 132 matrices to that fixed 69-matrix background changes the outcome. It does not show that the 132 in isolation cause it, identify Q/K/V versus gate/up, or exclude an interaction with the output maps.

One clue: both historical variants show **296,022 − 196,566 = 199,456** on har-08, then correctly add 84,096 to that wrong subtotal. Their correct ledger 01 is **296,022 − 96,566 = 199,456**. They also had the same minuend and a 100,000-lower subtrahend on ledger 02 relative to har-06. These comparisons tie two tests together, not two independent validations. Operand provenance and surrounding operations differ. The ledger questions are not interchangeable with the arithmetic controls.

- **Quiet 69**: arithmetic 2/10 = 08 kept, 10 gained, five lost. P2 6/16 = three kept, three gained, five lost.
- **Quiet 201**: arithmetic 0/10, including two cutoffs (05 and 08). P2 5/16 = **no** Stock successes kept and five gained. I read the five LaTeX endings with missing raw fields: only A07 restores a correct triple. These are terminal field counts, not audits of every intermediate.

## 4. Three different measurements called a transition

| Stage | Actual quantity |
|---|---|
| [Recurrence](carbon_test5_round3a_counterexamples_and_scope.py#L191-L227) | T(t)−T(t−1), excluding boundaries; two separately localized folds. |
| [Prototype fit](carbon_test5_round3a_counterexamples_and_scope.py#L1138-L1178) | T(active) minus a **window mean**. Wrong uses stride 2 from 8% to its onset, clean a dense window ending at the median onset fraction. [Radius](carbon_test5_round3a_counterexamples_and_scope.py#L1461-L1487) uses the top two γ rows per wrong member, matched clean steps and a finite hull solve. |
| [Half-1 read](carbon_test5_round3a_counterexamples_and_scope.py#L2017-L2098) | Wrong uses dense pre-window and pooled γ; evaluation clean labels construct an **evaluation-only** reference: mean over 20 steps from 45% minus the 8–45% mean. The metric is distance to this hull, not excess outside the training tube. |

These are not interchangeable. The [70-site raw recurrence](challenger_test2_turns.json) matches the new values within 5×10⁻⁹, the last retained decimal, not evidence of bit identity. After the linear 0a and cubic-position regressions, 82.92% of the signed cross-fold product remains, positive at 66/69 sites. Filtering one side retains 1.222% of that sum. But in raw = echo + residual, the **cross terms are 10.87%** of raw: .140934 − .008716 − .116901 ≈ .015317. The echo-only 6.18% is not a fraction of wording explained. Ridge residuals are not guaranteed orthogonal, the contrasts are label-localized, and nuisance fits do not exclude other dependencies. Do not call this a nonlexical percentage, or infer that these modes must be removed or preserved by theorem.

## 5. A much better dose control, not exact matching

Recompute directly from all 69 [Part 2 cells](carbon_test5_round3a_results.json). Dose is the local pre-normalization RMS of the rounded update acting on the sampled background, relative to right-only. Positive signed cosines refer to **raw matched mean clean minus wrong branch output** ([calculation](carbon_test5_round3a_counterexamples_and_scope.py#L549-L635)), not the temporal transition, a replayed path effect or the outcome.

| Cell | Dose range | Ratios ≠1 at printed precision | Median paired selectivity / scalar | Median signed cosine | Median signed projection |
|---|---:|---:|---:|---:|---:|
| Scalar | .9032–1.0854 | 58 | 1 | .04965 | .002022 |
| Left | .9551–1.0391 | 23 | 1.003 | .03969 | .001630 |
| Right | 1 by definition | 0 | 3.400 | .07199 | .012208 |
| Both | .9997–1.0005 | 10 | 5.058 | .05727 | .017752 |

Every matched median is 1.0000. The largest scalar discrepancy occurs at 15f. Right beats scalar on selectivity at **68/69**; at **25a the ratio is 1.7683/1.8576 = .952**, not .365. The original finding survives approximately matched dose. Both filters beat right alone on median selectivity **and** signed projection, while right alone wins on cosine at 57/69 sites. Left filtering of a weight is not soft mixing of a target.

[Bisection](carbon_test5_round3a_counterexamples_and_scope.py#L393-L440) keeps the closest sampled point. BF16 response is neither continuous nor necessarily monotone. Take two weights equal to 1, direction (2,1) upward BF16 ulps, fixed input (1,−2). At scales 0, ½, 1 the rounded changes in output, in ulps, are 0, 1, 0. The tie at the second weight rounds to even. The numerical residual, not a presumed exact match, is the relevant check.

## 6. What was actually tested

**Simulator.** The [five-seed results](carbon_test5b_simulator_gtube_ablation.json) recompute to printed precision. Soft blend → unfiltered tube raises A relative closure **40.33→57.77%**, but lowers the simulator's A function proxy **28.34→5.00%** and background survival **59.18→42.50%**. The switch also changes [radius coordinates and left conditioning of O/down](carbon_test5b_simulator_gtube_ablation.py#L106-L140); it is not an isolated test of target refresh. The nearly unfloored Jacobi comparison does show larger proposed steps in all five seeds and zero background survival. The cited 22.76→401.50 is mean maximum **trial** norm [before step length and acceptance](carbon_test5b_simulator_gtube_ablation.py#L179-L208), not installed norm or a test of the production floored metric. Composed A/B proxy accuracy **4.18/35.02%** versus standalone **5.00/39.18%**; composed background survival **11.68%**. No matched sample-level retention follows from those means.

**Prototype.** On matched pass 2, reported Half-1 closure was 9.45 vs 10.29%, right drift .05939 vs .07755. Final 12.63 vs 22.36%, drift .09094 vs .22070. Same inner CG budget, **not** identical exposure: 32 vs 33 sweeps, roughly 3,301 vs 7,579 recorded pass-seconds. No pass-2 behavior is saved to attribute the eventual losses to late passes. Both last passes wrote 69 blocks, only **54/69** inside a pre-update averaged resolution check, and stopped on one relative improvement below 2⁻⁷ ([code](carbon_test5_round3a_counterexamples_and_scope.py#L1868-L1911)). Weight spacing is not a resolution limit on summed loss. The recorded 0a turn difference is zero. Neither a full turn-and-gain stop nor a BF16 fixed point was demonstrated.

**Controls that matter for interpretation.** Part 2 used κ=.08 and stride 2. The prototype used κ=.000521, stride 2 on runner rows and [stride 4 on the first 120 response rows of all physics members](carbon_test5_round3a_counterexamples_and_scope.py#L1548-L1596), not an explicit intact mask. The [fit localizer](carbon_test5_round3a_counterexamples_and_scope.py#L1107-L1121), donors and [curvature scale](carbon_test5_round3a_counterexamples_and_scope.py#L1313-L1347) are shared before splitting the wrong rows for ridge selection. This is not fully isolated fold validation. The two scopes were compared under the same recipe; no clean/background curvature toggle was tested.

**Provenance.** [Test 5](carbon_test5_round3a_counterexamples_and_scope.py#L2362-L2467) checks the frozen Stock baseline in Part 1 but can reuse prior JSON sections and temporary deltas by existence. Changed tensor/entry totals match across training and evaluation; there is no retained digest link proving exact identity of the transient models. This development prototype is not an admitted canonical run: I found no dedicated Round-2 registration, native run declaration, bound Recorder stream or [canonical stop call](../../../code/signal-trace/pipeline/weight_edit/io_influence_experiment.py#L989-L1062) for it. Today's verifier result does not certify that earlier execution. Use as exploratory history only.

**Source correction.** Both Round 2B manifests bind the old [InfluenceOrganization.lean](../../../spec/lean/InfluenceOrganization.lean). Adding m8 changed its SHA-256 (`c6ef7646…` → `bf9a91d8…`). It is the only mismatch in the old inventories. Their literal checks therefore do **not** pass on today's tree. No old hashes were replaced. [Current audit](challenger_test3_results.json) records both digests; current proof check includes all named theorems and the added counterexamples. m8 is about an exact fixed scalar interval. A finite-iteration hull calculation, changing donors and actual BF16 step are not certified by it.

## Proposal boundary

Accept a **testable architecture**, not a production change. Use the canonical baseline, a single well-defined computational relationship and paired observations of what stays versus what switches. Keep the independently measured absolute computation. Separate target refresh from input conditioning, and the latter from clean/background curvature. A curvature term centered on each new base resists a local step, not accumulated motion. Require the same readout for the comparison before attributing any gain to a component. Full agreement and remaining counterexamples are in [§6 of the shared document](LIVE-DELIBERATION.md#L283).
