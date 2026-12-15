# What changed in successful repairs?

[Research index](README.md) · [Three investigations proposed from this evidence](investigations.md)

**Historical review · December 2, 2026 · Filed December 11 from the original assessment.** This is the evidence available before the four-configuration analysis. Later results are linked separately. The review used existing records; it did not rerun training or treat historical evaluation sets as fresh tests.

## What the evidence supports

A stored weight change can repair an operation the model already performs on other examples. The record does **not** establish that all successful executions share a trajectory, a direction of response, or a particular region of activation space. The useful question is which relationships survive a change of inputs, and which of those relationships matter when the model actually carries out an operation.

A simple contrast explains the distinction. On the [blinded eight-formulation panel](../../studies/04-round-2-overlap/runs/frozen-energy-generalization/paired-outcomes.json), Stock → checkpoint 390 improved complete numerical chains from **1/8 to 3/8**. Yet correct downhill operations fell **4/8 to 3/8**: one recovered and two regressed. Friction was correct on the energy received in **8/8** before and after. Two previously wrong full chains became correct, one unresolved answer became correct, and the only previously complete chain broke. The net count hides all four transitions.

The [original hypothesis](../../hypothesis/RESIDUAL-TRACE-THEORY.md), [purpose of the many-trace comparison](../../journal/2026-11-07-multitrace-purpose.md), [later clarification](../../journal/2026-11-26-approximation-not-correction.md) and research handoff motivate three different questions:

- **What is present?** A stored value or residual records the state a transformation received.
- **What does it do, and under what conditions?** Change the same input to a transformation in two receiving states. Compare the effects, not just the two states.
- **Did the operation improve?** Check what was computed, what was carried into the next step, and what else broke. A verdict can be correct with incorrect arithmetic. A changed answer can also change every subsequent input.

Physics supplies independently checkable operations. It does not define the capability. The purpose is to explain when the model uses an existing operation consistently, including across different successful realizations.

## Which comparisons survived inspection?

The denominators below belong to their original studies. A fitted question, a previously examined comparison set, a new wording and an independent test answer different questions. “Strict” uses the study's full answer or summary criteria; a local operation can be correct without satisfying them.

### One matrix versus many

- **D1.** Changing only block 16's attention output projection raised correct numerical chains from **7/28 to 9/28**. All seven prior successes and the twelve additional arithmetic/language control continuations were preserved. The four extra physics questions stayed **1/4**. The reported **85.5%** reduction was in the rounded matrix's root-mean-square action relative to edit A on *four background requests*, not a model-wide measure of interference. A corrected climb requirement was among the successes. [Original report](../../studies/03-round-1-single-pair-edits/D-background-sensitivity/run/REPORT.md)
- **The retired A2.** The first full-path pass repaired **9/31** and damaged **6/9** on a separate forty-question set. Those questions were outside the fit but already examined. An earlier two-layer construction fixed **15/20** wrong or missing climb fields but only **2/31** full answers. [Reconstruction and selection history](../../records/retrospectives/2026-11-09-round-two-repairs/STUDY.md)
- **The later `a2-path`.** This distinct 18-matrix construction got **29/30** originally wrong fitted answers to add the descent. Only **17/30** became complete, and **12/30** originally complete answers broke. On the earlier round's questions outside this fit, **7/21** failures became complete and **3/7** correct answers stayed complete. A repair of one operation can coexist with damage to another. [Group scores and first errors](../../studies/04-round-2-overlap/runs/a2-path/result.json)

### From trace fit to independent behavior

| Construction | What moved | What the model actually did |
|---|---|---|
| [Localized path edit, version 6](../../studies/04-round-2-overlap/runs/io-influence-path-localized/result.json), Old Cohort 60 | On identical consumed tokens, median localized squared error closed **54.31%** on the unseen half. The unedited first attention merge stayed fixed. | In [free generation](../../records/development/2026-11-28-localized-fresh-check/README.md), **11/15** strict repairs, **13/15** by the four operations, **13/15** originally right preserved. A [later audit](../../records/development/2026-11-28-clean-stock-cohort/README.md) found faulty intermediate physics in **28/30** nominally correct donors. |
| [Run C](../../studies/04-round-2-overlap/runs/io-influence-path-clean60-c-livediff/result.json), Clean-60-v2 | **17.71%** median unseen localized squared-error closure on identical inputs. | [Greedy completion](../../records/development/2026-11-29-run-c-fresh-and-spillover/README.md) went **7/30 → 15/30**: **9/23** repaired and **6/7** preserved. The sampled clean references are not the same population as Stock's greedy successes. This is not a controlled estimate of the effect of cleaning the cohort. |
| [Harmony v1, pass 2](../../studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v1/result.json) | The recorded stop was reached at **66/66** diverging blocks. **97.3%** was the reported ratio of unseen to fitted squared-error closure (displayed as **61.8%** and **63.6%**), not a repair rate. | [Independent evaluation](../../records/development/2026-12-01-layerwise-harmony-v1-eval/README.md): unseen greedy completions **7/30 → 0/30**; ordinary checks **18/18 → 11/18**. High trace closure was insufficient. |
| [Harmony v2, pass 3](../../records/development/2026-12-02-faraday-p2-probe/RESULTS.md) | Spread and response magnitude recovered relative to v1 on the Faraday P2 panel. | On that panel, **3/16** exact base answers, versus **0/16** for v1 and **8/16** for Stock. Several things changed together. This neither isolates the centroid as the sole cause of damage nor shows the hull restored the capability. |

**Control discrepancy.** The v1 training record's final stop fields report maximum turn and gain differences of `1e-6` at `0a` while its summary says exact zero. The [separate identical-token evaluation](../../records/development/2026-12-01-layerwise-harmony-v1-eval/identical_tokens_unseen.json) reports zero. The latter does not retroactively resolve what happened in the former.

### Recovery, regression and wording

- **`cont5`, cumulative step 287.** Among fourteen other wrong development prompts, **13/14** passed all four operations and **11/14** were strict completions. Among fifteen previously correct prompts, **14/15** retained the descent and **12/15** remained strict. On twelve new number combinations in the compact template, **6/12** passed the operations (**5/12** strict) versus Stock **3/12**. Both models were **0/16** full-chain on different wording, with **13/16** reaching the generation limit in each condition. The record cannot distinguish a failure to locate the operation from all other causes of those incomplete answers. [Development audit](../../records/development/2026-11-24-cont5-dev-cohort-eval/README.md) · [New numbers and wording](../../records/development/2026-11-24-cont5-fresh-transfer-eval/README.md)
- **`subspace-signal/2`, step 11.** **9/14** development descents repaired, **8/14** strict; **12/15** originally correct stayed strict. Much of this cohort supplied witness traces. A [summary](../../studies/04-round-2-overlap/runs/subspace-trace-stock-stage-a-v2/result.json) says nine uninterrupted successes. The step 8 answer actually descends from 64 to 24 J, removes 13 J correctly, then contradicts its own accounting and finishes at 51 versus 60 J. Step 9 recovers 91 versus 20 J. The [operation audit](../../records/development/2026-11-24-subspace-stage-a-eval/README.md) gives **8/9**, not 9/9, across steps 3–11.
- **A route change versus an operation change.** On the fitted question at 175 and 189, the numerical chain was already right. Supplying the other history at fixed weights accounted for **99.66–99.80%** of the loss drop, depending on the order of the swaps. In a separate transition, 387 → 388 changed **64 − 40 = 24** to **64 + 40 = 104**, with correct subtraction of 13 J in both cases. These are different controls, not two samples of one effect. [Crossed histories](../../records/development/2026-11-17-crossed-history/README.md) · [Local arithmetic](../../final-experiment/operand-identity.md)

### Which changes preceded the first different input?

Transplanting either attention-output or feed-forward weights into the same failing background repaired the fitted 91 J computation. The two successful interventions had opposite signs on a local descent-distance measure. Before the history fork, their changes in normalized turns were more alike than either was to the failed intervention: **0.7364** cosine versus **0.2991** and **0.2006**. That ordering held at all **73 predictions on one question**. The two sufficient edits used disjoint weight families but shared a donor lineage. The failed edit was smaller and had another starting point. This is a candidate contrast, not independent replication. [Native comparison](../../studies/04-round-2-overlap/runs/same-input-operation-comparison/README.md) · [Before-fork figure](../../studies/04-round-2-overlap/runs/same-input-operation-comparison/before-history-fork.png)

The later block-20 score behaved differently. The early weights on the repaired history scored **0.01447**, inside the historical correct-witness bound of **0.38018**. When given the wrong history, both repaired models scored outside it (**0.38309**, **0.38982**). An intervention can change which route is taken while a later measurement mostly reflects the route already taken. Compare through the prediction of the first unequal token, not through the next step that consumes it. [History crossover](../../studies/04-round-2-overlap/runs/same-input-crossed-success-histories/README.md)

## What the “North Star” measures

The candidate is a finite response of a computational quantity `z`, measured at one event `e`:

$$
R_{\theta,e}(x;\delta)=z_{\theta,e}(x+\delta)-z_{\theta,e}(x),\qquad
C_e=R_{\theta_1,e}-R_{\theta_0,e}.
$$

The first asks how a change of input affects the computation at fixed weights. The second asks how that response changed across weight states. Neither is a derivative with respect to a token ID, a direction in weight space, nor a distance to a known region of successful execution.

**What was saved.** Faraday P2 used a normalized feed-forward turn at prompt end and at an imposed assistant scaffold. It kept full 1,536-coordinate descent and friction responses at both sites plus baseline raw residuals, not complete vectors or raw answer tails for every arm. Its [protocol](../../records/development/2026-12-02-faraday-p2-probe/protocol.json), [capture and storage code](../../records/development/2026-12-02-faraday-p2-probe/run_p2_remote.py) and [results](../../records/development/2026-12-02-faraday-p2-probe/RESULTS.md) answer different questions. The Observatory displays both a constructed simulation and [projected measurements](../../records/development/2026-12-02-faraday-p2-probe/results/p2_observatory_3d.json). Neither the display nor its three axes substitute for the original coordinates.

**What failed as an interpretation:**

1. **A spectrum is not a manifold dimension.** Stock's **2.46** is a participation ratio for a finite, uncentered response matrix. It says how concentrated the sample's energy is. It does not identify the dimension, curvature or existence of a successful region. A mean descent–friction cosine of **0.026** also does not establish separate operand slots.
2. **A common subtraction can look like agreement.** Both the hint difference and the edit difference subtract Stock. Destructive Harmony v1 scored **0.604** against the hint change, but only **0.096** after removing the Stock direction. D1, with **9/16** base-exact answers, scored just **0.074** after that removal. An erased response can appear strongly aligned. The prespecified middle-layer measures did not reliably separate correct from wrong inside Stock; the secondary late-band **0.828** ranking used a vocabulary-sign projection. It may be a readout, not a repair mechanism.
3. **A right base answer does not label the whole response.** For [Stock case p2a-01](../../records/development/2026-12-02-faraday-p2-probe/results/result_stock.json#L763), 61 J became 81 J under 20 J more descent, but **1 J rather than 41 J** under 20 J more friction. The verdict on that arm was still correct. Parsed numbers can expose the inconsistency but cannot locate the internal error. The hint condition is a context change, not a seventh independent set of weights.

**What mathematics rules out.** In the [Lean specification](../../spec/lean/CapabilityRelationships.lean), `k2` gives two endpoints inside their clean hulls with the response reversed; `k3` shows a common offset disappears under differencing; `k7` shows reversing every response preserves mutual inner products. The simulation's hull update uses a coordinatewise box, while its competing learner has the generating map. These are formal counterexamples and constructed examples, not evidence that Gemma has that geometry.

## What remained open at the time

No direction had been shown to distinguish correct use from a well-encoded operand, general damage, wording or preparation of the next output across independent repairs and regressions. The best first comparison was therefore the already graded four-configuration panel, not a new objective. The [original designs](investigations.md) explain why. The [subsequent experiments](README.md) supply stronger evidence on a narrower question: can a repair start **after** retrieval?
