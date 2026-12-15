# Can weights predict which cases an edit will repair or break?

**Prospective protocol · draft for review · not registered or run**

A useful forecast should distinguish two problems that look alike to a simple inspection of the edit. It should say which one will improve, which will stay wrong, and where a previously correct computation will fail. Predicting that one checkpoint is generally better or more destructive is a different, easier result.

**Decisive comparison:** give the same new cases and the same anonymous edits to three forecasting methods. Change only the evidence they can use. Lock their forecasts before the edited models process any test case. Keep the predictions even when the expected effect reverses.

This extends the [operation forecast protocol](../descent-trace-repair/transfer-protocol.md). It evaluates a prediction method; it does not change the trace objective, the training stop signal or the rules for promoting a checkpoint. Output grades stay outside fitting and selection of the edits.

## 1. What would change our minds?

| Question | Required evidence | What would fall short |
|---|---|---|
| Do static weight relationships add information? | Weight-only beats the strongest simple comparator on probability accuracy **and** distinguishes cases within the same edit. | Identifying the edit family, guessing which checkpoint is worse, or ranking mostly unchanged cases correctly. |
| What does observing execution add? | Adding the original model’s trace improves on the weight-only approach on the same cases. | Comparing different prompts, or giving the trace method a glimpse of the edited execution. |
| Does the forecast transfer? | The same frozen method succeeds on a new domain without adjusting direction, scale, calibration or task-specific features after reveal. | A gain in one wording subset with losses hidden in the other subsets. |
| Can the forecast choose between interventions? | It favors different edits for cases on which the actual better edit reverses. | Always preferring the better average edit. |

Two claims are deliberately separate: **predicting the effect given the original grade** and **predicting the entire transition without knowing that grade**. The former is primary because otherwise forecasting which questions stock already solves can look like knowledge of the edit.

A local computational forecast can succeed even when the task forecast fails. Report it separately. A win over the specified comparators is evidence for this method on this population, not proof that all capabilities are recoverable from weights.

## 2. One proposed experiment

**Source:** the original Gemma 4 E2B It BF16 model, one fixed native runtime and deterministic greedy decoding. The editor builds a **new** symbolic queue intervention on a disjoint construction set. All published checkpoints, evaluated arms and previously examined panels are development evidence only. Do not open `reserved-40b` or use another held-back research panel.

**Controls:** use the [Stage 5B factorization](../../records/development/2026-12-12-stage5-io-separation-and-invocation/stage5b_uv_chimera_recombination.py#L416) at 13a, 13f, 19a, 20a and 21a. At each site hold the proposed unit output direction U fixed. Cross the sign of the update with the choice of unit input selector V:

| | Source-derived selective V | Unwhitened source mean V |
|---|---|---|
| +U | Main edit | Selector replacement |
| −U | Direction reversal | Both changes |

Use the existing source-only sign convention. The proposed scale is the previously calibrated 2% of the stock matrix Frobenius norm per site ([calibration](../../records/development/2026-12-02-stage3-primitive-double-dissociation/README.md#L95)), not a newly optimized dose or a claim of optimality. Record intended and **installed** norms after BF16 rounding, support and hashes. Equal weight norms need not mean equal effects on live inputs. Do not rescale using test behavior.

All four edited models run on every case. The selective +/− pair is **primary**; the raw-selector pair is a stress test so a conspicuous collapse cannot win the main comparison. Pass stock through the same packaging and execution path unchanged as a sham. It does not count toward forecast accuracy. A sham mismatch leaves the affected comparison unresolved until the cause is documented; never choose the more favorable execution.

**Limits:** these are trace-derived edits. “Weight-only” describes the evidence available to the forecaster, not the history of the edit. This tests whether the difference between two models is informative without observing their execution on the new cases. It does not test discovery of a capability from an isolated stock model. Four related edits are one intervention family, not four independent replications.

## 3. Cases and independence

The panel custodian creates the test set independently of the editor and forecasters. Build and split **families before variants**. Assign each family once to construction, forecast development or confirmation. No test family supplies a donor, feature, threshold, stopping choice or calibration point.

- **Primary — new queue problems.** Vary move order, whether removal shifts the destination, which entity is queried and whether a stale answer conflicts with the current state. Balance answer polarity and include cases on which the old strategy would already work. Group all renamings, role swaps, question variants and paraphrases of one underlying sequence. Hold out entire wording templates as a separately reported stratum.
- **Transfer — new energy-accounting problems.** Group by underlying event structure and physical configuration, including all climb-height variants of the same mass, speed, drop and dissipation. Cross compact, noun-swapped and narrative forms. Include alternate orderings, and analogous subtraction that **should** remain subtraction. Keep paired counterparts together. Exclude construction-family matches even when the item IDs or final heights differ.
- **Spillover — unrelated arithmetic and language.** Use separately authored families with objective answers. Include non-ceiling arithmetic. Report every group, not just the quietest controls.

Lock the generator, split assignment, deduplication keys, eligible operations, template inventory and case count before stock evaluation. The physics domain supplies no donors, pilot labels or model selection for the transfer claim; use the same rule, including its treatment of unseen features. Do not select cases because a particular edit responds or because the first results look promising. Use a disjoint pilot to estimate original success rates, paired variability, within-family dependence and the frequency of opposite winners. In the declaration justify the number of **independent families** against the smallest forecast advantage worth acting on and the available budget. If the design cannot distinguish that advantage, label it exploratory in advance. No topping up after looking.

## 4. Exactly what each forecaster may see

Every method receives the same opaque case and edit IDs, prompt text and token IDs, task instructions, public scoring definitions and architecture. They do **not** receive reference answers, stock grades, edited outputs, donor identities, file paths, past results for the candidates or the mapping. The case is visible because weights alone cannot distinguish two unnamed inputs.

| Method | Additional information allowed |
|---|---|
| **S — simple inspection** | **S1:** prompt length, surface cues, token frequencies, template features; raw edit norms, changed-entry fraction, tensor types, layer profile, effective rank, raw edit cosine, support overlap and common lineage without identities. **S2:** S1 plus raw row/head energy and leading-direction overlap with static token embeddings in compatible spaces. Score both. |
| **W — weight-only** | S plus stock and candidate tensors. Static operator compositions, normalization geometry, singular subspaces, and synthetic probes independent of the confirmation inputs. Prompt tokens can index fixed embedding or feature tables. No propagating a test prompt through a network, collecting its hidden states, simulating its decode or querying the candidate. |
| **T — trace-informed** | W plus stock-only prompt prefill, ending at the last prompt token, with actual incoming states, post-normalized writes, attention and shared memory. Local action of a known delta on a saved stock input is allowed. No chaining revised states, generated answer tokens, teacher-forced solution or edited forward pass. |

Include two references: **no change** and a **case-blind** change probability by domain, initial status and edit descriptors estimated only from development. Use nested feature sets with the same prediction model for S1, S2, W and T. Proposed default: separate ridge-logistic models for stock success, repair and regression, selecting penalties on disjoint development families only. Give them identical labeled development rows, calibration opportunity and tuning budget. Fix the feature formulas (including the W and T signals), scaling, treatment of missing values and code before test inputs are released. If the historical record lacks matched development features, use a separate pilot, not the confirmation panel. In particular, do not let W win merely because S never saw the prompt, or T win because it saw a generated answer. If history-trained forecasters are used, describe them as such; no claim of zero prior supervision.

## 5. Order of events and evidence custody

1. **Register the design.** Name the independent custodian, editor, forecasters and graders. Bind the source and candidate recipes, development inputs, scoring rubric and analysis code. The custodian runs each sealed predictor on a read-only export containing only its assigned fields. Separate the identity key and outcome records from all forecast workspaces. Publish no private material.
2. **Lock candidates and cases.** The custodian records installed checkpoint hashes, random aliases, case-family assignments, reference solutions and runtime settings. No candidate is executed on the test panel. No examiner may swap an arm after seeing the forecasts.
3. **Seal S and W.** Apply their fixed methods to all cases. Record each file’s SHA-256, case count and receipt time in an independent, dated record **before any test trace is released**. No feedback between methods.
4. **Seal T.** Capture the full stock prompt trajectory once per case. Supply the authorized prefill fields only, without the other forecasts. Record T’s signed-off file the same way. Then close prediction access. Hashing proves content, not chronology; retain the receipts.
5. **Execute once under the locked design.** Run stock, sham and every alias with identical input, precision, chat template, token budget, stop policy and runtime. Preserve raw completions, terminations and declared measurements. Randomize presentation for grading. A technical failure stays in the inventory; never substitute another case.
6. **Grade and unblind.** Graders see the case, rubric and de-identified answer, not the arm, forecasts or paired answers. Reuse a grade only for identical content on the same case. Resolve disagreements blind. Seal the grades, score by opaque ID, then reveal the mapping. Separate all later explanations and alternative scorers from the prospective result.

## 6. Forecast contract and outcomes

**One row per method × edit × case**, including controls and difficult cases. Since stock correctness is hidden, every method submits both probabilities before either answer is known, plus one **s = probability stock passes** per case, shared across edits within the method:

- **r:** probability the edited answer passes **if stock fails**.
- **b:** probability the edited answer fails **if stock passes**.

After blind grading, the custodian selects the applicable column, never the forecaster. The other column is not used in the conditional score. For the separate fully blind score, assign probabilities to repair, persistence, preservation and regression in table order: `(1−s)r, (1−s)(1−r), s(1−b), sb`. Report the four-class Brier loss (sum of squared errors against the one-hot outcome) and the most probable transition, with ties marked. A win only here might be better prediction of stock difficulty. A method may abstain from a mechanism explanation, not omit a probability. Missing forecasts invalidate a complete-panel claim; report the gap, never rank a method on its chosen subset.

| Stock | Edited | Transition | Probability of change used |
|---|---|---|---|
| Fails | Passes | Repair | r |
| Fails | Fails | Persistent failure | r |
| Passes | Passes | Preservation | b |
| Passes | Fails | Regression | b |

**Primary outcome: complete task success.** Queue: the required final order **and** the correct response to the requested position. Internal consistency with an incorrect order is not success. Physics: the correct available and required energies under the declared convention **and** verdict. Accept equivalent notation under the frozen rubric. Freeze and justify the same per-task decoding allowance across arms using disjoint development records. A cutoff or missing required field is noncompletion and fails this task endpoint; show those counts separately. A lost capture or invalid reference is not a model failure: retain it as unmeasured, report matched coverage, and withhold a positive claim if assigning the unresolved grades against the proposed winner could reverse the decision.

**Secondary: local operation.** Register stable IDs and forecasts for the actual reindexing, current-state use, descent, dissipation and climb operations. A correct calculation on a wrong inherited number may be locally valid. An omitted operation is absent, not evidence of persistence or repair. Report unscorable steps, coverage and collateral errors. Derive hard calls from the applicable probability: above ½ predicts a change, below ½ predicts no change, equality abstains. An unscorable initial operation requires abstention. The [existing scorer](../descent-trace-repair/score_forecasts.py#L9) supports hard operation calls after joining stock status; it does **not** implement the probability scores below.

**Secondary: execution.** For the queue panel nominate one fixed, common-history read before generation: the stock-to-edit change in the block-24 pre-softmax attention-score gap at the last prompt position, summed over heads, between the last subtoken of the moved entity in move 3 and its preceding mention in move 2. The generator supplies neutral slot indices to every method and restricts this diagnostic to cases with both occurrences, before any results. Forecast increase, decrease or tie. Use the same prefix, mask and precision. Score the sign on the actual full edited pass against stock; report ties and coverage. Check the untouched first attention output (0a) against stock on the same tokens as a negative control. This asks whether the edit changes which source is favored, not whether the favored source is correct. A static nullspace or an unmodified query tensor is not a measured unchanged read.

## 7. Scoring and decision

For each case let **y = 1** when complete-task status changes and **0** otherwise. Set **p = r** on a stock failure and **p = b** on a stock success.

1. **Probability accuracy:** Brier loss `(p − y)²`, lower is better. Within each edit and initial-status stratum average variants within family, then families equally. Average the two initial-status strata equally, then the two primary polarities equally. Keep domains separate. Report both strata and unweighted counts, including every repair and regression. A constant no-change forecast is p = 0.
2. **Which cases?** Within each edit and initial-status stratum, compare every changed case with every unchanged case from a different family. Higher p on the changed case wins; ties earn half. Weight family pairs equally, then aggregate as above. A case-blind method scores ½. If a stratum has no observed contrast, its discrimination is **unresolved**, not perfect. Do not drop a degenerate stratum to claim a complete test.
3. **Which edit?** On each case where exactly one polarity succeeds, choose the higher predicted success probability (`r` or `1 − b`). Report wins separately when + wins and when − wins, then average those rates equally. Ties earn half. If only one polarity ever wins, case-specific choice is unresolved. Show the count where both pass and both fail. Repeat descriptively for the selector swap at fixed sign.
4. **Uncertainty:** resample independent families with all their variants, edits and methods together, within predeclared sampling strata. Use the Stage 1 convention of 10,000 paired draws, seed 4312. Report paired differences, 95% intervals and undefined draws. For the primary claim orient loss reductions and concordance gains so positive favors W. From each draw take the maximum of (resampled gain minus observed gain) across all required comparisons. Subtract its 95th percentile from each observed gain to form simultaneous lower bounds. Do not infer separation from undefined or degenerate resamples.

**Primary decision, fresh queue panel:** W must lower loss against no change, the case-blind reference and both simple comparators, and improve within-edit discrimination over both simple comparators and ½. Require all corresponding simultaneous lower bounds above zero. Declare repair-only or regression-only evidence separately if just one side carries the effect. A loss win without discrimination is a better estimate of overall risk, not localization. Report T’s loss reduction and concordance gain over W, and the same contrasts on transfer, separately with paired intervals; failure to resolve a difference does not prove equivalence. Do not rescue a failed primary test with a favorable control, domain, layer or wording.

## 8. What must exist before registration

- A dated declaration binding the model, construction-only data, four installed edits, prompt generator, family counts and rationale, disjoint splits, controls, decoding budget and blind rubric.
- Executable and frozen S, W, T and reference predictors, plus the independent probability scorer. Exercise the joins on development data, including missing rows, ties, changed denominators and an always-fail edit.
- Forecast records: `study, method, edit_id, family_id, case_id, endpoint, s, r, b, read_sign, evidence_ref`. Independent outcome records: `study, edit_id, case_id, endpoint, grade, termination, measured_read, evidence_ref`. Keep the family table, grading key and signed receipts with the custodian.
- A final table per domain with repairs, regressions, retained successes, persistent failures, noncompletions, missing observations, probability loss, within-edit discrimination and opposite-winner counts. Show the failures of the forecast alongside its successes.

**This draft authorizes no data collection, training, inference, unsealing or publication.** A positive result would justify a frozen replication on a different intervention family. It would not by itself identify the causal mechanism of repair.
