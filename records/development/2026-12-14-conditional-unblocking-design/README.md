# Which part of a repair should survive on new inputs?

**A change can fit every example we give it and still discard the part that transfers.** In the 1,536-dimensional simulator I held the requested action and all fitting controls fixed. Keeping the original intervention on the input directions those examples did not cover, instead of setting it to zero there, cut downstream error on held failing steps by **33.2% / 30.7%** and movement on held clean steps by **72.1% / 71.3%** (turn RMS, two complementary folds). It also beat the original unconditional removal downstream. The smaller of the two conditioned weight changes disturbed clean examples more.

**Design recommendation:** start with a complete, computation-derived action and change only what the observed conflicts require. Test that against rebuilding an action from the same examples. For queries, measure the change they can make *after accounting for the output maps*. The crucial unknown is whether an admissible real proposal carries useful action outside those examples at all.

December 14, 2026 · Development study. [Historical case evidence](evidence.json) · [Noun pairs](pairs.json) · [Initial simulator results](simulation.json) · [Follow-up](extension/simulation.json). No real model was evaluated, modified or trained here. The historical arms are observations, not a menu selected at inference. No result establishes a combined repair.

## What needs to change, and what already works

Use **K** for initial kinetic energy, **A** for energy available after the loss, **R** for the climb requirement. These names describe the archived calculations, not labels for a solver.

### A control inside a failure

In **all 15** original wrong fitting histories, the reported R was right. A was exactly the physical A minus twice the descent gain. One drop equaled its rise, so even the right number cannot tell us which height was used. [Field transcriptions and arithmetic](retrospective.py) are separate from the simulator.

The [fitting cohort](../../../studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json) contains a particularly useful family. Its prompts differ only in the later dissipation. All have mass 5 kg, speed 8 m/s, drop 2 m and rise 5 m. K is 160 J, the descent contributes 100 J, and R is 250 J.

| Fitting ID | Loss (J) | After descent (J) | Reported A / R (J) | Physical A / R (J) |
|---|---:|---:|---:|---:|
| cleanv2-d2-250-m5-v8-q26-r5 | 26 | 260 | 234 / 250 | 234 / 250 |
| cleanv2-d2-012-m5-v8-q32-r5 | 32 | 260 | 228 / 250 | 228 / 250 |
| stylew-d2-5m-8v-19q-5r | 19 | 60 | 41 / 250 | 241 / 250 |
| stylew-d2-5m-8v-17q-5r | 17 | 60 | 43 / 250 | 243 / 250 |

All four verdicts were correctly **NO**. Even preserving how A changes *within* each pair would miss the error: an extra joule dissipated subtracts a joule from A in both pairs. They differ by **200 J in the level before dissipation**. Their generated histories also differ; this is not evidence that the loss value caused the wrong sign.

The useful contrast is within a history: change how the drop enters A while leaving a working use of the rise available to R. Preserving the whole wrong history would preserve the mistake. Matching a verdict or a difference alone would not detect it.

### The same score can mean different repairs

I joined the [first five](../2026-12-13-capability-signal-blockage-xray/xray_blockage_results.json) and [second five](../2026-12-13-capability-signal-blockage-xray/part2_receiver_coupling/xray_blockage_results.json) historical interventions by question. The union of miss lists identifies all 30 Clean-60-v2 Half-1 cases. Each list agrees with its graded summary. “Complete” here means the archived final-field grade, **not** every intermediate step or a newly independent test. The two cohort columns use the original curation labels, not a same-device Stock comparison.

| Arm | Intervention | Complete /30 | From wrong /15 | From clean /15 | A right /30 | R right /30 | Physics A/B/C out of 8/4/4 | Symbolic operator / task out of 24 |
|---|---|---:|---:|---:|---:|---:|---|---|
| B | Seven output maps, 13–19 | 17 | 7 | 10 | 22 | 23 | 7 / 2 / 1 | 10 / 7 |
| F1 | Six output removals on Stock | 1 | 0 | 1 | 1 | 23 | 0 / 0 / 4 | 12 / 9 |
| F2 | Queries, 13–24 | 13 | 5 | 8 | 14 | 24 | 2 / 2 / 2 | 9 / 7 |
| F3 | Queries and outputs, 13–24 | 17 | 8 | 9 | 22 | 20 | 4 / 1 / 2 | 8 / 6 |
| F4 | B-style maps plus six later removals | 18 | 10 | 8 | 23 | 24 | 5 / 1 / 1 | 8 / 6 |
| F5 | B-style maps plus six terminally ranked removals | 17 | 8 | 9 | 17 | 26 | 5 / 3 / 2 | 14 / 9 |

B and F5 shared **11** complete Clean cases; each alone got six more. F5 gained six correct R values and lost three, but gained five correct A values and lost **ten**. The symbolic operator change kept eight, gained six and lost two. Both scored 10/16 on physics; only six successes were common.

- In five B misses, A and the verdict were exact but R equaled the physical requirement **plus one descent gain**. Two were from the clean cohort and three from the wrong cohort. The [archive retains fields, not those full outputs](../2026-12-13-capability-signal-blockage-xray/xray_capability_blockage.py), so this is a numerical signature, not a recovered formula. The historical `climb_add` flag tests **A** against A + R, not this error; `ke_corrupt` is a heuristic. Zero flags cannot certify either calculation.
- F5 solved one of the five. In three others, it corrected R and changed a correct A to the subtraction pattern: **191/280 → 31/200**, **83/160 → 3/120**, **190/280 → 30/200**. The fifth went **146/120 → 66/14**. F2 got R right on all five but also solved only one. F3 and F4 each solved three, with just one shared. [Five-case ledger](evidence.json), `B_requirements`.
- Fixing those five alone would take B to **22/30**. Passing 23 still needs two other net gains. Even a retrospective oracle choosing B, F1 or F5 per question covers only **24/30**. The only case F1 adds to B ∪ F5 was originally clean and has equal drop and rise. There is no evidence that a computable router knows which arm to use.

### A single noun separates the outcomes

[Pairing by all five physical inputs](pairs.py) gives four pairs where replacing *block* by *cart* or *sled* reproduces the entire other prompt. All 16 base prompts in the [original protocol](../2026-12-02-faraday-p2-probe/protocol.json) match the [retained cross-domain case list](../2026-12-13-track1d-v6-stock-zero-dz-eval/cross90_cases.json). Each pair below is block / replacement; 1 is the stored success flag. [All ten arms and cached reference](pairs.json).

| Arm | A01 / B01 cart | A03 / B02 sled | A06 / B03 cart | A08 / B04 sled |
|---|---|---|---|---|
| Cached Stock | 11 | 11 | 01 | 01 |
| B | 11 | 10 | 11 | 00 |
| F1 | 00 | 00 | 00 | 00 |
| F2 | 00 | 01 | 10 | 01 |
| F3 | 00 | 10 | 10 | 01 |
| F4 | 10 | 01 | 10 | 00 |
| F5 | 10 | 01 | 01 | 01 |

**None of F1–F5 solved both wordings of even one pair.** F5 solved exactly one side of each. These are four related comparisons, not estimates of population rates.

The B responses and F responses show three distinct failures:

- **Wrong operand or later reinterpretation.** B got 100/90 on A03. On B02 it computed both values, then redefined the requirement as 90 − 54 + 14 = 50. F5 got B02 right but on A03 computed 54 and 60, then added **54 + 54**, reporting 94/90. Every verdict here was YES.
- **Right difference, wrong levels.** F5 B01 counted 40 J twice and raised the destination by the drop. It reported 101/100 instead of 61/60, preserving the 1 J surplus. F1 on B01 got initial kinetic energy 18 instead of 36, despite no edits below layer 13.
- **Announcing a reference versus using it.** On narrative C04 both B and F1 set zero at the bottom. B wrote the starting potential term, then used 90 J at the bottom. F1 carried 90 + 100 = 190 through the loss and got 171/150. F5 C03 instead used 72 + 0 and reported 50/160. All four original narrative sites nominated by the X-ray already had positive operator margins. More preference for addition is not an account of these repairs.

## Two maps that agree everywhere we constrain them

Use the simulator's row convention: input `x` acts as `x D`; transpose the update for a stored output-by-input matrix. Let **P** be an existing proposed change, not the base weights. Stack active input rows **X** and intact controls **C** into **J**, and stack their requested changes **XP** and **0** into **Y**. For independent rows and a positive definite input metric **M**, write:

```text
L = M⁻¹ Jᵀ (J M⁻¹ Jᵀ)⁻¹                 J L = I
Zero   = L Y                            minimum change from no edit
Retain = P + L (Y − J P)                minimum change from P
Retain − Zero = (I − L J) P             J (Retain − Zero) = 0
```

For the Euclidean comparison, `LJ` projects onto the observed row span. On its orthogonal complement Zero does nothing and Retain keeps P. A **new input is generally a mixture** of observed and unobserved components; Retain need not reproduce P on that entire input. There is no universal preference: the unseen component could carry the defect instead of the repair.

This distinction costs no new fitting target. For one active row written as a column, solve `M q + Cᵀ b = x, C q = 0` together. The output-by-input change for request u is `u qᵀ/(xᵀq)`; the denominator is `qᵀM q`. Its minimum squared metric cost is `‖u‖²/(xᵀq)`. A weakly distinguished input can be expensive; if x is in the control span a nonzero request is incompatible. For many rows, preserve dependencies in Y, work on independent support and report conflicts rather than dividing by a vanishing direction. [Implementation for independent rows](action.py) · [Retained extension](extension/extension_action.py).

Two ways conditioning can have **no effect**:

1. If every input used in the second moment is also fixed by exact constraints, the moment's contribution to the cost is constant on the feasible set. For zeroed controls it vanishes. Adding an isotropic ridge then gives the same solution as the identity metric. Distinct soft observations are needed to get a distinct effect.
2. If P itself is in the lift's range (`P = L Z`), then `(I − L J) P = 0`. For example, rebuilding P only from those same metric-whitened rows and then “retaining” it adds nothing. This matters for a low-rank fit. The simulator's proposal was **not** built from those rows.

[Sixteen Lean statements](ConditionalAction.lean) cover the one-row certificate, minimum cost, conflicts, sequential projection leakage, rounding error, block elimination and auxiliary identities. [Five more](extension/Extension.lean) cover the two extensions, their difference, the kernel, conditional closest change and a counterexample to universal ordering. These are exact rational identities under stated linearity, solvability, positivity or orthogonality hypotheses; they do not prove numerical rank, an implemented transformer derivative or behavioral transfer. Kernel receipts · Extension receipt · [Three tests](tests.json) · [Extension test](extension/test.json).

## What happened in the simulator

[Initial plan](design-plan.md) · [Declaration](declaration.json) · [Controller](run_fixture.py) · [Measurement](fixture.py) · [Follow-up declaration](extension/declaration.json) · [Follow-up controller](extension/compare.py).

One seeded [coupled residual simulator](../../../code/signal-trace/pipeline/weight_edit/trace_simulator.py), width 1,536, 70 merges, 15 clean and 15 wrong synthetic histories. The sole planted defect is at index 26 (the 13a slot in the alternating model numbering). **There is no actual attention, query or text generation in this fixture.** The generator exposes the planted unit output direction u. The unconditional **Removal** is `P = −(W u) uᵀ`. This removes the entire component, including any legitimate write along u; it is not the known defect-free matrix. No held row determined u or the requests.

Fold 1 fits 24 active, 48 clean, 24 intact wrong and 32 prompt rows; holds out 21, 42, 21 and 28. Fold 2 reverses them. The initial test varied the metric and which rows were held fixed. After observing the failure of Zero, I declared a follow-up changing only the extension, on the same seed and folds. **This is a paired explanatory test, not an independent replication.**

Each candidate is installed as BF16 in the simulator and replayed through the remaining 43 merges. Active error is against the spotless simulation; clean, intact and prompt movement is against unchanged simulation. Turn is the change in unit direction across a merge; gain is the log norm ratio. The RMS averages squared vector lengths or squared signed-gain differences over held rows and sites, separately. Lower is better within a row. Every 0a turn and gain difference was exactly zero.

### Downstream results

Values are **RMS × 10⁶**, fold 1 / fold 2. No scaling by initial error. “Zero” here means zero off the fitting span, not an unchanged model.

| Held group | Channel | Removal | Zero | Retain |
|---|---|---:|---:|---:|
| Active | turn | 1385.14 / 1401.60 | 1790.50 / 1718.43 | 1195.59 / 1190.56 |
| Active | gain | 73.01 / 74.60 | 95.06 / 91.11 | 63.62 / 63.31 |
| Clean | turn | 1014.69 / 1008.02 | 3159.99 / 2960.17 | 881.90 / 850.11 |
| Clean | gain | 52.17 / 52.69 | 161.38 / 151.22 | 44.90 / 44.10 |
| Intact | turn | 348.94 / 356.89 | 446.41 / 466.64 | 241.12 / 223.46 |
| Intact | gain | 15.53 / 15.92 | 20.05 / 20.76 | 10.10 / 9.10 |
| Prompt | turn | 1034.17 / 1017.46 | 935.33 / 706.25 | 326.25 / 300.94 |
| Prompt | gain | 50.25 / 48.85 | 45.65 / 34.31 | 15.11 / 13.73 |

The initial prediction of less collateral from exact control cancellation **failed**: Zero moved held clean computations **3.11× / 2.94×** as much as Removal. The follow-up prediction held in both folds. Against Removal itself, Retain reduced downstream active turn error **13.7% / 15.1%** and clean movement **13.1% / 15.7%**. All four downstream groups improved in both channels against both comparators. That does not mean every step improved.

### At the changed site

| Held group | Channel | Removal | Zero | Retain |
|---|---|---:|---:|---:|
| Active | turn | 9817.28 / 9949.86 | 12967.08 / 12428.41 | 8439.23 / 8393.55 |
| Active | gain | 39.68 / 42.11 | 48.90 / 51.56 | 25.66 / 35.11 |
| Clean | turn | 6986.65 / 6925.26 | 22123.30 / 20627.21 | 5898.13 / 5730.79 |
| Clean | gain | 43.32 / 50.94 | 154.59 / 131.08 | 47.97 / 47.31 |
| Intact | turn | 1734.44 / 1766.95 | 2492.60 / 2691.79 | 809.05 / 672.74 |
| Intact | gain | 21.22 / 24.62 | 52.27 / 52.00 | 22.52 / 15.98 |
| Prompt | turn | 7045.73 / 6909.36 | 6361.69 / 4665.59 | 1713.14 / 1473.33 |
| Prompt | gain | 436.65 / 446.72 | 326.76 / 255.47 | 87.31 / 78.91 |

Retain increased first-fold clean and intact **gain** movement by **10.8%** and **6.1%** versus Removal here. Neither increase persisted in the pooled downstream measurement. A local improvement in every channel was not necessary for a downstream improvement.

### Raw actions and rounding

Fit active = RMS error against XP; controls = RMS movement. “After” uses the actual BF16 weight minus the original; “held vs removal” compares that change on held active inputs with the **unrounded** P. Final column: Frobenius norm of the installed change. These are raw units, not scaled trace errors.

| Map | Fit active, before | Fit active, after | Fit controls, before | Fit controls, after | Held vs removal | Installed norm |
|---|---:|---:|---:|---:|---:|---:|
| Removal | 0 / 0 | 0.046962 / 0.046921 | 1.302 / 1.318 | 1.3031 / 1.3191 | 0.046921 / 0.046962 | 8.0562 / 8.0562 |
| Zero | 4.594e-15 / 4.532e-15 | 0.047353 / 0.04813 | 4.439e-14 / 5.149e-14 | 0.047013 / 0.047351 | 1.4012 / 1.3837 | 4.4648 / 4.3072 |
| Retain | 9.023e-14 / 7.844e-14 | 0.046674 / 0.045965 | 4.642e-14 / 4.016e-14 | 0.045797 / 0.046669 | 0.32788 / 0.37193 | 7.912 / 7.9234 |

The two conditioned maps had matching constraints to numerical precision **before** rounding, not identical installed actions. Retain moved **farther** from the requested raw action on held inputs than Removal did, yet came **closer** to the spotless downstream trace. Neither fitting precision nor fidelity to the unconditioned proposal is the aim. This comparison includes rounding; it does not isolate a pure floating-point effect.

### Alternatives in the initial test

Downstream turn RMS × 10⁶. “Active only” and “Intact null” use identity; “Moment” uses the mean of the three fitting control groups' uncentered second moments plus its mean diagonal times identity. Intact null holds only intact steps from wrong histories; all null holds every control. [All channels and sites](simulation.json) · [Retain](extension/simulation.json).

| Map | Active | Clean | Intact | Prompt |
|---|---:|---:|---:|---:|
| Unchanged | 7930.80 / 7920.78 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Removal | 1385.14 / 1401.60 | 1014.69 / 1008.02 | 348.94 / 356.89 | 1034.17 / 1017.46 |
| Active only | 1404.73 / 1397.52 | 5167.01 / 5220.65 | 1794.80 / 1868.79 | 943.54 / 879.80 |
| Intact null | 1411.49 / 1387.27 | 5023.07 / 5075.09 | 203.13 / 204.51 | 996.45 / 935.13 |
| Moment | 1554.06 / 1510.52 | 4043.15 / 4013.25 | 284.59 / 316.76 | 524.66 / 454.31 |
| Moment + intact null | 1558.09 / 1513.30 | 4035.29 / 4010.40 | 291.34 / 294.16 | 537.49 / 441.25 |
| Zero | 1790.50 / 1718.43 | 3159.99 / 2960.17 | 446.41 / 466.64 | 935.33 / 706.25 |
| Moment + all null | 1790.50 / 1718.43 | 3159.99 / 2960.17 | 446.41 / 466.64 | 935.33 / 706.25 |
| Retain | 1195.59 / 1190.56 | 881.90 / 850.11 | 241.12 / 223.46 | 326.25 / 300.94 |

The initial intact-only identity map beats Retain on intact movement but moves clean steps much more. The soft moment alone cuts prompt drift versus Removal while roughly quadrupling clean movement. For all-control cancellation, the two metric solutions differed by at most 7.38 × 10⁻¹⁶ / 6.89 × 10⁻¹⁶ per entry before rounding; every recorded installed outcome agreed. With only intact steps fixed, the differences were 0.0162 / 0.0185.

## Proposed test on real computation — not run

**First isolate the extension; only then ask what queries add.** Scope is Q and O within 13–26, no feed-forward changes, no edits below 13 or above 26. B supplies an example of a complete output intervention, not a fold-safe donor. F5 includes layers 32–34 and is not an in-scope recipe. [Track I-D](../2026-12-13-track1d-v6-stock-zero-dz-eval/README.md) and the [ten-arm study](../2026-12-13-capability-signal-blockage-xray/README.md) motivate this question, not a new broad state fit.

1. **Define the observable before selecting an action.** Use the existing [causal localizer and matched donors](../../../code/signal-trace/pipeline/weight_edit/io_influence_path.py) on fitting Half 0 only, with identical numerical histories. Rebuild the localizer, donor pool, input metrics, scales and any selection inside each training split. Keep physical families and all their variants together. Withhold the four loss variants above as a group when testing that contrast. Their printed calculations must not determine sites, masks or targets. Do not treat the historical evaluation panels as fresh validation.
2. **Measure whether there is anything to retain.** Start with a fold-local output-only proposal from the existing computational path method, initially on 13–19. Use the actual incoming mixtures to O, not bare stored values. Keep its response on localized fitting failures; use simultaneous constraints on independently supported intact inputs from those histories as the diagnostic comparison. Keep the wider clean, intact (including friction where identified computationally) and prose inputs as soft metric observations. Do not infer a friction or climb label from a symbol or text position. Record rank, compatibility and the action of `(I − LJ)P` on held inputs. If the proposal is wholly in range, the two extensions coincide; do not count them as separate mechanisms. Compare unchanged, P, Zero and Retain with **the same** rows, metric, rounding and histories. Do not use an all-Half-0 checkpoint to predict folds that helped form it.
3. **Separate the query contribution.** Q acts on the normalized incoming residual, O on the mixed retrieved values. Use each one's own training-input metric and the existing trace derivatives in their measured units. A three-group input moment is not an output-aware Fisher. For output sensitivity, propagate the existing turn and gain differentials through the full model; keep the channels separately observable. Hold the anchor and eligible O sites fixed in the comparison with and without Q. Start from the same conditioned O maps, with zero initial query change. Let o and q be further changes in the allowed O and Q coordinates; to preserve specified fitting actions at fixed inputs, restrict further changes to vanish on those rows. Form the two diagonal blocks A and D and cross block B from the same linearized trace problem, with b and d the corresponding right-hand sides for its remaining discrepancy. If the indicated solves exist, the query equation below accounts for what O can already explain. This is block elimination, not a new loss or a rule to force equal Q and O contributions.

```text
A o + B q = b          Bᵀ o + D q = d
o₀ = A⁻¹ b
(D − Bᵀ A⁻¹ B) q = d − Bᵀ o₀
o = o₀ − A⁻¹ B q
```

   Compare the O-only correction, Q alone, and the joint correction; also replay each joint component separately to measure their finite interaction on the same prefixes. **An intact row is not an intact route.** A change to Q can deliver a different mixture to O. Even if the O update is exactly zero on the original mixture, the new mixture still passes through the changed O map. Replay both mixtures through both maps before normalization, then follow the actual normalized writes. This distinguishes a change in retrieval from a change in how the retrieved information is used. A nonzero query update alone does not show a unique query benefit. The prediction is incremental held improvement over O alone after BF16 and full replay. A linear prediction that disappears on replay weakens the query account.

4. **Include the actual route through memory.** In the [attention graph](../../../code/signal-trace/pipeline/weight_edit/gemma4_trace_graph.py), a layer's bank is formed from its input **before** that layer's write. Earlier-position 13 Q/O changes can therefore alter bank 14 used by later readers, but not bank 13 retroactively. Differentiate the shared weights over the causal prefix, including this route. Contrast with holding the old earlier-position bank fixed. Separately compare fixed histories with free execution after a freeze, so an earlier change of wording is not mistaken for repair of a specific operation.
5. **Try to disprove the explanation.** In the loss family, look for movement toward the clean calculation *before* dissipation while preserving the distinct response to the later loss, K and R. For independent drop and rise changes use all four cells, both backgrounds and absolute levels as well as differences. The [four-mate study](../2026-12-13-four-mate-receiver-readout/README.md) found 20–23 apparent prompt-only sites from the lower corner but just 4–5 across both backgrounds; that ordering was absent on intact turn paths. Neither it nor the size of a difference is a target. A common offset, a correct choice with the wrong operand, or losing one noun while gaining the other counts against selective execution. Report preserved, gained and lost cases by family, not just the sum.

The computational stop and exact 0a control stay unchanged. Intact, correct and prompt drift remain diagnostics, not checkpoint vetoes. Historical scores (four narratives, seven short cases, more than 23 clean-panel cases and fourteen symbolic operators) describe the ambition, not fitted thresholds. No such combined outcome is demonstrated.

### What not to import from the X-ray

The sources explain why the contrasts are worth keeping but the historical training signal is not.

- [Site selection](../2026-12-13-capability-signal-blockage-xray/xray_capability_blockage.py) uses operator IDs and position heuristics. [Part 2](../2026-12-13-capability-signal-blockage-xray/xray_full_circuit_and_receiver_coupling.py) lines 607–634 and 293–306 differentiate the normalized terminal state against the plus/minus embedding difference. This is a vocabulary-based polarity probe. Cosine 0.08366 means about 0.7% squared alignment, **not** that the remaining 99.3% was identified as formatting. A head's activation-dot-gradient is a local scaling derivative, not its additive share of a finite repair.
- Lines 191–205 detach earlier positions for backprop; 481–498 recompute full prefixes for the finite search. Lines 766–780 successively subtract two mean projections. The second can restore the first component if the means overlap. Even exact simultaneous cancellation on means is not per-input cancellation.
- Lines 675–686 and 798–816 use 1,339 of 2,672 recorded prose positions and group input moments. The historical fold split occurs **after** pooled donor, friction statistics and kernel trace scaling. At the selected ridge, the Q-only kernel trace per site divided by the joint one is 3,648.33 / 1,188,306.48 = **0.307%**. This describes relative scale, not a share of the installed weight change or a causal attribution. The F2 value 32.499825 comprises 32.317519 wrong deficit, 0.164345 clean and 0.017961 friction, not the wrong deficit alone. Prose enters the metric, not that finite score. [Reconciled records](evidence.json), `solver` and `query_share`.

**Provenance.** [Historical join](retrospective.py) and [pair construction](pairs.py) do not enter either numerical worker. The [first bindings](bindings.json) and [extension bindings](extension/bindings.json) retain exact sources. Both first and follow-up recorder sessions finished. Four CPU threads on the shared build machine; numerical bodies 11.16 s / 5.65 s, peak 4,252,624 / 4,142,976 KiB. Only synthetic arithmetic and isolated proof/test code ran there. The temporary toolchain went to trash after readback. No rental, new production code, central specification edit or model artifact was needed.
