# Weight battery: Stock and Harmony v2 — which changes can move a read?

Measurements · [conditional comparisons](challenger_test2_results.json) · [analysis](challenger_test2_weights.py) · [pack receipts](../../../studies/04-round-2-overlap/runs/receiver-state-function/models.json). Read-only, no parameter installation. Both packs have 601 tensors, matching names, types and dimensions. The nominal v2 reference is the archived best pass, not a retraining.

## Probe results

### 1. Norms — how much actually changed?

Compare corresponding stored byte ranges for **all** tensors. Compute Euclidean row and column norms and Frobenius norms for the 24 query-head matrices and the two block-13 side maps used below. The JSON retains the vectors and duplicate row-norm counts, not model data. Compare to the [Stock reader census](../../../studies/04-round-2-overlap/runs/stock-natural-memory-regulation/weights-read.md).

| Map | Median Stock Frobenius | Median ‖v2−Stock‖ / ‖Stock‖ |
|---|---:|---:|
| Q15 | 20.86 | 0.0576% |
| Q16 | 20.87 | 0.0909% |
| Q19 | 30.27 | 0.0657% |
| Side gate 13 | 3.10 | 0.1571% |
| Side projection 13 | 44.42 | 0.0363% |

Stock query normalization has one distinct gain at each of these three readers. The revised maps have 80, 151, 182 distinct gains respectively. That is not evidence that the gains dominate the changed read.

### 2. Singular spectra — is the change as broad as the operator?

Full CPU SVD by query head or side map. Energy fractions fᵢ=σᵢ²/Σσ², participation 1/Σfᵢ². Medians over the eight heads separately per statistic; unaggregated fields under `matrices`. Anchor: the preserved [receiver study](../2026-12-12-receiver-function/README.md) distinguishes geometric overlap from emitted action.

| Map | Stock participation | Change participation | First / first 16 share of change |
|---|---:|---:|---:|
| Q15 | 72.79 | 2.12 | 65.8% / 93.4% |
| Q16 | 77.01 | 2.03 | 68.9% / 92.8% |
| Q19 | 155.18 | 2.32 | 64.7% / 87.2% |
| Side gate 13 | 6.08 | 1.37 | 85.2% / 96.8% |
| Side projection 13 | 60.76 | 1.39 | 84.5% / 99.1% |

### 3. Corresponding row cosines — does the visible map turn dramatically?

Compare Stock and v2 on every homologous row, also the change versus Stock (undefined if a change is zero). Minimum matched row cosine: Q15 .999971, Q16 .999952, Q19 .999953, gate .999527, projection .999993. Even these close maps can have a concentrated difference. Compare the [fixed-memory result](../../../studies/04-round-2-overlap/runs/stock-natural-memory-regulation/README.md).

### 4. Deadness — is a path absent?

Use exact zero and report the smallest positive row norm, not a guessed cutoff. No original or revised row or column is zero in the measured matrices. The **difference** is sparse in places: 19 zero columns across the Q15 head slices (16 in head 0, two in 3, one in 4), one zero row in Q19 head 5, one row and 28 columns in the side gate, 672 rows and 16 columns in its projection. These are unchanged coordinates, not dead model channels. Anchor: [normalization split](../../../studies/04-round-2-overlap/runs/silent-coordinate-normalization-split/README.md).

### 5. Cross-view — do query maps or local gains change the fixed-bank read?

Use all eight retained [Stock prompts](../../../studies/04-round-2-overlap/runs/stock-natural-memory-regulation/native-checks.json) at all three recorded readers. Hold incoming states and native FP16 keys fixed. At every causal position subtract the mean over visible keys before measuring the RMS change of attention scores; constant row offsets cannot change softmax. “Gains” means only the attention input gain and per-head query normalization gain. “Both” changes those and the query map. Positions, per-head normalization and rotary phase follow the model. Medians over eight histories, **not** independent replicates.

| Reader | Smooth Stock vs native | v2 Q only | v2 gains only | Both |
|---|---:|---:|---:|---:|
| 15 | .001177 | .033459 | .000459 | .033492 |
| 16 | .001324 | .039267 | .000350 | .039208 |
| 19 | .001323 | .023810 | .000175 | .023768 |

## Structural constants

- **519 tensors differ**: 201 transformation matrices, 216 non-side gains/scales (including 30 layer scales), 102 side tensors. No global tensor differs. There are 105 physical block-side tensors; only blocks 0–33 changed. The [reversion mask](carbon_test3_round2a_challenges_and_stars.py#L1055-L1073) matches 102 changed tensors, leaving **417 = 201 + 216**.
- The 201 are 34 Q, 14 K, 14 V, 34 O and 35 each of gate/up/down. No late unused KV slot or 0a attention weight changes. The core has 70 measured sites but **69** movable output matrices. See [block participation](../../../code/signal-trace/pipeline/weight_edit/layerwise_harmony_path.py#L179-L225).

## Negative results

- Neither high row cosine nor exact preservation of local gains ensures an unchanged attention read. Conversely, this measurement does not identify the cause of free-generation arithmetic failures.
- A diagonal gain has no independent trainable right factor, but its change still multiplies the input. Its *effect* is not input-independent. This contrast does not include gain-induced changes to earlier residuals or keys.

## Positive opportunities

- Separate query-only effects, key-only effects, and upstream compensation before constraining any one map. The fixed-bank experiment supplies a counterexample to *necessity* of changing local gains, not evidence for a new inner-product penalty.

## Derivations

- **Scope:** 201−69 = 132 other transformation matrices. Going from core to no-PLE changes those **and** 216 gains/scales. The comparison cannot isolate one family.
- **Read:** at all 24 reader/history pairings the Q-only centered score change exceeds the gain-only change (median ratio 112.2). These are differences of two smooth calculations. The gain-only change is below the mismatch to native replay.
- **Invocation:** for each wording form P from all Stock normalized query inputs X in that group, λ=.0015 tr(XᵀX/n)/1536 as in the [simulator](simulate_influence_organization.py#L603). Evaluate Q₀x + (Qᵥ₂−Q₀)Px without materializing any changed weight. Recompute head normalization and scores. Leave out the recipient physical configuration from **both** wordings. Median score shift ratio (other wording / same wording) = 20.50; range 13.14–33.46. Mean attention total variation gives a median paired ratio of 23.28. But the cross-wording score effect is only 0.99% of the unfiltered Q-only effect at median, below smooth-to-native mismatch. This is sensitivity of the mathematics to background coverage, not a demonstrated installed disturbance.

## Open anomalies kept as candidates

The ordinary input sample is narrower than the residual width. Unseen directions can pass unattenuated even with perfect source suppression. Wording and sequence length differ, so this does not isolate a semantic axis. Compare on a different formulation before interpreting a quiet source read as preservation. No direct key tuning, trained 201-vs-69 comparison or behavioral mediation test occurred here.
