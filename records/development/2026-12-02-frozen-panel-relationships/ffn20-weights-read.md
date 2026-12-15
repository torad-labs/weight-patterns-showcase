# Weight battery: Stock Gemma 4 E2B, feed-forward block 20

**A coordinate that looks quiet after a block can help set the scale of everything the block writes.** Row 1207 (zero-based) of the down projection has the largest Euclidean row norm. The learned gain applied to that same coordinate *after* RMS normalization is the smallest. On the eight actual prompt endpoints, that coordinate occupied 24.23–24.85% of the pre-normalization sum of squares and just 0.0000312–0.0000323% of the squared write added to the residual stream. It is not a descent detector: it was active for both right and wrong uses of the operand.

The model file was read, not instantiated. Its SHA-256 matched the panel declaration: `6a737131362433969a148503c92ef28cf7cf80648ac8ec74af19413a331b575c`. GGUF metadata first: 601 tensors, 35 blocks, width 1536; block 20 has 12,288 gated hidden units. Its gate, up, and down weights are BF16; its pre- and post-FFN gains are F32. The input and output recordings are the boundary *before* the separate per-layer embedding merge. Source: [declared panel](../../../studies/04-round-2-overlap/runs/frozen-energy-generalization/declaration.json), [FFN formula](../../../code/signal-trace/pipeline/weight_edit/gemma4_trace_graph.py#L474), [reader](read_weights.py), [raw measurements](ffn20-weights-read.json), [coordinate readback](normalization-readback.json).

## Probe results

### 1. Norms — which weight looks strongest, and does that survive its gain?

I dequantized all three FFN20 matrices in tiles on one CPU thread. Input rows and corresponding down columns refer to the same hidden unit; down *rows* refer to the 1536 residual coordinates.

| Weight vector family | Minimum norm | Median | Maximum | Index of maximum |
|---|---:|---:|---:|---:|
| Gate input row | 0.517 | 1.130 | 3.895 | 7430 |
| Up input row | 0.578 | 1.283 | 2.978 | 207 |
| Down output column | 0.482 | 0.945 | 1.722 | 1554 |
| Down output row | 1.034 | 2.701 | 9.365 | **1207** |

Pack anchor: 888 of 1536 post-FFN gains are exactly **3.171875**, the maximum and median. The gain at 1207 is **0.002960205078125**. Multiplying each down row by its own gain, without pretending this includes the shared RMS denominator, takes row 1207 from **first to last** (norm 9.36451 → 0.027721, median gain-scaled row 8.44958). This is a property of the stored numbers; it is not a claim about why training produced them.

### 2. Spectrum — is the multiplicative gate merely reading the same input twice?

For each of the 12,288 units I computed the exact two singular values of the pair of gate/up input rows using its 2×2 Gram matrix. The effective rank uses the entropy of squared singular values. Separately, I computed the spectrum of each diagonal gain operator, and of the 35 real gain profiles stacked across layers. None is the singular spectrum of the entire nonlinear block.

| Native object | Effective rank | Power in first direction |
|---|---:|---:|
| Per-unit pair of input rows, median | 1.933 of 2 | 62.93% |
| Most concentrated pair | 1.090 of 2 | 98.30% |
| Pre-FFN diagonal gain at block 20 | 131.6 of 1536 | 7.62% |
| Post-FFN diagonal gain at block 20 | 1305.8 of 1536 | 0.086% |

Anchor: the typical pair uses two different reads; the outlier is not a rule for all units. No full-matrix truncation or model dimension follows.

### 3. Cosines — are corresponding read and write weights twins?

Signed row-pair cosines in the model’s residual coordinate system:

| Same hidden unit | Minimum | Median | Maximum |
|---|---:|---:|---:|
| Gate read vs up read | −0.830 | 0.00074 | 0.836 |
| Gate read vs down write | −0.792 | 0.00288 | 0.771 |
| Up read vs down write | −0.663 | 0.15652 | 0.663 |

Anchor: unit 10703 has the largest absolute gate/up cosine (+0.836); a typical pair does not share one input axis. These are weights, not activation correlations.

### 4. Deadness — does a small visible write mean the path does nothing?

| Scan | Exact zero vectors | Smallest positive norm / median |
|---|---:|---:|
| Gate input rows | 0 | 0.458 |
| Up input rows | 0 | 0.450 |
| Down output columns | 0 | 0.510 |
| Down output rows | 0 | 0.383 |

Both 1536-entry gain vectors at block 20 have zero dead entries. Anchor: row 1207 would be particularly misleading to discard from a post-gain ranking: it participates strongly in the shared RMS calculation. No ablation was performed.

### 5. Cross-views — what in the weights survives contact with the trace?

| View | Measured contrast |
|---|---|
| Input gains across blocks | Coordinate 670 has the largest pre-FFN gain in blocks 15–20; at block 20 it is 14.125, against median 0.3515625. Nevertheless it contributes only about 0.01% of the eight gain-scaled prompt inputs’ squared norm. |
| Changed numeral embeddings, before computation | The two substitutions have raw residual embedding lengths 0.910 (depth) and 0.997 (speed); their cosine is −0.010. In the packed per-layer embeddings, lengths are 6.837 and 6.970, cosine +0.007. No vocabulary was decoded. |
| Same perturbations at Stock FFN20 | Length ratios per physical joule are 1.095 in the raw residual embedding table vs 2.41 and 2.89 in the final turn (ratio of the mean descent and kinetic edge lengths for the two wordings). The final turn’s cosine with the unchanged raw substitution axis is between −0.040 and +0.044. Not a straight copy; a contextual transformation of the changed digit is still an explanation. |
| Two historical edits | I read the actual sparse native BF16 words at 175 and 189 (both declared overlay hashes matched). **153,018** shared addresses changed value across **all 70** target matrices. At FFN20-down: 1,806 changed shared words in 936 output rows, plus 16 addresses found only in 175 and 17 only in 189. Absolute values at one-sided addresses were not invented from Stock; both overlays use a different common seed. The 390 full payload was not read. |

Anchor: FFN20-down row 311, column 9868 changed from −0.000255584716796875 to −0.000247955322265625. This is direct evidence of an edit here, not localization of an arithmetic change here.

## Structural constants / Negative results / Positive opportunities

- **Structural constants:** Down projection → RMS normalization across residual coordinates → learned coordinate gains → residual add. The gain is *after* the common denominator. A quiet outgoing coordinate can therefore affect the scale of other coordinates.
- **Negative results:** No globally dead FFN20 input rows or down columns. No single raw embedding displacement simply reappears unrotated at the endpoint. Neither the largest pre-gain nor the largest down-row norm alone predicts how much of the observed write a coordinate carries.
- **Positive opportunities:** The native archive and the actual gains together reveal the pre-normalization distribution, something neither the late residual nor the weight rank shows alone. The exact use of that distribution in the arithmetic remains open.

## Derivations

**What the native branch actually normalizes.** Let `x` be the recorded block input, `y` the down projection before normalization, `γ` the stored gain, and `b` the native block write (recorded block output minus its input). Then `b_i = γ_i y_i / sqrt(mean(y²)+ε)`. Because these gains are nonzero, the observed pre-normalization share of coordinate `j` is `p_j = (b_j/γ_j)² / Σ_i(b_i/γ_i)²`; its direct write share is `b_j²/Σ_i b_i²`. This subtraction identifies the branch in an actual residual add; it does not define a capability as a vector difference.

At the final Stock prompt row, the two measures for 1207 are **24.23–24.85%** vs **about 0.000032%**. It did not win every ranking: coordinate 195, not 1207, had the largest pre-normalization share at all eight endpoints and carried about 47% of the visible squared write. Across *every* one of the 107 common suffix rows in each formulation, 1207’s pre-normalization share ranged from 12.54% to 48.38%; its direct squared-write share never exceeded 0.000093%. These are linked positions, not 856 independent replications.

**Independent numerical check.** Residual subtraction followed by division by a small gain could amplify roundoff. I therefore read the actual gate and up weights plus just down rows 1207 and 195, and recomputed their *pre*-normalization squared-value ratio on the eight real inputs. Its largest relative discrepancy from the inverted native ratio was **0.142%**. For a distinct check on the whole branch, a float64 CPU readback was within 0.15–0.18% of each native branch in relative norm (minimum 0.148%; no claim of bit-exactness). At the much smaller *turn-difference* scale the errors were 9.8–15.9% for depth and 23.8–29.5% for speed. The corresponding directional cosines were 0.987–0.995 and 0.956–0.971. All primary geometry and share accounting use native measurements, not their CPU substitutes.

**Does the hidden share move when depth changes?** Let `S = Σ_i (b_i/γ_i)² / 1536` and let `μ` be the average squared gain among all other coordinates, weighted by their pre-normalization squared shares. The native branch mean square is exactly `S[γ_j² p_j + (1−p_j)μ]`. Taking the finite difference by midpoint product identities isolates the term `mean(S) × (γ_j²−mean(μ)) × Δp_j`; the changes in the other coordinates’ mix and in `S` are both retained. This is an explicit two-group accounting, not a counterfactual intervention.

| Stock depth edge | Increase in 1207 share (percentage points) | Share-migration term / fall in branch mean square |
|---|---:|---:|
| Channel, 5 m/s | +0.192 | 92.8% |
| Channel, 7 m/s | +0.209 | 91.7% |
| Reordered, 5 m/s | +0.428 | 84.5% |
| Reordered, 7 m/s | +0.322 | 82.7% |

The fraction is **not** the fraction of the directional trace response explained, the fraction of the available joules, or a measure of repair. For the four speed edges this term also contributes, ranging from 16.2% to 80.3%. Stock alone is used here; substituting Stock gains into an unverified edited checkpoint would invalidate the calculation.

## Open anomalies kept as candidates

1207 is a candidate for **scale control**, not a named arithmetic neuron. The same structure is present through the common instruction suffix, and both physical perturbations move it. The current recordings cannot tell whether it helps route a useful operand, reflects generic prompt processing, or both. What this record establishes is narrower and directly useful: ranking coordinates by how loudly they write would miss an important part of this block’s measured transformation.
