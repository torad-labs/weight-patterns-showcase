# When one regulatory path changes the sensitivity of another

**There are two different effects.** At coordinate 1207, the previously measured 8% weakening is almost exactly the change in a common RMS divisor. At coordinate 195, changing the denominator moves a downstream gate to a different part of its response curve: the *same* direct-write perturbation becomes stronger in seven query heads and weaker in one. A single number for the total response misses this almost completely.

These are local, Stock-weight CPU counterfactuals. The eight endpoints are four physical configurations × two wordings, not eight independent discoveries. Both sides of FFN20 were recorded natively. Each counterfactual starts from the same endpoint as its control; the deliberate depth or speed contrast between endpoints changes one prompt ID. Everything after that boundary was reconstructed. Every comparison used the original dimensions; no text, answer labels, generated histories, edited weights or GPU inference entered the instrument.

## 1. Where the 8% went

Remove only 1207's contribution to the **FFN output denominator**, holding its emitted value fixed. In each resulting state, apply the identical direct-write mute. Let Z be the residual after block 20's per-layer branch. The next read is the learned coordinate-wise gain times Z divided by its RMS (including epsilon). From the two unmuted Z vectors alone we can predict a common response multiplier: old RMS / new RMS.

| 1207 direct-write response, eight endpoints | Predicted multiplier | Measured length multiplier at the next read | Largest absolute prediction error |
|---|---:|---:|---:|
| Smooth arithmetic with the stored weights | 0.91825–0.91982 | 0.91823–0.91980 | 0.0023 percentage points |
| BF16-rounded matrix operands | 0.91823–0.91979 | 0.91822–0.91998 | 0.044 percentage points |

That explains **the attenuation in length**, not every component of the difference. The full-vector error of the common-scalar forecast was 0.14–0.15% of the original response in smooth arithmetic and 0.70–2.15% with rounded operands. No separate learned switch is needed to explain this particular 8%. Nor does it pass unchanged through a query head: a second normalization largely cancels a common divisor at fixed Z. The *state* Z also changes, so the median normalized-query response still shortened by about 4% in both readings. The smooth nested-normalization calculation agreed with explicit evaluation to 2.5e−15 relative. [Measurements](sensitivity.json) · [arithmetic identities](Relationships.lean)

## 2. A head split hidden by an unchanged total

Coordinate **195** was the pre-existing loud control, not chosen because of this result. It is the strongest gain-weighted FFN20 write row and the **weakest** effective direct query-21 column. In every endpoint, remove its FFN denominator contribution while retaining its emitted value; then challenge both states with exactly the same vector, the negative of its original direct write. The readout is the **difference** of pre-RoPE, per-head normalized queries caused by that vector. It is not a change in attention scores.

| Receiving head (zero-based) | 0 | 1 | 2 | **3** | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Changed/native response length, smooth (median) | 1.044 | 1.047 | 1.022 | **0.861** | 1.046 | 1.065 | 1.025 | 1.025 |
| BF16 operands (median) | 1.043 | 1.044 | 1.021 | **0.864** | 1.045 | 1.066 | 1.021 | 1.025 |

**The signs hold at all eight endpoints in both arithmetic readings.** Yet the median length ratio of the concatenated queries was **0.999** in both. The response rotated **about 13°** in the original 2,048 dimensions. It did not stay unchanged; different heads gained and lost sensitivity.

**Where the split enters.** Crossed replay put both block-exit perturbations into both query-receiver states. If the *original block-exit perturbation* is held fixed, every head weakens in the changed receiver. Conversely, feeding the **changed** perturbation into the **original** receiver already gives the seven-up/one-down pattern. The direct skip carries the same perturbation in both contexts: it is the intervening **per-layer embedding branch** that changes the signal delivered to the query. Symmetrically averaging the two orders of substitution, the changed block-exit signal accounts for a median **89%** of the full interaction **projected along its observed direction** (88.8% BF16, 89.8% smooth). This is not variance explained. [Crossed replay](follow-read.json)

**A gate whose sensitivity changes.** In that branch, gate unit **53 of 256** receives its largest individual input contribution from coordinate 195. Removing 195's denominator term changes the *other* residual writes, shifting the gate's starting point. The same direct mute lowers its preactivation by about 1.46 either way. With rounded operands the median trip through GELU is **+0.675 → −0.785** in the original state, but **+1.287 → −0.173** after denominator removal. The effective slope over that finite step goes from **0.463 to 0.845**. The weight reading 195 did not change; the operating point did. [Four gate values per endpoint](gate-read.json)

Unit 53 was nominated **post hoc** by its individual mixed write before per-layer output normalization; it ranked first on all eight endpoints and carried 91–92% of the *sum of individual mixed write norms* (median, depending on arithmetic). Holding **only its response to the probe** at its original value, leaving its baseline and the other 255 units alone, made **all eight heads weaken**. This establishes a role for unit 53 in the *sign split under this intervention*. It did **not** eliminate the whole query interaction: the remaining vector difference still had about **92%** of its former length and a different direction. The two percentages have different denominators.

**Dose matters.** The full mute is a large mechanism probe, not an operand-sized perturbation. At the length of the actual depth perturbation (2.44–3.73% of the full 195 mute), the seven-up/one-down pattern did not recur in the smooth 195-axis reading. Equal-size depth, speed, 1207-axis and 195-axis challenges are reported together, not selected by their outcomes. For removal of **1207**, depth and speed each had a smooth aggregate query length ratio near 0.962; finer direction changes depended strongly on operand rounding. We found selective modulation, **not** a detector of speed, depth or arithmetic sign. [Dose and direction controls](follow-read.json)

## 3. What drives 1207 upstream?

The input coordinate selected by the prospective rule was **221**, not 1207 or 195. It had the largest squared input to FFN20 at **every one of the 107 common-suffix positions in each formulation** (34.36–52.56% across these positions; 52.24–52.56% at the eight endpoints). Unlike the nearly silent FFN20 *output* on 1207, coordinate 221 also has a strong emitted input: about 32% of the squared normalized FFN input at the endpoints.

| Change at the FFN input, rounded operands | Raw magnitude of output 1207 / original (median) | 1207 share of output normalization denominator (median) |
|---|---:|---:|
| Original | 1.000 | 24.45% |
| Remove only 221's input-denominator contribution; hold its normalized value fixed | **1.480** | **17.97%** |
| Instead multiply *every* normalized input by the same factor | 1.481 | 18.53% |
| Mute only 221's normalized value | 0.723 | 16.26% |
| Remove both paths | 1.250 | 12.01% |
| Double 221's squared denominator term only | 0.815 | 25.87% |

Removing 221's denominator contribution amplifies the other inputs about 45%. Output 1207 then gets **larger in absolute units but smaller as a share of the total**. Most of that share shift also occurs when all inputs are uniformly amplified: passing a common scale through a nonlinear gated FFN need not preserve output composition. This is an upstream handle on relative leverage, not evidence of a dedicated 221→1207 wire.

The 1207 value is assembled from **many** hidden units. In BF16-operand replay, **776–777 of 12,288** were needed for half the sum of absolute contributions. The largest unit, 5285 at every endpoint, supplied only **3.30–3.56% of the signed net** (less than 0.75% of the absolute sum). In this unit 221 was the largest absolute contributor to both the gate and up projections, reinforcing the signed gate sum but opposing the signed up sum. Removing this single hidden contribution moved the median outgoing denominator share only from 24.45% to 23.22%. Absolute write size does not name a unique upstream neuron. [Drivers and signed contributions](drivers.json)

**A useful negative:** swapping only 221's *actual raw value* between depth mates did not reproduce the natural increase in 1207's share. Native increases were **+0.192 to +0.428 percentage points** on the four depth edges. The symmetric raw-221 substitutions gave **−0.0127 to +0.0091 points** with rounded operands; all four smooth substitutions had the opposite sign from the natural increase. A strong lever on the operating point need not be the signal the prompts actually vary. All speed contrasts, both swap directions and both arithmetic readings are retained in the [follow-through](follow-read.json).

## 4. Does the weight arrangement recur?

**Yes, as a structural relationship, not as proof of a hierarchy of capabilities.** In **34/34** neighboring block pairs, residual coordinates given smaller post-FFN gains tend to have stronger effective next-query reads. The aggregate within-layer rank association was **0.791**, against at most 0.727 after circularly shifting receiver layers. It persisted after removing each coordinate's typical rank (0.772), and in changes from layer to layer (0.468 versus at most 0.144 for shifted pairings). The pairing is mainly in the normalization gains; using the raw query columns alone gave −0.211. Neither training intent nor denominator occupancy in the other blocks follows. The [weight report](weights-read.md) has the inversions, controls and counterexamples.

## Evidence boundary and reproduction

- Native observations: read-only identified Stock FFN20 boundaries, the two inputs per edge, and the actual BF16 weights/F32 gains. Counterfactuals: CPU replay, including the intervening per-layer branch and all eight query heads. No perturbed native pass, receiving keys, attention allocation, generated answer, or repair measurement.
- The BF16-operand FFN endpoint reconstruction differed from the native branch by 0.0028–0.0122% in relative vector norm. There is **no downstream native readout** for calibrating small query differences. The sign split and the gate slopes agree across both arithmetic readings; assigning a precise native rotation to the small operand perturbations would not be justified.
- [Prospective declaration and source hashes](declaration.json) · [primary numerical summary](result.json) · [post-hoc declaration](follow-declaration.json). The post-hoc unit selection and native-size swaps are distinct from the prospective comparisons. Primary Recorder events · crossed replay events · gate readback events.
- To reproduce without replacing evidence: use the project verifier, then run [study.py](study.py) with the verified frozen-panel archive member root, trusted local gguf-py directory, and a fresh output directory. [reduce.py](reduce.py) takes that output directory; [follow_read.py](follow_read.py) and [gate_read.py](gate_read.py) take the same arguments as the study, in that order. All calculations are CPU-only. The archive, model and production training sources were not modified.
