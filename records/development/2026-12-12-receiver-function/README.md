# Same geometry, different use

**December 12, 2026 · Gemma 4 E2B · Retrospective and local CPU counterfactuals.** [Research index](../../../reports/capability-geometry/README.md) · [Detailed block-19 study](../../../studies/04-round-2-overlap/runs/receiver-state-function/README.md) · [Data and methods](methods.md) · [Result inventory](result.json)

**A set of queries can keep every length and mutual angle and still read the same memory differently.** I rotated a family of recorded-state queries together and left the keys and values alone. On other questions than the one defining each rotation, the response to a fixed change of a stored value moved by **29.0%** for depth and **27.6%** for speed, using rotations derived from Harmony v1. Expressing the keys in the same rotated coordinates as the queries brought the original effects back to numerical precision.

That gives a concrete reason why matching geometry can fail. A query is used **relative to the keys it addresses**, not just relative to other queries. An earlier write is used relative to the residual arriving alongside it. Even a geometrically perfect match *inside* one family of activations can leave the functional relationship *across* two families wrong.

This is an intervention on local computation, **not** a demonstration that rotating queries caused Harmony v1's failed answers. The most direct historical comparison showed that the incoming states were already different before the late readers operated. Several intervening transformations were surprisingly similar when fed identical inputs.

## 1. What changed in historical execution?

### One word reversed which intervention worked

Two archived questions have identical numbers and differ at **one consumed prompt position**, the noun “block” versus “cart.” Both require **128 + 120 − 24 = 224 J** available and **160 J** to climb. The [retained answer tails](../2026-12-02-faraday-p2-probe/results/) show the following final calculations:

| Existing condition | Block, A06: available / required | Cart, B03: available / required |
|---|---|---|
| Stock | −16 / 176, NO | 384 / 160, YES |
| D1 | −16 / 176, NO | **224 / 160, YES** |
| Harmony v1 | 164 / 40, YES | 124 / 40, YES |
| Harmony v2 | **224 / 160, YES** | 384 / 160, YES |
| Harmony v2 with the original per-layer branches restored, separate [stage 1B arm](../2026-12-02-stage1b-relational-and-ple-ablation/stage1b2_ple_mask_p2_results.json) | 384 / 0, YES | **224 / 160, YES** |

The cart case is especially instructive. Stock's retained tail **already mentions 224 J** before giving 384 J as the available energy. D1's tail carries 224 J into the answer. That is consistent with a change in use or reporting; it does not establish that D1 repaired the downhill arithmetic on this example. In the recorded deeper-drop condition D1 still reported 104 J rather than 264 J for the cart. Harmony v2 got all three recorded block summaries right, but missed the cart base question. These are exact final fields, not a verification of every intermediate operation.

The branch restoration repaired **seven** previously non-exact summaries and lost **one** of v2's three exact ones. The edited per-layer branch weights thus helped one case and hindered others in the archived comparison. Restoring 105 tensors at once does not locate the effect at one gate, and it is not the same intervention as altering the response of one branch locally.

### Keep the original successes in the denominator

[Paired outcomes](paired-outcomes.json), using the original P2 exact-base labels. Of sixteen formulations, eight had exact Stock summaries. Four formulations are noun variants of other cases. A non-exact result includes an incomplete or unparsed answer, not necessarily an identified arithmetic mistake.

| Condition vs Stock | Newly exact | Stayed exact | Lost exact | Non-exact in both |
|---|---:|---:|---:|---:|
| D1 | 1 | 8 | 0 | 7 |
| a2-path | 2 | 4 | 4 | 6 |
| subspace v2 | 1 | 3 | 5 | 7 |
| Harmony v1 | 0 | 0 | 8 | 8 |
| Harmony v2 | 3 | 0 | 8 | 5 |

**Correction to the earlier reading of Carbon's stage 4.** In the [separate 1,792-token comparison](../2026-12-02-stage4-crossdomain-primitive-organization/stage4b_zone_isolation_results.json), the three late attention-output projections removed two *subtraction markers*, not two verified subtraction mistakes. The [counter](../2026-12-02-stage4-crossdomain-primitive-organization/stage4b_split_instrument_zones.py#L112) recognizes a particular numerical result. On A06, −16 became **104**, still missing the 120 J descent gain. On A08, −11 became **0** in the tail, which the parser left unset; the correct value was 289. Neither became exact. The real gains were A05 and A07, offset by losses B01 and C01. Exact base answers stayed **8/16**. The restored A07 requirement (−24 to 150 J) is real. I do not pool this panel with the earlier generation settings.

## 2. Why one matched projection did not guarantee a repair

The [native timeline](timeline.json) follows the original and four stored edits at six downstream boundaries, only through the input predicting the first unequal output. On the block question, the original had 60 J available but asked for 120 rather than 90 J. B failed, while A, C and D1 corrected that requirement. All said NO. B and D1 changed the same matrix by nearly the same relative norm, **0.04454% vs 0.04522%**. Their intended donor construction is not proof of equal realized BF16 vectors.

| Measured change relative to the original at that boundary | A | B | C | D1 |
|---|---:|---:|---:|---:|
| Block, design prediction 235: projection | 0.9191% | **0.9548%** | 0.8858% | 0.9185% |
| Same prediction: final normalized state | 0.0580% | **0.0587%** | 0.0574% | 0.0548% |
| Block, first changed prediction 269: projection | 0.7212% | **0.0697%** | 0.6623% | 0.4503% |
| Same prediction: final normalized state | 0.1522% | **0.0126%** | 0.1379% | 0.0934% |
| 4 kg control, A's first changed prediction 438: final normalized state | 0.6315% | 0.0421% | 0.1088% | **0.4451%** |

B moved the anchor **more** than D1. At 269, D1's projection change was **6.46 times B's**. B matched or exceeded D1 on only **32/270** shared predictions at the projection. The distinction was not confined to a single specially selected instant. Nor was the successful instant D1's peak: its projection change at 269 ranked near the **9th percentile** of that prefix.

There is no simple threshold. On the 4 kg case, D1's final-state change at 438 was almost five times its change at the repaired block fork. The whole 665-token continuation remained identical, including the original contradictory intermediate statements. In the separate **already correct** block control, D1 preserved all 450 tokens despite a peak final-state change of **0.907%**. On the sled, A, C and D1 corrected 50 − 40 to 50 + 40; B did not. There is no retained B projection timeline for that sled in this comparison.

**What could actually be compared in direction?** The archive has three pairwise distances for Stock, A and C. Their projected displacement cosines at the block and sled forks were **0.996** and **0.997**. At the 4 kg fork they fell to **0.764**, and the downstream final-state cosine was **0.934**. C was expressly designed using those positive and protection contexts, so this is not independent transfer. The B/D1 archive does not supply the third distance; I did not infer a cosine from their two lengths. [Source and calculation](history.py) · all paired events

## 3. A related output space is not a message

Carbon's [stage 4D audit](../2026-12-02-stage4-crossdomain-primitive-organization/stage4d_rigor_and_historical_audit.json) asks whether the edits put disproportionate energy into related output directions. The [calculation](../2026-12-02-stage4-crossdomain-primitive-organization/stage4d_rigor_and_historical_audit.py#L75) squares directional overlaps. It cannot identify the sign of the action, its magnitude on one actual read, or what the receiving block does with it. It uses up to 32 modes and a sampled gain-weighted output reference; **2.854×** for Harmony v1 is an average enrichment, not percent alignment or a causal effect. Input overlap below its reference on average does not mean orthogonality at every matrix: Harmony v1's **19a input** figure is **2.027×**.

At block 19 I applied each existing output-map difference and the archived symbolic map to the **same** retrieved mixtures. Nothing was refit or recombined. The raw action is before normalization and the next feed-forward branch. [All signed comparisons](same-read.json)

| Physical intervention | 19a output enrichment vs symbolic | Median signed cosine of the two actions at prompt end | Physical action / original projection length |
|---|---:|---:|---:|
| iter1 | 4.191× | +0.0001 | 0.334% |
| iter3 | 3.630× | −0.0136 | 0.471% |
| Harmony v1 | 3.261× | +0.0067 | 4.312% |
| Harmony v2 | 2.741× | −0.0271 | 1.240% |

The positive overlap and the near-zero signed actions can both be true. The comparison does not determine how the symbolic edit acts on symbolic inputs. It shows why its weight-space overlap cannot be read as delivery of an identical correction in these physics contexts.

**A separate native cross gives the same warning.** On two genuine repairs, one partial repair, one persistent failure and two prior numerical successes, the local iter3 contribution at 19a had almost the same length, **0.145–0.147**, at the last prompt input. It **partly opposed** the effect inherited from the new query and memory on all six. The same happened with iter1, including where it failed. Neither “it fired” nor “it canceled part of the incoming change” identified success. [Native decomposition](../../../studies/04-round-2-overlap/runs/receiver-state-function/README.md)

## 4. Does the same delivered signal have the same function?

**The answer depended more on the receiving event than on the question at a matched event.** I took an actual Stock memory mixture, calculated the post-normalization write difference produced by an existing alternative projection and supplied those exact 1,536 numbers at different saved Stock states. With Harmony v1 prompt-end writes, the next feed-forward responses had median cosine **0.993** at the ends of other prompts versus **0.287** at the speed position in their own prompts. With BF16-rounded matrix operands the figures were **0.984** and **0.285**. The identity of the incoming signal cannot explain the difference. Changing the receiving feed-forward weights alone had much less effect in this particular cross. The early and late positions also differ in prefix and token, so the result does not isolate time as the cause. [Complete grid and precision controls](../../../studies/04-round-2-overlap/runs/receiver-state-function/README.md)

### Preserve the entire configuration, then look at a real memory read

**First, translate.** At prompt end after feed-forward block 20, take the displacement from Stock to Harmony v1 on one existing P2 problem. Add it unchanged to all eight Stock states from the earlier four-configuration panel. Repeat for each of the sixteen P2 sources. Every between-state difference remained identical. Hold the reader's weights, each recipient's keys, and the two versions of the tested value fixed. Measure how much replacing that single earlier value with its depth- or speed-mate changes the block-21 attention write, before and after the translation.

The depth effect changed by **29.05%** in pooled vector norm; the speed effect by **27.58%**. Holding the per-layer embedding write fixed at baseline gave **29.15%** and **27.87%**. So the intervening gated branch was *not necessary* for this particular sensitivity. That is a limit on the attractive gate explanation. [Translation and branch controls](memory.json)

**Then, rotate.** A translation preserves pairwise differences but changes length from the origin. A stricter test took the actual old and shifted query directions of one endpoint, used their per-head rotation on the other three endpoints in that wording, and left the memory unchanged. This preserved all query lengths, pairwise distances and inner products within that family. With each reader's fixed keys, the value effects still changed. With the same rotation applied to the keys in that head's dot products, the original influence returned.

| Rotation plane from | Angle from | Depth influence: relative vector change | Speed influence: relative vector change |
|---|---|---:|---:|
| D1 | D1 | 0.57% | 0.41% |
| Harmony v1 | Harmony v1 | **29.04%** | **27.58%** |
| Harmony v1 | Harmony v2 | 10.37% | 10.72% |
| Harmony v2 | Harmony v1 | 24.86% | 29.59% |
| Harmony v2 | Harmony v2 | 9.09% | 12.02% |

The median head rotations were **0.13°, 10.47° and 3.39°** for D1, v1 and v2. Much of the v1/v2 difference followed the **size** of the rotation when measured angles were exchanged. Direction still mattered: the two planes affected depth and speed differently at the same angles. This control changes query geometry relative to keys, not weight factors. The D1 changes are small and relatively sensitive to rounding.

The percentages measure **vector difference, not percentage lost**. For example the median *length* of the depth effect under the v1 rotation was **80.9%** of its original length. Each row comprises 16 source shifts × eight receiving histories × three other anchors, not 384 independent experiments. Across both precision readings the maximum absolute query inner-product error was below **5 × 10⁻¹³**. Co-rotation restored the signal within **1.3 × 10⁻¹⁴** in norm. The restoration is a required algebraic control, not an empirical discovery. [Frame control](frame.json) · [Proof](Frame.lean)

**Why it works.** The score difference for keys \(k_i,k_j\) is \(q^\top(k_i-k_j)\). Rotating queries preserves their mutual angles but can change that expression. Rotating both sides together preserves it. In a multi-query reader the co-rotation is a per-head coordinate control on the same shared bank, not an alternative physical cache. The experiment measures how large this effect is with actual learned queries, memories and intervention-derived rotations. It does not show that model training performs a rigid rotation.

**Unexpected exception, found after the comparison.** All 288 v1 crosses whose shifts came from the twelve compact P2 formulations weakened the depth effect. Of the 96 using the four narrative sources, **69 strengthened it**. Every speed effect weakened. The same split appeared with rounded operands and was visible before constructing the rotations. This is about the *source* of the shift: recipients are unchanged. Narrative wording, numbers and prompt length vary together. It is not a causal attribution to prose style. [All source strata](result.json)

## 5. What is special about Harmony v1, and what is not?

The archived P2 responses show something stronger than a general claim of “collapse.” At the end of the prompt after feed-forward block 20, v1 retained **83.5%** of Stock's spread between problem states but only **30.5%** and **44.8%** of the measured feed-forward turn responses to more descent and more friction. At block 34 the spread was **111.5%** of Stock while those responses were **43.7%** and **42.4%**. Spread can return without the controlled sensitivity returning. These are different quantities, not a partition of one variance. [All 35 blocks, both sites](profiles.json)

At the fixed assistant scaffold, **92.9%** of v1's squared displacement at block 20 was common across questions. The corresponding v2 figure was **93.5%**, so that fraction alone cannot diagnose failure. The relative displacement magnitude was **24.9%** of Stock for v1 versus **10.1%** for v2. Across the questions, their centered states pointed along Stock's centered configuration with cosine **0.571** versus **0.949**.

In a local reconstruction, applying each v1 shift uniformly changed the next centered queries by a median **13.9%**. Supplying the *actual question-specific* v1 states to the unchanged Stock receiver changed them by **89.5%**. Using v1's receiver as well gave **89.4%**. Those are alternative crosses, not additive fractions of blame. This makes the smaller, question-dependent component worth distinguishing from the large common shift. The incoming state was already sufficient for a large change at this site. The separate [D1 pulse crosses](responses.json) give another negative: large changes in a small gated branch were often diluted by the skip connection. [Controlled translations](translations.json)

**My interpretation.** The evidence favors checking what a write does to specific relationships in its actual context, not whether it lands in a familiar output space. At the same time, the effects of a nearly uniform displacement and the changes in which operands remain distinguishable are different. The historical outcomes do not establish that either one alone caused Harmony v1's failures. No repair direction was fit, no metric was optimized and no new answer was generated.
