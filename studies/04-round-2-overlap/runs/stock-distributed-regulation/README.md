# One residual change alters how the next feed-forward block reads attention

**Finding.** With the same incoming residual change and the same attention write, the first made block 21's feed-forward response to the second **21% larger** at the original operating point, but **16% larger** after removing coordinate 195's contribution to block 20's output normalizer. In native CPU execution the amplification fell on seven of eight histories. The residual's **length and direction had opposing effects**: shortening it amplified the attention write; turning it at fixed length attenuated the write. The change *between* operating points was predominantly a change in the length effect. Changes of the size and direction associated with the panel's actual depth variations did **not** show comparable amplification in smooth arithmetic.

This is a finite causal result about two signals meeting at one receiver, not a repair, a behavioral outcome, or evidence of a capability specific to 195. The three whole branch writes changed how they aligned much less than this conditional gain might suggest.

## What was held fixed

Eight unedited Stock prompt histories represent **four configurations in two wordings**, not eight independent discoveries. Each comparison used the same consumed prompt, prior keys and values, weights, and 1,536 residual coordinates. At the FFN20 output, the operating-point intervention removes only 195's squared contribution to the RMS denominator, holding its own emitted scalar fixed. It changes the other writes, not the weights.

A **separate** full probe muted 195's direct write at the original operating point. Its native downstream effects supplied two vectors: the change entering block 21 through the residual stream (`U`), and the change in block 21's actual attention write after reading the cached history (`V`). At each operating point, the feed-forward receiver `H` got both of those **same vectors**, separately and jointly, against its own baseline `B`. The measured ratio was:

> **K = length of H(B+U+V) − H(B+U), divided by length of H(B+V) − H(B).**

Thus K = 1.21 means that the presence of U made the *response to V* 21% larger. It does not mean that the entire block's output grew 21%. An affine receiver gives K = 1; a common rescaling of all receiver outputs at either operating point cannot change its K. An **input-dependent** normalization can, and here it did.

| Arithmetic, full probe at FFN21 | Median K, original | Median K, remove 195 denominator | Median paired change | Decreased |
|---|---:|---:|---:|---:|
| Native CPU | 1.2114 | 1.1558 | −0.0596 | 7/8 |
| Smooth replay, stored Stock weights | 1.2127 | 1.1609 | −0.0518 | 8/8 |
| Replay with BF16-rounded matrix operands | 1.2161 | 1.1552 | −0.0592 | 8/8 |

All changes are computed **within** a prompt before taking their median. Removing 1207's denominator term instead, while keeping the same full-195 probe vectors, gave native K = **1.1848**, down on 8/8. This was not an effect unique to setting 195's denominator share to zero.

## Why the relationship changed

The four-input experiment above was declared before capture. The choice to focus on this gain and the following localization were **post hoc**. The [localization declaration](conditional-declaration.json) was written after seeing K and before measuring the new corners. The [signed endpoint results](conditional-geometry.json) and 64 new native writes are separate from the original evidence.

**Cross the residual's length and direction.** At each operating point, take the length and direction of B or B+U independently, then add exactly the same V to each of the four resulting baselines. Native measurements reused the earlier two corners; only the length-only and direction-only corners and their V pulses needed new endpoint decodes. Entries are median response lengths relative to the no-U response:

| Native FFN21: what changes before adding V? | Neither | Length only | Direction only | Both (K) |
|---|---:|---:|---:|---:|
| Original operating point | 1.000 | **1.410** | **0.884** | 1.211 |
| Remove 195 denominator | 1.000 | **1.344** | **0.858** | 1.156 |

Originally U shortened the residual to **70.56%** of its old length and turned it **23.17°** (medians). After the denominator change the identical U shortened it to **73.45%** and turned it **22.82°**. The attention write therefore encountered a smaller input RMS in both cases, but by less in the second. The inverse length ratios alone were **1.4173** and **1.3615**; the measured gains at the smooth normalized FFN input were **1.4175** and **1.3615**.

To keep the accounting independent of which change goes first, average the length increment over both directions and the direction increment over both lengths. These contributions add to K − 1 **per endpoint**, with the interaction shared equally ([exact accounting](Conditional.lean)). This is one explicit allocation of the finite cross, not a unique partition of the network's causes. Across operating points the native length contribution fell on **8/8** (median **−0.0520**); the change in the direction contribution had both signs (median **−0.0076**). The smooth read gave **−0.0523** and **+0.0004** respectively. Direction mattered within each state; a change in that direction effect did not explain most of the difference between states.

| Wording | Speed, depth | Original K | Changed K | Change from length | Change from direction |
|---|---|---:|---:|---:|---:|
| Channel | 5, 1 | 1.2144 | 1.1432 | −0.0542 | −0.0170 |
| Channel | 5, 2 | 1.2399 | 1.1739 | −0.0543 | −0.0117 |
| Channel | 7, 1 | 1.2446 | 1.1565 | −0.0692 | −0.0190 |
| Channel | 7, 2 | 1.2056 | 1.1664 | −0.0405 | +0.0012 |
| Reordered | 5, 1 | 1.1832 | 1.1390 | −0.0418 | −0.0024 |
| Reordered | 5, 2 | 1.1853 | **1.1913** | −0.0205 | **+0.0265** |
| Reordered | 7, 1 | 1.2199 | 1.1445 | −0.0609 | −0.0145 |
| Reordered | 7, 2 | 1.2083 | 1.1552 | −0.0497 | −0.0034 |

**Follow V through the receiver.** The smooth stage readings below use the original stored weights and the F32 values installed natively. Each row measures the conditional gain at that stage; these ratios are not additive shares of a cause.

| Stage in FFN21 | Original K | Changed K | Median paired ΔK |
|---|---:|---:|---:|
| Input RMS normalization with learned gain | 1.4175 | 1.3615 | −0.0559 |
| Gated hidden product | 2.0491 | 1.8931 | −0.1560 |
| Raw down projection | 2.0640 | 1.9031 | −0.1608 |
| Raw output multiplied by learned post gain | 2.0542 | 1.8967 | −0.1574 |
| Actual post-normalized write | 1.2127 | 1.1609 | −0.0518 |

The internal change was **larger and less purely radial** than the emitted change: at the raw down projection the paired length and direction contributions changed by −0.0791 and −0.0818; at the normalized write, by −0.0523 and +0.0004. To distinguish normalization from a coincidence of stage lengths, hold each divisor at its corresponding no-U value (B for V absent, B+V for V present). **Holding just the input divisor** reduced the smooth final paired change from **−0.0518 to −0.0048** (K 1.0192 → 1.0144). **Holding just the output divisor**, leaving the input and hidden computation alone, exposed **−0.1569** instead (2.0540 → 1.8969). The input normalization generated most of the measured contrast under this control; output normalization suppressed much of the intermediate contrast. These are interventions in the smooth reconstruction, not separate native clamps.

## What survives a different attention signal or a smaller dose?

| Smooth FFN21 probe | Median original K | Median changed K | Median paired ΔK |
|---|---:|---:|---:|
| Full residual and attention changes | 1.2127 | 1.1609 | −0.0518 |
| Same full residual; depth-derived attention direction at the original attention length | 1.1991 | 1.1501 | −0.0495 |
| Both full-probe directions, shortened to the respective depth-edge lengths | 1.0063 | 1.0051 | −0.0013 |
| Actual depth-edge pair, at its own lengths | 0.99996 | 0.99997 | +0.000006 |

The alternative attention direction was almost perpendicular to the full one (absolute cosine at most 0.126). At equal length it gave modestly different amplification, but nearly the same contrast between operating points. **Size mattered more here than a special attention direction.** Full U was 33.36–33.63 residual units, roughly 42–44 times the length of V. Depth-derived U was 0.90–1.21 units, only 1.88–2.38 times V. A depth-edge pair means the downstream responses to substituting the measured depth-mate FFN20 merge in the same history; it is not a claim that entire prompt histories were interchanged.

The small-dose **native** depth-edge FFN21 K did move (1.0142 → 0.9834, 6/8 decreases). The full mixed response was 13.37% → 15.41% of the summed single-response lengths natively, 12.83% → 15.09% with BF16 operands, but only 0.61% → 0.56% smoothly. At the *next per-layer receiver*, when U and V were the actual attention and feed-forward write changes, the smooth full-probe K was only 1.00083 → 1.00111, and the native depth mixed response was 24.83% → 23.40% versus 0.25% → 0.26% smoothly. The native computation is real. Its small finite differences do not establish comparably large smooth interactions or which representation a task uses.

## Did the complete branch writes start reinforcing or canceling differently?

For the full-195 probe at block 21, median paired changes in cosine were **+0.0030** (attention–feed-forward), **+0.0100** (attention–per-layer), and **−0.0010** (feed-forward–per-layer). Giving each branch its actual new response length but keeping its old direction missed only **+0.042%** of summed individual squared lengths in the net squared response. With the entry pulse to block 21 fixed, the corresponding direction-only term was **−0.065%**. These are signed changes in interference, not the percentage of the whole network that changed.

There were consistent sign flips downstream, but from nearly perpendicular vectors: at block 22 attention–per-layer went +0.0063 → −0.0039 on median (8/8 flips); at block 27 attention–feed-forward went +0.0046 → −0.0090 (7/8). Across blocks 21–34 the full-probe median direction-only term stayed between −0.67% and +0.62% on the propagated path. The depth-edge term at block 34 was larger (−3.23%) and shrank to −0.21% with the original entry pulse held fixed. These blocks form one depth profile, not independent replications. [All layers and both controls](tables.md) · every full-dimensional Gram measurement.

## Scope, controls and reproduction

- The original [declaration](declaration.json), [protocol](protocol.md) and [Lean identities](Coordination.lean) cover 560 CPU endpoint decodes, probes at original, removed-195, removed-1207 and depth-mate-share states, and two fixed-vector receivers. [Primary result](result.json) · [native four-corner responses](fixed-pairs.json) · [per-endpoint precision comparison](fixed-pair-precision.json).
- Repeating the same endpoint, writing back its original activation, checking upstream drift, and checking the native residual additions all gave **exactly zero discrepancy** on the primary arm. The fresh CPU endpoint differed from the archived GPU/prefill FFN20 merge by **0.408–0.685%** in relative norm; comparisons use matched fresh CPU baselines. A missing optional timer prevented the first launcher from loading a model; it is not counted as an experiment.
- The post-hoc read used eight prompt prefills and **64 additional** CPU endpoint decodes against the same pinned Linux engine; it did not repeat the 560. Unpatched upstream sums in the new crossings matched the saved receiver baselines exactly. Rounding the installed F32 inputs changed the requested V by at most 0.00084% in relative norm. Reassembling the primary K values from the saved corners agreed to within 3.4 × 10⁻¹⁵. The recorded 9.84 GiB peak RSS belongs to this follow-through only.
- [Native wrapper](endpoint.cpp) · [primary capture](read_native.py) · [primary reduction](analyze.py) · [post-hoc source](conditional_read.py) · [source and input hashes](conditional-declaration.json) · primary, reduction and post-hoc Recorder streams. For reproduction, the post-hoc script takes the verified archive member root, trusted gguf-py directory, fresh output directory and native CPU thread count, in that order; run the round-two verifier first.
- No GPU intervention, training, model edit, answer generation, logit readout, or assessment of correctness. Nothing here identifies a physics operation, a repair, or a general capability mechanism. In particular, gate unit 53 from the [earlier query experiment](../stock-regulatory-relationships/README.md) was **not** identified as the cause of this result.
