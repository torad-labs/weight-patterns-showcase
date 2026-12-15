# The same memory write can matter differently to two successive readers

**The strongest selective effect was on the reading side.** As the unedited model moved between real prompt states, two successive blocks changed how strongly they used the *same earlier stored value*. Holding the old memory fixed and applying the next actual queries often made one reader more responsive while the other became less responsive. Holding the queries fixed and just adding the new memory item usually attenuated them together. The difference persisted when the queries had the same positional phase and the same length per head.

This is not a claim about arithmetic success, and the signals are not model answers. **Representation** is the stored vector. **Influence** is the change in a downstream write caused by replacing that vector with the one the model actually produced on its one-operand mate. **Regulation** is the change in that *same influence* at another receiving state. Reading a large activation, or observing that two unmodified activations correlate, would not establish the last two.

## What the unmodified weights say

The association between small outgoing FFN gains and strong effective query reads hit its lowest adjacent rank correlation at block 14 (**0.444**), then rose to **0.935** at 15 and **0.924** at 16. At 15 the feed-forward width doubles, from 6,144 to 12,288. Crucially, attention readers **15 and 16 have different query and output weights but share the exact same keys and values written by block 13**. The first later global reader, 19, uses block 14's separate bank. This structure chose the comparison; the correlation alone does not explain it. [Weight census and engine mapping](weights-read.md).

Another weight fact explains why a query's direction could change so much without its length moving: **every one of the 35 learned query-normalization gain vectors was constant across its coordinates** in this Stock pack. The constant at 15 and 16 is 0.9921875. With 256 coordinates per query head, RMS normalization puts its length almost exactly at 0.9921875 × √256 = **15.875**. Across the captured natural states, the maximum adjacent relative length change was **2.22 × 10⁻⁷** at 15 and **2.00 × 10⁻⁷** at 16. These are the *per-head query* gains, not the nonuniform *input-coordinate* gains used in the reciprocal census. [All 35 gain vectors' ranges and the measured query lengths](query-norm-weights.json).

## A concrete natural transition, then its causal split

Each wording contains four physical configurations with matching positions. Changing speed changes just one input position; changing depth changes another. At that position we replaced only the cached **value** with its measured Stock value from the mate, retaining the keys and other values. We then measured the finite response at **every** later position. Each reader's query and input skip were clamped to a natural captured state so that a changed response at reader 15 could not masquerade as a direct memory read at 16. The diagonal no-op was bit exact. No coordinate was muted and no signal was amplified to make it visible.

For the reordered 5 m/s, 1 m prompt, the depth value was stored at position 23. As the model advanced to 24, the following are the **native response lengths to that one fixed value change**, in residual units:

| Receiving state | Reader 15 | Reader 16 |
|---|---:|---:|
| Previous query, previous memory (natural) | 1.891 | 4.703 |
| Next query, **same previous memory** | **1.961** | **2.080** |
| Next query, next memory (natural) | 1.529 | 1.897 |

At fixed memory, reader 16 lost **55.8%** of its response while reader 15 **gained 3.7%**. Adding the new slot then weakened both. Looking only at the two natural endpoints would miss the opposing query effects; calling those endpoints an opposed response would also be wrong. This example had the largest signal-weighted change in the relative strengths of the two readers in the smooth fixed-memory read. It illustrates the mechanism and is not an estimate of its typical size.

The angle can change as well as the division of strength. On the reordered 7 m/s, 1 m depth probe at position 25, the cosine between reader responses went **+0.0460 → −0.0604** at fixed memory and to **−0.0626** in the next natural state. The independent smooth fixed-memory reconstruction gave **+0.0422 → −0.0584**. The sign crossed zero, but the vectors were near perpendicular on both sides: this was not a switch from strong agreement to strong opposition. The two readers are at different blocks; these cosines are not a physical sum of two simultaneous writes.

## How widespread was the selectivity here?

There were **2,360 eligible position–source comparisons** on eight related histories (four physical configurations, two wordings). They are repeated observations, not 2,360 independent replications. Weight is the smaller before/after product of the two response lengths: angles associated with a vanishing signal do not get a full vote. “Opposite” means one response length rose while the other fell. “Switched” means which reader responded more strongly changed.

| What changed? Native readers 15 and 16 | Weight with opposite gains | Weight with stronger reader switched | Mean absolute cosine change |
|---|---:|---:|---:|
| Natural previous → next receiving state | 33.2% | 25.1% | 0.0262 |
| Actual query states, past memory fixed | **53.4%** | **19.5%** | **0.0278** |
| Just the new slot, next queries fixed | 3.5% | 6.3% | 0.0053 |

The fixed-memory opposite-gain share ranged from **38.7% to 86.6%** across the four wording/operand groups. These are signal weights, not percentages of tasks or even unweighted position counts. Opposite signs alone can occur for arbitrarily tiny changes; the independent magnitude statistic (the sine of the angle between the two before/after length pairs, zero under a common scalar) was **0.157** natively at fixed memory against **0.0366** for the slot alone.

**The unpatched four-corner panel gave a smaller answer to a different question.** Changing speed 5→7 at each depth, or depth 1→2 at each speed, changed the relationship between complete native reader writes by a pooled **0.0075** in weighted absolute cosine; within attention–FFN pairs the range across the three receivers was **0.0071–0.0109**. All four executions in each contrast were natural and all pathways could change. One stored value is not the whole operand response, and the larger fixed-memory effect does not imply a wholesale change in normal task execution. [Panel measurements](all-natural-panel.json).

## What changes when an actual memory item arrives?

At fixed query, a new slot of attention probability a leaves each earlier slot **1−a** times its previous probability in that head. An older stored-value difference therefore loses that same fraction before the heads are combined, independently of the *new value's content*. The measured single-head identity held to **5.6 × 10⁻¹⁷** in double precision; [the algebra](MemoryRead.lean) is not itself evidence of a large empirical effect.

Different heads paid different fractions. Their learned output directions for the actual source pulses were not collinear: across cases the median participation ratios of the eight projected vectors were **6.45**, **6.90**, and **4.59** in readers 15, 16, and 19. After the projections combine, even the best separate scalar for each position left **5.35%, 8.43%, and 7.86%** of the respective new pre-RMS response norms unexplained (pooled RMS residual, learned coordinate gain included). Yet the relationship between the **two whole readers** shifted relatively little: mean absolute cosine change **0.0033** before output RMS in smooth calculation; **0.0035 smooth / 0.0053 native** in the emitted writes. A demonstrably non-scalar change to each individual vector need not substantially change the relationship between them. [Projected directions by head](head-directions.json).

Within each block the attention and following FFN writes really do add. In 15, changing only the slot gave **0.0102 native / 0.0067 smooth** weighted absolute change in their response cosine; the full natural receiving transition gave **0.0437 / 0.0445**. In 16 the corresponding slot-only values were **0.0089 / 0.0051**. This is evidence that a natural memory condition can modestly change the relationship between subsequent transformations, not merely the size of one response. The larger joint query/skip comparison does not isolate the query alone for the FFN. [All three readers and both precision readings](tables.md).

## Why the natural queries differ: direction, length, or positional rotation?

This follow-through was **post hoc**, prompted by the larger fixed-memory result. The [rule](query-declaration.json) was fixed before opening these phase/length cross results. It used no new native decodes. We replayed the same old cache and old value pulse: advance the old query's rotary phase alone; transport the new query content back to the old phase; then independently restore the old length or direction of every head. Query “content” here means the internal vector before positional rotation, not a semantic interpretation.

| Smooth fixed-memory query comparison | Mean absolute cosine change between readers | Change in relative lengths (mean absolute sine) | Weight with stronger reader switched |
|---|---:|---:|---:|
| Actual next query | 0.02759 | 0.15951 | 19.6% |
| One position of rotation alone | 0.00519 | 0.02770 | 1.7% |
| New content, old position | 0.02762 | 0.14407 | 16.5% |
| New content direction, **old position and old per-head lengths** | **0.02762** | **0.14407** | **16.5%** |
| New per-head lengths, old content direction and position | 2.5 × 10⁻⁹ | 1.0 × 10⁻⁸ | 0.0% |

These conditional comparisons do not add as causal percentages. At the strength-redistribution example, positional rotation alone would have **increased** reader 16's response from 4.71 to 4.89. The new content direction at the old phase and length instead gave **2.07**, close to the actual 2.08. In reader 16's head with the largest projected change, the probability placed on the same source slot fell from **0.406 to 0.126** at fixed phase. The stored value did not change between those two measurements; how the query read it did.

**What the reciprocal arrangement does not establish.** Rebuilding the queries with the actual Stock input gains, query matrices and normalization reproduced the captured queries with relative errors **0.077–0.085%**. In that reader-16 head, the source's log odds against the strongest *other* old memory slot changed by **−1.1230**; the weight reconstruction gave **−1.1232**. The exact sum over residual coordinates needed **212 of 1,536** for half its absolute contribution; the largest supplied **1.19%**. The absolute-contribution-weighted ranks of effective reader strength and small previous FFN writer gain were at the **52nd** and **52nd** percentiles, not concentrated at either extreme. Across the four illustrated reader/head contrasts, 204–214 coordinates supplied half the absolute mass. This is endpoint accounting with shared normalization divisors, not an independent causal attribution to those coordinates. It supports distributed query formation in the examples, not the claim that reciprocal gains caused the redistribution. [Full individual contrasts and odds accounting](query-regulation.json).

## Evidence and limits

- **Data:** one Stock checkpoint; eight aligned prefixes; all positions strictly after the corresponding changed operand; no generated continuation, vocabulary scoring, training, weight edit, GPU intervention, or new evaluation cohort. The position shift isolates the old-prefix/current-query case without giving the old row access to a future key. [Protocol](protocol.md) · [all-natural contrast](panel-comparison.md).
- **Precision:** native CPU cache was F16. The independent replay used its stored K,V precision, captured post-RoPE queries, and float64 softmax, output projections and FFNs with the actual learned weights. Unmodified/crossed base writes agreed within **0.23%** relative RMS. For the smaller finite pulses the pooled native/smooth direction cosines were **0.982–0.994 for attention** and **0.881–0.953 for FFN**; FFN magnitudes and fine differences are less certain. The native and smooth examples are shown separately. The phase read reproduced the primary smooth query endpoints exactly.
- **Provenance correction:** the first declaration used invalid output paths and prose in place of three source citations. Its verifier transcript reported 14 violations, although its launcher produced files. That attempt was preserved separately and not used. The corrected declaration reported **no drift before a fresh run of all 56 native prefixes** (eight ordinary captures and 48 controlled/no-op replays); the [admitted native record](native-checks.json) has zero no-op discrepancy on every prompt. No measurement from the rejected launch enters this report.
- **Reproduction:** [declaration](declaration.json), [native source bindings](source-bindings.json), [CPU capture](capture.py), [native callback](prefix.cpp), [finite-response reconstruction](analyze.py), [natural panel reduction](tables.py), [query read](query_read.py) and [its input hashes](query-bindings.json). The capture uses the verified local archive member root and trusted gguf-py path, in that order, followed by a fresh output directory. Analysis uses the reader path and output directory. Run the project verifier before each run. The position tables retain response sizes, angles, and head weights without decoding any answer.
