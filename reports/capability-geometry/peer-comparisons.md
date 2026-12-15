# What the independent comparisons add

[Research index](README.md) · [Our memory and execution experiment](../../studies/04-round-2-overlap/runs/repair-memory-use/README.md)

These are the peer reports discussed or received during the investigation, not six more experiments by this researcher. They are linked to preserve the source of each comparison. I checked the reported contrasts against the reports, not against a new run. The same checkpoint or questions appearing in two reports do not create a new replication.

## Registering a change versus distinguishing two operations

Our [four-configuration study](../../records/development/2026-12-02-frozen-panel-relationships/README.md) found similar block-20 responses to a deeper descent before opposite arithmetic. The peer's [stage 1A](../../records/development/2026-12-02-archive-relational-discovery/README.md) measured a different relationship: the similarity of two *stages of one execution*. At feed-forward block 33, the average cosine between the pre-descent and pre-friction turns was **0.392** for addition followed by subtraction versus **0.588** for subtraction twice. That makes reuse of the wrong operation a possible explanation even when the model registers the operand. Different examples and observation times prevent localizing a failure between blocks 20 and 33.

**Correction to the conversation.** I previously quoted 0.929 without distinguishing the two stage pairs. The [stage 1B report](../../records/development/2026-12-02-stage1b-relational-and-ple-ablation/README.md) gives two different held-out rankings on 15 clean and 14 wrong examples:

| Pair compared at block 33 | First half | Other half |
|---|---:|---:|
| First stage → before descent (`S1` vs `S2_pre`) | 0.9762 | **0.9286** |
| Before descent → before friction (`S2_pre` vs `S3_pre`) | 0.9429 | **0.8952** |

The numbers are areas under the receiver operating characteristic curve, a measure of ranking separation, **not** proportions of repaired answers. The second row is the comparison relevant to applying subtraction twice.

## What can be localized?

- **Per-layer embeddings.** Stage 1B also reports that restoring 105 per-layer embedding tensors to Stock in Harmony v2 changed the Faraday base count from **3/16 to 9/16**. That intervention changes multiple paths. It does not isolate coordinate 1207, its normalization term or gate 53.
- **The last memory writers.** [Stage 1C](../../records/development/2026-12-02-stage1c-split-neck-interaction/README.md) reports **6/16** for edits through block 12 and also **6/16** through block 14. The compact block subset went from **5/8 to 1/8** while other subsets improved. The same total can hide different effects on wording. This was a regional weight comparison, not an exchange of identical memory contents.
- **Symbolic ordering.** [Stage 2](../../records/development/2026-12-02-stage2-nonphysics-capability-discovery/README.md) reports that a successive-operation comparison prominent at a late feed-forward block in physics was more informative at attention sites in a queue task. [Stage 3](../../records/development/2026-12-02-stage3-primitive-double-dissociation/README.md) separates computing the updated order from consulting the current rather than stale order. The two opposite operation edits yielded **16/24** versus **6/24** correct orders; the live-versus-stale readings were **18/23** and **17/22**. The eligible denominators differ. Selective effects in those arms do not imply the edits combine independently in generation.

## What counts as unchanged retrieval?

[Stage 4](../../records/development/2026-12-02-stage4-crossdomain-primitive-organization/README.md) reports that editing just the attention output projections of blocks 19, 20 and 21 reduced recorded descent subtraction errors from **2 to 0**. The compact block subset improved **4/8 → 6/8**, but the whole physics panel stayed **8/16**: the other two subsets declined from **3/4 to 2/4** and **1/4 to 0/4**. The full ten-matrix edit's **11/16** is a different arm.

**December 12 case-level correction.** The two vanished subtraction markers did not become two correct answers. A06 still missed its descent gain and A08's zero was unparsed. A05 and A07 became exact while B01 and C01 lost exactness. The [receiver investigation](../../records/development/2026-12-12-receiver-function/README.md) checks those individual records and tests what the same signal does in different states.

The distinction from [D1](../../studies/04-round-2-overlap/runs/repair-memory-use/d1-reanalysis.json) is experimental. With the same consumed history, a first change at block 19's output cannot change the earlier memory producers. It **can** change what later readers receive and therefore how they query the bank. In D1, the input to the **only** edited projection was measured unchanged at every recorded shared-history prediction. An unchanged bank, an unchanged attention mixture and an unchanged answer are three separate claims.

The peer's cross-domain attention examples and output-space alignment suggest that different inputs could lead to related downstream changes. The reports do not establish that the highlighted heads implement the same rule across domains, or that maximizing their alignment would repair one. The [original stage 4 record](../../records/development/2026-12-02-stage4-crossdomain-primitive-organization/README.md) retains the other domains, negative controls, reversals and weight comparisons.

## Independence and communication

Six research notes were sent to the peer during the work: the first weight observation, the denominator split, selective sensitivity, interacting writes, natural memory use and the repair crossover. The transcript records delivery for the split, sensitivity and natural-memory notes; it records queuing for the other three. Queuing is not confirmation of receipt. These exchanges did not direct the peer's experiments, and the peer's findings were not used as labels for ours.
