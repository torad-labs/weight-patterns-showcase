# Where the Stock weights change organization

The candidate was selected **before** reading the new influence results. The previous [all-block weight census](../stock-regulatory-relationships/weights-read.md) distinguished the raw size of an FFN writer from its learned output gain, and a raw query column from its effective read after the attention input gain. The association was between *small* writer gains and *strong* effective next reads; not a claim that two scalar gains multiply to one.

| Receiving block | Previous writer vs. effective query rank correlation | Query projection outputs | FFN hidden width | Actual source of K,V |
|---|---:|---:|---:|---:|
| 13 | 0.733 | 2,048 | 6,144 | 13, own sliding-window bank |
| 14 | **0.444** | 4,096 | 6,144 | 14, own global bank |
| 15 | **0.935** | 2,048 | **12,288** | **13**, first later windowed read |
| 16 | 0.924 | 2,048 | 12,288 | **13**, same bank, different reader |
| 19 | 0.741 | 4,096 | 12,288 | **14**, first later global read |

Block 14 is the minimum of the 34 genuine adjacent correlations. These ranks refer to the common 1,536-dimensional residual indices and include the learned next input gain times the norm of the actual query column. The source program re-reads the raw query matrices and both gain vectors for 14, 15, 16 and 19 and compares them exactly with the retained census. It also reads the distinct output projection columns for all eight heads in each selected reader; the [weight record](weights-read.json) includes their per-head norms and all 35 layer layouts.

**Structural constant.** The GGUF reports 35 blocks, 20 shared-KV layers, eight query heads, one KV head, and a 512-position local window. The pinned engine maps each late consumer to the final earlier producer of the matching type. Local queries 15 and 16 therefore read the **same actual keys and values** from 13. The four prompt configurations have fewer than 512 positions, so window eviction cannot explain an apparent new-slot effect.

**Negative result.** Late K and V projection tensors are present in this GGUF. Their presence or norm is not evidence that the engine uses them to populate separate late caches. Likewise the gain correlation is not evidence that any particular coordinate mediates an interaction.

**Opportunity.** A single naturally occurring change to an earlier stored value constitutes the same upstream stimulus for readers 15 and 16. Each combines eight different learned output projections in the same residual basis. One scalar per head can therefore be tested against a single scalar for the whole write and against a change in the angle between two complete writes. Whether this happens with appreciable signals has to be read in the prefix experiment, not inferred from the weights.
