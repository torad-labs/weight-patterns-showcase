# A fixed write gets a different response at a different event

December 12, 2026 · Gemma 4 E2B · Read-only CPU analysis of existing histories · [Full investigation](../../../../records/development/2026-12-12-receiver-function/README.md)

**The same attention write had much the same effect on a different question at the same point in a prompt, but not at another point in the same question.** This is clearest with the large Harmony v1 write. With the original feed-forward weights, the median cosine of the branch responses was **0.978** across questions at like positions versus **0.335** across unlike positions in one prompt. Repeating the calculation with BF16-rounded matrix operands gave **0.872** and **0.327**. It was not just a length change. The cosine after including the unchanged residual path was **0.987** versus **0.583** in smooth arithmetic.

These are local comparisons at block 19, the first later reader of the global memory. They do not show that answering a question depends on this block alone. They do not measure an edit's success rate.

## What is being compared?

There are two independent sources of evidence here. The [eight Stock histories](../stock-natural-memory-regulation/README.md) include both the input to attention and the subsequent feed-forward write. They support a controlled cross. The [six development cases](../repair-memory-use/historical-audit.md) have independently read historical outcomes and actual common-history crosses of memory, queries and output weights. They show whether the local effect singled out successful execution. They are not the same population.

### Hold the signal fixed, change its recipient

I used each of the eight original histories at the position where speed changes between its two mates, where depth changes, and at the last input before generation. The 24 states are dependent. At each position, the original post-rotation query read the stored block-14 keys and values up to that position only. The [previous capture](../stock-natural-memory-regulation/native-checks.json) supplies the positions; the original engine uses a single shared global bank with eight query heads here.

For the same retrieved mixture \(m_i\) I measured

$$
s_i=N_0(W_{\rm revised}m_i)-N_0(W_{\rm Stock}m_i),\qquad
R_{ij}=F(x_j+s_i)-F(x_j).
$$

Here \(N_0\) is Stock's post-attention RMS normalization and coordinate gain. Only the *existing* projection changes in the first expression. \(x_j\) is the recorded skip plus the recorded Stock attention write entering feed-forward block 19. \(F\) is its gated, normalized branch, **without** the skip. Thus the signal delivered to the next merge is \(s_i+R_{ij}\). A fixed \(i\) means exactly the same 1,536 numbers for every receiving state \(j\). The alternative feed-forward maps were evaluated as functions on the same inputs, not installed into a model.

The response is compared to \(R_{ii}\). There are 168 other-question/same-event and 48 same-question/different-event ordered pairs per sender map, plus 24 own and 336 other/other controls. “Same event” means the same input role, not necessarily the same absolute position. The 56 prompt-end comparisons are a subset of the first 168.

| Signal from the stored projection | Median signal length: speed / depth / prompt end | Smooth branch cosine: same role / different role | Rounded operands: same / different |
|---|---:|---:|---:|
| iter1 | 0.047 / 0.042 / 0.100 | 0.979 / 0.284 | 0.131 / 0.066 |
| iter3 | 0.067 / 0.058 / 0.155 | 0.980 / 0.285 | 0.225 / 0.098 |
| Harmony v1 | 0.488 / 0.613 / 1.891 | 0.978 / 0.335 | 0.872 / 0.327 |
| Harmony v2 | 0.154 / 0.197 / 0.544 | 0.973 / 0.288 | 0.624 / 0.235 |

The strongest comparison does not require pooling unlike signal sizes. Take **only Harmony v1 prompt-end signals**. Deliver each unchanged to the other seven prompt ends: median response cosine **0.993** (**0.984** rounded). Deliver the same signals to the speed state in the original prompt: **0.287** (**0.285** rounded). In contrast, at the original 24 states, changing the receiving feed-forward weights from Stock to Harmony v1 with those same local writes gave **0.998** median cosine (**0.978** rounded). This is a local result about these states, not a claim that all downstream weights are interchangeable.

The nominally different Harmony v1 writes at the eight prompt ends were themselves remarkably alike: the squared norm of the mean times eight divided by the total squared length was **99.988%**. Harmony v2 was **99.992%**. These are projection-only actions on **Stock** reads. They are not the total change from either edited model. This similarity also held to a lesser extent for iter1 and iter3, so it cannot by itself explain v1's failure.

**Precision limit.** Reconstruction of unperturbed Stock attention and smooth feed-forward writes differed from stored native writes by **0.256%** and **0.192%** in relative pooled norm, respectively; rounded feed-forward operands gave **0.101%**. This does not guarantee small differences are accurate. For iter1 the median smooth-versus-rounded branch response cosine on own states was **0.381**; for Harmony v1 it was **0.978**. I would not interpret the small-write direction numbers as native effects. The large contrast persists across arithmetic readings. The different events also change token, position and prefix; the receiver was given only the resulting residual, so this does not establish a semantic or timing switch.

### On actual repairs, does the local write reinforce what came before?

In the [native common-history measurements](../repair-memory-use/geometry.json), compare the attention write with both memory and query changed but original output weights, first against Stock (inherited effect \(I\)), then against the fully revised write (local output effect \(D\), oriented toward the revision). The squared length of the combined change includes \(2D\cdot I\). The three archived lengths recover the signed cosine without guessing either vector. This is the input-first order; reversing the intervention order need not give the same decomposition.

| Last prompt input, iter3 | Later numerical outcome | Local length | Inherited length | Cosine of local and inherited |
|---|---|---:|---:|---:|
| expanded-020-h1 | repaired | 0.1462 | 0.3006 | −0.436 |
| expanded-087-h3 | repaired | 0.1446 | 0.3455 | −0.298 |
| expanded-034-h3 | correct energy carried, contradictory statement | 0.1463 | 0.3109 | −0.451 |
| discovery-05-channel-h1 | still wrong | 0.1466 | 0.3514 | −0.384 |
| discovery-01-channel-h1 | already correct | 0.1460 | 0.2839 | −0.433 |
| discovery-06-channel-h1 | already numerically correct | 0.1462 | 0.2462 | −0.431 |

**All six showed partial cancellation.** So did iter1 on the same questions, including its two failures where iter3 repaired the operation. The sign was negative in all 36 summaries: six questions × two comparisons × last prompt, final shared prediction and their containing sequence. These are not 36 replications. The local length varied little at prompt end; the largest was on the unchanged failure. A detector of “the edit fired” would not identify success.

The [matched replay](matched-history.json) is a separate arithmetic check: reconstructed local length / archived native local length ranged **0.9990–1.0078**. Use the three native lengths for the angles in this table, not the reconstruction's `local_inherited_cos`, which includes baseline reconstruction error. [Signed native results](result.json) · [All receiver summaries](receiver-summary.json) · All ordered comparisons.

## Provenance and reproduction

[Declaration](declaration.json) · [Five model SHA-256s](models.json) · [Input and source digests](source-bindings.json) · [Exact algebra](Receiving.lean) and kernel output · [Reader](readback.py) · [Comparison](cross.py) · Local operation events.

This uses read-only, previously restored packs and local cache arrays. The complete files matched the original Stock and [iter1/3 digests](../repair-memory-use/declaration.json), [v1 pass 2](../layerwise-harmony-clean60-v1/result.json), and v2 best pass 3. In a fresh copy with the bound inputs but without prior output files, run the project verifier, then run `cross.py` from this directory with isolated Python, bytecode disabled and single-threaded BLAS. The reader also checks admission and hashes; outputs are exclusive-create. The arrays retain scalar comparisons, not new native captures. This changes neither the training method nor the sealed evaluations.
