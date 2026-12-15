# What the original and revised models did before consuming different words

The original, iter1 and iter3 checkpoints received the same full 173-token prompt for each case. Their additional common generated inputs were respectively 3, 68, 26, 405, 387 and 382 in the order below. For the fourth and fifth questions the entire answer was identical; the last consumed input predicted the common end, not a behavioral fork. In the two unambiguous repair cases the forks were differences in phrasing, not themselves the physical operation. These are replays of shared **historical** greedy histories on CPU. Free CPU controls are separate.

At the last prompt position, use the same original local output matrix and normalization in block 16. Replace only the queries, leaving the original bank fixed; independently replace only the banks, holding the original queries fixed. Below are lengths of the resulting displacement of the **actual normalized 1,536-dimensional block write**, not lengths of the underlying K,V arrays. The unmodified write is about 33 units long. Values are intentionally not divided by the checkpoint change: vectors from different causes can cancel.

| Question | Historic outcome of later revision | Earlier: query / bank | Later: query / bank | Block 15 write → query 16, later revision |
|---|---|---:|---:|---:|
| expanded-020-h1 | Repaired | .092 / .129 | .134 / .298 | .224 |
| expanded-087-h3 | Repaired | .101 / .136 | .193 / .303 | .295 |
| expanded-034-h3 | Correct energy carried, wrong bottom stated | .108 / .131 | .147 / .301 | .245 |
| discovery-05-channel-h1 | Still subtracts descent | .108 / .139 | .108 / .301 | .197 |
| discovery-01-channel-h1 | Already correct, same answer throughout | .087 / .131 | .135 / .300 | .196 |
| discovery-06-channel-h1 | Already numerically correct | .112 / .135 | .127 / .304 | .238 |

Last column: with no change to either original bank or the block-15 input/query, substitute only iter3's block-15 attention write. Project the resulting native block-16 query displacement on the full Stock→iter3 query change and divide by the latter's squared norm. **Not a fraction of explained variance, and not a share of the behavioral repair.** All 532 nonchanged tensors, including query weights, token embeddings and side-input maps, were compared byte for byte in each model; 69 output or down-projection matrices differed in each.

This finds an upstream-to-reader causal link, but not a distinctive local repair magnitude. For example the last-prompt query-only change is .134 on one repair and .135 on one preserved answer. The bank-only effect at this reader changes much more from one checkpoint to the next than across the later checkpoint's successes and failures. At the first two repairs' last shared inputs the later bank-only changes are .299 and .398, query-only .103 and .168. These correspond to different computation stages and are **not** substitutes for the common prompt boundary. Neither the magnitude nor that ranking is a behavioral attribution. The bank comparison includes key and value changes; it is not a measurement of new semantic information.

[Full native crosses](geometry.json) include joint and non-additive changes, per-case magnitudes and projections, reader 19 on the other bank, and the whole common prediction-prefix measurements. [Case definitions and history hashes](cohort.json) · [Tensor identity](weight-identity.json) · [Independent historical arithmetic](historical-audit.md). Reinstating the native bank, boundary and queries reproduced the original measurements byte-for-byte; the block-15-only intervention left the declared upstream tensors unchanged.
