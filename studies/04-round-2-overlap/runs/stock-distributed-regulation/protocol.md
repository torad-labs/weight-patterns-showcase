# What counts as a relationship change?

The question is not whether a later write got larger. It is whether **two or more later transformations act differently together**, at a different operating point, even after accounting for their individual response lengths.

## Native operating point and probes

The Stock CPU endpoint is the last consumed prompt ID of one of the eight frozen formulations. Earlier history runs normally. Before each counterfactual, the endpoint alone is removed from the KV cache and the identical token is consumed again. The model file is read-only. The instrument selects the CPU backend, sets zero GPU layers, disables operation/KQV offloading, and checks that each tapped tensor is host-resident. It never calls a vocabulary, logit or sampling API. The install/readback is on computed F32 activations, not weights. This standalone endpoint instrument is necessary because the existing recorder's patched-position callback installs the patch **instead of** streaming the other nodes at that position.

The already characterized intervention is applied at the FFN20 merge. Removing a coordinate's squared term changes all other emitted writes by the common factor 1 / sqrt(1 − s), where s is its epsilon-inclusive denominator fraction in that CPU endpoint. Its own emitted value is held fixed. Coordinates 195 and 1207 are the previously named comparison pair. A smaller 195 condition matches the actual denominator fraction at that endpoint's depth mate; this is a fraction match, not a raw-square transplant.

The signed test vectors are the same within every paired comparison: the full 195 direct mute, the same direction at native depth-edge length, and the native FFN20-merge difference to either the depth or speed mate. Native precedes perturbed; no weights, examples, thresholds or answers are fitted.

## Three complementary measurements

**1. Do the actual writes reinforce or oppose one another?** Let a, f and p denote the changes caused by the probe in the native attention write (after attention over real cached values and output projection), feed-forward write and per-layer embedding write. Each is in the same 1,536-dimensional residual coordinates, before the layer's output scale. Measure the full 3 × 3 Gram matrix and each pair's cosine. The off-diagonal terms contribute 2(a·f + a·p + f·p) to the squared length of the combined branch response. A negative pair cosine means partial cancellation, not that either computation is harmful. The incoming residual is not counted as a fourth branch.

The length-only forecast uses each changed write's **actual new length**, attached to that branch's **original direction**. The difference between actual and forecast squared net length, divided by the sum of the three new squared lengths, isolates changes in relative directions. An identity about the sum cannot by itself make this difference nonzero. Block 21 is primary; blocks 22–34 are a reported depth profile rather than 13 new independent tests.

**2. Did only the meaning of the incoming probe change at block 20?** For the fixed-entry arm, put the exact original displacement at the exit of block 20 into both receiving contexts, after the per-layer branch. The receiving baseline changes, but the added input vector is identical up to rounding to the native F32 tensor. Changes farther downstream can still propagate through intermediate writes; this control does not independently localize all fourteen blocks.

**3. Does a later transformation combine the same components differently?** Keep two full-dimensional input vectors U and V fixed, from the unaltered native probe. At the FFN21 input use the entering residual displacement and the attention-write displacement. At the per-layer-21 input use the attention and FFN write displacements. Install the four inputs B, B+U, B+V and B+U+V at the receiving merge, under each operating point. For the per-layer test U and V are the two upstream branch writes, not the whole input displacement: the direct skip is deliberately held fixed.

If the receiver is H, the **mixed response** is H(B+U+V) − H(B+U) − H(B+V) + H(B). Equivalently this is how much the presence of U changes the response to V. It is zero for any affine receiver. Neither a nonzero mixed response at only one state nor its absolute length alone establishes changed coordination. Compare its size relative to both single responses, its direction across states, the angle between the single responses, and the mixed response left after a best common scale fitted to the two singles. Also remove the *best scalar along the original mixed direction itself*. All residual ratios use the sum of the changed single-response lengths, so a nearly zero mixed response cannot create an enormous effect merely by entering the denominator.

The same four measured F32 inputs are replayed locally through the stored Stock FFN21 and per-layer-21 weights in smooth arithmetic and with BF16-rounded matrix operands. This separates large reproducible structure from subtracting nearly equal native vectors. Only the native CPU execution is called native; agreement with a smooth reading is reported, not presumed.

## Records and reproduction

- [Declaration](declaration.json), [exact algebra checked by Lean](Coordination.lean), native endpoint callback, [capture and crosses](read_native.py), [length-only forecast and precision readback](analyze.py).
- Native baseline, native response Grams at all subsequent blocks, [four-corner native measurements](fixed-pairs.json), exact receiver inputs, four native receiver writes, [precision comparison per case](fixed-pair-precision.json).
- Use the library and headers identified in the declaration. The native wrapper links against the existing local Linux engine; it does not rebuild or modify it. Run the project verifier, then invoke the capture and analysis scripts with the verified frozen archive member root, trusted gguf-py directory and a fresh output directory. Four CPU worker threads were specified for the native run, one BLAS thread for each Python read. The output files are exclusive-create. The old measurement and the original model are never overwritten.
