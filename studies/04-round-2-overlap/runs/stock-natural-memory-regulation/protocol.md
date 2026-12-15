# When one new memory slot arrives

**Representation** is the unmodified key, stored value, query, or residual appearing in a real Stock prefix. **Influence** is the change in a named downstream write when only one earlier stored value is replaced by the value Stock actually wrote there in its one-operand mate. **Regulation of that influence** is the difference between these same responses at two specified operating conditions. The directions of two unmodified activations do not measure this.

## Natural states and the single change between them

For every position t strictly after the operand's source slot j, compare:

1. The native previous prefix, native queries and skip at t−1.
2. Memory through t−1, but the actual post-RoPE queries and receiver skips from t.
3. The native prefix through t with those same queries and skips.

1→3 goes between naturally reached states; 2→3 isolates the arrival of the current memory item. 1→2 contains the query/skip movement, including positional phase. These interventions hold each consumer's input fixed to separate direct reads from changes arriving through intervening blocks. The current slot's value is identical on both sides of every source-value probe. Neither the source change nor the query is enlarged. Native shifted replays compute 2 at row t−1; no future key/value is available to that row.

For one head, adding a new key with probability a multiplies the probability of **every older slot** by 1−a. Thus the response to a value exchange at an older slot, before the output projection, is (1−a) times its old response. The arriving *value's content* does not enter this identity. Actual readers have eight distinct probabilities and eight learned output projections; a scalar per head need not act as a scalar on their sum. The post-attention RMS and the downstream feed-forward transformation are part of the native read, **not** part of that identity. [Exact accounting](MemoryRead.lean).

## Comparison without a size cutoff

The two windowed readers 15 and 16 access the very same source (13); compare their attention-response vectors in the model's 1,536 common residual coordinates. This is directional agreement, not a sum of simultaneous writes. Within each receiving block, also compare the attention response to the feed-forward response caused by that attention write; these two writes really add with the skip held fixed. The first global reader 19 (producer 14) supplies an architectural comparison. No arbitrary layer, dose, pass limit, visual projection, shuffling or behavioral labels choose an outcome.

Publish all eligible positions. For a pair x,y, the weight for a cosine change is the smaller of ||x||·||y|| before and after: both angles must have nonzero signal. Report the weighted absolute and signed change, weight on true sign reversals, denominator, and the squared-length interference missed by carrying over the old angle with the new individual lengths. Changes in the relative lengths of the two responses are measured by the sine of the angle between the two length pairs; multiplying both by a common scalar cannot change it. An undefined zero-norm cosine is missing, not zero. Positions on these eight related histories are not independent trials. The largest contribution to the weighted absolute cosine change in the smooth fixed-query comparison is a labeled illustration, **not** a success criterion; show its native counterpart and the whole distribution.

Compare native reads with independent CPU arithmetic on the actual captured queries and the engine's stored key/value precision. Include the angular and magnitude readback of the finite responses, not just accuracy on the much larger unperturbed activations. Record both the pre-normalization projected value response and the emitted write. All claims are local to these histories; the purpose is an interaction, not an increased score.
