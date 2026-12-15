# Weight battery: Gemma 4 E2B Stock, one read into the next

Raw vectors and map tables · [source](weights.py) · bindings. Before any puzzle captures. One CPU BLAS thread, 28 s. Zero-based indices. [Native bank inventory](../stock-natural-memory-regulation/weights-read.json) fixes which readers are adjacent **on a bank**, not necessarily adjacent in the network.

## Probe results

### 1. Norm audit

Does the pack tie or equalize these maps? Float64 Frobenius and all row and column norms after BF16 expansion; `norms` records their exact distinct counts. On the same native block-13 bank whose read was reconstructed in the [natural study](../stock-natural-memory-regulation/README.md):

|bank|K norm|min–max row|V norm|min–max row|
|---|---:|---:|---:|---:|
|13|18.782|.0188–1.933|17.274|.932–4.861|
|14|24.290|.0145–2.020|26.466|.978–5.158|

All K/V row norms distinct within each tensor. In contrast, each downstream query gain is uniform: 0.9921875 local and 1.0234375 global across the scanned receivers.

### 2. Singular spectrum

How narrow is the conversion? SVD of each bank map and the same-input contraction C = diag(key gain) K Vᵀ. Input is the already normalized bank input, with isotropic second moment **for this instrument only**. Rank is exp(entropy of normalized squared singular values); the first/first sixteen shares use one mode and the two families' combined head count, not a cutoff. Full spectra in `banks.spectra`. Same bank shapes as the native inventory.

|bank|K rank, shares %|V rank, shares %|C rank, shares %|
|---|---|---|---|
|13|187.6; 2.3/17.9|190.1; 8.1/23.5|42.0; 29.3/59.4|
|14|361.8; 1.3/12.9|434.5; 3.9/10.0|127.8; 12.4/39.1|

### 3. Cosine sweeps

Are the key and value coordinates aligned directly? For the single KV head per bank, matching-index K/V row cosines (min / median / max; all pairs' absolute-nearest indices and signed cosines saved too):

|13|14|
|---|---|
|−.079 / .002 / .098|−.078 / −.0004 / .054|

The related Q-row versus previous O-column median also lies within .001 of zero in each family. The native beam of eight queries therefore does not justify identifying K and V features by index.

### 4. Deadness

Can we omit a head? Exact zero row/column scan across every sampled tensor and norms per whole path. No zero rows or columns. Minimum matrix row 0.01454 (14 K); minimum path norm 6.56 local, 56.46 global. Neither proves use on a real input. The [fixed-memory experiment](../stock-natural-memory-regulation/README.md) is a distinct empirical test.

### 5. Cross-view: which way does a read point?

M = diag(query gain) Q diag(attention input gain × previous post-attention gain) O, for every pair of heads at consecutive uses of the bank. Compare M to C with signed Frobenius cosine; reverse the value coordinate order of C as a deterministic broken-index control. No row selected by a task label. `routes` rows are senders and columns are receivers.

|paths|minimum / median / maximum|largest absolute reversal|
|---|---:|---:|
|local, 1,024|−.378 / .002 / .330|.0105|
|global, 256|−.379 / .038 / .318|.0070|
|global, normal phase|−.021 / −.001 / .017|—|
|global, slow phase|−.394 / .047 / .333|—|

The 256 stored global rotary frequency divisors are 64 ones and 192 approximately 10³⁰. Thus 384/512 coordinates change phase negligibly at prompt distances. At 19→24 sender 4 points positively at the same-input contraction for **all eight** next heads; sender 6 points negatively for all eight. Their largest slow-band entries are +.333 and about −.35. The 13→15 path, unlike 15→16, has no large positive alignment (.0095 vs .206). These are actual learned map comparisons, not read frequencies.

## Structural constants / Negative results / Positive opportunities

- The distinct persistent banks and the global phase split supply a natural test of portability across positions.
- Neither a shared index nor a one-mode reduction covers the maps.
- A value read by different senders may favor or disfavor an address. A positive contraction is not a prediction of which rule applies.

## Derivations

- By [Relay.contract](Relay.lean), summing the scalar paths for identical isotropic features gives ⟨M,C⟩. The actual bank input need not be isotropic; RMS, intervening branches, skip, position and key/value contextualization can change the result. No edit or low-rank approximation follows.
- The maximum absolute global slow cosine .394 exceeds the normal-band maximum .021. This suggests testing the full path **and** its band split against real instruction keys. It does not say which band carries a rule.
- Since the sender signs oppose one another, retain all head terms. Compare the natural signed sum with the unbroken and reversed-index constructions, rather than picking a direction to match an answer.

## Open anomalies kept as candidates

The unusually large 14→19 path norms and nearly uniform signs within many sender rows could be a common input direction, not content addressing. Counterbalance the cue, change its binding, and ask whether the result works even with the rules absent from the source.
