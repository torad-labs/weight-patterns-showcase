# Weight battery: sealed Harmony/3, 69 eligible output maps

## Probe results

### 1. Norms

[All 601 payload receipts](inventory.json) precede [the streamed audit](battery.py).
For each eligible matrix, decode BF16 exactly, then accumulate squared entries in
float64 across both axes. [Raw values](weights-read.json) are keyed by tensor,
then stock or cumulative change from Stock (best, current). Are the updates
concentrated in the maps we tested? Here is the Euclidean length of the
concatenated changes, **not** output influence. O = attention output; F = feed-forward down.

Window | Pass 2 O / F (changed maps) | Pass 4 O / F
---|---|---
0–19 | 0.528 / 0.977 (10 / 8) | 0.684 / 0.999
20–26 | 0.692 / 1.312 (7 / 7) | 0.961 / 1.342
27–34 | 0.280 / 0.877 (6 / 6) | 0.442 / 0.905

Anchor: Stock F26 norm 106.361; Pass 2 displacement 0.99134 or 0.9321%.
This is cumulative, unlike the single-pass records in the [seal](../../../studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v3-69core-fisher/result.json).
Stock has no exactly uniform row norms among these matrices. Every matrix has
1,536 distinct row norms. F matrices have many more inputs than O matrices.

### 2. Spectrum

How many directions share the realized change? Eigenvalues of the smaller
float64 Gram matrix, clipped at zero for numerical roundoff, give squared
singular values. For positive energy shares p, report exp(−Σ p log p),
not algebraic rank. Store the spectrum on all eight heads at each designated
reader and on the two focal FFN deltas. The first 16 is a display statistic
from the battery protocol, never a truncation.

Map | Stock effective rank | Pass 2 delta effective rank | Delta first / first 16 energy
---|---:|---:|---:
O21 head 6 | 159.71 | 6.40 | 48.60% / 93.89%
O24 head 3 | 334.56 | 4.60 | 72.24% / 93.37%
F24 | not taken | 8.71 | 58.40% / 91.64%
F26 | not taken | 6.33 | 58.31% / 96.01%

Anchor: O24 head 3's original leading share was only 1.25%. Small effective
rank of its **change** does not imply a small-rank working reader.

### 3. Architectural cosine

Are sibling updates copies? Flatten the 1,536-by-head-width slices in their
own stored coordinates; compare all 28 distinct head pairs, without rotating
or fitting a shared basis. Zero-norm comparisons are null, not zero.

Reader | Stock mean (min, max) | Pass 2 delta mean (min, max)
---|---:|---:
21 | −.061 (−.480, .129) | .277 (−.179, .858)
24 | −.085 (−.596, .438) | .610 (.346, .819)

Anchor: head pair 0/4 is the most aligned change in both, not either
preidentified energy reader paired with a twin. This is coordinate-dependent.

### 4. Deadness

Exact zero rows, columns, complete maps and head blocks; store smallest positive
norms instead of choosing a near-zero cutoff. Are paths absent?

Quantity | Stock | Pass 2 change | Pass 4 change
---|---:|---:|---:
Nonzero output matrices | 69 | 44 | 44
Zero rows among nonzero matrices | 0 | 0 | 0
Zero columns among nonzero matrices | 0 | 4 | 4

Anchor: all four zero columns of the Pass 2 change belong to F4; minimum
nonzero column norm there 4.47e−8. No changed O matrix has a dead head block.
A zero delta does not make the underlying path inactive.

### 5. Cross-view

Did additional passes change the local rivalry maps? Compare Pass 2 versus
Pass 4 by tensor SHA-256, then compare cumulative changes and the increment
in the same coordinates.

Quantity | Value
---|---:
BF16 entries changed from Stock, P2 / P4 | 121,908,555 / 132,538,832
Entries differing P4 vs P2 | 29,073,011 across 17 O and 5 F maps
Cosine of cumulative changes, these 22 maps | min .896 O19 / median .926 / max .963 O22
Cosine of P2 change with subsequent increment | min .319 O6 / median .503 / max .814 O26

Anchor: O21, O24, F24 and F26 are all **identical** at Passes 2 and 4.
O21 head 6 change norm .09256 (max head 7 .14468); O24 head 3 .11726
(max head 5 .13436). These are not equal-dose interventions.

## Structural constants

- Whole files match their seals. Same names, types and shapes. All 532 out-of-scope tensors including O0 match Stock, plus 25 in-scope maps.
- Every O and F in 20–26 changed from Stock. No query, key, value, side, scale or normalization weight changed.

## Negative results

- No dead Stock row or column on this scope, no exact twin among the highlighted head blocks. No basis for skipping a live transformation.
- The two targeted heads are not the largest changes in their respective readers. Neither magnitude nor the first 16 directions certify an effect.

## Positive opportunities

- The unchanged cross-pass O21 and O24 matrices separate changing use of a read from changing the local projection. The two banks must still be recomputed.
- O24 changes have positive stored-coordinate agreement across every head pair. Contrast actual slot use with this common movement, not just a preferred projection.

## Derivations

- **Direct local change between passes?** A difference in a linear map at the same input requires a nonzero payload difference. Both reader differences are exactly zero. Differences in their within-model swap effects therefore require a changed input, bank, or downstream interpretation (up to replay arithmetic).
- **Exact rank-16 replacement?** Retained spectral energy must equal one. Here even the highest shown is .9601, so no.
- **Uniform output edit?** The support would have to cover all 69 maps and each changed head be proportional for literal copies. Only 44 maps differ; largest pairwise cosine on 21/24 is .858. Neither condition holds.

## Open anomalies kept as candidates

O24 head 5, previously important for compass heading, has the largest change in
its reader. Head layout alone cannot say whether the changed part acts on
the heading values. No head-specific trained-weight substitution is inferred
from a head-specific value exchange.
