# Weight battery: five Stock senders and archived Harmony output differences

Raw vectors and spectra · [source](weights.py) · [prior shared-bank census](../../../studies/04-round-2-overlap/runs/next-address-relay/route-weights-read.md). O denotes the attention output projection, not a query map. C1/C2 here mean the v1/v2 output slices, not the unchanged 0a control. Each column group is one of the eight architectural query heads. No fitting or rank truncation.

## Probe results

### 1. Norm audit — is one signal just bigger?

Frobenius norm and every row/column length on the original, both archived matrices and both changes. For scale, compare the prior [historical D1](../../../studies/04-round-2-overlap/runs/repair-memory-use/d1-reanalysis.json) O16 Stock norm 54.99452.

| O | Stock | v1 change / Stock | v2 change / Stock |
|---|---:|---:|---:|
| 13 | 53.909 | .2886% | .0614% |
| 14 | 67.753 | .2962% | .0690% |
| 15 | 52.274 | .2465% | .0699% |
| 16 | 54.995 | .2836% | .0764% |
| 19 | 68.926 | .1105% | .0346% |

### 2. Singular spectra — how concentrated is the change?

Full SVD per head. Participation = reciprocal sum of squared singular-energy fractions. Median over the eight head slices (not dimension of a capability). Compare [the 2B investigation's Q-side measurements](../2026-12-12-joint-deliberation-and-proposal/challenger_test2_weights-read.md).

| O | Stock participation | v1 change | v2 change | Top-mode energy v1 / v2 |
|---|---:|---:|---:|---:|
| 13 | 127.7 | 2.21 | 2.83 | 64.7 / 58.1% |
| 14 | 240.6 | 1.47 | 2.18 | 82.3 / 67.7% |
| 15 | 153.0 | 1.54 | 1.82 | 80.3 / 74.1% |
| 16 | 153.8 | 1.81 | 1.91 | 73.5 / 72.3% |
| 19 | 186.3 | 1.97 | 1.82 | 69.7 / 73.8% |

### 3. Cosine sweeps — are they the same action?

Full row-matched Stock versus revised cosines; corresponding changes compared by row and as flattened head blocks. Minimum Stock-versus-revised row cosine across these senders > .9993. Head-change cosines across edits range from .288 to .458. O19's eight run .401–.458, not a sign reversal. See [the original receiver counterexample](../2026-12-12-receiver-function/README.md).

### 4. Deadness — absent channels?

Exact zero scan: no all-zero row or column in these 25 arrays (5 senders × 5 arrays). No small-value threshold. Row and column lengths, repeated norm counts and singular spectra remain in the JSON. A tiny coordinate is not necessarily an inactive one; see the [normalization split](../../../studies/04-round-2-overlap/runs/silent-coordinate-normalization-split/README.md).

### 5. Cross-view — does the primary relay get the largest edit?

No. Relative O19 movement is the smallest of the five in both slices. At O14 the Stock head spectrum is widest here, but the v1 change is the most concentrated. The two global sender blocks do not react like scaled copies. Compare the [bank map](../../../studies/04-round-2-overlap/runs/stock-natural-memory-regulation/weights-read.md).

## Structural constants

Eight head groups; 256-wide local or 512-wide global. Compare identical sender mixtures at each site and the same frozen receiver function, not the coordinate lengths of queries versus FFN hidden states.

## Negative results

No dead sender or shared rank-one transformation follows from these probes. Amplitude differs between the archived arms; no direct comparison of their norms can be attributed to selectivity alone.

## Positive opportunities

The same relay is measured under two changes with positive but imperfect directional agreement. Check whether read/direct ordering persists, including adverse and near-zero changes.

## Derivations

O19 changes are smaller than O15 in each arm (.1105 < .2465 and .0346 < .0699 percent). An O19→24 read/direct ratio exceeding O15→16 therefore would not itself establish a larger matrix dose. Summing squared effects before taking a ratio avoids overweighting vanishing denominators.

## Open anomalies kept as candidates

The concentrated updates leave most Stock singular energy unchanged. Whether a downstream read amplifies them must come from the functional response, not this decomposition.
