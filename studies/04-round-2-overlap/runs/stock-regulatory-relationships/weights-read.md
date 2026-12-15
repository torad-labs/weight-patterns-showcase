# Weight battery: which residual coordinates does the next block read?

Stock GGUF only. A coordinate can have a large raw feed-forward row, a tiny emitted residual write, and a strong downstream read. These are three different claims. The [census](census.json) covers all 35 blocks; the compact coordinate tables hold the 1,536 values per block needed to recompute the rankings without re-reading the weights. No activation or answer is used to select a weight pairing.

## Probe results

### 1. Norms: distinguish a write, a scale and a read

For coordinate (j), measure (a) the norm of down row (j), (b) its learned post-FFN gain, (c) their product, (d) the norm of next-block query column (j), and (e) that column norm times its learned attention-input gain. The last is the column strength **before** per-head normalization and before considering the common input RMS. It does not measure attention.

| FFN20 → query 21 | Raw write rank | Post-FFN gain | Gain × row rank | Raw query column rank | Input gain × column rank | Relative to median effective query column |
|---|---:|---:|---:|---:|---:|---:|
| 1207 | 1 | 0.0029602 | 1,536 | 1,034 | 10 | 27.36× |
| 195 | 2 | 3.171875 | 1 | 1,534 | 1,536 | 0.206× |

Ranks are within 1,536, with 1 largest. The gain of 85 on 1207 **does** survive multiplication by the query weights. The directly loud coordinate 195 has the weakest such read. These results do not count the separate per-layer branch between write and read. At FFN20, 888 output gains are identical; exact ties get midranks, not an arbitrary ordering.

### 2. Spectrum: are the two chosen routes really one direction?

Compute the two singular values of the actual two down rows or query columns, via their 2 × 2 Gram matrix. FFN20 down rows 1207/195: **9.669, 6.642** (67.94% of squared norm in the first direction). Query 21 columns: **1.454, 0.725** (80.09%). Neither pair is rank one. This does not estimate the rank of the whole FFN or attention matrix.

### 3. Cosines: how do the two routes overlap?

FFN20's raw down rows have cosine **−0.2403**, the most negative of these *same two coordinates* across the 35 FFNs. The downstream query columns are nearly perpendicular, cosine **+0.04635**. This is a directional weight observation, not evidence that native activations are orthogonal or that the coordinates encode opposing operations.

### 4. Deadness: small gain is not deletion

Over all 35 blocks there are **zero** exactly zero down rows, query columns, post-FFN gains or attention-input gains. The FFN20 gain on 1207 is an extreme nonzero scale. At the opposite extreme, the largest raw writer in four successive layers (28–31) is 438, whose effective direct query read ranks **last at all four next layers**. Near-silence at a read cannot by itself rule out a normalization or indirect route.

### 5. Cross-layer organization: match the true neighbor, then shift it

Give higher within-layer ranks to smaller post-FFN gains on the write side and stronger effective query columns on the read side. Pair FFN 0…33 with query 1…34 in order, then circularly shift the 34 receiving layers while keeping residual-coordinate identity fixed. Scores below are normalized inner products of within-layer rank vectors; these controls are descriptive, not independent samples or a significance test.

| Pair of rank patterns | True neighbor | Best nonzero shift |
|---|---:|---:|
| Small post-FFN gain vs. strong effective query column | **0.7910** | 0.7267 |
| Same, after subtracting each coordinate's across-depth mean | **0.7724** | 0.6958 |
| Changes in ranks from one layer to the next on both sides | **0.4680** | 0.1437 |

All **34/34** actual pair correlations for the composite read are positive (0.4442–0.9770). The association already exists for the receiver's input gain alone (0.7782); the raw query column alone does **not** have it (−0.2109). Large raw down rows likewise do not have this same population-level association with the next effective query columns (−0.3313). See [circular pairings](census.json) and [first-difference and component controls](follow-read.json).

## Structural constants / Negative results / Positive opportunities

- **Structural:** the residual index is meaningful on both sides without a fitted rotation. Both learned gains and the actual column are included; the positive association survives removing permanent coordinate differences and comparing changes with depth.
- **Negative:** a large raw down row does not imply a strong next read. The learned gain is not proof of an attended key, a natural activation or a compensating update. A population rank correlation is not an equal-and-opposite gain law.
- **Positive:** 1207 at block 20 is one example of a recurring layout, not *the* recurring neuron. Coordinate 1294 is the largest raw writer in blocks 19, 21 and 22, with effective next-query ranks 7, 2 and 2. Those sites are candidates, not measured denominator interventions.

## Derivations

**Direct read:** if effective column strength were explained by raw query weights alone, 1207 would rank 1,034/1,536 at query 21. Multiplying by the actual gain puts it 10th. The same calculation sends 195 to last.

**Neighbor specificity:** if persistent magnitudes attached to individual coordinates accounted for the whole association, removing their across-depth means would erase it; the score remains 0.7724. Comparing successive changes still favors the proper pairing over every circular alternative. This is compatible with neighboring blocks using matched coordinate scales; it cannot establish how training produced them.

## Open anomalies kept as candidates

Why the same 438 row is so strong at four consecutive writes while the next direct queries barely read it is unresolved; it could have non-query or denominator effects, or neither on these inputs. The [intervention record](README.md) establishes a functional chain only at the archived block-20 site.
