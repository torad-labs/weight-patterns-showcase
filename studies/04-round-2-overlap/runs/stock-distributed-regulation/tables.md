# Native CPU relationship measurements

Each entry is the median over the eight histories. Signed values are differences of pair cosines (changed operating point minus original). Positive means more aligned; a sign change of the cosine itself is a stronger claim. Energy is the change in net branch-response squared length missed by using just the new individual lengths, divided by the sum of those squared lengths.

## Remove only 195’s denominator term: Full 195 mute

| Block | Attention–FFN | Attention–per-layer | FFN–per-layer | Direction-only energy | Attention–FFN, fixed entry | Direction-only energy, fixed entry |
|---:|---:|---:|---:|---:|---:|---:|
| 21 | +0.003 | +0.010 | -0.001 | +0.000 | +0.001 | -0.001 |
| 22 | +0.006 | -0.010 | -0.009 | -0.001 | +0.004 | -0.002 |
| 23 | +0.011 | -0.001 | +0.013 | +0.006 | +0.016 | +0.008 |
| 24 | +0.014 | -0.002 | +0.002 | +0.006 | +0.011 | +0.005 |
| 25 | +0.007 | +0.004 | +0.004 | +0.004 | +0.005 | +0.003 |
| 26 | -0.007 | +0.002 | +0.001 | -0.002 | -0.021 | -0.006 |
| 27 | -0.014 | +0.004 | -0.007 | -0.007 | -0.011 | -0.005 |
| 28 | -0.006 | -0.005 | -0.003 | -0.002 | -0.011 | -0.003 |
| 29 | -0.004 | +0.000 | +0.004 | -0.002 | -0.005 | -0.002 |
| 30 | -0.001 | -0.006 | -0.010 | -0.001 | +0.005 | +0.002 |
| 31 | -0.002 | +0.002 | +0.012 | +0.000 | -0.006 | -0.001 |
| 32 | -0.003 | -0.002 | -0.004 | -0.001 | +0.004 | +0.001 |
| 33 | +0.002 | +0.002 | -0.009 | -0.000 | +0.005 | +0.000 |
| 34 | -0.010 | -0.001 | +0.001 | -0.001 | +0.008 | +0.001 |

## Remove only 195’s denominator term: Native depth edge

| Block | Attention–FFN | Attention–per-layer | FFN–per-layer | Direction-only energy | Attention–FFN, fixed entry | Direction-only energy, fixed entry |
|---:|---:|---:|---:|---:|---:|---:|
| 21 | -0.002 | -0.006 | +0.003 | -0.002 | -0.002 | -0.001 |
| 22 | -0.002 | -0.003 | +0.006 | +0.000 | -0.001 | -0.001 |
| 23 | -0.005 | +0.001 | -0.002 | -0.002 | -0.004 | -0.001 |
| 24 | +0.000 | +0.004 | -0.006 | +0.000 | +0.001 | +0.000 |
| 25 | +0.010 | -0.003 | -0.003 | +0.007 | +0.012 | +0.008 |
| 26 | -0.003 | +0.020 | -0.008 | -0.001 | -0.002 | -0.001 |
| 27 | +0.007 | -0.009 | -0.003 | +0.001 | +0.006 | +0.001 |
| 28 | +0.001 | +0.013 | -0.004 | -0.000 | +0.003 | +0.001 |
| 29 | -0.004 | -0.000 | +0.000 | -0.002 | +0.003 | +0.002 |
| 30 | -0.004 | +0.004 | +0.003 | -0.001 | -0.000 | +0.001 |
| 31 | -0.010 | +0.003 | -0.003 | -0.002 | -0.006 | -0.002 |
| 32 | -0.001 | +0.006 | +0.006 | -0.000 | -0.003 | -0.000 |
| 33 | +0.001 | +0.005 | +0.046 | +0.003 | +0.006 | +0.005 |
| 34 | -0.036 | -0.006 | -0.005 | -0.032 | -0.002 | -0.002 |

## Identical two-vector challenges at block 21

Mixed = length of the part not predicted by adding the two measured single responses, as a percentage of their summed lengths. Residual = changed mixed vector after removing its best projection along the old mixed direction, in the same units. A large relative rotation of a tiny interaction is not a large effect.

| Prior probe | Receiver | Arithmetic | Mixed before | Mixed after | Residual | Change in angle measure (cosine of the two single responses) |
|---|---|---|---:|---:|---:|---:|
| full_195 | ffn21 | native | 2.63% | 2.80% | 2.56% | -0.004 |
| full_195 | ffn21 | smooth | 1.84% | 1.66% | 0.25% | -0.000 |
| full_195 | ffn21 | bf16_operands | 2.58% | 2.79% | 2.51% | -0.001 |
| full_195 | per_layer21 | native | 3.87% | 3.99% | 3.98% | -0.081 |
| full_195 | per_layer21 | smooth | 0.56% | 0.56% | 0.11% | +0.043 |
| full_195 | per_layer21 | bf16_operands | 3.72% | 4.30% | 4.27% | -0.118 |
| depth | ffn21 | native | 13.37% | 15.41% | 15.39% | +0.026 |
| depth | ffn21 | smooth | 0.61% | 0.56% | 0.05% | +0.008 |
| depth | ffn21 | bf16_operands | 12.83% | 15.09% | 15.03% | +0.033 |
| depth | per_layer21 | native | 24.83% | 23.40% | 20.82% | -0.233 |
| depth | per_layer21 | smooth | 0.25% | 0.26% | 0.02% | +0.004 |
| depth | per_layer21 | bf16_operands | 24.20% | 21.38% | 19.27% | -0.119 |

[All conditions and min/median/max](result.json) · Each endpoint, including the full Gram matrices
