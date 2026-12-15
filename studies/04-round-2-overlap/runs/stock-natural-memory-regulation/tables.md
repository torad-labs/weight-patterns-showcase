# Relationship measurements

All angles are represented by cosines between full 1,536-dimensional finite response vectors. The change column is the signal-weighted mean absolute **difference of cosines**, not a percentage of tasks. Flip weight is the fraction of the same signal weight whose cosine crossed zero. Cross energy is the absolute direction-only discrepancy summed over positions / new solo energy; only attention–FFN writes literally add in one block.

## Same older memory value pulse: arrival of one slot

| Pair | Arithmetic | Mean absolute Δcos | Signed Δcos | Flip weight | Abs cross energy | Relative-length sine |
|---|---|---:|---:|---:|---:|---:|
| two_readers_before_RMS | smooth | 0.00327 | -0.00147 | 1.56% | 0.30% | 0.0351 |
| two_readers | native | 0.00526 | -0.00125 | 3.53% | 0.49% | 0.0366 |
| two_readers | smooth | 0.00349 | -0.00152 | 1.83% | 0.32% | 0.0368 |
| attention_FFN_15 | native | 0.01023 | -0.00319 | 11.63% | 0.53% | 0.0039 |
| attention_FFN_15 | smooth | 0.00668 | -0.00379 | 7.19% | 0.37% | 0.0025 |
| attention_FFN_16 | native | 0.00893 | -0.00341 | 0.17% | 0.83% | 0.0099 |
| attention_FFN_16 | smooth | 0.00507 | -0.00348 | 0.00% | 0.48% | 0.0057 |
| attention_FFN_19 | native | 0.01149 | +0.00018 | 2.68% | 1.10% | 0.0092 |
| attention_FFN_19 | smooth | 0.00406 | -0.00027 | 0.84% | 0.40% | 0.0030 |

## Natural successive states versus the controlled parts

Same pulse; mean absolute cosine change. The natural step changes both the receiving state and the available memory. The two parts do not have to add in absolute value.

| Pair | Arithmetic | Natural transition | Query and skip only | Slot only |
|---|---|---:|---:|---:|
| two_readers_before_RMS | smooth | 0.02486 | 0.02604 | 0.00327 |
| two_readers | native | 0.02624 | 0.02783 | 0.00526 |
| two_readers | smooth | 0.02594 | 0.02759 | 0.00349 |
| attention_FFN_15 | native | 0.04371 | 0.04618 | 0.01023 |
| attention_FFN_15 | smooth | 0.04453 | 0.04667 | 0.00668 |
| attention_FFN_16 | native | 0.01989 | 0.02121 | 0.00893 |
| attention_FFN_16 | smooth | 0.01776 | 0.01960 | 0.00507 |
| attention_FFN_19 | native | 0.03018 | 0.02988 | 0.01149 |
| attention_FFN_19 | smooth | 0.02853 | 0.02822 | 0.00406 |

## Entire physical perturbations: every state natural

Change one physical variable at both settings of the other, in unmodified prefixes. Unlike the isolated pulse, **all** pathways can change.

| Pair | Channel speed | Reordered speed | Channel depth | Reordered depth | Pooled |
|---|---:|---:|---:|---:|---:|
| two_readers | 0.01812 | 0.02143 | 0.00543 | 0.00675 | 0.00746 |
| attention_FFN_15 | 0.01624 | 0.01684 | 0.00499 | 0.00668 | 0.00712 |
| attention_FFN_16 | 0.01690 | 0.02564 | 0.00529 | 0.00899 | 0.00868 |
| attention_FFN_19 | 0.02360 | 0.02125 | 0.00766 | 0.01127 | 0.01088 |

[Every controlled condition and precision check](result.json) · Every isolated position · [Natural panel](all-natural-panel.json) · Every natural comparison
