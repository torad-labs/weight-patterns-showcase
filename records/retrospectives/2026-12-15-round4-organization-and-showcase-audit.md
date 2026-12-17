# Round 4 · Research organization and showcase release audit

**December 15, 2026 · Chicago time. 7.65/10, up 0.25.** This is a condensed public edition of the historical audit of [v2026.12.15-r3](https://github.com/torad-labs/weight-patterns-showcase/tree/v2026.12.15-r3). L denotes the private research bench and P this public edition. Scores reflect the evidence available before the changes below, not capability or independent transfer.

| Criterion | L: R1 → R2 → R3 → R4 | P: R1 → R2 → R3 → R4 | Mean: R1 → R2 → R3 → R4 |
|---|---:|---:|---:|
| 1. Cold start and state authority | 4 → 8 → 9 → 9 | 5 → 8 → 9 → 9 | 4.5 → 8 → 9 → 9 |
| 2. Hypothesis, falsification and populations | 4 → 8 → 9 → 9 | 4 → 8 → 9 → 9 | 4 → 8 → 9 → 9 |
| 3. Directory hygiene and working set | 3 → 5 → 6 → 7 | 7 → 8 → 8 → 9 | 5 → 6.5 → 7 → 8 |
| 4. Claim → run → immutable evidence | 3 → 7 → 8 → 8 | 2 → 6 → 7 → 8 | 2.5 → 6.5 → 7.5 → 8 |
| 5. Formal specification and implementation fidelity | 5 → 7 → 8 → 8 | 5 → 7 → 8 → 8 | 5 → 7 → 8 → 8 |
| 6. Solver modularity and historical separation | 3 → 6 → 7 → 7 | 2 → 6 → 7 → 7 | 2.5 → 6 → 7 → 7 |
| 7. Automated enforcement and test coverage | 4 → 7 → 7 → 7 | 3 → 7 → 7 → 7 | 3.5 → 7 → 7 → 7 |
| 8. Release metadata and standalone reproduction | 3 → 6 → 7 → 7 | 4 → 7 → 8 → 8 | 3.5 → 6.5 → 7.5 → 7.5 |
| 9. Privacy and fidelity of the export | 4 → 7 → 7 → 8 | 3 → 7 → 7 → 8 | 3.5 → 7 → 7 → 8 |
| 10. Rotation and transfer readiness | 2 → 5 → 5 → 5 | 2 → 5 → 5 → 5 | 2 → 5 → 5 → 5 |
| **Equal-weight mean** | 3.5 → 6.6 → 7.3 → 7.5 | 3.7 → 6.9 → 7.5 → 7.8 | 3.6 → 6.75 → 7.4 → 7.65 |

## What replay established

The reviewer matched 49 shard/arm rows and 546 metric fields per edition against supplied judgments. The two Harmony v6 passes repeat raw P2 in the adjusted slot. These are not 546 independent tests. See the [paired evidence](2026-12-14-unified-paired-evidence-ledger.md).

| Arm | Clean /30 [kept/gained/lost] | P2 raw → adjusted /16 | Symbolic /24 | Both /12 |
|---|---|---|---|---|
| P7 selected | 19 [5/14/2] | 6 → 6 | — | — |
| P9 terminal | 16 [5/11/2] | 8 → 8 | — | — |
| S5 | 21 [5/16/2] | 12 → 13 | 5 | 1 |
| C1b | 21 [7/14/0] | 9 → 9 | 8 | 2 |
| C2 | 21 [7/14/0] | 6 → 6 | 8 | 1 |
| B3 | 11 [5/6/2] | 4 → 4 | 15 [6/9/0] | 6 |
| B4 | 18 [5/13/2] | 12 → 12 | 11 | 3 |

The audited edition had 274 run declarations, 194 results, 17 exploratory packets, 38 Lean sources, 440 declarations, 11 witnesses and 2,832 checksums. Three recovered native sources match their historical digests. The public provenance reconciled 15,847 implementation receipts (9,990 exact, 1,949 changed, 3,908 absent) and 26 separate source references (22 exact, four absent). None of the 115 review references matched original bytes. This establishes neither historical approval nor installed-model reproduction.

## Control measurement

Tests of complete inputs rejected nonfinite turn and gain differences. In the audited reader, however, an empty Stock background turn at 0a disabled both background comparisons. With identical Half 0 and a valid second block, all six combinations of edited background channel and NaN or positive/negative infinity reported exact control and a positive stop. One missing directory could also suppress the comparison. Nonfinite values supplied in place of boolean predicates were truthy. These synthetic cases are not evidence of a historical capture failure.

The updated [reader and stop](../../code/signal-trace/pipeline/weight_edit/io_influence_experiment.py) and [block measurement](../../code/signal-trace/pipeline/weight_edit/io_influence_path.py) reject incomplete enrollment and malformed decision evidence. [Regressions](../../code/signal-trace/pipeline/weight_edit/test_io_influence_path.py) retain intentional absence and a valid positive stop. Exact 0a, the causal stopping rule and the diagnostic-only role of preservation are unchanged.

## Release and interpretation

Times below are December 15, 2026, CST. Both heads eventually had five successful checks. PR 3 merged **11 seconds before** its last success, not after five passes.

| PR | Head → merge | title | actionlint | zizmor | supplementary | gitleaks | GitHub mergedAt |
|---|---|---|---|---|---|---|---|
| [5](https://github.com/torad-labs/weight-patterns-showcase/pull/5) | afc5dc4 → c1cbe7a | 03:23:00 | 03:23:11 | 03:23:05 | 03:23:08 | 03:23:57 | **03:24:32** |
| [3](https://github.com/torad-labs/weight-patterns-showcase/pull/3) | 88197e4 → 7b3ca12 | 03:57:35 | 03:57:36 | 03:57:38 | 03:57:40 | 03:58:17 | **03:58:06** |

The complete AMD Ryzen 7 9700X reference run used Bun 1.4.3, not 1.4.5. The [edition matrix](../../EDITION-MATRIX.md) records the CPU limitations. No historical content was rewritten.

**Phase VI is held.** The 23 usable sites still form one component, with rank at most 23 against head widths 256/512/256. A new independent split and a rank-sufficient design are required. See the [science correction](2026-12-14-science-erratum.md).
