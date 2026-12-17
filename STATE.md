# Weight Patterns · December 15, 2026

## Canonical Active Method & Anti-Drift Lock

The question is whether editing a recurring difference between correct and wrong computations repairs a capability and carries to other cases. The reference is [io-influence-path/6](code/signal-trace/pipeline/weight_edit/io_influence_path.py) with [Clean-60-v2](studies/04-round-2-overlap/inputs/clean-60-v2/), not the Old Cohort 60 or a later exploratory arm.

Compare computations on identical histories. The positive stop, `wrong_trace_approximated_correct_trace`, requires the current trace to be closer to correct than to its original and within clean resolution across divergent blocks. Control 0a must have finite turn and gain differences of exactly zero. An exact BF16 fixed point or two causal steps without improvement are other stops, not evidence of repair.

## Sealed inputs

Never open, stat or traverse `reserved-40b` or `reserved-40-original`. Never run unscoped directory walks over `inputs/acquisition/`. The mandatory `verify_round2.py` checks explicit non-reserved declaration and receipt paths, including existence checks for the parent itself. The public export contains no acquisition tree.

## What the evidence permits

- **Phase VI is held — do not launch.** The 23 usable sites form one connected component and cannot identify a full head rotation. Require a new independent split, a rank-sufficient design with explicit action on the unobserved complement, and method-owner approval. Next: offline [replay](Makefile), not a model run or transfer claim.
- See the [science correction](records/retrospectives/2026-12-14-science-erratum.md) for the grouping and rank limits. The [paired ledger](records/retrospectives/2026-12-14-unified-paired-evidence-ledger.md) replays recorded judgments on development panels, not independent confirmation.
- The [Round 4 audit](records/retrospectives/2026-12-15-round4-organization-and-showcase-audit.md) describes the preceding snapshot. The [edition matrix](EDITION-MATRIX.md) defines what the public verification tier covers.
