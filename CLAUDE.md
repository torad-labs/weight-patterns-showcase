# Weight Patterns showcase

This is a self-contained public export, not the private research workspace. Keep activation captures, checkpoints, credentials and the reserved-40b holdout out of this repository. Do not inspect or run the holdout. Preserve the complete MANIFEST.sha256 inventory (except itself), valid relative links and the no-symlink boundary.

## December 14 export

1. Release contents:
   - Contains all **4 working papers** plus the Nov 15 bridge proposal/assessment, the self-contained **core Lean 4 mathematical specification & equations** ([`spec/lean/ComputationalTraining.lean`](spec/lean/ComputationalTraining.lean), [`spec/lean/EQUATIONS.md`](spec/lean/EQUATIONS.md), [`lean-toolchain`](lean-toolchain)), the C++ `llama.cpp` stream recorder (`observe_stream.cpp` + GGML scheduler patches), the complete `code/signal-trace/` **PyTorch differentiable trace engine**, **runnable CPU unit tests**, primary declarations and results for **all 274 Round-2 runs** ([`RUN-CATALOG.md`](studies/04-round-2-overlap/RUN-CATALOG.md)), all **45 journal memos**, [`records/KNOWN.md`](records/KNOWN.md), and offline HTML visualizers.

For the latest milestone or chronology, use the relevant record:

0. **[`journal/2026-12-14-milestone-checkpoint-and-architecture.md`](journal/2026-12-14-milestone-checkpoint-and-architecture.md)** & **[`records/retrospectives/2026-12-14-goal-jepa-rotation-and-synthesis.md`](records/retrospectives/2026-12-14-goal-jepa-rotation-and-synthesis.md)**: Complete Phases I–V (`Nov 5 – Dec 14, 2026`) architecture map, `3`-Matrix Capability Receiver Hub (`Q23, Q24, Q25`), Dual Four-Mate Equivariance (`R+A`), 100% vocabulary-free Second-Domain Symbolic transfer (`15/24 [0 lost]`), and JEPA + Orthogonal Rotation synthesis.
1. **[`JOURNEY.md`](JOURNEY.md)**: 10-chapter chronological log (Nov 5 – Dec 14, 2026) connecting every pivot, repair, generalization panel, negative result, and the closing retrospective on directing frontier Anthropic and OpenAI coding agents.

## Checking claims

Use reports/README.md and reports/descent-trace-repair/milestone.md for claims, FINAL-EXPERIMENT.md for equations, code/signal-trace/ARCHITECTURE.md for implementation, and spec/lean for formal statements. Trace specific claims to their experiment records. Keep dates and populations separate; later methods do not retroactively describe earlier papers.

Distinguish fixed-history forecasts and local weight sensitivity from free generation after installing native weights. Separate checkpoint repair from pre-choice descent detection. Include regressions, negative results, blind-panel limits and outstanding work. A synthetic pass does not establish capability repair.

Set CUDA_VISIBLE_DEVICES="" for all checks; use CPU only. Use the Makefile’s checksums, test-guard, test-lean, figures, score-protocol, test-cpu, verify and paper targets as appropriate. New measurements require new evidence, not revisions of old results.
