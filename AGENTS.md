# Weight Patterns · public research record

No Anthropic model may work on this project. Read [STATE.md](STATE.md) and [the edition matrix](EDITION-MATRIX.md) first. This export is for offline verification, not native launches.

## Anti-Drift & Token-Purity Lock

Keep decoding, answer grading and token losses out of the active solver. Run [purity_guard.py](code/signal-trace/pipeline/research_guard/purity_guard.py) in strict mode and use the [release checks](Makefile). Do not inspect the sealed holdout or its acquisition parent. Do not add private inputs or credentials.

## Four Research Constants

Keep the original wrong computation, spotless correct computation, current computation and stop signal distinct. The exact control and clean-resolution criteria for `wrong_trace_approximated_correct_trace` are in [STATE.md](STATE.md). Do not substitute a pass limit or a preservation veto.
