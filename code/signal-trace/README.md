# signal-trace

> **Historical reproduction only.** These instructions describe earlier experiments, not the active algorithm or an authorization to train. See [December 14 science correction](../../records/retrospectives/2026-12-14-science-erratum.md).

See the [edition matrix](../../EDITION-MATRIX.md) and [methods and limitations](../../METHODS-AND-LIMITATIONS.md) for the scope of this export.
The round-two pipeline includes computational loss, gradient and native helpers as well as historical capture,
overlap and path-edit helpers. The documented one-pair trainer is available
through `python -m pipeline.weight_edit.final_experiment`. Its run declaration
selects the source-bound controller, the fixed original reference and the one
response to regenerate. [Run the installed-weight baseline](TRAINING.md).

Marcos requested obsolete-code cleanup on November 17. Retired state-field
evaluation/scoring commands, answer-grading scripts and the unexecuted
first-projection diagnostic are removed or reduced to historical provenance stubs;
see `records/development/2026-11-17-one-pair-code-cleanup/README.md` for exact recovery
bindings. Some older helpers/entrypoints remain byte-bound by the live declaration;
their standalone-command cleanup is prepared for root's controlled handoff, without
changing the running sources. Original calibration inputs and their saved
other-answer losses remain historical evidence, not current training targets.

```
signal-trace/
  recorder/            native observers (C++/llama.cpp); see recorder/STREAM-RECORDER.md
  pipeline/
    paths.py           repository locations; the only place paths are derived
    native_records/    read native captures, excerpts and weights; run_declaration.py checks a run's declaration
    acquisition/       prepare cases, run the model, export traces, archive bulk data to R2
    qualification/     prove a recorder or capture matches ordinary inference
    decisions/         the rule that sets round two's population, and its recorder case files
    correspondence/    map passages, tokens and cache history across responses (round one)
    observation/       describe recorded progressions; no edits (round one)
    overlap/           the original cohort's traces laid along an axis answer and overlapped (the method's steps
                       1 to 3 as they ran: two steps are paired by their turns at all 105 merges, no text
                       enters), the captures of a model's answers on given texts, and the earlier group
                       overlays; see overlap/README.md
    evaluation/        legacy package marker; standalone answer graders have been removed
    weight_edit/       current trace loss/gradient/response/native-state helpers plus explicitly historical
                       solvers; the admitted trainer is named above, not inferred from a module name
    research_guard/    verify_round2.py, the check the pre-commit hook runs
    maintenance/       repository layout tools
  tests/               unit tests
```

`observe`, `observe-selected`, `observe-stream` and `signal_trace.hpp` at this
level are links into `recorder/`, kept so recorded commands still resolve.

## Measurement boundary

What is compared is the trace of the computation, as Marcos's reports define it and
`ROUND-2.md`'s Vocabulary states it: for every generated token, how the stream turns at
each of the 105 merges, with the inputs and outputs of the matrices that produced each
turn. Answers are laid on one another by those turns, and no token, number or word
decides which moments correspond. Words, selected-token scores, parsed answer values
and answer verdicts are not measurements of progress
(`journal/2026-11-14-iterative-gap-closure.md`). The installed-weight baseline fits
the vector excess beyond the fixed reference tolerance at every aligned event and
merge. The [method and executable](TRAINING.md) describe its scope.
Tokenization and generation remain to run
the model on its own inputs and to say which recording is which.

From 7:07 PM CT November 15 until the restore of that evening this section said
something else: that the turn vectors may decide no pairing. That was a seat's reading
and not his (`records/development/2026-11-15-tree-cleanup/README.md`, "The programs are
back"). The audit of that evening (`records/retrospectives/2026-11-15-token-audit-review.md`)
was briefed on the same reading; its record says which findings rest on it.

## Running

From this folder:

```
python3 -m pipeline.research_guard.verify_round2
python3 -m pipeline.<folder>.<module> [args]
```

The unit tests do not run on this machine (Marcos, November 19, 2026: builds, checks and tests go to
one of his Macs or a rented box, so this machine stays free for the cards' work). From the repository's
root, `tools/remote-tests.sh` runs every module under `tests/` in Linux on the secondary test host, and
`tools/remote-tests.sh tests.test_host_pages` the named modules only.

Plot modules need matplotlib: `uv run --with matplotlib --with numpy python -m pipeline.<folder>.<module>`.

Modules named `*_a_*` were written for the first attempt's cohort and were kept
because they do not depend on its deleted constructions. Check what a module
does against ROUND-2.md before using it.
