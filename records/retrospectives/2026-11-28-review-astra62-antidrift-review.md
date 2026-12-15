# The independent reviewer Review (Astra 6.2): Anti-Drift Safeguards, Token-Purity Guard & Realigned `v6` + `Clean-60-v2` Plan

- **Date:** November 28, 2026 (21:44–21:59 CT)
- **Reviewer:** The independent reviewer verifier (`independent-reviewer-astra62-antidrift-review`, model `claude-the implementation agent--gpt-6.2-astra`, effort `xhigh`, `role: verifier`, strictly read-only, strictly CPU-only `CUDA_VISIBLE_DEVICES=""`, `94` tool calls, `6,158,369` tokens).
- **Verdict:** **`NO` — do not launch Run A or Run B as written. Keep `io-influence-path/6` and `Clean-60-v2` as the baseline.**

---

## Verbatim Report (`independent-reviewer-astra62-antidrift-review`, Astra 6.2)

**Verdict: NO — do not launch Run A or Run B as written. Keep `io-influence-path/6` and Clean-60-v2 as the baseline.** A Clean declaration currently selects the v7 builder, not the v6 single-pass builder. Run B’s unbraked donor objective does not exist in the reviewed code. Neither finding invalidates v6’s recorded result.

**CPU verification:** `verify_round2.py` returned `no drift`; normal purity passed; strict purity exited 1 with **32 findings, all in `io_influence_experiment.py`**. The three requested test modules passed: `test_purity_guard` **5/5**, `test_round2_verifier` **12/12** including the real-checkout case, and `test_forbidden_scan` **2/2**. All **12/12** v7 implementation hashes matched the declaration. I made no project changes or commit, did not use the GPU or disturb the service, and did not access either sealed dataset. I did not run the full solver or historical recovery suite.

### 1. The safeguards work in this checkout, but do not yet prevent the reported drift

- **A returning session still gets two incompatible directions.** `STATE.md:7–16`, `AGENTS.md:10–34` and the canonical pinned plan correctly identify v6, Clean-60-v2, and the four early papers as historical provenance. But `records/development/2026-11-28-token-dependence-audit/README.md:137–140,152–157` calls the November 17 engine **“PRIMARY REUSE!”** and directs the next experiment to `full_graph.py`, `vector_chance.py` and `complete_overlap.py`. This is in the same directory as the correct focused plan. `STATE.md:26–28`, `README.md:5–13`, `ROUND-2.md:344–350`, `round-2-method.json:8–21,35–41,113`, and `.claude/plans/trace-signal-in-the-loop.md` retain older present-tense instructions. Mark those instructions historical at their point of use; another warning at the top of `STATE.md` would leave the contradiction intact.
- **A fresh checkout would not reproduce the passing check.** At inspected HEAD `2de62245132e663b6d436443a785d9d0bad58a99`, the guard, its test, the canonical pinned plan, the focused plan and all four Clean input JSONs were untracked. `AGENTS.md`, `STATE.md` and `verify_round2.py` had working-tree changes. The installed `tools/git-hooks/pre-commit:6–17` inspects staged large files but runs the verifier against the **working tree**, not the staged snapshot.
- **The v7 exception is one exact file, not a service-aware freeze.** `purity_guard.py:173–197` skips the **entire** runner in normal mode when its SHA is `60dc89b56ef34c1fef5f0662f543fa7ea83badba26b398120d74dbb94568bab2`. An edit makes the file subject to scanning; it does not necessarily reject the edit. Service exit changes nothing: unchanged bytes remain exempt. The other 11 files matched when measured, but neither this exception nor `native_records/run_declaration.py:20–37` verifies all 12 on launch.
- **The scanner’s file list is not the solver’s dependency list.** It scans immediate `weight_edit/io_influence_*.py` files, excludes recovery even in strict mode, and accepts an empty list if the active directory is absent. The document check recognizes markers; the input check binds the cohort and observe-token JSONs, not the diagnostic or background file. A concrete boundary: `io_influence_path.py:35–36` takes numerical helpers from `ladder.py`, which imports `complete_overlap` at line 63 and uses historical DTW at lines 804, 829 and 890. **That is not evidence that v6 fits with DTW.** It is evidence that a green filename scan cannot establish what the declared runner executes. Separate the required numerical helpers from the historical entrypoints and apply the existing verifier to the actual declared training path.

The vocabulary readers in `tools/box-image/bin/wp_generations.py:36–42,117–137` and `tools/observability/gguf-token-pieces.cpp:10–29` are a different case: I found no path from their human-facing output to the v6 loss. Keep historical reporting separate rather than deleting it as if it trained the model. `tools/observability/splice_visual_feed.py:200–205` also has v7-specific display defaults; the display is not evidence of which protocol ran.

### 2. v7’s smaller fit is real; its cause and unseen performance are not established

| Recorded measure | v6, Old | v7, Clean pass 1 | v7, Clean pass 2 |
|---|---:|---:|---:|
| Fitted Half-0 localized squared-error closure | +61.2605% | +5.7136% | +5.7919% |
| Unseen Half-1 localized squared-error closure | **+54.3107%** | Not in reviewed record | Not in reviewed record |
| Median `gc_turn`, 69 non-control matrices | 11.968 | 3.942 | 3.942 |
| Median `ask_turn_rms` | 0.08255 | 0.02110 | 0.01962 |
| Median `dW/W`, including rejected matrices | 4.7299% | 0.1272% | 0.0043% |
| Median turn closure on internal held folds | 47.00% | 0.00% | 0.00% |
| Non-control matrices installed | 69 | 58 | 52 |

Sources: `runs/io-influence-path-localized/result.json:358,395`, `runs/io-influence-path-clean60-multipass/pass-{1,2}/half0-jloc.json:4–21`, and the per-matrix records. **Comparing 54.31% to 5.71% as transfer performance mixes two different populations.** The 37× update contraction is real for all 69 matrices; among installed matrices, v7’s medians were 0.20415% and 0.01105%.

Three qualifications change the diagnosis:

1. Squaring `step_scale=0.402480270575` gives the change in **squared target displacement on a fixed problem**, not the change in the whole gradient or installed update. The cohort also changed which channels cleared `G > 2C`. The background-to-active weight ratio is bounded by the active wrong-member count, not a measured constant of 15 at every matrix. On pass 1, background contributed `0.013815 / 0.144554` of realized staying loss (**9.6%**); intact wrong steps contributed **40.5%**. Neither share tells us what would happen with that term removed.
2. A zero held-fold statistic need not mean a measured zero response: it can represent a gated or absent channel. Pass 1 installed `29a`, `32f` and `33f` with both full-set active asks zero. Nor did I find a pass-2 reset to Stock: the runner captures pass 1, retains it, reads it and passes it to the next solve (`io_influence_experiment.py:1906–1980,2082–2086,2142–2151`). A start-of-pass residual differs from one recomputed after every upstream edit; that distinction cannot explain pass 1.
3. **Identical histories control the comparison, not the origin of the error.** `ladder.py:135–155` supplies the recorded prefix in one prefill with `max_tokens=1`, not one-token-at-a-time teacher decoding. `0a == 0.0` validates the same-mode Stock/edited control; it does not make deeper states word-independent. The existing audit reports 94.9% of Clean pass-1 excess movement energy *after* the minus sign and no active target at the sign for 14/15 wrong traces (`token-dependence-audit/README.md:41–53,96–115`). Removing a staying penalty does not give an inactive step a target.

Clean’s `AUROC=0.9644` measures trace-peak discrimination, not repair. Its retrospective diagnostic counted 266/7,602 active wrong steps on H0 and 345/7,099 on H1; old v6 had 409/7,916 and 435/8,507. The often-quoted 409/14,592 uses **all** H0 answer steps, not just wrong steps. Clean H1 remains outside the fit, but its aggregate diagnostic was already known. Likewise, v6’s **11/15 strict repairs, 13/15 all-four-operation repairs, 13/15 right preserved, and 18/18 verifiable ordinary tasks exact** are separate post-run observations, not the loss and not results on Clean (`localized-fresh-check/README.md:19–29`; `localized-ordinary-spillover/README.md:20–33`).

### 3. What has to change for A and B to answer their questions

**Run A — the baseline exists; the advertised dispatch and reuse do not.** The v6 single-pass builder calls `load_cohort()` without the declaration. `io_influence_experiment.py:3032–3045` sends a custom localized cohort to v7, even for one pass; that builder requires `parameters.max_passes.value` at `1673–1678`. With explicit `max_passes=1`, scale 1 and no background, the wrapper can reach the v6 local target calculation, but it records `/7` and uses v7 finalization. For a `/6` reproduction, select by requested protocol and pass the declaration to the single-pass loader.

The runner does **not** consume the plan’s `reuse_baseline_from`. Its actual settings are:

```text
rule.reuse_stock_half0_baseline = true
rule.stock_half0_reference_baseline = studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/baseline
```

Use the Clean cohort and its recorded-token source, keep v6’s existing staying terms and `step_scale=1.0`, and **omit `background_anchor_source`**; a declaration field `bg_rows=[]` is not the switch (`io_influence_experiment.py:348–380,1689–1702,3055–3065`).

The saved baseline has the 30 expected ordered H0 IDs, 70 matrices, 140 correctly sized `.f32` files and 19,932 rows per matrix. Its index SHA is `a86589f27f14316351f2d9da4b2d591ab1942c420161d96c590264493bb7159c`. The arrays were mode `0664`; the index does not bind their contents. I checked inventory and lengths, **not all bulk content hashes**. With reuse, the runner can compare that directory to itself and print “140/140 identical” (`2611–2620,2933–2953,3057–3065`). Bind the reused bytes and call that an integrity check. If independent Stock reproduction is claimed, compare a separate capture. Also bind the **actual Clean target/reference**: v7 hashes an older `trace-overlap-complete-registered/recurrence.npz` for the recorder while constructing its targets from Clean Stock (`verify_round2.py:89–97`; runner `3017–3027`).

**Run B — there is no declaration switch for the proposed experiment.** `io_influence_path.py:1202–1224,1252–1269,1284–1341` selects active rows by `gamma`, gates turn and gain channels, shrinks donor displacement by `sigma * gamma`, and constructs independent staying and correct-mean weights. Setting scale to 1 and removing background leaves all of that in place.

A valid B must state in advance **which rows and channels receive targets**, use the unshrunk donor **turn and log-gain** on that support, and zero the intact-wrong, correct, prompt, background and correct-mean training penalties. Keep `0a` unchanged and continue to *report* drift. Carry the same objective through preconditioning, both loss implementations, gradient/curvature, held-fold ridge choice, BF16 acceptance and checkpoint selection—not just target construction (`io_influence_path.py:128–154,1544–1718,1839–1964,2126–2303`; runner `1594–1645,2094–2166`).

Call B an **achieved localized donor fit**, not a mathematical ceiling or a percentage of the whole right trace repaired. The reported closure is localized turn error; the outgoing direction is unit-normalized, and the recipient’s incoming direction plus the mean donor turn need not be unit length (`io_influence_path.py:67–80`). Even without brakes, 100% need not be attainable. A versus B also removes **two** things—staying and shrinkage. It measures their combined effect, not which caused the stall.

### Post-v7 launch checklist

1. **Wait for confirmed clean service exit without disturbing it.** Preserve the bound v7 source, declarations, Stock baseline and historical results. Do not rewrite completed declarations to match a new runner.
2. **Separate historical recovery before purging the runner.** `io_influence_eval_recovery.py:43–57,337,370,386` depends on nine runner imports and on `runner.__file__`/`ROOT`, not just two parser helpers. The historical iter3 runner matching its declaration is at commit `9c6b0df71ac5d613e197162e1f8e1f173b19f4b7`, SHA-256 `a90f486417070ee693d8eb4e139dc864bafe49c1c5002d0383a64e386c26ff79`. Preserve that identity and its provenance check.
3. **Remove the reachable legacy paths, not just four definitions.** An in-memory deletion of the four named functions still produced **seven** strict findings at runner lines `60` (two), `780`, `803`, `3043`, `3070`, and `3268`. Retire their collection, stopping/resume, dispatch, summary and result branches together; retain the helpers the localized builder actually calls. `--skip-eval` also skips identical-token evaluation while the result prose can imply it ran (`3340–3373`): a publishable result must either contain that readback or say **not evaluated**.
4. **Make the checked version the version that ships.** Reconcile the contradictory instructions, version the safeguards and Clean input bindings, remove the SHA exemption, and verify the declared training path. Replace `test_purity_guard.py:44–69`, which currently **requires the live runner to be impure**, with strict cleanliness of the real active sources plus isolated historical fixtures. Move the retired parser, free-generation and stopping tests with their implementation (`test_io_influence_path.py:276–362,1091–1269,2281–2304`).
5. **Freeze both declarations before using A’s H1 readback to alter B.** Exercise actual `/6` dispatch and baseline reuse; for B test raw donor targets, zero-support folds, derivative parity and the objective realized after BF16 installation. Require normal **and strict** purity, the repository verifier, and the relevant solver/recovery tests on the frozen sources. Select on H0 only; report H1 fixed-history closure and passive preservation separately. Neither earlier whole-build approval covers these unimplemented changes.

### Reviewed source bindings

v6 milestone tag: `d2900aef2cd08f7adb8c97de7aac59e21dd5e197`. Its declared runner SHA-256 was `421b6ccc30f5773225b4fb31c5834491ee0fcbc58f6906a5cfae3b493d919c63`.

All 12 v7 declaration SHA-256s **matched**, paths relative to `code/signal-trace/pipeline/`:

```text
0138df0d379c8534947f409ff05bc871fe0cc44ddbb9895c794194d71b74384f  weight_edit/io_influence_path.py
60dc89b56ef34c1fef5f0662f543fa7ea83badba26b398120d74dbb94568bab2  weight_edit/io_influence_experiment.py
887ee356ce9909c5b63b113efe4933af8a0e816b65f42e9e4104fb6b7584a72a  weight_edit/test_io_influence_path.py
99a28aebceca2191fb25f93dd403dbbb0368a85f101c056321fc8a9cd187079e  weight_edit/ladder.py
6a0f398eceb0224de8075f179c6818c0614b36863a9a1dd54c7282283417798e  weight_edit/a2.py
39b9c11fd9161029c481557cb206e70aa16c8d15de865febd205139bd1336e6a  weight_edit/a2_pattern.py
b4b315e5bcdcf53b3f1b4f07c58c943ebf8fcaa425068ed3630f265ded2b0995  overlap/sent_overlap.py
33990f82d6f22a10bde5f3cd7c8122fb33da606532353ac8ad7d45782ef463be  acquisition/run_a_observation.py
c0ec25ce2c21b6f2f6f48b208002fef5de54cb14184423bfee51bde9a012a75b  acquisition/export_stream_traces.py
0ace65e3f78322a5a52aa21ce515fe2624f4e6d30156934ea51315a8db2a6ffa  native_records/run_declaration.py
abf20ca239dbbdddfc19cc01f71a41c3848ab60c6d5a4d48682b691e26aec80d  paths.py
a332e2596a7e31df8f595e20b26981b3df7c4c9ea4fa70cb761a5bbf26207f64  observability/recorder.py
```

Additional reviewed working-tree SHA-256s, identified by filename:

```text
e423fd83209205e28971d4f3047fa2aebf1a8a6819bc752710cb0367c1397e50  purity_guard.py
46647dcff0d1dda7b9c5b9c20ce8dda8b5378234c023d31f5d68548dceaf1ac7  test_purity_guard.py
2bddcb17c04f0efdf8aa864ec68e1848918278137f8b9fd3c2886599b6d3a147  verify_round2.py
3c80a49398d8828ab3ff1d5300d39a07b10b5ba45918dce8251fea8bb7cf4302  io_influence_eval_recovery.py
6b0c3aea116612c511b7b32e5d8c2a3ab3730c2f626d22a5830d84b25fd4f930  test_round2_verifier.py
16a23d930ddd196a02782f82dea64e55021a6c2dd19d81559714d6d7499ad13e  test_forbidden_scan.py
8439669b6afd709cf48d83b05352e484394ade7dce06f5ba12c4fb78a553e453  pre-commit
8e8a82da7a72ae9e23e1cf534b543a1ab3545972d4faebb9a8ccef8b871bc601  STATE.md
24855d75d29e1f3b57054298cf99de5f767a98cc3f7512859e18856676c59d23  AGENTS.md
f494d7dea3359a174ed9b328b57407170888411b61a12e49147e5b7eca5f58b4  canonical-v6-clean60-anti-drift.md
c2a6b1948f64fa496714038d4490cf275a2952e82bee4061258b35c8773ae016  FOCUSED-EXPERIMENT-PLAN.md
6d456542b788d5b166c3b3002e5bf79572fca3fed300c8ce37c4144c0dab74c7  round-2-method.json
1ce4bb4551dd0ad5f940dd295eafe1e9f4aaa995b27b9f4e77bff6fa91e86732  ROUND-2.md
d8373509e138c2cf6cdf1b0011c8c9d68acd1a462f64fff8572c6f0e885a142e  clean-60-v2-cohort.json
37120cb82bde0d8e8a1544a576c9bbc5287b30d93852ee039e6002f0f407a1ff  clean-60-v2-observe-tokens.json
5394a83bc617c823b0a06fe45d04501a57e69757e0ca0b8f1508f28d113aa8fa  clean-60-v2-emergent-diagnostic.json
a194f1338950de80c43b4e0d2ad0f3ee29fae6bb07bae2a0411406d3f1b5ebeb  background-anchor-8.json
```

**Summary:** Keep v6 and Clean-60-v2; hold launch until A demonstrably runs v6 on the bound Clean baseline, B actually optimizes the declared unbraked objective, and a fresh checkout enforces the same method the review inspected.


---

## Round-2 The independent reviewer Review (`independent-reviewer-astra62-round2-review`, Astra 6.2, Nov 28, 22:38–22:50 CT)

- **Model / Effort:** `claude-the implementation agent--gpt-6.2-astra`, `effort: xhigh`, `role: verifier`, strictly read-only, `98` tool calls, `6,700,868` tokens.
- **Verdict:** **`NO` sign-off on the Round-2 tree — hold commit & Run A/B1/B2 declaration freeze until 4 concrete findings are resolved.**

### Round-2 Blockers Caught & Immediately Fixed for Round 3
1. **Active runner imported DTW alignment transitively via `sent_overlap.py`:** `io_influence_experiment.py:39` imported `matrices` from `pipeline.overlap.sent_overlap`, which imports `overlap_of` from `trace_overlap.py:37–65` (monotonic alignment + traceback). **Fixed:** moved the 3-line `matrices(layers)` helper into `io_influence_ops.py`; removed all `sent_overlap` imports from `io_influence_experiment.py` and `test_io_influence_path.py`.
2. **`purity_guard.py` missed `trace_overlap`/`sent_overlap`, relative imports, package `__init__.py`, and full 3-file core presence:** **Fixed:** added `sent_overlap`, `trace_overlap`, `overlap_of`, and `distance_path` to forbidden lists; added relative-import (`level > 0`) and package `__init__.py` resolution to `_direct_local_pipeline_imports`; required all 3 core active modules (`io_influence_{path,experiment,ops}.py`); added tests proving relative + `__init__.py` alignment imports are caught and `sent_overlap.py`/`trace_overlap.py` are absent from the reachable import tree.
3. **Manifest-backed baseline verification was optional when omitted, and directory enumeration didn't reject unexpected extra `.f32` files:** **Fixed:** `_resolve_reused_stock_half0_baseline` and `compare_identical_token_dirs` (when reusing) now require `rule.stock_half0_baseline_manifest` (`require_manifest=True`), `_verify_baseline_dir_integrity` enumerates all `*.f32` files on disk and rejects missing OR extra `.f32` files, and `evaluate_identical_tokens` strictly enforces `manifest_verified == True` & `independent_reproduction == False` on reuse.
4. **`tools/git-hooks/pre-commit` checked working tree rather than exact staged snapshot:** **Fixed:** hardened `tools/git-hooks/pre-commit` to refuse partial-staging skew on any staged verified path AND any index/working-tree skew or untracked files in core purity-guarded paths (`io_influence_*.py`, `research_guard/`, `STATE.md`, `AGENTS.md`, `inputs/clean-60-v2/`).
5. **Minor doc drift (`canonical-v6-clean60-anti-drift.md`, `ROUND-2.md:153`, `FOCUSED-EXPERIMENT-PLAN.md`):** **Fixed** in all three files.

### Round-2 What Held Up (Verified by the independent reviewer Astra 6.2)
- Run A single-pass `/6` dispatch (`_select_builder_mode`, `load_cohort(declaration)` in `build_pass`, Recorder clean reference binding, `--skip-eval` honest `"not evaluated"` prose).
- Runs B1 (`localized_stay_terms=False`) and B2 (`localized_stay_terms=False, localized_unshrunk_donor=True`, achieved localized donor fit) end-to-end math, `0a==0.0`, `n_w_act==1` variance fallback, symmetric `no_change_zero_support_fold`, and GPU-0 autograd/JVP/BF16 parity.
- Standalone `io_influence_eval_recovery.py` (zero import of `io_influence_experiment`, `ladder`, or `complete_overlap`).


---

## Round-3 The independent reviewer Review (`independent-reviewer-astra62-round3-review`, Astra 6.2, Nov 28, 22:55–23:02 CT)

- **Model / Effort:** `claude-the implementation agent--gpt-6.2-astra`, `effort: xhigh`, `role: verifier`, strictly read-only, `73` tool calls, `4,875,991` tokens.
- **Verdict:** **`NO` — hold commit & Run A/B1/B2 declaration freeze until exact staged-index verification is enforced by `pre-commit` (and a real staged snapshot exists to certify) and `round-2-method.json` labels its historical Nov 15–18 / single-token replay scope.**

### Round-3 Verified Green (All Solver/Runner/Guard/Baseline Fixes Cleared)
- **Active import closure (`27` local Python files, independently verified including relative imports & `__init__.py`):** ZERO `overlap/*`, `sent_overlap`, `trace_overlap`, `complete_overlap`, `ladder`, `vector_chance`, `full_graph`, or `native_events`; zero dynamic imports.
- **Real Clean Half-0 baseline (`_resolve_reused_stock_half0_baseline`):** **140/140 SHA-256 matches** (`8,577,935,520` bytes, `30` members, `19,932` rows/matrix, `70` matrices, zero missing/extra `.f32`, all `0444`, `manifest_verified=True`, `independent_reproduction=False`).
- **Control handling, Run A `/6` single-pass dispatch, Run B1/B2 autograd/JVP/BF16/zero-support, and `purity_guard` (6/6 tests):** all verified green.

### Round-3 Remaining Blockers & Fixes Applied Immediately for Round 4
1. **Exact staged-index verification in `verify_round2.py` + `tools/git-hooks/pre-commit`:** Added `--root` and `--data-root` to `verify_round2.py` (never falling back to working tree for `STATE.md`, `AGENTS.md`, `ROUND-2.md`, `round-2-method.json`, `code/signal-trace/pipeline/**`, `inputs/clean-60-v2/*`, or run `declaration.json`/`result.json`) plus unit test `test_staged_root_with_data_root_judges_staged_docs_and_allows_untracked_bulk_data`; rewrote `tools/git-hooks/pre-commit` to export ONLY non-sealed indexed paths (`reserved-40b` / `reserved-40-original` strictly excluded) into a temp directory via `git checkout-index` and execute the **index's own** `verify_round2.py --root "$stage_dir" --data-root "$top"` and `purity_guard.py --strict` against `$stage_dir`.
2. **Historical scope labels in `studies/04-round-2-overlap/round-2-method.json`:** Added top-level `canonical_active_method` (`io-influence-path/6` + `Clean-60-v2`, identical-token batch prefill `passed()`, `0a == 0.0`) and labeled `current_objective`'s Nov 15–18 fields and Step 5's Nov 10–14 single-token replay clause explicitly as historical provenance while preserving all historical specs intact.
3. **Minor polish items:** Changed `io_influence_ops.py` `DEVICE` to `'cuda:0' if torch.cuda.is_available() else 'cpu'` (so CPU-only test runs pass `44/44`), tightened `evaluate_identical_tokens` to strict `is True`, aligned `FOCUSED-EXPERIMENT-PLAN.md` sign-off wording, and staged the exact clean snapshot into the Git index so the independent reviewer Round 4 certifies the exact staged tree ID (`git write-tree`).


---

## Round-4 The independent reviewer Review (`independent-reviewer-astra62-round4-review`, Astra 6.2, Nov 28, 23:09–23:16 CT)

- **Model / Effort:** `claude-the implementation agent--gpt-6.2-astra`, `effort: xhigh`, `role: verifier`, strictly read-only, `63` tool calls, `4,570,816` tokens.
- **Verdict:** **`NO` — all 26 staged SHA-256s matched, all 65/65 tests passed (`44/44 + 6/6 + 13/13 + 2/2`), historical-scope conflict resolved, sealed dirs untouched, 140-file baseline check green; hold certification for 2 exact staged-verifier isolation gaps:**
  1. Staged `io-influence-path-clean60-multipass/declaration.json` cited `records/development/2026-11-28-clean-stock-cohort/clean-60-v2-emergent-diagnostic.json`, which wasn't yet staged at that historical path, and `verify_round2.py` fell back to `data_root` for `records/...` citations. **Fixed:** staged `records/development/2026-11-28-clean-stock-cohort/{clean-60-v2-emergent-diagnostic.json,README.md}`, restricted `data_root` fallback for `measured_from` strictly to untracked bulk files inside `runs_root`, exported indexed `measured_from` citations of changed runs inside `pre-commit`, and added a regression test in `test_round2_verifier.py`.
  2. With `PYTHONPATH=code/signal-trace` set, staged `verify_round2.py` could import sibling helpers from the working tree instead of `$stage_dir`. **Fixed:** pinned `Path(__file__).resolve().parents[2]` at `sys.path[0]` in `verify_round2.py` when run as `__main__`, AND executed all staged `verify_round2.py` / `purity_guard.py` calls inside `tools/git-hooks/pre-commit` under `python3 -I` (isolated mode ignoring `PYTHONPATH`).


---

## Round-5 The independent reviewer Review (`independent-reviewer-astra62-round5-review`, Astra 6.2, Nov 28, 23:20–23:24 CT)

- **Model / Effort:** `claude-the implementation agent--gpt-6.2-astra`, `effort: xhigh`, `role: verifier`, strictly read-only, `34` tool calls, `2,662,647` tokens.
- **Verdict:** **`NO` — 1 remaining metadata fallback case in `verify_round2.py:127–131`.** All 28 staged SHA-256s matched, import isolation held under hostile `PYTHONPATH` with and without `-I`, `pre-commit` passed (`no drift / CLEAN / no drift`), 13/13 verifier tests passed, and Clean-60 diagnostic resolved strictly from index. Only one release condition remained: `verify_round2.py` allowed `data_root` fallback for any path under `runs_root`, which permitted a live-only `runs/.../declaration.json` metadata citation (demonstrated on historical `calibrated-descent-development-outcome`) to pass staged verification.
- **Fixed immediately for Round 6:** Restricted `verify_round2.py` `measured_from` `data_root` fallback strictly to identified bulk binary/trace suffixes (`BULK_DATA_SUFFIXES = {'.f32', '.npy', '.npz', '.bin', '.gguf', '.jsonl', '.pt', '.safetensors'}`) inside `runs_root` (excluding `declaration.json`/`result.json` on both `inputs` and `measured_from`), and added a regression test in `test_round2_verifier.py` proving a live-only `runs/.../declaration.json` citation fails `verify_staged_index`.


---

## Round-6 The independent reviewer Review (`independent-reviewer-astra62-round6-review`, Astra 6.2, Nov 28, 23:26–23:31 CT)

- **Model / Effort:** `claude-the implementation agent--gpt-6.2-astra`, `effort: xhigh`, `role: verifier`, strictly read-only, `29` tool calls, `2,004,593` tokens.
- **Verdict:** **`NO` — Round-5 `measured_from` failure (`calibrated-descent-development-outcome`) is fixed and `pre-commit` passes (`no drift / CLEAN / no drift`), but staged verification still accepted live-only metadata through `inputs` (`overlap/cases.json`), `target_source` (`overlap/result.json`), live-only source-run lookup (`verify_staged_index:207–211`), and uncontained absolute/out-of-root `measured_from` paths.**
- **Fixed immediately for Round 7:** Unified all three fields (`inputs`, `target_source`, `measured_from`) plus `outputs` in `verify_round2.py` behind `_resolve_repo_path` (strictly rejecting absolute paths and `../`/symlink escapes outside `root_res`) and `_is_permitted_live_bulk` (strictly restricting live `data_root` fallback to identified bulk binary/trace suffixes — and bulk `.f32`/etc. subdirectories for `inputs` only, never `.json`/metadata files, run roots, or `clean-60-v2/*`), removed `load_runs(data_res)` from `verify_staged_index` so only staged runs qualify as source runs, and added regression tests in `test_round2_verifier.py` covering every single Round-6 case (`overlap/cases.json` in `inputs`, `overlap/result.json` in `target_source`, unstaged source run `live-only/recurrence.npz`, absolute/relative out-of-root `measured_from`, plus positive pass on live bulk `.npz` and bulk `.f32` subdir under a staged run).


---

## Round-7 The independent reviewer Review (`independent-reviewer-astra62-round7-review`, Astra 6.2, Nov 28, 23:36–23:39 CT)

- **Model / Effort:** `claude-the implementation agent--gpt-6.2-astra`, `effort: xhigh`, `role: verifier`, strictly read-only, `29` tool calls, `2,009,032` tokens.
- **Verdict:** **`NO` — all 6 Round-6 negative & positive regressions (`#4–#9`) verified passing, `pre-commit` passes (`no drift / CLEAN / no drift`), 13/13 verifier tests & 6/6 purity tests pass, 28/28 SHA-256s match; hold commit for 2 symmetric export/symlink fixes:**
  1. `tools/git-hooks/pre-commit` exported indexed `measured_from` refs for changed runs, NOT indexed `inputs`/`target_source` refs outside `clean-60-v2/` — demonstrated on unmodified tracked `acquisition-single-card` whose indexed `inputs/observation/response-correspondence/index.json` was omitted from `$stage_dir`.
  2. In `verify_round2.py`, `_resolve_repo_path` resolved symlinks before `_is_permitted_live_bulk` checked symlink/reserved-name rules, so direct live symlink files bypassed the symlink check.
- **Fixed immediately for Round 8:** Added `export_changed_run_indexed_refs` (`--export-changed-refs`) to `verify_round2.py` (invoked by `tools/git-hooks/pre-commit` under `python3 -I`) to export ALL non-sealed Git-indexed `inputs`, `target_source`, and `measured_from` refs (plus tracked symlink targets inside `$stage_dir`) while filtering every entry against `reserved` before `git checkout-index`; added component-wise `_resolve_live_bulk_path` checking `is_symlink()` and `'reserved'` BEFORE resolving across `inputs`, `target_source`, and `measured_from`; and added unit regressions in `test_round2_verifier.py` for direct live symlink files, intermediate symlink dirs, `reserved`-named live files, and the real tracked `acquisition-single-card` positive export+verify test.


---

## Round-8 Verification & Final Round-9 Certification (`independent-reviewer-astra62-round8-review` & `independent-reviewer-astra62-round9-cert`, Astra 6.2, Nov 28, 23:43–23:47 CT)

- **Model / Effort:** `claude-the implementation agent--gpt-6.2-astra`, `effort: xhigh`, `role: verifier`, strictly read-only (`29` tool calls / `1,301,684` tokens in Round 8; `10` tool calls / `425,002` tokens in Round 9).
- **Round-8 Evidence (exact tree `153cff3a428949eb9d308d5de894660687c1091a`):**
  - `28` staged files, `0` byte skew, all 4 updated SHA-256s matched both index and working tree.
  - Real `acquisition-single-card` CLI export+verify exited `0` (`round-2 verifier: no drift`, `before_export=False -> after_export=True`, `exported_index_json_matches_git_index=True`, `sealed_directory_components_exported=0`, `changed_ref_export_added_reserved_names=0`).
  - Live direct symlink file, intermediate symlink directory, and `reserved`-named live file all rejected across `inputs`, `target_source`, and `measured_from`.
  - Hostile-`PYTHONPATH` `./tools/git-hooks/pre-commit`: exit `0` (`no drift / CLEAN / no drift`); `test_round2_verifier.py`: **14/14 OK**; `test_purity_guard.py`: **6/6 OK** (on top of Round-4's **44/44 OK** `test_io_influence_path.py` on CPU and GPU 0, 27-file alignment-free import closure, and 140/140 SHA-256 Clean-60-v2 baseline check).
  - Round 8 flagged only that the Round-8 prompt loosely asked for zero `reserved`-named paths in the whole hook export while `code/signal-trace/pipeline/acquisition/prepare_holdout_ utility` is intentionally exported as tracked `pipeline/` Python source for `check_forbidden`/`purity_guard` inspection.
- **Final Round-9 Verdict (`independent-reviewer-astra62-round9-cert`):** **`YES — certified exact staged tree `153cff3a428949eb9d308d5de894660687c1091a` for the anti-drift/code-gap closure commit`** under the exact three-point invariant (zero sealed dataset paths `reserved-40b`/`reserved-40-original` in `$stage_dir`, zero `reserved`-named paths added by `export_changed_run_indexed_refs`, tracked `pipeline/` source intentionally exported).
- **Committed untouched via certified `pre-commit` hook:** commit **`008ee5b93895a29ced222d03809e41ca931f9eb3`** (`HEAD^{tree} == 153cff3a428949eb9d308d5de894660687c1091a`, zero `--no-verify`).


---

## Round-10 Independent Whole-Build CCD Audit (`peer-session-ref`, Astra 6.2 `max`, Nov 28 23:54 – Nov 29 00:11 CT)

- **Model / Effort:** `claude-oai--6.2-astra` (`max` effort, fresh CCD session, 123 turns, strictly read-only).
- **Verified Green:** Solver & A/B comparison math (Run A `/6` single-pass, Run B1 unbraked shrunken + passive drift, Run B2 raw donor turn + log-gain, `n_w_act == 1`, zero-support refusal, Half-1 out-of-sample scoring), zero token/DTW/dynamic-loader leakage across all 27 reachable local modules, `64/64` tests + `pre-commit`, `140/140` Half-0 baseline arrays (`8,577,935,520` bytes), and `9,311,304,896`-byte Stock GGUF (`6a737131...1b575c`).
- **Verdict:** **`NO` — hold declaration freeze until 3 launch-check/guard enforcement blockers + 2 reporting corrections are fixed:**
  1. **Staged verifier read live archive/loss metadata & missed external reference-change rechecks (`verify_round2.py:328`, `pre-commit:58`):** Fixed by reading `recorded_losses` (`disk_root=data_res` for absence check only, zero discarded `unlisted` problems) and `input_archives` strictly from `stage_res` (exporting `input-archives/`, `recorded-losses.json`, and `parameter-sources/` evidence from Git index), and passing all staged changed paths (`--changed-paths-file`) so `affected_staged_runs` automatically re-verifies any unchanged declaration whose referenced `inputs`, `target_source`, `measured_from`, or covering archive record changed.
  2. **Purity guard missed dynamic loaders & excluded `pipeline.research_guard` (`purity_guard.py:218,252`):** Fixed by forbidding dynamic import/exec primitives (`importlib`, `runpy`, `imp`, `__import__`, `import_module`, `spec_from_file_location`, `exec_module`, `find_spec`, `load_source`, `run_module`, `run_path`, bare `eval`/`exec`/`compile`, `builtins.*`) across the full closure and removing the `pipeline.research_guard` subtree exclusion (traversing all `pipeline/research_guard/*.py` files, limiting table self-matching exclusion strictly to `purity_guard.py` itself while still scanning it for dynamic loaders).
  3. **Starting GGUF not SHA-256 verified against `declaration['model_sha256']` before editing (`io_influence_experiment.py:256,467`):** Fixed via `_copy_and_verify_model_gguf` (streaming SHA-256 verification on copy, unlinking `dst` on mismatch) in `build_pass` (before baseline/edit), `build_iterative_localized_passes` (every pass copy + Stock fallback), and `expected_model_sha256` verification inside `acquire_same_mode_baseline` (including `orig-half1`).
  4. **MLflow `reference_sha256` overwrite (`io_influence_experiment.py:606,1271,1498,2256`, `wp_trace_export.py:35`):** Fixed by binding `baseline_index_sha256=baseline_sha` on matrix/eval contexts so `reference_sha256` retains the invocation cohort/reference digest, and promoting `target_source_sha256`, `cohort_source_sha256`, `cohort_tokens_source_sha256`, and `baseline_index_sha256` in `wp_trace_export.TRACE_FIELDS`.
  5. **Multipass `/7` Pass-1 rejection promotion (`io_influence_experiment.py:919,1567`):** Fixed `_apply_localized_pass_stopping_decision` (promoting a pass ONLY when `j_stay < stay_ceiling` AND `j_total < min(best_j_loc, stock_j_val)`) and promotion fallback (`best_model_path is None` falls back to verified Stock GGUF with `best_pass = 0`, `improved_over_stock = False`, `matrices = []`).
- **Round-10 Re-Audit on `9701718d4` (Nov 29, 00:41–00:46 CT):** Closed findings #3 (GGUF SHA verification), #4 (MLflow tags), and #5 (`/7` stopping); kept 2 narrow safeguard edges open:
  1. `affected_staged_runs` still read deleted archive receipts from working-tree `data_root` instead of Git `HEAD` (demonstrated on deleting `70985a4de25b-baseline.json`: 25 consumers with working-tree file vs 0 without). **Fixed:** Read previous archive mappings strictly from `git show HEAD:<path>` (never working tree), pass `--no-renames` in `pre-commit` so renames emit both old and new paths, and added the 25-consumer + working-tree-isolation regression in `test_round2_verifier.py`.
  2. `purity_guard.py` exempted its whole file via `dynamic_only=True` instead of exempting only the 5 string literals in `FORBIDDEN_STRING_SUBSTRINGS`. **Fixed:** Removed `dynamic_only`, added `_exempt_table_string_ids` exempting strictly top-level `FORBIDDEN_STRING_SUBSTRINGS` string constants, and added executable-code self-scan regression tests in `test_purity_guard.py`.
