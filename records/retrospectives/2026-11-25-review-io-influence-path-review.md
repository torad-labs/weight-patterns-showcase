# the independent reviewer Independent 4-Paper Whole-Build Review: `io-influence-path/1` (`io-influence-path-pass1`)

- **Date:** November 25, 2026 (CT)
- **Reviewer:** The independent reviewer Whole-Build Reviewer
- **Scope:** End-to-end mathematical, algorithmic, runtime, observability, provenance, and 4-paper research-alignment audit of `io-influence-path/1` (`io_influence_path.py`, `io_influence_experiment.py`, `test_io_influence_path.py`, composed dependencies) and prospective run `studies/04-round-2-overlap/runs/io-influence-path-pass1/declaration.json`.
- **Execution Verdict:** **YES (Round 2 Final Sign-Off, Nov 25 ~04:05 AM CT)** — All 4 Round-1 blocking findings (and all non-blocking hygiene items) are independently verified fixed on the exact updated source digests recorded in Section 6 below. Approved to set `whole_build_review.accepted = true` in `declaration.json` and launch `io-influence-path-pass1` via the 3-arg direct script invocation `[python, code/signal-trace/pipeline/weight_edit/io_influence_experiment.py, <abs_run_dir>]`.
- **Core Construction Soundness:** **SOUND** — The zero-token, zero-DTW per-matrix Input→Output influence formulation (`T_k`, `L_k`, exact `A^perp`/`A^para` operators, exact trace-matched combined `(B_perp, B_para)` Kronecker preconditioner, Paper 3 §5.4 float32-exhaustion CG with deterministic float64 wrong-group pooling, strict Half 0 vs Half 1 zero-leakage split, `0a` turn exclusion, same-mode BF16 baseline) is mathematically faithful to Marcos's November 25 direction and the four primary papers.

---

## 1. Primary Documents Read Directly & Exact Re-Computed SHA-256 Inventory

I directly read **all four primary research papers** in full (including all equations, figures, tables, appendices, and limitations), plus `STATE.md`, `studies/04-round-2-overlap/ROUND-2.md`, `studies/04-round-2-overlap/round-2-method.json`, `journal/2026-11-07-{clarifications,multitrace-purpose,round-two-restart}.md`, `journal/2026-11-15-computation-not-state-values.md`, `tools/box-image/TRACING.md`, `studies/04-round-2-overlap/runs/state-overlap/declaration.json`, `records/development/2026-11-24-trace-overlap-visuals/{dry_run_70mat.json,run_io_dry_run_70mat.py}`, and every line of the implementation and its composed dependencies (`ladder.py`, `a2.py`, `a2_pattern.py`, `tube.py`, `sent_overlap.py`, `run_a_observation.py`, `export_stream_traces.py`, `run_declaration.py`, `verify_round2.py`, `recorder.py`, `observability/__main__.py`, `wp_trace_export.py`, `wp_training.py`, `wp-box-track`).

### Research Goal Audited Against (`STATE.md` & Nov 25 Direction)
- **Hypothesis:** A capability leaves a recurring difference between the traces of correct and wrong answers, and editing the weights where that recurring difference lives repairs the capability reliably — repairing failing answers, leaving correct ones intact, and carrying to answers no fit used. The judge is the computational trace, not the token.
- **November 25 direction:** Remove single-reference token alignment / DTW / wording templates (`expanded-004-h1`) and uniform global step sizes; return to the 3rd paper's per-matrix path-order inverse chain (`how-the-path-edit-works.pdf`, Eqs. 4–8) acting directly on each matrix's complete Input→Output influence — directional turn $T_k = \hat{h}_{\text{out}} - \hat{h}_{\text{in}}$ (excluding `0a`'s token-embedding turn) and radial log-gain $L_k = \log(\|h_{\text{out}}\|/\|h_{\text{in}}\|)$ — while holding fitting correct answers and prompt rows at their fixed original same-mode baseline.

### Exact SHA-256 Inventory (Independently Re-Computed via `sha256sum`)

| File | SHA-256 |
|---|---|
| `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf` | `a5761c87f7760d13cfe38d754fb8d0921460fc85f2a4b00ffd4bceb33d81e080` |
| `reports/how-the-trace-derived-edit-works.pdf` | `10de7506371d4bc40f0c3dd255d450c60a949891513e5050e58870a9bda91410` |
| `reports/how-the-path-edit-works.pdf` | `fced267c17a61c5da09fe9bb2b0fe4cabb618fbbd2a8542c4c64e38be76aacc2` |
| `reports/Iterative_Learning_from_Computational_Traces.docx` | `71cc3dfcfbf386898f706c571ad5539ef2f20629e510abc5710b003d2eb07149` |
| `code/signal-trace/pipeline/weight_edit/io_influence_path.py` | `3a0cae0d606942aa9b114ef946a927bacf1825a0deab686fbfb1136005fcc7e3` |
| `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py` | `87ffb55df6e01c142e4cc1a17b5fb531b9e92ca5e614f26fe4d4ea70791a40ed` |
| `code/signal-trace/pipeline/weight_edit/test_io_influence_path.py` | `fa058929ca8b1080a5ba0f2eaf3ad50ff545c4b256273ee15c5db37f2a18cc51` |
| `code/signal-trace/pipeline/weight_edit/ladder.py` | `99a28aebceca2191fb25f93dd403dbbb0368a85f101c056321fc8a9cd187079e` |
| `code/signal-trace/pipeline/weight_edit/a2.py` | `6a0f398eceb0224de8075f179c6818c0614b36863a9a1dd54c7282283417798e` |
| `code/signal-trace/pipeline/observability/recorder.py` | `a332e2596a7e31df8f595e20b26981b3df7c4c9ea4fa70cb761a5bbf26207f64` |
| `code/signal-trace/pipeline/weight_edit/a2_pattern.py` | `39b9c11fd9161029c481557cb206e70aa16c8d15de865febd205139bd1336e6a` |
| `code/signal-trace/pipeline/overlap/sent_overlap.py` | `b4b315e5bcdcf53b3f1b4f07c58c943ebf8fcaa425068ed3630f265ded2b0995` |
| `code/signal-trace/pipeline/acquisition/run_a_observation.py` | `33990f82d6f22a10bde5f3cd7c8122fb33da606532353ac8ad7d45782ef463be` |
| `code/signal-trace/pipeline/acquisition/export_stream_traces.py` | `c0ec25ce2c21b6f2f6f48b208002fef5de54cb14184423bfee51bde9a012a75b` |
| `code/signal-trace/pipeline/native_records/run_declaration.py` | `0ace65e3f78322a5a52aa21ce515fe2624f4e6d30156934ea51315a8db2a6ffa` |
| `studies/04-round-2-overlap/runs/io-influence-path-pass1/declaration.json` | `4965706363e3368e91af6cfa0e2611400edd94d273af3dc6f8ccc9b88720d42c` |

---

## 2. Blocking Findings (Must Be Fixed Before Running `io-influence-path-pass1`)

Every blocker below was independently reproduced in read-only GPU/CPU checks against the real Half 0 cohort data and live repository contracts (zero model or run files modified).

### Blocker 1 — Inverted Kronecker preconditioner (`build_preconditioner`) + hard unconverged CG iteration caps (`16`/`24`) + broken restart logic materially corrupt ridge selection and the realized BF16 weight edit
- **Where:** `code/signal-trace/pipeline/weight_edit/io_influence_path.py:89-98` (`build_preconditioner`), `:252-256` (`row_w`), `:407-408` (`max_steps=24, grad_tol=1e-3`), `:436-461` (`along <= 0` abort, `range(12)` halving cap, no preconditioner rebuild on restart), `:489-490` (`max_steps_cv=16, max_steps_final=24`).
- **Root cause:**
  1. `make_problem` sums orthogonal and radial chance weights into one scalar row weight `row_w = (stay_w_perp + stay_w_para) / n_s` (lines 254–256). Across the 70 matrices on strict Half 0 (15W + 15C), **`stay_w_para / stay_w_perp = C_T / C_L` has median `90.2×` and reaches `1,025.5×`** (`2a`: `1025.5×`, `24a`: `762.1×`, `13a`: `527.3×`, `9f`: `381.2×`).
  2. `build_preconditioner` multiplies `gram(x, row_w * ratio^2)` by `ladder.output_action(merge, out_w)` (`ladder.py:296-307`), which computes **only** the orthogonal output Hessian $B_\perp = P_y g P_m g P_y = P_y g^2 P_y - v v^\top$ where $v = P_y(g \odot d)$. That **subtracts** the exact radial direction $v v^\top$ where the true Hessian has its **largest** eigenvalue (`w_para * v v^T`), while inflating the 1,535 orthogonal directions by up to `1,025×`! (Note: `run_io_dry_run_70mat.py:176-178` used only `w_perp` / `stay_w_perp` in `row_w`; adding `+ w_para` / `+ stay_w_para` during porting broke the output-action match.)
  3. Paired with the hard, undeclared iteration caps `max_steps_cv = 16` / `max_steps_final = 24` (deviating from Paper 3 Section 5.4, where solves run 25–92 steps to float32 convergence and rebuild the preconditioner on failed directions), CG stops severely unconverged and distorts CV ridge selection.
  4. Inside `refine_io`:
     - Lines 436–438: `if along <= 0.0: break` **immediately terminates** nonlinear CG when a Polak–Ribière conjugate direction loses descent instead of restarting along the preconditioned gradient `z` when `not fresh` (compare `ladder.py:375-392`).
     - Line 459: on restart, `basis` is reused rather than rebuilt at current `merge` (deviating from Paper 3 Section 5.4 and `ladder.py:389`).
     - Line 447: halving is hard-capped at `12` (`2^-12`) instead of float32 step exhaustion (`ladder.py:381`).
- **Empirical reproduction on real Half 0 data (`input-overlap` rows, GPU 0, TF32 off):**
  - At the **same** ridge selected by current `solve_matrix_bf16`, comparing current `build_preconditioner` (`cur`) vs the exact combined output action $B = c_\perp B_\perp + c_\parallel v v^\top$ (`exa`):
    - **`12f`**: `cur(24)` stops at `obj = 1.8406` (`grad_r = 0.1568`) — **8.9× higher** than `exa(24)` (`obj = 0.2072`, `grad_r = 0.0082`) in the exact same 24 iterations! Even `cur(120)` only reaches `obj = 0.9859` (`grad_r = 0.1090`).
    - **`8a`**: `cur(24)` stops at `obj = 0.7889` (`grad_r = 0.0327`) vs `exa(24)` `0.4033` (`cur(120)` `0.2953`).
    - **`2a`**: `cur(24)` stops at `obj = 1.3165` vs `exa(24)` `0.7920` (`cur(120)` `0.7766`).
    - **`14a`**: `cur(24)` stops at `obj = 0.1344` (`grad_r = 0.0322`) vs `exa(24)` `0.0711` (`grad_r = 0.0032`).
    - **`24a`**: `cur(24)` stops at `obj = 0.3639` (`grad_r = 0.3236`, 32% unconverged!) vs `exa(24)` `0.2104`.
  - End-to-end `solve_matrix_bf16` (including 2-fold BF16 CV and realized BF16 weights):
    - **`8a`**: Current chose `k = 25.0` (`ridge = 1.063e-2`, `held_ratio = 0.1417`, `dw/w = 2.514%`, `hcos = +0.393`, `full_loss = 7.643 -> 0.144`) vs exact preconditioner (`32/48` steps) `k = 21.5` (`ridge = 7.238e-2`, **6.8× stronger ridge**, **34% smaller** `dw/w = 1.669%`, better `held_ratio = 0.1280`, higher `hcos = +0.505`, `full_loss -> 0.109`). Realized BF16 weight cosine is only **`+0.6439`** (a ~50° rotation).
    - **`12f`**: Current gave `held_ratio = 0.2251`, `hcos = +0.354`, `full_loss = 7.598 -> 0.425`, **`c_drift = 0.00912`** vs exact `held_ratio = 0.2072`, **`hcos = +0.477`**, **`full_loss -> 0.082` (5.2× lower)**, and **`c_drift = 0.00479` (47% lower correct-answer drift!)**. Realized BF16 weight cosine is only **`+0.6583`**.
    - **Non-determinism amplification:** Across two back-to-back calls to current `solve_matrix_bf16` on identical Half 0 `8a` inputs on the same GPU 0, unconverged 16-step CV + CUDA `index_add_` floating-point atomicAdd jitter flipped `eval_k(22) < eval_k(20)`, causing a **32× jump in chosen ridge** (`k = 20.0`, `dw/w = 0.931%` vs `k = 25.0`, `dw/w = 2.514%`).
- **Required fix:**
  1. Build the exact combined `(A^perp, A^para)` Kronecker preconditioner weighting $B_\perp$ by per-row `rp` and $B_\parallel = v v^\top$ by per-row `rl` (eliminating the orthogonal/radial inversion and restoring true `top`).
  2. Fix `refine_io`: restart from `z` (do not `break`) when `along <= 0.0` and `not fresh`; rebuild the preconditioner at `merge` on failed conjugate directions (Paper 3 Section 5.4); remove the 12-halving cap (use float32 step exhaustion); converge CG properly (rather than truncating at 16/24 steps with `grad_r = 0.15–0.32`), and either derive stopping from float32 precision (`ladder.py:381`) or declare/measure any effort cap explicitly in `declaration.json`.
  3. Eliminate CUDA `index_add_` non-determinism in wrong-answer group-mean reductions (only 7–15 wrong answers, e.g. deterministic matrix/segmented reduction or float64 deterministic sum).

### Blocker 2 — Ridge-search BF16 zero-plateau trap (`k=0, 2` both unchanged $\implies$ `way = 0.0`) and undeclared hard cap `abs(k_cur) < 28.0`
- **Where:** `code/signal-trace/pipeline/weight_edit/io_influence_path.py:575-591, 595-604`.
- **Root cause:**
  1. Lines 575–576 test `k = 0.0`, `k = 2.0`, and `k = -2.0`. Whenever `ridge = top` and `ridge = top / 4` are both strong enough that every weight change rounds to zero in BF16 (`unchanged == True`, `ratio == 1.0`), both `eval_k(2.0) < r0` and `eval_k(-2.0) < r0` evaluate `1.0 < 1.0` (`False`), setting `way = 0.0`. The walk aborts immediately without ever probing `k = 4, 6, ...` where BF16 weights begin to move, silently misclassifying a valid matrix as `no_change_held_out_not_improved`. (While 0/59 Stock `input-overlap` matrices hit this on Pass 0, downstream matrices whose remaining residual is partially closed by earlier edits can easily enter this plateau.)
  2. Line 578 uses an undeclared hard cap `abs(k_cur) < 28.0` (already saturated at `29.0` on `12f`/`13f` in `dry_run_70mat.json`), contrary to `AGENTS.md`'s Numbers rule and `ladder.py:422` (`limit = int(np.floor(-np.log2(EPS))) = 23`, derived from IEEE float32 machine epsilon once `top` is accurately scaled).
  3. Line 598 returns `best_k` instead of `ridge_exp` on rejected matrices, causing `io_influence_experiment.py:323` (`rec.get('ridge_exp')`) to log `null` in `build.jsonl`.
- **Required fix:**
  - If `tried[0.0]['unchanged']` is True, step toward weaker ridges (`k += 2.0`) until weights first move (or reach the float32 precision limit) before testing whether `way == 0.0`.
  - Derive the ridge-exponent bound from IEEE float32 epsilon (`int(np.floor(-np.log2(EPS)))`, matching `ladder.py:422`), and record `ridge_exp` consistently on both accepted and rejected records.

### Blocker 3 — Observability contract (`TRACING.md` / `research-operations/1`), declaration bindings, and unsafe mid-run resume
- **Where:** `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py:122-157, 174-182, 243-330, 437-460, 614-623, 684-688` and `studies/04-round-2-overlap/runs/io-influence-path-pass1/declaration.json:34-39, 52-88`.
- **Concrete defects verified against `wp_trace_export.py`, `wp_training.py`, `wp-box-track`, `TRACING.md`, and `AGENTS.md`:**
  1. **Missing `wp_folder` MLflow tag:** `io_influence_experiment.py:618` passes `run=run.name` to `Recorder(...)`, whereas `wp_trace_export.py:38` promotes `folder` (not `run`) to `wp_folder`. Verified directly with `wp_trace_export.trace_tags`: `wp_folder` is missing on every trace.
  2. **Missing `reference_sha256` and post-edit `model_sha256` (`TRACING.md:33-37`):** Neither `reference_sha256` (baseline/reference identity) nor `model_sha256` (known from `edit_doc['model_sha256']` before `eval.fresh_generation`) is emitted on spans.
  3. **Live-process detection & declaration provenance gaps:**
     - `declaration.json` has neither `program` nor `observability.entrypoint` + `observability.sources` (it uses singular `observability.source`), so `wp_training.declared_script` (`wp_training.py:105-134`) cannot match the running process and `wp-box-track:485-490` marks `process.status = 'UNKNOWN'` throughout the run until `session_end`.
     - `declaration.json['implementation']` omits 6 directly imported pipeline modules (`run_a_observation.py`, `export_stream_traces.py`, `run_declaration.py`, `sent_overlap.py`, `a2_pattern.py`, `paths.py`).
     - `declaration.json['parameters']['chance_normalization']['measured_from']` cites `studies/04-round-2-overlap/runs/trace-overlap-complete-registered/recurrence.npz`, which stores DTW-aligned turn chance only and has **no** log-gain `C_L`; `io_influence_experiment.py` never reads `recurrence.npz` and instead computes `(C_T, C_L)` from Half 0's same-mode baseline using `reports/how-the-path-edit-works.pdf` Eq. 2.
  4. **Unsafe / broken resume path:** `build_pass`, `acquire_same_mode_baseline`, and `evaluate_fresh_generation` include resume branches, yet restarting after an interruption breaks in four ways:
     - `Recorder` (`recorder.py:51`) opens `observability/events.jsonl` in `'x'` mode, silently catching `FileExistsError` and dropping all events on restart.
     - `passed(...)` and `observe(...)` (`run_a_observation.py:88`) raise `ValueError('Existing observation must be inspected, not overwritten')` if `passes/baseline-*`, `passes/mXX-*`, or `own/batch-*` already exist.
     - **Silent weight corruption hazard:** If interrupted between `_write_gguf_matrix(partial, binding, realized)` (line 295) and `log_path.open('a')` (line 328), restarting runs `passed(partial, ...)` with matrix `k` **already mutated** while `weights_of(tensors, layer, kind)` (line 250) loads `w` from **`ORIGINAL_MODEL`** (`ladder.py:725`), silently corrupting matrix `k`!
     - `except BaseException` (line 684) logs `status='FAILED'` instead of `'KILLED'` on `KeyboardInterrupt` (`TRACING.md:163`).
- **Required fix:**
  - Emit `folder=run.name`, `reference_sha256` (e.g. `baseline/index.json` digest once acquired, or `target_source` digest at init + baseline digest on pass spans), and `model_sha256=edit_doc['model_sha256']` on `eval.fresh_generation`.
  - Map `KeyboardInterrupt` to `status='KILLED'` (matching `observability/__main__.py:85`).
  - Add `program` (or `observability.entrypoint` + `observability.sources`) and all directly imported pipeline modules to `declaration.json`, and fix `chance_normalization.measured_from`.
  - Enforce clean no-silent-restart on an already-started run (refusing if `observability/events.jsonl` or `partial` exists, matching `TRACING.md:133` and `observability/__main__.py:70-71`), or fix all three resume hazards atomically so no interrupted write can desynchronize `partial` from `build.jsonl` or silently disable tracing.

### Blocker 4 — `corr_drift_rms` definition mismatch in `evaluate_fresh_generation` & missing per-answer trace records (`round-2-method.json:114`)
- **Where:** `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py:496-528, 573-588`.
- **Root cause:**
  1. Inside `eval_detailed` (`io_influence_path.py:339`), `corr_turn_drift_rms` is the **per-row RMS** $\sqrt{\frac{1}{|C_{\text{rows}}|}\sum_r \|T_r^{\text{edit}} - T_r^{\text{orig}}\|^2}$. Inside `evaluate_fresh_generation:split_metrics` (`io_influence_experiment.py:505`), `corr_drift_rms` is instead computed as $\|\bar{T}_C^{\text{edit}} - \bar{T}_C^{\text{orig}}\|_2$ — the norm of the **group mean** shift (`c_orig_T = orig_T[c_m].mean(0)`). Opposite-sign drifts across individual correct answers cancel out in the group mean, systematically under-reporting actual correct-answer disruption under the same metric name!
  2. `round-2-method.json:114` (`per_failure_evidence`) mandates: *"Report each wrong answer: its fields before and after the edit, and where its own trace carries the group's discrepancy."* `fresh-evaluation.json` currently saves only group-averaged arrays under `computational_trace` and per-answer parsed physics text under `descriptive_physics_audit['answers']`, with **zero per-answer trace metrics**.
- **Required fix:**
  - In `split_metrics`, compute and report **per-answer RMS** correct drift $\sqrt{\frac{1}{|C|}\sum_{i \in C} \|T_i^{\text{edit}} - T_i^{\text{orig}}\|^2}$ (and same for log-gain) as the primary `corr_drift_rms` (retaining group-mean shift under an explicit separate key `corr_mean_drift_rms`).
  - Record per-answer computational trace summaries for all 60 answers (`id`, `split`, `originally_correct`, `along_turn_median`, `sideways_turn_median`, `before_rms_median`, `after_rms_median`, `self_turn_drift_rms_median`, `along_gain_median`, `self_gain_drift_median`, and per-matrix summaries where needed) in `fresh-evaluation.json['computational_trace']['answers']`.

---

## 3. Verified Components (Audit Passes)

1. **Zero token alignment, zero DTW, zero wording template, zero Half 1 leakage:** Confirmed line-by-line across `io_influence_path.py` and `io_influence_experiment.py`. `split_halves` partitions the 60 members deterministically into disjoint `Half 0` (15W + 15C) and `Half 1` (15W + 15C). `Half 1` never enters `acquire_same_mode_baseline`, `compute_stock_target`, `make_problem`, `solve_matrix_bf16`, ridge CV, or the write gate. `reserved-40b` and no-fit panels are untouched.
2. **Exact algebra of `MergeIO` operators, loss, gradient, and Eq. 8 curvature:** Independently derived by hand (including exactness of $P_y = I - \hat{y}\hat{y}^\top / D$ with `NORM_EPSILON = 1e-6 > 0`, exactness of `T_r(W) - T_r^0 = merge.to - (h_unit + orig_turn)` at fixed arriving `h_r`, and exactness of the `-0.5 * dL/dW` gradient and Gauss–Newton curvature across mean-pooled wrong rows and per-row staying rows). All 5 unit/finite-difference tests in `test_io_influence_path.py` pass (`1.06 s`).
3. **Exact `ggml_fp32_to_bf16` parity & column-major `'F'` GGUF layout:** Verified `rounded_bf16_exact` against `a2.from_bf16(a2.to_bf16(...))` with `0` bit mismatches across normals, subnormals, signed zeros, half-ULP ties, and near-overflow values; verified `_write_gguf_matrix`'s `ravel(order='F')` matches raw bytes of `google_gemma-4-E2B-it-bf16.gguf` bit-for-bit on `0a`, `0f`, and `34f`.
4. **`0a` token-embedding turn exclusion (`exclude_first_merge_turn = True`):** Properly sets `sigma_turn = 0.0` at `0a` while keeping `stay_w_perp` active. On strict Half 0, `G_L / C_L = 0.72 <= 2.0` at `0a`, so `0a` cleanly leaves the matrix unchanged (`written = False`).
5. **Same-mode baseline & row alignment:** `acquire_same_mode_baseline` and `build_pass` both use `passed()` (`conditional`, `projection`) + `rounded_bf16_exact(x)` (matching native multi-token CUDA `ggml_mul_mat` per `tube.py:multiplied`) and identically aligned `[answer_steps..., question_positions...]` indexing (`steps=14,592`, `question=5,159`, `total=19,751` on Half 0).
6. **Peak VRAM headroom at `12288`-wide matrices (`15f..34f`):** End-to-end synthetic `solve_matrix_bf16` at `N=19,751, d_in=12,288, d_out=1,536` (`34f`) completed cleanly on GPU 0 at `peak_alloc = 8.69 GB`, `peak_res = 12.15 GB` (out of `15.93 GB` free; disk has `229 GB` free).
7. **Post-hoc descriptive physics audit isolation & parity:** Verified `0/60` diffs between GGUF vocab decoding and `llama.cpp` `result.json['content']`, and `30/30` correct / `0/30` wrong on the 60 original answers. Strictly read-only post-hoc; never enters loss, CV, or stopping.
8. **Repository integrity & `verify_round2.py`:** `git status -uno` confirms **zero** sealed Paper 1 files modified (only `studies/04-round-2-overlap/ROUND-2.md` modified among tracked files). Both `verify_round2.py` (`no drift`) and `check_native_run` pass on `declaration.json`. `wp_trace_export.event_record` and `complete_tree` accept all emitted event shapes without error.

---

## 4. Non-Blocking Observations & Open Scientific Risks (4-Paper Perspective)

1. **Paper 3 Section 5.1 & Paper 4 risk — Per-merge turns do not sum to post-merge state heading:** Paper 3 Section 5.1 showed that turn gaps write and take back across layers and leave per-layer embeddings (merge 3) uncompensated; while Marcos's Nov 15 clarification explicitly prioritizes the relational I/O transform over state values and `io-influence-path/1` adds radial log-gain and excludes `0a`'s turn, holding $T_k = \hat{m}_k - \hat{h}_k$ at $T_k^0$ on staying rows when incoming $\hat{h}_k$ has drifted from $\hat{h}_k^0$ preserves the *local increment* rather than restoring the *heading*. Monitor `pre_corr_drift_rms` and post-merge state drift closely across layers `9..34`.
2. **Paper 4 risk — Whole-answer mean pooling over ~500 tokens:** Averaging `(T_k, L_k)` over all generated tokens of an answer cleanly eliminates token alignment and wording coupling, but pools setup, kinetic-energy, descent-sign, friction, climb, and verdict steps together. A matrix edit could satisfy the response-mean shift on non-descent tokens while under-correcting (or disturbing) the descent calculation itself. Fresh natural generation on strictly unseen Half 1 (including checking for new non-descent arithmetic errors as seen in Paper 2 Section 9.2 and Paper 3 Section 6.2) is therefore decisive.
3. **Paper 3 Section 6.4 & Paper 4 risk — Single-pass original-text build vs edited generation:** Pass 1 reads `passed(partial, ...)` on original answer text (`conditional`), whereas edited models diverge in wording early when generating freely (`natural`). This is valid and intentional for Pass 1 (matching Paper 3 Section 5.6); any Pass 2 must refresh trajectories from the edited model rather than refitting original text.
4. **Staying vs wrong-mean chance-weighting balance (`1/C_T`, `1/C_L`):** `stay_w_perp = 1/C_T` and `stay_w_para = 1/C_L` weight per-token staying displacements using 15-member group-mean sampling variances (`C_T / C_L` spans `0.5×–1,025.5×`). Log `loss_s_perp`, `loss_s_para`, `fit_status['grad_ratio']`, `fit_status['steps']`, and `fit_status['restarts']` in `build.jsonl` so orthogonal/radial balance and solver convergence remain auditable at every matrix.
5. **Downstream matrices with zero wrong ask (`sigma_turn == sigma_gain == 0`):** At any `k >= 1` where `w_perp == w_para == 0`, `nothing > 0` due to upstream staying drift from layers `0..k-1`, so `solve_matrix_bf16` may still write a staying-restoration edit (consistent with Paper 3 Section 5.6). Recording an explicit boolean `stay_only_correction` in `build.jsonl` keeps this transparent.
6. **Minor implementation hygiene:**
   - `io_influence_path.py:546, 615`: prefer `other['x'] @ realized` over `other['y0'] + other['x'] @ delta` (identical 1-matmul cost, avoids `realized - w` subtraction rounding noted in `tube.py:361`).
   - `io_influence_path.py:209`: avoid copying `x_all` for `full_p` when `member_mask.all()` is True (~1 GB VRAM saved on `12288`-wide matrices).
   - `io_influence_experiment.py:421-422, 538`: `result.json` already provides exact `llama.cpp` decoded `content` (no need to re-parse GGUF vocab); note `last_num(r'Available energy[^\n;]*')` can pick up a trailing parenthetical comparison number on the same line (e.g. `(since 91 > 20)`).
   - `test_io_influence_path.py`: add regression tests for (i) combined `(B_perp, B_para)` preconditioner convergence at `w_para / w_perp = 1000×`, (ii) BF16 zero-plateau ridge walk (`k=0, 2` unchanged), (iii) non-fresh `along <= 0` restart, (iv) `wp_trace_export` tag/tree verification (`wp_folder`, `wp_reference_sha256`, `wp_model_sha256`), and (v) per-answer vs group-mean drift in `split_metrics`.

---

## 5. Final Verdict & Concrete Checklist to Flip to YES

**Verdict: NO** — Do **not** launch `io-influence-path-pass1` until these 4 blockers are resolved and re-verified on updated hashes:

1. **Fix `io_influence_path.py` preconditioner, CG convergence/restarts, and deterministic reduction (Blocker 1):** Implement exact combined `rp * B_perp + rl * (v v^T)` output action in `build_preconditioner`; fix `along <= 0` non-fresh restart, rebuild preconditioner on restart, remove the 12-halving cap, converge CG cleanly (no silent truncation at `grad_r = 0.15–0.32`), and eliminate CUDA `index_add_` non-determinism in wrong-group reductions.
2. **Fix `io_influence_path.py` ridge-search BF16 zero-plateau trap & cap (Blocker 2):** Walk past `unchanged` plateaus at `k = 0, 2, ...` before allowing `way = 0.0`, derive the ridge-exponent bound from IEEE float32 epsilon (`int(np.floor(-np.log2(EPS)))`), and log `ridge_exp` on rejected matrices too.
3. **Fix `io_influence_experiment.py` & `declaration.json` observability, provenance, and resume safety (Blocker 3):** Pass `folder=run.name`, `reference_sha256`, and post-edit `model_sha256` to `Recorder`; map `KeyboardInterrupt` to `'KILLED'`; bind `program` / `observability.entrypoint` + `observability.sources` + all directly imported pipeline modules and fix `chance_normalization.measured_from` in `declaration.json`; refuse silent restart over existing `events.jsonl`/`partial` (or make resume strictly atomic without reading `ORIGINAL_MODEL` over a mutated `partial`).
4. **Fix `io_influence_experiment.py` `evaluate_fresh_generation` trace reporting (Blocker 4):** Report per-answer RMS `corr_drift_rms` (separating group-mean shift as `corr_mean_drift_rms`) and emit per-answer computational trace summaries for all 60 answers in `fresh-evaluation.json` (`round-2-method.json:114`).
5. **Re-run unit + regression tests, `verify_round2.py`, and brief the independent reviewer for delta sign-off on the updated SHA-256 digests.**

---

## 6. Round 2 Final Sign-Off (November 25, 2026, ~04:05 AM CT)

- **Round 2 Final Verdict for `io-influence-path-pass1`:** **YES**
- **All 4 Round-1 Blockers & Non-Blocking Hygiene Items Independently Verified FIXED:**
  1. **Blocker 1 (`combined_output_action`, `build_preconditioner`, `refine_io`, deterministic pooling): VERIFIED FIXED.**
     - Verified algebraically that `combined_output_action` (`io_influence_path.py:91-117`) computes exact $\sum_r (c_{\perp,r} B_{\perp,r} + c_{\parallel,r} v_r v_r^\top)$ and `build_preconditioner` (`:120-146`) satisfies the exact trace identity $\mathrm{tr}(G_{\text{in}} \otimes B_{\text{out}}) = \mathrm{tr}(H)$ with $q_r = a_r^2(w_{\perp,r} + w_{\parallel,r}/D)$ across all orthogonal/radial regimes (including `1000×` radial dominance and `w_perp == 0` at `0a`).
     - Verified `refine_io` (`:457-554`) runs Paper 3 §5.4 float32-exhaustion stopping (`float(np.float32(v_try)) < float(np.float32(left))` + float32 step exhaustion) with zero arbitrary iteration/halving caps, resyncs `y_cur = y0 + x @ change` and rebuilds `build_preconditioner(prob, merge)` on any failed or `along <= 0` non-fresh conjugate direction, and is guaranteed to terminate (monotone strict float32 objective descent, at most one restart per non-descent before breaking on `fresh`).
     - Verified `_deterministic_pool_matrix` (`:149-157`) replaces all CUDA float32 `index_add_` wrong-group reductions with exact float64 matrix pooling.
     - **Independent real Half 0 GPU 0 verification (`8a`, `rounded_bf16_exact` inputs, TF32 off):** `wr=True, k=23.0, ratio=0.1319, dw/w=2.204%, hcos=+0.535, full=7.643->0.066, c_drift=0.00251, cg=284st/0r, gr=0.00005 (33.3 s)` with **`0` bit differences across back-to-back runs (`k1=23.0, k2=23.0`)**.
     - Also verified hygiene fixes: direct `other['x'] @ realized` / `full_prob['x'] @ realized` (`:622, 715`) and zero-copy `full_p` when `np.all(member_mask)` (`:261-266`).
  2. **Blocker 2 (BF16 zero-plateau ridge walk & IEEE float32 bound): VERIFIED FIXED.**
     - Verified `solve_matrix_bf16` (`:652-692`) walks weaker (`k += 2.0`, clamped to `RIDGE_EXP_LIMIT = int(floor(-log2(EPS))) = 23`) past any `tried[0.0]['unchanged']` zero-movement plateau, logs `ridge_exp` on both accepted and rejected records (`:579, 592, 699, 729`), and `declaration.json` binds `ridge_exp_limit = 23` derived from `ladder.py:422`.
  3. **Blocker 3 (Observability, provenance, live process matching, no silent restart): VERIFIED FIXED.**
     - Verified `Recorder` passes `folder=run.name`, `reference_sha256` (target digest at init, sealed `baseline/index.json` digest on `pass.matrix` and `eval.fresh_generation`), and post-edit `model_sha256` on `eval.fresh_generation` only (`io_influence_experiment.py:245, 727-746`); `SIGTERM`/`KeyboardInterrupt` cleanly record `session_end status='KILLED'` (`:721-724, 805-813`); `run_experiment` refuses silent restart over any existing run artifact (`:703-716`, `TRACING.md:133`).
     - Verified `declaration.json` binds `program`, `observability.entrypoint` + `observability.sources`, all 12 directly imported pipeline modules in `implementation` (**0 digest mismatches**), and cites `reports/how-the-path-edit-works.pdf` for `chance_normalization.measured_from`.
     - Verified live `wp_training.declared_script` returns a valid match on both absolute and relative 3-arg invocations `[python, code/signal-trace/pipeline/weight_edit/io_influence_experiment.py, <abs_run_dir>]`.
     - Verified `build.jsonl` now logs `stay_only_correction`, `post_loss_s_perp`, `post_loss_s_para`, `fit_steps`, `fit_restarts`, `fit_grad_ratio`, and `fit_ended`.
  4. **Blocker 4 (Per-answer RMS `corr_drift_rms` & `per_failure_evidence` per-answer traces): VERIFIED FIXED.**
     - Verified `summarize_fresh_io_traces` (`io_influence_experiment.py:439-552`) computes per-answer RMS `corr_drift_rms` and `corr_gain_drift_rms` as primary metrics, reports group-mean shifts separately as `corr_mean_drift_rms` / `corr_mean_gain_drift`, and saves full per-answer trace summaries (`top_discrepancy_matrices`, before/after/along/sideways/self-drift) for all 60 answers under `fresh-evaluation.json['computational_trace']['answers']`.
     - Verified `_parse_physics_answer` prefers `result.json['content']` and strips trailing parenthetical comparisons (`:429, 623-624`).

### Independent Round 2 Verification Results
- `test_io_influence_path.py` (with `torch`, `numpy`, `mlflow-skinny==3.18.0`): **10/10 PASS** (`2.435 s`).
- `verify_round2.py`: **`round-2 verifier: no drift`** (exit 0).
- `check_native_run`: **PASS** (`12` implementation bindings, `0` digest mismatches across `implementation`, `observability.sources`, and `program`).
- `wp_training.declared_script`: **PASS** (matches both absolute and relative 3-arg script paths).
- `git status --short --untracked-files=no`: only `studies/04-round-2-overlap/ROUND-2.md` modified among tracked files (**zero sealed Paper 1 files modified**).

### Final Approved Round 2 SHA-256 Inventory

| File | SHA-256 |
|---|---|
| `code/signal-trace/pipeline/weight_edit/io_influence_path.py` | `ecebc12132f2bbc8f054a0a6f6f89e73e354aa6130c5f6ab1ab53431dc92ce5b` |
| `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py` | `125ed5f264c4788c954607f69fd008513a95d5c9a9e4191a720357edd52dd15d` |
| `code/signal-trace/pipeline/weight_edit/test_io_influence_path.py` | `7917f077da6cec5df31e349094a062c8884e8077db1bddc3f36e7d4ef9ccdd68` |
| `studies/04-round-2-overlap/runs/io-influence-path-pass1/declaration.json` (pre-acceptance flip) | `6b0f1527bc039d761b5ed85253ee0a26f872cbaf26dbb1e220c78891fdcea0d9` |

*(Operational notes for execution: (1) flipping `whole_build_review.accepted` to `true` and recording this review path in `declaration.json` does not alter any bound source hash; (2) launch via the 3-arg direct script command `[python, code/signal-trace/pipeline/weight_edit/io_influence_experiment.py, <abs_run_dir>]` with `WP_IO_LIVE_MIRROR` set in env if live mirroring is wanted so `wp_training.declared_script` tracks the live process; (3) monitor `pre_corr_drift_rms`, `post_loss_s_perp` vs `post_loss_s_para`, `fit_steps`, and `seconds` across `0a -> 34f`, especially at `15f..34f` (`12288`-wide), as exact float32-exhaustion CG takes ~30–100 s/matrix and ~1.5–2.5 hours total for all 70 matrices.)*
