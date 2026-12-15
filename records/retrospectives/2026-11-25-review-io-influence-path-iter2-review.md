# the independent reviewer Independent 4-Paper Whole-Build Review: `io-influence-path/3` (`io-influence-path-iter2`)

- **Date:** November 25, 2026 (CT)
- **Reviewer:** The independent reviewer Whole-Build Reviewer (`AGENTS.md` — "the independent reviewer reviews the whole build")
- **Scope:** Independent 4-paper delta & first-live-`pass_idx >= 2` audit of `io-influence-path-iter2` (Passes 2–6 continuation from sealed `io-influence-path-iter1` under `stopping_mode = "stay_ceiling_full_horizon"`), inspecting every changed line of `io_influence_experiment.py`, `test_io_influence_path.py`, the full `pass_idx >= 2` execution/cleanup/observability path, and `studies/04-round-2-overlap/runs/io-influence-path-iter2/declaration.json`.
- **VERDICT: YES** — Approved to record this review verbatim at `records/retrospectives/2026-11-25-review-io-influence-path-iter2-review.md`, set `whole_build_review.accepted = true` + `whole_build_review.sha256` in `studies/04-round-2-overlap/runs/io-influence-path-iter2/declaration.json`, re-run `verify_round2.py`, and launch `io-influence-path-iter2` on GPU 0 via the 3-arg direct script command `[python3, code/signal-trace/pipeline/weight_edit/io_influence_experiment.py, <abs_run_dir>]`.

---

## 1. Primary Documents & Independently Re-Computed SHA-256 Inventory

All four primary papers (`fixing-a-reasoning-mistake-by-editing-the-weights.pdf`, `how-the-trace-derived-edit-works.pdf`, `how-the-path-edit-works.pdf`, `Iterative_Learning_from_Computational_Traces.docx`), `STATE.md`, `journal/2026-11-07-*.md`, `journal/2026-11-16-loss-improvement-goal.md`, `ROUND-2.md`, `round-2-method.json`, `TRACING.md`, `observe_stream.cpp`, `run_a_observation.py`, `io_influence_path.py`, `io_influence_experiment.py`, `test_io_influence_path.py`, and `io-influence-path-iter1/{edit,result}.json` were checked directly.

| File | Independently Re-Computed SHA-256 | Declaration Binding |
|---|---|---|
| `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf` | `a5761c87f7760d13cfe38d754fb8d0921460fc85f2a4b00ffd4bceb33d81e080` | Primary paper 1 |
| `reports/how-the-trace-derived-edit-works.pdf` | `10de7506371d4bc40f0c3dd255d450c60a949891513e5050e58870a9bda91410` | Primary paper 2 |
| `reports/how-the-path-edit-works.pdf` | `fced267c17a61c5da09fe9bb2b0fe4cabb618fbbd2a8542c4c64e38be76aacc2` | Primary paper 3 |
| `reports/Iterative_Learning_from_Computational_Traces.docx` | `71cc3dfcfbf386898f706c571ad5539ef2f20629e510abc5710b003d2eb07149` | Primary paper 4 |
| `code/signal-trace/pipeline/weight_edit/io_influence_path.py` | `9b22ca64a917818d19fa2297b3cdcde576cac28a724d63e70cfef1202e01ffb0` | **MATCH — BIT-IDENTICAL, ZERO LINES CHANGED** from `iter1` Round 2 YES |
| `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py` | `88c958332fe45f925196c35daec4219d59ac9e3ed969ffe51d1ac40ad34bbd19` | **MATCH** (`implementation`, `observability.sources`, `program`) |
| `code/signal-trace/pipeline/weight_edit/test_io_influence_path.py` | `3f41b6d69672acbd24c611fe6ee7b49386e9068fa6404727e086ccf5390ad72a` | **MATCH** (`implementation`) |
| `models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf` | `6a737131362433969a148503c92ef28cf7cf80648ac8ec74af19413a331b575c` | **MATCH** (`model_sha256`) |
| `studies/04-round-2-overlap/runs/io-influence-path-iter1/model/io-influence-path-iter1.gguf` | `ecbcebac92c216afba39394423bf4e53dbbe5bdc1960962bed80a3a2073b9f4f` | **MATCH** (`rule.resume_model_sha256`) |
| `studies/04-round-2-overlap/runs/io-influence-path-iter1/baseline/index.json` | `ab08a73d71c38b7076e2412970385c04a5196eaa083ee3f779842404cd952282` | **MATCH** (`rule.resume_baseline_index_sha256`) |
| `studies/04-round-2-overlap/runs/io-influence-path-iter1/edit.json` | `4b012cf1ad0c664c8fdc3133e451a5aa404126055bc24cf52de38ebf64e29661` | Cited parameter record (`stay_ceiling`) |
| `studies/04-round-2-overlap/runs/io-influence-path-iter2/declaration.json` *(pre-acceptance flip)* | `8bba3f6f312f0a2f1cab1c3a50bc970f7b536db38f77986efa23eea0f503fa23` | `12/12` `implementation`, `2/2` `observability.sources`, `1/1` `program`, `15/15` `inputs` **MATCH** |

Zero sealed Paper 1 files are modified (`git status --short --untracked-files=no`).

---

## 2. Audit Findings Against All 4 Questions

### 2.1 Purely Computational Stopping & Zero Guessed Constants (`stay_ceiling_full_horizon`) — **PASS**
- **Exact derivation (`io_influence_experiment.py:825-836`, `declaration.json:41-46`):** Because `J_nat(p) = diff_T(p) + diff_L(p) + stay_T(p) + stay_L(p)` with `diff_T, diff_L >= 0` and `stay_T(0) = stay_L(0) = 0`, any pass with `stay_T(p) + stay_L(p) >= J_nat(Stock) = 4.050020` is mathematically incapable of beating Stock even at zero `diff`. Independently recomputed `J_nat(Stock) = 4.0500202379` from `wide-overlap/exported` (within `2.38e-07` of declared `4.05002`, guarded at runtime by `abs(decl_sc - stay_ceiling) <= 1e-4`). Zero tokens, zero DTW, zero text, zero Half 1, and zero arbitrary multiplier; aligns directly with `journal/2026-11-16-loss-improvement-goal.md` (allowing step-to-step variation across intermediate hesitation saddles rather than halting on a greedy 1-step rise) and Paper 4's preservation-vs-selectivity principle.
- **Stopping & GGUF safety (`io_influence_experiment.py:537-659, 1306-1318`):**
  - `_is_owned_pass_model` (`:537-539`) checks `path.resolve().is_relative_to(run_dir.resolve())`, guaranteeing Stock and external `resume_from_run` checkpoints (`iter1`'s sealed GGUF) are NEVER unlinked or renamed (`shutil.copyfile` at `:1317` if Pass 1 remains best).
  - Off-manifold passes (`stay_total >= stay_ceiling`, `:610-619`) immediately set `should_stop = True`, never overwrite an existing on-manifold `best_model_path`, and unlink the rejected owned pass GGUF (`:636-644`).
  - Trailing non-best owned `cur_model` is unlinked after the loop (`:1308-1313`) before renaming `best_model_path -> model_final` (`:1315`).
  - Default `stopping_mode = "monotone_j_nat"` (`:586-608`) preserves exact `iter1` backward compatibility.

### 2.2 Exact Pass-2+ Mathematical Continuity on Resume (`_load_resumed_pass_state`) — **PASS**
- Independently invoked `exp._load_resumed_pass_state` read-only against `studies/04-round-2-overlap/runs/io-influence-path-iter1`:
  - **Result:** `PASS` — verified `resume_pass = 1`, `resume_model_sha = ecbcebac92c2...`, `baseline_sha = ab08a73d71c3...`, `J_nat = 7.454063`, `stay = 1.479665 < ceiling 4.050020`, exact member ID order, and exact per-member `len(gen_toks) == int(z['steps'][idx])` across all 30 Half-0 answers (`io_influence_experiment.py:661-775`).
  - Confirmed `stock_targets`, `stock_member_T/L`, immutable Stock prompt anchor (`st_all_t[stock_steps_total:]`), `j_nat_ref`, `cur_model`, `cur_model_sha`, `cur_fit_members`, `pass_history`, and `best_*` match the exact state an uninterrupted Pass 1→6 run enters Pass 2 with, while treating `iter1/baseline/` and `iter1/model/` strictly read-only.
  - Verified on GPU 0 via `weights_of_from_model(iter1_model, ...)` vs `ORIGINAL_MODEL`: `0a` has `0` changed weights (`0.0000%`, `g` identical), `14a` has `2,545,880` changed weights (`dW/W = 0.2663%`, `g` identical), confirming Pass 2 ridge regularizes incremental `W^{(2)} - W^{(1)}` (never pulling back toward Stock).
  - Verified Pass 2's ask vector from real Pass-1 Half-0 `half0-io-means.npz`: at `14a`, `||ask_P2|| = 0.01560` vs `||ask_P1|| = 0.01422` with **`cos(ask_P2, delta_T) = +0.8093`**; at `0a`, `sigma_turn = 0.0`, `c_mean_perp = 0.0`, `c_indiv_perp = 0.0`.

### 2.3 First Live `pass_idx >= 2` Execution Path Audit (`io_influence_experiment.py:1001-1358`) — **PASS**
- **Variable-length sequence & `observe-stream` context budget:** On real `iter1` Pass-1 `cur_fit_members`, `stock_rows = 14,592 + 5,159 = 19,751`, `pass2_rows = 15,289 + 5,159 = 20,448` (`+3.5%`), `steps in [388, 768]`, and `max(len(tokens) + len(recorded) - 1) = 940`. Verified directly in `code/signal-trace/recorder/observe_stream.cpp:258, 348` that `cp.n_ctx = 2048` (`940 + 1 = 941 <= 2048`, >2× headroom even at `max_tokens = 768`).
- **Shapes, prompt anchor semantics, and GPU memory:** `stay_turn_all = torch.cat([cur_b_turn[:cur_steps_total], stock_p_turn], dim=0)` (`:1079-1080`) has exact shape `[20448, 1536]` matching `x_all, h_all, y0_all, answer_of, is_answer_step` (`cur_q_total == stock_q_total` asserted at `:1024`). On prompt rows, `make_problem` forms `stay_d_target = h_unit + T_stock`, penalizing this matrix's I/O turn `T_r(W) - T_r^{stock}` cleanly without chasing upstream drift. Largest FFN `x_all` (`[20448, 12288]`) is `0.94 GB` VRAM, with explicit `del ...; torch.cuda.empty_cache()` per matrix (`:1205-1207`).
- **Cleanup & Half-0 isolation:** Temporary Pass `p >= 2` `baseline/*.f32` (`8.20 GB/pass` measured for Pass 2) is unlinked immediately after the 70-matrix loop (`:1212-1214`); `pass-p/half0-traces/*/turns.npy` and `start.npy` are unlinked immediately after writing `half0-io-means.npz` (`:246-257`; `iter1/pass-1` measured `100 MB` total); `passes/` tags (`p{pass_idx}-baseline-*`, `p{pass_idx}-m{pos:02d}-{mat}`) are collision-free; `acquire_half0_natural_traces` receives immutable `fit_members` (`:1237`) and touches zero Half-1 answers.
- **MLflow / `wp_trace_export` contract & step monotonicity:** Simulated `iter2` `Recorder` event stream (`start_pass = 2..3` including `pass.baseline` inside `research.invocation`, `pass.matrix`, `pass.half0_natural`, and `eval.fresh_generation`) directly through `wp_trace_export.event_record`, `complete_tree`, and `trace_tags`: **`10/10` root traces complete (`complete_tree = True`)**, `wp_folder = io-influence-path-iter2`, `wp_organization = research-operations/1`, `wp_model_sha256` absent on `pass.matrix` and present on `pass.half0_natural` / `eval.fresh_generation`, and all 6 metric series strictly monotonic with zero duplicate steps (`native.half0_j_nat`: `[0, 70, 140, 210]`, `solver.*`: `[70..139, 140..209]`, `eval`: `[211]`).
- **Silent-restart & provenance guards:** Refuses existing `pass-1..pass-max_passes`, `observability/events.jsonl`, `edit.json`, `result.json`, `model/*.{gguf,partial}`, and `baseline/index.json` (`:820, :1660-1675`). `_compute_cumulative_weight_diff` (`:510-534`) computes cumulative changes directly vs `ORIGINAL_MODEL`.

### 2.4 Tests, Verifier, & Declaration Compliance — **PASS**
- `python3 -m unittest -v pipeline.weight_edit.test_io_influence_path`: **26/26 PASS** (`5.816s`, GPU 0)
- `python3 code/signal-trace/pipeline/research_guard/verify_round2.py`: **`round-2 verifier: no drift`** (exit 0)
- `check_native_run(run_dir, declaration.json)`: **PASS**
- `wp_training.declared_script` (relative & absolute 3-arg direct script invocation): **PASS** (`code/signal-trace/pipeline/weight_edit/io_influence_experiment.py`)

---

## 3. Non-Blocking Observations (No Action Required Before Launch)

1. **Peak disk headroom on `/` (`78 GB` free, 96% used):** `declaration.json:12` estimates peak usage `<= 35 GB`, whereas in the worst-case transient window when an *owned* earlier pass is `best_model_path != cur_model` (e.g., `best = pass-2`, `cur = pass-3`, building/evaluating `pass-4`), **3 owned GGUFs (`26.1 GB`)** briefly coexist with either `pass-p/baseline/*.f32` (`8.2–9.5 GB` $\implies$ `~37.6 GB` peak during build) or `pass-p/half0-traces/*/turns.npy` + batch `stream.f32` before line 253/1272 cleanup (`26.1 + 10–14 + 5–8` $\implies$ `~41–48 GB` transient peak), and final `evaluate_fresh_generation` reaches `~35–41 GB` (`8.7 GB` model + `20–24 GB` `own-traces` + `5–8 GB` batch stream). On `78 GB` free this still leaves **`~30 GB` headroom** (safe to launch solo on this disk, provided no concurrent process writes tens of GB to `/`).
2. **Cosmetic notes:** `declaration.json:12` / `io_influence_experiment.py:243` note `~13 MB/pass` for `half0-io-means.npz`, whereas native float64 is `25.83 MB/pass` (`100 MB` total per `pass-p/` including `norms.npy` — strictly preferable for bit-exact `J_nat`). For hypothetical future resumed runs, `_load_resumed_pass_state` does not explicitly assert `resumed_stay < stay_ceiling` (irrelevant here since `iter1` Pass 1 `stay = 1.4797 << 4.0500`).

---

## 4. Final Verdict

- **VERDICT: YES** — Zero blockers. Ready to record this review, flip `whole_build_review.accepted = true` with its SHA-256 in `studies/04-round-2-overlap/runs/io-influence-path-iter2/declaration.json`, re-run `verify_round2.py`, and launch `io-influence-path-iter2` on GPU 0.
