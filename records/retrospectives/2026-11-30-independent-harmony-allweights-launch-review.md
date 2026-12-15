# the independent reviewer Whole-Build Launch Review: `harmony-allweights-clean60-v1`

- **Date:** November 30, 2026 (CT)
- **Reviewer:** The independent reviewer Whole-Build Launch Reviewer
- **Target Build:** All-participating-weights (`538`-tensor, zero frozen participating weights, zero separate protection terms/gates) harmony training build (`harmony-allweights/1`, run `studies/04-round-2-overlap/runs/harmony-allweights-clean60-v1/`)
- **Verdict (Round 1):** **NO — NOT READY TO LAUNCH** (7 blocking defects identified; all resolved in Round 2 below).
- **Verdict (Round 2 Re-Audit):** **YES — READY TO LAUNCH** (all 7 blocking defects and all non-blocking observations verified resolved on updated sources and live Clean-60-v2 + CUDA tests).

---

## 1. Reviewed Source Versions & Provenance

- **Git HEAD:** `fe2c6372452d41cf1339987a3d66752c9168118f`
- **Authority & Method Documents Read:**
  - `AGENTS.md` (Four Research Constants, Anti-Drift & Token-Purity Lock, Lean-First Research Workflow, MLflow for subsequent runs)
  - `STATE.md` (Canonical Active Method `io-influence-path/6` + spotless `Clean-60-v2`)
  - `journal/2026-11-26-approximation-not-correction.md`
  - `studies/04-round-2-overlap/round-2-method.json`
  - `studies/04-round-2-overlap/ROUND-2.md` (line 447 entry for `harmony-allweights-clean60-v1`)
  - Historical foundation / mathematical provenance only (not current algorithm specification, verified present): `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf`, `reports/how-the-trace-derived-edit-works.pdf`, `reports/how-the-path-edit-works.pdf`, `reports/Iterative_Learning_from_Computational_Traces.docx`
- **Audited Source Files & SHA-256 Digests:**

| File | SHA-256 |
|---|---|
| `spec/lean/ComputationalTraining.lean` | `f4e20ad87d86bb023d274367ef55734c1c07159cb7acdebb4870e1cf983dceee` |
| `code/signal-trace/pipeline/research_guard/lean_spec.py` | `5cdfcaa52965f4df1df761f3b9137e77e0a98471fb38100cd007f9d17fd8d741` |
| `code/signal-trace/pipeline/research_guard/purity_guard.py` | `195cea9658f7139700a34584488d0ccbdb03ef012fe78e988b9e242bb7a4ae7b` |
| `code/signal-trace/pipeline/weight_edit/gemma4_trace_graph.py` | `8a53fdc374259f0883d99bb11f5cfdb7076ceb87b16d41517ae2bf00442ded16` |
| `code/signal-trace/pipeline/weight_edit/harmony_path.py` | `27a297948c9275ef27895c0db9241e9d02546426ee815e4747b1e07955061fcb` |
| `code/signal-trace/pipeline/weight_edit/harmony_experiment.py` | `97d9dad52e49784fb006a300b0d1ff2b5d643cace69468fa7aaaa6801d8e00e2` |
| `code/signal-trace/pipeline/weight_edit/test_harmony_path.py` | `49ca6d6006e20f6518896215db951061ed2a651e50e563556351853ddaad3161` |
| `code/signal-trace/pipeline/observability/recorder.py` | `ee44e63a8db720e22541724bd30b431879de20bc735ef78eb6525923559be991` |
| `studies/04-round-2-overlap/runs/harmony-allweights-clean60-v1/declaration.json` | `ef327060f2455b61ba48de2698ef8a44ec951a3584aafe2b34c5b0059d4fa27c` |
| `tools/box-image/bin/wp_trace_export.py` | `0812d75cce5cd7e41125b5329b037a43c0a9d6115ec6b0060bcda9724f61fc4c` |

Also inspected: `code/signal-trace/pipeline/weight_edit/io_influence_path.py`, `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py`, `code/signal-trace/pipeline/weight_edit/io_influence_ops.py`, `code/signal-trace/pipeline/acquisition/run_a_observation.py`, `code/signal-trace/pipeline/acquisition/export_stream_traces.py`, `code/signal-trace/recorder/observe_stream.cpp`, `code/signal-trace/pipeline/research_guard/verify_round2.py`, `code/signal-trace/pipeline/observability/__main__.py`, `tools/box-image/bin/wp-box-track`, `tools/observability/splice_visual_feed.py`, `tools/observability/splice_path_card.py`, `records/development/2026-11-12-path-forward/torch_forward.py`, and `records/development/2026-11-30-lean-harmony-simulator/simulate_vjp_jvp_harmony.py`.

---

## 2. Blocking Defects (Must Fix Before Launch)

### Blocker 1 — Immediate Crash (`KeyError: 'donors'`) in `build_wrong_only_harmony_targets`
- **Location:** `code/signal-trace/pipeline/weight_edit/harmony_path.py:95`
- **Defect:** `build_wrong_only_harmony_targets` indexes `donors = loc['donors']`, whereas `core.localize_cohort_steps` (`code/signal-trace/pipeline/weight_edit/io_influence_path.py:415`) returns `'donor_global_rows'` (verified live against Clean-60-v2 Half-0 Stock baseline: raises `KeyError: 'donors'` immediately before Step 1).
- **Root cause of test gap:** `test_harmony_path.py` constructs `MemberHarmonyTarget` manually and never invokes `build_wrong_only_harmony_targets`.
- **Concrete Fix:** Replace `loc['donors']` with `np.asarray(loc['donor_global_rows'], dtype=np.int64)`. Add an end-to-end unit test covering `build_wrong_only_harmony_targets` on a synthetic multi-member Stock baseline.

### Blocker 2 — Immediate Crash (`gamma` 1D vs 2D Shape Mismatch) in `build_wrong_only_harmony_targets`
- **Location:** `code/signal-trace/pipeline/weight_edit/harmony_path.py:96, 125, 150`
- **Defect:** Line 96 assumes `gammas = loc['gamma']` has shape `(n_blocks, steps_total)` and line 125 indexes `gamma_b = gammas[pos_i].astype(np.float64, copy=False)`, followed by `g_sub = gamma_b[sw:ew]` at line 150. In reality, `core.localize_cohort_steps` (`io_influence_path.py:387, 414`) returns a **1D** float64 array of shape `(steps_total,)` (confirmed live on Clean-60-v2: `gamma.shape == (14768,)`, `266` active steps across `15/15` wrong members). `gammas[pos_i]` evaluates to a scalar `np.float64`, so `gamma_b[sw:ew]` immediately crashes with `TypeError: 'numpy.float64' object is not subscriptable`.
- **Concrete Fix:** Treat `gamma` as 1D `(steps_total,)` (`gamma = np.asarray(loc['gamma'], dtype=np.float64)` and `g_sub = gamma[sw:ew]`).

### Blocker 3 — Block `0a` (`pos_i == 0`) Training Objective vs Evaluation & Stop-Signal Mismatch
- **Location:** `code/signal-trace/pipeline/weight_edit/harmony_path.py:121-178` vs `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py:1239, 1312`
- **Defect:** The comment at `harmony_path.py:122` (`# Exclude block 0a only if it has zero diverging steps`) assumed `gamma` was 2D and zero at `pos_i == 0`. Because `gamma` is 1D `(steps_total,)`, fixing Blocker 2 without explicitly skipping `pos_i == 0` places 15 wrong-answer residual units (`1/70` of total objective weight) directly on merge `0a` (`attn_out-0`), pulling `0a` toward matched `C_clean` donor turns on diverging steps. However:
  1. `localize_cohort_steps` (`io_influence_path.py:230-232`) explicitly sets `w_k[0] = 0.0` (verified live on Clean-60-v2: `w_k[0] == 0.0`) because `0a` encodes step-local prefix token identity, not reasoning divergence.
  2. `harmony_experiment.py:428, 566` calls `exp._evaluate_localized_half0_dirs(...)`, which hardcodes `exclude_merge=(position == 0)` (`io_influence_experiment.py:1239`) and computes `tail = per_mat[1:]` (`io_influence_experiment.py:1312`), so `0a` is excluded from `mean_distance_to_correct_answer_trace` and the stop signal.
- **Concrete Fix:** Skip `pos_i == 0` when constructing direct residual targets (`if pos_i == 0: continue`), aligning the training objective's 69 target blocks (`0f..34f`) with `localize_cohort_steps` (`w_k[0] == 0.0`) and `summarize_localized_trace_blocks` (`per_mat[1:]`). This does **not** freeze `0a`'s weights (`token_embd.weight`, `blk.0.attn_q/k/v/output`, norms): all 538 participating tensors still receive coupled gradients via backpropagation from `0f..34f`.

### Blocker 4 — `result.json` Missing Mandatory Round-2 Fields (Breaks `verify_round2.py`)
- **Location:** `code/signal-trace/pipeline/weight_edit/harmony_experiment.py:700-718` vs `studies/04-round-2-overlap/round-2-method.json:98-102` and `code/signal-trace/pipeline/research_guard/verify_round2.py:274-277`
- **Defect:** `verify_round2.py:274-277` enforces that every `result.json` contains `prediction_vs_result`, `failures_only`, and `what_this_changes`. `harmony_experiment.py:700-718` writes `result.json` without any of these three fields. Upon run completion, `verify_round2.py` (pre-commit hook and every future `check_native_run`) will fail across the entire repo.
- **Concrete Fix:** Include `prediction_vs_result`, `failures_only`, and `what_this_changes` in the `result` dict written by `harmony_experiment.py`.

### Blocker 5 — `system/*` Metrics Silently Dropped by MLflow Exporter & Missing Prospective `observability` Declaration
- **Locations:**
  - `tools/box-image/bin/wp_trace_export.py:34`
  - `studies/04-round-2-overlap/runs/harmony-allweights-clean60-v1/declaration.json`
  - `tools/box-image/bin/wp-box-track:266-267`
- **Defect:** `declaration.json` claims *"streaming ... MLflow training + system/* hardware metrics"* and `repeating_pattern_check (5)` claims *"Missing MLflow system/* hardware metrics: wired in recorder.py and harmony_experiment.py"*. Although `recorder.py:158` was updated to accept `'system'`, `tools/box-image/bin/wp_trace_export.py:34` still enforces:
  ```python
  METRIC = re.compile(r'^(native|solver|proposal|reference|ops)\.[A-Za-z0-9_.-]+$')
  ```
  so every `system.gpu_*`, `system.cpu_*`, `system.ram_*`, and `system.disk_*` metric is silently dropped during MLflow export. In addition, `declaration.json` omits the prospective `observability` block (`format`, `entrypoint`, `events`, `sources`) required by `AGENTS.md` ("MLflow for subsequent runs") and checked by `wp-box-track:266-267` (`told['declared_events']`).
- **Concrete Fix:**
  1. Add `system` to `METRIC` in `tools/box-image/bin/wp_trace_export.py:34`.
  2. Register `harmony-experiment` in `pipeline/observability/__main__.py` (`ENTRYPOINTS` and `SELF_INSTRUMENTED`) and include the prospective `observability` block (and updated SHA-256 digests for all modified files) in `declaration.json`.

### Blocker 6 — VRAM Self-Deadlock Risk & 58+ GiB Host RAM OOM Risk on CloudRift RTX 5090
- **Locations:**
  - `code/signal-trace/pipeline/weight_edit/harmony_experiment.py:457-484, 502-553`
  - `code/signal-trace/pipeline/weight_edit/gemma4_trace_graph.py:324-334`
  - `code/signal-trace/pipeline/weight_edit/harmony_path.py:128, 325-333`
- **Defect A (VRAM self-deadlock during `observe-stream`):** On an RTX 5090 (32 GiB VRAM, `resident_on_device=True`), one FP32 copy of the 538 eligible leaves takes **7.007 GiB**. At `harmony_experiment.py:529`, `model.reload_from_cpu_dict(ef_state.stored)` replaces every tensor via `self.weights[name] = t.to(device=target_dev, dtype=torch.float32)` without calling `torch.cuda.empty_cache()` before `capture_residual_batch` spawns `observe-stream` (`run_a_observation.py:93-126`). `run_a_observation.py:96-97` checks `nvidia-smi memory.free >= 11000` in an infinite `while True: time.sleep(15)` loop. If PyTorch's caching allocator retains old+new reload blocks plus prior VJP/JVP/preview cached blocks (>21 GiB reserved), the process permanently deadlocks against itself.
- **Defect B (Host RAM OOM on 64 GB CloudRift boxes):** Exact Clean-60-v2 memory audit (15 wrong answers, `10,181` total sequence positions, `352` active token IDs):
  - `ef_state.stored` (FP32): `7.01 GiB`
  - `ef_state.remainder` (FP64): `14.01 GiB`
  - `grad_acc` (FP64, `harmony_path.py:294`): `14.01 GiB`
  - `direction_cpu` (FP32, built while `grad_acc` is still full at `harmony_path.py:325-333`): `7.01 GiB`
  - `cur_wrong_merges` (140 distinct float32 arrays × 10,181 × 1536): `8.16 GiB`
  - `NativeAnchoredGraph` (`computed` + `exits` + `start`, 140 new float32 arrays): `8.16 GiB`
  - **Simultaneous peak in Step 1 Phase 1:** **`58.31 GiB`** before Python/PyTorch/CUDA host buffers (~3–5 GiB) and GGUF page cache (`8.7 GiB`), plus a `2.72 GiB` transient array `o_ts[donors]` (`14768 × 15 × 1536 × 8`) at `harmony_path.py:128`. On a 64 GB host this will hit Linux OOM-killer.
- **Concrete Fix:**
  1. In `gemma4_trace_graph.py:324-334` (`reload_from_cpu_dict`), copy in-place (`self.weights[name].copy_(t)`) instead of reallocating new GPU tensors, and call `gc.collect(); torch.cuda.empty_cache()` right before every `capture_residual_batch` call (`harmony_experiment.py:476, 537, 545`).
  2. In `harmony_path.py:326-333`, pop tensors from `grad_acc` (`g64 = grad_acc.pop(name)`) while building `direction_cpu` (immediate `-7.01 GiB` peak reduction).
  3. In `harmony_path.py:128`, compute `t_don_mean` and `l_don_mean` via a loop over `range(n_c)` (as in `io_influence_path.py:715-722`) instead of materializing `(14768, 15, 1536)` float64 (`-2.5 GiB` transient reduction).
  4. Ensure the rented CloudRift RTX 5090 instance has `>= 96 GB` host RAM (or build/anchor `NativeAnchoredGraph` lazily per answer rather than holding all 15 `computed/exits` arrays at once, saving another `8.16 GiB`).

### Blocker 7 — Control C1 Token-History SHA-256 Hardcoded `True` Without Verification
- **Location:** `code/signal-trace/pipeline/weight_edit/harmony_experiment.py:343` vs `declaration.json:72`
- **Defect:** `declaration.json:72` specifies Control C1 as *"Identical fixed Clean-60-v2 input token histories verified by SHA-256 on every step"*, but `harmony_experiment.py:343` hardcodes `identical_tokens_verified=True` without computing or checking any token-history digest against the declared Clean-60-v2 inputs or `observe-stream`'s per-case `result.json`.
- **Concrete Fix:** Compute the canonical SHA-256 of the declared `fit_members` input token lists at startup, verify every step's `cases.json` and `observe-stream` `result.json` input token list against that hash (raising on any mismatch), and record `token_histories_sha256` alongside `identical_tokens_verified` in `stop_signal` and `step-harmony.json`.

---

## 3. Verified Passing Components (Lean Math, Parity, GGUF & Guard Audit)

1. **Lean 4 Mathematical Specification & Kernel Axiom Audit:** `lean_spec.py` compiled `spec/lean/ComputationalTraining.lean` cleanly (`37` kernel-audited named theorems across Sections (a)–(h), `0` `sorry`, `0` disallowed axioms, `FROZEN_CODE_SHA256` matched).
2. **Lean-to-Python Fidelity (modulo Blockers 1–3):**
   - MergeIO turn `T = m/||m|| - h/||h||` and radial log-gain `L = log||m|| - log||h||` (`harmony_path.py:242-249`, `harmony_experiment.py:205-215`) match Lean Section (a).
   - Step-level spotless clean LOO spread `(S_T, S_L)` (`harmony_path.py:102-143`) matches Lean Theorem (e2) `leave_one_out_spread` and `io_influence_path.py:1422-1444` exactly.
   - Wrong-only trajectory-unit weights (`sum omega == 1.0`, `protection_rows = 0`, zero `1/L` dilution) match Lean Theorem (g3).
   - Coupled VJP (`g = J^T r`, `S = -g`), forward-mode JVP (`q = J S`, `alpha* = -<r,q>/||q||^2`), and runtime adjoint parity check (`abs(-<r,q> - ||g||^2) / ||g||^2`) match Lean Theorems (g1), (g2), (h1), (h2).
   - F64 error-feedback conservation `w_{t+1} + e_{t+1} = w_t + e_t + alpha * S` matches Lean Theorem (h3), verified `< 1e-12` over 5 sub-ULP steps in `test_harmony_path.py`.
3. **Real Gemma 4 E2B Forward Parity vs `torch_forward.Model`:** Executed on the actual 8.7 GB BF16 GGUF (`google_gemma-4-E2B-it-bf16.gguf`) across all 35 layers and all 105 merges — **`max_in = 0.000e+00`, `max_out = 0.000e+00`** (bit-exact).
4. **Inventory & Zero-Freezing Classification:** `classify_inventory` classifies all `601` stored Gemma 4 E2B tensors into exactly **`538` eligible participating tensors** across all 9 families (`attn_qkv`, `attn_output`, `ffn_gate_up`, `ffn_down`, `norms`, `per_layer_gate_proj`, `per_layer_shared`, `layer_output_scale`, `embeddings`), excluding only `rope_freqs.weight`, 60 unread late KV tensors (layers 15–34), `output_norm.weight`, and `blk.34.layer_output_scale.weight`.
5. **CUDA `forward_ad.dual_level()` + `checkpoint(..., use_reentrant=False)` Compatibility:** Executed live on local GPU 0 (`cuda:0`) for both `resident_on_device=True` and `resident_on_device=False` — both achieved **`adjoint_rel_err = 7.763e-08`**, exact positive `alpha*`, `0` backtracks, and strict BF16 preview objective decrease.
6. **GGUF Storage Layout & Sparse Row Offsets:** Verified C-order reversed GGUF shape `(out, in)` (`token_embd.weight` `(262144, 1536)`, `per_layer_token_embd.weight` `(262144, 8960)`) and sparse row byte offset `offset_bytes + phys_row * shape[1] * item` in `BF16ErrorFeedbackState.apply_and_install` match `torch_forward.py:98,150` and `llama.cpp` layout exactly.
7. **`observe-stream` Residual Scope & Stream Labels:** Verified in `run_a_observation.py:42-44, 136` and `observe_stream.cpp:76-89` that `observe(..., 'conditional', 'capture', 'residual', ...)` is supported and that `inp_scaled`, `attn_out-{l}`, `pe_in-{l}`, `pe_out-{l}` (handled explicitly at `observe_stream.cpp:78-83`), and `l_out-{l}` all pass `RESIDUAL_STREAM_LABELS`.
8. **Round-2 Verifier, Purity Guard & Declaration Digests:** `verify_round2.py` (`no drift`), `purity_guard.py --strict` (`CLEAN — 0 violations, 0 exceptions`, scanning `harmony_*.py`, `gemma4_trace_graph.py`, and transitive `pipeline.*` imports), `test_harmony_path.py` (3/3 pass), and `declaration.json` SHA-256 inventory (0/19 mismatches) all pass on the current tree (declaration SHA-256s must be refreshed after fixing Blockers 1–7).

---

## 4. Non-Blocking Observations

1. **Duplicate `localize_cohort_steps` execution (`harmony_experiment.py:415` + `harmony_path.py:93`):** Half-0 Stock `.f32` turns are loaded and localized twice at startup. Passing `loc_full` into `build_wrong_only_harmony_targets` eliminates duplicate I/O/compute and guarantees identical localizer state between targets and evaluator.
2. **6-decimal rounding of `best_observed_distance` (`harmony_experiment.py:325, 348, 594-598`):** Unlike `io_influence_experiment.py:1090`, `evaluate_harmony_stop_signal` rounds `best_observed_distance` to 6 decimal places before feeding it back into the next step's `dist_to_correct < observed_best` check. Keep full float precision for state tracking and round only for display if desired.
3. **Avoidable Python loop overhead in `capture_residual_batch` (`harmony_experiment.py:171-187`):** Calling `sr.values(label, p)` per position performs ~`2.79M` Python lookups per Half-0 evaluation. Switching to `StreamRows.copy_positions_into` (`export_stream_traces.py:92`) will materially speed up every step's native capture readback.
4. **Port 8793 subtitle / badge cosmetics (`tools/observability/splice_visual_feed.py:779-781`, `splice_path_card.py:471`):** Because `declaration.json` uses `protection_terms_enabled: false` instead of `localized_stay_terms: false, localized_unshrunk_donor: true`, the port 8793 card subtitle defaults to `"stay-anchored · shrunk-donor"` even though the run is unbraked and unshrunk. Additionally, the `0a` pill switches to amber `"pill warn"` whenever `0a != 0.0` (expected when `0a` participates freely).
5. **`_bf16_round_u2_numpy` uint32 arithmetic (`gemma4_trace_graph.py:220-225`):** Unlike `a2.to_bf16` (which casts to `uint64` before adding `0x7FFF + tie`), `_bf16_round_u2_numpy` adds in `uint32`. Safe for finite weights (guarded by `np.isfinite(wanted64).all()`), though delegating to `a2.to_bf16` guarantees bit-exact parity across all IEEE-754 inputs.
6. **Clean-retry behavior on `beside(raw_dir, '.stdout.jsonl')` (`harmony_experiment.py:164, 223`):** `capture_residual_batch` deletes `raw_dir` in `finally` while `run_a_observation.py:105` leaves `.stdout.jsonl`/`.stderr.log` behind; retrying an interrupted run in the same run folder would hit `FileExistsError` on `open('x')` (expected under `run_a_observation.py`'s no-overwrite invariant, so any restart must use a fresh run folder).

---

## 5. Exact Verification Commands & Results

1. `python3 code/signal-trace/pipeline/research_guard/verify_round2.py` -> **PASS** (`round-2 verifier: no drift`)
2. `python3 code/signal-trace/pipeline/research_guard/lean_spec.py` -> **PASS** (`lean-spec: compiled (37 named theorems)`)
3. `python3 code/signal-trace/pipeline/research_guard/purity_guard.py --strict` -> **PASS** (`purity-guard: CLEAN — 0 violations, 0 exceptions`)
4. `<home>/envs/ml/bin/python code/signal-trace/pipeline/weight_edit/test_harmony_path.py -v` -> **PASS** (`Ran 3 tests in 0.446s — OK`)
5. **Declaration SHA-256 check** (all 19 `implementation` entries + `program` in `declaration.json`) -> **PASS** (`declaration SHA mismatches: 0`)
6. **Live reproduction of `build_wrong_only_harmony_targets` on Clean-60-v2 Stock baseline** -> **FAIL (Blocker 1 & 2 confirmed):** `KeyError: 'donors'` at `harmony_path.py:95`; `loc['gamma'].shape == (14768,)` (1D, `266` active steps, `15/15` wrong members, `w_k[0] == 0.0`)
7. **Real Gemma 4 E2B forward parity (`Gemma4TraceModel.raw_forward` vs `torch_forward.Model.forward` on `google_gemma-4-E2B-it-bf16.gguf`, 105 merges)** -> **PASS** (`max_in=0.000e+00, max_out=0.000e+00`)
8. **CUDA VJP + `forward_ad.dual_level()` JVP + `checkpoint(..., use_reentrant=False)` test on GPU 0 (`cuda:0`, `resident_on_device=True` and `False`)** -> **PASS** (`status=accepted_decrease adj_err=7.763e-08 alpha=8.0842e-03 bt=0 drop=2.66%` for both)
9. **Exact Clean-60-v2 VRAM & Host RAM sizing audit** -> `active_toks=352`, `max_seq_len=766`, `15 W` total positions `10,181`, `30 fit` total positions `19,932`; 1 FP32 copy of 538 leaves = `7.007 GiB`; 1 FP64 copy = `14.013 GiB`; `cur_wrong_merges` = `8.156 GiB`; `NativeAnchoredGraph` new arrays = `8.156 GiB`; simultaneous Step-1 peak host RAM = **`58.31 GiB`** (+ Python/CUDA/OS overhead).

---

## 6. Round-2 Re-Audit & Final Launch Verdict (**YES**)

- **Re-Audit Date:** November 30, 2026 (CT)
- **Round-2 Verdict:** **YES — READY TO LAUNCH**

### Updated Source Versions Audited

| File | Round-2 SHA-256 |
|---|---|
| `code/signal-trace/pipeline/weight_edit/gemma4_trace_graph.py` | `40488720bee6826147fe4c5aee5563a656ac32f03dd21349de66c6169a945a61` |
| `code/signal-trace/pipeline/weight_edit/harmony_path.py` | `b8c598daff671e3304e36530d3187e46e7c3e7f9d193a4ec7437b9305078f072` |
| `code/signal-trace/pipeline/weight_edit/harmony_experiment.py` | `2f465a32643def78ffb8b92be8ce47bfdd8d70d5bbd7de12fa6ed3da7a0edeb1` |
| `code/signal-trace/pipeline/weight_edit/test_harmony_path.py` | `a60987b484670ec5dad97f7183437d837dd3ff1db47d9b841ba5bcf4a6091c7c` |
| `code/signal-trace/pipeline/observability/__main__.py` | `741d2ab3d6b8d868ad44aab81112dd9604e1972b887283da7a0765b8c74190c7` |
| `tools/box-image/bin/wp_trace_export.py` | `b64e6cbac5044a00743f59bff0de42460d50f9e04a1b805a274a8973415f38cc` |
| `studies/04-round-2-overlap/runs/harmony-allweights-clean60-v1/declaration.json` | `4974e4141b800109434dbb38366d987db9f2a0bf4f8b245069403de7705d1d4b` |

### Independent Resolution Check of All 7 Blockers & Non-Blocking Items

1. **Blocker 1 (`KeyError: 'donors'`) & Blocker 2 (1D `gamma` shape):** **RESOLVED.** `harmony_path.py:97-108` reads `loc_full['donor_global_rows']` (2D `(steps_total, n_c)`) and `loc_full['gamma']` (1D `(steps_total,)`) with explicit shape assertions, reuses `loc_full` when passed from `harmony_experiment.py:467`, and passes end-to-end live test `test_build_wrong_only_harmony_targets_on_real_clean60_baseline` on the immutable Clean-60-v2 Stock Half-0 baseline.
2. **Blocker 3 (`0a` direct target alignment):** **RESOLVED.** `harmony_path.py:143-155` explicitly skips `pos_i == 0` (`0a`) as a direct residual target block (`69` target blocks `0f..34f`, matching `w_k[0] == 0.0` and `_evaluate_localized_half0_dirs`), while all `538` participating weights (including `token_embd`, `blk.0.*`, norms) remain unfrozen and receive gradients via backprop from `0f..34f`.
3. **Blocker 4 (`result.json` schema):** **RESOLVED.** `harmony_experiment.py:772-798` populates `prediction_vs_result`, `failures_only`, and `what_this_changes` matching `round-2-method.json:98-102` and `verify_round2.py:274-277`.
4. **Blocker 5 (MLflow `system/*` export & prospective `observability` declaration):** **RESOLVED.** `tools/box-image/bin/wp_trace_export.py:34` now accepts `system.*`; `pipeline/observability/__main__.py:24,28` registers `harmony-experiment` in `ENTRYPOINTS` and `SELF_INSTRUMENTED`; `harmony_experiment.py:808-815` exposes `main()`; `declaration.json` carries the complete prospective `observability` block with `0` SHA-256 mismatches across all `46` `implementation` entries, `program`, and all `33` `observability.sources` entries, passing `observability.validate_spec`.
5. **Blocker 6 (VRAM self-deadlock & host RAM OOM):** **RESOLVED.**
   - `gemma4_trace_graph.py:321-331` (`reload_from_cpu_dict`) copies in-place via `self.weights[name].copy_(t, non_blocking=False)` (verified on `cuda:0`: exact same `data_ptr` for all tensors, `0` reallocations), and `harmony_experiment.py:188-190, 563-574` executes `gc.collect(); torch.cuda.empty_cache()` before every `capture_residual_batch`.
   - `harmony_path.py:294-384` builds `NativeAnchoredGraph` lazily per answer via `graph_factory` (anchoring consistently against the unchanged base `model.weights` across Phases 1–3, saving `8.16 GiB`), pops `grad_acc.pop(name)` while constructing `direction_cpu` (saving `7.01 GiB`), and computes clean/wrong donor means in an `n_c` loop on `device` (saving `2.72 GiB` transient RAM). Peak host RAM is bounded at ~35 GiB.
6. **Blocker 7 (Control C1 token-history SHA-256):** **RESOLVED.** `harmony_experiment.py:73-80, 194-203, 250-253, 422-424, 526-527, 598-604` computes `canonical_tokens_sha256`, verifies `observe-stream`'s `result.json['prompt_tokens'] == expected_len` (confirmed field name in `observe_stream.cpp:409`) and compares the actual observed batch token digest against `expected_w_sha` / `expected_c_sha` on Step 0 and every training step, recording `identical_tokens_sha256` and verified `identical_tokens_verified`.
7. **Non-blocking improvements:** Verified `StreamRows.copy_positions_into` (`harmony_experiment.py:140-145, 208-212`), unrounded `best_observed_distance` (`harmony_experiment.py:335, 384, 647-648`), `uint64` `_bf16_round_u2_numpy` (`gemma4_trace_graph.py:218-227`, bit-exact against `a2.to_bf16` across 50,012 random + subnormal/edge float32 values), and `localized_stay_terms: false, localized_unshrunk_donor: true` in `declaration.json['rule']`.

### Round-2 Verification Commands & Results

1. `python3 code/signal-trace/pipeline/research_guard/verify_round2.py` → **PASS** (`round-2 verifier: no drift`)
2. `python3 code/signal-trace/pipeline/research_guard/lean_spec.py` → **PASS** (`lean-spec: compiled (37 named theorems)`)
3. `python3 code/signal-trace/pipeline/research_guard/purity_guard.py --strict` → **PASS** (`purity-guard: CLEAN — 0 violations, 0 exceptions`)
4. `<home>/envs/ml/bin/python code/signal-trace/pipeline/weight_edit/test_harmony_path.py -v` → **PASS** (`Ran 4 tests in 22.896s — OK`, including live Clean-60-v2 `build_wrong_only_harmony_targets` test)
5. Declaration SHA-256 audit + `observability.validate_spec` → **PASS** (`0` mismatches across 46 `implementation`, `program`, and 33 `observability.sources`; `validate_spec` passed)
6. `wp_trace_export.py` `METRIC` regex check → **PASS** (all `system.*`, `native.*`, `solver.*`, `ops.*` metrics accepted)
7. `_bf16_round_u2_numpy` vs `a2.to_bf16` bit-exact parity → **PASS** (0 ULP / 0 bit differences across 50,012 random + edge values)
8. `reload_from_cpu_dict` GPU in-place `data_ptr` test (`cuda:0`) → **PASS** (`0` reallocations)
9. Round-2 CUDA lazy `graph_factory` + `pop(grad_acc)` VJP+JVP test (`cuda:0`, `resident_on_device=True` and `False`) → **PASS** (`status=accepted_decrease adj_err=7.763e-08 alpha=8.0842e-03 bt=0` for both)

*(Minor cosmetic note only: `harmony_path.py:161` triggers a harmless one-time PyTorch `UserWarning` about read-only `np.memmap` before `.to(device=..., dtype=torch.float64)` copies it — purely informational and non-blocking.)*
