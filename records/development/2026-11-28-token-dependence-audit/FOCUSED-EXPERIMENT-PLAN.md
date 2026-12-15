# Realigned Experiment Plan (v3 — All the independent reviewer Astra 6.2 Round-1 Code Gaps & Purges Implemented): Clean `io-influence-path/6` on Spotless `Clean-60-v2` + Permanent 0-Exception Anti-Drift Safeguards

- **Date:** November 28, 2026 (22:35 CT — Updated after completing every code fix & purge from the independent reviewer Astra 6.2's Round-1 review [`2026-11-28-independent-astra62-antidrift-review.md`](../../retrospectives/2026-11-28-independent-astra62-antidrift-review.md))
- **Active Baseline (Keep — NEVER revert behind this):**
  - **Algorithm:** `io-influence-path/6` (`io-influence-path-localized`, tag `localized-path-edit-milestone-2026-11-28`, commit `d2900aef`) in `code/signal-trace/pipeline/weight_edit/io_influence_path.py` — 100% pure computation (zero tokens, zero vocab, zero answer-text parsing, zero DTW in localization, loss, gradient, curvature, or stopping, and zero transitive DTW imports via `io_influence_ops.py`).
    - **Recorded `v6` result (Old Cohort 60, `step_scale = 1.0`, single pass):** Fitted `Half 0` localized squared-error closure **`+61.2605%`**, strictly unseen `Half 1` localized squared-error closure **`+54.3107%`** (`69/69` matrices positive, `0a == 0.0`); separate post-run read-only live checks recorded `11/15` strict / `13/15` all-4-ops exact unseen repairs, `13/15` unseen right preserved, and `18/18` verifiable ordinary tasks exact.
  - **Spotless Cohort:** `Clean-60-v2` (`studies/04-round-2-overlap/inputs/clean-60-v2/`, all 5 JSONs read-only `-r--r--r--` and SHA-256 pinned in `purity_guard.py`) — `30/30` eye-audited every-piece-physically-correct native Stock `C_clean` paired `1:1` with `30` style-matched `W_clean` (`84.3%` H0 / `79.4%` H1 beyond-words gap, trace-peak `AUROC = 0.9644`, `266/7,602` active H0 wrong steps, `345/7,099` H1).

---

## 1. Apples-to-Apples `v6` vs Stopped `v7` Record (the independent reviewer Astra 6.2 Verified)

`wp-clean60-multipass.service` (`io-influence-path/7`) was cleanly stopped by Marcos on November 28 at 10:15 PM CT during Pass 3 (`53/70` matrices); GPU 0 is idle and all `v7` evidence (`declaration.json`, `pass-1/`, `pass-2/`, `live-progress.json`, and read-only `0444` `baseline/`) is preserved untouched.

| Recorded measure (`69` non-control matrices `0f..34f`) | `v6`, Old Cohort 60 | `v7`, `Clean-60-v2` Pass 1 | `v7`, `Clean-60-v2` Pass 2 |
|---|---:|---:|---:|
| **Fitted `Half 0` localized squared-error closure** | **`+61.2605%`** | `+5.7136%` | `+5.7919%` |
| **Unseen `Half 1` localized squared-error closure** | **`+54.3107%`** | *(not evaluated)* | *(not evaluated)* |
| Median `gc_turn` | `11.968` | `3.942` | `3.942` |
| Median `ask_turn_rms` | `0.08255` | `0.02110` | `0.01962` |
| Median `dW/W` (all 69 / installed-only) | `4.7299%` / `4.7299%` | `0.1272%` / `0.20415%` | `0.0043%` / `0.01105%` |
| Median internal held-fold turn closure | `47.00%` | `0.00%` | `0.00%` |
| Non-control matrices installed | `69` | `58` | `52` |

---

## 2. Completed Post-`v7` Code Purge & Safeguard Hardening (All the independent reviewer Round-1 & Round-2 Items Closed)

1. **Historical `io_influence_eval_recovery.py` isolated standalone:** All 9 historical runner helpers + `DECLARED_RUNNER_PATH` inlined; imports `io_influence_ops.py` (zero imports of `io_influence_experiment.py`, `ladder.py`, or alignment code); historical `iter3` commit provenance (`9c6b0df7...`) preserved intact.
2. **Alignment-free `io_influence_ops.py` extracted away from `ladder.py` and `sent_overlap.py`:** Both pure numerical/capture helpers (`EPS`, `closed`, `gram`, `passed`, `weights_of`, `labels_of`, `matrix_in`) AND the 3-line path-order helper `matrices(layers)` live in `io_influence_ops.py`, eliminating `ladder.py`, `sent_overlap.py`, `trace_overlap.py` (`overlap_of`), and `complete_overlap.py` (`distance_path`) from the entire transitive import closure of active code.
3. **ALL 32 strict purity hits purged from `io_influence_experiment.py`:** Deleted `_read_gguf_vocab`, `_parse_physics_answer`, `evaluate_fresh_generation`, `build_iterative_passes`, dead free-gen helpers, and all 7 residual mode/dispatch/stopping sites (`STOPPING_MODES = ('monotone_j_loc', 'stay_ceiling_j_loc')`); fixed `--skip-eval` prose to explicitly state `"not evaluated"`.
4. **0-exception `purity_guard.py` + full transitive AST import scan + staged-snapshot `pre-commit`:** Deleted the temporary `V7_BOUND_EXPERIMENT_SHA256` sunset bypass; forbade `ladder`, `sent_overlap`, `trace_overlap`, `complete_overlap`, `overlap_of`, and `distance_path`; added BFS transitive local `pipeline.*` AST resolution covering absolute imports, relative imports (`level > 0`), and package `__init__.py` initializers; required all 3 active core modules (`io_influence_{path,experiment,ops}.py`); pinned all 5 read-only `Clean-60-v2` JSONs (including `clean-60-v2-half0-baseline-sha256.json`); hardened `tools/git-hooks/pre-commit` to refuse partial-staging skew on verified paths so the verified bytes match the exact staged commit.
5. **Mandatory manifest-backed baseline reuse:** `reuse_stock_half0_baseline=True` requires `rule.stock_half0_baseline_manifest`, enumerates all `.f32` files in the directory (refusing missing OR extra `.f32` files and any 1-byte tamper), and reports `reused_baseline_content_integrity` with `manifest_verified=True` and `independent_reproduction=False`.
6. **Reconciled docs:** Marked older present-tense instructions historical at point of use in `STATE.md`, `AGENTS.md`, `README.md`, `ROUND-2.md` (both line 153 and line 344), `.claude/plans/canonical-v6-clean60-anti-drift.md`, `.claude/plans/trace-signal-in-the-loop.md`, and `2026-11-28-token-dependence-audit/README.md`.

---

## 3. Implemented Clean 1-Variable Experiments (Pending Final the independent reviewer Astra 6.2 Sign-Off & Commit Before GPU Launch)

1. **Run A — Clean 1-Variable `/6` Single-Pass Reproduction on Spotless `Clean-60-v2`:**
   - `_select_builder_mode` dispatches `max_passes = 1` (not `iterative`) cleanly to `build_pass` (`io-influence-path/6`), passing `declaration` into `load_cohort(declaration)`.
   - Exact reuse & content-integrity keys:
     - `rule.reuse_stock_half0_baseline = true`
     - `rule.stock_half0_reference_baseline = "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/baseline"`
     - `rule.stock_half0_baseline_manifest = "studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-half0-baseline-sha256.json"` (SHA-256 `c9009a10...c1fe`, verifying `index.json` + all 140 `.f32` files; reported explicitly as `reused_baseline_content_integrity` with `independent_reproduction = false`, never self-compared as independent reproduction).
     - `step_scale = 1.0`, `localized_stay_terms = true`, `localized_unshrunk_donor = false`, omit `background_anchor_source`.
     - Recorder binds actual `cohort_tokens_source_sha256` as `reference_sha256` (alongside `cohort_source_sha256` and `target_source_sha256`).
2. **Run B1 & Run B2 — Separate Unbraked Staying vs Unshrunk Donor Ablations (Achieved Localized Donor Fit):**
   - Implemented end-to-end across `make_problem`, `build_preconditioner`, `eval_fast`, `eval_detailed`, `downhill_direction`, `directional_curvature`, `solve_matrix_bf16`, `evaluate_localized_half0_objective_matrix`, `build_pass`, and `build_iterative_localized_passes`:
     - **Run B1 (`localized_stay_terms = false`, `localized_unshrunk_donor = false`):** Zeros intact-wrong, correct, prompt, background, and correct-mean training penalties while keeping `0a == 0.0`, `sigma * gamma` target, and passive drift RMS reporting. Isolates staying brakes alone.
     - **Run B2 (`localized_stay_terms = false`, `localized_unshrunk_donor = true`):** Active rows (`gamma > 0` from fold-isolated Stock `Emergent` localizer) target raw unshrunk Stock `C`-donor turn `T_donors` AND log-gain `L_donors` across all 69 non-`0a` merges (`sigma = 1.0`, no `G > 2C` channel gate, no `gamma` shrinkage), keeping `0a == 0.0`, safe `n_w_act == 1` variance fallback, and symmetric `no_change_zero_support_fold` refusal when a CV fold has zero support. Labeled honestly as an **achieved localized donor fit** (unit-norm outgoing geometry means `100%` need not be attainable).
   - **Pre-launch protocol:** Obtain final the independent reviewer Astra 6.2 sign-off on the staged snapshot, commit safeguards + code + `Clean-60-v2` inputs so the committed snapshot passes `pre-commit` / `verify_round2.py` (`no drift`) + `purity_guard.py --strict` (`CLEAN`), freeze Run A, Run B1, and Run B2 declarations *before* inspecting Run A's unseen `Half 1` readback, select strictly on `Half 0`, and report unseen `Half 1` fixed-history closure and passive preservation separately.
