# the independent reviewer Independent 4-Paper Whole-Build Review: `io-influence-path/3` (`io-influence-path-iter1`)

- **Date:** November 25, 2026 (CT)
- **Reviewer:** The independent reviewer Whole-Build Reviewer (`AGENTS.md` — "the independent reviewer reviews the whole build")
- **Scope:** End-to-end mathematical, algebraic, numerical, real-data GPU 0, multi-pass operational/disk, observability, provenance, and 4-paper research-alignment audit of `io-influence-path/3` (`io_influence_path.py`, `io_influence_experiment.py`, `test_io_influence_path.py`, and all composed dependencies) and prospective declaration `studies/04-round-2-overlap/runs/io-influence-path-iter1/declaration.json`.
- **VERDICT: YES (Round 2 Final Sign-Off)** — All **3 Round 1 blockers** (`0a` Pass `p >= 2` raw token-embedding turn anchor exclusion, `solve_matrix_bf16` Paper 3 §5.5 BF16-rounding-aware ridge search, and multi-pass `half0-io-means.npz` compaction + `turns.npy`/`start.npy` cleanup) and both non-blocking polish items have been fixed, independently re-verified on GPU 0 against real Half-0 data (including `bit_exact = True` determinism on drifted `14a` and clean rejection on real Pass-2-shifted `0a`), and locked by 3 new regression tests (`23/23` GPU tests passing, `verify_round2.py: no drift`, `check_native_run: PASS`, `wp_training.declared_script: PASS`). Approved to flip `whole_build_review.accepted = true` (recording this report's final SHA-256) and launch `io-influence-path-iter1` on GPU 0 via direct 3-arg script invocation `[python3, code/signal-trace/pipeline/weight_edit/io_influence_experiment.py, <abs_run_dir>]`. *(Round 1 initial review verdict was **NO** on 3 empirically reproduced blockers, preserved verbatim in Sections 1–5 below; Round 2 verification and final SHA-256 inventory are recorded in Section 6.)*

---

## 1. Primary Documents Read Directly & Exact Re-Computed SHA-256 Inventory

I directly read **all four primary research papers** in full (including all equations, figures, tables, appendices, and limitations):
1. `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf` (13 pages; Edits A–D equations, Tables 1–4 & A1, Figs. 1–8)
2. `reports/how-the-trace-derived-edit-works.pdf` (12 pages; turn field $T = h'/|h'| - h/|h|$, fixed-origin target $D_f$, LSMR/adjoint, conditional probe vs natural answers, descent-sign flip analysis)
3. `reports/how-the-path-edit-works.pdf` (15 pages; Eqs. 1–8, gap/chance/shared-part $\sigma_{pk}$, exact post-merge operator $A_r$, preconditioned CG & Eq. 8 Gauss–Newton step size, held-out BF16 ridge search §5.5, path order §5.6, §5.1 first-merge token-embedding turn gap, §8.2 unsuccessful attempts)
4. `reports/Iterative_Learning_from_Computational_Traces.docx` (complete extracted XML/text; refreshed trajectories, fixed references vs changing trajectories, preservation vs selectivity, whole-trace vs per-step targets, transfer & efficiency criteria)

I also directly read `STATE.md`, `studies/04-round-2-overlap/ROUND-2.md` (top section), `studies/04-round-2-overlap/round-2-method.json`, `journal/2026-11-07-{clarifications,multitrace-purpose,round-two-restart}.md`, `tools/box-image/TRACING.md`, `records/retrospectives/2026-11-25-review-io-influence-path-{review,pass2-review}.md`, `studies/04-round-2-overlap/runs/io-influence-path-pass2/{declaration,edit,fresh-evaluation,result}.json`, `studies/04-round-2-overlap/runs/io-influence-path-iter1/declaration.json`, `code/signal-trace/pipeline/weight_edit/{ladder,a2}.py`, `code/signal-trace/pipeline/acquisition/{run_a_observation,export_stream_traces}.py`, `code/signal-trace/pipeline/native_records/run_declaration.py`, `code/signal-trace/pipeline/research_guard/verify_round2.py`, `code/signal-trace/pipeline/observability/recorder.py`, `tools/box-image/bin/{wp_training,wp_trace_export}.py`, and **every line** of `io_influence_path.py` (1,188 lines), `io_influence_experiment.py` (1,479 lines), and `test_io_influence_path.py` (960 lines).

### Exact Independently Re-Computed SHA-256 Inventory

| File | Re-Computed SHA-256 | Declaration Binding |
|---|---|---|
| `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf` | `a5761c87f7760d13cfe38d754fb8d0921460fc85f2a4b00ffd4bceb33d81e080` | Primary paper 1 |
| `reports/how-the-trace-derived-edit-works.pdf` | `10de7506371d4bc40f0c3dd255d450c60a949891513e5050e58870a9bda91410` | Primary paper 2 |
| `reports/how-the-path-edit-works.pdf` | `fced267c17a61c5da09fe9bb2b0fe4cabb618fbbd2a8542c4c64e38be76aacc2` | Primary paper 3 |
| `reports/Iterative_Learning_from_Computational_Traces.docx` | `71cc3dfcfbf386898f706c571ad5539ef2f20629e510abc5710b003d2eb07149` | Primary paper 4 |
| `code/signal-trace/pipeline/weight_edit/io_influence_path.py` | `58a187c24a529fefd2da005f55a590d1433670d23f4537eaa6bd6685bea94543` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py` | `2df0eaf81a79b5d69b33487dd694bc7ede38f8572c43e3c15c8191fa99dd85ca` | **MATCH** (`implementation`, `observability.sources`, `program`) |
| `code/signal-trace/pipeline/weight_edit/test_io_influence_path.py` | `90cc998a0c2ac652453d2daf5460ccd3bc9947e94ff14f0b1aa0c2f2b8dfbcad` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/weight_edit/ladder.py` | `99a28aebceca2191fb25f93dd403dbbb0368a85f101c056321fc8a9cd187079e` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/weight_edit/a2.py` | `6a0f398eceb0224de8075f179c6818c0614b36863a9a1dd54c7282283417798e` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/weight_edit/a2_pattern.py` | `39b9c11fd9161029c481557cb206e70aa16c8d15de865febd205139bd1336e6a` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/overlap/sent_overlap.py` | `b4b315e5bcdcf53b3f1b4f07c58c943ebf8fcaa425068ed3630f265ded2b0995` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/acquisition/run_a_observation.py` | `33990f82d6f22a10bde5f3cd7c8122fb33da606532353ac8ad7d45782ef463be` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/acquisition/export_stream_traces.py` | `c0ec25ce2c21b6f2f6f48b208002fef5de54cb14184423bfee51bde9a012a75b` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/native_records/run_declaration.py` | `0ace65e3f78322a5a52aa21ce515fe2624f4e6d30156934ea51315a8db2a6ffa` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/paths.py` | `abf20ca239dbbdddfc19cc01f71a41c3848ab60c6d5a4d48682b691e26aec80d` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/observability/recorder.py` | `a332e2596a7e31df8f595e20b26981b3df7c4c9ea4fa70cb761a5bbf26207f64` | **MATCH** (`implementation`, `observability.sources`) |
| `models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf` | `6a737131362433969a148503c92ef28cf7cf80648ac8ec74af19413a331b575c` | **MATCH** (`model_sha256`) |
| `studies/04-round-2-overlap/runs/io-influence-path-iter1/declaration.json` | `3fb1c713c13c660567cdc18ba8b821045ce774df2fc6d6c15d89422bfe22461f` | Prospective (`whole_build_review.accepted = false`) |
| `studies/04-round-2-overlap/runs/io-influence-path-pass2/edit.json` | `ca6d6c6717473a896604eb59e574417c777754b060346732f7390d8920644172` | Cited parameter record (`max_passes`, `step_scale`) |
| `studies/04-round-2-overlap/runs/io-influence-path-pass2/fresh-evaluation.json` | `0d7fba7476c4f92d1fb4477ed90c4fea5cd0a8601f6d2ddc54853c0057e2598a` | Cited parameter record (`step_scale`) |
| `studies/04-round-2-overlap/runs/io-influence-path-pass2/result.json` | `0ad59660ca7f6128d9f1199346b7f1ad1173f957a3388afedcfd32d644ee2867` | Prior run record |

**Digest check summary:** `12/12` `implementation` bindings, `2/2` `observability.sources` bindings, `1/1` `program` binding, and `model_sha256` match with **0 mismatches**. Zero sealed Paper 1 files are modified (`git status --short --untracked-files=no`).

---

## 2. Blocking Findings (Must Be Fixed Before Running `io-influence-path-iter1`)

Every blocker below was independently reproduced in read-only GPU 0 / CPU checks against the real Half-0 cohort and Pass 2 records (zero model or run files modified).

### Blocker 1 — `exclude_first_merge_turn` is NOT applied to `c_mean_perp` or `per_correct_stock_anchor` (`indiv_perp_wt`) in `make_problem`, causing `0a` on Pass `p >= 2` to edit `blk.0.attn_output.weight` to cancel raw token-embedding wording shifts (and stalling CG for 6,500–7,600+ steps)
- **Where:** `code/signal-trace/pipeline/weight_edit/io_influence_path.py:515-545, 641-646, 694-700, 812-816, 863-868`.
- **Root cause:**
  1. Per Paper 3 §5.1 (*"At the first merge the gap of the turns (0.253) is almost entirely the gap of the token embeddings (0.254), which no weight produces"*) and `state-overlap/declaration.json`, `compute_stock_target` (`io_influence_path.py:328-330`) sets `target.turn_excluded_embedding = True` and `target.sigma_turn = 0.0` at `position == 0` (`0a`).
  2. `evaluate_half0_j_nat` (`io_influence_path.py:264-270`) correctly excludes `0a`'s turn via `sl_t = slice(1, None)` from **all three** turn terms: `diff_T`, **`stay_cmean_T`**, and **`stay_cindiv_T`** (while retaining `0a`'s radial log-gain terms).
  3. In `make_problem` (`io_influence_path.py:471, 515-536`), however, `w_perp` is zeroed via `target.sigma_turn == 0.0`, **but `c_mean_perp = 1 / C_{T,C}` (`:517`) and `indiv_perp_wt = stay_w_perp = 1 / C_T` (`:535`) remain fully active at `0a`!**
  4. On Pass 1 (`pass_idx == 1`), this bug is hidden only because `0a` runs first on Stock's unchanged tokens, so `Tc - orig_T_c == 0` and `T_b - stock_corr_member_T == 0`.
  5. On **Pass `p >= 2`**, after `M^{(p-1)}` regenerates Half 0 (`new_fit_members`), any wording change in a regenerated Half-0 correct answer changes its raw token embedding $\hat{h}_{0a}$ and hence $T_{0a}$ — even though `0a` was never edited (`written = False` on Pass 1).
- **Empirical GPU 0 reproduction on Pass 2's actual regenerated Half 0:**
  - In Pass 2's completed Half-0 `own-traces` (where `0a` was untouched, `written = False`), untouched `0a` had `||rcT|| = 0.010742` (`3.05×` larger than the `k = 1..69` median `0.003523`) and per-answer RMS `0.029758`, producing unexcluded `0a` turn losses **`loss_c_mean_perp = 1.6102` + `loss_c_indiv_perp = 4.4613` = `6.0715`** (whereas `0a`'s radial log-gain loss was small and clean: `c_mean_para = 0.0210`, `c_indiv_para = 1.4987`, below the `k = 1..69` median `2.0215` / `4.5561`).
  - Feeding Pass 2's exact real `0a` correct-mean wording shift (`||rcT|| = 0.010742`) into `make_problem` at `0a` gave `nothing = 4.39548` (`top = 7.3414e+05`) and drove `refine_io` / CV monotonically down to a **huge spurious edit on `blk.0.attn_output.weight`**:
    - `k = 0.0`: `ratio = 0.999253`, `dW/W = 0.0001%` (`0.2s`)
    - `k = 8.0`: `ratio = 0.903612`, `dW/W = 0.0073%`, `prompt_drift = 0.00165` (`0.4s`)
    - `k = 12.0`: `ratio = 0.826283`, `dW/W = 0.0292%`, `prompt_drift = 0.00173` (`1.8s`)
    - `k = 16.0`: `ratio = 0.777406`, `dW/W = 0.1264%`, `prompt_drift = 0.00140` (`10.9s`)
    - `k = 20.0`: **`ratio = 0.572083`, `dW/W = 0.8683%`, `prompt_drift = 0.00200`, CG = `6,518` & `7,644` steps (`205.2s` for a single `k` candidate; `>7m+` on full `solve_matrix_bf16`)!**
  - Editing `0a` to compensate for raw token-embedding wording shifts in regenerated correct answers directly violates `exclude_first_merge_turn = true`, Paper 3 §5.1, `evaluate_half0_j_nat`, and Marcos's non-token principle while corrupting layer-0 prompt states.
- **Required fix:**
  1. In `make_problem` (`io_influence_path.py:515-545`), when `target.turn_excluded_embedding` is `True`, set `c_mean_perp = 0.0` and `indiv_perp_wt = 0.0` (storing `indiv_perp_wt` and `indiv_para_wt` explicitly in `prob`, and using them in `eval_fast`, `eval_detailed`, `downhill_direction`, and `directional_curvature` rather than unconditionally using `stay_w_perp` for `ecT`).
  2. Keep `stay_w_perp` active on per-step local trust region (`corr_step_rows`, anchored to start-of-pass `cur_b_turn`, zero residual at pass start) and unchanged `prompt_rows` (anchored to Stock), and keep radial log-gain anchors (`c_mean_para`, `indiv_para_wt`, `stay_w_para`) active — making `make_problem` 100% consistent with `evaluate_half0_j_nat` (`sl_t = slice(1, None)`).
  3. Add a regression test in `test_io_influence_path.py` verifying that at `position == 0` (`exclude_first_merge_turn=True`), a Pass `p >= 2` shift in `cur_member_mean_T` / `stock_member_T` (raw token-embedding turn change with unchanged radial log-gain) produces **zero** orthogonal turn loss and **zero** gradient (`written = False`).

---

### Blocker 2 — Ridge-search high-ridge hump / BF16 micro-rounding trap in `solve_matrix_bf16` traps core hub `14a` at `k = 0.0` (`dW/W = 0.000006%`), missing the true `-21.6%` held-out optimum at `k = 16.0`
- **Where:** `code/signal-trace/pipeline/weight_edit/io_influence_path.py:1095-1135`.
- **Root cause:**
  1. `solve_matrix_bf16` starts its coarse walk at `k = 0.0` (`ridge = top`) and only walks past an exact `unchanged == True` (`0` BF16 values flipped) plateau (`:1096-1108`). Otherwise (`:1110-1122`), it picks `way = 2.0 if eval_k(2.0) < r0 else (-2.0 if eval_k(-2.0) < r0 else 0.0)` and aborts the instant `eval_k(k_next) >= eval_k(k_cur)`.
  2. On any downstream matrix with realistic arriving upstream drift (layers `1..34` of Pass 1 and all layers of Pass `p >= 2`), at `k = -2, 0, 2, 4` (`ridge = top .. top/16`), only the top dominant background singular directions of `G_in (x) B_out` respond while the lower-eigenvalue discriminative W-vs-C directions (`k = 8..16`) are still suppressed. This creates a tiny high-ridge hump (`+1e-5` to `+4e-4`) in **both** FP32 and BF16 held-out loss right at `k = 0..6`, compounded by BF16 rounding noise when only `~0.01%–0.1%` of weights flip by 1 ULP (`dW/W = 0.0000%–0.0007%`).
  3. This trap **already occurred silently in Pass 2's completed `edit.json`** on `16f` (`k = -8.0, ratio = 1.00000, dW/W = 0.0000%, hcos = -0.020`) and `22f` (`k = -9.0, ratio = 1.00000, dW/W = 0.0000%, hcos = -0.083`), where the search walked *backwards* into `k < 0` on `1e-7` rounding jitter.
  4. At `eta = 0.297071129707113` (and even more severely on Pass `p >= 2` as remaining gap shrinks), the ask is `3.37×` smaller, pulling even core capability hub **`14a`** directly into this trap!
- **Empirical GPU 0 reproduction on real Half-0 `14a` at `eta = 0.297071129707113` with realistic `0.00975` arriving drift (less than half of Pass 2's actual `0.0244` arriving drift at `14a`):**

| `k` | `bf16` held ratio | `fp32_plain` held ratio | `rounding = \|bf16 - fp32\|` | Changed BF16 values (`f0, f1`) | `dW/W` |
|---:|---:|---:|---:|---|---:|
| `-2.0` | `1.00000002` | `1.00008759` | `0.00008757` | `[190, 255]` | `0.0000%` |
| `0.0` | `0.99999951` | `1.00023995` | `0.00024044` | `[741, 929]` | `0.0000%` |
| `2.0` | `0.99999945` | `1.00036821` | `0.00036876` | `[2582, 3299]` | `0.0001%` |
| `4.0` | `1.00000484` | `1.00020604` | `0.00020120` | `[8374, 10533]` | `0.0002%` |
| `6.0` | `1.00001117` | `0.99790443` | `0.00210674` | `[28082, 34510]` | `0.0007%` |
| `8.0` | `0.99929470` | `0.98714049` | `0.01215422` | `[99155, 120735]` | `0.0037%` |
| `12.0` | `0.92249549` | `0.87468890` | `0.04780658` | `[925222, 1069085]` | `0.0812%` |
| **`16.0`** | **`0.78410309`** | **`0.76961354`** | **`0.01448955`** | **`[2817571, 3100672]`** | **`0.3470%`** |
| `18.0` | `0.82791077` | — | — | `[3784595, 4104287]` | `0.5760%` |
| `20.0` | `0.89300581` | — | — | `[4634211, 4976189]` | `1.0438%` |

  - **Actual output of current `core.solve_matrix_bf16` on this exact `14a` problem:** `written = True, ridge_exp = 0.0, held_total_ratio = 0.99999951, dW/W = 0.000006% (629 changed values), candidates_evaluated = 7` — completely missing `k = 16.0` (`ratio = 0.7841`, `-21.6%` held-out loss, `dW/W = 0.347%`)!
- **Required fix (strictly derived from Paper 3 §5.5 / `ladder.py:442` BF16 rounding uncertainty, zero arbitrary constants):**
  1. Inside `eval_k` (`io_influence_path.py:1040-1091`), also compute the unrounded float32 held-out loss `plain_total` (`other['x'] @ (w + ch)`) and record `rounding = abs(held_total - plain_total) / max(nothing, 1e-18)` (identical to `ladder.py:436, 442` and Paper 3 §5.5).
  2. Walk weaker from `k = 0.0` in steps of `2.0` up to `limit = RIDGE_EXP_LIMIT` (`23`) without aborting inside the BF16 rounding-noise zone:
     - While `tried[k_cur]['unchanged']` OR the best ratio seen so far has not yet dropped below `1.0 - max_rounding` (i.e., `1.0 - best_ratio <= rounding_floor` and `ratio <= 1.0 + rounding_at_k` so genuinely diverging noise still terminates cleanly!), keep stepping `k += 2.0` instead of stopping on a `5e-6` hump at `k = 0..6`.
     - Once a real below-1.0 basin is entered (`1.0 - best_ratio > rounding_at_best`), stop walking weaker when `eval_k(k_next) >= eval_k(k_cur)` (and `eval_k(k_next) > best_ratio + max(rounding_next, rounding_best)` so micro-jitter doesn't halt mid-basin, e.g. `14a` Stock's `k=18 (0.4458) -> k=20 (0.4470) -> k=22 (0.4352)`).
     - Only walk stronger (`k < 0`) if `k = 0.0` itself genuinely worsened beyond rounding (`r0 > 1.0 + rounding_0`) and `eval_k(-2.0) < r0` — never walk to `k = -8..-9` on `1e-7` noise.
  3. Verify empirically on the exact `14a` drifted problem above that `solve_matrix_bf16` now finds the `k ~ 16.0` (`ratio ~ 0.784`, `dW/W ~ 0.35%`) basin instead of trapping at `k = 0.0`, and add a regression unit test in `test_io_influence_path.py` covering a non-monotone high-ridge BF16 rounding hump.

---

### Blocker 3 — Multi-pass disk exhaustion risk: `acquire_half0_natural_traces` retains `~9.5–14 GB/pass` of unused `turns.npy` across all passes on a `141 GB`-free (`92%` full) partition
- **Where:** `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py:196-252, 913-975`.
- **Root cause & measured disk budget:**
  - Measured on `/dev/nvme0n1p2` (`df -h`): **`141 GB` available (`92%` used)**.
  - Measured on completed `io-influence-path-pass2`:
    - `baseline/` (30 Half-0 answers, 70 matrices `.f32`): **`8.0 GB`**
    - `model/*.gguf`: **`8.7 GB`** (2 copies alive simultaneously during Pass `p >= 2`: **`17.4 GB`**)
    - `own-traces/` (60 answers): **`19.0 GB`** $\implies$ 30 Half-0 answers (`pass-p/half0-traces/`) = **`~9.5 GB` per pass** (up to **`~14 GB/pass`** if regenerated answers lengthen toward 768 tokens).
  - While `build_iterative_passes` properly cleans up `pass-p/baseline/*.f32` (`8.0 GB`, `:893-895`) and superseded `pass-p/model.gguf` (`8.7 GB`, `:951-952, 970-971`), **`pass-p/half0-traces/*/turns.npy` (and unused `start.npy`) are NEVER cleaned up across passes `1..max_passes`** — even though nothing in `io_influence_experiment.py` ever reads `pass-p/half0-traces/*/turns.npy` again after `collect_io_for_members` (`:241`) extracts `(mean_T, mean_L, steps_arr)`!
  - Across `max_passes = 6`:
    - `baseline/` (`8.0 GB`) + `pass-6/baseline/` (`8.0 GB`) + 2 GGUFs (`17.4 GB`) + `pass-1..6/half0-traces` (`57–84 GB`) + final `own-traces` (`19–28 GB`) + peak 10-case `observe(..., 'residual')` raw stream batch (`~8–12 GB`) = **`~109–140+ GB`**, putting a 5–6 pass run directly at risk of **`ENOSPC` failure** after ~8–10 hours of GPU execution!
- **Required fix:**
  1. Immediately after `collect_io_for_members` (`io_influence_experiment.py:241`), save the exact compact per-pass summary `out_traces_dir / 'half0-io-means.npz'` (`ids`, `mean_T` `[30, 70, 1536]` = `12.8 MB`, `mean_L` `[30, 70]` = `16 KB`, `steps` `[30]`) — preserving **100% exact bit-for-bit recomputability of `J_nat`** and all `result.json` / `index.json` / `norms.npy` provenance — and unlink the bulky per-step `turns.npy` and unused `start.npy` inside `pass-p/half0-traces/<id>/` (reducing 6-pass Half-0 trace storage from **`57–84 GB` down to `~80 MB`**, a `>700×` reduction, keeping peak run disk usage safely under `~55 GB`!).
  2. Update `declaration.json` `repeating_pattern_check` item `(5)` (and `outputs`, adding `pass-2`..`pass-6`) to accurately document this cleanup.

---

## 3. Verified Components (Algebraic, Numerical, Provenance & Observability Audit Passes)

All items below were independently checked and **PASSED**:

1. **Exact float64 PyTorch `autograd` & pure-float64 Eq. 8 curvature parity (real Half-0 GPU 0 data, TF32 off, `eta = 0.2971`, simulated Pass `p >= 2` with `per_correct_stock_anchor = True`):**
   - `0a`: full-matrix gradient rel err **`4.608e-06`**, `|eval_fast - eval_detailed| = 0.000e+00`, pure-F64 Eq. 8 curvature rel err **`3.404e-08`**.
   - `8a`: full-matrix gradient rel err **`3.900e-05`**, `|eval_fast - eval_detailed| = 0.000e+00`, pure-F64 Eq. 8 curvature rel err **`2.819e-08`**.
   - `14a`: full-matrix gradient rel err **`5.654e-06`**, `|eval_fast - eval_detailed| = 0.000e+00`, pure-F64 Eq. 8 curvature rel err **`1.822e-09`**.
2. **Exact reproducibility of derived parameters & `J_nat` strictly from Pass 2 `Half 0` records (ZERO `Half 1` leakage):**
   - `A_nl = median_{k=1..69}(fitted_half0.corr_drift_70[k] / edit.matrices[k].post_corr_drift_rms) = 3.3661971830985919` $\implies$ `eta = 1 / A_nl = 0.2970711297071129` (matches `declaration.json` `0.2970711297071130` to `1.11e-16`). Confirmed: using `Half 1` would yield `A_nl = 5.445993 -> eta = 0.183621` (not used).
   - `median_{k=1..69}(sqrt(1 / gc_turn)) = 0.5461138908210343`, `median_{k=1..69}(held_turn_closed_pct / 100) = 0.3436` $\implies$ `log(0.546114) / log(1 - 0.297071 * 0.3436) = 5.618495` $\implies$ `ceil = 6` (`max_passes = 6`, exact match).
   - Independently reproduced `J_nat` from saved `wide-overlap/exported`, `pass1/own-traces`, and `pass2/own-traces`:
     - Stock Half 0: `J_nat = 4.050020` (`diff_T = 1.754414`, `diff_L = 2.295606`, `stay_T = 0.0`, `stay_L = 0.0`).
     - Pass 1 Half 0: `J_nat = 18.883731` (`diff = 2.504573`, `stay = 16.379157`).
     - Pass 2 Half 0: `J_nat = 13.519511` (`diff = 1.451328`, `stay = 12.068182`).
3. **Incremental starting-weight loading & variable-length `passed()` alignment on Pass `p >= 2`:**
   - Verified `weights_of_from_model(cur_model, ...)` (`io_influence_experiment.py:118-124, 730`) reads directly from `cur_model` via `checkpoint_values` and `ladder.matrix_in` so ridge regularizes incremental `W^{(p)} - W^{(p-1)}` (not back toward Stock).
   - Verified `passed()` (`ladder.py:135-155`) cleanly handles variable-length `updated['recorded']` and `updated['steps'] >= 1` (`len(tokens + recorded[:-1]) == question + steps`), and `stay_turn_all` / `stay_gain_all` (`io_influence_experiment.py:761-762`) correctly concatenate Pass `p` start-of-pass answer steps (`[:cur_steps_total]`) with immutable Stock prompt positions (`[stock_steps_total:]`).
   - Verified bit-exact GPU 0 determinism (`torch.equal == True`, `0` bit diffs) on `8a` (`wr=True, k=15.0, rat=0.72873, dw=0.0779%, hcos=+0.3498`) and `14a` (`EXACT_SELF_BASELINE`: `wr=True, k=22.0, rat=0.435153, dw=0.9626%`).
4. **Zero-leakage, zero-token, zero-DTW, zero-hardcoded-layer audit:**
   - Static and line-by-line inspection confirms strictly zero token alignment, zero DTW, zero hardcoded layer caps/masks, zero text inspection in loss/ridge/stopping, zero `Half 1` entry into `build_iterative_passes` / `acquire_half0_natural_traces` / `J_nat`, and zero access to `reserved-40b` or no-fit cohorts.
5. **Pass 1 & Pass 2 backward compatibility:**
   - Confirmed `is_iterative = max_passes > 1 or per_correct_stock_anchor` routes Pass 1 and Pass 2 declarations identically to `build_pass`, and verified `objective_mode='differential'` (`cur_member_mean_T=None`, `per_correct_stock_anchor=False`) on `8a` cleanly (`wr=True, k=16.5, rat=0.60869, dw=0.4246%`).
6. **Observability (`TRACING.md` / `research-operations/1`), safety guards & verifiers:**
   - Simulated full multi-pass `Recorder` stream through `wp_trace_export.event_record`, `complete_tree`, and `trace_tags`: `61/61` valid event lines, `8/8` complete trees, exact `wp_folder`, `wp_organization = research-operations/1`, `wp_training_step`, `wp_reference_sha256`, `wp_model_sha256` present only on `pass.half0_natural` and `eval.fresh_generation` (never assumed on `pass.matrix`), and `SIGTERM -> KILLED` valid.
   - Silent-restart refusal checks `pass-1`, `observability/events.jsonl`, `build.jsonl`, `edit.json`, `result.json`, `model/*.{gguf,partial}`, and `baseline/index.json` (`io_influence_experiment.py:1313-1327`).
   - `test_io_influence_path.py`: **20/20 PASS** (`5.040s`).
   - `verify_round2.py`: **`round-2 verifier: no drift`** (exit 0).
   - `check_native_run`: **PASS**.
   - `wp_training.declared_script`: **PASS** (both relative and absolute 3-arg invocations `[python3, code/signal-trace/pipeline/weight_edit/io_influence_experiment.py, <abs_run_dir>]`).

---

## 4. Non-Blocking Observations & Scientific Notes (4-Paper Perspective)

1. **Diagnostic `ask_turn_rms` / `ask_gain` logging on Pass `p >= 2` (`io_influence_experiment.py:809, 820-821`):**
   - Currently logs `||step_scale * target.delta_turn||` and `step_scale * target.delta_gain` on every pass, whereas on Pass `p >= 2` the actual asked differential step in `make_problem` is `step_scale * (goal_diff - cur_diff)` (which shrinks as passes converge or reverses sign on overshoot). Updating these diagnostic fields to reflect `target_diff - cur_diff` makes `build.jsonl` and `live-progress.json` truthful on Pass `p >= 2`.
2. **`outputs` list in `declaration.json` (`declaration.json:158-170`) & `failures_only` on `best_pass >= 2` (`io_influence_experiment.py:1380`):**
   - `declaration.json` lists `pass-1` in `outputs` but omits `pass-2`..`pass-6`; list `pass-1`..`pass-6` explicitly while updating the declaration for the blocker fixes.
   - In `run_experiment:1380`, on `best_pass >= 2`, `pre_corr_drift_rms` measures start-of-pass local trust-region drift while `pre_corr_indiv_stock_drift_rms` measures cumulative individual correct drift vs Stock; consider flagging `pre_corr_indiv_stock_drift_rms > 0.02` alongside `pre_corr_drift_rms > 0.02`.
3. **Bundled changes relative to Pass 2 (scientific attribution note):**
   - Relative to Pass 2, `io-influence-path-iter1` introduces three simultaneous changes: (i) `eta = 0.2971` inside each pass, (ii) `per_correct_stock_anchor = True` (active on Pass 1 as well as Pass `p >= 2`), and (iii) multi-pass Half-0 regeneration with `J_nat` stopping. Because Pass 1 itself produces `pass-1/half0-jnat.json` before Pass 2 begins, the Pass-1 vs Pass-2+ trajectory remains directly visible, though note that Pass 1 vs completed `io-influence-path-pass2` combines `eta = 0.2971` with `per_correct_stock_anchor = True`.
4. **Paper 4 open scientific risk (retained honestly):**
   - Whole-answer mean pooling over `(T_k, L_k)` remains wording-coupled when regenerated answers change phrasing (`J_nat`'s `stay_cindiv` penalizes wording-induced turn shifts on correct answers even if the calculation stayed valid), and ordinary-text background statistics (Paper 1 Edit D / Paper 3 Rung D) are not yet included. Final fresh native generation on strictly unseen Half 1 remains the decisive test.

---

## 5. Concrete Checklist to Flip Verdict to YES

1. **Fix Blocker 1 (`io_influence_path.py:515-545, 641-646, 694-700, 812-816, 863-868`):** Zero `c_mean_perp` and `indiv_perp_wt` when `target.turn_excluded_embedding` is `True` (keeping radial log-gain anchors and local/prompt staying active, matching `evaluate_half0_j_nat`), and add a Pass `p >= 2` `0a` regression test in `test_io_influence_path.py`.
2. **Fix Blocker 2 (`io_influence_path.py:1040-1135`):** Track unrounded FP32 `plain` held-out loss and `rounding = abs(bf16 - fp32) / nothing` (Paper 3 §5.5 / `ladder.py:442`), walk past high-ridge / BF16 rounding-noise humps at `k = 0..6` instead of trapping at `k = 0.0` or walking backwards to `k = -8..-9`, verify `14a` drifted finds the `k ~ 16.0` (`ratio ~ 0.784`) basin, and add a regression test in `test_io_influence_path.py`.
3. **Fix Blocker 3 (`io_influence_experiment.py:196-252`):** Persist compact `half0-io-means.npz` (`~13 MB/pass`) + all `result.json`/`index.json`/`norms.npy` and unlink per-step `turns.npy`/`start.npy` under `pass-p/half0-traces/*/` immediately after `collect_io_for_members`, keeping peak 6-pass disk usage safely under `~55 GB` on the `141 GB`-free partition.
4. **Update `declaration.json`** with new SHA-256 digests (plus `pass-2`..`pass-6` in `outputs` and updated disk-cleanup note), re-run `test_io_influence_path.py` + `verify_round2.py` + `check_native_run`, and request the independent reviewer Round 2 delta sign-off.

---

## 6. Round 2 Delta Verification & Final Sign-Off — VERDICT: YES

### 6.1 Updated Round 2 SHA-256 Inventory (Independently Re-Computed)

| File | Round 2 Final SHA-256 | Declaration Binding |
|---|---|---|
| `code/signal-trace/pipeline/weight_edit/io_influence_path.py` | `9b22ca64a917818d19fa2297b3cdcde576cac28a724d63e70cfef1202e01ffb0` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py` | `30bd8a32a104a16470078958c4d753cd5c99200ba48cc2673ac7a0cad9b096bb` | **MATCH** (`implementation`, `observability.sources`, `program`) |
| `code/signal-trace/pipeline/weight_edit/test_io_influence_path.py` | `09062dd1dbf16e1dc8b405951464d53275b5e0ea4d1c3100f4f044c93da3519c` | **MATCH** (`implementation`) |
| `studies/04-round-2-overlap/runs/io-influence-path-iter1/declaration.json` *(pre-acceptance flip)* | `0a3e6dd2ecb514907f145ae6ff75c3a4d89de1da9200c0e593fad47fe5d5a145` | `12/12` `implementation`, `2/2` `observability.sources`, `1/1` `program`, `model_sha256` **MATCH** |

All 9 remaining `implementation` bindings (`ladder.py`, `a2.py`, `a2_pattern.py`, `sent_overlap.py`, `run_a_observation.py`, `export_stream_traces.py`, `run_declaration.py`, `paths.py`, `recorder.py`), `model_sha256`, and all four primary research papers are unchanged from Section 1 (`0` mismatches, zero sealed Paper 1 files modified).

### 6.2 Independent GPU 0 & CPU Verification of All Three Blocker Fixes

1. **Blocker 1 RESOLVED (`io_influence_path.py:521-555, 650-657, 707-714, 824-836, 878-890`):**
   - Verified `c_mean_perp = 0.0` and `c_indiv_perp = 0.0` whenever `target.turn_excluded_embedding` is `True`, guarded consistently across `make_problem`, `eval_fast`, `eval_detailed`, `downhill_direction`, `directional_curvature`, and `row_w_perp`, while keeping radial log-gain anchors (`c_mean_para`, `c_indiv_para`), start-of-pass local `corr_step_rows` trust region, and unchanged Stock `prompt_rows` active (matching Paper 3 §5.1 and `evaluate_half0_j_nat`).
   - **Real Half-0 GPU 0 check A (Pass 2 real `0a` pure turn wording shift, `||mean dT|| = 0.010742`, `indiv_T_rms = 0.029758`):** `written = False` (`no_change_held_out_not_improved`), `c_mean_perp = 0.0`, `c_indiv_perp = 0.0`, `loss_c_mean_perp = 0.00e+00`, `loss_c_indiv_perp = 0.00e+00`, `data_loss = 1.196e-08` (float32 baseline floor), `17` candidates in `2.21s`.
   - **Real Half-0 GPU 0 check B (Pass 2 real `0a` FULL turn + radial shift, `mean_dL = 0.000136`, `indiv_L_rms = 0.001749`, `before = 1.518410`):** `written = False` (`no_change_held_out_not_improved`), `k = -1.5`, `held_rat = 1.00009`, `plain_rat = 1.08573`, `dW/W = 0.0000%`, `hcos = -0.5127`, `prompt_drift = 0.000000`, `12` candidates in `5.46s` (eliminating Round 1's `>7 min` stall and `dW/W = 0.868%` layer-0 corruption).
   - **Float64 PyTorch `autograd` & pure-F64 Eq. 8 Gauss–Newton curvature parity at `0a` (`c_mean_perp = 0, c_indiv_perp = 0`):** `|eval_fast - eval_detailed| = 0.000e+00`, `grad_rel_err = 2.011e-04`, `curv_rel_err = 1.382e-08`.
   - Regression test `test_first_merge_excludes_turn_on_multipass_anchors`: **PASS**.

2. **Blocker 2 RESOLVED (`io_influence_path.py:1062-1196`):**
   - Verified `solve_matrix_bf16` computes unrounded FP32 `plain_total` / `plain_ratio` and `rounding = |held_total - plain_total| / denom` (Paper 3 §5.5 / `ladder.py:436, 442`), walks past high-ridge / BF16 rounding-noise humps at `k = 0..6`, only walks stronger (`k < 0`) when `k = 0` genuinely worsens beyond rounding in both BF16 & FP32, stops walking weaker inside a genuine below-1.0 basin when `r_next >= rec_cur['ratio'] and r_next > rec_best['ratio'] + max(rounding_next, rounding_best)`, and requires both `best['ratio'] < 1.0`, `best['plain_ratio'] < 1.0`, and `not best['unchanged']`.
   - **Real Half-0 GPU 0 check on drifted `14a` (`0.00975` arriving drift, `eta = 0.297071129707113`, run twice independently):** `written = True` (`accepted_bf16`), `k = 18.0`, `held_rat = 0.72231`, `plain_rat = 0.70482`, `rnd = 0.01749`, `dW/W = 0.4828%`, `hcos = +0.4073`, `3,510,866` BF16 values changed, `16` candidates, **`bit_exact = True`** across both GPU runs (`49.4s / 49.5s`) — completely eliminating Round 1's `k = 0.0` (`dW/W = 0.000006%`) trap.
   - **Pass 2 backward compatibility check on Stock `8a` (`step_scale = 1.0`, `objective_mode = 'differential'`, `per_correct_stock_anchor = False`):** `written = True`, `k = 19.0`, `held_rat = 0.60475`, `plain_rat = 0.65272`, `rnd = 0.04797`, `dW/W = 0.7799%`, `hcos = +0.4165`, `16` candidates (`33.3s`).
   - Regression test `test_ridge_search_walks_past_high_ridge_bf16_hump`: **PASS**.

3. **Blocker 3 RESOLVED (`io_influence_experiment.py:241-257`):**
   - Verified `acquire_half0_natural_traces` persists `out_traces_dir / 'half0-io-means.npz'` (`ids`, native `float64` `mean_T` `[30, 70, 1536]`, native `float64` `mean_L` `[30, 70]`, `int64` `steps` `[30]`) immediately after `collect_io_for_members`, then unlinks bulky per-step `turns.npy` and unused `start.npy` under `pass-p/half0-traces/<id>/` while retaining `result.json`, `index.json`, and `norms.npy`.
   - **Independently verified on real Pass 2 Half-0 `own-traces`:** `half0-io-means.npz` occupies **`25.83 MB/pass`** (`~155 MB` across 6 passes vs `57–84 GB` raw `turns.npy`, keeping peak 6-pass disk usage safely around `~52.5 GB` on the `141 GB`-free partition) and reproduces `evaluate_half0_j_nat` **bit-for-bit (`J_nat = 13.519510528011`, exact diff `0.0`)**. *(Note: native `float64` retention is `25.83 MB/pass` rather than the `~13 MB/pass` comment estimate for `float32`, which is strictly preferable because it guarantees zero rounding loss in `J_nat` at negligible disk cost.)*
   - Regression test `test_compact_half0_io_means_roundtrip_exact_j_nat`: **PASS**.

4. **Non-blocking polish verified:**
   - `build_iterative_passes` (`io_influence_experiment.py:825-826`) logs truthful Pass `p` `ask_turn_rms = ||full_p['ask_diff_T']||` and `ask_gain = full_p['ask_diff_L']`.
   - `run_experiment` (`io_influence_experiment.py:1400-1409`) reports `pre_corr_indiv_stock_drift_rms > 0.02` in `failures_only`.
   - `declaration.json` lists `pass-1`..`pass-6` in `outputs` and reflects all updated rules, repeating-pattern checks, and SHA-256 digests.

### 6.3 Final Verification Gate Summary

- `python3 -m unittest -v pipeline.weight_edit.test_io_influence_path`: **23/23 PASS** (`6.103s`, GPU 0)
- `python3 code/signal-trace/pipeline/research_guard/verify_round2.py`: **`round-2 verifier: no drift`** (exit 0)
- `check_native_run`: **PASS**
- `wp_training.declared_script` (relative & absolute 3-arg direct script invocation): **PASS** (`code/signal-trace/pipeline/weight_edit/io_influence_experiment.py`)

### 6.4 Final Sign-Off & Launch Requirement

- **VERDICT: YES** — Approved to set `whole_build_review.accepted = true` and `whole_build_review.sha256` to this report's final SHA-256 in `studies/04-round-2-overlap/runs/io-influence-path-iter1/declaration.json`, re-run `verify_round2.py`, and launch `io-influence-path-iter1` on GPU 0 using the 3-arg direct script command `[python3, code/signal-trace/pipeline/weight_edit/io_influence_experiment.py, <abs_run_dir>]` so `weight-patterns-tracking.service` (`wp_training.declared_script`) tracks the live process cleanly.

