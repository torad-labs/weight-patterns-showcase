# the independent reviewer Independent 4-Paper Whole-Build Review: `io-influence-path/4` (`io-influence-path-iter3`)

- **Date:** November 26, 2026 (CT)
- **Reviewer:** The independent reviewer Whole-Build Reviewer (`AGENTS.md` — "the independent reviewer reviews the whole build")
- **Scope:** End-to-end 4-paper mathematical, numerical, real-data GPU 0, multi-pass resume/ablation, observability, disk, and provenance audit of `io-influence-path/4` (`projected_local_cmean` + `j_nat_single_answer_variance = true`) across `io_influence_path.py`, `io_influence_experiment.py`, `test_io_influence_path.py`, and `studies/04-round-2-overlap/runs/io-influence-path-iter3/declaration.json`.
- **VERDICT: YES** — Approved to record this review at `records/retrospectives/2026-11-26-review-io-influence-path-iter3-review.md`, set `whole_build_review.accepted = true` + `whole_build_review.sha256` in `studies/04-round-2-overlap/runs/io-influence-path-iter3/declaration.json`, re-run `verify_round2.py`, and launch `io-influence-path-iter3` on GPU 0 via direct 3-arg script invocation `[python3, code/signal-trace/pipeline/weight_edit/io_influence_experiment.py, <abs_run_dir>]`.

---

## 1. Primary Documents & Independently Re-Computed SHA-256 Inventory

Verified directly against all four primary papers (`fixing-a-reasoning-mistake-by-editing-the-weights.pdf`, `how-the-trace-derived-edit-works.pdf`, `how-the-path-edit-works.pdf`, `Iterative_Learning_from_Computational_Traces.docx`), `STATE.md`, `journal/2026-11-07-*.md`, `journal/2026-11-16-loss-improvement-goal.md`, `ROUND-2.md`, `round-2-method.json`, `TRACING.md`, `io-influence-path-iter2/result.json`, and the complete `git diff fdac8119` across all modified files.

| File | Independently Re-Computed SHA-256 | Declaration Binding |
|---|---|---|
| `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf` | `a5761c87f7760d13cfe38d754fb8d0921460fc85f2a4b00ffd4bceb33d81e080` | Primary paper 1 |
| `reports/how-the-trace-derived-edit-works.pdf` | `10de7506371d4bc40f0c3dd255d450c60a949891513e5050e58870a9bda91410` | Primary paper 2 |
| `reports/how-the-path-edit-works.pdf` | `fced267c17a61c5da09fe9bb2b0fe4cabb618fbbd2a8542c4c64e38be76aacc2` | Primary paper 3 |
| `reports/Iterative_Learning_from_Computational_Traces.docx` | `71cc3dfcfbf386898f706c571ad5539ef2f20629e510abc5710b003d2eb07149` | Primary paper 4 |
| `code/signal-trace/pipeline/weight_edit/io_influence_path.py` | `7a8b7b1338e35e7840c882dd3915df75e2d4b18b4c54e7ef6ca1d432bb28d745` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py` | `a90f486417070ee693d8eb4e139dc864bafe49c1c5002d0383a64e386c26ff79` | **MATCH** (`implementation`, `observability.sources`, `program`) |
| `code/signal-trace/pipeline/weight_edit/test_io_influence_path.py` | `ff2fc4426c78e1646cd19cb52e561e3b4916470ee58d1ddca15be0597a01b709` | **MATCH** (`implementation`) |
| `models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf` | `6a737131362433969a148503c92ef28cf7cf80648ac8ec74af19413a331b575c` | **MATCH** (`model_sha256`) |
| `studies/04-round-2-overlap/runs/io-influence-path-iter1/model/io-influence-path-iter1.gguf` | `ecbcebac92c216afba39394423bf4e53dbbe5bdc1960962bed80a3a2073b9f4f` | **MATCH** (`rule.resume_model_sha256`) |
| `studies/04-round-2-overlap/runs/io-influence-path-iter1/baseline/index.json` | `ab08a73d71c38b7076e2412970385c04a5196eaa083ee3f779842404cd952282` | **MATCH** (`rule.resume_baseline_index_sha256`) |
| `studies/04-round-2-overlap/runs/io-influence-path-iter3/declaration.json` *(pre-acceptance flip)* | `343ee5a5360220d1afa7019c88ef4216e249c3a987fd69c474524adb17df6e43` | `12/12` `implementation`, `2/2` `observability.sources`, `1/1` `program`, `17/17` `inputs` **MATCH** |

Zero sealed Paper 1 files are modified (`git status --short --untracked-files=no`).

---

## 2. Independent Audit Findings Across All 4 Areas

### 2.1 `io-influence-path/4` (`multipass_mode = 'projected_local_cmean'`, `per_correct_stock_anchor = false`) — **PASS**
- **Algebra & exact properties (`io_influence_path.py:513-539`):**
  - `rem_all_T = (st_diff_all_T + target.delta_turn) - cur_diff_all_T` with `st_diff_all_T = T_w^{stock} - T_c^{stock}` and `delta_turn = sigma_T * (T_c^{stock} - T_w^{stock})`.
  - `frac_T = <rem_all_T, delta_turn> / ||delta_turn||^2`, `ask_diff_T = step_scale * frac_T * delta_turn`, `ask_diff_L = step_scale * rem_all_L` (zeroed when `sigma_turn == 0` / `sigma_gain == 0`), `target_diff = cur_diff + ask_diff`, `orig_T_c = cur_T_c`, `orig_L_c = cur_L_c`.
  - Verified mathematically & in unit tests: exact **Pass-1 identity** (`cur == stock` $\implies$ `frac_T == 1.0`, `ask_diff_T == eta * delta_turn`), exact **sideways invariance** to orthogonal hesitation/rewording vectors (`<v_perp, delta_turn> = 0`), **automatic pullback** when overshot (`frac_T < 0`), **zero token / DTW / wording / hardcoded-layer dependence**, and **exact `0a` raw token-embedding turn exclusion** (`w_perp = 0.0`, `c_mean_perp = 0.0`, `c_indiv_perp = 0.0`).
  - **2-fold CV integrity:** Computing the single scalar `frac_T` (and scalar `rem_all_L`) from full Half 0 matches the exact Half-0 scope already used for `target.delta_turn`, `target.delta_gain`, `C_T`, and `C_L` on Pass 1 and Pass 2, giving both CV folds the identical capability ask vector while fitting weights strictly on Fold `fi` and evaluating BF16 held-out loss strictly on unseen Fold `1 - fi`.
- **Empirical real-data Pass-1 → Pass-2 `frac_T` & `frac_L` check across ALL 70 matrices (`iter1/pass-1/half0-traces/half0-io-means.npz` vs `iter1/baseline/`):**
  - **69 active turn matrices:** `frac_T` in `[0.647, 1.480]` (`min = 0.647` at `17a`, `median = 1.025`, `p90 = 1.254`, `max = 1.480` at `1f`) $\implies$ **`max |eta * frac_T| = 0.440`** (strictly bounded and damped well below `1.0` at every matrix!).
  - **41 active gain matrices:** `frac_L` in `[0.272, 2.507]` (`median = 1.326`, `p90 = 2.069`, `max = 2.507` at `6f`) $\implies$ **`max |eta * frac_L| = 0.745`** (also strictly bounded below `1.0` at every matrix!).
- **Independent real-data GPU 0 checks on `iter1`'s actual Pass-1 BF16 weights (`ecbcebac92c2...`):**
  - **Float64 PyTorch `autograd` + pure-F64 Eq. 8 Gauss–Newton curvature parity on real Half-0 `14a` (`projected_local_cmean`):** `|eval_fast - eval_detailed| = 0.0`, `grad_rel_err = 1.149e-04`, **`curv_rel_err = 3.802e-08`**.
  - **Live `0a` solve with real Pass-1 wording shift:** `wr = False` (`no_change_held_out_not_improved`), `c_mean_perp = 0.0`, `before_loss = 9.939e-09`, `17` candidates (clean no-op, layer-0 weights untouched).
  - **Live `14a` solve (run twice independently for determinism):** `wr = True`, `k = 20.0`, **`held_rat = 0.40258`, `plain_rat = 0.37117`, `dW/W = 0.5872%`, `hcos = +0.5383`, `bit_exact = True`** (`100.2s` for two runs).
- **Multi-pass drift protection assessment:** Removing Stock-wording `c_mean`/`c_indiv` inside inner passes eliminates the empirically diagnosed Fold-0 single-answer rewording deadlock while keeping (i) per-pass correct-group orthogonality (`c_mean` at `1/C_{T,C}` + local `corr_step_rows` trust region), (ii) immutable Stock prompt pinning at every pass (`1/C_T, 1/C_L`), (iii) damped learning rate `eta = 0.297071`, and (iv) immutable Stock-anchored outer-loop `J_nat` with hard early stop at `stay >= 4.050020`. Whether that combination prevents cumulative multi-pass answer drift across Passes 2–6 without hurting unseen correct preservation is explicitly posed as a falsifiable hypothesis in `declaration.json:91` (`would_weaken_it`).

### 2.2 `j_nat_single_answer_variance = true` (`s_c^2 = n_c * C_c`) — **PASS**
- **Exact statistical unit (`io_influence_path.py:217-228, 273-280`):** `sTc2 = Tc0.var(0, ddof=1).sum(-1) = n_c * CTc` and `sLc2 = Lc0.var(0, ddof=1) = n_c * CLc` match the exact sample-size-invariant unit of single-answer displacement `||T_b - T_b^{stock}||^2`, while `stay_cmean` retains group-mean variance `(CTc, CLc)` so coherent group-level drift remains amplified `n_c = 15×`.
- **Independently recomputed across Stock & ALL historical runs (`ceiling = 4.050020`):**
  - **Stock:** `old = 4.050020 == new = 4.050020` (exact `0.0` invariance).
  - **Pass 1 (`lr = 1`):** `new J = 8.601`, **`stay = 6.097`** (`cmean 2.825 + cindiv 3.272`) $\implies$ **still blocked above `4.050` ceiling!**
  - **Pass 2 (`lr = 1`):** `new J = 7.400`, **`stay = 5.949`** (`cmean 3.655 + cindiv 2.294`) $\implies$ **still blocked above `4.050` ceiling!**
  - **Iter 1 Pass 1:** `new J = 6.523` (`diff = 5.974`, **`stay = 0.549`** = `cmean 0.281 + cindiv 0.268`) $\implies$ cleanly on-manifold, with `cmean` and `cindiv` balanced in matching statistical units.
  - **Iter 2 Passes 2–6:** Pass 2 `3.205 (stay 0.547)`, Pass 3 `3.394 (0.808)`, Pass 4 `3.028 (0.212)`, Pass 5 `2.438 (0.183)`, Pass 6 `4.106 (0.930)`.

### 2.3 Resume, Controlled Ablation Guard, Observability & Provenance — **PASS**
- **Independent read-only call to `exp._load_resumed_pass_state` against real `io-influence-path-iter1` (`io_influence_experiment.py:680-776`):**
  - Verifies `iter1` checkpoint SHA-256 (`ecbcebac92c2...`), baseline SHA-256 (`ab08a73d71c3...`), `half0-io-means.npz` first against `iter1`'s own `single_answer_variance = False` yardstick (`7.454063`), then recomputes Pass 1 on `iter3`'s yardstick (`6.523262`, `stay = 0.548864`, `recomputed_with_single_answer_variance = True`) so Passes `0..6` share one consistent yardstick.
  - Verified refusal when `allow_resume_objective_ablation = False` (`ValueError: per_correct_stock_anchor mismatch with resume_from_run`).
  - Verified all 16 `publish_live` matrix fields exist on resumed `iter1/pass-1/edit.json` (safe if Pass 1 remains best; `ask_proj_frac` is logged in `pass-p/edit.json` without breaking `publish_live`).
  - External `iter1` checkpoint and baseline remain strictly read-only (`_is_owned_pass_model`).
- **Observability (`wp_trace_export`):** Simulated `iter3` stream passes `event_record`, `complete_tree` (`3/3` complete trees), `wp_folder = io-influence-path-iter3`, and `wp_organization = research-operations/1`.
- **Zero leakage & guards:** Zero Half-1 entry into Passes 2–6 or `J_nat`; zero `reserved-40b`/no-fit access; zero guessed constants in `declaration.json`.

### 2.4 Tests & Verifier Gates — **PASS**
- `python3 -m unittest -v pipeline.weight_edit.test_io_influence_path`: **29/29 PASS** (`7.161s`, GPU 0)
- `python3 code/signal-trace/pipeline/research_guard/verify_round2.py`: **`round-2 verifier: no drift`** (exit 0)
- `check_native_run(run_dir, declaration.json)`: **PASS**
- `wp_training.declared_script` (relative & absolute 3-arg direct invocation): **PASS** (`code/signal-trace/pipeline/weight_edit/io_influence_experiment.py`)

---

## 3. Non-Blocking Caveats & Operational Notes

1. **Disk headroom (`84 GB` free on `/`, 96% used):** Safe to run solo (peak `~38–48 GB` in the worst-case triple-GGUF + `turns.npy` window when `best_model_path != cur_model`, leaving `~36–46 GB` headroom), provided no concurrent process writes tens of GB to `/`.
2. **Cosmetic note:** `declaration.json:12` / `io_influence_experiment.py:243` note `~13 MB/pass` for `half0-io-means.npz` (actual native float64 is `25.83 MB/pass`, `~100 MB/pass` including `norms.npy` — preferable for bit-exact `J_nat`).
3. **Diagnostic monitoring:** Watch `ask_proj_frac` and `ask_gain` across Passes 2–6 in `pass-p/edit.json` (especially active radial gain layers where Pass-2 `frac_L` reached up to `2.507` / `eta * frac_L = 0.745`) and the outer-loop Stock `stay_cmean` / `stay_cindiv` trajectory.

---

## 4. Final Verdict

- **VERDICT: YES** — Zero blockers. Ready to record this review, flip `whole_build_review.accepted = true` + `whole_build_review.sha256` in `studies/04-round-2-overlap/runs/io-influence-path-iter3/declaration.json`, re-run `verify_round2.py`, and launch `io-influence-path-iter3` on GPU 0.
