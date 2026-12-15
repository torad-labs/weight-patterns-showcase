# the independent reviewer Independent 4-Paper Whole-Build Review: `io-influence-path/2` (`io-influence-path-pass2`)

- **Date:** November 25, 2026 (CT)
- **Reviewer:** The independent reviewer Whole-Build Reviewer (`AGENTS.md` — "the independent reviewer reviews the whole build")
- **Scope:** End-to-end mathematical, algebraic, numerical, GPU determinism, observability, provenance, and 4-paper research-alignment audit of `io-influence-path/2` (`objective_mode='differential'`), its implementation (`io_influence_path.py`, `io_influence_experiment.py`, `test_io_influence_path.py`, and all composed dependencies), and prospective declaration `studies/04-round-2-overlap/runs/io-influence-path-pass2/declaration.json`.
- **Execution Verdict:** **YES** — **Zero blockers found.** Every equation, sign, variance weight, preconditioner term, CG solver path, BF16 rounding/write gate, provenance digest, and observability contract has been independently verified both analytically and empirically on real Half 0 GPU 0 data. Approved to set `whole_build_review.accepted = true` (binding this review record and its SHA-256) in `declaration.json` and launch `io-influence-path-pass2` via the exact 3-arg direct script invocation `[python, code/signal-trace/pipeline/weight_edit/io_influence_experiment.py, <abs_run_dir>]`.
- **Core Construction Soundness:** **SOUND** — Clean, strictly model-agnostic 1-variable ablation of Pass 1 (`objective_mode: 'independent' -> 'differential'`) obeying Marcos's November 25 reusability constraint (zero hardcoded layers, zero layer masks, zero token alignment, zero DTW, zero wording templates, zero tuned hyperparameters, zero Half 1 leakage).

---

## 1. Primary Documents Read Directly & Exact Re-Computed SHA-256 Inventory

I directly read **all four primary research papers** in full (including all equations, figures, tables, appendices, and limitations):
1. `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf` (13 pages; Eqs. for Edits A–D, Tables 1–4 & A1, Figs. 1–8)
2. `reports/how-the-trace-derived-edit-works.pdf` (12 pages; turn field $T = h'/|h'| - h/|h|$, fixed-origin target $D_f$, LSMR/adjoint, conditional probe vs natural answers, descent-sign flip analysis)
3. `reports/how-the-path-edit-works.pdf` (15 pages; Eqs. 1–8, gap/chance/shared-part $\sigma_{pk}$, exact post-merge operator $A_r$, preconditioned CG & Eq. 8 Gauss–Newton step size, held-out BF16 ridge search, path order, Section 8.2 unsuccessful attempts)
4. `reports/Iterative_Learning_from_Computational_Traces.docx` (complete extracted text; refreshed trajectories, preservation vs selectivity, whole-trace vs per-step targets, transfer & efficiency criteria)

I also directly read `STATE.md`, `studies/04-round-2-overlap/ROUND-2.md`, `studies/04-round-2-overlap/round-2-method.json`, `journal/2026-11-07-{clarifications,multitrace-purpose,round-two-restart}.md`, `journal/2026-11-15-computation-not-state-values.md`, `tools/box-image/TRACING.md`, `studies/04-round-2-overlap/runs/io-influence-path-pass1/{declaration.json,build.jsonl,result.json,fresh-evaluation.json}`, `records/retrospectives/2026-11-25-review-io-influence-path-review.md`, `tools/box-image/bin/{wp_training.py,wp_trace_export.py}`, `code/signal-trace/pipeline/observability/recorder.py`, `code/signal-trace/pipeline/weight_edit/ladder.py`, the complete git diff against Pass 1, and every line of `io_influence_path.py`, `io_influence_experiment.py`, `test_io_influence_path.py`, and `runs/io-influence-path-pass2/declaration.json`.

### Research Goal Audited Against (`STATE.md` & Marcos's Nov 25 Clarifications)
- **Hypothesis:** A capability leaves a recurring difference between the traces of correct and wrong answers, and editing the weights where that recurring difference lives repairs the capability reliably — repairing failing answers, leaving correct ones intact, and carrying to answers no fit used. The judge is the computational trace, not the token.
- **November 25 direction & reusability constraint:** Remove single-reference token alignment / DTW / wording templates and uniform global step sizes; use the 3rd paper's per-matrix path-order inverse chain (`how-the-path-edit-works.pdf`, Eqs. 4–8) on each matrix's complete Input→Output influence — directional turn $T_k = \hat{h}_{\text{out}} - \hat{h}_{\text{in}}$ (excluding `0a`'s token-embedding turn) and radial log-gain $L_k = \log(\|h_{\text{out}}\|/\|h_{\text{in}}\|)$. **Crucially:** zero hardcoded layers, layer masks, or dataset-specific overrides — every mechanism must derive mathematically from the computation and remain reusable across models, layers, and capabilities.

### Exact Re-Computed SHA-256 Inventory (Verified Against `declaration.json`)

| File | Re-Computed SHA-256 | Declaration Binding |
|---|---|---|
| `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf` | `a5761c87f7760d13cfe38d754fb8d0921460fc85f2a4b00ffd4bceb33d81e080` | Primary paper 1 |
| `reports/how-the-trace-derived-edit-works.pdf` | `10de7506371d4bc40f0c3dd255d450c60a949891513e5050e58870a9bda91410` | Primary paper 2 |
| `reports/how-the-path-edit-works.pdf` | `fced267c17a61c5da09fe9bb2b0fe4cabb618fbbd2a8542c4c64e38be76aacc2` | Primary paper 3 |
| `reports/Iterative_Learning_from_Computational_Traces.docx` | `71cc3dfcfbf386898f706c571ad5539ef2f20629e510abc5710b003d2eb07149` | Primary paper 4 |
| `code/signal-trace/pipeline/weight_edit/io_influence_path.py` | `67cb9a1d2076b1bffcf8e2b40974283c2a07ee20b0dcd6c7e4aa400771b1d0f5` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py` | `07f8931e1c19815318485f70ea3d6ec6ac93ea0739a6d04334825f2181570fc9` | **MATCH** (`implementation`, `observability.sources`, `program`) |
| `code/signal-trace/pipeline/weight_edit/test_io_influence_path.py` | `e85228db2fc11c2c64632735fcb73332e7b161fbd49f53640ba4759de05208b4` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/weight_edit/ladder.py` | `99a28aebceca2191fb25f93dd403dbbb0368a85f101c056321fc8a9cd187079e` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/weight_edit/a2.py` | `6a0f398eceb0224de8075f179c6818c0614b36863a9a1dd54c7282283417798e` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/weight_edit/a2_pattern.py` | `39b9c11fd9161029c481557cb206e70aa16c8d15de865febd205139bd1336e6a` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/overlap/sent_overlap.py` | `b4b315e5bcdcf53b3f1b4f07c58c943ebf8fcaa425068ed3630f265ded2b0995` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/acquisition/run_a_observation.py` | `33990f82d6f22a10bde5f3cd7c8122fb33da606532353ac8ad7d45782ef463be` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/acquisition/export_stream_traces.py` | `c0ec25ce2c21b6f2f6f48b208002fef5de54cb14184423bfee51bde9a012a75b` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/native_records/run_declaration.py` | `0ace65e3f78322a5a52aa21ce515fe2624f4e6d30156934ea51315a8db2a6ffa` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/paths.py` | `abf20ca239dbbdddfc19cc01f71a41c3848ab60c6d5a4d48682b691e26aec80d` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/observability/recorder.py` | `a332e2596a7e31df8f595e20b26981b3df7c4c9ea4fa70cb761a5bbf26207f64` | **MATCH** (`implementation`, `observability.sources`) |
| `studies/04-round-2-overlap/runs/io-influence-path-pass2/declaration.json` (pre-acceptance) | `f92bb9a9ca9bb975d192b249a1ec7a46935187d978f3ce46fe4536f3293c2d3e` | `whole_build_review.accepted = false` |

**Digest check summary:** `12/12` `implementation` bindings, `2/2` `observability.sources` bindings, `1/1` `program` binding, and `model_sha256` (`6a737131362433969a148503c92ef28cf7cf80648ac8ec74af19413a331b575c`) match with **0 mismatches**.

---

## 2. Blockers

**None (0 blockers).**

---

## 3. Verified Components (Algebraic, Numerical, GPU 0 & Provenance Audit)

### 3.1 Exact Algebraic Derivation of `objective_mode='differential'` (`io_influence_path.py`)
1. **Objective (`eval_fast:456-482`, `eval_detailed:504-552`):**
   - Let $W_{\text{rows}}$, $C_{\text{rows}}$, $P_{\text{rows}}$ be the strictly disjoint partitions of wrong answer steps, correct answer steps, and prompt positions. `_equal_answer_row_weights` assigns $w_r = 1 / (n_W L_a)$ and $c_r = 1 / (n_C L_b)$ in float64, so $\sum_{r \in W} w_r = 1$ and $\sum_{r \in C} c_r = 1$ with equal per-answer weight regardless of token length.
   - Live differential residuals $r_T = (\bar{T}_W(W) - \bar{T}_C(W)) - t_{\text{diff}, T}$ and $r_L = (\bar{L}_W(W) - \bar{L}_C(W)) - t_{\text{diff}, L}$ use `target_diff_T = (orig_T_w - orig_T_c) + step_scale * target.delta_turn` (identical for `L`).
   - **Exactness at Stock:** Because `target.delta_turn = sigma_T * (c_bar_T - w_bar_T)`, at Stock $(x^0, h^0, W^0)$ we have $\bar{T}_W - \bar{T}_C = \bar{T}_W^0 - \bar{T}_C^0$ on both full Half 0 and each internal CV fold, so $r_T|_{\text{Stock}} = -\alpha \sigma_T (\bar{T}_C^0 - \bar{T}_W^0)$ — reducing $\|r_T\|^2$ moves $\bar{T}_W - \bar{T}_C$ by $+\alpha \Delta_T$ (toward correct).
   - **Exactness on downstream drifted $(x_k, h_k)$:** `_differential_group_means` computes live current-stream I/O transforms $T_r(W_k) = d_r(W_k) - \hat{h}_r$ and $L_r(W_k) = \log\|m_r(W_k)\| - \log\|h_r\|$ while `orig_T_w`, `orig_T_c`, `orig_L_w`, `orig_L_c`, and `stay_{d,l}_target = (h_unit + orig_t, h_log + orig_l)` remain anchored to the fixed Stock same-mode baseline. Targets never drift with upstream edits.
   - **Exactness of sampling variances (`compute_stock_target:212-227`):** $C_{T,C} = s_{T,C}^2 / n_c$, $C_{T,W} = s_{T,W}^2 / n_w$, $C_T = C_{T,C} + C_{T,W}$ (and identical scalar formula for $L$), matching Paper 3 Eq. 2 identically.
   - `eval_fast(..., ridge=0.0)` and `eval_detailed(...)['data_loss']` agree bit-for-bit, and `solve_matrix_bf16:858-861` includes `loss_c_mean_perp + loss_c_mean_para` in `held_s_total` so `held_total = held_w_perp + held_w_para + held_s_total` identically.

2. **Exact Gradient (`downhill_direction:592-623`) and Eq. 8 Curvature (`directional_curvature:643-670`):**
   - Verified every sign by hand: since $\delta r_T = \sum_W w_r \delta d_r - \sum_C c_r \delta d_r$ and $\delta r_{cT} = \sum_C c_r \delta d_r$, $-\frac{1}{2} \partial L / \partial d_r$ assigns:
     - on $W_{\text{rows}}$: $-w_\perp w_r r_T$ (radial: $-w_\parallel w_r r_L$),
     - on $C_{\text{rows}}$: $+w_\perp c_r r_T - c_\perp c_r r_{cT} - \frac{s_\perp}{|C|}(d_r - d_{\text{stay},r})$ (radial: $+w_\parallel c_r r_L - c_\parallel c_r r_{cL} - \frac{s_\parallel}{|C|}(\ell_r - \ell_{\text{stay},r})$),
     - on $P_{\text{rows}}$: $-\frac{s_\perp}{|P|}(d_r - d_{\text{stay},r})$ (radial: $-\frac{s_\parallel}{|P|}(\ell_r - \ell_{\text{stay},r})$).
   - **Independent exact float64 PyTorch `autograd` verification** across all `3,145,728` matrix entries on real Half 0 GPU 0 data (TF32 off):
     - `8a` (Stock): full-matrix relative error `1.548e-05` (pure IEEE float32 rounding across 19,751 rows).
     - `14a` (drifted arriving stream `h_cur` with `5%` RMS perturbation): full-matrix relative error `1.529e-05`.
   - `directional_curvature` computes the exact positive-definite Gauss–Newton Eq. 8 quadratic form $Q(S)$ matching `eval_fast`'s six residual terms plus `ridge * ||S||^2`.

3. **Exact 70-Matrix Variance Profile on Real Half 0 Stock Baseline (`runs/io-influence-path-pass1/baseline`):**
   - Stay-only Stock matrices (`sigma_turn == sigma_gain == 0`): `['0a']` only.
   - $C_{T,C} / C_T$: `min = 0.2255` (`30a`), `median = 0.3486`, `max = 0.4270` (`29a`) — well-conditioned across all 70 matrices ($C_T / C_{T,C} \in [2.34\times, 4.43\times]$, median $2.87\times$).
   - $C_{L,C} / C_L$: `min = 0.0670` (`34f`), `median = 0.2304`, `max = 0.6074` (`30a`).
   - $C_{T,C} / C_{L,C}$: `min = 1.95×`, `median = 122.98×`, `max = 1468.25×` (`2a`, where $C_T / C_L = 1024.2\times$).

4. **Independent Read-Only GPU 0 Real-Data Benchmark, Preconditioner Stress Test & Bit-Exact Determinism (Half 0 → Strictly Unseen Half 1 `input-overlap`, TF32 off):**

| Matrix & Mode | `written` | `ridge_exp` | `held_ratio` | `dW/W` | `hcos` | CG (`st/r`, `gr`) | Unseen `uW_along` | Unseen `uC_along` | Unseen `uC_drift` | Unseen `uC_mean` | Unseen `uP_drift` | Wall Time |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `0a` `[diff]` (Stock) | `0` | `0.0` | `7.4216` | `0.000%` | `+0.000` | `0st/0r`, `0.00000` | `+0.000` | `+0.000` | `0.00000` | `0.00000` | `0.00000` | `3.5s` |
| `2a` `[diff]` (`1468×` ratio) | `1` | `11.0` | `0.8167` | `0.035%` | `+0.498` | `24st/1r`, `0.01391`* | `-0.001` | `-0.002` | `0.00025` | `0.00013` | `0.00026` | `8.2–8.8s` |
| `5a` `[diff]` | `1` | `12.0` | `0.8173` | `0.120%` | `+0.491` | `22st/0r`, `0.01890`* | `+0.025` | `+0.017` | `0.00019` | `0.00011` | `0.00018` | `8.9s` |
| `5a` `[inde]` (Pass 1) | `1` | `23.0` | `0.1894` | `4.557%` | `+0.478` | `220st/0r`, `0.00007` | `+0.569` | `+0.124` | `0.00135` | `0.00068` | `0.00024` | `26.6s` |
| `8a` `[diff]` | `1` | `19.0` | `0.6048` | `0.780%` | `+0.416` | `178st/0r`, `0.00224` | `+0.387` | `+0.082` | `0.00382` | `0.00129` | `0.00116` | `33.6–33.7s` |
| `8a` `[inde]` (Pass 1) | `1` | `23.0` | `0.1319` | `2.204%` | `+0.535` | `284st/0r`, `0.00005` | `+0.562` | `+0.146` | `0.00427` | `0.00223` | `0.00093` | `33.7s` |
| `14a` `[diff]` (Stock) | `1` | `19.5` | `0.3887` | `2.033%` | `+0.551` | `382st/1r`, `0.00081` | `+0.678` | `+0.078` | `0.01633` | `0.00524` | `0.00235` | `140.6s` |
| `14a` `[inde]` (Pass 1) | `1` | `19.5` | `0.0894` | `2.752%` | `+0.701` | `310st/2r`, `0.00016` | `+0.681` | `+0.110` | `0.01585` | `0.00816` | `0.00241` | `153.7s` |
| `14a` `[diff]` (`drift_h=0.05`) | `1` | `16.5` | `0.7622` | `1.265%` | `+0.422` | `68st/2r`, `0.00022` | `+0.561` | `+0.080` | `0.01601` | `0.00550` | `0.00598` | `40.0s` |

*\*At `2a` (`k=11.0`, `left=2.4385`), inspecting the stopping step directly confirmed remaining quadratic drop along the exact preconditioned gradient is `2.67e-6` (`11.2` float32 ULPs, `~1e-6` relative objective error), well below BF16 weight rounding resolution (`~4e-3`).*

- **Back-to-back bit-exact GPU 0 determinism:** `torch.equal(realized_1, realized_2) == True` (`0` bit differences) on both `2a [diff]` (`1468×` radial/turn variance ratio) and `8a [diff]`.
- **Pass 1 backward compatibility:** `8a [inde]` reproduced the Pass 1 Round-2 independent review baseline bit-for-bit (`k=23.0, rat=0.1319, dw=2.204%, hcos=+0.535, cg=284st/0r, gr=0.00005, loss=7.643->0.066`).
- **12288-wide (`34f`-sized) VRAM & CG convergence check (`N=19,751, d_in=12,288, d_out=1,536, C_Lc/C_L=0.067`):** `45` CG steps, `1` restart, `gr=0.00006`, `9.5s`, well inside RTX 5080 `16.3 GB` VRAM.

### 3.2 Reusability, Isolation, Provenance & Observability Checks
- **Zero hardcoded layers / layer masks / dataset overrides:** Confirmed across all lines of `io_influence_path.py` and `io_influence_experiment.py` (`position == 0` token-embedding turn exclusion is architectural and inherited unchanged from Pass 1 and `state-overlap/declaration.json`).
- **Zero token alignment, zero DTW, zero wording templates, zero Half 1 leakage:** Confirmed line-by-line; `reserved-40b` and no-fit panels are never referenced or opened.
- **Zero sealed Paper 1 files modified:** `git status --short --untracked-files=no` shows only `io_influence_{path,experiment}.py`, `test_io_influence_path.py`, `ROUND-2.md`, and the two unrelated visualization files (`records/development/2026-11-24-trace-overlap-visuals/{build_layer_delta_viewer.py,layer-delta-viewer.html}`).
- **Unit & regression tests (`test_io_influence_path.py` with `torch`, `numpy`, `mlflow-skinny==3.18.0` on GPU 0):** **15/15 PASS** (`4.210s`), including all 5 new `'differential'` tests (exact FD gradient & curvature, non-separable zero-gradient/no-op proof vs Pass 1, `1/C_{T,C}` reverse-push suppression, `1000×` ratio convergence & determinism, end-to-end 2-fold BF16 CV) plus `wp_trace_export` tag checks.
- **Verifier & live process checks:**
  - `python3 code/signal-trace/pipeline/research_guard/verify_round2.py`: **`round-2 verifier: no drift`** (exit 0).
  - `check_native_run`: **PASS** (`operation = io-influence-path-pass`, `objective_mode = differential`).
  - `wp_training.declared_script`: **PASS** on both relative and absolute 3-arg invocations `[python3, code/signal-trace/pipeline/weight_edit/io_influence_experiment.py, <abs_run_dir>]`.

---

## 4. Non-Blocking Observations & Scientific Risks (4-Paper Perspective)

1. **Bounded (not zero) backward pull on correct-only post-split features:**
   - While `objective_mode='differential'` analytically eliminates the common-mode stay-penalty cheat ($\nabla|_{\Delta W=0} = 0$ whenever $x_W = x_C$), a feature present *only* on correct answers (absent on wrong answers and prompts — e.g. tokens generated after the descent split on correct paths) still receives a first-order backward pull $-w_\perp c_r \Delta_T$ from the differential term.
   - Analytically, the variance-scaled correct-mean anchor (`1/C_{T,C}`) plus un-diluted correct-step staying (`1/C_T`) caps any pure correct-only backward push to $-\frac{1}{2 + C_T / C_{T,C}} \Delta_T$. Across all 70 Half 0 matrices ($C_T / C_{T,C} \in [2.34, 4.43]$), this worst-case cap is `15.5%–23.0%` (median `20.5%`, vs `62.9%` unanchored). On real unseen Half 1 Stock rows (`2a, 5a, 8a, 14a`), **no material backward push** occurred (`uC_along` stayed `+0.017` to `+0.082`, with `uW_along` selectivity rising to `4.72×` at `8a` and `8.69×` at `14a`). Still, monitor `post_corr_mean_drift_rms` and unseen `corr_mean_drift_rms` across mid/late layers in Pass 2.
2. **Tight radial correct-mean anchor on late FFN layers (`C_{L,C} / C_L = 0.067` at `34f`):**
   - Because `L_C` is much tighter than `L_W` at several layers (`5a: 0.074`, `12f: 0.081`, `34f: 0.067`), `c_mean_para = 1/C_{L,C}` is up to `14.9×` stronger than `w_para = 1/C_L`. This is strictly parameter-free (exact Eq. 2 variance decomposition) and numerically stable, though it may make radial log-gain edits noticeably conservative at late FFN layers; watch `held_gain_closed_pct` and `post_loss_c_mean_para` in `build.jsonl`.
3. **Preconditioner cross-row approximation in `build_preconditioner`:**
   - `row_w_perp` / `row_w_para` (`io_influence_path.py:372-383`) approximate the pooled differential and correct-mean Hessians with per-row diagonal Gram weights (`w_perp * w_row_wt`, `(w_perp + c_mean_perp) * c_row_wt`), dropping off-diagonal cross-row terms (including the $-2\langle d_{TW}, d_{TC}\rangle$ cross term), matching how Pass 1 preconditioned its pooled wrong-answer term. Because `build_preconditioner` only preconditions CG and never alters `eval_fast`, `downhill_direction`, or `directional_curvature`, the converged optimum is exact; empirical CG step counts remain healthy (`22–382` steps, `0–2` restarts, actually slightly faster than Pass 1 on `14a`).
4. **Increased total staying weight (`1/|C| + 1/|P|` + `1/C_{T,C}`) & `build.jsonl` metric semantics:**
   - Separating correct steps (`1/|C|`) and prompts (`1/|P|`) doubles total per-row staying weight (`1.71×` on correct steps, `2.42×` on prompts relative to Pass 1's pooled `1/(|C|+|P|)`), alongside the new `1/C_{T,C}` correct-mean anchor.
   - Note when comparing `build.jsonl` across Pass 1 and Pass 2: `wrong_turn_rem_rms` and `held_turn_closed_pct` refer to per-wrong-answer residual in Pass 1 (`independent`) vs live group-differential residual in Pass 2 (`differential`), and `corr_mean_turn_drift_rms` uses equal-answer weighting in `'differential'` (`io_influence_path.py:549`) vs equal-row weighting in `'independent'` (`:586`). Crucially, `summarize_fresh_io_traces` (fresh-generation evaluation on Half 0 and strictly unseen Half 1) is **100% identical** across Pass 1 and Pass 2, so all fresh-evaluation comparisons are strictly apples-to-apples.
5. **Persistent 4-Paper open scientific hypotheses tested by Pass 2 (not eliminated a priori):**
   - Pass 2 intentionally remains a single-pass original-text (`passed()`) sequential path edit over whole-answer mean `(T_k, L_k)` with no ordinary-text background statistics (Paper 1 Edit D / Paper 3 Rung D) and no refreshed-trajectory outer loop (Paper 4), so it cleanly isolates the objective-symmetry ablation against Pass 1. Fresh native greedy free generation on strictly unseen Half 1 remains the decisive test.
6. **Minor operational notes:**
   - At `0a`, float32-vs-float64 baseline round-trip leaves `nothing ~ 1e-12 > 0`, so CV runs briefly (`~3.5–20s`) before cleanly rejecting (`written = False`, `held_total_ratio = 7.42 > 1.0`). Zero numerical impact.
   - `edit.json` records `format = 'io-influence-path/2'` and `objective_mode = 'differential'`, while `result.json` retains `format = 'io-influence-path-result/1'` and logs `objective_mode=differential` in `what_this_changes` (preserving schema compatibility).
   - **Launch invocation:** Launch via the exact 3-arg direct script command `[python, code/signal-trace/pipeline/weight_edit/io_influence_experiment.py, <abs_run_dir>]` (using `WP_IO_LIVE_MIRROR` in the environment if live mirroring is wanted, NOT `--live-mirror` on argv) so `wp_training.declared_script` (`len(args) == 3`) tracks the live process cleanly in `weight-patterns-tracking.service`.

---

## 5. Final Verdict

**Execution Verdict: YES**

All mathematical, algebraic, numerical, GPU 0 determinism, reusability, provenance, and observability checks pass with **0 blockers**. Approved to flip `whole_build_review.accepted = true` (recording this review path and its SHA-256) in `studies/04-round-2-overlap/runs/io-influence-path-pass2/declaration.json` and execute `io-influence-path-pass2`.
