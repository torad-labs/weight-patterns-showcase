# Audit of Token, Output, and Label Dependence in Clean-60 Multipass (`io-influence-path/7`)

- **Date:** November 28, 2026 (CT)
- **Scope:** Read-only code + CPU empirical audit (`CUDA_VISIBLE_DEVICES=""`) of `io-influence-path/7` (`studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass`) and comparison against `io-influence-path/6` (`studies/04-round-2-overlap/runs/io-influence-path-localized`), without pausing or modifying the running GPU-0 experiment.
- **Verdict:** **No — the current Clean-60 multipass method is NOT clean of output-token conditioning.** Holding tokens fixed across passes eliminates *pass-to-pass* free-generation word chasing (`0a == 0.0` proves the weights caused the move), **but it does NOT remove output-token conditioning from the localized steps, donor targets, local gradient, or `J_loc` pass selection.** Empirically, **`95.7%` of Pass-1 high-move steps (`94.9%` of excess movement energy) occur strictly AFTER the wrong `-` sign has already entered the teacher-forced KV cache**, and single-step (and even 5-block causal-prefix) linear `0a` subtraction fails to remove the resulting nonlinear KV-cache echo.

---

## 1. What IS Clean vs. What Is NOT Clean (Code-Verified)

### What IS clean
1. **No next-token cross-entropy, logits, unembedding head, or text-string alignment in the solver:**
   - The observable (`io_influence_path.py:67-96`) is strictly the nonlinear `MergeIO` turn `T_r(W_k)` and log-gain `L_r(W_k)`, differentiated analytically through RMSNorm + unit-sphere normalization.
   - Zero vocabulary decoding, DTW, or answer-text scoring enters `localize_cohort_steps`, `make_problem`, `solve_matrix_bf16`, or `evaluate_localized_half0_objective_matrix`.
2. **Exact pass-to-pass weight-effect isolation (`0a == 0.0`):**
   - Because `ladder.passed` (`ladder.py:141-143`) replays the exact same frozen Stock token sequences across passes `p = 0..6` and `0a` carries exact `0.0` weights (`no_change_zero_ask`), `max_abs_diff(0a) == 0.0` on Pass 1 (`pass-1/half0-jloc.json`). Pass-to-pass movement `T^{(p)} - T^{(0)}` is 100% caused by the edited weights (not changed tokens).
3. **Strict fold and Half-1 isolation:**
   - `loc_f0` and `loc_f1` are fit strictly inside Fold 0 and Fold 1 (`io_influence_experiment.py:1744-1750`); Half 1 and `reserved-40b` are never read during fitting or pass selection.

### What is NOT clean
1. **Teacher-forced output-token conditioning in trace acquisition (`ladder.py:141-143`):**
   - `passed()` feeds `tokens = m['tokens'] + m['recorded'][:-1]` into `observe-stream ... conditional`. At every answer step `s`, internal states `(x_s, h_s, T_s, L_s)` are conditioned on the recorded Stock output prefix `recorded[0..s-1]`.
   - Once a wrong answer `W` emits its first wrong token (e.g., `-` in `E_i - mgh`, or `"Potential Energy gained"`), every step `s > t_wrong` has that wrong output token inside its KV cache, while every matched `C` donor has `+` and the post-addition energy in its KV cache.
   - As the independent reviewer noted on Nov 27 (`records/retrospectives/2026-11-27-independent-identical-tokens-review.md:5-6`): *"Holding the tokens fixed makes the move the weights' doing. It does not make the direction a computation direction."*
2. **Single-step `0a` subtraction (`io_influence_path.py:268-302, 374`) FAILS — and actually selects FOR post-wrong KV-cache echo:**
   - `localize_cohort_steps` relies on (a) linear ridge projection out of **single-step** `0a(s)` and (b) `z_emerge(s) = z_stack(s) - max(0, z_0a(s))`.
   - **Failure A (Memoryless `0a(s)` misses KV-cache history):** On neutral post-subtraction tokens (`= 88 \text{ J}`, `= 41 \text{ J}`, `Verdict = NO`), the current and previous token match `C` donors (`same_prev_tok = 68.0%`, `same_cur_tok = 67.7%` across all `266` active steps), so `z_0a(s) ≈ 0`. Meanwhile deep attention layers `20a, 21a, 22a, 26a` (the #1, #2, #3, #6 Welch `SNR²` merges in `clean-60-v2-emergent-diagnostic.json`) attend back into the KV cache, read the already-emitted `-` and smaller post-subtraction numbers, and spike `z_stack(s)` (`4×` louder than at the pre-choice decision step!).
   - **Failure B (Unaligned whole-trace `min_{s in c}` hides `-` even at `delta = +1`):** Because every `C` trace ALSO contains `"-"` later in Step 3 (rough-section friction `E_1 - 23 J`), searching `min_{s in c} d2_0a(r, s)` over the entire trace matches Step 2's wrong `"-"` to Step 3's valid `"-"` (`0/15` wrong traces triggered `z_0a > tau_0a` within `±5` steps of `t_wrong + 1`!).
   - **Failure C (Nonlinear token leakage):** Even at `delta = +1` (the step reading `-` vs `+` directly into `0a`, where `0a G/C = 1180.6`), neither single-step linear `0a` orthogonalization nor a 5-block causal-prefix `0a` regression (`[t, t-1, t-2, win8, prefix_mean]`, 640 PCs) removes the deep-layer spike (`17f` stays `6.8`, `20f` stays `6.3`; at `delta = +2` `0a` drops to `1.2` while `17f = 5.1`, `16a = 5.0`).
3. **Disconnected 2-step donor matching (`io_influence_path.py:290-295, 369`):**
   - `arg_raw` matches donors using raw un-orthogonalized turns over only a 2-step local window `W_2` (`_apply_causal_w2_window`) with zero global causal trajectory continuity or prefix-agreement check.
4. **Correctness labels shape EVERY downstream component — not just the initial partition (`io_influence_path.py:309-388, 1187-1299`):**
   - Labels (`C` vs `W`) drive (i) per-merge Welch `SNR²` weights `w_k` (locking onto post-branch KV-cache attention `20a/21a/22a`), (ii) active step selection `gamma(r)` exclusively on `W` traces, (iii) raw un-orthogonalized `C`-donor targets `T_donors[r] - orig_t[r]` (NOT `0a`-orthogonalized!), and (iv) `J_loc_total` pass selection (`io_influence_experiment.py:2094-2167`) on those same frozen post-wrong prefixes.
   - As a result, the gradient trains `W_k` to map **post-wrong prefixes** (`... - 100 J = 60 J`) toward **post-right states** (`... + 140 J = 364 J`), and multi-pass `J_loc` rewards closing state distance on prefixes the edited model should not visit during repaired free generation (Paper 4 caution).

---

## 2. Empirical Evidence on Actual Traces (CPU-Only, Read-Only)

### A. Where `Clean-60-v2` Pass 1 (and Old Cohort 60 `localized`) Actually Put Their Edits
Across all 15 Half-0 wrong traces (15/15 exact KE `-` sign located; `11` clean-prefix `W` with zero `"Potential Energy gained"` phrase before `-`, `4` with `"Potential Energy gained"` before `-`), bucketing Pass-1 realized L14–34 turn movement (`threshold = C p99 = 0.00966` for Clean-60-v2; `0.06114` for Old Cohort 60):

| Causal Stage (relative to first wrong token & KE `-` sign) | Clean-60-v2 Pass 1: Steps | Clean-60-v2: High-Move (`> C p99`) | Clean-60-v2: Excess Move Energy % | Old Cohort 60 `localized`: High-Move | Old Cohort 60: Excess Energy % |
|---|---:|---:|---:|---:|---:|
| `B0_PRE_S2` (Step 1 Initial KE) | 1,382 | 4 (`1.4%`) | `2.1%` | 2 (`0.5%`) | `1.1%` |
| `B1_S2_PRE_WRONG` (Step 2 prose before any wrong phrase/sign) | 702 | 5 (`1.8%`) | `1.8%` | 0 (`0.0%`) | `0.1%` |
| **`B2_AT_FIRST_WRONG` (`s == t_first_wrong`, ZERO wrong token in KV)** | **15** | **1 (`0.4%`)** | **`0.2%`** | **0 (`0.0%`)** | **`0.0%`** |
| `B3_WORD_TO_MINUS` (between `"PE gained"` and `-`) | 267 | 2 (`0.7%`) | `1.0%` | 9 (`2.1%`) | `3.5%` |
| **`B4_POST_MINUS_S2` (Step 2 AFTER `-` is in KV cache)** | **887** | **151 (`54.3%`)** | **`58.3%`** | **309 (`70.7%`)** | **`52.2%`** |
| **`B5_POST_S3_PLUS` (Steps 3–5 & Verdict, 100–400 tokens AFTER `-`)** | **4,349** | **115 (`41.4%`)** | **`36.6%`** | **117 (`26.8%`)** | **`43.1%`** |

- On **15 / 15** Clean-60-v2 Half-0 wrong traces, `localize_cohort_steps`'s `PEAK_ACT` (`gamma` peak) lands strictly AFTER `-` on neutral post-subtraction formatting/value tokens (`= 88 \text{ J}`, `= 71 \text{ J}`, `= 60 \text{ J}`, `= 41 \text{ J}`, `= 336 \text{ J}`, `Verdict = NO` at step `554–555`), with `68.0%` identical previous token and `67.7%` identical current token to matched `C` donors.
- **Total strictly post-`-` (`B4 + B5`):** **`95.7%` of high-move steps / `94.9%` of excess move energy** in Clean-60-v2 Pass 1 (and **`97.5%` / `95.3%`** in Old Cohort 60 `io-influence-path-localized`).

### B. True Pre-Choice Computation Exists at `AT_SIGN` (`delta = 0`) — and Is Nearly Orthogonal (`~75°–86°`) to `POST_MINUS_S2`!
Restricting strictly to the **11 clean-prefix `W` traces** (zero `"Potential Energy gained"` before `-`) vs all **15 `C` traces** in Clean-60-v2 Half 0:

| Matrix | `AT_SIGN` G/C (ZERO `-` in KV) | `POST_MINUS_S2` G/C (`-` in KV) | `cos(gap_AT_SIGN, gap_POST2)` | Clean-60-v2 Pass-1 `Edit -> AT_SIGN` | Clean-60-v2 Pass-1 `Edit -> POST2` | Old Cohort 60 `localized` `Edit -> AT_SIGN` (`cos`) |
|---|---:|---:|---:|---:|---:|---:|
| `0a` | `2.26` | `4.00` | `+0.005` | `+0.000` | `+0.000` | `+0.000` (`-0.116`) |
| `14f` | `2.09` | `4.10` | `+0.126` | `+0.001` | `+0.013` | `+0.069` (`+0.318`) |
| `16a` | `2.91` | `5.66` | `+0.160` | `+0.003` | `+0.016` | `+0.095` (`+0.385`) |
| `17f` | `3.51` | `5.26` | `+0.078` | **`-0.002`** | `+0.014` | `+0.124` (`+0.265`) |
| `20a` | `2.12` | `6.98` | `+0.198` | `+0.003` | `+0.013` | `+0.048` (`+0.202`) |
| `20f` | `3.40` | `5.77` | `+0.210` | `+0.005` | `+0.022` | `+0.089` (`+0.260`) |
| `21a` | `2.13` | `4.98` | `+0.258` | `+0.003` | `+0.008` | `+0.066` (`+0.283`) |
| `22a` | `1.71` | `5.26` | `+0.186` | `+0.003` | `+0.024` | `+0.049` (`+0.123`) |
| `32a` | `1.66` | `5.30` | `+0.222` | `+0.009` | `+0.018` | `+0.117` (`+0.191`) |
| **`33f`** | **`4.99`** | **`2.40`** | **`+0.215`** | **`+0.000`** | `+0.000` | **`+0.170`** (`+0.094`) |

This also explains *why* Old Cohort 60 `io-influence-path-localized` still repaired `13/15` unseen live descents despite `97.5%` post-`-` targeting: its larger `cos(AT_SIGN, POST2)` (`+0.20` to `+0.38`) combined with an undamped `step_scale = 1.0` edit spilled `+10%–17%` obliquely onto `AT_SIGN` (`33f: +0.170`), at the cost of heavy off-axis spillover (`0.062` right, `0.150` ordinary prompts). On style-matched Clean-60-v2, `cos(AT_SIGN, POST2)` is smaller (`+0.078–0.258`) and Pass 1 moved `AT_SIGN` by only `-0.002` to `+0.006` (`33f: +0.000`).

### C. Proof That Neither Single-Step Nor Multi-Step Linear `0a` Subtraction Removes Post-Branch KV-Cache Conditioning
Exact `G/C` sweep around the true KE `+/-` sign (`11` clean-prefix `W` vs `15` `C`, `delta = 0` predicts `+/-` with ZERO `-` in KV cache; `delta = +1` feeds `+/-` into `0a`):

| `delta` | `0a` | `14f` (5-blk `0a`-orth) | `16a` (5-blk `0a`-orth) | `17f` (5-blk `0a`-orth) | `20a` (5-blk `0a`-orth) | `20f` (5-blk `0a`-orth) | `29f` (5-blk `0a`-orth) | `33f` (5-blk `0a`-orth) | `34f` (5-blk `0a`-orth) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `-3` | `1.2` | `1.7` | `2.3` | `2.7` | `1.9` | `3.0` | `2.4` | `1.8` | `1.5` |
| `-2` | `1.6` | `1.7` | `2.4` | `2.6` | `2.4` | `3.2` | `2.7` | `2.3` | `2.1` |
| `-1` | `1.7` | `2.1` | `2.8` | `3.2` | `1.7` | `3.1` | `2.5` | `2.5` | `2.4` |
| **`0` (decision, ZERO `-` in KV)** | `3.7` | `1.6` | `2.5` | `2.9` | `1.8` | `3.4` | **`4.7`** | **`5.4`** | **`5.0`** |
| **`+1` (`-` enters `0a`)** | **`1180.6`** | `3.9` | `5.4` | `6.8` | `4.9` | `6.3` | `2.9` | `2.2` | `2.7` |
| **`+2` (KV echo, `0a` drops)** | **`1.2`** | `3.5` | `5.0` | `5.1` | `3.7` | `3.7` | `2.1` | `1.6` | `1.1` |
| `+3` | `1.1` | `2.6` | `4.0` | `3.7` | `2.7` | `3.2` | `1.8` | `1.5` | `1.6` |
| `+5` | `1.0` | `2.1` | `2.8` | `3.5` | `2.3` | `2.1` | `1.8` | `1.5` | `2.1` |
| `+10` | `1.3` | `2.7` | `3.3` | `3.3` | `2.8` | `2.9` | `3.3` | `2.2` | `1.8` |

Key structural contrast revealed by this table:
- **Pre-branch connected computation (`delta = -3..0`):** Grows bottom-up through depth (`16a -> 17f -> 20f -> 29f -> 33f -> 34f`), peaking at the late FFN decision layers **`29f = 4.7`, `33f = 5.4`, `34f = 5.0`** right at `delta = 0`, while **ZERO** wrong `-` token exists in the KV cache.
- **Post-branch KV-cache echo (`delta = +1..+10`):** Even after removing 640 unlabeled PCs of `[T_0a(t), T_0a(t-1), T_0a(t-2), win8_0a, prefix_mean_0a]`, `16a/17f/20a/20f` stay `3.5–6.8` while `0a` collapses to `1.0–1.2` and `33f/34f` collapse to `1.1–1.6`. Under monotonic causal alignment (no tokens read), clean-prefix pairs show the exact cause→effect boundary signature `d_0a(sg-1, sg, sg+1, sg+2) = (0.00, 0.00, 1.32, 0.02)` while `d_deep` rises BEFORE `sg+1` (`1.23 -> 1.42`, `0.59 -> 0.85`, `0.54 -> 0.83`, `1.02 -> 1.21`).

---

## 3. Three-Way Empirical Decomposition & Measured Detriment Assessment (Not Assuming All Token Conditioning Is Invalid)

To distinguish (i) **connected, contextually developing computation**, (ii) **generic `"-"`-in-KV token conditioning**, and (iii) **far-downstream `B5` arithmetic/verdict echo** — and to test empirically which token-conditioned effects are neutralized vs. actually detrimental — we used `C`'s own **valid** Step-3 friction subtraction (`C_S3_POST_MIN_VALID`) vs. `C`'s valid Step-2 descent addition (`C_S2_POST_PLUS`) strictly inside `C` as a built-in zero-error control for generic `"-"`-in-KV token conditioning (`g_tok = mean(C_S2_POST_PLUS) - mean(C_S3_POST_MIN_VALID)`), plus exact same-`prev_tok` (`prev = "}"`, 6 `C` vs. 8 `W_clean`, zero current/previous token diff) at `AT_SIGN`:

1. **Pre-branch connected computation (`AT_SIGN`, exact same `prev = "}"`, zero `"-"` in KV):**
   - `0a G/C = 0.58` (strictly below chance — zero token confound), `10a = 0.88`, then **bottom-up connected circuit emergence**: `14f = 1.17` -> **`16a = 2.09`** (exact Paper 1 Edit D layer) -> `17f = 1.82` -> `20f = 1.76` -> **`29f = 2.13` -> `33f = 3.00` -> `34f = 2.69`**.
2. **Immediate post-sign Step 2 (`B4_POST_MINUS_S2`, `58.3%` of Clean-60-v2 Pass-1 excess move energy) is MIXED:**
   - `cos(W_B4 - C_B4, g_tok) = +0.49` to `+0.74` (`25%–55%` of squared energy matches generic `"-"`-in-KV readout).
   - **However**, after projecting out `g_tok`, the core mid-layer circuit `14f–21a` **still carries real connected continuation of `AT_SIGN`** (`14f: +0.410`, **`16a: +0.530`**, `17f: +0.309`, `20a: +0.348`, `20f: +0.250`, `21a: +0.334`), whereas late decision layers drop to zero (`29f: +0.064`, `33f: -0.042`, `34f: +0.015`).
3. **Far-downstream Steps 3–5 & Verdict (`B5_POST_S3_PLUS`, `36.6%` of Clean-60-v2 Pass-1 / `43.1%` of Old Cohort 60 excess energy) is PURE DOWNSTREAM CONFOUND:**
   - Alignment with `AT_SIGN`: median `cos(B5_S3, AT_SIGN) = +0.012`, `cos(B5_end, AT_SIGN) = +0.035` (`-0.209` at `32a`, `-0.185` at `34f`; Old Cohort 60: `+0.114 / -0.033`).
4. **Neutralized vs. Actually Detrimental Effects (Measured):**
   - **Neutralized:** Because `corr_step_rows` pins valid `C` Step-3 friction subtraction (`C_S3_POST_MIN_VALID`) to Stock, net push along `g_tok` is cancelled (`Clean-60-v2` Pass-1 median `C_S3min -> tok+ = +0.0004`, `W_B4` edit `cos` with `g_tok = -0.185` vs. `+0.460` with beyond-`"-"` residual).
   - **Measured Detriment 1 (Elevated collateral friction on valid subtraction):** `C_S3_POST_MIN_VALID` suffers **`1.88×` median (`2.61×` at `22a`, `2.49×` at `29f`, `2.37×` at `34f`; `2.17×` in Old Cohort 60)** higher collateral drift than `C_S1_KE` due to direct geometric conflict with `W_B4`.
   - **Measured Detriment 2 (`j_stay_intact` actively pins `AT_SIGN` to Stock wrong computation):** Because `gamma == 0` at `AT_SIGN` on `14/15` `W` traces (`0.2%` of excess move energy), `io_influence_path.py:1206-1207, 1330-1332` places `AT_SIGN` into `w_stay_rows` (`j_stay_intact = 0.058513`, the single largest staying term at **`40.5%` of `j_stay`**!) and actively penalizes it at `1 / C_loc` (`~15×` heavier than active `1 / S_loc`) for moving away from Stock. Pass 1 moved `AT_SIGN` by only `-0.002` to `+0.006` (`33f: +0.000`).
   - **Measured Detriment 3 (`36.6%` of active energy wasted on irrelevant `B5`):** Optimizes downstream arithmetic/verdict echoes (`cos = +0.012 / +0.035` with `AT_SIGN`).
   - **Measured Detriment 4 (`J_loc` shrunk target + 5 staying brakes stall full trace approximation — confirmed live in Pass 1 & Pass 2):**
     - `io_influence_path.py:696, 1289-1299` targets the **shrunk intermediate goal** `goal_t = orig_t + sig_T * gamma * (T_donors - orig_t)` (and contracts by `eta = 0.4025` per pass), NOT full `T_donors`. Actual closure to full `T_donors` (`act_closed_pct`, lines `702–706`) is logged separately and NEVER used in loss, gradient, or stopping. On Pass 1 (`pass-1/half0-jloc.json`), `j_active` dropped `-20.6%` (`1.593347 -> 1.265074`) and `j_total` dropped `-11.5%` (`1.409628`), while actual closure to full `T_donors` was only **`+5.71%`** (`+0.030` along matched gap — `3.6×` smaller than `j_active` implies), and **full-trace 70-merge monotonic DTW MSE (`complete_overlap.distance_path`, zero tolerance band) closed only `+0.162%` total (`+0.46%` of excess above the natural `C_clean <-> C_clean` nearest-partner floor `D_CC = 0.072100`, Stock `W <-> C_clean = 0.092439 -> Pass 1 = 0.092163`; `16a: +1.57%`, `20f: +1.60%`, `33f: +0.37%`)**.
     - Five staying terms (`j_c_mean`, `j_stay_corr`, `j_stay_intact`, `j_stay_prompt`, `j_stay_bg`) strongly outweigh active turn convergence in `solve_matrix_bf16`: algebraically, `S_T_loc / C_T_loc = (s_Tw^2 + C_Tc_loc) / (s_Tw^2 / n_w + C_Tc_loc)` is strictly `< n_w` (`< 15×` on Full Half 0, `< 7–8×` on CV folds, typically `~8×` for comparable donor variance) for each of the four `1 / C_T_loc` terms (`j_stay_corr`, `j_stay_intact`, `j_stay_prompt`, `j_stay_bg`), while `j_c_mean` (`io_influence_path.py:1322`) uses its own distinct whole-answer correct-mean denominator `1 / C_Tc` (typically smaller than `C_T_loc`). Combined, these five staying terms dominate `held_total_ratio` and actively undo active closure:
       - In **Pass 1 (`58/70` written, `pass-1/build.jsonl`)**, all **18 consecutive late layers `26a–34f`** had `held_turn_closed_pct == 0.0%` (`cv_wrong_rem_rms == 0.0000` because both CV folds had `sig_T == 0`), AND **`29a`, `32f`, and `33f`** (Paper 1's #1 descent-decision layer!) had `sigma_turn == 0.0` and `sigma_gain == 0.0` even on full Half 0 (`ask_turn_rms == 0.0000`, `ask_gain == 0.0000`) yet were **written (`29a: 0.281%`, `32f: 0.318%`, `33f: 0.944%` `dW/W`) strictly to undo upstream movement on staying rows** (on `33f`, one CV fold crossed `G_L > 2 C_L` on gain despite Full Half 0 `sigma_gain == 0`).
       - In **Pass 2 (`52/70` written across completed `70/70` matrices, `pass-2/build.jsonl`)**, **only `8` written matrices** had positive held-out turn closure while **`17` written matrices had negative held-out CV-fold turn closure (`held_turn_closed_pct < 0`: `25a: -17.92%`, `23f: -4.43%`, `21a: -4.39%`, `15f: -2.36%`)** — reflecting **CV-fold overfitting (`halves_agree_cos = -0.0072` on `21a`, `+0.0429` on `25a`) plus staying/gain dominance in `held_total_ratio`** (in-sample Full Half-0 `wrong_turn_rem_rms` still ticked down slightly on those matrices, while held-out fold turn error worsened).
       - Additionally (the independent reviewer audit catch), `ladder.py:142` feeds `tokens = m['tokens'] + m['recorded'][:-1], max_tokens = 1` as **batched prefill (`n_batch=128, n_ubatch=32`)** rather than 1-token-at-a-time autoregressive decode (`observe-stream` `teacher_tokens` / `tube.py:1934`).

---

## 4. Explicit Fully-Correct Reference Eligibility Verification

Per Marcos's requirement (*"Select correct reference answers only when every relevant piece is correct"*), every reference pool was programmatically and manually audited piece by piece (`KE_i`, descent physics prose & sign, friction subtraction, climb required energy, comparison, final 3 lines, clean ending):

| Reference Source | Count | Every-Piece Clean? | Verified Evidence |
|---|---:|---|---|
| **`Clean-60-v2` `C_clean`** (`inputs/clean-60-v2/clean-60-v2-cohort.json`) | **30** | **YES — `30 / 30` (`100%`)** | `0 / 30` `"Potential Energy gained"` on descent; all 5 steps' arithmetic, physical prose, and final 3 lines verified programmatically + word-for-word physicist audit (`records/development/2026-11-28-clean-stock-cohort/README.md`). Paired with `30 / 30` pure-descent-subtraction `W_clean_v2`. |
| **Old `Cohort-60`** (`runs/wide-overlap/members.json`) | 30 | **NO — `28 / 30` (`93.3%`) flawed** | Greedy Stock phrasing traps (`"Potential Energy gained"` on descent, `"Bottom/Top of descent"`). |
| **`expanded-004-h1`** (Nov 16–24 single reference, `inputs/acquisition/expanded-00/expanded-004-h1/result.json:396`) | 1 | **NO — flawed Step-2 prose** | Arithmetic & verdict are correct (`16+40=56`, `56-12=44`, `req=20`, `YES`), **but line 396 literally states `"Potential Energy gained ($PE_{descent}$): mgh = ... = 40 J"` during a descent.** Not eligible as an every-piece-clean reference going forward. |

---

## 5. Actual Prior-Lineage Audit (Before Reinventing Anything)

We read and verified the actual source code and result records of every prior trace-approximation lineage in this repository:

| Lineage & Bound Code | Loss / Gradient / Scope | Trajectory & Correspondence | What Worked | What Failed / Limited It | Realigned Status (Nov 28, 21:30 CT) |
|---|---|---|---|---|---|
| **1. Nov 16–18 One-Pair Whole-Trace Learner** (`FINAL-EXPERIMENT.md`, `records/development/2026-11-17-final-experiment/run.py`, `full_graph.py`, `vector_chance.py`, `complete_overlap.py`) | Pure computational whole-trace MSE over all **105 merges** & **538 learned tensors** (`278 BF16 + 260 FP32` + FP32 remainder); exact VJP + JVP response step `alpha = -<r,q>/<q,q>`, `eta = 0.2699`; zero staying penalties; zero token/answer checks | Fresh native regeneration after EVERY update; complete monotonic DTW (`distance_path`, `validate_pairs` covers every step `0..R-1` & `0..Q-1`) | Reduced whole-trace loss **`-78.09%`** (`0.000292 -> 0.000064` at step 390) and repaired failing `91 J` descent | (1) Single flawed ref `expanded-004-h1` (`"PE gained"`); (2) Positive tolerance ball `sqrt(2*chance)` zeroed `1,365` cells; (3) `run.py:913` aborts on `not ended` | **HISTORICAL ONLY — DO NOT REVERT HERE.** Superseded by `io-influence-path/6` + spotless `Clean-60-v2` (see `STATE.md` Canonical Active Method & `FOCUSED-EXPERIMENT-PLAN.md`). |
| **2. Nov 18–21 Joint Group Loop** (`group_contrast_objective.py`, `group_contrast_driver.py`, `2026-11-22-joint-loss-recheck/README.md`) | Differentiated ONLY sparse labelled-operation cells (whole-trace loss logged, NOT in gradient) | Sparse operation matcher; dropped cells returned `None` (`0` loss) | Showed what fails: matcher failures hid collapse | Logged loss fell `-25.7%` while carried loss rose **`+22.6%`** (`+42.0%` on 3,845 common cells), preserved ops rose `51×`, all 3 answers broke descent | **DO NOT REUSE.** Historical cautionary record only. |
| **3. Nov 23–24 `prechoice-cont5` & `subspace-signal/2`** (`carried_ledger.py`, `prechoice_trace_driver.py`, `subspace_signal.py`, `subspace_trace_driver.py`) | 538 tensors; `prechoice-cont5`: `L_trace + lambda_pre L_pre + CarriedLedger`; `subspace-signal/2`: unbanded `rho_sum` rank-1 `L_sig + L_pre + CarriedLedger` + read-only `L_O` watchdog | Fresh native regen every update (`~2.1 min/step` on GPU 0); monotonic 105-merge DTW | `prechoice-cont5`: `13/14` dev wrong, `6/12` novel, `6/6` general; `subspace-signal/2`: **`-81.3%` `L_sig` in 4 updates**, flipped `91 J` at Step 3 (`6.7×` faster), purely computational `L_sig + L_O` found exact clean minimum | `subspace-signal/2` only pulled rank-1 `g_hat` (not full `1536`-D trace -> `L_O` drifted `4.5×–20×` in `cont1`); both still used flawed `expanded-004-h1` | **HISTORICAL MILESTONE.** Superseded by cohort zero-DTW `io-influence-path/6`. |
| **4. Nov 25–28 `io-influence-path/6` (`io-influence-path-localized`) & `v7` (`Clean-60-v2` multipass)** (`io_influence_path.py`, `io_influence_experiment.py`) | Zero-token, zero-DTW `0a`-orthogonalized causal `Emergent` step localization + context-matched `C`-donor multi-rank `MergeIO` BF16 solver (`4.26e-7` grad / `2.45e-8` JVP parity vs float64 autograd, `0a == 0.0`) | Identical-token capture (`0a == 0.0`); memoryless 2-step `W_2` donor match | **`v6` (`step_scale=1.0`, Old Cohort 60) closed `+61.26%` fitted H0 / `+54.31%` unseen H1 localized MSE (`69/69` matrices positive) and repaired `11/15` strict / `13/15` all-4-ops exact unseen live answers, preserving `13/15` unseen right & `18/18` ordinary tasks** | `v7` changed 3 things at once (`Clean-60-v2` `gc_turn` `3×` smaller + `step_scale=0.4025` + `j_stay_bg`), contracting `dW/W` `37×` (`+5.71% / +5.79%` fitted H0; unseen H1 not yet evaluated); `AT_SIGN` stays inactive on `14/15` W traces under `W_2` | **CANONICAL ACTIVE BASELINE (`v6` + spotless `Clean-60-v2`).** Build forward from `io-influence-path/6` + `Clean-60-v2`; see [FOCUSED-EXPERIMENT-PLAN.md](FOCUSED-EXPERIMENT-PLAN.md) and Astra 6.2 independent review [2026-11-28-independent-astra62-antidrift-review.md](../../retrospectives/2026-11-28-independent-astra62-antidrift-review.md). |

### CPU Prototype Benchmark on Localization Alternatives (`prototype_v8.py`, Clean-60-v2 Half 0)
Testing whether localization tweaks alone inside `io-influence-path` shift `W_2` weight onto `AT_SIGN` (strict Fold-0 <-> Fold-1 CV, `7` key merges `16a, 17f, 20a, 20f, 29f, 33f, 34f`; diagnostic data retained — **NOT** a directive to revert to Nov-17 DTW):

| Variant | AUROC | `W_active` | Gamma `PRE_AT_FW` | Gamma `WORD_TO_MIN` | Gamma `AT_MIN_WIN3` | Gamma `POST_MIN_S2` | Gamma `POST_S3_PLUS` | Median `F0<->F1` | Median `cos(tgt, AT_SIGN)` | Median `cos(tgt, tok-)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline `v7`** (`W_2`, 17-merge stack) | `0.9911` | `15/15` | `0.6%` | `1.6%` | `0.0%` | `64.6%` | `33.2%` | `+0.487` | `+0.053` | `-0.098` |
| **`v8-A`** (`v7` + causal survival `exp(-cum_gamma)`) | `0.9911` | `15/15` | `4.8%` | `11.6%` | `0.0%` | `67.3%` | `16.3%` | `+0.488` | **`+0.161`** (`3×`) | `-0.021` |
| **`v8-B`** (monotonic align + depth creation + survival) | `0.9022` | `15/15` | `7.1%` | `0.0%` | `0.0%` | `50.5%` | `42.3%` | **`+0.687`** (`34f: +0.922`) | `+0.081` | `+0.132` |
| **`v8-C`** (monotonic align + mean beyond-0a + survival) | `0.8178` | `10/15` | **`47.8%`** | **`42.1%`** | `0.0%` | `7.9%` | `2.2%` | `+0.290` | `+0.079` | `-0.057` |

---

## 6. Realigned Next Experiment Plan (See [FOCUSED-EXPERIMENT-PLAN.md](FOCUSED-EXPERIMENT-PLAN.md))
Per Marcos's November 28 21:04–21:26 CT realignment and Astra 6.2 the independent reviewer's review ([2026-11-28-independent-astra62-antidrift-review.md](../../retrospectives/2026-11-28-independent-astra62-antidrift-review.md)), active work stays strictly on **`io-influence-path/6` + spotless `Clean-60-v2`** — do NOT revert to Nov 17's single-pair DTW loop (`full_graph.py` / `complete_overlap.py`). See [FOCUSED-EXPERIMENT-PLAN.md](FOCUSED-EXPERIMENT-PLAN.md) for the exact post-`v7` purge and Run A / Run B engineering requirements.
