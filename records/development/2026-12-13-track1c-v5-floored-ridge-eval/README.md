# Post-Run Read-Only Evaluation of Track I-C (`layerwise-harmony-clean60-v5-69core-floored-ridge`)

**Completed December 13, 2026, 8:09 AM CT (100% off `local-workstation` on dedicated CloudRift `RTX 5090` `9590743a-f6e1-11f1-b2fd-dfb9d3c21245`, `local-workstation` `GPU 0` idle)** · [Summary JSON](summary.json) · [Identical-Tokens Unseen JSON](identical_tokens_unseen.json) · [Cross-Domain 90 Verbatim Responses](cross_domain_90_responses.json) · [Clean-60-v2 Greedy Responses](clean60_responses.json) · [Ordinary-30 Responses](ordinary_responses.json) · [Remote RTX-5090 Evaluator](remote_eval_track1c_v5.py) · [Local Grader & Pass-1 Audit](grade_and_merge_track1c_v5.py) · [Sealed Run Result](../../../studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v5-69core-floored-ridge/result.json) · [Track I-B Evaluation](../2026-12-13-track1b-v4-stock-deadzone-eval/README.md) · [Track I-B Peer Polarity & CV Audit](../2026-12-13-track1b-polarity-audit/README.md) · [Track I-A Evaluation](../2026-12-12-track1a-v3-69core-fisher-eval/README.md) · [Frozen Four-Mate Receiver Control](../2026-12-13-four-mate-receiver-control/README.md)

Strictly read-only post-run evaluation of **Track I-C** (`layerwise-harmony-clean60-v5-69core-floored-ridge`, `layerwise-harmony/5`), the pre-specified 1-variable ablation of **Track I-B** (`layerwise-harmony-clean60-v4-69core-stock-deadzone`) from [`2026-12-12-track1b-design/README.md`](../2026-12-12-track1b-design/README.md) §4 changing **only** `ridge_grid` from `[1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]` to the derived single-answer curvature-share floor $\lambda \ge 1 / N_{W,\text{Half0}} = 1/15 \implies$ **`[0.1, 1.0, 10.0, 100.0]`** (`EquivariantRelayAndExecution.lean` Theorem `r9c` + `DeadZoneCvAndRelationalStars.lean` Theorems `s1–s4`, `0` executable code edits in `code/signal-trace/`). Zero files were modified inside `studies/04-round-2-overlap/`, `100%` of 90-prompt cross-domain response texts were retained verbatim in [`cross_domain_90_responses.json`](cross_domain_90_responses.json), and `reserved-40b` remained untouched and sealed.

---

## 1. Whole-GGUF Byte Integrity, `69`-Core Weight Geometry & 7-Pass Ridge Audit

| Metric | Track I-A `best.gguf` (Pass 2) | Track I-B `best.gguf` (Pass 3) | Track I-C `best.gguf` (Pass 5 · Selected) | Track I-C `current.gguf` (Pass 7 · Natural Stop) |
|---|---:|---:|---:|---:|
| File size (bytes) | `9,311,304,896` | `9,311,304,896` | `9,311,304,896` (exact) | `9,311,304,896` (exact) |
| Verified SHA-256 | `5f330bcd…` | `64f182d7…` | `8272aef0951d4ab4fec242cd022d9ae494454c974b307bfd1fa34658201648d3` | `3cc013d29629b1861278741467d17b1374d49216d57fc09fe3bb1fc3c9895b36` |
| Non-`core69` tensors byte-exact to Stock | `532 / 532` (`100%`) | `532 / 532` (`100%`) | **`532 / 532` (`100%`)** (`0a = 8/8`, `PLE = 73/73`) | **`532 / 532` (`100%`)** (`0a = 8/8`, `PLE = 73/73`) |
| `NaN` / `Inf` BF16 entries | `0` | `0` | `0` | `0` |
| Sub-`0.1` ridge selections across all passes | `5` (Pass 1) | `21 → 6 → 1 → 1 → 2` (`31` total) | **`0` across Passes `1..5`** (`0/69` preservation breaches) | **`0` across Passes `1..7`** (`0/69` preservation breaches) |
| Cumulative `core69` matrices modified | `44 / 69` (`23 O`, `21 F`) | `60 / 69` (`30 O`, `30 F`) | **`61 / 69` (`31 O`, `30 F`)** | **`61 / 69` (`31 O`, `30 F`)** |
| Cumulative BF16 values modified | `121,908,555` | `167,957,827` | `180,075,857` | `182,579,863` |
| Cumulative median `dW/W` (all `69` / changed) | `0.1583%` / `0.2745%` | `0.2891%` / `0.3170%` | `0.2954%` / `0.3414%` | `0.3080%` / `0.3579%` |
| Cumulative max `dW/W` | `0.9321%` (`blk.26.ffn_down`) | `0.7881%` (`blk.4.ffn_down`) | `0.9813%` (`blk.26.attn_output`; `26f = 0.6004%`) | `1.1008%` (`blk.26.attn_output`; `26f = 0.6004%`) |
| Median SVD stable rank (changed) | `1.874` | `2.088` | **`2.115`** (`O = 1.944`, `F = 2.501`) | **`2.115`** (`O = 1.944`, `F = 2.501`) |
| **Best vs Final cumulative delta cosine** | `0.9589` (P2 vs P4) | `0.97756` (P3 vs P5) | — | **`0.99402`** (`O = 0.99251`, `F = 0.99507`, med `1.000`) |

- **Monotone 7-pass causal block annealing (`3,796.8 s` total, `0a == 0.0` exact on every pass):**
  - Blocks written per pass annealed monotonically **`55 → 48 → 34 → 20 → 13 → 6 → 4`**, with ridge distributions shifting rapidly to gentle `λ = 100.0` (`Pass 1`: `{0.1: 12, 1.0: 13, 10.0: 10, 100.0: 20}` $\to$ `Pass 3`: `{1.0: 2, 10.0: 4, 100.0: 28}` $\to$ `Pass 5`: `{0.1: 1, 1.0: 1, 100.0: 11}` $\to$ `Pass 6`: `{100.0: 6}` $\to$ `Pass 7`: `{10.0: 1, 100.0: 3}`).
  - Regional Frobenius squared-energy share shifted even further toward `attn_output` (**`19.53%` [I-A] $\to$ `32.78%` [I-B] $\to$ `36.20%` [I-C P5] / `37.63%` [I-C P7]**) vs `ffn_down` (`63.80%` / `62.37%`, capping `blk.26.ffn_down` at `0.6004%` across both Pass 5 and Pass 7).
- **Exact Pass-1 Block-by-Block Comparison Against Track I-B (`pass1_track1b_vs_track1c_audit` in [`summary.json`](summary.json)):**
  - Track I-B ran on local `RTX 5080`; Track I-C ran on CloudRift `RTX 5090` against a freshly captured same-card Stock Half-0 baseline (`0a == 0.0` bit-for-bit on both cards; cross-card FP32 GEMM reductions differ slightly per `STATE.md` line 80).
  - **Earliest realized update difference:** `0f` (`block_index = 1`, both `written = True`, both `best_lam = 100.0`; `449,810` BF16 values / `0.34397%` on RTX 5080 vs `446,167` BF16 values / `0.34140%` on RTX 5090).
  - **Earliest write/ridge decision difference:** `3f` (`block_index = 7`, `None` on RTX 5080 vs `100.0` on RTX 5090), balanced by `5f` (`100.0` on RTX 5080 vs `None` on RTX 5090) and `10a` (`1.0` on RTX 5080 vs `0.1` on RTX 5090), leaving total pre-`13a` (`0f..12f`) writes identical at **`16 / 25`** on both runs (`9a = 10.0` on both).
  - **Post-`13a` (`13a..34f`) intervention:** All **`21` sub-`0.1` Pass-1 blocks of Track I-B** were written at $\lambda \ge 0.1$ in `[0.1, 1.0, 10.0, 100.0]` (`26f: 1e-4 → 10.0`, `17f: 1e-4 → 10.0`, `19a: 1e-3 → 10.0`, `16f: 1e-2 → 10.0`, `13a/15a/19f/20a/21a/23a/28a: ≤ 1e-3 → 1.0`, `16a/18a/20f/25a/27a/33a/33f: ≤ 1e-2 → 0.1`), eliminating `100%` of local preservation breaches (`blocks_outside_preservation_count = 0` on all 7 passes).

---

## 2. Strictly Unseen `Clean-60-v2` Half-1 Identical-Token Computational Evaluation (`0a == 0.0`)

Scored strictly out-of-sample on `Half 1` (`15W + 15C`, `345` active diverging steps across `15/15` wrong traces) using **only** frozen Stock `Half 0`'s localizer and Stock `Half 0`'s spotless `C_clean` donor convex-hull + LOO manifold tube (`0` Half-1 labels read):

| Unseen `Half 1` Identical-Token Metric | Track I-A Pass 2 (`best`) | Track I-B Pass 3 (`best`) | Track I-B Pass 5 (`final`) | Track I-C Pass 5 (`best.gguf`) | Track I-C Pass 7 (`current.gguf`) |
|---|---:|---:|---:|---:|---:|
| Control C1 (`0a` max `|Δturn|`, `|Δgain|`) | `0.0, 0.0` | `0.0, 0.0` | `0.0, 0.0` | **`0.0, 0.0`** (exact) | **`0.0, 0.0`** (exact) |
| **Positive convex-hull closure blocks (`/ 69`)** | `60 / 69` | `68 / 69` | `68 / 69` | **`68 / 69`** | **`68 / 69`** |
| **Trained `(Turn, Gain)` tube excess closed (median)** | `+40.17%` | `+50.22%` | `+52.39%` | **`+53.22%`** (**new `69`-core high**) | **`+52.68%`** |
| **Convex-hull Turn sq-err closed (median / peak)** | `+21.91%` / `+51.65%` | `+26.63%` / `+57.25%` | `+27.35%` / `+61.14%` | **`+27.93%` / `+61.60%`** | **`+27.93%` / `+62.10%`** |
| **Donor-mean centroid sq-err closed (median)** | `+17.50%` (`87.3%` xfer) | `+23.38%` (`90.3%` xfer) | `+24.07%` (`86.9%` xfer) | **`+24.40%`** (**`91.0%` xfer** vs `+26.82%` H0) | **`+24.53%`** (**`91.4%` xfer** vs `+26.85%` H0) |
| **Word-conditioned extra move (`9,999` perms)** | `+0.0259` (`p = 0.0001`) | `+0.0399` (`p = 0.0001`) | — | **`+0.0386` (`p = 0.0001`)** | — |
| Unseen Active-Wrong Step RMS over Turn | `0.1217` | `0.1513` | `0.1616` | **`0.1610`** | **`0.1627`** |
| Unseen Clean Right-Answer Drift RMS | **`0.0652`** | `0.0874` | `0.0909` | `0.0910` | `0.0909` |
| Unseen Intact-Wrong Step Drift RMS | **`0.0647`** | `0.0895` | `0.0916` | `0.0917` | `0.0910` |
| Unseen Prompt Drift RMS | **`0.0404`** | `0.0660` | `0.0688` | `0.0687` | `0.0688` |
| Selectivity (`active / intact`, `active / right`) | `1.882×` / `1.866×` | `1.690×` / `1.731×` | `1.765×` / `1.778×` | **`1.896×` (ident) / `1.769×`** | `1.787×` / **`1.791×`** |

---

## 3. `Clean-60-v2` 60-Prompt Greedy, Ordinary-30 Spillover & 90-Prompt Cross-Domain Suite

### A. `Clean-60-v2` 60-Prompt Native Greedy Generation (`Stock`, `best.gguf` Pass 5, `current.gguf` Pass 7)
- **Fitted `Half 0` (`30` prompts):** Same-card Stock `8/30` → Track I-A `17/30` → Track I-B `25/30` → **Track I-C Pass 5 `26 / 30` (`86.7%`, `19/22` Stock wrong repaired, `30/30` `verdict_ok`, `29/30` `req_ok`, `0/30` cutoffs)** and **Pass 7 `27 / 30` (`90.0%` — new all-time high!)**.
- **Strictly Unseen `Half 1` (`30` prompts):** Same-card Stock `7/30` → Track I-A `14/30` → **Track I-C Pass 5 `21 / 30` (`70.0%`, `3.0×` Stock — ties Track I-B's all-time `Clean-60-v2` high; `16/23` unseen Stock wrong repaired, `27/30` `req_ok`, `28/30` `verdict_ok`, `0/30` cutoffs)**; Pass 7 **`20 / 30`** (`66.7%`, `0/30` cutoffs).

### B. Ordinary-30 Verifiable Tasks & 70-Matrix Identical-Token Spillover (`best.gguf` Pass 5)
- **Verifiable accuracy:** **`18 / 18` (`100%`, `0` regressions, `10/18` token-for-token identical to Stock, `0/30` cutoffs, `0` prose doubled words vs Stock's `1`)**.
- **70-matrix identical-token computational spillover (`0a == 0.0` exact):**
  - Prompt RMS move over turn: `0.0518` (matching Track I-B's `0.0504`).
  - Response RMS move over turn (`all_30`): `0.0641` (`prose_12 = 0.0443`, `language_6 = 0.0438`, `general_6 = 0.0702`, `arithmetic_6 = 0.0836`).

### C. 90-Prompt Cross-Domain Native Generation (100% Verbatim Texts in [`cross_domain_90_responses.json`](cross_domain_90_responses.json))

| Benchmark (`90` Prompts Total · Native GPU) | Archived 5080 Stock | Same-Card 5090 Stock | Track I-A Pass 2 / Pass 4 | Track I-B Pass 3 / Pass 5 | Track I-C Pass 5 (`best.gguf`) | Track I-C Pass 7 (`current.gguf`) |
|---|---:|---:|---:|---:|---:|---:|
| **Conditional-30 (`full exact` / `families`)** | `30/30` (`6/6`) | `30/30` (`6/6`) | **`30/30` / `30/30`** | **`30/30` / `30/30`** | **`30/30` (`6/6`)** | **`30/30` (`6/6`)** |
| **Ordinary Verifiable (`/ 18`)** | `18/18` | `18/18` | **`18/18`** | **`18/18`** | **`18/18`** | — |
| **Clean-60-v2 Unseen Half-1 Greedy (`/ 30`)** | `7/30` | `7/30` | `14/30` | **`21/30`** | **`21/30` (`3.0×`)** | **`20/30` (`2.86×`)** |
| **Arith3D Non-Frame (`/ 10`)** | `6/10` | `6/10` | `5/10` / `5/10` | `4/10` / `4/10` | `4/10` | **`5/10`** |
| **Antiparallel DNA Indel Frame (`/ 10`)** | `4/10` | `3/10` (`02,04,08`) | **`7/10` / `6/10`** | `1/10` / `2/10` | `2/10` (`06, 08`) | `1/10` (`06`) |
| **Symbolic Unseen Half-1 (`/ 24`, `12` pairs)** | `10/24` (`1/12p`) | `6/24` (`1/12p`) | `7/24` (`0p`) / **`11/24` (`3p`)** | `7/24` (`2p`) / `10/24` (`3p`) | **`9/24` (`3/12p`, `3×`)** | **`10/24` (`3/12p`, `3×`)** |
| **Faraday P2 (`$`-safe `/ 16`: `k / n / l`)** | `8/16` | `9/16` | `8/16` / `9/16` | `9/16` / `8/16` | `6/16` (`5/1/4` vs 5090) | **`10/16` (`6/4/3` vs 5090; `7/8` Tier A)** |
| Faraday P2 Signatures (`sub_err / climb_add / req_err`) | `2 / 1 / 2` | `2 / 0 / 3` | `1/2/2` $\to$ `0/4/1` | `3/2/1` $\to$ `3/1/1` | `2 / 2 / 1` | **`0 / 1 / 0`** |

---

## 4. Decisive Mechanistic Verdict (`declaration.json` Audit & `DeadZoneCvAndRelationalStars.lean` Theorem `s4`)

1. **What Track I-C Confirmed (`C1–C3`, `P2`, Record `+53.22%` Unseen Tube Closure, `0.99402` Multi-Pass Stability, & Pass-7 `10/16` Faraday P2 with `0` `sub_err` / `0` `req_err`):**
   - Flooring $\lambda \ge 1/15$ (`[0.1, 1.0, 10.0, 100.0]`) eliminated `100%` of sub-`0.1` ridge selections and `100%` of local preservation breaches across all 7 passes, reaching a **new `69`-core unseen Half-1 `(Turn, Gain)` tube excess record of `+53.22%`** (`+27.93%` hull, `+24.40%` centroid = `91.0%` transfer, `+0.0386` word-conditioned `p = 0.0001`), tying the **`21/30` (`3.0×` Stock)** unseen `Clean-60-v2` greedy record (`26/30 → 27/30` on Half 0), holding **`18/18` Ordinary-30** and **`30/30` Conditional-30**, lifting Symbolic Unseen Half-1 complete pairs **`1/12 → 3/12` (`3×` Stock)**, and driving **Pass 7 (`current.gguf`, `0.99402` delta cosine with Pass 5) to `10/16` Faraday P2 (`7/8` Tier A, `sub_err = 0`, `req_err = 0`, `climb_add = 1`)**.
2. **What Track I-C Decisively Falsified (`P1` / `P3` DNA & `would_weaken_it` Triggered $\implies$ Sub-`0.1` Ridges Ruled Out; Radius vs Re-Centering & Receiver Routing Next):**
   - **Sub-`0.1` ridges are NOT necessary for the `~0.091` clean drift or the `1–2/10` DNA Indel outcome!** Even with **`0` blocks below `λ = 0.1` across all 7 passes** (and `19a, 26f` jumping all the way to `λ = 10.0`), unseen `right_rms` converged to **`0.09097` (Pass 5) / `0.09086` (Pass 7)** — matching Track I-B's `0.0874 → 0.0909` — and DNA Indel stayed at **`2/10` (Pass 5) / `1/10` (Pass 7)** (vs same-card Stock `3/10` and Track I-A `7/10` where `r_dz = 0` pass-re-centered Fisher held `right_rms = 0.0652`, `bg_rms = 0.0268`).
   - **Scoping (`Lean r9a` vs `j5`):** Track I-B vs Track I-C isolates `ridge_grid` under `stock_loo_deadzone`, ruling out sub-`0.1` ridge noise. Between Track I-A (`pass_recentered`, $r_{\text{dz}} = 0$) and Tracks I-B/I-C (`stock_loo_deadzone`, $r_{\text{dz}} > 0$ anchored at Pass-0 Stock), two factors still differ — the nonzero dead-zone radius ($r_{\text{dz}} = r_{\text{hull}}/\sqrt{N_c} > 0$, which supplies zero restoring gradient inside the ball) and Pass-0 Stock anchoring vs per-pass re-centering. Testing **Pass-0 Stock-Anchored Zero-Dead-Zone Fisher ($r_{\text{dz}} = 0$ anchored to immutable Pass-0 Stock)** isolates those two factors directly.
   - **Verbatim full-text confirmation of receiver-specific physics errors (`cross_domain_90_responses.json`, alongside [`2026-12-13-track1b-polarity-audit/README.md`](../2026-12-13-track1b-polarity-audit/README.md) & conditional margin witness `Lean s4`):**
     * **`A02` (`p2a-02`, the lone Tier-A miss at Pass 7):** Verbatim I-C P5/P7 writes $\frac{1}{2}(2)(9)^2 = 9 \times 81 = 729\text{ J} \to 729 + 60 = 789\text{ J} \to 789 - 22 = 767\text{ J}$, `Required = 80 J` (confirming the predicted `729 → 789 → 767` mechanism on I-C, though I-B's deleted full text remains unrecovered; meanwhile same-card 5090 Stock computes `119 J` then shifts both final fields by `+60 J` to `179 / 140 J`, keeping the exact `+39 J` surplus).
     * **`B02` (`p2b-02`, the lone `climb_add` at Pass 7):** Same-card Stock solves `100 / 90 J`; I-C P5/P7 explicitly computes `KE_2 = 100 J` (`avail`) and `PE_final = 90 J` (`req`) accurately, then adds `PE_final` into `Available energy` (`100 + 90 = 190 / 90 J`) — **Available (`A`) vs Required (`R`) receiver cross-talk** (`A06` did the same `224 + 160 = 384 J` at Pass 5 and healed to exact `224 / 160 J` at Pass 7!).
     * **`B01` & `C01`:** `B01` subtracts the 2 m cart drop (`36 - 40 = -4 J`) and clamps to `36 - 15 = 21 J`; `C01` frames a 2 m narrative drop as $+2\text{ m}$ (`64 = v_2^2 + 40`), omits the drop, and slips on `64 - 15 = 59 J`.
   - These sealed Pass-5 (`8272aef0951d…`) and Pass-7 (`3cc013d29629…`) checkpoints complete the 6-checkpoint grid (`Stock`, `I-A P2/P4`, `I-B P3/P5`, `I-C P5/P7`) bound by the prospective [Four-Mate Receiver Control](../2026-12-13-four-mate-receiver-control/README.md) (`K`, `A`, `R`, `V`), and point directly to the next architectural synthesis: **Immutable Pass-0 Stock Zero-Dead-Zone Fisher (`r_dz = 0` anchored at Pass-0 Stock rather than re-centered each pass)** + **bidirectional multi-receiver (`K / A / R`) equivariant contrasts (`Lean s4`)**.
