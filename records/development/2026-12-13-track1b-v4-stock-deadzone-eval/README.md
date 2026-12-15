# Post-Run Read-Only Evaluation of Track I-B (`layerwise-harmony-clean60-v4-69core-stock-deadzone`)

**Completed December 13, 2026, 5:27 AM CT (Stages 1–2 local `GPU 0`; Stages 3–6 on rented CloudRift `RTX 5090` `9590743a-f6e1-11f1-b2fd-dfb9d3c21245` with `local-workstation` idle)** · [Summary JSON](summary.json) · [Identical-Tokens Unseen JSON](identical_tokens_unseen.json) · [Clean-60-v2 Greedy Responses](clean60_responses.json) · [Ordinary-30 Responses](ordinary_responses.json) · [Evaluation Script](eval_track1b_v4.py) · [Remote RTX-5090 Runner](remote_finish_eval_v4.py) · [Sealed Run Result](../../../studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v4-69core-stock-deadzone/result.json) · [Track I-B Design & Pre-Specified Track I-C](../2026-12-12-track1b-design/README.md) · [Track I-A Evaluation](../2026-12-12-track1a-v3-69core-fisher-eval/README.md) · [Track VI Polarity & DNA Audit](../2026-12-12-track6-dna-transfer-and-climb-polarity/README.md)

Strictly read-only post-run evaluation of **Track I-B** (`layerwise-harmony-clean60-v4-69core-stock-deadzone`, `layerwise-harmony/4`), the strict 1-variable ablation of Track I-A (`layerwise-harmony-clean60-v3-69core-fisher`) changing **only** `clean_bg_anchor_mode` from `"pass_recentered"` ($r_c(W^{(p-1)}) \equiv 0$, $r_{\text{bg}}(W^{(p-1)}) \equiv 0$) to `"stock_loo_deadzone"` (`EquivariantRelayAndExecution.lean` Theorems `r9a, r9b, r9d`: Moreau Euclidean-ball / interval dead-zone restoring pull around immutable Pass-0 Stock outside $r_{\text{dz},c} = r_{\text{hull}}/\sqrt{N_c}$ and $r_{\text{dz,bg}} = \sqrt{V_{\text{bg}}/N_{\text{bg}}}$, keeping `tensor_scope = "core69_output_only"`, `target_mode = "manifold_tube"`, `strict_fold_isolated_cv = True`, and `ridge_grid = [1e-4..100]` identical). Zero files were modified inside `studies/04-round-2-overlap/`, and `reserved-40b` remained untouched and sealed.

---

## 1. Whole-GGUF Byte Integrity, `69`-Core Weight Geometry & Per-Pass Ridge Audit

| Metric | Track I-A `best.gguf` (Pass 2) | Track I-B `best.gguf` (Pass 3 · Selected) | Track I-B `current.gguf` (Pass 5 · Natural Stop) |
|---|---:|---:|---:|
| File size (bytes) | `9,311,304,896` | `9,311,304,896` (exact) | `9,311,304,896` (exact) |
| Verified SHA-256 | `5f330bcd…` | `64f182d7d272bb4ec1e10c55f64e8c85d82ced5a15ca2cc1764da52583eeca5a` | `776db7c8cc5aab9b7a83bd997b37d92e7b527b776b048f62a4114bb9e1e0b61a` |
| Non-`core69` tensors byte-exact to Stock | `532 / 532` (`100%`) | **`532 / 532` (`100%`)** (`0a = 8/8`, `PLE = 73/73`) | **`532 / 532` (`100%`)** (`0a = 8/8`, `PLE = 73/73`) |
| `NaN` / `Inf` BF16 entries | `0` | `0` | `0` |
| Cumulative `core69` matrices modified | `44 / 69` (`23 O`, `21 F`) | **`60 / 69` (`30 O`, `30 F`)** | **`60 / 69` (`30 O`, `30 F`)** |
| Cumulative BF16 values modified | `121,908,555` | `167,957,827` | `179,538,987` |
| Cumulative median `dW/W` (all `69` / changed) | `0.1583%` / `0.2745%` | `0.2891%` / `0.3170%` | `0.2931%` / `0.3283%` |
| Cumulative max `dW/W` | `0.9321%` (`blk.26.ffn_down`) | **`0.7881%`** (`blk.4.ffn_down`; `26f = 0.6278%`) | `1.0241%` (`blk.26.attn_output`) |
| Median SVD stable rank (changed) | `1.874` | **`2.088`** (`O = 1.902`, `F = 2.291`) | **`2.079`** |
| **Pass 3 vs Pass 5 cumulative delta cosine** | — | — | **`0.97756`** (`O = 0.9675`, `F = 0.9825`) |

- **Regional Frobenius squared-energy rebalance (`best.gguf` Pass 3 vs Track I-A Pass 2):**
  - Stock-Anchored Dead-Zone shifted cumulative update energy away from `ffn_down` (**`80.47% → 67.22%`**, cutting `blk.26.ffn_down` from `0.9321% → 0.6278%`) toward `attn_output` (**`19.53% → 32.78%`**, `30/34` changed) and `early_0_19` (**`28.82% → 38.83%`**, `32/39` changed; `conditioning_20_26 = 37.70%`, `terminal_27_34 = 23.47%`).
- **Key telemetry discovery in `pass-1..5/build.jsonl` (Attenuated Inside-Ball Dead-Zone CV Penalty at Pass 1 vs Stationary Clamp at Passes 3–5; refined with [peer audit](../2026-12-13-track1b-polarity-audit/README.md)):**
  - **Pass 1 (`56/69` written, `115,159,985` BF16 values changed; `61/69` nonzero pre-step `loss_before_clean_dz`):** Starting Pass 1 at Stock does not keep downstream blocks at Stock once `0f` writes (`λ = 100`). Before the first `< 0.05` choice (`13a`), Track I-B already wrote **`16` blocks (`0f..12f`, all at `λ ≥ 1.0`)** vs `7` in Track I-A. From `13a` onward, **`21` Pass-1 blocks selected sub-`0.05` ridges $\lambda \in \{10^{-4}, 10^{-3}, 10^{-2}\}$** (`4.2×` Track I-A Pass 1's `5` blocks!), including `Early O` `13a, 15a, 16a` (`10 → 0.001`), `18a` (`0.0001 → 0.001`), and `19a` (`0.1 → 0.001`). All `21` low-ridge winners had **positive but dead-zone-attenuated** held-out clean CV cost (`best_cv_clean ∈ [0.000223, 0.026578]`; only `4a` at `λ = 100` had both CV terms zero) because individual clean/prose steps remaining inside $r_{\text{dz}}(k)$ contribute `0` quadratic penalty while steps nudged past $r_{\text{dz}}(k)$ by upstream writes actively pull the RHS gradient (`full` clean dead-zone loss decreased on `8/21` low-ridge blocks and rose on `13/21`).
  - **Passes 2 → 5 (`63/69` blocks engaging $r_{\text{dz}}$):** Sub-`0.05` ridge selections fell **`21 → 6 → 1 → 1 → 2`** (`47 → 33 → 18 → 15` blocks written; cumulative `60/69` matrices and `167,957,827` values at Pass 3), single-pass max `dW/W` fell **`0.788% → 0.448% → 0.252% → 0.221% → 0.198%`**, and Pass 3 $\to$ Pass 5 stabilized at **`0.97756` Frobenius cosine**.

---

## 2. Strictly Unseen `Clean-60-v2` Half-1 Identical-Token Computational Evaluation (`0a == 0.0`)

Scored strictly out-of-sample on `Half 1` (`15W + 15C`, `347` active diverging steps across `15/15` wrong traces) using **only** frozen Stock `Half 0`'s localizer and Stock `Half 0`'s spotless `C_clean` donor convex-hull + LOO manifold tube (`0` Half-1 labels read):

| Unseen `Half 1` Identical-Token Metric | Track I-A Pass 2 (`best.gguf`) | Track I-A Pass 4 (`current.gguf`) | Track I-B Pass 3 (`best.gguf`) | Track I-B Pass 5 (`current.gguf`) |
|---|---:|---:|---:|---:|
| Control C1 (`0a` max `|Δturn|`, `|Δgain|`) | `0.0, 0.0` | `0.0, 0.0` | **`0.0, 0.0`** (exact) | **`0.0, 0.0`** (exact) |
| **Positive convex-hull closure blocks (`/ 69`)** | `60 / 69` | `60 / 69` | **`68 / 69`** | **`68 / 69`** |
| **Trained `(Turn, Gain)` tube excess closed (median)** | `+40.17%` | `+44.91%` | **`+50.22%`** (`+10.05` pp vs I-A P2) | **`+52.39%`** |
| **Convex-hull Turn sq-err closed (median / peak)** | `+21.91%` / `+51.65%` | `+23.29%` / `+53.85%` | **`+26.63%` / `+57.25%`** | **`+27.35%` / `+61.14%`** |
| **Donor-mean centroid sq-err closed (median)** | `+17.50%` (`87.3%` xfer) | `+20.21%` (`93.3%` xfer) | **`+23.38%`** (**`90.3%` xfer** from `+25.89%` H0) | **`+24.07%`** (`86.9%` xfer) |
| **Word-conditioned extra move (`9,999` perms)** | `+0.0259` (`p = 0.0001`) | — | **`+0.0399` (`p = 0.0001`, `1.54×` I-A)** | — |
| Unseen Active-Wrong Step RMS over Turn | `0.1217` | `0.1447` | **`0.1513`** | **`0.1616`** |
| Unseen Clean Right-Answer Drift RMS | **`0.0652`** | `0.0764` | `0.0874` | `0.0909` |
| Unseen Intact-Wrong Step Drift RMS | **`0.0647`** | `0.0780` | `0.0895` | `0.0916` |
| Unseen Prompt Drift RMS | **`0.0404`** | `0.0490` | `0.0660` | `0.0688` |
| Selectivity (`active / intact`, `active / right`) | **`1.882×` / `1.866×`** | `1.855×` / `1.894×` | `1.690×` / `1.731×` | `1.765×` / `1.778×` |

---

## 3. `Clean-60-v2` 60-Prompt Greedy (All-Time High), Ordinary-30 Spillover & 90-Prompt Cross-Domain Suite

### A. `Clean-60-v2` 60-Prompt Native Greedy Generation (`best.gguf` Pass 3 — descriptive check only)
- **Fitted `Half 0` (`30` prompts):** Stock `8/30` → Track I-A `17/30` → **Track I-B `25 / 30` (`83.3%`, `3.1×` Stock!)** (`17/22` Stock wrong repaired, **`8/8` [`100%`] Stock right kept**, `29/30` `req_ok`, `28/30` `verdict_ok`, `0/30` cutoffs).
- **Strictly Unseen `Half 1` (`30` prompts):** Stock `7/30` → Run C `15/30` → Track I-A `14/30` → **Track I-B `21 / 30` (`70.0%`, `3.0×` Stock — new all-time Clean-60-v2 high!)** (**`16 / 23` [`69.6%`]** unseen Stock wrong repaired, **`12 / 15` [`80.0%`]** on unseen `W15` cohort complete, `21/30` `avail_ok`, `29/30` `req_ok`, `26/30` `verdict_ok`, `0/30` cutoffs).

### B. Ordinary-30 Verifiable Tasks & 70-Matrix Identical-Token Spillover (`best.gguf` Pass 3)
- **Verifiable accuracy:** **`18 / 18` (`100%`, `0` regressions, `10/18` token-for-token identical to Stock, `0/30` cutoffs, `1` prose doubled word matching Stock's `1`)**.
- **70-matrix identical-token computational spillover (`0a == 0.0` exact):**
  - Prompt RMS move over turn: `0.0504` (vs Track I-A `0.0337`, `v1` `0.345`).
  - Response RMS move over turn (`all_30`): `0.0629` (`prose_12 = 0.0431`, `language_6 = 0.0436`, `general_6 = 0.0686`, `arithmetic_6 = 0.0807`).

### C. 90-Prompt Cross-Domain Native Generation (`ZERO` Symbolic, DNA, or Faraday P2 prompts in training)

| Benchmark (`90` Prompts Total · Native GPU) | Archived GPU Stock | `carbon_test6` Arm 2 (`λ ≥ 0.05`) | Track I-A Pass 2 (`best.gguf`) | Track I-A Pass 4 (`current.gguf`) | Track I-B Pass 3 (`best.gguf`) | Track I-B Pass 5 (`current.gguf`) |
|---|---:|---:|---:|---:|---:|---:|
| **Conditional-30 (`full exact` / `families`)** | `30/30` (`6/6`) | `30/30` (`6/6`) | **`30/30` (`6/6`)** | **`30/30` (`6/6`)** | **`30/30` (`6/6`)** | **`30/30` (`6/6`)** |
| **Ordinary Verifiable (`/ 18`)** | `18/18` | — | **`18/18`** | — | **`18/18`** | — |
| **Clean-60-v2 Unseen Half-1 Greedy (`/ 30`)** | `7/30` | — | `14/30` | — | **`21/30` (`3.0×`)** | — |
| **Arith3D Non-Frame (`/ 10`)** | `6/10` | `5/10` | **`5/10`** | **`5/10`** | `4/10` (`k=4, l=2`) | `4/10` (`k=4, l=2`) |
| **Antiparallel DNA Indel Frame (`/ 10`)** | `4/10` | `4/10` | **`7/10`** | `6/10` | `1/10` (`06`) | `2/10` (`04, 06`) |
| **Symbolic Unseen Half-1 (`/ 24`, `12` pairs)** | `10/24` (`1/12p`) | `11/24` (`1/12p`) | `7/24` (`0/12p`) | **`11/24` (`3/12p`)** | `7/24` (`2/12p`) | **`10/24` (`3/12p`)** |
| **Faraday P2 (`$`-safe `/ 16`: `k / n / l`)** | `8/16` | **`13/16` (`8/5/0`)** | `8/16` (`5/3/3`) | `9/16` (`5/4/3`) | **`9/16` (`4/5/4`)** | `8/16` (`5/3/3`) |
| Faraday P2 Signatures (`sub_err / climb_add / req_err`) | `2 / 1 / 2` | `3 / 0 / 0` | `1 / 2 / 2` | `0 / 4 / 1` | `3 / 2 / 1` | **`3 / 1 / 1`** |

---

## 4. Prospective Predictions Audit (`declaration.json`) & Direct Trigger for Pre-Specified Track I-C

1. **What Track I-B Confirmed (`C1–C3`, `P2` Tube Closure, Unseen `Clean-60-v2` `21/30`, & Multi-Pass `climb_add` Stabilization):**
   - Escaping `Run C`'s zero-radius stall (`Lean r9a`) while anchoring outside $r_{\text{dz}}$ lifted unseen Half-1 `(Turn, Gain)` tube excess closure to **`+50.22%` (Pass 3) / `+52.39%` (Pass 5)** across **`68/69` blocks** (`> +30%` `P2` target), word-conditioned separation to **`+0.0399` (`p = 0.0001`)**, and unseen `Clean-60-v2` greedy completion to **`21/30` (`3.0×` Stock)** while holding `18/18` Ordinary-30 and `30/30` Conditional-30.
   - **Multi-pass `climb_add` escalation was reversed (`Lean r9d`; case audit in [`2026-12-13-track1b-polarity-audit/README.md`](../2026-12-13-track1b-polarity-audit/README.md)):** Where Track I-A doubled `climb_add` from `2 → 4` (`Pass 2 → Pass 4`, breaking `p2b-02` to `100 + 90 = 190` and `p2a-02` to `119 + 80 = 199`), Track I-B **preserved `p2b-02` at both Pass 3 and Pass 5, repaired Stock's original `climb_add` failure `p2b-03` at both Pass 3 and Pass 5, and reduced `climb_add` across passes from `2` (Pass 3: `A04, A05`) down to `1` (Pass 5: `A06`)** (`0.97756` Pass-3-to-Pass-5 delta cosine; `A02` failed via an upstream initial-KE error `767 / 80` [`729 + 60 − 22`] rather than `119 + 80 = 199`, analogous to `cleanv2-d2-193` / `stylew-d2-6m-8v` computing `24 × 64 = 1,536` before adding `300` climb to `1,937 / 1,938`).
2. **What Track I-B Falsified / Isolated (`would_weaken_it` Triggered $\implies$ Pre-Specified Track I-C):**
   - `Half-0 right_rms` (`0.0876` vs `< 0.065` `P1`), unseen `right_rms` (`0.0874` vs `< 0.060`), selectivity (`1.73×` vs `> 2.0×`), Faraday P2 (`9/16` P3 $\to$ `8/16` P5 vs `≥ 11/16`), and DNA Indel (`1/10` P3, `2/10` P5 vs `7/10` in Track I-A) co-occurred with **`21` Pass-1 sub-`0.05` ridge selections (`13a..34f`, `best_cv_clean ∈ [0.000223, 0.026578]`)** under dead-zone-attenuated inside-ball clean CV cost (after `16` upstream `0f..12f` writes all at `λ ≥ 1.0`).
   - This directly triggers the pre-specified 1-variable follow-up **Track I-C** (`minimum_dimensionless_ridge = 1 / N_{W,Half0} = 1/15`, filtering `ridge_grid` to `[0.1, 1.0, 10.0, 100.0]`, Lean Theorem `r9c`), testing the floored ridge grid across the full multi-pass trajectory (`0f..12f` identical to Track I-B on Pass 1 up to the exact `13a` bifurcation boundary!) while retaining `Stock-Anchored Dead-Zone Fisher` (`r9a–b`) and `{10.0, 100.0}` for `Early O`.
