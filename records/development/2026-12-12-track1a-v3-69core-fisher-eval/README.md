# Post-Run Read-Only Evaluation of Track I-A (`layerwise-harmony-clean60-v3-69core-fisher`)

**Completed December 12, 2026, 6:30 PM CT (`GPU 0`, NVIDIA GeForce RTX 5080; baseline audit & Track VI cross-check updated 8:15 PM CT)** · [Summary JSON](summary.json) · [Identical-Tokens Unseen JSON](identical_tokens_unseen.json) · [Clean-60-v2 Greedy Responses](clean60_responses.json) · [Ordinary-30 Responses](ordinary_responses.json) · [Evaluation Script](eval_track1a_v3.py) · [Sealed Run Result](../../../studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v3-69core-fisher/result.json) · [Track V CPU Attribution](../2026-12-12-track5-sealed-69core-attribution/README.md) · [Track VI Polarity & DNA Audit](../2026-12-12-track6-dna-transfer-and-climb-polarity/README.md)

Strictly read-only post-run evaluation of `layerwise-harmony-clean60-v3-69core-fisher` (`layerwise-harmony/3`, `tensor_scope = "core69_output_only"`, Multi-Context `Clean-60-v2` + `Prose-8` Background Riemannian Fisher Natural Gauss-Newton, donor-mean centered convex-hull + spotless LOO dead-zone `manifold_tube`, strict fold-isolated 2-fold CV `8W+8C+4Bg <-> 7W+7C+4Bg`, `0` PLE edits, `0` intact-wrong pinning, `0` separate protection veto gates). Zero files were modified inside `studies/04-round-2-overlap/`, and `reserved-40b` remained untouched and sealed.

---

## 1. Whole-GGUF Byte Integrity & `69`-Core Weight Geometry Audit

| Metric | `working/best.gguf` (Pass 2 · Selected) | `working/current.gguf` (Pass 4 · Natural Stop) |
|---|---:|---:|
| File size (bytes) | `9,311,304,896` (exact match) | `9,311,304,896` (exact match) |
| Verified SHA-256 | `5f330bcdc13a4f007dfc49f40dc96481f9006bcc24357741ac56bd1c7aa764ed` | `614e5506b02e6b7bd4bc3fb913a6ac07dab18e62a28445d9f3899e075b47f67a` |
| Non-`core69` tensors byte-exact to Stock | **`532 / 532` (`100%`)** (`0a = 8/8`, `PLE = 73/73`) | **`532 / 532` (`100%`)** (`0a = 8/8`, `PLE = 73/73`) |
| `NaN` / `Inf` BF16 entries | `0` | `0` |
| Cumulative `core69` matrices modified | `44 / 69` (`23 attn_output`, `21 ffn_down`) | `44 / 69` (`23 attn_output`, `21 ffn_down`) |
| Cumulative BF16 values modified | `121,908,555` | `132,538,832` |
| Cumulative median `dW/W` (all `69` / changed `44`) | **`0.1583%` / `0.2745%`** | `0.2118%` / `0.3055%` |
| Cumulative max `dW/W` | **`0.9321%`** (`blk.26.ffn_down.weight`) | **`0.9321%`** (`blk.26.ffn_down.weight`) |
| Median SVD stable rank (changed `44`) | **`1.874`** (`attn_output = 1.671`, `ffn_down = 1.976`) | **`1.843`** |

- **Regional Frobenius squared-energy concentration (`best.gguf`, Pass 2):**
  - By sublayer: **`ffn_down = 80.47%`** (`21/35` changed, `med = 0.2715%`, `max = 0.9321%`) vs **`attn_output = 19.53%`** (`23/34` changed, `med = 0.2924%`, `max = 0.6009%`).
  - By depth window: **`conditioning_20_26` (`14/14` = `100%` of window matrices changed!) holds `51.36%` of total weight-update energy** (`med = 0.3726%`, led by `blk.26.ffn_down = 0.9321%`, `blk.25.ffn_down = 0.5979%`, `blk.21.attn_output = 0.5160%`, `blk.26.attn_output = 0.4901%`, `blk.24.attn_output = 0.3948%`), followed by `early_0_19` (`28.82%`, `18/39` changed) and `terminal_27_34` (`19.81%`, `12/16` changed, `blk.29.ffn_down = 0.4760%`, `blk.33.ffn_down = 0.3816%`).

---

## 2. Strictly Unseen `Clean-60-v2` Half-1 Identical-Token Computational Evaluation (`0a == 0.0`)

Scored strictly out-of-sample on `Half 1` (`15W + 15C`, `347` active diverging steps across `15/15` wrong traces) using **only** frozen Stock `Half 0`'s localizer and Stock `Half 0`'s spotless `C_clean` donor convex-hull + LOO manifold tube (`0` Half-1 labels read):

| Unseen `Half 1` Identical-Token Metric | `v1` (`523` weights, `Fisher = 0`) | `best.gguf` (Pass 2 · Selected) | `current.gguf` (Pass 4 · Final) |
|---|---:|---:|---:|
| Control C1 (`0a` max `|Δturn|`, `|Δgain|`) | `0.0, 0.0` | **`0.0, 0.0`** (exact in PyTorch & `observe-stream`) | **`0.0, 0.0`** |
| Positive convex-hull closure blocks (`/ 69`) | — | **`60 / 69`** | **`60 / 69`** |
| **Trained `(Turn, Gain)` tube excess closed (median)** | — | **`+40.17%`** (`2.68×` above `+15%` P2 threshold) | **`+44.91%`** |
| **Convex-hull Turn sq-err closed (median / peak)** | — | **`+21.91%` / `+51.65%`** | **`+23.29%` / `+53.85%`** |
| Donor-mean centroid sq-err closed (median) | `+61.82%` (mode-collapsed) | **`+17.50%`** (`+20.04%` H0 = **`87.3%` transfer**) | **`+20.21%`** (`+21.65%` H0 = **`93.3%` transfer**) |
| Word-conditioned extra move (`9,999` perms) | `+0.2721` (`p = 0.0001`) | **`+0.0259` (`p = 0.0001`, `1.51×` Run C)** | — |
| **Unseen Clean Right-Answer Drift RMS** | `0.3580` (flooded) | **`0.0652`** (**`5.49×` calmer**, `< 0.08`) | **`0.0764`** (`< 0.08`) |
| Unseen Intact-Wrong Step Drift RMS | `0.3660` | **`0.0647`** (**`5.66×` calmer**) | **`0.0780`** |
| Unseen Prompt Drift RMS | `0.2110` | **`0.0404`** (**`5.22×` calmer**) | **`0.0490`** |
| Selectivity (`active / intact`, `active / right`) | `1.16×` | **`1.882×` / `1.866×`** | **`1.855×` / `1.894×`** |

---

## 3. Ordinary-30 Collateral Tasks, Spillover, `Clean-60-v2` Greedy, & 90-Prompt Cross-Domain Suite

### A. Ordinary-30 Verifiable Tasks & 70-Matrix Identical-Token Spillover (`best.gguf`, Pass 2)
- **Verifiable accuracy:** **`18 / 18` (`100%`, `0` regressions, `10/18` token-for-token identical to Stock, `0/30` cutoffs)** — completely eliminating `layerwise-harmony-clean60-v1`'s `11/18` (`7` arithmetic regressions) and `unified-revision-v2`'s `12/18` (`6` arithmetic regressions).
- **70-matrix identical-token computational spillover (`0a == 0.0` exact):**
  - Prompt RMS move over turn: **`0.0337`** (vs `v1` `0.345`, `v6` `0.1584`).
  - Response RMS move over turn (`all_30`): **`0.0428`** (`language_6 = 0.0263`, `prose_12 = 0.0276` [**`12.5×` calmer than `v1`**], `general_6 = 0.0481`, `arithmetic_6 = 0.0587`).

### B. `Clean-60-v2` 60-Prompt Native Greedy Generation (`best.gguf`, Pass 2 — descriptive check only)
- **Fitted `Half 0` (`30` prompts):** Stock `8/30` → **`17/30` complete** (`10/22` Stock wrong repaired, `7/8` Stock right kept, `28/30` `req_ok`, `0/30` cutoffs).
- **Strictly Unseen `Half 1` (`30` prompts):** Stock `7/30` → **`14/30` complete (`2.0×` Stock)** (`10/23` unseen Stock wrong repaired, `15/30` `avail_ok` vs **`0/30`** in both `v1` and `unified-revision-v2`, `25/30` `req_ok`, `22/30` `verdict_ok`, `0/30` cutoffs).

### C. 90-Prompt Cross-Domain Native Generation (`ZERO` Symbolic, DNA, or Faraday P2 prompts in training)

| Benchmark (`90` Prompts Total · Native GPU) | Archived GPU Stock (`Stage 4B / 4C`) | `v1` (`523` weights) | `carbon_test6` Arm 2 (Pass 1, `λ ≥ 0.05`) | Track I-A `best.gguf` (Pass 2) | Track I-A `current.gguf` (Pass 4) |
|---|---:|---:|---:|---:|---:|
| **Conditional-30 (`full exact` / `whole families`)** | `30/30` (`6/6`) | — | `30/30` (`6/6`) | **`30/30` (`6/6`)** | **`30/30` (`6/6`)** |
| **Ordinary Verifiable (`/ 18`)** | `18/18` | `11/18` | — | **`18/18`** | — |
| **Arith3D Non-Frame (`/ 10`)** | `6/10` | `0/10` (PLE) | `5/10` | **`5/10`** (`k=5, l=1`) | **`5/10`** (`k=5, l=1`) |
| **Antiparallel DNA Indel Frame (`/ 10`)** | **`4/10`** (`02,04,08,10`; CPU Stock `2/10`) | — | `4/10` | **`7/10`** (`k=4/4`, `+01,03,05`; CPU Early-O `5/10` → CPU P2 `7/10`) | **`6/10`** (`+01,03,07`, `-10` cutoff) |
| **Symbolic Unseen Half-1 (`/ 24`, `12` pairs)** | `10/24` (`1/12p`) | — | `11/24` (`1/12p`) | `7/24` (`0/12p`) | **`11/24` (`3/12p`!)** |
| **Faraday P2 (`$`-safe `/ 16`: `kept / new / lost`)** | `8/16` | — | `13/16` (`8 / 5 / 0`) | `8/16` (`5 / 3 / 3`) | `9/16` (`5 / 4 / 3`) |
| Faraday P2 Numerical Signatures (`sub_err` / `climb_add` / `req_err`) | **`2 / 1 / 2`** | — | `3 / 0 / 0` | **`1` / `2` / `2`** (`0/3` losses have `climb_add`; `1` cutoff) | **`0` / `4` / `1`** (`2/3` losses `A02,B02` add climb; `0` cutoffs) |

---

## 4. Prospective Predictions Audit (`declaration.json`) & What Track I-A + Tracks V–VI Reveal Together

1. **Controls C1–C3 & Prediction P1 — PASSED (`100%`):**
   - `0a == 0.0` exact across every test; `532/532` non-core69 tensors byte-identical (`0` PLE edits, `0` 1D gain edits, `0` inner `Q/K/V` or `gate/up` edits); `right_rms = 0.0668 < 0.08`, `intact_rms = 0.0660 < 0.08`, `bg_rms = 0.0268 < 0.08`, and cumulative peak `dW/W = 0.9321% < 5.0%`.
2. **Collateral Survival (`Cond30 30/30 >= 28/30`, `Ordinary 18/18 >= 17/18`) & Unseen Tube Closure (`+40.17% > +15%`) — PASSED by wide margins, plus Zero-Shot DNA Indel Transfer (`4/10 → 7/10` Native GPU; `2/10 → 5/10 [Early-O] → 7/10` CPU) & `3/12` Symbolic Pairs (Pass 4):**
   - Freezing PLE shortcuts + inner co-adapted factors (`Lean m3, m4`) and solving in the Multi-Context `Clean + Prose-8` Riemannian Fisher metric (`Lean j5, m7`) completely cured `v1`'s carrier flood while unlocking cross-domain transfer to Antiparallel DNA Indel Frame (`4/10 → 7/10` native GPU keeping all `4` Stock successes and gaining `01, 03, 05`, where `05` was a Stock cutoff; on CPU continuations, `Early O 1a..19a` alone lifted `2/10 → 5/10` by switching `01` and `03` from character-occurrence scanning to reverse-index arithmetic `13 − 7 + 1 = 7` / `13 − 6 + 1 = 8`, `Track VI §3`) and unseen `Clean-60-v2` Half 1 (`7/30 → 14/30`, `+40.17%` tube excess closed).
3. **Why Selectivity (`1.88×` vs `> 2.5×` P2 target) and Faraday P2 Net Score (`8/16` Pass 2, `9/16` Pass 4 vs `>= 12/16` P3 target) Split — Exact Mechanistic Explanation (`Tracks V–VI` + `Lean r7a–b, r8a–b`):**
   - **Baseline & signature audit (`Track VI §1`, `Lean r8b`):** Archived GPU Stock (`Stage 4B`) had `sub_err = 2` (`A06, A08`), `climb_add = 1` (`B03`), and `req_err = 2`. `climb_add` tests a numerical coincidence (`reported_avail == true_avail + R`), not an observed emitted `+` token: at **Pass 2**, `0/3` lost Stock problems (`A01, B01, C01`) carried `climb_add` (`A01` had an upstream `18` vs `36 J` initial kinetic-energy error followed by valid signs `18 + 40 − 15 = 43`; `B01` used `2 + 3` as height), whereas at **Pass 4**, `sub_err` reached `0/16` while `2/3` newly lost Stock problems (`A02: 119 + 80 = 199`, `B02: 100 + 90 = 190`) explicitly added climb energy in CPU continuations.
   - **Sublayer Polarity Separation (`Early attn_output` vs `Early/Middle ffn_down`, `Track VI §2`, `Lean r8a`):** Across 16 matched symbolic histories (`32` factorial settings each), **`Early O (1a..19a attn_output)` is ALREADY bidirectionally polarity-selective**: it moves **downhill `d` UP (`+0.439 / +0.832`)**, **friction `f` DOWN (`-0.600 / -0.845`)**, AND **ascent `c` DOWN (`-0.136 / -0.006`; `$X_{20}$` residual crossing alone gives `+0.426` on `d` vs `-0.208` on `c`)**! By contrast, **`Middle F (20f..26f ffn_down)` (`+0.496 / +0.351 / +0.601`) and `Early F` (`+0.129 / +0.064 / +0.437`) push ALL THREE roles toward `+`**, creating the net ascent pressure (`+0.735 / +1.301`) and narrowing `d − c` (`-0.222` on `14/16` cases).
   - **Scientific takeaway ("The Stars, Not the Trajectory"):** Relational `Early attn_output` (`1a..19a`) learns a genuine **bidirectional influence star** that widens both `downhill − friction` and `downhill − ascent` AND transfers zero-shot to DNA coordinate indexing (`01, 03` strategy switch via `X20`), whereas pointwise `ffn_down` (`80.47%` of Frobenius update energy under single-polarity `Clean-60-v2` trajectories) absorbs an unselective positive drift on ascent alongside upstream arithmetic fragility (`A01`).
