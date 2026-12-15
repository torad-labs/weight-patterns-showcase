# Post-Bank Query Scope (`Q20..26` vs `Q13..26`), Section-4 `R`-Anchor & Equivariant Four-Mate `R` Drop-Invariance (`Arms Q1–Q5`)

[December 14 science correction](../../../records/retrospectives/2026-12-14-science-erratum.md) · /6 with Clean-60-v2 remains the reference. Harmony compares methods; X-Ray/V/Q/S/C/B are exploratory. H1 and P2 are repeatedly inspected development panels, not external confirmation. Brackets mean kept/gained/lost. P2 totals in the historical tables use the recorded adjustment unless explicitly labelled raw; see the ledger for both.

**December 14 · exploratory intervention**
**Lean 4 Formalization:** [`spec/lean/PostBankQueriesAndRAnchor.lean`](../../../spec/lean/PostBankQueriesAndRAnchor.lean) — `5` kernel-audited `0 sorry` theorems (`q1–q5`, `#print axioms` clean, bringing the repository total to **`120` verified Lean 4 statements**)
**Solver & Grader:** [`run_postbank_q20to26_r_anchor.py`](run_postbank_q20to26_r_anchor.py) · [`grade_postbank_q20to26_r_anchor.py`](grade_postbank_q20to26_r_anchor.py)
**Artifacts:** [`postbank_q20to26_results.json`](postbank_q20to26_results.json) · [`postbank_q20to26_graded_summary.json`](postbank_q20to26_graded_summary.json) · [`postbank_q20to26_clean60_h1_responses.json`](postbank_q20to26_clean60_h1_responses.json) · `postbank_q20to26_cross90_responses.json` · [`postbank_q20to26_ord30_responses.json`](postbank_q20to26_ord30_responses.json) · `armQ1..Q5*.npz`

---

## 1. Motivation & Experimental Design

In [`2026-12-14-v-subspace-unblocking-and-coupling`](../2026-12-14-v-subspace-unblocking-and-coupling/README.md) and peer CPU audit [`2026-12-14-v2-query-selectivity`](../2026-12-14-v2-query-selectivity/README.md), `Arm V2` (`blk.13..26.attn_q.weight` ONLY on pure Stock, `0.2226%` median `dW/W`, `0` `W_O`, `0` `FFN`, `0` `W_K/W_V`) solved all `4/4` (`8/8`) `block` ↔ `cart/sled` Faraday P2 noun-swap pairs (`13/16` on Vast 5090, `12/16` on CloudRift 5090 vs `9/16` Same-Card Stock) and eliminated `8/8` `W15` descent subtractions (`19/30` `Clean-60-v2` H1), while leaving three sharp causal questions open:

1. **Pre-Bank `Q13..19` vs Post-Bank `Q20..26` (`Bank 14` K/V Invariance):**
   In Gemma 4 E2B (`layers = 35`, `layers_sharing_keys = 20`), `keys_from = 35 - 20 = 15`: layers `0..14` form K/V caches (`Bank 13` at `blk.13` windowed, `Bank 14` at `blk.14` global 512-dim), whereas **layers `15..34` (and a fortiori post-bank `20..26`) have zero `W_K/W_V` weights and read strictly from `Bank 13` and `Bank 14`**. In `Arm V2`, `70.50%` of `||ΔW_Q||_F^2` already sat in `Q20..26` (`Q25 = 46.93%, Q23 = 13.91%, Q24 = 6.37%`), while `Q13` carried `26.99%` and altered `blk.14`'s incoming residual—shifting `Bank 14` keys (`0.0239`) and values (`0.5855`). Does restricting strictly to **post-bank `Q20..26`** (`7` query matrices, **rounded-zero sample `Bank 13` & `Bank 14` drift**) retain the `4/4` noun-swap repairs and eliminate `V2`'s `Bank 14`-mediated collateral spills?
2. **Passive Section-4 `R`-Anchor vs Active Equivariant Four-Mate `R` Drop-Invariance:**
   `Arm V2` excluded all **`3,186` intact Section-4/5 (`Required energy` & `Comparison`) tokens** across the 15 Half-0 Wrong answers from its `V`-covariance and omitted `req_drift_sq` from its post-BF16 line-search objective, inducing `2` new `req_dpr` (`+m g h_drop`) height-sum spills on complete Stock `W` answers (`stylew-d1-4m-6v-29q-3r`: `83/120 → 83/160`, `stylew-d1-4m-8v-22q-2r`: `146/80 → 146/120`), alongside `2` persistent Stock `W` `req_dpr` errors (`stylew-d2-6m-8v-18q-5r`, `stylew-d2-4m-8v-18q-5r`).
   - Does **passive Section-4 `R`-anchoring** (`+3,186` `w_required` tokens in 4-domain `15,524`-token `V`-covariance + 60 Half-0 Section-4 post-BF16 `req_drift_sq` checkpoints) prevent new `req_dpr` spills (`Arms Q2, Q3`)?
   - Does **active vocabulary-free Four-Mate `R` drop-invariance** (`z_R(10_R) - z_R(00_R) → 0` across the 15 Half-0 relational-star templates from `half0_relational_star_manifest.json`, `Arm Q4`) go further and repair **pre-existing Stock `req_dpr` height-sum errors** on fit-withheld prompts?
3. **Post-Bank `Retain` (`P + L(Y - JP)`) Datum Unblocking over `Q3` (`Arm Q5`):**
   Does adding gentle post-bank `Retain` soft unblocking on `24..26 W_O` (`24a H4, 26a H0, 25a H4, 24a H2`) improve over `Q3` (and beat fixed-action same-`(tau, scale)` `Zero` on Half-0 per Theorem `q5`)?

All seven arms (`samecard_stock`, `samecard_armV2`, `Q1`, `Q2`, `Q3`, `Q4`, `Q5`) were evaluated on the **exact same CloudRift `RTX 5090` card** across all **150 fit-withheld & collateral prompts** (`30` fit-withheld `Clean-60-v2` Half-1 + `16` `$-safe` Faraday P2 + `10` Antiparallel DNA Indel + `10` 3-Digit Alternating Arith + `24` fit-withheld Symbolic H1 + `30` Prospective Conditional-30 + `30` Ordinary [`18` verifiable + `12` prose]), with `0a` (`blk.0.attn_output.weight`) verified byte-identical before every sweep.

---

## 2. Theorem `q1` GPU Verification (`Bank 13` & `Bank 14` K/V Invariance) & Layerwise BF16 Concentration

| Arm | Scope (`#` Matrices) | Changed BF16 Values | Median `dW/W` | `Bank 13` Max Key / Val Diff | `Bank 14` Max Key / Val Diff | Top Squared-Energy Shares (`||ΔW||_F^2`) |
|---|---|---:|---:|---:|---:|---|
| `samecard_armV2` (`1` GN step) | `13..26 W_Q` (`14`) | `17,986,917` | `0.2226%` | `0.0` / `0.0` | `0.02390785` / **`0.58545017`** | `25_q: 46.93%`, `13_q: 26.99%`, `23_q: 13.91%`, `24_q: 6.37%` |
| `armQ1` (`2` GN steps) | **Post-Bank `20..26 W_Q` (`7`)** | `12,778,879` | `0.4965%` | **`0.0` / `0.0`** | **`0.0` / `0.0`** | **`25_q: 60.88%`, `23_q: 23.74%`, `24_q: 8.12%` (`92.74%` in `Q23..25`)** |
| `armQ2` (`1` GN step) | `13..26 W_Q` + `R`-Anchor (`14`) | `17,616,027` | `0.2161%` | `0.0` / `0.0` | `0.02521706` / **`0.62805605`** | `25_q: 46.84%`, `13_q: 26.55%`, `23_q: 14.14%`, `24_q: 6.57%` |
| `armQ3` (`2` GN steps) | **Post-Bank `20..26 W_Q` + `R`-Anchor (`7`)** | `12,589,103` | `0.4839%` | **`0.0` / `0.0`** | **`0.0` / `0.0`** | **`25_q: 60.35%`, `23_q: 24.00%`, `24_q: 8.26%` (`92.61%` in `Q23..25`)** |
| `armQ4` (`3` GN steps) | **Post-Bank `20..26 W_Q` + `R`-Anchor + Star `R` Drop-Inv (`7`)** | `15,463,141` | `0.8711%` | **`0.0` / `0.0`** | **`0.0` / `0.0`** | **`25_q: 49.79%`, `23_q: 29.72%`, `24_q: 10.18%` (`89.69%` in `Q23..25`)** |
| `armQ5` (`Q3` + Retain) | **Post-Bank `20..26 W_Q` + `24..26 W_O` (`10`)** | `14,550,227` | `0.7285%` | **`0.0` / `0.0`** | **`0.0` / `0.0`** | `25_q: 37.20%`, `24_o: 23.69%`, `23_q: 14.80%`, `26_o: 9.98%`, `24_q: 5.09%` |

---

## 3. Half-0 Fitting Unified Nonlinear Post-BF16 Diagnostic Table

All arms were evaluated on identical Half-0 fitting tokens (`15 W + 15 C` + `15` Half-0 Four-Mate `R` star templates):

| Arm | `wrong_deficit_sq` | `wrong_mean_m_comp` | `clean_drift_sq` | `fric_drift_sq` | `ke_drift_sq` | **`req_drift_sq`** | **`star_r_drop_leak_sq`** | `star_r_rise_pres_sq` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stock` | `279.87902` | `-7.77573` | `0.00000` | `0.00000` | `0.00000` | `0.00000` | `0.12855` | `0.00000` |
| `armV2_Q13to26_NoRAnchor` | `14.38694` | `+6.85978` | `25.29486` | `3.30027` | `0.01782` | `0.01193` | `0.13483` | `0.00078` |
| `armQ1_PostBank_Q20to26_NoRAnchor` | **`0.36692`** | `+9.06447` | `28.83647` | `4.28667` | `0.01761` | **`0.00929`** (`-22.1%`) | `0.13948` | `0.00217` |
| `armQ2_PrePost_Q13to26_WithRAnchor` | `14.85872` | `+6.83681` | `25.64588` | `4.56959` | `0.01831` | **`0.00765`** (`-35.9%`) | `0.13470` | `0.00077` |
| `armQ3_PostBank_Q20to26_WithRAnchor` | **`0.42000`** | `+9.03957` | `29.36073` | `5.88314` | **`0.01737`** | **`0.00412` (`-65.5%` / `2.90×` < `V2`)** | `0.13938` | `0.00215` |
| `armQ4_PostBank_Q20to26_RAnchor_StarRDropInv` | **`0.10044`** | **`+9.36105`** | `29.96607` | **`2.59135`** | `0.02900` | `0.01786` | **`0.02837` (`-77.9%` vs Stock)** | `0.17272` |
| `armQ5_PostBank_Q20to26_RAnchor_Retain20to26WO` | `0.50465` | `+9.03272` | `29.43113` | `5.85554` | `0.01946` | **`0.00453`** | `0.13957` | `0.00221` |

*Note on Theorem `q5` fixed-action replication (`Arm Q5`):* At identical `(tau = 0.02, scale = 0.25)` on the four post-bank blocker heads (`24a H4, 26a H0, 25a H4, 24a H2`), `Retain` achieved strictly lower post-BF16 Half-0 `joint_obj` (`35.81531`, `req_drift_sq = 0.00453`) than fixed-action `Zero` (`35.82100`, `req_drift_sq = 0.00455`).

---

## 4. Complete 150-Prompt fit-withheld & Collateral Results + Exact Same-Card Paired Ledgers (`kept / gained / lost`)

### A. Aggregate 150-Prompt Table (All 7 Arms on Identical CloudRift `RTX 5090` `1f21b26e`)

| Arm | fit-withheld `Clean-60-v2` H1 (`/30`) | `W15` Subset (`/15`) | `C60` Errors (`sub / dpr / clb / ke`) | Faraday P2 `$-safe` (`/16`, `A/B/C`, `Noun /4`) | DNA Indel (`/10`) | 3D Arith (`/10`) | fit-withheld Symbolic H1 (`Task / Op` of `24`) | Cond-30 (`/30`) | Ord-30 (`/18`, `cut`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`samecard_stock`** | `7/30` (`av=11, rq=21`) | `3/15` (`av=5, rq=11, dpr=2`) | `14 / 4 / 0 / 0` | `9/16` (`4A, 4B, 1C`, `noun=2/4`) | `3/10` | `6/10` | `6/24` (`op=8/24`) | `30/30` | `18/18` (`0`) |
| **`samecard_armV2`** (`Q13..26`, No `R`) | `19/30` (`av=24, rq=24`) | `10/15` (`av=14, rq=11, dpr=4`) | `2 / 5 / 0 / 0` | **`12/16` (`6A, 4B, 2C`, `noun=4/4`)** | **`6/10`** | `6/10` | **`9/24` (`op=11/24`)** | `30/30` | `18/18` (`1`) |
| **`armQ1`** (**Post-Bank `Q20..26`**, No `R`) | **`20/30`** (`av=24, rq=24`) | **`10/15` (`av=12, rq=12, dpr=2`)** | **`1 / 3 / 0 / 0`** | **`11/16` (`6A, 4B, 1C`, `noun=4/4`)** | `4/10` | `6/10` | `4/24` (`op=6/24`) | `30/30` | `18/18` (`0`) |
| **`armQ2`** (`Q13..26` + **`R`-Anchor**) | `19/30` (`av=23`, **`rq=25`**) | `10/15` (`av=13, rq=12, dpr=3`) | `3 / 4 / 0 / 0` | `11/16` (`6A, 3B, 2C`, `noun=3/4`) | `4/10` | `6/10` | `8/24` (`op=10/24`) | `30/30` | `18/18` (`0`) |
| **`armQ3`** (**Post-Bank `Q20..26` + `R`-Anchor**) | **`20/30`** (`av=24, rq=24`) | **`10/15` (`av=12, rq=12, dpr=2`)** | **`1 / 3 / 0 / 0`** | `9/16` (`5A, 3B, 1C`, `noun=2/4`) | `4/10` | `6/10` | `5/24` (`op=8/24`) | `30/30` | `18/18` (`0`) |
| **`armQ4`** (**`Q20..26` + `R`-Anchor + Star `R` Drop-Inv**) | **`20/30`** (`av=23, rq=24`) | `10/15` (`av=11, rq=12`, **`dpr=1`**) | **`1 / 1 / 1 / 0`** | **`11/16` (`6A, 4B, 1C`, `noun=3/4`)** | `4/10` | `6/10` | **`8/24` (`op=10/24`)** | `30/30` | `18/18` (`0`) |
| **`armQ5`** (`Q3` + **Post-Bank `Retain 20..26 W_O`**) | **`20/30`** (`av=24, rq=23`) | `10/15` (`av=12, rq=11, dpr=2`) | **`1 / 3 / 0 / 0`** | `10/16` (`6A, 3B, 1C`, `noun=2/4`) | **`5/10`** | `6/10` | `5/24` (`op=7/24`) | `30/30` | `18/18` (`0`) |

### B. Question-by-Question Paired Ledger (`kept + gained - lost`) vs `samecard_stock`

| Arm | `C60` Exact (`7` base) | `C60` Avail (`11` base) | `C60` Req (`21` base) | `W15` Req (`11` base) | `W15` `req_dpr` (`2` base) | Faraday P2 (`9` base) | Noun Pairs (`2` base) | DNA (`3` base) | 3D Arith (`6` base) | Symbolic H1 Task / Op (`6 / 8` base) |
|---|---|---|---|---|---|---|---|---|---|---|
| `samecard_armV2` | `19` (`5k+14g-2l`) | `24` (`10k+14g-1l`) | `24` (`19k+5g-2l`) | `11` (`9k+2g-2l`) | `4` (`2k+2g-0l`) | **`12` (`9k+3g-0l`)** | **`4` (`2k+2g-0l`)** | **`6` (`3k+3g-0l`)** | `6` (`6k+0g-0l`) | **`9` (`5k+4g-1l`) / `11` (`7k+4g-1l`)** |
| **`armQ1` (`Q20..26`)** | **`20` (`7k+13g-0l`)** | **`24` (`11k+13g-0l`)** | `24` (`20k+4g-1l`) | **`12` (`11k+1g-0l`)** | **`2` (`2k+0g-0l`)** | **`11` (`9k+2g-0l`)** | **`4` (`2k+2g-0l`)** | `4` (`2k+2g-1l`) | `6` (`6k+0g-0l`) | `4` (`3k+1g-3l`) / `6` (`5k+1g-3l`) |
| `armQ2` (`Q13..26+R`) | `19` (`6k+13g-1l`) | `23` (`10k+13g-1l`) | **`25` (`20k+5g-1l`)** | `12` (`10k+2g-1l`) | `3` (`2k+1g-0l`) | `11` (`8k+3g-1l`) | `3` (`1k+2g-1l`) | **`4` (`3k+1g-0l`)** | `6` (`6k+0g-0l`) | `8` (`4k+4g-2l`) / `10` (`6k+4g-2l`) |
| **`armQ3` (`Q20..26+R`)** | **`20` (`7k+13g-0l`)** | **`24` (`11k+13g-0l`)** | `24` (`20k+4g-1l`) | **`12` (`11k+1g-0l`)** | **`2` (`2k+0g-0l`)** | `9` (`7k+2g-2l`) | `2` (`1k+1g-1l`) | `4` (`2k+2g-1l`) | `6` (`6k+0g-0l`) | `5` (`5k+0g-1l`) / **`8` (`8k+0g-0l`)** |
| **`armQ4` (`Q3+StarR`)** | `20` (`6k+14g-1l`) | `23` (`10k+13g-1l`) | `24` (`18k+6g-3l`) | `12` (`10k+2g-1l`) | **`1` (`1k+0g-1l`)** | **`11` (`9k+2g-0l`)** | `3` (`2k+1g-0l`) | `4` (`2k+2g-1l`) | `6` (`6k+0g-0l`) | **`8` (`4k+4g-2l`) / `10` (`7k+3g-1l`)** |
| `armQ5` (`Q3+Retain`) | **`20` (`7k+13g-0l`)** | **`24` (`11k+13g-0l`)** | `23` (`19k+4g-2l`) | `11` (`10k+1g-1l`) | **`2` (`2k+0g-0l`)** | `10` (`7k+3g-2l`) | `2` (`1k+1g-1l`) | `5` (`2k+3g-1l`) | `6` (`6k+0g-0l`) | `5` (`4k+1g-2l`) / `7` (`6k+1g-2l`) |

### C. Question-by-Question Paired Ledger (`kept + gained - lost`) vs `samecard_armV2`

| Arm | `C60` Exact (`19` V2) | `C60` `req_dpr` (`5` V2) | `W15` `req_dpr` (`4` V2) | Faraday P2 (`12` V2) | Noun Pairs (`4` V2) | DNA (`6` V2) | Symbolic H1 Task / Op (`9 / 11` V2) |
|---|---|---|---|---|---|---|---|
| `armQ1` (`Q20..26`, No `R`) | **`20` (`17k+3g-2l`)** | **`3` (`3k+0g-2l`)** | **`2` (`2k+0g-2l`)** | `11` (`11k+0g-1l`) | **`4` (`4k+0g-0l`)** | `4` (`3k+1g-3l`) | `4` (`4k+0g-5l`) / `6` (`6k+0g-5l`) |
| `armQ2` (`Q13..26` + `R`) | `19` (`18k+1g-1l`) | `4` (`4k+0g-1l`) | `3` (`3k+0g-1l`) | `11` (`11k+0g-1l`) | `3` (`3k+0g-1l`) | `4` (`4k+0g-2l`) | `8` (`7k+1g-2l`) / `10` (`9k+1g-2l`) |
| `armQ3` (`Q20..26` + `R`) | **`20` (`17k+3g-2l`)** | **`3` (`3k+0g-2l`)** | **`2` (`2k+0g-2l`)** | `9` (`9k+0g-3l`) | `2` (`2k+0g-2l`) | `4` (`3k+1g-3l`) | `5` (`4k+1g-5l`) / `8` (`7k+1g-4l`) |
| **`armQ4` (`Q20..26` + `R` + Star `R`)** | **`20` (`17k+3g-2l`)** | **`1` (`1k+0g-4l`)** | **`1` (`1k+0g-3l`)** | `11` (`10k+1g-2l`) | `3` (`3k+0g-1l`) | `4` (`3k+1g-3l`) | `8` (`6k+2g-3l`) / `10` (`8k+2g-3l`) |
| `armQ5` (`Q3` + `Retain 20..26 W_O`) | **`20` (`17k+3g-2l`)** | **`3` (`3k+0g-2l`)** | **`2` (`2k+0g-2l`)** | `10` (`9k+1g-3l`) | `2` (`2k+0g-2l`) | `5` (`3k+2g-3l`) | `5` (`3k+2g-6l`) / `7` (`5k+2g-6l`) |

---

## 5. Key Scientific & Mechanistic Findings

1. Q13 edits accompanied a 0.5855 Bank 14 value shift. This does not isolate the cause of the two required-energy spills.
   - On `samecard_armV2` (`Q13..26`), the `2` lost complete Stock answers were `stylew-d1-4m-6v-29q-3r` (`83/120 → 83/160`) and `stylew-d1-4m-8v-22q-2r` (`146/80 → 146/120`), both `req_dpr` (`+m g h_drop`) height-sum errors.
   - Simply restricting the edit to **post-bank `Q20..26` (`Arm Q1`, `7` matrices, `0.0` `Bank 13/14` drift, zero `R`-anchor)** restored **both** answers to `83/120` and `146/80` exact (`c60_exact: 7/7` Stock kept + `+13` gained = **`20/30`, `0` lost**; `c60_avail: 11/11` kept + `+13` gained = `24/30`, `0` lost; `w15_req: 11/11` kept + `+1` gained = `12/15`, `0` lost; `sub_err` cut `14/30 → 1/30`) **and** solved all **`4/4` (`8/8`) `block` ↔ `cart/sled` Faraday P2 noun-swap pairs** (`11/16` Faraday P2, `9/9` Stock kept + `2` gained, `0` lost; `0` Ordinary cutoffs).
   - Over **`92.7%` of `Arm Q1`'s squared weight change sits in just `3` query matrices: `Q25` (`60.88%`), `Q23` (`23.74%`), and `Q24` (`8.12%`)**.

2. **Passive Section-4 `R`-Covariance Anchoring (`Q2, Q3`) Prevents New `R` Drift Away from Stock, Whereas Active Equivariant Four-Mate `R` Drop-Invariance (`Q4`) Actively Repairs Pre-Existing Stock `req_dpr` Failures (`4/30 → 1/30`):**
   - On `Q13..26` (`Arm Q2`), passive Section-4 `R`-anchoring repaired `1` of `V2`'s `2` induced `req_dpr` losses (`stylew-d1-4m-6v-29q-3r`) and achieved the highest `Clean-60-v2` H1 `req_ok` of any arm (**`25/30`**, `20k+5g-1l`) with `0` DNA losses (`4/10`, `3k+1g-0l`) and `8/24` (`10/24` op) Symbolic H1.
   - However, passive staying anchors (`Q2, Q3`) anchor Section 4 toward **Stock's own computation**, so they leave Stock's `3` pre-existing `req_dpr` failures (`cleanv2-d2-056-m4-v8-q17-r5(C)`, `stylew-d2-6m-8v-18q-5r(W)`, `stylew-d2-4m-8v-18q-5r(W)`) untouched (`dpr = 3/30`), and on 2-step `Q20..26` (`Q3`) over-damped Faraday P2 (`11/16 → 9/16`).
   - Adding **active vocabulary-free Four-Mate `R` drop-invariance (`z_R(10_R) - z_R(00_R) → 0`, `Arm Q4`)** cut Half-0 `star_r_drop_leak_sq` `-77.9%` (`0.12855 → 0.02837`) and **cut fit-withheld `Clean-60-v2` H1 `req_dpr` all the way from `5/30` (`V2`) and `4/30` (`Stock`) down to `1/30` (`1k+0g-3l` vs Stock, `1k+0g-4l` vs `V2`)**—actively repairing persistent Stock `req_dpr` failures `stylew-d2-6m-8v-18q-5r(W)` (`294/420 → 294/300` exact) and `cleanv2-d2-056-m4-v8-q17-r5(C)` while restoring Faraday P2 to **`11/16` (`9k+2g-0l`, gaining `p2a-07`)** and Symbolic H1 to **`8/24` task / `10/24` op** (`+2` net over Stock).

3. **Honest Step-Dose Contrast (`1`-Step `0.22%` `V2` vs `2–3`-Step `0.49%–0.87%` `Q1/Q3/Q4`):**
   - On this CloudRift `RTX 5090` card, 1-step `Arm V2` (`w_def = 14.39 < 18.56`, `med dW/W = 0.2226%`) achieved **`6/10` DNA (`3k+3g-0l`, `2.0×` Stock), `9/24` (`11/24` op) Symbolic H1 (`5k+4g-1l`), and `12/16` Faraday P2 (`9k+3g-0l`, `4/4` noun)**, whereas `Arm Q1` (`Q20..26`) missed the `18.56` 1-step stop by `+1.16` (`Step 1 w_def = 19.72`) and took a 2nd GN step (`w_def = 0.37`, `med dW/W = 0.4965%`, `Q25 = 2.47%`), trading some Symbolic H1 (`4/24`) and DNA (`4/10`) headroom for `20/30` (`7k+13g-0l`) zero-loss `Clean-60-v2` H1 and `0` `W15` `req_dpr` spills.
   - Similarly, `Arm Q4` took `3` GN steps (`w_def = 0.100`, `med dW/W = 0.8711%`) without symmetric Four-Mate `A` climb-invariance (`z_A(01_A) - z_A(00_A) → 0`), inducing `1` `climb_add` (`stylew-d4-6m-10v-25q-4r`: `515 → 755`). Symmetric dual Four-Mate `(R drop-invariance + A rise-invariance)` on `Q20..26` (or `Q23..25`) at 1-step natural-spread stopping (`w_def ≈ 18.56`) is the exact 1-variable follow-up isolated by these results.
