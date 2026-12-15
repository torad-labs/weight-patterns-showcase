# Track I-D Evaluation: `layerwise-harmony-clean60-v6-69core-stock-zero-dz` (`layerwise-harmony/6`)

[December 14 science correction](../../../records/retrospectives/2026-12-14-science-erratum.md) · /6 with Clean-60-v2 remains the reference. Harmony compares methods; X-Ray/V/Q/S/C/B are exploratory. H1 and P2 are repeatedly inspected development panels, not external confirmation. Brackets mean kept/gained/lost. P2 totals in the historical tables use the recorded adjustment unless explicitly labelled raw; see the ledger for both.

**Completed:** December 13, 2026, 10:22 PM CT (training completed naturally at 9:23 PM CT after 9 open-ended passes; 6-stage same-card evaluation completed on CloudRift `RTX 5090` `opaque-007`, zero heavy compute on `local-workstation`).
**Artifacts:**
- Run record: `studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v6-69core-stock-zero-dz/{declaration.json,result.json}`
- Selected checkpoint (`best_step = 7`): `working/best.gguf` (`SHA-256: db85bdb4a91b8de116acb9f5b74d285c925a593ec8804b98174cec516a5fc259`, `53/69` core output matrices changed, `532/532` non-core69 tensors bit-identical to Stock)
- Terminal checkpoint (`final_step = 9`): `working/current.gguf` (`SHA-256: 17167bc802a084f868eac56dddd17152a5b3fcb3a470a558b234a3566505f5b1`, `54/69` core output matrices changed, global Frobenius delta cosine `0.98326` vs Pass 7)
- Complete evaluation records: `records/development/2026-12-13-track1d-v6-stock-zero-dz-eval/{summary.json,identical_tokens_unseen.json,clean60_responses.json,ordinary_responses.json,cross_domain_90_responses.json}`

---

## 1. Purpose: Strict 1-Variable Isolation of Dead-Zone Radius (`r_dz = 0` vs `r_dz = r_hull > 0`) at Fixed Stock Anchor & Floored Ridge (`λ ≥ 0.1`)

Track I-C (`layerwise-harmony-clean60-v5-69core-floored-ridge`, `clean_bg_anchor_mode = "stock_loo_deadzone"`, `λ ∈ [0.1, 1.0, 10.0, 100.0]`) reached `+53.22%` fit-withheld Half-1 manifold-tube closure, `21/30` fit-withheld `Clean-60-v2` greedy repairs, and `10/16` Faraday P2 (`sub_err = 0`), while keeping elevated clean/background drift (`right_rms = 0.0910`) and `1–2/10` DNA Indel. Because Track I-C eliminated sub-`0.1` ridges without reducing `right_rms`, two confounded explanations remained between Track I-A (`v3`, `pass_recentered_zero`: `r_dz = 0` re-centered to the current pass) and Track I-C (`v5`, `stock_loo_deadzone`: `r_dz = r_hull > 0` anchored to Stock):
1. **Dead-zone slack (`r_dz > 0` vs `r_dz = 0`):** allowing clean and Prose-8 representations to drift freely inside the LOO hull radius `r_hull` (`j3`) before Clean+Prose-8 Fisher applies restoring pressure; or
2. **Stock-anchoring vs pass-re-centering:** anchoring clean/background residuals to fixed Stock vs re-centering `r_c = 0` each pass.

Track I-D (`v6`) changed **one single parameter** relative to Track I-C (`v5`):
- `clean_bg_anchor_mode`: `"stock_loo_deadzone"` (`r_dz = r_hull > 0`) $\to$ **`"stock_zero_deadzone"` (`r_dz = 0` anchored strictly to fixed Stock)**, keeping `core69_output_only`, `manifold_tube`, `prose-8- multi-context Fisher`, and `ridge_grid = [0.1, 1.0, 10.0, 100.0]` unchanged.

---

## 2. Four-Run `69`-Core Isolation Summary (`v3` vs `v4` vs `v5` vs `v6`)

| Metric | Same-Card Stock | Track I-A (`v3`, `pass_recentered_zero`, P2/P4) | Track I-B (`v4`, `stock_loo_deadzone`, P3/P5) | Track I-C (`v5`, `stock_loo_deadzone` + `λ≥0.1`, P5/P7) | **Track I-D (`v6`, `stock_zero_deadzone` + `λ≥0.1`, P7 / P9)** |
|---|---:|---:|---:|---:|---:|
| Control C1 (`0a` max turn / gain diff) | `0.0 / 0.0` | `0.0 / 0.0` | `0.0 / 0.0` | `0.0 / 0.0` | **`0.0 / 0.0`** |
| Sub-`0.1` ridges selected (all passes) | — | `20` (P1) | `21` (P1) | `0` | **`0`** (`38..6` at `λ = 100`) |
| fit-withheld Half-1 manifold-tube excess closed | `0.0%` | `+40.17%` / `+44.91%` | `+50.22%` / `+52.39%` | `+53.22%` / `+52.68%` | **`+36.62%` (P7) / `+37.82%` (P9)** |
| fit-withheld Half-1 convex-hull sq-err closed | `0.0%` | `+21.46%` | `+27.14%` | `+27.93%` | **`+20.67%` (P7) / `+21.26%` (P9)** |
| fit-withheld Half-1 donor-mean sq-err closed (`H0→H1` transfer) | `0.0%` | `+19.1%` | `+23.4%` | `+24.6%` (`91.0%`) | **`+17.64%` (`89.0%` of `+19.82%` H0)** |
| Word-conditioned fit-withheld Half-1 separation (`9,999` perms) | `0.0` | `+0.0259` (`p=1e-4`) | `+0.0399` (`p=1e-4`) | `+0.0386` (`p=1e-4`) | **`+0.0269` (`p = 0.0001`)** |
| **fit-withheld Half-1 Clean (`right`) step RMS / turn** | `0.0000` | `0.0652` (P2) | `0.0910` (P3) | `0.0910` (P5) | **`0.0580` (P7) / `0.0578` (P9)** |
| **Selectivity (`active_wrong / right` RMS)** | — | `2.05×` | `1.88×` | `1.90×` | **`2.08×` (P7) / `2.14×` (P9)** |
| **Ordinary-30 verifiable exact / response RMS spillover** | `18/18` (`0.0`) | `18/18` (`0.0398`) | `18/18` (`0.0569`) | `18/18` (`0.0573`) | **`18/18` (`0.0370` resp / `0.0345` prompt)** |
| **Clean-60-v2 fit-withheld Half-1 greedy complete** | `7/30` | `14/30` | `21/30` | `21/30` | **`19/30` (P7, `29/30` verdict) / `16/30` (P9)** |
| **Prospective Conditional-30 full exact** | `30/30` | `30/30` | `30/30` | `30/30` | **`30/30` (P7 & P9)** |
| **Zero-shot DNA Indel (`10` cases)** | `3/10` (`4/10` arch) | `7/10` | `1/10 → 2/10` | `1/10 → 2/10` | **`3/10` (P7 & P9 — 0 loss vs same-card Stock)** |
| **Non-frame 3-Digit Alternating Arith (`10` cases)** | `6/10` | `5/10` | `5/10` | `6/10` | **`5/10` (P7) / `6/10` (P9)** |
| **fit-withheld Symbolic Half-1 (`24` cases, task / `M_op_ok`)** | `6/24` (`8/24` op) | `6/24` | `6/24` | `6/24` (`3/12` pairs) | **`8/24` (`10/24` op, P7) / `7/24` (`10/24` op, P9)** |
| **Faraday P2 (`16` cases: Tier A `8`, B `4`, C `4`)** | `9/16` (`4A,4B,1C`, `sub=2,clb=0`) | `8/16 → 9/16` (`clb=2→4`) | `9/16 → 8/16` (`clb=2→1`) | `9/16 → 10/16` (`sub=0,clb=1`) | **`6/16` (P7, `sub=3,clb=0`) / `8/16` (P9, `sub=0,clb=0`)** |

---

## 3. What Track I-D Resolves — And Why It Closes the 69-Matrix Trajectory-Tube Series

- Harmony v1 met 66/66 state criteria while greedy physics fell 7/30 → 0/30. That state criterion was insufficient. v6 P7 (selected) = **36.62%** closure, **0.0580** right drift, **19/30** Clean, **6/16** P2. P9 (terminal) = **37.82%**, **0.0578**, **16/30**, **8/16**. Drift fell **36.5%** from 0.0910, not to zero. v7 was prepared, not executed.
2. **Why `core69_output_only` trajectory-tube matching hits a structural ceiling between `v5` and `v6`:**
   - With `r_dz = 0` across all 69 output matrices (`0f..34f`), strict Stock pinning selects `λ = 100.0` on `38/52` (Pass 1) to `13/13` (Pass 9) written blocks, braking tube closure to `+36.62%..+37.82%` (`Pass 7` still leaves `3` `sub_err` on Faraday P2; `Pass 9` reaches `sub_err = 0, climb_add = 0` and `6/8` Tier A).
   - Yet even under `r_dz = 0`, fitting all 69 matrices from layer `0` to `34` **still modifies early `KE_i` arithmetic layers (`0..12`)** (`p2a-01` computes `KE_i = 18` instead of `36` before applying exact `+ 40 - 15 = 43/60`), **and never activates on Tier C narrative phrasings (`0/4` at Pass 9)** because Tier C expresses the problem as a `PE_1 + KE_1 = PE_2 + KE_2` conservation table rather than `Clean-60-v2`'s `E_1 = E_i ± mgh` trajectory, while `core69_output_only` freezes `100%` of `Q` and `K` receiver matrices and leaves downstream late-attention blockers (`24a H7`, `32a H4`, `34a H3`) intact.
3. **Next Step (`2026-12-13-capability-signal-blockage-xray`):** Rather than running another 69-matrix state-tube variant, we pivot directly to surgical capability-signal unblocking and receiver coupling (dropping `0..12` `KE_i` edits and `20..34` opposing late `O` edits, isolating `13..19 O` routing, and projecting out active downstream blocking heads).
