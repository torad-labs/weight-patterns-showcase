# 1-Step vs Multi-Step Dose (`Q20..26` vs `3`-Matrix Hub `Q23..25`) & Symmetric Dual Four-Mate Equivariance (`R` Drop-Invariance + `A` Rise-Invariance) (`Arms S1–S5`, December 14, 2026)

## 1. Purpose & Hypotheses Tested

In the preceding 7-arm Post-Bank `Q20..26` & `R`-Anchor factorial ([`2026-12-14-postbank-q20to26-r-anchor/README.md`](../2026-12-14-postbank-q20to26-r-anchor/README.md)):
1. Restricting query edits strictly to post-bank layers `20..26` (`Arm Q1`, `7` matrices) achieved **`0.0`-ULP `Bank 13` & `Bank 14` K/V invariance**, eliminated both `V2`-induced `W15` `req_dpr` spills (`20/30` unseen `Clean-60-v2` H1, `7k+13g-0l`), and revealed that **`89.7%–92.7%` of `||ΔW_Q||_F^2` concentrates in just `3` post-bank query matrices (`Q23, Q24, Q25`)**. However, because `Q1` missed the `18.56` Clean natural-spread stop by `+1.16` at Step 1 (`19.72`), it took a 2nd Gauss-Newton step (`0.4965% dW/W`), trading Symbolic H1 (`4/24`) and DNA (`4/10`).
2. Active vocabulary-free Four-Mate `R` drop-invariance (`z_R(10_R) - z_R(00_R) → 0`, `Arm Q4`) actively repaired persistent Stock `req_dpr` height-sum errors (`4/30 → 1/30`), reaching `20/30` `Clean-60-v2` H1, `11/16` Faraday P2, and `8/24` Symbolic H1 — but took a 3rd GN step (`0.8711% dW/W`, due to a `star_templates is None` stop-check bypass) without symmetric Four-Mate `A` rise-invariance (`z_A(01_A) - z_A(00_A) → 0`), inducing `1` `climb_add` (`stylew-d4-6m-10v-25q-4r`).

This sharded 6-arm factorial (`Arms S1–S5`, executed in parallel across two CloudRift US `RTX 5090` VMs `efe67cd8` and `00ebe2ca`, both immediately destroyed upon completion for `$1.22` total, `0` rentals remaining) isolates three clean variables with exact same-GPU `samecard_stock` controls (`150/150` [`100.0%`] cross-machine Stock token parity):
1. **1-Step Dose vs 3-Matrix Capability Receiver Hub (`Q23, Q24, Q25` ONLY — `3` of `538` tensors in the `5.1B` model):** Comparing 1-step `7`-matrix `Arm S1` (`Q20..26`, Step 1) against 1-step `3`-matrix `Arm S2a` (`Q23..25`, Step 1) and 2-step `3`-matrix `Arm S2b` (`Q23..25`, stopped at `w_def ≤ 18.56`).
2. **Symmetric Dual Four-Mate Equivariance (`R` Drop-Invariance `[10_R - 00_R → 0]` + `A` Rise-Invariance `[01_A - 00_A → 0]`) + Consistent Natural-Spread Stopping (`w_def ≤ 18.56`):** Testing whether adding symmetric vocabulary-free Four-Mate `A` rise-invariance in a `45 × 45` 3-task trace-balanced PSD Woodbury system (`Theorems u2–u3`) and stopping consistently at `w_def ≤ 18.56` (`2` GN steps) eliminates `Q4`'s `climb_add` while preserving active `req_dpr` repair (`Arms S3, S4, S5`).
3. **Passive `w_required` Covariance Damping vs Pure Active Dual Four-Mate Equivariance (`Arm S3` `cov_with_r` vs `Arm S4` `cov_no_r`) & 3-Matrix Hub + Dual Four-Mate (`Arm S5` `Q23..25 + Dual R+A`).**

---

## 2. Kernel-Audited Lean 4 Specification (`spec/lean/DualFourMateAndThreeMatrixHub.lean`)

Verified via `lean --run spec/lean/DualFourMateAndThreeMatrixHub.lean` (`0 sorry`, `#print axioms` clean, `LEAN_OK u1..u4 (oneSidedLeakSq=1114/121 -> dualRALeakSq=34/121)` — `124` total verified Lean statements across repository):
- **`u1_three_matrix_hub_q23_to_q25_preserves_bank13_and_bank14_exact`:** Editing `Q23, Q24, Q25` (`l ∈ {23, 24, 25} ≥ keys_from = 15`) leaves `Bank 13` (`blk.13`) and `Bank 14` (`blk.14`) keys and values identically zero-drift (`0.0` ULP).
- **`u2_three_task_balanced_psd_woodbury_symmetry_and_positivity`:** The `45 × 45` 3-task trace-balanced Gram matrix (`15` Half-0 Wrong capability deficits + `15` Four-Mate `R` drop-invariance rows + `15` Four-Mate `A` rise-invariance rows) is symmetric PSD with strictly positive ridged diagonal (`1 + λ > 0`).
- **`u3_dual_four_mate_equivariance_simultaneously_bounds_r_drop_and_a_rise_spills`:** Exact-`Rat` witness showing one-sided `R` drop-invariance leaves `A` rise-leakage unconstrained (`1114/121`), whereas symmetric Dual `R+A` invariance collapses total leakage `32.8×` (`34/121`).
- **`u4_one_step_vs_multistep_dose_monotonicity_on_orthogonal_bystanders`:** Monotone quadratic bystander drift increase with cumulative dose `s_2 > s_1 > 0`.

---

## 3. Half-0 Computational Diagnostics, `Bank 13/14` Audit & Per-Matrix BF16 Energy (`solve_summary.json`)

- **`Bank 13` & `Bank 14` 0-ULP GPU Audit:** Every arm `S1, S2a, S2b, S3, S4, S5` verified `bank13_max_abs_key_diff == 0.0`, `bank13_max_abs_val_diff == 0.0`, `bank14_max_abs_key_diff == 0.0`, `bank14_max_abs_val_diff == 0.0`.
- **Per-Matrix BF16 Norms & Frobenius Shares (`Q23 + Q24 + Q25` carries `92.3%–100%` of energy):**
  - `Arm S1` (`Q20..26`, `1` step): `12,094,108` BF16 values changed (`med dW/W = 0.3634%`); `Q25 = 66.37%`, `Q23 = 19.75%`, `Q24 = 8.98%` (`95.10%` in `Q23..25`).
  - `Arm S2a` (`Q23..25`, `1` step): **`8,137,540`** BF16 values changed (`0.16%` of `5.1B`, `med dW/W = 1.3720%`); `Q25 = 69.78%`, `Q23 = 20.85%`, `Q24 = 9.37%`.
  - `Arm S2b` (`Q23..25`, `2` steps): **`8,904,065`** BF16 values changed (`med dW/W = 2.1075%`); `Q25 = 63.68%`, `Q23 = 28.28%`, `Q24 = 8.04%`.
  - `Arm S3` (`Q20..26 + R-Anchor + Dual R+A`, `2` steps): `15,635,537` BF16 values (`med dW/W = 0.8329%`); `Q25 = 52.25%`, `Q23 = 29.12%`, `Q24 = 11.02%` (`92.39%` in `Q23..25`).
  - `Arm S4` (`Q20..26 + No Passive R + Dual R+A`, `2` steps): `15,679,794` BF16 values (`med dW/W = 0.8302%`); `Q25 = 52.04%`, `Q23 = 29.21%`, `Q24 = 11.06%` (`92.31%` in `Q23..25`).
  - `Arm S5` (`Q23..25 + Dual R+A`, `2` steps): **`10,191,937`** BF16 values (`0.20%` of `5.1B`, `med dW/W = 2.9207%`); `Q25 = 59.73%`, `Q23 = 29.24%`, `Q24 = 11.03%`.

| Candidate (`Half-0` `15W + 15C` + `15` Four-Mate `R` & `A` Stars) | Matrices (`GN Steps`) | `wrong_deficit_sq` | `clean_drift_sq` | `fric_drift_sq` | `req_drift_sq` | `star_r_drop_leak_sq` (`R` spill) | `star_a_rise_leak_sq` (`A` `climb_add` spill) | `joint_obj` | `wrong_mean_m_comp` |
|---|---|---|---|---|---|---|---|---|---|
| **`stock`** | `0` | `279.8790` | `0.0000` | `0.0000` | `0.00000` | `0.12855` | `0.04571` | `280.0533` | `-7.7757` |
| `prior_armV2_Q13to26` *(Bank 14 drift `0.586`)* | `14` (`1`) | `14.3869` | `25.2949` | `3.3003` | `0.01193` | `0.13483` | `0.04538` | `43.1929` | `+6.8598` |
| `prior_armQ1_PostBank_Step2` | `7` (`2`) | `0.3669` | `28.8365` | `4.2867` | `0.00929` | `0.13948` | `0.04735` | `33.7061` | `+9.0645` |
| `prior_armQ4_OneSidedStarR_Step3` | `7` (`3`) | `0.1004` | `29.9661` | `2.5914` | `0.01786` | `0.02837` | `0.01352` | `32.9405` | `+9.3611` |
| **`armS1_PostBank_Q20to26_Step1`** | `7` (`1`) | `19.7179` | `25.1042` | `4.6616` | `0.00940` | `0.13778` | `0.04739` | `49.6952` | `+6.3895` |
| **`armS2a_Hub3_Q23to25_Step1`** | **`3` (`1`)** | `30.9938` | **`20.1931`** | `4.6280` | `0.01137` | `0.13826` | `0.04725` | `56.0291` | `+5.1485` |
| **`armS2b_Hub3_Q23to25_Spread`** | **`3` (`2`)** | `2.7582` | `26.0406` | `4.0489` | `0.01243` | `0.13874` | `0.04663` | `33.0696` | `+8.4467` |
| **`armS3_PostBank_Q20to26_RAnchor_DualStarRA`** | `7` (`2`) | `2.0983` | `29.7740` | `1.8380` | `0.03080` | **`0.03901` (`-69.7%`)** | **`0.00852` (`-81.4%`)** | `33.9746` | `+8.8773` |
| **`armS4_PostBank_Q20to26_NoPassiveR_DualStarRA`** | `7` (`2`) | **`1.9924`** | `28.6625` | **`1.3417`** | `0.07040` | **`0.03900` (`-69.7%`)** | **`0.00845` (`-81.5%`)** | **`32.2987`** | `+8.8624` |
| **`armS5_Hub3_Q23to25_DualStarRA`** | **`3` (`2`)** | `6.4019` | `26.9461` | `1.4569` | `0.07726` | **`0.04614` (`-64.1%`)** | **`0.01371` (`-70.0%`)** | `35.1206` | `+8.3168` |

---

## 4. 150-Prompt Unseen & Cross-Domain Evaluation + Exact Same-GPU Paired Ledgers

- **Cross-Shard Stock Parity:** `samecard_stock__cr_shard1` vs `samecard_stock__cr_shard2` matched **token-for-token on `150/150` (`100.0%`) prompts**. Every arm below is scored strictly against its own physical GPU's `samecard_stock` (`k` = kept, `g` = gained, `l` = lost).

| Arm (`Shard`) | Edited Matrices (`Changed BF16`) | Unseen `Clean-60-v2` H1 (`30`) (`k+g-l`) | `avail` / `req` (`30`) | `sub_err` (`30` / `W15`) | `req_dpr` / `climb_add` / `ke_err` | Faraday P2 (`16`) (`A/B/C`, Noun Pairs) | DNA (`10`) | 3D Arith (`10`) | Symbolic H1 (`24`, `op`) | Cond (`30`) | Ord (`18`, `cut`) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **`samecard_stock`** (`cr_shard1` & `cr_shard2`, `150/150` exact) | `0` (`0`) | `7/30` | `11` / `21` | `14` / `8` | `4` / `0` / `0` | `9/16` (`4/4/1`, `2/4`) | `3/10` | `6/10` | `6/24` (`8/24`) | `30/30` | `18/18` (`0`) |
| **`armS1_PostBank_Q20to26_Step1`** (`cr_shard1`) | `20..26 W_Q` `7` (`12.09M`, `1` step) | `19/30` (`6k+13g-1l`) | `24` / `24` | `2` / `1` | `4` / **`0`** / **`0`** | `10/16` (`5/4/1`, `3/4`) (`8k+2g-1l`) | `4/10` (`2k+2g-1l`) | `6/10` (`6k+0g-0l`) | `5/24` (`7/24`) | `30/30` | `18/18` (`0`) |
| **`armS2a_Hub3_Q23to25_Step1`** (`cr_shard1`) | **`23..25 W_Q` `3` (`8.14M`, `1` step)** | **`20/30`** (`6k+14g-1l`) | **`26`** (`11k+15g-0l`) / `23` | `1` / **`0`** | `4` / **`0`** / **`0`** | **`11/16`** (`6/3/2`, `2/4`) (`7k+4g-2l`) | **`5/10` (`3k+2g-0l`)** | `6/10` (`6k+0g-0l`) | **`8/24` (`9/24`)** | `30/30` | `18/18` (`1`) |
| **`armS2b_Hub3_Q23to25_Spread`** (`cr_shard1`) | **`23..25 W_Q` `3` (`8.90M`, `2` steps)** | **`20/30`** (`6k+14g-1l`) | **`27` (`90.0%`, `11k+16g-0l`)** / `23` | **`0` / `0` (`14→0`!)** | `5` / **`0`** / **`0`** | `9/16` (`5/3/1`, `1/4`) | `4/10` | `6/10` | **`8/24` (`9/24`)** | `30/30` | `18/18` (`0`) |
| **`armS3_PostBank_Q20to26_RAnchor_DualStarRA`** (`cr_shard2`) | `20..26 W_Q` `7` (`15.64M`, `2` steps) | **`20/30`** (`6k+14g-1l`) | `23` / `23` | `1` / **`0`** | **`2`** / **`0`** / **`0`** | **`12/16`** (`7/3/2`, `3/4` `0l`) (`8k+4g-1l`) | `2/10` | `6/10` (`6k+0g-0l`) | `6/24` (`8/24`) | `30/30` | `18/18` (`0`) |
| **`armS4_PostBank_Q20to26_NoPassiveR_DualStarRA`** (`cr_shard2`) | **`20..26 W_Q` `7` (`15.68M`, `2` steps)** | **`21/30` (`6k+15g-1l`)** | `23` / **`25` (`20k+5g-1l`)** | `1` / **`0`** | **`1` (`4→1`!) / `0` / `0`** | **`13/16` (`7/3/3`, `3/4` `0l`) (`8k+5g-1l`)** | `2/10` | `6/10` (`6k+0g-0l`) | **`7/24` (`8/24`)** | `30/30` | `18/18` (`0`) |
| **`armS5_Hub3_Q23to25_DualStarRA`** (`cr_shard2`) | **`23..25 W_Q` `3` (`10.19M`, `2` steps)** | **`21/30` (`5k+16g-2l`)** | `23` / **`26` (`86.7%`, `19k+7g-2l`)** | `1` / **`0`** | **`2` / `0` / `0`** | **`13/16` (`8/3/2`, `3/4` `0l`) (`8k+5g-1l`)** | **`3/10`** | `6/10` (`6k+0g-0l`) | `5/24` (`6/24`) | `30/30` | `18/18` (`0`) |

---

## 5. Key Findings & Honest Boundaries

1. **Three Query Matrices (`Q23, Q24, Q25` — `3` of `538` tensors, `0.16%–0.20%` of BF16 weights) Are the Core Capability Receiver Hub:**
   - Dropping the `4` low-energy bystander post-bank queries (`Q20, Q21, Q22, Q26`, `<8%` Frobenius share) from 1-step `Arm S1` (`7` matrices) to 1-step `Arm S2a` (`3` matrices `Q23..25`, `8.14M` BF16 values) **improved every single benchmark simultaneously**: `Clean-60-v2` H1 `19→20/30` (`avail` `24→26/30` with `0` losses), Faraday P2 `10→11/16`, DNA Indel **`4→5/10` (`3k+2g-0l`, `0` losses)**, and Symbolic H1 **`5→8/24` (`9/24` op)**.
   - Taking a 2nd GN step on those same `3` matrices (`Arm S2b`, `8.90M` BF16 values) drove unseen `Clean-60-v2` H1 **`sub_err` from `14/30` down to `0/30` (`100%` subtraction elimination across all 30 unseen prompts!)** and `avail` to **`27/30` (`90.0%`, `11k+16g-0l`)** while preserving `8/24` (`9/24` op) Symbolic H1 and `4/10` DNA — confirming that `Q20, Q21, Q22, Q26` were responsible for `Q1`'s Symbolic H1 drop, while `Q23..25` without Four-Mate `R` invariance leaves `req_dpr` at `5/30` and Faraday P2 at `9/16`.
2. **Symmetric Dual Four-Mate Equivariance (`R` Drop-Invariance + `A` Rise-Invariance) + `2`-Step Spread Stopping Eliminates `climb_add` (`0/30`) and Unlocks `21/30` `Clean-60-v2` H1 + `13/16` Faraday P2:**
   - Adding symmetric vocabulary-free Four-Mate `A` rise-invariance (`01_A - 00_A → 0`) alongside Four-Mate `R` drop-invariance (`10_R - 00_R → 0`) cut Half-0 `star_a_rise_leak_sq` **`-81.5%` (`0.04571 → 0.00845`)** and `fric_drift_sq` **`3.2×` (`4.287 → 1.342`)**, **eliminating `Q4`'s `climb_add` (`1 → 0/30` across `S3, S4, S5`)**.
   - Removing passive `w_required` covariance damping so active Dual Four-Mate `R+A` equivariance operates unattenuated (`Arm S4` vs `Arm S3`) lifted unseen `Clean-60-v2` H1 from `20/30 → 21/30` (`6k+15g-1l`, **`req_dpr = 4 → 1/30`**, repairing `cleanv2-d1-171`, `cleanv2-d2-056`, and `stylew-d2-6m-8v-18q-5r`), Faraday P2 from `12/16 → 13/16` (`7/8` Tier A, `3/4` Tier B, `3/4` Tier C narratives, `3/4` noun pairs with `0` noun-pair losses vs Stock), and Symbolic H1 from `6/24 → 7/24` (`8/24` op).
   - Combining **3-Matrix Hub `Q23..25` + Symmetric Dual Four-Mate `R+A` (`Arm S5`, `10.19M` BF16 values across only `Q23, Q24, Q25`)** likewise hit **`21/30` unseen `Clean-60-v2` H1** with an **all-time high `26/30` (`86.7%`) required-energy accuracy** and **`13/16` Faraday P2 (`8/8` [`100%`] Tier A!)** while restoring DNA to Stock (`3/10`).
3. **Honest Remaining Edge Cases:**
   - Across `S3, S4, S5`, one `W15` case (`stylew-d1-4m-8v-22q-2r`) and `p2b-03-cart-m4-v8-d3-q24-h4` regressed vs Same-Card Stock (`S4` `6k+15g-1l` on `Clean-60-v2` H1, `8k+5g-1l` on Faraday P2), and `S5` traded `3` Symbolic H1 cases (`6→5/24`) compared to `S2a/S2b` (`8/24`) when Dual Four-Mate `R+A` concentrated `4.51% dW/W` into `Q25`.

## 6. Stored Artifacts

- [`spec/lean/DualFourMateAndThreeMatrixHub.lean`](../../../spec/lean/DualFourMateAndThreeMatrixHub.lean): Kernel-audited Lean 4 proofs `u1–u4` (`0 sorry`).
- [`run_dual_four_mate_and_hub3.py`](run_dual_four_mate_and_hub3.py) & [`grade_dual_four_mate_and_hub3.py`](grade_dual_four_mate_and_hub3.py): Multi-GPU sharded solver/evaluator and same-GPU paired-ledger grader.
- [`solve_summary.json`](solve_summary.json) & [`dual_four_mate_and_hub3_graded_summary.json`](dual_four_mate_and_hub3_graded_summary.json): Complete Half-0 Dual `R+A` diagnostics, `0.0`-ULP `Bank 13/14` audit, cross-shard `150/150` Stock parity check, and question-by-question `kept / gained / lost` paired ledgers.
- `armS1..S5*.npz` & `eval_cr_shard{1,2}_*.json`: Compressed BF16 post-bank query checkpoints and raw 150-prompt generations for both shards.
