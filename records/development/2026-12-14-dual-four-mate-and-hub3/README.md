# 1-Step vs Multi-Step Dose (`Q20..26` vs `3`-Matrix Hub `Q23..25`) & Symmetric Dual Four-Mate Equivariance (`R` Drop-Invariance + `A` Rise-Invariance) (`Arms S1–S5`, December 14, 2026)

[December 14 science correction](../../../records/retrospectives/2026-12-14-science-erratum.md) · /6 with Clean-60-v2 remains the reference. Harmony compares methods; X-Ray/V/Q/S/C/B are exploratory. H1 and P2 are repeatedly inspected development panels, not external confirmation. Brackets mean kept/gained/lost. P2 totals in the historical tables use the recorded adjustment unless explicitly labelled raw; see the ledger for both.

## 1. Purpose & Hypotheses Tested

In the preceding 7-arm Post-Bank `Q20..26` & `R`-Anchor factorial ([`2026-12-14-postbank-q20to26-r-anchor/README.md`](../2026-12-14-postbank-q20to26-r-anchor/README.md)):
- KV producers are layers **13 and 14**. Historical bank comparisons sampled the first **16 prefixes**, maximum absolute float difference rounded to eight decimals (1e−8 reporting granularity). Not an all-prefix bit audit, a 0a test, or proof about diverging generations. Post-bank ordering is conditional on identical inputs.
2. Active vocabulary-free Four-Mate `R` drop-invariance (`z_R(10_R) - z_R(00_R) → 0`, `Arm Q4`) actively repaired persistent Stock `req_dpr` height-sum errors (`4/30 → 1/30`), reaching `20/30` `Clean-60-v2` H1, `11/16` Faraday P2, and `8/24` Symbolic H1 — but took a 3rd GN step (`0.8711% dW/W`, due to a `star_templates is None` stop-check bypass) without symmetric Four-Mate `A` rise-invariance (`z_A(01_A) - z_A(00_A) → 0`), inducing `1` `climb_add` (`stylew-d4-6m-10v-25q-4r`).

The six arms compare the following exploratory interventions:
1. **1-Step Dose vs 3-Matrix Capability Receiver Hub (`Q23, Q24, Q25` ONLY — `3` of `538` tensors in the `5.1B` model):** Comparing 1-step `7`-matrix `Arm S1` (`Q20..26`, Step 1) against 1-step `3`-matrix `Arm S2a` (`Q23..25`, Step 1) and 2-step `3`-matrix `Arm S2b` (`Q23..25`, stopped at `w_def ≤ 18.56`).
2. **Symmetric Dual Four-Mate Equivariance (`R` Drop-Invariance `[10_R - 00_R → 0]` + `A` Rise-Invariance `[01_A - 00_A → 0]`) + Consistent Natural-Spread Stopping (`w_def ≤ 18.56`):** Testing whether adding symmetric vocabulary-free Four-Mate `A` rise-invariance in a `45 × 45` 3-task trace-balanced PSD Woodbury system (`Theorems u2–u3`) and stopping consistently at `w_def ≤ 18.56` (`2` GN steps) eliminates `Q4`'s `climb_add` while preserving active `req_dpr` repair (`Arms S3, S4, S5`).
3. **Passive `w_required` Covariance Damping vs Pure Active Dual Four-Mate Equivariance (`Arm S3` `cov_with_r` vs `Arm S4` `cov_no_r`) & 3-Matrix Hub + Dual Four-Mate (`Arm S5` `Q23..25 + Dual R+A`).**

---

## 2. Kernel-Audited Lean 4 Specification (`spec/lean/DualFourMateAndThreeMatrixHub.lean`)

Verified via `lean --run spec/lean/DualFourMateAndThreeMatrixHub.lean` (`0 sorry`, `#print axioms` clean, `LEAN_OK u1..u4 (oneSidedLeakSq=1114/121 -> dualRALeakSq=34/121)` — `124` total verified Lean statements across repository):
- u1: conditional post-bank ordering at fixed inputs, not measured equality.
- u2 proves a scalar regularized outer-product identity, not the implemented 45-row solver.
- u3 assumes leakage contraction in a toy model; it does not imply a fitted improvement.
- **`u4_one_step_vs_multistep_dose_monotonicity_on_orthogonal_bystanders`:** Monotone quadratic bystander drift increase with cumulative dose `s_2 > s_1 > 0`.

---

## 3. Half-0 Computational Diagnostics, `Bank 13/14` Audit & Per-Matrix BF16 Energy (`solve_summary.json`)

- KV producers are layers **13 and 14**. Historical bank comparisons sampled the first **16 prefixes**, maximum absolute float difference rounded to eight decimals (1e−8 reporting granularity). Not an all-prefix bit audit, a 0a test, or proof about diverging generations. Post-bank ordering is conditional on identical inputs.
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

## 4. 150-Prompt fit-withheld & Cross-Domain Evaluation + Exact Same-GPU Paired Ledgers

- Across both S shards and both fronts, Stock matched on 150/150 decoded strings. No token-ID comparison is available.

| Arm (`Shard`) | Edited Matrices (`Changed BF16`) | fit-withheld `Clean-60-v2` H1 (`30`) (`k+g-l`) | `avail` / `req` (`30`) | `sub_err` (`30` / `W15`) | `req_dpr` / `climb_add` / `ke_err` | Faraday P2 (`16`) (`A/B/C`, Noun Pairs) | DNA (`10`) | 3D Arith (`10`) | Symbolic H1 (`24`, `op`) | Cond (`30`) | Ord (`18`, `cut`) |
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

- S4: fitting leak −69.7%/−81.5%, Tier A 7/8, Clean 21/30 [6/15/1], P2 12 raw → 13 adjusted /16 [8/5/1], Symbolic 7/24 [3/4/3].
- S5: −64.1%/−70.0%, Tier A 8/8, Clean **21/30 [5/16/2]** (11 originally right + 10 originally wrong), P2 **12 raw → 13 adjusted /16 [8/5/1]**, Symbolic **5/24 [3/2/3]**. Three of 538 tensors; 10,191,937 of 12,582,912 eligible BF16 entries changed (≈0.20% of 5.1B). The ≈0.16% figure belongs to S2a.

The S4/S5 physics deficit uses a [+]−[−] embedding axis. Only the R+A differences are vocabulary-free. Compared with S1, S2a also lost required-energy hits (24→23), noun pairs (3→2) and Tier B hits (4→3); arithmetic tied and ordinary cutoffs rose 0→1.

## 6. Stored Artifacts

- [`spec/lean/DualFourMateAndThreeMatrixHub.lean`](../../../spec/lean/DualFourMateAndThreeMatrixHub.lean): Kernel-audited Lean 4 proofs `u1–u4` (`0 sorry`).
- [`run_dual_four_mate_and_hub3.py`](run_dual_four_mate_and_hub3.py) & [`grade_dual_four_mate_and_hub3.py`](grade_dual_four_mate_and_hub3.py): Multi-GPU sharded solver/evaluator and same-GPU paired-ledger grader.
- [`solve_summary.json`](solve_summary.json) & [`dual_four_mate_and_hub3_graded_summary.json`](dual_four_mate_and_hub3_graded_summary.json): Complete Half-0 Dual `R+A` diagnostics, rounded-zero sample `Bank 13/14` audit, cross-shard `150/150` Stock parity check, and question-by-question `kept / gained / lost` paired ledgers.
- `armS1..S5*.npz` & `eval_cr_shard{1,2}_*.json`: The private bench holds BF16 replacements (only hashes in the public edition); both editions contain raw 150-prompt generations for both shards.
