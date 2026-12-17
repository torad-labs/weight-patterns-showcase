# Independent Whole-Build Pre-Launch Review — Phase VI-D (`postbank-samehistory-tower-rotational-receiver-hub`, `postbank-rotational-hub/4`)

**Date:** December 15, 2026 (CT)
**Reviewer:** Independent non-Anthropic whole-build review subagent (Gemini; Round-1 adversarial pre-launch audit; strictly read-only inspection on disk, zero reads/stats/traversals on `reserved-40b`, `reserved-40-original`, or `studies/04-round-2-overlap/inputs/acquisition/`).
**Launch Verdict:** **YES WITH NON-BLOCKING NOTES (`0` BLOCKING DEFECTS — APPROVED FOR PHASE VI-D NATIVE GPU LAUNCH)**

---

## 1. Verified Source, Spec, Manifest & Declaration SHA-256 Bindings (`0` Mismatches across `119` Declaration Bindings + `42` Lean Inventory Entries)

All `119` SHA-256 bindings inside `studies/04-round-2-overlap/runs/postbank-samehistory-tower-rotational-receiver-hub/declaration.json` (`71` `implementation` records, `44` `observability.sources` records, `1` `program` record, and `3` `rule.*_sha256` manifest digests) and all `42` Lean 4 specification hashes in `spec/lean/lean_inventory.json` match the exact bytes on disk with **`0` mismatches**. Prior Phase VI (`postbank_receiver_hub.py`, `postbank_rotational_experiment.py`), Phase VI-B (`postbank_orthocomp_hub.py`, `postbank_orthocomp_experiment.py`), and Phase VI-C (`postbank_multirank_tower_hub.py`, `postbank_multirank_tower_experiment.py`) modules remain byte-for-byte untouched.

| File | Line Range | Verified SHA-256 |
|---|---|---|
| `studies/04-round-2-overlap/runs/postbank-samehistory-tower-rotational-receiver-hub/declaration.json` *(pre-review binding)* | `L1–L644` | `30d83ecb9da6f6ff502769176c031e30090eb10fa7740129ade51c95628d1a53` |
| `spec/lean/SameHistoryDampedMultiRankAndRelationalTower.lean` | `L1–L723` | `d1e2a0c2f0b29ac97d1e7415865912ce341fd099a6974cfc099d8eaf29100629` |
| `spec/lean/lean_inventory.json` | `L1–L170` | `bc2b3c6123cba51761cae604a863ffb07c5a3cf47d66aa62bcd4b3c1ff26dd25` |
| `spec/lean/EQUATIONS.md` | `L1–L104` | `3168e7b0c4a9cbc3c41a39f6feadfc051b77652fc37cd8eb2d6328d4589205b1` |
| `code/signal-trace/pipeline/research_guard/all_lean_specs.py` | `L1–L240` | `c28f2bffa8c1bb5638e0ddf1ee5d5d43b3282cfbb277d8885de6ff56fa2f9e2d` |
| `code/signal-trace/pipeline/research_guard/purity_guard.py` | `L1–L560` | `d73c8c5abe7ef15f7820b1830cc52dbe41b86533a0b3be52b788bc7d70c9baee` |
| `code/signal-trace/pipeline/weight_edit/postbank_samehistory_tower_hub.py` | `L1–L237` | `bb61620e4fc97e451519a2e8abeb93ed65f818c9da270dd69501a52fca9a4a1f` |
| `code/signal-trace/pipeline/weight_edit/postbank_samehistory_tower_experiment.py` | `L1–L2888` | `46f781b3c1721980d4310d6da90c6543a5c0c5b1b9c249068df99793f9d8c792` |
| `code/signal-trace/pipeline/weight_edit/test_postbank_samehistory_tower_hub.py` | `L1–L183` | `d2ffd046fd2f9cfa5b86b3e522b9646c642f8a8292671a45de0cce1373efedfb` |
| `code/signal-trace/pipeline/weight_edit/postbank_multirank_tower_hub.py` *(Phase VI-C untouched)* | `L1–L354` | `03a95e28ff3b2d71e642f4111ac38135b5ccf500e81678ae75b5d9dd79f33a14` |
| `code/signal-trace/pipeline/weight_edit/postbank_multirank_tower_experiment.py` *(Phase VI-C untouched)* | `L1–L2990` | `94ac2fa8fb19f88518813975500e286e1abe8e475c713293b291b73e402345f7` |
| `code/signal-trace/pipeline/weight_edit/postbank_orthocomp_hub.py` *(Phase VI-B untouched)* | `L1–L426` | `4e64d032cf1ac0e4827fad076a40c9221565635d753ac13cfe07e7fecd55f37c` |
| `code/signal-trace/pipeline/weight_edit/postbank_orthocomp_experiment.py` *(Phase VI-B untouched)* | `L1–L2378` | `8662e0ae761ba150cb3c14fdb7ff8535c8bf6dad9c1efad194834e9a4623835c` |
| `code/signal-trace/pipeline/weight_edit/postbank_receiver_hub.py` *(Phase VI untouched)* | `L1–L633` | `f4e00765c2f3935256c7d97ce44e7a8dd998afbc700f0c3304e57c90d8e06f93` |
| `code/signal-trace/pipeline/weight_edit/postbank_rotational_experiment.py` *(Phase VI untouched)* | `L1–L1989` | `19c6f07310507ed33d8869419f261c3c9f4c9169a2556aa7b9c48b1208de63f0` |
| `records/development/2026-12-15-samehistory-tower-rotational-receiver-hub/simulate_samehistory_three_domain_tower.py` | `L1–L888` | `38fb72e870d9227570e136beff2a8c5119109898d6ac0d293df88b196c772492` |
| `records/development/2026-12-15-samehistory-tower-rotational-receiver-hub/simulation_results.json` | `L1–L481` | `2c128115c0eaea2f2533d06ae87b8349a44d583c328a8f77ce6e26ab85e49a69` |
| `records/development/2026-12-15-samehistory-tower-rotational-receiver-hub/prepare_phase6d_declaration.py` | `L1–L482` | `11d8b72a90c5a3aee2b579237a620f15a17763e05698faa736aa1b1726e43920` |
| `records/development/2026-12-15-samehistory-tower-rotational-receiver-hub/eval_phase6d_150_and_dnah1.py` | `L1–L197` | `835ba608bb3ab0c58ab839d571c7ea07507d28fd5d030aff745dcc359b4729ff` |
| `records/development/2026-12-15-samehistory-tower-rotational-receiver-hub/grade_phase6d_samehistory_tower.py` | `L1–L186` | `6c63daef090a417a19c0d3269df12377add14b53c56d61a5728038927a7364e1` |
| `records/development/2026-12-13-track1d-and-relational-stars/half0_relational_star_manifest.json` | `L1–L42691` | `b922353661b951614dc42033b8517400e2417e5780478fdbb33532ffcea766e1` |
| `records/development/2026-12-14-second-domain-symbolic-postbank/symbolic_half0_fit_manifest.json` | `L1–L27006` | `9cfbd641b97a0ed56e10628534b4ebd88ab3b2748ae4d4e37c26ac7b9f56b7bb` |
| `records/development/2026-12-15-multirank-tower-rotational-receiver-hub/dna_half0_fit_manifest.json` | `L1–L28291` | `275eb4d6fa10baf3ff838509861cc3aab7f873e279f5e5fff51f82e56eb97a25` |

---

## 2. Ten-Axis Whole-Build Adversarial Audit

### Axis 1 — Trace Localization & Strict Fold / Domain Isolation (`0` Blocking Defects; `1` Non-Blocking Cardinality Note)

- **Disjoint 2-Component Connected-Component Splits Across All 3 Domains (`hub.split_grouped_families`):**
  - **Physics `Clean-60-v2` Half 0 (`postbank_samehistory_tower_experiment.py:L194–L196, L578–L596, L676–L686`):** Verified `16 / 14` disjoint 5-family split — Fold 0 trains on `16` members (`8C + 8W`, families `['d3', 'd4', 'orig_channel']`, `8` KAR templates, `4` prose slices `[0, 2, 4, 6]`) and validates on `14` (`7C + 7W`, families `['d1', 'd2']`, `7` KAR templates); Fold 1 reverses train/val with zero shared templates, problem IDs, KAR templates, or prose slices.
  - **Symbolic Disjoint-12 (`L216–L237, L1269–L1286, L1318–L1327, L1395`):** Verified `6 / 6` disjoint square-and-template split — Fold 0 trains on `6` rows (`templates=['b2n', 'b2y']`, `squares=['dd3-run-h0-g2', 'dd3-ves-h0-g1', 'dd3-vol-h0-g2']`, `3` prompt-end pairs, `4` prose slices) and Fold 1 trains on `6` rows (`templates=['b1n', 'b1y']`, `squares=['dd3-run-h0-g1', 'dd3-ves-h0-g2', 'dd3-vol-h0-g1']`, `3` prompt-end pairs, `4` prose slices).
  - **DNA Disjoint Half-0 (`L239–L250, L1793–L1817, L1831–L1837`):** Verified `6 / 12` disjoint template-family split across the `18` curated Half-0 members (`9C + 9W`) — Fold 0 trains on `6` members (`3C + 3W`, `assay_14bp`, `3` spectator/shift stars, `4` prose slices) and Fold 1 trains on `12` members (`6C + 6W`, `coding_12bp`, `6` spectator/shift stars, `4` prose slices), clamping `dna_rank_op = max(2, min(4, 3)) = 3` (`L1793–L1794`). *(Non-blocking note: `8 / 8` = `8 coding_12bp + 8 assay_14bp` is the sealed `16`-prompt unseen `DNA-Half-1-Expanded` benchmark `dna_half1_unseen_cases.json`, not `DNA-Half-0`; `declaration.json:L101` states the `DNA-Half-0` split accurately.)*
- **Hermetic Fold-Local Localization & Subspace Fitting (`L386–L576`):**
  - `_build_emergent_multirank_specs` (`L395–L400`) slices `sub_t` and `sub_z` strictly to `member_indices` before running `exp.core.localize_cohort_steps(sub_t, sub_counts, sub_corr, device=dev)`, `ohub.fit_vocabulary_free_operational_axis` (`L459–L463`), and `mhub.fit_clean_whitened_multirank_operational_subspace` (`L466–L468`).
  - `_build_fold_val_items` (`L543–L560`) localizes held-out CV validation wrong items strictly out-of-sample against the training fold's localizer and training clean donors via `exp.core.score_external_steps_with_localizer(tr_t, tr_counts, tr_corr, va_t, va_counts, device=dev)` (`0` validation labels passed to `score_external_steps_with_localizer`, `0` validation clean donors used) and projects onto `fold_specs_seq[fi]["u_op_basis"]`.
  - Every inner Gram solve (`fit_task_gram`, `fit_bivector_cayley_gram`, `fit_orthocomp_bivector_cayley_gram`) hard-rejects any shared observation column between `f_tr` and `f_va` (`np.any(c[held][:, used]) -> ValueError`, `hub.py:L429, L516`; `ohub.py:L229`).
- **Zero Half-1 Label Leakage (`L160, L258, L2599–L2705`):**
  - `unseen_members` (`Clean-60-v2` Half 1) never enters any target, operational subspace, covariance, CV fold, ridge selection, dose search, or stopping check. Only integer token IDs are pre-registered in `all_tok_set` (`L258`) so `Gemma4TraceModel` loads subsetted token-embedding rows into VRAM once (`L272`). Unseen Half-1 traces are evaluated strictly post-seal in Section 11 (`L2599–L2705`), localized out-of-sample via `score_external_steps_with_localizer(t_py_fit, fit_counts, correct_fit, t_py_unseen, unseen_counts)` (`L2616–L2618`) against frozen Stock Half-0 donors (`z34_stock[donors_h0]`, `L2669`).
- **Zero Physics Answer Traces or Labels in `R3ds` and `R3dk` (`L2293–L2311`):**
  - `R3ds` (`L2294–L2301`) starts from `identity_plans_list` (Stock `W_0`), passes `locked_bases_map = None`, uses `cov_dna_only` and `cov_dna_folds_only` (`DNA` clean + intact wrong + ordinary prose `bg_caches`), and sets `include_prompt_end_kar_stars = False` (`0` Physics prompts, `0` Physics answer traces, `0` Physics labels).
  - `R3dk` (`L2304–L2311`) uses the same `identity_plans_list`, `locked_bases_map = None`, and `cov_dna_only` / `cov_dna_folds_only`, adding strictly `kar_caches` (`L350–L352`), which evaluate `half0_relational_star_manifest.json` sequences at `[len(stoks) - 1]` — pure prompt-end 4-mate role-swap prefixes (`00_R, 10_R, 01_R, 00_A, 10_A, 01_A`) containing **zero** Physics answer tokens, **zero** Physics answer traces, and **zero** Physics correct/wrong labels (`kar_in_fold0_train` at `L595–L596, L2094` partitions the 15 prompt templates `8 / 7` solely by template family / donor ID). `_evaluate_physics_half0_both(ovr_eval)` at `L2289` runs strictly post-solve as a read-only diagnostic after `best_bits` is sealed.

---

### Axis 2 — Lean 4 Proofs (`d1..d7`) & Registry Correspondence (`0` Blocking Defects; `1` Non-Blocking Modeling Note)

- **Kernel & Lexical Verification (`all_lean_specs.py` executed live):**
  - `spec/lean/SameHistoryDampedMultiRankAndRelationalTower.lean` (`L1–L723`, SHA-256 `d1e2a0c2f0b29ac97d1e7415865912ce341fd099a6974cfc099d8eaf29100629`) contains **`24` theorem declarations** (`17` private exact-`Rat` vector-space helpers + `7` named domain theorems `d1..d7`), **`0` `sorry`**, **`0` `import`**, zero forbidden escape tokens, explicit `#print axioms` on `d1..d7` (`L650–L656`) depending strictly on `{propext, Classical.choice, Quot.sound}`, and an executable exact-`Rat` witness `def main : IO Unit` (`L671–L723`) whose output matches `spec/lean/lean_inventory.json` (`L118–L121`) byte-for-byte.
  - Across the full repository, `all_lean_specs.py` (`L34–L51, L92–L94`) verified all **`42` Lean 4 files** (`16` core specifications / `334` core declarations / `533` total declarations / `15` executable witnesses), matching `spec/lean/EQUATIONS.md` (`L3, L49`) verbatim.
- **Theorem-to-Python Mathematical Correspondence (`d1..d7`):**
  1. **`d1_cross_wording_vs_same_history_variance_inflates_off_manifold_dose` (`L178–L259`):** Formalizes `crossWordingObjDelta` (`-(dWOp / vOp) + (dSame / vCross) + (dStar / vSame)`) vs `sameHistoryObjDelta` (`-(dWOp / vOp) + (dSame / vSame) + (dStar / vSame)`), proving exact under-penalization gap `(dSame * vWording) / (vSame * (vSame + vWording)) > 0`, false admission of over-rotated off-manifold doses under `vCross` that `vSame` strictly rejects, and deterministic drift ceiling `dSame < vSame * (dWOp / vOp)` whenever `0 <= dStar` and `sameHistoryObjDelta < 0`. Matches `shub.same_history_multirank_operational_objective` (`postbank_samehistory_tower_hub.py:L41–L81`, where `dWOp` represents net operational reduction `-\Delta(W_{\text{op,exc}}^2 + C_{\text{op,drift}}^2)`) and `shub.variance_inflation_audit` (`L84–L107`).
  2. **`d2_multirank_op_subspace_unlocks_same_history_damped_descent_where_rank1_stalls` (`L261–L335`):** Proves in general dimension `d` that for orthonormal `u1, u2`, `||P_op2 delta||^2 = <u1, delta>^2 + <u2, delta>^2` shifts `sameHistoryObjDelta` by `-<u2, delta>^2 / vOp < 0` whenever `<u2, delta> != 0`, unlocking strict descent (`multiRankDelta < 0`) in the regime `<u1, delta>^2 / vOp <= (dSame + dStar) / vSame < ||P_op2 delta||^2 / vOp` where rank-1 (`Phase VI-B R1b`) stalls (`0 <= rank1Delta`). Matches `R1d`'s synthesis of `k_op = 4` `u_op_basis` (`mhub.fit_clean_whitened_multirank_operational_subspace`) with `star_ref_var` damping (`postbank_samehistory_tower_experiment.py:L794–L802`).
  3. **`d3_three_domain_orthocomp_tower_pythagorean_drift_identity` (`L354–L406`):** Proves in general dimension `d` that when `R_2` fixes `d_1 = R_1 x - x`, `R_3` fixes `d_1` and `d_2 = R_2 x - x`, and `d_1 ⊥ d_2 ⊥ d_3 = R_3 x - x`, the nonlinear product displacement linearizes identically (`R_3(R_2(R_1 x)) - x = d_1 + d_2 + d_3` with zero cross-terms), obeys the exact Pythagorean drift law `||R_3(R_2(R_1 x)) - x||^2 = ||d_1||^2 + ||d_2||^2 + ||d_3||^2`, lower-bounds tower drift by base-rung drift `||d_1||^2` (explaining Phase VI-C `R7c` inheriting `R1c`'s `0.2735` drift), and upper-bounds tower drift additively by `tau_1 + tau_2 + tau_3`. Matches `shub.pythagorean_tower_drift_audit` (`postbank_samehistory_tower_hub.py:L110–L189`) and the hard runtime assertions on `R7d` and `R7a` (`postbank_samehistory_tower_experiment.py:L2410–L2426`).
  4. **`d4_shared_relational_subspace_cross_domain_transfer` (`L426–L497`):** Proves exact planar Cayley norm invariance `(q_a.1)^2 + (q_a.2)^2 = r^2`, closed-form cross-domain inner-product gain `((-2 * a * r^2) / (1 + a^2)) * (cTheta + a * sTheta)` at principal cosine `cTheta`, and exact quarter-turn (`a = -1`) squared-deficit drop `2 * r^2 * (cTheta - sTheta) > 0` whenever `sTheta < cTheta` (`64/41 -> 2/41`, `-96.875%` at `cTheta = 40/41 ≈ 0.9756`, matching Phase VI-C `R3d`'s `cos(U_1, U_3) = 0.9811`). Matches `shub.shared_relational_eigenplane_audit` (`postbank_samehistory_tower_hub.py:L192–L237`).
  5. **`d5_prompt_end_kar_equivariance_nullspace_preserves_shared_transfer` (`L499–L563`):** Proves in general dimension `d` that `A_ker = P_{kRole^perp} A P_{kRole^perp}` remains skew-symmetric (`so(d)` closure), annihilates `kRole` (`A_ker kRole = 0`, `||A_ker kRole||^2 = 0`), and preserves shared relational transfer slope `<gOp, A_ker qOp> = <P_{kRole^perp} gOp, A (P_{kRole^perp} qOp)>`.
     - *Non-blocking modeling note (`d5` idealized hard nullspace vs `R3dk` regularized multi-task KAR star coupling):* Theorem `d5` (and unit test `test_d4_d5` at `test_postbank_samehistory_tower_hub.py:L149–L150`) models the idealized zero-leak projection `locked_basis = kRole`, proving geometric existence of role-orthogonal `so(d_h)` generators that preserve cross-domain transfer. In both the 3-seed simulator (`D3_shared_rel_plus_kar_sod`, `simulate_samehistory_three_domain_tower.py:L613–L648`) and production `R3dk` (`postbank_samehistory_tower_experiment.py:L1991–L2012, L2035–L2039, L2304–L2311`), `locked_bases_map` is `None` and prompt-end KAR equivariance is enforced via soft balanced multi-task VJP coupling (`15` R-drop `10_R - 00_R -> -||dr||_2` + `15` A-rise `01_A - 00_A -> -||da||_2` rows) plus `kar_normalized_obj` in the post-BF16 dose line search. This soft formulation is scientifically appropriate and matches `declaration.json:L60, L146` ("reduces prompt-end KAR R-drop / A-rise leakage below R3ds"), because Stock itself has nonzero baseline KAR leakage (`1.7894` in `star_ref_var` units) that `-||dr||_2, -||da||_2` targets actively contract (`0.18103 -> 0.09555` in simulation) rather than freezing at Stock.
  6. **`d6_sod_exact_norm_invariance_vs_additive_rmsnorm_distortion` (`L570–L607`):** Proves `||R x||^2 - ||x||^2 = 0` for all `R in SO(d)` vs `||x + delta||^2 - ||x||^2 = 2 <x, delta> + ||delta||^2 > 0` whenever `0 <= <x, delta>` and `delta != 0`, isolating `R1d` vs `A1d` (`_summarize_rotations_and_denom`, `postbank_samehistory_tower_experiment.py:L2430–L2507`).
  7. **`d7_gemma4_hub3_samehistory_tower_budget_and_upstream_invariance` (`L608–L647`):** Certifies Gemma 4 E2B `Hub-3` `{23: 256, 24: 512, 25: 256}` free-complement rank budgets for `k1, k2, k3 <= 24` (`>= 208` on `L23/25` and `>= 464` on `L24` before Domain 3; `>= 184` on `L23/25` and `>= 440` on `L24` after Domain 3, enforced at `postbank_samehistory_tower_experiment.py:L2422–L2424`), isotropic `attn_q_norm` commutation (`spread == 0.0` enforced at `L290–L300`), and exact `0` upstream drift on `0a`, `Bank 13`, and `Bank 14` (`hub.audit_installed` enforced at `L2586–L2593`).

---

### Axis 3 — 3-Seed BF16 Simulator Fidelity (`simulation_results.json`) (`0` Blocking Defects; `1` Non-Blocking Scope/Threshold Note)

- **Real Stock Mixed-Width `{256, 512, 256}` BF16 Weights & Attention Mechanics (`simulate_samehistory_three_domain_tower.py:L37–L149, L841–L856`):**
  - Memory-maps the real Stock Gemma 4 E2B GGUF (`12,582,912` BF16 entries across `blk.23/24/25.attn_q.weight`, isotropic `blk.23/24/25.attn_q_norm.weight`, and `blk.13/14.attn_{k,k_norm,v}.weight`), executes exact `rms_norm` + `apply_rope` + causal/slot `softmax` attention + exact analytical VJPs (`vjp_head_dir`, `L96–L122`) + `ggml` RNE `to_bf16`/`from_bf16` quantization across 3 seeds (`0, 1, 2`) on `hub.split_grouped_families` 2-fold splits (`452.46 s`).
  - Calibrates `v_same_ref = c_unit_loo_var / 136.45` (`L437`), matching Phase VI-C's measured `0.8305548 / 0.0060868 = 136.45x` variance ratio.
- **Support for Declared Predictions (`simulation_results.json:L11–L124`):**
  - **Pillar 1 (`d1, d2, d6`):** `D1_multirank_samehist_damped_sod` cuts unseen clean RMS drift **`10.0x` (`0.14357 -> 0.01434`)** relative to cross-wording `D1_multirank_crossword_overrot_sod`, unlocks multi-rank descent above rank-1 stalled `D1_rank1_samehist_stalled_sod` (`+4.51%` vs `+0.17%` 3-seed mean; `+13.54%` vs `+0.32%` on Seed 1), and holds `RMSNorm` denominator drift **`10.9x` lower** than matched additive `D1_multirank_samehist_additive` (`0.00673%` vs `0.07347%`; clean drift `0.01434` vs `0.03243`).
  - **Pillar 2 (`d3, d7`):** `D123_samehist_orthocomp_tower_sod` achieves **`0.0` pairwise principal cosines** (`max_cos_13 = 0.0`, `max_cos_23 = 0.0` vs `0.1770` / `0.3720` unprojected), **`1.17e-14` commutator error**, **`1.30e-14` 3-way order invariance**, **`9.50e-15` linearization cross-term**, **`4.86e-17` Pythagorean Frobenius squared error**, **`13.4x / 7.1x` lower post-BF16 `U_1 / U_2` overwrite (`0.1136% / 0.2536%` vs `1.5250% / 1.7970%`)**, and **`5.8x` lower clean drift than the cross-wording tower (`0.02485` vs `0.14518`)** while reaching `+4.35% / +55.39% / +82.88%` unseen 3-domain closures.
  - **Pillar 3 (`d4, d5`):** `D3_shared_rel_plus_kar_sod` cuts unseen prompt-end KAR role-swap leak **`-47.2%` (`0.18103 -> 0.09555`)** while preserving `96.77%` unseen Domain-3 closure (vs `97.17%` un-anchored) and improving 3-seed mean zero-shot Domain-1 closure from `-2.64%` to `-0.52%` (`+3.99%` on Seed 1, `+1.05%` on Seed 2).
- *Non-blocking scope & threshold observations:*
  1. For 3-seed CPU tractability, `heads_cfg` (`L143–L147`) slices Head 0 of each mixed-width Hub-3 layer (`{256, 512, 256} x 1536 = 1,572,864` active BF16 parameters out of the `12,582,912` loaded Hub-3 parameters, matching Phase VI-C's simulator scope), while `test_d3` (`test_postbank_samehistory_tower_hub.py:L96–L124`) exercises all `24` heads (`8 x {256, 512, 256}`).
  2. Under synthetic `0.90` clean/wrong input collinearity (`L244`), `D1_multirank_samehist_damped_sod` accepts a step on Seed 1 (`+13.54%`) and holds Stock at `dose_grid[0] = 0.25` on Seeds 0 and 2 (`0.0%`); this potential over-damping failure mode is explicitly registered in `declaration.json:L149` (`would_weaken_it` clause `(a)`).
  3. In `prepare_phase6d_declaration.py:L246`, `f"+{rel_k.get('unseen_d1_op4_closure_pct', 0.0):.2f}%"` formatted `-0.51667` literally as `"+-0.52%"` in `declaration.json:L11` (purely cosmetic string formatting).

---

### Axis 4 — Targets, Objectives & Unit Consistency (`0` Defects)

- **Exact Matched Physical Units in `same_history_multirank_operational_objective` (`postbank_samehistory_tower_hub.py:L41–L81`):**
  $$J_{\text{same}} = \frac{W_{\text{op,exc}}^2}{V_{\text{op,LOO}}} + \frac{C_{\text{op,drift}}^2}{V_{\text{op,LOO}}} + \frac{C_{\text{full,drift}}^2}{V_{\text{same}}} + \frac{S_{\text{leak+pres}}^2}{V_{\text{star}}}$$
  Every additive ratio is dimensionless with exact matching numerator/denominator units and zero tuned weights:
  1. **Operational subspace terms (`L77–L78`):** `w_op_sub_exc` (`postbank_samehistory_tower_experiment.py:L749–L755, L1868–L1874`), `c_op_sub_dr` (`L765–L772, L1883–L1888`), and `op_sub_loo_var` (`postbank_multirank_tower_hub.py:L116–L125`) are all **sum-squared Euclidean norms over the $k_{\text{op}}$ orthonormal columns of $U_{\text{op}}$** (`k_op = 4` on Physics, `dna_rank_op = 3` on DNA).
  2. **Same-history full-sequence clean drift (`L79`):** `clean_drift_sq` (`L759–L763, L1878–L1882`) averages `(z_now - z_0)^2` **per coordinate (`np.mean` over `(steps_i, 1536)`)** on identical tokens, and `same_history_ref_var` (`star_ref_var = 0.0060868` at `L609–L610`; `dna_star_ref_var = 0.0146449` at `L1826–L1827`) averages Stock single-perturbation squared differences **per coordinate (`torch.mean` over `1536`)**.
  3. **Prompt-end Four-Mate equivariance leak & shift preservation (`L80`):** `r_leak + a_leak + pres_ra` (`L626–L637`) and `sp_lk + sh_pr` (`L1890–L1911`) average squared differences **per coordinate (`torch.mean` over `1536`)**, divided by `star_ref_var` / `dna_star_ref_var`.
  4. **Coupled `R3dk` selection objective (`L2032–L2040`):** `active_selection_obj = same_history_joint_obj + kar_normalized_obj` sums two dimensionless same-history-normalized ratios (`DNA` + `KAR`) with zero guessed weights.
- **Strict 1-Variable Isolation Against Phase VI-C (`R1c, A1c, R3d, R7c`) & Construction of `R7a` on `R1` + `R5a`:**
  - `R1d` vs `R1c` and `A1d` vs `A1c` hold `rank_op = 4`, `max_vjp_slots = 2`, `top_planes = 4`, `ridge_grid = [0.1, 1.0, 10.0, 100.0]`, `dose_grid = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]`, VJP task systems, 2-fold CV splits, covariances, and `classify_iterative_stop` **100% identical** to Phase VI-C, changing solely the denominator of `clean_full_drift_sq` from cross-wording `c_unit_loo_var` (`0.830555`, `136.45x`) to same-history `star_ref_var` (`0.0060868`). Both objectives are logged side-by-side at every step (`L785–L802, L1904–L1921`).
  - `R3ds` vs `R3d` and `R7d` (`on R5d`) vs `R7c` (`on R5c`) analogously isolate same-history `dna_star_ref_var` (`0.0146449` vs cross-wording `c_unit_loo_var = 9.345359`, `638.13x`).
  - `R7a` (`L1243–L1245, L1766–L1769, L2348–L2365`) first reproduces Phase VI `R1` (`aux_R1_FullTube_Phys`, `target_mode="full_tube"`, `full_tube_joint_obj = w_tube + c_drift + r_leak + a_leak + pres_ra` in per-coordinate `1/1536` units) and Phase VI-B `R5a` (`aux_R5a_OrthoComp_SymOnR1_SOd`, solving Symbolic Disjoint-12 inside `so(U_{R1}^perp)` on `R1`), merges `U_{12} = merge_orthogonal_locked_bases([U_{R1}, U_{R5a,step}], d_h)` (`L2350–L2357`), and solves same-history-damped `DNA-Half-0` strictly inside `so((U_{R1} ⊕ U_{R5a})^perp)` on `r5a_base_plans` — cleanly testing 3-domain expansion atop the proven `91/138` `R5a` 2-domain tower independent of `R1d`'s operational-subspace base rung.

---

### Axis 5 — Gradients, Curvature, Cayley `SO(d_h)`, `so((U_1 ⊕ U_2)^perp)` Projection, and `R3dk` KAR Coupling (`0` Defects)

- **Exact Tail VJPs & Multi-Slot Renormalization (`L95–L110, L831–L934, L1469–L1534, L1943–L2012`):**
  - `_top_active_slots_and_weights` (`L95–L110`) selects top-`2` `Emergent` calculation slots and renormalizes weights to unit sum (`1.0`).
  - `_build_phys_task_system_at_ovr` (`L896–L916`) and `_build_dna_task_system_at_ovr` (`L1956–L1974`) differentiate `<z_L34[v_slot], U_op ((mu_donor_op - U_op^T zw_act) / d_op)>` via `_trace_tail_vjp_single` (`postbank_rotational_experiment.py:L153–L214`) toward dead-zone residual `+max(0, d_op - r_op_val)` (`0.0` ask inside the clean resolution ball).
  - Four-Mate KAR stars (`10_R - 00_R -> -||dr||_2`, `01_A - 00_A -> -||da||_2`, `L831–L861`) and DNA spectator stars (`10_spectator - 00_base -> -||ds||_2`, `L2063–L2077`) pull back unit leak directions with `+1 / -1` contrast rows in `cm`.
- **Clean-Fisher Cauchy Curvature & First-Order Tangent Exactness (`hub.py:L497–L570`, `ohub.py:L190–L310`):**
  - Under Cayley map $R(A) = (I - A)^{-1}(I + A) = I + 2A + O(A^2)$, $\delta q = 2 A q$ and $\langle g, 2 A q\rangle = \langle g q^\top - q g^\top, A\rangle_F$; the two `0.5` factors in the skew-bivector kernel (`hub.py:L542, L560`; `ohub.py:L269, L293`) yield exact first-order prediction `2 <g, A q> == prediction` at `dose = 1.0` (verified to `1e-12` in `test_bivector_and_planar_gram_held_observations_cannot_change_fit_and_first_order_matches`).
  - Riemannian query-covariance Cauchy preconditioning `1 / (sig_i + sig_j)` with `sig_reg = ev + ridge * mean(ev)` and `ridge >= 0.1 > 1/15` (`L137`) prevents low-variance query directions and single-answer nullspaces from blowing up.
- **Intrinsic `so((U_1 ⊕ U_2)^perp)` Projection (`ohub.py:L125–L299`, `mhub.py:L204–L244`):**
  - `merge_orthogonal_locked_bases` (`L2331–L2338, L2350–L2357`) verifies pairwise orthogonality (`max principal cos <= 1e-8`) and full column rank (`|diag(R)| > 1e-10`) of `[U_1, U_2]`.
  - `fit_orthocomp_bivector_cayley_gram` projects `(g, q, Sigma_q)` into the intrinsic `(d_h - k_1 - k_2)`-dimensional orthonormal chart `Q_perp` **before** eigendecomposition and dual Woodbury scaling, preventing locked `U_1 ⊕ U_2` modes from diluting trace scales, and `subspace_cayley_orthocomp` (`ohub.py:L157–L166`) re-projects, re-orthonormalizes via QR, checks `check_so(rotation, d)`, and hard-asserts `||R u_locked - u_locked||_F <= 1e-11`.
- **`R3dk` Prompt-End KAR Multi-Task Coupling (`L1991–L2012, L2078–L2107`):**
  - Appends `15` R-drop (`task = 2`) and `15` A-rise (`task = 3`) prompt-end VJP contrasts alongside the `9` DNA wrong items (`task = 0`) and `9` DNA spectator stars (`task = 1`) with group-trace-balanced diagonal scaling `scales[k] ** -0.5` (`hub.py:L546–L551`), ensuring neither DNA nor KAR tasks starve the other while splitting CV folds `0` (`3W + 3 DNA stars + 8 KAR R + 8 KAR A`) and `1` (`6W + 6 DNA stars + 7 KAR R + 7 KAR A`) with zero shared observations.

---

### Axis 6 — Native BF16 Installation, GGUF Byte-Integrity, `197`-Prefix `audit_installed`, and Unseen Half-1 `0a == 0.0` (`0` Defects)

- **Single-Quantization FP64 `SO(d_h)` Composition & Head-Slice Bit Isolation:**
  - Multi-domain arms (`R5d, R5a, R7du, R7d, R7a`) compose `R_3 @ R_2 @ R_1` in FP64 `SO(d_h)` (`hub.compose_rotation_plans`) before applying a single BF16 RNE quantization against `stock_hub_f32` (`_plans_to_bf16_weights`, `L1661, L2189, L2318`), avoiding multi-generation BF16 rounding accumulation and asserting outside-head bits are untouched (`hub.py:L261–L263`).
- **GGUF Byte-Integrity (`L2528–L2529`; `postbank_rotational_experiment.py:L255–L311`):**
  - `_install_hub_gguf_inplace` copies `ORIGINAL_MODEL` to `working/best.gguf`, overwrites strictly `blk.23/24/25.attn_q.weight` (`12,582,912` BF16 entries = `3` of `538` eligible path tensors; **`535/538` eligible path tensors and `598/601` total GGUF tensors untouched**), and byte-verifies sampled control tensors (`blk.0.attn_q.weight`, `blk.0.attn_output.weight`, `blk.13.attn_k.weight`, `blk.14.attn_k.weight`, `blk.34.ffn_down.weight`, `output_norm.weight`).
- **Isotropic `attn_q_norm` & Two-Tier Layer-23 Cache Parity (`L290–L341`):**
  - Hard-asserts exact `max - min == 0.0` across `blk.23/24/25.attn_q_norm.weight` (`0.9921875, 1.0234375, 0.9921875`), matched-batch full-model vs tail-cache parity `<= 1e-6` (`0.0`-ULP verified in Phase VI–VI-C), and sub-batch cuBLAS relative parity `<= 5e-6`.
- **All-Prefix Post-Install Bit Audit (`L2531–L2593`):**
  - Reloads `working/best.gguf` (`R7d`) from disk and runs `hub.audit_installed` across **all `197` distinct serialized active prefixes** (`30` Physics Half-0 + `8` ordinary prose + `90` KAR star prefixes + `12` Symbolic full + `12` Symbolic prompt + `18` DNA Half-0 + `27` DNA star prefixes = `197` unique prefixes, verified `prefix_sha256 = 14a955a598d6caecf27d54def749d90667ae4b1ec3290586d42acf6cdcc0a77e`), requiring **`0` changed bits** across `13k, 13v, 14k, 14v, 0a` (`ok == True`) while confirming positive upstream registration on `blk.12.attn_q.weight` (`w12_pos`).
- **Unseen Half-1 Identical-Token `0a == 0.0` Verification Across All 8 Arms (`L2626–L2656, L2808`):**
  - Measures live Layer-0 attention output difference against `unseen_stock_0a` across all `30` unseen `Clean-60-v2` Half-1 sequences for every one of the 8 saved `.npz` checkpoints (`R1d, A1d, R5d, R3ds, R7du, R7d, R7a, R3dk`) and raises `ValueError` if `ctrl_unseen_0a != 0.0`.

---

### Axis 7 — Open-Ended Stopping Rule & Four Research Constants (`0` Defects)

- All 3 active solver loops (`_solve_physics_arm` `L971–L1224`, `_solve_symbolic_on_base` `L1561–L1740`, `_solve_dna_on_base` `L2052–L2269`) run open-ended `while True:` loops with **zero `max_passes` / arbitrary step caps** and **zero separate protection veto gates**.
- Original wrong trace (`zw_orig_raw` / `zw_orig_op_vec` / `z_sym_stock`), spotless matched donor target (`z_donor_raw` / `mu_donor_op_vec` / `mu_op_full`), current step trace, and `hub.classify_iterative_stop` (`hub.py:L158–L180`) remain strictly separate.
- Every step verifies `hub.finite(...)` on objective values, target/original RMS distances, and clean drift, measures live `ctrl_0a = _measure_0a_control_diff(...)` (`control == 0.0` exact check inside `classify_iterative_stop`), advances `cur_bits` on strictly positive `dose_grid = [0.25..4.0]` so non-improving steps genuinely observe causal displacement (`stale` increments to `2` before restoring `best_bits`), and halts strictly on:
  1. `wrong_trace_approximated_correct_trace` (`closer and resolved and improved_over_initial`),
  2. `weights_reached_fixed_point_toward_correct_trace` (`changed == 0`), or
  3. `wrong_trace_stopped_getting_closer_to_correct_trace` (`not improved_over_best and stale >= 2`).

---

### Axis 8 — Token-Purity & Anti-Drift Compliance (`0` Violations, `0` Exemptions)

- Live execution of `purity_guard.py --strict` passed cleanly (`purity-guard: CLEAN — 0 violations, 0 exceptions (active + transitive pipeline imports verified)`), verifying `STATE.md`/`AGENTS.md` anti-drift markers, `Clean-60-v2` SHA-256 immutability, and zero forbidden AST constructs across all active `pipeline/weight_edit/` modules and transitive `pipeline.*` imports.
- Direct line-by-line inspection of `postbank_samehistory_tower_hub.py` (`L1–L237`) and `postbank_samehistory_tower_experiment.py` (`L1–L2888`) confirms **zero** GGUF vocabulary reads, **zero** LM-head logit projections, **zero** answer-text regexes or verdict parsers, **zero** token cross-entropy, **zero** DTW / monotonic alignment, and **zero** generated-word chasing.
- `eval_phase6d_150_and_dnah1.py` (`L1–L197`) and `grade_phase6d_samehistory_tower.py` (`L1–L186`) live strictly under `records/development/2026-12-15-samehistory-tower-rotational-receiver-hub/`, are never imported by any `pipeline.*` module, never write into `studies/04-round-2-overlap/runs/`, patch only temporary shard-private scratch GGUFs (`scratch_{shard_id}.gguf`, unlinked in `finally:` at `L190`) while asserting byte-identity on `blk.0.attn_output.weight` and `blk.13/14.attn_k.weight` (`L173–L177`), and grade `Ordinary-30` `is_palindrome` strictly via stored eye-audited SHA-256 receipts (`L39–L65`, never executing generated code).

---

### Axis 9 — Prospective `declaration.json` Completeness & `ROUND-2.md` Registration (`0` Defects)

- Live execution of `verify_round2.py` passed with `0` violations (`round-2 verifier: no drift`).
- `declaration.json` (`L1–L644`) includes:
  - `method_step = [5]`, `model_sha256 = "6a737131362433969a148503c92ef28cf7cf80648ac8ec74af19413a331b575c"`, and Step-3 `target_source = "studies/04-round-2-overlap/runs/trace-overlap-complete-registered/recurrence.npz"` (`L2–L8`);
  - Complete, evidence-grounded `hypothesis` (`L9`), `what_went_wrong_before` (`L10`), `why_this_direction` (`L11`), `repeating_pattern_check` (`L12`), `rule` (`L13–L62`), falsifiable `prediction` (`controls` `C1–C3`, `expected_observation` `P1–P3`, `failures_only`, `L144–L148`), and disconfirming `would_weaken_it` (`(a)–(c)`, `L149`);
  - All `11` parameters (`L63–L143`) equipped with existing `measured_from` records, explicit `derivation`, and `scales_with`;
  - Read-only `inputs` (`L440–L451`), run-scoped `outputs` strictly under `studies/04-round-2-overlap/runs/postbank-samehistory-tower-rotational-receiver-hub` (`L452–L460`), and `119/119` verified SHA-256 bindings across `implementation`, `program`, `observability`, and `rule`;
  - Prospective registration on `studies/04-round-2-overlap/ROUND-2.md` at `L17` and `L471` (`Status: prepared`).

---

### Axis 10 — Stored Observability, `37/37` Unit Test Coverage, & Numerical Edge Cases (`0` Blocking Defects; `2` Non-Blocking Notes)

- **Observability (`postbank_samehistory_tower_experiment.py:L169–L190, L973–L981, L1214–L1220, L1563–L1566, L1732–L1738, L2054–L2060, L2259–L2267, L2867–L2876`):**
  - Instantiates `pipeline.observability.recorder.Recorder` on `run / "observability" / "events.jsonl"` under `weight-patterns-observability/1` and `research-operations/1` (`tools/box-image/TRACING.md`), emitting stable `solver.postbank_step` phase spans and scalar metrics (`native.joint_obj`, `solver.cv_mse`, `proposal.changed_bf16_entries`, `ops.elapsed_seconds`), zero raw tensors or response texts, zero network calls, and `finally: recorder.close(recorder_status)` (`FINISHED` / `KILLED` / `FAILED`).
- **Unit Test Suite (`37/37` Passed Live on CPU):**
  - `test_postbank_receiver_hub.py` (`21` tests), `test_postbank_orthocomp_hub.py` (`6` tests), `test_postbank_multirank_tower_hub.py` (`5` tests), and `test_postbank_samehistory_tower_hub.py` (`5` tests: `test_d1..test_d8`) all executed and passed (`Ran 37 tests in 131.178s — OK`).
- **Subtle Numerical Edge-Case Audit & Non-Blocking Notes:**
  1. *Display rounding on `global_max_pairwise_principal_cos`:* `three_domain_tower_diagnostics` (`mhub.py:L333`) and `orthocomp_composition_diagnostics` (`ohub.py:L371`) round principal cosines to 6 decimal places for JSON display (`controls_ok` checks `== 0.0` at `L2798–L2804`), while unrounded FP64 orthogonality, commutation, and Pythagorean linearization are already hard-enforced at `<= 1e-11` (`ohub.py:L164`), `<= 1e-8` (`mhub.py:L233` and `max_pythagorean_fro_sq_abs_err <= 1e-8` at `L2421`), and `<= 1e-9` (`global_max_pairwise_commutator_fro`, `max_three_way_order_invariance_fro`, and `max_linearization_cross_term_fro` at `L2418–L2420`).
  2. *Degenerate zero-deficit / zero-leak numerical guards:* All divisions in unit-direction normalization (`max(d_norm, 1e-12)`, `max(d_op, 1e-12)`, `max(dr_n, 1e-12)`, `max(ds_n, 1e-12)`), `RMSNorm` denominator drift (`np.maximum(n0_p, 1e-8)`), Pythagorean ratios (`max(d1_fro_sq, 1e-12)`), and selectivity ratios (`max(med_int, 1e-12)`) are floored cleanly against `0/0` `NaN`s, and `Symbolic Disjoint-12` CV task-type fallback (`L1531–L1533`) safely merges any single-fold-absent task ID into task `0` so `scales[k]` never divides by an empty group.
  3. *Card naming in prose vs evaluator docstring:* `ROUND-2.md` (`L17, L471`) notes planned CloudRift `RTX 4090` execution while `eval_phase6d_150_and_dnah1.py` (`L5`) docstring mentions `RTX 5090`; the evaluator code is 100% GPU-agnostic and runs `samecard_stock` first on each `--shard-id`, ensuring strict same-card paired `[kept / gained / lost]` validity on whichever GPU SKU is provisioned.

---

## Final Verdict

**YES WITH NON-BLOCKING NOTES** (`0` blocking defects; no file:line code changes required prior to binding `whole_build_review` via `prepare_phase6d_declaration.py --review-record records/retrospectives/2026-12-15-eli-postbank-samehistory-tower-launch-review.md` and launching Phase VI-D `postbank-samehistory-tower-rotational-receiver-hub`).
