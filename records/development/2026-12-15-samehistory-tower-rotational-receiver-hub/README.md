# Phase VI-D · Same-History-Damped Multi-Rank Operational Subspace (`k_op = 4`), Inductive 3-Domain Pythagorean `SO(d_h)` Towers, and Zero-Physics-Answer Shared Relational Eigenplane Transfer

- **Registered run:** [declaration.json](../../../studies/04-round-2-overlap/runs/postbank-samehistory-tower-rotational-receiver-hub/declaration.json) · [result.json](../../../studies/04-round-2-overlap/runs/postbank-samehistory-tower-rotational-receiver-hub/result.json) (`postbank-rotational-hub/4`, `controls_ok = true`)
- **Formal Lean 4 proofs (`42` files / `533` declarations / `15` exact-`Rat` witnesses, `0 sorry`, `0` imports):** [SameHistoryDampedMultiRankAndRelationalTower.lean](../../../spec/lean/SameHistoryDampedMultiRankAndRelationalTower.lean) (`24` declarations, Theorems `d1–d7`)
- **3-seed `12.58M`-parameter BF16 `Hub-3` simulation:** [simulation_results.json](simulation_results.json)
- **Independent pre-launch review:** [2026-12-15-eli-postbank-samehistory-tower-launch-review.md](../../retrospectives/2026-12-15-eli-postbank-samehistory-tower-launch-review.md) (**YES WITH NON-BLOCKING NOTES**, `0` blocking defects)
- **Same-card (`NVIDIA RTX PRO 5000 Blackwell`) `150 + 16 = 166`-prompt graded ledger (`138` / `154` verifiable prompts):** [grade_phase6d_samehistory_tower.py](grade_phase6d_samehistory_tower.py) · [phase6d_samehistory_tower_graded_summary.json](phase6d_samehistory_tower_graded_summary.json)

---

## 1. Execution & Mandatory Control Invariants

1. **Step B (Pure-Computation 8-Arm Native BF16 `Hub-3` Solve & Unseen Half-1 Identical-Token Audit):**
   - Executed on dedicated `RTX 5090` in `1,079.45 s` (`18.0 min`).
   - Edited strictly the 3 mixed-width `Hub-3` query receivers `blk.23/24/25.attn_q.weight` (`{23: 256, 24: 512, 25: 256}`, `12,582,912` eligible BF16 entries; `598/601` tensors frozen; installed `R7d` `working/best.gguf` SHA-256 `9844d97fdefb15d61f30f542c691d2798273b8083b4b632acef11e63d081c39e`).
   - `tail_cache_0ulp_max_abs_err = 0.0`, `q_norm_isotropy` `max_spread = 0.0` across Layers `23, 24, 25`, `0` changed bits across `13k/13v/14k/14v/0a` on all `197` active prefixes (`all_prefix_post_install_bit_audit.ok = true`), and `control_0a_max_abs_diff == 0.0` across all `30` unseen Half-1 sequences on all 8 arms.
   - Measured cross-wording over same-history preservation variance inflation (`Theorem d1`): **`136.4512×`** on Physics (`0.830555 / 0.006087`, closed-form identity error `1.11e-16`) and **`638.1319×`** on DNA (`9.345359 / 0.014645`, identity error `1.39e-17`).
2. **Step C & D (Same-Card `150 + 16 = 166`-Prompt Native Greedy Evaluation & Paired Grader on `pro5000_gpu1`):**
   - Executed `samecard_stock` and all `8` SHA-verified `.npz` checkpoints on the same physical `NVIDIA RTX PRO 5000 Blackwell` with bit-exact greedy parity.

---

## 2. Computational & Identical-Token Unseen Half-1 Results ([result.json](../../../studies/04-round-2-overlap/runs/postbank-samehistory-tower-rotational-receiver-hub/result.json))

| Arm | Description | `RMSNorm` Denom Drift | Unseen H1 `0a` Diff | Unseen H1 Donor Closure | Unseen H1 1D Op Closure | Unseen H1 4D Op Closure | Unseen Clean `z_L34` Drift | Active / Intact Sel. |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`R1d`** | Same-hist `star_ref_var` $k_{\text{op}}=4$ `SO(d_h)` (Phys) | **`0.0556%`** | `0.0` | **`+9.63%`** | **`+44.35%`** | **`+11.34%`** | **`0.0483`** (`5.66× < R1c`) | **`8.76×`** |
| **`A1d`** | Same-hist `star_ref_var` $k_{\text{op}}=4$ Additive (Phys) | `0.3740%` (`6.7×` worse) | `0.0` | `+1.35%` | `+5.82%` | `+2.91%` | `0.0395` | `1.91×` |
| **`R5d`** | Symbolic Disjoint-12 in `so(U_{R1d}^perp)` on `R1d` | **`0.0554%`** | `0.0` | **`+13.77%`** | **`+44.05%`** | **`+12.37%`** | `0.0955` | `4.15×` |
| **`R7du`** | Unprojected `R3ds @ R5d @ W_0` overwrite control | `0.0628%` | `0.0` | `+13.75%` | `+44.47%` | `+12.38%` | `0.0978` | `4.06×` |
| **`R7d`** | 3-Domain `so((U_{R1d} ⊕ U_{R5d})^perp)` tower on `R5d` | **`0.0812%`** | `0.0` | **`+13.72%`** | **`+44.02%`** | **`+12.27%`** | `0.0962` | `4.11×` |
| **`R7a`** | 3-Domain `so((U_{R1} ⊕ U_{R5a})^perp)` tower on `R5a` | **`0.0647%`** | `0.0` | `+4.15%` | **`+46.21%`** | `+2.31%` | `0.0955` | **`5.01×`** |
| **`R3ds`** | Standalone same-hist `DNA-Half-0` `SO(d_h)` (`0` Phys) | **`0.0450%`** | `0.0` | `+0.18%` | `+0.38%` | `+0.09%` | **`0.0172`** (`4.98× < R3d`) | `0.65×` |
| **`R3dk`** | `DNA-Half-0` + prompt-end Phys KAR Stars (`0` Phys ans) | **`0.0470%`** | `0.0` | `+0.51%` | `+2.05%` | `-0.16%` | `0.0423` | `1.03×` |

### 3-Domain Orthogonal-Complement & Pythagorean Drift Law Verification (`Theorem d3`)
- **`R7d` (`so((U_{R1d} ⊕ U_{R5d})^perp)`):** Pairwise active-subspace principal cosines `(1,2) = 0.000000`, `(1,3) = 0.000000`, `(2,3) = 0.000000` (vs unprojected `R7du`: **`0.966303`** on `(1,3)` and **`0.600606`** on `(2,3)`), max commutator error **`1.29e-14`**, max 3-way abelian order-invariance error **`1.74e-14`**, post-BF16 max $U_1 / U_2$ overwrite cut **`7.85×` / `5.80×`** (`0.2378% / 0.2204%` mean), and 24-head Pythagorean Frobenius squared drift `1.485304 + 37.677320 + 0.887645 = 40.050268 == 40.050268` (**max head abs error `4.44e-16`** vs `8.11e-3` in `R7du`).
- **`R7a` (`so((U_{R1} ⊕ U_{R5a})^perp)`):** Pairwise principal cosines **`0.0, 0.0, 0.0`**, commutator error **`1.26e-14`**, 3-way order invariance **`1.72e-14`**, and 24-head Pythagorean error **`3.55e-15`** (`0.687907 + 38.668485 + 0.815958 = 40.172350 == 40.172350`).
- **Shared Relational Eigenplane Alignment (`Theorems d4–d5`):** Standalone `R3ds` (`DNA`) aligned spontaneously with Physics `R1d` at **`0.966303`** (`mean_max` `0.878 / 0.730 / 0.859` across `L23/24/25`); adding zero-answer prompt-end Physics KAR Stars (`R3dk`) raised Physics alignment to **`0.994359`** (`mean_max` **`0.988 / 0.965 / 0.977`**) while preserving `0.999982` DNA subspace alignment and cutting Half-0 Physics KAR `r_drop` / `a_rise` role-swap leak **`-39.7%` (`0.00799 → 0.00482`)** and **`-45.6%` (`0.00282 → 0.00153`)**.

---

## 3. Same-Card (`pro5000_gpu1`) `150 + 16`-Prompt Paired Behavioral Ledger (`[kept / gained / lost]`)

> **Cross-Card Unmodified Stock Baseline Note (`RTX 5080` vs `CloudRift RTX 5090` vs `RTX PRO 5000`):** Every Phase VI run pairs each edited checkpoint strictly against `samecard_stock` captured on the **same GPU card** (interrupted `53807bee` partial `eval_cr5090_us_gpu0_*.json` files were moved to trash before `pro5000_gpu1` evaluation so shard baselines never mix). Across GPU architectures (`GGML_CUDA_DISABLE_FUSION=1`, greedy `temp=0`, `n_threads=1`), `samecard_stock` was `150/150` (`100%`) string-identical across US CloudRift `RTX 5090` VMs, whereas `pro5000_gpu1` (`NVIDIA RTX PRO 5000 Blackwell`, `GPU 1` beside `GPU 0` `RTX 5070 Ti`) differed in decoded text on `46/166` Stock prompts, shifting unmodified Stock totals from `78/138` (`local5080_gpu0`: `Clean 7/30 [sub=13]`, `Cross-90 DNA 2/10`) and `79/138` / `83/154` (`cr5090_us_gpu0`: `Clean 7/30 [sub=14]`, `Cross-90 DNA 3/10`, `DNA-H1 4/16 [bug=5]`) to **`81/138` / `85/154`** (`pro5000_gpu1`: `Clean 8/30 [sub=10]`, `expanded-085-h1` complete, `Cross-90 DNA 4/10`, `DNA-H1 4/16 [bug=3]`). Compare cross-run gains using same-card `[kept / gained / lost]` deltas (`+11` on `R5d`, `+12` on VI-B `R5a`).

| Arm | Clean-60 H1 (`/30`) | H1 `W15` (`/15`) | Faraday `P2` (`/16`) | Symbolic H1 Task (`/24`) | Symbolic H1 Op (`/24`) | 3D Arith (`/10`) | Cross-90 DNA (`/10`) | Sealed DNA-H1 (`/16`) | Combined DNA (`/26`) | Cond (`/30`) | Ord (`/18`) | 150-Panel (`/138`) | Full Total (`/154`) |
|---|---|---|---|---|---|---|---|---|---|---|---|---:|---:|
| **`samecard_stock`** | `8/30` (`sub=10, dpr=5`) | `3/15` | `9/16` (`noun 2/4`) | `6/24` | `8/24` | `6/10` | `4/10` | `4/16` (`bug=3`) | `8/26` | `30/30` | `18/18` | `81/138` | `85/154` |
| **`R1d`** (Same-hist `SO(d_h)`) | **`10/30 [8/2/0]`** (`0` losses!) | `3/15 [3/0/0]` | `7/16 [7/0/2]` | `8/24 [5/3/1]` | `9/24 [6/3/2]` | `6/10 [6/0/0]` | `2/10 [1/1/3]` | **`6/16 [3/3/1]`** | `8/26 [4/4/4]` | **`30/30`** | **`18/18`** | `81/138` (`+0`) | **`87/154` (`+2`)** |
| **`A1d`** (Same-hist Additive) | `10/30 [4/6/4]` (`4` lost) | **`5/15 [2/3/1]`** | `7/16 [5/2/4]` | `3/24 [3/0/3]` (`-50%`) | `5/24 [5/0/3]` | `6/10 [6/0/0]` | `3/10 [3/0/1]` | `4/16 [2/2/2]` | `7/26 [5/2/3]` | **`30/30`** | **`18/18`** | `77/138` (`-4`) | `81/154` (`-4`) |
| **`R5d`** (`so(U_{R1d}^perp)` Sym) | **`12/30 [6/6/2]`** (`rq=26, dpr=1`) | **`4/15 [1/3/2]`** | **`9/16 [7/2/2]`** | **`14/24 [5/9/1]`** (`2.33×`) | **`15/24 [7/8/1]`** | `6/10 [6/0/0]` | `3/10 [3/0/1]` | `4/16 [0/4/4]` | `7/26 [3/4/5]` | **`30/30`** | **`18/18`** | **`92/138` (`+11`)** | **`96/154` (`+11`)** |
| **`R7du`** (Unproj `R3ds @ R5d`) | **`12/30 [6/6/2]`** (`av=17, sub=9`) | **`4/15 [1/3/2]`** | `8/16 [6/2/3]` | **`14/24 [5/9/1]`** | `14/24 [7/7/1]` | `6/10 [6/0/0]` | `3/10 [1/2/3]` | `4/16 [0/4/4]` (`bug=1`) | `7/26 [1/6/7]` | **`30/30`** | **`18/18`** | `91/138` (`+10`) | `95/154` (`+10`) |
| **`R7d`** (3-Dom `so((U_1⊕U_2)^perp)`) | **`10/30 [6/4/2]`** (`rq=24, dpr=3`) | **`4/15 [1/3/2]`** | **`9/16 [7/2/2]`** | **`12/24 [5/7/1]`** (`2.0×`) | **`12/24 [7/5/1]`** | `6/10 [6/0/0]` | `4/10 [1/3/3]` | `3/16 [1/2/3]` (`bug=1`) | `7/26 [2/5/6]` | **`30/30`** | **`18/18`** | **`89/138` (`+8`)** | **`92/154` (`+7`)** |
| **`R7a`** (3-Dom on `R5a`) | **`10/30 [6/4/2]`** (`rq=25, dpr=3`) | `3/15 [1/2/2]` | **`9/16 [7/2/2]`** | `10/24 [3/7/3]` | `11/24 [6/5/2]` | **`7/10 [6/1/0]`** | `2/10 [1/1/3]` | `2/16 [1/1/3]` | `4/26 [2/2/6]` | **`30/30`** | **`18/18`** | `86/138` (`+5`) | `88/154` (`+3`) |
| **`R3ds`** (Same-hist DNA only) | `9/30 [7/2/1]` (`av=16, dpr=6`) | **`4/15 [3/1/0]`** | **`9/16 [7/2/2]`** (`noun 3/4`) | `6/24 [6/0/0]` | `7/24 [7/0/1]` | `6/10 [6/0/0]` | `3/10 [3/0/1]` | `3/16 [2/1/2]` | `6/26 [5/1/3]` | **`30/30`** | **`18/18`** | `81/138` (`+0`) | `84/154` (`-1`) |
| **`R3dk`** (DNA + 0-Ans KAR Stars) | **`10/30 [6/4/2]`** (`dpr=3`, `-50%`) | `3/15 [2/1/1]` | `7/16 [7/0/2]` (`noun 2/4`) | `6/24 [5/1/1]` | `9/24 [6/3/2]` | `6/10 [6/0/0]` | `3/10 [3/0/1]` | **`6/16 [2/4/2]`** (`bug=1`) | **`9/26 [5/4/3]`** | **`30/30`** | **`18/18`** | `80/138` (`-1`) | **`86/154` (`+1`)** |

---

## 4. What Phase VI-D Established & Honest Boundaries

1. **Pillar 1 Confirmed (`R1c → R1d` and `R1d` vs `A1d`):** Replacing cross-wording `c_unit_loo_var` (`136.45×` inflated) with same-history `star_ref_var` completely cured Phase VI-C `R1c`'s over-rotation collapse (`Clean 2/30 → 10/30 [8/2/0]`, `Arith 0/10 → 6/10`, `Cond 17/30 → 30/30`, **`49/154 → 87/154` [`+38` prompts; `46/138 → 81/138`, `+35` on 150-panel]**) with **zero losses on Stock's 8 right answers**, while matched additive `A1d` lost `4/8` right answers (`[4/6/4]`) and collapsed Unseen Symbolic `6/24 → 3/24` (`81/154`, `-6` behind `R1d`).
2. **Pillar 2 Confirmed on 2-Domain (`R5d` `92/138` / `96/154`, New Rotational Hub High) and 3-Domain Stability (`R7c → R7d` `+37` prompts), with an Honest Boundary on 3rd-Domain Shared-Plane Locking:**
   - Building `so(U_{R1d}^perp)` Symbolic on top of well-damped `R1d` (`R5d`) hit `wrong_trace_approximated_correct_trace` and reached the **highest score of any Phase-VI rotational arm** (`92/138` [`+11`] and `96/154` [`+11`], `Clean 12/30 [6/6/2]`, `req 26/30`, `dpr 5 → 1`, `Symbolic 14/24` [`2.33×` Stock], `P2 9/16`, `Cond 30/30`, `Ord 18/18`).
   - Fixing preservation units lifted the 3-domain `so((U_1 ⊕ U_2)^perp)` tower `R7c → R7d` by **`+37` prompts (`55/154 → 92/154`, `+7` over Stock)**. However, because DNA's natural repair directions share `0.9663` principal cosine with `U_{R1d}` and `0.6006` with `U_{R5d}`, locking Domain 3 strictly inside `(U_1 ⊕ U_2)^perp` plus `638×` tighter `dna_star_ref_var` prevented Domain 3 from lifting Unseen DNA above Stock (`7/26` on `R7d`, `4/26` on `R7a` vs `8/26` Stock), whereas gentle 1-step unprojected `R3ds` (`||R_3 - I||_F^2 = 0.09` vs `37.68`) barely disturbed `R5d` (`R7du`: `95/154`, `P2 8/16` vs `R7d` `P2 9/16`).
3. **Pillar 3 Confirmed (`R3ds` vs `R3dk` — Cross-Domain Shared Relational Role-Addressing):**
   - Same-history `dna_star_ref_var` restored `R3ds` `Faraday P2` from Phase VI-C `R3d`'s `3/16` back to **`9/16` (`noun 3/4`)** while retaining zero-shot Physics gain (`9/30 [7/2/1]`, `avail 13 → 16`).
   - Adding **only zero-answer prompt-end Physics KAR Equivariance Stars** (`R3dk`, **zero Physics answer traces or labels**) aligned active eigenplanes to `0.9944` with Physics, cut Physics `req_drop_plus_rise` role-swap errors in half (`6 → 3`), lifted zero-Physics-answer `Clean-60-v2` H1 to **`10/30 [6/4/2]`**, AND lifted Unseen DNA **`6/26 → 9/26 [5/4/3]` (`DNA-H1-16: 3/16 → 6/16 [2/4/2]`, `no_del_shift_bug: 3 → 1`)** — demonstrating directly that Physics energy-role disambiguation and DNA indel frameshift tracking share a common relational query subspace at `Hub-3` (`Q23..25`).
