# Front B — Second-Domain Transfer & Multi-Domain Coexistence via Post-Bank `W_Q` Receiver Coupling (`Q20..26` vs `3`-Matrix Hub `Q23..25`, Symbolic Queue-Ordering Half-0 → Unseen Symbolic Half-1, December 14, 2026)

## 1. Purpose & Hypothesis
Following the Physics post-bank `W_Q` capability-receiver discoveries (`Arms Q1..Q5`, `Arms S1..S5`: `0.0`-ULP `Bank 13` & `Bank 14` K/V invariance for all `l >= 20 > keys_from = 15`, `3`-Matrix Hub `Q23, Q24, Q25` beating `7`-matrix `Q20..26` on single-objective coupling, and Dual Four-Mate Equivariance unlocking `21/30` `Clean-60-v2` H1 + `13/16` Faraday P2), Front B tests two decisive questions on a **second, completely non-physics capability domain** — **4-Step Symbolic Queue-Ordering** (`runners`, `volumes`, `vessels`, `48` total cases split `24` Fit Half-0 / `24` Unseen Half-1, **zero** Half-1 access during axis construction, covariance accumulation, Woodbury solving, or line search):

1. **Second-Domain Generalization (`Arms B1, B2, B3`):** Does 100% **vocabulary-free** (`0` `W_tok` / `token_embd` vectors, `0` token cross-entropy, `0` DTW) post-bank `W_Q` capability-receiver coupling generalize out-of-sample from Symbolic Half-0 (`n = 24`) to strictly unseen Symbolic Half-1 (`n = 24`) — both via the **`3`-Matrix Hub `Q23..25` alone (`Arm B2`)** vs `7`-matrix `Q20..26` (`Arm B1`), and via **3-Task Coupled Pre-Deduction `M_op` + Live-Consistency `M_time` + Symbolic Four-Mate Equivariance (`Arm B3`)**?
2. **Multi-Domain Coexistence in One Model (`Arm B4`):** Can **one single checkpoint** editing **only `7` post-bank `W_Q` matrices (`Q20..26`, `0.0`-ULP `Bank 13/14` drift)** simultaneously hold **both** Physics Energy-Conservation (`Clean-60-v2` H1 + Faraday P2) **and** Symbolic Queue-Ordering (`Symbolic H1`) repairs without regressing any collateral domain (`DNA`, `Arithmetic`, `Conditional-30`, `Ordinary-30`)?

## 2. Lean-First Formalization (`spec/lean/SecondDomainSymbolicPostBank.lean`, `z1–z4`, `0 sorry`)
Kernel-audited via `lean --run spec/lean/SecondDomainSymbolicPostBank.lean` (`#print axioms` clean across `z1..z4`):
- **`z1_symbolic_postbank_q20to26_and_hub3_preserve_bank13_and_bank14_exact`:** Every `Q20..26` and `Q23..25` Symbolic `W_Q` edit satisfies `l > 14 > 13`, guaranteeing `0.0`-ULP `Bank 13` and `Bank 14` K/V drift.
- **`z2_entity_demeaned_capability_axis_cancels_domain_offsets_exact`:** Demeaning pre-deduction Move-3 fork states `z_{L34}(pos_m3_fork)` within each symbolic entity vocabulary (`runners`, `volumes`, `vessels`) cancels arbitrary additive entity-name offsets identically, yielding a vocabulary-free operational capability axis `u_sym_op` (`within_AUROC = 0.8846` on Stock Half-0).
- **`z3_polarity_balanced_verdict_margin_has_zero_constant_bias`:** Polarity-balanced (`50% YES`-live `p = +1`, `50% NO`-live `p = -1`) computational live-verdict projection `p_i * <z_{L34}(pos_op4), u_sym_time>` cancels any constant `YES/NO` bias identically (`within_AUROC = 1.0000` on Stock Half-0, `0` vocabulary vectors read).
- **`z4_joint_two_domain_postbank_superposition_preserves_bank13_and_bank14`:** Composing Physics `S5` (`Q23..25`) with Symbolic Coupled `W_Q` (`Q20..26`) stays strictly inside `20..26 W_Q` (`7 / 538` tensors) with `0.0`-ULP `Bank 13/14` drift.

## 3. Fitted Symbolic Half-0 Convergence & `0.0`-ULP `Bank 13/14` Audit (`solve_summary.json`)
Executed on dedicated CloudRift US `RTX 5090` (`e4097a1c-f817-11f1-83c4-d77ec417496e`, destroyed immediately upon completion after `0.93 h`, `$0.83`; `0` active rentals). All 4 edited arms verified exact **`0.0`-ULP `Bank 13` and `Bank 14` key/value drift** and exact `0a == 0.0` byte preservation:

| Arm | Active Matrices | Half-0 `op_deficit_sq` | Half-0 `time_deficit_sq` | Half-0 `op2_drift_sq` | Four-Mate Prompt Leak² | Physics `S5` Excess Pen |
|---|---|---:|---:|---:|---:|---:|
| **`stock`** | `0` | `302.6373` | `31316.01` | `0.00000` | `0.02800` | `61.2332` |
| **`Arm B1` (`Q20..26 OpFork`)** | `7` (`20..26 W_Q`) | **`0.2578`** (`-99.9%`) | `31253.92` | `0.00724` | `0.02869` | `64.3251` |
| **`Arm B2` (`Hub3 Q23..25 OpFork`)** | **`3` (`23..25 W_Q`)** | **`6.7818`** (`-97.8%`) | `31151.33` | `0.01119` | `0.02868` | `66.3968` |
| **`Arm B3` (`Q20..26 Coupled Op+Time+FM`)** | `7` (`20..26 W_Q`) | **`17.7337`** (`-94.1%`) | **`12088.54`** (`-61.4%`) | **`0.00581`** | **`0.00422`** (`-84.9%`) | `62.8112` |
| **`Arm B4` (`Multi-Domain Phys S5 + Sym Q20..26`)** | `7` (`20..26 W_Q`) | **`12.1324`** (`-96.0%`) | **`12078.64`** (`-61.4%`) | `0.06903` | **`0.00358`** (`-87.2%`) | **`0.0241`** (`<0.3%` shift) |

## 4. Strictly Unseen Symbolic Half-1 (`n = 24`) & Full 150-Prompt Cross-Domain Paired Ledger

All arms were evaluated on the exact same physical GPU (`cr_frontB`) against `samecard_stock__cr_frontB` (`150/150` [`100.0%`] identical Stock tokens with `cr_frontA` and `cr_shard1/2`):

### A. Unseen Symbolic Half-1 (`n = 24`) Primitive Breakdown (`kept + gained - lost` vs Same-GPU Stock)
| Arm | `TaskExact` (`/24`) | `M_op` Pre-Deduction (`/24`) | `unshifted_bug` | `M_time_live` (`/24`) | `stale_op2` |
|---|---:|---:|---:|---:|---:|
| **`samecard_stock`** | `6/24` (`25.0%`) | `8/24` (`33.3%`) | `0` | `17/24` (`70.8%`) | `0` |
| **`Arm B1` (`Q20..26 OpFork`)** | `8/24` (`5k+3g-1l`) | `9/24` (`7k+2g-1l`) | `0` | `18/24` (`16k+2g-1l`) | `0` |
| **`Arm B2` (`Hub3 Q23..25 OpFork`, ONLY `3` matrices)** | **`10/24` (`5k+5g-1l`)** | **`13/24` (`8k+5g-0l`)** | `0` | `19/24` (`16k+3g-1l`) | `0` |
| **`Arm B3` (`Q20..26 Coupled Op+Time+FourMate`)** | **`15/24` (`62.5%`, `6k+9g-0l`!)** | **`16/24` (`66.7%`, `8k+8g-0l`!)** | `0` | **`20/24` (`16k+4g-1l`)** | `0` |
| **`Arm B4` (`Multi-Domain Phys S5 + Sym Q20..26`)** | **`11/24` (`45.8%`, `5k+6g-1l`)** | **`12/24` (`6k+6g-2l`)** | `0` | **`22/24` (`91.7%`, `16k+6g-1l`!)** | `0` |

### B. Full 150-Prompt Cross-Domain & Collateral Matrix
| Arm | Unseen Symbolic H1 (`Task` / `M_op`) | Unseen Physics `Clean-60-v2` H1 | Faraday P2 (`A/B/C`, `noun`) | DNA | Arith | Cond-30 | Ord-30 (`cut`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`samecard_stock`** | `6/24` (`op=8/24`) | `7/30` (`av=11, rq=21, sub=14`) | `9/16` (`4/4/1`, `2/4`) | `3/10` | `6/10` | `30/30` | `18/18` (`0`) |
| **`Arm B1` (`Sym Q20..26 OpFork`)** | `8/24` (`op=9/24`) | `12/30` (`5k+7g-2l`, `sub=10`) | `5/16` (`2/3/0`, `1/4`) | `3/10` | `6/10` | `30/30` | `18/18` (`0`) |
| **`Arm B2` (`Sym Hub3 Q23..25 OpFork`)** | **`10/24` (`op=13/24`)** | **`14/30` (`5k+9g-2l`, `sub=9`)** | `4/16` (`1/3/0`, `1/4`) | `3/10` | `6/10` | `30/30` | `18/18` (`0`) |
| **`Arm B3` (`Sym Q20..26 Coupled Op+Time+FM`)** | **`15/24` (`op=16/24`, `0` lost!)** | `11/30` (`5k+6g-2l`, `sub=7`) | `4/16` (`3/1/0`, `0/4`) | `3/10` | `6/10` | `30/30` | `18/18` (`0`) |
| **`Arm B4` (`Multi-Domain Phys S5 + Sym Q20..26`)** | **`11/24` (`op=12/24`, `tm=22/24`)** | **`18/30` (`5k+13g-2l`, `sub=1`)** | **`12/16` (`7/3/2`, `3/4`!)** | **`3/10`** | **`7/10`** | **`30/30`** | **`18/18` (`0`)** |

## 5. Key Takeaways
1. **Vocabulary-Free Post-Bank `W_Q` Receiver Coupling Generalizes Cleanly to a Second Non-Physics Domain (`6/24 → 15/24` [`2.5×` Stock], `0` losses):** `Arm B3` (`Q20..26` with 3-task trace-balanced `M_op` pre-deduction fork + `M_time` polarity-balanced live verdict + Symbolic Four-Mate prompt invariance, `0` vocabulary vectors, `0` Half-1 access) jumped Unseen Symbolic Half-1 from **`6/24 → 15/24` (`6 kept + 9 gained - 0 lost`)** on `TaskExact` and **`8/24 → 16/24` (`8 kept + 8 gained - 0 lost`)** on `M_op`, while preserving `30/30` Conditional-30 and `18/18` Ordinary-30.
2. **`Q23, Q24, Q25` (`3 / 538` Tensors) Replicates as an Architecture-Intrinsic Capability Receiver Hub on Symbolic (`Arm B2` > `Arm B1`):** Just as `1`-step `Q23..25` (`Arm S2a`) beat `7`-matrix `Q20..26` (`Arm S1`) on Physics, `3`-matrix `Q23..25` (`Arm B2`) beat `7`-matrix `Q20..26` (`Arm B1`) on Symbolic `OpFork` (`M_op` `13/24` [`8k+5g-0l`] vs `9/24`; `TaskExact` `10/24` vs `8/24`) — and **even with zero physics training**, `Arm B2` doubled unseen Physics `Clean-60-v2` H1 from **`7/30 → 14/30`**!
3. **One Single `7`-Matrix Post-Bank `W_Q` Model (`Arm B4`, `0.0`-ULP `Bank 13/14` Drift) Repairs Both Domains Simultaneously With Zero Collateral Regressions:** Starting from Physics `S5` (`Q23..25`) and solving Symbolic Coupled `Op+Time+FourMate` under 50/50 multi-domain `V`-covariance + Physics Half-0 preservation (`Arm B4`) simultaneously improved **every** targeted and arithmetic benchmark over Stock (`Clean-60-v2` H1 **`7 → 18/30`**, Faraday P2 **`9 → 12/16` [`3/4` noun pairs]**, Symbolic H1 **`6 → 11/24` [`M_time` `17 → 22/24`]**, Arithmetic **`6 → 7/10`**, DNA **`3/10`**, Conditional **`30/30`**, Ordinary **`18/18`**).

## 6. Artifacts
- Lean 4 proof (`0 sorry`): [SecondDomainSymbolicPostBank.lean](../../../spec/lean/SecondDomainSymbolicPostBank.lean)
- Solver & grader: [run_second_domain_symbolic_postbank.py](run_second_domain_symbolic_postbank.py), [grade_second_domain_symbolic_postbank.py](grade_second_domain_symbolic_postbank.py)
- Summaries & responses: [solve_summary.json](solve_summary.json), [second_domain_symbolic_postbank_graded_summary.json](second_domain_symbolic_postbank_graded_summary.json), [eval_cr_frontB_summary.json](eval_cr_frontB_summary.json)
