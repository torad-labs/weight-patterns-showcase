# Front B — Second-Domain Transfer & Multi-Domain Coexistence via Post-Bank `W_Q` Receiver Coupling (`Q20..26` vs `3`-Matrix Hub `Q23..25`, Symbolic Queue-Ordering Half-0 → fit-withheld Symbolic Half-1, December 14, 2026)

[December 14 science correction](../../../records/retrospectives/2026-12-14-science-erratum.md) · /6 with Clean-60-v2 remains the reference. Harmony compares methods; X-Ray/V/Q/S/C/B are exploratory. H1 and P2 are repeatedly inspected development panels, not external confirmation. Brackets mean kept/gained/lost. P2 totals in the historical tables use the recorded adjustment unless explicitly labelled raw; see the ledger for both.

## 1. Purpose & Hypothesis
These interventions ask whether post-bank query changes can affect Symbolic task execution, and whether a combined edit retains both behaviors. B1–B3 use label-oriented state contrasts. The controller loads H1 data; no H1 labels were identified in the fit. B4 also uses a physics embedding contrast and S5 initialization.

## 2. Lean-First Formalization (`spec/lean/SecondDomainSymbolicPostBank.lean`, `z1–z4`, `0 sorry`)
Kernel-audited via `lean --run spec/lean/SecondDomainSymbolicPostBank.lean` (`#print axioms` clean across `z1..z4`):
The z1/z4 upstream statements are conditional, z2 treats paired offsets, and z3 assumes balanced polarities. The historical live average is **6 YES / 12 NO**, retaining **−b/3**. Five stale rows were all YES. Index parity placed **5/6 fitting squares** on both sides. Within-fit versus leave-one-out operator AUROC: 0.8846 vs 0.5615.

## 3. Historical dose and stop correction · December 14

[Erratum](solve_summary_erratum.json): B3 12,088.54 > 7,724.11 and B4 12,078.64 > 7,724.11. Both **step_budget_exhausted (2 GN steps)**, not converged. The original solve summary and its aliases remain historical.

- KV producers are layers **13 and 14**. Historical bank comparisons sampled the first **16 prefixes**, maximum absolute float difference rounded to eight decimals (1e−8 reporting granularity). Not an all-prefix bit audit, a 0a test, or proof about diverging generations. Post-bank ordering is conditional on identical inputs.

| Arm | Active Matrices | Half-0 `op_deficit_sq` | Half-0 `time_deficit_sq` | Half-0 `op2_drift_sq` | Four-Mate Prompt Leak² | Physics `S5` Excess Pen |
|---|---|---:|---:|---:|---:|---:|
| **`stock`** | `0` | `302.6373` | `31316.01` | `0.00000` | `0.02800` | `61.2332` |
| **`Arm B1` (`Q20..26 OpFork`)** | `7` (`20..26 W_Q`) | **`0.2578`** (`-99.9%`) | `31253.92` | `0.00724` | `0.02869` | `64.3251` |
| **`Arm B2` (`Hub3 Q23..25 OpFork`)** | **`3` (`23..25 W_Q`)** | **`6.7818`** (`-97.8%`) | `31151.33` | `0.01119` | `0.02868` | `66.3968` |
| **`Arm B3` (`Q20..26 Coupled Op+Time+FM`)** | `7` (`20..26 W_Q`) | **`17.7337`** (`-94.1%`) | **`12088.54`** (`-61.4%`) | **`0.00581`** | **`0.00422`** (`-84.9%`) | `62.8112` |
| **`Arm B4` (`Multi-Domain Phys S5 + Sym Q20..26`)** | `7` (`20..26 W_Q`) | **`12.1324`** (`-96.0%`) | **`12078.64`** (`-61.4%`) | `0.06903` | **`0.00358`** (`-87.2%`) | **`0.0241`** (`<0.3%` shift) |

## 4. fit-withheld Symbolic Half-1 (`n = 24`) & Full 150-Prompt Cross-Domain Paired Ledger

Stock decoded strings matched on 150/150 prompts across the S/C/B shards. Token IDs are not recorded.

### A. fit-withheld Symbolic Half-1 (`n = 24`) Primitive Breakdown (`kept + gained - lost` vs Same-GPU Stock)
| Arm | `TaskExact` (`/24`) | `M_op` Pre-Deduction (`/24`) | `unshifted_bug` | `M_time_live` (`/24`) | `stale_op2` |
|---|---:|---:|---:|---:|---:|
| **`samecard_stock`** | `6/24` (`25.0%`) | `8/24` (`33.3%`) | `0` | `17/24` (`70.8%`) | `0` |
| **`Arm B1` (`Q20..26 OpFork`)** | `8/24` (`5k+3g-1l`) | `9/24` (`7k+2g-1l`) | `0` | `18/24` (`16k+2g-1l`) | `0` |
| **`Arm B2` (`Hub3 Q23..25 OpFork`, ONLY `3` matrices)** | **`10/24` (`5k+5g-1l`)** | **`13/24` (`8k+5g-0l`)** | `0` | `19/24` (`16k+3g-1l`) | `0` |
| **`Arm B3` (`Q20..26 Coupled Op+Time+FourMate`)** | **`15/24` (`62.5%`, `6k+9g-0l`!)** | **`16/24` (`66.7%`, `8k+8g-0l`!)** | `0` | **`20/24` (`16k+4g-1l`)** | `0` |
| **`Arm B4` (`Multi-Domain Phys S5 + Sym Q20..26`)** | **`11/24` (`45.8%`, `5k+6g-1l`)** | **`12/24` (`6k+6g-2l`)** | `0` | **`22/24` (`91.7%`, `16k+6g-1l`!)** | `0` |

### B. Full 150-Prompt Cross-Domain & Collateral Matrix
| Arm | fit-withheld Symbolic H1 (`Task` / `M_op`) | fit-withheld Physics `Clean-60-v2` H1 | Faraday P2 (`A/B/C`, `noun`) | DNA | Arith | Cond-30 | Ord-30 (`cut`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`samecard_stock`** | `6/24` (`op=8/24`) | `7/30` (`av=11, rq=21, sub=14`) | `9/16` (`4/4/1`, `2/4`) | `3/10` | `6/10` | `30/30` | `18/18` (`0`) |
| **`Arm B1` (`Sym Q20..26 OpFork`)** | `8/24` (`op=9/24`) | `12/30` (`5k+7g-2l`, `sub=10`) | `5/16` (`2/3/0`, `1/4`) | `3/10` | `6/10` | `30/30` | `18/18` (`0`) |
| **`Arm B2` (`Sym Hub3 Q23..25 OpFork`)** | **`10/24` (`op=13/24`)** | **`14/30` (`5k+9g-2l`, `sub=9`)** | `4/16` (`1/3/0`, `1/4`) | `3/10` | `6/10` | `30/30` | `18/18` (`0`) |
| **`Arm B3` (`Sym Q20..26 Coupled Op+Time+FM`)** | **`15/24` (`op=16/24`, `0` lost!)** | `11/30` (`5k+6g-2l`, `sub=7`) | `4/16` (`3/1/0`, `0/4`) | `3/10` | `6/10` | `30/30` | `18/18` (`0`) |
| **`Arm B4` (`Multi-Domain Phys S5 + Sym Q20..26`)** | **`11/24` (`op=12/24`, `tm=22/24`)** | **`18/30` (`5k+13g-2l`, `sub=1`)** | **`12/16` (`7/3/2`, `3/4`!)** | **`3/10`** | **`7/10`** | **`30/30`** | **`18/18` (`0`)** |

## 5. Gains and losses

- B1–B3 use labelled sites and polarities but not a vocabulary vector for the Symbolic tasks. B2 Clean 14/30 [5/9/2] accompanies P2 3 raw → 4/16 [4/0/5]. B3 **15/24 [6/9/0]** Symbolic = **6/12** both correct, with one M_time loss, Clean **11/30 [5/6/2]**, P2 **4/16 [4/0/5]**.
- B4 starts from S5 and uses physics constraints: Clean **18/30 [5/13/2]**, P2 **12/16 [8/4/1]**, Symbolic **11/24 [5/6/1]**, DNA **+2/−2**. Not a no-physics control.

## 6. Artifacts
- Lean 4 proof (`0 sorry`): [SecondDomainSymbolicPostBank.lean](../../../spec/lean/SecondDomainSymbolicPostBank.lean)
- Solver & grader: [run_second_domain_symbolic_postbank.py](run_second_domain_symbolic_postbank.py), [grade_second_domain_symbolic_postbank.py](grade_second_domain_symbolic_postbank.py)
- Summaries & responses: [solve_summary.json](solve_summary.json), [second_domain_symbolic_postbank_graded_summary.json](second_domain_symbolic_postbank_graded_summary.json), [eval_cr_frontB_summary.json](eval_cr_frontB_summary.json)
