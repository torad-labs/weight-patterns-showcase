# Front A — Composing `V1b Retain` Soft Blocker Removal (`18..26 W_O`) with the `3`-Matrix Post-Bank Capability Receiver Hub (`Q23..25`) & Symmetric Dual Four-Mate Equivariance (`R+A`) (December 14, 2026)

[December 14 science correction](../../../records/retrospectives/2026-12-14-science-erratum.md) · /6 with Clean-60-v2 remains the reference. Harmony compares methods; X-Ray/V/Q/S/C/B are exploratory. H1 and P2 are repeatedly inspected development panels, not external confirmation. Brackets mean kept/gained/lost. P2 totals in the historical tables use the recorded adjustment unless explicitly labelled raw; see the ledger for both.

## 1. Purpose & Experimental Design
In our prior factorials:
- **`Arm V1b Retain`** (`18..26 W_O` soft blocker removal retaining `(I - L J) P` outside fitting inputs) broadened cross-domain OOD (`DNA 3 → 5–6/10`, `SymH1 6 → 9–11/24`, `C60-H1 7 → 14/30`), while
- S5: −64.1%/−70.0%, Tier A 8/8, Clean **21/30 [5/16/2]** (11 originally right + 10 originally wrong), P2 **12 raw → 13 adjusted /16 [8/5/1]**, Symbolic **5/24 [3/2/3]**. Three of 538 tensors; 10,191,937 of 12,582,912 eligible BF16 entries changed (≈0.20% of 5.1B). The ≈0.16% figure belongs to S2a.

C1a and C1b relinearize the hub after V1b. C2 uses seven queries. C3 starts at S5, then edits O at 24–26.

- C1b/C2: 9/13 tensors, including six O projections at 18,19,21,24,25,26. Both Clean 21/30 [7/14/0], P2 respectively 9/16 [7/2/2] and **6/16 [6/0/3]**. C3: six tensors, Clean 21/30 [5/16/2], P2 13/16 [8/5/1]. Removing 18,19,21 while changing order and parent does not isolate a relay.

## 2. Lean-First Formalization (`spec/lean/ComposeHub3AndRetainUnblocking.lean`, `w1–w4`, `0 sorry`)
Kernel-audited via `lean --run spec/lean/ComposeHub3AndRetainUnblocking.lean` (`#print axioms` clean across `w1..w4`):
- w1 is a conditional fixed-prefix statement; w2 is about dose, not a Retain identity.
- w3 assumes gain rises. The proxy rose at layer 23 (0.909→1.043), fell at 24 (0.867→0.744) and 25 (1.324→1.008).
- w4 concerns disjoint nullspaces and does not cancel all relinearization cross-terms.

## 3. Half-0 comparison

- KV producers are layers **13 and 14**. Historical bank comparisons sampled the first **16 prefixes**, maximum absolute float difference rounded to eight decimals (1e−8 reporting granularity). Not an all-prefix bit audit, a 0a test, or proof about diverging generations. Post-bank ordering is conditional on identical inputs.

| Arm | `wrong_deficit_sq` | `clean_drift_sq` | `fric_drift_sq` | `req_drift_sq` | `star_r_drop_leak_sq` | `star_a_rise_leak_sq` | `joint_obj` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`stock`** | `279.879` | `0.000` | `0.000` | `0.0000` | `0.12855` | `0.04571` | `280.053` |
| **`prior_armS5` (`Hub3 Q23..25 Dual R+A`)** | `6.402` | `26.946` | `1.457` | `0.0773` | `0.04614` | `0.01371` | `35.121` |
| **`samecard_armV1b_Retain` (`18..26 W_O`)** | `192.344` | `1.798` | `0.035` | `0.1229` | `0.14559` | `0.04506` | `195.128` |
| **`Arm C1a` (`V1b → 1-Step Hub3 Q23..25`)** | `17.213` | `21.556` | `1.681` | `0.1329` | `0.15732` | `0.04668` | `41.439` |
| **`Arm C1b` (`V1b → 2-Step Hub3 Q23..25 Dual R+A`)** | **`4.382`** | `25.238` | **`0.867`** | `0.2193` | `0.04748` | `0.01241` | **`31.587`** |
| **`Arm C2` (`V1b → 2-Step Q20..26 Dual R+A`)** | **`1.587`** | `26.301` | **`0.813`** | `0.1998` | **`0.03457`** | **`0.00773`** | **`29.753`** |
| **`Arm C3` (`S5 → Post-20 Retain 24a..26a`)** | `6.677` | `26.846` | `1.461` | **`0.0780`** | `0.04612` | `0.01368` | `35.304` |

## 4. Same-GPU 150-Prompt fit-withheld & Cross-Domain Paired Ledger (`cr_frontA`)
Front A and B matched 150/150 decoded Stock strings. No token-ID equality is established.

| Arm | `Clean-60-v2` fit-withheld H1 (`k+g-l`) | `W15` fit-withheld Wrong (`av / rq / dpr`) | Faraday P2 (`A/B/C`, `noun`) | DNA | Arith | Symbolic H1 (`op`) | Cond-30 | Ord-30 (`cut`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`samecard_stock`** | `7/30` (`av=11, rq=21, sub=14, dpr=4, clb=0`) | `3/15` (`5 / 11 / 2`) | `9/16` (`4/4/1`, `2/4`) | `3/10` | `6/10` | `6/24` (`8/24`) | `30/30` | `18/18` (`0`) |
| **`samecard_armV1b_Retain`** | `14/30` (`6k+8g-1l`, `sub=3, dpr=5`) | `5/15` (`9 / 8 / 4`) | `5/16` (`2/2/1`, `1/4`) | **`5/10`** | `6/10` | **`9/24` (`11/24`)** | `30/30` | `18/18` (`0`) |
| **`Arm C1a` (`V1b → 1-Step Q23..25`)** | `17/30` (`6k+11g-1l`, `sub=1, dpr=5, clb=1`) | `7/15` (`10 / 9 / 3`) | `6/16` (`3/2/1`, `1/4`) | `4/10` | `6/10` | **`10/24` (`12/24`)** | `30/30` | `18/18` (`0`) |
| **`Arm C1b` (`V1b → Hub3 Q23..25 Dual R+A`)** | **`21/30` (`7k+14g-0l`!, `sub=1, dpr=2, clb=2`)** | **`11/15` (`11 / 13 / 0`!)** | `9/16` (`5/2/2`, `1/4`) | **`5/10`** | `4/10` | `8/24` (`10/24`) | `30/30` | `18/18` (`0`) |
| **`Arm C2` (`V1b → Q20..26 Dual R+A`)** | **`21/30` (`7k+14g-0l`!, `sub=0, dpr=1, clb=1`)** | **`11/15` (`11 / 12 / 0`!)** | `6/16` (`3/2/1`, `1/4`) | **`5/10`** | `5/10` | `8/24` (`9/24`) | `30/30` | `18/18` (`0`) |
| **`Arm C3` (`S5 → Post-20 Retain 24a..26a`)** | **`21/30` (`5k+16g-2l`, `av=24, rq=25, sub=1`)** | `10/15` (`12 / 12 / 2`) | **`13/16` (`8/8 A, 3/4 B, 2/4 C`, `3/4`!)** | `3/10` | `6/10` | `7/24` (`8/24`) | `30/30` | `18/18` (`0`) |

## 5. Scope and losses

- C1b/C2: 9/13 tensors, including six O projections at 18,19,21,24,25,26. Both Clean 21/30 [7/14/0], P2 respectively 9/16 [7/2/2] and **6/16 [6/0/3]**. C3: six tensors, Clean 21/30 [5/16/2], P2 13/16 [8/5/1]. Removing 18,19,21 while changing order and parent does not isolate a relay.
- V1a Zero (τ=.05, scale=2) vs V1b Retain (.02, 1.5) changed dose too: Clean 17→16 and original-wrong 7→6, despite DNA 1→6. V1b replayed at 14 in Front A; V2 P2 13 originally, 12 in Q. At fixed settings, Retain−Zero before dose and rounding is τs P M⁻¹, not generally null on fit directions.

## 6. Artifacts
- Lean 4 proof (`0 sorry`): [ComposeHub3AndRetainUnblocking.lean](../../../spec/lean/ComposeHub3AndRetainUnblocking.lean)
- Solver & grader: [run_compose_hub3_and_v1b_retain.py](run_compose_hub3_and_v1b_retain.py), [grade_compose_hub3_and_v1b_retain.py](grade_compose_hub3_and_v1b_retain.py)
- Summaries & responses: [compose_solve_summary.json](compose_solve_summary.json), [compose_hub3_and_v1b_retain_graded_summary.json](compose_hub3_and_v1b_retain_graded_summary.json), [eval_cr_frontA_summary.json](eval_cr_frontA_summary.json)
