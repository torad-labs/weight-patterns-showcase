# Development-Cohort Preservation & Transfer Evaluation: `cont5` (cum Step 287)

Read-only greedy native evaluation on GPU 0 (`eval_dev_cohort.py`) of the sealed native BF16 checkpoint from `studies/04-round-2-overlap/runs/prechoice-trace-stock-stage-a-cont5` (local Step 230, cumulative Step 287, `final-checkpoint/state.json` SHA-256 `2b9f585a80560975b8e7c2fba423b2b0b8c8cc28706fd0b1f200b83c26666757`).

- **Scope:** Strictly the 30 development prompts in `records/development/2026-11-18-original-operation-witnesses/witnesses.json` (15 originally correct for preservation, 1 fitted wrong `discovery-05-channel-h1`, 14 other originally wrong for within-cohort transfer). Neither `reserved-40b` nor any no-fit / sealed panel was opened or touched.
- **Bit-exact native parity:** `discovery-05-channel-h1` reproduced `cont5/loop/230/capture/raw/discovery-05-channel-h1/result.json` bit-for-bit (`parity_with_step230_exact = true`).
- **Runtime:** `34.0 s` memfd restore + `83.3 s` for all 30 prompts (`117.9 s` total).

## Audited Results vs. Pristine Stock

| Subset | Stock (Exact Physics) | `cont5` cum 287 — Descent Correct | `cont5` cum 287 — All 4 Physics Ops Correct | `cont5` cum 287 — Strict Summary Format Match |
|---|---:|---:|---:|---:|
| Fitted wrong (`discovery-05-channel-h1`, `n=1`) | `0 / 1` | **`1 / 1` (100%)** | **`1 / 1` (100%)** | `1 / 1` (100%) |
| Unseen wrong development prompts (transfer, `n=14`) | `0 / 14` | **`13 / 14` (92.9%)** | **`13 / 14` (92.9%)** | `11 / 14` (78.6%) |
| Originally correct development prompts (preservation, `n=15`) | `15 / 15` | **`14 / 15` (93.3%)** | **`13 / 15` (86.7%)** | `12 / 15` (80.0%) |
| **Total 30 development prompts** | **`15 / 30` (50.0%)** | **`28 / 30` (93.3%)** | **`27 / 30` (90.0%)** | **`24 / 30` (80.0%)** |

## Exact Audit of the 6 Non-Strict-Summary Cases (Inspected by Eye in `responses.json`)
- **3 benign summary-line formatting variants (all 4 physics operations 100% exact, correct `Verdict = YES`):**
  - `expanded-068-h1` (transfer): `KE_i = 128`, `128 + 80 = 208`, `208 - 12 = 196`, `PE_climb = 40`; printed remaining top excess `196 - 40 = 156 J` on the `Available energy =` line.
  - `expanded-094-h1` (transfer): `KE_i = 160`, `160 + 100 = 260`, `260 - 20 = 240`, `PE_climb = 50`; printed remaining top excess `240 - 50 = 190 J` on the `Available energy =` line.
  - `expanded-064-h1` (preserve): `KE_i = 128`, `128 + 40 = 168`, `168 - 12 = 156`, `PE_climb = 40`; printed remaining top excess `156 - 40 = 116 J` on the `Available energy =` line.
- **1 remaining descent failure among transfer wrong prompts:**
  - `expanded-092-h1` (`m=5, v=8, drop=2, loss=12, rise=1`): still subtracted descent (`160 - 100 = 60`, `48 vs 50 -> NO`).
- **2 genuine regressions among originally correct prompts:**
  - `discovery-10-channel-h3` (`m=3, v=8, drop=1, loss=11, rise=3`): regressed to subtracting descent (`96 - 30 = 66`, `55 vs 90 -> NO`).
  - `discovery-00-channel-h3` (`m=2, v=4, drop=1, loss=9, rise=3`): descent & friction preserved (`16 + 20 = 36`, `36 - 9 = 27`), but climb miscalculated `h_total = 1 + 3 = 4 m -> 80 J` instead of `60 J` (`Verdict = NO` unchanged).
- **Fixed reference (`expanded-004-h1`, `44 J`):** `100%` preserved (`44 vs 20 YES`, exact).
