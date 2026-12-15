# Head-to-Head Evaluation: `subspace-signal/2` Stage A (11 updates) vs. Stock & 287-update `cont5`

Read-only greedy native evaluation on GPU 0 (`eval_subspace_stage_a.py`, `189.5 s` total, bit-exact parity with `loop/11` verified) of the sealed Step-11 BF16 checkpoint from `studies/04-round-2-overlap/runs/subspace-trace-stock-stage-a-v2` (`final-checkpoint/state.json` SHA-256 `55f189144290a925614ef325405d9b636af79535b399a0869c79d57b3e8503c3`), strictly excluding `reserved-40b` and no-fit panels.

## Head-to-Head Comparison

| Metric | Pristine Stock (`0` updates) | Spherical Stage A (`11` updates) | **`subspace-signal/2` Stage A (`11` updates, `22.7 min`)** | Spherical `cont5` (`287` updates, `~12 hr`) |
|---|---:|---:|---:|---:|
| Gen-0 gradient cosine `cos(g_trace/sig, g_pre)` | — | `-0.0203` | **`+0.0110` (positive!)** | `-0.0203` |
| First `91 J / 20 J / YES` repair on fitted prompt | never | Step `20` (`0/11` in Stage A) | **Step `3` (`6.7×` faster!)** | Step `20` |
| Steps holding `91 J` descent addition (Steps 3–11) | `0 / 9` | `0 / 9` | **`8 / 9` (relapse to subtraction at Step 8, recovered Step 9)** | oscillated |
| FFN20 `signed_error` (`+0.2859` → target `0`) | `+0.2859` | `+0.2784` (Step 11) | **`-0.1132` at Step 5 (crossed 0!)** | `+0.1213` (Step 287) |
| **Dev 30 — Non-fitted wrong (within-cohort, `n=14`)** | `0 / 14` | *(unrepaired)* | **`8 / 14` strict exact (`9 / 14` = 64.3% descent repaired)** | `11 / 14` strict (`13 / 14` = 92.9% ops exact) |
| **Dev 30 — Correct preservation (within-cohort, `n=15`)** | `15 / 15` | — | **`12 / 15` (80.0%) strict exact** (`13 / 15` descent; `44 J` & `discovery-00` exact; `discovery-10-h3` & `expanded-076-h1` regressed descent; `expanded-064-h1` set `Required=0`) | `12 / 15` strict (`13 / 15` ops, `14 / 15` descent) |
| **Brand-new unseen numbers (`n=12`)** | `3 / 12` (25%) | — | **`5 / 12` (41.7%) strict exact** (repaired `novel-02, 03, 11`!) | `5 / 12` strict (`6 / 12` ops exact) |
| **General non-physics sanity (`n=6`)** | `6 / 6` | — | **`6 / 6` exact** | `6 / 6` exact |

## Key Observations
1. **Massive speedup (`6.7×` to repair, `26×` fewer updates to match 287-step strict novel transfer):** After only **11 updates** (`22.7 min`), `subspace-signal/2` repaired `9/14` (64.3%) of non-fitted wrong dev descents (within-cohort: 13/14 wrong and 14/15 correct supplied frozen witness traces), preserved `13/15` descents and `12/15` strict exact originally-correct dev prompts (matching 287-step `cont5`'s `12/15` strict exact and keeping `discovery-00-channel-h3` exact), matched `cont5`'s `5/12` strict exact on genuinely unseen numbers (including `novel-11` `m=2, v=12, d=4, q=31, h=5 -> 193/100 YES` which neither Stock nor `cont5` solved), and kept `6/6` unseen general capabilities intact.
2. **Peak quality occurred at Steps 4–7 (before late `L_O` drift at Step 8):** `L_sig` bottomed out at Step 4 (`-81.3%`, `0.000392`, exact `91 J / 20 J / YES`) and Steps 5–7 held `ke_setup L_O_rms = 0.00007` and total `L_O_rms = 0.00183–0.00248` before Step 8 spiked to 984 tokens (`L_O_rms = 0.00934`) and settled at `0.00573` at Step 11. Selecting by `rolling_best` / watchdog `L_O` or extending Stage A with multi-prompt / Stage B continuation is the clear next lever.
