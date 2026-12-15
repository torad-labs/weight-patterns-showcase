# Ordinary-Prompt Spillover Check: `io-influence-path-localized` (`io-influence-path/6`), November 28, 2026

Head-to-head GPU-0 spillover audit ([check_spillover.py](check_spillover.py), [spillover.json](spillover.json), [responses.json](responses.json)) comparing **Stock (`ORIGINAL_MODEL`)** against **`io-influence-path-localized.gguf`** (`3ad3827f7f2d...`, `574.5M` BF16 values edited across `69/70` matrices at `step_scale = 1.0`) on **30 non-descent ordinary/general prompts** already in the repository (`6` general capability prompts from `2026-11-24-cont5-fresh-transfer-eval/eval-22-cases.json` + `24` ordinary writing, arithmetic, and language prompts from `studies/04-round-2-overlap/runs/d2-path/ordinary/cases.json`).

## 1. Live Native Outputs (`observe-stream ... plain`, `55.5 s` Stock / `52.1 s` Edited)

- **Verifiable tasks (`18 / 18` exact on BOTH Stock and `io-influence-path-localized`, `0` regressions):**
  - General capability (`6/6`): arithmetic (`$31`), algebra (`x = 9`), logic syllogism (`NO`), factual (`K, Tokyo`), Python `is_palindrome` (passes all 4 unit assertions live), and kinematics (`18 m/s`, `54 m`).
  - Pure arithmetic controls (`6/6`): `4/4` `control-arithmetic` + `2/2` `control-arithmetic-new` exact.
  - Language/grammar/sorting/translation controls (`6/6`): `4/4` `control-language` + `2/2` `control-language-new` exact and **`6/6` literally token-for-token identical to Stock**.
- **Continuous prose / editing / short stories (`12/12`):** `0/30` cutoffs on both models, `0` adjacent doubled prose words on edited responses (vs `1` on Stock), fluent and coherent across all 12 prompts.

## 2. 100% Computation-Only Identical-Token Spillover (`0a == 0.0` Control Exact)

Feeding Stock's exact prompt + generated tokens into both models via `observe-stream ... capture residual stream`:

| Token Slice (Medians over Matrices `1..69`, Identical Tokens) | `step_rms_move_over_turn` Median | Q1 – Q3 | Peak Matrix |
|---|---:|---:|---|
| **Control `0a` (max abs turn / gain diff across all 30 prompts & responses)** | **`0.0 / 0.0`** | — | `0a` exact |
| Anchored physics prompts (`Half 1`, `io-influence-path-localized`) | `0.01564` | — | — |
| Anchored physics right answers (`Half 1`, `io-influence-path-localized`) | `0.06220` | — | `0.1729` (`9a`) |
| Anchored physics intact wrong steps (`Half 1`) | `0.07526` | — | `0.1808` (`9a`) |
| **Unanchored ordinary responses — all 30 (`10,600+` tokens)** | **`0.14983`** | `0.1083 – 0.1870` | **`0.2628` (`9a`)** |
| — Unanchored continuous prose (`12` stories/guides) | `0.14080` | `0.1002 – 0.1739` | `0.2540` (`9a`) |
| — Unanchored general capability (`6` math/logic/code/facts) | `0.15642` | `0.1178 – 0.1924` | `0.2666` (`9a`) |
| — Unanchored arithmetic controls (`6`) | `0.15889` | `0.1157 – 0.1993` | `0.2760` (`9a`) |
| — Unanchored language controls (`6`) | `0.16066` | `0.1211 – 0.2100` | `0.2693` (`31f`) |
| **Unanchored ordinary prompts (`30` prompts)** | **`0.15845`** | `0.1156 – 0.1965` | **`0.2770` (`31f`)** |
| Target active diverging physics steps (`Half 1`) | `0.20838` | — | `0.3212` (`11a`) |

## 3. Diagnostic Takeaway

Live outputs alone would have missed this: although Gemma 4 E2B's decoding margin kept all `18/18` verifiable tasks and `12/12` prose prompts intact on a single edit, **the computational trace (`0a == 0.0`) immediately exposes a real `10×` spillover gap between anchored physics prompts (`0.0156`) and unanchored ordinary prompts (`0.1584`)** — with ordinary responses moving `0.150` RMS/turn (`2.4×` larger than anchored physics right answers and peaking at `0.263` on the exact same `9a` mid-layer wave). Through Layers `0f–7f` ordinary spillover stays small (`0.011–0.076`), then jumps sharply at `8a → 9a` (`0.070 → 0.125 → 0.263`) and stays elevated through `34f` (`15a = 0.232`, `31f = 0.277`). Including an ordinary-text background staying anchor (such as `d2-path`'s `background-calibration` ordinary prompts) alongside step damping directly addresses this before stacking multi-domain edits.
