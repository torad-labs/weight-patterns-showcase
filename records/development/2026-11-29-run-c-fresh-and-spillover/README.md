# Run C (`io-influence-path-clean60-c-livediff`) Read-Only Native 60-Answer & 30-Prompt Ordinary-Spillover Diagnostic

- **Date:** November 29, 2026 (09:58–10:20 CT)
- **Model audited (read-only):** `studies/04-round-2-overlap/runs/io-influence-path-clean60-c-livediff/model/io-influence-path-clean60-c-livediff.gguf` (`9,311,304,896` bytes, SHA-256 `b1c3435545289ef8a473b11d8a61d9fc35ebf0a3ed602b77cae7723436338fb1`).
- **Scope:** Strictly read-only descriptive check on local RTX 5080 (GPU 0). Zero modifications under `studies/04-round-2-overlap/`, zero access to `reserved-40b` or any sealed panel; never enters any training loss, selection, or stopping rule.
- **Data:** `summary.json`, `clean60_responses.json`, `ordinary_responses.json`, `eval_run_c.py`.

---

## 1. Whole-GGUF Byte Integrity

- **`531 / 531`** non-target tensors byte-identical to Stock (`ORIGINAL_MODEL`).
- **Control `0a`:** byte-identical (`0` changed values).
- **Edited matrices (`65/70` written):** **`348,449,436`** BF16 values changed (exact match to `edit.json`), **`0` NaN/Inf**, SHA-256 exact match to `result.json`.

---

## 2. Clean-60-v2 Greedy Native Generation (Stock vs Run C, `observe-stream ... plain`)

*(Note: `Clean-60-v2`'s 30 `C_clean` reference traces were originally sampled at `temp=0.65`, so Stock greedy completes `8/30` on Half 0 and `7/30` on unseen Half 1; comparing greedy Stock vs greedy Run C on identical prompts gives an apples-to-apples descriptive readout.)*

| Split (30 prompts each) | Stock Greedy Complete | Run C Greedy Complete | Stock-Wrong Repaired | Stock-Right Kept | Run C Cutoffs |
|---|---:|---:|---:|---:|---:|
| **Strictly Unseen Half 1 (all 30)** | `7 / 30` (`23.3%`) | **`15 / 30` (`50.0%`, `+2.14×`)** | **`9 / 23`** | **`6 / 7` (`85.7%`)** | **`0 / 30`** |
| — Unseen Half 1 `cohort_W15` (`15`) | `2 / 15` | **`7 / 15`** | `6 / 13` | `1 / 2` | `0 / 15` |
| — Unseen Half 1 `cohort_C15` (`15`) | `5 / 15` | **`8 / 15`** | `3 / 10` | **`5 / 5` (`100%`)** | `0 / 15` |
| **Fitted Half 0 (all 30)** | `8 / 30` (`26.7%`) | **`11 / 30` (`36.7%`)** | `4 / 22` | `7 / 8` (`87.5%`) | **`0 / 30`** |

*(Even from 1 single live-differential pass closing `+17.71%` unseen localized squared error with `0/69` layers over the drift ceiling, strictly unseen greedy completion more than doubled from `7/30` to `15/30` with `0/60` cutoffs.)*

---

## 3. 30 Non-Descent Ordinary / General Prompts — Live Generation & Computational Trace Spillover

### Live native generation (`30` prompts: `6` general + `6` arithmetic + `6` language + `12` prose)
- **Verifiable tasks (`18`):** **`18 / 18` (`100%`) exact** (`eval_run_c.py` initially flagged `gen-coding` due to a two-dict `exec(code, globals, locals)` harness bug hiding top-level `import re` from inside `is_palindrome`; re-running Run C's verbatim generated Python in a single-dict `exec(code, ns)` passes `4 / 4` assertions cleanly, plus all `7` of Run C's own example prints).
- **Exact token-identical responses:** **`11 / 30`** overall (**`11 / 18`** verifiable) vs `v6`'s `6 / 30`.
- **Cutoffs:** **`0 / 30`** (Stock `0 / 30`); prose doubled words: `1` (Stock `1`).

### 70-Matrix Identical-Token Computational Spillover (`0a == 0.0` exact, zero background anchor)

| Metric (`step_rms_move_over_turn`, matrices `1..69`) | Old-60 `v6` (Frozen Donor) | **Run C (Live-Differential)** | Reduction |
|---|---:|---:|---:|
| Control `0a` (`max_abs_turn_diff / gain_diff`) | `0.0 / 0.0` | **`0.0 / 0.0`** | exact |
| **Ordinary Response RMS/turn (`all_30` median)** | `0.1498` | **`0.0363`** | **`4.13×` lower** |
| **Ordinary Prompt RMS/turn (median)** | `0.1584` | **`0.0374`** | **`4.24×` lower** |
| **Ordinary Prose-12 RMS/turn (median)** | `0.1449` | **`0.0326`** | **`4.44×` lower** |
| **General-6 / Arithmetic-6 / Language-6 median** | — | **`0.0374` / `0.0380` / `0.0383`** | — |
| **Peak single-matrix spillover (resp / prompt)** | `0.2628` (`9a`) | **`0.0649` (`15a`) / `0.0804` (`31f`)** | **`4.05×` lower peak** |

Live wrong-vs-correct cancellation (`localized_live_differential = True`) + matched-donor Stock anchoring slashed unanchored ordinary-prompt computational spillover by **more than `4×`** across every single non-descent category without using any ordinary-text background anchor.
