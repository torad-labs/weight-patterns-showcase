# Clean Native Stock `C_clean` Cohort (`Clean-60`) — Harvest, Word-for-Word Eye Audit & `Emergent` Trace Diagnostic (2026-11-28)

## Purpose
Auditing Old Cohort 60's `30` Stock Gemma 4 E2B "correct" answers showed that `28 / 30` (`93.3%`) contain broken intermediate physics (`"Potential Energy gained"` during a downhill descent, `"Initial State (Bottom of descent)"`, `"After Descent (Top of descent)"`, or `"KE unchanged"`). Approximating wrong answers' computation toward a `93.3%`-contaminated `C` cohort caps how clean the learned path can be.

Following Marcos's November 28 direction, we stayed **100% inside native Stock Gemma 4 E2B (`ORIGINAL_MODEL`)** on the **exact same un-nudged compact channel physics prompt** (zero externally written / replay text, zero prompt modification) to harvest a **`30 / 30` every-piece-physically-correct `C_clean` cohort** paired cell-for-cell with `30` single-stream `observe-stream`-verified greedy descent-subtraction failures (`W_clean`), then measured identical-token 70-matrix Stock traces and `io-influence-path/6` `Emergent` localization sharpness against Old `Cohort-60`.

- **Sealed exclusion respected:** `reserved-40b` and `reserved-40-original` were never opened or touched.
- **Computation-only training invariant preserved:** Output auditing is used **once upfront** solely to curate `C_clean` vs `W_clean` (`journal/2026-11-26-approximation-not-correction.md`); zero text or tokens enter localization, targets, solver, or evaluation.

---

## 1. Harvest Results (Why Greedy Fails & How Native Sampling Unlocks Clean Physics)

| Stage | Engine & Mode | Questions / Calls | Final-3 OK | Strict Every-Piece Clean | Clean `W` (`clean_w_sub`) | Elapsed |
|---|---|---:|---:|---:|---:|---:|
| Existing archive audit (`discovery`/`expanded`/`historical`, excl. `reserved-40*`) | `observe-stream` greedy (`temp=0.0`) | 311 | 124 | **11** (all `drop=2`) | 30 | — |
| Fresh balanced greedy sweep (`harvest_clean_cohort.py`) | `observe-stream` greedy (`temp=0.0`) | 200 (`50`/drop) | 41 | **1** (`drop=2`) | 73 | 811.8 s |
| Pilot Way B (light physics system nudge, `pilot_way_a_vs_b.py`) | `observe-stream` greedy (`temp=0.0`) | 20 (`5`/drop) | 3 | **0** (abandoned) | — | 108.7 s |
| Pilot Way A (zero prompt nudge, `temp=0.7, top_p=0.95`) | `observe-stream` sampled (`4` seeds) | 80 (`20×4`) | 12 | **4** (`2` spotless after tightened audit) | — | 427.7 s |
| Fast balanced greedy sweep (`harvest_fast_llama_server.py`) | `llama-server -np 12` greedy (`temp=0.0`) | 600 (`150`/drop) | 129 | **0** | 178 | 269.0 s |
| **Gold un-nudged native harvest (`sample_clean_c_fast.py`)** | `llama-server -np 12` (`top_k=64, top_p=0.95`, winner `temp=0.65`) | **2,200** (`0.47 s/q`) | 219 | **36** (`d1=8, d2=10, d3=11, d4=7`) | — | 1,045.1 s |

**Key empirical findings:**
1. **Why Stock greedy `C` is almost universally contaminated:** Across `800` fresh balanced greedy questions (`200` `observe-stream` + `600` `llama-server`, `170` passing the final 3 numbers), Stock fell into its greedy phrasing trap (`"Potential Energy gained"` on descent, `"Bottom of descent"` at start, `"Top of descent"` after descent) on **`>99%`** of passing answers (`1 / 800` clean).
2. **Prompt nudging failed (`0 / 20` clean, `3 / 20` `ok_final`):** Prepending a physics reminder hurt Gemma 4 E2B and was abandoned.
3. **Un-nudged native sampling (`temp = 0.65, top_p = 0.95, top_k = 64`) unlocked clean physics across all 4 drop heights:** Every single one of the `36` auto-audited candidates passed tightened physics checks (`PE` lost on descent -> `KE` gained, zero `"starts at the bottom"`, zero `"PE gained"`, consistent comparison inequalities, exact intermediate arithmetic, natural `<turn|>` ending, `<= 560` tokens).

---

## 2. Word-for-Word Physicist Eye Audit (`Clean-60` Cohort Selection)

Every single candidate across all `50` pooled hits (`36` from `gold-clean-c-pool.json`, `11` existing `discovery`/`expanded` greedy, `2` Way-A pilot, `1` earlier sampled) was read word-for-word. Even subtle physics slips missed by regex were rejected — including `"starts the climb from rest"` / `"velocity is zero after dissipation"`, `"work done by gravity during the descent is converted to potential energy"`, `"Potential Energy at bottom of descent = mgh_1"`, false intermediate equalities (`E_f = E_rough = mgh_f`), and kinetic surplus labeled as `E_final`.

From the **`37` spotless zero-defect answers**, we selected **`30` `C_clean`** paired cell-for-cell on `(drop, verdict)` and nearest `(m, v, rise)` with **`30` single-stream `observe-stream`-verified greedy `W_clean`** failures (`clean-60-cohort.json`), split symmetrically across `Half 0` (`15 C + 15 W`) and `Half 1` (`15 C + 15 W`):

| Group | `n` | `(drop, verdict)` Cells (Identical in Half 0 & Half 1) | Mean `(m, v, loss, rise)` | Sources |
|---|---:|---|---|---|
| **`C_clean`** | 30 | `d1: 4N/2Y`, `d2: 6N/10Y`, `d3: 4Y`, `d4: 4Y` (`20Y / 10N`) | `(4.57, 8.47, 22.37, 3.20)` | `21` Way-A `temp=0.65` + `1` Way-A `temp=0.7` + `8` existing greedy (`4` H0, `4` H1) |
| **`W_clean`** | 30 | `d1: 4N/2Y`, `d2: 6N/10Y`, `d3: 4Y`, `d4: 4Y` (`20Y / 10N`) | `(5.00, 8.73, 19.53, 3.23)` | `30 / 30` single-stream `observe-stream` greedy `clean_w_sub` (`13` harvest, `5` verified grid, `12` discovery/expanded) |

---

## 3. Identical-Token 70-Matrix Stock `Emergent` Diagnostic (`Clean-60` vs Old `Cohort-60`)

All `60` `(prompt, recorded_tokens)` sequences were captured under Stock `ORIGINAL_MODEL` via `observe-stream ... capture residual stream` (`29,387` decode steps, `70` matrices, `702.8 s`; bulky `stream.f32` and `turns.npy` deleted immediately after extraction; exact token IDs retained in `clean-60-observe-tokens.json`). `localize_cohort_steps` was fit strictly on `Half 0` (`15 C + 15 W`) and `score_external_steps_with_localizer` scored strictly unseen `Half 1` (`15 C + 15 W`, zero Half-1 labels read). Results are saved in `clean-60-emergent-diagnostic.json`:

| Metric (Stock Identical-Token 70-Matrix Traces) | Old `Cohort-60` (`93.3%` flawed `C`) | **`Clean-60` (`100%` spotless `C_clean`)** | Delta |
|---|---:|---:|---|
| Half-0 `gap_share_beyond_words` (median, `0f..34f`) | `0.1868` (`18.7%`) | **`0.3590` (`35.9%`)** | **`1.92×` stronger computational share** |
| Unseen Half-1 `gap_share_beyond_words` (median, `0f..34f`) | `0.3826` (Q1 `0.166`) | **`0.4107`** (Q1 **`0.264`**, Q3 **`0.514`**) | Tighter, higher lower quartile (`+0.098`) |
| Unseen Half-1 `original_separation` (Half-0 axis transfer) | `0.7184` | **`0.9202`** (`92.0%` retention!) | **`+28.1%` stronger out-of-sample transfer** |
| Unseen Half-1 `Emergent` peak `AUROC` (`W vs C`, zero H1 labels) | `< 1.0` (`3/15` C `> tau`) | **`1.0000`** (`15/15` W `0.794–0.998` vs `15/15` C `0.139–0.727`) | **Zero overlap (`100%` linear separation)** |
| Unseen Half-1 active `W` steps (`z_emerge > tau`) | `435 / 8,507` (`5.11%`) | **`683 / 7,422` (`9.20%`)** (`16–65`/trace) | Unmasks full wrong descent trace |
| Half-0 / Half-1 localized donor `SNR` (`gap_sq / S_loc`) | — | **`1.287` / `1.303`** (`S_loc = 0.0184 / 0.0177`) | Stable out-of-sample donor SNR |
| `tau_emerge` (`sqrt(C_emerge)`) | `0.2954` | `0.4552` (`C_emerge = 0.2072`) | Elevated by layout split inside `C_clean` (see below) |
| Top-5 Welch `SNR²` merges (`w_k`) | — | **`20a` (320.0), `19a` (198.0), `32a` (176.4), `18a` (164.2), `11a` (150.6)** | Sharp mid-to-late circuit concentration |

### Crucial Methodological Finding: Layout Split Inside `C_clean` vs `W_clean`
Inspecting per-member `peak_z_emerge` exposed an important structural nuance:
- All **`8 / 8` greedy `C_clean`** (`**Initial State:** ... **After Descent ...**` unnumbered layout, matching `W_clean`'s layout) sat cleanly in the upper band of `C` (`peak = 0.533–0.727`, `4–8` active steps each), while the **`22` sampled `C_clean`** (`**1. Initial Energy...**` numbered layout) sat in the lower band (`0.121–0.584`, `0–1` active steps on `19/22`).
- **Even when layout matches identically (`8` greedy `C_clean` vs `30` greedy `W_clean`), separation is still `100%` clean (`max greedy C = 0.7268 < min unseen W = 0.7942`)** — proving the genuine physics computation signal is real and completely separated.
- However, because `22/30` of `C_clean` uses numbered `**1. / 2. / 3.**` layout while `30/30` of `W_clean` uses unnumbered `**Initial State:**` layout, `Clean-60`'s `W -> C` gap combines **(a)** the true descent physics computation with **(b)** a native numbered-vs-unnumbered layout shift (which also raised `tau_emerge` from `0.295` to `0.455` because the `8` greedy `C_clean` differed from the `22` numbered `C_clean`!).

### Two Clean Next Steps
1. **Option A — Style-matched `Clean-60-v2` (~3 min prep before training):** Sample `22` `temp = 0.65` numbered-layout `clean_w_sub` failures to match `C_clean`'s exact `22 numbered / 8 unnumbered` split (`100%` pure physics difference with zero layout confound, dropping `tau_emerge` and isolating pure descent physics!).
2. **Option B — Train directly on `Clean-60` now (+ ordinary-text background staying anchor + damped `step_scale`):** Directly tests whether approximating greedy `W` toward Stock's own 100%-spotless `C_clean` manifold repairs unseen greedy failures with spotless intermediate physics (zero `"Potential Energy gained"` / `"Bottom of descent"`!) while keeping ordinary-prompt spillover near zero.

---

## Retained Files
- [clean-60-cohort.json](clean-60-cohort.json) — exact `30 C_clean + 30 W_clean` prompts, parameters, sources, halves, and full texts
- [clean-60-observe-tokens.json](clean-60-observe-tokens.json) — exact `observe-stream` token IDs for all `60` members
- [clean-60-emergent-diagnostic.json](clean-60-emergent-diagnostic.json) — full Stock 70-matrix `Emergent` localization, word-share, donor-SNR, and per-member peak report
- [gold-clean-c-pool.json](gold-clean-c-pool.json) & [gold-harvest-summary.json](gold-harvest-summary.json) — all `36` auto-audited `temp=0.65` candidates + harvest summary
- Scripts: [harvest_clean_cohort.py](harvest_clean_cohort.py), [pilot_way_a_vs_b.py](pilot_way_a_vs_b.py), [harvest_fast_llama_server.py](harvest_fast_llama_server.py), [sample_clean_c_fast.py](sample_clean_c_fast.py), [build_clean_60_cohort.py](build_clean_60_cohort.py), [diagnose_clean_cohort_emergent.py](diagnose_clean_cohort_emergent.py)
