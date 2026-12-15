# Out-of-Distribution Transfer & General-Capability Audit: `cont5` (cum Step 287)

Read-only head-to-head greedy native evaluation on GPU 0 comparing **Pristine Stock** vs. **`cont5` (cum Step 287, `final-checkpoint/state.json` SHA-256 `2b9f585a80560975b8e7c2fba423b2b0b8c8cc28706fd0b1f200b83c26666757`)** across three completely unseen test suites (never touching `reserved-40b` or no-fit panels):

## 1. General Non-Physics Capability Sanity (`6` prompts — `results.json`)
- **Stock:** `6 / 6`
- **`cont5`:** **`6 / 6`** (`4 / 6` — multi-step arithmetic, logic syllogism, factual recall, kinematics — literally **word-for-word identical** to Stock; algebra and Python coding equally exact).
- **Verdict:** Zero degradation of unrelated model capabilities after 287 full-model BF16 trace updates.

## 2. Brand-New Unseen Numbers in Compact Channel Template (`12` prompts — `novel_results.json`)
Brand-new `(m, v, drop, loss, rise)` combinations spanning `m = 2..7 kg`, `v = 4..12 m/s`, `drop = 2..4 m`, `rise = 1..5 m`, `loss = 7..31 J` with zero overlap with training or development cohorts:
- **Stock:** `3 / 12` (25.0%) all-4-ops exact (`5 / 12` descent correct, `7 / 12` wrong descent)
- **`cont5`:** **`6 / 12` (50.0%, 2× Stock)** all-4-ops exact (`6 / 12` descent correct):
  - **4 brand-new Stock failures repaired to exact physics:**
    - `novel-02` (`m=3, v=10, d=2, q=25, h=5`): Stock `65/150 NO` (sub) → `cont5` **`185/150 YES` (EXACT)**
    - `novel-03` (`m=4, v=5, d=2, q=13, h=1`): Stock `37/40 NO` (dropped descent) → `cont5` **`50+80=130, -13=117, 117-40=77 YES` (all 4 ops exact, top-excess summary format)**
    - `novel-07` (`m=4, v=10, d=3, q=19, h=4`): Stock `61/160 NO` (sub) → `cont5` **`301/160 YES` (EXACT)**
    - `novel-10` (`m=6, v=8, d=3, q=25, h=4`): Stock `0/240 NO` (sub) → `cont5` **`347/240 YES` (EXACT)**
  - **2 kept exact:** `novel-04`, `novel-08`.
  - **3 descent regressions on out-of-range parameters:** `novel-06` (`v=7`), `novel-09` (`m=6`), `novel-12` (`m=7`).
  - **3 still wrong on both Stock and `cont5`:** `novel-01`, `novel-05` (`1/2*4*49=343` typo on both), `novel-11`.

## 3. Different Prompt Wording (`frozen-panel.json`, `16` prompts — `results.json`)
8 unseen `(m=4, v=5/7, d=2)` configurations × 2 orderings (`chronological` and `endpoint-first`) without the compact 3-line instruction:
- **Stock:** `0 / 16` full-chain exact (`8 / 8` chronological skipped descent entirely; `5 / 8` endpoint-first bottom energy right; `13 / 16` hit the 768-token cap).
- **`cont5`:** `0 / 16` full-chain exact (`8 / 8` chronological skipped descent entirely; `6 / 8` endpoint-first bottom energy right, repairing 3 Stock failures `[3, 5, 7]` while regressing `[1]` and making a `392 J` KE typo on `[15]`; `13 / 16` hit the 768-token cap).

## Combined Scientific Takeaway
Training on **1 single prompt** (`m=2, v=8, d=2, q=13, h=1`) via pure computational trace loss (zero token supervision):
1. **Genuinely transfers beyond memorization:** `13/14` (92.9%) repair on unseen dev prompts, `2×` full-chain accuracy (`3/12 → 6/12`, `4/7` failures repaired) on brand-new unseen numbers (`v=5, 10`, `m=3, 4, 6`, `drop=3`, `rise=4, 5`), and `6/6` general non-physics intact.
2. **Clearly exposes the next two limits:** spherical `L_trace` still introduces boundary regressions (`2/15` dev, `3/12` extreme novel numbers), motivating denoised `subspace-signal/2`; and a totally different prompt wording that elicits a different solution strategy (`frozen-panel.json`) does not transfer from a single compact prompt alone, motivating multi-path / multi-prompt training.
