# The independent reviewer Whole-Paper & Claim-to-Evidence Review — Paper 1 Update (November 24, 2026)

- **Reviewer:** Independent review subagent (`968500f8-3dce-4b0e-9495-7a042837863e`)
- **Review date:** November 24, 2026 (CT)
- **Final verdict:** **YES** (after fixing all 6 blocking defects and 6 numerical/wording findings from Pass 1, plus 3 minor polish items applied before commit)
- **Foundational documents read directly (including equations):**
  - `STATE.md`
  - `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf` (`a5761c87...`)
  - `reports/how-the-trace-derived-edit-works.pdf` (`10de7506...`)
  - `reports/how-the-path-edit-works.pdf` (`fced267c...`)
  - `reports/Iterative_Learning_from_Computational_Traces.docx` (`71cc3dfc...`)

## Pass 1 Findings (Initial Verdict: NO) and Pass 2 Verification (Final Verdict: YES)

Every blocking defect (**B1–B6**) and every concrete numerical/wording discrepancy identified in Pass 1 was fixed and re-verified directly against raw generation JSONs, rendered SVGs, `subspace_signal.py`, and `verify_round2.py`:

1. **B1 — `subspace-signal/2` Updates 3–11 relapse count:** Changed `"9/9 consecutive updates with zero relapse"` to **`8/9` updates across updates 3–11** (updates 3–7 and 9–11 held descent addition; update 8 relapsed to subtraction `64-40=24 J / 51 J / NO`, matching Figure 8's red diamond, and recovered at update 9). Verified in `paper.typ`, `milestone.md`, `STATE.md`, and `subspace-stage-a-eval/README.md`.
2. **B2 — `subspace-signal/2` (11-update) preservation counts:** Audited `results.json` (`dev_30`, `PRESERVE`, `n=15`): corrected `14/15` descent / `13/15` strict to **`13/15` descent preserved / `12/15` strict exact** (matching `cont5`'s `12/15` strict; `discovery-10-channel-h3` and `expanded-076-h1` regressed descent, `expanded-064-h1` preserved descent with `Required = 0 J`). Verified in `paper.typ`, `figure-7-prechoice-transfer.json`, `figures/prechoice-transfer-summary.svg`, `milestone.md`, `STATE.md`, and `subspace-stage-a-eval/README.md`.
3. **B3 — Within-cohort witness transfer vs. genuinely unseen evaluations:** Explicitly separated within-cohort development rows (`13/14` wrong and `14/15` correct supplied frozen witness traces to `subspace-signal/2`, and `28/30` supplied site selection for `u` in §4) from the genuinely unseen rows (`12` brand-new numerical combinations, `6` general non-physics tasks, `16` different-wording prompts), matching `Iterative_Learning_from_Computational_Traces.docx` ("What held out means here").
4. **B4 — `L_sig + L_O` broken-step range & above-stock overlap:** Corrected broken-step range from `0.0107–0.0310` to **`0.00647–0.03098`** (all well above Stock `0.003607`, peaking at `0.0107–0.0310` on uncorroborated spikes), noted explicitly that above Stock exact steps (`0.00650–0.00827`) overlap broken `KE_i = 128 J` steps (`0.00647–0.00732`), and confirmed that only three updates fall below Stock (updates 5, 6, 7) with unique global minimum at exact update 7 (`0.002543`).
5. **B5 — Mathematical definition of `L_O`:** Corrected §14 prose to define `L_O` accurately as the weighted sum of squared excesses outside the full-refit LOO RMS radius `tau_{rms,im}` in `O_{im} = (span{g_hat_{im}, U_{im}})^perp` (orthogonal to both `g_hat_{im}` and the rank-`r_{im} <= K_c - 1` correct-witness nuisance basis `U_{im}`), and clarified `S_c^2, S_w^2` (Paper 3 full-vector variances) and `v_pool` (pooled 1-D within-group variance along `g_hat_{im}`).
6. **B6 — Standalone release bundle completeness:** Updated `publications/descent-paper-release/FILES.txt` (200 entries, including Figures 7–8 SVGs + digest-bound supplements, `[Q]`/`[X]` primary evidence records, `milestone.md`, this review, and full import closure for `prechoice_*` / `subspace_*` and unit tests) and `publications/descent-paper-release/README.md.in`.
7. **Numerical & wording precision fixes:** Corrected `L_O` spike ratio (`3.1×–20.1×` Stock; `ke_setup_stock_dist` `58×` above update 11), `cont5` 231 measurements (`baseline 57 + updates 58–287`: `193` corroborated, `127` strict `91 J / 20 J / YES`, `145` exact `91 J` descent+friction + `YES`, plus 2 early double-counted `PE_B` as `131 J`), cum update 20 `L_trace = 0.000204`, `novel-12` regression breakdown, `frozen-panel.json` cap counts (`14/16` Stock, `13/16` `cont5`), §9 cross-reference (`§12 → §15`), and SVG `<desc>` accessibility wording.

## Verified Properties
- Sections 1–12 untouched aside from the §9 `§12 → §15` cross-reference fix.
- All SHA-256 digests in `figure-7-prechoice-transfer.json` (8/8 sources) and `figure-8-subspace-stopping.json` (2/2 sources + 44/44 per-step measurements/diagnostics) match disk bit-for-bit.
- `python3 code/signal-trace/pipeline/research_guard/verify_round2.py` passes with `no drift`.
