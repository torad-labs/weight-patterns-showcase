# Inkling 2 Small — Ruthless Review of the `layerwise-harmony/3` Plan

**Date:** December 1, 2026 (late evening CT)
**Reviewer:** Inkling 2 Small (MAX reasoning), reviewing `PLAN.md` against the code (`layerwise_harmony_path.py` lines 736–782 confirmed: every PCG matvec is the exact non-diagonal matrix-free GGN `J_wᵀ J_w p + β J_cᵀ J_c p`; only the preconditioner and ridge are diagonal).
**Verdict:** `APPROVE-WITH-CHANGES`. The architecture is sound and the plan is unusually honest. Four substantive issues (Q2 double-counting, Q3 probes, Q4 stop, FFN eigen factorization) and a handful of smaller ones; none of them invalidates the plan, but Q3's fix makes Q1's question moot and Q2's fix simplifies the metric. None of these rides on retraining v2.

---

## 0. Reading the plan against the live run

`v2` is still in Pass 1 (block ~44/70). Per-block numbers printed so far: median ρ ≈ 0.85, median clean drift ≈ 0.0074, `tube_active` ≈ 0.80, `λ=100` (grid cap) in 20/47 solved blocks. The 43% grid-cap hit is the single most informative number in the plan's motivation: our diagonal scalar metric is not informative enough, and the cross-coordinate curvature is the information we threw away. The plan fixes this the right way.

---

## 1. Q1 — Wide FFN (`12288 × 1536`) hybrid factorization vs GeGLU coupling

**Answer: the proposed hybrid factorization is sufficient; no Shampoo needed, and the GeGLU coupling is *not* the problem. But one "exact" claim in the plan is wrong, and one choice is backwards.**

1. **GeGLU does not break the Kronecker approximation at the block level.** The cross coupling `gate ↔ up` lives *within* the hidden block (`g, u ∈ R^{12288}`). In K-FAC for the layer `y = W x`, the metric is `E[x xᵀ] ⊗ E[g gᵀ]`, where `x` is the shared 1536-dim input — exactly what the plan proposes for gate/up. The output side `E[g gᵀ]` (g = output grad) does *not* factor by gate/up inside the hidden dimension, but that deficiency is exactly the same as the diagonal-B approximation everyone lives with; the error shows up as a few extra PCG iterations, not as a bias. The exact-GGN matvec remains the source of truth; the preconditioner only conditions the solve.
2. **The exact A for down-projection** (`h = gelu(g)⊙u`, dim 12288): full `eigvalsh` on 12288² is feasible on the 5080 (~600 MB F32, ~10–20 s) and removes the `diag(a)` hack. I would not spend the memory if the run is tight, but the plan's "diagonal input" for `ffn_down` loses the off-diagonal co-activation structure of intermediate features — and *those* are exactly the coordinates ordinary arithmetic lives on (operand gates). The `A_down` off-diagonal is where the "operand subspace" shows up; keep full A for down if memory allows (it should: 1× eig of 12288 at ~0.6 GB is nothing next to 528 MB of trace staging).
3. **In the gate/up blocks, `A` (1536²) is exact and cheap — keep it exact.** The only issue is `B` (12288²), where the plan uses `diag(b)`. That's the right call.
4. **Low-rank Shampoo/SOAP is not needed.** SOAP's win over K-FAC is near the LM-training loss curve and mostly from momentum; here we do a few Newton steps. The K-FAC eigensolves are exact, deterministic, and free of probes.
5. **One correction to the plan's wording**: "the exact BF16 hardware floor `max(λ, ε²·median)`" is being applied to the *eigvals* of A and B. That's fine, but note explicitly that the floor is on the *factor* eigenvalues, not on the product — K-FAC's metric floor is `λ_min(A)·λ_min(B)`, and the product floor is not the BF16 floor of the weight. Write it as `max(λ_A, h_A)` per factor as the plan does; just don't call it "BF16 exact" in k2, call it "floored factor metric" (see §6).

**Net:** keep K-FAC; make `down`'s A full if memory allows; no Shampoo; fix the "exact BF16" wording.

---

## 2. Q2 — Is `M_b` in both the preconditioner and the ridge double-counting?

**Short answer: in the plan, yes — worth fixing, and the fix is simple. Make M the preconditioner only and keep v2's diagonal `D^{-1}` as the ridge. Or: make the ridge `λ·I`. Either kills the double count. Do not keep both.**

Detail:

- The K-FAC matrix approximates `E[(xxᵀ) ⊗ (ggᵀ)]`, the same object that `β J_cᵀ J_c` represents to leading order. Adding `λ M_b` says "add δ curvature along directions the clean data already stresses" — that's clean curvature *twice* in the same directions, at independent scale λ.
- The clean Hessian already enters as `β J_cᵀ J_c` with its own trace normalization. The ridge should add something the data doesn't: a flat reference, or the diagonal `D`, or identity.
- The v2 design (diag `D` ridge + diagonal PCG) has the same shape — the ridge was the *only* metric. In v3, `M` becomes the metric; keeping a second clean-correlated metric inside the ridge re-introduces the same ridge-at-grid-cap symptom (`λ=100`) with a shape that depends on clean data.
- Cleanest: `Solve (J_wᵀJ_w + β J_cᵀJ_c + λ I) d = -J_wᵀ e` with PCG preconditioner `M⁻¹`. Now `λ` is a true trust radius (one knob, one meaning), `β` is clean weight (one knob), and `M` is conditioning (no knob — it's an identity K-FAC inverse). This also makes Lean k3 trivially stated (`M ≻ 0`, `J_c` PSD, sum SPD).
- If you *really* want a curvature-aware ridge (it regularizes wide clean directions more), then drop `β` to `β` fixed by trace ratio and let `λ` on `M` do the rest — but then you're back to unidentifiable `β` vs `λ`. Don't.

**Recommendation:** preconditioner `M⁻¹`, ridge `λ·I` (scalar per tensor), grid to `1e3`. One-line change; kills the double count; the "K-FAC-as-ridge" text in §3.3 item 4 gets deleted; `(i2)/(j5)` in Lean stay as-is with `M ≻ 0`.

## 3. Q3 — `B_t` from `K = 8` probes: wrong quantity, and unnecessary

**This is the one mathematical error in the plan and it's big.**

- The K-FAC `B` is `E[g gᵀ]` over tokens — `g` is the dense output-gradient vector per token. It is computable **exactly** from the tensors you already materialize in the VJP pass: for each batch of tokens, accumulate `B += g gᵀ` over all 7,500 clean steps (outputs 1536/12288 → outer product is 2.4 MB @ measured times; trivial). No probes needed, no variance at all.
- The estimator is *unbiased but noisy*: per token and per probe you get a rank-1 outer product `δ_{t,k} δ_{t,k}ᵀ` scaled by probe, so with `K=8` probes the variance of `B̂ = (1/K) Σ_k Σ_t g gᵀ` is ~(2/K)× its squared Frobenius rate per entry — relative error ~50% per entry. That is fine for `β_eff` (a scalar) but needless noise in the metric where it counts.
- Better: `B` is computable **exactly**, because the VJP pass already evaluates output gradients; but even if you keep probes, the estimate is only as good as `K` — and exact `B` costs the same (accumulate `δδᵀ` over the 7,500 clean steps; memory is trivial, ~35 MB F32). Trace of `B` is `‖δ‖²` summed — compute `β_eff` exactly from `tr` terms too: `tr(JᵀJ) = Σ_units ‖x‖²‖δ‖²·(for linear)` — with the exact factors it becomes deterministic.
- Not rank-deficient, but at K=8 you are paying variance you don't need, and the noise corrupts the eigvals (the floor then does real work where it shouldn't).

**Fix:** accumulate `B` exactly during the VJP pass (hook the pre-activation adjoints), same for `A` from forward activations. Then `K=8` probes remain only for `tr(JᵀJ)` if you keep trace normalization — or drop Hutchinson entirely; `tr(M)` comes free from the eigendecomposition.

That is a genuinely better algorithm, not just an implementation detail.

## 4. Q4 — Hull stop can fire too early; stop rules are currently over-engineered

The risk is real but asymmetric: stopping *early* inside the hull means "wrong answers are indistinguishable from correct ones at the clean resolution" — that is the method's definition of done, and greedy generation is explicitly **not** in the loss. Stopping early is not failure; it is fidelity.

The v2 stop had the opposite failure mode (stops late, grinds noise). The plan's hull stop has the symmetric risk. Mitigation without new constants: **stop when all diverging blocks are inside the tube AND the joint mean hull distance is at a pass-level minimum** (already tracked as `consecutive_stop`); do not add gates. In practice: with centered FISTA (`k.1`), `r_hull` shrinks, so "100% inside" moves later — the centering fix does most of the work here.

Two additions I would make:
1. **Log per-block `t_*` (hull distance fraction) and per-answer hull distance** on every pass. Stopping inside resolution should show a characteristic signature (answer-by-answer: the "still wrong" ones are typically the longest/multi-step ones). If all answers cross at once, you solved it; if some never move, that's diagnostic gold.
2. Keep the centroid-distance metric only as a *logged* quantity (port 8793 contract) — do not let it back into the stop rule.

Do not add a token-level or greedy-based guard to the stop (protection of the token purity boundary). The stop signal is trace-only; keep it.

## 5. Q5 — Phase 0 diagnostics and the second domain

**Missing cheap diagnostics on the v2 checkpoint** (all read-only, ~minutes each, no training):

1. **Per-answer distance-vs-pass curves** (to diagnose "which answers stop early/late").
2. **Fault-axis overlap**: project `ΔW` right-singular vectors onto the clean-input covariance top eigenvectors; fraction inside clean span tells you whether H2's hard nullspace will remove 50% or 90% of the edit. This tells you H2's coefficient before building it.
3. **`σ_max(ΔW)` audit** (already in plan 0.2 — good) — additionally check **stable rank** `‖ΔW‖_F²/σ_max²`; low stable rank (≈4–8) means a few directions carry the edit; that affects K-FAC's iteration count more than its accuracy.
4. **BF16 rounding audit**: re-round the edit with stochastic rounding vs round-to-nearest-even and compare closure on Half-0 — quantizes-vs-unquantized delta is a free stability probe.
5. **Logit-lens** on the diverging steps: where in the network does the residual stream commit to the wrong answer? If commitment happens in blocks 5–15, the early blocks are unnecessarily edited in v2/v1; "edit only before commitment" is a cheap ablation.
6. **Ordinary-vs-physics fault overlap**: run patching on the *ordinary* arithmetic prompts — how much of their repair comes from the same blocks?

**Second domain:** I recommend **mini code tracing** (small function, trace output) with Stock failure ≥ 50% — not because the model is "good" at code but because it is *most* different from competition physics while remaining deterministic and auto-gradable: 30 fixed Python snippets.

- Requirement: Stock must fail ≥ 50% (measure first; if it fails less, pick 3-digit multiplication).
- Same Clean-60 protocol: wrong vs right cohorts, step decomposition by the interpreter, no curated answers.
- This tests **mechanism transfer**, not physics. If layerwise-harmony fixes code traces without retuning, the claim "computation trace repair is a general capability operation" stands.

"Reserved-40b" stays untouched until that gate.

## 6. Q6 — Module split

The 5-module split is good. Three notes:

1. **`harmony_stream.py` should own the `CausalStreamState`** — yes. But it should *also* own the KV cache bookkeeping and per-layer position bookkeeping, not leak those into `layerwise_harmony_path.py`. Otherwise the sweep re-accumulates the same complexity.
2. I would move the stop signal out of `layerwise_harmony_experiment.py` into a small `harmony_stop.py` with unit tests, since it's the one place where research semantics (Hull/Centroid) will change again — keeping it testable in isolation is what made this plan concrete. Five modules becomes six; acceptable.
3. `harness_tube.py` must export `project_hull` as a pure function of `(donors, queries)` with no model state — that's what the units tests and Lean k1 need to bind to.

Otherwise: "code that speaks for itself" works here because the math is now first-class; v1's pain was implicit coordinates in closures, and the split fixes it.

## 7. Section 8 questions — direct answers

1. **Hybrid FFN factorization:** Yes for `down` (full 12288² is affordable); `diag` is fine for gate/up. GeGLU doesn't need block structure *for the preconditioner* — the exact GGN matvec covers what matters. Keep SOAP/Shampoo out.
2. **Double count:** Yes. Preconditioner `M⁻¹`, ridge `λ·I` (or extend grid to 1e3), not both. If you insist on keeping `M` in the ridge, then remove `β` (clean curvature) and let `λM` carry it — but that reweights the two clean terms arbitrarily. Don't.
3. **`B` from K=8 probes:** K=8 gives rank-8 `B` — unusable. Compute `A` and `B` **exactly** from stored activations and VJP output-gradients (they're already in memory during the VJP pass). Then `β_eff` is exact too — drop Hutchinson everywhere.
4. **Hull stop early-trigger:** keep it; centering (k1) naturally shrinks `r_hull`; the "2 non-improving passes" and all-diverging-blocks-inside conditions are the guard; add per-answer distance logging; pass threshold is the *method's* definition of done, not an artifact.
5. **Phase 0:** add per-answer curves, fault-axis overlap, stable rank, BF16 rounding audit, logit-lens. Second domain: code tracing (Stock ≥ 50% failure).
6. **Split:** mostly correct; move stop signal to its own module; stream owns KV caches; tube exports pure functions.

## 8. New risks the plan misses

1. **`β_eff` can drift toward 0** — `tr(J_cᵀJ_c)` shrinks as clean Fisher becomes small relative to wrong, effectively dropping the clean protection at exactly the point the edit is winning. With exact traces, monitor `β_eff` per pass; if it drops > 10×, reweight clean contribution (e.g., normalize by a running average rather than the base ratio) — but do it *after* seeing v2 numbers.
2. **λ grid to 1e3**: adding a decade is fine but CV ties at the top are likely. "Grid capped" is a symptom; if v3 hits it again, the answer is not λ>1e3 but the K-FAC metric from §Q2 — note in the plan that λ-cap is diagnostic, not a failure.
3. **K-FAC on 8 clean microbatches** with `clean_microbatch=5`: A and B for clean data must be accumulated over all 7500 clean tokens (not the microbatch subset) to be exact. State that explicitly.
4. **No update plan for `harmony-targets-meta.json`**: hull radii are computed at Stock time and stored; with centered FISTA, the radii are unchanged (they are L2 distances), but the projection function changes → document that the target *values* stay the same (donor geometry is unchanged) only the optimization path improves. Fine; mention in the plan.
5. **`(i4)` floor on `factor` eigenvalues**: state floors on A and B separately, not product; add the bound `λ_A·λ_B ≥ h²` in k2 (plan says "median" — yes, keep median).
6. **Resume path**: the 0-ULP refactor test must run on resumed runs too (error-feedback remainder replay) — add `test_resume_reproduces_full_run`.
7. **The β-vs-λ interaction when `λ` is `I`**: with `M` preconditioner and `I` ridge, `β` is the only clean knob — watch its CV-induced selection; it may want to drop to 0.0 (no clean protection). If CV does that, that is *evidence* the clean metric is redundant — interesting but investigate before accepting.
8. **Hamiltonian view**: GN on the loss with exact Hessian solves a linearized problem; nothing here handles *curvature along the step* second time (like Levenberg-Marquardt with trust region). Current line search handles it; OK.
9. **Verdict**: this is a strong plan; the three items that matter are Q2, Q3, and the stop-signal switch (hull vs centroid). Get those right and I expect v3 to beat v1 by a wide margin on pass-to-stop.
