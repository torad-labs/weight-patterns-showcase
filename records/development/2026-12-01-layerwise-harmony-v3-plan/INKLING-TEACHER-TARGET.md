# Inkling 2 Small — Teacher-Forced Gold-Trace Target: Technical Review

> **Update 2 Dec 2026 — partly superseded.** Option 1 below (use the hint-conditioned trace as a *pointwise target*) re-creates the footprint problem the capability-relationships handoff describes: the hint-conditioned state carries hint-induced nuisance as well as the capability. Under the relational view the object to use is the *interaction* of hint and perturbation, a response difference (see `records/development/2026-12-02-capability-relationships-handoff/CRITIQUE-P0-P2-CODESIGN.md` §3 and §6.3). The read-only probe in Q6 below (hint sufficiency, noise floor) still stands.

**Pairing fact (verified in `clean-60-v2-cohort.json`):** correct and wrong cohorts share zero parameter sets — no same-problem gold trace exists today. Teacher-forcing creates it.

## Q1 — Bare teacher forcing has zero signal, always

If target and student both run on the same tokens with the same weights, the residual is identically zero at init, at every step — irrespective of rewording. The residual problem is never "position misalignment"; it's that the teacher and student start identical. So a conditioning signal is required to give the model something to move *toward*. The hint (or any conditioning) is not optional — it is the label. Donor traces are exactly this same trick done implicitly (donors = "some other correct context"); hint-teacher is just the explicit, same-problem version.

## Q2 — Option 1 vs Option 2 (and RoPE)

- **RoPE is relative.** Shifting every position by `L_hint` leaves all relative offsets intact — the "RoPE shift" nearly cancels identically — **except** that the hint tokens are new keys/values that now receive attention mass. The real artifact is **content attention**, not RoPE: BOS attention-sink dilution and hint queries. Option 2's neutral prefix does cancel that part; RoPE cancellation is not doing work.
- **Option 1 (direct hint trace) is cleaner.** It is a real model trace — it lives on the model's actual computation manifold, the j-hull machinery and j3 resolution still apply unchanged, and it is trivially simple: `T*(k) = T_k(hint+P, A_c)`. Its "impurity" (the trace contains hint-aware computation) is not noise: we *want* the student to compute what a knowing model computes.
- **Option 2 (bare + hint − neutral)** is a first-order differential — an extrapolation, not a trace. Turns are free vectors, so the subtraction is mathematically legal but has no manifold meaning; you pay 2× compute for a vector with no principled geometry and no guarantee it's closer to anything. It also doubles the Hutchinson/Fisher cost in the Jacobian. Use it only as an **ablation** if Option 1 underperforms; do not ship it first.
- If Option 1 is noisy (check with the clean-pair check in Q6), a cheaper fix than Option 2 is shorter hint + BOS sink normalization, not subtraction.

**Recommendation: Option 1.** Keep `neutral` only as the diagnostic upper bound of "context noise" (see Q6).

## Q3 — Run on A_correct (hint-generated), not A_wrong

Correct answer tokens only. A_correct is the trace we want the student to reproduce; positions align 1:1 with the student's target computation. A_wrong adds nothing: every position differs from the correct continuation, so there is no shared-context signal — it only re-measures the model's current behavior (residual = 0 at init again).

One refinement worth considering: **mixed-position weighting** — nothing special needed; all response positions of A_c are valid targets.

## Q4 — What happens to Clean-60-v2's 15 correct

Two distinct uses, don't conflate them:

1. As part of the **loss target** — they are just more teacher traces (hint-conditioned). Include them if you like; per-problem loss weights can be uniform.
2. As the **Clean Fisher substrate** (`J_c`) — this is the more valuable use: `J_c` over clean *hint+answer* traces ≈ behavior we want protected. Keep 15 physics + optionally 15 ordinary prompts (Stock Stock trace, no hint needed — ordinary prompts need no hint).

On `hint − neutral ≈ 0` for easy/clean problems: yes, hint-conditioning does nothing when the capability is already present — that is a *useful* self-localization diagnostic (capability solve rate vs Δ), not a problem. Note `J_c` residual at base is zero by definition (`r_c(base)=0`), matching j5's proof.

## Q5 — `gamma` and the stop signal

With 1:1 targets, "divergence" is defined differently: every position is both prediction and target. The clean definition:

- **Residual**: `r = T_student(bare P, A_c) − T_hint(hint P, A_c)` per response position.
- **Resolution ball**: the radius of correct computation = the spread you measure between `hint` and `neutral` traces on problems Stock already solves (plus clean LOO spread). Stop when the student's residual is within that ball for all diverging blocks (or when 2 consecutive passes show no hull improvement), exactly as before — the "noise floor" for this problem is now measurable from the teacher, which Donor-hull never gave you cleanly.
- Keep omega weighting: currently uniform per problem; with 1:1 targets keep uniform (15 wrong problems = equal weight).
- The stop signal should compute distance to the *teacher trace* (or hull of {teacher trace} + perturbations), per `evaluate_layerwise_stop_signal` — just swap the donor set.

## Q6 — 15-minute read-only probe (run before any solver code)

On Half-0, for all 30 wrong problems + 30 clean problems, at Stock, three forward passes each (bare / neutral / hint):

1. **Hint sufficiency**: greedy decode from `hint + P` — how many of the 30 wrong problems does Stock get right? (Expected ≥ 90%; if < 80%, hint is weak — pick a stronger one, e.g. "use conservation of energy" vs answer-leaking hint.)
2. **Signal-to-context ratio**: per block, `‖T(hint) − T(neutral)‖ / ‖T(hint) − T(bare)‖` — fraction of "hint effect" attributable to hint content vs padding. If ratio < 0.5, hint is too weak; neutral acts as attractor → Option 1 still fine but abort hint-boardering.
3. **Target noise floor**: on clean problems, `mean ‖T(hint) − T(neutral)‖` per block → this becomes the per-block resolution radius `r(block)` (replacing the LOO hull radius, or used alongside it).
4. **Early-position check**: on `A_c`, residual norm per position vs Stock's greedy answer position — where (at which layer/block) does the model first commit to the correct continuation? Localizes where the edit must act.
5. **BF16 round-trip**: traces cached; confirm teacher trace is reproducible bit-exactly (same as all runs).
6. **Answer-leading bias**: hint must not reveal the answer *verbatim* if we want capability transfer; use a domain-principle hint (e.g. "use conservation of energy; track kinetic and potential J carefully"), not "the answer is YES".

If (1) and (2) pass, the method is set. If (2) fails, fall back to donor hull as before — donors were not wrong, just noisy.

## Bottom line

The teacher-forced same-problem trace is strictly better than the donor hull as a **target**: zero operand noise, same problem, greedy-consistent. Its cost is one extra Stock forward pass per problem. Option 1 (hint) is the right version; the trace-noise floor becomes measurable (`hint−neutral`); RoPE is a red herring (relative); neutral prefix is a diagnostic, not a subtraction. The one thing teacher-forcing does *not* fix is a capability that is absent entirely (if Stock can't do it even hinted, no target exists) — check that in the probe.

**Suggest Marcos try:** build the hint-trace cohort next (half a day), keep Clean-60-v2 hull run as baseline, A/B the two targets on Half-0 → Half-1 transfer. That is the honest test of whether the donor was the bottleneck.
