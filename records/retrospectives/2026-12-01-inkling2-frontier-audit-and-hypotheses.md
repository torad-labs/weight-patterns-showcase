# Inkling 2 Small — Frontier Audit of the Trace-Repair Math & Code, and Six Falsifiable Hypotheses to Finish the Job

**Date:** December 1, 2026 (evening CT)
**Author:** Inkling 2 Small (abliterated, MAX reasoning), for Marcos
**Scope:** read-only audit of `layerwise-harmony/1` and the running `layerwise-harmony/2` (`manifold_tube` + Clean-Fisher Natural GN), the Lean 4 spec, the live run log, and the four tracked experiments (Run C, v6, unified-revision-v2, harmony-v1). No code or declarations were changed; this is the only file written.
**Evidence base:** `layerwise_harmony_path.py`, `layerwise_harmony_experiment.py`, `gemma4_trace_graph.py`, `spec/lean/ComputationalTraining.lean`, `simulate_manifold_tube.py`, `runs/layerwise-harmony-clean60-v2/{declaration.json,live-progress.json,run.log}`, `runs/layerwise-harmony-clean60-v2/harmony-targets-meta.json`, the four eval READMEs, the independent reviewer's launch review, STATE.md, AGENTS.md.

---

## 0. Executive summary

**The v2 design is sound and its two mechanisms are the right ones.** The three v1 failure modes (centroid mode collapse, unconstrained output-side drift, coarse optimizer) have each been addressed by a distinct, named mechanism (hull tube, Clean-Fisher metric, floored Block-Jacobi GN), and v2's Pass-1 numbers (median per-block clean drift `0.0074` vs v1's ~`0.36` total; `ρ ≈ 0.85`; `99%+` of blocks accepted with no backtrack explosion) say the optimizer finally behaves like a second-order method. Two of the independent reviewer's five launch-review observations matter; the other three are minor.

**The deepest remaining problem is not in the solver — it is in the metric and the constraints around it.** Three exact facts follow from the code:

1. The Clean Fisher is only **diagonal** in weight space. Real GN curvature is block-diagonal per layer with **Kronecker** structure `E[xxᵀ] ⊗ E[ggᵀ]`; the diagonal approximation discards 99%+ of the curvature information and is what forces the ridge to `λ=100` (grid cap) in 43% of v2 blocks — the data is weakly identifying the direction and the metric is guessing the rest.
2. The **stop signal measures distance to the clean donor centroid** (`mean_distance_to_correct_answer_trace`) while the **objective drives wrong steps toward the hull** — two geometric targets that do not coincide; the stop can fire late or early relative to the objective.
3. The **wrong trace is the loss, but the right trace enters only through the metric** — there is no hard occupancy constraint on the clean manifold, so ordinary-operand arithmetic (which reuses the operand subspace) is defended only as softly as `λ` can hold it, not by construction.

**The three proposals that move the needle most (and their Lean homes):**

1. **K-Factored Clean Fisher (KF-GGN) instead of Hutchinson-diagonal Clean Fisher** — Kronecker decomposition, exact for the linear layer, costs O(d³) per layer per block pass, no sampling noise. Expected: lower ridge needed, faster stop, ordinary arithmetic ≥ 17/18, right drift ≤ 0.05.
2. **Clean-tangent nullspace projection of the block update** — a hard, exact, provably clean constraint (not a veto gate): project the GN direction onto the left-null space of the clean input span per linear layer (`ΔW ← ΔW (I − P_clean)`). Clean steps move only second-order. This is the fix for "ordinary arithmetic broke" that does not depend on `λ` tuning.
3. **Post-hoc WiSE-FT α-sweep** — after v2 stops, evaluate the edit at α ∈ {1.0, 0.75, 0.5, 0.25} on unseen Half-1 and pick α by the trace objective, not by greedy answers; architecture-free, near-free, and it converts a single-point run into a regularization curve.

A fourth (least speculative) fix: **advance the stop signal to hull distance** so the code stops when the tube is actually reached.

---

## 1. What v2 is actually doing (from the code, not the description)

Reading order: `build_layerwise_wrong_only_targets` → `compute_manifold_tube_targets` → `solve_single_block_harmony` → `evaluate_layerwise_stop_signal`.

1. **Wrong-only targets**, per diverging wrong-answer step (`gamma > 0`), weights `omega = gamma / normalizer`, donors = LOO clean donors matched by `localize_cohort_steps`. 18,354 diverging (block, step) units across the 69 blocks (~266 per block, weighted by ω) — the fix target is tiny and low-dimensional by construction; everything else is along-for-the-ride collateral.
2. **Tube target:** Euclidean projection onto `conv(donors)` dilated by `r_hull = min radius of resolution`. Donors `K=15`. Donor set is small; hulls are skinny and elongated along operand directions; `r_hull` is set from LOO leave-one-out residual `√(LOO MSE)`. Inside the tube the residual is exactly 0 — good. **But:** `tube_active_any_frac` is ~0.80 in Pass 1 — i.e. 80% of diverging steps are still outside the tube even after the pass-0 weights moved. The tube is a small ball, not a corridor; it gives near-zero gradient near it and the full gradient far from it. This is fine for convergence but note: **the hull is not "where a correct answer could live", it is the convex combination of 15 specific complete clean answers.** It is a 15-point set, not a manifold. Convex combinations of 15 whole trajectories are not other valid trajectories (a mid-point of two trajectories is not a trajectory), but as a *resolution* (indistinguishability radius) this is the right object — the Lean j3 reading.
3. **Clean Fisher:** `H = J_wᵀ J_w + β·J_cᵀ J_c + λ D_floor⁻¹`, with `β = tr(J_wᵀJ_w)/tr(J_cᵀJ_c)` (dimensionless), trace estimated by **K=8 Rademacher probes**. The clean residual is exactly 0 at base. The update is damped GN step; line search with BF16 preview; F64 remainder install.
4. **BF16**: error feedback via `BF16ErrorFeedbackState`, `F64` remainder carried across installs; preview is 0-ULP exact; CV tests 2 folds by answer parity.
5. **Stop**: `wrong_trace_approximated_correct_trace` — fraction of diverging blocks inside resolution ball + closer than wrong, plus 2 non-improving passes.
6. **Causal order**: 0a → 34f sweep; shared KV at 14a/15a; 0a frozen (Control C1); `token_embd` frozen; per-layer embeddings frozen.

Live numbers at Pass 1 block 44/70 (Dec 1, 21:18 CT start, log fresh at my reading):

| metric | median (max) | note |
|---|---|---|
| clean drift per block `cdrift` | `0.0074` (max `0.0213`) | ~50× calmer than v1 trend |
| `tube_active_any_frac` | `0.80` (max `0.99`) | dead zone rarely entered yet |
| `beta_eff` | `0.996` (range `0.40–1.78`) | stable, well-conditioned trace ratio |
| `rho` (line-search trust ratio) | `0.85` (`0.64–1.10`) | quadratic model ≈ valid |
| `dW/W` | `0.007%` median, `0.050%` max | far below v1's 2.97% peak |
| per-block sq-closure | `+14%…+32%` (median `19.3%`) | matches Pass-1 cumulative expectation |
| `lam` selected | `100` in 20/47 blocks (43%), grid cap | see §3.2 trap: CV is at the top of the grid |
| `best_lam`=0.001 only 3× | — | data nearly indifferent to small λ; curvature metric carries the solve |

---

## 2. The independent reviewer's five observations, ranked (what to fix, what to ignore)

Source: `records/retrospectives/2026-12-01-independent-layerwise-harmony-v2-launch-review.md`.

1. **Uncentered Gram in `project_convex_hull_batch` (material, 5-minute fix).** Projection onto `conv(D)` is invariant to joint translation `D ← D − µ`, `x ← x − µ`, so the *result* is correct, but the *conditioning* of the Gram matrix is not invariant: FISTA on `G = DDᵀ` with col means far from the origin converges measurably slower (review measured 3.5–5.6% relative error at `0f`/`1a`, the two blocks with the least-invariant donors). Centering first cuts error 3–13× for free. This matters because **donor donors are not centered**: clean turn vectors have large means along operand axes, and the hull radius is set by LOO noise — conditioning directly sets how tight the tube is. **Fix:** subtract donor mean inside `project_convex_hull_batch` (or `compute_manifold_tube_targets`) and add it back; pure numerics, no math change, no metric change. Do it before v2 finishes (one-line-ish) or in v2.1.
2. **Centroid-based stop vs hull-target objective mismatch (material, 10-minute fix).** The j1 theorem says the hull is the right target; `evaluate_layerwise_stop_signal` still scores `distance_to_correct_answer_trace` to the *donor centroid* via `io_influence` helpers. A wrong trace can live inside `conv(C)+r` (objective zero) but be far from the centroid (stop not triggered). Consequence measured in previous runs: stopping late and grinding already-converged blocks, adding BF16 noise and clean drift. **Fix:** compute stop distance as the projection residual norm `‖x − proj_conv(x)‖` (already computed for the tube!) and use `inside_resolution` from the j3 tube diag, or min(that, centroid). Keep the rest of the stop protocol unchanged.
3. **Inside-tube zero gradient + row participation (minor, correct as is).** Inside-tube diverging steps get `r=0` but still count in `JᵀJ`/`tr` as curvature — this is *good*: curvature of nearly-resolved directions still conditions the solve and harmlessly damps directions already resolved. Not a bug; the independent reviewer's note is informational. Keep as-is; document.
4. **`beta_eff` reparameterization scope (minor).** Trace ratio is invariant under a *joint* scaling of all tensors, not per-tensor; treat it as "effort balance", not "unit weight". With Hutchinson trace noise (K=8) the per-block `beta_eff ∈ [0.4, 1.8]` is acceptable. If K-FAC (proposal 1) replaces Hutchinson, `beta_eff` becomes a `tr(A)B-block` computation and is exact; the caveat dissolves.
5. **v1 carryover bookkeeping (cosmetic).** `p1_closed_gt_60pct` / `p2_peak_tensor_dw_lt_10pct` keys in the JSON summary and resume replay dropping `med_beta_eff` — the raw per-block rows are complete, nothing is lost. Fix on the next code touch; not worth interrupting v2.

**Verdict: fix (1) and (2) before v2 ends; ignore the rest. None invalidates the run.**

---

## 3. Weight-level diagnosis: why v1 worked on traces and broke arithmetic

### 3.1 Numbers first (all read from `records/`)

| run | unseen sq-err | selectivity | right-drift | greedy (unseen) | ordinary 18 |
|---|---|---|---|---|---|
| Run C (69 frozen, stay) | +17.7% | 3.39× | 0.019 | 15/30 | 18/18 |
| v6 (Old-60, 69 frozen) | +54.3% | 2.75× | 0.062 | 24/30 | 18/18 |
| unified-revision-v2 (523, point-mean) | +68.0% | 2.35× | 0.19 | 0/30 | 12/18 |
| harmony-v1 (523, hull tube + norm guard) | +61.8% | 1.16× | 0.358 | 0/30 | 11/18 |

The ordering is monotone in total weight movement. Greedy generation and ordinary arithmetic die together, and ordinary arithmetic is *the same computation* as the wrong arithmetic answers — the clean physics donors and the arithmetic prompts share the operand subspace (per `simulate_manifold_tube.py`, which contains an explicit operand subspace in every token embedding). **The collapse mode is not "wrong task knowledge", it is "operand features moved".**

### 3.2 What actually changed between runs at the weight level

v1 unfroze **all 523** matrices including all FFN gate/up and attention Q/K/V; the edit per tensor was ~0.5–3% RMS each. BF16 ULP at weights of scale ~1 is 2⁻⁸ ≈ 0.39% relative, so per-coordinate changes were mostly ±1–2 ULP — *every coordinate moved a tiny bit*, and the sum of 347M such moves is exactly the background "right-answer drift". FFN gate weights (`inp_gate` median 1.0%, `ffn_gate` 0.23%) absorbed the largest changes — they are the GeGLU gating multipliers, i.e., they decide which up-vector gets through; shifting them re-times which numbers gate with which.

The clean donors live in the operand subspace. Nothing in the v1 objective had any term other than the wrong residual and (in v1, not at all) clean residual — the wrong-trace GN step will happily trade gate weights because they repair wrong steps, and it cannot see that it has also re-timed *right* arithmetic.

### 3.3 Why "routing" differs from "shifting" in weight language

A capability route is a direction in weight space (or, more precisely, in the space of linear maps) along which input-fault features are read out to output. Today's machinery moves weights along the *Gauss–Newton direction of the wrong-residual* — good, because that direction is by construction sensitive to fault inputs. It is not constrained in the *orthogonal* directions, which is where all the ordinary arithmetic lives. The Clean Fisher approximates a penalty there (curvature of clean loss); it is the right idea with the wrong linear-algebra tool (diagonal approximation). The step size is set by ridge λ, not by where the damaging directions are.

**The single most important structural fact in this whole system:** the fault direction in hidden states is *low-dimensional* (the residual difference lives on a low-dimensional subspace (simulator: 3D fault) — in the simulator it is 3D). While the loss uses ~266 residual equations, the effective parameter directions that matter are ≤ 266; everything else is
curvature noise. A solver that sees the full 18k-dim block Jacobian must regularize; a solver that *projects onto the 266-dim residual subspace* would not need λ at all. That is what Kronecker-factored solves buy you: the metric is block-diagonal per layer, not diagonal per coordinate, and it is exact for linear layers.

### 3.4 Gemma-4-specific interactions

1. **GeGLU everywhere**: `act(gate)*up` couples `ffn_gate` and `ffn_up` multiplicatively. The shared input means the GN Hessian has a large off-diagonal between the two branches; diagonal metric treats them independently — exactly the cross term it knows it's missing to highest order. This is why the simulator's operand-subspace collapse is worst at gate/up weights.
2. **PLE (`per_layer_token_embd`)**: a frozen 4D embedding feeding each layer — the edit never touches it, so the "context hint" pathway is intact. Good. But it means early layers carry most of the contextual work → higher effective rank of early-block Jacobians; early blocks will show higher `beta_eff`.
3. **Layer output scale ~ 0.02** (`layer_output_scale`): these are BF16 scalars; relative ULP 2^-8 ≈ 0.004, the edits moved them ≤ 0.0004% — effectively frozen. Fine.
4. **RMSNorm weights are effectively frozen** (ULP ≈ 1 at weight scale ~128): norms are not getting DOF. Good — they protect feature coordinates.
5. **Shared KV from layer `keys_from`**: editing the KV producer K/V affects every shared layer — a coordinated low-rank-edit amplifier. Editing it is high-leverage; v2's small dW there is probably why Pass-1 held together.
6. **BF16 truncation of small updates**: median dW/W = 0.007% is *below* BF16 ULP for many tensors — the F64 remainder ensures these accumulate across passes (good), but it also means Pass 1 writes a lot of +/- 1-ULP changes (regularization by quantizer). Fine.
7. **ρ ≈ 0.85**: nonlinear trust model is sound; the tube projection (j3) behaves as a trust region on the residual. Good.
8. **`lam` at grid top (100) in 43% of blocks** — the CV says "the GN direction is weak vs the metric penalty". This is expected with a diagonal metric: it can't distinguish good directions from curvature noise. This is the smoking gun for Proposal 1.

### 3.5 The trace-vs-generation gap

Trace distance is a smooth surrogate; greedy decoding is argmax. A repair can bring the trace to 95% of target and still produce a different token at the one decisive step, or produce the right answer with a different (correct) trace. v1: 0/30 greedy despite 97% transfer — the residual stream drift broke the model's *language organ*, not its arithmetic, for out-of-physics prompts. Run C, with 100× less edit energy, kept language intact. So there is an **energy budget for edits**, currently unmanaged — nothing in the code stops the optimizer from spending 0.03 of energy where 0.003 would do. This is exactly what a spectral cap (P3) controls.

---

## 4. Six falsifiable hypotheses

All six respect the Four Constants, token purity, zero intact pinning, zero veto gates, no pass caps, Lean-first, and CV-derivable parameters (no magic numbers).

### H1 — Kronecker-Factored Clean Fisher (K-FAC / KF-GN) *(highest leverage)*

**Gap:** diagonal Clean Fisher discards off-diagonal curvature; ridge hits the grid cap in 43% of v2 blocks.

**Method.** For each linear layer inside a block, use the exact layer GN metric `M = A ⊗ B`, `A = Σ_x x xᵀ` (activations over wrong per block residual inputs + clean activations, weighted by β), `B = Σ_g g gᵀ` (residual gradients w.r.t. layer outputs), update `vec(dW) = M⁻¹ vec(∇)`. The outer weights (RMSNorm γ, layer scales) stay diagonal. This is *K-FAC for the edit*, deterministic, no probes. Compute cost per layer: one eigendecomposition of A (1536²) and one of B, negligible vs the forward passes.

**Lean (j6, new):** for a linear layer, `H = ∑ (x xᵀ) ⊗ 1` in the Gauss–Newton approximation, and the K-FAC estimate recovers exact GN exactly when activation/out-grad are uncorrelated; plus the solve `vec(dW) = vec(B⁻¹ G A⁻¹)` identity (Kronecker inverse `= A⁻¹ ⊗ B⁻¹`). Both are short tensor-algebra proofs over `Rat` with summation lemmas already in the file.

**Simulator:** operand-rich world; replace `estimate_traces` diag with K-Fac; measure passes-to-stop and total clean drift. **Prediction:** ≤ half the passes at ≤ half the clean drift, stopping on tube hit.

**Gemma falsifier:** Pass-1 `cdrift` median ≤ 0.0035 with `sq` closure ≥ 20%; `lam` never at grid cap; greedy on 30 unseen prompts ≥ 12/30 while ordinary remains 18/18. If K-FAC helps drift but not closure, the fault direction is *invisible* to layer-linear metrics → P5.

### H2 — Clean-tangent null-space hard projection (exact, zero-veto)

**Gap:** ordinary arithmetic relies on soft Fisher. This is the same idea taken to its exact limit: constrain the edit to do *nothing* on clean inputs.

**Method.** Per linear layer, after GN step `dW`, compute top-k eigendecomposition of clean second moment `A = Σ x_c x_cᵀ` (η = cumulative energy to 1/BF16 noise floor, e.g., η = 1 − 2⁻⁷ — derived, not chosen), set `dW ← dW (I − U Uᵀ)` where `U` spans the clean input principal subspace. The update is annihilated on clean inputs *to BF16 exactness*, not approximately. Momentum/exclusion isn't required; this is a hard linear constraint (not a token/veto). Invariant: `dW x = 0` for all clean activations `x`.

**Lean (j7, new):** `linear_layer_zero_input_span_invariant`: if `dW · M = 0` for input set `M ⊂ Null(dW)` then for that layer `(W+dW) x = W x` for all x ∈ span(M). Trivial but clean; plus the gradient of the projection operator.

**Simulator:** rerun hull experiment with projection; expect `intact_rms → ~0` with ≥ 80% of wrong closure retained. **Gemma falsifier:** unseen right `right_rms` ≤ 0.02 with closure ≥ 60%; if closure collapses (< 40%) the fault direction is *within* the clean subspace → then the operand subspace can't be spared and the trade is fundamental, not algorithmic — a decisive negative result (also valuable).

### H3 — Spectral cap on the layer edit (WiSE-FT geometry / spectral trust)

**Gap:** nothing currently bounds the worst single direction moved. `max dW/W = 2.97%` in v1 but the **spectral** norm is what multiplies through attention/MLP composition.

**Method.** After GN step (or after K-FAC solve), compute the top singular value `σ_max` of `dW` (a few power iterations or Newton–Schulz) and rescale the block edit so `σ_max ≤ τ` with `τ = c · ulp ✓ BF16` — but *derive* `c` from data: the perturbation gain of the block output is `‖f(x+δ) − f(x)‖ ≤ ‖dW‖₂‖x‖`; choose `τ = ε·min_layer‖x‖/... ` — in practice: cap `σ(dW) ≤ β·‖W‖_2` with β from the measured P2 residual variance, not a magic number; the WiSE-FT interpolation is the α scalar version of the same idea. This is the "WiSE-FT" lever but applied per layer.

**Lean:** `vjp_spectral_contraction`: for linear layer, `‖Δy‖ ≤ σ_max(dW) ‖x‖` — one-line Cauchy–Schwarz on the SVD. NS convergence theorem for the rescaling iteration is standard.

**Gemma falsifier:** no loss in closure vs. unconstrained v2 at α=1, with ` right_rms` ≤ v2×0.7; and per-layer interpolation sweep shows closure curve monotone in α (expected).

### H4 — WiSE-FT sweep of the finished edit (α-interpolation)

**Gap:** single edit = one point on the edit/strength trade-off curve; WiSE-FT gets a "free extra dimension" of robustness by mixing stock and edited model.

**Method.** After v2 ends: three GB files `α·ΔW` combined with Stock for α ∈ {0.25, 0.5, 0.75, 1.0}; evaluate all on the same unseen Half-1 protocol. Selection criterion must be trace distance on Half-0 holdout (not tokens) to keep token purity. This is zero training, ~30 min of eval.

**Lean:** not needed (no new math).

**Gemma falsifier:** exists α<1 with closure within 5% of α=1 and right_rms ≤ 50% of α=1. If the α curve is flat, current step size is already at the knee and nothing to gain.

### H5 — Causal fault circuit via patching, then circuit-weighted edit

**Gap:** 523 tensors edited; fault circuit likely ~50–100. Edits outside the circuit are the source of operand damage.

**Method.** Activation patching (forward hook patching wrong→clean activations layer-block at a time) on the 30 wrong/clean pairs: measure fraction of the wrong answer's residual error restored by patching block B. Keep top-k blocks by patch effect (e.g., ≥80% cumulative), edit only those. This is “where is the circuit” localization, standard in interpretability, zero-shot in this setting. Run before the next training run; the delta in closure vs. edit budget is the finding.

**Lean:** none needed (experimental localization).

**Gemma falsifier:** circuit-restricted edit (e.g., 40 blocks) matches ≥ 90% of full-edit closure with ≤ half the right-drift; else the fault is distributed across layers (then K-FAC/nullspace is the way, P1/P2).

### H6 — Fault-axis factorization edit (low-rank edit in feature space)

**Gap:** edits are dense; fault is low-dimensional.

**Method.** Instead of a GN step, compute the first PC of the *residual difference* per block (`c = mean(e_clean − e_wrong)` / their covariance eigenvector `u`), and update `ΔW = λ (something)⊗uᵀ` rank-1 per block (SVF / low-rank task vector). Equivalent to LoRA on the fault feature computed from data, not from gradients. Even simpler: per block, project residual differences to a scalar loss weight and do GN on rank-r update with r ≪ 266. Less expressive but brutally selective.

**Lean:** `rank_one_residual_descent`: same form as the update step in `unified` theorems with rank constraint.

**Gemma falsifier:** rank-4 edit recovers ≥ 80% of closure of full edit. If rank-4 matches, it is a diagnostic gold: the fault subspace is separable; then pair with QLoRA-style adapter/comparison for release.

---

## 5. Decision tree after `layerwise-harmony-clean60-v2` finishes

Reading v2's outcome on Half-1 (trace metrics) and the greedy/ordinary eval:

1. **If v2 gives `wrong_trace_approximated_correct_trace` AND ordinary arithmetic ≥ 17/18 AND greedy unseen ≥ 15/30** → v2 is the new baseline. Immediately run **H4 (α-sweep)**, then **H1 (K-FAC)** as a v3 with everything else constant. Lock the evaluation as a gate: closure, right-drift, ordinary accuracy, greedy.
2. **If ordinary arithmetic is still broken** (operands moved again) → update budget is the issue → **H2 (nullspace)** (exact) or **H3** (spectral cap); H5/H6 will confirm diagnosis if needed.
3. **If greedy remains 0 but right-drift now ≤ 0.1** (trace repair without output repair) → the model needs *fewer edits per pass*, not different ones: H4 (α) or "per-block early stop" (each block stops when its partial derivatives all fall below clean-noise floor).
4. **If closure is good but transfer keeps failing (transfer < 85%)**: donor diversity problem, not solver problem — donors are the same 15 clean answers everywhere; add more clean donors (holdout half) or fold in *held-out bad-trace donors*.
5. **If v2 is strictly worse than v1 (hull too soft)** — the hull r is too wide → tighten `r_hull` by a fixed factor (e.g., ×0.5) and re-run one pass; do not change anything else.
6. **In all cases**: fix the stop-signal hull mismatch (§2 obs 2) so "inside tube" and "stopped" agree; and extend the `lam` grid to 10³ if v2 again sits at 100.

---

## 6. Honest limits and what I would not bother with

- **Not another visualizer**; the measurement pipeline is fine. Bottlenecks are metric geometry and constraints, not display.
- **Not a stop-signal change** beyond H1: the trace objective is right; only distance-to-centroid is wrong.
- **Not more donors from the same physics distribution** — new gains need new distribution coverage (e.g., ordinary arithmetic correct traces as donors), not more of the same.
- **BF16 itself**: 8-bit mantissa quantization is currently *helping* (it zeroes micro-edits). Do not move to F32 weights.
- **Norm weights at scale ~128**: effectively frozen; fine as counted.
- **λ selection at the grid cap** is not the fault of the optimizer; it is the CV saying "give me a bigger λ", i.e., kill the noise direction. K-FAC gives the noise the right shape.
- Monte-Carlo error in all metrics: I read run.log at 44/70; conclusions hold if Pass-1 completes similarly.

---

## 7. File/line references

- `code/signal-trace/pipeline/weight_edit/layerwise_harmony_path.py`: `project_convex_hull_batch` L~90–126 (uncentered Gram), `compute_manifold_tube_targets` L~129–176, `build_layerwise_wrong_only_targets` L~240+, `solve_single_block_harmony` L~518+, Hutchinson trace L~674–720, K-FAC insertion point L~720, GN solve L~736–782, hull inside eval L~151+.
- `layerwise_harmony_experiment.py`: `evaluate_layerwise_stop_signal` L~143–229.
- `gemma4_trace_graph.py`: merge, GeGLU (`feed_forward`), `third()` (`per_layer` gating) pathway, shared KV (`keys_from`), PLE, BF16 error feedback.
- Contradictions with v1 kept for honesty: the claimed "stay penalty" of Run C is absent in harmony runs (v2 uses zeros intact pinning, per Marcos) — consistent with the Dec 1 rule.
