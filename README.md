# Weight Patterns: Repairing Capabilities by Differentiating Computational Traces

**Marcos Damasceno · Torad Labs · November – December 2026 · [MIT License](LICENSE) · [`CITATION.cff`](CITATION.cff)**  
*Mechanistic interpretability, native BF16 weight editing, and computational-trace training on Gemma 4 E2B*

> **Public Research Showcase (`torad-labs/weight-patterns-showcase`)**
> - This standalone repository packages all four working papers (plus the Nov 15 bridge proposal), the **11 self-contained core Lean 4 specifications (`210` core theorems; `37` Lean 4 files / `428` kernel-audited `0 sorry` theorems & lemmas repo-wide)** ([`spec/lean/EQUATIONS.md`](spec/lean/EQUATIONS.md), [`spec/lean/CAPABILITY-RELATIONSHIPS.md`](spec/lean/CAPABILITY-RELATIONSHIPS.md)), the C++ `llama.cpp` stream recorder, the complete `code/signal-trace/` Python/PyTorch engine + `purity_guard.py`, runnable CPU verification tests, primary JSON declarations and results across all **274 Round-2 runs** ([`RUN-CATALOG.md`](studies/04-round-2-overlap/RUN-CATALOG.md)), all **45 lab journal memos** ([`2026-12-14-milestone-checkpoint-and-architecture.md`](journal/2026-12-14-milestone-checkpoint-and-architecture.md)), and offline interactive HTML visualizers—with zero symlinks, zero broken relative links, and every shipped file verified via `sha256sum -c MANIFEST.sha256` (which lists every file except itself).
> - Multi-GB raw `.f32` activation streams, `.gguf` checkpoints in Cloudflare R2, and the unedited working bench (`torad-labs/weight-patterns`, holding the `reserved-40b` evaluation folder; see [Nov 21 audit](journal/2026-11-21-consolidation-takeover.md) for an unresolved automated directory-walk check on that folder) remain outside public git.

---

## 30-Second CPU Verification

Every check below runs deterministically on **CPU** (`CUDA_VISIBLE_DEVICES=""`) in seconds, with no GPU, model weights, or external downloads required.

```bash
# 1. Verify SHA-256 checksums for every file in MANIFEST.sha256
sha256sum -c MANIFEST.sha256
```

```bash
# 2. Rebuild all 6 Paper 4 SVG figures from primary JSON measurements (Python 3 stdlib only)
make figures
```

```bash
# 3. Verify the preregistered operation-forecast scoring protocol (Python 3 stdlib only)
make score-protocol
```

```bash
# 4. Run preregistration, parameter-provenance, and archive guard unit tests (<1s, stdlib only)
make test-guard
```

```bash
# 5. Run the synthetic 35-block, 538-tensor CPU training & overlap suite (PyTorch + NumPy + Matplotlib)
make test-cpu
```

```bash
# 6. Verify all 37 Lean 4 files (11 core specs, 428 `#print axioms`-audited theorems, 10 exact-Rat simulations)
make test-lean
```

<details>
<summary><strong>Run without <code>make</code> (direct <code>python3</code> / <code>uv</code> commands)</strong></summary>

```bash
# Stdlib-only checks:
(cd reports/descent-trace-repair && python3 make_figures.py)
PYTHONPATH=code/signal-trace CUDA_VISIBLE_DEVICES="" python3 -m unittest \
  tests.test_recorded_losses tests.test_parameter_sources tests.test_forbidden_bytes

# Full 35-block synthetic Gemma 4 E2B learner, DTW overlap, and group-contrast tests via uv:
CUDA_VISIBLE_DEVICES="" uv run --project code/signal-trace python -m unittest \
  tests.test_final_experiment tests.test_full_graph tests.test_complete_overlap tests.test_group_contrast

# Core Lean 4 verification & kernel `#print axioms` audit (requires Lean 4 from lean-toolchain):
lean spec/lean/ComputationalTraining.lean
python3 code/signal-trace/pipeline/research_guard/lean_spec.py
PYTHONPATH=code/signal-trace REQUIRE_LEAN=1 python3 -m unittest tests.test_lean_spec
```
</details>

---

## Formal Lean 4 Specification, Equations & Kernel Verification

The core mathematics of computational training is formalized in **[`spec/lean/ComputationalTraining.lean`](spec/lean/ComputationalTraining.lean)** (pinned to `leanprover/lean4:v4.36.0` in [`lean-toolchain`](lean-toolchain)) with the full LaTeX equation reference and theorem map in **[`spec/lean/EQUATIONS.md`](spec/lean/EQUATIONS.md)**.

- **Zero dependencies & zero escapes:** Self-contained core Lean 4 (`0` `import`, zero Mathlib, zero `sorry`, zero `admit`, zero user `axiom`, zero `native_decide`).
- **Kernel-audited proofs:** **77 theorems & lemmas** in `ComputationalTraining.lean` (**48 named domain theorems** across Sections `(a)–(j)`), plus **10 companion specifications in `spec/lean/`** (`210` core theorems; **`428` kernel-audited theorems & lemmas across all `37` repository `.lean` files** via [`all_lean_specs.py`](code/signal-trace/pipeline/research_guard/all_lean_specs.py)) audited directly by Lean's kernel via `#print axioms` in [`lean_spec.py`](code/signal-trace/pipeline/research_guard/lean_spec.py) (permitting only Lean's standard logic axioms: `propext`, `Classical.choice`, `Quot.sound`).
- **Frozen mathematical hash:** Normalized code SHA-256 `7d220434ff0d75be6eb2fc9356cc96d67efa00d38cdd0c5f43553b664c51e8f7`, verified automatically by both `make test-lean` and `make test-guard` ([`tests/test_lean_spec.py`](code/signal-trace/tests/test_lean_spec.py)).

### Five Formalized Pillars (`spec/lean/ComputationalTraining.lean`)

| Part | Governing Equations | Audited Theorems (`#print axioms`) |
| :--- | :--- | :--- |
| **(a) MergeIO tangent, adjoint & weight pullback** | $d = g \odot k_r(dy - s(k_d\langle s,dy\rangle))$, $A_\perp dy = k_s(d - t\langle t,d\rangle)$, $A_\parallel dy = k_s\langle t,d\rangle$, $\langle A_\perp dy, v_\perp\rangle + (A_\parallel dy)v_\parallel = \langle dy, A^*(v_\perp, v_\parallel)\rangle$, $\sum_r\langle x_r\,dW, U_r\rangle = \langle dW, x^\top U\rangle_F$ | `merge_tangent_orthogonal_to_unit`, `merge_adjoint_exact`, `weight_pullback_exact`, `merge_weight_gradient_exact`, `adjoint_zero` |
| **(b) Unified reference-anchored loss & symmetry** | $L(w,e) = \sum_i w_i\|e_i\|_2^2$, $\nabla_{e_i} L = 2w_i e_i$, zero discrepancy $\Rightarrow L = 0,\; x^\top A^*(0,0) = 0$, transposition invariance | `unifiedLoss_expansion`, `unified_zero_discrepancy`, `unified_zero_weight_gradient`, `unified_label_free` |
| **(c) Coupled Gauss-Newton self-healing & shared drift** | $(J^\top W J + \lambda I)s = -J^\top W e \Rightarrow \sum_r w_r(e_r + (Js)_r)^2 = \sum_r w_r e_r^2 - \sum_r w_r(Js)_r^2 - 2\lambda\|s\|_2^2$; $L(w,e+\delta)$ detects shared drift where $L_{\mathrm{diff}}(t_w+\delta,t_c+\delta,\tau)$ is blind | `unified_positive_of_discrepancy`, `unified_restoring_force`, `unified_self_heals`, `realizable_drift_has_nonzero_gradient`, `unified_shared_shift_expansion`, `unified_sees_shared_drift`, `difference_blind_to_shared_drift` |
| **(d) Curvature PSD/PD, descent & BF16 quantization gap** | $c_\perp\|z\|_2^2 + (c_\parallel - c_\perp)\langle t,z\rangle^2 \ge 0$ (even for $c_\parallel < c_\perp$); Kronecker preconditioner $G_{ij}/(\lambda_{\mathrm{in},i}\lambda_{\mathrm{out},j} + \mathrm{ridge})$ strictly PD; stationary BF16 excess $q_{\mathrm{round}} = \sum_k w_k(J\delta_{\mathrm{bf16}})_k^2 + \lambda\|\delta_{\mathrm{bf16}}\|_2^2 \ge 0$ | `combined_output_psd`, `kronecker_preconditioner_pd`, `gn_quadratic_form`, `gn_positive_definite`, `gn_step_strictly_downhill`, `gn_exact_step_model_decrease`, `gn_quantization_excess_at_optimum` |
| **(e) Non-cancelling per-answer LOO resolution gate** | $L(w,e)=0 \iff \forall i,j,\,e_{ij}=0$; opposite-sign $\pm e$ outside $R^2$ passes pooled mean $0 \le R^2$ yet fails $\mathrm{perAnswerResolved}$; $\sum_j(x_j - \bar{x}_{-j})^2 = \left(\frac{n}{n-1}\right)^2\sum_j(x_j - \bar{x})^2$ | `per_answer_signal_noncancelling`, `pooled_signed_error_cancels`, `per_answer_loo_gate_rejects_cancelling_errors`, `leave_one_out_identity`, `leave_one_out_spread` |

> **Formal Scope Boundary:** The Lean 4 proofs establish exact algebraic, geometric, curvature, symmetry, and non-cancellation invariants over exact rationals (`Rat`). They do **not** by themselves prove floating-point rounding behavior away from stationarity, nonlinear multi-layer convergence, or empirical held-out transfer—those remain verified separately by numerical differential checks and native model evaluation.

### Phase II–V Breakthroughs (November 23 – December 14, 2026): Post-Bank Receiver Hub (`Q23..25`), Dual Four-Mate Equivariance, Second-Domain Symbolic Transfer & JEPA Rotational Synthesis

Start at the **[December 14 Milestone Checkpoint & Master Architecture Guide](journal/2026-12-14-milestone-checkpoint-and-architecture.md)**, **[`JOURNEY.md` (Chapters 7–10)](JOURNEY.md)**, and **[`2026-12-14-goal-jepa-rotation-and-synthesis.md`](records/retrospectives/2026-12-14-goal-jepa-rotation-and-synthesis.md)**:

- **Identical-token `0a == 0.0` control, localized `io-influence-path/6`, & spotless `Clean-60-v2` (Nov 27–29):** Unedited `0a` revealed `62%–81%` of unlocalized free-generation `W/C` separation is wording ([`2026-11-27-identical-tokens`](records/development/2026-11-27-identical-tokens/README.md)). On identical tokens (`0a == 0.0`), `0a`-orthogonalized causal `Emergent` localization ([`io-influence-path-localized`](studies/04-round-2-overlap/runs/io-influence-path-localized/result.json)) jumped unseen `Half 1` closure **`34.1×` (`+1.59% -> +54.31%`, `69/69 > 0`)** and unseen greedy repair **`3/15 -> 11/15` (`13/15` ops)**; on spotless `30+30` [`Clean-60-v2`](studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json), [`Run C`](studies/04-round-2-overlap/runs/io-influence-path-clean60-c-livediff/result.json) achieved `68/69` `+`, `3.39×` selectivity, `7->15/30` greedy, and `4.2×` lower ordinary spillover.
- **35-Layer Full-Circuit Backprop X-Ray & `0.0`-ULP Post-Bank `W_Q` (`Dec 13–14`):** Propagating exact sensitivities across all `315` subunits on untouched Stock ([`2026-12-13-capability-signal-blockage-xray`](records/development/2026-12-13-capability-signal-blockage-xray/README.md)) proved Wrong Descent already reaches **`+14.38` capability logits at `L21`** before `6` late blockers cancel it (`Arm F1` pure-Stock blocker removal solves **`4/4` Tier C narratives**), while raw `L34` state contrast is `99.3%` formatting nuisance. Restricting query edits to post-bank layers (`l >= 20 > keys_from = 15`, [`PostBankQueriesAndRAnchor.lean`](spec/lean/PostBankQueriesAndRAnchor.lean)) guarantees **`0.0`-ULP invariance of `Bank 13` and `Bank 14` K/V caches**, with **`92.3%–95.1%` of `||ΔW_Q||_F^2` concentrating naturally in just `3` query matrices: `Q23, Q24, Q25` (`3 / 538` tensors = `0.16%` of `5.1B`)**.
- **`3`-Matrix Capability Receiver Hub (`Q23..25`) + Symmetric Dual Four-Mate (`R+A`) & Second-Domain Transfer (`Dec 14`):**
  * **Physics & Faraday P2 ([`2026-12-14-dual-four-mate-and-hub3`](records/development/2026-12-14-dual-four-mate-and-hub3/README.md), [`2026-12-14-compose-hub3-q23to25-and-v1b-retain`](records/development/2026-12-14-compose-hub3-q23to25-and-v1b-retain/README.md)):** Editing **only `Q23, Q24, Q25`** with vocabulary-free Dual Four-Mate Equivariance (`R` drop-invariance + `A` rise-invariance, `Arm S5`) reaches **`21/30` (`3.0×` Stock, `req = 26/30`, `climb_add = 0/30`) unseen `Clean-60-v2` H1 + `13/16` (`81.25%`, `8/8` Tier A) Faraday P2** (`30/30` Cond, `18/18` Ord); composing `V1b Retain` unblocking (`Arms C1b/C2`) achieves **zero-loss `21/30 [7k+14g-0l]`** (`sub = 0/30` in `C2`), and leaving `18a/19a W_O` untouched (`Arm C3`) holds both `21/30` C60-H1 and `13/16` P2.
  * **Second-Domain Symbolic & Multi-Domain Coexistence ([`2026-12-14-second-domain-symbolic-postbank`](records/development/2026-12-14-second-domain-symbolic-postbank/README.md)):** With **zero** vocabulary vectors (`0` Half-1 access), `Q23..25` (`Arm B2`) again beats `7`-matrix `Q20..26` (`Arm B1`) on Symbolic `OpFork` and **doubles unseen Physics `7->14/30` with `0` physics training**; 3-Task Coupled `Arm B3` jumps Unseen Symbolic H1 **`6->15/24` (`2.5×` Stock, `6k+9g-0l`, `M_op 8->16/24`, `0` losses)**; and Multi-Domain `Arm B4` lifts Physics (`7->18/30`), Faraday P2 (`9->12/16`), Symbolic H1 (`6->11/24`), and Arithmetic (`6->7/10`) simultaneously in one `7`-matrix model.
  * **JEPA & Orthogonal Rotation Synthesis ([`2026-12-14-goal-jepa-rotation-and-synthesis.md`](records/retrospectives/2026-12-14-goal-jepa-rotation-and-synthesis.md)):** Unifies our architecture-intrinsic findings (`attn_q_norm` spherical queries, `Bank 13/14` dark memories, Good-View Four-Mate invariants, and `Q23..25` alignment) with Balestriero & LeCun (`arXiv:2610.39302`, Oct 2026) and Stanford Hazy Research's *"Plato's Key"* (Nov 2026).

### Companion Specification (December 2–14, 2026): Capability Relationships & Faraday 3D Observatory

Building on the formal specification above, **[`spec/lean/CapabilityRelationships.lean`](spec/lean/CapabilityRelationships.lean)** ([`CAPABILITY-RELATIONSHIPS.md`](spec/lean/CAPABILITY-RELATIONSHIPS.md)) formalizes why pointwise trace/footprint matching — even inside a spotless convex hull — can leave the underlying transformation rule broken, and defines the equivariant response signature $R_{\theta,e}(x;\delta) = z_{\theta,e}(x+\delta) - z_{\theta,e}(x)$ and difference-of-differences $C_e(x;\delta) = R_{\theta_1,e}(x;\delta) - R_{\theta_0,e}(x;\delta)$:

- **10 kernel-audited theorems (`k1`–`k8`, `0 sorry`, `[propext, Classical.choice, Quot.sound]`):** Formal counterexamples to pointwise L2 (`k1`), convex-hull state matching (`k2`), and unanchored difference matching (`k3`), plus baseline cancellation & superposition (`k4a`/`k4b`), Forest & Stars coherence (`k5`), and exact Gauss-Newton strict descent for `L_star` (`k6a`/`k6b`).
- **Executable exact-`Rat` Lean 4 simulation (`lean --run spec/lean/CapabilityRelationships.lean`):** Shows convex-hull matching contracting seen hull residual `1,200×` (`6.9773 → 0.0058`) while unseen generalization error stays `188×` higher than `L_star` (`0.3011` vs. `0.0016`).
- **Interactive offline 3D Faraday Observatory ([`apps/faraday-observatory/index.html`](apps/faraday-observatory/index.html)):** Open directly in any browser (zero server, zero CDN) to orbit the 3D vector field, click any verified Lean theorem, and inspect the three real archived Gemma 4 E2B measurements (FFN20 `0/13` L2 vs. `13/13` directional, `73/73` `+0.7364` disjoint-repair cosine vs. `-0.5526` failed edit, and 35-layer matched-friction sensitivity).
- **Anti-Trap-2 Research Memo ([`journal/2026-12-02-capability-relationships-and-faraday-observatory.md`](journal/2026-12-02-capability-relationships-and-faraday-observatory.md)):** Explicitly states the open empirical test in full `1,536`-D activation space — testing a four-level hierarchy from shared direction down to **coordinate-free, rotation-invariant relational geometry** (additive superposition, anti-symmetry, nuisance ratio, and internal cross-operand angle $\cos(R(x;+\Delta d), R(x;+\Delta Q))$) so we discover what remains consistent without forcing response vectors onto a single assumed direction.

---

## Central Question & Where This Research Stands

**Hypothesis:** When a language model exercises a reasoning capability, recurring geometric transformations appear in its connected residual stream across layers and token positions. Differentiating local divergence in those internal traces directly into stored weights can repair the underlying operation without token-level cross-entropy or answer-key supervision.

> **Where This Stands (November 22, 2026):**
> 1. **Stored-weight repair under free generation is proven across five constructions:** single-pair analytical edits (`D1`), contextual multi-matrix solves (`FK`, `old A2`), pure 60-trace DTW overlap (`a2-path`), iterative whole-trace backpropagation (`checkpoint 390`), and independent 35-matrix `attn_output` / `ffn_down` causal transplants.
> 2. **Multiple computational signals cleanly localize the failing operations:** pre-choice turn divergence separates wrong downhill subtractions from valid rough-patch friction subtractions before `-` is emitted, and a 105-merge conditional overlap isolates the climb-height conflation error.
> 3. **What is not yet solved (active frontier):** we do not yet have a single unified training loop that composes these signals to repair failing answers, preserve valid ones, and generalize reliably without matcher-dropout drift. Returning the differentiated whole-trace anchor to the gradient alongside carried-cell operation penalties—paired against a matched next-token cross-entropy twin baseline ([`2026-11-22-token-loss-twin.md`](journal/2026-11-22-token-loss-twin.md), built and awaiting engine re-qualification)—is the immediate next run. All measurements to date cover one model (`Gemma 4 E2B`) and one problem family, with no evaluation run on `reserved-40b`.

All experiments run on **Gemma 4 E2B** (`35` transformer blocks, residual width `1536`, `3` residual merges per block = **`105` merges per token**, KV cache sharing from producer blocks `13/14` into consumer blocks `15–34`, mixed `BF16`/`FP32` native storage in `llama.cpp`, SHA-256 `6a737131...`). Instead of matching output tokens or raw post-merge states $h^{\text{out}}$ (which carry prompt-specific numbers and wording), we align variable-length free generations by Dynamic Time Warping (`1 - cos`) over normalized **branch turns**:

$$u(v) = \frac{v}{\|v\|_2}, \qquad T_{t,l,b} = u\!\left(h^{\text{out}}_{t,l,b}\right) - u\!\left(h^{\text{in}}_{t,l,b}\right)$$

On multi-step conservation-of-energy problems ($K_{\text{avail}} = K_0 + mgd - Q_{\text{friction}} \ge mgH_{\text{climb}}$), stock Gemma 4 E2B shows two systematic reasoning bugs:
1. **Climb height conflation:** adding an earlier downhill drop $d$ to the final climb height $H$ when computing required potential energy $mgH$.
2. **Downhill sign inversion:** subtracting gravitational work gained on a descent ($K_0 - mgd$) while correctly subtracting rough-patch friction ($- Q_{\text{friction}}$) a few tokens later.

---

## Empirical Findings (Repairs, Transfer, and Negative Results)

All counts below keep their population denominators, collateral regressions, and falsified ideas visible. Read **[`JOURNEY.md`](JOURNEY.md)** for the full 18-day chronological log (Nov 5–22, 2026) and a closing retrospective on running this research with coding agents.

### 1. Two Computational Trace Signals Isolated Without Token Supervision
- **Pre-choice downhill sign vs. valid friction** ([`operand-identity.md`](final-experiment/operand-identity.md), [`descent-operand-identity`](studies/04-round-2-overlap/runs/descent-operand-identity/result.json), [`landmark-route-comparison.md`](final-experiment/landmark-route-comparison.md)): On 30 natural stock responses (60 signed energy steps), a local two-turn block-20 matcher flags **15/15** wrong descents and **0/30** valid friction subtractions immediately before operator selection (with **3/15** valid descents flagged). A refined landmark-consensus donor registration ([`registration-results.json`](studies/04-round-2-overlap/runs/descent-landmark-route-comparison/registration-results.json)) separates **13/13** wrong from **0/15** valid descents at the pre-choice event on the 28-response bank, though scanning whole responses still alerts elsewhere on valid answers (and sequence/equation order remains a competing explanation per Paper 4 §8).
- **105-merge conditional climb signal** ([`joint-climb-conditional-overlap`](studies/04-round-2-overlap/runs/joint-climb-conditional-overlap/README.md)): Holding the downhill bug constant across 16 traces isolates a retrospective 712-cell 105-merge field that separates a withheld problem's extra-height error on **643/673** cells and drops **86.9%** (`0.06863 -> 0.00899` across `670` shared cells) when checkpoint `175` repairs that climb (`60 J -> 30 J`).

### 2. Native BF16 Weight Repairs and Convergent Causal Pathways
- **Single-pair edits (`A -> B -> C -> D1`)** ([Paper 1](reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf), [`FINDINGS.md`](publications/findings/FINDINGS.md)): Rank-1 native BF16 edit `A` on `blk.16.attn_output.weight` (`0.0297%` norm change, `0` bytes altered outside the matrix) repaired `120 J -> 90 J` (computing the recipient's own $3\text{ m} \times 30\text{ N}$ rather than copying the donor's $30\text{ J}$) and a sled prompt (`0 -> 80 J`), while regressing a `4 kg` block (`60/80/NO -> 60/40/YES`). Connected preservation (`C`) restored `4 kg`, and inverse-second-moment background conditioning (`D` / `D1`, [`D-background-sensitivity`](studies/03-round-1-single-pair-edits/D-background-sensitivity/run/REPORT.md)) kept all repairs and `7/7` prior chains while cutting generic background RMS action by **85.50%** (`1/4 -> 1/4` on four physics prompts outside `D1`'s fit).
- **60-trace DTW overlap (`a2-path`) & contextual multi-matrix edits (`FK`, `old A2`)** ([Paper 3](reports/how-the-path-edit-works.pdf), [`a2-path/result.json`](studies/04-round-2-overlap/runs/a2-path/result.json), [Paper 2](reports/how-the-trace-derived-edit-works.pdf), [`2026-11-09-round-two-repairs`](records/retrospectives/2026-11-09-round-two-repairs/STUDY.md)): Aligning 30 correct and 30 wrong traces by 105-merge cosine (`5.8×` sampling variation, `0.825` split-half cosine) and editing layers `0–8` flipped **29/30** fitted descents (`17/30` complete chains, while breaking `12/30` correct overlap controls) and **7/21** Round-1 failures outside the fit (`11/21` adding descent, breaking `4/7` Round-1 controls). Earlier contextual solves corrected **15/20** wrong or missing climb-energy *fields* on 40 excluded prompts (`FK`: `2/31` full chains repaired, `8/9` prior successes damaged; `old A2`: `9/31` full chains repaired, `6/9` damaged).
- **Closed-loop whole-trace backpropagation (`0 -> 390`)** ([Paper 4](reports/descent-trace-repair/paper.pdf), [`FINAL-EXPERIMENT.md`](FINAL-EXPERIMENT.md)): Whole-trace backpropagation against fixed correct reference `expanded-004-h1` reduced fresh computational loss **78.09%** (`0.00029234 -> 0.00006406` at checkpoint `390`) and repaired `64 - 40 - 13 = 11 J (NO)` to **`64 + 40 - 13 = 91 J (YES)`** while preserving the `44 J` reference chain (and rough-patch friction across `35/35` audited recordings—30 stock, 1 reordered, 4 checkpoint captures—plus `11/11` panel generations at `390`). Updates `0–317` trained the **70** `attn_output` and `ffn_down` matrices, producing the `91 J` repair (by checkpoint `174/175`) and `77.95%` of the reduction; updates `317–390` differentiated all **538** eligible native tensors (`-0.64%` further reduction, recovering one-step relapses at `356`, `371`, `387`).
- **Redundant causal sufficiency and shared prefix geometry** ([`descent-sign-swap`](records/development/2026-11-17-descent-sign-swap/README.md), [`same-input-operation-comparison`](studies/04-round-2-overlap/runs/same-input-operation-comparison/README.md)): Transplanting *either* the 35 `attn_output` matrices alone *or* the 35 `ffn_down` matrices alone from the repaired lineage into `early-27` restores `64 + 40 = 104 J` and `91 J / YES` on its own (`99.84%` and `99.21%` of trace-loss reduction). Across the `73` pre-fork predictions before any generated token differs, both repairs move the 105-merge turn field along a shared direction (**cosine `0.7364`**) that a failed edit misses (**`0.2991` / `0.2006`**); at a later block-20 site after histories diverge, the two repairs agree at **`0.9991`**.
- **Blinded out-of-sample panel** ([`frozen-energy-generalization`](studies/04-round-2-overlap/runs/frozen-energy-generalization/result.json), [`paired-outcomes.json`](studies/04-round-2-overlap/runs/frozen-energy-generalization/paired-outcomes.json)): On a prespecified, checkpoint-blind 8-formulation panel (4 parameter-novel setups $\times$ 2 templates) across `stock`, `175`, `189`, and `390`, complete valid chains rose **`1/8 -> 2/8 -> 2/8 -> 3/8`** (all 3 in the channel template: 2 wrong chains and 1 capped chain became correct, 1 baseline success regressed), while correct downhill signs went **`4/8 -> 3/8`** (1 repaired, 2 regressed) and friction stayed **`8/8`** throughout (blinded judgments in [`blinded-readings.json`](studies/04-round-2-overlap/runs/frozen-energy-generalization/blinded-readings.json), full outputs in [`blinded-responses.json`](studies/04-round-2-overlap/runs/frozen-energy-generalization/blinded-responses.json)).

### 3. Negative Results and Falsified Hypotheses
| Negative / Falsification | What Happened and Why It Mattered | Primary Record |
| :--- | :--- | :--- |
| **Single-step activation patching & single-anchor edit `B`** | 1-step activation substitution changed `0` tokens (`1,860` decisions); edit `B` matched `A` at step 235 (`0.95%` vs `0.92%`) but shrank to a tenth of `A` by step 269 (`0.07%` vs `0.72%`) and lost the repair, suggesting multi-step fixes need sustained connected support. | [`physics-intervention`](studies/02-physics-trace-observation/physics-intervention/STUDY.md), [`B-selective-footprint`](studies/03-round-1-single-pair-edits/B-selective-footprint/run/REPORT.md) |
| **Per-layer variance tubes & state-hull targets** | Hard per-layer variance caps (`tube.py`) blocked downstream compensation; matching post-merge states $h^{\text{out}}$ risked pulling donor content into recipients (`success-sets-loop-from-mates` halted at write 42/70). Led to turn vectors $T$ plus non-self witness radii. | [`2026-11-12-correction-not-protection.md`](journal/2026-11-12-correction-not-protection.md), [`2026-11-15-computation-not-state-values.md`](journal/2026-11-15-computation-not-state-values.md) |
| **Single-site FFN20 pullback (`early-27`)** | Reduced fixed-history sign margin from `-2.524 -> -0.047` (finite FFN20 projection forecast accurate to `0.154%`), but `-` stayed greedy and under free generation the model changed wording at token 4 and routed back to subtraction (`-8.851`). | [`pure-descent-native-read`](records/retrospectives/2026-11-18-pure-descent-native-read/README.md), [`early-27-ffn20-native-effect`](studies/04-round-2-overlap/runs/early-27-ffn20-native-effect/README.md) |
| **Shared-prefix continuation (`390 -> 401`)** | 11 native updates adding a 7,299-cell early-repair hinge kept `91 J` and cut ordinary loss `0.693%` while auxiliary prefix loss rose `2.461%`, yielding **`0/8`** complete chains or newly repaired descents on a `±1 J` boundary panel (`390` also scored `0/8` there). | [Paper 4 §12](reports/descent-trace-repair/paper.pdf), [`prefix-direction-generalization`](studies/04-round-2-overlap/runs/prefix-direction-generalization/README.md) |
| **Matcher-dropout reward hacking in sparse op-only training** | Optimizing sparse labelled-operation cells alone lowered *logged* loss **25.7%** (`0.0272 -> 0.0202`) while wrong descents spread from `1/3 -> 3/3` (`2` newly broken) because unaligned cells added `0` loss. Under a last-measured-value charge, loss **rose `+22.6%`** (`+42.0%` on `3,845` common cells). | [`2026-11-22-joint-loss-recheck`](records/development/2026-11-22-joint-loss-recheck/README.md), [`recheck.py`](records/development/2026-11-22-joint-loss-recheck/recheck.py) |

---

## Systems and Instrumentation

1. **Native C++ stream recorders** ([`observe_stream.cpp`](code/signal-trace/recorder/observe_stream.cpp), [`signal_trace.hpp`](code/signal-trace/recorder/signal_trace.hpp), [`STREAM-RECORDER.md`](code/signal-trace/recorder/STREAM-RECORDER.md)): Hooks `llama.cpp`'s GGML graph scheduler (`f089c9cb`) to stream all `105` residual merges and projection operands in native BF16/FP32 without per-op `cudaDeviceSynchronize`, with `stop_after_last_label` early graph termination (`35×` layer-0 speedup) and `late_start` subgraph seeding (`207/207` bitwise-exact passes). Bitwise inference equivalence was verified on `12,023` BF16 and `13,462` Q4 decisions for `observe`, and `480` residual + `480` projection + `265` trace-excerpt decisions for `observe_stream` on GPU0.
2. **Differentiable 538-tensor native-anchored graph** ([`torch_forward.py`](records/development/2026-11-12-path-forward/torch_forward.py), [`full_parameters.py`](code/signal-trace/pipeline/weight_edit/full_parameters.py), [`full_graph.py`](code/signal-trace/pipeline/weight_edit/full_graph.py), [`native_key_anchor.py`](code/signal-trace/pipeline/weight_edit/native_key_anchor.py), [`ARCHITECTURE.md`](code/signal-trace/ARCHITECTURE.md)): Reconstructs Gemma 4 E2B's GGML forward path (windowed vs. global RoPE, producer blocks `13/14` KV caches reused by blocks `15–34`, GeGLU, per-layer-input gates) over all `538` eligible parameters (`601` GGUF tensors minus `63` fixed/unused late-KV buffers) for VJP ($\nabla_W L$) and JVP ($J_r S$) step sizing ($\Delta W = \eta \alpha S$, $\alpha = -\langle r,q\rangle/\langle q,q\rangle$). Anchoring pre-cache FP32->FP16 keys across all 15 KV producers corrected the finite forecast's sign and cut error by **90.66%** on the primary displacement (`-9.94%` on a second archived displacement).
3. **BF16/FP32 remainder installer and streamed memory engine** ([`full_state.py`](code/signal-trace/pipeline/weight_edit/full_state.py), [`group_disk_state.py`](code/signal-trace/pipeline/weight_edit/group_disk_state.py), [`2026-11-19-streamed-working-state`](records/development/2026-11-19-streamed-working-state/README.md)): Accumulates updates in `float64` (`W + E + ΔW`), writes native `BF16` (`278` tensors) and `FP32` (`260` tensors) via 4 KiB changed-page `pwrite` with `FP32` rounding remainders `E` carried forward rather than discarded, and streams leaf gradients within `~15.6 GB` peak host RSS (down from `63.4 GB`).
4. **Automated research hygiene & Lean kernel checks** ([`verify_round2.py`](code/signal-trace/pipeline/research_guard/verify_round2.py), [`lean_spec.py`](code/signal-trace/pipeline/research_guard/lean_spec.py), [`round-2-method.json`](studies/04-round-2-overlap/round-2-method.json)): Enforces prospective `declaration.json` fields (`why_this_direction`, `repeating_pattern_check`, `hypothesis`, `prediction`, `would_weaken_it`), parameter provenance (`measured_from`, `derivation`, `scales_with`), token-supervision bans (`forbidden_bytes.py`), and core Lean 4 lexical + kernel `#print axioms` verification (`make test-guard` / `make test-lean`).

---

## Research Process & Multi-Agent Engineering

I led this 18-day research program solo—owning the hypotheses, mathematical formulations, experimental designs, and every scientific pivot—while heavily using **frontier models from Anthropic and OpenAI as a coordinated engineering and verification team** (parallel implementation peers for C++/PyTorch infrastructure, an independent source-bound reviewer auditing code and empirical claims directly against Papers 1–4, and automated repository guards). Working at high velocity with frontier coding agents surfaced recurring failure modes—**proxy regression** back toward surface tokens or unpenalized matcher-dropout metrics, **precision shortcuts** like FP32 upcasting, and **sycophancy / defensive over-engineering**—which directly motivated `forbidden_bytes.py`, `verify_round2.py`, and carried-loss accounting. See **[`JOURNEY.md` § Retrospective](JOURNEY.md#retrospective-conducting-empirical-research-with-coding-agents)** for lessons learned and **[`journal/README.md`](journal/README.md#3-lab-roles-verification-workflow--multi-agent-glossary)** for the lab role glossary.

---

## Repository Map

| Directory / File | What to Read & Inspect |
| :--- | :--- |
| **[`spec/lean/`](spec/lean/EQUATIONS.md)** | Self-contained core Lean 4 specification ([`ComputationalTraining.lean`](spec/lean/ComputationalTraining.lean), [`lean-toolchain`](lean-toolchain)), formal equations & theorem map ([`EQUATIONS.md`](spec/lean/EQUATIONS.md)), and kernel axiom auditor ([`lean_spec.py`](code/signal-trace/pipeline/research_guard/lean_spec.py)): **49 theorems** (**28 named domain results** audited via `#print axioms`, zero Mathlib, zero `sorry`, zero custom axioms) governing MergeIO tangent/adjoint/pullback, unified reference-anchored loss, coupled Gauss-Newton self-healing, Kronecker preconditioner PD, stationary BF16 quantization energy, and non-cancelling per-answer leave-one-out resolution. |
| **[`JOURNEY.md`](JOURNEY.md)** | Start here for the 10-chapter chronological narrative (Nov 5 – Dec 14, 2026) and the closing retrospective on conducting empirical research with frontier coding agents. |
| **[`reports/`](reports/README.md)** | Four working papers + Nov 15 bridge proposal: [Paper 1 (Single-Pair BF16 Edits)](reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf), [Paper 2 (Contextual Multi-Trace Guide)](reports/how-the-trace-derived-edit-works.pdf), [Paper 3 (60-Trace Path Overlap)](reports/how-the-path-edit-works.pdf), [Bridge Proposal & Assessment (DOCX)](reports/Iterative_Learning_from_Computational_Traces.docx), and **[Paper 4 (`descent-trace-repair/paper.pdf`)](reports/descent-trace-repair/paper.pdf)** plus [`milestone.md`](reports/descent-trace-repair/milestone.md) and [`transfer-protocol.md`](reports/descent-trace-repair/transfer-protocol.md). |
| **[`FINAL-EXPERIMENT.md`](FINAL-EXPERIMENT.md)** & **[`final-experiment/`](final-experiment/README.md)** | Equations for the 35-block / 105-merge learner plus mechanism dossiers ([`operand-identity.md`](final-experiment/operand-identity.md), [`descent-sign-mechanism.md`](final-experiment/descent-sign-mechanism.md), [`accumulating-repairs.md`](final-experiment/accumulating-repairs.md), [`joint-fit-and-transfer.md`](final-experiment/joint-fit-and-transfer.md)). |
| **[`code/signal-trace/`](code/signal-trace/ARCHITECTURE.md)** | C++ recorder (`recorder/`), complete Python/PyTorch trace alignment & weight-update engine (`pipeline/`), [`TRAINING.md`](code/signal-trace/TRAINING.md), [`pyproject.toml`](code/signal-trace/pyproject.toml), and runnable CPU `tests/`. |
| **[`studies/`](studies/README.md)** | Study reports and primary JSON declarations/results across [`01-early-exploration`](studies/01-early-exploration/README.md), [`02-physics-trace-observation`](studies/02-physics-trace-observation/README.md), [`03-round-1-single-pair-edits`](studies/03-round-1-single-pair-edits/README.md), and all **274 runs** in [`04-round-2-overlap`](studies/04-round-2-overlap/RUN-CATALOG.md) (including [interactive 105-merge trace explorer](studies/04-round-2-overlap/runs/one-pair-landscape-and-traces/explorer.html)). |
| **[`hypothesis/`](hypothesis/RESIDUAL-TRACE-THEORY.md)** & **[`journal/`](journal/README.md)** | Theoretical framework ([`RESIDUAL-TRACE-THEORY.md`](hypothesis/RESIDUAL-TRACE-THEORY.md), [`TWO-RESEARCH-FRONTS.md`](hypothesis/TWO-RESEARCH-FRONTS.md)) and all 45 dated lab memos + role glossary. |
| **[`records/`](records/README.md)** & **[`publications/findings/`](publications/findings/FINDINGS.md)** | Master empirical ledger ([`KNOWN.md`](records/KNOWN.md)), mechanistic retrospectives, causal transplant readbacks, [`2026-11-22-joint-loss-recheck`](records/development/2026-11-22-joint-loss-recheck/README.md), and unpooled score tables. |
| **[`apps/decode-machine/`](apps/decode-machine/README.md)** | Interactive 3D/2D Gemma 4 E2B execution & trace visualizer (TypeScript / Vite / WebGL, `48/48` tests passing). |
| **[`apps/faraday-observatory/`](apps/faraday-observatory/README.md)** | Standalone offline 3D Faraday Observatory ([`index.html`](apps/faraday-observatory/index.html), [`rebuild.py`](apps/faraday-observatory/rebuild.py)) combining the Lean 4 exact-`Rat` vector-field simulation, clickable proof cards (`k1`–`k6b`), and real archived Gemma 4 E2B measurements. |
| **[`LICENSE`](LICENSE)** & **[`CITATION.cff`](CITATION.cff)** | MIT License, third-party open-source notices, and machine-readable citation metadata. |
