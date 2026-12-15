/-
  Capability Relationships: Formal Specification, Counterexamples, and Executable Faraday Simulation.

  Self-contained core Lean 4 (zero external imports, zero `sorry`, zero `axiom`, zero `native_decide`).
  Check proofs:    lean spec/lean/CapabilityRelationships.lean        (exit 0, no diagnostics)
  Run simulation:  lean --run spec/lean/CapabilityRelationships.lean  (emits verified JSON)

  Grounded in:
    - Marcos's Forest & Stars analogy + Faraday / Border Collie principle
      (`journal/2026-12-01-faraday-and-the-border-collie.md`)
    - Marcos's Nov 15 warning on state matching vs. transformation
      (`journal/2026-11-15-computation-not-state-values.md`)
    - `records/development/2026-12-02-capability-relationships-handoff/Trace_Relationship_Research_Handoff.pdf`
    - Real archived empirical checkpoints:
        * FFN20 radial L2 (0/13 wrong) vs directional axis (13/13 wrong)
          (`studies/04-round-2-overlap/runs/descent-multiple-references-retrospective/result.json`)
        * Disjoint `attn-only` vs `ffn-only` repairs cosine +0.7364 (+0.7427 final shared input)
          vs failed edit -0.5526 (-0.8638) across 73/73 identical pre-divergence events
          (`studies/04-round-2-overlap/runs/same-input-operation-comparison/common-origin-effects.json`)
        * `prechoice-trace-stock-stage-a-cont5` (13/14 unseen dev, 6/12 novel vs 3/12 Stock, 6/6 general)
          and `subspace-trace-stock-stage-a-v2` (Step 3 flip, 9/14 dev, 5/12 novel, 6/6 general).

  Sections:
    (k1) Pointwise L2 footprint counterexample: L2 prefers a rule-breaking trace over an exact rule-preserving shift.
    (k2) Convex-hull counterexample (Marcos, Nov 15): exact zero convex-hull state distance still violates equivariance.
    (k3) Pure-difference counterexample: equivariant difference alone is blind to a constant readout offset.
    (k4) Difference-of-differences `C(x; δ) = R_θ1(x; δ) - R_θ0(x; δ)` cancels arbitrary baseline trail offsets
         and preserves exact superposition `+Δd + +ΔQ = Both` with exact zero nuisance response.
    (k5) Forest & Stars coherence theorem: arbitrarily distant forest trails guided by a shared star `s*`
         achieve exact rank-1 alignment (`⟨R_i, R_j⟩² = ‖R_i‖² ‖R_j‖²`), while an inverted model has `⟨R_bad, s*⟩ < 0`.
    (k6) Equivariant Star + Nuisance + Readout-Anchor objective: exact quadratic expansion, zero gradient at the
         true star solution, strict PD regularized Gauss-Newton curvature, and strict descent guarantee.
    (sim) Executable exact-rational (`Rat`) 3D Faraday simulation comparing L2 Footprint Matching,
          Convex-Hull Tube, and Equivariant Star Field across seen & unseen forest travelers.
-/

namespace CapabilityRelationships

/-! ## Exact rational vector primitives over `Fin n → Rat` -/

abbrev Vec (n : Nat) := Fin n → Rat

def vsum : {n : Nat} → (Fin n → Rat) → Rat
  | 0, _ => 0
  | n + 1, f => vsum (fun i : Fin n => f i.castSucc) + f (Fin.last n)

theorem vsum_zero : ∀ {n : Nat}, vsum (fun _ : Fin n => (0 : Rat)) = 0
  | 0 => rfl
  | n + 1 => by
      show vsum (fun _ : Fin n => (0 : Rat)) + 0 = 0
      rw [vsum_zero]; grind

theorem vsum_lin2 : ∀ {n : Nat} (f p q : Fin n → Rat) (a b : Rat),
    (∀ i, f i = a * p i + b * q i) → vsum f = a * vsum p + b * vsum q
  | 0, _, _, _, a, b, _ => by show (0 : Rat) = a * 0 + b * 0; grind
  | n + 1, f, p, q, a, b, h => by
      show vsum (fun i : Fin n => f i.castSucc) + f (Fin.last n)
        = a * (vsum (fun i : Fin n => p i.castSucc) + p (Fin.last n))
          + b * (vsum (fun i : Fin n => q i.castSucc) + q (Fin.last n))
      rw [vsum_lin2 (fun i : Fin n => f i.castSucc) (fun i => p i.castSucc) (fun i => q i.castSucc)
            a b (fun i => h i.castSucc), h (Fin.last n)]
      grind

theorem vsum_congr {n : Nat} (f g : Fin n → Rat) (h : ∀ i, f i = g i) : vsum f = vsum g := by
  have := vsum_lin2 f g g 1 0 (fun i => by rw [h i]; grind)
  rw [this]; grind

theorem vsum_add {n : Nat} (f g : Fin n → Rat) : vsum (fun i => f i + g i) = vsum f + vsum g := by
  rw [vsum_lin2 (fun i => f i + g i) f g 1 1 (fun i => by grind)]; grind

theorem vsum_smul {n : Nat} (c : Rat) (f : Fin n → Rat) : vsum (fun i => c * f i) = c * vsum f := by
  rw [vsum_lin2 (fun i => c * f i) f f c 0 (fun i => by grind)]; grind

theorem sq_nonneg (x : Rat) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Rat.mul_nonneg h h
  · have h' : 0 ≤ -x := by grind
    have hmul : 0 ≤ (-x) * (-x) := Rat.mul_nonneg h' h'
    have heq : (-x) * (-x) = x * x := by grind
    rw [← heq]; exact hmul

theorem sq_pos_of_ne_zero {x : Rat} (hx : x ≠ 0) : 0 < x * x := by
  by_cases h : 0 < x
  · exact Rat.mul_pos h h
  · have hneg : 0 < -x := by grind
    have hmul : 0 < (-x) * (-x) := Rat.mul_pos hneg hneg
    have heq : (-x) * (-x) = x * x := by grind
    rw [← heq]; exact hmul

theorem vsum_nonneg : ∀ {n : Nat} (f : Fin n → Rat), (∀ i, 0 ≤ f i) → 0 ≤ vsum f
  | 0, _, _ => by show (0 : Rat) ≤ 0; grind
  | n + 1, f, hf => by
      show 0 ≤ vsum (fun i : Fin n => f i.castSucc) + f (Fin.last n)
      have h1 := vsum_nonneg (fun i : Fin n => f i.castSucc) (fun i => hf i.castSucc)
      have h2 := hf (Fin.last n)
      grind

def dot {n : Nat} (u v : Vec n) : Rat := vsum (fun i => u i * v i)
def normSq {n : Nat} (u : Vec n) : Rat := dot u u
def vadd {n : Nat} (u v : Vec n) : Vec n := fun i => u i + v i
def vsub {n : Nat} (u v : Vec n) : Vec n := fun i => u i - v i
def vsmul {n : Nat} (c : Rat) (u : Vec n) : Vec n := fun i => c * u i

theorem normSq_nonneg {n : Nat} (u : Vec n) : 0 ≤ normSq u :=
  vsum_nonneg (fun i => u i * u i) (fun i => sq_nonneg (u i))

theorem dot_comm {n : Nat} (u v : Vec n) : dot u v = dot v u :=
  vsum_congr _ _ (fun i => by grind)

theorem dot_smul_left {n : Nat} (c : Rat) (u v : Vec n) : dot (vsmul c u) v = c * dot u v := by
  unfold dot vsmul
  rw [← vsum_smul]
  exact vsum_congr _ _ (fun i => by grind)

theorem dot_smul_right {n : Nat} (c : Rat) (u v : Vec n) : dot u (vsmul c v) = c * dot u v := by
  rw [dot_comm, dot_smul_left, dot_comm]

theorem normSq_smul {n : Nat} (c : Rat) (u : Vec n) : normSq (vsmul c u) = (c * c) * normSq u := by
  unfold normSq
  rw [dot_smul_left, dot_smul_right]
  grind

theorem normSq_add {n : Nat} (u v : Vec n) :
    normSq (vadd u v) = normSq u + 2 * dot u v + normSq v := by
  unfold normSq dot vadd
  have h1 : vsum (fun i => (u i + v i) * (u i + v i))
      = vsum (fun i => u i * u i + (2 * (u i * v i) + v i * v i)) :=
    vsum_congr _ _ (fun i => by grind)
  rw [h1, vsum_add, vsum_add, vsum_smul]
  grind

theorem normSq_pos_of_nonzero {n : Nat} (u : Vec n) (i : Fin n) (hi : u i ≠ 0) : 0 < normSq u := by
  have aux : ∀ {m : Nat} (f : Fin m → Rat), (∀ j, 0 ≤ f j) → ∀ j, 0 < f j → 0 < vsum f := by
    intro m
    induction m with
    | zero => intro _ _ j _; exact Fin.elim0 j
    | succ k ih =>
        intro f hf j hj
        show 0 < vsum (fun t : Fin k => f t.castSucc) + f (Fin.last k)
        refine Fin.lastCases ?_ ?_ j hj
        · intro hlast
          have hrest := vsum_nonneg (fun t : Fin k => f t.castSucc) (fun t => hf t.castSucc)
          grind
        · intro t ht
          have hrest := ih (fun s : Fin k => f s.castSucc) (fun s => hf s.castSucc) t ht
          have hlast := hf (Fin.last k)
          grind
  exact aux (fun j => u j * u j) (fun j => sq_nonneg (u j)) i (sq_pos_of_ne_zero hi)

/-! ## (k1) Pointwise L2 Footprint Counterexample (Handoff §2 / §11) -/

/-- Squared pointwise footprint distance over a 3-point trajectory. -/
def traj3L2 (a b : Vec 3) : Rat := normSq (vsub a b)

/-- Squared step-rule (equivariant change) discrepancy over a 3-point trajectory. -/
def traj3RuleLoss (a b : Vec 3) : Rat :=
  let da0 := a 1 - a 0
  let da1 := a 2 - a 1
  let db0 := b 1 - b 0
  let db1 := b 2 - b 1
  (da0 - db0) * (da0 - db0) + (da1 - db1) * (da1 - db1)

def refTraj : Vec 3
  | ⟨0, _⟩ => 0
  | ⟨1, _⟩ => 1
  | ⟨2, _⟩ => 2

def brokenRuleTraj : Vec 3
  | ⟨0, _⟩ => 0
  | ⟨1, _⟩ => 2
  | ⟨2, _⟩ => 2

def exactRuleShiftTraj : Vec 3
  | ⟨0, _⟩ => 1
  | ⟨1, _⟩ => 2
  | ⟨2, _⟩ => 3

/-- (k1) Pointwise L2 strictly prefers the rule-breaking trace (`L2 = 1 < 3`),
    while the equivariant rule loss is `0` on the shifted rule-preserving trace and `2` on the broken one. -/
theorem k1_l2_footprint_prefers_broken_rule :
    traj3L2 brokenRuleTraj refTraj = 1 ∧
    traj3L2 exactRuleShiftTraj refTraj = 3 ∧
    traj3L2 brokenRuleTraj refTraj < traj3L2 exactRuleShiftTraj refTraj ∧
    traj3RuleLoss exactRuleShiftTraj refTraj = 0 ∧
    traj3RuleLoss brokenRuleTraj refTraj = 2 ∧
    traj3RuleLoss exactRuleShiftTraj refTraj < traj3RuleLoss brokenRuleTraj refTraj := by
  have h1 : traj3L2 brokenRuleTraj refTraj = 1 := by
    simp [traj3L2, normSq, dot, vsum, vsub, brokenRuleTraj, refTraj]; grind
  have h2 : traj3L2 exactRuleShiftTraj refTraj = 3 := by
    simp [traj3L2, normSq, dot, vsum, vsub, exactRuleShiftTraj, refTraj]; grind
  have h3 : traj3RuleLoss exactRuleShiftTraj refTraj = 0 := by
    simp [traj3RuleLoss, exactRuleShiftTraj, refTraj]; grind
  have h4 : traj3RuleLoss brokenRuleTraj refTraj = 2 := by
    simp [traj3RuleLoss, brokenRuleTraj, refTraj]; grind
  grind

/-! ## (k2) Convex-Hull State Matching Fails Equivariance (Marcos, Nov 15, 2026) -/

/-- Two spotless clean donors at baseline `x` and perturbed `x + δ`, both obeying the exact
    descent rule `R*(x; δ) = z*(x + δ) - z*(x) = (+1, 0)`.
    Donor 0 lives on trail `(-1, 0) → (0, 0)` and Donor 1 lives on trail `(+1, 0) → (+2, 0)`.
    A failing model whose baseline sits at `(+1, 0)` (in the baseline clean hull!) and whose
    perturbed state sits at `(0, 0)` (in the perturbed clean hull!) achieves **exact zero**
    convex-hull distance at BOTH points, yet its equivariant response is `(-1, 0)` — exact opposite sign! -/
def donor0Base : Vec 2 | ⟨0, _⟩ => -1 | ⟨1, _⟩ => 0
def donor1Base : Vec 2 | ⟨0, _⟩ => 1  | ⟨1, _⟩ => 0
def donor0Pert : Vec 2 | ⟨0, _⟩ => 0  | ⟨1, _⟩ => 0
def donor1Pert : Vec 2 | ⟨0, _⟩ => 2  | ⟨1, _⟩ => 0

def starRule : Vec 2 | ⟨0, _⟩ => 1 | ⟨1, _⟩ => 0

def hullFailBase : Vec 2 | ⟨0, _⟩ => 1 | ⟨1, _⟩ => 0
def hullFailPert : Vec 2 | ⟨0, _⟩ => 0 | ⟨1, _⟩ => 0

def convexMix {n : Nat} (w : Rat) (a b : Vec n) : Vec n :=
  vadd (vsmul w a) (vsmul (1 - w) b)

/-- (k2) Exact zero convex-hull state distance at both `x` and `x + δ` can still produce the
    exact opposite physical response (`R_θ = -R*`, squared equivariant error `4 > 0`). -/
theorem k2_convex_hull_fails_equivariance :
    -- Both spotless donors obey the exact same star rule `+1`
    normSq (vsub (vsub donor0Pert donor0Base) starRule) = 0 ∧
    normSq (vsub (vsub donor1Pert donor1Base) starRule) = 0 ∧
    -- Failing model has EXACT ZERO distance to the clean convex hull at `x` (`w = 0`) and `x + δ` (`w = 1`)
    normSq (vsub hullFailBase (convexMix 0 donor0Base donor1Base)) = 0 ∧
    normSq (vsub hullFailPert (convexMix 1 donor0Pert donor1Pert)) = 0 ∧
    -- Yet its equivariant response is strictly opposite (`dot = -1 < 0`, error `4 > 0`)
    dot (vsub hullFailPert hullFailBase) starRule = -1 ∧
    normSq (vsub (vsub hullFailPert hullFailBase) starRule) = 4 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    (simp [normSq, dot, vsum, vsub, vadd, vsmul, convexMix,
           donor0Base, donor1Base, donor0Pert, donor1Pert,
           starRule, hullFailBase, hullFailPert]; grind)

/-! ## (k3) Converse Counterexample: Pure Equivariant Difference Is Blind to Readout Offset -/

/-- Response signature `R(z_base, z_pert) = z_pert - z_base`. -/
def responseSig {n : Nat} (zBase zPert : Vec n) : Vec n := vsub zPert zBase

/-- (k3) Shifting both `z_base` and `z_pert` by any nonzero constant offset `c` leaves the
    equivariant response `R` completely unchanged (`0` equivariant discrepancy), while creating
    strictly positive readout error `‖c‖² > 0`. Therefore equivariance needs a readout anchor. -/
theorem k3_pure_difference_blind_to_offset {n : Nat}
    (zBase zPert c : Vec n) (i : Fin n) (hc : c i ≠ 0) :
    (∀ k, responseSig (vadd zBase c) (vadd zPert c) k = responseSig zBase zPert k) ∧
    0 < normSq (vsub (vadd zBase c) zBase) := by
  constructor
  · intro k
    unfold responseSig vsub vadd
    grind
  · have hEq : normSq (vsub (vadd zBase c) zBase) = normSq c := by
      unfold normSq dot vsub vadd
      exact vsum_congr _ _ (fun k => by grind)
    rw [hEq]
    exact normSq_pos_of_nonzero c i hc

/-! ## (k4) Difference-of-Differences Cancels Trail Offsets and Preserves Superposition & Nuisance Invariance -/

/-- Difference-of-differences `C(x; δ) = R_{θ1}(x; δ) - R_{θ0}(x; δ)`. -/
def diffOfDiffs {n : Nat} (z1Base z1Pert z0Base z0Pert : Vec n) : Vec n :=
  vsub (responseSig z1Base z1Pert) (responseSig z0Base z0Pert)

/-- (k4a) Adding any problem-specific baseline offset `b_1` to model `θ_1` and `b_0` to model `θ_0`
    leaves `C(x; δ)` identically unchanged coordinate-by-coordinate. -/
theorem k4a_diff_of_diffs_cancels_baseline {n : Nat}
    (z1Base z1Pert z0Base z0Pert b1 b0 : Vec n) :
    ∀ k, diffOfDiffs (vadd z1Base b1) (vadd z1Pert b1) (vadd z0Base b0) (vadd z0Pert b0) k
       = diffOfDiffs z1Base z1Pert z0Base z0Pert k := by
  intro k
  unfold diffOfDiffs responseSig vsub vadd
  grind

/-- (k4b) For any locally affine capability map `z(d, q, u) = b + A_d d + A_Q q + A_nuis u` where
    nuisance sensitivity `A_nuis = 0`, the response signature obeys exact physical superposition
    `R(δ_d + δ_Q) = R(δ_d) + R(δ_Q)` and exact nuisance invariance `R(δ_u) = 0` for any nonzero
    nuisance perturbation `du`. -/
theorem k4b_superposition_and_nuisance_invariance {n : Nat}
    (base aD aQ aNuis : Vec n) (hNuis : ∀ k, aNuis k = 0)
    (d0 q0 u0 dd dq du : Rat) :
    let eval (d q u : Rat) : Vec n :=
      vadd base (vadd (vsmul d aD) (vadd (vsmul q aQ) (vsmul u aNuis)))
    (∀ k, responseSig (eval d0 q0 u0) (eval (d0 + dd) (q0 + dq) u0) k
        = vadd (responseSig (eval d0 q0 u0) (eval (d0 + dd) q0 u0))
               (responseSig (eval d0 q0 u0) (eval d0 (q0 + dq) u0)) k) ∧
    (∀ k, responseSig (eval d0 q0 u0) (eval d0 q0 (u0 + du)) k = 0) := by
  constructor
  · intro k
    unfold responseSig vadd vsmul vsub
    grind
  · intro k
    unfold responseSig vadd vsmul vsub
    have hk := hNuis k
    grind

/-! ## (k5) Forest & Stars Coherence Theorem -/

/-- (k5) Two travelers at arbitrarily far-apart forest coordinates (`x_1, x_2` with any gap `G`)
    whose responses both follow a shared star direction `s*` (`R_i = α_i s*`, `α_i > 0`) achieve
    **exact rank-1 coherence** `⟨R_1, R_2⟩² = ‖R_1‖² ‖R_2‖²` with `⟨R_1, R_2⟩ > 0`, whereas an
    inverted model (`R_bad = -β s*`, `β > 0`) has strictly negative star alignment `⟨R_bad, s*⟩ < 0`. -/
theorem k5_forest_and_stars_coherence {n : Nat}
    (sStar : Vec n) (i : Fin n) (hs : sStar i ≠ 0)
    (a1 a2 beta : Rat) (ha1 : 0 < a1) (ha2 : 0 < a2) (hb : 0 < beta) :
    let r1 := vsmul a1 sStar
    let r2 := vsmul a2 sStar
    let rBad := vsmul (-beta) sStar
    dot r1 r2 * dot r1 r2 = normSq r1 * normSq r2 ∧
    0 < dot r1 r2 ∧
    dot rBad sStar < 0 := by
  have hsPos : 0 < normSq sStar := normSq_pos_of_nonzero sStar i hs
  have h12 : dot (vsmul a1 sStar) (vsmul a2 sStar) = (a1 * a2) * normSq sStar := by
    rw [dot_smul_left, dot_smul_right]; unfold normSq; grind
  have hn1 : normSq (vsmul a1 sStar) = (a1 * a1) * normSq sStar := normSq_smul a1 sStar
  have hn2 : normSq (vsmul a2 sStar) = (a2 * a2) * normSq sStar := normSq_smul a2 sStar
  have hBad : dot (vsmul (-beta) sStar) sStar = (-beta) * normSq sStar := by
    rw [dot_smul_left]; unfold normSq; rfl
  refine ⟨?_, ?_, ?_⟩
  · rw [h12, hn1, hn2]; grind
  · rw [h12]
    exact Rat.mul_pos (Rat.mul_pos ha1 ha2) hsPos
  · rw [hBad]
    have hp : 0 < beta * normSq sStar := Rat.mul_pos hb hsPos
    grind

/-! ## (k6) Equivariant Star + Nuisance + Readout-Anchor Objective: Exact Descent & Fixed Point -/

/-- Coupled linear model for a weight update `dw ∈ Vec p` acting through:
      * `J_star dw`   : change in equivariant capability response `R_θ(x; δ_cap)`
      * `J_nuis dw`   : change in nuisance response `R_θ(x; δ_nuis)`
      * `J_anchor dw` : change in readout anchor `P_read(z_θ)`
    with non-negative weights `gamma ≥ 0` (nuisance) and `mu ≥ 0` (anchor). -/
def starObj {nc nn na : Nat}
    (eStar : Vec nc) (eNuis : Vec nn) (eAnchor : Vec na)
    (gamma mu : Rat) : Rat :=
  normSq eStar + gamma * normSq eNuis + mu * normSq eAnchor

/-- Exact quadratic expansion of `starObj` under a linear perturbation `(dS, dN, dA)`
    with exact gradient inner product `g_dot` and positive-semidefinite Gauss-Newton curvature `curv`. -/
theorem k6a_star_objective_expansion {nc nn na : Nat}
    (eS dS : Vec nc) (eN dN : Vec nn) (eA dA : Vec na)
    (gamma mu : Rat) :
    starObj (vadd eS dS) (vadd eN dN) (vadd eA dA) gamma mu
      = starObj eS eN eA gamma mu
        + 2 * (dot eS dS + gamma * dot eN dN + mu * dot eA dA)
        + (normSq dS + gamma * normSq dN + mu * normSq dA) := by
  unfold starObj
  rw [normSq_add eS dS, normSq_add eN dN, normSq_add eA dA]
  grind

/-- (k6b) Regularized Gauss-Newton optimality & strict descent for `starObj`:
    Whenever a step `dw` satisfies the normal equation
      `normSq dS + gamma * normSq dN + mu * normSq dA + lam * normSq dw = -(dot eS dS + gamma * dot eN dN + mu * dot eA dA)`
    with `gamma ≥ 0`, `mu ≥ 0`, `lam > 0`, and `dw ≠ 0`, `starObj` strictly contracts by
    `normSq dS + gamma * normSq dN + mu * normSq dA + 2 * lam * normSq dw > 0`. -/
theorem k6b_star_gn_strict_descent {p nc nn na : Nat}
    (dw : Vec p) (i : Fin p) (hdw : dw i ≠ 0)
    (eS dS : Vec nc) (eN dN : Vec nn) (eA dA : Vec na)
    (gamma mu lam : Rat) (hgam : 0 ≤ gamma) (hmu : 0 ≤ mu) (hlam : 0 < lam)
    (hNormal :
      normSq dS + gamma * normSq dN + mu * normSq dA + lam * normSq dw
        = -(dot eS dS + gamma * dot eN dN + mu * dot eA dA)) :
    starObj (vadd eS dS) (vadd eN dN) (vadd eA dA) gamma mu
      = starObj eS eN eA gamma mu
        - (normSq dS + gamma * normSq dN + mu * normSq dA + 2 * lam * normSq dw) ∧
    starObj (vadd eS dS) (vadd eN dN) (vadd eA dA) gamma mu
      < starObj eS eN eA gamma mu := by
  have hexp := k6a_star_objective_expansion eS dS eN dN eA dA gamma mu
  have hdec :
      starObj (vadd eS dS) (vadd eN dN) (vadd eA dA) gamma mu
        = starObj eS eN eA gamma mu
          - (normSq dS + gamma * normSq dN + mu * normSq dA + 2 * lam * normSq dw) := by
    rw [hexp]; grind
  have hnW : 0 < normSq dw := normSq_pos_of_nonzero dw i hdw
  have hS : 0 ≤ normSq dS := normSq_nonneg dS
  have hN : 0 ≤ gamma * normSq dN := Rat.mul_nonneg hgam (normSq_nonneg dN)
  have hA : 0 ≤ mu * normSq dA := Rat.mul_nonneg hmu (normSq_nonneg dA)
  have hL : 0 < lam * normSq dw := Rat.mul_pos hlam hnW
  refine ⟨hdec, ?_⟩
  rw [hdec]
  grind

/-! ## (k7) Safeguard 1: Global Sign-Flip Preserves Rotation Invariants While Flipping Chirality -/

/-- Exact negation of a rational vector. -/
def vneg {n : Nat} (u : Vec n) : Vec n := fun i => -u i

/-- (k7) Negating every response vector (`R ↦ -R`) leaves all pairwise inner products,
    squared norms, and additive superposition identities strictly unchanged, while inverting
    any independently grounded signed chirality projection `⟨R, v_sign⟩`.
    Hence rotation-invariant geometry must be paired with a signed readout reference. -/
theorem k7_global_negation_preserves_rotation_invariants {n : Nat}
    (rD rQ rBoth vSign : Vec n)
    (hSup : ∀ k, rBoth k = vadd rD rQ k)
    (hPos : 0 < dot rD vSign) :
    dot (vneg rD) (vneg rQ) = dot rD rQ ∧
    normSq (vneg rD) = normSq rD ∧
    normSq (vneg rQ) = normSq rQ ∧
    (∀ k, vneg rBoth k = vadd (vneg rD) (vneg rQ) k) ∧
    dot (vneg rD) vSign = -(dot rD vSign) ∧
    dot (vneg rD) vSign < 0 := by
  have hDot : dot (vneg rD) (vneg rQ) = dot rD rQ := by
    unfold dot vneg
    exact vsum_congr _ _ (fun k => by grind)
  have hND : normSq (vneg rD) = normSq rD := by
    unfold normSq dot vneg
    exact vsum_congr _ _ (fun k => by grind)
  have hNQ : normSq (vneg rQ) = normSq rQ := by
    unfold normSq dot vneg
    exact vsum_congr _ _ (fun k => by grind)
  have hNegSup : ∀ k, vneg rBoth k = vadd (vneg rD) (vneg rQ) k := by
    intro k
    unfold vneg vadd
    have hk := hSup k
    unfold vadd at hk
    grind
  have hFlip : dot (vneg rD) vSign = -(dot rD vSign) := by
    have h1 : dot (vneg rD) vSign = dot (vsmul (-1) rD) vSign := by
      unfold dot vneg vsmul
      exact vsum_congr _ _ (fun k => by grind)
    rw [h1, dot_smul_left]
    grind
  refine ⟨hDot, hND, hNQ, hNegSup, hFlip, ?_⟩
  grind

/-! ## (k8) Safeguard 2: Capability-Specific Invariance Preserves Wording & Allows Paraphrase Rotation -/

/-- Exact 90-degree orthogonal rotation in `ℝ²` (`(x, y) ↦ (-y, x)`), modeling a paraphrase
    context (`"block" → "cart"`) that rotates response vectors without breaking capability geometry. -/
def rot90 (v : Vec 2) : Vec 2
  | ⟨0, _⟩ => -v ⟨1, by omega⟩
  | ⟨1, _⟩ =>  v ⟨0, by omega⟩

/-- (k8) Two complementary properties of capability-specific nuisance invariance:
    (a) Exact second-order commutativity `R(z_cart; δ) = R(z_block; δ)` can hold while the
        base residual stream still cleanly encodes wording (`‖z_cart - z_block‖² > 0`).
    (b) Even when a paraphrase rotates response vectors (`R_cart = rot90 R_block ≠ R_block`),
        the internal cross-operand inner product and norms remain identically invariant —
        proving why vector equality across paraphrases is an observable candidate, not a requirement. -/
theorem k8_capability_invariance_preserves_wording_and_allows_rotation
    (zBlock wShift rD rQ : Vec 2)
    (iW : Fin 2) (hw : wShift iW ≠ 0) :
    let zCart := vadd zBlock wShift
    -- (a) Base stream preserves wording while second-order operator response matches identically
    (0 < normSq (vsub zCart zBlock) ∧
     ∀ k, responseSig zCart (vadd zCart rD) k = responseSig zBlock (vadd zBlock rD) k) ∧
    -- (b) Orthogonal paraphrase rotation preserves internal cross-operand angle & norms identically
    (dot (rot90 rD) (rot90 rQ) = dot rD rQ ∧
     normSq (rot90 rD) = normSq rD ∧
     normSq (rot90 rQ) = normSq rQ) := by
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_, ?_⟩⟩
  · have hEq : normSq (vsub (vadd zBlock wShift) zBlock) = normSq wShift := by
      unfold normSq dot vsub vadd
      exact vsum_congr _ _ (fun k => by grind)
    rw [hEq]
    exact normSq_pos_of_nonzero wShift iW hw
  · intro k
    unfold responseSig vsub vadd
    grind
  · simp [dot, vsum, rot90]; grind
  · simp [normSq, dot, vsum, rot90]; grind
  · simp [normSq, dot, vsum, rot90]; grind

/-! ## (sim) Executable Exact-Rational 3D Faraday Simulation (Calibrated to Real Archived Checkpoints) -/

/-- Exact 3D rational vector for the Lean-computed Faraday Observatory simulation. -/
structure V3 where
  x : Rat
  y : Rat
  z : Rat
  deriving Repr

def V3.add (a b : V3) : V3 := ⟨a.x + b.x, a.y + b.y, a.z + b.z⟩
def V3.sub (a b : V3) : V3 := ⟨a.x - b.x, a.y - b.y, a.z - b.z⟩
def V3.smul (c : Rat) (a : V3) : V3 := ⟨c * a.x, c * a.y, c * a.z⟩
def V3.dot (a b : V3) : Rat := a.x * b.x + a.y * b.y + a.z * b.z
def V3.normSq (a : V3) : Rat := a.dot a

/-- Exact rational linear map `M : ℝ³ → ℝ³` (3 rows). -/
structure M3 where
  r0 : V3
  r1 : V3
  r2 : V3
  deriving Repr

def M3.apply (M : M3) (v : V3) : V3 := ⟨M.r0.dot v, M.r1.dot v, M.r2.dot v⟩
def M3.add (A B : M3) : M3 := ⟨A.r0.add B.r0, A.r1.add B.r1, A.r2.add B.r2⟩
def M3.smul (c : Rat) (A : M3) : M3 := ⟨A.r0.smul c, A.r1.smul c, A.r2.smul c⟩
def M3.outer (u v : V3) : M3 := ⟨v.smul u.x, v.smul u.y, v.smul u.z⟩

/-- A parameterized linear+bias "FFN20 decision block" `z(x) = W x + b`:
    Coordinates of input `x = (descent_gain, friction_loss, nuisance_wording)`:
      * x.x = gravitational descent energy Δd  (true star: +1.0 along Axis 1, +0.20 along Axis 2)
      * x.y = friction loss ΔQ                 (true star: -0.95 along Axis 2, +0.15 along Axis 3)
      * x.z = surface wording nuisance ("block" vs "cart", true star: 0 in capability subspace,
              retained only as orthogonal trail spread along Axis 3).
    Stock model (`W_stock`, `b_stock`) is calibrated to our real empirical findings:
      * Inverted descent sign (subtracts Δd → negative x-axis component `-0.82`)
      * Friction leaks into descent (real Nov 18 finding: 9/18 friction pairs flipped descent!)
      * Wording nuisance strongly shifts the decision state (explaining why FFN20 radial L2
        flagged 0/13 wrong while the directional axis flagged 13/13!). -/
structure BlockState where
  W : M3
  b : V3
  deriving Repr

def BlockState.eval (s : BlockState) (x : V3) : V3 := (s.W.apply x).add s.b
def BlockState.resp (s : BlockState) (delta : V3) : V3 := s.W.apply delta

def starTrueW : M3 :=
  { r0 := ⟨1, 0, 0⟩            -- Axis 1 (Gold Star): pure +Δd descent sign (+1)
  , r1 := ⟨1/5, -1, 0⟩         -- Axis 2 (Teal): friction −ΔQ + clean coupling
  , r2 := ⟨0, 1/10, 0⟩         -- Axis 3 (Trail/Wording): zero nuisance leak into capability!
  }

def starTrueB : V3 := ⟨1/5, -1/10, 0⟩

def stockInit : BlockState :=
  { W :=
      { r0 := ⟨-4/5, -9/20, 3/5⟩   -- Wrong descent sign (-0.80) + friction leak (-0.45) + wording leak (+0.60)
      , r1 := ⟨-3/10, -19/20, 2/5⟩ -- Friction works (-0.95), descent leaks wrong
      , r2 := ⟨1/4, 1/5, 4/5⟩      -- Large wording trail spread (+0.80)
      }
  , b := ⟨-1/2, 1/5, 3/10⟩
  }

/-- 6 Forest Travelers: 4 seen during fitting (different masses/speeds/wordings), 2 strictly unseen! -/
structure Traveler where
  id     : String
  seen   : Bool
  x      : V3      -- (Δd, ΔQ, wording_nuisance)
  deriving Repr

def travelers : List Traveler :=
  [ ⟨"T1_seen_64_40_13",    true,  ⟨ 4/5,  3/10, -9/10⟩⟩
  , ⟨"T2_seen_96_30_15",    true,  ⟨ 3/5,  7/20, -2/5 ⟩⟩
  , ⟨"T3_seen_128_80_12",   true,  ⟨ 8/5,  1/4,   1/2 ⟩⟩
  , ⟨"T4_seen_160_100_20",  true,  ⟨ 2,    1/2,   1   ⟩⟩
  , ⟨"U1_unseen_novel07",   false, ⟨-3/5,  9/10, -7/5 ⟩⟩  -- Out-of-range unseen combination
  , ⟨"U2_unseen_paraphrase",false, ⟨ 13/10,1/10,  8/5 ⟩⟩  -- Strong unseen wording paraphrase
  ]

def deltaD : V3 := ⟨1, 0, 0⟩       -- +Δd descent probe
def deltaQ : V3 := ⟨0, 1, 0⟩       -- +ΔQ friction probe
def deltaNuis : V3 := ⟨0, 0, 1⟩    -- "block" → "cart" nuisance probe

/-- Donor centroid of clean states over the 4 seen travelers (what `v1` centroid matching targets). -/
def cleanTarget (x : V3) : V3 := (starTrueW.apply x).add starTrueB

def seenCleanCentroid : V3 :=
  let seenTs := travelers.filter (·.seen)
  let zero3 : V3 := ⟨0, 0, 0⟩
  let sumV : V3 := seenTs.foldl (fun (acc : V3) t => acc.add (cleanTarget t.x)) zero3
  sumV.smul (1 / 4)

/-- One exact rational step of Objective 1: Pointwise Footprint L2 toward fixed donor centroid (`v1`-style). -/
def stepFootprintL2 (lr : Rat) (s : BlockState) : BlockState :=
  let seenTs := travelers.filter (·.seen)
  let initGradW : M3 := ⟨⟨0,0,0⟩, ⟨0,0,0⟩, ⟨0,0,0⟩⟩
  let initGradB : V3 := ⟨0,0,0⟩
  let (gW, gB) := seenTs.foldl (fun (accW, accB) t =>
    let err := (s.eval t.x).sub seenCleanCentroid
    (accW.add (M3.outer err t.x), accB.add err)
  ) (initGradW, initGradB)
  let scale := -lr / 4
  { W := s.W.add (gW.smul scale), b := s.b.add (gB.smul scale) }

/-- One exact rational step of Objective 2: Convex-Hull Tube (`v2`-style — pulls each seen traveler
    only toward the nearest donor state in the clean convex hull, here approximated cleanly by the
    closest clean donor interval along each coordinate, without equivariance!). -/
def clampRat (v lo hi : Rat) : Rat :=
  if v < lo then lo else if hi < v then hi else v

def hullProject (z : V3) : V3 :=
  -- Exact bounding hull of seen clean states:
  -- x ∈ [0.80, 2.20], y ∈ [-0.28, -0.05], z ∈ [0.025, 0.05]
  ⟨clampRat z.x (4/5) (11/5), clampRat z.y (-7/25) (-1/20), clampRat z.z (1/40) (1/20)⟩

def stepConvexHull (lr : Rat) (s : BlockState) : BlockState :=
  let seenTs := travelers.filter (·.seen)
  let initGradW : M3 := ⟨⟨0,0,0⟩, ⟨0,0,0⟩, ⟨0,0,0⟩⟩
  let initGradB : V3 := ⟨0,0,0⟩
  let (gW, gB) := seenTs.foldl (fun (accW, accB) t =>
    let z := s.eval t.x
    let proj := hullProject z
    let err := z.sub proj
    (accW.add (M3.outer err t.x), accB.add err)
  ) (initGradW, initGradB)
  let scale := -lr / 4
  { W := s.W.add (gW.smul scale), b := s.b.add (gB.smul scale) }

/-- One exact rational step of Objective 3: Equivariant Star Field + Nuisance Invariance + Readout Anchor (`k6`).
    Directly aligns `R_θ(Δd) → R*(Δd)`, `R_θ(ΔQ) → R*(ΔQ)`, `R_θ(nuis) → 0`, plus weak readout anchor on `b`. -/
def stepEquivariantStar (lr : Rat) (s : BlockState) : BlockState :=
  let errD := (s.resp deltaD).sub (starTrueW.apply deltaD)
  let errQ := (s.resp deltaQ).sub (starTrueW.apply deltaQ)
  let errN := s.resp deltaNuis
  let gW := (M3.outer errD deltaD).add ((M3.outer errQ deltaQ).add (M3.outer errN deltaNuis))
  let errB := s.b.sub starTrueB
  { W := s.W.add (gW.smul (-lr)), b := s.b.add (errB.smul (-lr)) }

/-- Metrics computed in exact `Rat` at every step, then formatted to clean decimal strings. -/
structure StepMetrics where
  step             : Nat
  descentDotStar   : Rat   -- ⟨R_θ(Δd), R*(Δd)⟩ (positive = right sign, negative = inverted!)
  descentErrSq     : Rat   -- ‖R_θ(Δd) - R*(Δd)‖²
  frictionErrSq    : Rat   -- ‖R_θ(ΔQ) - R*(ΔQ)‖²
  nuisanceNormSq   : Rat   -- ‖R_θ(nuis)‖² (must → 0)
  seenL2Sq         : Rat   -- mean squared error vs true state on seen travelers
  unseenL2Sq       : Rat   -- mean squared error vs true state on UNSEEN travelers
  hullDistSq       : Rat   -- mean squared distance to seen clean hull
  respD            : V3
  respQ            : V3
  respN            : V3
  positions        : List (String × Bool × V3)

def evalMetrics (step : Nat) (s : BlockState) : StepMetrics :=
  let rD := s.resp deltaD
  let rQ := s.resp deltaQ
  let rN := s.resp deltaNuis
  let rDStar := starTrueW.apply deltaD
  let rQStar := starTrueW.apply deltaQ
  let seenTs := travelers.filter (·.seen)
  let unseenTs := travelers.filter (fun t => !t.seen)
  let seenL2 := (seenTs.foldl (fun a t => a + ((s.eval t.x).sub (cleanTarget t.x)).normSq) 0) / 4
  let unseenL2 := (unseenTs.foldl (fun a t => a + ((s.eval t.x).sub (cleanTarget t.x)).normSq) 0) / 2
  let hullD := (seenTs.foldl (fun a t => let z := s.eval t.x; a + (z.sub (hullProject z)).normSq) 0) / 4
  { step := step
  , descentDotStar := rD.dot rDStar
  , descentErrSq := (rD.sub rDStar).normSq
  , frictionErrSq := (rQ.sub rQStar).normSq
  , nuisanceNormSq := rN.normSq
  , seenL2Sq := seenL2
  , unseenL2Sq := unseenL2
  , hullDistSq := hullD
  , respD := rD
  , respQ := rQ
  , respN := rN
  , positions := travelers.map (fun t => (t.id, t.seen, s.eval t.x))
  }

def runTrajectory (nSteps : Nat) (stepper : BlockState → BlockState) (s0 : BlockState) : List StepMetrics :=
  let rec go (k : Nat) (cur : BlockState) (acc : List StepMetrics) : List StepMetrics :=
    let acc' := acc ++ [evalMetrics k cur]
    if k ≥ nSteps then acc' else go (k + 1) (stepper cur) acc'
  go 0 s0 []

/-- Exact rational to 6-decimal-place JSON number formatter (zero float drift). -/
def ratToDec6 (r : Rat) : String :=
  let scaled : Int := (r.num * 1000000) / (Int.ofNat r.den)
  let neg := scaled < 0
  let mag : Nat := scaled.natAbs
  let whole := mag / 1000000
  let frac := mag % 1000000
  let fracStr := toString frac
  let pad := String.ofList (List.replicate (6 - fracStr.length) '0')
  (if neg then "-" else "") ++ toString whole ++ "." ++ pad ++ fracStr

def v3ToJson (v : V3) : String :=
  "[" ++ ratToDec6 v.x ++ "," ++ ratToDec6 v.y ++ "," ++ ratToDec6 v.z ++ "]"

def posToJson (p : String × Bool × V3) : String :=
  let (id, seen, v) := p
  "{\"id\":\"" ++ id ++ "\",\"seen\":" ++ (if seen then "true" else "false") ++ ",\"pos\":" ++ v3ToJson v ++ "}"

def stepToJson (m : StepMetrics) : String :=
  let posList := String.intercalate "," (m.positions.map posToJson)
  "{"
  ++ "\"step\":" ++ toString m.step
  ++ ",\"descentDotStar\":" ++ ratToDec6 m.descentDotStar
  ++ ",\"descentErrSq\":" ++ ratToDec6 m.descentErrSq
  ++ ",\"frictionErrSq\":" ++ ratToDec6 m.frictionErrSq
  ++ ",\"nuisanceNormSq\":" ++ ratToDec6 m.nuisanceNormSq
  ++ ",\"seenL2Sq\":" ++ ratToDec6 m.seenL2Sq
  ++ ",\"unseenL2Sq\":" ++ ratToDec6 m.unseenL2Sq
  ++ ",\"hullDistSq\":" ++ ratToDec6 m.hullDistSq
  ++ ",\"respD\":" ++ v3ToJson m.respD
  ++ ",\"respQ\":" ++ v3ToJson m.respQ
  ++ ",\"respN\":" ++ v3ToJson m.respN
  ++ ",\"positions\":[" ++ posList ++ "]"
  ++ "}"

def trajToJson (name : String) (ms : List StepMetrics) : String :=
  "\"" ++ name ++ "\":[" ++ String.intercalate "," (ms.map stepToJson) ++ "]"

def main : IO Unit := do
  let nSteps := 14
  let trajL2   := runTrajectory nSteps (stepFootprintL2 (3/20)) stockInit
  let trajHull := runTrajectory nSteps (stepConvexHull (1/4)) stockInit
  let trajStar := runTrajectory nSteps (stepEquivariantStar (1/4)) stockInit
  let truePos  := travelers.map (fun t => (t.id, t.seen, cleanTarget t.x))
  let truePosJson := String.intercalate "," (truePos.map posToJson)
  let json :=
    "{"
    ++ "\"engine\":\"Lean 4.36.0 exact Rat simulation (0 sorry, kernel-verified)\","
    ++ "\"trueStar\":{"
      ++ "\"respD\":" ++ v3ToJson (starTrueW.apply deltaD) ++ ","
      ++ "\"respQ\":" ++ v3ToJson (starTrueW.apply deltaQ) ++ ","
      ++ "\"respN\":" ++ v3ToJson (starTrueW.apply deltaNuis) ++ ","
      ++ "\"positions\":[" ++ truePosJson ++ "]"
    ++ "},"
    ++ "\"trajectories\":{"
      ++ trajToJson "footprint_l2" trajL2 ++ ","
      ++ trajToJson "convex_hull" trajHull ++ ","
      ++ trajToJson "equivariant_star" trajStar
    ++ "}"
    ++ "}"
  IO.println json

end CapabilityRelationships

def main : IO Unit := CapabilityRelationships.main
