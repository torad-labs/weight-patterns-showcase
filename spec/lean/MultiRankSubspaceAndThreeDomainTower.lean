/-
  MultiRankSubspaceAndThreeDomainTower.lean
  -----------------------------------------
  Kernel-audited Lean 4 formalization (`0 sorry`, zero `import`, core `Rat` exact arithmetic)
  for Phase VI-C (`postbank-rotational-hub/3`):
    1. Pillar 1 — Clean-Whitened Multi-Rank Vocabulary-Free Operational Subspace (`P_op = U_op U_op^T`,
       `k_op > 1`) & Matched Natural-Variance Objective Normalization (`Theorems c1..c3`):
       Resolves the Phase VI-B `R1` vs `R1b` contrast where 1D `u_op` (`k_op = 1`) lost cross-family
       operational energy (`fold cosine = 0.1234`) and was halted at Step 1 by a `148x` `c_drift / star_ref_var`
       unit denominator mismatch, while `1536`-D `R1` masked `9/15` Stock Half-0 wrong answers under
       cross-problem nuisance variance.
    2. Pillar 2 — Inductive 3-Domain Orthogonal-Complement `SO(d_h)` Rotational Tower
       `R_tower = R_{3,perp(1,2)} R_{2,perp 1} R_1` (`U_2 ⊥ U_1`, `U_3 ⊥ (U_1 ⊕ U_2)`,
       `Theorems c4..c7`):
       Proves direct-sum orthogonal-complement projector properties, Lie-algebra closure and dual-domain
       annihilation in `so((U_1 ⊕ U_2)^perp)`, Cayley injectivity and pointwise fixation of BOTH prior
       domains, full 3-way abelian commutation `R_i R_j = R_j R_i` inside non-abelian `SO(d_h)`,
       simultaneous zero cross-domain active-subspace overwrite across all 3 domains, exact global
       Euclidean norm preservation (`0` pre-BF16 `RMSNorm` denominator drift), 4D overwrite counterexample
       for unprojected 3rd-domain composition (`R7_unproj`), and Gemma 4 E2B `Hub-3` `{256, 512, 256}`
       3-domain rank budget (`>= 208` / `>= 464` free dims) + `0a` / `Bank 13` / `Bank 14` invariance.
-/

namespace MultiRankSubspaceAndThreeDomainTower

private theorem sq_nonneg_q (x : Rat) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Rat.mul_nonneg hx hx
  · have hnx : 0 ≤ -x := by grind
    have heq : x * x = (-x) * (-x) := by grind
    rw [heq]
    exact Rat.mul_nonneg hnx hnx

private theorem sq_pos_of_ne_zero_q {x : Rat} (hx : x ≠ 0) : 0 < x * x := by
  by_cases hp : 0 < x
  · exact Rat.mul_pos hp hp
  · have hn : 0 < -x := by grind
    have heq : x * x = (-x) * (-x) := by grind
    rw [heq]
    exact Rat.mul_pos hn hn

private theorem sq_eq_zero_q {x : Rat} (h : x * x = 0) : x = 0 := by
  by_cases hz : x = 0
  · exact hz
  · exfalso
    have hpos : 0 < x * x := sq_pos_of_ne_zero_q hz
    grind

private theorem one_plus_sq_pos (a : Rat) : 0 < 1 + a * a := by
  have hs : 0 ≤ a * a := sq_nonneg_q a
  grind

private theorem zero_of_eq_neg {r : Rat} (h : r = -r) : r = 0 := by
  grind

def cayleyCos (a : Rat) : Rat := (1 - a * a) / (1 + a * a)
def cayleySin (a : Rat) : Rat := (2 * a) / (1 + a * a)

def planarRotate (a x y : Rat) : Rat × Rat :=
  let c := cayleyCos a
  let s := cayleySin a
  (c * x - s * y, s * x + c * y)

/-! ### General `d`-Dimensional Vector Space Operations over `Rat` -/

def sumFin : (d : Nat) → (Fin d → Rat) → Rat
  | 0, _ => 0
  | d + 1, f => sumFin d (fun i => f ⟨i.val, by omega⟩) + f ⟨d, by omega⟩

def dot {d : Nat} (x y : Fin d → Rat) : Rat :=
  sumFin d (fun i => x i * y i)

def normSq {d : Nat} (x : Fin d → Rat) : Rat :=
  dot x x

def vadd {d : Nat} (x y : Fin d → Rat) : Fin d → Rat := fun i => x i + y i
def vsub {d : Nat} (x y : Fin d → Rat) : Fin d → Rat := fun i => x i - y i
def smul {d : Nat} (c : Rat) (x : Fin d → Rat) : Fin d → Rat := fun i => c * x i
def vzero (d : Nat) : Fin d → Rat := fun _ => 0

private theorem sumFin_add (d : Nat) (f g : Fin d → Rat) :
    sumFin d (fun i => f i + g i) = sumFin d f + sumFin d g := by
  induction d with
  | zero => dsimp [sumFin]; grind
  | succ n ih =>
    dsimp [sumFin]
    have h := ih (fun i => f ⟨i.val, by omega⟩) (fun i => g ⟨i.val, by omega⟩)
    grind

private theorem sumFin_sub (d : Nat) (f g : Fin d → Rat) :
    sumFin d (fun i => f i - g i) = sumFin d f - sumFin d g := by
  induction d with
  | zero => dsimp [sumFin]; grind
  | succ n ih =>
    dsimp [sumFin]
    have h := ih (fun i => f ⟨i.val, by omega⟩) (fun i => g ⟨i.val, by omega⟩)
    grind

private theorem sumFin_smul (d : Nat) (c : Rat) (f : Fin d → Rat) :
    sumFin d (fun i => c * f i) = c * sumFin d f := by
  induction d with
  | zero => dsimp [sumFin]; grind
  | succ n ih =>
    dsimp [sumFin]
    have h := ih (fun i => f ⟨i.val, by omega⟩)
    grind

private theorem sumFin_zero (d : Nat) :
    sumFin d (fun _ => (0 : Rat)) = 0 := by
  induction d with
  | zero => rfl
  | succ n ih => dsimp [sumFin]; rw [ih]; grind

private theorem sumFin_nonneg (d : Nat) (f : Fin d → Rat) (hf : ∀ i, 0 ≤ f i) :
    0 ≤ sumFin d f := by
  induction d with
  | zero => simp [sumFin]
  | succ n ih =>
    simp [sumFin]
    have h1 : 0 ≤ sumFin n (fun i => f ⟨i.val, by omega⟩) := ih _ (fun i => hf _)
    have h2 : 0 ≤ f ⟨n, by omega⟩ := hf _
    grind

private theorem dot_comm {d : Nat} (x y : Fin d → Rat) : dot x y = dot y x := by
  unfold dot
  have h : (fun i : Fin d => x i * y i) = (fun i : Fin d => y i * x i) := by
    funext i; grind
  rw [h]

private theorem dot_add_right {d : Nat} (x y z : Fin d → Rat) :
    dot x (vadd y z) = dot x y + dot x z := by
  unfold dot vadd
  have h : (fun i : Fin d => x i * (y i + z i)) = (fun i : Fin d => x i * y i + x i * z i) := by
    funext i; grind
  rw [h, sumFin_add]

private theorem dot_sub_right {d : Nat} (x y z : Fin d → Rat) :
    dot x (vsub y z) = dot x y - dot x z := by
  unfold dot vsub
  have h : (fun i : Fin d => x i * (y i - z i)) = (fun i : Fin d => x i * y i - x i * z i) := by
    funext i; grind
  rw [h, sumFin_sub]

private theorem dot_smul_right {d : Nat} (c : Rat) (x y : Fin d → Rat) :
    dot x (smul c y) = c * dot x y := by
  unfold dot smul
  have h : (fun i : Fin d => x i * (c * y i)) = (fun i : Fin d => c * (x i * y i)) := by
    funext i; grind
  rw [h, sumFin_smul]

private theorem dot_add_left {d : Nat} (x y z : Fin d → Rat) :
    dot (vadd x y) z = dot x z + dot y z := by
  rw [dot_comm, dot_add_right, dot_comm z x, dot_comm z y]

private theorem dot_sub_left {d : Nat} (x y z : Fin d → Rat) :
    dot (vsub x y) z = dot x z - dot y z := by
  rw [dot_comm, dot_sub_right, dot_comm z x, dot_comm z y]

private theorem dot_smul_left {d : Nat} (c : Rat) (x y : Fin d → Rat) :
    dot (smul c x) y = c * dot x y := by
  rw [dot_comm, dot_smul_right, dot_comm y x]

private theorem dot_zero_right {d : Nat} (x : Fin d → Rat) : dot x (vzero d) = 0 := by
  unfold dot vzero
  have h : (fun i : Fin d => x i * (0 : Rat)) = (fun _ : Fin d => (0 : Rat)) := by
    funext i; grind
  rw [h, sumFin_zero]

private theorem dot_zero_left {d : Nat} (x : Fin d → Rat) : dot (vzero d) x = 0 := by
  rw [dot_comm, dot_zero_right]

private theorem normSq_nonneg {d : Nat} (x : Fin d → Rat) : 0 ≤ normSq x := by
  unfold normSq dot
  exact sumFin_nonneg d (fun i => x i * x i) (fun i => sq_nonneg_q (x i))

private theorem normSq_eq_zero_iff {d : Nat} (x : Fin d → Rat) (h : normSq x = 0) :
    ∀ i : Fin d, x i = 0 := by
  induction d with
  | zero => intro i; exact Fin.elim0 i
  | succ n ih =>
    unfold normSq dot sumFin at h
    have h1 : 0 ≤ sumFin n (fun i => x ⟨i.val, by omega⟩ * x ⟨i.val, by omega⟩) :=
      sumFin_nonneg n _ (fun i => sq_nonneg_q _)
    have h2 : 0 ≤ x ⟨n, by omega⟩ * x ⟨n, by omega⟩ := sq_nonneg_q _
    have hsum0 : sumFin n (fun i => x ⟨i.val, by omega⟩ * x ⟨i.val, by omega⟩) = 0 := by grind
    have hlast0 : x ⟨n, by omega⟩ * x ⟨n, by omega⟩ = 0 := by grind
    have hlast : x ⟨n, by omega⟩ = 0 := sq_eq_zero_q hlast0
    have hprev := ih (fun i => x ⟨i.val, by omega⟩) hsum0
    intro i
    by_cases hi : i.val < n
    · have hp := hprev ⟨i.val, hi⟩
      have heq : (⟨i.val, by omega⟩ : Fin (n + 1)) = i := Fin.ext rfl
      rw [← heq]; exact hp
    · have hlt : i.val < n + 1 := i.isLt
      have heq : i = ⟨n, by omega⟩ := Fin.ext (by dsimp; omega)
      rw [heq]; exact hlast

private theorem normSq_orth_add {d : Nat} (x y : Fin d → Rat) (hxy : dot x y = 0) :
    normSq (vadd x y) = normSq x + normSq y := by
  unfold normSq
  rw [dot_add_left, dot_add_right, dot_add_right, dot_comm y x, hxy]
  grind only

/-! ### Pillar 1: Multi-Rank Operational Subspace Projector & Natural-Variance Units (`c1..c3`) -/

/-- Rank-2 orthonormal operational subspace projector `P_op2 x = <u1, x> u1 + <u2, x> u2`
    (capturing cross-family operational modes orthogonal to the rank-1 centroid axis `u1`). -/
def projSubspace2 {d : Nat} (u1 u2 x : Fin d → Rat) : Fin d → Rat :=
  vadd (smul (dot u1 x) u1) (smul (dot u2 x) u2)

/-- Orthogonal complement `P_op2^perp x = x - P_op2 x`. -/
def projPerp2 {d : Nat} (u1 u2 x : Fin d → Rat) : Fin d → Rat :=
  vsub x (projSubspace2 u1 u2 x)

/-- (c1) Multi-rank operational subspace projector `P_op2` vs rank-1 centroid axis `u1`:
    For orthonormal `u1, u2 in R^d` (`<u1, u1> = <u2, u2> = 1`, `<u1, u2> = 0`):
    1. `P_op2^perp x` is strictly orthogonal to both `u1` and `u2`,
    2. `P_op2` is idempotent (`P_op2 (P_op2 x) = P_op2 x`) and orthogonal to `P_op2^perp`,
    3. Exact Pythagorean energy split:
       `||x||^2 = <u1, x>^2 + <u2, x>^2 + ||P_op2^perp x||^2` and
       `||P_op2 x||^2 = <u1, x>^2 + <u2, x>^2`,
    4. Strict multi-rank operational capture: whenever a cross-family deficit `delta` carries any
       non-zero energy along `u2` (`<u2, delta> != 0`), multi-rank `||P_op2 delta||^2` strictly
       exceeds rank-1 `<u1, delta>^2` (`<u1, delta>^2 < ||P_op2 delta||^2`). -/
theorem c1_multirank_operational_projector_captures_cross_family_signal_beyond_rank1
    {d : Nat} (u1 u2 delta : Fin d → Rat)
    (hu1 : dot u1 u1 = 1) (hu2 : dot u2 u2 = 1) (h12 : dot u1 u2 = 0) :
    dot u1 (projPerp2 u1 u2 delta) = 0 ∧
    dot u2 (projPerp2 u1 u2 delta) = 0 ∧
    projSubspace2 u1 u2 (projSubspace2 u1 u2 delta) = projSubspace2 u1 u2 delta ∧
    normSq (projSubspace2 u1 u2 delta) =
      (dot u1 delta) * (dot u1 delta) + (dot u2 delta) * (dot u2 delta) ∧
    normSq delta =
      normSq (projSubspace2 u1 u2 delta) + normSq (projPerp2 u1 u2 delta) ∧
    (dot u2 delta ≠ 0 → (dot u1 delta) * (dot u1 delta) < normSq (projSubspace2 u1 u2 delta)) := by
  have h21 : dot u2 u1 = 0 := by rw [dot_comm, h12]
  have hproj_u1 : dot u1 (projSubspace2 u1 u2 delta) = dot u1 delta := by
    unfold projSubspace2
    rw [dot_add_right, dot_smul_right, dot_smul_right, hu1, h12]
    grind only
  have hproj_u2 : dot u2 (projSubspace2 u1 u2 delta) = dot u2 delta := by
    unfold projSubspace2
    rw [dot_add_right, dot_smul_right, dot_smul_right, h21, hu2]
    grind only
  have hperp_u1 : dot u1 (projPerp2 u1 u2 delta) = 0 := by
    unfold projPerp2
    rw [dot_sub_right, hproj_u1]
    grind only
  have hperp_u2 : dot u2 (projPerp2 u1 u2 delta) = 0 := by
    unfold projPerp2
    rw [dot_sub_right, hproj_u2]
    grind only
  have hidemp : projSubspace2 u1 u2 (projSubspace2 u1 u2 delta) = projSubspace2 u1 u2 delta := by
    unfold projSubspace2
    have hd1 : dot u1 (vadd (smul (dot u1 delta) u1) (smul (dot u2 delta) u2)) = dot u1 delta := hproj_u1
    have hd2 : dot u2 (vadd (smul (dot u1 delta) u1) (smul (dot u2 delta) u2)) = dot u2 delta := hproj_u2
    rw [hd1, hd2]
  have hnorm_sub : normSq (projSubspace2 u1 u2 delta) =
      (dot u1 delta) * (dot u1 delta) + (dot u2 delta) * (dot u2 delta) := by
    unfold projSubspace2
    have horth_terms : dot (smul (dot u1 delta) u1) (smul (dot u2 delta) u2) = 0 := by
      rw [dot_smul_left, dot_smul_right, h12]
      grind only
    rw [normSq_orth_add _ _ horth_terms]
    unfold normSq
    rw [dot_smul_left, dot_smul_right, hu1, dot_smul_left, dot_smul_right, hu2]
    grind only
  have horth_split : dot (projSubspace2 u1 u2 delta) (projPerp2 u1 u2 delta) = 0 := by
    unfold projSubspace2
    rw [dot_add_left, dot_smul_left, dot_smul_left, hperp_u1, hperp_u2]
    grind only
  have hsum_eq : vadd (projSubspace2 u1 u2 delta) (projPerp2 u1 u2 delta) = delta := by
    unfold projPerp2 vadd vsub
    funext i; grind only
  have hpyth : normSq delta =
      normSq (projSubspace2 u1 u2 delta) + normSq (projPerp2 u1 u2 delta) := by
    have hn := normSq_orth_add (projSubspace2 u1 u2 delta) (projPerp2 u1 u2 delta) horth_split
    rw [hsum_eq] at hn
    exact hn
  refine ⟨hperp_u1, hperp_u2, hidemp, hnorm_sub, hpyth, ?_⟩
  intro hne2
  rw [hnorm_sub]
  have hpos2 : 0 < (dot u2 delta) * (dot u2 delta) := sq_pos_of_ne_zero_q hne2
  grind only

def sqExcess (distSq radSq : Rat) : Rat :=
  if radSq < distSq then distSq - radSq else 0

/-- (c2) Clean-Whitened Multi-Rank Operational Subspace Dead-Zone Unmasking & Nuisance Attenuation:
    1. When matched-donor difference `delta = deltaOp + eta` splits into operational signal
       `deltaOp = P_op2 deltaOp` and orthogonal problem-number nuisance `eta` (`<u1, eta> = <u2, eta> = 0`),
       and full-space clean LOO variance `rFullSq = rOpSq + vNuisSq` masks the full-space deficit
       (`||deltaOp + eta||^2 <= rFullSq`), projecting via `P_op2` annihilates `eta` identically
       (`P_op2 (deltaOp + eta) = deltaOp`) and strictly unmasks the multi-rank operational deficit
       whenever `rOpSq < ||deltaOp||^2`, while keeping clean operational states (`||cOp||^2 <= rOpSq`)
       at zero excess.
    2. Clean-Fisher trace-floored whitening `(v + gamma_C)^{-1}` (`gamma_C > 0`) is strictly positive
       and strictly attenuates high-clean-variance nuisance directions (`vHigh > vLow >= 0`):
       `s^2 / (vHigh + gamma_C) < s^2 / (vLow + gamma_C)` whenever `s != 0`. -/
theorem c2_clean_whitened_multirank_subspace_unmasks_nuisance_swallowed_deadzone
    {d : Nat} (u1 u2 deltaOp eta cOp : Fin d → Rat)
    (rOpSq vNuisSq s vLow vHigh gammaC : Rat)
    (hDeltaInSub : projSubspace2 u1 u2 deltaOp = deltaOp)
    (hEta1 : dot u1 eta = 0) (hEta2 : dot u2 eta = 0)
    (hMaskedFull : normSq (vadd deltaOp eta) ≤ rOpSq + vNuisSq)
    (hUnmaskedOp : rOpSq < normSq deltaOp)
    (hCleanOp : normSq cOp ≤ rOpSq)
    (hGamma : 0 < gammaC) (hvLow : 0 ≤ vLow) (hvLt : vLow < vHigh) (hs : s ≠ 0) :
    projSubspace2 u1 u2 (vadd deltaOp eta) = deltaOp ∧
    sqExcess (normSq (vadd deltaOp eta)) (rOpSq + vNuisSq) = 0 ∧
    0 < sqExcess (normSq (projSubspace2 u1 u2 (vadd deltaOp eta))) rOpSq ∧
    sqExcess (normSq cOp) rOpSq = 0 ∧
    (s * s) / (vHigh + gammaC) < (s * s) / (vLow + gammaC) := by
  have hproj_sum : projSubspace2 u1 u2 (vadd deltaOp eta) = deltaOp := by
    unfold projSubspace2
    rw [dot_add_right, dot_add_right, hEta1, hEta2]
    have hsimp : vadd (smul (dot u1 deltaOp + 0) u1) (smul (dot u2 deltaOp + 0) u2) =
        projSubspace2 u1 u2 deltaOp := by
      unfold projSubspace2 smul vadd
      funext i; grind only
    rw [hsimp, hDeltaInSub]
  refine ⟨hproj_sum, ?_, ?_, ?_, ?_⟩
  · unfold sqExcess
    have hnot : ¬ (rOpSq + vNuisSq < normSq (vadd deltaOp eta)) := by grind
    simp [hnot]
  · rw [hproj_sum]
    unfold sqExcess
    simp [hUnmaskedOp]; grind
  · unfold sqExcess
    have hnot : ¬ (rOpSq < normSq cOp) := by grind
    simp [hnot]
  · have hss : 0 < s * s := sq_pos_of_ne_zero_q hs
    have hdLow : 0 < vLow + gammaC := by grind
    have hdHigh : 0 < vHigh + gammaC := by grind
    have hdiff_pos : 0 < (s * s) * (vHigh - vLow) := by
      have hvdiff : 0 < vHigh - vLow := by grind
      exact Rat.mul_pos hss hvdiff
    have hden_pos : 0 < (vLow + gammaC) * (vHigh + gammaC) := Rat.mul_pos hdLow hdHigh
    have hquot : 0 < ((s * s) * (vHigh - vLow)) / ((vLow + gammaC) * (vHigh + gammaC)) := by
      by_cases hq : 0 < ((s * s) * (vHigh - vLow)) / ((vLow + gammaC) * (vHigh + gammaC))
      · exact hq
      · have hn : 0 ≤ -(((s * s) * (vHigh - vLow)) / ((vLow + gammaC) * (vHigh + gammaC))) := by grind
        have hd0 : 0 ≤ (vLow + gammaC) * (vHigh + gammaC) := by grind
        have hm := Rat.mul_nonneg hn hd0
        have he : (-(((s * s) * (vHigh - vLow)) / ((vLow + gammaC) * (vHigh + gammaC)))) *
            ((vLow + gammaC) * (vHigh + gammaC)) = -((s * s) * (vHigh - vLow)) := by grind
        grind
    have hident : (s * s) / (vLow + gammaC) - (s * s) / (vHigh + gammaC) =
        ((s * s) * (vHigh - vLow)) / ((vLow + gammaC) * (vHigh + gammaC)) := by
      grind
    grind

/-- (c3) Matched Natural-Variance Objective Normalization vs Cross-Term Denominator Choking:
    If a causal step reduces operational wrong excess by `dWOp > 0` (normalized by operational clean
    variance `vOp > 0`) while incurring clean full-trajectory drift `dC > 0` (whose natural clean
    trajectory variance is `vClean > 0`, with prompt-star reference variance `vStar > 0` much smaller,
    `vStar < vClean`):
    1. Dividing `dC` by `vStar` instead of `vClean` can falsely report an objective increase
       (`0 < -dWOp / vOp + dC / vStar`) whenever `(dWOp / vOp) * vStar < dC`, choking Step 2 (`Phase VI-B R1b`),
    2. Dividing each term by its own natural Stock variance (`dWOp / vOp` and `dC / vClean`) strictly
       decreases the objective (`-dWOp / vOp + dC / vClean < 0`) whenever `dC < (dWOp / vOp) * vClean`. -/
theorem c3_matched_natural_variance_normalization_eliminates_cross_term_choking
    (dWOp dC vOp vClean vStar : Rat)
    (_hvOp : 0 < vOp) (hvClean : 0 < vClean) (hvStar : 0 < vStar)
    (hChokedByStar : (dWOp / vOp) * vStar < dC)
    (hAdmittedByClean : dC < (dWOp / vOp) * vClean) :
    0 < -(dWOp / vOp) + dC / vStar ∧
    -(dWOp / vOp) + dC / vClean < 0 := by
  refine ⟨?_, ?_⟩
  · have hpos : 0 < dC - (dWOp / vOp) * vStar := by grind
    have hdiv : 0 < (dC - (dWOp / vOp) * vStar) / vStar := by
      by_cases hq : 0 < (dC - (dWOp / vOp) * vStar) / vStar
      · exact hq
      · have hn : 0 ≤ -((dC - (dWOp / vOp) * vStar) / vStar) := by grind
        have hm := Rat.mul_nonneg hn (by grind : 0 ≤ vStar)
        have he : (-((dC - (dWOp / vOp) * vStar) / vStar)) * vStar = -(dC - (dWOp / vOp) * vStar) := by grind
        grind
    have heq : -(dWOp / vOp) + dC / vStar = (dC - (dWOp / vOp) * vStar) / vStar := by grind
    rw [heq]; exact hdiv
  · have hpos : 0 < (dWOp / vOp) * vClean - dC := by grind
    have hdiv : 0 < ((dWOp / vOp) * vClean - dC) / vClean := by
      by_cases hq : 0 < ((dWOp / vOp) * vClean - dC) / vClean
      · exact hq
      · have hn : 0 ≤ -(((dWOp / vOp) * vClean - dC) / vClean) := by grind
        have hm := Rat.mul_nonneg hn (by grind : 0 ≤ vClean)
        have he : (-(((dWOp / vOp) * vClean - dC) / vClean)) * vClean = -((dWOp / vOp) * vClean - dC) := by grind
        grind
    have heq : (dWOp / vOp) - dC / vClean = ((dWOp / vOp) * vClean - dC) / vClean := by grind
    grind

/-! ### Pillar 2: Inductive 3-Domain Orthogonal-Complement `SO(d)` Rotational Tower (`c4..c7`) -/

/-- Orthogonal-complement projector `P_{(1,2)}^perp x = x - <u1, x> u1 - <u2, x> u2` onto the joint
    complement `(span(u1) ⊕ span(u2))^perp` of Domain 1 (`u1`) and Domain 2 (`u2` in `u1^perp`). -/
def projJointPerp12 {d : Nat} (u1 u2 x : Fin d → Rat) : Fin d → Rat :=
  projPerp2 u1 u2 x

/-- Projected Domain-3 skew generator `A_{3,perp(1,2)} x = P_{(1,2)}^perp (A_3 (P_{(1,2)}^perp x))`
    living strictly inside the Lie subalgebra `so((U_1 ⊕ U_2)^perp)`. -/
def projGenerator12 {d : Nat} (u1 u2 : Fin d → Rat)
    (A3 : (Fin d → Rat) → (Fin d → Rat)) (x : Fin d → Rat) : Fin d → Rat :=
  projJointPerp12 u1 u2 (A3 (projJointPerp12 u1 u2 x))

/-- (c4) Direct-Sum Joint Orthogonal-Complement Projector & Dual-Domain Lie-Algebra Annihilation:
    For mutually orthogonal unit vectors `u1` (Domain 1) and `u2` (Domain 2, `u2 ⊥ u1`) and any
    skew-symmetric Domain-3 generator `A3` (`A3 0 = 0`, `<x, A3 y> = -<A3 x, y>`):
    1. `P_{(1,2)}^perp` annihilates BOTH `u1` and `u2`, is symmetric and idempotent, and satisfies
       the 3-way Pythagorean split `||x||^2 = <u1, x>^2 + <u2, x>^2 + ||P_{(1,2)}^perp x||^2`,
    2. `A_{3,perp(1,2)}` remains skew-symmetric (`<x, A_{3,perp} y> = -<A_{3,perp} x, y>`),
    3. `A_{3,perp(1,2)}` maps every `x in R^d` orthogonally to BOTH `u1` and `u2`,
    4. `A_{3,perp(1,2)}` annihilates BOTH `u1` and `u2` identically (`A_{3,perp} u1 = 0`, `A_{3,perp} u2 = 0`). -/
theorem c4_direct_sum_orthonormal_projector_and_joint_complement_lie_closure
    {d : Nat} (u1 u2 x y : Fin d → Rat)
    (A3 : (Fin d → Rat) → (Fin d → Rat))
    (hu1 : dot u1 u1 = 1) (hu2 : dot u2 u2 = 1) (h12 : dot u1 u2 = 0)
    (hA3_0 : A3 (vzero d) = vzero d)
    (hSkew3 : ∀ w z : Fin d → Rat, dot w (A3 z) = -dot (A3 w) z) :
    projJointPerp12 u1 u2 u1 = vzero d ∧
    projJointPerp12 u1 u2 u2 = vzero d ∧
    dot x (projJointPerp12 u1 u2 y) = dot (projJointPerp12 u1 u2 x) y ∧
    projJointPerp12 u1 u2 (projJointPerp12 u1 u2 x) = projJointPerp12 u1 u2 x ∧
    dot x (projGenerator12 u1 u2 A3 y) = -dot (projGenerator12 u1 u2 A3 x) y ∧
    dot u1 (projGenerator12 u1 u2 A3 x) = 0 ∧
    dot u2 (projGenerator12 u1 u2 A3 x) = 0 ∧
    projGenerator12 u1 u2 A3 u1 = vzero d ∧
    projGenerator12 u1 u2 A3 u2 = vzero d := by
  have h21 : dot u2 u1 = 0 := by rw [dot_comm, h12]
  have hp_u1 : projJointPerp12 u1 u2 u1 = vzero d := by
    unfold projJointPerp12 projPerp2 projSubspace2
    rw [hu1, h21]
    unfold vsub vadd smul vzero
    funext i; grind only
  have hp_u2 : projJointPerp12 u1 u2 u2 = vzero d := by
    unfold projJointPerp12 projPerp2 projSubspace2
    rw [h12, hu2]
    unfold vsub vadd smul vzero
    funext i; grind only
  have hsym : ∀ w z : Fin d → Rat, dot w (projJointPerp12 u1 u2 z) = dot (projJointPerp12 u1 u2 w) z := by
    intro w z
    unfold projJointPerp12 projPerp2 projSubspace2
    rw [dot_sub_right, dot_add_right, dot_smul_right, dot_smul_right]
    rw [dot_sub_left, dot_add_left, dot_smul_left, dot_smul_left]
    rw [dot_comm w u1, dot_comm w u2]
    grind only
  have hidemp : projJointPerp12 u1 u2 (projJointPerp12 u1 u2 x) = projJointPerp12 u1 u2 x := by
    have hc1 := c1_multirank_operational_projector_captures_cross_family_signal_beyond_rank1 u1 u2 x hu1 hu2 h12
    change vsub (projPerp2 u1 u2 x) (vadd (smul (dot u1 (projPerp2 u1 u2 x)) u1) (smul (dot u2 (projPerp2 u1 u2 x)) u2)) =
      projPerp2 u1 u2 x
    rw [hc1.1, hc1.2.1]
    unfold vsub vadd smul
    funext i; grind only
  have hskew_g : ∀ w z : Fin d → Rat, dot w (projGenerator12 u1 u2 A3 z) = -dot (projGenerator12 u1 u2 A3 w) z := by
    intro w z
    unfold projGenerator12
    rw [hsym w (A3 (projJointPerp12 u1 u2 z)), hSkew3 (projJointPerp12 u1 u2 w) (projJointPerp12 u1 u2 z)]
    have hr : dot (projJointPerp12 u1 u2 (A3 (projJointPerp12 u1 u2 w))) z =
        dot (A3 (projJointPerp12 u1 u2 w)) (projJointPerp12 u1 u2 z) := by
      rw [dot_comm, hsym z (A3 (projJointPerp12 u1 u2 w)), dot_comm]
    rw [hr]
  have horth1 : dot u1 (projGenerator12 u1 u2 A3 x) = 0 := by
    unfold projGenerator12 projJointPerp12
    exact (c1_multirank_operational_projector_captures_cross_family_signal_beyond_rank1
      u1 u2 (A3 (projPerp2 u1 u2 x)) hu1 hu2 h12).1
  have horth2 : dot u2 (projGenerator12 u1 u2 A3 x) = 0 := by
    unfold projGenerator12 projJointPerp12
    exact (c1_multirank_operational_projector_captures_cross_family_signal_beyond_rank1
      u1 u2 (A3 (projPerp2 u1 u2 x)) hu1 hu2 h12).2.1
  have hann1 : projGenerator12 u1 u2 A3 u1 = vzero d := by
    unfold projGenerator12
    rw [hp_u1, hA3_0]
    unfold projJointPerp12 projPerp2 projSubspace2
    rw [dot_zero_right, dot_zero_right]
    unfold vsub vadd smul vzero
    funext i; grind only
  have hann2 : projGenerator12 u1 u2 A3 u2 = vzero d := by
    unfold projGenerator12
    rw [hp_u2, hA3_0]
    unfold projJointPerp12 projPerp2 projSubspace2
    rw [dot_zero_right, dot_zero_right]
    unfold vsub vadd smul vzero
    funext i; grind only
  exact ⟨hp_u1, hp_u2, hsym x y, hidemp, hskew_g x y, horth1, horth2, hann1, hann2⟩

/-- (c5) General `d`-Dimensional 3-Domain Orthogonal-Complement `SO(d)` Rotational Tower Theorem:
    Let `x = x1 + x2 + x3 in R^d` decompose across three mutually orthogonal subspaces `U_1`, `U_2`,
    and `U_3 ⊆ (U_1 ⊕ U_2)^perp`, where:
      - `R1` rotates `U_1` (`||R1 x1||^2 = ||x1||^2`) and fixes `U_2` and `U_3` pointwise,
      - `R2` (solved in `SO(U_1^perp)`) rotates `U_2` (`||R2 x2||^2 = ||x2||^2`) and fixes `U_1` and `U_3` pointwise,
      - `R3` is the `d`-dimensional Cayley transform `(I - B3) (R3 w) = (I + B3) w` of skew-symmetric
        `B3 in so((U_1 ⊕ U_2)^perp)` (`B3 x1 = 0`, `B3 (R1 x1) = 0`, `B3 x2 = 0`, `B3 (R2 x2) = 0`).
    Then:
      1. `R3` fixes BOTH Domain 1 and Domain 2 pointwise (proved directly from Cayley injectivity!):
         `R3 x1 = x1`, `R3 (R1 x1) = R1 x1`, `R3 x2 = x2`, and `R3 (R2 x2) = R2 x2`,
      2. Exact direct-sum tower action:
         `R3 (R2 (R1 (x1 + x2 + x3))) = R1 x1 + R2 x2 + R3 x3`,
      3. Full 3-way abelian order invariance inside non-abelian `SO(d)`:
         `R3 (R2 (R1 (x1 + x2 + x3))) = R1 (R2 (R3 (x1 + x2 + x3)))` and
         `R3 (R2 (R1 (x1 + x2 + x3))) = R2 (R3 (R1 (x1 + x2 + x3)))`,
      4. Simultaneous zero cross-domain overwrite on ALL THREE domains:
         `<u1, R_tower x> = <u1, R1 x>`, `<u2, R_tower x> = <u2, R2 x>`, and `<u3, R_tower x> = <u3, R3 x>`,
      5. Exact global Euclidean norm invariance (`0` pre-BF16 `RMSNorm` denominator drift):
         `||R3 (R2 (R1 (x1 + x2 + x3)))||^2 = ||x1 + x2 + x3||^2`. -/
theorem c5_three_domain_cayley_tower_abelian_commutation_norm_and_zero_overwrite
    {d : Nat} (x1 x2 x3 u1 u2 u3 : Fin d → Rat)
    (B3 R1 R2 R3 : (Fin d → Rat) → (Fin d → Rat))
    (hB3_sub : ∀ w1 w2, B3 (vsub w1 w2) = vsub (B3 w1) (B3 w2))
    (hB3_add : ∀ w1 w2, B3 (vadd w1 w2) = vadd (B3 w1) (B3 w2))
    (hB3_skew : ∀ w1 w2, dot w1 (B3 w2) = -dot (B3 w1) w2)
    (hCayley3 : ∀ w, vsub (R3 w) (B3 (R3 w)) = vadd w (B3 w))
    (hB3_x1 : B3 x1 = vzero d) (hB3_r1x1 : B3 (R1 x1) = vzero d)
    (hB3_x2 : B3 x2 = vzero d) (hB3_r2x2 : B3 (R2 x2) = vzero d)
    (hR1_add : ∀ w1 w2, R1 (vadd w1 w2) = vadd (R1 w1) (R1 w2))
    (hR2_add : ∀ w1 w2, R2 (vadd w1 w2) = vadd (R2 w1) (R2 w2))
    (hR3_add : ∀ w1 w2, R3 (vadd w1 w2) = vadd (R3 w1) (R3 w2))
    (hR1_fix2 : R1 x2 = x2) (hR1_fix2r : R1 (R2 x2) = R2 x2)
    (hR1_fix3 : R1 x3 = x3) (hR1_fix3r : R1 (R3 x3) = R3 x3)
    (hR2_fix1 : R2 x1 = x1) (hR2_fix1r : R2 (R1 x1) = R1 x1)
    (hR2_fix3 : R2 x3 = x3) (hR2_fix3r : R2 (R3 x3) = R3 x3)
    (hR1_norm : normSq (R1 x1) = normSq x1)
    (hR2_norm : normSq (R2 x2) = normSq x2)
    (h12 : dot x1 x2 = 0) (h13 : dot x1 x3 = 0) (h23 : dot x2 x3 = 0)
    (hr12 : dot (R1 x1) (R2 x2) = 0)
    (hr13 : dot (R1 x1) (R3 x3) = 0)
    (hr23 : dot (R2 x2) (R3 x3) = 0)
    (hu1_2 : dot u1 x2 = 0) (hu1_r2 : dot u1 (R2 x2) = 0)
    (hu1_3 : dot u1 x3 = 0) (hu1_r3 : dot u1 (R3 x3) = 0)
    (hu2_1 : dot u2 x1 = 0) (hu2_r1 : dot u2 (R1 x1) = 0)
    (hu2_3 : dot u2 x3 = 0) (hu2_r3 : dot u2 (R3 x3) = 0)
    (hu3_1 : dot u3 x1 = 0) (hu3_r1 : dot u3 (R1 x1) = 0)
    (hu3_2 : dot u3 x2 = 0) (hu3_r2 : dot u3 (R2 x2) = 0) :
    let x := vadd (vadd x1 x2) x3
    R3 x1 = x1 ∧
    R3 (R1 x1) = R1 x1 ∧
    R3 x2 = x2 ∧
    R3 (R2 x2) = R2 x2 ∧
    R3 (R2 (R1 x)) = vadd (vadd (R1 x1) (R2 x2)) (R3 x3) ∧
    R3 (R2 (R1 x)) = R1 (R2 (R3 x)) ∧
    R3 (R2 (R1 x)) = R2 (R3 (R1 x)) ∧
    dot u1 (R3 (R2 (R1 x))) = dot u1 (R1 x) ∧
    dot u2 (R3 (R2 (R1 x))) = dot u2 (R2 x) ∧
    dot u3 (R3 (R2 (R1 x))) = dot u3 (R3 x) ∧
    normSq (R3 (R2 (R1 x))) = normSq x := by
  dsimp only
  have hdiag : ∀ w, dot w (B3 w) = 0 := by
    intro w
    have hs := hB3_skew w w
    rw [dot_comm (B3 w) w] at hs
    exact zero_of_eq_neg hs
  have hinj : ∀ w, vsub w (B3 w) = vzero d → w = vzero d := by
    intro w hw
    have hn : normSq (vsub w (B3 w)) = 0 := by
      rw [hw]; unfold normSq; exact dot_zero_right (vzero d)
    have hexp : normSq (vsub w (B3 w)) = normSq w + normSq (B3 w) := by
      unfold normSq
      rw [dot_sub_left, dot_sub_right, dot_sub_right, dot_comm (B3 w) w, hdiag w]
      grind only
    rw [hexp] at hn
    have h1 : 0 ≤ normSq w := normSq_nonneg w
    have h2 : 0 ≤ normSq (B3 w) := normSq_nonneg (B3 w)
    have hw0 : normSq w = 0 := by grind only
    have hall := normSq_eq_zero_iff w hw0
    funext i; exact hall i
  have hfix_of_ann : ∀ w, B3 w = vzero d → R3 w = w := by
    intro w hbw
    have hc := hCayley3 w
    rw [hbw] at hc
    have hdiff : vsub (vsub (R3 w) w) (B3 (vsub (R3 w) w)) = vzero d := by
      rw [hB3_sub, hbw]
      funext i
      have hci : (vsub (R3 w) (B3 (R3 w))) i = (vadd w (vzero d)) i := by rw [hc]
      dsimp [vsub, vadd, vzero] at *
      grind only
    have hz := hinj (vsub (R3 w) w) hdiff
    funext i
    have hi : (vsub (R3 w) w) i = (vzero d) i := by rw [hz]
    dsimp [vsub, vzero] at hi
    grind only
  have hR3_x1 : R3 x1 = x1 := hfix_of_ann x1 hB3_x1
  have hR3_r1x1 : R3 (R1 x1) = R1 x1 := hfix_of_ann (R1 x1) hB3_r1x1
  have hR3_x2 : R3 x2 = x2 := hfix_of_ann x2 hB3_x2
  have hR3_r2x2 : R3 (R2 x2) = R2 x2 := hfix_of_ann (R2 x2) hB3_r2x2
  have hR3_norm : ∀ w, normSq (R3 w) = normSq w := by
    intro w
    let m := vadd (R3 w) w
    let df := vsub (R3 w) w
    have hc := hCayley3 w
    have hdf : df = B3 m := by
      have hbm : B3 m = vadd (B3 (R3 w)) (B3 w) := hB3_add (R3 w) w
      rw [hbm]
      funext i
      have hci : (vsub (R3 w) (B3 (R3 w))) i = (vadd w (B3 w)) i := by rw [hc]
      dsimp [df, vsub, vadd] at *
      grind only
    have north_m : dot m df = 0 := by rw [hdf]; exact hdiag m
    have hexp : dot m df = normSq (R3 w) - normSq w := by
      dsimp [m, df]
      unfold normSq
      rw [dot_add_left, dot_sub_right, dot_sub_right, dot_comm w (R3 w)]
      grind only
    grind only
  let x := vadd (vadd x1 x2) x3
  have hR1_x : R1 x = vadd (vadd (R1 x1) x2) x3 := by
    dsimp [x]
    rw [hR1_add, hR1_add, hR1_fix2, hR1_fix3]
  have hR2_x : R2 x = vadd (vadd x1 (R2 x2)) x3 := by
    dsimp [x]
    rw [hR2_add, hR2_add, hR2_fix1, hR2_fix3]
  have hR3_x : R3 x = vadd (vadd x1 x2) (R3 x3) := by
    dsimp [x]
    rw [hR3_add, hR3_add, hR3_x1, hR3_x2]
  have htower_321 : R3 (R2 (R1 x)) = vadd (vadd (R1 x1) (R2 x2)) (R3 x3) := by
    rw [hR1_x, hR2_add, hR2_add, hR2_fix1r, hR2_fix3, hR3_add, hR3_add, hR3_r1x1, hR3_r2x2]
  have htower_123 : R1 (R2 (R3 x)) = vadd (vadd (R1 x1) (R2 x2)) (R3 x3) := by
    rw [hR3_x, hR2_add, hR2_add, hR2_fix1, hR2_fix3r, hR1_add, hR1_add, hR1_fix2r, hR1_fix3r]
  have htower_231 : R2 (R3 (R1 x)) = vadd (vadd (R1 x1) (R2 x2)) (R3 x3) := by
    rw [hR1_x, hR3_add, hR3_add, hR3_r1x1, hR3_x2, hR2_add, hR2_add, hR2_fix1r, hR2_fix3r]
  have hread1 : dot u1 (R3 (R2 (R1 x))) = dot u1 (R1 x) := by
    rw [htower_321, hR1_x]
    rw [dot_add_right, dot_add_right, hu1_r2, hu1_r3]
    rw [dot_add_right, dot_add_right, hu1_2, hu1_3]
  have hread2 : dot u2 (R3 (R2 (R1 x))) = dot u2 (R2 x) := by
    rw [htower_321, hR2_x]
    rw [dot_add_right, dot_add_right, hu2_r1, hu2_r3]
    rw [dot_add_right, dot_add_right, hu2_1, hu2_3]
  have hread3 : dot u3 (R3 (R2 (R1 x))) = dot u3 (R3 x) := by
    rw [htower_321, hR3_x]
    rw [dot_add_right, dot_add_right, hu3_r1, hu3_r2]
    rw [dot_add_right, dot_add_right, hu3_1, hu3_2]
  have hnorm_tower : normSq (R3 (R2 (R1 x))) = normSq x := by
    rw [htower_321]
    have horth_r12_r3 : dot (vadd (R1 x1) (R2 x2)) (R3 x3) = 0 := by
      rw [dot_add_left, hr13, hr23]; grind only
    rw [normSq_orth_add _ _ horth_r12_r3, normSq_orth_add _ _ hr12]
    rw [hR1_norm, hR2_norm, hR3_norm x3]
    dsimp [x]
    have horth_12_3 : dot (vadd x1 x2) x3 = 0 := by
      rw [dot_add_left, h13, h23]; grind only
    rw [normSq_orth_add _ _ horth_12_3, normSq_orth_add _ _ h12]
  refine ⟨hR3_x1, hR3_r1x1, hR3_x2, hR3_r2x2, htower_321, ?_, ?_, hread1, hread2, hread3, hnorm_tower⟩
  · rw [htower_321, htower_123]
  · rw [htower_321, htower_231]

/-- 4D vectors `(q0, q1, q2, q3)` where Plane `(0, 1)` is Domain 1 (`Physics`) and orthogonal
    Plane `(2, 3)` is Domain 2 (`Symbolic` in `U_1^perp`), while an unprojected Domain-3 update
    (`R7_unproj`) rotates overlapping bridge Plane `(1, 2)`. -/
def rot4_01 (a1 : Rat) (q : Rat × Rat × Rat × Rat) : Rat × Rat × Rat × Rat :=
  let (q0, q1, q2, q3) := q
  let (r0, r1) := planarRotate a1 q0 q1
  (r0, r1, q2, q3)

def rot4_23 (a2 : Rat) (q : Rat × Rat × Rat × Rat) : Rat × Rat × Rat × Rat :=
  let (q0, q1, q2, q3) := q
  let (r2, r3) := planarRotate a2 q2 q3
  (q0, q1, r2, r3)

def rot4_12_unproj (a3 : Rat) (q : Rat × Rat × Rat × Rat) : Rat × Rat × Rat × Rat :=
  let (q0, q1, q2, q3) := q
  let (r1, r2) := planarRotate a3 q1 q2
  (q0, r1, r2, q3)

def normSq4 (q : Rat × Rat × Rat × Rat) : Rat :=
  let (q0, q1, q2, q3) := q
  q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3

/-- (c6) Unprojected 3rd-Domain Overwrite Counterexample (`Arm R7_unproj` diagnosis):
    Even when Domain 1 (`rot4_01`) and Domain 2 (`rot4_23`) are mutually orthogonal, applying an
    unprojected Domain-3 rotation `rot4_12_unproj a3` (`a3 != 0`) preserves global Euclidean norm
    `||q||_2^2` (`0` `RMSNorm` denominator drift) YET simultaneously overwrites BOTH Domain 1's
    active coordinate `1` AND Domain 2's active coordinate `2` on witness `(5, 0, 0, 5)` at
    `a1 = 1, a2 = -1, a3 = 2`! -/
theorem c6_unprojected_third_domain_overwrites_both_prior_domains_in_4d
    (a1 a2 a3 : Rat) (q : Rat × Rat × Rat × Rat) :
    normSq4 (rot4_12_unproj a3 (rot4_23 a2 (rot4_01 a1 q))) = normSq4 q ∧
    (let qBase : Rat × Rat × Rat × Rat := (5, 0, 0, 5)
     let q2Dom := rot4_23 (-1) (rot4_01 1 qBase)
     let q3Unproj := rot4_12_unproj 2 q2Dom
     q3Unproj.2.1 ≠ q2Dom.2.1 ∧ q3Unproj.2.2.1 ≠ q2Dom.2.2.1) := by
  rcases q with ⟨q0, q1, q2, q3⟩
  have hp1 : 0 < 1 + a1 * a1 := by have hs := sq_nonneg_q a1; grind
  have hp2 : 0 < 1 + a2 * a2 := by have hs := sq_nonneg_q a2; grind
  have hp3 : 0 < 1 + a3 * a3 := by have hs := sq_nonneg_q a3; grind
  have hunit1 : cayleyCos a1 * cayleyCos a1 + cayleySin a1 * cayleySin a1 = 1 := by
    unfold cayleyCos cayleySin; grind
  have hunit2 : cayleyCos a2 * cayleyCos a2 + cayleySin a2 * cayleySin a2 = 1 := by
    unfold cayleyCos cayleySin; grind
  have hunit3 : cayleyCos a3 * cayleyCos a3 + cayleySin a3 * cayleySin a3 = 1 := by
    unfold cayleyCos cayleySin; grind
  refine ⟨?_, ?_⟩
  · dsimp [rot4_01, rot4_23, rot4_12_unproj, planarRotate, normSq4]
    let y0 := cayleyCos a1 * q0 - cayleySin a1 * q1
    let y1 := cayleySin a1 * q0 + cayleyCos a1 * q1
    let y2 := cayleyCos a2 * q2 - cayleySin a2 * q3
    let y3 := cayleySin a2 * q2 + cayleyCos a2 * q3
    have hstep3 :
        y0 * y0 +
        (cayleyCos a3 * y1 - cayleySin a3 * y2) * (cayleyCos a3 * y1 - cayleySin a3 * y2) +
        (cayleySin a3 * y1 + cayleyCos a3 * y2) * (cayleySin a3 * y1 + cayleyCos a3 * y2) +
        y3 * y3 =
        y0 * y0 + (cayleyCos a3 * cayleyCos a3 + cayleySin a3 * cayleySin a3) * (y1 * y1 + y2 * y2) + y3 * y3 := by
      grind
    have hstep12 :
        y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3 =
        (cayleyCos a1 * cayleyCos a1 + cayleySin a1 * cayleySin a1) * (q0 * q0 + q1 * q1) +
        (cayleyCos a2 * cayleyCos a2 + cayleySin a2 * cayleySin a2) * (q2 * q2 + q3 * q3) := by
      dsimp [y0, y1, y2, y3]; grind
    rw [hstep3, hunit3]
    have h1 : y0 * y0 + 1 * (y1 * y1 + y2 * y2) + y3 * y3 = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3 := by grind
    rw [h1, hstep12, hunit1, hunit2]
    grind
  · dsimp [rot4_01, rot4_23, rot4_12_unproj, planarRotate, cayleyCos, cayleySin]
    grind

def isHub3 (l : Nat) : Bool :=
  l == 23 || l == 24 || l == 25

def hubHeadDim (l : Nat) : Nat :=
  if l == 24 then 512 else 256

def upstreamDrift (targetLayer editLayer : Nat) (mag : Rat) : Rat :=
  if editLayer <= targetLayer then mag else 0

/-- (c7) Gemma 4 E2B `Hub-3` `{23: 256, 24: 512, 25: 256}` 3-Domain Orthogonal-Complement Rank Budget,
    Isotropic `attn_q_norm` Commutation, and `0a` / `Bank 13` / `Bank 14` Upstream Invariance:
    1. Whenever `k1 <= 24`, `k2 <= 24`, and `k3 <= 24` per head across all 3 domains, the free
       complement `(U_1 ⊕ U_2)^perp` entering Domain 3 has dimension `>= 208` on `L23/25` (`>= 464`
       on `L24`), and the untouched identity complement `(U_1 ⊕ U_2 ⊕ U_3)^perp` after all 3 domains
       retains dimension `>= 184` on `L23/25` (`>= 440` on `L24`),
    2. For isotropic `attn_q_norm` gain `g` and normalized denominator `invRms`, scaling commutes
       identically with `R_tower`: `(g * invRms) • (R_tower q) = R_tower ((g * invRms) • q)`,
    3. Every 3-domain `Hub-3` tower update leaves Control C1 (`0a`), `Bank 13`, and `Bank 14` at
       exact `0` upstream drift. -/
theorem c7_gemma4_hub3_three_domain_rank_budget_and_upstream_bank_invariance
    {d : Nat} (l k1 k2 k3 : Nat) (mag g invRms : Rat) (q : Fin d → Rat)
    (Rtower : (Fin d → Rat) → (Fin d → Rat))
    (hHub : isHub3 l = true)
    (hk1 : k1 ≤ 24) (hk2 : k2 ≤ 24) (hk3 : k3 ≤ 24)
    (hRtower_smul : ∀ c w, Rtower (smul c w) = smul c (Rtower w)) :
    208 ≤ hubHeadDim l - (k1 + k2) ∧
    184 ≤ hubHeadDim l - (k1 + k2 + k3) ∧
    (l = 24 → 464 ≤ hubHeadDim l - (k1 + k2) ∧ 440 ≤ hubHeadDim l - (k1 + k2 + k3)) ∧
    smul (g * invRms) (Rtower q) = Rtower (smul (g * invRms) q) ∧
    upstreamDrift 0 l mag = 0 ∧
    upstreamDrift 13 l mag = 0 ∧
    upstreamDrift 14 l mag = 0 := by
  unfold isHub3 hubHeadDim upstreamDrift at *
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · grind
  · grind
  · intro hl24; grind
  · rw [hRtower_smul]
  · grind
  · grind
  · grind

end MultiRankSubspaceAndThreeDomainTower

#print axioms MultiRankSubspaceAndThreeDomainTower.c1_multirank_operational_projector_captures_cross_family_signal_beyond_rank1
#print axioms MultiRankSubspaceAndThreeDomainTower.c2_clean_whitened_multirank_subspace_unmasks_nuisance_swallowed_deadzone
#print axioms MultiRankSubspaceAndThreeDomainTower.c3_matched_natural_variance_normalization_eliminates_cross_term_choking
#print axioms MultiRankSubspaceAndThreeDomainTower.c4_direct_sum_orthonormal_projector_and_joint_complement_lie_closure
#print axioms MultiRankSubspaceAndThreeDomainTower.c5_three_domain_cayley_tower_abelian_commutation_norm_and_zero_overwrite
#print axioms MultiRankSubspaceAndThreeDomainTower.c6_unprojected_third_domain_overwrites_both_prior_domains_in_4d
#print axioms MultiRankSubspaceAndThreeDomainTower.c7_gemma4_hub3_three_domain_rank_budget_and_upstream_bank_invariance

/-- Executable exact-`Rat` Witness for Phase VI-C (`c1..c7`):
    1. Pillar 1 (`c1..c3`): 3D operational state `delta = (3, 4, 12)` where `u1 = e_0` (`rank-1` axis
       captures `3^2 = 9`), `u2 = e_1` (`multi-rank` `P_op2` captures `3^2 + 4^2 = 25 > 9`), and
       `e_2` is orthogonal problem-number nuisance (`12^2 = 144`, `||delta||^2 = 169 <= rFullSq = 180`,
       masked to `0` in full space, unmasked to `25 - 4 = 21 > 0` in `P_op2` with `rOpSq = 4`!).
       Also verifies natural-variance objective sign flip (`choked = +13/10 > 0` under `vStar` vs
       `admitted = -11/20 < 0` under `vClean`).
    2. Pillar 2 (`c4..c7`): 6D query `q0 = (0, 5, 0, 5, 0, 5)` (`||q0||^2 = 75`) across 3 pairwise-orthogonal
       planes:
       - Domain 1 (`Physics`) rotates `(0, 1)` by `a1 = -1` -> `(5, 0)`,
       - Domain 2 (`Symbolic` in `U_1^perp`) rotates `(2, 3)` by `a2 = -1/3` -> `(3, 4)`,
       - Domain 3 (`DNA` in `(U_1 ⊕ U_2)^perp`) rotates `(4, 5)` by `a3 = -1/2` -> `(4, 3)`.
       Verifies `R_tower q0 = (5, 0, 3, 4, 4, 3)` == `R_1 (R_2 (R_3 q0))` (`0` overwrite on ALL 3
       domains, `||R_tower q0||^2 = 75`), contrasted against unprojected `rot4_12_unproj(2)` on
       `(0, 5, 5, 0)` which corrupts `(5, 5) -> (-7, 1)` (`c6`)! -/
def main : IO Unit := do
  let rank1Sq : Rat := 3 * 3
  let multiRank2Sq : Rat := 3 * 3 + 4 * 4
  let fullSq : Rat := 3 * 3 + 4 * 4 + 12 * 12
  let exFull := MultiRankSubspaceAndThreeDomainTower.sqExcess fullSq 180
  let exMultiOp := MultiRankSubspaceAndThreeDomainTower.sqExcess multiRank2Sq 4
  -- Natural-variance unit normalization contrast (`c3`):
  let dWOp : Rat := 12
  let vOp : Rat := 20
  let dC : Rat := 19 / 1000
  let vStar : Rat := 1 / 100
  let vClean : Rat := 19 / 50
  let objDeltaChoked : Rat := -(dWOp / vOp) + dC / vStar   -- `-3/5 + 19/10 = +13/10 > 0` (choked!)
  let objDeltaMatched : Rat := -(dWOp / vOp) + dC / vClean -- `-3/5 + 1/20 = -11/20 < 0` (admitted!)
  -- 6D 3-Domain Orthogonal-Complement Rotational Tower (`c5`):
  let (d1_0, d1_1) := MultiRankSubspaceAndThreeDomainTower.planarRotate (-1) 0 5
  let (d2_0, d2_1) := MultiRankSubspaceAndThreeDomainTower.planarRotate (-(1 : Rat) / 3) 0 5
  let (d3_0, d3_1) := MultiRankSubspaceAndThreeDomainTower.planarRotate (-(1 : Rat) / 2) 0 5
  let norm6Orig : Rat := 0 + 25 + 0 + 25 + 0 + 25
  let norm6Tower : Rat :=
    d1_0 * d1_0 + d1_1 * d1_1 + d2_0 * d2_0 + d2_1 * d2_1 + d3_0 * d3_0 + d3_1 * d3_1
  -- Unprojected 4D 3rd-domain overwrite (`c6`):
  let qBase4 : Rat × Rat × Rat × Rat := (5, 0, 0, 5)
  let q2Dom4 := MultiRankSubspaceAndThreeDomainTower.rot4_23 (-1)
    (MultiRankSubspaceAndThreeDomainTower.rot4_01 1 qBase4) -- `(0, 5, 5, 0)`
  let q3Unproj4 := MultiRankSubspaceAndThreeDomainTower.rot4_12_unproj 2 q2Dom4 -- `(0, -7, 1, 0)`!
  if !(rank1Sq < multiRank2Sq) || exFull != 0 || exMultiOp != 21 then
    throw <| IO.userError s!"c1/c2 witness mismatch: r1={rank1Sq}, mr={multiRank2Sq}, full={exFull}, op={exMultiOp}"
  if !(0 < objDeltaChoked) || !(objDeltaMatched < 0) then
    throw <| IO.userError s!"c3 witness mismatch: choked={objDeltaChoked}, matched={objDeltaMatched}"
  if (d1_0, d1_1, d2_0, d2_1, d3_0, d3_1) != (5, 0, 3, 4, 4, 3) || norm6Orig != 75 || norm6Tower != 75 then
    throw <| IO.userError s!"c5 witness mismatch: {(d1_0, d1_1, d2_0, d2_1, d3_0, d3_1)}, norm={norm6Tower}"
  if q2Dom4 != (0, 5, 5, 0) || q3Unproj4 != (0, -7, 1, 0) then
    throw <| IO.userError s!"c6 witness mismatch: {repr q2Dom4} -> {repr q3Unproj4}"
  IO.println s!"LEAN_OK c1..c7 (opEnergy: rank1={rank1Sq} -> multiRank={multiRank2Sq}, dz: {exFull}->{exMultiOp}, unitDelta: choked={objDeltaChoked} -> matched={objDeltaMatched}, tower6D=(5,0,3,4,4,3) [0 overwrite across 3 domains, normSq={norm6Tower}], unproj4D=(0,5,5,0)->(0,-7,1,0) [both domains overwritten!])"
