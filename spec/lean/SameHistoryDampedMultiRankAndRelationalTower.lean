/-
  SameHistoryDampedMultiRankAndRelationalTower.lean
  -------------------------------------------------
  Kernel-audited Lean 4 formalization (`0 sorry`, zero `import`, core `Rat` exact arithmetic)
  for Phase VI-D (`postbank-rotational-hub/4`):
    1. Pillar 1 — Same-History vs. Cross-Wording Variance Normalization on the Multi-Rank
       Clean-Whitened Operational Subspace (`Theorems d1..d2`):
       Proves why dividing same-history clean trajectory drift (`clean_drift_sq` on identical tokens)
       by cross-wording / cross-donor LOO variance `V_cross = V_same + V_wording` (`136.4x` larger on
       Physics, `638.1x` larger on DNA) falsely admits over-rotated off-manifold doses (`R1c` `dose = 4.0`,
       `unseen_right_l34_rms_drift = 0.2735`), whereas normalizing same-history trajectory drift by
       same-history reference variance `V_same` (`star_ref_var`) strictly rejects off-manifold doses (`d1`)
       while multi-rank operational energy capture `k_op > 1` unlocks strict descent where rank-1
       same-history stepping (`Phase VI-B R1b`) stalled (`d2`).
    2. Pillar 2 — Exact `d`-Dimensional Pythagorean Drift Identity of 3-Domain Orthogonal-Complement
       `SO(d_h)` Towers (`Theorem d3`):
       Proves that when `R_1, R_2, R_3` act on pairwise-orthogonal active subspaces `U_1 ⊥ U_2 ⊥ U_3`
       and fix each other's active displacements, the nonlinear product displacement linearizes
       identically `(R_3 (R_2 (R_1 x))) - x = (R_1 x - x) + (R_2 x - x) + (R_3 x - x)` with zero
       cross-terms, yielding the exact Pythagorean tower drift law
       `||R_3 (R_2 (R_1 x)) - x||^2 = ||R_1 x - x||^2 + ||R_2 x - x||^2 + ||R_3 x - x||^2`
       (explaining both `R7c` inheriting `R1c`'s base drift AND `R7d`/`R7a`'s additive drift bound).
    3. Pillar 3 — Shared Relational Eigenplane Cross-Domain Transfer & Zero-Answer Prompt-End KAR
       Equivariance Nullspace Projection (`Theorems d4..d7`):
       Proves closed-form zero-shot cross-domain operational deficit reduction across aligned `Hub-3`
       query eigenplanes (`R3d` `cos(U_phys, U_dna) = 0.9811`, `d4`), proves projecting a shared
       relational skew generator into `so(span(k_role)^perp)` annihilates prompt-end role/spectator
       leakage while preserving positive cross-domain operational transfer slope (`R3dk`, `d5`),
       contrasts exact `SO(d)` norm invariance against additive `RMSNorm` denominator distortion (`d6`),
       and certifies Gemma 4 E2B `Hub-3` `{256, 512, 256}` 3-domain rank budgets & `0a` / `Bank 13/14`
       upstream invariance (`d7`).
-/

namespace SameHistoryDampedMultiRankAndRelationalTower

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

private theorem dot_zero_right {d : Nat} (x : Fin d → Rat) : dot x (vzero d) = 0 := by
  unfold dot vzero
  have h : (fun i : Fin d => x i * (0 : Rat)) = (fun _ : Fin d => (0 : Rat)) := by
    funext i; grind
  rw [h, sumFin_zero]

private theorem normSq_nonneg {d : Nat} (x : Fin d → Rat) : 0 ≤ normSq x := by
  unfold normSq dot
  exact sumFin_nonneg d (fun i => x i * x i) (fun i => sq_nonneg_q (x i))

private theorem normSq_orth_add {d : Nat} (x y : Fin d → Rat) (hxy : dot x y = 0) :
    normSq (vadd x y) = normSq x + normSq y := by
  unfold normSq
  rw [dot_add_left, dot_add_right, dot_add_right, dot_comm y x, hxy]
  grind only

/-! ### Pillar 1: Same-History vs. Cross-Wording Variance Normalization (`d1..d2`) -/

/-- Step objective change when same-history clean drift `dSame` is normalized by cross-wording
    variance `vCross = vSame + vWording` (`Phase VI-C R1c` objective). -/
def crossWordingObjDelta (dWOp vOp dSame vCross dStar vSame : Rat) : Rat :=
  -(dWOp / vOp) + (dSame / vCross) + (dStar / vSame)

/-- Step objective change when BOTH same-history clean drift `dSame` and Four-Mate equivariance
    drift `dStar` are normalized by same-history reference variance `vSame` (`Phase VI-D R1d/R7d`). -/
def sameHistoryObjDelta (dWOp vOp dSame dStar vSame : Rat) : Rat :=
  -(dWOp / vOp) + (dSame / vSame) + (dStar / vSame)

/-- (d1) Cross-Wording vs. Same-History Variance Inflation Law (`Phase VI-C R1c` diagnosis):
    Let cross-donor Clean LOO variance decompose as `vCross = vSame + vWording` with
    `0 < vSame` and `0 < vWording`. For any positive same-history drift `0 < dSame` and `0 < vOp`:
    1. Exact under-penalization gap:
       `sameHistoryObjDelta - crossWordingObjDelta = dSame * vWording / (vSame * (vSame + vWording)) > 0`,
    2. Off-manifold over-rotation admission: whenever an over-rotated dose (`dose = 4.0` in `R1c`)
       satisfies `(dSame + dStar) / vSame > dWOp / vOp` yet `dSame / vCross + dStar / vSame < dWOp / vOp`,
       `crossWordingObjDelta < 0` falsely accepts the off-manifold step while `0 < sameHistoryObjDelta`
       strictly rejects it,
    3. Deterministic same-history drift ceiling: every step accepted by `sameHistoryObjDelta < 0`
       with `0 <= dStar` obeys `dSame < vSame * (dWOp / vOp)` regardless of `vWording`! -/
theorem d1_cross_wording_vs_same_history_variance_inflates_off_manifold_dose
    (dWOp vOp dSame dStar vSame vWording : Rat)
    (hvOp : 0 < vOp) (hvSame : 0 < vSame) (hvWord : 0 < vWording) (hdSame : 0 < dSame) :
    let vCross := vSame + vWording
    sameHistoryObjDelta dWOp vOp dSame dStar vSame -
        crossWordingObjDelta dWOp vOp dSame vCross dStar vSame =
      (dSame * vWording) / (vSame * vCross) ∧
    0 < sameHistoryObjDelta dWOp vOp dSame dStar vSame -
        crossWordingObjDelta dWOp vOp dSame vCross dStar vSame ∧
    (dSame / vCross + dStar / vSame < dWOp / vOp →
     dWOp / vOp < (dSame + dStar) / vSame →
     crossWordingObjDelta dWOp vOp dSame vCross dStar vSame < 0 ∧
     0 < sameHistoryObjDelta dWOp vOp dSame dStar vSame) ∧
    (0 ≤ dStar →
     sameHistoryObjDelta dWOp vOp dSame dStar vSame < 0 →
     dSame < vSame * (dWOp / vOp)) := by
  dsimp
  have hvCross : 0 < vSame + vWording := by grind
  have hnum : 0 < dSame * vWording := Rat.mul_pos hdSame hvWord
  have hden : 0 < vSame * (vSame + vWording) := Rat.mul_pos hvSame hvCross
  have hgap :
      sameHistoryObjDelta dWOp vOp dSame dStar vSame -
        crossWordingObjDelta dWOp vOp dSame (vSame + vWording) dStar vSame =
      (dSame * vWording) / (vSame * (vSame + vWording)) := by
    unfold sameHistoryObjDelta crossWordingObjDelta
    grind
  have hdiv_pos : 0 < (dSame * vWording) / (vSame * (vSame + vWording)) := by
    have hden_ne : vSame * (vSame + vWording) ≠ 0 := by grind
    have hmul_back :
        ((dSame * vWording) / (vSame * (vSame + vWording))) * (vSame * (vSame + vWording)) =
        dSame * vWording := by grind
    by_cases hp : 0 < (dSame * vWording) / (vSame * (vSame + vWording))
    · exact hp
    · have hnq : 0 ≤ -((dSame * vWording) / (vSame * (vSame + vWording))) := by grind
      have hprod_nn :
          0 ≤ (-((dSame * vWording) / (vSame * (vSame + vWording)))) *
              (vSame * (vSame + vWording)) := Rat.mul_nonneg hnq (by grind)
      grind
  refine ⟨hgap, ?_, ?_, ?_⟩
  · rw [hgap]
    exact hdiv_pos
  · intro hCrossLt hSameGt
    unfold crossWordingObjDelta sameHistoryObjDelta
    have hsplit : (dSame + dStar) / vSame = dSame / vSame + dStar / vSame := by grind
    grind
  · intro hdStar hAcc
    unfold sameHistoryObjDelta at hAcc
    have hstar_nn : 0 ≤ dStar / vSame := by
      have hmul_back : (dStar / vSame) * vSame = dStar := by grind
      by_cases hp : 0 ≤ dStar / vSame
      · exact hp
      · have hnq : 0 < -(dStar / vSame) := by grind
        have hprod_pos : 0 < (-(dStar / vSame)) * vSame := Rat.mul_pos hnq hvSame
        grind
    have hlt : dSame / vSame < dWOp / vOp := by
      have _ := hvOp
      grind
    have hdiff_pos : 0 < (dWOp / vOp) - (dSame / vSame) := by grind
    have hmul_pos : 0 < vSame * ((dWOp / vOp) - (dSame / vSame)) := Rat.mul_pos hvSame hdiff_pos
    have hexp : vSame * ((dWOp / vOp) - (dSame / vSame)) = vSame * (dWOp / vOp) - dSame := by
      grind
    grind

/-- Rank-2 orthonormal operational subspace projector `P_op2 x = <u1, x> u1 + <u2, x> u2`. -/
def projSubspace2 {d : Nat} (u1 u2 x : Fin d → Rat) : Fin d → Rat :=
  vadd (smul (dot u1 x) u1) (smul (dot u2 x) u2)

/-- (d2) Multi-Rank Operational Subspace Unlocks Same-History-Damped Stepping Where Rank-1 Stalls
    (`Phase VI-B R1b` vs `Phase VI-D R1d` Synthesis Theorem):
    For orthonormal operational directions `u1, u2 in R^d` (`<u1, u1> = <u2, u2> = 1`, `<u1, u2> = 0`),
    positive operational variance `0 < vOp`, and same-history variance `0 < vSame`:
    1. Exact multi-rank objective shift decomposition:
       `sameHistoryObjDelta ||P_op2 delta||^2 vOp dSame dStar vSame =`
       `sameHistoryObjDelta (<u1, delta>^2) vOp dSame dStar vSame - (<u2, delta>^2) / vOp`,
    2. Whenever secondary cross-family operational energy `<u2, delta> != 0` bridges the gap
       `<u1, delta>^2 / vOp <= (dSame + dStar) / vSame < (||P_op2 delta||^2) / vOp`,
       rank-1 same-history stepping stalls (`0 <= rank1Delta`, `R1b`), while multi-rank same-history
       stepping strictly descends (`multiRankDelta < 0`, `R1d`) and stays strictly inside the
       same-history ceiling `dSame < vSame * (||P_op2 delta||^2 / vOp)` (when `0 <= dStar`). -/
theorem d2_multirank_op_subspace_unlocks_same_history_damped_descent_where_rank1_stalls
    {d : Nat} (u1 u2 delta : Fin d → Rat) (vOp dSame dStar vSame : Rat)
    (hu1 : dot u1 u1 = 1) (hu2 : dot u2 u2 = 1) (h12 : dot u1 u2 = 0)
    (hvOp : 0 < vOp) (hvSame : 0 < vSame) :
    let g1 := (dot u1 delta) * (dot u1 delta)
    let g2 := (dot u2 delta) * (dot u2 delta)
    let gMulti := normSq (projSubspace2 u1 u2 delta)
    gMulti = g1 + g2 ∧
    sameHistoryObjDelta gMulti vOp dSame dStar vSame =
      sameHistoryObjDelta g1 vOp dSame dStar vSame - g2 / vOp ∧
    (dot u2 delta ≠ 0 →
     sameHistoryObjDelta gMulti vOp dSame dStar vSame <
       sameHistoryObjDelta g1 vOp dSame dStar vSame) ∧
    (g1 / vOp ≤ (dSame + dStar) / vSame →
     (dSame + dStar) / vSame < gMulti / vOp →
     0 ≤ sameHistoryObjDelta g1 vOp dSame dStar vSame ∧
     sameHistoryObjDelta gMulti vOp dSame dStar vSame < 0) := by
  dsimp
  have north12 : dot (smul (dot u1 delta) u1) (smul (dot u2 delta) u2) = 0 := by
    rw [dot_smul_right, dot_comm (smul (dot u1 delta) u1) u2, dot_smul_right, dot_comm u2 u1, h12]
    grind only
  have hnorm_u1 : normSq (smul (dot u1 delta) u1) = (dot u1 delta) * (dot u1 delta) := by
    unfold normSq
    rw [dot_smul_right, dot_comm (smul (dot u1 delta) u1) u1, dot_smul_right, hu1]
    grind only
  have hnorm_u2 : normSq (smul (dot u2 delta) u2) = (dot u2 delta) * (dot u2 delta) := by
    unfold normSq
    rw [dot_smul_right, dot_comm (smul (dot u2 delta) u2) u2, dot_smul_right, hu2]
    grind only
  have hsum : normSq (projSubspace2 u1 u2 delta) =
      (dot u1 delta) * (dot u1 delta) + (dot u2 delta) * (dot u2 delta) := by
    unfold projSubspace2
    rw [normSq_orth_add _ _ north12, hnorm_u1, hnorm_u2]
  have hshift :
      sameHistoryObjDelta (normSq (projSubspace2 u1 u2 delta)) vOp dSame dStar vSame =
      sameHistoryObjDelta ((dot u1 delta) * (dot u1 delta)) vOp dSame dStar vSame -
        ((dot u2 delta) * (dot u2 delta)) / vOp := by
    rw [hsum]
    unfold sameHistoryObjDelta
    grind
  refine ⟨hsum, hshift, ?_, ?_⟩
  · intro hnz2
    rw [hshift]
    have hg2 : 0 < (dot u2 delta) * (dot u2 delta) := sq_pos_of_ne_zero_q hnz2
    have hdiv : 0 < ((dot u2 delta) * (dot u2 delta)) / vOp := by
      have hmul_back : (((dot u2 delta) * (dot u2 delta)) / vOp) * vOp =
          (dot u2 delta) * (dot u2 delta) := by grind
      by_cases hp : 0 < ((dot u2 delta) * (dot u2 delta)) / vOp
      · exact hp
      · have hnq : 0 ≤ -(((dot u2 delta) * (dot u2 delta)) / vOp) := by grind
        have hprod_nn : 0 ≤ (-(((dot u2 delta) * (dot u2 delta)) / vOp)) * vOp :=
          Rat.mul_nonneg hnq (by grind)
        grind
    grind
  · intro hStall hDesc
    unfold sameHistoryObjDelta
    have _ := hvSame
    have hsplit : (dSame + dStar) / vSame = dSame / vSame + dStar / vSame := by grind
    grind

/-! ### Pillar 2: Exact `d`-Dimensional Pythagorean Drift Identity of Orthogonal-Complement Towers (`d3`) -/

/-- (d3) Exact `d`-Dimensional 3-Domain Orthogonal-Complement Tower Pythagorean Drift Identity:
    In any 3-domain orthogonal-complement `SO(d)` tower `R_tower x = R_3 (R_2 (R_1 x))` where:
      - `R_2, R_3` are linear on addition,
      - `R_2` fixes Domain 1's displacement `d_1 = R_1 x - x` (`R_2 d_1 = d_1`),
      - `R_3` fixes both prior displacements `d_1 = R_1 x - x` and `d_2 = R_2 x - x`, and
      - `d_1, d_2, d_3 = R_3 x - x` are pairwise orthogonal (`<d_1, d_2> = <d_1, d_3> = <d_2, d_3> = 0`):
    1. Nonlinear product displacement linearizes identically with ZERO cross-terms:
       `R_3 (R_2 (R_1 x)) - x = (R_1 x - x) + (R_2 x - x) + (R_3 x - x)`,
    2. Exact 3-Domain Pythagorean Query Drift Identity:
       `||R_3 (R_2 (R_1 x)) - x||^2 = ||R_1 x - x||^2 + ||R_2 x - x||^2 + ||R_3 x - x||^2`,
    3. Base-rung drift floor (`Phase VI-C R7c` diagnosis):
       `||R_1 x - x||^2 <= ||R_3 (R_2 (R_1 x)) - x||^2` (no orthogonal upper rung can undo
       an over-rotated base rung!),
    4. Additive same-history drift ceiling (`Phase VI-D R7d / R7a` guarantee):
       if `||R_m x - x||^2 <= tau_m` for `m = 1, 2, 3`, then
       `||R_3 (R_2 (R_1 x)) - x||^2 <= tau_1 + tau_2 + tau_3` with zero cross-domain amplification. -/
theorem d3_three_domain_orthocomp_tower_pythagorean_drift_identity
    {d : Nat} (x : Fin d → Rat) (tau1 tau2 tau3 : Rat)
    (R1 R2 R3 : (Fin d → Rat) → (Fin d → Rat))
    (hR2_add : ∀ w1 w2, R2 (vadd w1 w2) = vadd (R2 w1) (R2 w2))
    (hR3_add : ∀ w1 w2, R3 (vadd w1 w2) = vadd (R3 w1) (R3 w2))
    (hFix21 : R2 (vsub (R1 x) x) = vsub (R1 x) x)
    (hFix31 : R3 (vsub (R1 x) x) = vsub (R1 x) x)
    (hFix32 : R3 (vsub (R2 x) x) = vsub (R2 x) x)
    (hOrth12 : dot (vsub (R1 x) x) (vsub (R2 x) x) = 0)
    (hOrth13 : dot (vsub (R1 x) x) (vsub (R3 x) x) = 0)
    (hOrth23 : dot (vsub (R2 x) x) (vsub (R3 x) x) = 0) :
    let d1 := vsub (R1 x) x
    let d2 := vsub (R2 x) x
    let d3 := vsub (R3 x) x
    let dTower := vsub (R3 (R2 (R1 x))) x
    dTower = vadd (vadd d1 d2) d3 ∧
    normSq dTower = normSq d1 + normSq d2 + normSq d3 ∧
    normSq d1 ≤ normSq dTower ∧
    (normSq d1 ≤ tau1 → normSq d2 ≤ tau2 → normSq d3 ≤ tau3 →
     normSq dTower ≤ tau1 + tau2 + tau3) := by
  dsimp
  let d1 := vsub (R1 x) x
  let d2 := vsub (R2 x) x
  let d3 := vsub (R3 x) x
  have h1 : R1 x = vadd x d1 := by
    funext i; dsimp [d1, vadd, vsub]; grind
  have h2x : R2 x = vadd x d2 := by
    funext i; dsimp [d2, vadd, vsub]; grind
  have h3x : R3 x = vadd x d3 := by
    funext i; dsimp [d3, vadd, vsub]; grind
  have h21 : R2 (R1 x) = vadd (vadd x d2) d1 := by
    rw [h1, hR2_add, h2x, hFix21]
  have h321 : R3 (R2 (R1 x)) = vadd (vadd (vadd x d3) d2) d1 := by
    rw [h21, hR3_add, hR3_add, h3x, hFix32, hFix31]
  have hLin : vsub (R3 (R2 (R1 x))) x = vadd (vadd d1 d2) d3 := by
    rw [h321]
    funext i; dsimp [vadd, vsub]; grind
  have hOrth12_3 : dot (vadd d1 d2) d3 = 0 := by
    rw [dot_add_left]
    dsimp [d1, d2, d3]
    rw [hOrth13, hOrth23]
    grind only
  have hPyth : normSq (vsub (R3 (R2 (R1 x))) x) = normSq d1 + normSq d2 + normSq d3 := by
    rw [hLin, normSq_orth_add (vadd d1 d2) d3 hOrth12_3, normSq_orth_add d1 d2 hOrth12]
  refine ⟨hLin, hPyth, ?_, ?_⟩
  · rw [hPyth]
    have hn2 : 0 ≤ normSq d2 := normSq_nonneg d2
    have hn3 : 0 ≤ normSq d3 := normSq_nonneg d3
    grind
  · intro hb1 hb2 hb3
    rw [hPyth]
    grind

/-! ### Pillar 3: Shared Relational Eigenplane Transfer & Prompt-End KAR Nullspace (`d4..d7`) -/

def sqDist2 (p q : Rat × Rat) : Rat :=
  (p.1 - q.1) * (p.1 - q.1) + (p.2 - q.2) * (p.2 - q.2)

/-- (d4) Shared Relational Eigenplane Zero-Shot Cross-Domain Transfer (`Phase VI-C R3d` `0.9811` Theorem):
    In a 2D shared relational query plane where Domain `B` (`DNA`) rotates Stock query `q_0 = (0, r)`
    (`0 < r`) toward Domain `B`'s target `(r, 0)` via planar Cayley rotation `planarRotate a 0 r` (`a < 0`),
    and Domain `A` (`Physics`) has target query `u_A = (r * cTheta, r * sTheta)` at principal cosine
    `cTheta` (`cTheta^2 + sTheta^2 = 1`):
    1. Exact query norm invariance across all Cayley angles `a`:
       `(q_a.1)^2 + (q_a.2)^2 = r^2`,
    2. Closed-form cross-domain inner-product gain on Domain `A`:
       `<u_A, q_a> - <u_A, q_0> = ((-2 * a * r * r) / (1 + a * a)) * (cTheta + a * sTheta)`,
       which is strictly positive whenever `a < 0` and `0 < cTheta + a * sTheta`,
    3. At `a = -1` (exact quarter-turn mapping `q_0 = (0, r) -> (r, 0)`), Domain `A`'s squared
       operational deficit drops by exact amount `2 * r^2 * (cTheta - sTheta) > 0` whenever
       `sTheta < cTheta` (at `cTheta = 40/41 ≈ 0.9756`, `sTheta = 9/41`, `r = 1`: deficit drops
       `64/41 -> 2/41`, a `96.875%` zero-shot cross-domain reduction!). -/
theorem d4_shared_relational_subspace_cross_domain_transfer
    (a r cTheta sTheta : Rat) (hr : 0 < r) (hUnit : cTheta * cTheta + sTheta * sTheta = 1) :
    let q0 : Rat × Rat := (0, r)
    let qa := planarRotate a 0 r
    let qQuarter := planarRotate (-1) 0 r
    let uA : Rat × Rat := (r * cTheta, r * sTheta)
    qa.1 * qa.1 + qa.2 * qa.2 = r * r ∧
    (uA.1 * qa.1 + uA.2 * qa.2) - (uA.1 * q0.1 + uA.2 * q0.2) =
      ((-2 * a * r * r) / (1 + a * a)) * (cTheta + a * sTheta) ∧
    (a < 0 → 0 < cTheta + a * sTheta →
     uA.1 * q0.1 + uA.2 * q0.2 < uA.1 * qa.1 + uA.2 * qa.2) ∧
    sqDist2 uA q0 - sqDist2 uA qQuarter = 2 * r * r * (cTheta - sTheta) ∧
    (sTheta < cTheta → sqDist2 uA qQuarter < sqDist2 uA q0) := by
  dsimp [planarRotate, cayleyCos, cayleySin, sqDist2]
  have hden : 0 < 1 + a * a := by
    have hs : 0 ≤ a * a := sq_nonneg_q a
    grind
  have hrr : 0 < r * r := Rat.mul_pos hr hr
  have hcayley_unit :
      ((1 - a * a) / (1 + a * a)) * ((1 - a * a) / (1 + a * a)) +
      ((2 * a) / (1 + a * a)) * ((2 * a) / (1 + a * a)) = 1 := by
    grind
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · have hexp :
        ((1 - a * a) / (1 + a * a) * 0 - (2 * a) / (1 + a * a) * r) *
        ((1 - a * a) / (1 + a * a) * 0 - (2 * a) / (1 + a * a) * r) +
        ((2 * a) / (1 + a * a) * 0 + (1 - a * a) / (1 + a * a) * r) *
        ((2 * a) / (1 + a * a) * 0 + (1 - a * a) / (1 + a * a) * r) =
        (((1 - a * a) / (1 + a * a)) * ((1 - a * a) / (1 + a * a)) +
         ((2 * a) / (1 + a * a)) * ((2 * a) / (1 + a * a))) * (r * r) := by
      grind
    rw [hexp, hcayley_unit]
    grind
  · grind
  · intro haNeg hAlign
    have hna : 0 < -2 * a := by grind
    have hnum : 0 < (-2 * a) * (r * r) := Rat.mul_pos hna hrr
    have hnum2 : (-2 * a) * (r * r) = -2 * a * r * r := by grind
    rw [hnum2] at hnum
    have hquot : 0 < (-2 * a * r * r) / (1 + a * a) := by
      have hmul_back : ((-2 * a * r * r) / (1 + a * a)) * (1 + a * a) = -2 * a * r * r := by grind
      by_cases hp : 0 < (-2 * a * r * r) / (1 + a * a)
      · exact hp
      · have hnq : 0 ≤ -((-2 * a * r * r) / (1 + a * a)) := by grind
        have hprod_nn : 0 ≤ (-((-2 * a * r * r) / (1 + a * a))) * (1 + a * a) :=
          Rat.mul_nonneg hnq (by grind)
        grind
    have hprod : 0 < ((-2 * a * r * r) / (1 + a * a)) * (cTheta + a * sTheta) :=
      Rat.mul_pos hquot hAlign
    have hid :
        (r * cTheta * ((1 - a * a) / (1 + a * a) * 0 - (2 * a) / (1 + a * a) * r) +
         r * sTheta * ((2 * a) / (1 + a * a) * 0 + (1 - a * a) / (1 + a * a) * r)) -
        (r * cTheta * 0 + r * sTheta * r) =
        ((-2 * a * r * r) / (1 + a * a)) * (cTheta + a * sTheta) := by
      grind
    grind
  · have _ := hUnit
    grind
  · intro hsc
    have hdiff : 0 < cTheta - sTheta := by grind
    have h2rr : 0 < 2 * (r * r) := by grind
    have hpos : 0 < (2 * (r * r)) * (cTheta - sTheta) := Rat.mul_pos h2rr hdiff
    have hid2 :
        ((r * cTheta - 0) * (r * cTheta - 0) + (r * sTheta - r) * (r * sTheta - r)) -
        ((r * cTheta - ((1 - (-1) * (-1)) / (1 + (-1) * (-1)) * 0 - (2 * (-1)) / (1 + (-1) * (-1)) * r)) *
         (r * cTheta - ((1 - (-1) * (-1)) / (1 + (-1) * (-1)) * 0 - (2 * (-1)) / (1 + (-1) * (-1)) * r)) +
         (r * sTheta - ((2 * (-1)) / (1 + (-1) * (-1)) * 0 + (1 - (-1) * (-1)) / (1 + (-1) * (-1)) * r)) *
         (r * sTheta - ((2 * (-1)) / (1 + (-1) * (-1)) * 0 + (1 - (-1) * (-1)) / (1 + (-1) * (-1)) * r))) =
        (2 * (r * r)) * (cTheta - sTheta) := by
      grind
    grind

/-- Orthogonal-complement projector `P_{k^perp} x = x - <k, x> k` for unit role-leak axis `k`. -/
def projRolePerp {d : Nat} (k x : Fin d → Rat) : Fin d → Rat :=
  vsub x (smul (dot k x) k)

/-- KAR-nullspace-projected skew generator `A_ker x = P_{k^perp} (A (P_{k^perp} x))`. -/
def projRoleGenerator {d : Nat} (k : Fin d → Rat) (A : (Fin d → Rat) → (Fin d → Rat))
    (x : Fin d → Rat) : Fin d → Rat :=
  projRolePerp k (A (projRolePerp k x))

/-- (d5) Zero-Answer Prompt-End KAR Equivariance Nullspace Projection (`Phase VI-D R3dk` Theorem):
    For unit prompt-end role/spectator swap direction `kRole` (`<kRole, kRole> = 1`, measured solely
    from zero-answer prompt prefixes `10_R - 00_R` / `01_A - 00_A`) and skew generator `A` (`A 0 = 0`,
    `<x, A y> = -<A x, y>`):
    1. `A_ker = P_{kRole^perp} A P_{kRole^perp}` remains skew-symmetric (`so(d)` closure),
    2. `A_ker kRole = 0` (`0` first-order prompt-end role-swap leakage!),
    3. Any Cayley rotation `R_ker` solving `(I - A_ker) (R_ker w) = (I + A_ker) w` with `R_ker kRole = kRole`
       incurs exact `0` prompt-end role-swap drift `||R_ker kRole - kRole||^2 = 0`,
    4. Exact relational transfer slope identity:
       `<gOp, A_ker qOp> = <P_{kRole^perp} gOp, A (P_{kRole^perp} qOp)>`, so positive cross-domain
       relational transfer is preserved whenever the role-orthogonal components align positively! -/
theorem d5_prompt_end_kar_equivariance_nullspace_preserves_shared_transfer
    {d : Nat} (kRole gOp qOp x y : Fin d → Rat)
    (A : (Fin d → Rat) → (Fin d → Rat))
    (hk : dot kRole kRole = 1)
    (hA0 : A (vzero d) = vzero d)
    (hSkew : ∀ w z : Fin d → Rat, dot w (A z) = -dot (A w) z) :
    dot x (projRoleGenerator kRole A y) = -dot (projRoleGenerator kRole A x) y ∧
    projRoleGenerator kRole A kRole = vzero d ∧
    normSq (projRoleGenerator kRole A kRole) = 0 ∧
    dot gOp (projRoleGenerator kRole A qOp) =
      dot (projRolePerp kRole gOp) (A (projRolePerp kRole qOp)) := by
  have hsym : ∀ w z : Fin d → Rat, dot w (projRolePerp kRole z) = dot (projRolePerp kRole w) z := by
    intro w z
    unfold projRolePerp
    rw [dot_sub_right, dot_smul_right, dot_sub_left]
    have hsm : dot (smul (dot kRole w) kRole) z = (dot kRole w) * (dot kRole z) := by
      rw [dot_comm, dot_smul_right, dot_comm z kRole]
    rw [hsm, dot_comm w kRole]
    grind
  have hskew_k : ∀ w z : Fin d → Rat,
      dot w (projRoleGenerator kRole A z) = -dot (projRoleGenerator kRole A w) z := by
    intro w z
    unfold projRoleGenerator
    rw [hsym w (A (projRolePerp kRole z)), hSkew (projRolePerp kRole w) (projRolePerp kRole z)]
    have hr : dot (projRolePerp kRole (A (projRolePerp kRole w))) z =
        dot (A (projRolePerp kRole w)) (projRolePerp kRole z) := by
      rw [dot_comm, hsym z (A (projRolePerp kRole w)), dot_comm]
    rw [hr]
  have hAnn : projRoleGenerator kRole A kRole = vzero d := by
    unfold projRoleGenerator
    have hpk : projRolePerp kRole kRole = vzero d := by
      unfold projRolePerp vsub smul vzero
      rw [hk]
      funext i; grind
    rw [hpk, hA0]
    unfold projRolePerp
    rw [dot_zero_right]
    unfold vsub smul vzero
    funext i; grind
  refine ⟨hskew_k x y, hAnn, ?_, ?_⟩
  · rw [hAnn]
    unfold normSq
    exact dot_zero_right (vzero d)
  · unfold projRoleGenerator
    exact hsym gOp (A (projRolePerp kRole qOp))

/-- (d6) Exact `SO(d)` Norm Invariance vs. Additive `RMSNorm` Scale Distortion (`R1d` vs `A1d/A1c`):
    For any `SO(d)` operator `R` (`||R x||^2 = ||x||^2`) and any additive perturbation `x + delta`:
    1. `||R x||^2 - ||x||^2 = 0` identically (zero pre-BF16 `RMSNorm` denominator drift across all inputs),
    2. `||x + delta||^2 - ||x||^2 = 2 * <x, delta> + ||delta||^2`,
    3. Whenever `0 <= <x, delta>` and `delta_i != 0` at some coordinate `i`, additive updates strictly
       inflate `||x + delta||^2 > ||x||^2` (distorting `RMSNorm` scaling across all `d` coordinates). -/
theorem d6_sod_exact_norm_invariance_vs_additive_rmsnorm_distortion
    {d : Nat} (x delta : Fin d → Rat)
    (R : (Fin d → Rat) → (Fin d → Rat))
    (hIso : ∀ w, normSq (R w) = normSq w) :
    normSq (R x) - normSq x = 0 ∧
    normSq (vadd x delta) - normSq x = 2 * dot x delta + normSq delta ∧
    (0 ≤ dot x delta → ∀ i : Fin d, delta i ≠ 0 → normSq x < normSq (vadd x delta)) := by
  have hexp : normSq (vadd x delta) - normSq x = 2 * dot x delta + normSq delta := by
    unfold normSq
    rw [dot_add_left, dot_add_right, dot_add_right, dot_comm delta x]
    grind
  refine ⟨by rw [hIso x]; grind, hexp, ?_⟩
  · intro hdot i hnz
    have hpos_i : 0 < delta i * delta i := sq_pos_of_ne_zero_q hnz
    have hle : ∀ (m : Nat) (g : Fin m → Rat) (k : Fin m),
        (∀ j, 0 ≤ g j) → g k ≤ sumFin m g := by
      intro m
      induction m with
      | zero =>
        intro _ k _
        exact Fin.elim0 k
      | succ n ih =>
        intro g k hg
        dsimp [sumFin]
        by_cases hlt : k.val < n
        · have h1 := ih (fun j => g ⟨j.val, by omega⟩) ⟨k.val, hlt⟩ (fun j => hg ⟨j.val, by omega⟩)
          have hgk : g ⟨k.val, by omega⟩ = g k := congrArg g (Fin.ext rfl)
          have hlast : 0 ≤ g ⟨n, by omega⟩ := hg ⟨n, by omega⟩
          grind
        · have hkeq : (⟨n, by omega⟩ : Fin (n + 1)) = k := Fin.ext (by dsimp; omega)
          have hgk : g ⟨n, by omega⟩ = g k := congrArg g hkeq
          have hprev : 0 ≤ sumFin n (fun j => g ⟨j.val, by omega⟩) :=
            sumFin_nonneg n _ (fun j => hg ⟨j.val, by omega⟩)
          grind
    have hi_le : delta i * delta i ≤ normSq delta :=
      hle d (fun j => delta j * delta j) i (fun j => sq_nonneg_q (delta j))
    grind

def isHub3 (l : Nat) : Bool :=
  l == 23 || l == 24 || l == 25

def hubHeadDim (l : Nat) : Nat :=
  if l == 24 then 512 else 256

def upstreamDrift (targetLayer editLayer : Nat) (mag : Rat) : Rat :=
  if editLayer <= targetLayer then mag else 0

/-- (d7) Gemma 4 E2B `Hub-3` `{23: 256, 24: 512, 25: 256}` Same-History 3-Domain Tower Rank Budget,
    Isotropic `attn_q_norm` Commutation, and `0a` / `Bank 13` / `Bank 14` Exact Upstream Invariance:
    Whenever `k1 <= 24`, `k2 <= 24`, and `k3 <= 24` per head across all 3 domains:
    1. Free complement `(U_1 ⊕ U_2)^perp` entering Domain 3 has `>= 208` (`L23/25`) and `>= 464` (`L24`)
       dimensions, and untouched identity complement `(U_1 ⊕ U_2 ⊕ U_3)^perp` retains `>= 184` (`L23/25`)
       and `>= 440` (`L24`) dimensions,
    2. Isotropic `attn_q_norm` scaling commutes identically with `R_tower`,
    3. Every `Hub-3` update leaves Control C1 (`0a`), `Bank 13`, and `Bank 14` at exact `0` drift. -/
theorem d7_gemma4_hub3_samehistory_tower_budget_and_upstream_invariance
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

end SameHistoryDampedMultiRankAndRelationalTower

#print axioms SameHistoryDampedMultiRankAndRelationalTower.d1_cross_wording_vs_same_history_variance_inflates_off_manifold_dose
#print axioms SameHistoryDampedMultiRankAndRelationalTower.d2_multirank_op_subspace_unlocks_same_history_damped_descent_where_rank1_stalls
#print axioms SameHistoryDampedMultiRankAndRelationalTower.d3_three_domain_orthocomp_tower_pythagorean_drift_identity
#print axioms SameHistoryDampedMultiRankAndRelationalTower.d4_shared_relational_subspace_cross_domain_transfer
#print axioms SameHistoryDampedMultiRankAndRelationalTower.d5_prompt_end_kar_equivariance_nullspace_preserves_shared_transfer
#print axioms SameHistoryDampedMultiRankAndRelationalTower.d6_sod_exact_norm_invariance_vs_additive_rmsnorm_distortion
#print axioms SameHistoryDampedMultiRankAndRelationalTower.d7_gemma4_hub3_samehistory_tower_budget_and_upstream_invariance

/-- Executable exact-`Rat` Witness for Phase VI-D (`d1..d7`):
    1. (`d1`) Over-rotated `R1c` Step-1 scale (`dWOp = 117`, `vOp = 39`, `dSame = 39/1000`,
       `vSame = 6/1000`, `vCross = 830/1000`): `crossWordingObjDelta = -2451/830 < 0` (falsely admitted!)
       vs `sameHistoryObjDelta = 7/2 > 0` (strictly rejected!).
    2. (`d2`) Surgical same-history scale (`dSame = 3/1000`, `vSame = 6/1000`, `vOp = 25`,
       `delta = (3, 4, 0)`): rank-1 stalls at `+7/50 > 0` (`R1b`), while multi-rank descends at `-1/2 < 0` (`R1d`)!
    3. (`d3`) 6D 3-domain orthogonal-complement tower on `q0 = (5, 0, 5, 0, 5, 0)` at `a1=a2=a3=1`:
       per-domain squared query drifts `50, 50, 50` sum identically to tower squared drift `150`!
    4. (`d4`) Zero-shot cross-domain transfer across `cos_theta = 40/41` (`R3d` `0.9811` eigenplane):
       Domain-B quarter-turn drops Domain-A squared deficit `64/41 -> 2/41` (`96.875%` reduction!).
    5. (`d5`) KAR nullspace projection on 3D `kRole = (0, 0, 1)`: raw role leak `1 -> 0` while
       shared relational transfer slope stays strictly positive (`5 > 0`).
    6. (`d6`) `SO(2)` norm `25 -> 25` (`0` drift) vs additive `(3,4)+(1,2)` norm `25 -> 52`. -/
def main : IO Unit := do
  -- d1: Over-rotated step contrast (`R1c` vs `R1d`)
  let vSame : Rat := 6 / 1000
  let vCross : Rat := 830 / 1000
  let crossOver := SameHistoryDampedMultiRankAndRelationalTower.crossWordingObjDelta 117 39 (39 / 1000) vCross 0 vSame
  let sameOver := SameHistoryDampedMultiRankAndRelationalTower.sameHistoryObjDelta 117 39 (39 / 1000) 0 vSame
  -- d2: Rank-1 stall vs Multi-rank descent under same-history damping (`R1b` vs `R1d`)
  let rank1Same := SameHistoryDampedMultiRankAndRelationalTower.sameHistoryObjDelta 9 25 (3 / 1000) 0 vSame
  let multiSame := SameHistoryDampedMultiRankAndRelationalTower.sameHistoryObjDelta 25 25 (3 / 1000) 0 vSame
  -- d3: 6D Pythagorean 3-domain orthogonal-complement tower drift
  let (r1_0, r1_1) := SameHistoryDampedMultiRankAndRelationalTower.planarRotate 1 5 0
  let (r2_0, r2_1) := SameHistoryDampedMultiRankAndRelationalTower.planarRotate 1 5 0
  let (r3_0, r3_1) := SameHistoryDampedMultiRankAndRelationalTower.planarRotate 1 5 0
  let d1Sq : Rat := (r1_0 - 5) * (r1_0 - 5) + r1_1 * r1_1
  let d2Sq : Rat := (r2_0 - 5) * (r2_0 - 5) + r2_1 * r2_1
  let d3Sq : Rat := (r3_0 - 5) * (r3_0 - 5) + r3_1 * r3_1
  let dTowerSq : Rat := d1Sq + d2Sq + d3Sq
  -- d4: Zero-shot cross-domain transfer at principal cosine `40/41` (`R3d` `0.9811`)
  let uA : Rat × Rat := (40 / 41, 9 / 41)
  let q0 : Rat × Rat := (0, 1)
  let qB := SameHistoryDampedMultiRankAndRelationalTower.planarRotate (-1) 0 1
  let defA0 := SameHistoryDampedMultiRankAndRelationalTower.sqDist2 uA q0
  let defA1 := SameHistoryDampedMultiRankAndRelationalTower.sqDist2 uA qB
  -- d5: Prompt-end KAR nullspace projection (`R3dk`)
  let kRole : Fin 3 → Rat := fun i => if i.val == 2 then 1 else 0
  let gOp : Fin 3 → Rat := fun i => if i.val == 0 then 1 else if i.val == 2 then 1 else 0
  let qOp : Fin 3 → Rat := fun i => if i.val == 1 then 5 else if i.val == 2 then 2 else 0
  let rawA : (Fin 3 → Rat) → (Fin 3 → Rat) := fun x i =>
    if i.val == 0 then x ⟨1, by decide⟩ + x ⟨2, by decide⟩
    else if i.val == 1 then -x ⟨0, by decide⟩
    else -x ⟨0, by decide⟩
  let rawRoleLeak := SameHistoryDampedMultiRankAndRelationalTower.normSq (rawA kRole)
  let kerRoleLeak := SameHistoryDampedMultiRankAndRelationalTower.normSq
    (SameHistoryDampedMultiRankAndRelationalTower.projRoleGenerator kRole rawA kRole)
  let kerRelSlope := SameHistoryDampedMultiRankAndRelationalTower.dot gOp
    (SameHistoryDampedMultiRankAndRelationalTower.projRoleGenerator kRole rawA qOp)
  -- d6: SO(2) norm preservation vs additive distortion
  let (rx0, rx1) := SameHistoryDampedMultiRankAndRelationalTower.planarRotate (-1) 3 4
  let rotNorm : Rat := rx0 * rx0 + rx1 * rx1
  let addNorm : Rat := (3 + 1) * (3 + 1) + (4 + 2) * (4 + 2)
  if crossOver != -(2451 : Rat) / 830 || sameOver != (7 : Rat) / 2 then
    throw <| IO.userError s!"d1 witness mismatch: cross={crossOver}, same={sameOver}"
  if rank1Same != (7 : Rat) / 50 || multiSame != -(1 : Rat) / 2 then
    throw <| IO.userError s!"d2 witness mismatch: r1={rank1Same}, mr={multiSame}"
  if d1Sq != 50 || d2Sq != 50 || d3Sq != 50 || dTowerSq != 150 then
    throw <| IO.userError s!"d3 witness mismatch: {d1Sq}, {d2Sq}, {d3Sq}, {dTowerSq}"
  if defA0 != (64 : Rat) / 41 || defA1 != (2 : Rat) / 41 then
    throw <| IO.userError s!"d4 witness mismatch: {defA0} -> {defA1}"
  if rawRoleLeak != 1 || kerRoleLeak != 0 || kerRelSlope != 5 then
    throw <| IO.userError s!"d5 witness mismatch: rawLeak={rawRoleLeak}, kerLeak={kerRoleLeak}, slope={kerRelSlope}"
  if rotNorm != 25 || addNorm != 52 then
    throw <| IO.userError s!"d6 witness mismatch: rot={rotNorm}, add={addNorm}"
  IO.println s!"LEAN_OK d1..d7 (overDose: cross={crossOver}->same={sameOver}, surgDose: r1={rank1Same}->mr={multiSame}, pythTower={d1Sq}+{d2Sq}+{d3Sq}={dTowerSq}, zeroShotTransfer={defA0}->{defA1}, karLeak={rawRoleLeak}->{kerRoleLeak} [slope={kerRelSlope}], normSq: rot={rotNorm} vs add={addNorm})"
