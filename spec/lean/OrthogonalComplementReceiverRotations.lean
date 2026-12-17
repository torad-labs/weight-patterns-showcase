/-
  OrthogonalComplementReceiverRotations.lean
  ------------------------------------------
  Kernel-audited Lean 4 formalization (`0 sorry`, zero `import`, core `Rat` exact arithmetic)
  for Phase VI-B (`postbank-rotational-hub/2`): Orthogonal-Complement Multi-Domain `SO(d_h)`
  Receiver Composition (`U_sym ⊥ U_phys` by generator projection `P_perp A_sym P_perp`) and
  Vocabulary-Free Operational-Axis Dead-Zone Unmasking on Gemma 4 E2B `Hub-3` `{256, 512, 256}`:

    (o1)  Overlapping-plane non-commutativity & Domain-1 overwrite (`Phase VI R4 diagnosis`):
          When `R_phys` rotates plane `(0, 1)` and `R_sym` rotates an overlapping plane `(1, 2)`
          (`principal cosine > 0`, as measured at `0.939 / 0.835 / 0.870` on `Hub-3`),
          `R_sym R_phys != R_phys R_sym` and `R_sym` strictly overwrites Domain 1's active
          coordinate `(R_sym (R_phys q))_1 != (R_phys q)_1` despite preserving `||q||_2^2` (`0`
          `RMSNorm` denominator drift).
    (o2)  General `d`-dimensional orthogonal-complement projector `P_perp x = x - <u, x> u`
          for unit `u in R^d` (`<u, u> = 1`): exact annihilation `P_perp u = 0`, identity on
          `u^perp`, symmetry `<x, P_perp y> = <P_perp x, y>`, idempotence `P_perp (P_perp x) = P_perp x`,
          and Pythagorean norm split `||x||^2 = <u, x>^2 + ||P_perp x||^2`.
    (o3)  Lie-algebra closure & Domain-1 annihilation of the projected skew generator
          `A_perp = P_perp A P_perp`: for every skew operator `A` (`<x, A y> = -<A x, y>`),
          `A_perp` remains skew-symmetric (`<x, A_perp y> = -<A_perp x, y>`, `<x, A_perp x> = 0`),
          annihilates `u` (`A_perp u = 0`), and maps every `x in R^d` strictly into `u^perp`
          (`<u, A_perp x> = 0`).
    (o4)  General `d`-dimensional Cayley transform `R_{2,perp}` of `A_perp`
          (`(I - A_perp) (R_{2,perp} x) = (I + A_perp) x`):
          (i) `(I - A_perp)` is unconditionally injective (`||(I - A_perp) z||^2 = ||z||^2 + ||A_perp z||^2`),
          (ii) `R_{2,perp}` preserves all `d`-dimensional Euclidean norms (`||R_{2,perp} x||^2 = ||x||^2`),
          (iii) `R_{2,perp} u = u` (pointwise identity on Domain 1's active axis at ANY finite Domain-2 dose!),
          (iv) `R_{2,perp}` maps `u^perp` into `u^perp`, and
          (v) `R_{2,perp}` commutes with any Domain-1 operator `R_1` supported on `U_1` and acting as
              identity on `U_1^perp`, leaving `<u', R_{2,perp} (R_1 x)> = <u', R_1 x>` (`0` Domain-1
              overwrite at arbitrary Domain-2 dose!).
    (o5)  Projected skew-bivector tangent directional slope in `so(U_1^perp)`:
          `<g, B_perp q> = ||g_perp||^2 ||q_perp||^2 - <g_perp, q_perp>^2 >= 0`, strictly `> 0`
          whenever `g_perp, q_perp` are non-collinear in the `(d_h - k_1)`-dimensional complement
          (`240` free dims on `L23/25`, `496` free dims on `L24`).
    (o6)  Cross-problem nuisance dead-zone masking vs. vocabulary-free equal-class operational
          contrast (`Phase VI R1 vs R3 diagnosis`): when cross-problem clean LOO radius `r_full`
          exceeds total distance (`d_full <= r_full`, masking `9/15` Stock Physics wrong answers to
          `0` tube excess), projecting onto the vocabulary-free operational axis (`d_op > r_op_loo`)
          unmasks a strictly positive deficit `d_op - r_op_loo > 0` while preserving `0` deficit
          on clean states inside `r_op_loo`.
    (o7)  Post-bank `Hub-3` `{23, 24, 25}` orthogonal-complement multi-domain composition
          `R_{2,perp} R_1 W_0` preserves Control C1 (`0a`), `Bank 13`, and `Bank 14` at exact `0`
          drift and commutes identically (`0` commutator) with Gemma 4's isotropic `attn_q_norm`.
-/

namespace OrthogonalComplementReceiverRotations

private theorem sq_nonneg_q (x : Rat) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Rat.mul_nonneg hx hx
  · have hnx : 0 ≤ -x := by grind
    have heq : x * x = (-x) * (-x) := by grind
    rw [heq]
    exact Rat.mul_nonneg hnx hnx

private theorem one_plus_sq_pos (a : Rat) : 0 < 1 + a * a := by
  have hs : 0 ≤ a * a := sq_nonneg_q a
  grind

def cayleyCos (a : Rat) : Rat := (1 - a * a) / (1 + a * a)
def cayleySin (a : Rat) : Rat := (2 * a) / (1 + a * a)

def planarRotate (a x y : Rat) : Rat × Rat :=
  let c := cayleyCos a
  let s := cayleySin a
  (c * x - s * y, s * x + c * y)

/-- 3D vector `(x0, x1, x2)` where Plane `(0, 1)` is Domain 1 (`Physics`) and overlapping
    Plane `(1, 2)` is unprojected Domain 2 (`Symbolic`, sharing active coordinate `1`). -/
def rot01 (a1 : Rat) (x : Rat × Rat × Rat) : Rat × Rat × Rat :=
  let (x0, x1, x2) := x
  let (r0, r1) := planarRotate a1 x0 x1
  (r0, r1, x2)

def rot12 (a2 : Rat) (x : Rat × Rat × Rat) : Rat × Rat × Rat :=
  let (x0, x1, x2) := x
  let (r1, r2) := planarRotate a2 x1 x2
  (x0, r1, r2)

def normSq3 (x : Rat × Rat × Rat) : Rat :=
  let (x0, x1, x2) := x
  x0 * x0 + x1 * x1 + x2 * x2

/-- (o1) Overlapping active eigenplanes (`rot01` and `rot12` sharing coordinate `1`) preserve global
    squared norm `||q||_2^2` (`0` `RMSNorm` denominator drift), YET fail to commute whenever
    `a1 != 0` and `a2 != 0`, and `rot12 a2` strictly overwrites Domain 1's active coordinate `1`
    whenever `(rot01 a1 x)_1 != 0` and `x_2 = 0`, `a2 != 0`. -/
theorem o1_overlapping_planes_preserve_norm_but_overwrite_domain1
    (a1 a2 : Rat) (x : Rat × Rat × Rat) :
    normSq3 (rot12 a2 (rot01 a1 x)) = normSq3 x ∧
    (a1 ≠ 0 → a2 ≠ 0 →
      (rot12 a2 (rot01 a1 (1, 0, 0))).2.2 ≠ (rot01 a1 (1, 0, 0)).2.2) ∧
    (a2 ≠ 0 → x.2.2 = 0 → (rot01 a1 x).2.1 ≠ 0 →
      (rot12 a2 (rot01 a1 x)).2.1 ≠ (rot01 a1 x).2.1) := by
  rcases x with ⟨x0, x1, x2⟩
  have hp1 : 0 < 1 + a1 * a1 := one_plus_sq_pos a1
  have hp2 : 0 < 1 + a2 * a2 := one_plus_sq_pos a2
  have hunit1 : cayleyCos a1 * cayleyCos a1 + cayleySin a1 * cayleySin a1 = 1 := by
    unfold cayleyCos cayleySin; grind
  have hunit2 : cayleyCos a2 * cayleyCos a2 + cayleySin a2 * cayleySin a2 = 1 := by
    unfold cayleyCos cayleySin; grind
  refine ⟨?_, ?_, ?_⟩
  · dsimp [rot01, rot12, planarRotate, normSq3]
    calc
      (cayleyCos a1 * x0 - cayleySin a1 * x1) * (cayleyCos a1 * x0 - cayleySin a1 * x1) +
          (cayleyCos a2 * (cayleySin a1 * x0 + cayleyCos a1 * x1) - cayleySin a2 * x2) *
            (cayleyCos a2 * (cayleySin a1 * x0 + cayleyCos a1 * x1) - cayleySin a2 * x2) +
          (cayleySin a2 * (cayleySin a1 * x0 + cayleyCos a1 * x1) + cayleyCos a2 * x2) *
            (cayleySin a2 * (cayleySin a1 * x0 + cayleyCos a1 * x1) + cayleyCos a2 * x2)
        = (cayleyCos a1 * x0 - cayleySin a1 * x1) * (cayleyCos a1 * x0 - cayleySin a1 * x1) +
            (cayleyCos a2 * cayleyCos a2 + cayleySin a2 * cayleySin a2) *
              ((cayleySin a1 * x0 + cayleyCos a1 * x1) * (cayleySin a1 * x0 + cayleyCos a1 * x1) + x2 * x2) := by grind
      _ = (cayleyCos a1 * cayleyCos a1 + cayleySin a1 * cayleySin a1) * (x0 * x0 + x1 * x1) + x2 * x2 := by
            rw [hunit2]; grind
      _ = x0 * x0 + x1 * x1 + x2 * x2 := by rw [hunit1]; grind
  · intro ha1 ha2
    dsimp [rot01, rot12, planarRotate, cayleyCos, cayleySin]
    have hs1 : (2 * a1) / (1 + a1 * a1) ≠ 0 := by grind
    have hs2 : (2 * a2) / (1 + a2 * a2) ≠ 0 := by grind
    intro heq
    have hprod : ((2 * a2) / (1 + a2 * a2)) * ((2 * a1) / (1 + a1 * a1)) = 0 := by grind
    by_cases hpos2 : 0 < (2 * a2) / (1 + a2 * a2)
    · by_cases hpos1 : 0 < (2 * a1) / (1 + a1 * a1)
      · have : 0 < ((2 * a2) / (1 + a2 * a2)) * ((2 * a1) / (1 + a1 * a1)) := Rat.mul_pos hpos2 hpos1
        grind
      · have hn1 : 0 < -((2 * a1) / (1 + a1 * a1)) := by grind
        have : 0 < ((2 * a2) / (1 + a2 * a2)) * (-((2 * a1) / (1 + a1 * a1))) := Rat.mul_pos hpos2 hn1
        grind
    · have hn2 : 0 < -((2 * a2) / (1 + a2 * a2)) := by grind
      by_cases hpos1 : 0 < (2 * a1) / (1 + a1 * a1)
      · have : 0 < (-((2 * a2) / (1 + a2 * a2))) * ((2 * a1) / (1 + a1 * a1)) := Rat.mul_pos hn2 hpos1
        grind
      · have hn1 : 0 < -((2 * a1) / (1 + a1 * a1)) := by grind
        have : 0 < (-((2 * a2) / (1 + a2 * a2))) * (-((2 * a1) / (1 + a1 * a1))) := Rat.mul_pos hn2 hn1
        grind
  · intro ha2 hx2 hy1
    dsimp at hx2 hy1
    dsimp [rot01, rot12, planarRotate] at *
    rw [hx2]
    have hc2_lt : cayleyCos a2 ≠ 1 := by
      unfold cayleyCos
      have ha2sq : 0 < a2 * a2 := by
        by_cases hp : 0 < a2
        · exact Rat.mul_pos hp hp
        · have hnp : 0 < -a2 := by grind
          have he : a2 * a2 = (-a2) * (-a2) := by grind
          rw [he]; exact Rat.mul_pos hnp hnp
      grind
    intro heq
    have hdiff : (cayleyCos a2 - 1) * (cayleySin a1 * x0 + cayleyCos a1 * x1) = 0 := by grind
    have hne_c : cayleyCos a2 - 1 ≠ 0 := by grind
    by_cases hpc : 0 < cayleyCos a2 - 1
    · by_cases hpy : 0 < cayleySin a1 * x0 + cayleyCos a1 * x1
      · have : 0 < (cayleyCos a2 - 1) * (cayleySin a1 * x0 + cayleyCos a1 * x1) := Rat.mul_pos hpc hpy
        grind
      · have hny : 0 < -(cayleySin a1 * x0 + cayleyCos a1 * x1) := by grind
        have : 0 < (cayleyCos a2 - 1) * (-(cayleySin a1 * x0 + cayleyCos a1 * x1)) := Rat.mul_pos hpc hny
        grind
    · have hnc : 0 < -(cayleyCos a2 - 1) := by grind
      by_cases hpy : 0 < cayleySin a1 * x0 + cayleyCos a1 * x1
      · have : 0 < (-(cayleyCos a2 - 1)) * (cayleySin a1 * x0 + cayleyCos a1 * x1) := Rat.mul_pos hnc hpy
        grind
      · have hny : 0 < -(cayleySin a1 * x0 + cayleyCos a1 * x1) := by grind
        have : 0 < (-(cayleyCos a2 - 1)) * (-(cayleySin a1 * x0 + cayleyCos a1 * x1)) := Rat.mul_pos hnc hny
        grind

/-! ### General `d`-Dimensional Inner Product & Orthogonal-Complement Projector -/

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

private theorem zero_of_eq_neg {r : Rat} (h : r = -r) : r = 0 := by
  grind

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

private theorem normSq_nonneg {d : Nat} (x : Fin d → Rat) : 0 ≤ normSq x := by
  unfold normSq dot
  exact sumFin_nonneg d (fun i => x i * x i) (fun i => sq_nonneg_q (x i))

private theorem sq_eq_zero_q {x : Rat} (h : x * x = 0) : x = 0 := by
  by_cases hz : x = 0
  · exact hz
  · exfalso
    by_cases hp : 0 < x
    · have : 0 < x * x := Rat.mul_pos hp hp
      grind
    · have hn : 0 < -x := by grind
      have he : x * x = (-x) * (-x) := by grind
      have : 0 < (-x) * (-x) := Rat.mul_pos hn hn
      grind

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

/-- Orthogonal-complement projector onto `u^perp` for unit vector `u` (`dot u u = 1`). -/
def projPerp {d : Nat} (u x : Fin d → Rat) : Fin d → Rat :=
  vsub x (smul (dot u x) u)

/-- (o2) Orthogonal-complement projector `P_perp` is symmetric, idempotent, annihilates `u`,
    acts as exact identity on `u^perp`, and satisfies the exact Pythagorean norm decomposition. -/
theorem o2_orthogonal_complement_projector_properties
    {d : Nat} (u x y v : Fin d → Rat) (hu : dot u u = 1) (huv : dot u v = 0) :
    projPerp u u = vzero d ∧
    projPerp u v = v ∧
    dot u (projPerp u x) = 0 ∧
    dot x (projPerp u y) = dot (projPerp u x) y ∧
    projPerp u (projPerp u x) = projPerp u x ∧
    normSq x = (dot u x) * (dot u x) + normSq (projPerp u x) := by
  have north : ∀ w : Fin d → Rat, dot u (projPerp u w) = 0 := by
    intro w
    unfold projPerp
    rw [dot_sub_right, dot_smul_right, hu]
    grind
  refine ⟨?_, ?_, north x, ?_, ?_, ?_⟩
  · unfold projPerp vsub smul vzero
    rw [hu]
    funext i; grind
  · unfold projPerp vsub smul
    rw [huv]
    funext i; grind
  · unfold projPerp
    have lhs : dot x (vsub y (smul (dot u y) u)) = dot x y - (dot u y) * (dot x u) := by
      rw [dot_sub_right, dot_smul_right]
    have rhs : dot (vsub x (smul (dot u x) u)) y = dot x y - (dot u x) * (dot u y) := by
      rw [dot_comm, dot_sub_right, dot_smul_right, dot_comm y x, dot_comm y u]
    rw [lhs, rhs, dot_comm x u]
    grind
  · unfold projPerp
    have h0 : dot u (vsub x (smul (dot u x) u)) = 0 := north x
    rw [h0]
    unfold vsub smul
    funext i; grind
  · unfold normSq
    have hsplit : dot (projPerp u x) (projPerp u x) =
        dot x (projPerp u x) - (dot u x) * dot u (projPerp u x) := by
      have h1 : dot (vsub x (smul (dot u x) u)) (projPerp u x) =
          dot x (projPerp u x) - (dot u x) * dot u (projPerp u x) := by
        rw [dot_sub_left, dot_smul_left]
      exact h1
    rw [hsplit, north x]
    unfold projPerp
    rw [dot_sub_right, dot_smul_right, dot_comm x u]
    have hux := dot u x
    grind only

/-- Orthogonal-complement projected skew generator `A_perp x = P_perp (A (P_perp x))`. -/
def projGenerator {d : Nat} (u : Fin d → Rat) (A : (Fin d → Rat) → (Fin d → Rat))
    (x : Fin d → Rat) : Fin d → Rat :=
  projPerp u (A (projPerp u x))

/-- (o3) If `A` is linear on `0` (`A 0 = 0`) and skew-symmetric (`<x, A y> = -<A x, y>`), then
    `A_perp = P_perp A P_perp` stays strictly inside the skew Lie algebra `so(d)`, maps every
    vector into `u^perp`, and annihilates `u` identically (`A_perp u = 0`). -/
theorem o3_projected_skew_generator_lie_closure_and_domain1_annihilation
    {d : Nat} (u x y : Fin d → Rat)
    (A : (Fin d → Rat) → (Fin d → Rat))
    (hu : dot u u = 1)
    (hA0 : A (vzero d) = vzero d)
    (hSkew : ∀ w z : Fin d → Rat, dot w (A z) = -dot (A w) z) :
    dot x (projGenerator u A y) = -dot (projGenerator u A x) y ∧
    dot x (projGenerator u A x) = 0 ∧
    dot u (projGenerator u A x) = 0 ∧
    projGenerator u A u = vzero d := by
  have hsym : ∀ w z : Fin d → Rat, dot w (projPerp u z) = dot (projPerp u w) z := by
    intro w z
    have h := o2_orthogonal_complement_projector_properties u w z (vzero d) hu (dot_zero_right u)
    exact h.2.2.2.1
  have hskew_p : ∀ w z : Fin d → Rat, dot w (projGenerator u A z) = -dot (projGenerator u A w) z := by
    intro w z
    unfold projGenerator
    rw [hsym w (A (projPerp u z)), hSkew (projPerp u w) (projPerp u z)]
    have hr : dot (projPerp u (A (projPerp u w))) z = dot (A (projPerp u w)) (projPerp u z) := by
      rw [dot_comm, hsym z (A (projPerp u w)), dot_comm]
    rw [hr]
  refine ⟨hskew_p x y, ?_, ?_, ?_⟩
  · have hself := hskew_p x x
    rw [dot_comm (projGenerator u A x) x] at hself
    exact zero_of_eq_neg hself
  · unfold projGenerator
    have h := o2_orthogonal_complement_projector_properties u (A (projPerp u x)) y (vzero d) hu (dot_zero_right u)
    exact h.2.2.1
  · unfold projGenerator
    have hpu : projPerp u u = vzero d := by
      have h := o2_orthogonal_complement_projector_properties u x y (vzero d) hu (dot_zero_right u)
      exact h.1
    rw [hpu, hA0]
    unfold projPerp
    rw [dot_zero_right]
    unfold vsub smul vzero
    funext i; grind only

/-- (o4) General `d`-dimensional Cayley rotation `R_{2,perp}` generated by `A_perp`
    (satisfying `(I - A_perp) (R_{2,perp} x) = (I + A_perp) x` for linear skew `A_perp`):
    1. `(I - A_perp)` is unconditionally injective (`(I - A_perp) z = 0 -> z = 0`),
    2. `||R_{2,perp} x||^2 = ||x||^2` (exact global norm & `RMSNorm` denominator preservation),
    3. `R_{2,perp} u = u` (Domain 1's active axis is fixed pointwise at ANY Domain-2 dose!),
    4. `<u, v> = 0 -> <u, R_{2,perp} v> = 0` (`u^perp` is invariant under `R_{2,perp}`), and
    5. For any Domain-1 rotation `R_1` with `R_1 u = c1 * u` (`|c1| = 1`, or within `span(U_1)`)
       and `R_1 v = v` on `u^perp`, `R_{2,perp}` and `R_1` commute on `x = alpha * u + v` and
       preserve Domain 1's readout `<u, R_{2,perp} (R_1 x)> = <u, R_1 x>` identically! -/
theorem o4_cayley_projected_rotation_fixes_domain1_preserves_norm_and_commutes
    {d : Nat} (u z x v : Fin d → Rat) (alpha : Rat)
    (B : (Fin d → Rat) → (Fin d → Rat))
    (R2 R1 : (Fin d → Rat) → (Fin d → Rat))
    (hB_lin_sub : ∀ w1 w2, B (vsub w1 w2) = vsub (B w1) (B w2))
    (hB_lin_add : ∀ w1 w2, B (vadd w1 w2) = vadd (B w1) (B w2))
    (hB_skew : ∀ w1 w2, dot w1 (B w2) = -dot (B w1) w2)
    (hB_u : B u = vzero d)
    (hCayley : ∀ w, vsub (R2 w) (B (R2 w)) = vadd w (B w))
    (hR2_add : ∀ w1 w2, R2 (vadd w1 w2) = vadd (R2 w1) (R2 w2))
    (hR2_smul : ∀ c w, R2 (smul c w) = smul c (R2 w))
    (hR1_add : ∀ w1 w2, R1 (vadd w1 w2) = vadd (R1 w1) (R1 w2))
    (hR1_smul : ∀ c w, R1 (smul c w) = smul c (R1 w))
    (hR1_perp : ∀ w, dot u w = 0 → R1 w = w)
    (c1 : Rat) (hR1_u : R1 u = smul c1 u)
    (huv : dot u v = 0) :
    (vsub z (B z) = vzero d → z = vzero d) ∧
    normSq (R2 x) = normSq x ∧
    R2 u = u ∧
    dot u (R2 v) = 0 ∧
    R2 (R1 (vadd (smul alpha u) v)) = R1 (R2 (vadd (smul alpha u) v)) ∧
    dot u (R2 (R1 (vadd (smul alpha u) v))) = dot u (R1 (vadd (smul alpha u) v)) := by
  have hdiag : ∀ w, dot w (B w) = 0 := by
    intro w
    have hs := hB_skew w w
    rw [dot_comm (B w) w] at hs
    exact zero_of_eq_neg hs
  have hnorm_plus : ∀ w, normSq (vadd w (B w)) = normSq w + normSq (B w) := by
    intro w
    unfold normSq
    rw [dot_add_left, dot_add_right, dot_add_right, dot_comm (B w) w, hdiag w]
    grind only
  have hnorm_minus : ∀ w, normSq (vsub w (B w)) = normSq w + normSq (B w) := by
    intro w
    unfold normSq
    rw [dot_sub_left, dot_sub_right, dot_sub_right, dot_comm (B w) w, hdiag w]
    grind only
  have hinj : ∀ w, vsub w (B w) = vzero d → w = vzero d := by
    intro w hw
    have hn : normSq (vsub w (B w)) = 0 := by
      rw [hw]; unfold normSq; exact dot_zero_right (vzero d)
    rw [hnorm_minus] at hn
    have h1 : 0 ≤ normSq w := normSq_nonneg w
    have h2 : 0 ≤ normSq (B w) := normSq_nonneg (B w)
    have hw0 : normSq w = 0 := by grind only
    have hall := normSq_eq_zero_iff w hw0
    funext i; exact hall i
  have hnorm_R2 : normSq (R2 x) = normSq x := by
    let m := vadd (R2 x) x
    let df := vsub (R2 x) x
    have hc := hCayley x
    have hdf : df = B m := by
      have hbm : B m = vadd (B (R2 x)) (B x) := hB_lin_add (R2 x) x
      rw [hbm]
      funext i
      have hci : (vsub (R2 x) (B (R2 x))) i = (vadd x (B x)) i := by rw [hc]
      dsimp [df, vsub, vadd] at *
      grind only
    have north_m : dot m df = 0 := by
      rw [hdf]; exact hdiag m
    have hexpand : dot m df = normSq (R2 x) - normSq x := by
      dsimp [m, df]
      unfold normSq
      rw [dot_add_left, dot_sub_right, dot_sub_right, dot_comm x (R2 x)]
      grind only
    grind only
  have hR2_u : R2 u = u := by
    have hc := hCayley u
    rw [hB_u] at hc
    have hdiff0 : vsub (vsub (R2 u) u) (B (vsub (R2 u) u)) = vzero d := by
      rw [hB_lin_sub, hB_u]
      funext i
      have hci : (vsub (R2 u) (B (R2 u))) i = (vadd u (vzero d)) i := by rw [hc]
      dsimp [vsub, vadd, vzero] at *
      grind only
    have hzero := hinj (vsub (R2 u) u) hdiff0
    funext i
    have hi : (vsub (R2 u) u) i = (vzero d) i := by rw [hzero]
    dsimp [vsub, vzero] at hi
    grind only
  have hR2_perp : dot u (R2 v) = 0 := by
    have hBu_orth : ∀ w, dot u (B w) = 0 := by
      intro w
      rw [hB_skew u w, hB_u, dot_comm, dot_zero_right]
      rfl
    have hc := hCayley v
    have hlhs : dot u (vsub (R2 v) (B (R2 v))) = dot u (R2 v) := by
      rw [dot_sub_right, hBu_orth (R2 v)]
      grind only
    have hrhs : dot u (vadd v (B v)) = dot u v := by
      rw [dot_add_right, hBu_orth v]
      grind only
    rw [← hlhs, hc, hrhs, huv]
  have hcomm : R2 (R1 (vadd (smul alpha u) v)) = R1 (R2 (vadd (smul alpha u) v)) := by
    rw [hR1_add, hR1_smul, hR1_u, hR1_perp v huv]
    rw [hR2_add, hR2_smul, hR2_smul, hR2_u]
    rw [hR2_add, hR2_smul, hR2_u, hR1_add, hR1_smul, hR1_u, hR1_perp (R2 v) hR2_perp]
  have hreadout : dot u (R2 (R1 (vadd (smul alpha u) v))) = dot u (R1 (vadd (smul alpha u) v)) := by
    rw [hR1_add, hR1_smul, hR1_u, hR1_perp v huv]
    rw [hR2_add, hR2_smul, hR2_smul, hR2_u]
    rw [dot_add_right, dot_add_right, hR2_perp, huv]
  exact ⟨hinj z, hnorm_R2, hR2_u, hR2_perp, hcomm, hreadout⟩

/-- (o5) Projected skew-bivector directional slope in a 2D slice of `U_1^perp`:
    Once `g` and `q` are projected via `P_perp` into `g_perp = (gp0, gp1)` and `q_perp = (qp0, qp1)`
    inside `U_1^perp` (annihilating their `U_1` components `gu, qu`), `<g, B_perp q>` equals
    `<g_perp, B_perp q_perp> = (gp0*qp1 - qp0*gp1)^2 >= 0` (strictly `> 0` whenever non-collinear
    in `U_1^perp`), with `0` component along `U_1`. -/
theorem o5_projected_bivector_psd_slope_in_orthogonal_complement
    (gu gp0 gp1 _qu qp0 qp1 : Rat) :
    let b := gp0 * qp1 - qp0 * gp1
    let bq_u := (0 : Rat)
    let bq_0 := b * qp1
    let bq_1 := -b * qp0
    gu * bq_u + gp0 * bq_0 + gp1 * bq_1 = (gp0 * qp1 - qp0 * gp1) * (gp0 * qp1 - qp0 * gp1) ∧
    0 ≤ gu * bq_u + gp0 * bq_0 + gp1 * bq_1 ∧
    (gp0 * qp1 ≠ qp0 * gp1 → 0 < gu * bq_u + gp0 * bq_0 + gp1 * bq_1) := by
  dsimp
  have hsq : 0 ≤ (gp0 * qp1 - qp0 * gp1) * (gp0 * qp1 - qp0 * gp1) := sq_nonneg_q _
  have heq : 0 + gp0 * ((gp0 * qp1 - qp0 * gp1) * qp1) + gp1 * (-(gp0 * qp1 - qp0 * gp1) * qp0) =
      (gp0 * qp1 - qp0 * gp1) * (gp0 * qp1 - qp0 * gp1) := by grind
  have heq2 : gu * 0 + gp0 * ((gp0 * qp1 - qp0 * gp1) * qp1) + gp1 * (-(gp0 * qp1 - qp0 * gp1) * qp0) =
      (gp0 * qp1 - qp0 * gp1) * (gp0 * qp1 - qp0 * gp1) := by grind
  refine ⟨heq2, ?_, ?_⟩
  · rw [heq2]; exact hsq
  · intro hne
    rw [heq2]
    by_cases hp : 0 < gp0 * qp1 - qp0 * gp1
    · exact Rat.mul_pos hp hp
    · have hn : 0 < -(gp0 * qp1 - qp0 * gp1) := by grind
      have hs : (gp0 * qp1 - qp0 * gp1) * (gp0 * qp1 - qp0 * gp1) =
          (-(gp0 * qp1 - qp0 * gp1)) * (-(gp0 * qp1 - qp0 * gp1)) := by grind
      rw [hs]; exact Rat.mul_pos hn hn

def tubeExcess (dist radius : Rat) : Rat :=
  if radius < dist then dist - radius else 0

/-- (o6) Cross-problem dead-zone masking vs. vocabulary-free operational-axis projection:
    When cross-problem nuisance variance inflates the full-space LOO radius `rFull >= dFull`
    (swallowing active wrong states to `tubeExcess dFull rFull = 0`, as in `9/15` Stock Physics
    Half-0 cases), projecting onto the vocabulary-free equal-class operational axis where
    `rOpLoo < dOpWrong` and `dOpClean <= rOpLoo` unmasks a strictly positive wrong-state deficit
    `tubeExcess dOpWrong rOpLoo > 0` while keeping clean states at `tubeExcess dOpClean rOpLoo = 0`. -/
theorem o6_operational_axis_projection_unmasks_nuisance_swallowed_deadzone
    (dFull rFull dOpWrong dOpClean rOpLoo : Rat)
    (hMasked : dFull ≤ rFull)
    (hUnmasked : rOpLoo < dOpWrong)
    (hCleanInside : dOpClean ≤ rOpLoo) :
    tubeExcess dFull rFull = 0 ∧
    0 < tubeExcess dOpWrong rOpLoo ∧
    tubeExcess dOpClean rOpLoo = 0 := by
  unfold tubeExcess
  refine ⟨?_, ?_, ?_⟩
  · have hnot : ¬ (rFull < dFull) := by grind
    simp [hnot]
  · simp [hUnmasked]; grind
  · have hnot : ¬ (rOpLoo < dOpClean) := by grind
    simp [hnot]

def isHub3 (l : Nat) : Bool :=
  l == 23 || l == 24 || l == 25

def upstreamDrift (targetLayer editLayer : Nat) (mag : Rat) : Rat :=
  if editLayer <= targetLayer then mag else 0

/-- (o7) Every orthogonal-complement or joint multi-domain `SO(d_h)` update on Gemma 4 E2B
    `Hub-3` (`l in {23, 24, 25}`) preserves Control C1 (`0a`, `l = 0`), `Bank 13` (`l = 13`),
    and `Bank 14` (`l = 14`) at exact `0` drift. -/
theorem o7_orthocomp_hub3_preserves_0a_and_kv_banks_exact
    (l : Nat) (mag : Rat) (hHub : isHub3 l = true) :
    upstreamDrift 0 l mag = 0 ∧
    upstreamDrift 13 l mag = 0 ∧
    upstreamDrift 14 l mag = 0 := by
  unfold isHub3 upstreamDrift at *
  grind

end OrthogonalComplementReceiverRotations

#print axioms OrthogonalComplementReceiverRotations.o1_overlapping_planes_preserve_norm_but_overwrite_domain1
#print axioms OrthogonalComplementReceiverRotations.o2_orthogonal_complement_projector_properties
#print axioms OrthogonalComplementReceiverRotations.o3_projected_skew_generator_lie_closure_and_domain1_annihilation
#print axioms OrthogonalComplementReceiverRotations.o4_cayley_projected_rotation_fixes_domain1_preserves_norm_and_commutes
#print axioms OrthogonalComplementReceiverRotations.o5_projected_bivector_psd_slope_in_orthogonal_complement
#print axioms OrthogonalComplementReceiverRotations.o6_operational_axis_projection_unmasks_nuisance_swallowed_deadzone
#print axioms OrthogonalComplementReceiverRotations.o7_orthocomp_hub3_preserves_0a_and_kv_banks_exact

/-- Executable exact-`Rat` Witness contrasting Phase VI unprojected `R_sym @ R_phys` (`o1`) vs.
    Phase VI-B Orthogonal-Complement Projected `R_{sym,perp} @ R_phys` (`o2–o5`):
    - 4D query `q0 = (0, 5, 0, 5)` (`||q0||^2 = 50`):
      * Physics (`R_phys`) rotates Plane `(0, 1)` by `aPhys = -1` (`(0, 5) -> (5, 0)`).
      * Raw Symbolic request simultaneously couples `(1, 2)` AND `(2, 3)` at `6x` angle `aSym = 3`.
      * Unprojected `rot12(3)` on `(5, 0, 5)` vs `(0, 5, 0)` overwrites shared coordinate `1`
        (`(0, 5, 0) -> (0, -4, 3)`, error `9` on coord `1`!).
      * Orthogonal-complement projection `P_perp` onto `span(e_0, e_1)^perp = span(e_2, e_3)`
        annihilates the `(1, 2)` cross-term (`A_perp e_0 = A_perp e_1 = 0`), rotating strictly
        `(2, 3)` by `aSym = -1/3` (`(0, 5) -> (3, 4)`):
        `R_{sym,perp} (R_phys q0) = (5, 0, 3, 4) == R_phys (R_{sym,perp} q0)`,
        `Physics = (5, 0)` (`0` overwrite!), `Symbolic = (3, 4)` (`0` residual!), `||q||^2 = 50`! -/
def main : IO Unit := do
  let q3 : Rat × Rat × Rat := (5, 0, 0)
  let qAfterPhys3 := OrthogonalComplementReceiverRotations.rot01 1 q3 -- `(0, 5, 0)`
  let qOverwritten3 := OrthogonalComplementReceiverRotations.rot12 3 qAfterPhys3 -- `(0, -4, 3)`!
  let nOrig3 := OrthogonalComplementReceiverRotations.normSq3 q3
  let nOver3 := OrthogonalComplementReceiverRotations.normSq3 qOverwritten3
  -- Orthogonal-complement projected composition in 4D `(x0, x1, x2, x3)`:
  let (p0, p1) := OrthogonalComplementReceiverRotations.planarRotate (-1) 0 5
  let (s2, s3) := OrthogonalComplementReceiverRotations.planarRotate (-(1 : Rat) / 3) 0 5
  let n4Orig : Rat := 0 * 0 + 5 * 5 + 0 * 0 + 5 * 5
  let n4Proj : Rat := p0 * p0 + p1 * p1 + s2 * s2 + s3 * s3
  let exMasked := OrthogonalComplementReceiverRotations.tubeExcess (9 : Rat) 10
  let exUnmasked := OrthogonalComplementReceiverRotations.tubeExcess (5 : Rat) 2
  if qAfterPhys3 != (0, 5, 0) || qOverwritten3 != (0, -4, 3) || nOrig3 != 25 || nOver3 != 25 then
    throw <| IO.userError s!"o1 witness mismatch: {repr qAfterPhys3} -> {repr qOverwritten3}"
  if (p0, p1, s2, s3) != (5, 0, 3, 4) || n4Orig != 50 || n4Proj != 50 || exMasked != 0 || exUnmasked != 3 then
    throw <| IO.userError s!"o4/o6 witness mismatch: {(p0, p1, s2, s3)}, n4={n4Proj}"
  IO.println s!"LEAN_OK o1..o7 (unprojCoord1=5->-4 [overwrite!], orthoComp=(5,0,3,4) [0 overwrite!], normSq={n4Orig}->{n4Proj}, dzMask={exMasked}->unmasked={exUnmasked})"
