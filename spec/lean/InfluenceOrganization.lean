/-
  Influence Organization ("The Stars, Not the Computational Trajectory"):
  Formal Specification, Counterexamples, Carrier-Filter Dominance, Co-Adapted Block Law,
  and Multi-Capability Zero-Interference Composition.

  Self-contained core Lean 4 (zero external imports, zero assumptions, zero escape hatches).
  Check proofs:    lean spec/lean/InfluenceOrganization.lean
  Run witness:     lean --run spec/lean/InfluenceOrganization.lean

  Formalizes the eight core mathematical results uniting `carbon-discovery` Stages 1A-5 (`38` experiments)
  and `researcher-challenger`'s `12` mechanism & receiver studies (`2026-12-12` Joint Deliberation):

    (m1) Woodbury/Wiener Universal Carrier Filter & Matched-Background-Drive Dominance:
         Exact identity `(M_bg + λ I) F_λ(x) = λ x` for `M_bg = σ² q qᵀ` (`‖q‖² = 1`),
         exact `100%` unit preservation on the orthogonal relational tangent space (`⟨q, x_⊥⟩ = 0`),
         and strict dominance over any unfiltered scalar magnitude control `c · ΔW` matched to
         equal realized background drive (`‖(c ΔW) x_⊥‖² < ‖(ΔW ∘ F_λ) x_⊥‖²`).
    (m2) Shared-KV Convex Attention DC Carrier Pass-Through vs Zero-Mean Cancellation:
         Convex attention (`∑ α_s = 1`) passes any constant DC carrier shift `v_s ↦ v_s + δ_DC`
         with gain `1` at every query token regardless of routing, whereas uniform background
         reading cancels any zero-mean relational write (`∑ δ_s = 0`).
    (m3) Discrete Token-ID PLE Shortcut Blindness Counterexample:
         A continuous upstream-state directional derivative `δ_u H(u, τ; ξ)` is identically equal
         between a clean relational operator `(A*, 0)` and a discrete token-ID PLE shortcut `(A*, B_ple)`
         whose lookup vanishes on training tokens `e(τ_train)` yet fires on unseen surface tokens
         `e(τ_unseen)` — proving why continuous fixed-history state sensitivity alone cannot detect
         token-indexed PLE memorization (`Harmony v2` `3/16` vs `hv2_433_no_ple` `9/16`) and why
         token-ID PLE parameters must stay frozen (`B_ple = 0`) during capability training.
    (m4) Intra-Block Co-Adapted Factor Severance Counterexample:
         When inner and outer block factors `(W_out,0 + ΔW_out)(W_in,0 + ΔW_in) = T*` co-adapt jointly,
         post-hoc resetting `ΔW_in ↦ 0` (`hv2_70mat_only`) leaves exact cross-term error
         `-(W_out,0 + ΔW_out) ΔW_in x`, demonstrating an explicit witness where half-block severance
         is strictly worse than both the joint co-adapted block and unedited Stock.
    (m5) Intra-Trajectory Relational Transition Target ("Stars, Not Trajectory"):
         Reconstructing active target `z_i*(t_act) = z_i(t_pre) + (z_j^clean(t_act) - z_j^clean(t_pre))`
         cancels donor prompt nuisance `η_j` identically and recovers trace `i`'s exact true
         post-operation state `η_i + s_pre + r*`, whereas direct cross-prompt donor matching
         injects `‖η_j - η_i‖² > 0`.
    (m6) Cross-Whitened Multi-Capability Additive Composition:
         When `ΔW_A` and `ΔW_B` are mutually cross-whitened (`ΔW_B x_A = 0`, `ΔW_A x_B = 0`, and
         both annihilate background carrier `q_bg`), `W_0 + ΔW_A + ΔW_B` executes both capabilities
         simultaneously with exact zero cross-domain interference and zero background drift.
    (m7) Unified 0-PLE Carrier-Fisher Relational Influence Gauss-Newton:
         `H_star = J_relᵀ J_rel + β_bg J_bgᵀ J_bg + β_c J_cᵀ J_c + λ D_floor⁻¹` has exact zero
         gradient when relational discrepancy vanishes, is strictly positive-definite for `λ > 0`,
         and guarantees strict downhill descent `<g_rel, d*> < 0` for every nonzero `g_rel`.
    (m8) Separation of Output Admissibility from Input Conditioning (Blended Counterexample vs Idempotent Relational Tube):
         Formalizes Round 2B's exact fixed-point defect of soft output mixing `g_blend(x) = (1 - p) s + clip(p x, p c - r, p c + r)`
         (`0 < p < 1` pulls valid inside transitions `x ≠ s` toward Stock by `(1 - p)(s - x) ≠ 0`, and outside leaves positive
         excess `(1 - p)(p(s - c) - r) > 0` where target refresh stalls permanently at `g_blend(x₁) = x₁`), and proves that
         dropping left-hand output filtering (`P_out = I`) in favor of the Unfiltered Relational Dead-Zone Tube
         `g_tube(c, r, x) = clip(x, c - r, c + r)` (`r ≥ 0`) leaves every valid inside transition fixed (`g_tube(c, r, x) = x`),
         has zero excess everywhere (`c - r ≤ g_tube(c, r, x) ≤ c + r`), and is idempotent (`g_tube(c, r, g_tube(c, r, x)) = g_tube(c, r, x)`).
    (m9) Simplex Donor-Mean Centering Invariance & Gram Trace Conditioning Reduction (`project_convex_hull_batch`):
         Centering donors `D_r' = D_r - μ` and query `x' = x - μ` leaves the convex-hull residual and squared Euclidean objective
         identically invariant at every `α ∈ Δ^{k-1}` (`∑ α_r = 1`), while removing the common-mode rank-1 energy `(∑ 1) · ‖μ‖² ≥ 0`
         from the donor Gram trace (`∑_r ‖D_r‖² = ∑_r ‖D_r - μ‖² + k ‖μ‖²`).
    (m10) Strict Fold-Isolated Trace-Ratio Cohort-Scale Invariance & `P_in` Double-Counting Inflation (`Track I-A` vs `carbon_test6` Arm 3):
         Any positive cohort/fold rescaling `α > 0` of a fold's Clean or Background Fisher energy cancels identically in
         `β_scaled · (α E) = β_raw · E`, whereas pre-filtering `J` by an input projector `P_in` that shrinks clean/background
         curvature more strongly than diverging-wrong curvature (`0 < γ_c < γ_w`) strictly inflates the trace-ratio multiplier
         (`β_filtered > β_unfiltered`), proving why `P_in = I` + explicit `(Turn, Gain)` `Clean + Prose-8 Fisher` avoids double-counting.
    (m11) Sublayer Output-Only 0-ULP Pre-Cache Equivalence (`tensor_scope = "core69_output_only"`):
         When upstream block weights `φ₀` are held fixed and only the sublayer output matrix `W` varies, evaluating
         `b_fast(W) = b_off + post(W, h₀)` from pre-cached `(h₀, b_off)` equals the full native-anchored forward map identically
         for every `W`, and recovers `b_fast(W₀) = m_nat` (`r_c(W₀) = 0, r_bg(W₀) = 0`) identically at the pass-start base `W₀`.
-/

namespace InfluenceOrganization

/-! ## Exact rational vector & matrix primitives over `Fin n → Rat` -/

abbrev Vec (n : Nat) := Fin n → Rat
abbrev Mat (m n : Nat) := Fin m → Fin n → Rat

def vsum : {n : Nat} → (Fin n → Rat) → Rat
  | 0, _ => 0
  | n + 1, f => vsum (fun i : Fin n => f i.castSucc) + f (Fin.last n)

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

theorem vsum_zero {n : Nat} : vsum (fun _ : Fin n => (0 : Rat)) = 0 := by
  have := vsum_lin2 (fun _ : Fin n => (0 : Rat)) (fun _ => 0) (fun _ => 0) 0 0 (fun _ => by grind)
  rw [this]; grind

theorem vsum_add {n : Nat} (f g : Fin n → Rat) : vsum (fun i => f i + g i) = vsum f + vsum g := by
  rw [vsum_lin2 (fun i => f i + g i) f g 1 1 (fun _ => by grind)]; grind

theorem vsum_smul {n : Nat} (c : Rat) (f : Fin n → Rat) : vsum (fun i => c * f i) = c * vsum f := by
  rw [vsum_lin2 (fun i => c * f i) f f c 0 (fun _ => by grind)]; grind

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

theorem vsum_pos_of_nonneg_of_pos :
    ∀ {n : Nat} (f : Fin n → Rat), (∀ i, 0 ≤ f i) → ∀ i, 0 < f i → 0 < vsum f
  | 0, _, _, i, _ => Fin.elim0 i
  | n + 1, f, hf, i, hi => by
      show 0 < vsum (fun t : Fin n => f t.castSucc) + f (Fin.last n)
      refine Fin.lastCases ?_ ?_ i hi
      · intro hlast
        have hsub := vsum_nonneg (fun t : Fin n => f t.castSucc) (fun t => hf t.castSucc)
        grind
      · intro j hj
        have hsub := vsum_pos_of_nonneg_of_pos (fun t : Fin n => f t.castSucc)
          (fun t => hf t.castSucc) j hj
        have hlast := hf (Fin.last n)
        grind

def vzero {n : Nat} : Vec n := fun _ => 0
def vadd {n : Nat} (u v : Vec n) : Vec n := fun i => u i + v i
def vsub {n : Nat} (u v : Vec n) : Vec n := fun i => u i - v i
def vsmul {n : Nat} (c : Rat) (u : Vec n) : Vec n := fun i => c * u i
def dot {n : Nat} (u v : Vec n) : Rat := vsum (fun i => u i * v i)
def normSq {n : Nat} (u : Vec n) : Rat := dot u u

def matVec {m n : Nat} (A : Mat m n) (x : Vec n) : Vec m :=
  fun i => vsum (fun j => A i j * x j)

def matT {m n : Nat} (A : Mat m n) : Mat n m :=
  fun j i => A i j

def matAdd {m n : Nat} (A B : Mat m n) : Mat m n :=
  fun i j => A i j + B i j

def matSmul {m n : Nat} (c : Rat) (A : Mat m n) : Mat m n :=
  fun i j => c * A i j

def matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) : Mat m n :=
  fun i j => vsum (fun r => A i r * B r j)

theorem normSq_nonneg {n : Nat} (u : Vec n) : 0 ≤ normSq u :=
  vsum_nonneg (fun i => u i * u i) (fun i => sq_nonneg (u i))

theorem normSq_pos_of_nonzero {n : Nat} (u : Vec n) (i : Fin n) (hi : u i ≠ 0) : 0 < normSq u :=
  vsum_pos_of_nonneg_of_pos (fun j => u j * u j) (fun j => sq_nonneg (u j)) i (sq_pos_of_ne_zero hi)

theorem dot_smul_left {n : Nat} (c : Rat) (u v : Vec n) : dot (vsmul c u) v = c * dot u v := by
  unfold dot vsmul
  rw [← vsum_smul]
  exact vsum_congr _ _ (fun _ => by grind)

theorem dot_comm {n : Nat} (u v : Vec n) : dot u v = dot v u :=
  vsum_congr _ _ (fun _ => by grind)

theorem dot_smul_right {n : Nat} (c : Rat) (u v : Vec n) : dot u (vsmul c v) = c * dot u v := by
  rw [dot_comm, dot_smul_left, dot_comm]

theorem normSq_smul {n : Nat} (c : Rat) (u : Vec n) : normSq (vsmul c u) = (c * c) * normSq u := by
  unfold normSq
  rw [dot_smul_left, dot_smul_right]
  grind

theorem matVec_smul {m n : Nat} (A : Mat m n) (c : Rat) (x : Vec n) :
    matVec A (vsmul c x) = vsmul c (matVec A x) := by
  funext i
  unfold matVec vsmul
  rw [← vsum_smul]
  exact vsum_congr _ _ (fun _ => by grind)

theorem matSmul_matVec {m n : Nat} (c : Rat) (A : Mat m n) (x : Vec n) :
    matVec (matSmul c A) x = vsmul c (matVec A x) := by
  funext i
  unfold matVec matSmul vsmul
  rw [← vsum_smul]
  exact vsum_congr _ _ (fun _ => by grind)

theorem matAdd_matVec {m n : Nat} (A B : Mat m n) (x : Vec n) :
    matVec (matAdd A B) x = vadd (matVec A x) (matVec B x) := by
  funext i
  unfold matVec matAdd vadd
  rw [← vsum_add]
  exact vsum_congr _ _ (fun _ => by grind)

theorem matVec_sub {m n : Nat} (A : Mat m n) (x y : Vec n) :
    matVec A (vsub x y) = vsub (matVec A x) (matVec A y) := by
  funext i
  unfold matVec vsub
  rw [vsum_lin2 (fun j => A i j * (x j - y j)) (fun j => A i j * x j) (fun j => A i j * y j) 1 (-1)
        (fun _ => by grind)]
  grind

/-! ## Section (m1): Woodbury/Wiener Universal Carrier Filter & Matched-Background-Drive Dominance -/

/-- Rank-1 carrier input filter `F_λ(x) = x - (σ² / (σ² + λ)) ⟨q, x⟩ q`. -/
def carrierInputFilter {n : Nat} (q : Vec n) (sigmaSq lam : Rat) (x : Vec n) : Vec n :=
  let w := sigmaSq / (sigmaSq + lam)
  vsub x (vsmul (w * dot q x) q)

/-- Regularized background covariance action `(M_bg + λ I) z = σ² ⟨q, z⟩ q + λ z`. -/
def regCarrierCovApply {n : Nat} (q : Vec n) (sigmaSq lam : Rat) (z : Vec n) : Vec n :=
  vadd (vsmul (sigmaSq * dot q z) q) (vsmul lam z)

/-- Right-filtered weight update `(ΔW ∘ F_λ)(x) = ΔW (F_λ x)`. -/
def applyCarrierFilteredEdit {m n : Nat} (dW : Mat m n) (q : Vec n) (sigmaSq lam : Rat) (x : Vec n) : Vec m :=
  matVec dW (carrierInputFilter q sigmaSq lam x)

/-- Theorem (m1a): Exact Woodbury/Wiener matrix-inverse identity
    `(M_bg + λ I) (F_λ x) = λ x` whenever `‖q‖² = 1` and `σ² + λ ≠ 0`. -/
theorem woodbury_wiener_carrier_filter_exact {n : Nat}
    (q : Vec n) (sigmaSq lam : Rat) (hq : dot q q = 1) (hden : sigmaSq + lam ≠ 0) (x : Vec n) :
    regCarrierCovApply q sigmaSq lam (carrierInputFilter q sigmaSq lam x) = vsmul lam x := by
  have hdot : dot q (carrierInputFilter q sigmaSq lam x) = (lam / (sigmaSq + lam)) * dot q x := by
    unfold carrierInputFilter dot vsub vsmul
    rw [vsum_lin2
          (fun i => q i * (x i - sigmaSq / (sigmaSq + lam) * vsum (fun j => q j * x j) * q i))
          (fun i => q i * x i)
          (fun i => q i * q i)
          1
          (-(sigmaSq / (sigmaSq + lam) * vsum (fun j => q j * x j)))
          (fun _ => by grind)]
    have hqq : vsum (fun i => q i * q i) = 1 := hq
    rw [hqq]
    grind
  funext i
  unfold regCarrierCovApply
  rw [hdot]
  unfold carrierInputFilter vadd vsub vsmul
  grind

/-- Theorem (m1b): Along the universal carrier `q` (`‖q‖² = 1`), the filter attenuates firing by
    `c = λ / (σ² + λ)`, while on every quiet relational tangent `x_⊥` (`⟨q, x_⊥⟩ = 0`), it preserves
    the edit output at `100%` unit strength (`(ΔW ∘ F_λ) x_⊥ = ΔW x_⊥`). -/
theorem carrier_filter_attenuates_carrier_and_preserves_quiet {m n : Nat}
    (dW : Mat m n) (q : Vec n) (sigmaSq lam : Rat)
    (hq : dot q q = 1) (hden : sigmaSq + lam ≠ 0)
    (xPerp : Vec n) (hperp : dot q xPerp = 0) :
    applyCarrierFilteredEdit dW q sigmaSq lam q = vsmul (lam / (sigmaSq + lam)) (matVec dW q)
    ∧ applyCarrierFilteredEdit dW q sigmaSq lam xPerp = matVec dW xPerp := by
  constructor
  · have hfq : carrierInputFilter q sigmaSq lam q = vsmul (lam / (sigmaSq + lam)) q := by
      funext j
      unfold carrierInputFilter vsub vsmul
      rw [hq]
      grind
    unfold applyCarrierFilteredEdit
    rw [hfq, matVec_smul]
  · have hfp : carrierInputFilter q sigmaSq lam xPerp = xPerp := by
      funext j
      unfold carrierInputFilter vsub vsmul
      rw [hperp]
      grind
    unfold applyCarrierFilteredEdit
    rw [hfp]

/-- Theorem (m1c) [Answering Challenge 2]: Let `ΔW_scalar = c · ΔW` with `c = λ / (σ² + λ)` be the
    unfiltered scalar magnitude control scaled to IDENTICALLY EQUAL realized background drive along `q`
    (`‖ΔW_scalar q‖² = ‖(ΔW ∘ F_λ) q‖²`). Whenever `σ² > 0`, `λ > 0`, and `ΔW x_⊥ ≠ 0` on a quiet
    relational input `x_⊥` (`⟨q, x_⊥⟩ = 0`), the carrier-filtered edit achieves strictly greater
    task-conditioned relational response than the matched-background-drive scalar control! -/
theorem carrier_filter_strictly_dominates_matched_bg_scalar {m n : Nat}
    (dW : Mat m n) (q : Vec n) (sigmaSq lam : Rat)
    (hq : dot q q = 1) (hsig : 0 < sigmaSq) (hlam : 0 < lam)
    (xPerp : Vec n) (hperp : dot q xPerp = 0)
    (i0 : Fin m) (hact : (matVec dW xPerp) i0 ≠ 0) :
    let c := lam / (sigmaSq + lam)
    let dW_scalar := matSmul c dW
    normSq (matVec dW_scalar q) = normSq (applyCarrierFilteredEdit dW q sigmaSq lam q)
    ∧ normSq (matVec dW_scalar xPerp) < normSq (applyCarrierFilteredEdit dW q sigmaSq lam xPerp) := by
  intro c dW_scalar
  have hden : sigmaSq + lam ≠ 0 := by grind
  have ⟨h_car, h_quiet⟩ := carrier_filter_attenuates_carrier_and_preserves_quiet dW q sigmaSq lam hq hden xPerp hperp
  constructor
  · rw [matSmul_matVec, h_car]
  · rw [matSmul_matVec, h_quiet, normSq_smul]
    have hpos_norm : 0 < normSq (matVec dW xPerp) := normSq_pos_of_nonzero (matVec dW xPerp) i0 hact
    have hsum_pos : 0 < sigmaSq + lam := by grind
    have hinv_pos : 0 < (1 : Rat) / (sigmaSq + lam) := by
      by_cases hp : 0 < (1 : Rat) / (sigmaSq + lam)
      · exact hp
      · exfalso
        have hle : 0 ≤ -((1 : Rat) / (sigmaSq + lam)) := by grind
        have hprod : 0 ≤ (sigmaSq + lam) * (-((1 : Rat) / (sigmaSq + lam))) :=
          Rat.mul_nonneg (by grind) hle
        have hone : (sigmaSq + lam) * (-((1 : Rat) / (sigmaSq + lam))) = -1 := by grind
        rw [hone] at hprod
        grind
    have hc_pos : 0 < c := by
      have heq : c = lam * ((1 : Rat) / (sigmaSq + lam)) := by unfold c; grind
      rw [heq]; exact Rat.mul_pos hlam hinv_pos
    have hc_lt1 : c < 1 := by
      have hdiff_c : 1 - c = sigmaSq * ((1 : Rat) / (sigmaSq + lam)) := by unfold c; grind
      have h1mc : 0 < 1 - c := by rw [hdiff_c]; exact Rat.mul_pos hsig hinv_pos
      grind
    have hcsq_lt1 : c * c < 1 := by
      have hm1 : c * c < 1 * c := Rat.mul_lt_mul_of_pos_right hc_lt1 hc_pos
      grind
    have hdiff_pos : 0 < (1 - c * c) * normSq (matVec dW xPerp) :=
      Rat.mul_pos (by grind) hpos_norm
    grind

/-! ## Section (m2): Shared-KV Convex Attention DC Carrier Pass-Through vs Zero-Mean Cancellation -/

/-- Weighted convex attention value read `∑_s α_s v_s`. -/
def attnMix {s d : Nat} (alpha : Fin s → Rat) (vals : Fin s → Vec d) : Vec d :=
  fun j => vsum (fun k => alpha k * vals k j)

/-- Theorem (m2): Under any convex attention distribution (`∑_s α_s = 1`):
    (1) adding a constant DC carrier shift `δ_DC` to every bank value shifts the retrieved value
        by `100%` of `δ_DC` at every query token regardless of attention weights `α`, while
    (2) under uniform background reading (`α_s = w`), any zero-sum relational write (`∑_s δ_s = 0`)
        cancels identically to `0`. -/
theorem convex_attention_dc_pass_vs_zero_mean_cancel {s d : Nat}
    (alpha : Fin s → Rat) (hconv : vsum alpha = 1)
    (vals : Fin s → Vec d) (deltaDC : Vec d)
    (w : Rat) (deltas : Fin s → Vec d)
    (hzero : ∀ j : Fin d, vsum (fun k => deltas k j) = 0) :
    attnMix alpha (fun k => vadd (vals k) deltaDC) = vadd (attnMix alpha vals) deltaDC
    ∧ attnMix (fun _ => w) deltas = vzero := by
  constructor
  · funext j
    unfold attnMix vadd
    rw [vsum_lin2
          (fun k => alpha k * (vals k j + deltaDC j))
          (fun k => alpha k * vals k j)
          (fun k => alpha k)
          1
          (deltaDC j)
          (fun _ => by grind)]
    rw [hconv]
    grind
  · funext j
    unfold attnMix vzero
    show vsum (fun k => w * deltas k j) = 0
    rw [vsum_smul, hzero j]
    grind

/-! ## Section (m3): Discrete Token-ID PLE Shortcut Blindness Counterexample -/

/-- Block operator combining continuous upstream state map `A u` and discrete token-ID PLE map `B e_τ`. -/
def blockWithPLE {m n p : Nat} (A : Mat m n) (B : Mat m p) (u : Vec n) (eTok : Vec p) : Vec m :=
  vadd (matVec A u) (matVec B eTok)

/-- Continuous upstream-state directional derivative `H(u + ξ, τ) - H(u, τ)` (exact for affine/linear tangent). -/
def upstreamDirectionalDeriv {m n p : Nat} (A : Mat m n) (B : Mat m p) (u xi : Vec n) (eTok : Vec p) : Vec m :=
  vsub (blockWithPLE A B (vadd u xi) eTok) (blockWithPLE A B u eTok)

/-- Theorem (m3) [Counterexample 1]: Suppose `B_ple` vanishes on training token embedding `eTrain`
    (`B_ple eTrain = 0`) but fires non-trivially on unseen surface token `eUnseen` (`(B_ple eUnseen) i0 ≠ 0`).
    Then `(A, B_ple)` and `(A, 0)`:
      (1) have IDENTICAL outputs on training tokens for all `u`,
      (2) have IDENTICAL continuous upstream-state directional derivatives `δ_u H(u, τ; ξ) = A ξ`
          on ALL tokens `eAny` and ALL perturbations `ξ`, YET
      (3) diverge strictly (`‖H_ple - H_clean‖² > 0`) on unseen surface token `eUnseen`! -/
theorem continuous_upstream_jacobian_blind_to_discrete_ple_shortcut {m n p : Nat}
    (A : Mat m n) (Bple : Mat m p)
    (eTrain eUnseen : Vec p)
    (htrain : matVec Bple eTrain = vzero)
    (i0 : Fin m) (hunseen : (matVec Bple eUnseen) i0 ≠ 0) :
    let Bzero : Mat m p := fun _ _ => 0
    (∀ u : Vec n, blockWithPLE A Bple u eTrain = blockWithPLE A Bzero u eTrain)
    ∧ (∀ (u xi : Vec n) (eAny : Vec p),
        upstreamDirectionalDeriv A Bple u xi eAny = upstreamDirectionalDeriv A Bzero u xi eAny)
    ∧ (∀ u : Vec n, 0 < normSq (vsub (blockWithPLE A Bple u eUnseen) (blockWithPLE A Bzero u eUnseen))) := by
  intro Bzero
  have hb0 : ∀ e : Vec p, matVec Bzero e = vzero := by
    intro e; funext i; unfold matVec Bzero vzero
    have : (fun j : Fin p => (0 : Rat) * e j) = (fun _ => 0) := by funext j; grind
    rw [this]; exact vsum_zero
  refine ⟨?_, ?_, ?_⟩
  · intro u
    unfold blockWithPLE
    rw [htrain, hb0 eTrain]
  · intro u xi eAny
    funext i
    unfold upstreamDirectionalDeriv blockWithPLE vsub vadd matVec
    rw [vsum_lin2
          (fun j => A i j * (u j + xi j))
          (fun j => A i j * u j)
          (fun j => A i j * xi j)
          1 1 (fun _ => by grind)]
    grind
  · intro u
    have hdiff : vsub (blockWithPLE A Bple u eUnseen) (blockWithPLE A Bzero u eUnseen) = matVec Bple eUnseen := by
      unfold blockWithPLE
      rw [hb0 eUnseen]
      funext i; unfold vsub vadd vzero; grind
    rw [hdiff]
    exact normSq_pos_of_nonzero (matVec Bple eUnseen) i0 hunseen

/-! ## Section (m4): Intra-Block Co-Adapted Factor Severance Counterexample -/

/-- Concrete 1D/scalar co-adapted 2-factor block `(w_out0 + dw_out) * (w_in0 + dw_in) * x` witness:
    Suppose Stock has `w_out0 = 1, w_in0 = 1` (product `1`), true relational operator is `t_star = 1`
    under rotated internal representation or `t_star = 2` achieved jointly by `dw_out = 3, dw_in = -1/2`
    so `(1 + 3) * (1 - 1/2) = 4 * (1/2) = 2 = t_star` (`0` joint error vs Stock error `(1 - 2)² = 1`).
    Severing `dw_in ↦ 0` post-hoc (`hv2_70mat_only`) gives `(1 + 3) * 1 = 4`, error `(4 - 2)² = 4 > 1`
    — FOUR TIMES worse than unedited Stock despite zero joint co-adapted error! -/
theorem coadapted_factor_severance_breaks_joint_repair :
    let wOut0 : Rat := 1
    let wIn0  : Rat := 1
    let tStar : Rat := 2
    let dwOut : Rat := 3
    let dwIn  : Rat := -(1 / 2)
    let errJoint   := ((wOut0 + dwOut) * (wIn0 + dwIn) - tStar) * ((wOut0 + dwOut) * (wIn0 + dwIn) - tStar)
    let errStock   := (wOut0 * wIn0 - tStar) * (wOut0 * wIn0 - tStar)
    let errSevered := ((wOut0 + dwOut) * wIn0 - tStar) * ((wOut0 + dwOut) * wIn0 - tStar)
    errJoint = 0 ∧ errStock < errSevered := by
  grind

/-- General algebraic cross-term identity for co-adapted 2-factor matrix blocks `(W_out0 + dW_out)(W_in0 + dW_in)`. -/
theorem coadapted_matrix_severance_exact_residual {m k n : Nat}
    (Wout0 dWout : Mat m k) (Win0 dWin : Mat k n) (x : Vec n) :
    vsub (matVec (matAdd Wout0 dWout) (matVec Win0 x))
         (matVec (matAdd Wout0 dWout) (matVec (matAdd Win0 dWin) x))
    = vsub vzero (matVec (matAdd Wout0 dWout) (matVec dWin x)) := by
  have hdiff_in : vsub (matVec Win0 x) (matVec (matAdd Win0 dWin) x) = vsmul (-1) (matVec dWin x) := by
    rw [matAdd_matVec]
    funext r; unfold vsub vadd vsmul; grind
  rw [← matVec_sub, hdiff_in, matVec_smul]
  funext i; unfold vsub vzero vsmul; grind

/-! ## Section (m5): Intra-Trajectory Relational Transition Target ("Stars, Not Trajectory") -/

/-- Theorem (m5): Suppose trace `i` has prompt-specific baseline nuisance `η_i` and donor `j` has
    nuisance `η_j`, with shared setup `s_pre` and true relational transition `r*`:
      `z_i(t_pre) = η_i + s_pre`,  `z_j^clean(t_pre) = η_j + s_pre`,  `z_j^clean(t_act) = η_j + s_pre + r*`,
    and trace `i`'s true post-operation state is `z_i^true(t_act) = η_i + s_pre + r*`.
    Then:
      (1) The Intra-Trajectory Relational Transition Target
            `z_i^rel := z_i(t_pre) + (z_j^clean(t_act) - z_j^clean(t_pre))`
          equals `z_i^true(t_act)` with EXACT ZERO error (`0`) for every `η_i, η_j`, whereas
      (2) Direct cross-prompt donor state matching `z_j^clean(t_act)` suffers positive nuisance error
          `‖z_j^clean(t_act) - z_i^true(t_act)‖² = ‖η_j - η_i‖² > 0` whenever `η_j ≠ η_i`. -/
theorem intra_trajectory_relational_target_cancels_prompt_nuisance {d : Nat}
    (etaI etaJ sPre rStar : Vec d) (k0 : Fin d) (hdiff : etaJ k0 ≠ etaI k0) :
    let zI_pre     := vadd etaI sPre
    let zJ_pre     := vadd etaJ sPre
    let zJ_act     := vadd (vadd etaJ sPre) rStar
    let zI_trueAct := vadd (vadd etaI sPre) rStar
    let zI_relTgt  := vadd zI_pre (vsub zJ_act zJ_pre)
    normSq (vsub zI_relTgt zI_trueAct) = 0
    ∧ normSq (vsub zJ_act zI_trueAct) = normSq (vsub etaJ etaI)
    ∧ 0 < normSq (vsub zJ_act zI_trueAct) := by
  intro zI_pre zJ_pre zJ_act zI_trueAct zI_relTgt
  have hrel_zero : vsub zI_relTgt zI_trueAct = vzero := by
    funext idx; unfold zI_relTgt zI_pre zJ_act zJ_pre zI_trueAct vadd vsub vzero; grind
  have hdirect : vsub zJ_act zI_trueAct = vsub etaJ etaI := by
    funext idx; unfold zJ_act zI_trueAct vadd vsub; grind
  refine ⟨?_, congrArg normSq hdirect, ?_⟩
  · rw [hrel_zero]; unfold normSq dot vzero
    have : (fun idx : Fin d => (0 : Rat) * 0) = (fun _ => 0) := by funext _; grind
    rw [this]; exact vsum_zero
  · rw [hdirect]
    exact normSq_pos_of_nonzero (vsub etaJ etaI) k0 (by unfold vsub; grind)

/-! ## Section (m6): Cross-Whitened Multi-Capability Additive Composition -/

/-- Theorem (m6): If capability edits `ΔW_A` and `ΔW_B` are mutually cross-whitened and carrier-whitened
    (`ΔW_B x_A = 0`, `ΔW_A x_B = 0`, `ΔW_A q_bg = 0`, `ΔW_B q_bg = 0`), then the single additively
    composed weight matrix `W_0 + ΔW_A + ΔW_B` reproduces `(W_0 + ΔW_A)` on domain `A`,
    `(W_0 + ΔW_B)` on domain `B`, and `W_0` on universal background `q_bg` with ZERO interference. -/
theorem cross_whitened_additive_composition_zero_interference {m n : Nat}
    (W0 dWA dWB : Mat m n) (xA xB qBg : Vec n)
    (hBA : matVec dWB xA = vzero)
    (hAB : matVec dWA xB = vzero)
    (hAbg : matVec dWA qBg = vzero)
    (hBbg : matVec dWB qBg = vzero) :
    let Wcomp := matAdd (matAdd W0 dWA) dWB
    matVec Wcomp xA = matVec (matAdd W0 dWA) xA
    ∧ matVec Wcomp xB = matVec (matAdd W0 dWB) xB
    ∧ matVec Wcomp qBg = matVec W0 qBg := by
  intro Wcomp
  refine ⟨?_, ?_, ?_⟩
  · unfold Wcomp
    rw [matAdd_matVec, hBA]
    funext i; unfold vadd vzero; grind
  · unfold Wcomp
    rw [matAdd_matVec, matAdd_matVec, matAdd_matVec, hAB]
    funext i; unfold vadd vzero; grind
  · unfold Wcomp
    rw [matAdd_matVec, matAdd_matVec, hAbg, hBbg]
    funext i; unfold vadd vzero; grind

/-! ## Section (m7): Unified 0-PLE Carrier-Fisher Relational Influence Gauss-Newton -/

/-- Quadratic form `⟨d, H_star d⟩ = ‖J_rel d‖² + β_bg ‖J_bg d‖² + β_c ‖J_c d‖² + λ ∑ w_i d_i²`
    where `w_i = 1 / D_floor,i > 0`. -/
def starHessianQuad {p r b c : Nat}
    (Jrel : Mat r p) (Jbg : Mat b p) (Jc : Mat c p)
    (betaBg betaC lam : Rat) (invDfloor : Vec p) (d : Vec p) : Rat :=
  normSq (matVec Jrel d)
  + betaBg * normSq (matVec Jbg d)
  + betaC * normSq (matVec Jc d)
  + lam * vsum (fun i => invDfloor i * (d i * d i))

/-- Operator application `H_star d = J_relᵀ J_rel d + β_bg J_bgᵀ J_bg d + β_c J_cᵀ J_c d + λ D_floor⁻¹ d`. -/
def starHessianApply {p r b c : Nat}
    (Jrel : Mat r p) (Jbg : Mat b p) (Jc : Mat c p)
    (betaBg betaC lam : Rat) (invDfloor : Vec p) (d : Vec p) : Vec p :=
  fun i =>
    (matVec (matT Jrel) (matVec Jrel d)) i
    + betaBg * (matVec (matT Jbg) (matVec Jbg d)) i
    + betaC * (matVec (matT Jc) (matVec Jc d)) i
    + lam * (invDfloor i * d i)

theorem dot_matT_self {m p : Nat} (J : Mat m p) (d : Vec p) :
    dot d (matVec (matT J) (matVec J d)) = normSq (matVec J d) := by
  unfold dot matVec matT normSq
  have h1 : ∀ i : Fin p,
      d i * vsum (fun k : Fin m => J k i * vsum (fun j : Fin p => J k j * d j))
      = vsum (fun k : Fin m => (J k i * d i) * vsum (fun j : Fin p => J k j * d j)) := by
    intro i
    rw [← vsum_smul]
    exact vsum_congr _ _ (fun _ => by grind)
  have h2 : vsum (fun i : Fin p => d i * vsum (fun k : Fin m => J k i * vsum (fun j : Fin p => J k j * d j)))
          = vsum (fun i : Fin p => vsum (fun k : Fin m => (J k i * d i) * vsum (fun j : Fin p => J k j * d j))) :=
    vsum_congr _ _ h1
  rw [h2]
  have swapSum : ∀ {a b : Nat} (F : Fin a → Fin b → Rat),
      vsum (fun x => vsum (fun y => F x y)) = vsum (fun y => vsum (fun x => F x y)) := by
    intro a
    induction a with
    | zero =>
        intro b _
        show (0 : Rat) = vsum (fun _ : Fin b => 0)
        rw [vsum_zero]
    | succ a' ih =>
        intro b F
        show vsum (fun x : Fin a' => vsum (fun y => F x.castSucc y)) + vsum (fun y => F (Fin.last a') y)
           = vsum (fun y => vsum (fun x : Fin a' => F x.castSucc y) + F (Fin.last a') y)
        rw [ih (fun x y => F x.castSucc y), vsum_add]
  rw [swapSum]
  refine vsum_congr _ _ (fun k => ?_)
  let s := vsum (fun j : Fin p => J k j * d j)
  have hpull : vsum (fun i : Fin p => (J k i * d i) * s) = s * vsum (fun i : Fin p => J k i * d i) := by
    have := vsum_smul s (fun i : Fin p => J k i * d i)
    rw [← this]
    exact vsum_congr _ _ (fun _ => by grind)
  exact hpull

/-- Theorem (m7): Exact quadratic-form identity, strict positive-definiteness, zero gradient at zero
    relational discrepancy (`r_rel = 0`, since `r_bg(base) = 0` and `r_c(base) = 0`), and strict
    downhill descent `⟨g_rel, d*⟩ < 0` for any nonzero `g_rel` solving `H_star d* = -g_rel`. -/
theorem carrier_fisher_influence_gn_pd_and_strict_descent {p r b c : Nat}
    (Jrel : Mat r p) (Jbg : Mat b p) (Jc : Mat c p)
    (betaBg betaC lam : Rat) (invDfloor : Vec p)
    (hbg : 0 ≤ betaBg) (hbc : 0 ≤ betaC) (hlam : 0 < lam)
    (hd : ∀ i : Fin p, 0 < invDfloor i) :
    (∀ d : Vec p,
      dot d (starHessianApply Jrel Jbg Jc betaBg betaC lam invDfloor d)
      = starHessianQuad Jrel Jbg Jc betaBg betaC lam invDfloor d)
    ∧ (∀ (d : Vec p) (i0 : Fin p), d i0 ≠ 0 →
        0 < dot d (starHessianApply Jrel Jbg Jc betaBg betaC lam invDfloor d))
    ∧ (matVec (matT Jrel) (vzero : Vec r) = vzero)
    ∧ (∀ (g dStar : Vec p) (i0 : Fin p),
        g i0 ≠ 0 →
        starHessianApply Jrel Jbg Jc betaBg betaC lam invDfloor dStar = vsmul (-1) g →
        dot g dStar < 0) := by
  have hquad : ∀ d : Vec p,
      dot d (starHessianApply Jrel Jbg Jc betaBg betaC lam invDfloor d)
      = starHessianQuad Jrel Jbg Jc betaBg betaC lam invDfloor d := by
    intro d
    unfold dot starHessianApply starHessianQuad
    have hsplit1 : vsum (fun i =>
        d i * ((matVec (matT Jrel) (matVec Jrel d)) i
               + betaBg * (matVec (matT Jbg) (matVec Jbg d)) i
               + betaC * (matVec (matT Jc) (matVec Jc d)) i
               + lam * (invDfloor i * d i)))
      = vsum (fun i => d i * (matVec (matT Jrel) (matVec Jrel d)) i
                     + betaBg * (d i * (matVec (matT Jbg) (matVec Jbg d)) i))
        + vsum (fun i => betaC * (d i * (matVec (matT Jc) (matVec Jc d)) i)
                       + lam * (invDfloor i * (d i * d i))) := by
      rw [← vsum_add]
      exact vsum_congr _ _ (fun _ => by grind)
    rw [hsplit1, vsum_add, vsum_add, vsum_smul, vsum_smul, vsum_smul]
    have e1 := dot_matT_self Jrel d
    have e2 := dot_matT_self Jbg d
    have e3 := dot_matT_self Jc d
    unfold dot at e1 e2 e3
    rw [e1, e2, e3]
    grind
  have hpd : ∀ (d : Vec p) (i0 : Fin p), d i0 ≠ 0 →
      0 < dot d (starHessianApply Jrel Jbg Jc betaBg betaC lam invDfloor d) := by
    intro d i0 hnz
    rw [hquad d]
    unfold starHessianQuad
    have t1 : 0 ≤ normSq (matVec Jrel d) := normSq_nonneg _
    have t2 : 0 ≤ betaBg * normSq (matVec Jbg d) := Rat.mul_nonneg hbg (normSq_nonneg _)
    have t3 : 0 ≤ betaC * normSq (matVec Jc d) := Rat.mul_nonneg hbc (normSq_nonneg _)
    have hreg_pos : 0 < vsum (fun i => invDfloor i * (d i * d i)) :=
      vsum_pos_of_nonneg_of_pos
        (fun i => invDfloor i * (d i * d i))
        (fun i => Rat.mul_nonneg (by have := hd i; grind) (sq_nonneg (d i)))
        i0
        (Rat.mul_pos (hd i0) (sq_pos_of_ne_zero hnz))
    have t4 : 0 < lam * vsum (fun i => invDfloor i * (d i * d i)) := Rat.mul_pos hlam hreg_pos
    grind
  refine ⟨hquad, hpd, ?_, ?_⟩
  · funext i
    unfold matVec matT vzero
    have : (fun j : Fin r => Jrel j i * 0) = (fun _ => 0) := by funext _; grind
    rw [this]; exact vsum_zero
  · intro g dStar i0 hgnz hsol
    have hex_nz : ∃ j : Fin p, dStar j ≠ 0 := by
      have hex_dec : (∀ j : Fin p, dStar j = 0) ∨ (∃ j : Fin p, dStar j ≠ 0) := by
        have aux : ∀ {n : Nat} (v : Vec n), (∀ j : Fin n, v j = 0) ∨ (∃ j : Fin n, v j ≠ 0) := by
          intro n
          induction n with
          | zero => intro _v; exact Or.inl (fun j => Fin.elim0 j)
          | succ n' ih =>
              intro v
              by_cases hl : v (Fin.last n') = 0
              · cases ih (fun j => v j.castSucc) with
                | inl hall' =>
                    refine Or.inl (fun j => Fin.lastCases hl hall' j)
                | inr hex' =>
                    obtain ⟨j', hj'⟩ := hex'
                    exact Or.inr ⟨j'.castSucc, hj'⟩
              · exact Or.inr ⟨Fin.last n', hl⟩
        exact aux dStar
      cases hex_dec with
      | inr h => exact h
      | inl hall =>
          exfalso
          have hzero_apply : (starHessianApply Jrel Jbg Jc betaBg betaC lam invDfloor dStar) i0 = 0 := by
            have hdz : dStar = vzero := by funext j; exact hall j
            rw [hdz]
            unfold starHessianApply matVec matT vzero
            have hzrel : (fun k : Fin r => Jrel k i0 * vsum (fun j : Fin p => Jrel k j * 0)) = (fun _ => 0) := by
              funext k
              have : (fun j : Fin p => Jrel k j * (0 : Rat)) = (fun _ => 0) := by funext _; grind
              rw [this, vsum_zero]; grind
            have hzbg : (fun k : Fin b => Jbg k i0 * vsum (fun j : Fin p => Jbg k j * 0)) = (fun _ => 0) := by
              funext k
              have : (fun j : Fin p => Jbg k j * (0 : Rat)) = (fun _ => 0) := by funext _; grind
              rw [this, vsum_zero]; grind
            have hzc : (fun k : Fin c => Jc k i0 * vsum (fun j : Fin p => Jc k j * 0)) = (fun _ => 0) := by
              funext k
              have : (fun j : Fin p => Jc k j * (0 : Rat)) = (fun _ => 0) := by funext _; grind
              rw [this, vsum_zero]; grind
            rw [hzrel, hzbg, hzc, vsum_zero, vsum_zero, vsum_zero]
            grind
          have hrhs : (vsmul (-1) g) i0 = -g i0 := by unfold vsmul; grind
          rw [hsol, hrhs] at hzero_apply
          exact hgnz (by grind)
    obtain ⟨j0, hj0⟩ := hex_nz
    have hpos := hpd dStar j0 hj0
    rw [hsol, dot_comm, dot_smul_left] at hpos
    grind

/-! ## Section (m8): Output Admissibility vs Soft Mixing (Blended Counterexample vs Idempotent Unfiltered Relational Tube) -/

/-- Scalar interval clip `clip(z, lo, hi)`. -/
def clipScalar (lo hi z : Rat) : Rat :=
  if z < lo then lo else if hi < z then hi else z

/-- Soft-mixed raw output goal `g_blend(p, s, c, r, x) = (1 - p) * s + clip(p * x, p * c - r, p * c + r)`. -/
def softBlendedGoal (p s c r x : Rat) : Rat :=
  (1 - p) * s + clipScalar (p * c - r) (p * c + r) (p * x)

/-- Unfiltered relational dead-zone tube `g_tube(c, r, x) = clip(x, c - r, c + r)` (`P_out = I`). -/
def relationalTubeGoal (c r x : Rat) : Rat :=
  clipScalar (c - r) (c + r) x

/-- Theorem (m8a) [Formalizing Round 2B §1 Counterexample]: For any soft mode weight `0 < p < 1`:
    (1) Every valid inside transition `x ≠ s` (`p c - r ≤ p x ≤ p c + r`) is pulled back toward Stock `s`
        by `(1 - p)(s - x) ≠ 0` (`g_blend(x) ≠ x`), and
    (2) Whenever Stock lies outside tolerance (`0 ≤ r` and `p c + r < p s`), even hitting `x₁ = g_blend(s)`
        leaves strictly positive excess `p(x₁ - c) - r = (1 - p)(p(s - c) - r) > 0` AND stalls permanently
        under target refresh (`g_blend(x₁) = x₁`)! -/
theorem soft_blended_goal_pulls_inside_to_stock_and_stalls_outside
    (p s c r : Rat) (_hp0 : 0 < p) (hp1 : p < 1) :
    (∀ x : Rat, p * c - r ≤ p * x → p * x ≤ p * c + r → x ≠ s →
      softBlendedGoal p s c r x - x = (1 - p) * (s - x)
      ∧ softBlendedGoal p s c r x ≠ x)
    ∧ (0 ≤ r → p * c + r < p * s →
        let x1 := softBlendedGoal p s c r s
        p * (x1 - c) - r = (1 - p) * (p * (s - c) - r)
        ∧ 0 < p * (x1 - c) - r
        ∧ softBlendedGoal p s c r x1 = x1) := by
  constructor
  · intro x hlo hhi hne
    have hclip : clipScalar (p * c - r) (p * c + r) (p * x) = p * x := by
      unfold clipScalar
      split
      · grind
      · split <;> grind
    have hdiff : softBlendedGoal p s c r x - x = (1 - p) * (s - x) := by
      unfold softBlendedGoal
      rw [hclip]
      grind
    refine ⟨hdiff, ?_⟩
    intro heq
    have hz : (1 - p) * (s - x) = 0 := by grind
    by_cases hsx : 0 < s - x
    · have hpos : 0 < (1 - p) * (s - x) := Rat.mul_pos (by grind) hsx
      grind
    · have hneg : 0 < x - s := by grind
      have hpos : 0 < (1 - p) * (x - s) := Rat.mul_pos (by grind) hneg
      have hneg2 : (1 - p) * (x - s) = -((1 - p) * (s - x)) := by grind
      grind
  · intro hr hout
    intro x1
    have hclip_s : clipScalar (p * c - r) (p * c + r) (p * s) = p * c + r := by
      unfold clipScalar; grind
    have hx1_val : x1 = (1 - p) * s + (p * c + r) := by
      unfold x1 softBlendedGoal
      rw [hclip_s]
    have hexcess_eq : p * (x1 - c) - r = (1 - p) * (p * (s - c) - r) := by
      rw [hx1_val]
      grind
    have hexcess_pos : 0 < p * (x1 - c) - r := by
      rw [hexcess_eq]
      exact Rat.mul_pos (by grind) (by grind)
    have hclip_x1 : clipScalar (p * c - r) (p * c + r) (p * x1) = p * c + r := by
      unfold clipScalar; grind
    have hstall : softBlendedGoal p s c r x1 = x1 := by
      unfold softBlendedGoal
      rw [hclip_x1, hx1_val]
    exact ⟨hexcess_eq, hexcess_pos, hstall⟩

/-- Theorem (m8b): Dropping left-hand soft output mixing (`P_out = I`) in favor of the Unfiltered
    Relational Dead-Zone Tube `g_tube(c, r, x) = clip(x, c - r, c + r)` (`0 ≤ r`):
      (1) leaves every valid within-resolution transition identically fixed (`c - r ≤ x ≤ c + r → g_tube(x) = x`),
      (2) achieves zero excess everywhere (`c - r ≤ g_tube(x) ≤ c + r`), and
      (3) is strictly idempotent under target refresh (`g_tube(g_tube(x)) = g_tube(x)`). -/
theorem unfiltered_relational_tube_fixed_inside_zero_excess_and_idempotent
    (c r : Rat) (hr : 0 ≤ r) :
    (∀ x : Rat, c - r ≤ x → x ≤ c + r → relationalTubeGoal c r x = x)
    ∧ (∀ x : Rat, c - r ≤ relationalTubeGoal c r x ∧ relationalTubeGoal c r x ≤ c + r)
    ∧ (∀ x : Rat, relationalTubeGoal c r (relationalTubeGoal c r x) = relationalTubeGoal c r x) := by
  refine ⟨?_, ?_, ?_⟩
  · intro x hlo hhi
    unfold relationalTubeGoal clipScalar; grind
  · intro x
    unfold relationalTubeGoal clipScalar; grind
  · intro x
    unfold relationalTubeGoal clipScalar; grind

/-! ## Section (m9): Simplex Donor-Mean Centering Invariance & Gram Trace Reduction (`Track I-A`) -/

/-- Convex combination of `k` donor vectors `D_r ∈ Rat^d` weighted by `α ∈ Rat^k`. -/
def donorCombo {k d : Nat} (D : Fin k → Vec d) (alpha : Vec k) : Vec d :=
  fun j => vsum (fun r => alpha r * D r j)

/-- Theorem (m9a): On the affine simplex `∑_r α_r = 1`, centering donors `D_r' = D_r - μ` and query `x' = x - μ`
    by ANY shift vector `μ` leaves both the residual vector and squared Euclidean objective identically invariant. -/
theorem simplex_centering_residual_and_objective_invariance
    {k d : Nat} (D : Fin k → Vec d) (x mu : Vec d) (alpha : Vec k)
    (hsum : vsum alpha = 1) :
    vsub (donorCombo (fun r => vsub (D r) mu) alpha) (vsub x mu)
      = vsub (donorCombo D alpha) x
    ∧ normSq (vsub (donorCombo (fun r => vsub (D r) mu) alpha) (vsub x mu))
        = normSq (vsub (donorCombo D alpha) x) := by
  have hvec : vsub (donorCombo (fun r => vsub (D r) mu) alpha) (vsub x mu)
      = vsub (donorCombo D alpha) x := by
    funext j
    unfold vsub donorCombo
    have hlin : vsum (fun r => alpha r * (D r j - mu j))
        = 1 * vsum (fun r => alpha r * D r j) + (-mu j) * vsum alpha :=
      vsum_lin2
        (fun r => alpha r * (D r j - mu j))
        (fun r => alpha r * D r j)
        alpha
        1 (-mu j)
        (fun _ => by grind)
    rw [hlin, hsum]
    grind
  exact ⟨hvec, by rw [hvec]⟩

/-- Theorem (m9b): In 1D (and coordinatewise in `Rat^d`), whenever centered donor deviations `D_r - μ` sum to zero
    (`∑_r (y_r - μ) = 0`), centering removes the exact common-mode energy `(∑_r 1) · μ² ≥ 0` from the Gram trace:
    `∑_r y_r² = ∑_r (y_r - μ)² + (∑_r 1) · μ² ≥ ∑_r (y_r - μ)²`. -/
theorem centered_donor_gram_trace_reduction_1d
    {k : Nat} (y : Vec k) (mu : Rat)
    (hmean : vsum (fun r => y r - mu) = 0) :
    vsum (fun r => y r * y r)
      = vsum (fun r => (y r - mu) * (y r - mu)) + (mu * mu) * vsum (fun _ : Fin k => (1 : Rat))
    ∧ vsum (fun r => (y r - mu) * (y r - mu)) ≤ vsum (fun r => y r * y r) := by
  have h1 : vsum (fun r => y r * y r)
      = 1 * vsum (fun r => (y r - mu) * (y r - mu) + 2 * mu * (y r - mu))
        + (mu * mu) * vsum (fun _ : Fin k => (1 : Rat)) :=
    vsum_lin2
      (fun r => y r * y r)
      (fun r => (y r - mu) * (y r - mu) + 2 * mu * (y r - mu))
      (fun _ => (1 : Rat))
      1 (mu * mu)
      (fun _ => by grind)
  have h2 : vsum (fun r => (y r - mu) * (y r - mu) + 2 * mu * (y r - mu))
      = 1 * vsum (fun r => (y r - mu) * (y r - mu)) + (2 * mu) * vsum (fun r => y r - mu) :=
    vsum_lin2
      (fun r => (y r - mu) * (y r - mu) + 2 * mu * (y r - mu))
      (fun r => (y r - mu) * (y r - mu))
      (fun r => y r - mu)
      1 (2 * mu)
      (fun _ => by grind)
  rw [h2, hmean] at h1
  have heq : vsum (fun r => y r * y r)
      = vsum (fun r => (y r - mu) * (y r - mu)) + (mu * mu) * vsum (fun _ : Fin k => (1 : Rat)) := by
    grind
  have hones_nn : 0 ≤ vsum (fun _ : Fin k => (1 : Rat)) :=
    vsum_nonneg (fun _ : Fin k => (1 : Rat)) (fun _ => by grind)
  have hmu_nn : 0 ≤ mu * mu := sq_nonneg mu
  have hprod_nn : 0 ≤ (mu * mu) * vsum (fun _ : Fin k => (1 : Rat)) :=
    Rat.mul_nonneg hmu_nn hones_nn
  exact ⟨heq, by grind⟩

/-! ## Section (m10): Strict Fold-Isolated Trace-Ratio Scale Invariance & `P_in` Double-Counting Inflation -/

/-- Theorem (m10a): Under any positive cohort/fold normalization factor `α > 0` scaling a fold's Clean or
    Background Fisher energy `E' = α E` and trace `T' = α T` (`T > 0`), the trace-ratio-weighted Fisher term
    `(mult · (T_w / (α T))) · (α E)` equals `(mult · (T_w / T)) · E` identically. -/
theorem fold_trace_ratio_fisher_cohort_scale_invariance
    (mult tw tc ec alpha : Rat) (htc : 0 < tc) (halpha : 0 < alpha) :
    (mult * (tw / (alpha * tc))) * (alpha * ec) = (mult * (tw / tc)) * ec := by
  have hprod : 0 < alpha * tc := Rat.mul_pos halpha htc
  grind

/-- Theorem (m10b) [Formalizing `carbon_test6` Arm 3 Double-Counting]: When an input carrier pre-filter `P_in`
    shrinks the clean/background Jacobian trace more strongly than the diverging-wrong Jacobian trace
    (`0 < γ_c < γ_w`), the trace-ratio multiplier strictly inflates:
    `mult · (T_w / T_c) < mult · ((γ_w T_w) / (γ_c T_c))`. -/
theorem pin_prefilter_inflates_trace_ratio_double_counting
    (mult tw tc gw gc : Rat)
    (hmult : 0 < mult) (htw : 0 < tw) (htc : 0 < tc) (hgc : 0 < gc) (hshrink : gc < gw) :
    mult * (tw / tc) < mult * ((gw * tw) / (gc * tc)) := by
  have hdiff_pos : 0 < gw - gc := by grind
  have hden_pos : 0 < gc * tc := Rat.mul_pos hgc htc
  have hinv_pos : 0 < (1 : Rat) / (gc * tc) := by
    by_cases hp : 0 < (1 : Rat) / (gc * tc)
    · exact hp
    · exfalso
      have hle : 0 ≤ -((1 : Rat) / (gc * tc)) := by grind
      have hprod : 0 ≤ (gc * tc) * (-((1 : Rat) / (gc * tc))) :=
        Rat.mul_nonneg (by grind) hle
      have hone : (gc * tc) * (-((1 : Rat) / (gc * tc))) = -1 := by grind
      rw [hone] at hprod
      grind
  have hnum_pos : 0 < (gw - gc) * tw := Rat.mul_pos hdiff_pos htw
  have hquot_pos : 0 < ((gw - gc) * tw) * ((1 : Rat) / (gc * tc)) := Rat.mul_pos hnum_pos hinv_pos
  have hquot_eq : (gw * tw) / (gc * tc) - tw / tc = ((gw - gc) * tw) * ((1 : Rat) / (gc * tc)) := by grind
  have hstep : 0 < (gw * tw) / (gc * tc) - tw / tc := by rw [hquot_eq]; exact hquot_pos
  have hmul_pos : 0 < mult * ((gw * tw) / (gc * tc) - tw / tc) := Rat.mul_pos hmult hstep
  grind

/-! ## Section (m11): Sublayer Output-Only 0-ULP Pre-Cache Equivalence (`core69_output_only`) -/

/-- Theorem (m11): Holding upstream parameters `φ₀` fixed while varying only the sublayer output matrix `W`,
    the pre-cached native-anchored evaluation `b_fast(W) = b_off + post(W, h₀)` with `h₀ = up(φ₀, a)` and
    `b_off = (m_nat + a) - (a + post(W₀, up(φ₀, a)))` equals the full native-anchored block output identically
    for every `W`, and recovers `b_fast(W₀) = m_nat` identically at base `W₀` (giving `r_c(W₀) = 0, r_bg(W₀) = 0`). -/
theorem sublayer_output_only_precache_exact_equivalence
    {P : Type} {dIn dHid dOut : Nat}
    (up : P → Vec dIn → Vec dHid)
    (post : Mat dOut dHid → Vec dHid → Vec dOut)
    (phi0 : P) (W0 : Mat dOut dHid) (a mNat : Vec dIn)
    (hDim : dIn = dOut) :
    let aOut : Vec dOut := hDim ▸ a
    let mOut : Vec dOut := hDim ▸ mNat
    let cNat : Vec dOut := vadd aOut (post W0 (up phi0 a))
    let h0 : Vec dHid := up phi0 a
    let bOff : Vec dOut := vsub (vadd mOut aOut) cNat
    (∀ W : Mat dOut dHid,
      vadd bOff (post W h0) = vadd mOut (vsub (vadd aOut (post W (up phi0 a))) cNat))
    ∧ vadd bOff (post W0 h0) = mOut := by
  subst hDim
  dsimp only
  refine ⟨?_, ?_⟩
  · intro W
    funext i
    unfold vadd vsub
    grind
  · funext i
    unfold vadd vsub
    grind

/-! ## Executable Exact-`Rat` Witness Verification (`lean --run`) -/

def ratToDec6 (r : Rat) : String :=
  let scaled : Int := (r.num * 1000000) / (Int.ofNat r.den)
  let neg := scaled < 0
  let mag : Nat := scaled.natAbs
  let whole := mag / 1000000
  let frac := mag % 1000000
  let fracStr := toString frac
  let pad := String.ofList (List.replicate (6 - fracStr.length) '0')
  (if neg then "-" else "") ++ toString whole ++ "." ++ pad ++ fracStr

def main : IO Unit := do
  -- Witness 1: Carrier filter with `σ² = 25, λ = 1/12` (`c = λ/(σ²+λ) = 1/301 ≈ 0.003322`)
  let q : Vec 2 := fun i => if i.val == 0 then 1 else 0
  let xPerp : Vec 2 := fun i => if i.val == 0 then 0 else 1
  let dW : Mat 2 2 := fun i j => if i.val == j.val then 1 else 0
  let sigSq : Rat := 25
  let lam : Rat := 1 / 12
  let c : Rat := lam / (sigSq + lam)
  let bgFiltSq := normSq (applyCarrierFilteredEdit dW q sigSq lam q)
  let bgScalSq := normSq (matVec (matSmul c dW) q)
  let actFiltSq := normSq (applyCarrierFilteredEdit dW q sigSq lam xPerp)
  let actScalSq := normSq (matVec (matSmul c dW) xPerp)
  let advantageRatio := actFiltSq / actScalSq

  -- Witness 2: Intra-block co-adapted severance (`errJoint = 0`, `errStock = 1`, `errSevered = 4`)
  let errJoint : Rat := ((1 + 3) * (1 - 1/2) - 2) * ((1 + 3) * (1 - 1/2) - 2)
  let errStock : Rat := (1 * 1 - 2) * (1 * 1 - 2)
  let errSevered : Rat := ((1 + 3) * 1 - 2) * ((1 + 3) * 1 - 2)

  -- Witness 3: Blended output goal stall vs Unfiltered relational tube (`p = 1/2, s = 2, c = 0, r = 0`)
  let x1Blend := softBlendedGoal (1 / 2) 2 0 0 2
  let x2Blend := softBlendedGoal (1 / 2) 2 0 0 x1Blend
  let x1Tube  := relationalTubeGoal 0 0 2
  let x2Tube  := relationalTubeGoal 0 0 x1Tube
  let insidePullBlend := softBlendedGoal (1 / 2) 2 0 (1 / 4) (1 / 4) - (1 / 4)
  let insidePullTube  := relationalTubeGoal 0 (1 / 4) (1 / 4) - (1 / 4)

  -- Witness 4: Track I-A donor centering & `P_in` double-counting (`gw = 41/10, gc = 1` -> `beta_c: 11/10 -> 451/100`)
  let betaUnfiltered : Rat := 1 * ((11 : Rat) / 10)
  let betaPinInflated : Rat := 1 * (((41 / 10) * (11 : Rat)) / (1 * 10))
  let foldScaleDiff : Rat :=
    (1 * ((11 : Rat) / ((15 / 8) * 10))) * ((15 / 8) * 3) - (1 * ((11 : Rat) / 10)) * 3

  IO.println ("{"
    ++ "\"engine\":\"Lean 4.36.0 exact Rat witness (InfluenceOrganization.lean, 16 kernel-verified theorems m1-m11)\","
    ++ "\"carrierFilterVsMatchedBgScalar\":{"
      ++ "\"bgDriveFilteredSq\":" ++ ratToDec6 bgFiltSq ++ ","
      ++ "\"bgDriveScalarSq\":" ++ ratToDec6 bgScalSq ++ ","
      ++ "\"activeRelationalFilteredSq\":" ++ ratToDec6 actFiltSq ++ ","
      ++ "\"activeRelationalScalarSq\":" ++ ratToDec6 actScalSq ++ ","
      ++ "\"taskEnergyAdvantageOverMatchedScalarX\":" ++ ratToDec6 advantageRatio
    ++ "},"
    ++ "\"coadaptedSeveranceWitness\":{"
      ++ "\"errJoint\":" ++ ratToDec6 errJoint ++ ","
      ++ "\"errStock\":" ++ ratToDec6 errStock ++ ","
      ++ "\"errSeveredOutputOnly\":" ++ ratToDec6 errSevered
    ++ "},"
    ++ "\"targetAdmissibilityWitness\":{"
      ++ "\"blendedStep1From2To0\":" ++ ratToDec6 x1Blend ++ ","
      ++ "\"blendedRefreshStep2StalledAt\":" ++ ratToDec6 x2Blend ++ ","
      ++ "\"blendedInsideValidPullToStock\":" ++ ratToDec6 insidePullBlend ++ ","
      ++ "\"unfilteredTubeStep1From2To0\":" ++ ratToDec6 x1Tube ++ ","
      ++ "\"unfilteredTubeRefreshStep2\":" ++ ratToDec6 x2Tube ++ ","
      ++ "\"unfilteredTubeInsideValidPull\":" ++ ratToDec6 insidePullTube
    ++ "},"
    ++ "\"track1AFisherAndFoldInvarianceWitness\":{"
      ++ "\"betaCleanUnfiltered\":" ++ ratToDec6 betaUnfiltered ++ ","
      ++ "\"betaCleanWithPinDoubleCounting\":" ++ ratToDec6 betaPinInflated ++ ","
      ++ "\"foldCohortScaleInvarianceDiff\":" ++ ratToDec6 foldScaleDiff
    ++ "}"
    ++ "}")

end InfluenceOrganization

def main : IO Unit := InfluenceOrganization.main
