/-
  Frozen mathematical specification of computational training (weight-patterns, round two).

  Self-contained core Lean 4: no Mathlib, no `sorry`, no `axiom`, no `native_decide`.
  Check:  lean spec/lean/ComputationalTraining.lean   (exit 0, no output)

  Every quantity is exact rational arithmetic (`Rat`), so each theorem is an algebraic identity
  or strict inequality that the float64 / BF16 production code reproduces up to floating-point
  rounding. `code/signal-trace/pipeline/weight_edit/test_trace_simulator.py` tests the production
  operators numerically against each theorem below; `pipeline/research_guard/lean_spec.py`
  (invoked by `verify_round2.py`) lexes the file, compiles it with `lean`, and queries Lean's
  kernel via `#print axioms` on every named theorem to guarantee zero `sorryAx`, zero
  `Lean.ofReduceBool`, and zero user axioms.

  What each part governs in `code/signal-trace/pipeline/weight_edit/io_influence_path.py`:
    (a) `MergeIO.forward_both` / `MergeIO.adjoint_both`: tangent-sphere orthogonality
        (`⟨to, A⊥ dy⟩ = 0` on the unit sphere, decoupling turn from radial log-gain),
        epsilon-dependent RMS radial response, row-wise adjoint exactness, and weight pullback `x.T @ adjoint`.
    (b) `objective_mode = 'unified_revision'`: exact quadratic expansion, zero loss and zero
        weight gradient at the spotless reference, and transposition/permutation invariance
        exchanging any two traces (genuine label symmetry).
    (c) Coupled weight-space Gauss-Newton self-healing: for any coupled multi-trace Jacobian `J`,
        the regularized Gauss-Newton step `s` strictly contracts total weighted discrepancy by
        `‖J s‖_W² + 2λ‖s‖² > 0` whenever `Jᵀ W e ≠ 0` (including realizable drift on right traces
        alone), and shared wrong+right drift strictly increases `unifiedLoss` while a pure
        wrong-minus-right difference loss is blind to it.
    (d) `combined_output_action`, `build_preconditioner`, and `refine_io`: positive
        semidefiniteness of the combined `(B⊥, B∥)` output Hessian even when `c_l < c_p`,
        strict positive definiteness of the Kronecker preconditioner (`rz > 0`) and regularized
        Gauss-Newton operator, strict descent of `along / curve`, and exact equality between the
        stationary BF16 quantization penalty and `q_round = directional_curvature(..., δ_bf16)`.
    (e) Per-answer stop signal (`_matched_trace_resolution`) and leave-one-out spread `(S_T, S_L)`:
        non-cancellation of `unifiedLoss`, rejection of opposite-sign vector errors `±e` outside
        clean LOO radius `R²` that falsely pass a pooled group-mean check `‖ē‖² = 0 ≤ R²`, and
        the exact leave-one-out identities `x_j - mean_{-j} = n/(n-1) (x_j - mean)` and
        `Σ_j (x_j - mean_{-j})² = (n/(n-1))² Σ_j (x_j - mean)²`.
    (f) Preconditioner solution-invariance and ridge-independent Kronecker reuse: any SPD
        preconditioner gives a strictly downhill step, the regularized Gauss-Newton solution is
        unique (invariant across preconditioners), and one cached Kronecker eigenbasis stays
        strictly PD and monotone across every ridge `λ > 0` without recomputing `eigh`.
    (g) Full-parameter harmony (no frozen participating weights, no separate protection term):
        unlocking frozen participating weights strictly lowers the coupled Gauss-Newton energy
        whenever their coupled gradient is nonzero, the joint minimum-norm step across all
        participating weights satisfies an exact Pythagorean distortion reduction
        `‖dA*‖² + ‖dB*‖² < ‖dA_only‖²`, and under wrong-only optimization (zero protection)
        orthogonal traces have zero drift while non-orthogonal traces drift by exactly `⟨J_c, d⟩²`.
-/

namespace ComputationalTraining

/-! ## Finite sums and inner products over `Fin n → Rat` -/

abbrev Vec (n : Nat) := Fin n → Rat

/-- Finite sum over `Fin n`, peeling the last coordinate. -/
def vsum : {n : Nat} → (Fin n → Rat) → Rat
  | 0, _ => 0
  | n + 1, f => vsum (fun i : Fin n => f i.castSucc) + f (Fin.last n)

theorem vsum_zero : ∀ {n : Nat}, vsum (fun _ : Fin n => (0 : Rat)) = 0
  | 0 => rfl
  | n + 1 => by
      show vsum (fun _ : Fin n => (0 : Rat)) + 0 = 0
      rw [vsum_zero]; grind

/-- Pointwise two-term linearity of `vsum`. -/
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

theorem vsum_sub {n : Nat} (f g : Fin n → Rat) : vsum (fun i => f i - g i) = vsum f - vsum g := by
  rw [vsum_lin2 (fun i => f i - g i) f g 1 (-1) (fun i => by grind)]; grind

theorem vsum_smul {n : Nat} (c : Rat) (f : Fin n → Rat) : vsum (fun i => c * f i) = c * vsum f := by
  rw [vsum_lin2 (fun i => c * f i) f f c 0 (fun i => by grind)]; grind

theorem vsum_nonneg : ∀ {n : Nat} (f : Fin n → Rat), (∀ i, 0 ≤ f i) → 0 ≤ vsum f
  | 0, _, _ => by show (0 : Rat) ≤ 0; grind
  | n + 1, f, h => by
      show 0 ≤ vsum (fun i : Fin n => f i.castSucc) + f (Fin.last n)
      have h1 := vsum_nonneg (fun i : Fin n => f i.castSucc) (fun i => h i.castSucc)
      have h2 := h (Fin.last n)
      grind

/-- A sum of nonnegative rational terms vanishes iff every term vanishes. -/
theorem vsum_eq_zero_iff : ∀ {n : Nat} (f : Fin n → Rat), (∀ i, 0 ≤ f i) →
    (vsum f = 0 ↔ ∀ i, f i = 0)
  | 0, _, _ => by
      constructor
      · intro _ i; exact absurd i.isLt (Nat.not_lt_zero _)
      · intro _; rfl
  | n + 1, f, h => by
      have hrest := vsum_nonneg (fun i : Fin n => f i.castSucc) (fun i => h i.castSucc)
      have hlast := h (Fin.last n)
      have ih := vsum_eq_zero_iff (fun i : Fin n => f i.castSucc) (fun i => h i.castSucc)
      show vsum (fun i : Fin n => f i.castSucc) + f (Fin.last n) = 0 ↔ ∀ i, f i = 0
      constructor
      · intro hs i
        have hr : vsum (fun i : Fin n => f i.castSucc) = 0 := by grind
        have hl : f (Fin.last n) = 0 := by grind
        induction i using Fin.lastCases with
        | last => exact hl
        | cast j => exact (ih.mp hr) j
      · intro hall
        have hr : vsum (fun i : Fin n => f i.castSucc) = 0 := ih.mpr (fun j => hall j.castSucc)
        rw [hr, hall (Fin.last n)]; grind

theorem vsum_pos {n : Nat} (f : Fin n → Rat) (h : ∀ i, 0 ≤ f i) (hx : ∃ i, f i ≠ 0) :
    0 < vsum f := by
  have h0 := vsum_nonneg f h
  have hne : vsum f ≠ 0 := by
    intro hz
    obtain ⟨i, hi⟩ := hx
    exact hi ((vsum_eq_zero_iff f h).mp hz i)
  grind

/-- Indicator sum `Σ_i (if i = a then 1 else 0) = 1`. -/
theorem vsum_delta : ∀ {n : Nat} (a : Fin n),
    vsum (fun i : Fin n => if i = a then (1 : Rat) else 0) = 1
  | 0, a => absurd a.isLt (Nat.not_lt_zero _)
  | n + 1, a => by
      show vsum (fun i : Fin n => if i.castSucc = a then (1 : Rat) else 0)
        + (if Fin.last n = a then (1 : Rat) else 0) = 1
      induction a using Fin.lastCases with
      | last =>
          have h0 : ∀ i : Fin n, (if i.castSucc = Fin.last n then (1 : Rat) else 0) = 0 := by
            intro i
            have hne : i.castSucc ≠ Fin.last n := by
              intro heq
              have hv : i.val = n := congrArg Fin.val heq
              exact Nat.ne_of_lt i.isLt hv
            simp [hne]
          rw [vsum_congr _ (fun _ => (0 : Rat)) h0, vsum_zero]
          simp; grind
      | cast j =>
          have h1 : ∀ i : Fin n,
              (if i.castSucc = j.castSucc then (1 : Rat) else 0) = (if i = j then (1 : Rat) else 0) := by
            intro i
            by_cases hij : i = j
            · subst hij; simp
            · have hne : i.castSucc ≠ j.castSucc :=
                fun hc => hij (Fin.ext (congrArg (Fin.val : Fin (n + 1) → Nat) hc))
              simp [hij, hne]
          have hlast : (if Fin.last n = j.castSucc then (1 : Rat) else 0) = 0 := by
            have hne : Fin.last n ≠ j.castSucc := by
              intro heq
              have hv : n = j.val := congrArg Fin.val heq
              exact Nat.ne_of_lt j.isLt hv.symm
            simp [hne]
          rw [vsum_congr _ _ h1, vsum_delta j, hlast]
          grind

/-- Transposition exchanging two indices `a, b : Fin n`. -/
def swapIdx {n : Nat} (a b i : Fin n) : Fin n :=
  if i = a then b else if i = b then a else i

/-- `vsum` is invariant under exchanging any two indices `a` and `b`. -/
theorem vsum_swap {n : Nat} (f : Fin n → Rat) (a b : Fin n) :
    vsum (fun i => f (swapIdx a b i)) = vsum f := by
  have hdiff : ∀ i : Fin n, f (swapIdx a b i) - f i
      = (f b - f a) * (if i = a then (1 : Rat) else 0)
        + (f a - f b) * (if i = b then (1 : Rat) else 0) := by
    intro i
    unfold swapIdx
    by_cases hab : a = b
    · subst hab; by_cases hia : i = a <;> simp [hia] <;> grind
    · by_cases hia : i = a
      · subst hia
        have hne : i ≠ b := hab
        simp [hne]; grind
      · by_cases hib : i = b
        · subst hib; simp [hia]; grind
        · simp [hia, hib]; grind
  have hsum := vsum_lin2 (fun i => f (swapIdx a b i) - f i)
    (fun i => if i = a then (1 : Rat) else 0)
    (fun i => if i = b then (1 : Rat) else 0)
    (f b - f a) (f a - f b) hdiff
  rw [vsum_sub, vsum_delta a, vsum_delta b] at hsum
  grind

/-- Exchange of a double finite sum. -/
theorem vsum_comm : ∀ {m n : Nat} (f : Fin m → Fin n → Rat),
    vsum (fun i => vsum (fun j => f i j)) = vsum (fun j => vsum (fun i => f i j))
  | 0, n, _ => by
      show (0 : Rat) = vsum (fun j : Fin n => (0 : Rat))
      rw [vsum_zero]
  | m + 1, n, f => by
      show vsum (fun i : Fin m => vsum (fun j => f i.castSucc j)) + vsum (fun j => f (Fin.last m) j)
        = vsum (fun j => vsum (fun i : Fin m => f i.castSucc j) + f (Fin.last m) j)
      rw [vsum_comm (fun i : Fin m => fun j => f i.castSucc j), vsum_add]

def dot {n : Nat} (a b : Vec n) : Rat := vsum (fun i => a i * b i)

theorem dot_comm {n : Nat} (a b : Vec n) : dot a b = dot b a :=
  vsum_congr _ _ (fun i => by grind)

theorem dot_zero_right {n : Nat} (a : Vec n) : dot a (fun _ => 0) = 0 := by
  unfold dot
  rw [vsum_congr _ (fun _ => (0 : Rat)) (fun i => by grind), vsum_zero]

theorem sq_nonneg (x : Rat) : 0 ≤ x * x := by
  rcases Rat.le_total (a := 0) (b := x) with h | h
  · exact Rat.mul_nonneg h h
  · have h' : 0 ≤ -x := by grind
    have := Rat.mul_nonneg h' h'
    grind

theorem sq_pos_of_ne {x : Rat} (h : x ≠ 0) : 0 < x * x := by
  rcases Rat.le_total (a := 0) (b := x) with h' | h'
  · exact Rat.mul_pos (by grind) (by grind)
  · have hn : 0 < -x := by grind
    have := Rat.mul_pos hn hn
    grind

theorem dot_self_nonneg {n : Nat} (a : Vec n) : 0 ≤ dot a a :=
  vsum_nonneg _ (fun i => sq_nonneg (a i))

theorem dot_self_eq_zero_iff {n : Nat} (a : Vec n) : dot a a = 0 ↔ ∀ i, a i = 0 := by
  have key := vsum_eq_zero_iff (fun i => a i * a i) (fun i => sq_nonneg (a i))
  unfold dot
  constructor
  · intro hz i
    have hi := key.mp hz i
    by_cases h0 : a i = 0
    · exact h0
    · have hp := sq_pos_of_ne h0
      grind
  · intro hall
    exact key.mpr (fun i => by rw [hall i]; grind)

theorem exists_ne_zero_of_not_forall {n : Nat} (a : Vec n) (h : ¬ ∀ i, a i = 0) : ∃ i, a i ≠ 0 := by
  induction n with
  | zero =>
      exfalso
      apply h
      intro i
      exact absurd i.isLt (Nat.not_lt_zero _)
  | succ m ih =>
      by_cases hl : a (Fin.last m) = 0
      · have hrest : ¬ ∀ j : Fin m, a j.castSucc = 0 := by
          intro hall
          apply h
          intro i
          induction i using Fin.lastCases with
          | last => exact hl
          | cast j => exact hall j
        obtain ⟨j, hj⟩ := ih (fun j => a j.castSucc) hrest
        exact ⟨j.castSucc, hj⟩
      · exact ⟨Fin.last m, hl⟩

theorem dot_self_pos {n : Nat} (a : Vec n) (h : ∃ i, a i ≠ 0) : 0 < dot a a := by
  have h0 := dot_self_nonneg a
  have hne : dot a a ≠ 0 := by
    intro hz
    obtain ⟨i, hi⟩ := h
    exact hi ((dot_self_eq_zero_iff a).mp hz i)
  grind

/-! ## (a) MergeIO tangent geometry, forward/adjoint exactness, and weight pullback

  One row of `MergeIO`: `sent = y / sqrt(mean(y²) + ε)`, `m = h + g ⊙ sent`, `to = m / ‖m‖`, `log_size = log ‖m‖`.
  With `kr = 1/rms`, `ks = 1/‖m‖`, `kd = 1/D`, `s = sent`, `t = to`: -/

/-- `d = g ⊙ (dy - sent · (sent·dy) / D) / rms`. -/
def mergeTangent {n : Nat} (s g : Vec n) (kr kd : Rat) (dy : Vec n) : Vec n :=
  fun i => g i * (kr * (dy i - s i * (kd * dot s dy)))

/-- Orthogonal turn tangent `A⊥ dy = (d - to · (to·d)) / ‖m‖`. -/
def forwardPerp {n : Nat} (s t g : Vec n) (kr ks kd : Rat) (dy : Vec n) : Vec n :=
  fun i => ks * (mergeTangent s g kr kd dy i - t i * dot t (mergeTangent s g kr kd dy))

/-- Radial log-gain tangent `A∥ dy = (to·d) / ‖m‖`. -/
def forwardPara {n : Nat} (s t g : Vec n) (kr ks kd : Rat) (dy : Vec n) : Rat :=
  ks * dot t (mergeTangent s g kr kd dy)

/-- `u = g ⊙ (v⊥ - to (to·v⊥) + v∥ to) / ‖m‖`. -/
def adjointInner {n : Nat} (t g : Vec n) (ks : Rat) (vp : Vec n) (vl : Rat) : Vec n :=
  fun i => g i * (ks * (vp i - t i * dot t vp + vl * t i))

/-- `A*(v⊥, v∥) = (u - sent (sent·u) / D) / rms`. -/
def adjoint {n : Nat} (s t g : Vec n) (kr ks kd : Rat) (vp : Vec n) (vl : Rat) : Vec n :=
  fun i => kr * (adjointInner t g ks vp vl i - s i * (kd * dot s (adjointInner t g ks vp vl)))

/-- **(a0) Tangent-sphere orthogonality and regularized RMS radial response**:
  when `to` is unit-norm (`dot t t = 1`), `forwardPerp` lies strictly in the tangent hyperplane `t⊥`
  (`dot t (forwardPerp ...) = 0`), decoupling turn from log-gain. For radial dy, the remaining factor
  is 1 − mean(sent²), i.e. ε/rms², zero only for unregularized normalization. -/
theorem merge_tangent_orthogonal_to_unit {n : Nat} (s t g : Vec n) (kr ks kd c : Rat) (dy : Vec n)
    (ht : dot t t = 1) :
    dot t (forwardPerp s t g kr ks kd dy) = 0
      ∧ mergeTangent s g kr kd (fun i => c * s i) = fun i => g i * kr * c * s i * (1 - kd * dot s s) := by
  let d := mergeTangent s g kr kd dy
  constructor
  · unfold dot forwardPerp
    have hlin := vsum_lin2
      (fun i => t i * (ks * (d i - t i * dot t d)))
      (fun i => t i * d i)
      (fun i => t i * t i)
      ks (-(ks * dot t d))
      (fun i => by grind)
    change vsum (fun i => t i * (ks * (d i - t i * dot t d))) = 0
    rw [hlin]
    change ks * dot t d + -(ks * dot t d) * dot t t = 0
    rw [ht]; grind
  · funext i
    unfold mergeTangent
    have hcs : dot s (fun k => c * s k) = c * dot s s := by
      unfold dot
      rw [vsum_lin2 _ (fun k => s k * s k) (fun k => s k * s k) c 0 (fun k => by grind)]
      grind
    rw [hcs]; grind

/-- **(a1) Exact row-wise adjointness**: `⟨A⊥ dy, v⊥⟩ + (A∥ dy) v∥ = ⟨dy, A*(v⊥, v∥)⟩`. -/
theorem merge_adjoint_exact {n : Nat} (s t g : Vec n) (kr ks kd : Rat) (dy vp : Vec n) (vl : Rat) :
    dot (forwardPerp s t g kr ks kd dy) vp + forwardPara s t g kr ks kd dy * vl
      = dot dy (adjoint s t g kr ks kd vp vl) := by
  let d := mergeTangent s g kr kd dy
  let gw : Vec n := fun i => g i * (vp i - t i * dot t vp + vl * t i)
  have hd : ∀ i, d i = g i * (kr * (dy i - s i * (kd * dot s dy))) := fun _ => rfl
  have e1 : dot (forwardPerp s t g kr ks kd dy) vp = ks * dot d vp + (-(ks * dot t d)) * dot t vp := by
    unfold dot
    exact vsum_lin2 _ _ _ _ _ (fun i => by
      show ks * (d i - t i * dot t d) * vp i = ks * (d i * vp i) + -(ks * dot t d) * (t i * vp i)
      grind)
  have edx : ∀ x : Vec n, dot d x
      = kr * dot dy (fun i => g i * x i) + (-(kr * kd * dot s dy)) * dot s (fun i => g i * x i) := by
    intro x
    unfold dot
    exact vsum_lin2 _ _ _ _ _ (fun i => by
      show d i * x i = kr * (dy i * (g i * x i)) + -(kr * kd * dot s dy) * (s i * (g i * x i))
      rw [hd i]; grind)
  have ew : ∀ a : Vec n, dot a gw
      = dot a (fun i => g i * vp i) + (vl - dot t vp) * dot a (fun i => g i * t i) := by
    intro a
    have h := vsum_lin2 (fun i => a i * gw i) (fun i => a i * (g i * vp i)) (fun i => a i * (g i * t i))
      1 (vl - dot t vp) (fun i => by
        show a i * (g i * (vp i - t i * dot t vp + vl * t i))
          = 1 * (a i * (g i * vp i)) + (vl - dot t vp) * (a i * (g i * t i))
        grind)
    show vsum (fun i => a i * gw i)
      = vsum (fun i => a i * (g i * vp i)) + (vl - dot t vp) * vsum (fun i => a i * (g i * t i))
    rw [h]; grind
  have hu : ∀ i, adjointInner t g ks vp vl i = ks * gw i := fun i => by
    show g i * (ks * (vp i - t i * dot t vp + vl * t i)) = ks * (g i * (vp i - t i * dot t vp + vl * t i))
    grind
  have hsu : dot s (adjointInner t g ks vp vl) = ks * dot s gw := by
    unfold dot
    rw [vsum_lin2 _ (fun i => s i * gw i) (fun i => s i * gw i) ks 0 (fun i => by rw [hu i]; grind)]
    grind
  have e2 : dot dy (adjoint s t g kr ks kd vp vl)
      = (kr * ks) * dot dy gw + (-(kr * kd * ks * dot s gw)) * dot dy s := by
    unfold dot
    exact vsum_lin2 _ _ _ _ _ (fun i => by
      show dy i * (kr * (adjointInner t g ks vp vl i - s i * (kd * dot s (adjointInner t g ks vp vl))))
        = (kr * ks) * (dy i * gw i) + -(kr * kd * ks * dot s gw) * (dy i * s i)
      rw [hu i, hsu]; grind)
  have hfp : forwardPara s t g kr ks kd dy = ks * dot t d := rfl
  rw [e1, hfp, e2, edx vp, ew dy, ew s, dot_comm dy s, dot_comm t d, edx t]
  grind

def rowTimes {din dout : Nat} (xr : Vec din) (dW : Fin din → Vec dout) : Vec dout :=
  fun j => vsum (fun i => xr i * dW i j)

def pullback {m din dout : Nat} (x : Fin m → Vec din) (U : Fin m → Vec dout) : Fin din → Vec dout :=
  fun i j => vsum (fun r => x r i * U r j)

def frob {din dout : Nat} (A B : Fin din → Vec dout) : Rat := vsum (fun i => dot (A i) (B i))

/-- **(a2) Exact weight pullback** `Σ_r ⟨x_r dW, U_r⟩ = ⟨dW, xᵀ U⟩_F`. -/
theorem weight_pullback_exact {m din dout : Nat} (x : Fin m → Vec din)
    (dW : Fin din → Vec dout) (U : Fin m → Vec dout) :
    vsum (fun r => dot (rowTimes (x r) dW) (U r)) = frob dW (pullback x U) := by
  unfold frob dot rowTimes pullback
  have lhs : ∀ r, vsum (fun j => vsum (fun i => x r i * dW i j) * U r j)
      = vsum (fun i => vsum (fun j => x r i * dW i j * U r j)) := by
    intro r
    rw [vsum_comm (fun i j => x r i * dW i j * U r j)]
    exact vsum_congr _ _ (fun j => by
      have := vsum_smul (U r j) (fun i => x r i * dW i j)
      rw [show (fun i => x r i * dW i j * U r j) = (fun i => U r j * (x r i * dW i j)) from
        funext (fun i => by grind), this]
      grind)
  have rhs : ∀ i, vsum (fun j => dW i j * vsum (fun r => x r i * U r j))
      = vsum (fun j => vsum (fun r => x r i * dW i j * U r j)) := by
    intro i
    exact vsum_congr _ _ (fun j => by
      rw [← vsum_smul (dW i j) (fun r => x r i * U r j)]
      exact vsum_congr _ _ (fun r => by grind))
  rw [vsum_congr _ _ lhs, vsum_congr _ _ rhs, vsum_comm (fun r i => vsum (fun j => x r i * dW i j * U r j))]
  exact vsum_congr _ _ (fun i => vsum_comm (fun r j => x r i * dW i j * U r j))

/-- **(a3) Exact composed MergeIO weight gradient**: `Σ_r ⟨A_r(x_r dW), V_r⟩ = ⟨dW, xᵀ A*(V)⟩_F`. -/
theorem merge_weight_gradient_exact {m din n : Nat}
    (s t : Fin m → Vec n) (g : Vec n) (kr ks : Fin m → Rat) (kd : Rat)
    (x : Fin m → Vec din) (dW : Fin din → Vec n) (vp : Fin m → Vec n) (vl : Fin m → Rat) :
    vsum (fun r => dot (forwardPerp (s r) (t r) g (kr r) (ks r) kd (rowTimes (x r) dW)) (vp r)
                    + forwardPara (s r) (t r) g (kr r) (ks r) kd (rowTimes (x r) dW) * vl r)
      = frob dW (pullback x (fun r => adjoint (s r) (t r) g (kr r) (ks r) kd (vp r) (vl r))) := by
  rw [← weight_pullback_exact]
  exact vsum_congr _ _ (fun r => merge_adjoint_exact _ _ _ _ _ _ _ _ _)

theorem adjoint_zero {n : Nat} (s t g : Vec n) (kr ks kd : Rat) :
    adjoint s t g kr ks kd (fun _ => 0) 0 = fun _ => 0 := by
  have hu : ∀ i, adjointInner t g ks (fun _ => 0) 0 i = 0 := fun i => by
    show g i * (ks * (0 - t i * dot t (fun _ => 0) + 0 * t i)) = 0
    rw [dot_zero_right]; grind
  have hz : dot s (adjointInner t g ks (fun _ => 0) 0) = 0 := by
    unfold dot
    rw [vsum_congr _ (fun _ => (0 : Rat)) (fun i => by rw [hu i]; grind), vsum_zero]
  funext i
  show kr * (adjointInner t g ks (fun _ => 0) 0 i - s i * (kd * dot s (adjointInner t g ks (fun _ => 0) 0))) = 0
  rw [hu i, hz]; grind

/-! ## (b) Unified reference-anchored loss, zero gradient at reference, and transposition symmetry -/

def unifiedLoss {N n : Nat} (w : Vec N) (e : Fin N → Vec n) : Rat :=
  vsum (fun i => w i * dot (e i) (e i))

def unifiedGrad {N n : Nat} (w : Vec N) (e : Fin N → Vec n) (i : Fin N) : Vec n :=
  fun j => 2 * w i * e i j

/-- Exact second-order expansion `L(e + h·δ) = L(e) + h Σ_i ⟨∇_i, δ_i⟩ + h² Σ_i w_i‖δ_i‖²`. -/
theorem unifiedLoss_expansion {N n : Nat} (w : Vec N) (e δ : Fin N → Vec n) (h : Rat) :
    unifiedLoss w (fun i j => e i j + h * δ i j)
      = unifiedLoss w e + h * vsum (fun i => dot (unifiedGrad w e i) (δ i))
        + (h * h) * vsum (fun i => w i * dot (δ i) (δ i)) := by
  unfold unifiedLoss
  have pt : ∀ i, w i * dot (fun j => e i j + h * δ i j) (fun j => e i j + h * δ i j)
      = w i * dot (e i) (e i) + h * dot (unifiedGrad w e i) (δ i) + (h * h) * (w i * dot (δ i) (δ i)) := by
    intro i
    have a1 : dot (fun j => e i j + h * δ i j) (fun j => e i j + h * δ i j)
        = dot (e i) (e i) + (2 * h) * dot (e i) (δ i) + (h * h) * dot (δ i) (δ i) := by
      unfold dot
      have := vsum_lin2 (fun j => (e i j + h * δ i j) * (e i j + h * δ i j))
        (fun j => e i j * e i j) (fun j => (2 * h) * (e i j * δ i j) + (h * h) * (δ i j * δ i j)) 1 1
        (fun j => by grind)
      rw [this, vsum_lin2 (fun j => (2 * h) * (e i j * δ i j) + (h * h) * (δ i j * δ i j))
        (fun j => e i j * δ i j) (fun j => δ i j * δ i j) (2 * h) (h * h) (fun j => rfl)]
      grind
    have a2 : dot (unifiedGrad w e i) (δ i) = (2 * w i) * dot (e i) (δ i) := by
      unfold dot unifiedGrad
      rw [vsum_lin2 _ (fun j => e i j * δ i j) (fun j => e i j * δ i j) (2 * w i) 0 (fun j => by grind)]
      grind
    rw [a1, a2]; grind
  rw [vsum_congr _ _ pt]
  rw [vsum_lin2 (fun i => w i * dot (e i) (e i) + h * dot (unifiedGrad w e i) (δ i)
        + (h * h) * (w i * dot (δ i) (δ i)))
      (fun i => w i * dot (e i) (e i) + h * dot (unifiedGrad w e i) (δ i))
      (fun i => w i * dot (δ i) (δ i)) 1 (h * h) (fun i => by grind),
    vsum_lin2 (fun i => w i * dot (e i) (e i) + h * dot (unifiedGrad w e i) (δ i))
      (fun i => w i * dot (e i) (e i)) (fun i => dot (unifiedGrad w e i) (δ i)) 1 h (fun i => by grind)]
  grind

/-- **(b1) Zero discrepancy ⇒ identically zero loss and zero gradient on every trace unit.** -/
theorem unified_zero_discrepancy {N n : Nat} (w : Vec N) (e : Fin N → Vec n)
    (h0 : ∀ i j, e i j = 0) :
    unifiedLoss w e = 0 ∧ ∀ i j, unifiedGrad w e i j = 0 := by
  constructor
  · unfold unifiedLoss
    rw [vsum_congr _ (fun _ => (0 : Rat)) (fun i => by
      have : dot (e i) (e i) = 0 := (dot_self_eq_zero_iff (e i)).mpr (h0 i)
      rw [this]; grind), vsum_zero]
  · intro i j
    show 2 * w i * e i j = 0
    rw [h0 i j]; grind

/-- **(b2) Zero discrepancy ⇒ identically zero weight-space pullback.** -/
theorem unified_zero_weight_gradient {m din n : Nat}
    (s t : Fin m → Vec n) (g : Vec n) (kr ks : Fin m → Rat) (kd : Rat) (x : Fin m → Vec din) :
    pullback x (fun r => adjoint (s r) (t r) g (kr r) (ks r) kd (fun _ => 0) 0) = fun _ _ => 0 := by
  funext i j
  unfold pullback
  rw [vsum_congr _ (fun _ => (0 : Rat)) (fun r => by
    show x r i * adjoint (s r) (t r) g (kr r) (ks r) kd (fun _ => 0) 0 j = 0
    rw [adjoint_zero]
    show x r i * 0 = 0
    grind), vsum_zero]

/-- **(b3) Genuine label symmetry (transposition invariance and gradient equivariance)**:
  swapping any two trace units `a, b` (such as an originally-wrong unit and a spotless right unit)
  leaves `unifiedLoss` strictly unchanged and permutes `unifiedGrad` equivariantly — proving both
  obey the exact same branch-free functional. -/
theorem unified_label_free {N n : Nat} (w : Vec N) (e : Fin N → Vec n) (a b : Fin N) :
    unifiedLoss (fun i => w (swapIdx a b i)) (fun i => e (swapIdx a b i)) = unifiedLoss w e
      ∧ ∀ i, unifiedGrad (fun k => w (swapIdx a b k)) (fun k => e (swapIdx a b k)) i
          = unifiedGrad w e (swapIdx a b i) := by
  constructor
  · unfold unifiedLoss
    exact vsum_swap (fun i => w i * dot (e i) (e i)) a b
  · intro i
    rfl

/-! ## (c) Coupled Gauss-Newton self-healing and shared-drift visibility -/

/-- `J d` for a Jacobian with rows `J r`. -/
def jac {m n : Nat} (J : Fin m → Vec n) (d : Vec n) : Vec m := fun r => dot (J r) d

/-- `Jᵀ u`. -/
def jacT {m n : Nat} (J : Fin m → Vec n) (u : Vec m) : Vec n := fun i => vsum (fun r => J r i * u r)

/-- Regularized Gauss-Newton operator `H d = Jᵀ W J d + λ d`. -/
def gnOp {m n : Nat} (J : Fin m → Vec n) (wr : Vec m) (lam : Rat) (d : Vec n) : Vec n :=
  fun i => jacT J (fun r => wr r * jac J d r) i + lam * d i

/-- Fundamental adjoint identity for `jac` and `jacT`: `⟨Jᵀ u, d⟩ = ⟨u, J d⟩`. -/
theorem jacT_adjoint {m n : Nat} (J : Fin m → Vec n) (u : Vec m) (d : Vec n) :
    dot (jacT J u) d = dot u (jac J d) := by
  unfold dot jacT jac
  have step1 : vsum (fun i => vsum (fun r => J r i * u r) * d i)
      = vsum (fun i => vsum (fun r => u r * (J r i * d i))) :=
    vsum_congr _ _ (fun i => by
      rw [show (fun r => u r * (J r i * d i)) = (fun r => d i * (J r i * u r)) from
        funext (fun r => by grind), vsum_smul]
      grind)
  rw [step1, vsum_comm]
  exact vsum_congr _ _ (fun r => by
    rw [vsum_smul]; rfl)

/-- **(c1)** Any nonzero discrepancy on any trace gives strictly positive loss when weights > 0. -/
theorem unified_positive_of_discrepancy {N n : Nat} (w : Vec N) (e : Fin N → Vec n)
    (hw : ∀ i, 0 < w i) (hx : ∃ i j, e i j ≠ 0) : 0 < unifiedLoss w e := by
  unfold unifiedLoss
  obtain ⟨i, j, hij⟩ := hx
  apply vsum_pos
  · intro k
    exact Rat.mul_nonneg (by have := hw k; grind) (dot_self_nonneg _)
  · refine ⟨i, ?_⟩
    have hp := dot_self_pos (e i) ⟨j, hij⟩
    have := Rat.mul_pos (hw i) hp
    grind

/-- **(c2) Restoring force**: a drifted trace has positive inner product with its own gradient. -/
theorem unified_restoring_force {N n : Nat} (w : Vec N) (e : Fin N → Vec n) (i : Fin N)
    (hw : 0 < w i) (hx : ∃ j, e i j ≠ 0) :
    0 < dot (unifiedGrad w e i) (e i) ∧ ∃ j, unifiedGrad w e i j ≠ 0 := by
  have hp := dot_self_pos (e i) hx
  constructor
  · have : dot (unifiedGrad w e i) (e i) = (2 * w i) * dot (e i) (e i) := by
      unfold dot unifiedGrad
      rw [vsum_lin2 _ (fun j => e i j * e i j) (fun j => e i j * e i j) (2 * w i) 0 (fun j => by grind)]
      grind
    rw [this]
    exact Rat.mul_pos (by grind) hp
  · obtain ⟨j, hj⟩ := hx
    refine ⟨j, ?_⟩
    show 2 * w i * e i j ≠ 0
    intro hz
    have hwi : 2 * w i ≠ 0 := by grind
    have hpos := Rat.mul_pos (sq_pos_of_ne hwi) (sq_pos_of_ne hj)
    have hsq : ((2 * w i) * (2 * w i)) * (e i j * e i j) = (2 * w i * e i j) * (2 * w i * e i j) := by grind
    rw [hsq, hz] at hpos
    grind

/-- **(c3) Coupled weight-space Gauss-Newton self-healing**:
  across all coupled traces sharing one weight matrix (`J`), the regularized Gauss-Newton step `s`
  solving `(Jᵀ W J + λ I) s = -Jᵀ W e` with nonzero weight gradient `Jᵀ W e ≠ 0` strictly contracts
  the multi-trace weighted squared residual by `Σ_r w_r (J s)_r² + 2λ‖s‖² > 0`; and any
  weight-realizable drift `e = J δW ≠ 0` (even on right traces alone while wrong traces sit at 0)
  necessarily has `Jᵀ W e ≠ 0`. -/
theorem unified_self_heals {m n : Nat} (J : Fin m → Vec n) (wr e : Vec m) (lam : Rat) (s : Vec n)
    (hw : ∀ r, 0 ≤ wr r) (hl : 0 < lam)
    (hsolve : ∀ i, gnOp J wr lam s i = -(jacT J (fun r => wr r * e r) i))
    (hg : ∃ i, jacT J (fun r => wr r * e r) i ≠ 0) :
    vsum (fun r => wr r * ((e r + jac J s r) * (e r + jac J s r)))
      = vsum (fun r => wr r * (e r * e r))
        - vsum (fun r => wr r * (jac J s r * jac J s r))
        - (2 * lam) * dot s s
      ∧ vsum (fun r => wr r * ((e r + jac J s r) * (e r + jac J s r)))
          < vsum (fun r => wr r * (e r * e r)) := by
  have hs_ne : ∃ i, s i ≠ 0 := by
    apply exists_ne_zero_of_not_forall
    intro hall
    obtain ⟨i, hi⟩ := hg
    apply hi
    have h0s : jac J s = fun _ => 0 := by
      funext r; unfold jac dot
      rw [vsum_congr _ (fun _ => (0 : Rat)) (fun k => by rw [hall k]; grind), vsum_zero]
    have hgn0 : gnOp J wr lam s i = 0 := by
      unfold gnOp jacT
      rw [h0s, hall i]
      rw [vsum_congr _ (fun _ => (0 : Rat)) (fun r => by grind), vsum_zero]
      grind
    have := hsolve i
    grind
  -- Expand Σ_r w_r (e_r + (Js)_r)² = Σ w_r e_r² + 2 ⟨w ⊙ e, Js⟩ + Σ w_r (Js)_r²
  have hexp : vsum (fun r => wr r * ((e r + jac J s r) * (e r + jac J s r)))
      = vsum (fun r => wr r * (e r * e r))
        + 2 * dot (fun r => wr r * e r) (jac J s)
        + vsum (fun r => wr r * (jac J s r * jac J s r)) := by
    have p1 := vsum_lin2
      (fun r => wr r * ((e r + jac J s r) * (e r + jac J s r)))
      (fun r => wr r * (e r * e r) + wr r * (jac J s r * jac J s r))
      (fun r => (wr r * e r) * jac J s r)
      1 2 (fun r => by grind)
    rw [p1, vsum_add]
    unfold dot
    grind
  -- ⟨w ⊙ e, J s⟩ = ⟨Jᵀ(w ⊙ e), s⟩ = -⟨gnOp s, s⟩ = -(Σ w_r (Js)_r² + λ ‖s‖²)
  have hadj : dot (fun r => wr r * e r) (jac J s)
      = -(vsum (fun r => wr r * (jac J s r * jac J s r)) + lam * dot s s) := by
    rw [← jacT_adjoint J (fun r => wr r * e r) s]
    have hgs : dot (jacT J (fun r => wr r * e r)) s = -dot (gnOp J wr lam s) s := by
      unfold dot
      rw [vsum_lin2 _ (fun i => gnOp J wr lam s i * s i) (fun i => gnOp J wr lam s i * s i) (-1) 0
        (fun i => by have := hsolve i; grind)]
      grind
    have hqf : dot (gnOp J wr lam s) s = vsum (fun r => wr r * (jac J s r * jac J s r)) + lam * dot s s := by
      unfold gnOp
      have hsp : dot (fun i => jacT J (fun r => wr r * jac J s r) i + lam * s i) s
          = dot (jacT J (fun r => wr r * jac J s r)) s + lam * dot s s := by
        unfold dot
        rw [vsum_lin2 _ (fun i => jacT J (fun r => wr r * jac J s r) i * s i) (fun i => s i * s i) 1 lam
          (fun i => by grind)]
        grind
      rw [hsp, jacT_adjoint]
      unfold dot
      exact congrArg (fun x => x + lam * vsum (fun i => s i * s i))
        (vsum_congr _ _ (fun r => by grind))
    rw [hgs, hqf]
  have hid : vsum (fun r => wr r * ((e r + jac J s r) * (e r + jac J s r)))
      = vsum (fun r => wr r * (e r * e r))
        - vsum (fun r => wr r * (jac J s r * jac J s r))
        - (2 * lam) * dot s s := by
    rw [hexp, hadj]; grind
  constructor
  · exact hid
  · rw [hid]
    have hjs_nn : 0 ≤ vsum (fun r => wr r * (jac J s r * jac J s r)) :=
      vsum_nonneg _ (fun r => Rat.mul_nonneg (hw r) (sq_nonneg (jac J s r)))
    have hls_pos : 0 < (2 * lam) * dot s s :=
      Rat.mul_pos (by grind) (dot_self_pos s hs_ne)
    grind

/-- Companion to `(c3)`: any weight-realizable drift `e = J δW ≠ 0` under positive row weights
  necessarily produces a nonzero weight gradient `Jᵀ W e ≠ 0`, triggering `unified_self_heals`. -/
theorem realizable_drift_has_nonzero_gradient {m n : Nat} (J : Fin m → Vec n) (wr : Vec m) (δW : Vec n)
    (hw : ∀ r, 0 < wr r) (hdrift : ∃ r, jac J δW r ≠ 0) :
    ∃ i, jacT J (fun r => wr r * jac J δW r) i ≠ 0 := by
  apply exists_ne_zero_of_not_forall
  intro hall
  have hzero : dot (jacT J (fun r => wr r * jac J δW r)) δW = 0 := by
    unfold dot
    rw [vsum_congr _ (fun _ => (0 : Rat)) (fun i => by rw [hall i]; grind), vsum_zero]
  rw [jacT_adjoint] at hzero
  obtain ⟨r, hr⟩ := hdrift
  have hpos : 0 < dot (fun k => wr k * jac J δW k) (jac J δW) := by
    unfold dot
    apply vsum_pos
    · intro k
      rw [show wr k * jac J δW k * jac J δW k = wr k * (jac J δW k * jac J δW k) by grind]
      exact Rat.mul_nonneg (by have := hw k; grind) (sq_nonneg _)
    · refine ⟨r, ?_⟩
      have hp := Rat.mul_pos (hw r) (sq_pos_of_ne hr)
      grind
  grind

def shifted {N n : Nat} (e : Fin N → Vec n) (δ : Vec n) : Fin N → Vec n := fun i j => e i j + δ j

/-- **(c4) Exact shared-drift expansion** `L(e + δ) = L(e) + 2 ⟨Σ_i w_i e_i, δ⟩ + (Σ_i w_i) ‖δ‖²`. -/
theorem unified_shared_shift_expansion {N n : Nat} (w : Vec N) (e : Fin N → Vec n) (δ : Vec n) :
    unifiedLoss w (shifted e δ)
      = unifiedLoss w e + 2 * dot (fun j => vsum (fun i => w i * e i j)) δ + vsum w * dot δ δ := by
  have := unifiedLoss_expansion w e (fun _ => δ) 1
  have hs : (fun i j => e i j + 1 * (fun _ => δ) i j) = shifted e δ := by
    funext i j; show e i j + 1 * δ j = e i j + δ j; grind
  rw [hs] at this
  rw [this]
  have hg : vsum (fun i => dot (unifiedGrad w e i) δ) = 2 * dot (fun j => vsum (fun i => w i * e i j)) δ := by
    unfold dot unifiedGrad
    have : vsum (fun j => vsum (fun i => w i * e i j) * δ j) = vsum (fun j => vsum (fun i => w i * e i j * δ j)) :=
      vsum_congr _ _ (fun j => by
        rw [show (fun i => w i * e i j * δ j) = (fun i => δ j * (w i * e i j)) from funext (fun i => by grind),
          vsum_smul]
        grind)
    rw [this, ← vsum_comm (fun i j => w i * e i j * δ j), ← vsum_smul]
    exact vsum_congr _ _ (fun i => by
      rw [← vsum_smul]
      exact vsum_congr _ _ (fun j => by grind))
  have hq : vsum (fun i => w i * dot ((fun _ => δ) i) ((fun _ => δ) i)) = vsum w * dot δ δ := by
    show vsum (fun i => w i * dot δ δ) = vsum w * dot δ δ
    rw [vsum_lin2 (fun i => w i * dot δ δ) w w (dot δ δ) 0 (fun i => by grind)]
    grind
  rw [hg, hq]; grind

/-- **(c5) Shared drift is visible**: when the weighted mean residual vanishes, any shared shift
  `δ ≠ 0` of wrong and right traces together strictly increases `unifiedLoss`. -/
theorem unified_sees_shared_drift {N n : Nat} (w : Vec N) (e : Fin N → Vec n) (δ : Vec n)
    (hW : 0 < vsum w) (hmean : ∀ j, vsum (fun i => w i * e i j) = 0) (hδ : ∃ j, δ j ≠ 0) :
    unifiedLoss w e < unifiedLoss w (shifted e δ) := by
  rw [unified_shared_shift_expansion]
  have hz : dot (fun j => vsum (fun i => w i * e i j)) δ = 0 := by
    unfold dot
    rw [vsum_congr _ (fun _ => (0 : Rat)) (fun j => by
      show (vsum fun i => w i * e i j) * δ j = 0
      rw [hmean j]; grind), vsum_zero]
  rw [hz]
  have := Rat.mul_pos hW (dot_self_pos δ hδ)
  grind

def differenceLoss {n : Nat} (tw tc target : Vec n) : Rat :=
  dot (fun j => tw j - tc j - target j) (fun j => tw j - tc j - target j)

/-- **(c6) Pure wrong-minus-right difference loss is blind to shared drift.** -/
theorem difference_blind_to_shared_drift {n : Nat} (tw tc target δ : Vec n) :
    differenceLoss (fun j => tw j + δ j) (fun j => tc j + δ j) target = differenceLoss tw tc target := by
  unfold differenceLoss
  have : (fun j => tw j + δ j - (tc j + δ j) - target j) = (fun j => tw j - tc j - target j) :=
    funext (fun j => by grind)
  rw [this]

/-! ## (d) Preconditioner PSD/PD, regularized Gauss-Newton curvature, and BF16 quantization gap -/

/-- **(d0a) `combined_output_action` is positive semidefinite even when `cl < cp`**:
  for unit `to` (`dot t t = 1`) and `cp, cl ≥ 0`, the row quadratic form with signed `(cl - cp)`
  equals `cp ‖z - t(t·z)‖² + cl (t·z)² ≥ 0`. -/
theorem combined_output_psd {n : Nat} (t z : Vec n) (cp cl : Rat)
    (ht : dot t t = 1) (hcp : 0 ≤ cp) (hcl : 0 ≤ cl) :
    cp * dot z z + (cl - cp) * (dot t z * dot t z)
      = cp * dot (fun i => z i - t i * dot t z) (fun i => z i - t i * dot t z)
        + cl * (dot t z * dot t z)
      ∧ 0 ≤ cp * dot z z + (cl - cp) * (dot t z * dot t z) := by
  let proj := dot t z
  have horth : dot (fun i => z i - t i * proj) (fun i => z i - t i * proj)
      = dot z z - proj * proj := by
    unfold dot
    have h1 := vsum_lin2
      (fun i => (z i - t i * proj) * (z i - t i * proj))
      (fun i => z i * z i + (proj * proj) * (t i * t i))
      (fun i => t i * z i)
      1 (-2 * proj) (fun i => by grind)
    rw [h1, vsum_add, vsum_smul]
    have ht' : vsum (fun i => t i * t i) = 1 := ht
    have hp' : vsum (fun i => t i * z i) = proj := rfl
    rw [ht', hp']; grind
  have hid : cp * dot z z + (cl - cp) * (proj * proj)
      = cp * dot (fun i => z i - t i * proj) (fun i => z i - t i * proj) + cl * (proj * proj) := by
    rw [horth]; grind
  constructor
  · exact hid
  · rw [hid]
    have h1 := Rat.mul_nonneg hcp (dot_self_nonneg (fun i => z i - t i * proj))
    have h2 := Rat.mul_nonneg hcl (sq_nonneg proj)
    grind

/-- **(d0b) Diagonalized Kronecker preconditioner is strictly positive definite (`refine_io`'s `rz > 0`)**:
  for `λ_in ≥ 0`, `λ_out ≥ 0`, and `ridge > 0`, `z_{i,j} = g_{i,j} / (λ_in_i * λ_out_j + ridge)`
  has `⟨g, z⟩_F > 0` whenever `g ≠ 0`. -/
theorem kronecker_preconditioner_pd {din dout : Nat}
    (eigIn : Vec din) (eigOut : Vec dout) (ridge : Rat) (G : Fin din → Vec dout)
    (hin : ∀ i, 0 ≤ eigIn i) (hout : ∀ j, 0 ≤ eigOut j) (hr : 0 < ridge)
    (hG : ∃ i j, G i j ≠ 0) :
    0 < frob G (fun i j => G i j / (eigIn i * eigOut j + ridge)) := by
  unfold frob dot
  obtain ⟨i0, j0, hij⟩ := hG
  have term_nn : ∀ i j, 0 ≤ G i j * (G i j / (eigIn i * eigOut j + ridge)) := by
    intro i j
    have hd : 0 < eigIn i * eigOut j + ridge := by
      have := Rat.mul_nonneg (hin i) (hout j)
      grind
    rw [show G i j * (G i j / (eigIn i * eigOut j + ridge))
        = (G i j * G i j) / (eigIn i * eigOut j + ridge) by grind, Rat.div_def]
    exact Rat.mul_nonneg (sq_nonneg (G i j)) (by have := Rat.inv_pos.mpr hd; grind)
  apply vsum_pos
  · intro i
    exact vsum_nonneg _ (fun j => term_nn i j)
  · refine ⟨i0, ?_⟩
    have hp : 0 < vsum (fun j => G i0 j * (G i0 j / (eigIn i0 * eigOut j + ridge))) := by
      apply vsum_pos _ (fun j => term_nn i0 j)
      refine ⟨j0, ?_⟩
      have hd0 : 0 < eigIn i0 * eigOut j0 + ridge := by
        have := Rat.mul_nonneg (hin i0) (hout j0)
        grind
      have hpos : 0 < (G i0 j0 * G i0 j0) / (eigIn i0 * eigOut j0 + ridge) := by
        rw [Rat.div_def]
        exact Rat.mul_pos (sq_pos_of_ne hij) (Rat.inv_pos.mpr hd0)
      rw [show G i0 j0 * (G i0 j0 / (eigIn i0 * eigOut j0 + ridge))
          = (G i0 j0 * G i0 j0) / (eigIn i0 * eigOut j0 + ridge) by grind]
      grind
    grind

/-- `dᵀ H d = Σ_r w_r (J d)_r² + λ ‖d‖²` (`directional_curvature`). -/
theorem gn_quadratic_form {m n : Nat} (J : Fin m → Vec n) (wr : Vec m) (lam : Rat) (d : Vec n) :
    dot (gnOp J wr lam d) d = vsum (fun r => wr r * (jac J d r * jac J d r)) + lam * dot d d := by
  unfold gnOp
  have hsplit : dot (fun i => jacT J (fun r => wr r * jac J d r) i + lam * d i) d
      = dot (jacT J (fun r => wr r * jac J d r)) d + lam * dot d d := by
    unfold dot
    rw [vsum_lin2 (fun i => (jacT J (fun r => wr r * jac J d r) i + lam * d i) * d i)
      (fun i => jacT J (fun r => wr r * jac J d r) i * d i) (fun i => d i * d i) 1 lam (fun i => by grind)]
    grind
  rw [hsplit, jacT_adjoint]
  unfold dot
  exact congrArg (fun x => x + lam * vsum (fun i => d i * d i))
    (vsum_congr _ _ (fun r => by grind))

/-- **(d1) Strict positive-definiteness** of `Jᵀ W J + λ I` for `λ > 0`, `w_r ≥ 0`, `d ≠ 0`. -/
theorem gn_positive_definite {m n : Nat} (J : Fin m → Vec n) (wr : Vec m) (lam : Rat) (d : Vec n)
    (hw : ∀ r, 0 ≤ wr r) (hl : 0 < lam) (hd : ∃ i, d i ≠ 0) : 0 < dot (gnOp J wr lam d) d := by
  rw [gn_quadratic_form]
  have h1 : 0 ≤ vsum (fun r => wr r * (jac J d r * jac J d r)) :=
    vsum_nonneg _ (fun r => Rat.mul_nonneg (hw r) (sq_nonneg (jac J d r)))
  have h2 := Rat.mul_pos hl (dot_self_pos d hd)
  grind

/-- **(d2) Strict descent**: any step `s` solving `H s = r` (`r = -½∇E ≠ 0`) with `H` PD has `⟨∇E, s⟩ < 0`. -/
theorem gn_step_strictly_downhill {n : Nat} (H : Vec n → Vec n) (r s : Vec n)
    (hpd : ∀ d : Vec n, (∃ i, d i ≠ 0) → 0 < dot (H d) d)
    (hzero : H (fun _ => 0) = fun _ => 0)
    (hsolve : ∀ i, H s i = r i) (hr : ∃ i, r i ≠ 0) :
    dot (fun i => -2 * r i) s < 0 := by
  have hs : ∃ i, s i ≠ 0 := by
    apply exists_ne_zero_of_not_forall
    intro hall
    have : s = fun _ => 0 := funext hall
    obtain ⟨i, hi⟩ := hr
    apply hi
    rw [← hsolve i, this, hzero]
  have hp := hpd s hs
  have hrs : dot r s = dot (H s) s := vsum_congr _ _ (fun i => by rw [hsolve i])
  have hneg : dot (fun i => -2 * r i) s = (-2) * dot r s := by
    unfold dot
    rw [vsum_lin2 _ (fun i => r i * s i) (fun i => r i * s i) (-2) 0 (fun i => by grind)]
    grind
  rw [hneg, hrs]
  grind

/-- **(d3) Exact Gauss-Newton step length `along / curve` lowers the quadratic model** by `along² / curve`. -/
theorem gn_exact_step_model_decrease (along curve : Rat) (hc : 0 < curve) (ha : along ≠ 0) :
    -2 * (along / curve) * along + (along / curve) * (along / curve) * curve = -(along * along / curve)
      ∧ -(along * along / curve) < 0 := by
  constructor
  · grind
  · have hsq := sq_pos_of_ne ha
    have : 0 < along * along / curve := by
      rw [Rat.div_def]; exact Rat.mul_pos hsq (Rat.inv_pos.mpr hc)
    grind

/-- **(d4) Stationary BF16 quantization gap (`refine_io`'s `q_round`)**:
  at a stationary point (`r = 0`) of the quadratic Gauss-Newton model `E_model(c + δ) = E_0 - 2⟨r, δ⟩ + ⟨H δ, δ⟩`,
  rounding `w + c` by `δ_bf16` increases the model by identically `q_round = Σ_r w_r (J δ_bf16)_r² + λ ‖δ_bf16‖² ≥ 0`. -/
theorem gn_quantization_excess_at_optimum {m n : Nat} (J : Fin m → Vec n) (wr : Vec m)
    (lam e0 : Rat) (r δ : Vec n) (hw : ∀ r_idx, 0 ≤ wr r_idx) (hl : 0 ≤ lam) (hr0 : ∀ i, r i = 0) :
    (e0 - 2 * dot r δ + dot (gnOp J wr lam δ) δ) - e0
      = vsum (fun k => wr k * (jac J δ k * jac J δ k)) + lam * dot δ δ
      ∧ 0 ≤ (e0 - 2 * dot r δ + dot (gnOp J wr lam δ) δ) - e0 := by
  have hrz : dot r δ = 0 := by
    unfold dot
    rw [vsum_congr _ (fun _ => (0 : Rat)) (fun i => by rw [hr0 i]; grind), vsum_zero]
  rw [hrz, gn_quadratic_form]
  constructor
  · grind
  · have h1 := vsum_nonneg _ (fun k => Rat.mul_nonneg (hw k) (sq_nonneg (jac J δ k)))
    have h2 := Rat.mul_nonneg hl (dot_self_nonneg δ)
    grind

/-! ## (e) Non-cancelling per-answer LOO resolution gate and leave-one-out spread identity -/

/-- **(e1) Non-cancelling loss**: with positive weights, `Σ_i w_i ‖e_i‖² = 0` iff every residual is zero. -/
theorem per_answer_signal_noncancelling {N n : Nat} (w : Vec N) (e : Fin N → Vec n)
    (hw : ∀ i, 0 < w i) : unifiedLoss w e = 0 ↔ ∀ i j, e i j = 0 := by
  constructor
  · intro hz
    intro i j
    by_cases hij : e i j = 0
    · exact hij
    · have hp := unified_positive_of_discrepancy w e hw ⟨i, j, hij⟩
      grind
  · intro h0
    exact (unified_zero_discrepancy w e h0).1

/-- A pooled signed error can vanish while individual answers remain wrong. -/
theorem pooled_signed_error_cancels : ∃ e : Vec 2, vsum e = 0 ∧ ∃ i, e i ≠ 0 :=
  ⟨fun i => if i.val = 0 then 1 else -1,
    by show ((0 : Rat) + (if (0 : Nat) = 0 then 1 else -1)) + (if (1 : Nat) = 0 then 1 else -1) = 0
       simp; grind,
    ⟨⟨0, by decide⟩, by show (if (0 : Nat) = 0 then (1 : Rat) else -1) ≠ 0; simp⟩⟩

/-- Per-answer LOO resolution gate (`_matched_trace_resolution`): every answer `i` must sit inside its clean LOO radius. -/
def perAnswerResolved {M n : Nat} (err : Fin M → Vec n) (radiusSq : Vec M) : Prop :=
  ∀ i, dot (err i) (err i) ≤ radiusSq i

/-- **(e1b) Opposite-sign vector errors `±e` outside clean LOO radius `R²` pass a pooled group-mean
  gate (`‖(e + (-e))/2‖² = 0 ≤ R²`) yet are strictly rejected by `perAnswerResolved`.** -/
theorem per_answer_loo_gate_rejects_cancelling_errors {n : Nat} (e : Vec n) (Rsq : Rat)
    (hR : 0 ≤ Rsq) (hout : Rsq < dot e e) :
    let pair : Fin 2 → Vec n := fun i j => if i.val = 0 then e j else -(e j)
    let meanVec : Vec n := fun j => ((pair ⟨0, by decide⟩ j) + (pair ⟨1, by decide⟩ j)) / 2
    dot meanVec meanVec ≤ Rsq ∧ ¬ perAnswerResolved pair (fun _ => Rsq) := by
  intro pair meanVec
  constructor
  · have hm0 : ∀ j, meanVec j = 0 := by
      intro j
      show (e j + -(e j)) / 2 = 0
      grind
    have hd0 : dot meanVec meanVec = 0 := (dot_self_eq_zero_iff meanVec).mpr hm0
    rw [hd0]; exact hR
  · intro hres
    have h0 : dot (pair ⟨0, by decide⟩) (pair ⟨0, by decide⟩) ≤ Rsq := hres ⟨0, by decide⟩
    have heq : pair ⟨0, by decide⟩ = e := funext (fun _ => rfl)
    rw [heq] at h0
    grind

/-- **(e2) Exact leave-one-out identity** `x_j - mean_{-j} = n/(n-1) (x_j - mean)` for `n ≠ 0, 1`. -/
theorem leave_one_out_identity (n S xj : Rat) (h1 : n ≠ 1) (h0 : n ≠ 0) :
    xj - (S - xj) / (n - 1) = n / (n - 1) * (xj - S / n) := by
  grind

/-- Exact leave-one-out spread unit `(S_T, S_L)`:
  `Σ_j (x_j - mean_{-j})² = (n/(n-1))² Σ_j (x_j - mean)²` for `n ≥ 2`. -/
theorem leave_one_out_spread {n : Nat} (x : Vec n) (hn : 2 ≤ n) :
    vsum (fun j => (x j - (vsum x - x j) / ((n : Rat) - 1)) * (x j - (vsum x - x j) / ((n : Rat) - 1)))
      = ((n : Rat) / ((n : Rat) - 1)) * ((n : Rat) / ((n : Rat) - 1))
        * vsum (fun j => (x j - vsum x / (n : Rat)) * (x j - vsum x / (n : Rat))) := by
  have h1 : (n : Rat) ≠ 1 := by
    intro h
    have : (n : Rat) = ((1 : Nat) : Rat) := by rw [h]; rfl
    have := Rat.natCast_inj.mp this
    omega
  have h0 : (n : Rat) ≠ 0 := by
    intro h
    have : (n : Rat) = ((0 : Nat) : Rat) := by rw [h]; rfl
    have := Rat.natCast_inj.mp this
    omega
  rw [← vsum_smul]
  exact vsum_congr _ _ (fun j => by
    rw [leave_one_out_identity (n : Rat) (vsum x) (x j) h1 h0]
    grind)

/-! ## (f) Preconditioner solution-invariance and ridge-independent Kronecker reuse -/

/-- **(f1) Any SPD preconditioner gives a strictly downhill direction**:
  reusing a cached SPD preconditioner `P` (instead of recomputing `eigh` after every step)
  preserves strict descent `⟨∇E, P r⟩ = ⟨-2r, P r⟩ < 0` for every nonzero residual `r ≠ 0`. -/
theorem pcg_preconditioner_downhill {n : Nat} (P : Vec n → Vec n) (r : Vec n)
    (hpd : ∀ v : Vec n, (∃ i, v i ≠ 0) → 0 < dot v (P v))
    (hr : ∃ i, r i ≠ 0) :
    dot (fun i => -2 * r i) (P r) < 0 := by
  have hp := hpd r hr
  have hneg : dot (fun i => -2 * r i) (P r) = (-2) * dot r (P r) := by
    unfold dot
    rw [vsum_lin2 _ (fun i => r i * P r i) (fun i => r i * P r i) (-2) 0 (fun i => by grind)]
    grind
  rw [hneg]
  grind

/-- Linearity of `jac`: `J (a - b) = J a - J b`. -/
theorem jac_sub {m n : Nat} (J : Fin m → Vec n) (a b : Vec n) (r : Fin m) :
    jac J (fun i => a i - b i) r = jac J a r - jac J b r := by
  unfold jac dot
  rw [vsum_lin2 (fun i => J r i * (a i - b i)) (fun i => J r i * a i) (fun i => J r i * b i) 1 (-1)
    (fun i => by grind)]
  grind

/-- Linearity of `gnOp`: `H (a - b) = H a - H b`. -/
theorem gnOp_sub {m n : Nat} (J : Fin m → Vec n) (wr : Vec m) (lam : Rat) (a b : Vec n) (i : Fin n) :
    gnOp J wr lam (fun k => a k - b k) i = gnOp J wr lam a i - gnOp J wr lam b i := by
  unfold gnOp jacT
  have h1 : vsum (fun r => J r i * (wr r * jac J (fun k => a k - b k) r))
      = vsum (fun r => J r i * (wr r * jac J a r)) - vsum (fun r => J r i * (wr r * jac J b r)) := by
    rw [vsum_lin2 _ (fun r => J r i * (wr r * jac J a r)) (fun r => J r i * (wr r * jac J b r)) 1 (-1)
      (fun r => by rw [jac_sub]; grind)]
    grind
  rw [h1]; grind

/-- **(f2) Uniqueness / preconditioner invariance of the regularized Gauss-Newton step**:
  any two solutions `s₁, s₂` to `(Jᵀ W J + λ I) s = r` (whether computed with a cached
  preconditioner or a freshly recomputed eigenbasis) are identically equal. -/
theorem gn_solution_preconditioner_invariant {m n : Nat} (J : Fin m → Vec n) (wr : Vec m)
    (lam : Rat) (r s1 s2 : Vec n)
    (hw : ∀ k, 0 ≤ wr k) (hl : 0 < lam)
    (h1 : ∀ i, gnOp J wr lam s1 i = r i) (h2 : ∀ i, gnOp J wr lam s2 i = r i) :
    ∀ i, s1 i = s2 i := by
  let d : Vec n := fun i => s1 i - s2 i
  have hd_zero : ∀ i, gnOp J wr lam d i = 0 := by
    intro i
    show gnOp J wr lam (fun k => s1 k - s2 k) i = 0
    rw [gnOp_sub, h1 i, h2 i]; grind
  have hqf0 : dot (gnOp J wr lam d) d = 0 := by
    unfold dot
    rw [vsum_congr _ (fun _ => (0 : Rat)) (fun i => by rw [hd_zero i]; grind), vsum_zero]
  intro i
  by_cases hne : d i = 0
  · show s1 i = s2 i
    have : s1 i - s2 i = 0 := hne
    grind
  · have hpos := gn_positive_definite J wr lam d hw hl ⟨i, hne⟩
    grind

/-- **(f3) Ridge-independent Kronecker eigenbasis reuse across CV ridges**:
  one cached eigenbasis `(eigIn, eigOut)` remains strictly PD across all positive ridges
  `0 < r1 ≤ r2` without recomputing `eigh`, with monotone quadratic energy `0 < E(r2) ≤ E(r1)`. -/
theorem kronecker_ridge_reuse_pd {din dout : Nat}
    (eigIn : Vec din) (eigOut : Vec dout) (r1 r2 : Rat) (G : Fin din → Vec dout)
    (hin : ∀ i, 0 ≤ eigIn i) (hout : ∀ j, 0 ≤ eigOut j)
    (hr1 : 0 < r1) (h12 : r1 ≤ r2) (hG : ∃ i j, G i j ≠ 0) :
    0 < frob G (fun i j => G i j / (eigIn i * eigOut j + r2))
      ∧ frob G (fun i j => G i j / (eigIn i * eigOut j + r2))
          ≤ frob G (fun i j => G i j / (eigIn i * eigOut j + r1)) := by
  have hr2 : 0 < r2 := by grind
  constructor
  · exact kronecker_preconditioner_pd eigIn eigOut r2 G hin hout hr2 hG
  · unfold frob dot
    have hle : ∀ i j,
        G i j * (G i j / (eigIn i * eigOut j + r2))
          ≤ G i j * (G i j / (eigIn i * eigOut j + r1)) := by
      intro i j
      have d1_pos : 0 < eigIn i * eigOut j + r1 := by
        have := Rat.mul_nonneg (hin i) (hout j); grind
      have d2_pos : 0 < eigIn i * eigOut j + r2 := by grind
      have diff_nn : 0 ≤ (eigIn i * eigOut j + r2) - (eigIn i * eigOut j + r1) := by grind
      have prod_pos : 0 < (eigIn i * eigOut j + r1) * (eigIn i * eigOut j + r2) :=
        Rat.mul_pos d1_pos d2_pos
      have inv_diff : (1 : Rat) / (eigIn i * eigOut j + r1) - 1 / (eigIn i * eigOut j + r2)
          = ((eigIn i * eigOut j + r2) - (eigIn i * eigOut j + r1))
            / ((eigIn i * eigOut j + r1) * (eigIn i * eigOut j + r2)) := by
        have h1ne : eigIn i * eigOut j + r1 ≠ 0 := by grind
        have h2ne : eigIn i * eigOut j + r2 ≠ 0 := by grind
        grind
      have hinv_nn : 0 ≤ (1 : Rat) / (eigIn i * eigOut j + r1) - 1 / (eigIn i * eigOut j + r2) := by
        rw [inv_diff, Rat.div_def]
        exact Rat.mul_nonneg diff_nn (by have := Rat.inv_pos.mpr prod_pos; grind)
      have hdiff_eq : G i j * (G i j / (eigIn i * eigOut j + r1))
            - G i j * (G i j / (eigIn i * eigOut j + r2))
          = (G i j * G i j) * ((1 : Rat) / (eigIn i * eigOut j + r1) - 1 / (eigIn i * eigOut j + r2)) := by
        grind
      have hnn := Rat.mul_nonneg (sq_nonneg (G i j)) hinv_nn
      grind
    have hdiff_sum : 0 ≤ vsum (fun i => vsum (fun j =>
        G i j * (G i j / (eigIn i * eigOut j + r1))
        - G i j * (G i j / (eigIn i * eigOut j + r2)))) :=
      vsum_nonneg _ (fun i => vsum_nonneg _ (fun j => by have := hle i j; grind))
    have hsplit : vsum (fun i => vsum (fun j =>
        G i j * (G i j / (eigIn i * eigOut j + r1))
        - G i j * (G i j / (eigIn i * eigOut j + r2))))
        = vsum (fun i => vsum (fun j => G i j * (G i j / (eigIn i * eigOut j + r1))))
          - vsum (fun i => vsum (fun j => G i j * (G i j / (eigIn i * eigOut j + r2)))) := by
      rw [← vsum_sub]
      exact vsum_congr _ _ (fun i => vsum_sub _ _)
    grind

/-! ## (g) Full-parameter harmony (no frozen participating weights, no separate protection) -/

/-- Joint coupled Jacobian action across two participating weight blocks `(A, B)`. -/
def jacJoint {m nA nB : Nat} (JA : Fin m → Vec nA) (JB : Fin m → Vec nB)
    (dA : Vec nA) (dB : Vec nB) : Vec m :=
  fun r => jac JA dA r + jac JB dB r

/-- Joint regularized Gauss-Newton quadratic objective over all participating weights `(A, B)`. -/
def jointObj {m nA nB : Nat} (JA : Fin m → Vec nA) (JB : Fin m → Vec nB)
    (wr e : Vec m) (lam : Rat) (dA : Vec nA) (dB : Vec nB) : Rat :=
  vsum (fun r => wr r * ((e r + jacJoint JA JB dA dB r) * (e r + jacJoint JA JB dA dB r)))
    + lam * (dot dA dA + dot dB dB)

/-- **(g1) Unlocking frozen participating weights strictly lowers coupled trace energy**:
  when block `A` is already at its frozen-subset optimum (`(dA*, 0)`) yet frozen participating
  weights `B` have nonzero coupled gradient `J_Bᵀ W (e + J_A dA*) ≠ 0`, solving the coupled
  system over ALL participating weights `(dA_full, dB_full)` strictly lowers `jointObj`. -/
theorem frozen_subset_blocked_full_unlocks {m nA nB : Nat}
    (JA : Fin m → Vec nA) (JB : Fin m → Vec nB) (wr e : Vec m) (lam : Rat)
    (dA0 dAf : Vec nA) (dBf : Vec nB)
    (hw : ∀ r, 0 ≤ wr r) (hl : 0 < lam)
    (hfullA : ∀ i, jacT JA (fun r => wr r * (e r + jacJoint JA JB dAf dBf r)) i + lam * dAf i = 0)
    (hfullB : ∀ j, jacT JB (fun r => wr r * (e r + jacJoint JA JB dAf dBf r)) j + lam * dBf j = 0)
    (hgB : ∃ j, jacT JB (fun r => wr r * (e r + jac JA dA0 r)) j ≠ 0) :
    jointObj JA JB wr e lam dAf dBf < jointObj JA JB wr e lam dA0 (fun _ => 0) := by
  let delA : Vec nA := fun i => dA0 i - dAf i
  let delB : Vec nB := fun j => -(dBf j)
  let resF : Vec m := fun r => e r + jacJoint JA JB dAf dBf r
  have hdel_ne : (∃ i, delA i ≠ 0) ∨ (∃ j, delB j ≠ 0) := by
    by_cases hallA : ∀ i, delA i = 0
    · right
      apply exists_ne_zero_of_not_forall
      intro hallB
      obtain ⟨j, hj⟩ := hgB
      apply hj
      have hAeq : ∀ i, dAf i = dA0 i := fun i => by have := hallA i; show dAf i = dA0 i; grind
      have hBeq : ∀ k, dBf k = 0 := fun k => by have := hallB k; show dBf k = 0; grind
      have hres_eq : ∀ r, e r + jacJoint JA JB dAf dBf r = e r + jac JA dA0 r := by
        intro r
        unfold jacJoint jac dot
        have hja : vsum (fun i => JA r i * dAf i) = vsum (fun i => JA r i * dA0 i) :=
          vsum_congr _ _ (fun i => by rw [hAeq i])
        have hjb : vsum (fun k => JB r k * dBf k) = 0 := by
          rw [vsum_congr _ (fun _ => (0 : Rat)) (fun k => by rw [hBeq k]; grind), vsum_zero]
        rw [hja, hjb]; grind
      have h0 := hfullB j
      rw [hBeq j] at h0
      have hjt : jacT JB (fun r => wr r * (e r + jacJoint JA JB dAf dBf r)) j
          = jacT JB (fun r => wr r * (e r + jac JA dA0 r)) j := by
        unfold jacT
        exact vsum_congr _ _ (fun r => by dsimp only; rw [hres_eq r])
      rw [hjt] at h0
      grind
    · left
      exact exists_ne_zero_of_not_forall delA hallA
  -- Exact expansion of jointObj at (dA0, 0) = (dAf + delA, dBf + delB) around the stationary point (dAf, dBf):
  have hj_step : ∀ r, e r + jacJoint JA JB dA0 (fun _ => 0) r = resF r + jacJoint JA JB delA delB r := by
    intro r
    show e r + (jac JA dA0 r + jac JB (fun _ => 0) r)
      = (e r + (jac JA dAf r + jac JB dBf r)) + (jac JA delA r + jac JB delB r)
    have hjb0 : jac JB (fun _ => 0) r = 0 := by
      unfold jac dot
      rw [vsum_congr _ (fun _ => (0 : Rat)) (fun k => by grind), vsum_zero]
    have hja : jac JA delA r = jac JA dA0 r - jac JA dAf r := jac_sub JA dA0 dAf r
    have hjb : jac JB delB r = -(jac JB dBf r) := by
      unfold jac dot delB
      rw [vsum_lin2 _ (fun k => JB r k * dBf k) (fun k => JB r k * dBf k) (-1) 0 (fun k => by grind)]
      grind
    rw [hjb0, hja, hjb]; grind
  have hdata_exp :
      vsum (fun r => wr r * ((e r + jacJoint JA JB dA0 (fun _ => 0) r) * (e r + jacJoint JA JB dA0 (fun _ => 0) r)))
      = vsum (fun r => wr r * (resF r * resF r))
        + 2 * dot (fun r => wr r * resF r) (jacJoint JA JB delA delB)
        + vsum (fun r => wr r * (jacJoint JA JB delA delB r * jacJoint JA JB delA delB r)) := by
    rw [vsum_congr _ _ (fun r => by rw [hj_step r])]
    have p1 := vsum_lin2
      (fun r => wr r * ((resF r + jacJoint JA JB delA delB r) * (resF r + jacJoint JA JB delA delB r)))
      (fun r => wr r * (resF r * resF r) + wr r * (jacJoint JA JB delA delB r * jacJoint JA JB delA delB r))
      (fun r => (wr r * resF r) * jacJoint JA JB delA delB r)
      1 2 (fun r => by grind)
    rw [p1, vsum_add]
    unfold dot; grind
  have hdot_split : dot (fun r => wr r * resF r) (jacJoint JA JB delA delB)
      = dot (jacT JA (fun r => wr r * resF r)) delA + dot (jacT JB (fun r => wr r * resF r)) delB := by
    rw [jacT_adjoint, jacT_adjoint]
    unfold dot jacJoint
    have h := vsum_lin2
      (fun r => (wr r * resF r) * (jac JA delA r + jac JB delB r))
      (fun r => (wr r * resF r) * jac JA delA r)
      (fun r => (wr r * resF r) * jac JB delB r)
      1 1 (fun r => by grind)
    rw [h]; grind
  have hregA : dot dA0 dA0 = dot dAf dAf + 2 * dot dAf delA + dot delA delA := by
    unfold dot
    have h := vsum_lin2 (fun i => dA0 i * dA0 i)
      (fun i => dAf i * dAf i + delA i * delA i) (fun i => dAf i * delA i) 1 2
      (fun i => by show dA0 i * dA0 i = 1 * (dAf i * dAf i + (dA0 i - dAf i) * (dA0 i - dAf i)) + 2 * (dAf i * (dA0 i - dAf i)); grind)
    rw [h, vsum_add]; grind
  have hregB : dot (fun _ : Fin nB => (0 : Rat)) (fun _ => 0) = dot dBf dBf + 2 * dot dBf delB + dot delB delB := by
    unfold dot
    have h0 : vsum (fun _ : Fin nB => (0 : Rat) * 0) = 0 := by
      rw [vsum_congr _ (fun _ => (0 : Rat)) (fun _ => by grind), vsum_zero]
    have h1 : vsum (fun j => dBf j * delB j) = -vsum (fun j => dBf j * dBf j) := by
      rw [vsum_lin2 _ (fun j => dBf j * dBf j) (fun j => dBf j * dBf j) (-1) 0 (fun j => by show dBf j * -(dBf j) = (-1) * (dBf j * dBf j) + 0 * (dBf j * dBf j); grind)]
      grind
    have h2 : vsum (fun j => delB j * delB j) = vsum (fun j => dBf j * dBf j) :=
      vsum_congr _ _ (fun j => by show -(dBf j) * -(dBf j) = dBf j * dBf j; grind)
    rw [h0, h1, h2]; grind
  have hstatA : dot (jacT JA (fun r => wr r * resF r)) delA + lam * dot dAf delA = 0 := by
    unfold dot
    have h := vsum_lin2
      (fun i => (jacT JA (fun r => wr r * resF r) i + lam * dAf i) * delA i)
      (fun i => jacT JA (fun r => wr r * resF r) i * delA i)
      (fun i => dAf i * delA i) 1 lam (fun i => by grind)
    have hz : vsum (fun i => (jacT JA (fun r => wr r * resF r) i + lam * dAf i) * delA i) = 0 := by
      rw [vsum_congr _ (fun _ => (0 : Rat)) (fun i => by
        have := hfullA i
        show (jacT JA (fun r => wr r * resF r) i + lam * dAf i) * delA i = 0
        rw [this]; grind), vsum_zero]
    grind
  have hstatB : dot (jacT JB (fun r => wr r * resF r)) delB + lam * dot dBf delB = 0 := by
    unfold dot
    have h := vsum_lin2
      (fun j => (jacT JB (fun r => wr r * resF r) j + lam * dBf j) * delB j)
      (fun j => jacT JB (fun r => wr r * resF r) j * delB j)
      (fun j => dBf j * delB j) 1 lam (fun j => by grind)
    have hz : vsum (fun j => (jacT JB (fun r => wr r * resF r) j + lam * dBf j) * delB j) = 0 := by
      rw [vsum_congr _ (fun _ => (0 : Rat)) (fun j => by
        have := hfullB j
        show (jacT JB (fun r => wr r * resF r) j + lam * dBf j) * delB j = 0
        rw [this]; grind), vsum_zero]
    grind
  have hgap : jointObj JA JB wr e lam dA0 (fun _ => 0)
      = jointObj JA JB wr e lam dAf dBf
        + vsum (fun r => wr r * (jacJoint JA JB delA delB r * jacJoint JA JB delA delB r))
        + lam * (dot delA delA + dot delB delB) := by
    unfold jointObj
    rw [hdata_exp, hdot_split, hregA, hregB]
    grind
  have hq_nn : 0 ≤ vsum (fun r => wr r * (jacJoint JA JB delA delB r * jacJoint JA JB delA delB r)) :=
    vsum_nonneg _ (fun r => Rat.mul_nonneg (hw r) (sq_nonneg _))
  have hdel_pos : 0 < dot delA delA + dot delB delB := by
    rcases hdel_ne with hA | hB
    · have h1 := dot_self_pos delA hA
      have h2 := dot_self_nonneg delB
      grind
    · have h1 := dot_self_nonneg delA
      have h2 := dot_self_pos delB hB
      grind
  have hlam_pos : 0 < lam * (dot delA delA + dot delB delB) := Rat.mul_pos hl hdel_pos
  grind

/-- **(g2) Minimum-norm full-parameter harmony (Pythagorean distortion reduction)**:
  for any target trace change `τ` realized by a joint minimum-norm step `(dA*, dB*) = (J_Aᵀ u, J_Bᵀ u)`
  across all participating weights and by a frozen-subset step `(dA_only, 0)` with `J_A dA_only = τ`:
  `‖dA*‖² + ‖dB*‖² + ‖dA_only - dA*‖² + ‖dB*‖² = ‖dA_only‖²`,
  so moving all participating weights together strictly reduces total weight distortion whenever `dB* ≠ 0`. -/
theorem full_parameter_harmony_min_norm {m nA nB : Nat}
    (JA : Fin m → Vec nA) (JB : Fin m → Vec nB) (u : Vec m)
    (dAstar dAonly : Vec nA) (dBstar : Vec nB)
    (hA : ∀ i, dAstar i = jacT JA u i)
    (hB : ∀ j, dBstar j = jacT JB u j)
    (hsame : ∀ r, jac JA dAonly r = jac JA dAstar r + jac JB dBstar r)
    (hpart : ∃ j, dBstar j ≠ 0) :
    dot dAstar dAstar + dot dBstar dBstar
        + dot (fun i => dAonly i - dAstar i) (fun i => dAonly i - dAstar i) + dot dBstar dBstar
      = dot dAonly dAonly
      ∧ dot dAstar dAstar + dot dBstar dBstar < dot dAonly dAonly := by
  have hcross : dot dAstar (fun i => dAonly i - dAstar i) = dot dBstar dBstar := by
    have h1 : dot dAstar (fun i => dAonly i - dAstar i) = dot (jacT JA u) (fun i => dAonly i - dAstar i) := by
      unfold dot; exact vsum_congr _ _ (fun i => by rw [hA i])
    rw [h1, jacT_adjoint]
    have h2 : dot u (jac JA (fun i => dAonly i - dAstar i)) = dot u (jac JB dBstar) := by
      unfold dot
      exact vsum_congr _ _ (fun r => by rw [jac_sub, hsame r]; grind)
    rw [h2, ← jacT_adjoint]
    unfold dot; exact vsum_congr _ _ (fun j => by rw [hB j])
  have hpyth : dot dAonly dAonly
      = dot dAstar dAstar + 2 * dot dAstar (fun i => dAonly i - dAstar i)
        + dot (fun i => dAonly i - dAstar i) (fun i => dAonly i - dAstar i) := by
    unfold dot
    have h := vsum_lin2 (fun i => dAonly i * dAonly i)
      (fun i => dAstar i * dAstar i + (dAonly i - dAstar i) * (dAonly i - dAstar i))
      (fun i => dAstar i * (dAonly i - dAstar i)) 1 2 (fun i => by grind)
    rw [h, vsum_add]; grind
  have hid : dot dAstar dAstar + dot dBstar dBstar
        + dot (fun i => dAonly i - dAstar i) (fun i => dAonly i - dAstar i) + dot dBstar dBstar
      = dot dAonly dAonly := by
    rw [hpyth, hcross]; grind
  constructor
  · exact hid
  · have h1 := dot_self_nonneg (fun i => dAonly i - dAstar i)
    have h2 := dot_self_pos dBstar hpart
    grind

/-- **(g3) Exact dynamics under wrong-only optimization (zero separate protection term)**:
  when the regularized Gauss-Newton step `d` minimizes only wrong-trace discrepancy
  `(J_Wᵀ W_W J_W + λ I) d = -J_Wᵀ W_W e_W`, (i) wrong discrepancy strictly contracts,
  (ii) any uncoupled trace `J_c ⊥ d` has identically zero squared drift, and
  (iii) any coupled trace `J_c` with `⟨J_c, d⟩ ≠ 0` moves by exact squared drift `⟨J_c, d⟩² > 0`. -/
theorem wrong_only_unprotected_dynamics {m n : Nat}
    (JW : Fin m → Vec n) (wr eW : Vec m) (lam : Rat) (d Jc : Vec n)
    (hw : ∀ r, 0 ≤ wr r) (hl : 0 < lam)
    (hsolve : ∀ i, gnOp JW wr lam d i = -(jacT JW (fun r => wr r * eW r) i))
    (hg : ∃ i, jacT JW (fun r => wr r * eW r) i ≠ 0) :
    vsum (fun r => wr r * ((eW r + jac JW d r) * (eW r + jac JW d r)))
        < vsum (fun r => wr r * (eW r * eW r))
      ∧ (dot Jc d = 0 → dot Jc d * dot Jc d = 0)
      ∧ (dot Jc d ≠ 0 → 0 < dot Jc d * dot Jc d) := by
  refine ⟨(unified_self_heals JW wr eW lam d hw hl hsolve hg).2, ?_, ?_⟩
  · intro hz; rw [hz]; grind
  · intro hne; exact sq_pos_of_ne hne

/-! ## (h) Coupled full-parameter VJP+JVP directional step and BF16 error-feedback conservation -/

/-- **(h1) Exact coupled VJP+JVP line-search step**:
  for residual `r`, full-parameter Jacobian `J`, exact VJP gradient `g = Jᵀ r`, positive diagonal
  harmony metric `D > 0`, direction `S = -D ⊙ g`, and forward-mode JVP `q = J S`:
  (i) the directional slope is strictly downhill `⟨r, q⟩ = -Σ Dᵢ gᵢ² < 0` whenever `g ≠ 0`,
  (ii) whenever `q ≠ 0`, the exact JVP step length `α* = -⟨r, q⟩ / ‖q‖² > 0` satisfies the exact
       Pythagorean residual reduction `‖r + α* q‖² = ‖r‖² - ⟨r, q⟩² / ‖q‖² < ‖r‖²`. -/
theorem coupled_jvp_step_downhill {m n : Nat} (J : Fin m → Vec n) (r : Vec m) (D : Vec n)
    (hD : ∀ i, 0 < D i) (hg : ∃ i, jacT J r i ≠ 0) :
    let g : Vec n := jacT J r
    let S : Vec n := fun i => -(D i * g i)
    let q : Vec m := jac J S
    dot r q = -(vsum (fun i => D i * (g i * g i)))
      ∧ dot r q < 0
      ∧ ((∃ k, q k ≠ 0) →
          let α : Rat := -(dot r q) / dot q q
          0 < α
            ∧ dot (fun k => r k + α * q k) (fun k => r k + α * q k)
                = dot r r - (dot r q * dot r q) / dot q q
            ∧ dot (fun k => r k + α * q k) (fun k => r k + α * q k) < dot r r) := by
  intro g S q
  have hrq : dot r q = -(vsum (fun i => D i * (g i * g i))) := by
    have hadj : dot r q = dot g S := (jacT_adjoint J r S).symm
    rw [hadj]
    unfold dot
    have hlin := vsum_lin2
      (fun i => g i * -(D i * g i))
      (fun i => D i * (g i * g i))
      (fun i => D i * (g i * g i))
      (-1) 0 (fun i => by grind)
    rw [hlin]; grind
  have hsum_pos : 0 < vsum (fun i => D i * (g i * g i)) := by
    obtain ⟨i0, hi0⟩ := hg
    have hp0 : 0 < D i0 * (g i0 * g i0) := Rat.mul_pos (hD i0) (sq_pos_of_ne hi0)
    exact vsum_pos _
      (fun i => Rat.mul_nonneg (by have := hD i; grind) (sq_nonneg (g i)))
      ⟨i0, by grind⟩
  have hrq_neg : dot r q < 0 := by grind
  refine ⟨hrq, hrq_neg, ?_⟩
  intro hq_ne α
  have hqq_pos : 0 < dot q q := dot_self_pos q hq_ne
  have hα_pos : 0 < α := by
    show 0 < -(dot r q) / dot q q
    rw [Rat.div_def]
    exact Rat.mul_pos (by grind) (Rat.inv_pos.mpr hqq_pos)
  have hexp : dot (fun k => r k + α * q k) (fun k => r k + α * q k)
      = dot r r + 2 * α * dot r q + α * α * dot q q := by
    unfold dot
    have h1 := vsum_lin2
      (fun k => (r k + α * q k) * (r k + α * q k))
      (fun k => r k * r k + α * α * (q k * q k))
      (fun k => r k * q k)
      1 (2 * α) (fun k => by grind)
    rw [h1, vsum_add, vsum_smul]
    grind
  have hid : dot (fun k => r k + α * q k) (fun k => r k + α * q k)
      = dot r r - (dot r q * dot r q) / dot q q := by
    rw [hexp]
    have hqq_ne : dot q q ≠ 0 := by grind
    show dot r r + 2 * (-(dot r q) / dot q q) * dot r q
        + (-(dot r q) / dot q q) * (-(dot r q) / dot q q) * dot q q
      = dot r r - (dot r q * dot r q) / dot q q
    grind
  have hdrop_pos : 0 < (dot r q * dot r q) / dot q q := by
    rw [Rat.div_def]
    exact Rat.mul_pos (sq_pos_of_ne (by grind)) (Rat.inv_pos.mpr hqq_pos)
  exact ⟨hα_pos, hid, by grind⟩

/-- **(h2) Unfreezing participating weights strictly strengthens coupled VJP+JVP descent**:
  partitioning participating weights into `(A, B)` with positive metrics `DA, DB > 0`,
  the joint downhill magnitude equals `Σ DAᵢ gAᵢ² + Σ DBⱼ gBⱼ²`, strictly exceeding
  the frozen-`B` descent magnitude whenever any unfrozen weight has nonzero gradient `gB ≠ 0`,
  and staying strictly positive even at an `A`-only stationary point (`gA = 0`). -/
theorem coupled_harmony_unfreezing_strict_slope {m nA nB : Nat}
    (JA : Fin m → Vec nA) (JB : Fin m → Vec nB) (r : Vec m)
    (DA : Vec nA) (DB : Vec nB)
    (hDA : ∀ i, 0 < DA i) (hDB : ∀ j, 0 < DB j)
    (hgB : ∃ j, jacT JB r j ≠ 0) :
    let gA : Vec nA := jacT JA r
    let gB : Vec nB := jacT JB r
    let SA : Vec nA := fun i => -(DA i * gA i)
    let SB : Vec nB := fun j => -(DB j * gB j)
    (-(dot r (jacJoint JA JB SA SB))
        = vsum (fun i => DA i * (gA i * gA i)) + vsum (fun j => DB j * (gB j * gB j)))
      ∧ (-(dot r (jac JA SA)) < -(dot r (jacJoint JA JB SA SB)))
      ∧ (0 < -(dot r (jacJoint JA JB SA SB))) := by
  intro gA gB SA SB
  have hsplit : dot r (jacJoint JA JB SA SB) = dot r (jac JA SA) + dot r (jac JB SB) := by
    unfold dot jacJoint
    have h := vsum_lin2
      (fun k => r k * (jac JA SA k + jac JB SB k))
      (fun k => r k * jac JA SA k)
      (fun k => r k * jac JB SB k) 1 1 (fun k => by grind)
    rw [h]; grind
  have hA : dot r (jac JA SA) = -(vsum (fun i => DA i * (gA i * gA i))) := by
    rw [← jacT_adjoint]
    unfold dot
    have h := vsum_lin2 (fun i => gA i * -(DA i * gA i))
      (fun i => DA i * (gA i * gA i)) (fun i => DA i * (gA i * gA i)) (-1) 0 (fun i => by grind)
    rw [h]; grind
  have hB : dot r (jac JB SB) = -(vsum (fun j => DB j * (gB j * gB j))) := by
    rw [← jacT_adjoint]
    unfold dot
    have h := vsum_lin2 (fun j => gB j * -(DB j * gB j))
      (fun j => DB j * (gB j * gB j)) (fun j => DB j * (gB j * gB j)) (-1) 0 (fun j => by grind)
    rw [h]; grind
  have hA_nn : 0 ≤ vsum (fun i => DA i * (gA i * gA i)) :=
    vsum_nonneg _ (fun i => Rat.mul_nonneg (by have := hDA i; grind) (sq_nonneg (gA i)))
  have hB_pos : 0 < vsum (fun j => DB j * (gB j * gB j)) := by
    obtain ⟨j0, hj0⟩ := hgB
    have hp0 : 0 < DB j0 * (gB j0 * gB j0) := Rat.mul_pos (hDB j0) (sq_pos_of_ne hj0)
    exact vsum_pos _
      (fun j => Rat.mul_nonneg (by have := hDB j; grind) (sq_nonneg (gB j)))
      ⟨j0, by grind⟩
  refine ⟨by rw [hsplit, hA, hB]; grind, by rw [hsplit, hA, hB]; grind, by rw [hsplit, hA, hB]; grind⟩

/-- Prefix sum of a scalar sequence `u(0) + ... + u(T-1)`. -/
def stepSum (u : Nat → Rat) : Nat → Rat
  | 0 => 0
  | k + 1 => stepSum u k + u k

/-- **(h3) Exact BF16 error-feedback conservation (`full_state.accumulate`)**:
  when quantized weights `w_t` and F64 remainders `e_t` satisfy `w_{t+1} + e_{t+1} = w_t + e_t + u_t`
  at every step, zero sub-ULP update signal is ever permanently lost:
  `(w_T - w_0) + e_T = e_0 + Σ_{t < T} u_t` for all `T`. -/
theorem error_feedback_bf16_conservation (w e u : Nat → Rat)
    (hstep : ∀ t, w (t + 1) + e (t + 1) = w t + e t + u t) :
    ∀ T, (w T - w 0) + e T = e 0 + stepSum u T := by
  intro T
  induction T with
  | zero =>
    unfold stepSum; grind
  | succ k ih =>
    unfold stepSum
    have hk := hstep k
    grind

/-- **(h4) Exact Hutchinson block-curvature trace identity (`estimate_block_jacobi_metric`)**:
  for any tensor Jacobian `J : Fin m → Vec n` and any isotropic probe ensemble `V : Fin K → Vec m`
  with uniform weight `w` satisfying `Σ_k w * V_k(a) * V_k(b) = δ_{ab}` (the exact population
  second-moment identity of Rademacher probes `v ∈ {-1, +1}^m`), the average squared VJP norm
  equals the exact Gauss-Newton block trace `tr(Jᵀ J) = ‖J‖_F² ≥ 0`. -/
theorem hutchinson_block_trace_identity {K m n : Nat}
    (J : Fin m → Vec n) (V : Fin K → Vec m) (w : Rat)
    (hiso : ∀ a b : Fin m, vsum (fun k => w * (V k a * V k b)) = if a = b then 1 else 0) :
    vsum (fun k => w * dot (jacT J (V k)) (jacT J (V k)))
        = vsum (fun a => vsum (fun i => J a i * J a i))
      ∧ 0 ≤ vsum (fun a => vsum (fun i => J a i * J a i)) := by
  have hterm : ∀ k : Fin K,
      w * dot (jacT J (V k)) (jacT J (V k))
        = vsum (fun i => vsum (fun a => vsum (fun b =>
            (J a i * J b i) * (w * (V k a * V k b))))) := by
    intro k
    unfold dot jacT
    rw [← vsum_smul]
    apply vsum_congr
    intro i
    have hexp :
        w * (vsum (fun a => J a i * V k a) * vsum (fun b => J b i * V k b))
          = vsum (fun a => vsum (fun b => (J a i * J b i) * (w * (V k a * V k b)))) := by
      have h1 : vsum (fun a => J a i * V k a) * vsum (fun b => J b i * V k b)
          = vsum (fun a => (J a i * V k a) * vsum (fun b => J b i * V k b)) := by
        rw [show vsum (fun a => J a i * V k a) * vsum (fun b => J b i * V k b)
            = vsum (fun b => J b i * V k b) * vsum (fun a => J a i * V k a) by grind]
        rw [← vsum_smul]
        exact vsum_congr _ _ (fun a => by grind)
      rw [h1, ← vsum_smul]
      apply vsum_congr
      intro a
      rw [show w * ((J a i * V k a) * vsum (fun b => J b i * V k b))
          = (w * (J a i * V k a)) * vsum (fun b => J b i * V k b) by grind]
      rw [← vsum_smul]
      exact vsum_congr _ _ (fun b => by grind)
    exact hexp
  have hsum :
      vsum (fun k => w * dot (jacT J (V k)) (jacT J (V k)))
        = vsum (fun i => vsum (fun a => J a i * J a i)) := by
    rw [vsum_congr _ _ hterm]
    rw [vsum_comm (fun k i => vsum (fun a => vsum (fun b => (J a i * J b i) * (w * (V k a * V k b)))))]
    apply vsum_congr
    intro i
    rw [vsum_comm (fun k a => vsum (fun b => (J a i * J b i) * (w * (V k a * V k b))))]
    apply vsum_congr
    intro a
    rw [vsum_comm (fun k b => (J a i * J b i) * (w * (V k a * V k b)))]
    have hinner :
        vsum (fun b => vsum (fun k => (J a i * J b i) * (w * (V k a * V k b))))
          = (J a i * J a i) * vsum (fun b => if b = a then (1 : Rat) else 0) := by
      rw [← vsum_smul]
      apply vsum_congr
      intro b
      rw [vsum_smul, hiso a b]
      by_cases hba : b = a
      · subst hba; simp
      · have hab : a ≠ b := fun h => hba h.symm
        simp [hba, hab]
    rw [hinner, vsum_delta a]; grind
  have hcomm : vsum (fun i => vsum (fun a => J a i * J a i))
      = vsum (fun a => vsum (fun i => J a i * J a i)) :=
    vsum_comm (fun i a => J a i * J a i)
  constructor
  · rw [hsum, hcomm]
  · exact vsum_nonneg _ (fun a => vsum_nonneg _ (fun i => sq_nonneg (J a i)))

/-- **(h5) Exact reparameterization invariance of the Block-Jacobi curvature metric (`D_t = 1 / h_t`)**:
  rescaling any participating tensor blocks `A, B` by arbitrary positive factors `cA, cB > 0`
  (`J̃_A = cA⁻¹ J_A`, `J̃_B = cB⁻¹ J_B`, average diagonal curvatures `h̃_A = cA⁻² h_A`, `h̃_B = cB⁻² h_B`,
  such as Gemma 4's `layer_output_scale = 0.0178` vs `norm = 128` vs 2D matrices) leaves:
  (i) both preconditioned metrics strictly positive (`D̃_A, D̃_B > 0`, so Theorem `h1` guarantees descent),
  (ii) the coupled forward-mode JVP trace step `q̃ = q` identically invariant,
  (iii) the directional slope `⟨r, q̃⟩ = ⟨r, q⟩` identically invariant, and
  (iv) the exact JVP step length `α̃* = α*` identically invariant. -/
theorem block_jacobi_reparameterization_invariant {m nA nB : Nat}
    (JA : Fin m → Vec nA) (JB : Fin m → Vec nB) (r : Vec m)
    (hA hB cA cB : Rat)
    (hhA : 0 < hA) (hhB : 0 < hB) (hcA : 0 < cA) (hcB : 0 < cB) :
    let DA : Rat := 1 / hA
    let DB : Rat := 1 / hB
    let JAt : Fin m → Vec nA := fun k i => JA k i / cA
    let JBt : Fin m → Vec nB := fun k j => JB k j / cB
    let DAt : Rat := 1 / (hA / (cA * cA))
    let DBt : Rat := 1 / (hB / (cB * cB))
    let SA : Vec nA := fun i => -(DA * jacT JA r i)
    let SB : Vec nB := fun j => -(DB * jacT JB r j)
    let SAt : Vec nA := fun i => -(DAt * jacT JAt r i)
    let SBt : Vec nB := fun j => -(DBt * jacT JBt r j)
    let q : Vec m := jacJoint JA JB SA SB
    let qt : Vec m := jacJoint JAt JBt SAt SBt
    0 < DAt ∧ 0 < DBt
      ∧ (∀ k, qt k = q k)
      ∧ dot r qt = dot r q
      ∧ -(dot r qt) / dot qt qt = -(dot r q) / dot q q := by
  intro DA DB JAt JBt DAt DBt SA SB SAt SBt q qt
  have hcA_ne : cA ≠ 0 := by grind
  have hcB_ne : cB ≠ 0 := by grind
  have hhA_ne : hA ≠ 0 := by grind
  have hhB_ne : hB ≠ 0 := by grind
  have hDAt_eq : DAt = (cA * cA) * DA := by
    show 1 / (hA / (cA * cA)) = (cA * cA) * (1 / hA)
    grind
  have hDBt_eq : DBt = (cB * cB) * DB := by
    show 1 / (hB / (cB * cB)) = (cB * cB) * (1 / hB)
    grind
  have hDA_pos : 0 < DA := by
    show 0 < 1 / hA; rw [Rat.div_def]; exact Rat.mul_pos (by decide) (Rat.inv_pos.mpr hhA)
  have hDB_pos : 0 < DB := by
    show 0 < 1 / hB; rw [Rat.div_def]; exact Rat.mul_pos (by decide) (Rat.inv_pos.mpr hhB)
  have hDAt_pos : 0 < DAt := by
    rw [hDAt_eq]; exact Rat.mul_pos (Rat.mul_pos hcA hcA) hDA_pos
  have hDBt_pos : 0 < DBt := by
    rw [hDBt_eq]; exact Rat.mul_pos (Rat.mul_pos hcB hcB) hDB_pos
  have hgAt : ∀ i, jacT JAt r i = jacT JA r i / cA := by
    intro i
    unfold jacT
    have : vsum (fun k => (JA k i / cA) * r k) = (1 / cA) * vsum (fun k => JA k i * r k) := by
      rw [← vsum_smul]
      exact vsum_congr _ _ (fun k => by grind)
    rw [this]; grind
  have hgBt : ∀ j, jacT JBt r j = jacT JB r j / cB := by
    intro j
    unfold jacT
    have : vsum (fun k => (JB k j / cB) * r k) = (1 / cB) * vsum (fun k => JB k j * r k) := by
      rw [← vsum_smul]
      exact vsum_congr _ _ (fun k => by grind)
    rw [this]; grind
  have hSAt : ∀ i, SAt i = cA * SA i := by
    intro i
    show -(DAt * jacT JAt r i) = cA * -(DA * jacT JA r i)
    rw [hDAt_eq, hgAt i]; grind
  have hSBt : ∀ j, SBt j = cB * SB j := by
    intro j
    show -(DBt * jacT JBt r j) = cB * -(DB * jacT JB r j)
    rw [hDBt_eq, hgBt j]; grind
  have hq_eq : ∀ k, qt k = q k := by
    intro k
    show jac JAt SAt k + jac JBt SBt k = jac JA SA k + jac JB SB k
    unfold jac dot
    have hA_eq : vsum (fun i => JAt k i * SAt i) = vsum (fun i => JA k i * SA i) :=
      vsum_congr _ _ (fun i => by show (JA k i / cA) * SAt i = JA k i * SA i; rw [hSAt i]; grind)
    have hB_eq : vsum (fun j => JBt k j * SBt j) = vsum (fun j => JB k j * SB j) :=
      vsum_congr _ _ (fun j => by show (JB k j / cB) * SBt j = JB k j * SB j; rw [hSBt j]; grind)
    rw [hA_eq, hB_eq]
  have hdot_rq : dot r qt = dot r q := by
    unfold dot; exact vsum_congr _ _ (fun k => by rw [hq_eq k])
  have hdot_qq : dot qt qt = dot q q := by
    unfold dot; exact vsum_congr _ _ (fun k => by rw [hq_eq k])
  refine ⟨hDAt_pos, hDBt_pos, hq_eq, hdot_rq, ?_⟩
  rw [hdot_rq, hdot_qq]

/-! ## (i) Layer-by-layer causal forward sweep with full-block scale-invariant Gauss-Newton harmony -/

/-- **(i1) Causal layer-by-layer forward sweep eliminates cross-layer bilinear overshoot**:
  for a 2-layer composition `y(w₁, w₂) = w₂ (w₁ x)` with nonzero input `x ≠ 0`:
  (a) any simultaneous first-order update `(w₁ + δ₁, w₂ + δ₂)` matching the linearized target
      `w₂ w₁ x + (w₂ δ₁ + w₁ δ₂) x = y*` suffers exact nonlinear cross-layer error
      `(w₂ + δ₂)(w₁ + δ₁) x - y* = δ₂ δ₁ x ≠ 0` whenever `δ₁ ≠ 0` and `δ₂ ≠ 0`;
  (b) a causal layer-by-layer forward sweep — updating layer 1 first (`w₁' = w₁ + δ₁`),
      propagating the exact nonlinear state `h₁' = w₁' x`, and solving layer 2 directly on `h₁'`
      (`w₂' = y* / h₁'`) — achieves identically zero error `w₂' h₁' - y* = 0`. -/
theorem causal_forward_sweep_eliminates_cross_layer_overshoot
    (w1 w2 d1 d2 x yStar : Rat)
    (hx : x ≠ 0) (hd1 : d1 ≠ 0) (hd2 : d2 ≠ 0)
    (hlin : w2 * w1 * x + (w2 * d1 + w1 * d2) * x = yStar)
    (hh1 : (w1 + d1) * x ≠ 0) :
    ((w2 + d2) * ((w1 + d1) * x) - yStar = d2 * d1 * x)
      ∧ ((w2 + d2) * ((w1 + d1) * x) - yStar ≠ 0)
      ∧ ((yStar / ((w1 + d1) * x)) * ((w1 + d1) * x) - yStar = 0) := by
  have herr : (w2 + d2) * ((w1 + d1) * x) - yStar = d2 * d1 * x := by
    grind
  have hne : d2 * d1 * x ≠ 0 := by
    intro hz
    rcases Rat.mul_eq_zero.mp hz with h12 | hx0
    · rcases Rat.mul_eq_zero.mp h12 with h20 | h10
      · exact hd2 h20
      · exact hd1 h10
    · exact hx hx0
  have hcausal : (yStar / ((w1 + d1) * x)) * ((w1 + d1) * x) - yStar = 0 := by
    grind
  exact ⟨herr, by rw [herr]; exact hne, hcausal⟩

/-- Scale-invariant metric-regularized block Gauss-Newton operator
  `H_{D,λ}(d)_i = (Jᵀ J d)_i + (λ / D_i) d_i` for solving ALL participating weights of one block
  simultaneously in natural curvature units `D_i > 0` with dimensionless ridge `λ > 0`. -/
def metricGnOp {m n : Nat} (J : Fin m → Vec n) (D : Vec n) (lam : Rat) (d : Vec n) : Vec n :=
  fun i => jacT J (jac J d) i + (lam / D i) * d i

/-- Exact quadratic form of `metricGnOp`: `⟨H_{D,λ} d, d⟩ = ‖J d‖² + λ Σ_i d_i² / D_i`. -/
theorem metricGnOp_quadratic_form {m n : Nat} (J : Fin m → Vec n) (D : Vec n) (lam : Rat) (d : Vec n) :
    dot (metricGnOp J D lam d) d
      = dot (jac J d) (jac J d) + lam * vsum (fun i => (d i * d i) / D i) := by
  unfold metricGnOp
  have hsplit : dot (fun i => jacT J (jac J d) i + (lam / D i) * d i) d
      = dot (jacT J (jac J d)) d + vsum (fun i => ((lam / D i) * d i) * d i) := by
    unfold dot
    rw [vsum_lin2 (fun i => (jacT J (jac J d) i + (lam / D i) * d i) * d i)
      (fun i => jacT J (jac J d) i * d i)
      (fun i => ((lam / D i) * d i) * d i) 1 1 (fun i => by grind)]
    grind
  rw [hsplit, jacT_adjoint]
  have hreg : vsum (fun i => ((lam / D i) * d i) * d i) = lam * vsum (fun i => (d i * d i) / D i) := by
    rw [← vsum_smul]
    exact vsum_congr _ _ (fun i => by grind)
  rw [hreg]

/-- **(i2) Full-block metric-regularized Gauss-Newton is strictly PD and strictly contracts trace error**:
  inside any single block `k` with all participating weights unfrozen, positive metric `D_i > 0`,
  and dimensionless ridge `λ > 0`:
  (a) `⟨H_{D,λ} d, d⟩ > 0` for every nonzero block displacement `d ≠ 0`;
  (b) any solution `d` of `(Jᵀ J + λ D⁻¹) d = -Jᵀ r` with nonzero gradient `Jᵀ r ≠ 0` strictly
      contracts the block's squared trace residual:
      `‖r + J d‖² = ‖r‖² - ‖J d‖² - 2λ Σ_i d_i² / D_i < ‖r‖²`. -/
theorem block_metric_gn_pd_and_descent {m n : Nat}
    (J : Fin m → Vec n) (D : Vec n) (r : Vec m) (lam : Rat) (d : Vec n)
    (hD : ∀ i, 0 < D i) (hl : 0 < lam)
    (hsolve : ∀ i, metricGnOp J D lam d i = -(jacT J r i))
    (hg : ∃ i, jacT J r i ≠ 0) :
    (∀ v : Vec n, (∃ i, v i ≠ 0) → 0 < dot (metricGnOp J D lam v) v)
      ∧ dot (fun k => r k + jac J d k) (fun k => r k + jac J d k)
          = dot r r - dot (jac J d) (jac J d) - 2 * lam * vsum (fun i => (d i * d i) / D i)
      ∧ dot (fun k => r k + jac J d k) (fun k => r k + jac J d k) < dot r r := by
  have hpd : ∀ v : Vec n, (∃ i, v i ≠ 0) → 0 < dot (metricGnOp J D lam v) v := by
    intro v hv
    rw [metricGnOp_quadratic_form]
    have h1 : 0 ≤ dot (jac J v) (jac J v) := dot_self_nonneg (jac J v)
    obtain ⟨i0, hi0⟩ := hv
    have hreg_pos : 0 < vsum (fun i => (v i * v i) / D i) := by
      apply vsum_pos
      · intro i
        rw [Rat.div_def]
        exact Rat.mul_nonneg (sq_nonneg (v i)) (by have := Rat.inv_pos.mpr (hD i); grind)
      · refine ⟨i0, ?_⟩
        rw [Rat.div_def]
        have hp := Rat.mul_pos (sq_pos_of_ne hi0) (Rat.inv_pos.mpr (hD i0))
        grind
    have h2 : 0 < lam * vsum (fun i => (v i * v i) / D i) := Rat.mul_pos hl hreg_pos
    grind
  have hd_ne : ∃ i, d i ≠ 0 := by
    apply exists_ne_zero_of_not_forall
    intro hall
    obtain ⟨i0, hi0⟩ := hg
    apply hi0
    have h0 := hsolve i0
    have hzero : metricGnOp J D lam d i0 = 0 := by
      unfold metricGnOp jacT jac dot
      have hjd : ∀ k, vsum (fun j => J k j * d j) = 0 := fun k => by
        rw [vsum_congr _ (fun _ => (0 : Rat)) (fun j => by rw [hall j]; grind), vsum_zero]
      have hjt : vsum (fun k => J k i0 * vsum (fun j => J k j * d j)) = 0 := by
        rw [vsum_congr _ (fun _ => (0 : Rat)) (fun k => by rw [hjd k]; grind), vsum_zero]
      rw [hjt, hall i0]; grind
    grind
  have hcross : dot r (jac J d) = -(dot (jac J d) (jac J d) + lam * vsum (fun i => (d i * d i) / D i)) := by
    rw [← jacT_adjoint]
    have hneg : dot (jacT J r) d = -(dot (metricGnOp J D lam d) d) := by
      unfold dot
      have h := vsum_lin2 (fun i => jacT J r i * d i)
        (fun i => metricGnOp J D lam d i * d i)
        (fun i => metricGnOp J D lam d i * d i)
        (-1) 0 (fun i => by have := hsolve i; grind)
      rw [h]; grind
    rw [hneg, metricGnOp_quadratic_form]
  have hexp : dot (fun k => r k + jac J d k) (fun k => r k + jac J d k)
      = dot r r + 2 * dot r (jac J d) + dot (jac J d) (jac J d) := by
    unfold dot
    have h := vsum_lin2
      (fun k => (r k + jac J d k) * (r k + jac J d k))
      (fun k => r k * r k + jac J d k * jac J d k)
      (fun k => r k * jac J d k)
      1 2 (fun k => by grind)
    rw [h, vsum_add]; grind
  have hid : dot (fun k => r k + jac J d k) (fun k => r k + jac J d k)
      = dot r r - dot (jac J d) (jac J d) - 2 * lam * vsum (fun i => (d i * d i) / D i) := by
    rw [hexp, hcross]; grind
  have hdrop : 0 < dot (jac J d) (jac J d) + 2 * lam * vsum (fun i => (d i * d i) / D i) := by
    have hp := hpd d hd_ne
    rw [metricGnOp_quadratic_form] at hp
    have h1 : 0 ≤ dot (jac J d) (jac J d) := dot_self_nonneg (jac J d)
    have h2 : 0 ≤ lam * vsum (fun i => (d i * d i) / D i) := by
      have := vsum_nonneg (fun i => (d i * d i) / D i) (fun i => by
        rw [Rat.div_def]
        exact Rat.mul_nonneg (sq_nonneg (d i)) (by have := Rat.inv_pos.mpr (hD i); grind))
      exact Rat.mul_nonneg (by grind) this
    grind
  exact ⟨hpd, hid, by grind⟩

/-- **(i3) Exact reparameterization invariance of full-block metric-regularized Gauss-Newton**:
  rescaling EVERY participating weight coordinate inside block `k` by arbitrary positive per-parameter
  factors `c_i > 0` (`J̃_{k,i} = J_{k,i} / c_i`, Block-Jacobi metric `D̃_i = c_i² D_i` — covering
  tiny `layer_output_scale = 0.0178`, giant `norm = 128`, and 2D matrices simultaneously):
  if `d` solves `(Jᵀ J + λ D⁻¹) d = -Jᵀ r`, then `d̃_i = c_i d_i` is the UNIQUE exact solution of
  `(J̃ᵀ J̃ + λ D̃⁻¹) d̃ = -J̃ᵀ r`, producing identically the same trace step `J̃ d̃ = J d` and the
  same metric-regularized energy for every dimensionless ridge `λ > 0`. -/
theorem block_metric_gn_reparameterization_invariant {m n : Nat}
    (J : Fin m → Vec n) (D c : Vec n) (r : Vec m) (lam : Rat) (d : Vec n)
    (hD : ∀ i, 0 < D i) (hc : ∀ i, 0 < c i) (hl : 0 < lam)
    (hsolve : ∀ i, metricGnOp J D lam d i = -(jacT J r i)) :
    let Jt : Fin m → Vec n := fun k i => J k i / c i
    let Dt : Vec n := fun i => (c i * c i) * D i
    let dt : Vec n := fun i => c i * d i
    (∀ k, jac Jt dt k = jac J d k)
      ∧ (∀ i, metricGnOp Jt Dt lam dt i = -(jacT Jt r i))
      ∧ (∀ dt2 : Vec n, (∀ i, metricGnOp Jt Dt lam dt2 i = -(jacT Jt r i)) → ∀ i, dt2 i = dt i) := by
  intro Jt Dt dt
  have hc_ne : ∀ i, c i ≠ 0 := fun i => by have := hc i; grind
  have hD_ne : ∀ i, D i ≠ 0 := fun i => by have := hD i; grind
  have hDt_pos : ∀ i, 0 < Dt i := fun i => Rat.mul_pos (Rat.mul_pos (hc i) (hc i)) (hD i)
  have hjac : ∀ k, jac Jt dt k = jac J d k := by
    intro k
    unfold jac dot
    exact vsum_congr _ _ (fun i => by
      show (J k i / c i) * (c i * d i) = J k i * d i
      have := hc_ne i; grind)
  have hjacT : ∀ (u : Vec m) (i : Fin n), jacT Jt u i = jacT J u i / c i := by
    intro u i
    unfold jacT
    have : vsum (fun k => (J k i / c i) * u k) = (1 / c i) * vsum (fun k => J k i * u k) := by
      rw [← vsum_smul]
      exact vsum_congr _ _ (fun k => by have := hc_ne i; grind)
    rw [this]; have := hc_ne i; grind
  have hsol_t : ∀ i, metricGnOp Jt Dt lam dt i = -(jacT Jt r i) := by
    intro i
    unfold metricGnOp
    have hjt_jd : jacT Jt (jac Jt dt) i = jacT J (jac J d) i / c i := by
      have hcongr : jacT Jt (jac Jt dt) i = jacT Jt (jac J d) i := by
        unfold jacT; exact vsum_congr _ _ (fun k => by rw [hjac k])
      rw [hcongr, hjacT (jac J d) i]
    rw [hjt_jd, hjacT r i]
    have hreg : (lam / Dt i) * dt i = ((lam / D i) * d i) / c i := by
      show (lam / ((c i * c i) * D i)) * (c i * d i) = ((lam / D i) * d i) / c i
      have h1 := hc_ne i; have h2 := hD_ne i; grind
    rw [hreg]
    have h0 := hsolve i
    unfold metricGnOp at h0
    have h1 := hc_ne i
    grind
  have huniq : ∀ dt2 : Vec n, (∀ i, metricGnOp Jt Dt lam dt2 i = -(jacT Jt r i)) → ∀ i, dt2 i = dt i := by
    intro dt2 h2
    let diff : Vec n := fun i => dt2 i - dt i
    have hdiff0 : ∀ i, metricGnOp Jt Dt lam diff i = 0 := by
      intro i
      unfold metricGnOp
      have hsub_j : ∀ k, jac Jt diff k = jac Jt dt2 k - jac Jt dt k := jac_sub Jt dt2 dt
      have hsub_jt : jacT Jt (jac Jt diff) i = jacT Jt (jac Jt dt2) i - jacT Jt (jac Jt dt) i := by
        unfold jacT
        rw [vsum_lin2 _ (fun k => Jt k i * jac Jt dt2 k) (fun k => Jt k i * jac Jt dt k) 1 (-1)
          (fun k => by rw [hsub_j k]; grind)]
        grind
      rw [hsub_jt]
      have ha := h2 i; have hb := hsol_t i
      unfold metricGnOp at ha hb
      show (jacT Jt (jac Jt dt2) i - jacT Jt (jac Jt dt) i) + (lam / Dt i) * (dt2 i - dt i) = 0
      grind
    have hqf0 : dot (metricGnOp Jt Dt lam diff) diff = 0 := by
      unfold dot
      rw [vsum_congr _ (fun _ => (0 : Rat)) (fun i => by rw [hdiff0 i]; grind), vsum_zero]
    intro i
    by_cases heq : diff i = 0
    · show dt2 i = dt i
      have : dt2 i - dt i = 0 := heq; grind
    · have hpos : 0 < dot (metricGnOp Jt Dt lam diff) diff := by
        rw [metricGnOp_quadratic_form]
        have h1 : 0 ≤ dot (jac Jt diff) (jac Jt diff) := dot_self_nonneg _
        have hreg_pos : 0 < vsum (fun j => (diff j * diff j) / Dt j) := by
          apply vsum_pos
          · intro j
            rw [Rat.div_def]
            exact Rat.mul_nonneg (sq_nonneg _) (by have := Rat.inv_pos.mpr (hDt_pos j); grind)
          · refine ⟨i, ?_⟩
            rw [Rat.div_def]
            have hp := Rat.mul_pos (sq_pos_of_ne heq) (Rat.inv_pos.mpr (hDt_pos i))
            grind
        have h2 := Rat.mul_pos hl hreg_pos
        grind
      grind
  exact ⟨hjac, hsol_t, huniq⟩

/-- Floored Block-Jacobi diagonal metric `D_floor(h, h_floor)_i = 1 / max(h_i, h_floor)`.
  Prevents the metric ridge `λ / D_i = λ · h_i` from vanishing when a block tensor has near-zero
  or zero curvature `h_i → 0`, while leaving every active tensor with `h_i ≥ h_floor` untouched. -/
def flooredMetric {n : Nat} (h : Vec n) (hFloor : Rat) : Vec n :=
  fun i => 1 / (if h i < hFloor then hFloor else h i)

/-- **(i4) Floored Block-Jacobi metric prevents ridge collapse and preserves active invariance**:
  for any nonnegative per-parameter curvatures `h_i ≥ 0`, positive curvature floor `h_floor > 0`,
  and dimensionless ridge `λ > 0`, letting `D_floor = flooredMetric h h_floor`:
  (a) `0 < D_floor i ≤ 1 / h_floor` (strictly positive and uniformly bounded above);
  (b) `λ · h_floor ≤ λ / D_floor i` for every `i` (the metric ridge NEVER vanishes even if `h_i = 0`);
  (c) `⟨H_{D_floor,λ} v, v⟩ ≥ λ · h_floor · ‖v‖²` for all `v`, with strict positivity for all `v ≠ 0`;
  (d) whenever `h_i ≥ h_floor`, `D_floor i = 1 / h_i` identically (exact `(i3)` scale invariance
      is untouched on active tensors). -/
theorem floored_block_metric_pd_and_ridge_lower_bound {m n : Nat}
    (J : Fin m → Vec n) (h : Vec n) (hFloor lam : Rat)
    (hf : 0 < hFloor) (hl : 0 < lam) :
    let Df := flooredMetric h hFloor
    (∀ i, 0 < Df i ∧ Df i ≤ 1 / hFloor)
      ∧ (∀ i, lam * hFloor ≤ lam / Df i)
      ∧ (∀ v : Vec n, lam * hFloor * dot v v ≤ dot (metricGnOp J Df lam v) v)
      ∧ (∀ v : Vec n, (∃ i, v i ≠ 0) → 0 < dot (metricGnOp J Df lam v) v)
      ∧ (∀ i, hFloor ≤ h i → Df i = 1 / h i) := by
  intro Df
  have hf_ne : hFloor ≠ 0 := by grind
  have heff_ge : ∀ i, hFloor ≤ (if h i < hFloor then hFloor else h i) := by
    intro i
    split <;> grind
  have heff_pos : ∀ i, 0 < (if h i < hFloor then hFloor else h i) := by
    intro i
    have := heff_ge i
    grind
  have hD_bounds : ∀ i, 0 < Df i ∧ Df i ≤ 1 / hFloor := by
    intro i
    unfold Df flooredMetric
    have hep := heff_pos i
    have hge := heff_ge i
    have hpos : 0 < 1 / (if h i < hFloor then hFloor else h i) := by
      rw [Rat.div_def]
      have := Rat.inv_pos.mpr hep
      grind
    have hle : 1 / (if h i < hFloor then hFloor else h i) ≤ 1 / hFloor := by
      have hdiff : 1 / hFloor - 1 / (if h i < hFloor then hFloor else h i)
          = ((if h i < hFloor then hFloor else h i) - hFloor)
              / (hFloor * (if h i < hFloor then hFloor else h i)) := by
        have hne : (if h i < hFloor then hFloor else h i) ≠ 0 := by grind
        grind
      have hnum : 0 ≤ (if h i < hFloor then hFloor else h i) - hFloor := by grind
      have hden : 0 < hFloor * (if h i < hFloor then hFloor else h i) := Rat.mul_pos hf hep
      have hq : 0 ≤ ((if h i < hFloor then hFloor else h i) - hFloor)
          / (hFloor * (if h i < hFloor then hFloor else h i)) := by
        rw [Rat.div_def]
        exact Rat.mul_nonneg hnum (by have := Rat.inv_pos.mpr hden; grind)
      grind
    exact ⟨hpos, hle⟩
  have hridge : ∀ i, lam * hFloor ≤ lam / Df i := by
    intro i
    unfold Df flooredMetric
    have hne : (if h i < hFloor then hFloor else h i) ≠ 0 := by have := heff_pos i; grind
    have hdiv : lam / (1 / (if h i < hFloor then hFloor else h i))
        = lam * (if h i < hFloor then hFloor else h i) := by grind
    rw [hdiv]
    have hge := heff_ge i
    have hdiff : 0 ≤ lam * ((if h i < hFloor then hFloor else h i) - hFloor) :=
      Rat.mul_nonneg (by grind) (by grind)
    grind
  have hcoerc : ∀ v : Vec n, lam * hFloor * dot v v ≤ dot (metricGnOp J Df lam v) v := by
    intro v
    rw [metricGnOp_quadratic_form]
    have h1 : 0 ≤ dot (jac J v) (jac J v) := dot_self_nonneg (jac J v)
    have hterm : ∀ i, lam * hFloor * (v i * v i) ≤ lam * ((v i * v i) / Df i) := by
      intro i
      have hri := hridge i
      have hsq : 0 ≤ v i * v i := sq_nonneg (v i)
      have hDne : Df i ≠ 0 := by have := (hD_bounds i).1; grind
      have hmul : 0 ≤ (lam / Df i - lam * hFloor) * (v i * v i) :=
        Rat.mul_nonneg (by grind) hsq
      have heq : (lam / Df i) * (v i * v i) = lam * ((v i * v i) / Df i) := by grind
      grind
    have hsum_le : vsum (fun i => lam * hFloor * (v i * v i))
        ≤ vsum (fun i => lam * ((v i * v i) / Df i)) := by
      have hnonneg : 0 ≤ vsum (fun i => lam * ((v i * v i) / Df i) - lam * hFloor * (v i * v i)) :=
        vsum_nonneg _ (fun i => by have := hterm i; grind)
      have hlin : vsum (fun i => lam * ((v i * v i) / Df i) - lam * hFloor * (v i * v i))
          = vsum (fun i => lam * ((v i * v i) / Df i))
            - vsum (fun i => lam * hFloor * (v i * v i)) := by
        rw [vsum_lin2 _ (fun i => lam * ((v i * v i) / Df i))
          (fun i => lam * hFloor * (v i * v i)) 1 (-1) (fun i => by grind)]
        grind
      grind
    have hlhs : vsum (fun i => lam * hFloor * (v i * v i)) = lam * hFloor * dot v v := by
      unfold dot; rw [vsum_smul]
    have hrhs : vsum (fun i => lam * ((v i * v i) / Df i))
        = lam * vsum (fun i => (v i * v i) / Df i) := by
      rw [vsum_smul]
    grind
  have hpd : ∀ v : Vec n, (∃ i, v i ≠ 0) → 0 < dot (metricGnOp J Df lam v) v := by
    intro v hv
    obtain ⟨i0, hi0⟩ := hv
    have hv_pos : 0 < dot v v := by
      unfold dot
      apply vsum_pos
      · intro i; exact sq_nonneg (v i)
      · exact ⟨i0, by have hp := sq_pos_of_ne hi0; grind⟩
    have hlb := Rat.mul_pos (Rat.mul_pos hl hf) hv_pos
    have hc := hcoerc v
    grind
  have hactive : ∀ i, hFloor ≤ h i → Df i = 1 / h i := by
    intro i hge
    unfold Df flooredMetric
    split <;> grind
  exact ⟨hD_bounds, hridge, hcoerc, hpd, hactive⟩

/-!
## (j) Spotless Correct Manifold (Convex-Hull) + Clean-Resolution-Ball Projection

Measured on spotless `Clean-60-v2` Half 0 (`layerwise-harmony-clean60-v1`), `55%–95.2%` of the
point-mean residual `‖T*_mean - T_w‖²` (`95.2%` at `0f`) is legitimate problem-specific clean
variance (`C_LOO ‖T*_mean - T_c‖²`, different masses/velocities/numbers across the 15 spotless
correct donors), NOT wrong-vs-right capability error. Collapsing `T_w` to the zero-variance
centroid `T*_mean` therefore induces mode collapse of number representations without needing any
separate protection term to explain it.

Instead of pinning intact steps (which is a form of protection that constrains the latent space),
Section `(j)` replaces point-mean collapse with projection onto the **spotless correct convex hull**
`conv(C)` dilated by the **spotless clean resolution ball** `r_clean`:
  - **(j1) `convex_hull_projection_beats_centroid_and_discards_mode_collapse`**: exact Pythagorean
    lower bound `‖x - c̄‖² ≥ ‖x - p‖² + ‖p - c̄‖²`, proving that clean-manifold variance `‖p - c̄‖²`
    is strictly discarded while preserving 100% of out-of-hull error.
  - **(j2) `convex_hull_projection_zero_on_clean_manifold`**: exact fixed point on `conv(C)`
    (`x ∈ conv(C) → p = x` and residual `0`), uniqueness of projection, and firm non-expansiveness
    (`‖p₁ - p₂‖² ≤ ⟨x₁ - x₂, p₁ - p₂⟩`).
  - **(j3) `resolution_ball_residual_exact_equivalence`**: exact dead-zone tube residual `e_r`
    satisfies `‖e_r‖² = 0 ↔ ‖x - p‖² ≤ r²` (**Loss = 0 iff inside spotless correct resolution!**),
    lands cleanly on the resolution boundary `‖t_tube - p‖² = r²` when outside, and strictly
    contracts the residual relative to bare hull and centroid targets.
  - **(j4) `manifold_tube_floored_gn_zero_inside_and_descent_outside`**: coupled with Section `(i4)`
    floored Block-Jacobi Gauss-Newton, yields exact `d = 0` inside spotless correct resolution and
    strict directional & quadratic-model descent outside, with ZERO protection terms and ALL block
    weights unfrozen.
-/

/-- Vector subtraction helper for exact rational geometry. -/
def vsub {n : Nat} (a b : Vec n) : Vec n := fun i => a i - b i

/-- Vector addition helper for exact rational geometry. -/
def vadd {n : Nat} (a b : Vec n) : Vec n := fun i => a i + b i

/-- Membership in the convex hull `conv(C)` of `K` spotless correct donor traces. -/
def InConvexHull {K n : Nat} (C : Fin K → Vec n) (y : Vec n) : Prop :=
  ∃ a : Vec K, (∀ k, 0 ≤ a k) ∧ vsum a = 1 ∧ (∀ i, y i = vsum (fun k => a k * C k i))

/-- Euclidean centroid `c̄ = (1 / K) ∑_k C_k` of `K` spotless correct donor traces. -/
def donorCentroid {K n : Nat} (C : Fin K → Vec n) : Vec n :=
  fun i => (1 / (K : Rat)) * vsum (fun k => C k i)

/-- First-order variational characterization of Euclidean projection `p = Proj_{conv(C)}(x)`:
  `p ∈ conv(C)` and `⟨x - p, y - p⟩ ≤ 0` for every `y ∈ conv(C)`. -/
def IsConvexHullProj {K n : Nat} (C : Fin K → Vec n) (x p : Vec n) : Prop :=
  InConvexHull C p ∧ ∀ y : Vec n, InConvexHull C y → dot (vsub x p) (vsub y p) ≤ 0

/-- Sum of `1` over `Fin K` equals `(K : Rat)`. -/
theorem vsum_const_one : ∀ {K : Nat}, vsum (fun _ : Fin K => (1 : Rat)) = (K : Rat)
  | 0 => by simp [vsum]
  | K + 1 => by
    have ih := @vsum_const_one K
    simp only [vsum]
    rw [ih]
    grind

/-- Positive natural cast to `Rat` is strictly positive. -/
theorem natCast_pos_of_pos : ∀ {K : Nat}, 0 < K → (0 : Rat) < (K : Rat)
  | 0, h => absurd h (by omega)
  | 1, _ => by decide
  | K + 2, _ => by
    have ih := @natCast_pos_of_pos (K + 1) (by omega)
    grind

/-- The centroid `c̄` of `K ≥ 1` donors lies inside their convex hull `conv(C)`. -/
theorem centroid_in_convex_hull {K n : Nat} (C : Fin K → Vec n) (hK : 0 < K) :
    InConvexHull C (donorCentroid C) := by
  have hK_rat_pos : (0 : Rat) < (K : Rat) := natCast_pos_of_pos hK
  have hK_ne : (K : Rat) ≠ 0 := by grind
  refine ⟨fun _ => 1 / (K : Rat), ?_, ?_, ?_⟩
  · intro _
    rw [Rat.div_def]
    exact Rat.mul_nonneg (by grind) (by have := Rat.inv_pos.mpr hK_rat_pos; grind)
  · have hmul : vsum (fun _ : Fin K => (1 / (K : Rat)) * (1 : Rat))
        = (1 / (K : Rat)) * vsum (fun _ : Fin K => (1 : Rat)) := vsum_smul _ _
    have hcongr : vsum (fun _ : Fin K => (1 / (K : Rat)))
        = vsum (fun _ : Fin K => (1 / (K : Rat)) * (1 : Rat)) :=
      vsum_congr _ _ (fun _ => by grind)
    rw [hcongr, hmul, vsum_const_one]
    grind
  · intro i
    unfold donorCentroid
    rw [vsum_smul]

/-- **(j1) Convex-hull projection strictly discards clean-manifold mode collapse**:
  for any `K ≥ 1` spotless correct donors `C`, any wrong trace `x`, and its convex-hull projection
  `p = Proj_{conv(C)}(x)`:
  (a) `‖x - c̄‖² ≥ ‖x - p‖² + ‖p - c̄‖²` (the entire clean-manifold variance `‖p - c̄‖²` between
      the problem's nearest spotless match `p` and the donor centroid `c̄` is discarded);
  (b) whenever `p ≠ c̄`, `‖x - p‖² < ‖x - c̄‖²` strictly (eliminating centroid mode collapse with
      ZERO protection terms). -/
theorem convex_hull_projection_beats_centroid_and_discards_mode_collapse {K n : Nat}
    (C : Fin K → Vec n) (x p : Vec n) (hK : 0 < K)
    (hproj : IsConvexHullProj C x p) :
    let cbar := donorCentroid C
    (dot (vsub x p) (vsub x p) + dot (vsub p cbar) (vsub p cbar) ≤ dot (vsub x cbar) (vsub x cbar))
      ∧ ((∃ i, p i ≠ cbar i) → dot (vsub x p) (vsub x p) < dot (vsub x cbar) (vsub x cbar)) := by
  intro cbar
  have hcbar_in : InConvexHull C cbar := centroid_in_convex_hull C hK
  have hvi : dot (vsub x p) (vsub cbar p) ≤ 0 := hproj.2 cbar hcbar_in
  have hexp : dot (vsub x cbar) (vsub x cbar)
      = dot (vsub x p) (vsub x p) + dot (vsub p cbar) (vsub p cbar)
        - 2 * dot (vsub x p) (vsub cbar p) := by
    unfold dot vsub
    have h1 : vsum (fun i => (x i - cbar i) * (x i - cbar i))
        = vsum (fun i => ((x i - p i) * (x i - p i) + (p i - cbar i) * (p i - cbar i))
            + (-2) * ((x i - p i) * (cbar i - p i))) :=
      vsum_congr _ _ (fun i => by grind)
    rw [h1, vsum_add, vsum_add, vsum_smul]
    grind
  have hbound : dot (vsub x p) (vsub x p) + dot (vsub p cbar) (vsub p cbar)
      ≤ dot (vsub x cbar) (vsub x cbar) := by
    grind
  have hstrict : (∃ i, p i ≠ cbar i) → dot (vsub x p) (vsub x p) < dot (vsub x cbar) (vsub x cbar) := by
    intro hne
    obtain ⟨i0, hi0⟩ := hne
    have hdiff_ne : ∃ i, vsub p cbar i ≠ 0 := ⟨i0, by unfold vsub; grind⟩
    have hpos : 0 < dot (vsub p cbar) (vsub p cbar) := dot_self_pos (vsub p cbar) hdiff_ne
    grind
  exact ⟨hbound, hstrict⟩

/-- **(j2) Convex-hull projection is exact zero on the spotless manifold, unique, and firmly non-expansive**:
  (a) Fixed point: if `x ∈ conv(C)`, then `p = x` coordinatewise and `‖x - p‖² = 0` (ZERO distortion
      on any valid spotless correct combination, with ZERO protection terms);
  (b) Uniqueness: any two projections `p₁, p₂` of `x` onto `conv(C)` are identical;
  (c) Firm non-expansiveness: for any `x₁, x₂` with projections `p₁, p₂`,
      `‖p₁ - p₂‖² ≤ ⟨x₁ - x₂, p₁ - p₂⟩` (never amplifies noise). -/
theorem convex_hull_projection_zero_on_clean_manifold {K n : Nat}
    (C : Fin K → Vec n) :
    (∀ x p : Vec n, InConvexHull C x → IsConvexHullProj C x p →
      (∀ i, p i = x i) ∧ dot (vsub x p) (vsub x p) = 0)
    ∧ (∀ x p1 p2 : Vec n, IsConvexHullProj C x p1 → IsConvexHullProj C x p2 → ∀ i, p1 i = p2 i)
    ∧ (∀ x1 x2 p1 p2 : Vec n, IsConvexHullProj C x1 p1 → IsConvexHullProj C x2 p2 →
      dot (vsub p1 p2) (vsub p1 p2) ≤ dot (vsub x1 x2) (vsub p1 p2)) := by
  have hfirm : ∀ x1 x2 p1 p2 : Vec n, IsConvexHullProj C x1 p1 → IsConvexHullProj C x2 p2 →
      dot (vsub p1 p2) (vsub p1 p2) ≤ dot (vsub x1 x2) (vsub p1 p2) := by
    intro x1 x2 p1 p2 hp1 hp2
    have h1 : dot (vsub x1 p1) (vsub p2 p1) ≤ 0 := hp1.2 p2 hp2.1
    have h2 : dot (vsub x2 p2) (vsub p1 p2) ≤ 0 := hp2.2 p1 hp1.1
    have hcomb : dot (vsub x1 x2) (vsub p1 p2) - dot (vsub p1 p2) (vsub p1 p2)
        = -(dot (vsub x1 p1) (vsub p2 p1) + dot (vsub x2 p2) (vsub p1 p2)) := by
      unfold dot vsub
      have hl : vsum (fun i => (x1 i - x2 i) * (p1 i - p2 i))
          - vsum (fun i => (p1 i - p2 i) * (p1 i - p2 i))
          = vsum (fun i => (x1 i - x2 i) * (p1 i - p2 i) - (p1 i - p2 i) * (p1 i - p2 i)) := by
        rw [vsum_sub]
      have hr : vsum (fun i => (x1 i - p1 i) * (p2 i - p1 i))
          + vsum (fun i => (x2 i - p2 i) * (p1 i - p2 i))
          = vsum (fun i => (x1 i - p1 i) * (p2 i - p1 i) + (x2 i - p2 i) * (p1 i - p2 i)) := by
        rw [vsum_add]
      rw [hl, hr]
      have hneg : -(vsum (fun i => (x1 i - p1 i) * (p2 i - p1 i) + (x2 i - p2 i) * (p1 i - p2 i)))
          = vsum (fun i => (-1 : Rat) * ((x1 i - p1 i) * (p2 i - p1 i) + (x2 i - p2 i) * (p1 i - p2 i))) := by
        rw [vsum_smul]; grind
      rw [hneg]
      exact vsum_congr _ _ (fun i => by grind)
    grind
  have huniq : ∀ x p1 p2 : Vec n, IsConvexHullProj C x p1 → IsConvexHullProj C x p2 →
      ∀ i, p1 i = p2 i := by
    intro x p1 p2 hp1 hp2
    have hf := hfirm x x p1 p2 hp1 hp2
    have hzero : dot (vsub x x) (vsub p1 p2) = 0 := by
      unfold dot vsub
      rw [vsum_congr _ (fun _ => (0 : Rat)) (fun i => by grind), vsum_zero]
    have hnn : 0 ≤ dot (vsub p1 p2) (vsub p1 p2) := dot_self_nonneg _
    have hsq0 : dot (vsub p1 p2) (vsub p1 p2) = 0 := by grind
    have hall := (dot_self_eq_zero_iff (vsub p1 p2)).mp hsq0
    intro i
    have hi := hall i
    unfold vsub at hi
    grind
  have hfix : ∀ x p : Vec n, InConvexHull C x → IsConvexHullProj C x p →
      (∀ i, p i = x i) ∧ dot (vsub x p) (vsub x p) = 0 := by
    intro x p hx hp
    have hself : IsConvexHullProj C x x := by
      refine ⟨hx, fun y _ => ?_⟩
      unfold dot vsub
      rw [vsum_congr _ (fun _ => (0 : Rat)) (fun i => by grind), vsum_zero]
      grind
    have heq := huniq x p x hp hself
    refine ⟨heq, ?_⟩
    rw [dot_self_eq_zero_iff]
    intro i
    unfold vsub
    have := heq i
    grind
  exact ⟨hfix, huniq, hfirm⟩

/-- **(j3) Dead-zone clean-resolution-ball residual unifies Training Loss with the Stop Signal**:
  given hull residual `u = x - p`, squared clean resolution `rSq ≥ 0`, and exact dead-zone shrink
  factor `s` (`s = 0` when `‖u‖² ≤ rSq`; `0 < s ≤ 1` with `(1 - s)² ‖u‖² = rSq` when `rSq < ‖u‖²`):
  letting `e_tube = s • u` and `t_tube = x - e_tube`:
  (a) `‖e_tube‖² = 0 ↔ ‖u‖² ≤ rSq` (**Training Loss = 0 iff inside spotless correct resolution!**);
  (b) outside resolution (`rSq < ‖u‖²`), the tube target sits strictly on the clean resolution
      boundary `‖t_tube - p‖² = rSq` (never over-collapsing inside the clean ball!);
  (c) `‖e_tube‖² ≤ ‖u‖²`, with strict contraction `‖e_tube‖² < ‖u‖²` whenever `0 < rSq < ‖u‖²`. -/
theorem resolution_ball_residual_exact_equivalence {n : Nat}
    (x p : Vec n) (rSq s : Rat)
    (hr : 0 ≤ rSq)
    (hs_in : dot (vsub x p) (vsub x p) ≤ rSq → s = 0)
    (hs_out : rSq < dot (vsub x p) (vsub x p) →
      0 < s ∧ s ≤ 1 ∧ (1 - s) * (1 - s) * dot (vsub x p) (vsub x p) = rSq) :
    let u := vsub x p
    let e_tube : Vec n := fun i => s * u i
    let t_tube : Vec n := vsub x e_tube
    (dot e_tube e_tube = 0 ↔ dot u u ≤ rSq)
      ∧ (rSq < dot u u → dot (vsub t_tube p) (vsub t_tube p) = rSq)
      ∧ (dot e_tube e_tube ≤ dot u u)
      ∧ (0 < rSq → rSq < dot u u → dot e_tube e_tube < dot u u) := by
  intro u e_tube t_tube
  have he_sq : dot e_tube e_tube = (s * s) * dot u u := by
    unfold dot e_tube
    rw [← vsum_smul]
    exact vsum_congr _ _ (fun i => by grind)
  have hiff : dot e_tube e_tube = 0 ↔ dot u u ≤ rSq := by
    constructor
    · intro h0
      by_cases hle : dot u u ≤ rSq
      · exact hle
      · have hgt : rSq < dot u u := by grind
        have ⟨hs_pos, _, _⟩ := hs_out hgt
        have hu_pos : 0 < dot u u := by grind
        have hss_pos : 0 < s * s := Rat.mul_pos hs_pos hs_pos
        have hpos : 0 < (s * s) * dot u u := Rat.mul_pos hss_pos hu_pos
        rw [he_sq] at h0
        grind
    · intro hle
      have hs0 := hs_in hle
      rw [he_sq, hs0]
      grind
  have hbdy : rSq < dot u u → dot (vsub t_tube p) (vsub t_tube p) = rSq := by
    intro hgt
    have ⟨_, _, hball⟩ := hs_out hgt
    have htp : dot (vsub t_tube p) (vsub t_tube p) = ((1 - s) * (1 - s)) * dot u u := by
      unfold dot
      rw [← vsum_smul]
      exact vsum_congr _ _ (fun i => by
        dsimp only [t_tube, e_tube, u, vsub]
        grind)
    rw [htp, hball]
  have hle_u : dot e_tube e_tube ≤ dot u u := by
    have hu_nn : 0 ≤ dot u u := dot_self_nonneg u
    by_cases hle : dot u u ≤ rSq
    · rw [he_sq, hs_in hle]; grind
    · have hgt : rSq < dot u u := by grind
      have ⟨hs_pos, hs_le1, _⟩ := hs_out hgt
      have h1ms : 0 ≤ 1 - s * s := by
        have hprod : 0 ≤ (1 - s) * (1 + s) := Rat.mul_nonneg (by grind) (by grind)
        grind
      have h1 : 0 ≤ (1 - s * s) * dot u u := Rat.mul_nonneg h1ms hu_nn
      rw [he_sq]; grind
  have hstrict_u : 0 < rSq → rSq < dot u u → dot e_tube e_tube < dot u u := by
    intro hr_pos hgt
    have ⟨hs_pos, hs_le1, hball⟩ := hs_out hgt
    have h1ms_ne : 1 - s ≠ 0 := by
      intro h0
      have : (1 - s) * (1 - s) * dot u u = 0 := by rw [h0]; grind
      grind
    have hs_lt1 : s < 1 := by grind
    have hdiff_pos : 0 < 1 - s * s := by
      have : 0 < (1 - s) * (1 + s) := Rat.mul_pos (by grind) (by grind)
      grind
    have hu_pos : 0 < dot u u := by grind
    have hdrop : 0 < (1 - s * s) * dot u u := Rat.mul_pos hdiff_pos hu_pos
    rw [he_sq]; grind
  exact ⟨hiff, hbdy, hle_u, hstrict_u⟩

/-- **(j4) Manifold-tube floored Block-Jacobi Gauss-Newton: exact zero edit inside clean resolution,
  strict directional & quadratic-model descent outside (zero protection, all weights unfrozen)**:
  combining Section `(j3)` with Section `(i4)` (`Df = flooredMetric h hFloor`):
  (a) Inside spotless correct resolution (`‖u‖² ≤ rSq`): `e_tube = 0` and the unique floored GN step
      is `∀ i, d i = 0` (never touches weights on blocks already inside spotless resolution);
  (b) Outside spotless correct resolution (`rSq < ‖u‖²`) with nonzero gradient `Jᵀ e_tube ≠ 0`:
      `⟨Jᵀ e_tube, d⟩ < 0` and `‖e_tube + J d‖² < ‖e_tube‖²` strictly. -/
theorem manifold_tube_floored_gn_zero_inside_and_descent_outside {m n : Nat}
    (J : Fin m → Vec n) (h : Vec n) (x p : Vec m) (hFloor lam rSq s : Rat) (d : Vec n)
    (hf : 0 < hFloor) (hl : 0 < lam) (hr : 0 ≤ rSq)
    (hs_in : dot (vsub x p) (vsub x p) ≤ rSq → s = 0)
    (hs_out : rSq < dot (vsub x p) (vsub x p) →
      0 < s ∧ s ≤ 1 ∧ (1 - s) * (1 - s) * dot (vsub x p) (vsub x p) = rSq)
    (hsolve : let Df := flooredMetric h hFloor
      let e_tube : Vec m := fun k => s * vsub x p k
      ∀ i, metricGnOp J Df lam d i = -(jacT J e_tube i)) :
    let e_tube : Vec m := fun k => s * vsub x p k
    (dot (vsub x p) (vsub x p) ≤ rSq → ∀ i, d i = 0)
      ∧ (rSq < dot (vsub x p) (vsub x p) → (∃ i, jacT J e_tube i ≠ 0) →
          0 < dot e_tube e_tube
            ∧ dot (jacT J e_tube) d < 0
            ∧ dot (vadd e_tube (jac J d)) (vadd e_tube (jac J d)) < dot e_tube e_tube) := by
  intro e_tube
  let Df := flooredMetric h hFloor
  have hfl := floored_block_metric_pd_and_ridge_lower_bound J h hFloor lam hf hl
  have hD_pos : ∀ i, 0 < Df i := fun i => (hfl.1 i).1
  have hinside : dot (vsub x p) (vsub x p) ≤ rSq → ∀ i, d i = 0 := by
    intro hle
    have hs0 := hs_in hle
    have he0 : ∀ k, e_tube k = 0 := fun k => by unfold e_tube; rw [hs0]; grind
    have hj0 : ∀ i, jacT J e_tube i = 0 := by
      intro i
      unfold jacT
      rw [vsum_congr _ (fun _ => (0 : Rat)) (fun k => by rw [he0 k]; grind), vsum_zero]
    have hmd0 : ∀ i, metricGnOp J Df lam d i = 0 := by
      intro i
      have hs := hsolve i
      rw [hj0 i] at hs
      grind
    have hqf0 : dot (metricGnOp J Df lam d) d = 0 := by
      unfold dot
      rw [vsum_congr _ (fun _ => (0 : Rat)) (fun i => by rw [hmd0 i]; grind), vsum_zero]
    intro i
    by_cases hdi : d i = 0
    · exact hdi
    · have hpos := hfl.2.2.2.1 d ⟨i, hdi⟩
      grind
  have houtside : rSq < dot (vsub x p) (vsub x p) → (∃ i, jacT J e_tube i ≠ 0) →
      0 < dot e_tube e_tube
        ∧ dot (jacT J e_tube) d < 0
        ∧ dot (vadd e_tube (jac J d)) (vadd e_tube (jac J d)) < dot e_tube e_tube := by
    intro hgt hgne
    have hres_pos : 0 < dot e_tube e_tube := by
      have hrb := resolution_ball_residual_exact_equivalence x p rSq s hr hs_in hs_out
      have hne0 : dot e_tube e_tube ≠ 0 := by
        intro h0
        have hle := hrb.1.mp h0
        grind
      have hnn := dot_self_nonneg e_tube
      grind
    have hgn := block_metric_gn_pd_and_descent J Df e_tube lam d hD_pos hl hsolve hgne
    have hd_ne : ∃ i, d i ≠ 0 := by
      apply exists_ne_zero_of_not_forall
      intro hd0
      obtain ⟨i0, hi0⟩ := hgne
      have hs := hsolve i0
      have hmd0 : metricGnOp J Df lam d i0 = 0 := by
        unfold metricGnOp jacT jac dot
        have hjd : ∀ k, vsum (fun j => J k j * d j) = 0 := fun k => by
          rw [vsum_congr _ (fun _ => (0 : Rat)) (fun j => by rw [hd0 j]; grind), vsum_zero]
        rw [vsum_congr _ (fun _ => (0 : Rat)) (fun k => by rw [hjd k]; grind), vsum_zero, hd0 i0]
        grind
      grind
    have hneg : dot (jacT J e_tube) d < 0 := by
      have hpos := hgn.1 d hd_ne
      have hneg_eq : dot (jacT J e_tube) d = -(dot (metricGnOp J Df lam d) d) := by
        unfold dot
        have hmul : -(vsum (fun i => metricGnOp J Df lam d i * d i))
            = vsum (fun i => (-1 : Rat) * (metricGnOp J Df lam d i * d i)) := by
          rw [vsum_smul]; grind
        rw [hmul]
        exact vsum_congr _ _ (fun i => by have hs := hsolve i; grind)
      grind
    have hdec : dot (vadd e_tube (jac J d)) (vadd e_tube (jac J d)) < dot e_tube e_tube := by
      have h3 := hgn.2.2
      have hcongr : dot (vadd e_tube (jac J d)) (vadd e_tube (jac J d))
          = dot (fun k => e_tube k + jac J d k) (fun k => e_tube k + jac J d k) := rfl
      rw [hcongr]
      exact h3
    exact ⟨hres_pos, hneg, hdec⟩
  exact ⟨hinside, houtside⟩

/-- Augmented-residual / Clean-Fisher Natural Gauss-Newton operator:
  `H_nat v = (J_wᵀ J_w + β J_cᵀ J_c + λ D_floor⁻¹) v`
  where `J_w` is the wrong-trace Jacobian, `J_c` is the spotless correct-trace sensitivity Jacobian
  at base (`r_c = 0` identically — zero clean gradient, zero intact-wrong pinning), `β ≥ 0` is the
  dimensionless Hutchinson trace-ratio Fisher weight, and `D_floor = flooredMetric h hFloor`. -/
def cleanFisherGnOp {mw mc n : Nat} (Jw : Fin mw → Vec n) (Jc : Fin mc → Vec n)
    (D : Vec n) (beta lam : Rat) (v : Vec n) : Vec n :=
  fun i => metricGnOp Jw D lam v i + beta * jacT Jc (jac Jc v) i

/-- Adjoint identity `⟨Jᵀ u, v⟩ = ⟨u, J v⟩`. -/
theorem jac_adjoint_identity {m n : Nat} (J : Fin m → Vec n) (u : Vec m) (v : Vec n) :
    dot (jacT J u) v = dot u (jac J v) := by
  unfold dot jacT jac
  have hl : vsum (fun i => vsum (fun k => J k i * u k) * v i)
      = vsum (fun i => vsum (fun k => u k * (J k i * v i))) :=
    vsum_congr _ _ (fun i => by
      have hcomm : vsum (fun k => J k i * u k) * v i = v i * vsum (fun k => J k i * u k) := by grind
      rw [hcomm, ← vsum_smul]
      exact vsum_congr _ _ (fun k => by grind))
  rw [hl, vsum_comm]
  exact vsum_congr _ _ (fun k => by
    rw [vsum_smul]
    rfl)

/-- Exact quadratic form of `cleanFisherGnOp`:
  `⟨H_nat v, v⟩ = ‖J_w v‖² + β ‖J_c v‖² + λ ∑_i v_i² / D_i`. -/
theorem cleanFisherGnOp_quadratic_form {mw mc n : Nat}
    (Jw : Fin mw → Vec n) (Jc : Fin mc → Vec n) (D : Vec n) (beta lam : Rat) (v : Vec n) :
    dot (cleanFisherGnOp Jw Jc D beta lam v) v
      = dot (jac Jw v) (jac Jw v)
        + beta * dot (jac Jc v) (jac Jc v)
        + lam * vsum (fun i => (v i * v i) / D i) := by
  have h1 : dot (cleanFisherGnOp Jw Jc D beta lam v) v
      = dot (metricGnOp Jw D lam v) v + beta * dot (jacT Jc (jac Jc v)) v := by
    unfold dot cleanFisherGnOp
    have hsplit : vsum (fun i => (metricGnOp Jw D lam v i + beta * jacT Jc (jac Jc v) i) * v i)
        = vsum (fun i => metricGnOp Jw D lam v i * v i)
          + vsum (fun i => beta * (jacT Jc (jac Jc v) i * v i)) := by
      rw [← vsum_add]
      exact vsum_congr _ _ (fun i => by grind)
    rw [hsplit, vsum_smul]
  rw [h1, metricGnOp_quadratic_form, jac_adjoint_identity]
  grind

/-- **(j5) Clean-Fisher Natural Gauss-Newton (augmented-residual GN with `r_c = 0`)**:
  for any wrong-trace Jacobian `J_w`, spotless correct-trace sensitivity `J_c`, nonnegative Fisher
  weight `β ≥ 0` (derived via Hutchinson trace ratio `tr(J_wᵀ J_w) / tr(J_cᵀ J_c)`), floored
  Block-Jacobi metric `D_floor = flooredMetric h h_floor` (`h_floor > 0`, `λ > 0`), and tube
  residual `e_tube` solving `H_nat d = -J_wᵀ e_tube` (ZERO clean residual / ZERO intact-wrong
  pinning):
  (a) Coercive PD: `⟨H_nat v, v⟩ ≥ λ · h_floor · ‖v‖²` for all `v`, strictly positive for `v ≠ 0`;
  (b) Zero edit inside clean resolution: if `e_tube = 0`, then `d = 0` identically;
  (c) Simultaneous strict wrong-tube descent AND exact clean-Fisher energy budget: whenever
      `J_wᵀ e_tube ≠ 0`, `⟨J_wᵀ e_tube, d⟩ < 0` and
      `‖e_tube + J_w d‖² + 2 β ‖J_c d‖² < ‖e_tube‖²`,
      so `‖e_tube + J_w d‖² < ‖e_tube‖²` strictly while clean Fisher energy `2 β ‖J_c d‖²` is
      strictly bounded by the wrong-tube drop `‖e_tube‖² - ‖e_tube + J_w d‖²`!
  (d) Exact reparameterization invariance: rescaling weights by arbitrary `c_i > 0`
      (`J̃_w = J_w / c`, `J̃_c = J_c / c`, `D̃ = c² D`, `d̃ = c · d`) leaves `J̃_w d̃ = J_w d`,
      `J̃_c d̃ = J_c d`, and the exact normal equation invariant. -/
theorem clean_fisher_natural_gn_zero_gradient_and_descent {mw mc n : Nat}
    (Jw : Fin mw → Vec n) (Jc : Fin mc → Vec n) (h c : Vec n) (e_tube : Vec mw)
    (hFloor beta lam : Rat) (d : Vec n)
    (hf : 0 < hFloor) (hb : 0 ≤ beta) (hl : 0 < lam) (hc : ∀ i, 0 < c i)
    (hsolve : let Df := flooredMetric h hFloor
      ∀ i, cleanFisherGnOp Jw Jc Df beta lam d i = -(jacT Jw e_tube i)) :
    let Df := flooredMetric h hFloor
    let Jwt : Fin mw → Vec n := fun k i => Jw k i / c i
    let Jct : Fin mc → Vec n := fun k i => Jc k i / c i
    let Dt : Vec n := fun i => (c i * c i) * Df i
    let dt : Vec n := fun i => c i * d i
    (∀ v : Vec n, lam * hFloor * dot v v ≤ dot (cleanFisherGnOp Jw Jc Df beta lam v) v)
      ∧ (∀ v : Vec n, (∃ i, v i ≠ 0) → 0 < dot (cleanFisherGnOp Jw Jc Df beta lam v) v)
      ∧ ((∀ k, e_tube k = 0) → ∀ i, d i = 0)
      ∧ ((∃ i, jacT Jw e_tube i ≠ 0) →
          dot (jacT Jw e_tube) d < 0
            ∧ dot (vadd e_tube (jac Jw d)) (vadd e_tube (jac Jw d))
                + 2 * beta * dot (jac Jc d) (jac Jc d) < dot e_tube e_tube)
      ∧ ((∀ k, jac Jwt dt k = jac Jw d k)
          ∧ (∀ k, jac Jct dt k = jac Jc d k)
          ∧ (∀ i, cleanFisherGnOp Jwt Jct Dt beta lam dt i = -(jacT Jwt e_tube i))) := by
  intro Df Jwt Jct Dt dt
  have hfl := floored_block_metric_pd_and_ridge_lower_bound Jw h hFloor lam hf hl
  have hD_pos : ∀ i, 0 < Df i := fun i => (hfl.1 i).1
  have hD_ne : ∀ i, Df i ≠ 0 := fun i => by have := hD_pos i; grind
  have hc_ne : ∀ i, c i ≠ 0 := fun i => by have := hc i; grind
  have hcoerc : ∀ v : Vec n, lam * hFloor * dot v v ≤ dot (cleanFisherGnOp Jw Jc Df beta lam v) v := by
    intro v
    have hc0 := hfl.2.2.1 v
    rw [cleanFisherGnOp_quadratic_form]
    rw [metricGnOp_quadratic_form] at hc0
    have hfish : 0 ≤ beta * dot (jac Jc v) (jac Jc v) := Rat.mul_nonneg hb (dot_self_nonneg _)
    grind
  have hpd : ∀ v : Vec n, (∃ i, v i ≠ 0) → 0 < dot (cleanFisherGnOp Jw Jc Df beta lam v) v := by
    intro v hv
    have hv_pos : 0 < dot v v := dot_self_pos v hv
    have hlb := Rat.mul_pos (Rat.mul_pos hl hf) hv_pos
    have hc1 := hcoerc v
    grind
  have hzero : (∀ k, e_tube k = 0) → ∀ i, d i = 0 := by
    intro he0
    have hj0 : ∀ i, jacT Jw e_tube i = 0 := by
      intro i; unfold jacT
      rw [vsum_congr _ (fun _ => (0 : Rat)) (fun k => by rw [he0 k]; grind), vsum_zero]
    have hqf0 : dot (cleanFisherGnOp Jw Jc Df beta lam d) d = 0 := by
      unfold dot
      rw [vsum_congr _ (fun _ => (0 : Rat)) (fun i => by
        have hs := hsolve i; rw [hj0 i] at hs; grind), vsum_zero]
    intro i
    by_cases hdi : d i = 0
    · exact hdi
    · have hpos := hpd d ⟨i, hdi⟩; grind
  have hdesc : (∃ i, jacT Jw e_tube i ≠ 0) →
      dot (jacT Jw e_tube) d < 0
        ∧ dot (vadd e_tube (jac Jw d)) (vadd e_tube (jac Jw d))
            + 2 * beta * dot (jac Jc d) (jac Jc d) < dot e_tube e_tube := by
    intro hgne
    have hd_ne : ∃ i, d i ≠ 0 := by
      apply exists_ne_zero_of_not_forall
      intro hd0
      obtain ⟨i0, hi0⟩ := hgne
      have hs := hsolve i0
      have h0 : cleanFisherGnOp Jw Jc Df beta lam d i0 = 0 := by
        unfold cleanFisherGnOp metricGnOp jacT jac dot
        have hjw : ∀ k, vsum (fun j => Jw k j * d j) = 0 := fun k => by
          rw [vsum_congr _ (fun _ => (0 : Rat)) (fun j => by rw [hd0 j]; grind), vsum_zero]
        have hjc : ∀ k, vsum (fun j => Jc k j * d j) = 0 := fun k => by
          rw [vsum_congr _ (fun _ => (0 : Rat)) (fun j => by rw [hd0 j]; grind), vsum_zero]
        rw [vsum_congr _ (fun _ => (0 : Rat)) (fun k => by rw [hjw k]; grind), vsum_zero,
            vsum_congr _ (fun _ => (0 : Rat)) (fun k => by rw [hjc k]; grind), vsum_zero, hd0 i0]
        grind
      grind
    have hpos := hpd d hd_ne
    have hneg_eq : dot (jacT Jw e_tube) d = -(dot (cleanFisherGnOp Jw Jc Df beta lam d) d) := by
      unfold dot
      have hmul : -(vsum (fun i => cleanFisherGnOp Jw Jc Df beta lam d i * d i))
          = vsum (fun i => (-1 : Rat) * (cleanFisherGnOp Jw Jc Df beta lam d i * d i)) := by
        rw [vsum_smul]; grind
      rw [hmul]
      exact vsum_congr _ _ (fun i => by have hs := hsolve i; grind)
    have hneg : dot (jacT Jw e_tube) d < 0 := by grind
    have hcross : dot e_tube (jac Jw d) = dot (jacT Jw e_tube) d :=
      (jac_adjoint_identity Jw e_tube d).symm
    have hexp : dot (vadd e_tube (jac Jw d)) (vadd e_tube (jac Jw d))
        = dot e_tube e_tube + 2 * dot e_tube (jac Jw d) + dot (jac Jw d) (jac Jw d) := by
      unfold dot vadd
      have h1 : vsum (fun k => (e_tube k + jac Jw d k) * (e_tube k + jac Jw d k))
          = vsum (fun k => (e_tube k * e_tube k + 2 * (e_tube k * jac Jw d k))
              + jac Jw d k * jac Jw d k) :=
        vsum_congr _ _ (fun k => by grind)
      rw [h1, vsum_add, vsum_add, vsum_smul]
    rw [cleanFisherGnOp_quadratic_form] at hpos hneg_eq
    have hreg_nn : 0 ≤ lam * vsum (fun i => (d i * d i) / Df i) := by
      have hv := vsum_nonneg (fun i => (d i * d i) / Df i) (fun i => by
        rw [Rat.div_def]
        exact Rat.mul_nonneg (sq_nonneg _) (by have := Rat.inv_pos.mpr (hD_pos i); grind))
      exact Rat.mul_nonneg (by grind) hv
    have h1 : 0 ≤ dot (jac Jw d) (jac Jw d) := dot_self_nonneg _
    have h2 : 0 ≤ beta * dot (jac Jc d) (jac Jc d) := Rat.mul_nonneg hb (dot_self_nonneg _)
    -- From hexp + hcross + hneg_eq:
    -- ‖e + Jw d‖² + 2 β ‖Jc d‖² = ‖e‖² - ‖Jw d‖² - 2 λ ∑ d_i²/Df_i
    -- And since ‖Jw d‖² + β ‖Jc d‖² + λ ∑ d_i²/Df_i > 0, if β ‖Jc d‖² = 0 then ‖Jw d‖² + λ ∑ > 0;
    -- wait: even simpler, ‖e + Jw d‖² + β ‖Jc d‖² = ‖e‖² - (‖Jw d‖² + β ‖Jc d‖² + 2 λ ∑) < ‖e‖²!
    -- Wait: check coefficient of β ‖Jc d‖²:
    -- ‖e + Jw d‖² = ‖e‖² - 2(‖Jw d‖² + β ‖Jc d‖² + λ ∑) + ‖Jw d‖² = ‖e‖² - ‖Jw d‖² - 2 β ‖Jc d‖² - 2 λ ∑.
    -- Wait! If d ∈ ker(Jw) and d = 0? No, d ≠ 0 -> λ ∑ > 0 strictly!
    have hreg_pos : 0 < lam * vsum (fun i => (d i * d i) / Df i) := by
      obtain ⟨i0, hi0⟩ := hd_ne
      have hv_pos : 0 < vsum (fun i => (d i * d i) / Df i) := by
        apply vsum_pos
        · intro i; rw [Rat.div_def]
          exact Rat.mul_nonneg (sq_nonneg _) (by have := Rat.inv_pos.mpr (hD_pos i); grind)
        · refine ⟨i0, ?_⟩
          rw [Rat.div_def]
          have hp := Rat.mul_pos (sq_pos_of_ne hi0) (Rat.inv_pos.mpr (hD_pos i0))
          grind
      exact Rat.mul_pos hl hv_pos
    exact ⟨hneg, by grind⟩
  have hreparam : (∀ k, jac Jwt dt k = jac Jw d k)
      ∧ (∀ k, jac Jct dt k = jac Jc d k)
      ∧ (∀ i, cleanFisherGnOp Jwt Jct Dt beta lam dt i = -(jacT Jwt e_tube i)) := by
    have hjw : ∀ k, jac Jwt dt k = jac Jw d k := by
      intro k; unfold jac dot
      exact vsum_congr _ _ (fun i => by show (Jw k i / c i) * (c i * d i) = Jw k i * d i; have := hc_ne i; grind)
    have hjc : ∀ k, jac Jct dt k = jac Jc d k := by
      intro k; unfold jac dot
      exact vsum_congr _ _ (fun i => by show (Jc k i / c i) * (c i * d i) = Jc k i * d i; have := hc_ne i; grind)
    have hjt_w : ∀ (u : Vec mw) (i : Fin n), jacT Jwt u i = jacT Jw u i / c i := by
      intro u i; unfold jacT
      have : vsum (fun k => (Jw k i / c i) * u k) = (1 / c i) * vsum (fun k => Jw k i * u k) := by
        rw [← vsum_smul]; exact vsum_congr _ _ (fun k => by have := hc_ne i; grind)
      rw [this]; have := hc_ne i; grind
    have hjt_c : ∀ (u : Vec mc) (i : Fin n), jacT Jct u i = jacT Jc u i / c i := by
      intro u i; unfold jacT
      have : vsum (fun k => (Jc k i / c i) * u k) = (1 / c i) * vsum (fun k => Jc k i * u k) := by
        rw [← vsum_smul]; exact vsum_congr _ _ (fun k => by have := hc_ne i; grind)
      rw [this]; have := hc_ne i; grind
    refine ⟨hjw, hjc, fun i => ?_⟩
    unfold cleanFisherGnOp metricGnOp
    have h1 : jacT Jwt (jac Jwt dt) i = jacT Jw (jac Jw d) i / c i := by
      have hc0 : jacT Jwt (jac Jwt dt) i = jacT Jwt (jac Jw d) i := by
        unfold jacT; exact vsum_congr _ _ (fun k => by rw [hjw k])
      rw [hc0, hjt_w (jac Jw d) i]
    have h2 : jacT Jct (jac Jct dt) i = jacT Jc (jac Jc d) i / c i := by
      have hc0 : jacT Jct (jac Jct dt) i = jacT Jct (jac Jc d) i := by
        unfold jacT; exact vsum_congr _ _ (fun k => by rw [hjc k])
      rw [hc0, hjt_c (jac Jc d) i]
    have hreg : (lam / Dt i) * dt i = ((lam / Df i) * d i) / c i := by
      show (lam / ((c i * c i) * Df i)) * (c i * d i) = ((lam / Df i) * d i) / c i
      have := hc_ne i; have := hD_ne i; grind
    rw [h1, h2, hreg, hjt_w e_tube i]
    have hs := hsolve i
    unfold cleanFisherGnOp metricGnOp at hs
    have := hc_ne i
    grind
  exact ⟨hcoerc, hpd, hzero, hdesc, hreparam⟩

end ComputationalTraining
