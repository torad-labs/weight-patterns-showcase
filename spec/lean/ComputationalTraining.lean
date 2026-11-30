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

end ComputationalTraining
