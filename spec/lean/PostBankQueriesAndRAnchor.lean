/-
  PostBankQueriesAndRAnchor.lean
  Standalone Lean 4 (zero external imports, zero `sorry`, zero `axiom`, zero `native_decide`)
  formalization for Post-Bank Query Coupling (`Q20..26` vs `Q13..26`) & Section-4 Required-Energy
  (`R`) Anchoring / Equivariant Drop-Invariance:

    (q1) Shared-KV Post-Bank Query Scope (`l >= 20`) Exact Invariance of `Bank 13` (`18a`) and
         `Bank 14` (`19a`) Keys/Values vs Pre-Bank (`Q13`) Upstream Drift.
    (q2) Section-4 Required-Energy (`R`) Input-Subspace Covariance Whitening: Suppressing Shared
         Height-Coordinate Spill (`+m g h_drop` into `R`) While Preserving Role-Conditioned
         Descent Retrieval (`A`).
    (q3) Post-BF16 Nonlinear `req_drift_sq` Anchor Zero-Bias at Stock & Over-Scale Spill Veto.
    (q4) Four-Mate Equivariant `R` Drop-Invariance (`z_R(10_R) - z_R(00_R) -> 0`) Strictly
         Contracting `h_drop` Leakage While Leaving Rise Sensitivity (`z_R(01_R) - z_R(00_R)`) Exact.
    (q5) Fixed-Ridge Exact Algebraic Decomposition `Retain(tau) - Zero(tau) = p * tau / (gW + sInt + tau)`
         on Unobserved Non-Intact (`100%` retained vs `0%`) vs Intact (`< 100%` damped) Subspaces.
-/

namespace PostBankQueriesAndRAnchor

theorem sq_pos_ne_zero {a : Rat} (h : a ≠ 0) : 0 < a * a := by
  by_cases hp : 0 < a
  · exact Rat.mul_pos hp hp
  · have hn : 0 < -a := by grind
    have hmul : 0 < (-a) * (-a) := Rat.mul_pos hn hn
    have heq : (-a) * (-a) = a * a := by grind
    rw [← heq]; exact hmul

private theorem inv_pos_q {b : Rat} (hb : 0 < b) : 0 < (1 : Rat) / b := by
  by_cases hp : 0 < (1 : Rat) / b
  · exact hp
  · exfalso
    have hle : 0 ≤ -((1 : Rat) / b) := by grind
    have hprod : 0 ≤ b * (-((1 : Rat) / b)) := Rat.mul_nonneg (by grind) hle
    have hone : b * (-((1 : Rat) / b)) = -1 := by grind
    rw [hone] at hprod
    grind

private theorem div_pos_q {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  have hi : 0 < (1 : Rat) / b := inv_pos_q hb
  have hp : 0 < a * ((1 : Rat) / b) := Rat.mul_pos ha hi
  have heq : a / b = a * ((1 : Rat) / b) := by grind
  rw [heq]; exact hp

/-- Theorem (q1): In Gemma 4 E2B's shared-KV causal graph (`layersSharingKeys = 20`),
    `Bank 13` (`l = 18`) and `Bank 14` (`l = 19`) depend strictly on upstream transitions `0..18`
    and `0..19` (with frozen `W_K, W_V`). Any query/output perturbation supported solely on
    post-bank layers `l >= 20` (`deltaPreBank = 0`) induces identically ZERO change in both
    `Bank 13` and `Bank 14` keys/values, whereas nonzero pre-bank `Q13` (`deltaPreBank != 0`)
    perturbs `Bank 14` whenever `kvGain19 != 0`. -/
theorem q1_post_bank_query_scope_preserves_bank13_and_bank14_kv_exact
    (x18Stock x19Stock kvGain18 kvGain19 deltaPreBank deltaPostBank : Rat)
    (hPostOnly : deltaPreBank = 0)
    (hPreWitness : kvGain19 ≠ 0) :
    let bank13Edit := kvGain18 * (x18Stock + deltaPreBank)
    let bank13Stock := kvGain18 * x18Stock
    let bank14Edit := kvGain19 * (x19Stock + deltaPreBank)
    let bank14Stock := kvGain19 * x19Stock
    let _postDownstream := deltaPostBank
    bank13Edit - bank13Stock = 0 ∧
    bank14Edit - bank14Stock = 0 ∧
    (∀ d13 : Rat, d13 ≠ 0 → kvGain19 * (x19Stock + d13) - bank14Stock ≠ 0) := by
  dsimp
  refine ⟨by grind, by grind, ?_⟩
  intro d13 hd13 hEq
  have hDiff : kvGain19 * (x19Stock + d13) - kvGain19 * x19Stock = kvGain19 * d13 := by grind
  rw [hDiff] at hEq
  rcases (Rat.mul_eq_zero.mp hEq) with hG | hD
  · exact hPreWitness hG
  · exact hd13 hD

/-- Theorem (q2): Suppose the descent query input (`A`) is `(hHeight, hRole)` with `hHeight != 0`
    and `hRole != 0` (shared height coordinate + distinct descent-section role cue), while the
    intact Section-4 Required-energy query input (`R`) is `(hHeight, 0)` (sharing the height
    coordinate, zero descent-role cue).
    Under `R`-unanchored ridge `lam > 0` (`sigmaR = 0`), a descent query update puts unattenuated
    weight on the shared height axis and induces larger spill on `R`, whereas adding Section-4 `R`
    covariance `sigmaR > 0` strictly attenuates `R` spill `(lam / (sigmaR + lam))^2 < 1` while
    keeping `A`'s role-conditioned channel completely unattenuated (`dwRoleAnchored = dwRoleUnanchored`,
    `0 < g * aRoleGainAnchored`). -/
theorem q2_r_covariance_whitening_suppresses_shared_height_spill
    (g hHeight hRole sigmaR lam : Rat)
    (hg : g ≠ 0) (hH : hHeight ≠ 0) (hRoleNe : hRole ≠ 0)
    (hSigR : 0 < sigmaR) (hLam : 0 < lam) :
    let dwHeightUnanchored := (g * hHeight) / lam
    let dwRoleUnanchored := (g * hRole) / lam
    let dwHeightAnchored := (g * hHeight) / (sigmaR + lam)
    let dwRoleAnchored := (g * hRole) / lam
    let rSpillUnanchoredSq := (dwHeightUnanchored * hHeight) * (dwHeightUnanchored * hHeight)
    let rSpillAnchoredSq := (dwHeightAnchored * hHeight) * (dwHeightAnchored * hHeight)
    let aRoleGainAnchored := dwRoleAnchored * hRole
    rSpillAnchoredSq < rSpillUnanchoredSq ∧
    dwRoleAnchored = dwRoleUnanchored ∧
    0 < g * aRoleGainAnchored := by
  dsimp
  have hDenPos : 0 < sigmaR + lam := by grind
  have hGH2Ne : g * hHeight * hHeight ≠ 0 := by
    intro h0
    rcases Rat.mul_eq_zero.mp h0 with h1 | h2
    · rcases Rat.mul_eq_zero.mp h1 with h3 | h4
      · exact hg h3
      · exact hH h4
    · exact hH h2
  have hNumSqPos : 0 < (g * hHeight * hHeight) * (g * hHeight * hHeight) := sq_pos_ne_zero hGH2Ne
  have hDenSqDiffPos : 0 < (sigmaR + lam) * (sigmaR + lam) - lam * lam := by
    have hSum : 0 < (sigmaR + lam) + lam := by grind
    have hSub : 0 < (sigmaR + lam) - lam := by grind
    have hProd : 0 < ((sigmaR + lam) - lam) * ((sigmaR + lam) + lam) := Rat.mul_pos hSub hSum
    have hId : ((sigmaR + lam) - lam) * ((sigmaR + lam) + lam) =
        (sigmaR + lam) * (sigmaR + lam) - lam * lam := by grind
    grind
  have hLamSqPos : 0 < lam * lam := Rat.mul_pos hLam hLam
  have hDenSqPos : 0 < (sigmaR + lam) * (sigmaR + lam) := Rat.mul_pos hDenPos hDenPos
  have hCommonDenPos : 0 < (lam * lam) * ((sigmaR + lam) * (sigmaR + lam)) :=
    Rat.mul_pos hLamSqPos hDenSqPos
  refine ⟨?_, rfl, ?_⟩
  · have hTopPos : 0 < ((g * hHeight * hHeight) * (g * hHeight * hHeight)) *
        ((sigmaR + lam) * (sigmaR + lam) - lam * lam) := Rat.mul_pos hNumSqPos hDenSqDiffPos
    have hQuotPos : 0 < (((g * hHeight * hHeight) * (g * hHeight * hHeight)) *
        ((sigmaR + lam) * (sigmaR + lam) - lam * lam)) /
        ((lam * lam) * ((sigmaR + lam) * (sigmaR + lam))) := div_pos_q hTopPos hCommonDenPos
    have hAlg : ((g * hHeight / lam) * hHeight) * ((g * hHeight / lam) * hHeight) -
        ((g * hHeight / (sigmaR + lam)) * hHeight) * ((g * hHeight / (sigmaR + lam)) * hHeight) =
        (((g * hHeight * hHeight) * (g * hHeight * hHeight)) *
        ((sigmaR + lam) * (sigmaR + lam) - lam * lam)) /
        ((lam * lam) * ((sigmaR + lam) * (sigmaR + lam))) := by grind
    grind
  · have hGRNe : g * hRole ≠ 0 := by
      intro h0
      rcases Rat.mul_eq_zero.mp h0 with h1 | h2
      · exact hg h1
      · exact hRoleNe h2
    have hGRSqPos : 0 < (g * hRole) * (g * hRole) := sq_pos_ne_zero hGRNe
    have hQuot : 0 < ((g * hRole) * (g * hRole)) / lam := div_pos_q hGRSqPos hLam
    have hEq : g * ((g * hRole / lam) * hRole) = ((g * hRole) * (g * hRole)) / lam := by grind
    grind

/-- Theorem (q3): Adding `reqDriftSq(alpha) >= 0` (`reqDriftSq(0) = 0`) to the post-BF16 nonlinear
    selection objective preserves exact Stock initialization (`jWithR(0) = jBase(0)`) and strictly
    prefers a moderate scale `alphaSafe` over an aggressive scale `alphaAgg` whenever the extra
    `R`-section drift `reqAgg - reqSafe` exceeds `alphaAgg`'s base-objective margin `jBaseSafe - jBaseAgg`. -/
theorem q3_nonlinear_r_anchor_line_search_vetoes_over_scaled_r_spill
    (jBase0 jBaseSafe jBaseAgg reqSafe reqAgg : Rat)
    (hSpillExceeds : jBaseSafe - jBaseAgg < reqAgg - reqSafe) :
    let jWithR0 := jBase0 + (0 : Rat)
    let jWithRSafe := jBaseSafe + reqSafe
    let jWithRAgg := jBaseAgg + reqAgg
    jWithR0 = jBase0 ∧ jWithRSafe < jWithRAgg := by
  dsimp
  exact ⟨by grind, by grind⟩

/-- Theorem (q4): On the Half-0 Four-Mate `R` receiver square, let `dDrop0 != 0` be Stock's unwanted
    drop-perturbation leakage `z_R(10_R) - z_R(00_R)` along an orthogonal drop-slot query channel
    and `dRise0` be Stock's legitimate rise-perturbation sensitivity `z_R(01_R) - z_R(00_R)` along
    an orthogonal rise-slot query channel. Taking the damped drop-invariance step `-k / (k + lam)`
    (`k > 0, lam > 0`) strictly contracts `dDrop^2` toward `0` while leaving `dRise0` bit-exact. -/
theorem q4_equivariant_four_mate_r_drop_invariance_contracts_leakage
    (dDrop0 dRise0 k lam : Rat)
    (hDrop : dDrop0 ≠ 0) (hk : 0 < k) (hLam : 0 < lam) :
    let stepCoeff := -k / (k + lam)
    let dDropAfter := dDrop0 + stepCoeff * dDrop0
    let dRiseAfter := dRise0 + (0 : Rat) * dDrop0
    dDropAfter * dDropAfter < dDrop0 * dDrop0 ∧ dRiseAfter = dRise0 := by
  dsimp
  refine ⟨?_, by grind⟩
  have hDenPos : 0 < k + lam := by grind
  have hDenSqPos : 0 < (k + lam) * (k + lam) := Rat.mul_pos hDenPos hDenPos
  have hD0SqPos : 0 < dDrop0 * dDrop0 := sq_pos_ne_zero hDrop
  have hDiffDenPos : 0 < (k + lam) * (k + lam) - lam * lam := by
    have h1 : 0 < k := hk
    have h2 : 0 < k + 2 * lam := by grind
    have hProd : 0 < k * (k + 2 * lam) := Rat.mul_pos h1 h2
    have hId : (k + lam) * (k + lam) - lam * lam = k * (k + 2 * lam) := by grind
    grind
  have hTopPos : 0 < (dDrop0 * dDrop0) * ((k + lam) * (k + lam) - lam * lam) :=
    Rat.mul_pos hD0SqPos hDiffDenPos
  have hQuotPos : 0 < ((dDrop0 * dDrop0) * ((k + lam) * (k + lam) - lam * lam)) /
      ((k + lam) * (k + lam)) := div_pos_q hTopPos hDenSqPos
  have hAlg : dDrop0 * dDrop0 - (dDrop0 + (-k / (k + lam)) * dDrop0) *
      (dDrop0 + (-k / (k + lam)) * dDrop0) =
      ((dDrop0 * dDrop0) * ((k + lam) * (k + lam) - lam * lam)) /
      ((k + lam) * (k + lam)) := by grind
  grind

/-- Theorem (q5): Fixed-Ridge Exact `Retain` vs `Zero` Algebraic Decomposition:
    Along any eigen-direction of `(G_W, Sigma_intact)` with eigenvalues `(gW, sInt)` and common
    ridge `tau > 0`, `Retain(tau) = p * (gW + tau) / (gW + sInt + tau)` and
    `Zero(tau) = p * gW / (gW + sInt + tau)` satisfy:
      1. `Retain(tau) - Zero(tau) = p * tau / (gW + sInt + tau)`,
      2. On any unseen non-intact direction (`gW = 0, sInt = 0`), `Retain(tau) = p` (`100%` retained)
         whereas `Zero(tau) = 0` (`0%` retained),
      3. On any intact non-wrong direction (`gW = 0, sInt > 0`), `Retain(tau)^2 < p^2` (strictly
         damped by `(tau / (sInt + tau))^2 < 1`). -/
theorem q5_fixed_action_retain_vs_zero_exact_eigen_decomposition
    (p gW sInt tau : Rat)
    (hp : p ≠ 0) (_hgW : 0 ≤ gW) (hsInt : 0 < sInt) (hTau : 0 < tau) :
    let den := gW + sInt + tau
    let retainVal := p * (gW + tau) / den
    let zeroVal := p * gW / den
    let retainUnseen := p * ((0 : Rat) + tau) / ((0 : Rat) + (0 : Rat) + tau)
    let zeroUnseen := p * (0 : Rat) / ((0 : Rat) + (0 : Rat) + tau)
    let retainIntactOnly := p * ((0 : Rat) + tau) / ((0 : Rat) + sInt + tau)
    retainVal - zeroVal = p * tau / den ∧
    retainUnseen = p ∧
    zeroUnseen = 0 ∧
    retainIntactOnly * retainIntactOnly < p * p := by
  dsimp
  have hIntDenPos : 0 < sInt + tau := by grind
  have hIntDenSqPos : 0 < (sInt + tau) * (sInt + tau) := Rat.mul_pos hIntDenPos hIntDenPos
  have hPSqPos : 0 < p * p := sq_pos_ne_zero hp
  have hDiffPos : 0 < (sInt + tau) * (sInt + tau) - tau * tau := by
    have h2 : 0 < sInt + 2 * tau := by grind
    have hProd : 0 < sInt * (sInt + 2 * tau) := Rat.mul_pos hsInt h2
    have hId : (sInt + tau) * (sInt + tau) - tau * tau = sInt * (sInt + 2 * tau) := by grind
    grind
  have hTopPos : 0 < (p * p) * ((sInt + tau) * (sInt + tau) - tau * tau) :=
    Rat.mul_pos hPSqPos hDiffPos
  have hQuotPos : 0 < ((p * p) * ((sInt + tau) * (sInt + tau) - tau * tau)) /
      ((sInt + tau) * (sInt + tau)) := div_pos_q hTopPos hIntDenSqPos
  have hAlg : p * p - (p * (0 + tau) / (0 + sInt + tau)) * (p * (0 + tau) / (0 + sInt + tau)) =
      ((p * p) * ((sInt + tau) * (sInt + tau) - tau * tau)) /
      ((sInt + tau) * (sInt + tau)) := by grind
  refine ⟨by grind, by grind, by grind, by grind⟩

#print axioms q1_post_bank_query_scope_preserves_bank13_and_bank14_kv_exact
#print axioms q2_r_covariance_whitening_suppresses_shared_height_spill
#print axioms q3_nonlinear_r_anchor_line_search_vetoes_over_scaled_r_spill
#print axioms q4_equivariant_four_mate_r_drop_invariance_contracts_leakage
#print axioms q5_fixed_action_retain_vs_zero_exact_eigen_decomposition

def main : IO Unit := do
  let rSpillUnanch : Rat := ((4 * 3 / (1 / 10)) * 3) * ((4 * 3 / (1 / 10)) * 3)
  let rSpillAnch : Rat := ((4 * 3 / (1 + 1 / 10)) * 3) * ((4 * 3 / (1 + 1 / 10)) * 3)
  let leakBefore : Rat := (5 : Rat) * 5
  let leakAfter : Rat := ((5 : Rat) * ((1 / 10) / (1 + 1 / 10))) * ((5 : Rat) * ((1 / 10) / (1 + 1 / 10)))
  IO.println s!"LEAN_OK q1..q5 (rSpillSq: {rSpillUnanch} -> {rSpillAnch}; rDropLeakSq: {leakBefore} -> {leakAfter})"

end PostBankQueriesAndRAnchor

def main : IO Unit := PostBankQueriesAndRAnchor.main
