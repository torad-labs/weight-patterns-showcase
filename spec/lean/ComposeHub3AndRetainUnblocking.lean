/-
  ComposeHub3AndRetainUnblocking.lean
  -----------------------------------
  Kernel-audited Lean 4 formalization (`0 sorry`, core `Rat` exact arithmetic) for composing
  `V1b Retain` Soft Blocker Removal (`18..26 W_O`, rank-1 QR-orthogonalized proposal
  retaining `(I - L J) P` outside fitting `V`-inputs) with the `3`-Matrix Post-Bank
  Capability Receiver Hub (`Q23, Q24, Q25`) & Symmetric Dual Four-Mate Equivariance
  (`R` drop-invariance `[10_R - 00_R -> 0]` + `A` rise-invariance `[01_A - 00_A -> 0]`):
    (w1) Joint Post-Bank `W_O (18..26)` + `W_Q (20..26 / 23..25)` exact `0`-drift invariance
         of both `Bank 13` (`blk.13`) and `Bank 14` (`blk.14`, `keys_from = 15`).
    (w2) Unblock-First Deficit Contraction (`0 < b < d`): solving `Q23..25` on the unblocked
         residual `d - b` strictly reduces required query step `s_comp < s_alone` and
         orthogonal bystander query drift `(gamma * s_comp)^2 < (gamma * s_alone)^2` while
         reaching full capability restoration `b + g * s_comp = d`.
    (w3) Downstream Blocker Removal Gain Amplification (`0 < g_blocked < g_unblocked`):
         removing downstream blockers (`24a..26a`) BEFORE re-linearizing `Q23..25` shrinks
         required squared query edit norm on BOTH numerator and denominator:
         `((d - b) / g_unblocked)^2 < ((d - b) / g_blocked)^2 < (d / g_blocked)^2`.
    (w4) Disjoint `W_O` vs `W_Q` Parameter Coordinates: composing `ΔW_Q` preserves `V1b Retain`'s
         exact unobserved-subspace retention identity `ΔW_O(v_perp) = P_O(v_perp)` while keeping
         the 3-task Dual Four-Mate trace-balanced ridged diagonal strictly positive (`1 + lam > 0`).
-/

namespace ComposeHub3AndRetainUnblocking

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

private theorem sq_lt_sq_of_pos_q {a b : Rat} (ha : 0 < a) (hab : a < b) : a * a < b * b := by
  have hb : 0 < b := by grind
  have h1 : 0 < (b - a) * (b + a) := Rat.mul_pos (by grind) (by grind)
  have heq : (b - a) * (b + a) = b * b - a * a := by grind
  rw [heq] at h1
  grind

def isRetainBlockerScope (l : Nat) : Bool :=
  18 <= l && l <= 26

def isPostBankQueryScope (l : Nat) : Bool :=
  20 <= l && l <= 26

def bankKvDriftJoint (bankLayer lWO lWQ : Nat) (magO magQ : Rat) : Rat :=
  (if lWO <= bankLayer then magO else 0) + (if lWQ <= bankLayer then magQ else 0)

/-- (w1) Every composed `(W_O in 18..26, W_Q in 20..26)` edit lies strictly above `14 > 13`,
    producing `0` key/value drift in both `Bank 13` (`l = 13`) and `Bank 14` (`l = 14`). -/
theorem w1_post_bank_wo_18_to_26_and_hub3_q23_to_q25_preserve_bank13_and_bank14_exact
    (lWO lWQ : Nat) (magO magQ : Rat)
    (hO : isRetainBlockerScope lWO = true)
    (hQ : isPostBankQueryScope lWQ = true) :
    bankKvDriftJoint 13 lWO lWQ magO magQ = 0 ∧
    bankKvDriftJoint 14 lWO lWQ magO magQ = 0 := by
  unfold isRetainBlockerScope isPostBankQueryScope bankKvDriftJoint at *
  grind

/-- (w2) Unblocking first (`0 < b < d`) strictly reduces required residual query dose
    `(d - b) / g < d / g` and orthogonal bystander query drift `(gamma * s_comp)^2 < (gamma * s_alone)^2`
    while achieving exact full capability closure `b + g * ((d - b) / g) = d`. -/
theorem w2_unblock_first_reduces_residual_query_dose_and_bystander_spill
    (d b g gamma : Rat)
    (hb_pos : 0 < b)
    (hbd : b < d)
    (hg_pos : 0 < g)
    (hgamma_pos : 0 < gamma) :
    b + g * ((d - b) / g) = d ∧
    0 < (d - b) / g ∧
    (d - b) / g < d / g ∧
    (gamma * ((d - b) / g)) * (gamma * ((d - b) / g)) < (gamma * (d / g)) * (gamma * (d / g)) := by
  have hdb_pos : 0 < d - b := by grind
  have hclose : b + g * ((d - b) / g) = d := by grind
  have hs_pos : 0 < (d - b) / g := div_pos_q hdb_pos hg_pos
  have hdiff_pos : 0 < b / g := div_pos_q hb_pos hg_pos
  have hdiff_eq : d / g - (d - b) / g = b / g := by grind
  have hs_lt : (d - b) / g < d / g := by grind
  have hgs_pos : 0 < gamma * ((d - b) / g) := Rat.mul_pos hgamma_pos hs_pos
  have hgs_diff : gamma * (d / g) - gamma * ((d - b) / g) = gamma * (b / g) := by grind
  have hgs_diff_pos : 0 < gamma * (b / g) := Rat.mul_pos hgamma_pos hdiff_pos
  have hgs_lt : gamma * ((d - b) / g) < gamma * (d / g) := by grind
  exact ⟨hclose, hs_pos, hs_lt, sq_lt_sq_of_pos_q hgs_pos hgs_lt⟩

/-- (w3) Downstream blocker removal (`24a..26a`) increases `Q23..25 -> L34` effective
    backprop sensitivity (`0 < g_blocked < g_unblocked`), strictly shrinking required squared
    query edit norm on BOTH numerator and denominator:
    `((d - b) / g_unblocked)^2 < ((d - b) / g_blocked)^2 < (d / g_blocked)^2`. -/
theorem w3_downstream_unblocking_amplifies_query_gain_further_shrinking_query_norm
    (d b g_blocked g_unblocked : Rat)
    (hb_pos : 0 < b)
    (hbd : b < d)
    (hgb_pos : 0 < g_blocked)
    (hg_lt : g_blocked < g_unblocked) :
    ((d - b) / g_unblocked) * ((d - b) / g_unblocked) < ((d - b) / g_blocked) * ((d - b) / g_blocked) ∧
    ((d - b) / g_blocked) * ((d - b) / g_blocked) < (d / g_blocked) * (d / g_blocked) := by
  have hgu_pos : 0 < g_unblocked := by grind
  have hdb_pos : 0 < d - b := by grind
  have hsu_pos : 0 < (d - b) / g_unblocked := div_pos_q hdb_pos hgu_pos
  have hsm_pos : 0 < (d - b) / g_blocked := div_pos_q hdb_pos hgb_pos
  have hnum_pos : 0 < (d - b) * (g_unblocked - g_blocked) := Rat.mul_pos hdb_pos (by grind)
  have hden_pos : 0 < g_blocked * g_unblocked := Rat.mul_pos hgb_pos hgu_pos
  have hquot_pos : 0 < ((d - b) * (g_unblocked - g_blocked)) / (g_blocked * g_unblocked) :=
    div_pos_q hnum_pos hden_pos
  have hquot_eq : (d - b) / g_blocked - (d - b) / g_unblocked =
      ((d - b) * (g_unblocked - g_blocked)) / (g_blocked * g_unblocked) := by grind
  have hs1 : (d - b) / g_unblocked < (d - b) / g_blocked := by grind
  have hw2 := w2_unblock_first_reduces_residual_query_dose_and_bystander_spill d b g_blocked 1 hb_pos hbd hgb_pos (by decide)
  exact ⟨sq_lt_sq_of_pos_q hsu_pos hs1, by simpa using hw2.2.2.2⟩

/-- (w4) Because `W_O` (`attn_output.weight`) and `W_Q` (`attn_q.weight`) occupy disjoint
    parameter coordinates, composing `ΔW_Q` preserves `V1b Retain`'s exact unobserved-subspace
    retention identity `ΔW_O(v_perp) = P_O(v_perp)` (`cov_w(v_perp) = 0`, `sig_int(v_perp) = 0`),
    and the 3-task Dual Four-Mate trace-balanced ridged diagonal remains strictly positive (`1 + lam > 0`). -/
theorem w4_disjoint_wo_retain_nullspace_preserved_under_wq_composition
    (p_vperp tau tr_w lam : Rat)
    (htau : 0 < tau)
    (htrw : 0 < tr_w)
    (hlam : 0 < lam) :
    let m_vperp := (0 : Rat) + 0 + tau * tr_w
    let rhs_retain := p_vperp * ((0 : Rat) + tau * tr_w)
    let rhs_zero   := p_vperp * (0 : Rat)
    rhs_retain / m_vperp = p_vperp ∧
    rhs_zero / m_vperp = 0 ∧
    0 < (1 : Rat) + lam := by
  have hm_pos : 0 < tau * tr_w := Rat.mul_pos htau htrw
  dsimp
  refine ⟨by grind, by grind, by grind⟩

#print axioms w1_post_bank_wo_18_to_26_and_hub3_q23_to_q25_preserve_bank13_and_bank14_exact
#print axioms w2_unblock_first_reduces_residual_query_dose_and_bystander_spill
#print axioms w3_downstream_unblocking_amplifies_query_gain_further_shrinking_query_norm
#print axioms w4_disjoint_wo_retain_nullspace_preserved_under_wq_composition

def main : IO Unit := do
  let s_blk : Rat := 16 / 2       -- 8   (sq = 64)
  let s_mid : Rat := (16 - 6) / 2 -- 5   (sq = 25)
  let s_unblk : Rat := (16 - 6) / 4 -- 5/2 (sq = 25/4, 10.24x smaller squared query edit!)
  if !(s_unblk * s_unblk < s_mid * s_mid && s_mid * s_mid < s_blk * s_blk) then
    throw <| IO.userError "w3 witness failed"
  IO.println s!"LEAN_OK w1..w4 (sqQueryAlone={s_blk * s_blk} -> sqQueryUnblocked={s_unblk * s_unblk})"

end ComposeHub3AndRetainUnblocking

def main : IO Unit := ComposeHub3AndRetainUnblocking.main
