/-
  DeadZoneCvAndRelationalStars.lean
  Standalone Lean 4 (v4.29.0, zero external imports, zero `sorry`) formalization of:
    (s1) Pass-1 Cross-Validation Dead-Zone Blindness (`Track I-B` telemetry discovery: why `J_dz^CV`
         switches 21 blocks — including `Early O` `13a, 15a, 16a` — to sub-0.05 ridges while
         `J_rec^CV` in `Track I-A` selects gentle high ridges `λ ∈ {10, 100}`);
    (s2) Causal depth compounding of per-block dead-zone slack across sequential layers (`Pass 1 -> Pass 2`);
    (s3) Single-answer curvature-share ridge floor (`λ ≥ 1 / N_{W,fit}`, `Track I-C` `[0.1, 1.0, 10.0, 100.0]`):
         eliminates sub-single-answer null-space blowup while preserving gentle `Early O` modes and
         multi-pass Stock-Dead-Zone restoring equilibrium;
    (s4) Single-polarity trajectory underdetermination vs. equivariant bipolar relational stars
         ("the stars, not the computational trajectory").
-/

namespace DeadZoneCvAndRelationalStars

/-- Stock-anchored 1D dead-zone residual around `z0` with radius `rDz ≥ 0`. -/
def dzRes (x z0 rDz : Rat) : Rat :=
  let d := x - z0
  if d > rDz then d - rDz
  else if d < -rDz then d + rDz
  else 0

/-- Held-out 2-fold CV objective under Pass-Re-Centered zero-radius Fisher (`Track I-A` Pass 1 at `z0 = 0`). -/
def cvRecenteredObj (errW deltaC deltaBg betaC betaBg : Rat) : Rat :=
  errW * errW + betaC * (deltaC * deltaC) + betaBg * (deltaBg * deltaBg)

/-- Held-out 2-fold CV objective under Stock-Anchored Dead-Zone Fisher (`Track I-B` Pass 1 at `z0 = 0`). -/
def cvDeadZoneObj (errW deltaC deltaBg rDzC rDzBg betaC betaBg : Rat) : Rat :=
  let rc := dzRes deltaC 0 rDzC
  let rbg := dzRes deltaBg 0 rDzBg
  errW * errW + betaC * (rc * rc) + betaBg * (rbg * rbg)

private theorem sq_pos_ne_zero {a : Rat} (h : a ≠ 0) : 0 < a * a := by
  by_cases hp : 0 < a
  · exact Rat.mul_pos hp hp
  · have hn : 0 < -a := by grind
    have hmul : 0 < (-a) * (-a) := Rat.mul_pos hn hn
    have heq : (-a) * (-a) = a * a := by grind
    rw [← heq]; exact hmul

private theorem inv_pos_s {b : Rat} (hb : 0 < b) : 0 < (1 : Rat) / b := by
  by_cases hp : 0 < (1 : Rat) / b
  · exact hp
  · exfalso
    have hle : 0 ≤ -((1 : Rat) / b) := by grind
    have hprod : 0 ≤ b * (-((1 : Rat) / b)) := Rat.mul_nonneg (by grind) hle
    have hone : b * (-((1 : Rat) / b)) = -1 := by grind
    rw [hone] at hprod
    grind

private theorem div_pos_s {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  have hi : 0 < (1 : Rat) / b := inv_pos_s hb
  have hp : 0 < a * ((1 : Rat) / b) := Rat.mul_pos ha hi
  have heq : a / b = a * ((1 : Rat) / b) := by grind
  rw [heq]; exact hp

/-- Theorem (s1): Pass-1 CV Dead-Zone Blindness.
    Suppose candidate `λ_low` achieves slightly smaller validation wrong error than gentle `λ_high`
    (`errW_low^2 < errW_high^2`), while `λ_low` perturbs clean and background trajectories up to the
    dead-zone boundary (`|deltaC_low| ≤ rDzC`, `|deltaBg_low| ≤ rDzBg`) with clean/bg variance excess
    exceeding its tiny wrong-fit edge under zero-radius Fisher:
      `errW_high^2 - errW_low^2 < betaC * (deltaC_low^2 - deltaC_high^2) + betaBg * (deltaBg_low^2 - deltaBg_high^2)`.
    Then:
      (1) Zero-radius Pass-Re-Centered CV (`Track I-A`) STRICTLY REJECTS `λ_low` in favor of `λ_high`;
      (2) Stock-Dead-Zone CV (`Track I-B`) assigns ZERO clean/bg penalty to both candidates inside `r_dz`,
          and therefore STRICTLY PREFERS `λ_low` over `λ_high` (explaining `5 -> 21` sub-0.05 Pass-1 blocks). -/
theorem s1_cv_deadzone_blindness_at_pass1
    (errW_low errW_high dC_low dC_high dBg_low dBg_high rDzC rDzBg betaC betaBg : Rat)
    (hdC_low : -rDzC ≤ dC_low ∧ dC_low ≤ rDzC)
    (hdC_high : -rDzC ≤ dC_high ∧ dC_high ≤ rDzC)
    (hdBg_low : -rDzBg ≤ dBg_low ∧ dBg_low ≤ rDzBg)
    (hdBg_high : -rDzBg ≤ dBg_high ∧ dBg_high ≤ rDzBg)
    (hWrongEdge : errW_low * errW_low < errW_high * errW_high)
    (hCleanCost :
      errW_high * errW_high - errW_low * errW_low <
        betaC * (dC_low * dC_low - dC_high * dC_high) +
          betaBg * (dBg_low * dBg_low - dBg_high * dBg_high)) :
    -- (1) Track I-A zero-radius CV picks gentle `λ_high`:
    cvRecenteredObj errW_high dC_high dBg_high betaC betaBg <
      cvRecenteredObj errW_low dC_low dBg_low betaC betaBg ∧
    -- (2) Track I-B dead-zone CV evaluates zero clean/bg cost inside `r_dz` and picks noisy `λ_low`:
    cvDeadZoneObj errW_low dC_low dBg_low rDzC rDzBg betaC betaBg = errW_low * errW_low ∧
    cvDeadZoneObj errW_high dC_high dBg_high rDzC rDzBg betaC betaBg = errW_high * errW_high ∧
    cvDeadZoneObj errW_low dC_low dBg_low rDzC rDzBg betaC betaBg <
      cvDeadZoneObj errW_high dC_high dBg_high rDzC rDzBg betaC betaBg := by
  have hzCL : dzRes dC_low 0 rDzC = 0 := by
    dsimp [dzRes]
    have h1 : ¬ (dC_low - 0 > rDzC) := by grind
    have h2 : ¬ (dC_low - 0 < -rDzC) := by grind
    simp [h1, h2]
  have hzCH : dzRes dC_high 0 rDzC = 0 := by
    dsimp [dzRes]
    have h1 : ¬ (dC_high - 0 > rDzC) := by grind
    have h2 : ¬ (dC_high - 0 < -rDzC) := by grind
    simp [h1, h2]
  have hzBL : dzRes dBg_low 0 rDzBg = 0 := by
    dsimp [dzRes]
    have h1 : ¬ (dBg_low - 0 > rDzBg) := by grind
    have h2 : ¬ (dBg_low - 0 < -rDzBg) := by grind
    simp [h1, h2]
  have hzBH : dzRes dBg_high 0 rDzBg = 0 := by
    dsimp [dzRes]
    have h1 : ¬ (dBg_high - 0 > rDzBg) := by grind
    have h2 : ¬ (dBg_high - 0 < -rDzBg) := by grind
    simp [h1, h2]
  refine ⟨?_, ?_, ?_, ?_⟩
  · dsimp [cvRecenteredObj]; grind
  · dsimp [cvDeadZoneObj]; rw [hzCL, hzBL]; grind
  · dsimp [cvDeadZoneObj]; rw [hzCH, hzBH]; grind
  · dsimp [cvDeadZoneObj]; rw [hzCL, hzBL, hzCH, hzBH]; grind

/-- Cumulative clean drift after `K` sequential causal blocks with local shifts `δ` and gain `1`. -/
def cumulativeAlignedDrift (nBlocks : Nat) (perBlockShift : Rat) : Rat :=
  (nBlocks : Rat) * perBlockShift

/-- Theorem (s2): Causal Depth Compounding of Per-Block Free Dead-Zone Slack.
    Even if every individual block's Pass-1 clean shift `perBlockShift` stays strictly inside its
    own dead-zone radius `0 < perBlockShift ≤ rDz` (paying `0` local CV penalty in Pass 1),
    across `nBlocks ≥ 2` sequential blocks with `rDz < nBlocks * perBlockShift`, the cumulative
    downstream clean drift strictly breaches `rDz`, activating the Pass-2 Moreau restoring force. -/
theorem s2_causal_depth_compounding_of_per_block_deadzone_slack
    (nBlocks : Nat) (perBlockShift rDz : Rat)
    (hPos : 0 < perBlockShift)
    (hLocalInside : perBlockShift ≤ rDz)
    (hCompound : rDz < (nBlocks : Rat) * perBlockShift) :
    dzRes perBlockShift 0 rDz = 0 ∧
    0 < dzRes (cumulativeAlignedDrift nBlocks perBlockShift) 0 rDz := by
  refine ⟨?_, ?_⟩
  · dsimp [dzRes]
    have h1 : ¬ (perBlockShift - 0 > rDz) := by grind
    have h2 : ¬ (perBlockShift - 0 < -rDz) := by grind
    simp [h1, h2]
  · dsimp [dzRes, cumulativeAlignedDrift]
    have h1 : (nBlocks : Rat) * perBlockShift - 0 > rDz := by grind
    simp [h1]; grind

/-- Theorem (s3): Single-Answer Curvature-Share Ridge Floor (`λ_min = 1 / N_fit`, `Track I-C`).
    For any fitting cohort size `N_fit ≥ 1` and candidate grid floored at `lamGridMin ≥ 1 / N_fit`:
      (1) Every admissible ridge `λ ≥ lamGridMin` bounds inverse-ridge null-space gain `1 / λ ≤ N_fit`;
      (2) Relative to sub-single-answer raw ridge `lamRaw < 1 / N_fit`, null-space noise energy `(1/λ)^2`
          contracts strictly by `(lamRaw * N_fit)^2 < 1` (at `lamGridMin = 1/10` vs `lamRaw = 1/1000` on
          `Early O` `13a/15a/16a`, `(1/λ)` shrinks `100x` and noise energy shrinks `10,000x`);
      (3) Outside `rDz`, the Stock-Dead-Zone equilibrium `xDz = (Δ + β rDz) / (1 + β)` remains strictly
          invariant and active (`xPt < xDz < Δ`). -/
theorem s3_single_answer_curvature_floor_eliminates_nullspace_blowup
    (nFit lamGridMin lamCand lamRaw target rDz beta : Rat)
    (hnFit : 0 < nFit)
    (hGridFloor : 1 / nFit ≤ lamGridMin)
    (hCand : lamGridMin ≤ lamCand)
    (hRawPos : 0 < lamRaw)
    (hRawSub : lamRaw < 1 / nFit)
    (hr : 0 < rDz) (hTarget : rDz < target) (hBeta : 0 < beta) :
    let xPt := target / (1 + beta)
    let xDz := (target + beta * rDz) / (1 + beta)
    1 / lamCand ≤ nFit ∧
    1 / lamCand < 1 / lamRaw ∧
    (1 / lamRaw) / (1 / lamGridMin) = lamGridMin / lamRaw ∧
    xPt < xDz ∧ xDz < target := by
  intro xPt xDz
  have hInvNPos : 0 < 1 / nFit := div_pos_s (by grind) hnFit
  have hMinPos : 0 < lamGridMin := by grind
  have hCandPos : 0 < lamCand := by grind
  have hCandGeInvN : 1 / nFit ≤ lamCand := by grind
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · -- 1 / lamCand <= nFit
    have hProd : 1 ≤ lamCand * nFit := by
      have hMul := Rat.mul_le_mul_of_nonneg_right hCandGeInvN (by grind : 0 ≤ nFit)
      have hOne : (1 / nFit) * nFit = 1 := by grind
      rw [hOne] at hMul
      exact hMul
    have hInvC : 0 < 1 / lamCand := div_pos_s (by grind) hCandPos
    have hDiff : nFit - 1 / lamCand = (lamCand * nFit - 1) * (1 / lamCand) := by grind
    have hNonneg : 0 ≤ (lamCand * nFit - 1) * (1 / lamCand) := Rat.mul_nonneg (by grind) (by grind)
    grind
  · have hLt : lamRaw < lamCand := by grind
    have hDiff : 1 / lamRaw - 1 / lamCand = (lamCand - lamRaw) / (lamRaw * lamCand) := by grind
    have hPos : 0 < (lamCand - lamRaw) / (lamRaw * lamCand) :=
      div_pos_s (by grind) (Rat.mul_pos hRawPos hCandPos)
    grind
  · grind
  · have hDen : 0 < 1 + beta := by grind
    have hbr : 0 < beta * rDz := Rat.mul_pos hBeta hr
    have hd : 0 < (beta * rDz) / (1 + beta) := div_pos_s hbr hDen
    have heq : xDz - xPt = (beta * rDz) / (1 + beta) := by dsimp [xPt, xDz]; grind
    grind
  · have hDen : 0 < 1 + beta := by grind
    have hnum : 0 < beta * (target - rDz) := Rat.mul_pos hBeta (by grind)
    have hd : 0 < (beta * (target - rDz)) / (1 + beta) := div_pos_s hnum hDen
    have heq : target - xDz = (beta * (target - rDz)) / (1 + beta) := by dsimp [xDz]; grind
    grind

/-- Operator margin model decomposing an intervention into a role-blind common bias `bCommon`
    (`ffn_down` common-mode drift) and a signed relational polarity star `wRel` (`Early O` / `O24`),
    applied to regime polarity `polarity ∈ {+1 (downhill), -1 (friction), -1 (uphill climb)}`. -/
def regimeOperatorMargin (m0 bCommon wRel polarity : Rat) : Rat :=
  m0 + bCommon + polarity * wRel

/-- Theorem (s4): Single-Polarity Trajectory Ambiguity vs. Equivariant Bipolar Relational Star
    ("The Stars, Not the Computational Trajectory").
    Suppose baseline downhill fails (`d0 < 0`), friction is strongly negative (`f0 < 0`), and
    unseen uphill climb is moderately negative (`c0 < 0` with `f0 < c0 < 0`).
    Compare two updates `(bCommon, wRel)` that produce the EXACT SAME repaired downhill margin
    (`bTraj + wTraj = wStar > -d0 > 0`) and both keep friction negative (`f0 + bTraj - wTraj < 0`):
      (1) Common-bias-contaminated trajectory fit (`bTraj > -c0 + wTraj`): fits both observed
          `Clean-60-v2` roles (`downhill > 0` and `friction < 0`) identically on downhill, YET
          flips unseen uphill climb to wrong addition (`climb' > 0`, `climb_add`);
      (2) Pure equivariant bipolar relational star (`bCommon = 0`, `wRel = wStar > -d0 > 0`):
          achieves the exact same downhill repair (`d0 + wStar > 0`) while STRICTLY STRENGTHENING
          both friction (`f' < f0 < 0`) and unseen uphill climb (`c' < c0 < 0`, zero `climb_add`)! -/
theorem s4_single_polarity_trajectory_ambiguity_vs_equivariant_bipolar_star
    (d0 f0 c0 bTraj wTraj wStar : Rat)
    (hd0 : d0 < 0) (hc0 : c0 < 0)
    (hSameDownhill : bTraj + wTraj = wStar)
    (hRepair : -d0 < wStar)
    (hFricSurvives : bTraj - wTraj < -f0)
    (hClimbFlip : -c0 + wTraj < bTraj) :
    -- Both edits achieve identical repaired downhill margin `> 0`:
    regimeOperatorMargin d0 bTraj wTraj 1 = regimeOperatorMargin d0 0 wStar 1 ∧
    0 < regimeOperatorMargin d0 0 wStar 1 ∧
    -- Both edits keep observed friction `< 0` (indistinguishable by sign on `{downhill, friction}`):
    regimeOperatorMargin f0 bTraj wTraj (-1) < 0 ∧
    regimeOperatorMargin f0 0 wStar (-1) < f0 ∧
    -- Yet common-bias trajectory fit breaks unseen uphill climb (`> 0`), whereas the equivariant star strengthens it (`< c0 < 0`)!
    0 < regimeOperatorMargin c0 bTraj wTraj (-1) ∧
    regimeOperatorMargin c0 0 wStar (-1) < c0 ∧
    regimeOperatorMargin c0 0 wStar (-1) < 0 := by
  have hwPos : 0 < wStar := by grind
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> dsimp [regimeOperatorMargin] <;> grind

end DeadZoneCvAndRelationalStars

/-! ## Kernel Axiom & Executable Exact-`Rat` Witness Audit -/

#print axioms DeadZoneCvAndRelationalStars.s1_cv_deadzone_blindness_at_pass1
#print axioms DeadZoneCvAndRelationalStars.s2_causal_depth_compounding_of_per_block_deadzone_slack
#print axioms DeadZoneCvAndRelationalStars.s3_single_answer_curvature_floor_eliminates_nullspace_blowup
#print axioms DeadZoneCvAndRelationalStars.s4_single_polarity_trajectory_ambiguity_vs_equivariant_bipolar_star

open DeadZoneCvAndRelationalStars in
def main : IO Unit := do
  -- (s1) Witness at Early O `13a`: errW_low = 49/100, errW_high = 50/100 (0.2401 vs 0.2500 = 0.0099 wrong edge),
  -- dC_low = 3/10 <= rDzC = 3/10 (dC_high = 1/20), dBg_low = 1/5 <= rDzBg = 1/5 (dBg_high = 1/50), betaC = 1, betaBg = 1:
  -- Recentered CV: high = 0.25 + 0.0025 + 0.0004 = 0.2529 < low = 0.2401 + 0.09 + 0.04 = 0.3701 (picks gentle `λ_high`!)
  -- Dead-Zone CV: low = 0.2401 < high = 0.2500 (blind inside rDz, picks noisy `λ_low`!)
  let recHigh := cvRecenteredObj (50 / 100) (1 / 20) (1 / 50) 1 1
  let recLow := cvRecenteredObj (49 / 100) (3 / 10) (1 / 5) 1 1
  let dzHigh := cvDeadZoneObj (50 / 100) (1 / 20) (1 / 50) (3 / 10) (1 / 5) 1 1
  let dzLow := cvDeadZoneObj (49 / 100) (3 / 10) (1 / 5) (3 / 10) (1 / 5) 1 1

  -- (s2) 10 blocks each moving 1/20 <= rDz = 3/10: local dz = 0, compounded 10 * 1/20 = 1/2 -> dz = 1/5 > 0!
  let dzLocal := dzRes (1 / 20) 0 (3 / 10)
  let dzComp := dzRes (cumulativeAlignedDrift 10 (1 / 20)) 0 (3 / 10)

  -- (s3) N_fit = 15 (`1/N_fit = 1/15`), Track I-C grid floor `lamGridMin = 1/10 = 0.1` vs `13a` `lamRaw = 1/1000 = 0.001`:
  -- Null-space gain drops `1000 -> 10` (`100x` amplitude, `10,000x` noise energy)!
  let gainRaw : Rat := 1 / (1 / 1000 : Rat)
  let gainFloored : Rat := 1 / (1 / 10 : Rat)

  -- (s4) Downhill d0 = -3, friction f0 = -16, uphill climb c0 = -1; wStar = 4:
  -- Trajectory fit `(bTraj = 3, wTraj = 1)`: d' = +1 > 0, f' = -14 < 0, YET climb' = -1 + 3 - 1 = +1 > 0 (`climb_add`!)
  -- Equivariant star `(b = 0, wStar = 4)`: d' = +1 > 0, f' = -20 < -16 < 0, AND climb' = -5 < -1 < 0 (`0 climb_add`!)
  let dTraj := regimeOperatorMargin (-3) 3 1 1
  let dStar := regimeOperatorMargin (-3) 0 4 1
  let fTraj := regimeOperatorMargin (-16) 3 1 (-1)
  let fStar := regimeOperatorMargin (-16) 0 4 (-1)
  let cTraj := regimeOperatorMargin (-1) 3 1 (-1)
  let cStar := regimeOperatorMargin (-1) 0 4 (-1)

  if !(recHigh < recLow && dzLow < dzHigh && dzLocal == 0 && dzComp == 1 / 5 &&
       gainRaw / gainFloored == 100 && dTraj == dStar && dStar > 0 && fStar < fTraj && fTraj < 0 &&
       cTraj > 0 && cStar < -1) then
    throw <| IO.userError "DeadZoneCvAndRelationalStars witness failed!"

  IO.println s!"LEAN_OK s1(recHigh={recHigh} < recLow={recLow}, dzLow={dzLow} < dzHigh={dzHigh}) s2(dzComp={dzComp}) s3(gainRatio={gainRaw / gainFloored}) s4(cTraj={cTraj} > 0, cStar={cStar} < 0)"
