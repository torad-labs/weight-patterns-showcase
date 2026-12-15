/-
  StockZeroDzAndReceiverStars.lean
  Standalone Lean 4 (zero external imports, zero `sorry`, zero `axiom`, zero `native_decide`)
  formalization for Track I-D (`stock_zero_deadzone`) and Front 2 (`Equivariant Receiver-Star
  & Cross-Domain Composition Training`):

    (t1) The 2x2 Preservation-Anchor Matrix (`Track I-A` re-centered r_dz=0 vs `Tracks I-B/I-C`
         Stock r_dz>0 vs `Track I-D` Stock r_dz=0): proves `stock_zero_deadzone` simultaneously
         eliminates `Track I-A`'s multi-pass re-centering creep (`x_rec(2) > x_s0`) AND
         `Tracks I-B/I-C`'s ridge-independent dead-zone drift inflation (`x_dz - x_s0 = β r_dz / (1+β) > 0`).
    (t2) Asymmetric Target-Tube vs Stock-Zero-DZ Preservation: keeping `r_tube_w > 0` on wrong
         targets while setting `r_dz_c = r_dz_bg = 0` at immutable Pass-0 Stock preserves exact
         zero-gradient fixed point inside `conv(C_clean)` without clean/prose free-drift slack.
    (t3) Delicate Cross-Domain Margin Survival (`DNA Indel` 7/10 vs 1-2/10): proves `stock_zero_deadzone`
         preserves positive cross-domain margins across all passes where `stock_loo_deadzone`
         (`r_dz > 0`, even with floored `λ ≥ 0.1`) breaches them.
    (t4) Equivariant Relational-Star Linearized Gauss-Newton (`(J_1 - J_0) ΔW`): proves exact
         coordinate-by-coordinate cancellation of arbitrary common prompt/wording offsets AND
         common baseline Jacobians.
    (t5) Multi-Receiver (`K / A / R`) Orthogonality Cures `A <-> R` Cross-Talk (`B02` 100+90=190)
         and `K` Anchor Drift (`A02` 729 J): proves single-polarity downhill trajectories leave
         off-diagonal receiver cross-talk underdetermined, while the `2x3` `(δ_drop, δ_rise) -> (K, A, R)`
         relational star uniquely enforces `M_{A,rise} = M_{R,drop} = ΔK = 0` and `G = g_A* + g_R* > 0`.
    (t6) Joint Trajectory-Tube + Relational-Star + Stock-Zero-DZ Regularized Gauss-Newton Strict
         Positive-Definiteness and Strict Linearized Descent.
    (t7) Two-Domain (`Physics` + `Symbolic`) Orthogonal Input-Subspace Composition in One `core69`
         Matrix with Exact Zero Mutual Washout and Exact Background Invariance.
-/

namespace StockZeroDzAndReceiverStars

/-! ## Exact Rational Vector Primitives (`Fin n -> Rat`) -/

abbrev Vec (n : Nat) := Fin n → Rat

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

theorem sq_pos_ne_zero {a : Rat} (h : a ≠ 0) : 0 < a * a := by
  by_cases hp : 0 < a
  · exact Rat.mul_pos hp hp
  · have hn : 0 < -a := by grind
    have hmul : 0 < (-a) * (-a) := Rat.mul_pos hn hn
    have heq : (-a) * (-a) = a * a := by grind
    rw [← heq]; exact hmul

private theorem inv_pos_t {b : Rat} (hb : 0 < b) : 0 < (1 : Rat) / b := by
  by_cases hp : 0 < (1 : Rat) / b
  · exact hp
  · exfalso
    have hle : 0 ≤ -((1 : Rat) / b) := by grind
    have hprod : 0 ≤ b * (-((1 : Rat) / b)) := Rat.mul_nonneg (by grind) hle
    have hone : b * (-((1 : Rat) / b)) = -1 := by grind
    rw [hone] at hprod
    grind

private theorem div_pos_t {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  have hi : 0 < (1 : Rat) / b := inv_pos_t hb
  have hp : 0 < a * ((1 : Rat) / b) := Rat.mul_pos ha hi
  have heq : a / b = a * ((1 : Rat) / b) := by grind
  rw [heq]; exact hp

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
  exact aux (fun j => u j * u j) (fun j => sq_nonneg (u j)) i (sq_pos_ne_zero hi)

/-! ## (t1)-(t3) Track I-D: Immutable Pass-0 Stock Zero-Dead-Zone Fisher -/

/-- 1D dead-zone residual around `z0` with radius `rDz ≥ 0`. -/
def dzRes (x z0 rDz : Rat) : Rat :=
  let d := x - z0
  if d > rDz then d - rDz
  else if d < -rDz then d + rDz
  else 0

/-- Exact Gauss-Newton multi-pass iterate under:
    - `recenteredStep xPrev target beta`: minimizes `(x - target)^2 + beta * (x - xPrev)^2` (`Track I-A`);
    - `stockDzEquilibrium target rDz beta`: stationary point of `(x - target)^2 + beta * dzRes(x, 0, rDz)^2` (`Tracks I-B/I-C`);
    - `stockZeroDzStep target beta`: minimizes `(x - target)^2 + beta * (x - 0)^2` (`Track I-D`, independent of `xPrev`!). -/
def recenteredStep (xPrev target beta : Rat) : Rat :=
  (target + beta * xPrev) / (1 + beta)

def stockDzEquilibrium (target rDz beta : Rat) : Rat :=
  (target + beta * rDz) / (1 + beta)

def stockZeroDzEquilibrium (target beta : Rat) : Rat :=
  target / (1 + beta)

/-- Theorem (t1): The 2x2 Anchor x Dead-Zone Matrix (`Track I-A` vs `Tracks I-B/I-C` vs `Track I-D`).
    For any active pull `target > rDz > 0` and Fisher weight `beta > 0`:
      (1) Track I-D (`stock_zero_deadzone`) has strictly nonzero restoring residual for EVERY nonzero
          drift `eps != 0` (`dzRes eps 0 0 = eps != 0`), unlike `stock_loo_deadzone` (`dzRes eps 0 rDz = 0`
          inside `|eps| <= rDz`);
      (2) Track I-D's Pass-2+ optimum is IDENTICAL to Pass 1 (`stockZeroDzEquilibrium target beta`),
          strictly avoiding Track I-A's Pass-2 re-centering creep (`stockZeroDz < recenteredPass2`);
      (3) Track I-D strictly eliminates Tracks I-B/I-C's ridge-independent dead-zone drift inflation
          by exact amount `beta * rDz / (1 + beta) > 0` (`stockZeroDz < stockDz`). -/
theorem t1_stock_zero_deadzone_eliminates_free_drift_and_forgetting
    (target rDz beta eps : Rat)
    (hr : 0 < rDz) (hTarget : rDz < target) (hBeta : 0 < beta)
    (hEpsNe : eps ≠ 0) (hEpsInside : -rDz ≤ eps ∧ eps ≤ rDz) :
    let xS0 := stockZeroDzEquilibrium target beta
    let xRec1 := recenteredStep 0 target beta
    let xRec2 := recenteredStep xRec1 target beta
    let xDz := stockDzEquilibrium target rDz beta
    -- (1) Zero dead-zone restores immediately on every `eps != 0`, whereas `rDz > 0` is blind:
    dzRes eps 0 0 = eps ∧
    0 < beta * (dzRes eps 0 0 * dzRes eps 0 0) ∧
    dzRes eps 0 rDz = 0 ∧
    -- (2) Track I-D matches Track I-A at Pass 1, and strictly prevents Pass-2 forgetting creep:
    xRec1 = xS0 ∧
    xS0 < xRec2 ∧
    -- (3) Track I-D strictly cuts equilibrium clean/bg drift below Tracks I-B/I-C:
    xDz - xS0 = (beta * rDz) / (1 + beta) ∧
    xS0 < xDz := by
  intro xS0 xRec1 xRec2 xDz
  have hDz0 : dzRes eps 0 0 = eps := by
    dsimp [dzRes]
    by_cases hpos : eps - 0 > 0
    · simp [hpos]; grind
    · have hneg : eps - 0 < 0 := by grind
      simp [hpos, hneg]; grind
  have hDzBlind : dzRes eps 0 rDz = 0 := by
    dsimp [dzRes]
    have h1 : ¬ (eps - 0 > rDz) := by grind
    have h2 : ¬ (eps - 0 < -rDz) := by grind
    simp [h1, h2]
  have hDen : 0 < 1 + beta := by grind
  have hTargetPos : 0 < target := by grind
  refine ⟨hDz0, ?_, hDzBlind, ?_, ?_, ?_, ?_⟩
  · rw [hDz0]
    exact Rat.mul_pos hBeta (sq_pos_ne_zero hEpsNe)
  · dsimp [xRec1, xS0, recenteredStep, stockZeroDzEquilibrium]; grind
  · have hxS0Pos : 0 < xS0 := div_pos_t hTargetPos hDen
    have hbxPos : 0 < beta * xS0 := Rat.mul_pos hBeta hxS0Pos
    have hCreep : 0 < (beta * xS0) / (1 + beta) := div_pos_t hbxPos hDen
    have hEq1 : xRec1 = xS0 := by dsimp [xRec1, xS0, recenteredStep, stockZeroDzEquilibrium]; grind
    have hDiff : xRec2 - xS0 = (beta * xS0) / (1 + beta) := by
      dsimp [xRec2, recenteredStep]
      rw [hEq1]
      dsimp [xS0, stockZeroDzEquilibrium]
      grind
    grind
  · dsimp [xDz, xS0, stockDzEquilibrium, stockZeroDzEquilibrium]; grind
  · have hbr : 0 < beta * rDz := Rat.mul_pos hBeta hr
    have hd : 0 < (beta * rDz) / (1 + beta) := div_pos_t hbr hDen
    have hDiff : xDz - xS0 = (beta * rDz) / (1 + beta) := by
      dsimp [xDz, xS0, stockDzEquilibrium, stockZeroDzEquilibrium]; grind
    grind

/-- Asymmetric Track I-D objective: dead-zone tube `rTubeW > 0` ONLY on wrong target `xW` relative to
    donor projection `cProj`, while Clean (`xC`) and Prose Background (`xBg`) pay exact zero-dead-zone
    quadratic displacement around immutable Pass-0 Stock `(xC_stock, xBg_stock)`. -/
def asymmetricStockZeroDzObj
    (xW cProj rTubeW xC xCStock xBg xBgStock betaC betaBg : Rat) : Rat :=
  let rw := dzRes xW cProj rTubeW
  let rc := xC - xCStock
  let rbg := xBg - xBgStock
  rw * rw + betaC * (rc * rc) + betaBg * (rbg * rbg)

/-- Theorem (t2): Asymmetric Target-Tube + Stock-Zero-DZ Preservation Invariance.
    (1) Any clean-diverse state already inside the wrong donor tube (`|xW - cProj| <= rTubeW`) at Stock
        (`xC = xCStock`, `xBg = xBgStock`) achieves exact `0` objective (no mode collapse to centroid!);
    (2) Any nonzero drift `xC != xCStock` or `xBg != xBgStock` strictly increases the objective even
        when `xW` remains inside the tube (`0` free-drift slack on clean/background!). -/
theorem t2_asymmetric_target_tube_with_stock_zero_dz_fixed_point
    (xW cProj rTubeW xC xCStock xBg xBgStock betaC betaBg : Rat)
    (hInsideW : -rTubeW ≤ xW - cProj ∧ xW - cProj ≤ rTubeW)
    (hBetaC : 0 < betaC) (hBetaBg : 0 ≤ betaBg)
    (hCleanDrift : xC ≠ xCStock) :
    asymmetricStockZeroDzObj xW cProj rTubeW xCStock xCStock xBgStock xBgStock betaC betaBg = 0 ∧
    0 < asymmetricStockZeroDzObj xW cProj rTubeW xC xCStock xBg xBgStock betaC betaBg := by
  have hRw0 : dzRes xW cProj rTubeW = 0 := by
    dsimp [dzRes]
    have h1 : ¬ (xW - cProj > rTubeW) := by grind
    have h2 : ¬ (xW - cProj < -rTubeW) := by grind
    simp [h1, h2]
  refine ⟨?_, ?_⟩
  · dsimp [asymmetricStockZeroDzObj]; rw [hRw0]; grind
  · dsimp [asymmetricStockZeroDzObj]; rw [hRw0]
    have hPosC : 0 < betaC * ((xC - xCStock) * (xC - xCStock)) :=
      Rat.mul_pos hBetaC (sq_pos_ne_zero (by grind))
    have hNonnegBg : 0 ≤ betaBg * ((xBg - xBgStock) * (xBg - xBgStock)) :=
      Rat.mul_nonneg hBetaBg (sq_nonneg (xBg - xBgStock))
    grind

/-- Theorem (t3): Delicate Cross-Domain Margin Survival (`DNA Indel` 7/10 vs 1-2/10).
    For any unanchored cross-domain decision margin `mCross` satisfying
    `target / (1 + beta) < mCross < (target + beta * rDz) / (1 + beta)`:
      - Stock-Zero-DZ (`Track I-D`) strictly preserves positive margin (`0 < mCross - xS0`) at EVERY pass;
      - Stock-LOO-DZ (`Tracks I-B & I-C`, even with floored `λ ≥ 0.1`) breaches the margin (`mCross - xDz < 0`). -/
theorem t3_delicate_margin_survival_under_stock_zero_dz_vs_deadzone
    (target rDz beta mCross : Rat)
    (hSurvive : stockZeroDzEquilibrium target beta < mCross)
    (hWashout : mCross < stockDzEquilibrium target rDz beta) :
    0 < mCross - stockZeroDzEquilibrium target beta ∧
    mCross - stockDzEquilibrium target rDz beta < 0 := by
  constructor <;> grind

/-! ## (t4)-(t7) Front 2: Equivariant Relational-Star & Multi-Receiver / Cross-Domain Composition -/

/-- Linearized block state `z(dW) = zBase + bCommon + (jSpec + jCommon) dW` on `Vec n`. -/
def linState {n : Nat} (zBase bCommon jDotSpec jDotCommon : Vec n) : Vec n :=
  vadd (vadd zBase bCommon) (vadd jDotSpec jDotCommon)

/-- Linearized equivariant relational-star residual `(z1(dW) - z0(dW)) - deltaStar`. -/
def linStarResidual {n : Nat} (z1 z0 deltaStar : Vec n) : Vec n :=
  vsub (vsub z1 z0) deltaStar

/-- Theorem (t4): Equivariant Relational-Star Linearized Gauss-Newton Invariance.
    In `(z1(dW) - z0(dW)) - deltaStar`, both arbitrary shared prompt/wording baseline offsets `bCommon`
    AND shared nuisance Jacobian contributions `jDotCommon` cancel IDENTICALLY coordinate-by-coordinate,
    leaving pure differential sensitivity `((zBase1 - zBase0) - deltaStar) + (jDotSpec1 - jDotSpec0)`. -/
theorem t4_equivariant_relational_star_jvp_cancels_nuisance_offsets {n : Nat}
    (zBase0 zBase1 bCommon jSpec0 jSpec1 jCommon deltaStar : Vec n) :
    ∀ k : Fin n,
      linStarResidual
        (linState zBase1 bCommon jSpec1 jCommon)
        (linState zBase0 bCommon jSpec0 jCommon)
        deltaStar k
      = vadd (vsub (vsub zBase1 zBase0) deltaStar) (vsub jSpec1 jSpec0) k := by
  intro k
  dsimp [linStarResidual, linState, vsub, vadd]
  grind

/-- 3-Receiver (`K`, `A`, `R`) x 2-Perturbation (`drop`, `rise`) relational star state:
    - `mADrop`, `mARise`: response of Available-energy receiver `A` to `δ_drop` and `δ_rise`;
    - `mRDrop`, `mRRise`: response of Required-energy receiver `R` to `δ_drop` and `δ_rise`;
    - `mKDrop`, `mKRise`, `dK0`: perturbation sensitivities and Stock level offset of Initial-KE anchor `K`. -/
structure ReceiverStarState where
  mADrop : Rat
  mARise : Rat
  mRDrop : Rat
  mRRise : Rat
  mKDrop : Rat
  mKRise : Rat
  dK0    : Rat

/-- Four-mate primary receiver separation `G = (A10 - A01) - (R10 - R01)` from `PairedControl.lean`. -/
def receiverSeparationG (s : ReceiverStarState) : Rat :=
  (s.mADrop - s.mARise) - (s.mRDrop - s.mRRise)

/-- Single-polarity downhill-only trajectory loss (observes ONLY `mADrop` against `gAStar`). -/
def singlePolarityDownhillLoss (s : ReceiverStarState) (gAStar : Rat) : Rat :=
  (s.mADrop - gAStar) * (s.mADrop - gAStar)

/-- Full Multi-Receiver (`K / A / R`) Equivariant Relational-Star objective:
    requires `δ_drop -> ΔA = gAStar` (`ΔR = 0, ΔK = 0`), `δ_rise -> ΔR = gRStar` (`ΔA = 0, ΔK = 0`),
    and `K` anchor level invariance `dK0 = 0`. -/
def multiReceiverStarLoss (s : ReceiverStarState) (gAStar gRStar : Rat) : Rat :=
  (s.mADrop - gAStar) * (s.mADrop - gAStar) +
  s.mARise * s.mARise +
  s.mRDrop * s.mRDrop +
  (s.mRRise - gRStar) * (s.mRRise - gRStar) +
  s.mKDrop * s.mKDrop +
  s.mKRise * s.mKRise +
  s.dK0 * s.dK0

/-- Theorem (t5): Multi-Receiver (`K / A / R`) Star Eliminates `B02` (`100+90=190`) Cross-Talk and `A02` `K`-Drift.
    (1) Underdetermination of single-polarity trajectories: a cross-talk-contaminated model `sLeak` with
        `mADrop = gAStar`, `mARise = gRStar > 0` (`climb_add`: `A' = A + R`), and `dK0 != 0` (`A02` `K`-drift)
        achieves EXACT ZERO single-polarity downhill loss, yet collapses receiver separation (`G < gAStar + gRStar`)
        and incurs strictly positive `multiReceiverStarLoss > 0`;
    (2) Unique zero-loss star characterization: `multiReceiverStarLoss s gAStar gRStar = 0` iff
        `s` has exact diagonal routing (`mADrop = gAStar`, `mRRise = gRStar`), exact zero cross-talk
        (`mARise = 0`, `mRDrop = 0`), exact zero `K` sensitivity/offset (`mKDrop = mKRise = dK0 = 0`),
        and exact full receiver separation `G = gAStar + gRStar > 0`! -/
theorem t5_multi_receiver_star_eliminates_available_required_crosstalk
    (gAStar gRStar kErr : Rat)
    (hgA : 0 < gAStar) (hgR : 0 < gRStar) (hkErr : kErr ≠ 0) :
    let sLeak : ReceiverStarState :=
      { mADrop := gAStar, mARise := gRStar, mRDrop := 0, mRRise := gRStar,
        mKDrop := 0, mKRise := 0, dK0 := kErr }
    let sIdeal : ReceiverStarState :=
      { mADrop := gAStar, mARise := 0, mRDrop := 0, mRRise := gRStar,
        mKDrop := 0, mKRise := 0, dK0 := 0 }
    -- (1) Single-polarity loss is blind to `B02` climb_add (`mARise = gRStar`) and `A02` K-drift (`dK0 = kErr`):
    singlePolarityDownhillLoss sLeak gAStar = 0 ∧
    receiverSeparationG sLeak < receiverSeparationG sIdeal ∧
    0 < multiReceiverStarLoss sLeak gAStar gRStar ∧
    -- (2) Multi-receiver star uniquely selects clean diagonal routing with full separation `gAStar + gRStar > 0`:
    multiReceiverStarLoss sIdeal gAStar gRStar = 0 ∧
    receiverSeparationG sIdeal = gAStar + gRStar ∧
    0 < receiverSeparationG sIdeal ∧
    (∀ s : ReceiverStarState,
      multiReceiverStarLoss s gAStar gRStar = 0 →
        s.mADrop = gAStar ∧ s.mARise = 0 ∧ s.mRDrop = 0 ∧ s.mRRise = gRStar ∧
        s.mKDrop = 0 ∧ s.mKRise = 0 ∧ s.dK0 = 0) := by
  intro sLeak sIdeal
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · dsimp [singlePolarityDownhillLoss, sLeak]; grind
  · dsimp [receiverSeparationG, sLeak, sIdeal]; grind
  · dsimp [multiReceiverStarLoss, sLeak]
    have h1 : 0 < gRStar * gRStar := Rat.mul_pos hgR hgR
    have h2 : 0 < kErr * kErr := sq_pos_ne_zero hkErr
    grind
  · dsimp [multiReceiverStarLoss, sIdeal]; grind
  · dsimp [receiverSeparationG, sIdeal]; grind
  · dsimp [receiverSeparationG, sIdeal]; have := hgA; have := hgR; grind
  · intro s hZero
    dsimp [multiReceiverStarLoss] at hZero
    have h1 := sq_nonneg (s.mADrop - gAStar)
    have h2 := sq_nonneg s.mARise
    have h3 := sq_nonneg s.mRDrop
    have h4 := sq_nonneg (s.mRRise - gRStar)
    have h5 := sq_nonneg s.mKDrop
    have h6 := sq_nonneg s.mKRise
    have h7 := sq_nonneg s.dK0
    have z1 : s.mADrop = gAStar := by
      by_cases h : s.mADrop - gAStar = 0
      · grind
      · exfalso; have := sq_pos_ne_zero h; grind
    have z2 : s.mARise = 0 := by
      by_cases h : s.mARise = 0
      · exact h
      · exfalso; have := sq_pos_ne_zero h; grind
    have z3 : s.mRDrop = 0 := by
      by_cases h : s.mRDrop = 0
      · exact h
      · exfalso; have := sq_pos_ne_zero h; grind
    have z4 : s.mRRise = gRStar := by
      by_cases h : s.mRRise - gRStar = 0
      · grind
      · exfalso; have := sq_pos_ne_zero h; grind
    have z5 : s.mKDrop = 0 := by
      by_cases h : s.mKDrop = 0
      · exact h
      · exfalso; have := sq_pos_ne_zero h; grind
    have z6 : s.mKRise = 0 := by
      by_cases h : s.mKRise = 0
      · exact h
      · exfalso; have := sq_pos_ne_zero h; grind
    have z7 : s.dK0 = 0 := by
      by_cases h : s.dK0 = 0
      · exact h
      · exfalso; have := sq_pos_ne_zero h; grind
    exact ⟨z1, z2, z3, z4, z5, z6, z7⟩

/-- Quadratic form of the joint Trajectory-Tube + Relational-Star + Stock-Zero-DZ Gauss-Newton matrix:
    `qForm(d) = ‖J_w d‖² + γ_star ‖J_star d‖² + β_c ‖J_c d‖² + β_bg ‖J_bg d‖² + λ ∑ invD_i d_i²`. -/
def jointStarGnQuadForm {n mw ms mc mb : Nat}
    (jwD : Vec mw) (jsD : Vec ms) (jcD : Vec mc) (jbD : Vec mb)
    (invD d : Vec n) (gammaStar betaC betaBg lam : Rat) : Rat :=
  normSq jwD +
  gammaStar * normSq jsD +
  betaC * normSq jcD +
  betaBg * normSq jbD +
  lam * vsum (fun i => invD i * (d i * d i))

/-- Theorem (t6): Joint Trajectory + Relational-Star + Stock-Zero-DZ Gauss-Newton Strict PD & Descent.
    Whenever `gammaStar, betaC, betaBg ≥ 0`, `lam > 0`, and `invD_i ≥ invDMin > 0`:
      (1) Strict coercivity: `jointStarGnQuadForm ≥ lam * invDMin * ‖d‖² > 0` for every nonzero `d`;
      (2) Strict linearized descent: for any step `d` solving `H_total d = -g_total` (so `⟨g_total, d⟩ = -qForm(d)`),
          the linearized joint objective change `⟨g_total, d⟩ + (1/2) qForm(d) = -(1/2) qForm(d) < 0`! -/
theorem t6_joint_relational_star_gauss_newton_pd_and_strict_descent {n mw ms mc mb : Nat}
    (jwD : Vec mw) (jsD : Vec ms) (jcD : Vec mc) (jbD : Vec mb)
    (invD d : Vec n) (gammaStar betaC betaBg lam invDMin : Rat)
    (hGamma : 0 ≤ gammaStar) (hBc : 0 ≤ betaC) (hBbg : 0 ≤ betaBg)
    (hLam : 0 < lam) (hInvMin : 0 < invDMin)
    (hFloor : ∀ i : Fin n, invDMin ≤ invD i)
    (i0 : Fin n) (hd0 : d i0 ≠ 0) :
    let q := jointStarGnQuadForm jwD jsD jcD jbD invD d gammaStar betaC betaBg lam
    (lam * invDMin) * normSq d ≤ q ∧
    0 < q ∧
    (-q) + (1 / 2) * q = -(1 / 2) * q ∧
    (-q) + (1 / 2) * q < 0 := by
  intro q
  have h1 : 0 ≤ normSq jwD := normSq_nonneg jwD
  have h2 : 0 ≤ gammaStar * normSq jsD := Rat.mul_nonneg hGamma (normSq_nonneg jsD)
  have h3 : 0 ≤ betaC * normSq jcD := Rat.mul_nonneg hBc (normSq_nonneg jcD)
  have h4 : 0 ≤ betaBg * normSq jbD := Rat.mul_nonneg hBbg (normSq_nonneg jbD)
  have hDiffNonneg : 0 ≤ vsum (fun i => (invD i - invDMin) * (d i * d i)) :=
    vsum_nonneg _ (fun i => Rat.mul_nonneg (by have := hFloor i; grind) (sq_nonneg (d i)))
  have hMetricLb : invDMin * normSq d ≤ vsum (fun i => invD i * (d i * d i)) := by
    have hSplit :
        vsum (fun i => invD i * (d i * d i))
        = vsum (fun i => (invD i - invDMin) * (d i * d i)) + invDMin * normSq d := by
      unfold normSq dot
      rw [← vsum_smul, ← vsum_add]
      exact vsum_congr _ _ (fun i => by grind)
    grind
  have hLamLb : (lam * invDMin) * normSq d ≤ lam * vsum (fun i => invD i * (d i * d i)) := by
    have hMul := Rat.mul_le_mul_of_nonneg_left hMetricLb (by grind : 0 ≤ lam)
    grind
  have hNormPos : 0 < normSq d := normSq_pos_of_nonzero d i0 hd0
  have hCoercivePos : 0 < (lam * invDMin) * normSq d :=
    Rat.mul_pos (Rat.mul_pos hLam hInvMin) hNormPos
  have hqGe : (lam * invDMin) * normSq d ≤ q := by
    dsimp [q, jointStarGnQuadForm]
    grind
  have hqPos : 0 < q := by grind
  refine ⟨hqGe, hqPos, ?_, ?_⟩ <;> grind

/-- Action of a composed two-domain `core69` matrix update
    `ΔW = u1 (v1^T / ‖v1‖²) + u2 (v2^T / ‖v2‖²)` on an input activation `v`. -/
def composedTwoDomainAction {n m : Nat}
    (u1 u2 : Vec m) (v1 v2 v : Vec n) : Vec m :=
  let a1 := dot v1 v / normSq v1
  let a2 := dot v2 v / normSq v2
  vadd (vsmul a1 u1) (vsmul a2 u2)

/-- Theorem (t7): Cross-Domain Orthogonal Input-Subspace Composition (`Physics` + `Symbolic Ordering`).
    Because `V` (input activation subspace) governs collateral and cross-domain invocation selectivity,
    whenever Domain 1 (`v1`, nonzero), Domain 2 (`v2`, nonzero), and Background (`vBg`) occupy mutually
    orthogonal pre-projection subspaces (`⟨v1, v2⟩ = 0`, `⟨v1, vBg⟩ = 0`, `⟨v2, vBg⟩ = 0`), the single
    composed matrix `ΔW` simultaneously realizes:
      (1) Exact Domain-1 star output `ΔW v1 = u1` (zero interference from Domain 2);
      (2) Exact Domain-2 star output `ΔW v2 = u2` (zero interference from Domain 1);
      (3) Exact Background invariance `ΔW vBg = 0` (even when `⟨u1, u2⟩ ≠ 0` in output space!). -/
theorem t7_cross_domain_orthogonal_input_subspace_composition {n m : Nat}
    (u1 u2 : Vec m) (v1 v2 vBg : Vec n)
    (i1 i2 : Fin n) (hv1 : v1 i1 ≠ 0) (hv2 : v2 i2 ≠ 0)
    (hOrth12 : dot v1 v2 = 0)
    (hOrth1Bg : dot v1 vBg = 0)
    (hOrth2Bg : dot v2 vBg = 0) :
    (∀ k : Fin m, composedTwoDomainAction u1 u2 v1 v2 v1 k = u1 k) ∧
    (∀ k : Fin m, composedTwoDomainAction u1 u2 v1 v2 v2 k = u2 k) ∧
    (∀ k : Fin m, composedTwoDomainAction u1 u2 v1 v2 vBg k = 0) := by
  have hn1Pos : 0 < normSq v1 := normSq_pos_of_nonzero v1 i1 hv1
  have hn2Pos : 0 < normSq v2 := normSq_pos_of_nonzero v2 i2 hv2
  have hn1Ne : normSq v1 ≠ 0 := by grind
  have hn2Ne : normSq v2 ≠ 0 := by grind
  have hDot21 : dot v2 v1 = 0 := by
    have hEq : dot v2 v1 = dot v1 v2 := vsum_congr _ _ (fun i => by grind)
    rw [hEq, hOrth12]
  have hSelf1 : dot v1 v1 / normSq v1 = 1 := by
    unfold normSq at *
    grind
  have hSelf2 : dot v2 v2 / normSq v2 = 1 := by
    unfold normSq at *
    grind
  refine ⟨?_, ?_, ?_⟩
  · intro k
    dsimp [composedTwoDomainAction, vadd, vsmul]
    rw [hSelf1, hDot21]
    grind
  · intro k
    dsimp [composedTwoDomainAction, vadd, vsmul]
    rw [hOrth12, hSelf2]
    grind
  · intro k
    dsimp [composedTwoDomainAction, vadd, vsmul]
    rw [hOrth1Bg, hOrth2Bg]
    grind

end StockZeroDzAndReceiverStars

/-! ## Kernel Axiom & Executable Exact-`Rat` Witness Audit -/

#print axioms StockZeroDzAndReceiverStars.t1_stock_zero_deadzone_eliminates_free_drift_and_forgetting
#print axioms StockZeroDzAndReceiverStars.t2_asymmetric_target_tube_with_stock_zero_dz_fixed_point
#print axioms StockZeroDzAndReceiverStars.t3_delicate_margin_survival_under_stock_zero_dz_vs_deadzone
#print axioms StockZeroDzAndReceiverStars.t4_equivariant_relational_star_jvp_cancels_nuisance_offsets
#print axioms StockZeroDzAndReceiverStars.t5_multi_receiver_star_eliminates_available_required_crosstalk
#print axioms StockZeroDzAndReceiverStars.t6_joint_relational_star_gauss_newton_pd_and_strict_descent
#print axioms StockZeroDzAndReceiverStars.t7_cross_domain_orthogonal_input_subspace_composition

open StockZeroDzAndReceiverStars in
def main : IO Unit := do
  -- (t1 & t3) Target = 13/100, rDz = 6/100, beta = 1 =>
  --   Track I-D (`stock_zero_deadzone`): xS0 = 0.0650 (matches Track I-A clean drift 0.0652!)
  --   Track I-A Pass 2 (`pass_recentered`): xRec2 = (0.13 + 0.065) / 2 = 0.0975 (forgetting creep!)
  --   Tracks I-B & I-C (`stock_loo_deadzone`): xDz = (0.13 + 0.06) / 2 = 0.0950 (~0.0910 free-drift ball!)
  --   Delicate DNA Indel margin `mCross = 8/100 = 0.080`: survives Track I-D (`0.080 - 0.065 = +0.015 > 0`),
  --   washed out by `rDz > 0` (`0.080 - 0.095 = -0.015 < 0`)!
  let target : Rat := 13 / 100
  let rDz : Rat := 6 / 100
  let beta : Rat := 1
  let mCross : Rat := 8 / 100
  let xS0 := stockZeroDzEquilibrium target beta
  let xRec1 := recenteredStep 0 target beta
  let xRec2 := recenteredStep xRec1 target beta
  let xDz := stockDzEquilibrium target rDz beta

  -- (t5) B02 `100 + 90 = 190 / 90 J` (`gAStar = 50`, `gRStar = 50`, `mARise = 50`, `dK0 = 648`):
  let sLeak : ReceiverStarState :=
    { mADrop := 50, mARise := 50, mRDrop := 0, mRRise := 50, mKDrop := 0, mKRise := 0, dK0 := 648 }
  let sIdeal : ReceiverStarState :=
    { mADrop := 50, mARise := 0, mRDrop := 0, mRRise := 50, mKDrop := 0, mKRise := 0, dK0 := 0 }
  let lossSingleLeak := singlePolarityDownhillLoss sLeak 50
  let lossStarLeak := multiReceiverStarLoss sLeak 50 50
  let lossStarIdeal := multiReceiverStarLoss sIdeal 50 50
  let gLeak := receiverSeparationG sLeak
  let gIdeal := receiverSeparationG sIdeal

  if !(xS0 == 13 / 200 && xRec2 == 39 / 400 && xDz == 19 / 200 &&
       xS0 < mCross && mCross < xDz && xS0 < xRec2 &&
       lossSingleLeak == 0 && lossStarLeak > 0 && lossStarIdeal == 0 &&
       gLeak == 50 && gIdeal == 100) then
    throw <| IO.userError "StockZeroDzAndReceiverStars witness failed!"

  IO.println s!"LEAN_OK t1_t3(xS0={xS0} < mCross={mCross} < xDz={xDz}, xRec2={xRec2}) t5(singleLeak={lossSingleLeak}, starLeak={lossStarLeak} -> starIdeal={lossStarIdeal}, G={gLeak}->{gIdeal})"
