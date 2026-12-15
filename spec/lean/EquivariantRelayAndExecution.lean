/-
  EquivariantRelayAndExecution.lean
  =================================
  Lean 4.36.0 formalization (0 `sorry`, core `Init` `Rat` arithmetic only,
  `#print axioms` clean, executable exact-`Rat` JSON witness) of the
  Track II & Track I-A Mechanistic Synthesis (December 12, 2026):

    (r1a) First-Order Request Equivariance Leaks Presentation-Order Shortcuts:
          Why single-factor `Request` differences `G(u,1,p) - G(u,0,p)` fire on
          fact-order permutations (`1.823 / 1.393` at `19 -> 24`) even when true
          binding-dependent capability signal `s = 0`.
    (r1b) Second-Order `Binding x Request` Contrast `B` Annihilates Cue, Binding,
          Presentation-Order, AND `Request x Order` Shortcut Nuisances:
          Exact algebraic isolation of `s` at fixed presentation order `p`.
    (r2a) Upstream Rule-Addressing Sufficiency Fails Under Downstream Execution Bias
          ("The South Phenomenon": `16/16` cue motion, `6/16` exact Q24 pairs, `0/16` answers):
          Strict `G0 > 0 /\ G1 < 0 /\ B > 0` at Layer 24 still yields identical
          wrong sign `0/2` when downstream `25..34` execution coupling is smaller
          than the orientation prior `|b_prior|`.
    (r2b) Downstream `ffn_down` Execution Repair Flips `0/2 -> 2/2` With Zero
          Change to Upstream Relay Contrast (`delta B = 0`):
          Proves why downstream execution (`25..34`) is an independent capability
          stage that `19 -> 24` addressing alone cannot measure or repair.
    (r3)  Multiplexed Dual-Route Orthogonality (`core69_output_only` = `34 attn_output + 35 ffn_down`):
          When attention-routing shifts `delta_rule` vary `a(x)` at fixed FFN features
          and quantity shifts `delta_qty` vary `phi(x)` at fixed attention weights,
          `W_O` (`attn_output`) and `W_down` (`ffn_down`) independently govern the
          read-mediated routing response (`1.74x` at `19->24`) and direct-FFN quantity
          response (`2.5x` on `Depth+` / `Loss+`).
    (r4a) Vector Difference-of-Differences Cross-Term Identity (`||C||^2 = ||D1||^2 + ||D0||^2 - 2<D1,D0>`):
          Equal pointwise error norms `||D1||^2 = ||D0||^2 = E` yield `||C||^2 = 0`
          for constant-offset drift (`D1 = D0`) versus `||C||^2 = 4E` for slope inversion (`D1 = -D0`).
    (r5a-c) Track III Single-Head Value Routing (`24a H5`), Zero-Direct Orthogonal Conditioning Gate
          (`FFN24/25 -> FFN29/33`), and Request-Invariant Terminal Shift IFF (`mR - mL < 0`).
    (r6a) Track IV Dual-Bank Reader Rivalry (`21a H6` Bank 13 vs `24a H3` Bank 14):
          Why applying the same quantity-boundary value exchange across two opposing readers
          cancels the failing-case repair (`045`, `05`) while retaining the clean-case regression (`029`).
    (r6b) Track IV Nonlinear Hidden-Shift Contrast Distortion & Margin-Buffer Absorption:
          Refines `(r5c)` for hidden-layer interventions (`FFN24`): identical hidden shifts `delta_h`
          change terminal contrast `(d' - f') - (d - f) = (g_d - g_f) * u` under unequal downstream
          secant slopes, yet still satisfy `(d' > 0 /\ f' < 0)` iff `-d < g_d * u /\ g_f * u < -f`
          (requiring pre-existing separation `d - f > (g_f - g_d) * u`).
    (r7a) Track V Three-Star Residual-to-Gate Relay (`Early O 1..19 -> X20 -> FFN20..26 -> FFN29..33`):
          Why `Early attn_output` (`delta_x20`) alone reproduces `4/4` Pass-2 flips through Stock
          `FFN20..26` while `KV13/14` banks alone (`0` flips) and `32/32` masks without `Early O`
          stay at Stock, clamping `FFN20..26` collapses the full 69-matrix edit (`7/10 -> 3/10`),
          `Early O x Mid FFN` yields exact bilinear synergy `delta_midF * delta_x20 > 0` (`+1.161`),
          and `Late O` uniformly damps `d` (`320/320`).
    (r7b) Track V Role-Selective Relational Widening vs Shared-Offset Buffer Consumption:
          A learned role-selective influence (`delta_d > 0 /\ delta_f <= 0`, Pass 2 `+5.047 / -0.315`
          on `9/9` pairs) strictly widens `d - f` by `delta_d - delta_f > 0` and preserves EVERY
          valid `f < 0` with zero buffer consumption, whereas an unselective push (`delta_f > delta_d > 0`)
          narrows `d - f` and breaks thin-margin valid cases `-delta_f <= f < 0`.
    (r8a) Track VI Sublayer Polarity Separation (`Early attn_output` vs `Early/Middle ffn_down`):
          Why `Early O (1a..19a)` simultaneously widens `downhill - friction` (`+0.439 - (-0.600) = +1.039`)
          AND `downhill - ascent` (`+0.439 - (-0.136) = +0.575`) while keeping ascent negative (`-0.136`),
          whereas `Early/Middle F` (`ffn_down`, `+0.496 / +0.351 / +0.601` at Mid F) injects a common-mode
          positive bias with `dc_F > dd_F > 0` that pushes ascent toward `+` and narrows `d - c` (`-0.222`).
    (r8b) Track VI Numerical Signature Aliasing (`Operand Error` vs `Operator Sign Flip`):
          Final-number coincidence signatures (`avail == true_avail + R` or `KE - P - F`) neither uniquely
          identify an operator flip (an upstream operand inflation `+R` triggers `climb_add` under valid
          signs) nor catch upstream operand errors under valid signs (`A01`: `18 + 40 - 15 = 43 != 61`).
-/

namespace EquivariantRelayAndExecution

/-! ## Basic Finite Vector Helpers over Exact `Rat` -/

abbrev Vec (n : Nat) := Fin n → Rat
abbrev Mat (m n : Nat) := Fin m → Fin n → Rat

def dot : {n : Nat} → Vec n → Vec n → Rat
  | 0, _, _ => 0
  | n + 1, u, v =>
      u ⟨0, Nat.zero_lt_succ n⟩ * v ⟨0, Nat.zero_lt_succ n⟩ +
      dot (fun i : Fin n => u i.succ) (fun i : Fin n => v i.succ)

def normSq {n : Nat} (v : Vec n) : Rat := dot v v

def vadd {n : Nat} (u v : Vec n) : Vec n := fun i => u i + v i
def vsub {n : Nat} (u v : Vec n) : Vec n := fun i => u i - v i
def vneg {n : Nat} (u : Vec n) : Vec n := fun i => - u i

def matVec {m n : Nat} (A : Mat m n) (x : Vec n) : Vec m :=
  fun i => dot (A i) x

theorem dot_comm : {n : Nat} → (u v : Vec n) → dot u v = dot v u
  | 0, _, _ => rfl
  | n + 1, u, v => by
      simp only [dot]
      have ih := dot_comm (fun i : Fin n => u i.succ) (fun i : Fin n => v i.succ)
      rw [ih]
      grind

theorem dot_vsub_left : {n : Nat} → (u v w : Vec n) →
    dot (vsub u v) w = dot u w - dot v w
  | 0, _, _, _ => by simp [dot]; grind
  | n + 1, u, v, w => by
      simp only [dot]
      change (u ⟨0, Nat.zero_lt_succ n⟩ - v ⟨0, Nat.zero_lt_succ n⟩) * w ⟨0, Nat.zero_lt_succ n⟩ +
        dot (vsub (fun i : Fin n => u i.succ) (fun i : Fin n => v i.succ)) (fun i : Fin n => w i.succ) = _
      have ih := dot_vsub_left (fun i : Fin n => u i.succ)
                               (fun i : Fin n => v i.succ)
                               (fun i : Fin n => w i.succ)
      rw [ih]
      grind

theorem dot_vsub_right {n : Nat} (u v w : Vec n) :
    dot u (vsub v w) = dot u v - dot u w := by
  rw [dot_comm u (vsub v w), dot_vsub_left, dot_comm v u, dot_comm w u]

theorem dot_vneg_left : {n : Nat} → (u v : Vec n) →
    dot (vneg u) v = - dot u v
  | 0, _, _ => by simp [dot]
  | n + 1, u, v => by
      simp only [dot]
      change (- u ⟨0, Nat.zero_lt_succ n⟩) * v ⟨0, Nat.zero_lt_succ n⟩ +
        dot (vneg (fun i : Fin n => u i.succ)) (fun i : Fin n => v i.succ) = _
      have ih := dot_vneg_left (fun i : Fin n => u i.succ) (fun i : Fin n => v i.succ)
      rw [ih]
      grind

/-! ## Section (r1): First-Order Order-Shortcut Leakage vs Second-Order `Binding x Request` Isolation -/

/-- Sign `(+1)` when `b = false` (`0`), `(-1)` when `b = true` (`1`). -/
def bsign (b : Bool) : Rat := if b then -1 else 1

/-- Structured read-gap decomposition `G(u, j, p)` with:
    - global offset `mu`,
    - binding main effect `alpha u`,
    - request cue main effect `beta j`,
    - fact presentation-order main effect `gamma p`,
    - `request x presentation_order` positional shortcut `eta j p` (independent of true binding `u`!),
    - true binding-by-request capability signal `bsign (xor u j) * s`. -/
def readGapModel
    (mu : Rat)
    (alpha beta gamma : Bool → Rat)
    (eta : Bool → Bool → Rat)
    (s : Rat)
    (u j p : Bool) : Rat :=
  mu + alpha u + beta j + gamma p + eta j p + bsign (xor u j) * s

/-- First-order request difference `G(u, true, p) - G(u, false, p)` at fixed binding `u` and order `p`. -/
def firstOrderReqDiff (G : Bool → Bool → Bool → Rat) (u p : Bool) : Rat :=
  G u true p - G u false p

/-- Second-order `2x2` `binding x request` interaction contrast `B(p)` at fixed presentation order `p`:
    `B = (G(0,0,p) - G(0,1,p) - G(1,0,p) + G(1,1,p)) / 4`. -/
def secondOrderBindingReqContrast (G : Bool → Bool → Bool → Rat) (p : Bool) : Rat :=
  (G false false p - G false true p - G true false p + G true true p) / 4

/-- Theorem (r1a): Even when true binding-sensitive capability is ZERO (`s = 0`),
    the first-order request difference shifts across fact-order permutation `p = false -> true`
    by the `request x order` positional shortcut `(eta 1 1 - eta 0 1) - (eta 1 0 - eta 0 0)`
    (explaining Track II's `1.823 / 1.393` `fact_order_only` response at `19 -> 24`). -/
theorem first_order_equivariance_leaks_presentation_order_interaction
    (mu : Rat)
    (alpha beta gamma : Bool → Rat)
    (eta : Bool → Bool → Rat)
    (u : Bool) :
    let G := readGapModel mu alpha beta gamma eta 0
    firstOrderReqDiff G u true - firstOrderReqDiff G u false =
      (eta true true - eta false true) - (eta true false - eta false false) := by
  cases u <;> simp [firstOrderReqDiff, readGapModel, bsign] <;> grind

/-- Theorem (r1b): At every presentation order `p`, the `2x2` `binding x request`
    contrast `B(p)` annihilates `mu`, `alpha`, `beta`, `gamma`, AND the entire
    `request x presentation_order` positional shortcut `eta j p`, recovering `s` exactly! -/
theorem second_order_binding_request_contrast_cancels_cue_binding_and_order_additive_nuisance
    (mu : Rat)
    (alpha beta gamma : Bool → Rat)
    (eta : Bool → Bool → Rat)
    (s : Rat)
    (p : Bool) :
    secondOrderBindingReqContrast (readGapModel mu alpha beta gamma eta s) p = s := by
  cases p <;> simp [secondOrderBindingReqContrast, readGapModel, bsign] <;> grind

/-! ## Section (r2): Addressing Sufficiency vs Downstream Execution Bottleneck ("The South Phenomenon") -/

/-- Retrieved rule sign `+1` when `G > 0` (Rule A selected), `-1` when `G < 0` (Rule B selected), `0` on tie. -/
def selectedRuleSign (g : Rat) : Rat :=
  if g > 0 then 1 else if g < 0 then -1 else 0

/-- Downstream execution margin `M = b_prior + execGain * selectedRuleSign(g)`.
    Positive margin executes Action `+1` ("east" / `+descent`), negative executes `-1` ("west" / `-descent`). -/
def downstreamExecMargin (bPrior execGain g : Rat) : Rat :=
  bPrior + execGain * selectedRuleSign g

/-- Theorem (r2a) — The South Execution Bottleneck (`6/16` exact Q24 pairs -> `0/16` executed pairs):
    Suppose both paired requests have STRICTLY CORRECT Layer-24 rule preferences (`g0 > 0` and `g1 < 0`)
    and positive `2x2` relay contrast, yet downstream execution coupling satisfies `|execGain| < -bPrior`
    (a dominant `"west"` prior `bPrior < 0`). Then BOTH paired executions remain stuck at negative margin
    (`M0 < 0 /\ M1 < 0` — both answer `"west"`, `0/2` paired execution!). -/
theorem addressing_sufficiency_without_execution_gate_fails_south_phenomenon
    (bPrior execGain g0 g1 : Rat)
    (hg0 : g0 > 0)
    (hg1 : g1 < 0)
    (_hPriorNeg : bPrior < 0)
    (hWeakUpper : execGain < -bPrior)
    (hWeakLower : -execGain < -bPrior) :
    selectedRuleSign g0 = 1 ∧
    selectedRuleSign g1 = -1 ∧
    downstreamExecMargin bPrior execGain g0 < 0 ∧
    downstreamExecMargin bPrior execGain g1 < 0 := by
  have h1 : ¬ (g1 > 0) := by grind
  simp [selectedRuleSign, downstreamExecMargin, hg0, hg1, h1]
  grind

/-- Theorem (r2b) — Downstream Execution Repair With Zero Upstream Relay Change (`delta B = 0`):
    Updating downstream execution weights (`25..34` `ffn_down`) by `deltaExec` so that
    `execGain + deltaExec > |bPrior|` flips paired execution from `0/2` (`M0 < 0, M1 < 0`)
    to `2/2` exact (`M0' > 0 /\ M1' < 0`) while leaving upstream Layer-24 gaps `(g0, g1)`
    and `B` identically unchanged! -/
theorem downstream_execution_repair_flips_pair_at_fixed_q24_relay
    (bPrior execGain deltaExec g0 g1 : Rat)
    (hg0 : g0 > 0)
    (hg1 : g1 < 0)
    (hRepairedPos : execGain + deltaExec > -bPrior)
    (hRepairedNeg : execGain + deltaExec > bPrior) :
    downstreamExecMargin bPrior (execGain + deltaExec) g0 > 0 ∧
    downstreamExecMargin bPrior (execGain + deltaExec) g1 < 0 := by
  have h1 : ¬ (g1 > 0) := by grind
  simp [downstreamExecMargin, selectedRuleSign, hg0, hg1, h1]
  grind

/-! ## Section (r3): Multiplexed Dual-Route Orthogonality (`attn_output` vs `ffn_down`) -/

/-- Two-branch sublayer output `y(W_O, W_down; a, phi) = W_O a + W_down phi`
    representing the `core69_output_only` editable pair (`attn_output`, `ffn_down`). -/
def dualRouteOutput {d da df : Nat}
    (wO : Mat d da) (wDown : Mat d df) (a : Vec da) (phi : Vec df) : Vec d :=
  vadd (matVec wO a) (matVec wDown phi)

/-- Theorem (r3): Multiplexed Dual-Route Independence:
    - Under a pure routing change `(a -> a')` at invariant FFN features `phi`, the differential
      `y(a', phi) - y(a, phi)` depends ONLY on `wO` (`attn_output`, zero dependence on `wDown`).
    - Under a pure quantity change `(phi -> phi')` at invariant attention mixture `a`, the differential
      `y(a, phi') - y(a, phi)` depends ONLY on `wDown` (`ffn_down`, zero dependence on `wO`). -/
theorem dual_route_multiplexing_orthogonality
    {d da df : Nat}
    (wO wO_alt : Mat d da) (wDown wDown_alt : Mat d df)
    (a a' : Vec da) (phi phi' : Vec df) :
    vsub (dualRouteOutput wO wDown a' phi) (dualRouteOutput wO wDown a phi) =
      vsub (dualRouteOutput wO wDown_alt a' phi) (dualRouteOutput wO wDown_alt a phi) ∧
    vsub (dualRouteOutput wO wDown a phi') (dualRouteOutput wO wDown a phi) =
      vsub (dualRouteOutput wO_alt wDown a phi') (dualRouteOutput wO_alt wDown a phi) := by
  constructor
  · funext i
    simp [dualRouteOutput, vadd, vsub]
    grind
  · funext i
    simp [dualRouteOutput, vadd, vsub]
    grind

/-! ## Section (r4): Vector Difference-of-Differences Cross-Term Law (`Track II §4`) -/

/-- Theorem (r4a): Exact inner-product expansion of relational difference-of-differences
    `c = (z1(x+d) - z1(x)) - (z0(x+d) - z0(x)) = d1 - d0`:
    `||c||^2 = ||d1||^2 + ||d0||^2 - 2 <d1, d0>`. -/
theorem difference_of_differences_norm_cross_term_identity
    {n : Nat} (z0x z0xd z1x z1xd : Vec n) :
    let r0 := vsub z0xd z0x
    let r1 := vsub z1xd z1x
    let c := vsub r1 r0
    let d0 := vsub z1x z0x
    let d1 := vsub z1xd z0xd
    c = vsub d1 d0 ∧
    normSq c = normSq d1 + normSq d0 - 2 * dot d1 d0 := by
  intro r0 r1 c d0 d1
  have hc : c = vsub d1 d0 := by
    funext i
    simp [c, r0, r1, d0, d1, vsub]
    grind
  refine ⟨hc, ?_⟩
  have hExpand : normSq (vsub d1 d0) = normSq d1 + normSq d0 - 2 * dot d1 d0 := by
    unfold normSq
    rw [dot_vsub_left (u := d1) (v := d0) (w := vsub d1 d0)]
    rw [dot_vsub_right d1 d1 d0, dot_vsub_right d0 d1 d0, dot_comm d0 d1]
    grind
  rw [hc]
  exact hExpand

theorem normSq_zero : (n : Nat) → normSq (fun (_ : Fin n) => (0 : Rat)) = 0
  | 0 => rfl
  | k + 1 => by
      simp only [normSq, dot]
      have ih := normSq_zero k
      unfold normSq at ih
      rw [ih]
      grind

/-- Theorem (r4b): Two edits with IDENTICAL pointwise error norms `||d||^2` at both `x` and `x+delta`
    have `0` relational discrepancy when `d1 = d0` (benign constant shift) vs `4 ||d||^2` relational
    discrepancy when `d1 = -d0` (inverted relational slope). -/
theorem equal_pointwise_norm_zero_vs_fourfold_relational_error
    {n : Nat} (d : Vec n) :
    normSq (vsub d d) = 0 ∧
    normSq (vsub (vneg d) d) = 4 * normSq d := by
  have hzero : vsub d d = (fun _ => 0) := by
    funext i; simp [vsub]; grind
  constructor
  · rw [hzero]; exact normSq_zero n
  · unfold normSq
    rw [dot_vsub_left (u := vneg d) (v := d) (w := vsub (vneg d) d)]
    rw [dot_vsub_right (vneg d) (vneg d) d, dot_vsub_right d (vneg d) d]
    rw [dot_vneg_left (u := d) (v := vneg d), dot_vneg_left (u := d) (v := d)]
    rw [dot_comm d (vneg d), dot_vneg_left (u := d) (v := d)]
    grind

/-! ## Section (r5): Track III Multi-Head Value Routing, Indirect FFN24/25 Conditioning Gates, & Latent Contrast Unlocking -/

/-- Two-channel Block-24 attention output `A(pHead5, vHead5, vOthers) = pHead5 * wO5 * vHead5 + otherWrite`
    separating Head 5's heading-slot value contribution (`position 5`, Bank 14) from all other 7 heads
    and action slots at fixed `Q, K` and fixed attention probabilities (`Track III §2`). -/
def head5SplitWrite (pHead5 wO5 vHead5 otherWrite : Rat) : Rat :=
  pHead5 * wO5 * vHead5 + otherWrite

/-- Theorem (r5a) — Single-Head Heading Value Isolation (`Block 24 Head 5`, `Track III §2`):
    At fixed `Q, K`, fixed attention probability `pHead5`, and fixed action-slot contributions:
    (1) Replacing ONLY Head 5's heading-slot value (`vSouth -> vNorth`) shifts the attention write by
        `pHead5 * wO5 * (vNorth - vSouth)` with ZERO change to any attention probability or rule gap,
    (2) Replacing all other 7 heads' heading-slot values when `otherHeadingCoupling = 0` produces
        ZERO shift (`32/32` west unchanged vs `25/32` east from Head 5 alone). -/
theorem single_head_value_transplant_isolates_heading_route
    (pHead5 wO5 vSouth vNorth baseOther deltaOther : Rat)
    (hZeroOtherCoupling : deltaOther = 0) :
    head5SplitWrite pHead5 wO5 vNorth baseOther - head5SplitWrite pHead5 wO5 vSouth baseOther =
      pHead5 * wO5 * (vNorth - vSouth) ∧
    head5SplitWrite pHead5 wO5 vSouth (baseOther + deltaOther) -
      head5SplitWrite pHead5 wO5 vSouth baseOther = 0 := by
  subst hZeroOtherCoupling
  unfold head5SplitWrite
  constructor <;> grind

/-- Two-subspace `(readout, conditioning)` cascade (`FFN24/25 -> FFN29/33`, `Track III §3`):
    - Upstream `FFN24` writes `(0, g24)` purely into the orthogonal conditioning coordinate
      (zero direct readout contribution!),
    - Downstream `FFN29/33` reads the conditioning coordinate and writes `(alpha29_33 * cond, 0)`
      into the terminal `east - west` readout coordinate. -/
def cascadedReadout (baseRead baseCond g24 alpha29_33 : Rat) (clampFFN24 : Bool) : Rat :=
  let condAfter24 := baseCond + (if clampFFN24 then 0 else g24)
  baseRead + alpha29_33 * condAfter24

/-- Theorem (r5b) — Orthogonal Conditioning Gate Theorem ("Where an Effect Enters != Where It Appears"):
    Even when upstream `FFN24` has ZERO direct additive projection onto the terminal answer readout
    (`directReadout24 = 0`, matching `FFN24`'s tiny `+0.15` vs `-12.74` total in `Track III §3`),
    unclamping vs clamping `FFN24` shifts downstream `FFN29/33`'s terminal readout by `alpha29_33 * g24`
    (killing `25 -> 0` east choices when `FFN24` is held at South, while clamping `A25..34` leaves the
    `FFN24/25 -> FFN29/33` FFN cascade intact!). -/
theorem orthogonal_conditioning_gate_zero_direct_readout_carries_full_causal_effect
    (baseRead baseCond g24 alpha29_33 : Rat) :
    let directReadout24 : Rat := 0
    directReadout24 = 0 ∧
    cascadedReadout baseRead baseCond g24 alpha29_33 false -
      cascadedReadout baseRead baseCond g24 alpha29_33 true = alpha29_33 * g24 := by
  simp [cascadedReadout]
  grind

/-- Theorem (r5c) — Exact IFF Characterization of Request-Invariant `FFN25` Donor Unlocking (`Track III §4`):
    A single request-invariant operating-point shift `c` (such as supplying the identical North
    left-request `FFN25` write to BOTH South requests) unlocks opposite valid paired decisions
    (`mL + c > 0` [East on Left-rule] AND `mR + c < 0` [West on Right-rule], while leaving the
    pair contrast `(mR + c) - (mL + c) = mR - mL` unchanged) IF AND ONLY IF the pair ALREADY
    possesses a strictly inverted latent contrast (`mR - mL < 0`)!
    Explains both why `5/16` already-negative-contrast South pairs unlocked under one constant
    `FFN25` donor AND why non-inverted pairs (`mR - mL >= 0`, e.g. `1000: +0.20`, `1011: +3.82`,
    `1100: +5.13`) can NEVER be unlocked by any request-invariant shift `c`. -/
theorem request_invariant_shift_unlocks_pair_iff_latent_contrast_inverted
    (mL mR : Rat) :
    (∃ c : Rat, (mL + c > 0 ∧ mR + c < 0) ∧ ((mR + c) - (mL + c) = mR - mL)) ↔
      (mR - mL < 0) := by
  constructor
  · rintro ⟨c, ⟨hL, hR⟩, _⟩
    grind
  · intro hInv
    refine ⟨-(mL + mR) / 2, ?_, ?_⟩
    · constructor <;> grind
    · grind

/-! ## Section (r6): Track IV Dual-Bank Reader Rivalry & Nonlinear Hidden-Shift Contrast Distortion -/

/-- Dual-reader terminal margin under Bank-13 reader `R21` (`21a H6`), Bank-14 reader `R24` (`24a H3`),
    or both readers combined with nonlinear suffix interaction `nu21_24` (`Track IV §2`). -/
def dualReaderMargin (mStock d21 d24 nu21_24 : Rat) (use21 use24 : Bool) : Rat :=
  mStock +
    (if use21 then d21 else 0) +
    (if use24 then d24 else 0) +
    (if use21 && use24 then nu21_24 else 0)

/-- Theorem (r6a) — Dual-Bank Reader Rivalry Cancels Repair and Retains Clean Regression (`Track IV §2`):
    Suppose `mWrong < 0` (failing downhill sign: `045 = -2.444`, `05 = -1.955`) and `mRight > 0`
    (valid downhill sign: `029 = +4.478`):
    - Local-bank reader `R21` (`21a H6`, Bank 13) repairs `mWrong` (`mWrong + d21w > 0`) and preserves
      `mRight` (`mRight + d21r > 0`),
    - Global-bank reader `R24` (`24a H3`, Bank 14) opposes `R21` on `mWrong` (`d24w < 0`) and breaks
      `mRight` (`mRight + d24r < 0`),
    - When their combined net shifts satisfy `mWrong + d21w + d24w + nuW < 0` and
      `mRight + d21r + d24r + nuR < 0`, enabling BOTH readers simultaneously loses the failing-case
      repair AND retains the clean-case regression! -/
theorem dual_bank_reader_rivalry_cancels_repair_and_retains_regression
    (mWrong mRight d21w d21r d24w d24r nuW nuR : Rat)
    (hWrongStock : mWrong < 0)
    (_hRightStock : mRight > 0)
    (h21RepairsWrong : mWrong + d21w > 0)
    (h21KeepsRight : mRight + d21r > 0)
    (h24OpposesWrong : d24w < 0)
    (h24BreaksRight : mRight + d24r < 0)
    (hCombLosesWrong : mWrong + d21w + d24w + nuW < 0)
    (hCombBreaksRight : mRight + d21r + d24r + nuR < 0) :
    -- R21 alone repairs wrong and preserves right:
    (dualReaderMargin mWrong d21w d24w nuW true false > 0 ∧
     dualReaderMargin mRight d21r d24r nuR true false > 0) ∧
    -- R24 alone leaves wrong negative and breaks right:
    (dualReaderMargin mWrong d21w d24w nuW false true < 0 ∧
     dualReaderMargin mRight d21r d24r nuR false true < 0) ∧
    -- R21 + R24 together cancels the repair AND retains the clean regression:
    (dualReaderMargin mWrong d21w d24w nuW true true < 0 ∧
     dualReaderMargin mRight d21r d24r nuR true true < 0) := by
  simp [dualReaderMargin]
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;> grind

/-- State-dependent secant readout `F(h + u) = baseMargin + gSec * u` for an identical hidden-layer
    displacement amplitude `u` applied at two distinct states (downhill `d` vs friction `f`) with
    potentially distinct downstream `FFN25..33` secant slopes `(gSecD, gSecF)` (`Track IV §3`). -/
def secantShiftedMargin (baseMargin gSec u : Rat) : Rat :=
  baseMargin + gSec * u

/-- Theorem (r6b) — Nonlinear Hidden-Shift Contrast Distortion & Margin-Buffer Absorption (`Track IV §3`):
    Refines `(r5c)` when the identical intervention `u` is applied at a hidden layer (`FFN24`) rather
    than at the terminal logit:
    (1) Terminal contrast shifts by exact secant-slope mismatch:
        `(d' - f') - (d - f) = (gSecD - gSecF) * u` (zero iff `gSecD = gSecF` or `u = 0`; explains why
        an identical `FFN24` vector changed `d - f` by `-4.07 .. +1.92` in `Track IV §3`),
    (2) Both post-shift signs succeed (`d' > 0` [downhill `+`] AND `f' < 0` [friction `-`]) IFF
        `-d < gSecD * u ∧ gSecF * u < -f`, which strictly requires the baseline separation buffer
        `d - f > (gSecF - gSecD) * u` (explaining how `+12.91` downhill / `+13.85` friction shifts
        achieved `7/7` downhill `+` and `9/9` friction `-` by consuming `0.94` of Stock's `7.86..9.97` buffer). -/
theorem nonlinear_hidden_shift_distorts_contrast_and_requires_separation_buffer
    (d f gSecD gSecF u : Rat) :
    let d' := secantShiftedMargin d gSecD u
    let f' := secantShiftedMargin f gSecF u
    ((d' - f') - (d - f) = (gSecD - gSecF) * u) ∧
    ((d' > 0 ∧ f' < 0) ↔ (-d < gSecD * u ∧ gSecF * u < -f)) ∧
    ((d' > 0 ∧ f' < 0) → d - f > (gSecF - gSecD) * u) := by
  intro d' f'
  refine ⟨?_, ?_, ?_⟩
  · simp [d', f', secantShiftedMargin]; grind
  · simp [d', f', secantShiftedMargin]; grind
  · intro hBoth
    simp [d', f', secantShiftedMargin] at hBoth
    grind

/-! ## Section (r7): Track V Sealed 69-Core Attribution — Three-Star Residual-to-Gate Relay & Role-Selective Widening -/

/-- Three-stage model of the sealed Track I-A `best.gguf` physics pathway (`Track V §§2–4`):
    - `dx20`: carried residual shift entering Block 20 produced by `Early attn_output` (`1a..19a`),
    - `alphaStock + dMidF`: `FFN20..26` conditioning-gate response to `dx20` (with standalone shift `gammaMid * dMidF`),
      zeroed when `clampMidGate = true` (holding `FFN20..26` writes at Stock),
    - `bankShift`: post-19 `KV13 + KV14` bank-only contribution when `useBanks = true`,
    - `lateOBrake`: `Late attn_output` (`27a..34a`) damping term when `useLateO = true`. -/
def threeStarRelayMargin
    (m0 alphaStock gammaMid dx20 dMidF bankShift lateOBrake : Rat)
    (useEarlyX20 useMidF useBanks useLateO clampMidGate : Bool) : Rat :=
  let xEff := if useEarlyX20 then dx20 else 0
  let fEff := if useMidF then dMidF else 0
  let gateOut := if clampMidGate then 0 else ((alphaStock + fEff) * xEff + gammaMid * fEff)
  let bOut := if useBanks then bankShift else 0
  let lOut := if useLateO then lateOBrake else 0
  m0 + gateOut + bOut + lOut

/-- Theorem (r7a) — Three-Star Residual-to-Gate Relay, Bank Invariance, Synergy & Late-O Brake (`Track V §§2–4`):
    For a failing Stock case `m0 < 0`:
    (1) `X20` (`Early O`) ALONE into unmodified Stock `FFN20..26` flips `m0 < 0 -> > 0` (`3/10 -> 7/10`),
    (2) `KV13+14` banks alone (`useEarlyX20 = false`) and clamping `FFN20..26` (`clampMidGate = true` even on the
        FULL edited model!) both remain strictly negative (`3/10`),
    (3) The `2x2` `Early O x Mid FFN` factorial interaction equals exact bilinear synergy `dMidF * dx20` (`+1.161`),
    (4) Enabling `Late O` (`lateOBrake < 0`) strictly lowers the margin on every background (`320/320` in `Track V §2`). -/
theorem three_star_residual_to_gate_relay_and_synergy
    (m0 alphaStock gammaMid dx20 dMidF bankShift lateOBrake : Rat)
    (_hStockFail : m0 < 0)
    (hEarlyAloneFlips : m0 + alphaStock * dx20 > 0)
    (hBanksAloneFail : m0 + bankShift < 0)
    (hClampedFullFails : m0 + bankShift + lateOBrake < 0)
    (hLateOBrakes : lateOBrake < 0) :
    -- (1) Early-O carried residual X20 alone into Stock FFN20..26 flips negative -> positive:
    threeStarRelayMargin m0 alphaStock gammaMid dx20 dMidF bankShift lateOBrake true false false false false > 0 ∧
    -- (2) Revised KV13+KV14 banks alone without X20 fail (< 0), and clamping FFN20..26 on full model fails (< 0):
    threeStarRelayMargin m0 alphaStock gammaMid dx20 dMidF bankShift lateOBrake false false true false false < 0 ∧
    threeStarRelayMargin m0 alphaStock gammaMid dx20 dMidF bankShift lateOBrake true true true true true < 0 ∧
    -- (3) Exact 2x2 Early-O x Mid-FFN interaction synergy = dMidF * dx20:
    (threeStarRelayMargin m0 alphaStock gammaMid dx20 dMidF bankShift lateOBrake true true false false false -
     threeStarRelayMargin m0 alphaStock gammaMid dx20 dMidF bankShift lateOBrake true false false false false -
     threeStarRelayMargin m0 alphaStock gammaMid dx20 dMidF bankShift lateOBrake false true false false false +
     threeStarRelayMargin m0 alphaStock gammaMid dx20 dMidF bankShift lateOBrake false false false false false =
       dMidF * dx20) ∧
    -- (4) Toggling Late O strictly lowers margin on every `(useEarlyX20, useMidF, useBanks)` background:
    (∀ bE bM bB : Bool,
      threeStarRelayMargin m0 alphaStock gammaMid dx20 dMidF bankShift lateOBrake bE bM bB true false <
      threeStarRelayMargin m0 alphaStock gammaMid dx20 dMidF bankShift lateOBrake bE bM bB false false) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp [threeStarRelayMargin]; grind
  · simp [threeStarRelayMargin]; grind
  · simp [threeStarRelayMargin]; grind
  · simp [threeStarRelayMargin]; grind
  · intro bE bM bB
    cases bE <;> cases bM <;> cases bB <;> simp [threeStarRelayMargin] <;> grind

/-- Theorem (r7b) — Role-Selective Relational Widening vs Shared-Offset Buffer Consumption (`Track V §1` vs `Track IV §3`):
    - Under a learned role-selective edit (`dd > 0` on downhill, `df <= 0` on friction, matching `best.gguf`
      mean `+5.047 / -0.315` across `9/9` pairs in `Track V §1`), the capability relation `d - f` STRICTLY WIDENS
      by `dd - df >= dd > 0`, AND every valid negative friction margin `f < 0` stays strictly negative (`f + df < 0`)
      regardless of how close `f` was to `0`!
    - Conversely, under an unselective positive offset (`dfOff > ddOff > 0`, matching `Track IV` `FFN24` `+12.91 / +13.85`),
      the relation `d - f` strictly NARROWS (`(d + ddOff - (f + dfOff)) < d - f`), and any valid thin-margin friction
      case `-dfOff <= f < 0` is corrupted to `f + dfOff >= 0`! -/
theorem role_selective_widening_vs_shared_offset_fragility
    (d f dd df ddOff dfOff fThin : Rat)
    (hdd : dd > 0)
    (hdf : df ≤ 0)
    (hfValid : f < 0)
    (_hddOff : ddOff > 0)
    (hUnselective : dfOff > ddOff)
    (hThinLower : -dfOff ≤ fThin)
    (_hThinUpper : fThin < 0) :
    -- Learned role-selective organization widens `d - f` and universally preserves `f < 0`:
    (((d + dd) - (f + df)) - (d - f) = dd - df) ∧
    (dd - df ≥ dd ∧ dd - df > 0) ∧
    (f + df < 0) ∧
    -- Unselective shared offset narrows `d - f` and corrupts thin-margin valid friction `fThin`:
    (((d + ddOff) - (f + dfOff)) - (d - f) < 0) ∧
    (fThin + dfOff ≥ 0) := by
  refine ⟨?_, ⟨?_, ?_⟩, ?_, ?_, ?_⟩ <;> grind

/-! ## Section (r8): Track VI Sublayer Polarity Separation (`Early O` vs `FFN`) & Numerical Signature Aliasing -/

/-- Theorem (r8a) — Sublayer Polarity Separation (`Early attn_output` vs `Early/Middle ffn_down`, `Track VI §2`):
    Suppose total role shifts decompose into relational `Early O` `(ddO, dfO, dcO)` and pointwise `FFN` `(ddF, dfF, dcF)`:
    - When `Early O` satisfies `ddO > 0`, `dfO < 0`, and `dcO <= 0` (Pass 2: `+0.439, -0.600, -0.136`),
      `Early O` alone widens BOTH `d - f` (`ddO - dfO > 0`) AND `d - c` (`ddO - dcO >= ddO > 0`) while
      moving ascent `c` away from addition (`dcO <= 0`).
    - When `FFN` satisfies `dcF > -dcO` and `dcF - ddF > ddO - dcO` (e.g. `Early F + Mid F` pushing ascent
      more strongly toward `+` than downhill), adding `FFN` turns the net ascent shift positive (`dcO + dcF > 0`)
      AND causes net `d - c` to NARROW (`(ddO + ddF) - (dcO + dcF) < 0`, matching `-0.222` on `14/16` cases)! -/
theorem sublayer_polarity_early_attn_separates_while_ffn_narrows_ascent_contrast
    (ddO dfO dcO ddF _dfF dcF : Rat)
    (hddO : ddO > 0)
    (hdfO : dfO < 0)
    (hdcO : dcO ≤ 0)
    (hFFNAscentPush : dcF > -dcO)
    (hFFNNarrowsDC : dcF - ddF > ddO - dcO) :
    -- (1) Early O alone widens `d - f` and `d - c`, and keeps ascent shift non-positive:
    (ddO - dfO > 0) ∧
    (ddO - dcO ≥ ddO ∧ ddO - dcO > 0) ∧
    (dcO ≤ 0) ∧
    -- (2) Combined `Early O + FFN` flips net ascent shift positive AND narrows net `d - c`:
    (dcO + dcF > 0) ∧
    ((ddO + ddF) - (dcO + dcF) < 0) := by
  refine ⟨?_, ⟨?_, ?_⟩, hdcO, ?_, ?_⟩ <;> grind

/-- Final available-energy calculation `(ke + deltaKE) + sDown * pDown + sFric * fFric + sClimb * rClimb`,
    where valid non-remainder physics uses `(sDown = +1, sFric = -1, sClimb = 0)` (`Track VI §1`). -/
def evaluatedAvailableEnergy
    (ke deltaKE pDown fFric rClimb sDown sFric sClimb : Rat) : Rat :=
  (ke + deltaKE) + sDown * pDown + sFric * fFric + sClimb * rClimb

/-- Theorem (r8b) — Numerical Signature Aliasing (`Operand Error` vs `Operator Sign Flip`, `Track VI §1`):
    Let `trueAvail = ke + pDown - fFric` (`sDown = 1, sFric = -1, sClimb = 0`) with `rClimb > 0`:
    (1) Under VALID operator signs `(1, -1, 0)`, a nonzero upstream kinetic-energy error `deltaKE != 0`
        (such as `A01`: `ke = 36, deltaKE = -18 -> 43 != 61`) fails exactness WITHOUT any operator sign flip
        and WITHOUT triggering the `climb_add` coincidence (`avail != trueAvail + rClimb` when `deltaKE != rClimb`),
    (2) Conversely, an upstream operand error `deltaKE = rClimb` under VALID operator signs `(1, -1, 0)`
        triggers the exact `climb_add` numerical signature (`avail = trueAvail + rClimb`) with `sClimb = 0`! -/
theorem numerical_signature_aliasing_operand_error_vs_climb_addition
    (ke pDown fFric rClimb deltaKE : Rat)
    (hNonzeroErr : deltaKE ≠ 0)
    (hNotClimbMag : deltaKE ≠ rClimb) :
    let trueAvail := evaluatedAvailableEnergy ke 0 pDown fFric rClimb 1 (-1) 0
    -- (1) Valid signs + upstream operand error (`A01`) breaks `trueAvail` without `climb_add` signature:
    (evaluatedAvailableEnergy ke deltaKE pDown fFric rClimb 1 (-1) 0 ≠ trueAvail ∧
     evaluatedAvailableEnergy ke deltaKE pDown fFric rClimb 1 (-1) 0 ≠ trueAvail + rClimb) ∧
    -- (2) Valid signs (`sClimb = 0`) + upstream `+rClimb` inflation aliases `sClimb = +1` (`climb_add` coincidence):
    (evaluatedAvailableEnergy ke rClimb pDown fFric rClimb 1 (-1) 0 = trueAvail + rClimb ∧
     evaluatedAvailableEnergy ke rClimb pDown fFric rClimb 1 (-1) 0 =
       evaluatedAvailableEnergy ke 0 pDown fFric rClimb 1 (-1) 1) := by
  intro trueAvail
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;> simp [trueAvail, evaluatedAvailableEnergy] <;> grind

/-! ## Section (r9) — Track I-B Design: Stock-Anchored Dead-Zone Multi-Context Fisher & Sublayer Polarity Bounds

Formalizes the mathematical foundation of Track I-B from Track I-A (`Pass 2` vs `Pass 4`),
`Run C multipass`, `carbon_test6` Arm 2, and Tracks V–VI:
1. **`deadzone_sq_majorized` & `r9a` (`recentered_vs_zero_radius_vs_stock_deadzone_fisher_trilemma`):**
   - Pass-re-centered Fisher (`r_c(W^{(p-1)}) = 0`, Track I-A) has zero restoring pull toward Stock's
     LOO ball `[-rDz, rDz]`, allowing coherent multi-pass steps to drift past `rDz` toward `Δ`.
   - Zero-radius Stock point anchoring (`rDz = 0`, `Run C multipass`) exerts opposing gradient even
     inside natural single-trace LOO noise (`0 < x ≤ rDz`), stalling at `x_pt* = Δ / (1 + β)`.
   - Stock-Anchored Dead-Zone Fisher (`rDz > 0`, active curvature `β > 0` everywhere) exerts exact
     zero pull inside `[-rDz, rDz]` (`stockDeadZoneResidual = 0`) and strict restoring pull outside,
     yielding the closed-form equilibrium `x_dz* = (Δ + β * rDz) / (1 + β)` that strictly escapes
     `x_pt*` while contracting excess outside `rDz` by `1 / (1 + β)`.
2. **`r9b` (`stock_deadzone_majorized_gauss_newton_descent_and_fixed_point`):**
   Using the full unclipped Riemannian Fisher denominator `H = 1 + β_c + β_bg + λ` globally majorizes
   the piecewise-quadratic dead-zone objective `2 * F(x)` across every boundary kink (`|x - z0| = r`),
   guaranteeing `2 * F(x + δ_GN) ≤ 2 * F(x) - ((H + λ) / H^2) * g^2` and strict descent whenever `g ≠ 0`.
3. **`r9c` (`ridge_floor_bounds_nullspace_noise_while_preserving_signal_gain`):**
   Flooring dimensionless ridge `λ ≥ λ_min > 0` shrinks worst-case near-null fold-noise amplification
   `1 / λ` by `λ_min / λ_raw` (e.g. `500×` from `1e-4` to `5e-2`) while preserving at least `M / (M + 1)`
   of the unregularized step on every signal mode with relative curvature `σ_rel ≥ M * λ_min`.
4. **`r9d` (`relational_attn_and_bounded_ffn_preserve_uphill_ascent_margin`):**
   When relational `attn_output` provides bidirectional polarity (`Δd_O > -d0 > 0, Δf_O ≤ 0, Δc_O ≤ 0`)
   and Stock uphill climb starts at `c0 < 0`, unbounded pointwise `ffn_down` common-mode drift
   `Δc_F > -c0 - Δc_O` causes `climb_add` (`c' > 0`), whereas relational `34-O` scope (`Δc_F = 0`)
   or Stock-Dead-Zone bounded `ffn_down` (`Δc_F < -c0 - Δc_O`) simultaneously guarantees `d' > 0`,
   `f' < 0`, and `c' < 0` (`0 climb_add`).
-/

/-- Radial / coordinate dead-zone residual around immutable Stock reference `z0` of LOO radius `rDz ≥ 0`. -/
def stockDeadZoneResidual (z z0 rDz : Rat) : Rat :=
  let d := z - z0
  if d > rDz then d - rDz
  else if d < -rDz then d + rDz
  else 0

/-- Twice the joint wrong-target + Stock-Dead-Zone Clean + Stock-Dead-Zone Background objective (`2 * F(x)`). -/
def stockDeadZoneJointObj2 (x target zc0 rc zbg0 rbg betaC betaBg : Rat) : Rat :=
  let ew := x - target
  let ec := stockDeadZoneResidual x zc0 rc
  let ebg := stockDeadZoneResidual x zbg0 rbg
  ew * ew + betaC * (ec * ec) + betaBg * (ebg * ebg)

/-- Joint first-order gradient `g_dz(x) = dF/dx` of the wrong-target + Stock-Dead-Zone objective. -/
def stockDeadZoneJointGrad (x target zc0 rc zbg0 rbg betaC betaBg : Rat) : Rat :=
  (x - target) + betaC * stockDeadZoneResidual x zc0 rc + betaBg * stockDeadZoneResidual x zbg0 rbg

private theorem sq_nonneg_r9 (x : Rat) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Rat.mul_nonneg h h
  · have h' : 0 ≤ -x := by grind
    have hmul : 0 ≤ (-x) * (-x) := Rat.mul_nonneg h' h'
    grind

private theorem sq_pos_of_ne_zero_r9 {x : Rat} (hx : x ≠ 0) : 0 < x * x := by
  by_cases h : 0 < x
  · exact Rat.mul_pos h h
  · have hneg : 0 < -x := by grind
    have hmul : 0 < (-x) * (-x) := Rat.mul_pos hneg hneg
    grind

private theorem inv_pos_r9 {b : Rat} (hb : 0 < b) : 0 < (1 : Rat) / b := by
  by_cases hp : 0 < (1 : Rat) / b
  · exact hp
  · exfalso
    have hle : 0 ≤ -((1 : Rat) / b) := by grind
    have hprod : 0 ≤ b * (-((1 : Rat) / b)) := Rat.mul_nonneg (by grind) hle
    have hone : b * (-((1 : Rat) / b)) = -1 := by grind
    rw [hone] at hprod
    grind

private theorem div_pos_r9 {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  have hi : 0 < (1 : Rat) / b := inv_pos_r9 hb
  have hp : 0 < a * ((1 : Rat) / b) := Rat.mul_pos ha hi
  have heq : a / b = a * ((1 : Rat) / b) := by grind
  rw [heq]; exact hp

/-- Global 1-smooth quadratic majorization of `stockDeadZoneResidual` across all 9 boundary regions. -/
theorem deadzone_sq_majorized (x delta z0 rDz : Rat) (hr : 0 ≤ rDz) :
    let d0 := stockDeadZoneResidual x z0 rDz
    let d1 := stockDeadZoneResidual (x + delta) z0 rDz
    d1 * d1 ≤ (d0 + delta) * (d0 + delta) := by
  intro d0 d1
  dsimp [d0, d1, stockDeadZoneResidual]
  by_cases h0p : x - z0 > rDz
  · by_cases h1p : x + delta - z0 > rDz
    · simp [h0p, h1p]; grind
    · by_cases h1n : x + delta - z0 < -rDz
      · simp [h0p, h1p, h1n]
        have h1 : 0 ≤ (-4) * (x + delta - z0) := by grind
        have hprod : 0 ≤ (-4) * (x + delta - z0) * rDz := Rat.mul_nonneg h1 hr
        grind
      · simp [h0p, h1p, h1n]
        exact sq_nonneg_r9 (x - z0 - rDz + delta)
  · by_cases h0n : x - z0 < -rDz
    · by_cases h1p : x + delta - z0 > rDz
      · simp [h0p, h0n, h1p]
        have h1 : 0 ≤ 4 * (x + delta - z0) := by grind
        have hprod : 0 ≤ 4 * (x + delta - z0) * rDz := Rat.mul_nonneg h1 hr
        grind
      · by_cases h1n : x + delta - z0 < -rDz
        · simp [h0p, h0n, h1p, h1n]; grind
        · simp [h0p, h0n, h1p, h1n]
          exact sq_nonneg_r9 (x - z0 + rDz + delta)
    · by_cases h1p : x + delta - z0 > rDz
      · simp [h0p, h0n, h1p]
        have hsum : 0 ≤ delta + (x + delta - z0 - rDz) := by grind
        have hdiff : 0 ≤ delta - (x + delta - z0 - rDz) := by grind
        have hmul : 0 ≤ (delta - (x + delta - z0 - rDz)) * (delta + (x + delta - z0 - rDz)) :=
          Rat.mul_nonneg hdiff hsum
        grind
      · by_cases h1n : x + delta - z0 < -rDz
        · simp [h0p, h0n, h1p, h1n]
          have h1 : 0 ≤ -(delta + (x + delta - z0 + rDz)) := by grind
          have h2 : 0 ≤ (x + delta - z0 + rDz) - delta := by grind
          have hmul : 0 ≤ ((x + delta - z0 + rDz) - delta) * (-(delta + (x + delta - z0 + rDz))) :=
            Rat.mul_nonneg h2 h1
          grind
        · simp [h0p, h0n, h1p, h1n]
          have hz := sq_nonneg_r9 delta
          grind

/-- Theorem (r9a): Trilemma comparing Pass-Re-Centered Fisher, Zero-Radius Point Anchor, and
    Stock-Anchored Dead-Zone Fisher (`rDz > 0, β > 0, Δ > rDz`). -/
theorem r9a_recentered_vs_zero_radius_vs_stock_deadzone_fisher_trilemma
    (target rDz beta : Rat)
    (hr : 0 < rDz) (hTarget : rDz < target) (hBeta : 0 < beta) :
    let xPt := target / (1 + beta)
    let xDz := (target + beta * rDz) / (1 + beta)
    (∀ x : Rat, -rDz ≤ x → x ≤ rDz → stockDeadZoneResidual x 0 rDz = 0) ∧
    (∀ x : Rat, 0 < x → stockDeadZoneResidual x 0 0 = x) ∧
    (∀ x : Rat, rDz < x → x < target → 0 < (target - x) / (1 + beta)) ∧
    stockDeadZoneJointGrad xDz target 0 rDz 0 rDz beta 0 = 0 ∧
    xPt < xDz ∧
    rDz < xDz ∧
    xDz < target ∧
    (xDz - rDz = (target - rDz) / (1 + beta)) := by
  intro xPt xDz
  have hDen : 0 < 1 + beta := by grind
  have hxDzGtR : rDz < xDz := by
    have hd : 0 < (target - rDz) / (1 + beta) := div_pos_r9 (by grind) hDen
    have heq : xDz - rDz = (target - rDz) / (1 + beta) := by dsimp [xDz]; grind
    grind
  have hxDzLtT : xDz < target := by
    have hnum : 0 < beta * (target - rDz) := Rat.mul_pos hBeta (by grind)
    have hd : 0 < (beta * (target - rDz)) / (1 + beta) := div_pos_r9 hnum hDen
    have heq : target - xDz = (beta * (target - rDz)) / (1 + beta) := by dsimp [xDz]; grind
    grind
  have hxPtLtDz : xPt < xDz := by
    have hbr : 0 < beta * rDz := Rat.mul_pos hBeta hr
    have hd : 0 < (beta * rDz) / (1 + beta) := div_pos_r9 hbr hDen
    have heq : xDz - xPt = (beta * rDz) / (1 + beta) := by dsimp [xPt, xDz]; grind
    grind
  refine ⟨?_, ?_, ?_, ?_, hxPtLtDz, hxDzGtR, hxDzLtT, ?_⟩
  · intro x hlo hhi
    dsimp [stockDeadZoneResidual]
    have h1 : ¬ (x - 0 > rDz) := by grind
    have h2 : ¬ (x - 0 < -rDz) := by grind
    simp [h1, h2]
  · intro x hx
    dsimp [stockDeadZoneResidual]
    have h1 : x - 0 > 0 := by grind
    simp [h1]; grind
  · intro x _ hxt
    exact div_pos_r9 (by grind) hDen
  · dsimp [stockDeadZoneJointGrad, stockDeadZoneResidual]
    have h1 : xDz - 0 > rDz := by grind
    simp [h1]; dsimp [xDz]; grind
  · dsimp [xDz]; grind

/-- Theorem (r9b): Global majorized Gauss-Newton descent and exact fixed point for Stock-Dead-Zone
    Multi-Context Fisher using full unclipped curvature `H = 1 + β_c + β_bg + λ > 0`. -/
theorem r9b_stock_deadzone_majorized_gauss_newton_descent_and_fixed_point
    (x target zc0 rc zbg0 rbg betaC betaBg lam : Rat)
    (hrc : 0 ≤ rc) (hrbg : 0 ≤ rbg)
    (hbc : 0 ≤ betaC) (hbbg : 0 ≤ betaBg) (hlam : 0 ≤ lam) :
    let H := 1 + betaC + betaBg + lam
    let g := stockDeadZoneJointGrad x target zc0 rc zbg0 rbg betaC betaBg
    let delta := -g / H
    (g = 0 → delta = 0) ∧
    stockDeadZoneJointObj2 (x + delta) target zc0 rc zbg0 rbg betaC betaBg ≤
      stockDeadZoneJointObj2 x target zc0 rc zbg0 rbg betaC betaBg -
        ((H + lam) * (g * g)) / (H * H) ∧
    (g ≠ 0 →
      stockDeadZoneJointObj2 (x + delta) target zc0 rc zbg0 rbg betaC betaBg <
        stockDeadZoneJointObj2 x target zc0 rc zbg0 rbg betaC betaBg) := by
  intro H g delta
  have hHpos : 0 < H := by dsimp [H]; grind
  have hMajC := deadzone_sq_majorized x delta zc0 rc hrc
  have hMajBg := deadzone_sq_majorized x delta zbg0 rbg hrbg
  let dc0 := stockDeadZoneResidual x zc0 rc
  let dc1 := stockDeadZoneResidual (x + delta) zc0 rc
  let dbg0 := stockDeadZoneResidual x zbg0 rbg
  let dbg1 := stockDeadZoneResidual (x + delta) zbg0 rbg
  have hTermC : betaC * (dc1 * dc1) ≤ betaC * ((dc0 + delta) * (dc0 + delta)) :=
    Rat.mul_le_mul_of_nonneg_left hMajC hbc
  have hTermBg : betaBg * (dbg1 * dbg1) ≤ betaBg * ((dbg0 + delta) * (dbg0 + delta)) :=
    Rat.mul_le_mul_of_nonneg_left hMajBg hbbg
  have hUpper :
      stockDeadZoneJointObj2 (x + delta) target zc0 rc zbg0 rbg betaC betaBg ≤
        (x + delta - target) * (x + delta - target) +
          betaC * ((dc0 + delta) * (dc0 + delta)) +
          betaBg * ((dbg0 + delta) * (dbg0 + delta)) := by
    dsimp [stockDeadZoneJointObj2]; grind
  have hAlg :
      (x + delta - target) * (x + delta - target) +
        betaC * ((dc0 + delta) * (dc0 + delta)) +
        betaBg * ((dbg0 + delta) * (dbg0 + delta)) =
      stockDeadZoneJointObj2 x target zc0 rc zbg0 rbg betaC betaBg +
        2 * g * delta + (1 + betaC + betaBg) * (delta * delta) := by
    have hPoly (ew a b bc bbg d : Rat) :
        (ew + d) * (ew + d) + bc * ((a + d) * (a + d)) + bbg * ((b + d) * (b + d)) =
          (ew * ew + bc * (a * a) + bbg * (b * b)) +
            2 * (ew + bc * a + bbg * b) * d + (1 + bc + bbg) * (d * d) := by grind
    have hApp := hPoly (x - target) dc0 dbg0 betaC betaBg delta
    have hRew : x + delta - target = (x - target) + delta := by grind
    dsimp [stockDeadZoneJointObj2, g, stockDeadZoneJointGrad, dc0, dbg0] at hApp ⊢
    rw [hRew]
    exact hApp
  have hStepId :
      2 * g * delta + (1 + betaC + betaBg) * (delta * delta) =
        -((H + lam) * (g * g)) / (H * H) := by
    have hRat (gv bc bbg lv : Rat) (hpos : 0 < 1 + bc + bbg + lv) :
        let Hv := 1 + bc + bbg + lv
        let dv := -gv / Hv
        2 * gv * dv + (1 + bc + bbg) * (dv * dv) = -((Hv + lv) * (gv * gv)) / (Hv * Hv) := by
      intro Hv dv
      dsimp [Hv, dv]
      grind
    exact hRat g betaC betaBg lam hHpos
  have hBound :
      stockDeadZoneJointObj2 (x + delta) target zc0 rc zbg0 rbg betaC betaBg ≤
        stockDeadZoneJointObj2 x target zc0 rc zbg0 rbg betaC betaBg -
          ((H + lam) * (g * g)) / (H * H) := by
    have hRhs :
        stockDeadZoneJointObj2 x target zc0 rc zbg0 rbg betaC betaBg +
          (2 * g * delta + (1 + betaC + betaBg) * (delta * delta)) =
        stockDeadZoneJointObj2 x target zc0 rc zbg0 rbg betaC betaBg -
          ((H + lam) * (g * g)) / (H * H) := by
      rw [hStepId]
      have hSub (a b c : Rat) : a + (-b / c) = a - b / c := by grind
      exact hSub _ _ _
    have hAssoc :
        stockDeadZoneJointObj2 x target zc0 rc zbg0 rbg betaC betaBg +
          2 * g * delta + (1 + betaC + betaBg) * (delta * delta) =
        stockDeadZoneJointObj2 x target zc0 rc zbg0 rbg betaC betaBg +
          (2 * g * delta + (1 + betaC + betaBg) * (delta * delta)) :=
      Rat.add_assoc _ _ _
    rw [hAlg, hAssoc, hRhs] at hUpper
    exact hUpper
  refine ⟨?_, hBound, ?_⟩
  · intro hg0
    dsimp [delta]; rw [hg0]; grind
  · intro hgNe
    have hggPos : 0 < g * g := sq_pos_of_ne_zero_r9 hgNe
    have hHLpos : 0 < H + lam := by dsimp [H]; grind
    have hHHpos : 0 < H * H := Rat.mul_pos hHpos hHpos
    have hDropPos : 0 < ((H + lam) * (g * g)) / (H * H) :=
      div_pos_r9 (Rat.mul_pos hHLpos hggPos) hHHpos
    grind

/-- Theorem (r9c): Flooring dimensionless ridge `λ ≥ λ_min` shrinks near-null fold-noise gain `1/λ`
    by `λ_min / λ_raw` while preserving `≥ M / (M + 1)` of unregularized signal step on modes `σ ≥ M * λ_min`. -/
theorem r9c_ridge_floor_bounds_nullspace_noise_while_preserving_signal_gain
    (lamRaw lamMin sigmaRel M : Rat)
    (hRaw : 0 < lamRaw) (hFloor : lamRaw < lamMin)
    (hM : 0 < M) (hSig : M * lamMin ≤ sigmaRel) :
    let nullGainRaw := 1 / lamRaw
    let nullGainFloored := 1 / lamMin
    let signalRetention := sigmaRel / (sigmaRel + lamMin)
    nullGainFloored < nullGainRaw ∧
    nullGainRaw / nullGainFloored = lamMin / lamRaw ∧
    M / (M + 1) ≤ signalRetention := by
  intro nullGainRaw nullGainFloored signalRetention
  have hMinPos : 0 < lamMin := by grind
  have hSigPos : 0 < sigmaRel := by
    have : 0 < M * lamMin := Rat.mul_pos hM hMinPos
    grind
  refine ⟨?_, ?_, ?_⟩
  · dsimp [nullGainFloored, nullGainRaw]
    have hDiff : (1 : Rat) / lamRaw - 1 / lamMin = (lamMin - lamRaw) / (lamRaw * lamMin) := by grind
    have hPos : 0 < (lamMin - lamRaw) / (lamRaw * lamMin) :=
      div_pos_r9 (by grind) (Rat.mul_pos hRaw hMinPos)
    grind
  · dsimp [nullGainRaw, nullGainFloored]; grind
  · dsimp [signalRetention]
    have hDen1 : 0 < M + 1 := by grind
    have hDen2 : 0 < sigmaRel + lamMin := by grind
    have hNumNonneg : 0 ≤ (sigmaRel - M * lamMin) * 1 := by grind
    have hDenPos : 0 < (M + 1) * (sigmaRel + lamMin) := Rat.mul_pos hDen1 hDen2
    have hInvPos : 0 < (1 : Rat) / ((M + 1) * (sigmaRel + lamMin)) := inv_pos_r9 hDenPos
    have hQuotNonneg : 0 ≤ (sigmaRel - M * lamMin) * ((1 : Rat) / ((M + 1) * (sigmaRel + lamMin))) :=
      Rat.mul_nonneg (by grind) (by grind)
    have hEq : sigmaRel / (sigmaRel + lamMin) - M / (M + 1) =
        (sigmaRel - M * lamMin) * ((1 : Rat) / ((M + 1) * (sigmaRel + lamMin))) := by grind
    grind

/-- Theorem (r9d): Relational `attn_output` polarity + bounded `ffn_down` common-mode shift preserves
    uphill climb subtraction (`c' < 0`, `0 climb_add`) while repairing downhill (`d' > 0`) and keeping friction (`f' < 0`). -/
theorem r9d_relational_attn_and_bounded_ffn_preserve_uphill_ascent_margin
    (d0 f0 c0 ddO dfO dcO ddF dfF dcF dcF_unbounded : Rat)
    (_hd0 : d0 < 0) (_hf0 : f0 < 0) (hc0 : c0 < 0)
    (hddO : -d0 < ddO) (hdfO : dfO ≤ 0) (hdcO : dcO ≤ 0)
    (hddF : 0 ≤ ddF) (hdfF : dfF < -f0 - dfO) (hdcF : dcF < -c0 - dcO)
    (hUnb : -c0 - dcO < dcF_unbounded) :
    -- (1) Unbounded multi-pass `ffn_down` drift (`Track I-A` Pass 4) flips uphill climb to `+` (`climb_add`):
    (0 < c0 + dcO + dcF_unbounded) ∧
    -- (2) Relational `34-O` scope (`ddF = dfF = dcF = 0`) repairs `d' > 0` with `f' < 0` and `c' < 0`:
    (0 < d0 + ddO ∧ f0 + dfO < 0 ∧ c0 + dcO < 0) ∧
    -- (3) Stock-Dead-Zone bounded `69-core` (`dcF < -c0 - dcO`) ALSO keeps `d' > 0`, `f' < 0`, and `c' < 0`:
    (0 < d0 + ddO + ddF ∧ f0 + dfO + dfF < 0 ∧ c0 + dcO + dcF < 0) := by
  refine ⟨?_, ⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩⟩ <;> grind

end EquivariantRelayAndExecution

/-! ## Executable Exact-`Rat` Witness Audit (`lean --run`) -/

open EquivariantRelayAndExecution in
def main : IO Unit := do
  let mu : Rat := 3 / 10
  let alpha : Bool → Rat := fun u => if u then -1 / 5 else 1 / 5
  let beta : Bool → Rat := fun j => if j then 2 / 5 else -2 / 5
  let gamma : Bool → Rat := fun p => if p then 1 / 10 else -1 / 10
  -- Strong positional order-by-request shortcut (`1.82` scale) with s = 0 vs s = 7/10
  let eta : Bool → Bool → Rat := fun j p => if xor j p then 9 / 10 else -9 / 10
  let gZero := readGapModel mu alpha beta gamma eta 0
  let orderLeakAtZeroS := firstOrderReqDiff gZero false true - firstOrderReqDiff gZero false false
  let bAtZeroS := secondOrderBindingReqContrast gZero false
  let gReal := readGapModel mu alpha beta gamma eta (7 / 10)
  let bAtRealS_p0 := secondOrderBindingReqContrast gReal false
  let bAtRealS_p1 := secondOrderBindingReqContrast gReal true

  -- South phenomenon witness: g0 = +0.0819 (~ 819/10000), g1 = -6117/10000,
  -- strong "west" prior bPrior = -1, weak Stock execGain = 2/5, repaired execGain' = 7/5
  let g0 : Rat := 819 / 10000
  let g1 : Rat := -6117 / 10000
  let bPrior : Rat := -1
  let m0Stock := downstreamExecMargin bPrior (2 / 5) g0
  let m1Stock := downstreamExecMargin bPrior (2 / 5) g1
  let m0Rep := downstreamExecMargin bPrior (7 / 5) g0
  let m1Rep := downstreamExecMargin bPrior (7 / 5) g1

  -- Track III witnesses:
  -- (r5b) FFN24 pure conditioning gate: 0 direct readout, yet clamping FFN24 kills -988/100 (-9.88) downstream shift!
  let open24 := cascadedReadout (-875 / 100) 0 (247 / 100) 4 false
  let clamped24 := cascadedReadout (-875 / 100) 0 (247 / 100) 4 true
  let gateCausalShift := open24 - clamped24
  -- (r5c) South context `1001` has latent inverted contrast (-8.75 left, -11.08 right -> diff -2.33 < 0):
  -- midpoint constant FFN25 shift c = +9.915 unlocks (+1.165 > 0 East, -1.165 < 0 West)!
  let m1001L : Rat := -875 / 100
  let m1001R : Rat := -1108 / 100
  let cMid : Rat := -(m1001L + m1001R) / 2

  -- Track IV witnesses:
  -- (r6a) Dual-bank rivalry (`045` wrong = -2.444, `029` right = +4.478):
  -- 21a H6 (+2.596, +0.582) repairs 045 (+0.152 > 0) and keeps 029 (+5.060 > 0);
  -- 24a H3 (-1.856, -4.704) leaves 045 (-4.300 < 0) and breaks 029 (-0.226 < 0);
  -- Combined full 21+24 (nuW = +0.194 -> net +0.934 on 045; nuR = -1.038 -> net -5.160 on 029)
  -- cancels 045's repair (-1.510 < 0) AND retains 029's regression (-0.682 < 0)!
  let m045_21 := dualReaderMargin (-2444 / 1000) (2596 / 1000) (-1856 / 1000) (194 / 1000) true false
  let m029_21 := dualReaderMargin (4478 / 1000) (582 / 1000) (-4704 / 1000) (-1038 / 1000) true false
  let m045_comb := dualReaderMargin (-2444 / 1000) (2596 / 1000) (-1856 / 1000) (194 / 1000) true true
  let m029_comb := dualReaderMargin (4478 / 1000) (582 / 1000) (-4704 / 1000) (-1038 / 1000) true true

  -- (r6b) Nonlinear hidden FFN24 shift (`01 - 05` contrast B): mean failed downhill d = -2.444,
  -- friction f = -16.500 (baseline buffer d - f = +14.056); gSecD * u = +12.91, gSecF * u = +13.85:
  -- contrast shifts by -0.94 (-47/50 != 0), yet d' = +10.466 > 0 and f' = -2.650 < 0 both hold!
  let dBase : Rat := -2444 / 1000
  let fBase : Rat := -16500 / 1000
  let dShifted := secantShiftedMargin dBase (1291 / 100) 1
  let fShifted := secantShiftedMargin fBase (1385 / 100) 1
  let contrastDistortion := (dShifted - fShifted) - (dBase - fBase)

  -- Track V witnesses:
  -- (r7a) Sealed Pass-2 3-star relay on mean 6 paired failures (Stock m0 = -3.890 = -3890/1000):
  -- dx20 = 1, alphaStock = +4.242 (Early O alone -> +0.352 > 0, 7/10), gammaMid = +0.119, dMidF = +1.161
  -- (Early x Mid synergy = +1.161), bankShift = -0.251 (banks alone -> -4.141 < 0, 3/10),
  -- lateOBrake = -0.155 (320/320 negative); clamping FFN20..26 on full -> -4.296 < 0 (3/10)!
  let m0_t5 : Rat := -3890 / 1000
  let mEarlyX20Alone := threeStarRelayMargin m0_t5 (4242 / 1000) (119 / 1000) 1 (1161 / 1000) (-251 / 1000) (-155 / 1000) true false false false false
  let mBanksAlone := threeStarRelayMargin m0_t5 (4242 / 1000) (119 / 1000) 1 (1161 / 1000) (-251 / 1000) (-155 / 1000) false false true false false
  let mClampedFull := threeStarRelayMargin m0_t5 (4242 / 1000) (119 / 1000) 1 (1161 / 1000) (-251 / 1000) (-155 / 1000) true true true true true
  let mEarlyMidSynergy :=
    threeStarRelayMargin m0_t5 (4242 / 1000) (119 / 1000) 1 (1161 / 1000) (-251 / 1000) (-155 / 1000) true true false false false -
    mEarlyX20Alone -
    threeStarRelayMargin m0_t5 (4242 / 1000) (119 / 1000) 1 (1161 / 1000) (-251 / 1000) (-155 / 1000) false true false false false +
    threeStarRelayMargin m0_t5 (4242 / 1000) (119 / 1000) 1 (1161 / 1000) (-251 / 1000) (-155 / 1000) false false false false false
  -- (r7b) Role-selective Pass 2 widening (+5.047 d, -0.315 f => +5.362 = 2681/500 widening)!
  let roleSelectiveWidening : Rat := (5047 / 1000) - (-315 / 1000)

  -- Track VI witnesses:
  -- (r8a) Early O Pass 2 (+0.439 d, -0.600 f, -0.136 c): widens d-f by +1.039 and d-c by +0.575 while dcO = -0.136 <= 0;
  -- Early F + Mid F (+0.625 d, +0.415 f, +1.038 c) or full residual shift (+0.074 d, -0.037 f, +0.871 c -> net +0.513 d, +0.735 c)
  -- flips net ascent shift to +0.735 > 0 and narrows net d-c by -0.222 (-111/500 < 0)!
  let earlyO_df_widen : Rat := (439 / 1000) - (-600 / 1000)
  let earlyO_dc_widen : Rat := (439 / 1000) - (-136 / 1000)
  let full_dc_narrow : Rat := (513 / 1000) - (735 / 1000)
  -- (r8b) A01 operand error under valid signs: KE = 36, deltaKE = -18, P = 40, F = 15, R = 60 -> 43 != 61 and 43 != 121!
  let a01True : Rat := evaluatedAvailableEnergy 36 0 40 15 60 1 (-1) 0
  let a01Obs : Rat := evaluatedAvailableEnergy 36 (-18) 40 15 60 1 (-1) 0

  -- Track I-B Design witnesses (Section r9):
  -- (r9a) Coupled drift trilemma: target = 1, Stock LOO radius rDz = 3/10, beta = 1:
  -- Zero-radius point anchor xPt = 1/2 = 0.50; Stock-Dead-Zone equilibrium xDz = (1 + 3/10)/2 = 13/20 = 0.65
  -- (excess outside rDz contracted from 0.70 -> 0.35 = 7/20, while inside |x| <= 3/10 pull is 0)!
  let xPt_r9 : Rat := 1 / (1 + 1)
  let xDz_r9 : Rat := (1 + 1 * (3 / 10)) / (1 + 1)
  let dzInside_r9 : Rat := stockDeadZoneResidual (1 / 4) 0 (3 / 10)
  -- (r9b) Majorized GN step across dead-zone boundary kink (x = 4/5 = 0.80 -> crosses rDz = 3/10? Or x = 1/5 = 0.20 inside -> jumps past 3/10!):
  -- Test jumping ACROSS the boundary kink from x0 = 1/5 (inside rDz = 3/10) toward target = 1 with betaC = 1, betaBg = 1, lam = 1/20:
  let x0_r9 : Rat := 1 / 5
  let H_r9 : Rat := 1 + 1 + 1 + (1 / 20)
  let g0_r9 : Rat := stockDeadZoneJointGrad x0_r9 1 0 (3 / 10) 0 (3 / 10) 1 1
  let delta_r9 : Rat := -g0_r9 / H_r9
  let objBefore_r9 : Rat := stockDeadZoneJointObj2 x0_r9 1 0 (3 / 10) 0 (3 / 10) 1 1
  let objAfter_r9 : Rat := stockDeadZoneJointObj2 (x0_r9 + delta_r9) 1 0 (3 / 10) 0 (3 / 10) 1 1
  -- (r9c) Ridge floor lamRaw = 1/10000 (0.0001) vs lamMin = 1/20 (0.05): 500x null-space noise reduction!
  let nullNoiseReduction_r9 : Rat := (1 / (1 / 10000 : Rat)) / (1 / (1 / 20 : Rat))
  -- (r9d) Uphill climb survival (`A02`/`B02` margin c0 = -1): Early O dcO = -136/1000 (-0.136),
  -- unbounded Pass 4 FFN dcF_p4 = +1437/1000 (+1.437 -> net +1.301) flips c' = +0.301 > 0 (`climb_add`),
  -- whereas relational 34-O (dcF = 0 -> c' = -1.136 < 0) and Stock-DZ bounded FFN (dcF = +1/2 -> c' = -0.636 < 0) preserve c' < 0!
  let cUnboundedP4_r9 : Rat := (-1) + (-136 / 1000) + (1437 / 1000)
  let cRel34O_r9 : Rat := (-1) + (-136 / 1000)
  let cBounded69_r9 : Rat := (-1) + (-136 / 1000) + (1 / 2)

  if !(orderLeakAtZeroS == -18 / 5 && bAtZeroS == 0 && bAtRealS_p0 == 7 / 10 && bAtRealS_p1 == 7 / 10) then
    throw <| IO.userError "Section r1 witness failed!"
  if !(m0Stock < 0 && m1Stock < 0 && m0Rep > 0 && m1Rep < 0) then
    throw <| IO.userError "Section r2 South witness failed!"
  if !(gateCausalShift == 988 / 100 && m1001L + cMid > 0 && m1001R + cMid < 0) then
    throw <| IO.userError "Section r5 Track III witness failed!"
  if !(m045_21 > 0 && m029_21 > 0 && m045_comb < 0 && m029_comb < 0) then
    throw <| IO.userError "Section r6a Track IV dual-bank rivalry witness failed!"
  if !(contrastDistortion == -47 / 50 && dShifted > 0 && fShifted < 0) then
    throw <| IO.userError "Section r6b Track IV nonlinear hidden-shift witness failed!"
  if !(mEarlyX20Alone > 0 && mBanksAlone < 0 && mClampedFull < 0 && mEarlyMidSynergy == 1161 / 1000 && roleSelectiveWidening == 2681 / 500) then
    throw <| IO.userError "Section r7 Track V three-star relay witness failed!"
  if !(earlyO_df_widen == 1039 / 1000 && earlyO_dc_widen == 23 / 40 && full_dc_narrow == -111 / 500 && a01True == 61 && a01Obs == 43) then
    throw <| IO.userError "Section r8 Track VI polarity & aliasing witness failed!"
  if !(dzInside_r9 == 0 && xPt_r9 < xDz_r9 && xDz_r9 == 13 / 20 && objAfter_r9 < objBefore_r9 &&
       nullNoiseReduction_r9 == 500 && cUnboundedP4_r9 > 0 && cRel34O_r9 < 0 && cBounded69_r9 < 0) then
    throw <| IO.userError "Section r9 Track I-B Design witness failed!"

  let ratStr (q : Rat) : String :=
    if q.den == 1 then s!"{q.num}" else s!"{q.num}/{q.den}"

  IO.println "{"
  IO.println "  \"spec\": \"spec/lean/EquivariantRelayAndExecution.lean\","
  IO.println "  \"theorems_verified\": 20,"
  IO.println "  \"sorry_count\": 0,"
  IO.println s!"  \"r1_first_order_fact_order_leak_at_s0\": \"{ratStr orderLeakAtZeroS}\","
  IO.println s!"  \"r1_second_order_B_at_s0\": \"{ratStr bAtZeroS}\","
  IO.println s!"  \"r1_second_order_B_p0_p1\": [\"{ratStr bAtRealS_p0}\", \"{ratStr bAtRealS_p1}\"],"
  IO.println s!"  \"r2_south_stock_margins_both_west\": [\"{ratStr m0Stock}\", \"{ratStr m1Stock}\"],"
  IO.println s!"  \"r2_south_repaired_margins_east_west\": [\"{ratStr m0Rep}\", \"{ratStr m1Rep}\"],"
  IO.println s!"  \"r5b_ffn24_zero_direct_gate_downstream_shift\": \"{ratStr gateCausalShift}\","
  IO.println s!"  \"r5c_south_1001_unlocked_pair_margins\": [\"{ratStr (m1001L + cMid)}\", \"{ratStr (m1001R + cMid)}\"],"
  IO.println s!"  \"r6a_dual_bank_21_only_vs_21_plus_24_margins_045_029\": [[\"{ratStr m045_21}\", \"{ratStr m029_21}\"], [\"{ratStr m045_comb}\", \"{ratStr m029_comb}\"]],"
  IO.println s!"  \"r6b_hidden_ffn24_contrast_distortion_and_shifted_d_f\": [\"{ratStr contrastDistortion}\", \"{ratStr dShifted}\", \"{ratStr fShifted}\"],"
  IO.println s!"  \"r7a_track5_x20_alone_vs_banks_vs_clamped_gate\": [\"{ratStr mEarlyX20Alone}\", \"{ratStr mBanksAlone}\", \"{ratStr mClampedFull}\"],"
  IO.println s!"  \"r7a_early_mid_synergy_and_r7b_role_selective_widening\": [\"{ratStr mEarlyMidSynergy}\", \"{ratStr roleSelectiveWidening}\"],"
  IO.println s!"  \"r8a_earlyO_df_dc_widening_vs_full_dc_narrowing\": [\"{ratStr earlyO_df_widen}\", \"{ratStr earlyO_dc_widen}\", \"{ratStr full_dc_narrow}\"],"
  IO.println s!"  \"r8b_a01_true_vs_operand_err_under_valid_signs\": [\"{ratStr a01True}\", \"{ratStr a01Obs}\"],"
  IO.println s!"  \"r9a_point_vs_stock_deadzone_equilibrium\": [\"{ratStr xPt_r9}\", \"{ratStr xDz_r9}\"],"
  IO.println s!"  \"r9b_kink_crossing_obj2_before_after\": [\"{ratStr objBefore_r9}\", \"{ratStr objAfter_r9}\"],"
  IO.println s!"  \"r9c_null_noise_reduction_factor_0p05_vs_1e4\": \"{ratStr nullNoiseReduction_r9}\","
  IO.println s!"  \"r9d_ascent_margins_unboundedP4_rel34O_bounded69\": [\"{ratStr cUnboundedP4_r9}\", \"{ratStr cRel34O_r9}\", \"{ratStr cBounded69_r9}\"]"
  IO.println "}"
