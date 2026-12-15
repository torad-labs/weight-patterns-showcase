/- Audit examples, scalar coordinates only. No distributional assumptions or new objective. -/
namespace RoundThree

-- Same adjacent and baseline-subtracted transition for an entire family of traces.
theorem common_offset (a b e : Rat) : (a+e)-(b+e)=a-b := by grind

-- Correct the transition either by changing the active state or moving the reference.
theorem reference_motion (a b d : Rat) : (a+d)-b=a-(b-d) := by grind

-- An echo/residual split within each fold does not partition a between-fold dot product.
theorem cross_terms (e f r s : Rat) :
    (e+r)*(f+s) - e*f - r*s = e*s+r*f := by grind

-- Integer half-steps in BF16 ulps above 1. An exact tie goes to the even index.
def rneHalf (i : Nat) : Nat := i / 2 + (if i % 4 = 3 then 1 else 0)

-- W=(1,1), direction (2,1) ulps, input (1,-2). At scales 0,1/2,1,
-- the absolute read first rises and then falls, though both entries are nondecreasing.
def movement (twiceScale : Nat) : Int :=
  Int.ofNat (rneHalf (2*twiceScale)) - 2*Int.ofNat (rneHalf twiceScale)
theorem rounded_not_monotone : movement 0 = 0 ∧ movement 1 = 1 ∧ movement 2 = 0 := by decide

-- Inside targets have zero gradient at the current iterate but can add curvature.
theorem fixed_target_resistance (a h : Rat) : ((a+h)-a)*((a+h)-a)=h*h := by grind

-- Zero-centered per-step protection is not a bound on net displacement.
theorem coherent_steps (d e : Rat) : (d+e)*(d+e)=d*d+e*e+2*d*e := by grind
end RoundThree

#print axioms RoundThree.common_offset
#print axioms RoundThree.reference_motion
#print axioms RoundThree.cross_terms
#print axioms RoundThree.rounded_not_monotone
#print axioms RoundThree.fixed_target_resistance
#print axioms RoundThree.coherent_steps
