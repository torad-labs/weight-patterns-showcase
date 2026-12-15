/- Round 2B: coordinate consequences, not a solver. An eigenmode of the
   real symmetric filter is represented by a scalar; all identities here
   use rationals. The ball argument needs fixed Stock, P and center. -/
namespace QuietChallenge

def blend (p stock inside : Rat) : Rat := (1-p)*stock + p*inside

theorem soft_not_idempotent (p x : Rat) :
    p*x - p*(p*x) = (1-p)*(p*x) := by grind

theorem fixed_inside (p s x : Rat) (hp : p ≠ 1)
    (h : x = blend p s x) : x = s := by
  unfold blend at h
  have eq : (1-p)*(x-s) = 0 := by grind
  have hn : 1-p ≠ 0 := by grind
  have hx := (Rat.mul_eq_zero.mp eq).resolve_left hn
  grind

-- Clipped scalar target (Stock above the upper face). Even with perfect
-- raw transition fitting, the projected residual remains outside.
theorem leftover (p s c r : Rat) :
    p*((1-p)*s + p*c + r - c) - r = (1-p)*(p*(s-c)-r) := by grind

theorem still_outside (p s c r : Rat) (hp : p < 1) (hs : r < p*(s-c)) :
    r < p*((1-p)*s + p*c + r - c) := by
  have h := Rat.mul_pos (show 0 < 1-p by grind) (show 0 < p*(s-c)-r by grind)
  rw [← leftover] at h
  grind

theorem radial_refresh (s c p t : Rat) :
    p*(s + t*p*(c-s) - c) = (1-t*p)*(p*(s-c)) := by grind

-- In a common eigenbasis, signed agreement after filtering both folds.
theorem repeated (p a b : Rat) : (p*a)*(p*b) = p*p*(a*b) := by grind

-- Background of covariance diag(m,0). With λ > 0 and p=λ/(m+λ)
-- the second coordinate survives intact, without changing any gains.
theorem missed_input (p a b u v : Rat) :
    (u*(p*a)+v*b) - (u*(p*a)+v*0) = v*b := by grind

-- The fixed-side product rule for a gated perturbation, before RMS.
theorem gated (d x y e f : Rat) (hd : d = y-x) :
    (y*f - x*f) - (y*e - x*e) = d*(f-e) := by grind

-- Factorial interaction on the count scale and matched-set conservation.
theorem two_by_two (s u v both : Rat) :
    (both-u)-(v-s) = (both-v)-(u-s) := by grind

theorem net_not_new (k g l : Nat) : (k+g)+l = (k+l)+g := by omega

#print axioms soft_not_idempotent
#print axioms fixed_inside
#print axioms leftover
#print axioms still_outside
#print axioms radial_refresh
#print axioms repeated
#print axioms missed_input
#print axioms gated
#print axioms two_by_two
#print axioms net_not_new
end QuietChallenge
