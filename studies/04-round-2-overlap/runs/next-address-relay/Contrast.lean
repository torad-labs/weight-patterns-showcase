/- Counterfactual comparison. "gap" is an unnormalized score difference.
    A branch can have an arbitrary, nonlinear response to the changed mixture. -/
namespace Contrast

theorem swap_mix (rest a b v w : Rat) :
    (rest+a*v+b*w) - (a-b)*(v-w) = rest+a*w+b*v := by grind

theorem both_mix (x a b : Rat) :
    x-(a+b) = x-a-b := by grind

def loss (f : Rat → Rat) (x d : Rat) := f x - f (x-d)

theorem joint_change (f : Rat → Rat) (x a b : Rat) :
    loss f x (a+b) - loss f x a - loss f x b =
      loss f (x-a) b - loss f x b := by
    unfold loss
    rw [both_mix]
    grind

theorem affine_combines (m c x a b : Rat) :
    let f := fun z => m*z+c
    loss f x (a+b) - loss f x a - loss f x b = 0 := by
    simp [loss]
    grind

-- A shared additive row preference cancels, but the absolute choice needn't.
theorem paired_shift (x y prior : Rat) :
    (x+prior)-(y+prior) = x-y := by grind

-- Once a pair of corresponding instructions is supplied, a counterfactual
-- that changes their category bindings without moving the action slots
-- removes the static position/action term of a separable pressure.
theorem reroute (w1 w2 k1 k2 bias : Rat) :
    ((w1*k1+bias)-(w1*k2+bias))-((w2*k1+bias)-(w2*k2+bias)) =
    (w1-w2)*(k1-k2) := by grind

#print axioms swap_mix
#print axioms both_mix
#print axioms joint_change
#print axioms affine_combines
#print axioms paired_shift
#print axioms reroute
end Contrast
