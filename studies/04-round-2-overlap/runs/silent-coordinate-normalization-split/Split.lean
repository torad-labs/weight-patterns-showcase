/- Independent branch-path intervention. Rational polynomial identities are
   stated without sqrt: a positive RMS scale r is fixed by its square.
   rest includes width*epsilon. None of these identities predicts a model outcome. -/
namespace SilentCoordinate

-- Multiplying the original sum by the new/old denominator ratio recovers
-- precisely the new sum, including the unchanged remainder and epsilon.
theorem denom_ratio (rest u s a : Rat) (share : s * (rest+u) = u) :
    (1 + (a-1)*s) * (rest+u) = rest + a*u := by
  rw [Rat.add_mul, Rat.mul_assoc, share]
  grind

-- If the directly emitted coordinate has squared size d, changing it and
-- applying a denominator-only scale r to all other coordinates have no mixed
-- term in squared branch size. This need not hold after a nonlinear stage.
def energy (r other direct : Rat) : Rat := r*r*other+direct
theorem independent_energy (r q other d v : Rat) :
    energy r other v - energy q other v - (energy r other d - energy q other d) = 0 := by
  unfold energy; grind

-- Symmetric attribution averages both directions of swapping a raw square.
-- a,b,c,d denote E(A_rest,A_u), E(A_rest,B_u), E(B_rest,A_u), E(B_rest,B_u).
theorem raw_swap_accounting (a b c d jA jB : Rat) :
    (b-a+d-c)/2 + (c-a+d-b)/2 + (jB-jA) = (d+jB)-(a+jA) := by grind

#print axioms denom_ratio
#print axioms independent_energy
#print axioms raw_swap_accounting
end SilentCoordinate
