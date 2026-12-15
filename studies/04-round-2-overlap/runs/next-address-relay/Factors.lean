namespace Factors
-- One coefficient of the fixed-map expression. Pairs and heads are summed.
def p (a b v w c : Rat) := (a-b)*(v-w)*c
theorem factor_cross (a b d e v w x y c : Rat) :
  p a b v w c - p a b x y c - p d e v w c + p d e x y c =
  ((a-b)-(d-e))*((v-w)-(x-y))*c := by unfold p; grind

theorem allocation_swap (a b d e v w c f : Rat) :
  p a b v w c + p d e v w f - (p d e v w c + p a b v w f) =
  ((a-b)-(d-e))*(v-w)*(c-f) := by unfold p; grind

theorem relabel (a b v w c : Rat) : p a b v w c = p b a w v c := by unfold p; grind

-- The sign of a correctly oriented term is lost precisely when the
-- opposing term is larger. Zero is left unresolved.
theorem rival (u v : Rat) : u+v < 0 ↔ v < -u := by grind

#print axioms factor_cross
#print axioms allocation_swap
#print axioms relabel
#print axioms rival
end Factors
