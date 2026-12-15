/- In orthonormal coordinates in each head, x,y and a,b are the two plane
   components; r is the inner product of the unchanged components outside it.
   Apply to query-query or query-key. No assumption about the learned weights. -/
namespace Frame
theorem paired (c s x y a b r : Rat) (h : c*c+s*s = 1) :
    (c*x-s*y)*(c*a-s*b)+(s*x+c*y)*(s*a+c*b)+r = x*a+y*b+r := by
  calc
    _ = (c*c+s*s)*(x*a+y*b)+r := by grind
    _ = _ := by rw [h]; grind

theorem fixed_key (c s x y a b : Rat) :
    (c*x-s*y)*a+(s*x+c*y)*b - (x*a+y*b)
      = (c-1)*(x*a+y*b)+s*(x*b-y*a) := by grind

theorem example_equal_norm : (1:Rat)^2+0^2=0^2+1^2 := by grind
theorem example_different_score : (1:Rat)*1+0*0 ≠ 0*1+1*0 := by grind

#print axioms paired
#print axioms fixed_key
#print axioms example_equal_norm
#print axioms example_different_score
end Frame
