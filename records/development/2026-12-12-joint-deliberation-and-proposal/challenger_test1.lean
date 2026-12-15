/- Offline diagnostics only. Exact coordinate expansions; no assertion of
 correctness of a floating replay or implication about task performance. -/
namespace CrossRead
theorem gap (q k l : Rat) : q*k-q*l=q*(k-l) := by grind

theorem crossed (q k u v : Rat) :
 (q+u)*(k+v)-q*k=u*k+q*v+u*v := by grind

theorem relativePhase (x y a b c s : Rat) :
 (c*x+s*y)*a + (c*y-s*x)*b = x*(c*a-s*b)+y*(s*a+c*b) := by grind

-- If r² = mean(y²)+epsilon, the differentiated relation is
-- r*dr = mean(y*dy). Start from the product rule r*z = g*y.
theorem normalized (r dr y dy g z dz m : Rat)
    (base : r*z=g*y) (square : r*dr=m) (prod : r*dz+dr*z=g*dy) :
    r*r*r*dz=g*(r*r*dy-y*m) := by
  calc
    _ = r*r*(r*dz+dr*z) - (r*dr)*(r*z) := by grind
    _ = _ := by rw [prod, square, base]; grind

-- Coordinate of the GELU derivative, with tanh slope supplied.
theorem slope (x t dt dx w : Rat) (h : dt=(1-t*t)*w*dx) :
 dx*(1+t)+x*dt = (1+t+x*(1-t*t)*w)*dx := by rw [h]; grind

-- A null of the direct residual term says nothing about the side term.
theorem mediated (direct branch scale : Rat) (h : direct=0) :
 scale*(direct+branch)=scale*branch := by rw [h]; grind

-- The ignored denominator term is proportional to the baseline branch,
-- not to the candidate direction. Here a,b denote linear images.
theorem varyingScale (a b scale oldScale : Rat) (h : a=0) :
 scale*(a+b)-oldScale*b=(scale-oldScale)*b := by rw [h]; grind

theorem kept (both new lost : Int) :
 (both+new)-(both+lost)=new-lost := by omega

#print axioms gap
#print axioms crossed
#print axioms relativePhase
#print axioms normalized
#print axioms slope
#print axioms mediated
#print axioms varyingScale
#print axioms kept
end CrossRead
