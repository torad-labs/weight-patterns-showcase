/- Algebra of finite slice changes, per coordinate. No linearity of a
   transformer, causal independence or equality of training paths assumed. -/
namespace Slices
def interaction (s a b ab : Rat) := ab-a-b+s
theorem reconstruct (s a b ab : Rat) :
    ab-s=(a-s)+(b-s)+interaction s a b ab := by unfold interaction; grind
theorem removal (s a b ab : Rat) :
    (ab-b)-(a-s)=interaction s a b ab := by unfold interaction; grind
theorem three (s e m l em el ml eml : Rat) :
    eml-s=(e-s)+(m-s)+(l-s)+interaction s e m em+
      interaction s e l el+interaction s m l ml+
      (eml-em-el-ml+e+m+l-s) := by unfold interaction; grind
theorem contextual (s a b ab : Rat) :
    ((ab-s)-(a-s))-(b-s)=interaction s a b ab := by unfold interaction; grind
theorem bchange (a b c d w x y z : Rat) :
    (w-x-y+z)-(a-b-c+d)=(w-a)-(x-b)-(y-c)+(z-d) := by grind
theorem pair_identity (d f x y : Rat) :
    (x-y)-(d-f)=(x-d)-(y-f) := by grind
theorem twoComponents (a b : Rat) : (a+b)^2+(a-b)^2=2*(a^2+b^2) := by grind
theorem intervention_change (s h a ha : Rat) :
    (ha-a)-(h-s)=(ha-h)-(a-s) := by grind
theorem independentOutput (q k a b : Rat) :
    (q*k+a-a)-(q*k+b-b)=0 := by grind
theorem exchange (p q v u : Rat) : p*u + q*v - (p*v+q*u) = (p-q)*(u-v) := by grind
theorem unchanged (s a b : Rat) : interaction s a s b = b-a := by unfold interaction; grind
#print axioms reconstruct
#print axioms removal
#print axioms three
#print axioms contextual
#print axioms bchange
#print axioms pair_identity
#print axioms twoComponents
#print axioms intervention_change
#print axioms independentOutput
#print axioms exchange
#print axioms unchanged
end Slices
