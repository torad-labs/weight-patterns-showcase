/- Frozen receiver arithmetic, componentwise on the shared residual.
   Signs below are readout properties, not an assumption about computation. -/
namespace Compass
def pair (l r : Rat) := r-l
def cross (nl nr sl sr : Rat) := pair sl sr - pair nl nr

theorem component (l r a b : Rat) :
    pair (l+a) (r+b) = pair l r + pair a b := by unfold pair; grind
theorem commonBias (l r t : Rat) : pair (l+t) (r+t) = pair l r := by
  unfold pair; grind
theorem orientation (l r : Rat) :
    (l>0 ∧ r<0) ↔ (l-r>l+r ∧ l-r>-(l+r)) := by grind
theorem hiddenInversion (l r : Rat) (hl : l < 0) (hr : r < l) :
    pair l r < 0 ∧ ¬(l>0 ∧ r<0) := by unfold pair; grind
theorem independentBias (l r a b : Rat) : cross (l+a) (r+a) (l+b) (r+b) = 0 := by
  unfold cross pair; grind
theorem twoSources (s xs as_ n : Rat) :
    n-s = (xs-s)+(as_-s)+(n-xs-as_+s) := by grind
theorem symmetricOrders (s xs as_ n : Rat) :
    2*(n-s) = ((xs-s)+(n-as_))+((as_-s)+(n-xs)) := by grind
theorem mixSwap (a b v w rest : Rat) :
    (rest+a*v+b*w)-(a-b)*(v-w)=rest+a*w+b*v := by grind
theorem frozenSlots (rest old new : Rat) :
    (rest+old)-old+new=rest+new := by grind
theorem reverseBinding (name rule : Rat) :
    (name+rule) - (name-rule) = 2*rule := by grind
theorem telescope (s y z n : Rat) : (y-s)+(z-y)+(n-z) = n-s := by grind
theorem carryScale (s z a f p : Rat) :
    s*(z+a+f+p)=s*z+s*a+s*f+s*p := by grind
#print axioms component
#print axioms commonBias
#print axioms orientation
#print axioms hiddenInversion
#print axioms independentBias
#print axioms twoSources
#print axioms symmetricOrders
#print axioms mixSwap
#print axioms frozenSlots
#print axioms reverseBinding
#print axioms telescope
#print axioms carryScale
end Compass
