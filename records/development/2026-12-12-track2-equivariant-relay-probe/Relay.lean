/- Finite differences in a common output coordinate. Apply per component.
   The splits describe a frozen receiving function, not an attribution
   through the entire graph or an assumption that a route carries a role. -/
namespace ConditionalRelay
def dd (base mate revised revisedMate : Rat) := (revisedMate-revised)-(mate-base)
theorem interchange (x y u v : Rat) : dd x y u v = (v-y)-(u-x) := by unfold dd; grind
theorem commonShift (x y a : Rat) : dd x y (x+a) (y+a) = 0 := by unfold dd; grind
theorem reference (x y a : Rat) : dd x y x (y+a) = dd x y (x-a) y := by unfold dd; grind

-- f_ij = FFN(x_i + A_j), A_j = attention write using q_j, bank fixed.
def twiceRead (a b f00 f01 f10 f11 : Rat) := 2*(b-a)+(f01-f00)+(f11-f10)
def twiceDirect (f00 f01 f10 f11 : Rat) := (f10-f00)+(f11-f01)
theorem routes (x y a b f00 f01 f10 f11 : Rat) :
    2*((y+b+f11)-(x+a+f00)) =
    2*(y-x)+twiceRead a b f00 f01 f10 f11 + twiceDirect f00 f01 f10 f11 := by
  unfold twiceRead twiceDirect; grind
theorem interaction (f00 f01 f10 f11 : Rat) :
    (f11-f10)-(f01-f00) = (f11-f01)-(f10-f00) := by grind
theorem splitContrast (w q f d W Q F D : Rat) (h : w = q+f+d) (k : W = Q+F+D) :
    W-w = (Q-q)+(F-f)+(D-d) := by grind
theorem swap (a b v w : Rat) : (a*v+b*w)-(a*w+b*v)=(a-b)*(v-w) := by grind
theorem balanced (d q offset : Rat) :
    (offset+d+q-offset) - ((offset+d-offset)+(offset+q-offset)) = 0 := by grind
theorem conservedEndpoint (a b : Rat) : (a+b)^2 = a^2+b^2+2*a*b := by grind
#print axioms interchange
#print axioms commonShift
#print axioms reference
#print axioms routes
#print axioms interaction
#print axioms splitContrast
#print axioms swap
#print axioms balanced
#print axioms conservedEndpoint
end ConditionalRelay
