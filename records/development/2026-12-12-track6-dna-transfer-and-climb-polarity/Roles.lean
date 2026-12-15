/- Conditional arithmetic; these do not imply a particular generated operation. -/
namespace Roles
def available (k d f : Rat) := k + d - f
theorem summit (k d f c : Rat) : available k d f - c = k + d - f - c := rfl
theorem alias (k d f c : Rat) :
    available (k+c) d f = available k d f + c := by unfold available; grind
theorem higherDrop (k d f c : Rat) :
    available k (d+c) f = available k d f + c := by unfold available; grind
theorem dropSub (k d f : Rat) :
    available k d f - available k (-d) f = 2*d := by unfold available; grind
theorem cross (d f c a b e : Rat) :
    ((a-b)-(d-f))-((e-b)-(c-f))=(a-e)-(d-c) := by grind
theorem offset (d f c k : Rat) :
    (d+k)-(f+k)=d-f ∧ (c+k)-(f+k)=c-f := by grind
theorem indexCancellation (n j t : Rat) :
    (n-1+t)-(j-1)+1 = n+t-j+1 := by grind
theorem oneOff (n j t : Rat) :
    ((n-1+t)-(j-1)+1)-((n-1+t)-j+1)=1 := by grind
theorem inversion (n i j : Rat) : (n-i+1)-(n-j+1)=j-i := by grind
theorem route (s x k b : Rat) : b-s=(x-s)+(k-s)+(b-x-k+s) := by grind
theorem removal (s x k b : Rat) : (b-k)-(x-s)=b-x-k+s := by grind
theorem margin (a b c d : Rat) : (a-b)-(c-d)=(a-c)-(b-d) := by grind
#print axioms summit
#print axioms alias
#print axioms higherDrop
#print axioms dropSub
#print axioms cross
#print axioms offset
#print axioms indexCancellation
#print axioms oneOff
#print axioms inversion
#print axioms route
#print axioms removal
#print axioms margin
end Roles
