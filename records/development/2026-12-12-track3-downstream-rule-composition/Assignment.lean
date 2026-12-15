/- At fixed presentation orders, cells are indexed by binding u,
   rule mapping v, request j. Action is u xor v xor j; 1 means right. -/
namespace Assignment
def triple (a b c d e f g h : Rat) := (b-a)+(c-d)+(e-f)+(h-g)
theorem noCue (a c e g : Rat) : triple a a c c e e g g = 0 := by unfold triple; grind
theorem noMap (a b e f : Rat) : triple a b a b e f e f = 0 := by unfold triple; grind
theorem noBinding (a b c d : Rat) : triple a b c d a b c d = 0 := by unfold triple; grind
theorem pureAction (l r : Rat) : triple l r r l r l l r = 4*(r-l) := by unfold triple; grind
theorem fixedDonor (x y w : Rat) : (y+w)-(x+w)=y-x := by grind
#print axioms noCue
#print axioms noMap
#print axioms noBinding
#print axioms pureAction
#print axioms fixedDonor
end Assignment
