/- Post-hoc geometric accounting, not a claim that either mechanism is present.
   f00, f10, f01, f11 are finite response lengths in one common unit.
   Axis 1 replaces radius, axis 2 replaces unit direction. -/
namespace ConditionalRead
def radius (f00 f10 f01 f11 : Rat) := ((f10-f00)+(f11-f01))/2
def direction (f00 f10 f01 f11 : Rat) := ((f01-f00)+(f11-f10))/2
theorem total (a b c d : Rat) : radius a b c d + direction a b c d = d-a := by
  unfold radius direction; grind
theorem purely_radial (a b : Rat) : direction a b a b = 0 := by
  unfold direction; grind
theorem purely_directional (a b : Rat) : radius a a b b = 0 := by
  unfold radius; grind
#print axioms total
#print axioms purely_radial
#print axioms purely_directional
end ConditionalRead
