/- Four corners of the assignment-by-request table, in one common
   printed-row coordinate. These statements say nothing about the model. -/
namespace Cross
def four (a b c d : Rat) := a-b-c+d

theorem cancelOffsets (a b c d u v s t : Rat) :
    four (a+u+s) (b+u+t) (c+v+s) (d+v+t) = four a b c d := by
  unfold four; grind

theorem response (a b c d : Rat) : four a b c d = (d-c)-(b-a) := by
  unfold four; grind

theorem reverseRows (a b c d : Rat) :
    four (-a) (-b) (-c) (-d) = -(four a b c d) := by unfold four; grind

theorem change (a b c d w x y z : Rat) :
    four w x y z - four a b c d = four (w-a) (x-b) (y-c) (z-d) := by
  unfold four; grind

-- With the first gap supposed to be positive and the other negative,
-- directional change alone need not overcome their common displacement.
theorem bothLevels (a b : Rat) :
    (a > 0 ∧ b < 0) ↔ (a-b > a+b ∧ a-b > -(a+b)) := by grind

theorem hidesFailure : four 2 1 1 2 > 0 ∧ ¬ ((1 : Rat) < 0) := by
  unfold four; grind
#print axioms cancelOffsets
#print axioms response
#print axioms reverseRows
#print axioms change
#print axioms bothLevels
#print axioms hidesFailure
end Cross
