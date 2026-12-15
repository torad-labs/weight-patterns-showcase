/- Each column of a linear action: L is an interpolating lift (J L = I).
   At unseen inputs the two lifts differ by the unobserved action of d. -/
namespace Extension

abbrev Vec (n : Nat) := Fin n → Rat
def sub {n} (x y : Vec n) : Vec n := fun i => x i - y i
def add {n} (x y : Vec n) : Vec n := fun i => x i + y i
def near {n m} (L : Vec m → Vec n) (J : Vec n → Vec m)
    (d : Vec n) (y : Vec m) : Vec n := add d (L (sub y (J d)))

theorem same_fit {n m} (L : Vec m → Vec n) (J : Vec n → Vec m)
    (lin : ∀ v w, J (add v w) = add (J v) (J w))
    (interp : ∀ y, J (L y) = y) (d : Vec n) (y : Vec m) :
    J (near L J d y) = y ∧ J (L y) = y := by
  unfold near
  rw [lin, interp, interp]
  refine ⟨?_,rfl⟩
  funext i; unfold add sub; grind

theorem complement {n m} (L : Vec m → Vec n) (J : Vec n → Vec m)
    (lin : ∀ v w, L (sub v w) = sub (L v) (L w))
    (d : Vec n) (y : Vec m) :
    sub (near L J d y) (L y) = sub d (L (J d)) := by
  unfold near
  rw [lin]
  funext i; unfold sub add; grind

theorem kernel {n m} (L : Vec m → Vec n) (J : Vec n → Vec m)
    (lin : ∀ v w, J (sub v w) = sub (J v) (J w))
    (interp : ∀ y, J (L y) = y) (d : Vec n) :
    ∀ i, J (sub d (L (J d))) i = 0 := by
  rw [lin, interp]; intro i; unfold sub; grind

/- Orthogonality of a lifted correction u to feasible variations h,
   stated in metric coordinates. No assertion about viability on new inputs. -/
theorem closest_change {n} (distanceSq : Vec n → Rat)
    (d u h : Vec n) (perp : distanceSq (add u h) = distanceSq u + distanceSq h)
    (hpos : 0 < distanceSq h) :
    distanceSq (sub (add d u) d) < distanceSq (sub (add (add d u) h) d) := by
  have p : sub (add d u) d = u := by funext i; unfold add sub; grind
  have q : sub (add (add d u) h) d = add u h := by funext i; unfold add sub; grind
  rw [p,q,perp]; grind

theorem neither_order (a : Rat) (hp : 0 < a*a) :
    (a-a)*(a-a) < (0-a)*(0-a) ∧ (0-0)*(0-0) < (a-0)*(a-0) := by grind

end Extension
