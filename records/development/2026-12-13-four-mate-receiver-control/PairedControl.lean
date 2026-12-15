/- Pure arithmetic for a paired 2 x 2 diagnostic. Each equality on Rat may
   be applied independently to each coordinate. No model or physical
   identification assumption is a conclusion of these statements. -/
namespace PairedControl

def cross (b d r j : Rat) : Rat := j - d - r + b

theorem parallel_edges (b d r j : Rat) :
    (j - r) - (d - b) = cross b d r j ∧
    (j - d) - (r - b) = cross b d r j := by
  unfold cross; grind

theorem retain_levels (b d r j : Rat) :
    b + (d - b) + (r - b) + cross b d r j = j := by
  unfold cross; grind

theorem offset_blind (b d r j c : Rat) :
    (d + c) - (b + c) = d - b ∧
    (r + c) - (b + c) = r - b ∧
    cross (b+c) (d+c) (r+c) (j+c) = cross b d r j := by
  unfold cross; grind

theorem role_by_input (a0 ad ar aj b0 bd br bj : Rat) :
    ((ad-a0)-(ar-a0)) - ((bd-b0)-(br-b0)) =
      ((aj-ar)-(aj-ad)) - ((bj-br)-(bj-bd)) ∧
    ((ad-a0)-(ar-a0)) - ((bd-b0)-(br-b0)) = (ad-bd)-(ar-br) := by
  grind

theorem additive_nuisance (ad ar bd br x y u v : Rat) :
    ((ad+x+u)-(ar+x+v)) - ((bd+y+u)-(br+y+v)) =
      (ad-ar)-(bd-br) := by
  grind

theorem crossed_axes_can_agree (b d r j : Rat) :
    cross b r d j = cross b d r j ∧
    (r-d) = -(d-r) := by
  unfold cross; grind

theorem cochange (a r h : Rat) :
    ((a+h) - r) - (a-r) = h ∧
    (a - (r+h)) - (a-r) = -h ∧
    (a+h) - (r+h) = a-r ∧
    cross (a-r) (a+h-r) (a-(r+h)) (a+h-(r+h)) = 0 := by
  unfold cross; grind

theorem two_levels_not_one (a r c : Rat) (hc : c ≠ 0) :
    (a+c)-(r+c) = a-r ∧ a+c ≠ a ∧ r+c ≠ r := by
  grind

theorem candidate_change (s0 s1 t0 t1 : Rat) :
    (t1-t0)-(s1-s0) = (t1-s1)-(t0-s0) := by
  grind

theorem crossing_account (b x p s xp xs ps allOn : Rat) :
    allOn - b =
      (x-b) + (p-b) + (s-b) +
      cross b x p xp + cross b x s xs + cross b p s ps +
      (allOn - xp - xs - ps + x + p + s - b) := by
  unfold cross; grind

theorem write_exchange (base moved held imported : Rat) :
    (moved - held) - (imported - base) =
    (moved - imported) - (held - base) := by
  grind

theorem square_witness :
    let k : Int := 40
    let h : Int := 5 * 10
    let a := k + 2*h - 24
    let r := 2*h
    2*k = 5*4*4 ∧ a = 116 ∧ r = 100 ∧
    a-r = 16 ∧ a+h-r = 66 ∧ a-(r+h) = -34 ∧ a+h-(r+h) = 16 := by
  decide

#print axioms parallel_edges
#print axioms retain_levels
#print axioms offset_blind
#print axioms role_by_input
#print axioms additive_nuisance
#print axioms crossed_axes_can_agree
#print axioms cochange
#print axioms two_levels_not_one
#print axioms candidate_change
#print axioms crossing_account
#print axioms write_exchange
#print axioms square_witness
end PairedControl
