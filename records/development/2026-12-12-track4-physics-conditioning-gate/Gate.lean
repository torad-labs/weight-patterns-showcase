/- Exact coordinate identities. A shared hidden displacement is not a
   promise that either the suffix or its readout is affine. -/
namespace PhysicsGate
theorem transfer (p x y rest : Rat) : rest+p*x+p*(y-x)=rest+p*y := by grind
theorem role_exchange (p q x y : Rat) :
    p*y+q*x-(p*x+q*y) = (p-q)*(y-x) := by grind
theorem direct_and_mediated (stock live held : Rat) :
    live-stock = (live-held)+(held-stock) := by grind
theorem sum_window (a b c d : Rat) : a+b+c+d-a = b+c+d := by grind
theorem shift_iff (down friction : Rat) :
    (∃ c : Rat, down+c>0 ∧ friction+c<0) ↔ friction<down := by
  constructor
  · rintro ⟨c,h,k⟩; grind
  · intro h; refine ⟨-(down+friction)/2, ?_, ?_⟩ <;> grind
theorem shift_interval (d f c : Rat) :
    (d+c>0 ∧ f+c<0) ↔ (-d<c ∧ c< -f) := by grind
theorem shift_invariant (d f c : Rat) : (d+c)-(f+c)=d-f := by grind
theorem common_vector (d f c : Rat) :
    ((d+c)^2-(f+c)^2)-(d^2-f^2)=2*c*(d-f) := by grind
theorem donor_replacement (d f u v t : Rat) :
    ((d+t)-(f+t))-((d+u)-(f+v))=v-u := by grind
theorem slope_change (d f a b : Rat) : (a-b)-(d-f)=(a-d)-(b-f) := by grind
theorem coupled_pair (x y a b scale : Rat) :
    scale*(x+a)-scale*(y+b)=scale*(x-y)+scale*(a-b) := by grind
#print axioms transfer
#print axioms role_exchange
#print axioms direct_and_mediated
#print axioms sum_window
#print axioms shift_iff
#print axioms shift_interval
#print axioms shift_invariant
#print axioms common_vector
#print axioms donor_replacement
#print axioms slope_change
#print axioms coupled_pair
end PhysicsGate
