/- Exact coordinate identities. Summation over the true residual basis preserves them.
   They define controls, not experimental evidence of a changed relationship. -/
namespace DistributedRegulation
theorem pair_energy (a f : Rat) : (a+f)*(a+f)-a*a-f*f = 2*a*f := by grind
theorem three_writes (a f p : Rat) :
    (a+f+p)*(a+f+p) = a*a+f*f+p*p+2*(a*f+a*p+f*p) := by grind
def mixed (b u v uv : Rat) := uv-u-v+b
theorem conditional_effect (b u v uv : Rat) :
    (uv-u)-(v-b)=mixed b u v uv := by unfold mixed; grind
theorem additive_receiver (b u v : Rat) :
    mixed b (b+u) (b+v) (b+u+v) = 0 := by unfold mixed; grind
#print axioms pair_energy
#print axioms three_writes
#print axioms conditional_effect
#print axioms additive_receiver
end DistributedRegulation
