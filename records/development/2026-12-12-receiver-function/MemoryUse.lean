/- A query contrast is not an absolute key preference. At fixed keys,
   score differences are log odds before any masking. After softmax, a
   positive common factor c on the other mass does not generally cancel. -/
namespace MemoryUse

theorem common_query_shift (q s k j : Rat) :
    ((q+s)*k-(q+s)*j)-(q*k-q*j)=s*(k-j) := by grind

theorem pulse_change (p p' v v' : Rat) :
    (p'*v'-p'*v)-(p*v'-p*v)=(p'-p)*(v'-v) := by grind

theorem reweight (a b u v : Rat) :
    a*u*(a+b)-a*(a*u+b*v)=a*b*(u-v) := by grind

theorem zero_if_key_blind (s k j : Rat) (h : k = j) :
    s*(k-j) = 0 := by grind

#print axioms common_query_shift
#print axioms pulse_change
#print axioms reweight
#print axioms zero_if_key_blind
end MemoryUse
