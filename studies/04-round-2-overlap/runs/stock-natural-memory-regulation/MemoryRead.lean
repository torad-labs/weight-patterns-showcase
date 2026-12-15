/- Let s be a fixed old slot's probability before adding a new slot and a
   the new probability. Renormalizing the old mass by (1-a) yields the old
   value pulse multiplied by that scalar, independently of the new value. -/
namespace MemoryRead
theorem pulse (b newVal oldVal delta s a : Rat) :
   ((1-a)*(b+s*(oldVal+delta))+a*newVal) - ((1-a)*(b+s*oldVal)+a*newVal)
     = (1-a)*s*delta := by grind
theorem between_heads (u v r t : Rat) : r*u+t*v-r*(u+v) = (t-r)*v := by grind
theorem common_scalar_det (u v c : Rat) : u*(c*v)-v*(c*u)=0 := by grind
#print axioms pulse
#print axioms between_heads
#print axioms common_scalar_det
end MemoryRead
