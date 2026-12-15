/- Exact coordinate identities for the recorded finite changes. Summing over
   components preserves these identities. No smoothness or behavior premise. -/
namespace Receiving
def response (f : Rat → Rat) (x s : Rat) := f (x+s)-f x

theorem fixed_pulse (f : Rat → Rat) (x y s : Rat) :
    response f y s - response f x s = (f (y+s)-f (x+s))-(f y-f x) := by
  unfold response; grind

theorem affine (a b x y s : Rat) :
    response (fun t => a*t+b) x s = response (fun t => a*t+b) y s := by
  unfold response; grind

theorem residual (f : Rat → Rat) (x s : Rat) :
    response (fun t => t+f t) x s = s+response f x s := by
  unfold response; grind

theorem polarization (x y z : Rat) :
   (y-x)^2+(z-x)^2-(y-z)^2 = 2*(y-x)*(z-x) := by grind

theorem centered (v w m : Rat) : (v-m)-(w-m) = v-w := by grind

theorem parallel_error (v u k : Rat) :
   (v - k*u)^2 = v*v - 2*k*(v*u) + k*k*(u*u) := by grind

theorem residual_energy (s r : Rat) :
   (s+r)^2 - s^2 - r^2 = 2*s*r := by grind

theorem shared_shift (x y s : Rat) : (x+s)-(y+s) = x-y := by grind

theorem norm_split (p dp a b : Rat) :
   b*(p+dp)-a*p = b*dp+(b-a)*p := by grind

#print axioms fixed_pulse
#print axioms affine
#print axioms residual
#print axioms polarization
#print axioms centered
#print axioms parallel_error
#print axioms residual_energy
#print axioms shared_shift
#print axioms norm_split
end Receiving
