/- Local, exact identities only. No assumption that a role can be
   implemented at new inputs by a shared weight matrix. -/
namespace Query
def pick (use : Bool) (own mate : Rat) := if use then mate else own

theorem unchanged_elsewhere (write : Rat → Rat) (own mate : Rat) :
    write (pick false own mate) = write own := by rfl

theorem clamp_equal_query (a b k₁ k₂ : Rat) :
    pick true a b * k₁ - pick true a b * k₂ = b * (k₁-k₂) := by
  simp [pick]; grind

theorem two_backgrounds (a b c d : Rat) :
    (a-b)-(c-d) = (a-c)-(b-d) := by grind

theorem crossed (base prior joint direct : Rat) :
    joint-base = (prior-base) + (direct-base) + (joint-prior-direct+base) := by grind

theorem split_read (p t v w : Rat) :
    t*w - p*v = (t-p)*v + t*(w-v) := by grind

theorem softmax_pair (p x y : Rat) :
    p*x + (1-p)*y - y = p*(x-y) := by grind

theorem causality (f : Rat → Rat) (x y : Rat) (independent : ∀ a b, f a = f b) :
    f y - f x = 0 := by rw [independent y x]; grind

/- A finite linear functional vanishes on the proposed span. An interval bound
   on its rounding error can rule out even an unobserved pre-round solution. -/
theorem outside {n : Nat} (test : (Fin n → Rat) → Rat) (span : (Fin n → Rat) → Prop)
    (d y : Fin n → Rat) (e : Rat)
    (ann : ∀ z, span z → test z = 0)
    (box : test d - test y ≤ e) (sep : e < test d) : ¬ span y := by
  intro h
  have hz := ann y h
  grind

theorem omitted_layer (delta approx : Rat) (h : approx = 0) :
    (delta-approx)*(delta-approx) = delta*delta := by rw [h]; grind

theorem different_lifts (p c r m : Rat) (h : 0 < m)
    (a b : Rat) (h1 : a*m = p*c) (h2 : b*m = p*(c+r)) :
    (b-a)*m = p*r := by grind

end Query
