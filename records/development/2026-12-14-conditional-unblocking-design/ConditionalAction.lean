/- Exact finite-coordinate identities. M is a symmetric, positive definite
   input metric, not an assumption about unseen prompts. A certificate is
   sufficient; existence of a useful nonzero innovation is not assumed. -/
namespace ConditionalAction

abbrev V (n : Nat) := Fin n → Rat
def total : {n : Nat} → V n → Rat
  | 0, _ => 0
  | n+1, f => total (fun i : Fin n => f i.castSucc) + f (Fin.last n)

def dot {n : Nat} (x y : V n) := total (fun i => x i * y i)
def mix {n : Nat} (a : Rat) (x y : V n) : V n := fun i => a * x i + y i
def scale {n : Nat} (a : Rat) (x : V n) : V n := fun i => a * x i

theorem linear : ∀ {n : Nat} (x y z : V n) (a : Rat),
    dot (mix a x y) z = a * dot x z + dot y z
  | 0, _, _, _, a => by show (0 : Rat) = a * 0 + 0; grind
  | n+1, x, y, z, a => by
      have h := linear (fun i : Fin n => x i.castSucc)
        (fun i => y i.castSucc) (fun i => z i.castSucc) a
      unfold dot mix at h ⊢
      rw [total, total, total]
      grind

theorem symmetric {n : Nat} (x y : V n) : dot x y = dot y x := by
  unfold dot
  apply congrArg total
  funext i
  grind

theorem scaling {n : Nat} (a : Rat) (x y : V n) :
    dot (scale a x) y = a * dot x y := by
  have h := linear x y y a
  have k := linear (scale a x) y y 1
  have e : mix 1 (scale a x) y = mix a x y := by
    funext i; unfold mix scale; grind
  rw [e] at k
  grind

structure Metric (n : Nat) where
  act : V n → V n
  lin : ∀ a u v, act (mix a u v) = mix a (act u) (act v)
  symm : ∀ u v, dot u (act v) = dot v (act u)
  pos : ∀ u, (∃ i, u i ≠ 0) → 0 < dot u (act u)

def cost {n} (M : Metric n) (q : V n) := dot q (M.act q)

/- M q = x - C b. The vector c = C b belongs to the control span;
   q and every admissible variation are orthogonal to it. -/
theorem innovation_energy {n} (M : Metric n) (x q c : V n)
    (hk : M.act q = mix (-1) c x) (hc : dot q c = 0) :
    cost M q = dot q x ∧ ((∃ i, q i ≠ 0) → 0 < dot q x) := by
  have e : cost M q = dot q x := by
    unfold cost
    rw [hk, symmetric, linear, symmetric c q, symmetric x q, hc]
    grind
  exact ⟨e, fun hn => e ▸ M.pos q hn⟩

theorem prescribed_action {n} (x q : V n) (a b : Rat)
    (h : a * dot q x = b) :
    dot (scale a q) x = b ∧ ∀ v, dot q v = 0 → dot (scale a q) v = 0 := by
  rw [scaling, h]
  exact ⟨rfl, fun v hv => by rw [scaling, hv]; grind⟩

/- Each output coordinate independently. A competing row is a q + v.
   Thus cost = b² / (q·x) at the minimum, and the excess is strict. -/
theorem minimum_cost {n} (M : Metric n) (x q c v : V n) (a b : Rat)
    (hk : M.act q = mix (-1) c x) (hc : dot q c = 0)
    (hb : a * dot q x = b) (hv : dot v x = 0) (hp : dot v c = 0) :
    cost M (mix a q v) = a * b + cost M v ∧
    ((∃ i, v i ≠ 0) → a * b < cost M (mix a q v)) := by
  have he := (innovation_energy M x q c hk hc).1
  have h0 : dot v (M.act q) = 0 := by
    rw [hk, symmetric, linear, symmetric c v, symmetric x v, hp, hv]; grind
  have heq : cost M (mix a q v) = a * b + cost M v := by
    unfold cost at he ⊢
    rw [linear, M.symm q, M.symm v (mix a q v), linear, linear,
        M.symm q v, h0, he]
    grind
  refine ⟨heq, fun hn => ?_⟩
  rw [heq]
  have hpos := M.pos v hn
  unfold cost
  grind

/- If ALL the covariance rows are hard-null controls, the Mahalanobis
   term adds nothing beyond the isotropic ridge. The same calculation
   applies row-by-row to a matrix. -/
theorem redundant_moment {n} (w : V n) (z : V n) (ridge : Rat)
    (hc : dot w z = 0) :
    dot w (mix ridge w z) = ridge * dot w w := by
  rw [symmetric, linear, symmetric z w, hc]; grind

theorem conflict_in_span {n} (w x c : V n) (h : x = c)
    (hc : dot w c = 0) (b : Rat) (hb : b ≠ 0) : dot w x ≠ b := by
  rw [h,hc]; exact Ne.symm hb

/- Removing a component along C and then along F can reintroduce C. -/
theorem sequential_leak {n} (u f c : V n) (b : Rat) (h : dot u c = 0) :
    dot (mix (-b) f u) c = -(b * dot f c) := by
  rw [linear, h]; grind

theorem dependent_requests {n} (w x y : V n) (a b c : Rat)
    (h : y = scale a x) (hx : dot w x = b) (hy : dot w y = c) :
    c = a * b := by
  rw [h, symmetric, scaling, symmetric x w, hx] at hy
  exact hy.symm

/- A rounded row has an additive action error even at a protected input. -/
theorem rounded_action {n} (q e v : V n) (a : Rat) (h : dot q v = 0) :
    dot (mix a q e) v = dot e v := by rw [linear, h]; grind

/- Block elimination for the coupled normal system. Maps need not be
   diagonal or commute. O0 solves A O0 = b, A Tq = B q. -/
theorem coupled_schur {n m} (A : V n → V n) (B : V m → V n)
    (Bt : V n → V m) (D : V m → V m) (o₀ t b : V n) (q d : V m)
    (la : A (mix (-1) t o₀) = mix (-1) (A t) (A o₀))
    (lb : Bt (mix (-1) t o₀) = mix (-1) (Bt t) (Bt o₀))
    (ho : A o₀ = b) (ht : A t = B q)
    (hs : ∀ i, D q i - Bt t i = d i - Bt o₀ i) :
    (∀ i, A (mix (-1) t o₀) i + B q i = b i) ∧
    (∀ i, Bt (mix (-1) t o₀) i + D q i = d i) := by
  rw [la, lb, ho, ht]
  constructor
  · intro i; unfold mix; grind
  · intro i; have h := hs i; unfold mix; grind

/- Realized improvement of the *quadratic model*, not the nonlinear run.
   At the O-only solution the linear term for O vanishes. -/
theorem conditional_gain (q t b c d : Rat) (h : d*q - c*t = b) :
    (2*b*q - (d*q*q - c*t*q)) = b*q := by grind

/- A held-prefix endpoint derivative misses the earlier-position path
   through the last freshly formed bank. One component of the chain rule. -/
theorem prefix_term (own earlier bank readout : Rat) :
    (own + readout * (bank * earlier)) - own = readout * bank * earlier := by grind

/- The finite donor gap is used only as a probe: a joint response can
   differ from the sum of two separate, otherwise identical trials. -/
theorem interaction (base q o joint : Rat) :
    (joint - o) - (q - base) = (joint - q) - (o - base) := by grind

theorem small_witness :
    let c : V 2 := fun i => if i.val = 0 then 1 else 0
    let f : V 2 := fun _ => 1
    let u : V 2 := fun i => if i.val = 0 then 0 else 2
    dot u c = 0 ∧ dot (mix (-1) f u) f = 0 ∧ dot (mix (-1) f u) c = -1 := by
  simp [dot, mix, total, Fin.last] <;> grind

end ConditionalAction
