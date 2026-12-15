/- Exact contracts for a proposed gate, not observations about installed models.
   A left rotation acts separately on each head's output coordinates. -/
namespace MixedHub

abbrev Query (d : Nat) := Fin 8 → Fin d → Fin 1536 → Rat
abbrev Hub := Query 256 × Query 512 × Query 256

theorem typedRows : (8*256, 8*512, 8*256) = (2048, 4096, 2048) := by decide

theorem middleNotWindow : 8*512 ≠ 8*256 := by decide

def det (a b c d : Rat) := a*d - b*c

-- Reflection diag(1,-1) preserves the Euclidean norm, unlike its orientation.
theorem reflection (x y : Rat) :
    x*x + (-y)*(-y) = x*x + y*y ∧ det 1 0 0 (-1) = -1 ∧ det 1 0 0 (-1) ≠ 1 := by
  unfold det
  grind

-- Rotation by +90 degrees. s is the shared positive reciprocal RMS including ε.
theorem anisotropic (s : Rat) (hs : s > 0) :
    (-(3*s), 2*s) ≠ (-(2*s), 3*s) := by grind

theorem liveBias (b : Rat) : (6*b - 12*b)/18 = -b/3 := by grind
theorem balanced (b : Rat) : (6*b/6 - 12*b/12)/2 = 0 := by grind

-- In adapted coordinates the fitted span occupies the first r entries.
def flipAt {d : Nat} (i : Fin d) (x : Fin d → Rat) (j : Fin d) :=
  if j = i then -x j else x j

theorem isometry {d : Nat} (i : Fin d) (x : Fin d → Rat) (j : Fin d) :
    flipAt i x j * flipAt i x j = x j * x j := by
  unfold flipAt
  split <;> grind

-- r < d leaves at least a reflection in O(d); in SO(d) a single missing
-- coordinate may be fixed by orientation, so two free axes are needed.
theorem unobserved {r d : Nat} (h : r < d) :
    ∃ i : Fin d, (∀ x : Fin d → Rat, (∀ j : Fin d, r ≤ j.val → x j = 0) → flipAt i x = x)
      ∧ flipAt i (fun _ => 1) ≠ (fun _ => 1) := by
  refine ⟨⟨r,h⟩, ?_, ?_⟩
  · intro x hx
    funext j
    unfold flipAt
    split
    · subst j
      simp [hx ⟨r,h⟩ (by exact Nat.le_refl r)]
    · rfl
  · intro e
    have bad := congrFun e ⟨r,h⟩
    simp [flipAt] at bad
    grind

theorem twoFreeAxes : det (-1) 0 0 (-1) = 1 ∧ (-1 : Rat) ≠ 1 := by unfold det; grind

-- Right inverse action on a scalar eigendirection; no claim of exact interpolation.
theorem ridgeResidual (p t inv : Rat) :
    p - p * (1 - t*inv) = t * p * inv := by grind

theorem budgetNotResolution (u v : Rat) (h : v < u) : ¬ (u ≤ v) := by grind

-- A fixed-input recurrence with equal upstream steps stays equal through n.
theorem samePrefix {α : Type} (s t : Nat → α) (step : Nat → α → α) (n : Nat)
    (same : s 0 = t 0)
    (hs : ∀ i, i < n → s (i+1) = step i (s i))
    (ht : ∀ i, i < n → t (i+1) = step i (t i)) : s n = t n := by
  induction n with
  | zero => exact same
  | succ n ih =>
    rw [hs n (by omega), ht n (by omega), ih (fun i h => hs i (by omega)) (fun i h => ht i (by omega))]

end MixedHub

def main : IO Unit := do
  if (8*512 : Nat) != 4096 || MixedHub.det 1 0 0 (-1) != -1 ||
      (6*3 - 12*3 : Rat)/18 != -1 || (1208854 : Nat) ≤ 772411 then
    throw <| IO.userError "mixed hub gate failed"
  IO.println "MIXED_HUB_OK 2048 4096 2048 det=-1 bias=-1"

#eval main
