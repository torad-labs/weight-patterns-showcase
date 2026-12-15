/- Four abstract roles, in their order AFTER move two, not the initial names.
   The bystander is 1, anchor 2. The mover may start before or after the anchor.
   These equations concern the stimulus design, not a learned weight change. -/
namespace Roles

def insertAt (xs : List Nat) (i x : Nat) : List Nat :=
  xs.take i ++ [x] ++ xs.drop i

def move (xs : List Nat) (who anchor : Nat) (behind : Bool) : List Nat :=
  let rest := xs.erase who
  insertAt rest (rest.idxOf anchor + behind.toNat) who

def start : List Nat := [0,1,2,3]

-- Replaying move 1 and 2 for the two original templates, in initial name coordinates.
theorem templateOne : move [0,2,1,3] 1 0 false = [1,0,2,3] := by decide
theorem templateTwo : move [1,0,2,3] 3 1 false = [3,1,0,2] := by decide

def actor (fromFront : Bool) := if fromFront then 0 else 3
def finish (f b : Bool) := move start (actor f) 2 b
def ask (xs : List Nat) (second : Bool) : Bool := decide (xs.idxOf 1 = second.toNat)
def oldIndex (f b : Bool) :=
  insertAt (start.erase (actor f)) (start.idxOf 2 + b.toNat) (actor f)

theorem outcomes :
    finish true true = [1,2,0,3] ∧ finish true false = [1,0,2,3] ∧
    finish false true = [0,1,2,3] ∧ finish false false = [0,1,3,2] := by decide

theorem bystander_unmentioned (f : Bool) :
    actor f ≠ 1 ∧ actor f ≠ 2 ∧ (2 : Nat) ≠ 1 := by cases f <;> decide

theorem before_and_after_change_order (f : Bool) :
    finish f true ≠ finish f false := by cases f <;> decide

theorem live_position (f b : Bool) :
    (finish f b).idxOf 1 = (!f).toNat := by cases f <;> cases b <;> decide

theorem only_ordinal_is_enough_on_original (second : Bool) :
    ask (finish true true) second = !second ∧
    ask (oldIndex true true) second = !second ∧
    finish true true ≠ oldIndex true true := by cases second <;> decide

theorem moving_other_side_reverses_check (b second : Bool) :
    ask (finish false b) second = !(ask (finish true b) second) := by
  cases b <;> cases second <;> decide

theorem ordinal_only_cannot_pass_square (rule : Bool → Bool) (b second : Bool) :
    ¬ (rule second = ask (finish true b) second ∧
       rule second = ask (finish false b) second) := by
  rw [moving_other_side_reverses_check]
  cases (ask (finish true b) second) <;> simp

theorem stale_index_alias :
    oldIndex true false = finish true true ∧
    oldIndex true true = [1,2,3,0] ∧
    oldIndex false false = finish false false ∧
    oldIndex false true = finish false true := by decide

-- A four-corner scalar response loses a common offset. Applied per coordinate.
def interaction (w x y z : Rat) := (z-y)-(x-w)
theorem common_offset (w x y z c : Rat) :
    interaction (w+c) (x+c) (y+c) (z+c) = interaction w x y z := by
  unfold interaction; grind

-- Blocking the true change along with the nuisance change can always make
-- a difference-only diagnostic appear ideal.
theorem collapse (k : Rat) : interaction k k k k = 0 := by unfold interaction; grind

end Roles
