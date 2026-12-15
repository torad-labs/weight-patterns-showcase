/- Scalar coefficients in a finite expansion, over the rationals. Positive RMS
   divisors are fixed when attributing a read. No claim of linear attention,
   an identity across re-normalization, or a behavioral theorem. -/
namespace Relay
-- A path from one input feature, via a value and an output coordinate, to
-- one unrotated query coordinate and the key of the same input feature.
theorem contract (q gi go o v k : Rat) :
    k * (q * (gi * (go * (o * v)))) = (q * gi * go * o) * (k * v) := by grind

def dot (a b u v : Rat) := a*u + b*v

-- Shift the positional phase onto the stored key, in each RoPE plane.
theorem phase (a b u v c s : Rat) :
    dot (c*a-s*b) (s*a+c*b) u v = dot a b (c*u+s*v) (c*v-s*u) := by
  unfold dot; grind

-- K is already rotated to the query frame. Pairwise pressure is a logit
-- difference, not a difference of probabilities.
def margin (q k l : Rat) := q*k - q*l

theorem source_path (q gi go o a v k l : Rat) :
    margin (q*(gi*(go*(o*(a*v))))) k l = a*v*o*go*gi*q*(k-l) := by
  unfold margin; grind

theorem add_path (x y k l : Rat) :
    margin (x+y) k l = margin x k l + margin y k l := by
  unfold margin; grind

theorem fixed_table (x y k l : Rat) :
    margin x k l - margin y k l = margin (x-y) k l := by
  unfold margin; grind

-- Two slots, same continuation from each; swapping the payloads exposes
-- the product of source selection and destination discrimination.
theorem exchange (a b v w k l : Rat) :
    margin (a*v+b*w) k l - margin (a*w+b*v) k l =
      (a-b)*(v-w)*(k-l) := by unfold margin; grind

-- Isolate a finite change from any unmodelled path incl. re-normalization.
theorem residual (pred1 pred2 rest1 rest2 k l : Rat) :
    margin (pred1+rest1) k l - margin (pred2+rest2) k l =
    margin (pred1-pred2) k l + margin (rest1-rest2) k l := by
  unfold margin; grind

def crossed (a b c d : Rat) := (a-b)-(c-d)
theorem remove_main (a b c d i j m n : Rat) :
    crossed (a+i+m) (b+j+m) (c+i+n) (d+j+n) = crossed a b c d := by
  unfold crossed; grind

theorem sum_paths (xs : List Rat) (k l : Rat) :
    margin xs.sum k l = (xs.map (fun x => margin x k l)).sum := by
  induction xs with
  | nil => simp [margin]; grind
  | cons x xs ih => simp [add_path, ih]

-- The independent rule and operation permutations: changing the queried
-- item, its assignment or rule order changes the applicable row. Changing
-- only operation ownership changes the result without changing that row.
def slot (item assignment order : Bool) := xor (xor item assignment) order
theorem flips (i a r : Bool) :
    slot (!i) a r = !(slot i a r) ∧ slot i (!a) r = !(slot i a r) ∧
    slot i a (!r) = !(slot i a r) := by
  cases i <;> cases a <;> cases r <;> decide

theorem operation (i a r o : Bool) :
    xor (slot i a r) (xor r o) = xor (xor i a) o := by
  cases i <;> cases a <;> cases r <;> cases o <;> decide

#print axioms contract
#print axioms phase
#print axioms source_path
#print axioms add_path
#print axioms fixed_table
#print axioms exchange
#print axioms residual
#print axioms remove_main
#print axioms sum_paths
#print axioms flips
#print axioms operation
end Relay
