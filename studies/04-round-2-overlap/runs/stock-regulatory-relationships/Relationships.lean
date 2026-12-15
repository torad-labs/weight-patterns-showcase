/- Polynomial parts of the CPU diagnostic. All scales in the RMS readings are
   positive; the identities do not predict the observed sizes or signs. -/
namespace StockRegulation

-- 'inner' is the mean square of a projection after division by r.
-- A second RMS normalization absorbs that scalar except in its epsilon term.
theorem nested_head_energy (rSq S inner eps : Rat) (division : inner*rSq = S) :
    (inner+eps)*rSq = S+eps*rSq := by rw [Rat.add_mul, division]

-- A finite normalized displacement is a displacement at fixed divisor plus
-- the effect of changing the divisor, not an independent gate by itself.
theorem scaled_difference (k₀ k₁ x₀ x₁ : Rat) :
    k₁*x₁-k₀*x₀ = k₀*(x₁-x₀)+(k₁-k₀)*x₁ := by grind

-- Exact symmetric allocation of a change in a gated unit to its two factors.
theorem gate_up_difference (g₀ g₁ u₀ u₁ : Rat) :
    2*(g₁*u₁-g₀*u₀) = (g₁-g₀)*(u₁+u₀)+(g₁+g₀)*(u₁-u₀) := by grind

#print axioms nested_head_energy
#print axioms scaled_difference
#print axioms gate_up_difference
end StockRegulation
