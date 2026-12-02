import Mathlib

/-!
# OEIS A351259: Ufnarovski-Ahlander Conjecture 8 on infinite arithmetic-antiderivative chains

Source: https://oeis.org/A351259
Paper: Victor Ufnarovski and Bo Ahlander, How to Differentiate a Number, Journal of Integer
Sequences, Vol. 6 (2003), Article 03.3.4, Conjecture 8.
Credit: @retiredrats

OEIS A351259 studies iterations of the arithmetic derivative `x -> x'` (OEIS A003415) and cites
Conjecture 8 of Ufnarovski and Ahlander (2003): there exists an infinite sequence of pairwise
distinct natural numbers `a_0, a_1, a_2, ...` with `a_0 = 1` and `a_{n+1}' = a_n` for all `n >= 0`.

Conventions:
* The arithmetic derivative `arithDeriv : ℕ -> ℕ` satisfies `arithDeriv 0 = 0`, `arithDeriv 1 = 0`,
  `arithDeriv p = 1` for prime `p`, and the Leibniz rule `arithDeriv (a * b) = arithDeriv a * b +
  a * arithDeriv b`, explicitly given for `n >= 1` by
  `sum_{p | n, p prime} v_p(n) * (n / p)`.
* Sanity check on the initial chain from Ufnarovski-Ahlander: `7' = 1`, `10' = 7`, `25' = 10`,
  `46' = 25`, `129' = 46`, `170' = 129`, `501' = 170`, `414' = 501`.
-/

open scoped BigOperators

namespace OMA.S_oeis_a351259

/-- The arithmetic derivative `n'` (OEIS A003415): `0' = 0`, `1' = 0`, and for `n >= 1`,
`n' = sum_{p in n.primeFactors} (n.factorization p) * (n / p)`. -/
def arithDeriv (n : ℕ) : ℕ :=
  ∑ p ∈ n.primeFactors, n.factorization p * (n / p)

/-- Ufnarovski-Ahlander Conjecture 8 (2003), cited in OEIS A351259: there exists an infinite
sequence of pairwise distinct natural numbers starting at `1` in which each term is the arithmetic
derivative of the next. -/
theorem main :
    ∃ a : ℕ → ℕ, Function.Injective a ∧ a 0 = 1 ∧
      ∀ n : ℕ, arithDeriv (a (n + 1)) = a n := by
  sorry

end OMA.S_oeis_a351259
