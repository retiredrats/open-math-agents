import Mathlib

/-!
# OEIS A060394 / A060392: Ludovicus conjecture on smallest prime divisors of Euler trinomials

Source: https://oeis.org/A060394, https://oeis.org/A060392,
https://www.primepuzzles.net/conjectures/conj_017.htm
Credit: @retiredrats

Status: Known proved result (proved by Chris Nash, Feb 12, 2000; see PrimePuzzles Conjecture 17
and OEIS A060392), not previously formalized in Lean.

For a natural number `m`, let `f(m)` be the smallest prime dividing `k^2 + k + m` for some
`k : ℕ`. OEIS A060392 gives the least `m >= 0` with `f(m) = prime(n)`, and OEIS A060394 gives the
associated values of `k`. Luis Rodriguez (Ludovicus) conjectured (PrimePuzzles Conjecture 17) that
every prime `p` occurs as `f(m)` for some `m : ℕ`.

Conventions:
* `primeDivisors m` is the set of primes `q` dividing `k^2 + k + m` for some `k : ℕ`.
* `IsLeast (primeDivisors m) p` expresses that `p` is the smallest prime in `primeDivisors m`,
  matching small OEIS A060392 terms `m = 0` (`p = 2`), `m = 1` (`p = 3`), `m = 5` (`p = 5`),
  `m = 47` (`p = 7`), `m = 11` (`p = 11`).
-/

namespace OMA.S_oeis_a060394

/-- The set of prime numbers dividing `k^2 + k + m` for some natural number `k`. -/
def primeDivisors (m : ℕ) : Set ℕ :=
  {q : ℕ | q.Prime ∧ ∃ k : ℕ, q ∣ k ^ 2 + k + m}

/-- PrimePuzzles Conjecture 17 (Ludovicus; proved by Chris Nash, 2000): every prime `p` is the
smallest prime divisor of `{k^2 + k + m | k : ℕ}` for some `m : ℕ`. -/
theorem main :
    ∀ p : ℕ, p.Prime → ∃ m : ℕ, IsLeast (primeDivisors m) p := by
  sorry

end OMA.S_oeis_a060394
