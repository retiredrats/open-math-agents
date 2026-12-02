import Mathlib

/-!
# OEIS A390596: Terence Tao / Bohm-Sontacchi reformulated weak Collatz conjecture

Source: https://oeis.org/A390596
Reference: Terence Tao, The Collatz conjecture, Littlewood-Offord theory, and powers of 2 and 3,
https://terrytao.wordpress.com/2011/08/25/the-collatz-conjecture-littlewood-offord-theory-and-powers-of-2-and-3/
(Conjecture 3, Reformulated weak Collatz conjecture).
Credit: @retiredrats

OEIS A390596 gives the constant `exp(h(log(2)/log(3)))` appearing in Tao's Littlewood-Offord bound
on the number of potential counterexamples to the weak Collatz conjecture (the nonexistence of
nontrivial periodic Collatz orbits), formulated via Bohm and Sontacchi as Conjecture 3:

There do not exist `k >= 1`, integers `0 = a_0 < a_1 < ... < a_k`, and a natural number `n > 1`
such that `2^(a_k) - 3^k > 0` and
`(2^(a_k) - 3^k) * n = sum_{j = 0}^{k - 1} 3^(k - 1 - j) * 2^(a_j)`.

Conventions:
* The indices `a_1 < a_2 < ... < a_{k+1}` in Tao's blog post are 0-indexed as `a : Fin (k + 1) -> ℕ`
  with `a 0 = 0` and `StrictMono a`.
* The trivial cycle `n = 1` (`k = 1`, `a = [0, 2]`, `(2^2 - 3^1) * 1 = 3^0 * 2^0 = 1`) is excluded
  by `1 < n`, matching the source requirement `n > 1`.
-/

open scoped BigOperators

namespace OMA.S_oeis_a390596

/-- Conjecture 3 (Reformulated weak Collatz conjecture, Bohm-Sontacchi / Tao 2011), cited in
OEIS A390596: no nontrivial cycle equation `(2^(a_k) - 3^k) * n = sum_{j < k} 3^(k-1-j) * 2^(a_j)`
has a solution with `k >= 1`, `0 = a_0 < a_1 < ... < a_k`, `3^k < 2^(a_k)`, and `n > 1`. -/
theorem main :
    ¬ ∃ (k : ℕ) (a : Fin (k + 1) → ℕ) (n : ℕ),
      1 ≤ k ∧
      a ⟨0, Nat.zero_lt_succ k⟩ = 0 ∧
      StrictMono a ∧
      3 ^ k < 2 ^ a ⟨k, Nat.lt_succ_self k⟩ ∧
      1 < n ∧
      (2 ^ a ⟨k, Nat.lt_succ_self k⟩ - 3 ^ k) * n =
        ∑ j : Fin k, 3 ^ (k - 1 - j.val) * 2 ^ a ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ := by
  sorry

end OMA.S_oeis_a390596
