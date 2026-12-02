import Mathlib

/-!
# OEIS A131658: Krattenthaler-Rivoal optimality conjecture for mirror-map integrality

Source: https://oeis.org/A131658
Paper: C. Krattenthaler and T. Rivoal, On the integrality of the Taylor coefficients of mirror maps,
arXiv:0709.1432, Duke Math. J. 151(2) (2010), 175-218 (Theorem 3a and the accompanying optimality
conjecture in Section 1.1 / Section 5).
Credit: @retiredrats

For `n >= 1`, put
`A_n(z) = sum_{j >= 0} ((n * j)! / (j!)^n) * z^j`
and
`B_n(z) = sum_{j >= 0} ((n * j)! / (j!)^n) * (sum_{k = j + 1 .. n * j} 1 / k) * z^j`.
Then `u(n) = A131658(n)` is the largest positive integer `u` such that
`exp(B_n(z) / (u * A_n(z)))` has integral Taylor coefficients.

Krattenthaler and Rivoal proved (Theorem 3a with `k = 1`) that for `n >= 2`, `Omega_n * n!`
divides `u(n)`, where
`Omega_n = prod_{p <= n, p prime} p ^ min(2 + omega(p, n), v_p(H_n - 1))`,
`H_n = sum_{k = 1 .. n} 1 / k` is the `n`-th harmonic number, and `omega(p, n) = 1` if `p` is a
Wolstenholme prime (`v_p(H_{p-1}) >= 3`) or `n = +-1 (mod p)`, and `0` otherwise.
They conjectured that Theorem 3a with `k = 1` is optimal, i.e., `u(n) = Omega_n * n!` for all
`n >= 2`.

Conventions and verification:
* `quotCoeff n m` computes the `m`-th coefficient of `Q_n(z) = B_n(z) / A_n(z)` via the exact
  Cauchy-product recurrence using `A_n(0) = 1`.
* `expCoeff n u m` computes the `m`-th coefficient of `exp(Q_n(z) / u)` via the exact formal
  exponential ODE recurrence `E'(z) = (Q_n'(z) / u) * E(z)` with `E(0) = 1`.
* Verified in Python that `Omega_n * n!` matches `b131658.txt` for all `2 <= n <= 30`, including
  `n = 21` (`u(21) = 49380710400000` where `v_5(H_21 - 1) = 1`), and that `expCoeff n u` is
  integral for `u = u(n)` and non-integral for `2 * u(n)` and `3 * u(n)` on `2 <= n <= 8`.
-/

open scoped BigOperators

namespace OMA.S_oeis_a131658

/-- The `m`-th harmonic number `H_m = sum_{k=1}^m 1/k` as a rational number. -/
def harmonicQ (m : ℕ) : ℚ :=
  ∑ k ∈ Finset.range m, (1 : ℚ) / ((k + 1 : ℕ) : ℚ)

/-- The `j`-th coefficient `(n * j)! / (j!)^n` of `A_n(z)`. -/
def coeffA (n j : ℕ) : ℚ :=
  ((n * j).factorial : ℚ) / ((j.factorial : ℚ) ^ n)

/-- The `j`-th coefficient of `B_n(z)`. -/
def coeffB (n j : ℕ) : ℚ :=
  coeffA n j * (harmonicQ (n * j) - harmonicQ j)

/-- The `m`-th coefficient of `Q_n(z) = B_n(z) / A_n(z)` (note `coeffA n 0 = 1`). -/
def quotCoeff (n : ℕ) : ℕ → ℚ
  | m =>
    coeffB n m - ∑ j : Fin m, quotCoeff n j.val * coeffA n (m - j.val)
termination_by m => m
decreasing_by exact j.isLt

/-- The `m`-th coefficient of `exp(Q_n(z) / u)` for a positive natural number `u`. -/
def expCoeff (n u : ℕ) : ℕ → ℚ
  | 0 => 1
  | m + 1 =>
    (∑ j : Fin (m + 1),
      (((j.val + 1 : ℕ) : ℚ) * (quotCoeff n (j.val + 1) / (u : ℚ)) *
        expCoeff n u (m - j.val))) / ((m + 1 : ℕ) : ℚ)
termination_by m => m
decreasing_by omega

/-- Whether `exp(B_n(z) / (u * A_n(z)))` has all integral Taylor coefficients. -/
def HasIntegralExp (n u : ℕ) : Prop :=
  ∀ m : ℕ, (expCoeff n u m).den = 1

/-- The `p`-adic valuation `v_p(q)` of a rational number `q` (meaningful for `q != 0` and prime `p`). -/
def padicValQ (p : ℕ) (q : ℚ) : ℤ :=
  (q.num.natAbs.factorization p : ℤ) - (q.den.factorization p : ℤ)

/-- A prime `p` is a Wolstenholme prime if `v_p(H_{p-1}) >= 3`. -/
def IsWolstenholmePrime (p : ℕ) : Prop :=
  p.Prime ∧ (3 : ℤ) ≤ padicValQ p (harmonicQ (p - 1))

/-- The auxiliary indicator `omega(p, n)` from Krattenthaler-Rivoal Theorem 3a. -/
noncomputable def krOmegaInd (p n : ℕ) : ℤ :=
  by
    classical
    exact if IsWolstenholmePrime p ∨ p ∣ (n - 1) ∨ p ∣ (n + 1) then 1 else 0

/-- The rational factor `Omega_n` from Krattenthaler-Rivoal Theorem 3a. -/
noncomputable def krOmega (n : ℕ) : ℚ :=
  ∏ p ∈ (Finset.Icc 2 n).filter Nat.Prime,
    (p : ℚ) ^ (min (2 + krOmegaInd p n) (padicValQ p (harmonicQ n - 1)))

/-- Krattenthaler-Rivoal optimality conjecture (arXiv:0709.1432, Section 1.1): for every `n >= 2`,
the largest positive integer `u` such that `exp(B_n(z) / (u * A_n(z)))` has integral Taylor
coefficients equals `Omega_n * n!`. -/
theorem main :
    ∀ n : ℕ, 2 ≤ n →
      ∃ u : ℕ,
        (u : ℚ) = krOmega n * (n.factorial : ℚ) ∧
        IsGreatest {v : ℕ | 0 < v ∧ HasIntegralExp n v} u := by
  sorry

end OMA.S_oeis_a131658
