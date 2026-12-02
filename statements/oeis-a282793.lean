import Mathlib

/-!
# OEIS A282793: Riemann zeta zero overcounting indices and negative Re(zeta'(s))

Source: https://oeis.org/A282793 (Conjecture 1, Mats Granvik / Robert G. Wilson v, Feb 2017;
see also https://oeis.org/A282794 and https://oeis.org/A153815).
Credit: @retiredrats

OEIS A282793 lists indices `k >= 1` of nontrivial zeros `s_k` of the Riemann zeta function in the
upper half-plane (ordered by imaginary part `gamma_k = Im(s_k) > 0`) such that
`floor(gamma_k / (2 * pi) * log(gamma_k / (2 * pi * e)) + 7/8) - k + 1 = 1`.
OEIS A282794 lists indices `k >= 1` where this expression equals `-1`, and OEIS A153815 lists
indices `k >= 1` where `Re(zeta'(s_k)) < 0`.

Conjecture 1 of OEIS A282793 states that the union of A282793 and A282794 equals A153815.

Conventions:
* `zeroCount T`, `gam k`, and `Y k` follow the exact conventions of `statements/oeis-a282794.lean`,
  counting distinct nontrivial zeros `s` in the critical strip `0 < Re(s) < 1` with `0 < Im(s) <= T`
  and defining `gam k` as the `k`-th positive imaginary part of a nontrivial zero.
* Membership in A153815 at index `k` is expressed by the existence of a nontrivial zero `s` with
  `Im(s) = gam k` and `Re(deriv riemannZeta s) < 0`.
-/

namespace OMA.S_oeis_a282793

/-- Number of nontrivial zeros of the Riemann zeta function with `0 < Im(s) <= T`. -/
noncomputable def zeroCount (T : ℝ) : ℕ :=
  {s : ℂ | riemannZeta s = 0 ∧ 0 < s.re ∧ s.re < 1 ∧ 0 < s.im ∧ s.im ≤ T}.ncard

/-- Imaginary part `gamma_k` of the `k`-th nontrivial zero of `riemannZeta` in the upper
half-plane (`k >= 1`). -/
noncomputable def gam (k : ℕ) : ℝ :=
  sInf {T : ℝ | k ≤ zeroCount T}

/-- The main-term zero-counting expression evaluated at `gamma_k`. -/
noncomputable def approxCount (k : ℕ) : ℝ :=
  gam k / (2 * Real.pi) * Real.log (gam k / (2 * Real.pi * Real.exp 1)) + 7 / 8

/-- Membership predicate for OEIS A282793. -/
def InA282793 (k : ℕ) : Prop :=
  ⌊approxCount k⌋ - (k : ℤ) + 1 = 1

/-- Membership predicate for OEIS A282794. -/
def InA282794 (k : ℕ) : Prop :=
  ⌊approxCount k⌋ - (k : ℤ) + 1 = -1

/-- Membership predicate for OEIS A153815: a nontrivial zero at height `gam k` has negative
`Re(zeta'(s))`. -/
def InA153815 (k : ℕ) : Prop :=
  ∃ s : ℂ, riemannZeta s = 0 ∧ 0 < s.re ∧ s.re < 1 ∧
    s.im = gam k ∧ (deriv riemannZeta s).re < 0

/-- Conjecture 1 of OEIS A282793: the union of A282793 and A282794 equals A153815. -/
theorem main :
    ∀ k : ℕ, 1 ≤ k → ((InA282793 k ∨ InA282794 k) ↔ InA153815 k) := by
  sorry

end OMA.S_oeis_a282793
