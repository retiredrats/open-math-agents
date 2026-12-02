import Mathlib

/-!
# MathOverflow 173396: Equidistribution of SL_n(Z) double cosets in Riemannian balls

Source: https://mathoverflow.net/questions/173396 (Equidistribution of double coset)
Credit: @retiredrats

Let `n >= 2`, `G = PGL_n(ℝ)`, `K = PO_n(ℝ)`, `X = G / K` (the Riemannian symmetric space of
unimodular positive-definite symmetric `n × n` real matrices), and `Gamma = SL_n(ℤ)` acting on
`X` on the left. For a prime `p`, integer `m >= 1`, and a non-increasing integer tuple
`a = (a_1 >= a_2 >= ... >= a_n >= 0)` with `a_1 + ... + a_n = m`, put
`g_a = diag(p^(a_1), ..., p^(a_n))` and consider the double coset `Gamma g_a Gamma` inside
`Gamma_{p^m} = {gamma in M_n(ℤ) : det(gamma) = p^m}`.

MathOverflow 173396 asks whether, for every basepoint `x = g_0 K in X` and every non-increasing
partition `a^0` of `m` into `n` nonnegative parts, as the Riemannian ball radius `r -> infinity`,
`#{gamma in Gamma g_{a^0} Gamma : gamma * x in B_r(x)} ~ #{gamma in Gamma_{p^m} : gamma * x in B_r(x)} / P_n(m)`,
where `P_n(m)` is the number of non-increasing tuples `(a_1, ..., a_n) in ℕ^n` summing to `m`.

Conventions:
* Representing `x = g_0 K` by `g_0 : Matrix.GeneralLinearGroup (Fin n) ℝ`, a matrix `gamma` with
  `det(gamma) > 0` acts on `X` via `A = g_0^{-1} gamma g_0`. Normalizing `M = det(gamma)^(-2/n) *
  (A^T A)` gives a positive-definite symmetric matrix of determinant `1`, whose squared
  `G`-invariant Riemannian distance from the basepoint is
  `d_X(gamma * x, x)^2 = (1 / 4) * sum_i (log lambda_i(M))^2`, where `lambda_i(M)` are the
  eigenvalues of `M`.
* The asymptotic equivalence `f(r) ~ g(r) / P_n(m)` as `r -> infinity` is expressed equivalently
  as `f(r) / g(r) -> 1 / P_n(m)`.
-/

open scoped BigOperators

namespace OMA.S_mo_173396

/-- The matrix `g_a = diag(p^(a_0), ..., p^(a_{n-1}))` in `M_n(ℤ)`. -/
def diagPow {n : ℕ} (p : ℕ) (a : Fin n → ℕ) : Matrix (Fin n) (Fin n) ℤ :=
  Matrix.diagonal (fun i => (p : ℤ) ^ a i)

/-- The `SL_n(ℤ)` double coset `Gamma * g_a * Gamma` inside `M_n(ℤ)`. -/
def doubleCoset {n : ℕ} (p : ℕ) (a : Fin n → ℕ) : Set (Matrix (Fin n) (Fin n) ℤ) :=
  {γ : Matrix (Fin n) (Fin n) ℤ |
    ∃ u v : Matrix.SpecialLinearGroup (Fin n) ℤ, γ = u.val * diagPow p a * v.val}

/-- The set `Gamma_{p^m}` of integer `n × n` matrices with determinant `p^m`. -/
def gammaPm (n p m : ℕ) : Set (Matrix (Fin n) (Fin n) ℤ) :=
  {γ : Matrix (Fin n) (Fin n) ℤ | γ.det = (p : ℤ) ^ m}

/-- The number `P_n(m)` of non-increasing `n`-tuples of natural numbers summing to `m`. -/
noncomputable def partitionCount (n m : ℕ) : ℕ :=
  {a : Fin n → ℕ | Antitone a ∧ (∑ i : Fin n, a i) = m}.ncard

/-- The squared `G`-invariant Riemannian distance `d_X(gamma * x, x)^2` in `PGL_n(ℝ) / PO_n(ℝ)`
for `x = g₀ K` and `gamma` with positive determinant. -/
noncomputable def symDistSq {n : ℕ} (g₀ : Matrix.GeneralLinearGroup (Fin n) ℝ)
    (γ : Matrix (Fin n) (Fin n) ℤ) : ℝ :=
  let A : Matrix (Fin n) (Fin n) ℝ := (g₀⁻¹ : Matrix (Fin n) (Fin n) ℝ) * γ.map (Int.cast : ℤ → ℝ) * (g₀ : Matrix (Fin n) (Fin n) ℝ)
  let c : ℝ := ((γ.det : ℝ)) ^ (-(2 : ℝ) / (n : ℝ))
  let M : Matrix (Fin n) (Fin n) ℝ := c • (A.transpose * A)
  have hM : M.IsHermitian := by
    change (c • (A.transpose * A)).conjTranspose = c • (A.transpose * A)
    simp [Matrix.conjTranspose_eq_transpose_of_trivial]
  (1 / 4 : ℝ) * ∑ i : Fin n, (Real.log (hM.eigenvalues i)) ^ 2

/-- Count of `gamma in Gamma g_a Gamma` with `gamma * x in B_r(x)` (for `r >= 0`). -/
noncomputable def doubleCosetBallCount {n : ℕ} (g₀ : Matrix.GeneralLinearGroup (Fin n) ℝ)
    (p : ℕ) (a : Fin n → ℕ) (r : ℝ) : ℕ :=
  {γ : Matrix (Fin n) (Fin n) ℤ | γ ∈ doubleCoset p a ∧ symDistSq g₀ γ ≤ r ^ 2}.ncard

/-- Count of `gamma in Gamma_{p^m}` with `gamma * x in B_r(x)` (for `r >= 0`). -/
noncomputable def gammaPmBallCount {n : ℕ} (g₀ : Matrix.GeneralLinearGroup (Fin n) ℝ)
    (p m : ℕ) (r : ℝ) : ℕ :=
  {γ : Matrix (Fin n) (Fin n) ℤ | γ ∈ gammaPm n p m ∧ symDistSq g₀ γ ≤ r ^ 2}.ncard

/-- Question of MathOverflow 173396: for every `n >= 2`, prime `p`, `m >= 1`, basepoint
`x = g₀ K` in `PGL_n(ℝ) / PO_n(ℝ)`, and non-increasing partition `a₀` of `m` into `n` parts,
the proportion of elements of `Gamma_{p^m}` in the Riemannian ball `B_r(x)` lying in the double
coset `Gamma g_{a₀} Gamma` converges to `1 / P_n(m)` as `r -> infinity`. -/
theorem main :
    ∀ (n : ℕ), 2 ≤ n →
    ∀ (p : ℕ), p.Prime →
    ∀ (m : ℕ), 1 ≤ m →
    ∀ (g₀ : Matrix.GeneralLinearGroup (Fin n) ℝ) (a₀ : Fin n → ℕ),
      Antitone a₀ →
      (∑ i : Fin n, a₀ i) = m →
      Filter.Tendsto
        (fun r : ℝ =>
          (doubleCosetBallCount g₀ p a₀ r : ℝ) / (gammaPmBallCount g₀ p m r : ℝ))
        Filter.atTop (nhds (1 / (partitionCount n m : ℝ))) := by
  sorry

end OMA.S_mo_173396
