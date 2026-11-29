import Mathlib

/-!
# The Expected Syzygy Conjecture for chopped ideals of general points

Conjecture 1 of https://arxiv.org/abs/2307.02560 gives a piecewise Hilbert
function formula. This statement uses the saturation-gap range from the
paper, where the number of points is strictly below h(d) - n.
-/

namespace OMA.S_arxiv_2307_02560

abbrev Forms (K : Type) [CommSemiring K] (n : ℕ) := MvPolynomial (Fin (n + 1)) K

def point {K : Type} [Field K] {n : ℕ} (x : Fin n → K) : Fin (n + 1) → K :=
  Fin.cases 1 x

noncomputable def chopped {K : Type} [Field K] {n r : ℕ} (z : Fin r → Fin n → K) (d : ℕ) :
    Ideal (Forms K n) :=
  Ideal.span {f | f.IsHomogeneous d ∧ ∀ i, MvPolynomial.eval (point (z i)) f = 0}

noncomputable def hilbert {K : Type} [Field K] {n r : ℕ}
    (z : Fin r → Fin n → K) (d t : ℕ) : ℕ :=
  let piece : Submodule K (Forms K n) :=
    (chopped z d).restrictScalars K ⊓ MvPolynomial.homogeneousSubmodule (Fin (n + 1)) K t
  Module.finrank K piece

def h (n t : ℕ) : ℕ := Nat.choose (n + t) n

def alternating (n d r t : ℕ) : ℤ :=
  ∑ k ∈ Finset.Icc 1 (h n d - r),
    if k * d ≤ t then
      (-1 : ℤ) ^ (k + 1) * (h n (t - k * d) : ℤ) * (Nat.choose (h n d - r) k : ℤ)
    else 0

theorem main :
    ∀ (K : Type) [Field K] [IsAlgClosed K] [CharZero K] (n d r : ℕ),
      3 ≤ n → 0 < d → h n (d - 1) < r → r + n < h n d →
      ∃ e₀ : ℕ,
        IsLeast {e : ℕ | 0 < e ∧
          (h n (d + e) : ℤ) - r ≤ alternating n d r (d + e)} e₀ ∧
        ∃ nonvanishing : MvPolynomial (Fin r × Fin n) K,
          nonvanishing ≠ 0 ∧
          ∀ z : Fin r → Fin n → K,
            MvPolynomial.eval (fun ij => z ij.1 ij.2) nonvanishing ≠ 0 →
            ∀ e : ℕ, (hilbert z d (d + e) : ℤ) =
              if e < e₀ then alternating n d r (d + e)
              else (h n (d + e) : ℤ) - r := by
  sorry

end OMA.S_arxiv_2307_02560
