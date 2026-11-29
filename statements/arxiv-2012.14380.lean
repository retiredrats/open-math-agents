import Mathlib

/-!
# Vertex-edge pairs of polytopes with large excess

We formalize the displayed characterization in Conjecture 1 of
https://arxiv.org/abs/2012.14380. Its displayed excess cutoff is
`3 * d - 10`, which is also the cutoff in the abstract.
-/

namespace OMA.S_arxiv_2012_14380

abbrev Point (d : ℕ) := Fin d → ℝ

def edges {d : ℕ} (P : Set (Point d)) : Set (Set (Point d)) :=
  {F | ∃ a b : Point d, a ≠ b ∧ F = segment ℝ a b ∧
    ∃ L : Point d →ₗ[ℝ] ℝ, ∃ c : ℝ,
      (∀ x ∈ P, L x ≤ c) ∧ F = {x ∈ P | L x = c}}

def realizes (d p q : ℕ) : Prop :=
  ∃ generators : Finset (Point d),
    let P := convexHull ℝ (generators : Set (Point d))
    affineSpan ℝ P = ⊤ ∧
    (Set.extremePoints ℝ P).ncard = p ∧ (edges P).ncard = q

theorem main :
    ∀ d p q : ℕ, 4 ≤ d → d + 1 ≤ p →
      3 * d - 10 < 2 * q - d * p → q ≤ Nat.choose p 2 → realizes d p q := by
  sorry

end OMA.S_arxiv_2012_14380
