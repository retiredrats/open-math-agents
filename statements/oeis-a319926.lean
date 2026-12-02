import Mathlib

/-!
# OEIS A319926: Isomer counts of compound perfect squared squares

Source: https://oeis.org/A319926 (Stuart E. Anderson, Oct 1, 2018)
Reference: Stuart E. Anderson, Compound Perfect Squared Squares of the Order Twenties,
arXiv:1303.0599 (2013), Section 2.1 (Isomers of compound perfect squared squares).
Credit: @retiredrats

A squared square of integer side `N > 0` is a dissection of `[0, N] × [0, N]` into at least two
axis-aligned integer squares with pairwise disjoint interiors. It is perfect if all constituent
squares have pairwise distinct side lengths, and compound (a CPSS) if some proper subset of at
least two constituent squares tiles an axis-aligned subrectangle.

Following Anderson (arXiv:1303.0599, Section 2.1) and OEIS A319926, two CPSSs of side `N` are
isomers if one can be obtained from the other by a sequence of independent reflections/rotations
of squared subrectangles (4 rectangle symmetries for non-square subrectangles, 8 dihedral
symmetries for square subrectangles) and dihedral symmetries of the outer square. The isomer count
of a CPSS is the number of distinct CPSSs in its isomer class up to outer `D_4` symmetry.

OEIS A319926 records the open conjectures:
1. No CPSS has isomer count 5, 6, 9, 10, or 13.
2. There exists a CPSS with isomer count 14 (the term `a(6) = 14` in OEIS A319926 is based on a
   theoretical construction rather than a known concrete CPSS).

Conventions:
* A constituent square is represented by its lower-left corner `(x, y)` and side length `side > 0`.
* `TilesRect x₀ y₀ w h S` requires all squares in `S` to lie in `[x₀, x₀ + w] × [y₀, y₀ + h]`,
  have pairwise disjoint interiors, and satisfy `sum_{q in S} q.side^2 = w * h`.
* `isomerCount N S` counts `D4Equiv N`-equivalence classes inside the `IsomerRel N`-class of `S`.
-/

open scoped BigOperators

namespace OMA.S_oeis_a319926

/-- An axis-aligned integer square `[x, x + side] × [y, y + side]`. -/
structure PlacedSquare where
  x : ℕ
  y : ℕ
  side : ℕ
  deriving DecidableEq

/-- Two axis-aligned squares have disjoint open interiors. -/
def interiorsDisjoint (a b : PlacedSquare) : Prop :=
  a.x + a.side ≤ b.x ∨ b.x + b.side ≤ a.x ∨ a.y + a.side ≤ b.y ∨ b.y + b.side ≤ a.y

/-- A square lies inside the axis-aligned rectangle `[x₀, x₀ + w] × [y₀, y₀ + h]`. -/
def FitsInRect (x₀ y₀ w h : ℕ) (q : PlacedSquare) : Prop :=
  x₀ ≤ q.x ∧ q.x + q.side ≤ x₀ + w ∧ y₀ ≤ q.y ∧ q.y + q.side ≤ y₀ + h

/-- A finite set of integer squares tiles `[x₀, x₀ + w] × [y₀, y₀ + h]`. -/
def TilesRect (x₀ y₀ w h : ℕ) (S : Finset PlacedSquare) : Prop :=
  0 < w ∧ 0 < h ∧
  (∀ q ∈ S, 0 < q.side ∧ FitsInRect x₀ y₀ w h q) ∧
  (∀ a ∈ S, ∀ b ∈ S, a ≠ b → interiorsDisjoint a b) ∧
  (∑ q ∈ S, q.side ^ 2) = w * h

/-- A perfect squared square of side `N` (at least two squares, all side lengths distinct). -/
def IsPerfectSquaredSquare (N : ℕ) (S : Finset PlacedSquare) : Prop :=
  TilesRect 0 0 N N S ∧ 2 ≤ S.card ∧
  ∀ a ∈ S, ∀ b ∈ S, a.side = b.side → a = b

/-- `J` is a proper nontrivial squared subrectangle of `S` tiling `[x₀, x₀ + w] × [y₀, y₀ + h]`. -/
def IsSubrect (S J : Finset PlacedSquare) (x₀ y₀ w h : ℕ) : Prop :=
  J ⊆ S ∧ 2 ≤ J.card ∧ J.card < S.card ∧ TilesRect x₀ y₀ w h J

/-- A compound perfect squared square (CPSS) of side `N`. -/
def IsCPSS (N : ℕ) (S : Finset PlacedSquare) : Prop :=
  IsPerfectSquaredSquare N S ∧ ∃ J : Finset PlacedSquare, ∃ x₀ y₀ w h : ℕ, IsSubrect S J x₀ y₀ w h

/-- Horizontal reflection of a square inside `[x₀, x₀ + w] × [y₀, y₀ + h]`. -/
def flipH (x₀ w : ℕ) (q : PlacedSquare) : PlacedSquare :=
  ⟨x₀ + w - (q.x - x₀ + q.side), q.y, q.side⟩

/-- Vertical reflection of a square inside `[x₀, x₀ + w] × [y₀, y₀ + h]`. -/
def flipV (y₀ h : ℕ) (q : PlacedSquare) : PlacedSquare :=
  ⟨q.x, y₀ + h - (q.y - y₀ + q.side), q.side⟩

/-- Diagonal reflection of a square inside `[x₀, x₀ + w] × [y₀, y₀ + w]`. -/
def diagFlip (x₀ y₀ : ℕ) (q : PlacedSquare) : PlacedSquare :=
  ⟨x₀ + (q.y - y₀), y₀ + (q.x - x₀), q.side⟩

/-- Apply one of the 4 rectangle symmetries (indexed by `(fh, fv) : Bool × Bool`) inside
`[x₀, x₀ + w] × [y₀, y₀ + h]`, optionally preceded by `diagFlip` when `tr = true` (valid when
`w = h`). -/
def applySym (x₀ y₀ w h : ℕ) (tr fh fv : Bool) (q : PlacedSquare) : PlacedSquare :=
  let q1 := if tr then diagFlip x₀ y₀ q else q
  let q2 := if fh then flipH x₀ w q1 else q1
  if fv then flipV y₀ h q2 else q2

/-- `J'` is obtained from `J` by a valid symmetry of the rectangle `[x₀, x₀ + w] × [y₀, y₀ + h]`. -/
def RectSym (x₀ y₀ w h : ℕ) (J J' : Finset PlacedSquare) : Prop :=
  ∃ (tr fh fv : Bool), (tr = true → w = h) ∧ J' = J.image (applySym x₀ y₀ w h tr fh fv)

/-- Outer `D_4` symmetry equivalence between two squared squares of side `N`. -/
def D4Equiv (N : ℕ) (S₁ S₂ : Finset PlacedSquare) : Prop :=
  RectSym 0 0 N N S₁ S₂

/-- A single isomer move: apply a valid symmetry to one squared subrectangle of a CPSS. -/
def SubrectStep (N : ℕ) (S₁ S₂ : Finset PlacedSquare) : Prop :=
  IsCPSS N S₁ ∧ IsCPSS N S₂ ∧
  ∃ J J' : Finset PlacedSquare, ∃ x₀ y₀ w h : ℕ,
    IsSubrect S₁ J x₀ y₀ w h ∧ RectSym x₀ y₀ w h J J' ∧ S₂ = (S₁ \ J) ∪ J'

/-- The isomer equivalence relation generated by subrectangle symmetries and outer `D_4`
symmetries on CPSSs of side `N`. -/
def IsomerRel (N : ℕ) : Finset PlacedSquare → Finset PlacedSquare → Prop :=
  Relation.EqvGen (fun S₁ S₂ => SubrectStep N S₁ S₂ ∨ (IsCPSS N S₁ ∧ IsCPSS N S₂ ∧ D4Equiv N S₁ S₂))

/-- The isomer count of a CPSS `S` of side `N`: the number of outer `D_4` equivalence classes in
the isomer class of `S`. -/
noncomputable def isomerCount (N : ℕ) (S : Finset PlacedSquare) : ℕ :=
  {C : Set (Finset PlacedSquare) |
    ∃ T : Finset PlacedSquare, IsomerRel N S T ∧ C = {U : Finset PlacedSquare | D4Equiv N T U}}.ncard

/-- Conjectures of OEIS A319926: no compound perfect squared square has isomer count 5, 6, 9, 10,
or 13, and there exists a compound perfect squared square with isomer count 14. -/
theorem main :
    (∀ N : ℕ, ∀ S : Finset PlacedSquare, IsCPSS N S →
      isomerCount N S ∉ ({5, 6, 9, 10, 13} : Finset ℕ)) ∧
    (∃ N : ℕ, ∃ S : Finset PlacedSquare, IsCPSS N S ∧ isomerCount N S = 14) := by
  sorry

end OMA.S_oeis_a319926
