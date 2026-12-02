import Mathlib

/-!
# OEIS A384193: Periodicity conjecture for elementary triangular automaton Rule 210

Source: https://oeis.org/A384193 (Paul Cousin, May 21, 2025)
Reference: Paul Cousin, Triangular Automata: The 256 Elementary Cellular Automata of the
Two-Dimensional Plane, Complex Systems 33(3) (2024), 253-276;
https://triangular-automata.net/?p=rule-210
Credit: @retiredrats

An Elementary Triangular Automaton (ETA) evolves binary states on the regular triangular tiling
of the plane, where each triangle has three edge-adjacent neighbors. Rule 210 (`11010010` in
binary) flips the state of every cell that currently has exactly one living (`true`) neighbor and
leaves all other cells unchanged. Starting from a single living cell at step `0`, OEIS A384193 is
the sequence of integers whose binary digits (least-significant bit first from the origin) record
the states along a ray starting at the initial cell and moving parallel to one of its sides.

In OEIS A384193, Paul Cousin observes that the binary digits of `a(n)` repeat almost exactly every
4096 digits starting from the 16622nd digit, and conjectures that exact periodicity occurs later
in the sequence with a period that is a multiple of 12288.

Conventions and verification:
* Cells of the triangular grid are indexed by `ℤ × ℤ × Bool`, where `(x, y, false)` is an
  upward-pointing triangle with neighbors `(x, y, true)`, `(x - 1, y, true)`, `(x, y - 1, true)`,
  and `(x, y, true)` is a downward-pointing triangle with neighbors `(x, y, false)`,
  `(x + 1, y, false)`, `(x, y + 1, false)`.
* The slice along the horizontal ray from the initial cell `(0, 0, false)` has `k`-th bit
  `sliceBit n k = step n (k / 2, 0, decide (k % 2 = 1))`.
* Verified in Python that `sum_{k = 0}^n sliceBit n k * 2^k` reproduces all 17 listed OEIS `%S`
  terms `1, 3, 5, 13, 17, 59, 81, 219, 257, 899, 1301, 3381, 4357, 15245, 20753, 56123, 65809`.
* Eventual exact spatial periodicity of the slice digits with minimal period `P` a multiple of
  `12288` is formalized via `IsLeast {Q | 0 < Q ∧ HasSpatialPeriod Q} P ∧ 12288 ∣ P`, preventing
  trivial smaller periods from vacuous satisfaction.
-/

namespace OMA.S_oeis_a384193

/-- A triangle in the regular triangular tiling of the plane (`false` = up, `true` = down). -/
abbrev Cell : Type := ℤ × ℤ × Bool

/-- The three edge-adjacent neighbors of a cell in the triangular grid. -/
def neighbors (c : Cell) : List Cell :=
  match c with
  | (x, y, false) => [(x, y, true), (x - 1, y, true), (x, y - 1, true)]
  | (x, y, true) => [(x, y, false), (x + 1, y, false), (x, y + 1, false)]

/-- Configuration of ETA Rule 210 after `n` steps from a single living cell at `(0, 0, false)`. -/
def step : ℕ → Cell → Bool
  | 0, c => decide (c = (0, 0, false))
  | n + 1, c =>
    if (neighbors c).countP (step n) = 1 then !(step n c) else step n c

/-- The `k`-th binary digit (0-indexed from the origin) of `A384193(n)`. -/
def sliceBit (n k : ℕ) : Bool :=
  step n (↑(k / 2), 0, decide (k % 2 = 1))

/-- `P` is an exact eventual spatial period of the interior slice bits of ETA Rule 210: beyond
fixed origin and outer-front margins `k₀` and `r`, the slice bits repeat with period `P` for all
sufficiently large steps `n >= N₀`. -/
def HasSpatialPeriod (P : ℕ) : Prop :=
  ∃ N₀ k₀ r : ℕ,
    ∀ n : ℕ, N₀ ≤ n → ∀ k : ℕ, k₀ ≤ k → k + P + r ≤ n →
      sliceBit n (k + P) = sliceBit n k

/-- Paul Cousin's periodicity conjecture in OEIS A384193: exact spatial periodicity eventually
emerges in the slice binary digits of Rule 210 with minimal period a positive multiple of 12288. -/
theorem main :
    ∃ P : ℕ, IsLeast {Q : ℕ | 0 < Q ∧ HasSpatialPeriod Q} P ∧ 12288 ∣ P := by
  sorry

end OMA.S_oeis_a384193
