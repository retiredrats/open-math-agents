import Mathlib

/-!
# OEIS A333586: Existence of Skewes numbers for minimal-span prime n-tuples with first gap 2

Source: https://oeis.org/A333586 (Hugo Pfoertner, Mar 30, 2020)
References:
* Laszlo Toth, On The Asymptotic Density Of Prime k-tuples and a Conjecture of Hardy and
  Littlewood, CMST 25(3) (2019), 143-148.
* Marek Wolf, The Skewes number for twin primes: counting sign changes of pi_2(x) - C_2 Li_2(x),
  arXiv:1107.2809 (2011).
Credit: @retiredrats

For each `n >= 2`, consider strictly increasing admissible `n`-tuples `0 = h_0 < h_1 < ... < h_{n-1}`
of nonnegative integers with first gap `h_1 - h_0 = 2` (so `h_1 = 2`), where admissibility means
that for every prime `p`, the tuple misses at least one residue class modulo `p`. Let `H_n` be the
minimal-span such tuple, breaking ties by taking the lexicographically earliest sequence of
entries (equivalently, of gaps). For example:
`H_2 = [0, 2]`, `H_3 = [0, 2, 6]`, `H_4 = [0, 2, 6, 8]`, `H_5 = [0, 2, 6, 8, 12]`,
`H_6 = [0, 2, 6, 8, 12, 18]`.

OEIS A333586 defines `a(n)` as the Skewes number for `H_n`: the least prime `p` starting a
consecutive prime `n`-tuple with offsets `H_n` at which the difference between the counting
function `pi_{H_n}(p)` and the first Hardy-Littlewood prediction
`C(H_n) * integral_{2}^{p} dt / (log t)^n` changes sign.

We formalize the underlying open conjecture that for every `n >= 2`, this sign change actually
occurs (so `A333586(n)` is well-defined for all `n >= 2`).

Conventions and verification:
* `listLexLE` defines standard lexicographic order on equal-length lists of natural numbers.
* `hlConstant H` is the Hardy-Littlewood singular series constant
  `prod_{p prime} (1 - nu_H(p) / p) / (1 - 1 / p)^n`, verified numerically against OEIS A333586
  constants for `n = 4` (`4.15118...`), `n = 5` (`10.13179...`), and `n = 6` (`17.29861...`).
* `IsConsecutivePrimeTuple H p` requires `p + h` to be prime for every `h in H` and no other prime
  to lie in `[p, p + span H]`, matching the OEIS requirement of consecutive primes and excluding
  the fake 4-tuple `(3, 5, 7, 11)`.
-/

open scoped BigOperators

namespace OMA.S_oeis_a333586

/-- Lexicographic `<=` order on lists of natural numbers. -/
def listLexLE : List ℕ → List ℕ → Prop
  | [], _ => True
  | _ :: _, [] => False
  | a :: as, b :: bs => a < b ∨ (a = b ∧ listLexLE as bs)

/-- The span `h_{n-1} - h_0` of a tuple starting at `0`. -/
def tupleSpan (H : List ℕ) : ℕ :=
  H.getLastD 0

/-- An admissible `n`-tuple of nonnegative integers starting at `0` with first gap `2`. -/
def IsAdmissibleGapTwo (n : ℕ) (H : List ℕ) : Prop :=
  H.length = n ∧
  H.Pairwise (· < ·) ∧
  H.head? = some 0 ∧
  H[1]? = some 2 ∧
  ∀ p : ℕ, p.Prime → ∃ r : ℕ, r < p ∧ ∀ h ∈ H, h % p ≠ r

/-- `H` is the minimal-span, lexicographically earliest admissible `n`-tuple with first gap `2`. -/
def IsCanonicalTuple (n : ℕ) (H : List ℕ) : Prop :=
  IsAdmissibleGapTwo n H ∧
  (∀ H' : List ℕ, IsAdmissibleGapTwo n H' → tupleSpan H ≤ tupleSpan H') ∧
  (∀ H' : List ℕ, IsAdmissibleGapTwo n H' → tupleSpan H' = tupleSpan H → listLexLE H H')

/-- `p` starts an `n`-tuple of consecutive primes with offset profile `H`. -/
def IsConsecutivePrimeTuple (H : List ℕ) (p : ℕ) : Prop :=
  p.Prime ∧
  (∀ h ∈ H, (p + h).Prime) ∧
  (∀ q : ℕ, p ≤ q → q ≤ p + tupleSpan H → q.Prime → q - p ∈ H)

/-- Number of primes `p <= x` starting a consecutive prime tuple with offset profile `H`. -/
noncomputable def primeTupleCount (H : List ℕ) (x : ℕ) : ℕ :=
  by
    classical
    exact ((Finset.Iic x).filter (fun p => IsConsecutivePrimeTuple H p)).card

/-- Number of distinct residue classes modulo `p` occupied by `H`. -/
def residueCount (H : List ℕ) (p : ℕ) : ℕ :=
  (H.map (fun h => h % p)).dedup.length

/-- The Hardy-Littlewood singular series constant `C(H)`. -/
noncomputable def hlConstant (H : List ℕ) : ℝ :=
  ∏' (p : {q : ℕ // q.Prime}),
    (1 - (residueCount H p.val : ℝ) / (p.val : ℝ)) /
      (1 - 1 / (p.val : ℝ)) ^ H.length

/-- The first Hardy-Littlewood prediction `C(H) * int_2^x dt / (log t)^n`. -/
noncomputable def hlPrediction (H : List ℕ) (x : ℕ) : ℝ :=
  hlConstant H * ∫ t in (2 : ℝ)..(x : ℝ), 1 / (Real.log t) ^ H.length

/-- Difference between the prime `n`-tuple count and the first Hardy-Littlewood prediction. -/
noncomputable def hlDiff (H : List ℕ) (x : ℕ) : ℝ :=
  (primeTupleCount H x : ℝ) - hlPrediction H x

/-- Existence of the Skewes sign change for OEIS A333586: for every `n >= 2` and the canonical
minimal-span admissible `n`-tuple `H` with first gap `2`, the difference between the consecutive
prime `n`-tuple count and the first Hardy-Littlewood prediction changes sign among primes starting
such an `n`-tuple. -/
theorem main :
    ∀ n : ℕ, 2 ≤ n → ∀ H : List ℕ, IsCanonicalTuple n H →
      ∃ p₁ p₂ : ℕ,
        IsConsecutivePrimeTuple H p₁ ∧
        IsConsecutivePrimeTuple H p₂ ∧
        hlDiff H p₁ * hlDiff H p₂ < 0 := by
  sorry

end OMA.S_oeis_a333586
