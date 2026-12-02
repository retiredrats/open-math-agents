import Mathlib

/-!
# MathOverflow 76459: Existence of thermodynamic avalanche-size limits for Abelian sandpiles

Source: https://mathoverflow.net/questions/76459 (Abelian sandpile models, Question 1)
Credit: @retiredrats

Consider an infinite `d`-regular vertex-transitive connected rooted graph `Gamma = (V, E)` with
root `r`, exhausted by an increasing sequence of finite induced subgraphs `Gamma_k` on vertex sets
`W_k` containing `r` (with the exterior `V \ W_k` collapsed to a single sink vertex, so every
vertex in `W_k` has toppling threshold `d`).

In the standard Abelian sandpile model on `Gamma_k`:
* `b(k)` is the number of recurrent configurations on `Gamma_k`.
* `a(k, n)` is the number of recurrent configurations `c` on `Gamma_k` such that adding one grain
  of sand at the root `r` triggers an avalanche involving the toppling of exactly `n` vertices of
  `Gamma_k`.
* `p(n, k) = a(k, n) / b(k)`.

Question 1 of MathOverflow 76459 asks whether `lim_{k -> infinity} p(n, k)` exists for every `n`.

Conventions and verification:
* Recurrent configurations are characterized by Dhar's forbidden-subconfiguration criterion:
  `c v < d` for all `v in W` (and `c v = 0` outside `W`), and every nonempty `S <= W` contains a
  vertex `v in S` with `c v >= deg_S(v)`. Verified in Python on the 2x2 grid (`d = 4`): gives
  exactly 192 recurrent configurations (`det(4I - A) = 192`) and 2 fully symmetric ones (`2222`
  and `3333`).
* Stabilization and the avalanche odometer follow the Least Action Principle (Fey-Levine-Peres):
  the true toppling count `leastOdometer` is the pointwise minimum stabilizing function
  `u : V -> ℕ` (`u = 0` outside `W`, and `c v + sum_{w ~ v, w in W} u w < d * (u v + 1)` for all
  `v in W`). The number of vertices that topple is the cardinality of
  `{v in W | 0 < leastOdometer v}`.
-/

open scoped BigOperators

namespace OMA.S_mo_76459

/-- A configuration `c : V -> ℕ` (normalized to `0` outside `W`) is recurrent for the Abelian
sandpile model on `W` with threshold `d` (Dhar's forbidden-subconfiguration criterion). -/
noncomputable def IsRecurrent {V : Type} (G : SimpleGraph V) (d : ℕ) (W : Finset V)
    (c : V → ℕ) : Prop :=
  by
    classical
    exact
      (∀ v : V, v ∉ W → c v = 0) ∧
      (∀ v : V, v ∈ W → c v < d) ∧
      ∀ S : Finset V, S.Nonempty → S ⊆ W →
        ∃ v : V, v ∈ S ∧ (S.filter (fun w => G.Adj v w)).card ≤ c v

/-- `u : V -> ℕ` is a stabilizing odometer on `W` for configuration `c` with toppling threshold `d`. -/
noncomputable def IsStabilizing {V : Type} (G : SimpleGraph V) (d : ℕ) (W : Finset V)
    (c u : V → ℕ) : Prop :=
  by
    classical
    exact
      (∀ v : V, v ∉ W → u v = 0) ∧
      ∀ v : V, v ∈ W →
        c v + ∑ w ∈ W.filter (fun w => G.Adj v w), u w < d * (u v + 1)

/-- The pointwise least stabilizing odometer on `W` for configuration `c`. -/
noncomputable def leastOdometer {V : Type} (G : SimpleGraph V) (d : ℕ) (W : Finset V)
    (c : V → ℕ) (v : V) : ℕ :=
  sInf {m : ℕ | ∃ u : V → ℕ, IsStabilizing G d W c u ∧ u v = m}

/-- Add one grain of sand at the root `r`. -/
noncomputable def addGrain {V : Type} (r : V) (c : V → ℕ) : V → ℕ :=
  by
    classical
    exact Function.update c r (c r + 1)

/-- Number of distinct vertices in `W` that topple when one grain is added at `r` to `c`. -/
noncomputable def avalancheSize {V : Type} (G : SimpleGraph V) (d : ℕ) (W : Finset V)
    (r : V) (c : V → ℕ) : ℕ :=
  by
    classical
    exact (W.filter (fun v => 0 < leastOdometer G d W (addGrain r c) v)).card

/-- Number `b(k)` of recurrent sandpile configurations on `W k`. -/
noncomputable def recurrentCount {V : Type} (G : SimpleGraph V) (d : ℕ)
    (W : ℕ → Finset V) (k : ℕ) : ℕ :=
  {c : V → ℕ | IsRecurrent G d (W k) c}.ncard

/-- Number `a(k, n)` of recurrent configurations on `W k` whose root avalanche topples `n`
vertices. -/
noncomputable def avalancheCount {V : Type} (G : SimpleGraph V) (d : ℕ) (r : V)
    (W : ℕ → Finset V) (k n : ℕ) : ℕ :=
  {c : V → ℕ | IsRecurrent G d (W k) c ∧ avalancheSize G d (W k) r c = n}.ncard

/-- Question 1 of MathOverflow 76459: for every infinite `d`-regular connected vertex-transitive
rooted graph `Gamma`, every increasing exhaustion `W_k` of `Gamma` by finite vertex sets
containing the root `r`, and every `n : ℕ`, the limit `lim_{k -> infinity} a(k, n) / b(k)`
exists. -/
theorem main :
    ∀ (V : Type) (G : SimpleGraph V) (d : ℕ) (r : V) (W : ℕ → Finset V),
      Infinite V →
      1 ≤ d →
      G.Connected →
      (∀ v : V, (G.neighborSet v).Finite ∧ (G.neighborSet v).ncard = d) →
      (∀ u v : V, ∃ φ : G ≃g G, φ u = v) →
      (∀ k : ℕ, r ∈ W k) →
      (∀ k : ℕ, W k ⊆ W (k + 1)) →
      (∀ v : V, ∃ k : ℕ, v ∈ W k) →
      ∀ n : ℕ,
        ∃ L : ℝ,
          Filter.Tendsto
            (fun k : ℕ =>
              (avalancheCount G d r W k n : ℝ) / (recurrentCount G d W k : ℝ))
            Filter.atTop (nhds L) := by
  sorry

end OMA.S_mo_76459
