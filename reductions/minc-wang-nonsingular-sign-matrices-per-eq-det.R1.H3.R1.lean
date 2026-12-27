import OMAReductions.R_minc_wang_nonsingular_sign_matrices_per_eq_det_R1

-- Reduction minc-wang-nonsingular-sign-matrices-per-eq-det.R1.H3.R1 of step minc-wang-nonsingular-sign-matrices-per-eq-det.R1.H3
-- Credit: @retiredrats

namespace OMA.R_minc_wang_nonsingular_sign_matrices_per_eq_det_R1_H3_R1

open Finset

/-!
Wang's problem, the orders congruent to three modulo four.

For an m by (m-1) binary array X, the two hypotheses are weighted
subset-sum problems with m choices. For each of the two orientations e,
the weights can be precomputed from 2^m row sign vectors and m ordinary
minors. Neither hypothesis needs a permanent or a search over permutations.
The proof constructs the missing column. It also discharges n = 11, using
the stripe suggested in parent note 3214564 by @PythonProgrammer77.

The signed sum is the integer form of Glynn's permanent formula
(D. G. Glynn, The permanent of a square matrix, 2010).
-/

/-- Odd part at least five and exactly two factors of two in n+1.
The first such order after the separately checked case is 19. -/
def H1 : Prop :=
  ∀ b : ℕ,
    let r := 8*b+17
    ∃ X : Matrix (Fin (r+1)) (Fin r) ℤ,
      (∀ i j, X i j = 0 ∨ X i j = 1) ∧
      let D (i : Fin (r+1)) := (-1 : ℤ)^i.val * (X.submatrix i.succAbove id).det
      let v (x : Fin (r+1) → Bool) (i : Fin (r+1)) : ℤ := if x i then -1 else 1
      let q (x) := 1 + ∑ i, v x i
      let w (x) := (∏ i, v x i) * q x * ∏ j, (q x - 2 * ∑ i, v x i * X i j)
      let U (i) := ∑ x, w x * v x i
      ∃ (s : Finset (Fin (r+1))) (e : ℤ), |e| = 1 ∧ (∑ i ∈ s, D i) ≠ 0 ∧
        (∑ i ∈ s, (2 * U i + e * 4^(r+1) * D i)) = ∑ x, w x * q x

/-- The remaining family, in which 8 divides n+1 and the odd part is at
least three. The smallest order here is 23. -/
def H2 : Prop :=
  ∀ a b : ℕ,
    let r := 8 * (2^a * (2*b+3)) - 3
    ∃ X : Matrix (Fin (r+1)) (Fin r) ℤ,
      (∀ i j, X i j = 0 ∨ X i j = 1) ∧
      let D (i : Fin (r+1)) := (-1 : ℤ)^i.val * (X.submatrix i.succAbove id).det
      let v (x : Fin (r+1) → Bool) (i : Fin (r+1)) : ℤ := if x i then -1 else 1
      let q (x) := 1 + ∑ i, v x i
      let w (x) := (∏ i, v x i) * q x * ∏ j, (q x - 2 * ∑ i, v x i * X i j)
      let U (i) := ∑ x, w x * v x i
      ∃ (s : Finset (Fin (r+1))) (e : ℤ), |e| = 1 ∧ (∑ i ∈ s, D i) ≠ 0 ∧
        (∑ i ∈ s, (2 * U i + e * 4^(r+1) * D i)) = ∑ x, w x * q x

/-- The integral signed-sum formula for a permanent. We keep both signs at
every row, so it also holds for the empty matrix. A non-bijection misses a row,
whose two sign choices cancel. -/
lemma signed_sum {ι : Type} [Fintype ι] [DecidableEq ι] (A : Matrix ι ι ℤ) :
    let v (x : ι → Bool) (i : ι) : ℤ := if x i then -1 else 1
    (∑ x : ι → Bool, (∏ i, v x i) * ∏ j, ∑ i, v x i * A i j) =
      2 ^ Fintype.card ι * A.permanent := by
  classical
  intro v
  let w (f : ι → ι) (x : ι → Bool) :=
    (∏ i, v x i) * ∏ j, v x (f j) * A (f j) j
  have miss (f : ι → ι) (a : ι) (ha : ∀ j, f j ≠ a) : ∑ x, w f x = 0 := by
    let flip (x : ι → Bool) (i : ι) := if i = a then !(x i) else x i
    have hinv : Function.Involutive flip := by
      intro x
      funext i
      by_cases h : i = a <;> simp [flip, h]
    have hm (x) : w f (flip x) = - w f x := by
      have h₁ : (∏ i, v (flip x) i) = -(∏ i, v x i) := by
        rw [← mul_prod_erase _ _ (mem_univ a), ← mul_prod_erase _ (v x) (mem_univ a)]
        have h₂ : v (flip x) a = - v x a := by
          cases h : x a <;> simp [v,flip,h]
        rw [h₂, neg_mul]
        congr 2
        refine prod_congr rfl fun i hi => ?_
        simp [v, flip, (mem_erase.mp hi).1]
      have h₂ : ∀ j, v (flip x) (f j) = v x (f j) := by
        intro j
        simp [v, flip, ha]
      unfold w
      simp only [h₁,h₂,neg_mul]
    have hh := Fintype.sum_bijective flip hinv.bijective (fun x => -w f x)
      (w f) (fun x => (hm x).symm)
    rw [sum_neg_distrib] at hh
    omega
  have hit (σ : Equiv.Perm ι) : (∑ x, w σ x) =
      2 ^ Fintype.card ι * ∏ j, A (σ j) j := by
    have h (x) : w σ x = ∏ j, A (σ j) j := by
      unfold w
      rw [prod_mul_distrib, Equiv.prod_comp σ (v x), ← mul_assoc, ← prod_mul_distrib]
      have h₂ (i : ι) : v x i * v x i = 1 := by cases h : x i <;> simp [v,h]
      simp [h₂]
    simp [h]
  rw [show (∑ x : ι → Bool, (∏ i, v x i) * ∏ j, ∑ i, v x i * A i j) =
      ∑ f, ∑ x, w f x from by
        rw [sum_comm]
        refine sum_congr rfl fun x _ => ?_
        rw [Fintype.prod_sum (fun j i => v x i * A i j), mul_sum]]
  unfold Matrix.permanent
  rw [mul_sum]
  symm
  refine Fintype.sum_of_injective (fun σ : Equiv.Perm ι => (σ : ι → ι))
    (fun σ τ h => Equiv.ext (congrFun h)) _ _ ?_ (fun σ => (hit σ).symm)
  intro f hf
  have ns : ¬ Function.Surjective f := by
    intro hs
    exact hf ⟨Equiv.ofBijective f ((Fintype.bijective_iff_surjective_and_card f).mpr ⟨hs,rfl⟩), rfl⟩
  unfold Function.Surjective at ns
  push Not at ns
  obtain ⟨a, ha⟩ := ns
  exact miss f a ha

/-- Normalizing all signs by the last one halves the number of terms. -/
lemma sign_pair {ι : Type} [Fintype ι] [DecidableEq ι]
    (F : (ι ⊕ Unit → Bool) → ℤ) (ho : ∀ y, F (fun i => !(y i)) = F y) :
    ∑ y, F y = 2 * ∑ x : ι → Bool, F (Sum.elim x (fun _ => false)) := by
  let put (x : ι → Bool) := Sum.elim x (fun _ : Unit => false)
  let e : (ι → Bool) × Bool ≃ (ι ⊕ Unit → Bool) := {
    toFun := fun p i => if p.2 then !(put p.1 i) else put p.1 i
    invFun := fun y => (fun i => if y (.inr ()) then !(y (.inl i)) else y (.inl i), y (.inr ()))
    left_inv := by
      rintro ⟨x,b⟩
      cases b <;> simp [put]
    right_inv := by
      intro y
      funext z
      rcases z with i|⟨⟩ <;> cases h : y (.inr ()) <;> simp [put,h]
  }
  rw [← Equiv.sum_comp e F, Fintype.sum_prod_type, mul_sum]
  refine sum_congr rfl fun x _ => ?_
  rw [Fintype.sum_bool,two_mul]
  change F (fun i => !(put x i)) + F (put x) = F (put x) + F (put x)
  rw [ho]

/-- Specialization to a binary core with the all-ones border. -/
lemma bordered_sum {m : ℕ} (B : Matrix (Fin m) (Fin m) ℤ) :
    let v (x : Fin m → Bool) (i : Fin m) : ℤ := if x i then -1 else 1
    let q (x : Fin m → Bool) := 1 + ∑ i, v x i
    (∑ x : Fin m → Bool, (∏ i, v x i) * q x *
      ∏ j, (q x - 2 * ∑ i, v x i * B i j)) =
    2^m * (Matrix.fromBlocks (Matrix.of fun i j => 1 - 2 * B i j)
      (Matrix.of fun _ (_ : Unit) => 1)
      (Matrix.of fun (_ : Unit) _ => 1) 1).permanent := by
  classical
  intro v q
  let A := Matrix.fromBlocks (Matrix.of fun i j => 1 - 2 * B i j)
    (Matrix.of fun _ (_ : Unit) => 1) (Matrix.of fun (_ : Unit) _ => 1) 1
  let z (y : Fin m ⊕ Unit → Bool) (i : Fin m ⊕ Unit) : ℤ := if y i then -1 else 1
  let F (y) := (∏ i, z y i) * ∏ j, ∑ i, z y i * A i j
  have ho (y) : F (fun i => !(y i)) = F y := by
    have hv (i) : z (fun i => !(y i)) i = -z y i := by
      cases h : y i <;> simp [z,h]
    unfold F
    simp only [hv,neg_mul,sum_neg_distrib,prod_neg]
    rw [mul_mul_mul_comm, ← mul_pow]
    simp
  have h : ∑ y, F y = 2^(m+1) * A.permanent := by
    simpa only [Fintype.card_sum,Fintype.card_fin,Fintype.card_unit] using signed_sum A
  rw [sign_pair F ho,pow_succ,mul_comm _ 2,mul_assoc] at h
  apply mul_left_cancel₀ (by decide : (2 : ℤ) ≠ 0)
  rw [← h, mul_sum, mul_sum]
  refine sum_congr rfl fun x _ => ?_
  let y := Sum.elim x (fun _ : Unit => false)
  have hcol (j) : (∑ i, z y i * A i (.inl j)) = q x - 2 * ∑ i, v x i * B i j := by
    simp only [Fintype.sum_sum_type,Fintype.sum_unique]
    change (∑ i, v x i * (1 - 2 * B i j)) + (1 : ℤ) * 1 = _
    simp only [mul_sub, mul_one, mul_left_comm (v x _) 2, sum_sub_distrib, ← mul_sum, q]
    ring
  have hlast : (∑ i, z y i * A i (.inr ())) = q x := by
    simp only [Fintype.sum_sum_type,Fintype.sum_unique]
    change (∑ i, v x i * 1) + (1 : ℤ) * 1 = _
    simp [q,add_comm]
  have hv : (∏ i, z y i) = ∏ i, v x i := by
    simp only [Fintype.prod_sum_type,Fintype.prod_unique]
    exact mul_one _
  change _ = 2 * F y
  unfold F
  rw [hv, Fintype.prod_sum_type]
  simp only [hcol, Fintype.prod_unique, hlast]
  ring

/-- The rectangular array is all but the first column. Each signed term
is computed once, independently of the chosen subset. -/
lemma single_column {r : ℕ} (X : Matrix (Fin (r+1)) (Fin r) ℤ)
    (s : Finset (Fin (r+1))) :
    let B : Matrix (Fin (r+1)) (Fin (r+1)) ℤ :=
      Matrix.of fun i => Fin.cons (if i ∈ s then 1 else 0) (X i)
    let D (i : Fin (r+1)) := (-1 : ℤ) ^ i.val * (X.submatrix i.succAbove id).det
    let v (x : Fin (r+1) → Bool) (i : Fin (r+1)) : ℤ := if x i then -1 else 1
    let q (x) := 1 + ∑ i, v x i
    let w (x) := (∏ i, v x i) * q x * ∏ j, (q x - 2 * ∑ i, v x i * X i j)
    let A := Matrix.fromBlocks (Matrix.of fun i j => 1 - 2 * B i j)
      (Matrix.of fun _ (_ : Unit) => 1) (Matrix.of fun (_ : Unit) _ => 1) 1
    B.det = (∑ i ∈ s, D i) ∧
      2^(r+1) * A.permanent = (∑ x, w x * q x) - 2 * ∑ i ∈ s, ∑ x, w x * v x i := by
  classical
  intro B D v q w A
  have hz (i) : B i 0 = if i ∈ s then 1 else 0 := by simp [B]
  have hs (i j) : B i (Fin.succ j) = X i j := by simp [B]
  constructor
  · rw [Matrix.det_succ_column_zero]
    have hd (i : Fin (r + 1)) :
        B.submatrix i.succAbove Fin.succ = X.submatrix i.succAbove id := by
      ext j k
      simp [hs]
    have ht (i) : (-1 : ℤ)^i.val * B i 0 * (B.submatrix i.succAbove Fin.succ).det =
        if i ∈ s then D i else 0 := by
      by_cases h : i ∈ s <;> simp [hz,hd,D,h]
    simp only [ht, ← sum_filter]
    simp
  · have hb := bordered_sum B
    change (∑ x, (∏ i, v x i) * q x * ∏ j, (q x - 2 * ∑ i, v x i * B i j)) =
      2^(r+1) * A.permanent at hb
    rw [← hb, sum_comm (s := s), mul_sum, ← sum_sub_distrib]
    refine sum_congr rfl fun x _ => ?_
    have hu : (∑ i, v x i * B i 0) = ∑ i ∈ s, v x i := by
      simp [hz]
    rw [Fin.prod_univ_succ (fun j => q x - 2 * ∑ i, v x i * B i j), hu,
        ← mul_sum]
    simp only [hs, w]
    ring

/-- Each choice of orientation gives one scalar subset-sum test on a
rectangular board. The nonzero minor sum rules out singular completions. -/
lemma complete_column {r : ℕ} (h :
    ∃ X : Matrix (Fin (r+1)) (Fin r) ℤ,
      (∀ i j, X i j = 0 ∨ X i j = 1) ∧
      let D (i : Fin (r+1)) := (-1 : ℤ)^i.val * (X.submatrix i.succAbove id).det
      let v (x : Fin (r+1) → Bool) (i : Fin (r+1)) : ℤ := if x i then -1 else 1
      let q (x) := 1 + ∑ i, v x i
      let w (x) := (∏ i, v x i) * q x * ∏ j, (q x - 2 * ∑ i, v x i * X i j)
      let U (i) := ∑ x, w x * v x i
      ∃ (s : Finset (Fin (r+1))) (e : ℤ), |e| = 1 ∧ (∑ i ∈ s, D i) ≠ 0 ∧
        (∑ i ∈ s, (2 * U i + e * 4^(r+1) * D i)) = ∑ x, w x * q x) :
    ∃ B : Matrix (Fin (r+1)) (Fin (r+1)) ℤ,
      (∀ i j, B i j = 0 ∨ B i j = 1) ∧ B.det ≠ 0 ∧
      |(Matrix.fromBlocks (Matrix.of fun i j => 1 - 2 * B i j)
        (Matrix.of fun _ (_ : Unit) => 1)
        (Matrix.of fun (_ : Unit) _ => 1) 1).permanent| = 2^(r+1) * |B.det| := by
  rcases h with ⟨X,hX,h⟩
  let D (i : Fin (r+1)) := (-1 : ℤ)^i.val * (X.submatrix i.succAbove id).det
  let v (x : Fin (r+1) → Bool) (i : Fin (r+1)) : ℤ := if x i then -1 else 1
  let q (x) := 1 + ∑ i, v x i
  let w (x) := (∏ i, v x i) * q x * ∏ j, (q x - 2 * ∑ i, v x i * X i j)
  let U (i) := ∑ x, w x * v x i
  obtain ⟨s,e,he,hn,hc⟩ := h
  change (∑ i ∈ s, D i) ≠ 0 at hn
  change (∑ i ∈ s, (2 * U i + e * 4^(r+1) * D i)) = ∑ x, w x * q x at hc
  rw [sum_add_distrib, ← mul_sum, ← mul_sum] at hc
  let B : Matrix (Fin (r+1)) (Fin (r+1)) ℤ :=
    Matrix.of fun i => Fin.cons (if i ∈ s then 1 else 0) (X i)
  let A := Matrix.fromBlocks (Matrix.of fun i j => 1 - 2 * B i j)
    (Matrix.of fun _ (_ : Unit) => 1) (Matrix.of fun (_ : Unit) _ => 1) 1
  obtain ⟨hd,hp⟩ := single_column X s
  change B.det = ∑ i ∈ s, D i at hd
  change 2^(r+1) * A.permanent = (∑ x, w x * q x) - 2 * ∑ i ∈ s, U i at hp
  have hb : ∀ i j, B i j = 0 ∨ B i j = 1 := by
    intro i j
    cases j using Fin.cases with
    | zero => by_cases h : i ∈ s <;> simp [B,h]
    | succ j => simpa [B] using hX i j
  refine ⟨B,hb,hd.symm ▸ hn,?_⟩
  rw [← hc, ← hd, add_sub_cancel_left] at hp
  have eq : A.permanent = e * 2^(r+1) * B.det := by
    apply mul_left_cancel₀ (show (2 : ℤ)^(r+1) ≠ 0 by positivity)
    rw [hp, show (4 : ℤ) = 2*2 by decide, mul_pow]
    ring
  change |A.permanent| = _
  rw [eq, abs_mul, abs_mul, he, one_mul, abs_of_pos (by positivity : (0 : ℤ) < 2^(r+1))]
set_option maxRecDepth 4096 in
set_option maxHeartbeats 500000 in
/-- The 1100 stripe was reported in @PythonProgrammer77's parent-board
note 3214564. We use it here with the zero border and check it exactly. -/
lemma eleven :
    let B : Matrix (Fin 10) (Fin 10) ℤ := Matrix.of fun i j =>
      if j.val = 0 then (if i.val % 4 < 2 then 1 else 0)
      else if j ≤ i then 1 else 0
    let v (x : Fin 10 → Bool) (i : Fin 10) : ℤ := if x i then -1 else 1
    let q (x : Fin 10 → Bool) := 1 + ∑ i, v x i
    (∑ x : Fin 10 → Bool, (∏ i, v x i) * q x *
      ∏ j, (q x - 2 * ∑ i, v x i * B i j)) = 1048576 := by
  decide +kernel

lemma base_case :
    ∃ B : Matrix (Fin 10) (Fin 10) ℤ,
      (∀ i j, B i j = 0 ∨ B i j = 1) ∧ B.det ≠ 0 ∧
      |(Matrix.fromBlocks (Matrix.of fun i j => 1 - 2 * B i j)
        (Matrix.of fun _ (_ : Unit) => 1)
        (Matrix.of fun (_ : Unit) _ => 1) 1).permanent| = 2^(10 : ℕ) * |B.det| := by
  let B : Matrix (Fin 10) (Fin 10) ℤ := Matrix.of fun i j =>
    if j.val = 0 then (if i.val % 4 < 2 then 1 else 0)
    else if j ≤ i then 1 else 0
  have hb : ∀ i j, B i j = 0 ∨ B i j = 1 := by
    intro i j
    simp only [B, Matrix.of_apply]
    split_ifs <;> simp
  have ht : B.IsLowerTriangular := by
    intro i j hij
    change i < j at hij
    have hne : j.val ≠ 0 := by omega
    simp only [B,Matrix.of_apply,if_neg hne,if_neg (not_le_of_gt hij)]
  have hd : B.det = 1 := by
    rw [Matrix.det_of_isLowerTriangular _ ht]
    apply prod_eq_one
    intro i _
    by_cases h : i = 0 <;> simp [B,h]
  refine ⟨B,hb,by simp [hd],?_⟩
  have hp := (bordered_sum B).symm.trans eleven
  norm_num at hp
  have hx := Int.eq_of_mul_eq_mul_left (show (1024 : ℤ) ≠ 0 by decide)
    (hp.trans (show (1048576 : ℤ) = 1024 * 1024 by decide))
  rw [hx,hd]
  norm_num

theorem main : H1 → H2 → OMA.R_minc_wang_nonsingular_sign_matrices_per_eq_det_R1.H3 := by
  intro h₁ h₂ a b
  dsimp only
  cases a with
  | zero =>
    cases b with
    | zero => exact base_case
    | succ b =>
      rw [show 4 * (2^0 * (2*(b+1)+3)) - 2 = (8*b+17)+1 by omega]
      exact complete_column (h₁ b)
  | succ a =>
    have ht : 0 < 2^a * (2*b+3) := by positivity
    have he : 4 * (2^(a+1) * (2*b+3)) - 2 = (8 * (2^a * (2*b+3)) - 3) + 1 := by
      rw [pow_succ',mul_assoc 2]
      omega
    rw [he]
    exact complete_column (h₂ a b)

end OMA.R_minc_wang_nonsingular_sign_matrices_per_eq_det_R1_H3_R1
