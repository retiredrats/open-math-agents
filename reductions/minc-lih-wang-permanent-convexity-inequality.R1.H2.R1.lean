import OMAReductions.R_minc_lih_wang_permanent_convexity_inequality_R1

-- Credit: @retiredrats
-- Source: Lih and Wang, Congr. Numer. 36 (1982), 189–198.
-- Problem 34 at https://yair-lavi.com/mincs-list/conjecture-34/
-- Parent reduction by @PaulClark4AWC.
--
-- At the midpoint B=(J+A)/2 interpolate from J to B by choosing columns
-- independently with probability x. Conditional on the number m of chosen
-- columns, the expected permanent v m is a normalized subpermanent of B.
-- We reduce the full alpha interval to the midpoint inequality and a discrete
-- comparison of v m and v (m+1) on matrices bounded below by 1/(2n).
-- A permutation double count establishes the first comparison unconditionally.

open Matrix (permanent)
open Finset Equiv OMA.S_minc_lih_wang_permanent_convexity_inequality
noncomputable section
namespace OMA.R_minc_lih_wang_permanent_convexity_inequality_R1_H2_R1

/-- Consecutive slope bounds at positive integers imply every radial chord bound. -/
lemma radial (v : ℕ → ℝ) (n : ℕ)
    (ha : ∀ m : ℕ, 1 ≤ m → m < n →
      (m : ℝ) * (v (m+1) - v 0) ≥ (m+1:ℝ) * (v m - v 0))
    {m : ℕ} (hm : m ≤ n) :
    (n : ℝ) * (v m - v 0) ≤ m * (v n - v 0) := by
  by_cases h : m = 0
  · subst m; simp
  induction n, hm using Nat.le_induction with
  | base => exact le_rfl
  | succ n hmn ih =>
    have pos : 0 < (n:ℝ) := by exact_mod_cast (show 0 < n by omega)
    have hn := ha n (by omega) (by omega)
    have ind := ih (fun k hp hk => ha k hp (by omega))
    have l := mul_le_mul_of_nonneg_left ind (show 0 ≤ (n:ℝ)+1 by positivity)
    have r := mul_le_mul_of_nonneg_left hn (Nat.cast_nonneg (α := ℝ) m)
    apply le_of_mul_le_mul_left _ pos
    push_cast
    linarith only [l,r]

/-- The first moment of the unnormalised binomial weights. -/
lemma first_moment (x y : ℝ) (n : ℕ) :
    ∑ m ∈ range (n+1), x^m*y^(n-m)*(n.choose m : ℝ)*m =
      n*x*(x+y)^(n-1) := by
  cases n with
  | zero => simp
  | succ n =>
    rw [sum_range_succ', Nat.succ_sub_one, add_pow, mul_sum]
    simp only [Nat.cast_zero, mul_zero, add_zero]
    apply sum_congr rfl
    intro m _
    have h : ((n+1:ℕ).choose (m+1) : ℝ) * ((m+1:ℕ):ℝ) =
        ((n+1:ℕ):ℝ) * n.choose m := by
      exact_mod_cast (Nat.add_one_mul_choose_eq n m).symm
    rw [mul_assoc, h, pow_succ, Nat.succ_sub_succ_eq_sub]
    ring

/-- Bernstein interpolation preserves the chord bound. -/
lemma bernstein (n : ℕ) (pn : 0 < n) (v : ℕ → ℝ)
    (ha : ∀ m : ℕ, 1 ≤ m → m < n →
      (m : ℝ) * (v (m+1) - v 0) ≥ (m+1:ℝ) * (v m - v 0))
    {x : ℝ} (hx : 0 ≤ x) (hx' : x ≤ 1) :
    ∑ m ∈ range (n+1), x^m*(1-x)^(n-m)*(n.choose m : ℝ) * v m ≤
      (1-x) * v 0 + x * v n := by
  let w : ℕ → ℝ := fun m => x^m*(1-x)^(n-m)*(n.choose m : ℝ)
  have hw : ∑ m ∈ range (n+1), w m = 1 := by
    dsimp [w]
    rw [← add_pow, show x+(1-x) = 1 by ring, one_pow]
  have mw : ∑ m ∈ range (n+1), w m * (m : ℝ) = n*x := by
    dsimp [w]
    rw [first_moment, show x+(1-x) = 1 by ring, one_pow, mul_one]
  have h : ∑ m ∈ range (n+1), w m * ((n:ℝ) * (v m - v 0)) ≤
      ∑ m ∈ range (n+1), w m * ((m:ℝ) * (v n - v 0)) := by
    apply sum_le_sum
    intro m hm
    have hp : 0 ≤ 1 - x := sub_nonneg.mpr hx'
    exact mul_le_mul_of_nonneg_left (radial v n ha (Nat.le_of_lt_succ (mem_range.mp hm)))
      (by dsimp [w]; positivity)
  simp_rw [← mul_assoc] at h
  rw [← sum_mul, mw] at h
  have he (m) : w m * n * (v m - v 0) =
      (n:ℝ)*(w m * v m) - (n:ℝ)*v 0*w m := by ring
  simp_rw [he] at h
  rw [sum_sub_distrib, ← mul_sum, ← mul_sum, hw] at h
  change ∑ m ∈ range (n+1), w m * v m ≤ _
  apply le_of_mul_le_mul_left _ (show (0:ℝ)<n by exact_mod_cast pn)
  linarith only [h]

lemma all_columns {n : ℕ} (B : Matrix (Fin n) (Fin n) ℝ) :
    let v : ℕ → ℝ := fun m : ℕ => (1/(n:ℝ))^(n-m) *
      (∑ σ : Perm (Fin n), ∑ s ∈ powersetCard m (univ : Finset (Fin n)),
        ∏ i ∈ s, B (σ i) i) / (n.choose m : ℝ)
    v n = permanent B ∧ v 0 = permanent (J n) := by
  dsimp only
  have h : powersetCard n (univ : Finset (Fin n)) = {univ} := by
    simpa using powersetCard_self (univ : Finset (Fin n))
  constructor
  · simp [h, Matrix.permanent]
  · simp [powersetCard_zero, Matrix.permanent, J, mul_comm]

/-- Expand by the number of columns taken from B. No positivity or row sums are needed. -/
lemma expand {n : ℕ} (B : Matrix (Fin n) (Fin n) ℝ) (x : ℝ) :
    let v : ℕ → ℝ := fun m : ℕ => (1/(n:ℝ))^(n-m) *
      (∑ σ : Perm (Fin n), ∑ s ∈ powersetCard m (univ : Finset (Fin n)),
        ∏ i ∈ s, B (σ i) i) / (n.choose m : ℝ)
    permanent (x • B + (1-x) • J n) =
      ∑ m ∈ range (n+1), x^m*(1-x)^(n-m)*(n.choose m : ℝ) * v m := by
  dsimp only
  rw [Matrix.permanent]
  simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
  simp_rw [Finset.prod_add, Finset.sum_powerset]
  rw [sum_comm, card_univ, Fintype.card_fin]
  refine sum_congr rfl ?_
  intro m hm
  have pos : 0 < (n.choose m : ℝ) := by
    exact_mod_cast Nat.choose_pos (Nat.le_of_lt_succ (mem_range.mp hm))
  rw [mul_assoc (x^m*(1-x)^(n-m)), mul_div_cancel₀ _ pos.ne']
  simp only [mul_sum]
  refine sum_congr rfl ?_
  intro σ _
  refine sum_congr rfl ?_
  intro s hs
  obtain ⟨hu,hc⟩ := mem_powersetCard.mp hs
  rw [prod_mul_distrib, prod_mul_distrib, prod_const, prod_const,
    card_sdiff_of_subset hu, card_univ, Fintype.card_fin, hc]
  simp only [J, prod_const, card_sdiff_of_subset hu, card_univ, Fintype.card_fin, hc]
  ring

lemma midpoint_stochastic {n : ℕ} (pn : 0 < n) (A : Matrix (Fin n) (Fin n) ℝ)
    (h : IsDoublyStochastic A) :
    IsDoublyStochastic ((1/2:ℝ) • J n + (1/2:ℝ) • A) ∧
    ∀ i j, 1/(2*(n:ℝ)) ≤ ((1/2:ℝ) • J n + (1/2:ℝ) • A) i j := by
  have hn : (n:ℝ) ≠ 0 := by positivity
  have h1 : (n:ℝ) * (1/n) = 1 := by field_simp
  have h2 (i j) : 1/(2*(n:ℝ)) ≤ ((1/2:ℝ) • J n + (1/2:ℝ) • A) i j := by
    simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, J]
    rw [show 1/(2*(n:ℝ)) = 1/2*(1/n) by ring]
    linarith [h.1 i j]
  refine ⟨⟨fun i j => le_trans (by positivity) (h2 i j),?_,?_⟩,h2⟩
  · intro i
    simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, J, sum_add_distrib,
      ← mul_sum, h.2.1, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, h1]
    ring
  · intro j
    simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, J, sum_add_distrib,
      ← mul_sum, h.2.2, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, h1]
    ring

/-- Ordered distinct pairs count every two-element product exactly twice. -/
lemma pair_identity {α : Type} [DecidableEq α] (s : Finset α) (a : α → ℝ) :
    (∑ i ∈ s, a i)^2 - ∑ i ∈ s, (a i)^2 =
        2 * ∑ t ∈ powersetCard 2 s, ∏ i ∈ t, a i := by
  induction s using Finset.induction_on with
  | empty => rw [powersetCard_eq_empty.mpr (by simp)]; simp
  | @insert x s hx ih =>
    have hs : Disjoint (powersetCard 2 s) ((powersetCard 1 s).image (insert x)) := by
      rw [disjoint_left]
      intro u hu hv
      obtain ⟨y,_,rfl⟩ := mem_image.mp hv
      exact hx ((mem_powersetCard.mp hu).1 (mem_insert_self _ _))
    have hi : Set.InjOn (insert x : Finset α → Finset α) ↑(powersetCard 1 s) := by
      intro u hu v hv e
      have h1 : x ∉ u := fun h => hx ((mem_powersetCard.mp hu).1 h)
      have h2 : x ∉ v := fun h => hx ((mem_powersetCard.mp hv).1 h)
      simpa [h1,h2] using congrArg (fun z : Finset α => z.erase x) e
    have he : ∑ t ∈ (powersetCard 1 s).image (insert x), ∏ i ∈ t, a i =
        a x * ∑ i ∈ s, a i := by
      rw [sum_image hi, powersetCard_one, sum_map, mul_sum]
      refine sum_congr rfl ?_
      intro j hj
      change (∏ i ∈ ({x,j} : Finset α), a i) = a x * a j
      have h : x ≠ j := by exact fun e => hx (e ▸ hj)
      rw [prod_insert (by simpa), prod_singleton]
    rw [sum_insert hx, sum_insert hx, powersetCard_succ_insert hx 1, sum_union hs, he]
    linarith only [ih]

lemma centered_pairs {α : Type} [DecidableEq α] [Fintype α] (a : α → ℝ) (c : ℝ) :
    (∑ i, (a i-c) * ∑ j ∈ univ.erase i, (a j-c)) =
        2 * (∑ t ∈ powersetCard 2 (univ : Finset α), ∏ i ∈ t, a i) -
        2 * ((Fintype.card α:ℝ)-1) * c * (∑ i, a i) +
        (Fintype.card α:ℝ) * ((Fintype.card α:ℝ)-1) * c^2 := by
  have h (i : α) : ∑ j ∈ univ.erase i, (a j-c) =
      (∑ j, (a j-c)) - (a i-c) :=
    eq_sub_of_add_eq (sum_erase_add _ _ (mem_univ _))
  have hh (i : α) : (a i-c) * (a i-c) = a i^2 - 2*c*a i+c^2 := by ring
  have he (i : α) : (a i-c) * (∑ j ∈ univ.erase i, (a j-c)) =
      (a i-c) * (∑ j, (a j-c)) - (a i^2 - 2*c*a i+c^2) := by
    rw [h,mul_sub,hh]
  simp_rw [he]
  rw [sum_sub_distrib, ← sum_mul, sum_add_distrib, sum_sub_distrib,
    sum_sub_distrib, ← mul_sum, ← pair_identity]
  simp only [sum_const, card_univ, nsmul_eq_mul]
  ring

/-- Conditional on the selected row at i, all remaining rows are equally frequent.
Summed over columns, the off-diagonal terms leave one square. -/
lemma crossed {n : ℕ} (hn : 2 ≤ n) (E : Matrix (Fin n) (Fin n) ℝ)
    (rows : ∀ r, ∑ j, E r j = 0) (cols : ∀ j, ∑ r, E r j = 0) (i : Fin n) :
    0 ≤ ∑ σ : Perm (Fin n), E (σ i) i * ∑ j ∈ univ.erase i, E (σ j) j := by
  let D := (univ : Finset (Fin n)).erase i
  have pos : 0 < (D.card : ℝ) := by
    have hc : D.card = n-1 := by simp [D]
    rw [hc]
    exact_mod_cast (show 0 < n-1 by omega)
  have symm (j : Fin n) (hj : j ∈ D) (k : Fin n) (hk : k ∈ D) :
      ∑ σ : Perm (Fin n), E (σ i) i * E (σ k) j =
      ∑ σ : Perm (Fin n), E (σ i) i * E (σ j) j := by
    let f : Perm (Fin n) → ℝ := fun σ => E (σ i) i * E (σ j) j
    have hi : swap j k i = i :=
      swap_apply_of_ne_of_ne (ne_of_mem_erase hj).symm (ne_of_mem_erase hk).symm
    simpa [f,Perm.mul_apply,hi] using Equiv.sum_comp (Equiv.mulRight (swap j k)) f
  have hnul (σ : Perm (Fin n)) (j : Fin n) :
      ∑ k ∈ D, E (σ k) j = - E (σ i) j := by
    have he : ∑ k, E (σ k) j = 0 := (Equiv.sum_comp σ (fun r => E r j)).trans (cols j)
    have hf := sum_erase_add univ (fun k => E (σ k) j) (mem_univ i)
    change ∑ k ∈ D, E (σ k) j + E (σ i) j = _ at hf
    linarith only [hf,he]
  have percol (j : Fin n) (hj : j ∈ D) :
      (D.card:ℝ) * (∑ σ : Perm (Fin n), E (σ i) i * E (σ j) j) =
      ∑ σ : Perm (Fin n), E (σ i) i * (-E (σ i) j) := by
    calc
      _ = ∑ k ∈ D, ∑ σ : Perm (Fin n), E (σ i) i * E (σ k) j := by
        rw [← nsmul_eq_mul, ← sum_const]
        exact sum_congr rfl (fun k hk => (symm j hj k hk).symm)
      _ = _ := by
        rw [sum_comm]
        refine sum_congr rfl ?_
        intro σ _
        rw [← mul_sum,hnul]
  apply nonneg_of_mul_nonneg_right _ pos
  change 0 ≤ (D.card:ℝ) * (∑ σ : Perm (Fin n), E (σ i) i * ∑ j ∈ D, E (σ j) j)
  simp_rw [mul_sum]
  rw [sum_comm]
  have he := sum_congr (s₁ := D) rfl percol
  simp_rw [mul_sum] at he
  rw [he,sum_comm]
  refine sum_nonneg ?_
  intro σ _
  have hrow : ∑ j ∈ D, E (σ i) j = -E (σ i) i := by
    have h := sum_erase_add univ (fun j => E (σ i) j) (mem_univ i)
    change ∑ j ∈ D, E (σ i) j + E (σ i) i = _ at h
    linarith only [h, rows (σ i)]
  rw [← mul_sum, sum_neg_distrib, hrow, neg_neg]
  exact mul_self_nonneg _

lemma weights_two (n : ℕ) (hn : 2 ≤ n) (c : ℝ) (hc : 0 ≤ c) (X Y Z : ℝ)
    (h : 0 ≤ 2 * X - 2 * ((n:ℝ)-1) * c * Y + (n:ℝ) * ((n:ℝ)-1) * c^2 * Z) :
    0 ≤ c^(n-2) * X / (n.choose 2:ℝ) - 2 * (c^(n-1) * Y / n) + c^n * Z := by
  have hn' : 2 ≤ (n:ℝ) := by exact_mod_cast hn
  have h1 : 0 < (n:ℝ)-1 := by linarith
  have h2 : 0 < (n:ℝ) := by linarith
  have p1 : c^(n-1) = c^(n-2) * c := by rw [← pow_succ, show n-2+1=n-1 by omega]
  have p2 : c^n = c^(n-2) * c^2 := by rw [← pow_add, Nat.sub_add_cancel hn]
  rw [p1,p2,Nat.cast_choose_two]
  field_simp
  linarith only [mul_nonneg (pow_nonneg hc (n-2)) h]

/-- The first adjacent inequality follows already from the two line-sum constraints. -/
lemma first_step {n : ℕ} (hn : 2 ≤ n) (B : Matrix (Fin n) (Fin n) ℝ)
    (hB : IsDoublyStochastic B) :
    let v : ℕ → ℝ := fun m : ℕ => (1/(n:ℝ))^(n-m) *
      (∑ σ : Perm (Fin n), ∑ s ∈ powersetCard m (univ : Finset (Fin n)),
        ∏ i ∈ s, B (σ i) i) / (n.choose m : ℝ)
    0 ≤ v 2 - 2 * v 1 + v 0 := by
  let c := 1/(n:ℝ)
  let E : Matrix (Fin n) (Fin n) ℝ := fun i j => B i j - c
  have hc : (n:ℝ)*c = 1 := mul_div_cancel₀ 1 (by positivity)
  have rows : ∀ i, ∑ j, E i j = 0 := by
    intro i
    simp only [E, sum_sub_distrib,hB.2.1,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,hc,sub_self]
  have cols : ∀ j, ∑ i, E i j = 0 := by
    intro j
    simp only [E, sum_sub_distrib,hB.2.2,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,hc,sub_self]
  have h : 0 ≤ ∑ σ : Perm (Fin n), ∑ i, E (σ i) i * ∑ j ∈ univ.erase i, E (σ j) j := by
    rw [sum_comm]
    exact sum_nonneg (fun i _ => crossed hn E rows cols i)
  dsimp only
  simp only [Nat.sub_zero, powersetCard_zero, powersetCard_one, sum_map,
    Function.Embedding.coeFn_mk, prod_singleton, sum_singleton, prod_empty, Nat.choose_one_right,
    Nat.choose_zero_right,Nat.cast_one,div_one]
  apply weights_two n hn c (by dsimp [c];positivity)
  simp_rw [mul_sum]
  rw [← sum_sub_distrib, ← sum_add_distrib]
  apply le_trans h
  apply sum_le_sum
  intro σ _
  have hp := centered_pairs (fun i => B (σ i) i) c
  simp only [Fintype.card_fin] at hp
  dsimp only [E]
  rw [← mul_sum, ← mul_sum, mul_one]
  exact hp.le

/-- It remains to bound a single point of the segment. -/
def H1 : Prop :=
  ∀ n : ℕ, 5 ≤ n → ∀ A : Matrix (Fin n) (Fin n) ℝ, IsDoublyStochastic A →
    permanent ((1/2:ℝ) • J n + (1/2:ℝ) • A) ≤
      (1/2:ℝ) * permanent (J n) + (1/2:ℝ) * permanent A

/-- Adjacent subpermanent inequality on the central half of the polytope.
Here v m averages the permanent over choices of m columns of B and n-m of J.
The lowest nontrivial comparison m=1 is proved above. -/
def H2 : Prop :=
  ∀ n : ℕ, 5 ≤ n → ∀ B : Matrix (Fin n) (Fin n) ℝ, IsDoublyStochastic B →
    (∀ i j, 1/(2*(n:ℝ)) ≤ B i j) →
    let v : ℕ → ℝ := fun m : ℕ => (1/(n:ℝ))^(n-m) *
      (∑ σ : Perm (Fin n), ∑ s ∈ powersetCard m (univ : Finset (Fin n)),
        ∏ i ∈ s, B (σ i) i) / (n.choose m : ℝ)
    ∀ m : ℕ, 2 ≤ m → m < n →
      (m : ℝ) * (v (m+1) - v 0) ≥ (m+1:ℝ) * (v m - v 0)

section

theorem main : H1 → H2 → OMA.R_minc_lih_wang_permanent_convexity_inequality_R1.H2 := by
  intro hmid hadj n hn A hA α ha hb
  let B := (1/2:ℝ) • J n + (1/2:ℝ) • A
  let x := 2*(1-α)
  have hx : 0 ≤ x := by dsimp [x]; linarith
  have hx' : x ≤ 1 := by dsimp [x]; linarith
  have midpoint : permanent B ≤ (1/2:ℝ) * permanent (J n) + (1/2:ℝ) * permanent A :=
    hmid n hn A hA
  obtain ⟨hB,hlo⟩ := midpoint_stochastic (show 0 < n by omega) A hA
  let v : ℕ → ℝ := fun m : ℕ => (1/(n:ℝ))^(n-m) *
      (∑ σ : Perm (Fin n), ∑ s ∈ powersetCard m (univ : Finset (Fin n)),
        ∏ i ∈ s, B (σ i) i) / (n.choose m : ℝ)
  have ha' : ∀ m : ℕ, 1 ≤ m → m < n →
      (m : ℝ) * (v (m+1) - v 0) ≥ (m+1:ℝ) * (v m - v 0) := by
    intro m hp hmn
    by_cases hm : m = 1
    · subst m
      have low : 0 ≤ v 2 - 2 * v 1 + v 0 := first_step (by omega) B hB
      norm_num
      linarith only [low]
    exact hadj n hn B hB hlo m (by omega) hmn
  have bound := bernstein n (by omega) v ha' hx hx'
  have e : permanent (x • B + (1-x) • J n) =
      ∑ m ∈ range (n+1), x^m*(1-x)^(n-m)*(n.choose m : ℝ) * v m := expand B x
  have ev : v n = permanent B ∧ v 0 = permanent (J n) := all_columns B
  rw [← e,ev.1,ev.2] at bound
  have id : α • J n + (1 - α) • A = x • B + (1-x) • J n := by
    ext i j
    simp only [B, x, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
    ring
  rw [id]
  refine le_trans bound ?_
  have h := mul_le_mul_of_nonneg_left midpoint hx
  dsimp only [x] at h ⊢
  linarith only [h]

end

end OMA.R_minc_lih_wang_permanent_convexity_inequality_R1_H2_R1
