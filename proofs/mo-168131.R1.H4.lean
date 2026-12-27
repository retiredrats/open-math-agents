import OMAReductions.R_mo_168131_R1

/-!
A direct solution of the finite hypergeometric inequality for the spin purity bound.

The signed Cauchy trace approach was proposed in the earlier OMA reduction
mo-168131.R1.H4.R1. We use a tridiagonal model for the square of the
Cauchy matrix and continue the ordered eigenvalue labels from one smaller
size. At finite positive shift an interior singular value is simple by a
sign argument on each side of the cut. The zero-shift matrix is block
triangular, with one additional eigenvalue 1 and the remaining signs reversed.

The final binomial simplification includes adapted scalar lemmas from OMA,
credited in their own section.
-/

noncomputable section
open Finset

namespace SphericalTrace

def x (t : ℝ) (i : ℕ) := t + (i : ℝ)

lemma x_pos {t : ℝ} (ht : 0 < t) (i : ℕ) : 0 < x t i := by
  unfold x
  positivity

lemma x_lt (t : ℝ) {i j : ℕ} (h : i < j) : x t i < x t j := by
  unfold x
  gcongr

lemma x_ne (t : ℝ) {i j : ℕ} (h : i ≠ j) : x t i ≠ x t j := by
  simpa [x] using h

def b (t : ℝ) (s : Finset ℕ) (z : ℝ) :=
  ∏ i ∈ s, (x t i - z) / (x t i + z)

def d (t : ℝ) (s : Finset ℕ) (i : ℕ) :=
  2 * x t i * b t (s.erase i) (-x t i)

lemma b_insert (t : ℝ) {s : Finset ℕ} {i : ℕ} (hi : i ∉ s) (z : ℝ) :
    b t (insert i s) z = (x t i - z) / (x t i + z) * b t s z :=
  prod_insert hi

lemma b_zero (t : ℝ) {s : Finset ℕ} {i : ℕ} (hi : i ∈ s) : b t s (x t i) = 0 :=
  prod_eq_zero hi (by simp)

lemma b_ne {t : ℝ} (ht : 0 < t) {s : Finset ℕ} {i : ℕ} (hi : i ∉ s) :
    b t s (x t i) ≠ 0 := by
  apply prod_ne_zero_iff.mpr
  intro j hj
  exact div_ne_zero (sub_ne_zero.mpr (x_ne t (by rintro rfl; contradiction)))
    (add_pos (x_pos ht j) (x_pos ht i)).ne'

lemma b_inv {t : ℝ} (ht : 0 < t) {s : Finset ℕ} {i : ℕ} (hi : i ∉ s) :
    b t s (x t i) * b t s (-x t i) = 1 := by
  unfold b
  rw [← prod_mul_distrib]
  refine prod_eq_one fun j hj => ?_
  have h₁ := sub_ne_zero.mpr (x_ne t (show j ≠ i by rintro rfl; contradiction))
  have h₂ := (add_pos (x_pos ht j) (x_pos ht i)).ne'
  rw [sub_neg_eq_add, ← sub_eq_add_neg]
  field_simp

lemma d_insert (t : ℝ) {s : Finset ℕ} {i : ℕ} (hi : i ∉ s) {k : ℕ} (hk : k ∈ s) :
    d t (insert i s) k = (x t i + x t k) / (x t i - x t k) * d t s k := by
  have h : i ≠ k := by rintro rfl; contradiction
  rw [d, d, erase_insert_of_ne h, b_insert t (show i ∉ s.erase k by simp [hi]),
    sub_neg_eq_add, ← sub_eq_add_neg]
  ring

private lemma bary_term (a y z D : ℝ) (h₁ : a + z ≠ 0) (h₂ : y + z ≠ 0)
    (h₃ : a - y ≠ 0) :
    (a-z)/(a+z) * (D/(y+z)) - 2*a/(a+z) * (D/(y + -a)) =
      ((a+y)/(a-y) * D)/(y+z) := by
  rw [show y + -a = -(a-y) by ring]
  field_simp
  ring

/-- Partial fraction expansion of a finite product with simple real poles. -/
lemma bary (t : ℝ) (s : Finset ℕ) (z : ℝ) (hz : ∀ i ∈ s, x t i + z ≠ 0) :
    b t s z = (-1 : ℝ)^s.card + ∑ i ∈ s, d t s i / (x t i + z) := by
  induction s using Finset.induction_on generalizing z with
  | empty => simp [b]
  | @insert i s hi ih =>
    have hu := hz i (mem_insert_self _ _)
    have hne (k : ℕ) (hk : k ∈ s) : x t k + -x t i ≠ 0 := by
      rw [← sub_eq_add_neg]
      exact sub_ne_zero.mpr (x_ne t (by rintro rfl; contradiction))
    have hzz (k : ℕ) (hk : k ∈ s) := hz k (mem_insert_of_mem hk)
    have hsum :
        (x t i-z)/(x t i+z) * (∑ k ∈ s, d t s k / (x t k+z)) -
          2*x t i/(x t i+z) * (∑ k ∈ s, d t s k / (x t k + -x t i)) =
          ∑ k ∈ s, d t (insert i s) k / (x t k+z) := by
      rw [mul_sum, mul_sum, ← sum_sub_distrib]
      refine sum_congr rfl fun k hk => ?_
      rw [d_insert t hi hk]
      exact bary_term _ _ _ _ hu (hzz k hk)
        (sub_ne_zero.mpr (x_ne t (by rintro rfl; contradiction)))
    have hd : d t (insert i s) i = 2*x t i * b t s (-x t i) := by
      rw [d, erase_insert hi]
    rw [b_insert t hi, ih z hzz, card_insert_of_notMem hi, pow_succ, sum_insert hi, hd,
      ih _ hne, ← hsum]
    field_simp
    ring

/-- Divided difference identity, including the case of a zero of the product. -/
lemma divided {t : ℝ} (ht : 0 < t) {s : Finset ℕ} {i : ℕ} (hi : i ∉ s)
    {z : ℝ} (hz : 0 < z) :
    b t s (-x t i) - b t s z =
      (x t i + z) * ∑ k ∈ s, d t s k / (x t k - x t i) / (x t k + z) := by
  have hn (k : ℕ) (hk : k ∈ s) : x t k - x t i ≠ 0 :=
    sub_ne_zero.mpr (x_ne t (by rintro rfl; contradiction))
  have hp (k : ℕ) (_ : k ∈ s) := (add_pos (x_pos ht k) hz).ne'
  rw [bary t s (-x t i) (fun k hk => by rw [← sub_eq_add_neg]; exact hn k hk), bary t s z hp,
    add_sub_add_left_eq_sub, ← sum_sub_distrib, mul_sum]
  refine sum_congr rfl fun k hk => ?_
  rw [← sub_eq_add_neg]
  have h₁ := hn k hk
  have h₂ := hp k hk
  field_simp
  ring

lemma divided_insert {t : ℝ} (ht : 0 < t) {s : Finset ℕ} {i : ℕ} (hi : i ∉ s)
    {z : ℝ} (hz : 0 < z) :
    (∑ k ∈ insert i s, d t (insert i s) k / (x t k + x t i) / (x t k + z)) =
      b t s z / (x t i + z) := by
  have hp := x_pos ht i
  have hu := (add_pos hp hz).ne'
  have hf : d t (insert i s) i / (x t i + x t i) = b t s (-x t i) := by
    rw [d, erase_insert hi, ← two_mul]
    field_simp
  have hsum :
      (∑ k ∈ s, d t (insert i s) k / (x t k + x t i) / (x t k + z)) =
      -(∑ k ∈ s, d t s k / (x t k - x t i) / (x t k + z)) := by
    rw [← sum_neg_distrib]
    refine sum_congr rfl fun k hk => ?_
    rw [d_insert t hi hk, add_comm (x t i) (x t k), ← neg_sub (x t k) (x t i)]
    have hv := (add_pos (x_pos ht k) hp).ne'
    have hn := sub_ne_zero.mpr (x_ne t (show k ≠ i by rintro rfl; contradiction))
    have hw := (add_pos (x_pos ht k) hz).ne'
    field_simp
  rw [sum_insert hi, hf, hsum, eq_div_iff hu, add_mul, div_mul_cancel₀ _ hu]
  linarith only [divided ht hi hz]

lemma cauchy_invol {t : ℝ} (ht : 0 < t) {s : Finset ℕ} {i j : ℕ}
    (hi : i ∈ s) (hj : j ∈ s) :
    d t s i * (∑ k ∈ s, d t s k / (x t k + x t i) / (x t k + x t j)) =
      if i = j then (1 : ℝ) else 0 := by
  have h := divided_insert ht (notMem_erase i s) (x_pos ht j)
  rw [insert_erase hi] at h
  rw [h]
  split_ifs with e
  · subst j
    rw [d, ← two_mul]
    have hp := x_pos ht i
    have he := b_inv ht (notMem_erase i s)
    field_simp
    nlinarith only [he]
  · rw [b_zero t (mem_erase.mpr ⟨Ne.symm e,hj⟩)]
    simp

/-- On taking out the tail, the remaining Cauchy kernel is scaled on both sides. -/
lemma cauchy_project {t : ℝ} (ht : 0 < t) {s : Finset ℕ} {i : ℕ} (hi : i ∉ s)
    {z : ℝ} (hz : 0 < z) :
    1 / (x t i + z) -
      b t s (x t i) * (∑ k ∈ s, d t s k / (x t k - x t i) / (x t k + z)) =
      b t s (x t i) * b t s z / (x t i + z) := by
  rw [eq_div_iff (add_pos (x_pos ht i) hz).ne', sub_mul, div_mul_cancel₀ _ (add_pos (x_pos ht i) hz).ne']
  have h := congrArg (fun y => b t s (x t i)*y) (divided ht hi hz)
  simp only [mul_sub, b_inv ht hi] at h
  linarith only [h]

end SphericalTrace
end

noncomputable section
open Finset

namespace SphericalTrace

def v (t : ℝ) (i r : ℕ) : ℝ :=
  b t (range r) (x t i) / (x t r + x t i)

lemma v_zero (t : ℝ) {i r : ℕ} (h : i < r) : v t i r = 0 := by
  rw [v, b_zero t (mem_range.mpr h), zero_div]

lemma v_diag {t : ℝ} (ht : 0 < t) (i : ℕ) : v t i i ≠ 0 := by
  exact div_ne_zero (b_ne ht (@notMem_range_self i)) (add_pos (x_pos ht i) (x_pos ht i)).ne'

lemma v_step {t : ℝ} (_ht : 0 < t) (i r : ℕ) :
    v t i (r+1) = v t i r * (x t r - x t i) / (x t (r+1) + x t i) := by
  rw [v, v, range_add_one, b_insert t (@notMem_range_self r)]
  ring

private lemma kernel_step {u a c P Q : ℝ} (hu : 0 < u) (ha : 0 < a) (hc : 0 < c) :
    P*Q / (a+c) =
    2*u*(P / (u+a))*(Q / (u+c)) +
      ((u-a)/(u+a)*P)*((u-c)/(u+c)*Q)/(a+c) := by
  field_simp
  ring

lemma kernel_cut {t : ℝ} (ht : 0 < t) (i j n : ℕ) :
    1 / (x t i + x t j) =
      (∑ r ∈ range n, 2 * x t r * v t i r * v t j r) +
      b t (range n) (x t i) * b t (range n) (x t j) / (x t i + x t j) := by
  induction n with
  | zero => simp [b]
  | succ n ih =>
    rw [sum_range_succ, add_assoc, ih, range_add_one, b_insert t (@notMem_range_self n),
      b_insert t (@notMem_range_self n)]
    congr 1
    exact kernel_step (x_pos ht n) (x_pos ht i) (x_pos ht j)

def innerW (t : ℝ) (n : ℕ) (f g : ℕ → ℝ) : ℝ :=
  ∑ r ∈ range n, 2 * x t r * f r * g r

def H (t : ℝ) (f : ℕ → ℝ) (r : ℕ) := x t r ^ 2 * f r

lemma kernel {t : ℝ} (ht : 0 < t) (i : ℕ) {j n : ℕ} (hj : j < n) :
    innerW t n (v t i) (v t j) = 1 / (x t i + x t j) := by
  rw [innerW, kernel_cut ht i j n, b_zero t (mem_range.mpr hj), mul_zero, zero_div, add_zero]

lemma inner_swap (t : ℝ) (n : ℕ) (f g : ℕ → ℝ) :
    innerW t n f g = innerW t n g f := by
  exact sum_congr rfl fun r _ => by ring

lemma inner_H (t : ℝ) (n : ℕ) (f g : ℕ → ℝ) :
    innerW t n (H t f) g = innerW t n f (H t g) := by
  exact sum_congr rfl fun r _ => by unfold H; ring

lemma inner_smul (t : ℝ) (n : ℕ) (f g : ℕ → ℝ) (a : ℝ) :
    innerW t n (fun r => a * f r) g = a * innerW t n f g := by
  rw [innerW, innerW, mul_sum]
  exact sum_congr rfl fun r _ => by ring

lemma inner_sub (t : ℝ) (n : ℕ) (f g h : ℕ → ℝ) :
    innerW t n (fun r => f r - g r) h = innerW t n f h - innerW t n g h := by
  rw [innerW, innerW, innerW, ← sum_sub_distrib]
  exact sum_congr rfl fun r _ => by ring

lemma inner_lin {α : Type} (t : ℝ) (n : ℕ) (s : Finset α)
    (a : α → ℝ) (f : α → ℕ → ℝ) (g : ℕ → ℝ) :
    innerW t n (fun r => ∑ i ∈ s, a i * f i r) g = ∑ i ∈ s, a i * innerW t n (f i) g := by
  simp only [innerW, mul_sum, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun i _ => sum_congr rfl fun r _ => by ring

/-- Jacobi's quadratic-grid operator is bidiagonal in the monomial basis. -/
lemma jacobi {t : ℝ} (ht : 0 < t) (i r : ℕ) :
    (x t (i+1)^2 - x t r^2) * v t (i+1) r = (i+1 : ℝ)*(2*t+i)*v t i r := by
  induction r with
  | zero =>
    simp only [v, b, range_zero, prod_empty, x, Nat.cast_zero, Nat.cast_add, Nat.cast_one]
    field_simp
    ring
  | succ r ih =>
    rw [v_step ht, v_step ht]
    rw [show x t (r+1) + x t i = x t r + x t (i+1) by push_cast [x]; ring]
    have h₁ := (add_pos (x_pos ht (r+1)) (x_pos ht (i+1))).ne'
    have h₂ := (add_pos (x_pos ht r) (x_pos ht (i+1))).ne'
    have h₃ : x t (r+1) - x t (i+1) = x t r - x t i := by
      simp only [x, Nat.cast_add, Nat.cast_one]
      ring
    rw [show x t (i+1)^2 - x t (r+1)^2 =
      -(x t r - x t i) * (x t (r+1)+x t (i+1)) by rw [← h₃]; ring]
    field_simp
    linear_combination (x t r - x t i) * ih

lemma jacobi_orth {t : ℝ} (ht : 0 < t) (n i : ℕ) (g : ℕ → ℝ)
    (h1 : innerW t n (v t (i+1)) g = 0) (h0 : innerW t n (v t i) g = 0) :
    innerW t n (v t (i+1)) (H t g) = 0 := by
  calc
    _ = x t (i+1)^2 * innerW t n (v t (i+1)) g -
        (i+1 : ℝ)*(2*t+i) * innerW t n (v t i) g := by
      simp only [innerW, H, mul_sum, ← sum_sub_distrib]
      refine sum_congr rfl fun r _ => ?_
      linear_combination (-2*x t r * g r) * jacobi ht i r
    _ = 0 := by rw [h1,h0];ring

lemma inner_triangular {t : ℝ} (ht : 0 < t) {n l : ℕ} (hl : l ≤ n) (f : ℕ → ℝ)
    (hf : ∀ i < l, innerW t n (v t i) f = 0) : ∀ i < l, f i = 0 := by
  intro i
  induction i using Nat.strong_induction_on with
  | h i ih =>
    intro hi
    have h := hf i hi
    rw [innerW, sum_eq_single_of_mem i (mem_range.mpr (hi.trans_le hl))] at h
    · exact (mul_eq_zero.mp h).resolve_left
        (mul_ne_zero (mul_pos (by norm_num) (x_pos ht i)).ne' (v_diag ht i))
    · intro j _ hj
      rcases lt_or_gt_of_ne hj with hji|hij
      · rw [ih j hji (hji.trans hi), mul_zero]
      · rw [v_zero t hij, mul_zero, zero_mul]

end SphericalTrace
end

noncomputable section
open Finset
namespace SphericalTrace

def low (t : ℝ) {l : ℕ} (u : Fin l → ℝ) (r : ℕ) :=
  ∑ i, u i * v t i.val r

lemma low_high (t : ℝ) {l : ℕ} (u : Fin l → ℝ) {r : ℕ} (hr : l ≤ r) :
    low t u r = 0 := by
  exact sum_eq_zero fun i _ => by rw [v_zero t (i.isLt.trans_le hr), mul_zero]

lemma low_nonzero {t : ℝ} (ht : 0 < t) {l : ℕ} {u : Fin l → ℝ} (hu : u ≠ 0) :
    ∃ i < l, low t u i ≠ 0 := by
  have hx : (univ.filter (fun i => u i ≠ 0)).Nonempty := by
    by_contra h
    apply hu
    funext i
    by_contra hn
    exact h ⟨i, mem_filter.mpr ⟨mem_univ _,hn⟩⟩
  obtain ⟨i,hi,hmax⟩ := exists_max_image _ Fin.val hx
  refine ⟨i.val,i.isLt,?_⟩
  rw [low, sum_eq_single_of_mem i (mem_univ i)]
  · exact mul_ne_zero (mem_filter.mp hi).2 (v_diag ht i.val)
  · intro j _ hj
    by_cases he : u j = 0
    · rw [he,zero_mul]
    · have hji := hmax j (mem_filter.mpr ⟨mem_univ _,he⟩)
      rw [v_zero t (lt_of_le_of_ne hji (fun h => hj (Fin.ext h))),mul_zero]

def W (t : ℝ) (j n i r : ℕ) :=
  v t i r - b t (Ico j n) (x t i) *
    ∑ k ∈ Ico j n, (d t (Ico j n) k / (x t k - x t i)) * v t k r

def projected (t : ℝ) (j n : ℕ) {l : ℕ} (u : Fin l → ℝ) (r : ℕ) :=
  ∑ i, u i * W t j n i.val r

lemma W_inner {t : ℝ} (ht : 0 < t) {j n i h : ℕ} (hi : i < j) (hh : h < n) :
    innerW t n (W t j n i) (v t h) =
      b t (Ico j n) (x t i) * b t (Ico j n) (x t h) / (x t i + x t h) := by
  unfold W
  rw [inner_sub, inner_smul, inner_lin, kernel ht _ hh]
  simp_rw [kernel ht _ hh,mul_one_div]
  exact cauchy_project ht (by simp [hi.not_ge]) (x_pos ht h)

lemma tail_orth {t : ℝ} (ht : 0 < t) {n j l : ℕ} (hl : l ≤ j) (u : Fin l → ℝ)
    {i : ℕ} (hi : i ∈ Ico j n) :
    innerW t n (v t i) (projected t j n u) = 0 := by
  rw [inner_swap]
  unfold projected
  rw [inner_lin]
  refine sum_eq_zero fun k _ => ?_
  rw [W_inner ht (k.isLt.trans_le hl) (mem_Ico.mp hi).2, b_zero t hi]
  simp

lemma projected_eq_low (t : ℝ) {n j l : ℕ} (u : Fin l → ℝ) (f : ℕ → ℝ)
    (hf : ∀ i ∈ Ico j n, innerW t n (v t i) f = 0) :
    innerW t n (projected t j n u) f = innerW t n (low t u) f := by
  unfold projected low
  rw [inner_lin, inner_lin]
  refine sum_congr rfl fun i _ => ?_
  unfold W
  rw [inner_sub, inner_smul, inner_lin,
    sum_eq_zero (fun k hk => by rw [hf k hk,mul_zero]),mul_zero,sub_zero]

def Compressed (t : ℝ) (j n : ℕ) {l : ℕ} (u : Fin l → ℝ) (μ : ℝ) : Prop :=
  ∀ i < l, innerW t n (v t i) (projected t j n u) = μ * innerW t n (v t i) (low t u)

lemma low_prop {t μ : ℝ} (ht : 0 < t) {n j l : ℕ} (hln : l ≤ n)
    {u : Fin l → ℝ} (hu : Compressed t j n u μ) :
    ∀ i < l, projected t j n u i = μ * low t u i := by
  have h : ∀ i < l,
      innerW t n (v t i) (fun r => projected t j n u r - μ * low t u r) = 0 := by
    intro i hi
    rw [inner_swap,inner_sub,inner_smul,inner_swap _ _ (projected _ _ _ _),
      inner_swap _ _ (low _ _),hu i hi,sub_self]
  intro i hi
  exact sub_eq_zero.mp (inner_triangular ht hln _ h i hi)

lemma projected_low_pair (t : ℝ) (n j : ℕ) {l : ℕ} {u : Fin l → ℝ} (μ : ℝ)
    (hc : ∀ i < l, projected t j n u i = μ * low t u i) (f : ℕ → ℝ) :
    innerW t n (low t u) (fun r => f r * projected t j n u r) =
      μ * innerW t n (low t u) (fun r => f r * low t u r) := by
  rw [innerW,innerW,mul_sum]
  refine sum_congr rfl fun r _ => ?_
  by_cases hr : r < l
  · rw [hc r hr]
    ring
  · simp [low_high t u (le_of_not_gt hr)]

lemma projected_norm {t μ : ℝ} (ht : 0 < t) {n j l : ℕ} (hl : l ≤ j) (hj : j ≤ n)
    {u : Fin l → ℝ} (hu : Compressed t j n u μ) :
    innerW t n (projected t j n u) (projected t j n u) = μ * innerW t n (low t u) (low t u) := by
  rw [projected_eq_low t u _ (fun _ hi => tail_orth ht hl u hi)]
  simpa only [one_mul] using projected_low_pair t n j μ (low_prop ht (hl.trans hj) hu) (fun _ => 1)

lemma projected_quad {t μ : ℝ} (ht : 0 < t) {n j l : ℕ} (hj0 : 0 < j)
    (hl : l ≤ j) (hj : j ≤ n) {u : Fin l → ℝ} (hu : Compressed t j n u μ)
    (hf : innerW t n (v t (j-1)) (projected t j n u) = 0) :
    innerW t n (projected t j n u) (H t (projected t j n u)) =
      μ * innerW t n (low t u) (H t (low t u)) := by
  have h : ∀ i ∈ Ico j n, innerW t n (v t i) (H t (projected t j n u)) = 0 := by
    intro i hi
    obtain ⟨h₁,h₂⟩ := mem_Ico.mp hi
    obtain _|r := i
    · omega
    apply jacobi_orth ht _ _ _ (tail_orth ht hl u hi)
    by_cases e : r+1 = j
    · simpa [← e] using hf
    · exact tail_orth ht hl u (mem_Ico.mpr ⟨by omega,by omega⟩)
  rw [projected_eq_low t u _ h]
  exact projected_low_pair t n j μ (low_prop ht (hl.trans hj) hu) (fun r => x t r ^ 2)

lemma nonneg_vanishing {t μ : ℝ} {n : ℕ} (ht : 0 < t) (f g w : ℕ → ℝ)
    (he : innerW t n w (fun i => f i * w i) = μ * innerW t n g (fun i => f i * g i))
    (hp : ∀ i < n, 0 ≤ f i * (w i ^ 2 - μ * g i ^ 2)) :
    ∀ i < n, f i * (w i ^ 2 - μ * g i ^ 2) = 0 := by
  have h : (∑ i ∈ range n, 2 * x t i * (f i * (w i ^ 2 - μ * g i ^ 2))) = 0 := by
    refine Eq.trans ?_ (sub_eq_zero.mpr he)
    rw [innerW,innerW,mul_sum,← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by ring
  have hp' (i : ℕ) (hi : i ∈ range n) :=
    mul_nonneg (mul_pos (show (0:ℝ) < 2 by norm_num) (x_pos ht i)).le (hp i (mem_range.mp hi))
  intro i hi
  exact (mul_eq_zero.mp ((sum_eq_zero_iff_of_nonneg hp').mp h i (mem_range.mpr hi))).resolve_left
    (mul_pos (by norm_num) (x_pos ht i)).ne'

lemma projected_bounded {t μ : ℝ} (ht : 0 < t) {n j l : ℕ} (hl : l ≤ j) (hj : j ≤ n)
    {u : Fin l → ℝ} (hn : u ≠ 0) (hu : Compressed t j n u μ) : μ ≤ 1 := by
  by_contra! hm
  have hm' : 0 < μ^2-μ := by nlinarith
  have eq : ∀ i < n, 1 * (projected t j n u i ^ 2 - μ * low t u i ^ 2) = 0 := by
    apply nonneg_vanishing ht (fun _ => 1) (low t u) (projected t j n u)
    · simpa only [one_mul] using projected_norm ht hl hj hu
    intro i _
    by_cases hi : i < l
    · rw [low_prop ht (hl.trans hj) hu i hi, mul_pow, ← sub_mul, one_mul]
      exact mul_nonneg hm'.le (sq_nonneg _)
    · simpa [low_high t u (le_of_not_gt hi)] using sq_nonneg (projected t j n u i)
  obtain ⟨i,hi,he⟩ := low_nonzero ht hn
  have E := eq i (hi.trans_le (hl.trans hj))
  rw [low_prop ht (hl.trans hj) hu i hi,mul_pow,← sub_mul,one_mul] at E
  exact (mul_pos hm' (sq_pos_of_ne_zero he)).ne' E

lemma unit_high_eq {t : ℝ} (ht : 0 < t) {n j l : ℕ} (hl : l ≤ j) (hj : j ≤ n)
    {u : Fin l → ℝ} (hu : Compressed t j n u 1) :
    ∀ i < n, projected t j n u i = low t u i := by
  have eq : ∀ i < n, 1 * (projected t j n u i ^ 2 - 1 * low t u i ^ 2) = 0 := by
    apply nonneg_vanishing ht (fun _ => 1) (low t u) (projected t j n u)
    · simpa only [one_mul] using projected_norm ht hl hj hu
    intro i _
    by_cases hi : i < l
    · simp [low_prop ht (hl.trans hj) hu i hi]
    · simpa [low_high t u (le_of_not_gt hi)] using sq_nonneg (projected t j n u i)
  intro i hi
  by_cases hi' : i < l
  · simpa using low_prop ht (hl.trans hj) hu i hi'
  · have h := eq i hi
    simpa [low_high t u (le_of_not_gt hi')] using h

def testTail (t : ℝ) {l : ℕ} (u : Fin l → ℝ) (k : ℕ) :=
  ∑ i, u i / (x t i.val + x t k)

lemma pair_low {t : ℝ} (ht : 0 < t) {n l : ℕ} (u : Fin l → ℝ) {k : ℕ} (hk : k < n) :
    innerW t n (low t u) (v t k) = testTail t u k := by
  unfold low testTail
  rw [inner_lin]
  exact sum_congr rfl fun i _ => by rw [kernel ht _ hk, mul_one_div]

lemma unit_iff_tail {t : ℝ} (ht : 0 < t) {n j l : ℕ} (hl : l ≤ j) (hj : j ≤ n)
    (u : Fin l → ℝ) :
    Compressed t j n u 1 ↔ ∀ k ∈ Ico j n, testTail t u k = 0 := by
  constructor
  · intro hu k hk
    rw [← pair_low ht u (mem_Ico.mp hk).2, ← tail_orth ht hl u hk, inner_swap t n (low t u)]
    refine sum_congr rfl fun i hi => ?_
    rw [unit_high_eq ht hl hj hu i (mem_range.mp hi)]
  · intro he
    have hf : ∀ k ∈ Ico j n, innerW t n (v t k) (low t u) = 0 := by
      intro k hk
      rw [inner_swap,pair_low ht u (mem_Ico.mp hk).2,he k hk]
    let w := projected t j n u
    let g := low t u
    have ho : ∀ k ∈ Ico j n, innerW t n (v t k) w = 0 := fun k hk => tail_orth ht hl u hk
    have h1 : innerW t n w g = innerW t n g g := projected_eq_low t u _ hf
    have h2 : innerW t n w w = innerW t n g w := projected_eq_low t u _ ho
    have h3 : innerW t n g w = innerW t n w g := inner_swap _ _ _ _
    have h4 : innerW t n (fun r => w r - g r) (fun r => w r - g r) = 0 := by
      rw [inner_sub,inner_swap,inner_sub,inner_swap t n g (fun r => w r - g r),inner_sub]
      linarith only [h1,h2,h3]
    have h5 : ∀ r < n, w r = g r := by
      intro r hr
      have pos (i : ℕ) (_ : i ∈ range n) : 0 ≤ 2 * x t i * (w i - g i) * (w i - g i) := by
        rw [mul_assoc]
        exact mul_nonneg (mul_pos (by norm_num) (x_pos ht i)).le (mul_self_nonneg _)
      have hz := (sum_eq_zero_iff_of_nonneg pos).mp h4 r (mem_range.mpr hr)
      have hp := (mul_pos (show (0:ℝ) < 2 by norm_num) (x_pos ht r)).ne'
      simpa [hp, sub_eq_zero] using hz
    intro i _
    rw [one_mul]
    refine sum_congr rfl fun k hk => ?_
    change 2 * x t k * v t i k * w k = 2 * x t k * v t i k * g k
    rw [h5 k (mem_range.mp hk)]

def boundary (t : ℝ) (j n : ℕ) {l : ℕ} (u : Fin l → ℝ) :=
  innerW t n (v t (j-1)) (projected t j n u)

lemma simple {t μ : ℝ} (ht : 0 < t) {n j l : ℕ} (hl : l ≤ j) (hj : j ≤ n)
    {u : Fin l → ℝ} (hm : 0 < μ) (hm' : μ < 1) (hu : Compressed t j n u μ)
    (hb : boundary t j n u = 0) : u = 0 := by
  by_contra hn
  obtain ⟨i,hi,he⟩ := low_nonzero ht hn
  have hd : μ^2-μ < 0 := by nlinarith
  let f := fun k => x t k ^ 2 - x t l ^ 2
  let w := projected t j n u
  let g := low t u
  have hE (a : ℕ → ℝ) :
      innerW t n a (fun r => f r * a r) =
        innerW t n a (H t a) - x t l ^ 2 * innerW t n a a := by
    rw [innerW,innerW,innerW,mul_sum,← sum_sub_distrib]
    exact sum_congr rfl fun _ _ => by unfold f H; ring
  have heq : innerW t n w (fun r => f r * w r) = μ * innerW t n g (fun r => f r * g r) := by
    rw [hE,hE]
    dsimp only [w,g]
    rw [projected_norm ht hl hj hu, projected_quad ht (by omega) hl hj hu hb]
    ring
  have hlow (r : ℕ) (hr : r < l) :
      f r * (w r ^ 2 - μ * g r ^ 2) = (f r * (μ^2-μ)) * g r ^ 2 := by
    have e : w r = μ * g r := low_prop ht (hl.trans hj) hu r hr
    rw [e]
    ring
  have hneg (r : ℕ) (hr : r < l) : f r < 0 := by
    exact sub_neg.mpr (sq_lt_sq' (by linarith only [x_pos ht l,x_pos ht r]) (x_lt t hr))
  have hpos : ∀ r < n, 0 ≤ f r * (w r ^ 2 - μ * g r ^ 2) := by
    intro r _
    by_cases hr : r < l
    · rw [hlow r hr]
      exact mul_nonneg (mul_pos_of_neg_of_neg (hneg r hr) hd).le (sq_nonneg _)
    have hf : 0 ≤ f r := by
      apply sub_nonneg.mpr
      have hx : x t l ≤ x t r := by
        unfold x
        gcongr
        omega
      exact pow_le_pow_left₀ (x_pos ht _).le hx _
    have hg : g r = 0 := low_high t u (le_of_not_gt hr)
    simpa [hg] using mul_nonneg hf (sq_nonneg (w r))
  have h := nonneg_vanishing ht f g w heq hpos i (hi.trans_le (hl.trans hj))
  rw [hlow i hi] at h
  exact (mul_pos (mul_pos_of_neg_of_neg (hneg i hi) hd) (sq_pos_of_ne_zero he)).ne' h

end SphericalTrace
end

noncomputable section
open Finset Matrix

namespace SphericalTrace

def gram (t : ℝ) (l : ℕ) : Matrix (Fin l) (Fin l) ℝ :=
  Matrix.of fun i h => 1 / (x t i.val + x t h.val)

def residue (t : ℝ) (l : ℕ) : Matrix (Fin l) (Fin l) ℝ :=
  diagonal fun i => d t (range l) i.val

def scale (t : ℝ) (j n l : ℕ) : Matrix (Fin l) (Fin l) ℝ :=
  diagonal fun i => b t (Ico j n) (x t i.val)

def traceM (t : ℝ) (j n l : ℕ) :=
  residue t l * gram t l * scale t j n l

def edgeM (t : ℝ) (j n l : ℕ) : Matrix (Fin (n-j)) (Fin l) ℝ :=
  Matrix.of fun k i => 1 / (x t i.val + x t (j+k.val))

def weighted (t : ℝ) (l : ℕ) : Matrix (Fin l) (Fin l) ℝ :=
  Matrix.of fun r i => Real.sqrt (2*x t r.val) * v t i.val r.val

lemma scaled_unit {t : ℝ} (ht : 0 < t) {j l : ℕ} (hl : l ≤ j) (n : ℕ) :
    IsUnit (scale t j n l) := by
  rw [scale,Matrix.isUnit_diagonal,Pi.isUnit_iff]
  intro i
  exact isUnit_iff_ne_zero.mpr (b_ne ht (by simp [(i.isLt.trans_le hl).not_ge]))

lemma weighted_prod {t : ℝ} (ht : 0 < t) (l : ℕ) :
    (weighted t l)ᵀ * weighted t l = gram t l := by
  ext i h
  rw [mul_apply]
  change _ = 1 / (x t i.val + x t h.val)
  rw [← kernel ht _ h.isLt, innerW, ← Fin.sum_univ_eq_sum_range]
  refine sum_congr rfl fun r _ => ?_
  simp only [weighted,transpose_apply,of_apply]
  have hz := Real.sq_sqrt (mul_pos (show (0:ℝ)<2 by norm_num) (x_pos ht r.val)).le
  linear_combination v t i.val r.val * v t h.val r.val * hz

lemma res_gram {t : ℝ} (ht : 0 < t) (l : ℕ) :
    residue t l * gram t l * (residue t l * gram t l) = 1 := by
  ext i j
  have hx := cauchy_invol ht (mem_range.mpr i.isLt) (mem_range.mpr j.isLt)
  rw [← Fin.sum_univ_eq_sum_range] at hx
  simp only [← Fin.ext_iff] at hx
  rw [one_apply,← hx,mul_sum,mul_apply]
  refine sum_congr rfl fun k _ => ?_
  simp only [residue,gram,diagonal_mul,of_apply]
  rw [add_comm (x t i.val) (x t k.val)]
  ring

lemma gram_res {t : ℝ} (ht : 0 < t) (l : ℕ) :
    gram t l * residue t l * (gram t l * residue t l) = 1 := by
  have hg : (gram t l)ᵀ = gram t l := by
    ext i k
    simp [gram,add_comm]
  have hr : (residue t l)ᵀ = residue t l := by simp [residue]
  simpa only [transpose_mul,transpose_one,hg,hr] using congrArg Matrix.transpose (res_gram ht l)

lemma res_unit {t : ℝ} (ht : 0 < t) (l : ℕ) :
    IsUnit (residue t l * gram t l) := by
  rw [Matrix.isUnit_iff_isUnit_det]
  exact Matrix.isUnit_det_of_right_inverse (res_gram ht l)

lemma gram_unit {t : ℝ} (ht : 0 < t) (l : ℕ) : IsUnit (gram t l) := by
  rw [Matrix.isUnit_iff_isUnit_det]
  have h := res_gram ht l
  rw [← mul_assoc] at h
  exact Matrix.isUnit_det_of_left_inverse h

lemma trace_unit {t : ℝ} (ht : 0 < t) {j l : ℕ} (hl : l ≤ j) (n : ℕ) :
    IsUnit (traceM t j n l) :=
  (res_unit ht l).mul (scaled_unit ht hl n)

lemma ds_comm (t : ℝ) (j n l : ℕ) :
    scale t j n l * residue t l = residue t l * scale t j n l := by
  unfold residue scale
  rw [diagonal_mul_diagonal,diagonal_mul_diagonal]
  congr 1
  funext i
  exact mul_comm _ _

lemma gram_trace_square {t : ℝ} (ht : 0 < t) (j n l : ℕ) :
    gram t l * (traceM t j n l * traceM t j n l) =
      scale t j n l * gram t l * scale t j n l := by
  have h := gram_res ht l
  calc
    _ = gram t l * residue t l * gram t l * (scale t j n l * residue t l) *
        gram t l * scale t j n l := by simp only [traceM,mul_assoc]
    _ = (gram t l * residue t l * (gram t l * residue t l)) *
        (scale t j n l * gram t l * scale t j n l) := by rw [ds_comm];simp only [mul_assoc]
    _ = _ := by rw [h,one_mul]

lemma gram_mv {t : ℝ} (ht : 0 < t) {n l : ℕ} (hl : l ≤ n) (u : Fin l → ℝ) (i : Fin l) :
    (gram t l *ᵥ u) i = innerW t n (v t i.val) (low t u) := by
  rw [inner_swap, pair_low ht u (i.isLt.trans_le hl), testTail, mulVec, dotProduct]
  refine sum_congr rfl fun k _ => ?_
  simp only [gram,of_apply]
  rw [add_comm (x t i.val) (x t k.val)]
  ring

lemma proj_mv {t : ℝ} (ht : 0 < t) {n j l : ℕ} (hl : l ≤ j) (hj : j ≤ n)
    (u : Fin l → ℝ) (i : Fin l) :
    ((scale t j n l * gram t l * scale t j n l) *ᵥ u) i =
      innerW t n (v t i.val) (projected t j n u) := by
  rw [inner_swap]
  unfold projected
  rw [inner_lin,mulVec,dotProduct]
  refine sum_congr rfl fun k _ => ?_
  rw [W_inner ht (k.isLt.trans_le hl) (i.isLt.trans_le (hl.trans hj))]
  simp only [scale,mul_diagonal,diagonal_mul,gram,of_apply]
  rw [add_comm (x t i.val) (x t k.val)]
  ring

lemma compressed_iff {t μ : ℝ} (ht : 0 < t) {j n l : ℕ} (hl : l ≤ j) (hj : j ≤ n)
    (u : Fin l → ℝ) :
    Compressed t j n u μ ↔ (traceM t j n l * traceM t j n l) *ᵥ u = μ • u := by
  rw [← (Matrix.mulVec_injective_of_isUnit (gram_unit ht l)).eq_iff,
    mulVec_smul, mulVec_mulVec, gram_trace_square ht]
  constructor
  · intro h
    funext i
    rw [proj_mv ht hl hj,Pi.smul_apply,smul_eq_mul,gram_mv ht (hl.trans hj)]
    exact h i.val i.isLt
  · intro h i hi
    have hx := congrFun h (⟨i,hi⟩ : Fin l)
    rw [proj_mv ht hl hj,Pi.smul_apply,smul_eq_mul,gram_mv ht (hl.trans hj)] at hx
    exact hx

lemma edge_mv (t : ℝ) (n j : ℕ) {l : ℕ} (u : Fin l → ℝ) :
    edgeM t j n l *ᵥ u = 0 ↔ ∀ k ∈ Ico j n, testTail t u k = 0 := by
  have e (r : Fin (n-j)) :
      (edgeM t j n l *ᵥ u) r = testTail t u (j+r.val) := by
    unfold mulVec dotProduct testTail
    refine sum_congr rfl fun i _ => ?_
    simp only [edgeM,of_apply]
    ring
  constructor
  · intro h k hk
    obtain ⟨a,z⟩ := mem_Ico.mp hk
    let r : Fin (n-j) := ⟨k-j,by omega⟩
    rw [show k = j+r.val by dsimp [r]; omega,← e,h]
    rfl
  · intro h
    funext r
    rw [e,h _ (mem_Ico.mpr ⟨by omega,by omega⟩)]
    rfl

lemma edge_rank {t : ℝ} (ht : 0 < t) (j n l : ℕ) :
    (edgeM t j n l).rank = min l (n-j) := by
  let m := min l (n-j)
  let r : Fin m → Fin (n-j) := Fin.castLE (min_le_right _ _)
  let c : Fin m → Fin l := Fin.castLE (min_le_left _ _)
  have sub : (edgeM t j n l).submatrix r c = gram (t+j/2) m := by
    ext i h
    simp only [edgeM,gram,submatrix_apply, of_apply,r,c,Fin.val_castLE,x,Nat.cast_add]
    ring
  refine le_antisymm (le_min ?_ ?_) ?_
  · simpa using (edgeM t j n l).rank_le_card_width
  · simpa using (edgeM t j n l).rank_le_card_height
  · have h := (edgeM t j n l).rank_submatrix_le r c
    rw [sub, Matrix.rank_of_isUnit _ (gram_unit (by positivity : 0 < t+j/2) m), Fintype.card_fin] at h
    exact h

lemma square_rank {t : ℝ} (ht : 0 < t) {j n l : ℕ} (hl : l ≤ j) (hj : j ≤ n) :
    (traceM t j n l * traceM t j n l - 1).rank = min l (n-j) := by
  let T := traceM t j n l
  have h : LinearMap.ker (T*T-1).mulVecLin = LinearMap.ker (edgeM t j n l).mulVecLin := by
    ext u
    rw [LinearMap.mem_ker,LinearMap.mem_ker,mulVecLin_apply,mulVecLin_apply,sub_mulVec,
      one_mulVec,sub_eq_zero,edge_mv,← unit_iff_tail ht hl hj,compressed_iff ht hl hj,one_smul]
  have f := (T*T-1).mulVecLin.finrank_range_add_finrank_ker
  have g := (edgeM t j n l).mulVecLin.finrank_range_add_finrank_ker
  rw [h] at f
  rw [← edge_rank ht j n l]
  exact Nat.add_right_cancel (f.trans g.symm)

end SphericalTrace
end

noncomputable section
open Finset Matrix Polynomial
namespace SphericalTrace

lemma spectral_basis {t : ℝ} (ht : 0 < t) (j n l : ℕ) :
    ∃ (e : Fin l → ℝ) (P : Matrix (Fin l) (Fin l) ℝ), IsUnit P ∧
      traceM t j n l * P = P * diagonal e ∧
      (traceM t j n l).charpoly = ∏ i, (X - C (e i)) := by
  let T := residue t l * (weighted t l)ᵀ
  let W := weighted t l * scale t j n l
  have hM : traceM t j n l = T * W := by
    simp only [T,W,traceM,← mul_assoc]
    rw [mul_assoc (residue t l) (weighted t l)ᵀ,weighted_prod ht]
  have hT : IsUnit T := by
    have he : T * (weighted t l * (residue t l * gram t l)) = 1 := by
      calc
        _ = residue t l * ((weighted t l)ᵀ * weighted t l) * (residue t l * gram t l) :=
          by simp only [T,mul_assoc]
        _ = 1 := by rw [weighted_prod ht,res_gram ht]
    rw [Matrix.isUnit_iff_isUnit_det]
    exact Matrix.isUnit_det_of_right_inverse he
  let A := W * T
  have ha : A.IsHermitian := by
    show Aᴴ = A
    rw [conjTranspose_eq_transpose_of_trivial]
    simp only [A,W,T,transpose_mul,transpose_transpose]
    have hr : (residue t l)ᵀ = residue t l := by simp [residue]
    have hs : (scale t j n l)ᵀ = scale t j n l := by simp [scale]
    rw [hr,hs]
    simp only [mul_assoc]
    rw [← mul_assoc (residue t l),← ds_comm,mul_assoc]
  let U : Matrix (Fin l) (Fin l) ℝ := ha.eigenvectorUnitary
  have hU : IsUnit U := Unitary.isUnit_coe
  have hue : A * U = U * diagonal ha.eigenvalues := by
    conv_lhs =>
      lhs
      rw [ha.spectral_theorem,Unitary.conjStarAlgAut_apply]
    unfold U
    rw [mul_assoc,Unitary.coe_star_mul_self,mul_one]
    rfl
  refine ⟨ha.eigenvalues,T*U,hT.mul hU,?_,?_⟩
  · rw [hM,mul_assoc,← mul_assoc W,show W*T=A from rfl,hue,← mul_assoc T U]
  · rw [hM,Matrix.charpoly_mul_comm]
    simpa only [RCLike.ofReal_real_eq_id, id_eq] using ha.charpoly_eq

lemma boundary_comb (t : ℝ) (j n : ℕ) {l : ℕ} (u w : Fin l → ℝ) (a c : ℝ) :
    boundary t j n (a • u - c • w) = a * boundary t j n u - c * boundary t j n w := by
  have hp : projected t j n (a • u - c • w) =
      fun r => a * projected t j n u r - c * projected t j n w r := by
    funext r
    simp only [projected,Pi.sub_apply,Pi.smul_apply,smul_eq_mul,mul_sum,← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by ring
  unfold boundary
  rw [hp,inner_swap,inner_sub,inner_smul,inner_smul,inner_swap t n (projected t j n u),
    inner_swap t n (projected t j n w)]

def valid {l : ℕ} (j n : ℕ) (e : Fin l → ℝ) : Prop :=
  (∀ i, e i ≠ 0 ∧ |e i| ≤ 1) ∧
  (∀ i k, i ≠ k → |e i| = |e k| → |e i| = 1) ∧
  (univ.filter (fun i => |e i| = 1)).card = l - min l (n-j)

lemma eigen_card {l : ℕ} {A P : Matrix (Fin l) (Fin l) ℝ} {e : Fin l → ℝ}
    (hP : IsUnit P) (he : A * P = P * diagonal e) :
    (univ.filter (fun i => |e i| = 1)).card = l - (A * A - 1).rank := by
  classical
  have hdet := (Matrix.isUnit_iff_isUnit_det P).mp hP
  have h : (A*A-1)*P=P*diagonal (fun i => e i*e i - 1) := by
    rw [sub_mul,one_mul,mul_assoc,he,← mul_assoc,he,mul_assoc,diagonal_mul_diagonal]
    rw [show diagonal (fun i => e i * e i - 1) =
      diagonal (fun i => e i*e i) - (1 : Matrix (Fin l) (Fin l) ℝ) by
        ext i k
        by_cases h : i = k <;> simp [h,one_apply]]
    rw [mul_sub,mul_one]
  have hr := congrArg Matrix.rank h
  rw [rank_mul_eq_left_of_isUnit_det P _ hdet, rank_mul_eq_right_of_isUnit_det P _ hdet,
    rank_diagonal,Fintype.card_subtype] at hr
  have hz (a : ℝ) : a*a-1 ≠ 0 ↔ ¬|a| = 1 := by
    rw [Ne,sub_eq_zero,← pow_two,← sq_abs]
    have hn := abs_nonneg a
    constructor <;> intro h f <;> apply h <;> nlinarith
  simp_rw [hz] at hr
  have hcount := (univ : Finset (Fin l)).card_filter_add_card_filter_not (fun i => |e i|=1)
  rw [card_univ,Fintype.card_fin] at hcount
  omega

lemma get_spectrum {t : ℝ} (ht : 0 < t) {j l n : ℕ} (hl : l ≤ j) (hj : j ≤ n) :
    ∃ e : Fin l → ℝ, valid j n e ∧
      (traceM t j n l).charpoly = ∏ i, (X - C (e i)) := by
  obtain ⟨e,P,hP,he,hpoly⟩ := spectral_basis ht j n l
  let M := traceM t j n l
  let u : Fin l → Fin l → ℝ := fun i => P *ᵥ Pi.single i 1
  have hu (i : Fin l) : u i ≠ 0 := by
    intro h
    have hs := Matrix.mulVec_injective_of_isUnit hP (h.trans (mulVec_zero P).symm)
    have := congrFun hs i
    simp at this
  have hev (i : Fin l) : M *ᵥ u i = e i • u i := by
    unfold u M
    rw [mulVec_mulVec,he,← mulVec_mulVec,diagonal_mulVec_single,mul_one]
    have hs : (Pi.single i (e i) : Fin l → ℝ) = e i • Pi.single i 1 := by
      ext k
      by_cases h : k = i <;> simp [h]
    rw [hs,mulVec_smul]
  have hsq (i : Fin l) : (M*M) *ᵥ u i = (e i)^2 • u i := by
    rw [← mulVec_mulVec,hev,mulVec_smul,hev,smul_smul,pow_two]
  have hc (i : Fin l) : Compressed t j n (u i) (e i ^ 2) :=
    (compressed_iff ht hl hj _).mpr (hsq i)
  have hn (i : Fin l) : e i ≠ 0 := by
    intro h
    apply hu i
    apply Matrix.mulVec_injective_of_isUnit (trace_unit ht hl n)
    change M *ᵥ u i = M *ᵥ 0
    rw [hev,h,zero_smul,mulVec_zero]
  have hle (i : Fin l) := projected_bounded ht hl hj (hu i) (hc i)
  refine ⟨e,⟨fun i => ⟨hn i,?_⟩,?_,?_⟩,hpoly⟩
  · have := hle i
    rw [abs_le]
    constructor <;> nlinarith
  · intro i k hik hnow
    by_contra heq
    have he2 : e i ^ 2 = e k ^ 2 := by rw [← sq_abs,hnow,sq_abs]
    have hlt : e i ^ 2 < 1 := by
      have hne : e i ^ 2 ≠ 1 := by
        intro hh
        apply heq
        rw [← sq_abs] at hh
        nlinarith [abs_nonneg (e i)]
      exact lt_of_le_of_ne (hle i) hne
    let a := boundary t j n (u i)
    let c := boundary t j n (u k)
    have ha : a ≠ 0 := fun hz => hu i (simple ht hl hj (sq_pos_of_ne_zero (hn i)) hlt (hc i) hz)
    let w := c • u i - a • u k
    have hw : Compressed t j n w (e i ^ 2) := by
      rw [compressed_iff ht hl hj]
      change (M*M) *ᵥ (c • u i - a • u k) = _
      rw [mulVec_sub,mulVec_smul,mulVec_smul,hsq,hsq,← he2]
      unfold w
      rw [smul_sub,smul_comm c,smul_comm a]
    have hz : boundary t j n w = 0 := by
      unfold w
      rw [boundary_comb]
      exact sub_eq_zero.mpr (mul_comm c a)
    have heq0 := simple ht hl hj (sq_pos_of_ne_zero (hn i)) hlt hw hz
    have hx : c • (Pi.single i 1 : Fin l → ℝ) - a • Pi.single k 1 = 0 := by
      apply Matrix.mulVec_injective_of_isUnit hP
      rw [mulVec_sub,mulVec_smul,mulVec_smul,mulVec_zero]
      exact heq0
    apply ha
    simpa [Ne.symm hik] using congrFun hx k
  · rw [eigen_card hP he,square_rank ht hl hj]

end SphericalTrace
end

noncomputable section
open Finset Polynomial Filter Topology
open scoped unitInterval
namespace SphericalTrace

def listPoly {l : ℕ} (e : Fin l → ℝ) := ∏ i, (X - C (e i))

lemma list_roots {l : ℕ} (e : Fin l → ℝ) :
    (listPoly e).roots = univ.val.map e := by
  rw [← roots_multiset_prod_X_sub_C (univ.val.map e),Multiset.map_map]
  rfl

lemma list_eval {l : ℕ} (e : Fin l → ℝ) (z : ℝ) :
    (listPoly e).eval z = ∏ i, (z - e i) := by
  simp [listPoly,eval_prod]

lemma sorted_injective {l : ℕ} {a b : Fin l → ℝ} (ha : Monotone a) (hb : Monotone b)
    (he : (fun z => ∏ i, (z-a i)) = (fun z => ∏ i, (z-b i))) : a = b := by
  have hp : listPoly a = listPoly b :=
    Polynomial.funext (fun z => by rw [list_eval,list_eval];exact congrFun he z)
  have hr : univ.val.map a = univ.val.map b := by rw [← list_roots,← list_roots,hp]
  have hc (z : ℝ) :
      (univ.filter (fun i => a i ≤ z)).card = (univ.filter (fun i => b i ≤ z)).card := by
    have h := congrArg (fun s : Multiset ℝ => (s.filter (fun y => y ≤ z)).card) hr
    simp only [Multiset.filter_map,Multiset.card_map] at h
    exact h
  funext i
  refine le_antisymm ?_ ?_
  · rw [← Tuple.lt_card_le_iff_apply_le_of_monotone ha,hc,
      Tuple.lt_card_le_iff_apply_le_of_monotone hb]
  · rw [← Tuple.lt_card_le_iff_apply_le_of_monotone hb,← hc,
      Tuple.lt_card_le_iff_apply_le_of_monotone ha]

lemma continuous_sorted {l : ℕ} (e : I → Fin l → ℝ)
    (hb : ∀ t i, |e t i| ≤ 1)
    (hc : ∀ z : ℝ, Continuous (fun t => ∏ i, (z-e t i))) :
    Continuous (fun t => e t ∘ Tuple.sort (e t)) := by
  let S := Set.Icc (fun _ : Fin l => (-1:ℝ)) (fun _ => (1:ℝ)) ∩
      {f : Fin l → ℝ | Monotone f}
  have hs : IsCompact S := isCompact_Icc.inter_right isClosed_monotone
  let _ : CompactSpace S := isCompact_iff_compactSpace.mp hs
  let G : S → ℝ → ℝ := fun a z => ∏ i, (z-a.val i)
  have hg : Continuous G := continuous_pi fun z =>
    continuous_finsetProd _ fun i _ => continuous_const.sub
      ((continuous_apply i).comp continuous_subtype_val)
  have hi : Function.Injective G := fun a b h =>
    Subtype.ext (sorted_injective a.property.2 b.property.2 h)
  let g : I → S := fun t => ⟨e t ∘ Tuple.sort (e t),
    ⟨⟨(fun i => (abs_le.mp (hb t _)).1),(fun i => (abs_le.mp (hb t _)).2)⟩,
      Tuple.monotone_sort (e t)⟩⟩
  have h : Continuous g := by
    apply (hg.isClosedEmbedding hi).isEmbedding.continuous_iff.mpr
    apply continuous_pi
    intro z
    refine (hc z).congr (fun t => ?_)
    exact (Equiv.prod_comp (Tuple.sort (e t)) (fun i => z-e t i)).symm
  exact continuous_subtype_val.comp h

lemma relabel {l : ℕ} (e : I → Fin l → ℝ)
    (hb : ∀ t i, |e t i| ≤ 1)
    (hc : ∀ z : ℝ, Continuous (fun t => ∏ i, (z-e t i))) :
    ∃ p : I → Equiv.Perm (Fin l), (∀ i, p 0 i = i) ∧
      ∀ i, Continuous (fun t => e t (p t i)) := by
  let u := (Tuple.sort (e 0)).symm
  refine ⟨fun t => u.trans (Tuple.sort (e t)),fun i => Equiv.apply_symm_apply (Tuple.sort (e 0)) i,?_⟩
  intro i
  exact (continuous_apply (u i)).comp (continuous_sorted e hb hc)

def outer {l : ℕ} (e : Fin l → ℝ) := univ.filter fun i => |e i| = 1

lemma outer_perm {l : ℕ} (e : Fin l → ℝ) (p : Equiv.Perm (Fin l)) :
    (outer (e ∘ p)).card = (outer e).card := by
  unfold outer
  rw [card_filter,card_filter]
  exact Equiv.sum_comp p (fun i => if |e i|=1 then (1:ℕ) else 0)

lemma outer_fixed {l : ℕ} {g : I → Fin l → ℝ}
    (hc : ∀ i, Continuous (fun t => g t i))
    (hcst : ∀ t, (outer (g t)).card = (outer (g 0)).card) :
    ∀ t, outer (g t) = outer (g 0) := by
  have h : IsLocallyConstant (fun t => outer (g t)) := by
    apply (IsLocallyConstant.iff_eventually_eq _).mpr
    intro t
    have hne : ∀ᶠ y in 𝓝 t, ∀ i, |g t i| ≠ 1 → |g y i| ≠ 1 := by
      rw [Filter.eventually_all]
      intro i
      by_cases he : |g t i| = 1
      · exact Eventually.of_forall fun _ h => (h he).elim
      · exact ((hc i).abs.continuousAt.eventually_ne he).mono fun _ hx _ => hx
    filter_upwards [hne] with y hy
    apply eq_of_subset_of_card_le
    · intro i hi
      exact mem_filter.mpr ⟨mem_univ _,by
        by_contra h
        exact hy i h (mem_filter.mp hi).2⟩
    · rw [hcst t,hcst y]
  intro t
  exact h.apply_eq_of_preconnectedSpace t 0

lemma outer_equal_pair {l : ℕ} {g : I → Fin l → ℝ}
    (hc : ∀ i, Continuous (fun t => g t i))
    (hcount : ∀ t, (outer (g t)).card = (outer (g 0)).card ∨
      (outer (g t)).card ≤ 1 ∧ (outer (g 0)).card ≤ 1)
    (i k : Fin l) (hik : i ≠ k) (t : I) :
    (|g t i|=1 ∧ |g t k|=1) ↔ (|g 0 i|=1 ∧ |g 0 k|=1) := by
  by_cases h0 : (outer (g 0)).card ≤ 1
  · have hn (a : I) : ¬ (|g a i|=1 ∧ |g a k|=1) := by
      rintro ⟨hi,hk⟩
      have h : (outer (g a)).card ≤ 1 :=
        (hcount a).elim (fun e => e.le.trans h0) (fun e => e.1)
      exact hik ((Finset.card_le_one.mp h) i (mem_filter.mpr ⟨mem_univ _,hi⟩) k
        (mem_filter.mpr ⟨mem_univ _,hk⟩))
    exact iff_of_false (hn t) (hn 0)
  · have ht := outer_fixed hc (fun a => (hcount a).resolve_right (fun h => h0 h.2)) t
    have h (r : Fin l) : |g t r|=1 ↔ |g 0 r|=1 := by
      simpa [outer] using (show r ∈ outer (g t) ↔ r ∈ outer (g 0) by rw [ht])
    rw [h,h]

def ordered {l : ℕ} (e : Fin l → ℝ) : Prop :=
  (∀ i, 0 ≤ (-1:ℝ)^i.val * e i) ∧ Antitone (fun i => |e i|)

lemma ordered_end {l : ℕ} (g : I → Fin l → ℝ)
    (hc : ∀ i, Continuous (fun t => g t i)) (hz : ∀ t i, g t i ≠ 0)
    (he : ∀ t i k, i ≠ k → |g t i| = |g t k| → |g t i| = 1)
    (hcount : ∀ t, (outer (g t)).card = (outer (g 0)).card ∨
      (outer (g t)).card ≤ 1 ∧ (outer (g 0)).card ≤ 1)
    (ho : ordered (g 0)) : ordered (g 1) := by
  constructor
  · intro i
    by_contra! hn
    have hcon : Continuous (fun t => (-1:ℝ)^i.val * g t i) := continuous_const.mul (hc i)
    obtain ⟨t,ht⟩ := intermediate_value_univ (1:I) 0 hcon ⟨hn.le,ho.1 i⟩
    exact mul_ne_zero (pow_ne_zero _ (by norm_num)) (hz t i) ht
  · intro i k hik
    by_cases h : i = k
    · subst k
      exact le_rfl
    change |g 1 k| ≤ |g 1 i|
    by_contra! hn
    obtain ⟨t,ht⟩ := intermediate_value_univ₂ (hc i).abs (hc k).abs hn.le (ho.2 hik)
    have hai := he t i k h ht
    have hzero := (outer_equal_pair hc hcount i k h t).mp ⟨hai,ht ▸ hai⟩
    obtain ⟨hi,hk⟩ := (outer_equal_pair hc hcount i k h 1).mpr hzero
    exact hn.ne (hi.trans hk.symm)

end SphericalTrace
end

noncomputable section
open Finset Matrix Polynomial
open scoped unitInterval
namespace SphericalTrace

def curve (t : ℝ) (j n l : ℕ) : Matrix (Fin l) (Fin l) ℝ :=
  Matrix.of fun i k =>
    b t ((range l).erase i.val) (-x t i.val) *
      (if i = k then 1 else 2 * x t i.val / (x t i.val + x t k.val)) *
      b t (Ico j n) (x t k.val)

lemma curve_pos {t : ℝ} (ht : 0 < t) (j n l : ℕ) :
    curve t j n l = traceM t j n l := by
  ext i k
  simp only [curve,of_apply,traceM,residue,gram,scale,diagonal_mul,mul_diagonal,d]
  have hp := x_pos ht i.val
  by_cases he : i = k
  · subst k
    rw [if_pos rfl]
    field_simp
    ring
  · rw [if_neg he]
    ring

lemma curve_cont {l j : ℕ} (hl : l ≤ j) (n : ℕ) :
    Continuous (fun t : I => curve (t:ℝ) j n l) := by
  have hc (i : ℕ) : Continuous (fun t : I => x (t:ℝ) i) :=
    continuous_subtype_val.add continuous_const
  have hp (i : ℕ) (t : I) : 0 ≤ x (t:ℝ) i :=
    add_nonneg t.property.1 (Nat.cast_nonneg _)
  have hs (i : ℕ) (hi : 0 < i) (t : I) : 0 < x (t:ℝ) i :=
    add_pos_of_nonneg_of_pos t.property.1 (Nat.cast_pos.mpr hi)
  refine continuous_matrix fun i k => ?_
  simp only [curve,of_apply,b]
  refine Continuous.mul (Continuous.mul ?_ ?_) ?_
  · refine continuous_finsetProd _ fun u hu => ?_
    refine ((hc u).sub (hc i.val).neg).div ((hc u).add (hc i.val).neg) fun t => ?_
    rw [← sub_eq_add_neg]
    exact sub_ne_zero.mpr (x_ne _ (mem_erase.mp hu).1)
  · by_cases h : i = k
    · simp only [if_pos h]
      exact continuous_const
    · simp only [if_neg h]
      refine (continuous_const.mul (hc i.val)).div ((hc i.val).add (hc k.val)) fun t => ?_
      by_cases hi : 0 < i.val
      · exact (add_pos_of_pos_of_nonneg (hs _ hi t) (hp _ t)).ne'
      · have hk : 0 < k.val := by
          have hne : i.val ≠ k.val := fun hh => h (Fin.ext hh)
          omega
        exact (add_pos_of_nonneg_of_pos (hp _ t) (hs _ hk t)).ne'
  · refine continuous_finsetProd _ fun u hu => ?_
    refine ((hc u).sub (hc k.val)).div ((hc u).add (hc k.val)) fun t => ?_
    have hu' := (mem_Ico.mp hu).1
    exact (add_pos_of_pos_of_nonneg (hs u (by have := k.isLt; omega) t) (hp _ t)).ne'

lemma zero_product {s : Finset ℕ} (hs : ∀ i ∈ s, i ≠ 0) :
    b 0 s 0 = 1 := by
  refine prod_eq_one fun i hi => ?_
  have hx : x 0 i ≠ 0 := by simpa [x] using hs i hi
  simp only [sub_zero,add_zero,div_self hx]

lemma initial_row (j n l : ℕ) (k : Fin (l+1)) :
    curve 0 (j+1) (n+1) (l+1) 0 k = if 0 = k then 1 else 0 := by
  simp only [curve,of_apply,Fin.val_zero,show x 0 0 = 0 by simp [x],neg_zero]
  split_ifs with h
  · subst k
    simp only [Fin.val_zero,show x 0 0 = 0 by simp [x]]
    rw [zero_product (fun i hi => (mem_erase.mp hi).1),
      zero_product (fun i hi => (Nat.succ_pos j).trans_le (mem_Ico.mp hi).1 |>.ne')]
    simp
  · simp

lemma erase_product (l i : ℕ) (f : ℕ → ℝ) :
    (∏ k ∈ (range l).erase i, f k) = ∏ k ∈ range l, if k ≠ i then f k else 1 := by
  rw [← prod_filter]
  congr 1
  ext
  simp [and_comm]

lemma initial_block (j n l : ℕ) (i k : Fin l) :
    curve 0 (j+1) (n+1) (l+1) i.succ k.succ = -traceM 1 j n l i k := by
  have hx (r : ℕ) : x 0 (r+1) = x 1 r := by simp [x,add_comm]
  have hi : x 1 i.val ≠ 0 := (x_pos one_pos _).ne'
  rw [← curve_pos one_pos]
  simp only [curve,of_apply,Fin.val_succ,Fin.succ_inj,hx,b]
  rw [erase_product,erase_product,prod_range_succ',← prod_Ico_add' _ j n 1]
  simp only [hx,Nat.add_right_cancel_iff,Nat.zero_ne_add_one,ne_eq,not_false_eq_true,
    if_true,show x 0 0 = 0 by simp [x],zero_sub,neg_neg,zero_add,div_neg,div_self hi]
  ring

def extend {l : ℕ} (e : Fin l → ℝ) : Fin (l+1) → ℝ :=
  Fin.cases 1 (fun i => -e i)

@[simp] lemma extend_zero {l : ℕ} (e : Fin l → ℝ) : extend e 0 = 1 := rfl
@[simp] lemma extend_succ {l : ℕ} (e : Fin l → ℝ) (i : Fin l) :
    extend e i.succ = -e i := by simp [extend]

lemma initial_poly {l j n : ℕ} {e : Fin l → ℝ}
    (hp : (traceM 1 j n l).charpoly = listPoly e) :
    (curve 0 (j+1) (n+1) (l+1)).charpoly = listPoly (extend e) := by
  apply Polynomial.funext
  intro z
  let A := curve 0 (j+1) (n+1) (l+1)
  have hb : (Matrix.scalar (Fin (l+1)) z - A).submatrix Fin.succ Fin.succ =
      -(Matrix.scalar (Fin l) (-z) - traceM 1 j n l) := by
    ext i k
    by_cases h : i = k <;> simp [A,initial_block,Matrix.scalar_apply,h]
    ring
  rw [Matrix.eval_charpoly,det_succ_row_zero,sum_eq_single (0 : Fin (l+1))]
  · dsimp only [A] at hb
    have hsucc : Fin.succAbove (0 : Fin (l+1)) = Fin.succ := funext fun i => Fin.zero_succAbove i
    rw [hsucc,hb,det_neg,← Matrix.eval_charpoly,hp,list_eval,list_eval,
      Fin.prod_univ_succ]
    have hh : (∏ i, (-z-e i)) = (-1 : ℝ)^l * ∏ i : Fin l, (z-extend e i.succ) := by
      rw [show (-1:ℝ)^l = ∏ _ : Fin l, (-1:ℝ) by simp,← prod_mul_distrib]
      refine prod_congr rfl fun i _ => ?_
      rw [extend_succ]
      ring
    rw [hh]
    simp only [Matrix.sub_apply,Matrix.scalar_apply,diagonal_apply_eq,initial_row,if_true,
      Fin.val_zero,pow_zero,one_mul,Fintype.card_fin,extend_zero]
    rw [← mul_assoc ((-1:ℝ)^l),← mul_pow]
    norm_num
  · intro i _ hi
    simp [Matrix.scalar_apply,initial_row,Ne.symm hi]
  · simp

end SphericalTrace
end

noncomputable section
open Finset Matrix Polynomial
open scoped unitInterval
namespace SphericalTrace

lemma extend_ordered {l j n : ℕ} {e : Fin l → ℝ} (hv : valid j n e) (ho : ordered e) :
    ordered (extend e) := by
  constructor
  · intro i
    cases i using Fin.cases with
    | zero => simp
    | succ i =>
      rw [Fin.val_succ,pow_succ,extend_succ,mul_assoc,neg_one_mul,neg_neg]
      exact ho.1 i
  · intro i k hik
    change |extend e k| ≤ |extend e i|
    cases k using Fin.cases with
    | zero =>
      have hi : i = 0 := le_antisymm hik (Fin.zero_le _)
      rw [hi]
    | succ k =>
      cases i using Fin.cases with
      | zero => simpa using (hv.1 k).2
      | succ i => simpa using ho.2 (Fin.succ_le_succ_iff.mp hik)

lemma extended_valid {l j n : ℕ} {e : Fin l → ℝ} (hv : valid j n e) :
    (∀ i, extend e i ≠ 0 ∧ |extend e i| ≤ 1) ∧
    (∀ i k, i ≠ k → |extend e i| = |extend e k| → |extend e i| = 1) ∧
    (outer (extend e)).card = l - min l (n-j) + 1 := by
  refine ⟨?_,?_,?_⟩
  · intro i
    cases i using Fin.cases with
    | zero => simp
    | succ i => simpa using hv.1 i
  · intro i k hik h
    cases i using Fin.cases with
    | zero => simp
    | succ i =>
      cases k using Fin.cases with
      | zero => simpa using h
      | succ k =>
        simp only [extend_succ,abs_neg] at h ⊢
        exact hv.2.1 _ _ (fun he => hik (congrArg Fin.succ he)) h
  · unfold outer
    rw [card_filter,Fin.sum_univ_succ,← hv.2.2,card_filter]
    simp [add_comm]

lemma path_step {l j n : ℕ} (hl : l ≤ j) (hj : j ≤ n) {a : Fin l → ℝ}
    (hva : valid j n a) (hoa : ordered a) (hpa : (traceM 1 j n l).charpoly = listPoly a) :
    ∃ e : Fin (l+1) → ℝ, valid (j+1) (n+1) e ∧ ordered e ∧
      (traceM 1 (j+1) (n+1) (l+1)).charpoly = listPoly e := by
  classical
  let M : I → Matrix (Fin (l+1)) (Fin (l+1)) ℝ := fun t => curve t (j+1) (n+1) (l+1)
  have hfamily (t : I) : ∃ e : Fin (l+1) → ℝ,
      (∀ i, e i ≠ 0 ∧ |e i| ≤ 1) ∧
      (∀ i k, i ≠ k → |e i| = |e k| → |e i| = 1) ∧
      (M t).charpoly = listPoly e ∧
      (t = 0 → e = extend a) ∧ (t ≠ 0 → valid (j+1) (n+1) e) := by
    by_cases h : t = 0
    · subst t
      obtain ⟨h1,h2,_⟩ := extended_valid hva
      exact ⟨extend a,h1,h2,initial_poly hpa,fun _ => rfl,fun hn => (hn rfl).elim⟩
    · have ht : 0 < (t : ℝ) := lt_of_le_of_ne t.property.1 (fun he => h (Subtype.ext he.symm))
      obtain ⟨e,hv,hp⟩ := get_spectrum ht (Nat.succ_le_succ hl) (Nat.succ_le_succ hj)
      refine ⟨e,hv.1,hv.2.1,?_,fun he => (h he).elim,fun _ => hv⟩
      unfold M
      rw [curve_pos ht]
      exact hp
  choose e he using hfamily
  have he0 : e 0 = extend a := (he 0).2.2.2.1 rfl
  have hdet (z : ℝ) : Continuous (fun t => ∏ i, (z-e t i)) := by
    have hc : Continuous M := curve_cont (Nat.succ_le_succ hl) _
    have hm : Continuous (fun t => Matrix.scalar (Fin (l+1)) z - M t) := continuous_const.sub hc
    apply hm.matrix_det.congr
    intro t
    rw [← Matrix.eval_charpoly,(he t).2.2.1,list_eval]
  obtain ⟨p,hp0,hc⟩ := relabel e (fun t i => ((he t).1 i).2) hdet
  let g : I → Fin (l+1) → ℝ := fun t => e t ∘ p t
  have hg0 : g 0 = extend a := by
    funext i
    simp only [g,Function.comp_apply,hp0,he0]
  have hg1 (t : I) (i : Fin (l+1)) : g t i ≠ 0 ∧ |g t i| ≤ 1 := (he t).1 _
  have hg2 (t : I) (i k : Fin (l+1)) (h : i ≠ k) :
      |g t i| = |g t k| → |g t i| = 1 := (he t).2.1 _ _ ((p t).injective.ne h)
  have hg3 (t : I) (ht : t ≠ 0) :
      (outer (g t)).card = l+1-min (l+1) ((n+1)-(j+1)) :=
    (outer_perm _ _).trans ((he t).2.2.2.2 ht).2.2
  have hcount (t : I) : (outer (g t)).card = (outer (g 0)).card ∨
      (outer (g t)).card ≤ 1 ∧ (outer (g 0)).card ≤ 1 := by
    by_cases ht : t = 0
    · exact Or.inl (by rw [ht])
    rw [hg3 t ht,hg0,(extended_valid hva).2.2]
    omega
  refine ⟨g 1,⟨hg1 1,hg2 1,hg3 1 one_ne_zero⟩,
    ordered_end g hc (fun t i => (hg1 t i).1) hg2 hcount (hg0.symm ▸ extend_ordered hva hoa),?_⟩
  have hM : M 1 = traceM 1 (j+1) (n+1) (l+1) := curve_pos one_pos _ _ _
  rw [← hM,(he 1).2.2.1]
  exact (Equiv.prod_comp (p 1) (fun i => X-C (e 1 i))).symm

lemma alternating_spectrum {l j n : ℕ} (hl : l ≤ j) (hj : j ≤ n) :
    ∃ e : Fin l → ℝ, valid j n e ∧ ordered e ∧
      (traceM 1 j n l).charpoly = listPoly e := by
  induction l generalizing j n with
  | zero =>
    refine ⟨fun _ => 0,?_,?_,?_⟩
    · simp [valid]
    · exact ⟨fun i => Fin.elim0 i,fun {i} => Fin.elim0 i⟩
    · simp [listPoly,Matrix.charpoly]
  | succ l ih =>
    obtain ⟨j,rfl⟩ := Nat.exists_eq_succ_of_ne_zero (show j ≠ 0 by omega)
    obtain ⟨n,rfl⟩ := Nat.exists_eq_succ_of_ne_zero (show n ≠ 0 by omega)
    obtain ⟨a,hv,ho,hp⟩ := ih (Nat.le_of_succ_le_succ hl) (Nat.le_of_succ_le_succ hj)
    exact path_step (by omega) (by omega) hv ho hp

end SphericalTrace
end

noncomputable section
namespace SphericalTrace
open Finset Polynomial
/- The finite scalar reductions and basic trace criterion below are adapted
from open-math-agents, reductions/mo-168131.R1.H4.R1.lean and the corresponding
proofs of H1, H2 and H3 at revision b9e5d9997deed9d0eb877fe4e3b88cbecda4337b.
The spectral argument above uses a different matrix ordering. -/
/-- Diagonal factors from inverting the initial Cauchy block. -/
def H1 : Prop :=
  let c := fun j k : ℕ => (j.choose k : ℝ) * (j+k).choose k
  ∀ l i : ℕ, i < l →
    (∏ h ∈ (range l).erase i, ((h : ℝ)+1+(i+1)) / ((h : ℝ)-i)) =
      (-1 : ℝ)^i * c l (i+1) / 2

/-- Diagonal factors from eliminating the final Cauchy block. -/
def H2 : Prop :=
  let c := fun j k : ℕ => (j.choose k : ℝ) * (j+k).choose k
  ∀ n j k : ℕ, k ≤ j → j ≤ n →
    (∏ h ∈ Ico j n, ((h : ℝ)+1-k) / ((h : ℝ)+1+k)) = c j k / c n k

/-- Alternating real spectrum with decreasing moduli bounds the trace. -/
def H3 : Prop :=
  ∀ (l : ℕ) (M : Matrix (Fin l) (Fin l) ℝ) (s : ℕ → ℝ),
    (∀ i < l, 0 ≤ s i) → s 0 ≤ 1 → Antitone s →
    M.charpoly = ∏ i ∈ range l, (X - C ((-1 : ℝ)^i * s i)) →
    0 ≤ M.trace ∧ M.trace ≤ 1


-- Credit: @dzako (original proof)
-- Source: https://github.com/lefttosolve2/open-math-agents/pull/337291
-- Credit: @gaogentleman-beep (shortening)

private theorem stepC (j k : ℕ) :
    ((j+1).choose k : ℝ) * ((j+1+k).choose k : ℝ) * (j+1-(k : ℝ)) =
    (j.choose k : ℝ) * ((j+k).choose k : ℝ) * (j+1+(k : ℝ)) := by
  by_cases h : k ≤ j+1
  · have a := congrArg (Nat.cast : ℕ → ℝ) (Nat.choose_mul_succ_eq j k)
    rw [Nat.cast_mul,Nat.cast_mul,Nat.cast_sub h] at a
    push_cast at a
    have b := congrArg (Nat.cast : ℕ → ℝ) (Nat.choose_mul_succ_eq (j+k) k)
    rw [show j+k+1-k = j+1 by omega,show j+k+1 = j+1+k by omega] at b
    push_cast at b
    linear_combination - ((j+1+k).choose k : ℝ) * a - (j.choose k : ℝ) * b
  simp [Nat.choose_eq_zero_of_lt (show j+1 < k by omega),Nat.choose_eq_zero_of_lt (show j < k by omega)]

private theorem baseFactor (i : ℕ) :
    (∏ h ∈ range i, ((h : ℝ)+1+(i+1)) / ((h : ℝ)-i)) =
      (-1 : ℝ)^i * ((i+1+i).choose i : ℝ) := by
  have top : (∏ h ∈ range i, ((h : ℝ)+1+(i+1))) =
      (i.factorial : ℝ) * ((i+1+i).choose i : ℝ) := by
    have e := congrArg (Nat.cast : ℕ → ℝ) (Nat.ascFactorial_eq_factorial_mul_choose (i+1) i)
    rw [Nat.ascFactorial_eq_prod_range,Nat.cast_prod,Nat.cast_mul] at e
    rw [← e]
    refine prod_congr rfl fun h _ => ?_
    push_cast
    ring
  have bot : (∏ h ∈ range i, ((h : ℝ)-i)) = (-1 : ℝ)^i * i.factorial := by
    rw [← Nat.descFactorial_self i, Nat.descFactorial_eq_prod_range, ← prod_range_natCast_sub]
    simpa only [neg_sub, card_range] using prod_neg (s := range i) (fun h => (i : ℝ) - h)
  rw [prod_div_distrib,top,bot]
  have z : (i.factorial : ℝ) ≠ 0 := by exact_mod_cast Nat.factorial_ne_zero i
  rw [div_eq_iff (mul_ne_zero (by exact pow_ne_zero i (by norm_num)) z)]
  have e : (-1 : ℝ)^i * (-1)^i = 1 := by rw [← mul_pow]; simp
  linear_combination - (i.factorial : ℝ) * ((i+1+i).choose i : ℝ) * e

theorem scalar1 : H1 := by
  unfold H1
  intro c l i hi
  change i+1 ≤ l at hi
  induction l, hi using Nat.le_induction with
  | base =>
    rw [range_add_one,erase_insert (notMem_range_self),baseFactor]
    have a := Nat.choose_symm (show i ≤ i+1+i by omega)
    rw [show i+1+i-i = i+1 by omega] at a
    unfold c
    rw [Nat.choose_self, Nat.cast_one,one_mul,show i+1+(i+1) = i+1+i+1 by omega,
      Nat.choose_succ_succ,a]
    push_cast
    ring
  | succ l hl ih =>
    rw [range_add_one,erase_insert_of_ne (by omega),prod_insert (by simp),ih]
    have h : (l : ℝ)-i ≠ 0 := sub_ne_zero.mpr (ne_of_gt (by exact_mod_cast (show i < l from hl)))
    have e : c (l+1) (i+1) * (l+1-((i+1 : ℕ) : ℝ)) =
        c l (i+1) * (l+1+((i+1 : ℕ) : ℝ)) := stepC l (i+1)
    rw [Nat.cast_add,Nat.cast_one] at e
    field_simp
    linear_combination -e

theorem scalar2 : H2 := by
  unfold H2
  intro c n j k hkj hjn
  have pos (m : ℕ) (hm : k ≤ m) : 0 < c m k := by
    unfold c
    exact mul_pos (by exact_mod_cast Nat.choose_pos hm)
      (by exact_mod_cast Nat.choose_pos (show k ≤ m+k by omega))
  induction n, hjn using Nat.le_induction with
  | base => simp [div_self (pos j hkj).ne']
  | succ n hj ih =>
    rw [prod_Ico_succ_top hj,ih]
    have p := pos n (by omega)
    have q := pos (n+1) (by omega)
    have e : c (n+1) k * (n+1-(k : ℝ)) = c n k * (n+1+(k : ℝ)) := stepC n k
    field_simp
    linear_combination c j k * e

-- Credit: @dzako (original proof)
-- Source: https://github.com/lefttosolve2/open-math-agents/pull/337308
-- Credit: @gaogentleman-beep (shortening)

private theorem altTrace (l : ℕ) (s : ℕ → ℝ)
    (hp : ∀ i < l, 0 ≤ s i) (hm : Antitone s) (h0 : 0 ≤ s 0) :
    0 ≤ ∑ i ∈ range l, (-1 : ℝ)^i * s i ∧
    (∑ i ∈ range l, (-1 : ℝ)^i * s i) ≤ s 0 := by
  induction l generalizing s with
  | zero => simp [h0]
  | succ l ih =>
    cases l with
    | zero => simp [h0]
    | succ l =>
      have t := ih (fun i => s (i+1)) (fun i hi => hp _ (by omega))
        (fun i j h => hm (Nat.add_le_add_right h 1)) (hp 1 (by omega))
      change 0 ≤ ∑ i ∈ range (l+1), (-1 : ℝ)^i * s (i+1) ∧
          (∑ i ∈ range (l+1), (-1 : ℝ)^i * s (i+1)) ≤ s 1 at t
      have z : (∑ i ∈ range (l+1+1), (-1 : ℝ)^i * s i) =
          s 0 - (∑ i ∈ range (l+1), (-1 : ℝ)^i * s (i+1)) := by
        rw [sum_range_succ',sub_eq_add_neg, ← sum_neg_distrib,add_comm]
        simp [pow_succ]
      rw [z]
      exact ⟨sub_nonneg.mpr (t.2.trans (hm (by decide))),sub_le_self _ t.1⟩

theorem scalar3 : H3 := by
  intro l M s hp ho hm he
  rw [Matrix.trace_eq_neg_charpoly_nextCoeff,he,prod_X_sub_C_nextCoeff (fun i => (-1 : ℝ)^i * s i),neg_neg]
  by_cases h : l = 0
  · simp [h]
  obtain ⟨lo,hi⟩ := altTrace l s hp hm (hp 0 (by omega))
  exact ⟨lo,hi.trans ho⟩

lemma ordered_char {l j n : ℕ} (hl : l ≤ j) (hj : j ≤ n) :
    ∃ s : ℕ → ℝ, (∀ i < l, 0 ≤ s i) ∧ s 0 ≤ 1 ∧ Antitone s ∧
      (traceM 1 j n l).charpoly = ∏ i ∈ range l, (X - C ((-1 : ℝ)^i * s i)) := by
  obtain ⟨e,hv,ho,hp⟩ := alternating_spectrum hl hj
  let s := fun i : ℕ => if h : i < l then |e ⟨i,h⟩| else 0
  refine ⟨s,?_,?_,?_,?_⟩
  · intro i hi
    simp only [s,dif_pos hi,abs_nonneg]
  · by_cases h : 0 < l
    · exact (dif_pos h).le.trans (hv.1 ⟨0,h⟩).2
    · simp [s,h]
  · intro i k hik
    by_cases hk : k < l
    · have hi := hik.trans_lt hk
      simp only [s,dif_pos hk,dif_pos hi]
      exact ho.2 (show (⟨i,hi⟩ : Fin l) ≤ ⟨k,hk⟩ from hik)
    · simp only [s,dif_neg hk]
      split <;> simp
  rw [hp,← Fin.prod_univ_eq_prod_range]
  refine prod_congr rfl fun i _ => ?_
  have h : (-1:ℝ)^i.val * |e i| = e i := by
    have h' := abs_of_nonneg (ho.1 i)
    rw [abs_mul,abs_neg_one_pow,one_mul] at h'
    rw [h',← mul_assoc,← mul_pow]
    norm_num
  simp only [s,dif_pos i.isLt,Fin.eta,h]

lemma diag_trace (j n l : ℕ) (i : Fin l) :
    traceM 1 j n l i i =
      (∏ h ∈ (range l).erase i.val, ((h : ℝ)+1+(i.val+1)) / ((h : ℝ)-i.val)) *
      ∏ h ∈ Ico j n, ((h : ℝ)+1-(i.val+1)) / ((h : ℝ)+1+(i.val+1)) := by
  rw [← curve_pos one_pos]
  simp only [curve, Matrix.of_apply, if_true, mul_one,b]
  congr 1
  · refine prod_congr rfl fun h _ => ?_
    unfold x
    ring_nf
  · refine prod_congr rfl fun h _ => ?_
    unfold x
    ring_nf

theorem scalar_bound : H1 → H2 → H3 → OMA.R_mo_168131_R1.H4 := by
  intro ha hb ht
  unfold OMA.R_mo_168131_R1.H4
  intro c u n j l hj hl
  let f := fun j l k : ℕ => (-1 : ℝ)^k * c j k * c l k / c n k
  have bound (j l : ℕ) (h : l ≤ j) (hn : j ≤ n) :
      |∑ k ∈ range (n+1), f j l k| ≤ 1 := by
    let d := fun i : ℕ =>
      (∏ h ∈ (range l).erase i, ((h : ℝ)+1+(i+1)) / ((h : ℝ)-i)) *
      ∏ h ∈ Ico j n, ((h : ℝ)+1-(i+1)) / ((h : ℝ)+1+(i+1))

    let M := traceM 1 j n l
    obtain ⟨s,hp,ho,hm,he⟩ := ordered_char h hn
    obtain ⟨hlo,hhi⟩ := ht l M s hp ho hm he
    have tr : M.trace = ∑ i ∈ range l, d i := by
      rw [Matrix.trace, ← Fin.sum_univ_eq_sum_range]
      exact sum_congr rfl fun i _ => diag_trace j n l i
    have eq : ∑ k ∈ range n, f j l (k+1) = -2 * M.trace := by
      rw [tr, mul_sum]
      refine Eq.trans (sum_subset (range_mono (h.trans hn)) ?_).symm ?_
      · intro i _ hi
        have hlt : l < i+1 := by simp at hi; omega
        simp [f,c,Nat.choose_eq_zero_of_lt hlt]
      refine sum_congr rfl fun i hi => ?_
      have hil := mem_range.mp hi
      unfold d f
      have b := hb n j (i+1) (by omega) hn
      rw [Nat.cast_add,Nat.cast_one] at b
      rw [ha l i hil,b,pow_succ]
      unfold c
      ring
    rw [sum_range_succ',eq,show f j l 0 = 1 by simp [f,c]]
    exact abs_le.mpr ⟨by linarith,by linarith⟩
  have key : |∑ k ∈ range (n+1), f j l k| ≤ 1 := by
    rcases le_total l j with h|h
    · exact bound j l h hj
    have eq : f j l = f l j := by funext k; unfold f; ring
    rw [eq]
    exact bound l j h hl
  have eq : (∑ k ∈ range (n+1), u n j l k) =
      (-1 : ℝ)^(n+j+l) * ∑ k ∈ range (n+1), f j l k := by
    rw [mul_sum]
    refine sum_congr rfl fun k _ => ?_
    unfold u f
    rw [pow_add]
    ring
  rw [eq]
  apply le_trans (le_abs_self _)
  rw [abs_mul, abs_neg_one_pow, one_mul]
  exact key

end SphericalTrace
end

theorem OMA.solution : OMA.R_mo_168131_R1.H4 :=
  SphericalTrace.scalar_bound SphericalTrace.scalar1 SphericalTrace.scalar2 SphericalTrace.scalar3
