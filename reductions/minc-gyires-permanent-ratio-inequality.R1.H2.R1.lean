import OMAReductions.R_minc_gyires_permanent_ratio_inequality_R1

-- Reduction minc-gyires-permanent-ratio-inequality.R1.H2.R1
-- Credit: @retiredrats
-- uses note #3080324

namespace OMA.R_minc_gyires_permanent_ratio_inequality_R1_H2_R1
open Finset Matrix

/-!
# Gyires's ratio inequality via row supports

Write c = n! / n^n. It suffices to prove the strict Gram inequality
c per(A Aᵀ) < per(A)^2 on the boundary of the Birkhoff polytope,
only when equal row supports force equal rows and per(A)^2 ≤ c.
H1 and H2 separate the cases of distinct and repeated rows.
The Gram sufficient condition follows the idea of @Harry-Jing in
parent-problem note 3080324. The two-matrix extremal step below lets
us restrict the supports and retain the equality case.

For fixed B, maximize c per(A Bᵀ) - per(A) per(B). When two unequal
rows of A have the same support, their midpoint and a small expansion
away from it are both feasible. The objective interpolates exactly
between those two values. A maximizer of largest squared distance
from the uniform matrix therefore cannot have such a pair of rows.
Repeat with B and use the Gram estimate only at these two maximizers.
-/

/-- A finite Gram identity, following the idea of @Harry-Jing in note
3080324 on the parent problem. All maps are included, even those that
repeat a column. -/
lemma gram_sum {n : ℕ} (A B : Matrix (Fin n) (Fin n) ℝ) :
    (∑ f : Fin n → Fin n, (A.submatrix id f).permanent * (B.submatrix id f).permanent) =
    n.factorial * (A * Bᵀ).permanent := by
  classical
  let K (σ τ : Equiv.Perm (Fin n)) (f : Fin n → Fin n) :=
    (∏ i, A (σ i) (f i)) * ∏ i, B (τ i) (f i)
  have h (σ τ) : ∑ f, K σ τ f = ∏ i, (A * Bᵀ) (σ i) (τ i) := by
    simp only [K, ← prod_mul_distrib, mul_apply,transpose_apply]
    exact (Fintype.prod_sum (fun i j => A (σ i) j * B (τ i) j)).symm
  calc
    _ = ∑ f, ∑ σ, ∑ τ, K σ τ f := by
      simp only [permanent,sum_mul_sum,K,submatrix_apply,id_eq]
    _ = ∑ τ, ∑ σ, ∑ f, K σ τ f := by
      rw [sum_comm]
      simp_rw [sum_comm (γ := Fin n → Fin n)]
      exact sum_comm
    _ = ∑ _ : Equiv.Perm (Fin n), (A * Bᵀ).permanent := by
      refine sum_congr rfl fun τ _ => ?_
      simp only [h]
      exact permanent_permute_rows τ (A * Bᵀ)
    _ = _ := by simp [Fintype.card_perm]

lemma gram_cauchy {n : ℕ} (A B : Matrix (Fin n) (Fin n) ℝ) :
    (A * Bᵀ).permanent ^ 2 ≤ (A * Aᵀ).permanent * (B * Bᵀ).permanent := by
  have hc := sum_mul_sq_le_sq_mul_sq univ
    (fun f : Fin n → Fin n => (A.submatrix id f).permanent)
    (fun f : Fin n → Fin n => (B.submatrix id f).permanent)
  simp only [sq,gram_sum] at hc
  rw [mul_mul_mul_comm, mul_mul_mul_comm (n.factorial : ℝ) (A * Aᵀ).permanent] at hc
  rw [sq]
  exact le_of_mul_le_mul_left hc (by positivity)

lemma ds_bounds {n : ℕ} {A : Matrix (Fin n) (Fin n) ℝ}
    (ha : A ∈ doublyStochastic ℝ (Fin n)) : 0 ≤ A.permanent ∧ A.permanent ≤ 1 := by
  classical
  obtain ⟨hn,_,hc⟩ := mem_doublyStochastic_iff_sum.mp ha
  let g (f : Fin n → Fin n) := ∏ i, A (f i) i
  have hg (f) : 0 ≤ g f := prod_nonneg fun i _ => hn _ _
  refine ⟨sum_nonneg fun _ _ => hg _, ?_⟩
  let e : Equiv.Perm (Fin n) → Fin n → Fin n := fun σ => ⇑σ
  have he : Function.Injective e := fun _ _ h => Equiv.ext (congrFun h)
  calc
    A.permanent = ∑ f ∈ univ.image e, g f := by
      rw [sum_image he.injOn]
      rfl
    _ ≤ ∑ f, g f := sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun f _ _ => hg f)
    _ = 1 := by
      rw [show (∑ f, g f) = ∏ i, ∑ j, A j i from
        (Fintype.prod_sum (fun i j => A j i)).symm]
      simp [hc]

/-- A two-row mixture is quadratic in t. Its permanent interpolates
between the original value and the value at the midpoint. Extrapolation
to negative t will be the key step. -/
lemma pair_mix {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ)
    {a b : Fin n} (hab : a ≠ b) (t : ℝ) :
    let P := A.submatrix (Equiv.swap a b) id
    let M (s : ℝ) := (1-s) • A + s • P
    (M t).permanent =
      (1 - 4*t*(1-t)) * A.permanent + 4*t*(1-t) * (M (1/2)).permanent := by
  classical
  intro P M
  let T := (univ.erase a).erase b
  have h (Y : Matrix (Fin n) (Fin n) ℝ) (σ : Equiv.Perm (Fin n)) :
      (∏ i, Y i (σ i)) = Y a (σ a) * Y b (σ b) * ∏ i ∈ T, Y i (σ i) := by
    rw [← mul_prod_erase _ _ (mem_univ a), ← mul_prod_erase _ _
      (show b ∈ univ.erase a from mem_erase.mpr ⟨hab.symm,mem_univ _⟩), mul_assoc]
  have ht (i) (hi : i ∈ T) (j) : P i j = A i j := by
    obtain ⟨hib,hia,_⟩ := show i ≠ b ∧ i ≠ a ∧ i ∈ univ from
      ⟨(mem_erase.mp hi).1,mem_erase.mp (mem_erase.mp hi).2⟩
    simp [P,Equiv.swap_apply_of_ne_of_ne hia hib]
  have hm (s : ℝ) (σ : Equiv.Perm (Fin n)) :
      (∏ i ∈ T, M s i (σ i)) = ∏ i ∈ T, A i (σ i) := by
    refine prod_congr rfl fun i hi => ?_
    simp only [M,Matrix.add_apply,Matrix.smul_apply,smul_eq_mul,ht i hi]
    ring
  have hp (σ : Equiv.Perm (Fin n)) :
      (∏ i, M t i (σ i)) =
        (1-t)*(1-2*t) * (∏ i, A i (σ i)) +
        t*(2*t-1) * (∏ i, P i (σ i)) +
        4*t*(1-t) * (∏ i, M (1/2) i (σ i)) := by
    have hx : (∏ i ∈ T, P i (σ i)) = ∏ i ∈ T, A i (σ i) :=
      prod_congr rfl fun i hi => ht i hi _
    rw [h (M t), h A, h P, h (M (1/2)), hx, hm, hm]
    simp [M,P]
    ring
  have hq : (M t).permanent =
      (1-t)*(1-2*t) * A.permanent + t*(2*t-1)*P.permanent +
      4*t*(1-t) * (M (1/2)).permanent := by
    have hy (Y : Matrix (Fin n) (Fin n) ℝ) :
        Y.permanent = ∑ σ : Equiv.Perm (Fin n), ∏ i, Y i (σ i) :=
      (permanent_transpose Y).symm
    simp only [hy,hp,sum_add_distrib,← mul_sum]
  rw [hq, show P.permanent = A.permanent from permanent_permute_cols _ A]
  ring

/-- Every row interchange preserves both stochastic margins. Along its
affine line, negative parameters are feasible near zero if the supports agree. -/
lemma extend_mix {n : ℕ} {A : Matrix (Fin n) (Fin n) ℝ}
    (ha : A ∈ doublyStochastic ℝ (Fin n)) (a b : Fin n)
    (hs : ∀ j, A a j = 0 ↔ A b j = 0) :
    let P := A.submatrix (Equiv.swap a b) id
    let M (s : ℝ) := (1-s) • A + s • P
    M (1/2) ∈ doublyStochastic ℝ (Fin n) ∧
      ∃ t : ℝ, t < 0 ∧ M t ∈ doublyStochastic ℝ (Fin n) := by
  intro P M
  obtain ⟨hn,hr,hc⟩ := mem_doublyStochastic_iff_sum.mp ha
  have hswap (i j) : 0 ≤ P i j := hn _ _
  have hp (j) : ∑ i, P i j = 1 :=
    (Equiv.sum_comp (Equiv.swap a b) (fun i => A i j)).trans (hc j)
  have mem (t : ℝ) (h : ∀ i j, 0 ≤ M t i j) : M t ∈ doublyStochastic ℝ (Fin n) := by
    refine mem_doublyStochastic_iff_sum.mpr ⟨h,?_,?_⟩
    · intro i
      have hj : ∑ j, P i j = 1 := hr _
      simp only [M,Matrix.add_apply,Matrix.smul_apply,smul_eq_mul,sum_add_distrib,
        ← mul_sum,hr,hj]
      ring
    · intro j
      simp only [M,Matrix.add_apply,Matrix.smul_apply,smul_eq_mul,sum_add_distrib,
        ← mul_sum,hc,hp]
      ring
  refine ⟨mem _ ?_,?_⟩
  · intro i j
    simp only [M,Matrix.add_apply,Matrix.smul_apply,smul_eq_mul]
    exact add_nonneg (mul_nonneg (by norm_num) (hn _ _))
      (mul_nonneg (by norm_num) (hswap _ _))
  · have hev : ∀ᶠ t in nhds (0 : ℝ), ∀ i j, 0 ≤ M t i j := by
      refine Filter.eventually_all.mpr fun i => Filter.eventually_all.mpr fun j => ?_
      by_cases e : A i j = 0
      · have h0 : P i j = 0 := by
          by_cases h : i = a
          · subst i
            simpa [P] using (hs j).mp e
          by_cases k : i = b
          · subst i
            simpa [P] using (hs j).mpr e
          simpa [P, Equiv.swap_apply_of_ne_of_ne h k] using e
        exact Filter.Eventually.of_forall fun t => by simp [M,e,h0]
      · have h0 : 0 < M 0 i j := by simpa [M] using (hn i j).lt_of_ne (Ne.symm e)
        have hcont : Continuous (fun t => M t i j) := by
          simp only [M,Matrix.add_apply,Matrix.smul_apply,smul_eq_mul]
          fun_prop
        exact (hcont.continuousAt.eventually (lt_mem_nhds h0)).mono fun _ hx => le_of_lt hx
    obtain ⟨t,ht,h⟩ := ((Filter.eventually_mem_set.mpr self_mem_nhdsWithin).and
      (hev.filter_mono (nhdsWithin_le_nhds (s := Set.Iio 0)))).exists
    exact ⟨t,ht,mem _ h⟩

lemma expansion_gain {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ)
    (d : ℝ) {a b : Fin n} (hne : A a ≠ A b) {t : ℝ} (ht : t < 0) :
    let P := A.submatrix (Equiv.swap a b) id
    let E (Y : Matrix (Fin n) (Fin n) ℝ) := ∑ i, ∑ j, (Y i j - d)^2
    E A < E ((1-t) • A + t • P) := by
  intro P E
  let D := ∑ i, ∑ j, (A i j - P i j)^2
  have hD : 0 < D := by
    obtain ⟨k,hk⟩ : ∃ k, A a k ≠ A b k := not_forall.mp (fun he => hne (funext he))
    apply sum_pos' (fun i _ => sum_nonneg fun j _ => sq_nonneg _)
    refine ⟨a,mem_univ _,sum_pos' (fun _ _ => sq_nonneg _) ?_⟩
    refine ⟨k,mem_univ _,sq_pos_of_ne_zero ?_⟩
    exact sub_ne_zero.mpr (by simpa [P] using hk)
  have hs : E P = E A :=
    Equiv.sum_comp (Equiv.swap a b) (fun i => ∑ j, (A i j - d)^2)
  have h : E ((1-t) • A + t • P) = (1-t)*E A + t*E P - (t*(1-t))*D := by
    simp only [E,D,mul_sum,← sum_add_distrib,← sum_sub_distrib]
    refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
    simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
    ring
  rw [h,hs]
  have hu := mul_neg_of_neg_of_pos (mul_neg_of_neg_of_pos ht
    (sub_pos.mpr (lt_trans ht zero_lt_one))) hD
  linarith

/-- Compactness follows from the finite Birkhoff decomposition. -/
lemma ds_compact (n : ℕ) :
    IsCompact (doublyStochastic ℝ (Fin n) : Set (Matrix (Fin n) (Fin n) ℝ)) := by
  rw [doublyStochastic_eq_convexHull_permMatrix]
  exact Set.Finite.isCompact_convexHull ℝ
    (Set.finite_range (fun σ : Equiv.Perm (Fin n) => σ.permMatrix ℝ))

lemma matrix_per_cont (n : ℕ) :
    Continuous (fun A : Matrix (Fin n) (Fin n) ℝ => A.permanent) := by
  simp only [permanent]
  fun_prop

/-- Break ties between maximizers by squared distance to the uniform
matrix. The condition on ties ensures later that equality is not lost. -/
lemma select_max {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ)
    (ha : A ∈ doublyStochastic ℝ (Fin n))
    (F : Matrix (Fin n) (Fin n) ℝ → ℝ) (hf : Continuous F) :
    let E (Y : Matrix (Fin n) (Fin n) ℝ) := ∑ i, ∑ j, (Y i j - (n : ℝ)⁻¹)^2
    ∃ Y : Matrix (Fin n) (Fin n) ℝ, Y ∈ doublyStochastic ℝ (Fin n) ∧
      (∀ X ∈ doublyStochastic ℝ (Fin n), F X ≤ F Y) ∧
      (∀ X ∈ doublyStochastic ℝ (Fin n), F X = F Y → E X ≤ E Y) ∧
      (F A = F Y → Y = (fun _ _ => (n : ℝ)⁻¹) → A = (fun _ _ => (n : ℝ)⁻¹)) := by
  intro E
  let S : Set (Matrix (Fin n) (Fin n) ℝ) := doublyStochastic ℝ (Fin n)
  have hc : IsCompact S := ds_compact n
  obtain ⟨Z,hZ,hmax⟩ := hc.exists_isMaxOn ⟨A,ha⟩ hf.continuousOn
  have hE : Continuous E := by unfold E; fun_prop
  have hcl : IsClosed {X | F X = F Z} := isClosed_eq hf continuous_const
  obtain ⟨Y,⟨hY,he⟩,hy⟩ := (hc.inter_right hcl).exists_isMaxOn
    ⟨Z,hZ,rfl⟩ hE.continuousOn
  change F Y = F Z at he
  have hdom (X) (hx : X ∈ doublyStochastic ℝ (Fin n)) (h : F X = F Y) :
      E X ≤ E Y := hy (show X ∈ S ∩ {X | F X = F Z} from ⟨hx,h.trans he⟩)
  refine ⟨Y,hY,fun X hx => (hmax hx).trans_eq he.symm,hdom,?_⟩
  intro h hy0
  have heq := hdom A ha h
  have hzero : E Y = 0 := by rw [hy0]; simp [E]
  ext i j
  have h₁ : ∑ k, (A i k - (n : ℝ)⁻¹)^2 ≤ E A :=
    single_le_sum (f := fun l => ∑ k, (A l k - (n : ℝ)⁻¹)^2)
      (fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (mem_univ i)
  have h₂ : (A i j - (n : ℝ)⁻¹)^2 ≤ ∑ k, (A i k - (n : ℝ)⁻¹)^2 :=
    single_le_sum (f := fun k => (A i k - (n : ℝ)⁻¹)^2)
      (fun _ _ => sq_nonneg _) (mem_univ j)
  exact sub_eq_zero.mp (sq_eq_zero_iff.mp (le_antisymm
    ((h₂.trans h₁).trans (heq.trans_eq hzero)) (sq_nonneg _)))

/-- With the second matrix fixed, the difference in the multiplicative
permanent inequality has the same quadratic interpolation law. -/
lemma objective_mix {n : ℕ} (c : ℝ) (A B : Matrix (Fin n) (Fin n) ℝ)
    {a b : Fin n} (hab : a ≠ b) (t : ℝ) :
    let F (X : Matrix (Fin n) (Fin n) ℝ) :=
      c * (X * Bᵀ).permanent - X.permanent * B.permanent
    let P := A.submatrix (Equiv.swap a b) id
    let M (s : ℝ) := (1-s) • A + s • P
    F (M t) = (1 - 4*t*(1-t)) * F A + 4*t*(1-t) * F (M (1/2)) := by
  intro F P M
  have h (s : ℝ) : M s * Bᵀ = (1-s) • (A * Bᵀ) +
      s • ((A * Bᵀ).submatrix (Equiv.swap a b) id) := by
    unfold M
    rw [add_mul, Matrix.smul_mul, Matrix.smul_mul]
    rfl
  have he : (M t * Bᵀ).permanent = (1 - 4*t*(1-t)) * (A * Bᵀ).permanent +
        4*t*(1-t) * (M (1/2) * Bᵀ).permanent := by
    rw [h,h]
    exact pair_mix _ hab _
  have hh : (M t).permanent =
      (1 - 4*t*(1-t)) * A.permanent + 4*t*(1-t) * (M (1/2)).permanent :=
    pair_mix _ hab _
  unfold F
  rw [he,hh]
  ring

/-- The selected maximizer can never have distinct rows with the same
support. Otherwise expansion away from their midpoint would either
improve the maximum or increase the tie-breaking squared distance. -/
lemma extremal_rows {n : ℕ} (c : ℝ) (A B : Matrix (Fin n) (Fin n) ℝ)
    (ha : A ∈ doublyStochastic ℝ (Fin n)) :
    let F (X : Matrix (Fin n) (Fin n) ℝ) :=
      c * (X * Bᵀ).permanent - X.permanent * B.permanent
    ∃ Y : Matrix (Fin n) (Fin n) ℝ, Y ∈ doublyStochastic ℝ (Fin n) ∧
      (∀ i k, (∀ j, Y i j = 0 ↔ Y k j = 0) → Y i = Y k) ∧ F A ≤ F Y ∧
      (F A = F Y → Y = (fun _ _ => (n : ℝ)⁻¹) → A = (fun _ _ => (n : ℝ)⁻¹)) := by
  intro F
  have hf : Continuous F := by
    exact (continuous_const.mul ((matrix_per_cont n).comp
      (continuous_id.mul continuous_const))).sub ((matrix_per_cont n).mul continuous_const)
  obtain ⟨Y,hy,hm,he,ht⟩ := select_max A ha F hf
  refine ⟨Y,hy,?_,hm _ ha,ht⟩
  intro a b hs
  by_contra hne
  have hab : a ≠ b := fun e => hne (congrArg (fun i => Y i) e)
  let P := Y.submatrix (Equiv.swap a b) id
  let M (s : ℝ) := (1-s) • Y + s • P
  obtain ⟨hmid,t,ht0,hmix⟩ := extend_mix hy a b hs
  have hle : F (M (1/2)) ≤ F Y := hm _ hmid
  have hrev : F Y ≤ F (M t) := by
    have hfoo : F (M t) =
        (1 - 4*t*(1-t)) * F Y + 4*t*(1-t) * F (M (1/2)) :=
      objective_mix c Y B hab t
    rw [hfoo]
    have hcoef : 4*t*(1-t) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg
      (mul_nonpos_of_nonneg_of_nonpos (by norm_num) ht0.le) (by linarith)
    linarith only [mul_le_mul_of_nonpos_left hle hcoef]
  exact (not_lt.mpr (he _ hmix (le_antisymm (hm _ hmix) hrev)))
    (expansion_gain Y _ hne ht0)

lemma pair_sym {n : ℕ} (A B : Matrix (Fin n) (Fin n) ℝ) :
    (A * Bᵀ).permanent = (B * Aᵀ).permanent := by
  rw [← permanent_transpose (A * Bᵀ), transpose_mul, transpose_transpose]

lemma uniform_facts {n : ℕ} (hn : 0 < n) :
    let J : Matrix (Fin n) (Fin n) ℝ := fun _ _ => (n : ℝ)⁻¹
    J.permanent = (n.factorial : ℝ) / (n : ℝ)^n ∧ Jᵀ = J ∧ J * J = J := by
  intro J
  have h : (n : ℝ) ≠ 0 := by positivity
  refine ⟨?_,rfl,?_⟩
  · simp [J,permanent,Fintype.card_perm,div_eq_mul_inv]
  · ext i j
    rw [mul_apply]
    simp [J]
    field_simp

lemma no_full_support {n : ℕ} {A : Matrix (Fin n) (Fin n) ℝ}
    (ha : A ∈ doublyStochastic ℝ (Fin n))
    (hr : ∀ i k, (∀ j, A i j = 0 ↔ A k j = 0) → A i = A k)
    (hne : A ≠ fun _ _ => (n : ℝ)⁻¹) : ∃ i j, A i j = 0 := by
  by_contra! h
  apply hne
  ext i j
  have eq (k) : A k j = A i j := congrFun (hr k i fun u => by simp [h]) j
  have hm := sum_col_of_mem_doublyStochastic ha j
  simp only [eq, sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul] at hm
  exact eq_inv_of_mul_eq_one_left ((mul_comm _ _).trans hm)

lemma mixed_strict {n : ℕ} {A B : Matrix (Fin n) (Fin n) ℝ}
    (ha : A ∈ doublyStochastic ℝ (Fin n))
    {c : ℝ} (hc : 0 < c) (hp : 0 < B.permanent)
    (h₁ : c * (A * Aᵀ).permanent < A.permanent ^ 2)
    (h₂ : c * (B * Bᵀ).permanent ≤ B.permanent ^ 2) :
    c * (A * Bᵀ).permanent < A.permanent * B.permanent := by
  have hnn := (ds_bounds (mul_mem ha (transpose_mem_doublyStochastic_iff.mpr ha))).1
  have hpa := (ds_bounds ha).1
  have hl : (c * (A * Bᵀ).permanent)^2 < (A.permanent * B.permanent)^2 := by
    calc
      _ ≤ c^2 * ((A * Aᵀ).permanent * (B * Bᵀ).permanent) := by
        rw [mul_pow]
        exact mul_le_mul_of_nonneg_left (gram_cauchy A B) (sq_nonneg _)
      _ = (c * (A * Aᵀ).permanent) * (c * (B * Bᵀ).permanent) := by ring
      _ ≤ (c * (A * Aᵀ).permanent) * B.permanent^2 :=
        mul_le_mul_of_nonneg_left h₂ (mul_nonneg hc.le hnn)
      _ < A.permanent^2 * B.permanent^2 := mul_lt_mul_of_pos_right h₁ (by positivity)
      _ = _ := (mul_pow _ _ _).symm
  by_contra! h
  exact hl.not_ge (pow_le_pow_left₀ (mul_nonneg hpa hp.le) h 2)

/-- Cauchy turns a single-matrix estimate into a mixed estimate on the
same set. Positivity when a uniform endpoint occurs is kept explicit. -/
lemma restricted_pair {n : ℕ} (hn : 0 < n) {c : ℝ}
    (hc : c = (n.factorial : ℝ) / (n : ℝ)^n)
    (hG :
    (∀ X : Matrix (Fin n) (Fin n) ℝ, X ∈ doublyStochastic ℝ (Fin n) →
     (∀ i k, (∀ j, X i j = 0 ↔ X k j = 0) → X i = X k) →
     X ≠ (fun _ _ => (n : ℝ)⁻¹) → c * (X * Xᵀ).permanent < X.permanent^2))
    {A B : Matrix (Fin n) (Fin n) ℝ}
    (ha : A ∈ doublyStochastic ℝ (Fin n))
    (hb : B ∈ doublyStochastic ℝ (Fin n))
    (hra : ∀ i k, (∀ j, A i j = 0 ↔ A k j = 0) → A i = A k)
    (hrb : ∀ i k, (∀ j, B i j = 0 ↔ B k j = 0) → B i = B k) :
    c * (A * Bᵀ).permanent ≤ A.permanent * B.permanent ∧
    (c * (A * Bᵀ).permanent = A.permanent * B.permanent →
      A = (fun _ _ => (n : ℝ)⁻¹) ∧ B = (fun _ _ => (n : ℝ)⁻¹)) := by
  let J : Matrix (Fin n) (Fin n) ℝ := fun _ _ => (n : ℝ)⁻¹
  have hcp : 0 < c := by rw [hc]; positivity
  obtain ⟨hp,ht,hm⟩ := uniform_facts hn
  change J.permanent = _ at hp
  rw [← hc] at hp
  have facts (X : Matrix (Fin n) (Fin n) ℝ)
      (hx : X ∈ doublyStochastic ℝ (Fin n))
      (hr : ∀ i k, (∀ j, X i j = 0 ↔ X k j = 0) → X i = X k) :
      0 < X.permanent ∧ c * (X * Xᵀ).permanent ≤ X.permanent^2 := by
    by_cases h : X = J
    · rw [h, show Jᵀ = J from ht, show J * J = J from hm,hp,sq]
      exact ⟨hcp,le_rfl⟩
    have hg := hG X hx hr h
    refine ⟨lt_of_le_of_ne (ds_bounds hx).1 ?_,hg.le⟩
    intro hz
    have hnn := (ds_bounds (mul_mem hx (transpose_mem_doublyStochastic_iff.mpr hx))).1
    rw [← hz,zero_pow (by decide : 2 ≠ 0)] at hg
    exact (mul_nonneg hcp.le hnn).not_gt hg
  by_cases hA : A = J
  · by_cases hB : B = J
    · refine ⟨?_, fun _ => ⟨hA,hB⟩⟩
      rw [hA,hB,show Jᵀ = J from ht,show J * J = J from hm,hp]
    · obtain ⟨h1,h2⟩ := facts A ha hra
      have h := mixed_strict hb hcp h1 (hG B hb hrb hB) h2
      rw [pair_sym B A,mul_comm B.permanent] at h
      exact ⟨h.le,fun e => (h.ne e).elim⟩
  · obtain ⟨h1,h2⟩ := facts B hb hrb
    have h := mixed_strict ha hcp h1 (hG A ha hra hA) h2
    exact ⟨h.le,fun e => (h.ne e).elim⟩

/-- Apply the extremal selection first in A and then in B. This is
where it is important that the mixed objective is symmetric. -/
lemma all_pairs {n : ℕ} (hn : 0 < n) {c : ℝ}
    (hc : c = (n.factorial : ℝ) / (n : ℝ)^n)
    (hG :
    (∀ X : Matrix (Fin n) (Fin n) ℝ, X ∈ doublyStochastic ℝ (Fin n) →
     (∀ i k, (∀ j, X i j = 0 ↔ X k j = 0) → X i = X k) →
     X ≠ (fun _ _ => (n : ℝ)⁻¹) → c * (X * Xᵀ).permanent < X.permanent^2))
    {A B : Matrix (Fin n) (Fin n) ℝ}
    (ha : A ∈ doublyStochastic ℝ (Fin n))
    (hb : B ∈ doublyStochastic ℝ (Fin n)) :
    c * (A * Bᵀ).permanent ≤ A.permanent * B.permanent ∧
    (c * (A * Bᵀ).permanent = A.permanent * B.permanent →
      A = (fun _ _ => (n : ℝ)⁻¹) ∧ B = (fun _ _ => (n : ℝ)⁻¹)) := by
  let G (X Y : Matrix (Fin n) (Fin n) ℝ) :=
    c * (X * Yᵀ).permanent - X.permanent * Y.permanent
  have symm (X Y) : G X Y = G Y X := by
    simp only [G,pair_sym X Y,mul_comm X.permanent Y.permanent]
  obtain ⟨Y,hy,hry,hy1,hy2⟩ := extremal_rows c A B ha
  obtain ⟨Z,hz,hrz,hz1,hz2⟩ := extremal_rows c B Y hb
  have h1 : G A B ≤ G Y B := hy1
  have h2 : G B Y ≤ G Z Y := hz1
  have he := symm Y B
  obtain ⟨hu,hv⟩ := restricted_pair hn hc hG hz hy hrz hry
  have h3 : G Z Y ≤ 0 := sub_nonpos.mpr hu
  refine ⟨sub_nonpos.mp (h1.trans (he.le.trans (h2.trans h3))),?_⟩
  intro h
  have h0 : G A B = 0 := sub_eq_zero.mpr h
  have hg1 : G A B = G Y B := le_antisymm h1 ((he.le.trans (h2.trans h3)).trans_eq h0.symm)
  have hg2 : G B Y = G Z Y := le_antisymm h2
    (h3.trans_eq (h0.symm.trans (hg1.trans he)))
  have hzero : G Z Y = 0 := hg2.symm.trans
    (he.symm.trans (hg1.symm.trans h0))
  have hJ := hv (sub_eq_zero.mp hzero)
  exact ⟨hy2 hg1 hJ.2, hz2 hg2 hJ.1⟩

/-- Distinct rows have distinct supports and no rows repeat. -/
def H1 : Prop :=
  ∀ n : ℕ, 5 ≤ n → ∀ A : Matrix (Fin n) (Fin n) ℝ,
    (∀ i j, 0 ≤ A i j) → (∀ i, ∑ j, A i j = 1) → (∀ j, ∑ i, A i j = 1) →
    (∃ i j, A i j = 0) →
    (∀ i k, (∀ j, A i j = 0 ↔ A k j = 0) → i = k) →
    A.permanent ^ 2 ≤ (n.factorial : ℝ) / (n : ℝ)^n →
    (n.factorial : ℝ) / (n : ℝ)^n * (A * Aᵀ).permanent < A.permanent ^ 2

/-- Rows with the same support are identical, and at least one row repeats. -/
def H2 : Prop :=
  ∀ n : ℕ, 5 ≤ n → ∀ A : Matrix (Fin n) (Fin n) ℝ,
    (∀ i j, 0 ≤ A i j) → (∀ i, ∑ j, A i j = 1) → (∀ j, ∑ i, A i j = 1) →
    (∃ i j, A i j = 0) →
    (∀ i k, (∀ j, A i j = 0 ↔ A k j = 0) → A i = A k) →
    (∃ i k, i ≠ k ∧ A i = A k) →
    A.permanent ^ 2 ≤ (n.factorial : ℝ) / (n : ℝ)^n →
    (n.factorial : ℝ) / (n : ℝ)^n * (A * Aᵀ).permanent < A.permanent ^ 2

lemma use_tests (h₁ : H1) (h₂ : H2) {n : ℕ} (hn : 5 ≤ n) {c : ℝ}
    (hc : c = (n.factorial : ℝ) / (n : ℝ)^n) :
    (∀ X : Matrix (Fin n) (Fin n) ℝ, X ∈ doublyStochastic ℝ (Fin n) →
     (∀ i k, (∀ j, X i j = 0 ↔ X k j = 0) → X i = X k) →
     X ≠ (fun _ _ => (n : ℝ)⁻¹) → c * (X * Xᵀ).permanent < X.permanent^2) := by
  intro A ha hr hne
  subst c
  have hz := no_full_support ha hr hne
  by_cases hp : A.permanent^2 ≤ (n.factorial : ℝ) / (n : ℝ)^n
  · obtain ⟨h0,hl,hc'⟩ := mem_doublyStochastic_iff_sum.mp ha
    by_cases he : ∃ i k, i ≠ k ∧ A i = A k
    · exact h₂ n hn A h0 hl hc' hz hr he hp
    · refine h₁ n hn A h0 hl hc' hz ?_ hp
      exact fun i k h => Classical.byContradiction fun hi => he ⟨i,k,hi,hr i k h⟩
  · have hle := (ds_bounds (mul_mem ha (transpose_mem_doublyStochastic_iff.mpr ha))).2
    exact lt_of_le_of_lt (mul_le_of_le_one_right (by positivity) hle) (not_le.mp hp)

lemma gyires_result {n : ℕ} (hn : 0 < n) {c : ℝ}
    (hc : c = (n.factorial : ℝ) / (n : ℝ)^n)
    (hG :
    (∀ X : Matrix (Fin n) (Fin n) ℝ, X ∈ doublyStochastic ℝ (Fin n) →
     (∀ i k, (∀ j, X i j = 0 ↔ X k j = 0) → X i = X k) →
     X ≠ (fun _ _ => (n : ℝ)⁻¹) → c * (X * Xᵀ).permanent < X.permanent^2))
    {A : Matrix (Fin n) (Fin n) ℝ} (ha : A ∈ doublyStochastic ℝ (Fin n)) :
    4 * A.permanent^2 ≥ c * ((A * Aᵀ).permanent + (Aᵀ * A).permanent +
      2 * (A * A).permanent) ∧
    (4 * A.permanent^2 = c * ((A * Aᵀ).permanent + (Aᵀ * A).permanent +
      2 * (A * A).permanent) ↔ A = fun _ _ => (n : ℝ)⁻¹) := by
  have ht := transpose_mem_doublyStochastic_iff.mpr ha
  obtain ⟨h1,he⟩ := all_pairs hn hc hG ha ha
  have h2 := (all_pairs hn hc hG ht ht).1
  have h3 := (all_pairs hn hc hG ha ht).1
  simp only [transpose_transpose,permanent_transpose] at h2 h3
  refine ⟨by linarith only [h1,h2,h3], ?_⟩
  constructor
  · intro h
    exact (he (by linarith only [h,h1,h2,h3])).1
  · intro h
    subst A
    obtain ⟨hp,ht',hm⟩ := uniform_facts hn
    rw [ht',hm,hp,hc]
    ring

theorem main : H1 → H2 → OMA.R_minc_gyires_permanent_ratio_inequality_R1.H2 := by
  intro h₁ h₂ n hn A h0 hr hc
  have ha : A ∈ doublyStochastic ℝ (Fin n) := mem_doublyStochastic_iff_sum.mpr ⟨h0,hr,hc⟩
  exact gyires_result (show 0 < n by omega) rfl (use_tests h₁ h₂ hn rfl) ha

end OMA.R_minc_gyires_permanent_ratio_inequality_R1_H2_R1
