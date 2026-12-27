import OMAReductions.R_optimal_qutrit_projective_simulability_R1

/-!
Many-outcome qutrit POVMs reduce to independent rank-one frames.

Refine each effect into rays, retaining its outcome as a label. Every real dependence
of the rays gives two endpoint weight perturbations with a zero term at each end.
Iterate in the convex preimage of the projective hull, and use coarse-graining
of orthogonal projectors to recover the labels. At most nine independent rays
remain. Three or fewer must give an orthonormal basis, handled explicitly here.

For the general finite POVM decomposition principle see Haapasalo, Heinosaari
and Pellonpää, Quantum Inf. Process. 11 (2012), arXiv:1104.4886.
-/

namespace OMA.R_optimal_qutrit_projective_simulability_R1_H3_R1

open OMA.S_optimal_qutrit_projective_simulability
open Matrix Finset
open scoped ComplexOrder

variable {ι : Type} [Fintype ι] {N : ℕ}

private lemma rc (r : ℝ) (M : Matrix (Fin 3) (Fin 3) ℂ) :
    (r : ℂ) • M = r • M := by
  ext i j
  simp only [Matrix.smul_apply, Complex.real_smul, smul_eq_mul]

private lemma dep_real (E : ι → Matrix (Fin 3) (Fin 3) ℂ)
    (hh : ∀ i, (E i)ᴴ = E i) (hd : ¬LinearIndependent ℂ E) :
    ∃ f : ι → ℝ, ∑ i, f i • E i = 0 ∧ ∃ j, f j ≠ 0 := by
  obtain ⟨z, hz, j, hj⟩ := Fintype.not_linearIndependent_iff.mp hd
  have hc : ∑ i, star (z i) • E i = 0 := by
    simpa only [conjTranspose_sum, conjTranspose_smul, hh, conjTranspose_zero]
      using congrArg conjTranspose hz
  by_cases re : (z j).re = 0
  · refine ⟨fun i => 2 * (z i).im, ?_, j, ?_⟩
    · apply smul_right_injective _ Complex.I_ne_zero
      dsimp only
      rw [smul_zero, smul_sum]
      convert (sub_eq_zero.mpr (hz.trans hc.symm)) using 1
      rw [← sum_sub_distrib]
      refine sum_congr rfl fun i _ => ?_
      rw [← rc, smul_smul, ← sub_smul, mul_comm]
      exact congrArg (fun t : ℂ => t • E i) (Complex.sub_conj _).symm
    · exact mul_ne_zero (by norm_num) (fun h => hj (Complex.ext re h))
  · refine ⟨fun i => 2 * (z i).re, ?_, j, mul_ne_zero (by norm_num) re⟩
    calc
      _ = ∑ i, (z i • E i + star (z i) • E i) := by
        refine sum_congr rfl fun i _ => ?_
        rw [← rc, ← add_smul]
        exact congrArg (fun t : ℂ => t • E i) (Complex.add_conj _).symm
      _ = 0 := by rw [sum_add_distrib, hz, hc, zero_add]

private lemma ray_trace (M : Matrix (Fin 3) (Fin 3) ℂ)
    (hx : ∃ v, M = vecMulVec v (star v)) (hM : M ≠ 0) : 0 < M.trace.re := by
  obtain ⟨v, rfl⟩ := hx
  have hv : v ≠ 0 := by
    intro h
    apply hM
    simp [h]
  obtain ⟨i, hi⟩ := Function.ne_iff.mp hv
  rw [trace_vecMulVec, dotProduct, Complex.re_sum]
  refine sum_pos' (fun j _ => ?_) ⟨i, mem_univ _, ?_⟩
  · simpa [Complex.mul_conj] using Complex.normSq_nonneg (v j)
  · simpa [Complex.mul_conj] using Complex.normSq_pos.mpr hi

private lemma ray_scale (M : Matrix (Fin 3) (Fin 3) ℂ)
    (hx : ∃ v, M = vecMulVec v (star v)) {r : ℝ} (hr : 0 ≤ r) :
    ∃ v, r • M = vecMulVec v (star v) := by
  obtain ⟨v, rfl⟩ := hx
  refine ⟨Real.sqrt r • v, ?_⟩
  rw [star_smul, star_trivial (Real.sqrt r), smul_vecMulVec, vecMulVec_smul, smul_smul, Real.mul_self_sqrt hr]

private lemma both_signs (E : ι → Matrix (Fin 3) (Fin 3) ℂ) (ht : ∀ i, 0 < (E i).trace.re)
    (f : ι → ℝ) (hf : ∑ i, f i • E i = 0) (h0 : ∃ j, f j ≠ 0) :
    (∃ i, 0 < f i) ∧ (∃ j, f j < 0) := by
  have h : ∑ i, f i * (E i).trace.re = 0 := by
    simpa only [trace_sum, trace_smul, Complex.re_sum, Complex.smul_re,
      smul_eq_mul, trace_zero, Complex.zero_re] using congrArg (fun X => X.trace.re) hf
  obtain ⟨j,hj⟩ := h0
  constructor
  · by_contra! ha
    have hn : ∑ i, -(f i * (E i).trace.re) > 0 := by
      refine sum_pos' (fun i _ => neg_nonneg.mpr (mul_nonpos_of_nonpos_of_nonneg (ha i)
        (ht i).le)) ⟨j, mem_univ _, neg_pos.mpr (mul_neg_of_neg_of_pos
          (lt_of_le_of_ne (ha j) hj) (ht j))⟩
    rw [sum_neg_distrib, h, neg_zero] at hn
    exact (lt_irrefl _) hn
  · by_contra! ha
    exact h.not_gt (sum_pos' (fun i _ => mul_nonneg (ha i) (ht i).le)
      ⟨j, mem_univ _, mul_pos (lt_of_le_of_ne (ha j) (Ne.symm hj)) (ht j)⟩)

private lemma prune_identity (E : ι → Matrix (Fin 3) (Fin 3) ℂ)
    (hs : ∑ i, E i = 1) (f : ι → ℝ) (hf : ∑ i, f i • E i = 0) (a : ℝ) :
    ∑ i, (1-f i/a) • E i = 1 := by
  simp_rw [sub_smul, one_smul, div_eq_inv_mul, mul_smul]
  rw [sum_sub_distrib, ← smul_sum, hf, smul_zero, sub_zero, hs]

private lemma erase_zero [DecidableEq ι] (i : ι) (E : ι → Matrix (Fin 3) (Fin 3) ℂ) (h : E i = 0) :
    ∑ j : {j // j ≠ i}, E j = ∑ j, E j := by
  classical
  refine Fintype.sum_of_injective Subtype.val Subtype.val_injective _ _ ?_ (fun _ => rfl)
  intro j hj
  by_cases q : j = i
  · exact q.symm ▸ h
  · exact (hj ⟨⟨j, q⟩, rfl⟩).elim

private lemma prune {N : ℕ} (C : Set (Fin N → Matrix (Fin 3) (Fin 3) ℂ)) (hC : Convex ℝ C)
    (hsmall : ∀ (α : Type) [Fintype α] (μ : α → Fin N)
      (F : α → Matrix (Fin 3) (Fin 3) ℂ), (∀ i, ∃ v, F i = vecMulVec v (star v)) →
      ∑ i, F i = 1 → LinearIndependent ℂ F →
      (fun a => ∑ i, if μ i = a then F i else 0) ∈ C) (k : ℕ) :
    ∀ (α : Type) [Fintype α], Fintype.card α ≤ k → ∀ (μ : α → Fin N)
      (F : α → Matrix (Fin 3) (Fin 3) ℂ), (∀ i, ∃ v, F i = vecMulVec v (star v)) →
      ∑ i, F i = 1 → (fun a => ∑ i, if μ i = a then F i else 0) ∈ C := by
  classical
  induction k with
  | zero =>
    intro α _ hk μ F _ hs
    let : IsEmpty α := Fintype.card_eq_zero_iff.mp (Nat.eq_zero_of_le_zero hk)
    simp at hs
  | succ k ih =>
    intro α _ hk μ F hv hs
    have drop (G : α → Matrix (Fin 3) (Fin 3) ℂ)
        (gv : ∀ i, ∃ v, G i = vecMulVec v (star v)) (gs : ∑ i, G i = 1)
        (i : α) (gi : G i = 0) : (fun a => ∑ j, if μ j = a then G j else 0) ∈ C := by
      have hlt : Fintype.card {j // j ≠ i} < Fintype.card α :=
        Fintype.card_subtype_lt (x := i) (by simp)
      have h := ih {j // j ≠ i} (by omega) (fun j => μ j) (fun j => G j)
        (fun j => gv j) ((erase_zero i G gi).trans gs)
      convert h using 1
      funext a
      exact (erase_zero i (fun j => if μ j = a then G j else 0) (by simp [gi])).symm
    by_cases hz : ∃ i, F i = 0
    · obtain ⟨i,hi⟩ := hz
      exact drop F hv hs i hi
    by_cases hl : LinearIndependent ℂ F
    · exact hsmall α μ F hv hs hl
    have hh (i : α) : (F i)ᴴ = F i := by
      obtain ⟨v,he⟩ := hv i
      rw [he, conjTranspose_vecMulVec, star_star]
    obtain ⟨f,hf,h0⟩ := dep_real F hh hl
    obtain ⟨⟨p,hp⟩,⟨q,hq⟩⟩ := both_signs F
      (fun i => ray_trace _ (hv i) (fun h => hz ⟨i,h⟩)) f hf h0
    obtain ⟨a, _, ha⟩ := exists_min_image univ f ⟨q, mem_univ _⟩
    obtain ⟨b, _, hb⟩ := exists_max_image univ f ⟨p, mem_univ _⟩
    have an : f a < 0 := (ha q (mem_univ _)).trans_lt hq
    have bp : 0 < f b := hp.trans_le (hb p (mem_univ _))
    have dd : 0 < f b - f a := sub_pos.mpr (an.trans bp)
    let G (r j : α) := (1-f j/f r) • F j
    have left : (fun a' => ∑ j, if μ j = a' then G a j else 0) ∈ C := by
      refine drop (G a) ?_ (prune_identity F hs f hf _) a ?_
      · exact fun j => ray_scale _ (hv j) (sub_nonneg.mpr
          ((div_le_iff_of_neg an).mpr (by rw [one_mul]; exact ha j (mem_univ _))))
      · simp [G, an.ne]
    have right : (fun a' => ∑ j, if μ j = a' then G b j else 0) ∈ C := by
      refine drop (G b) ?_ (prune_identity F hs f hf _) b ?_
      · exact fun j => ray_scale _ (hv j) (sub_nonneg.mpr
          ((div_le_iff₀ bp).mpr (by rw [one_mul]; exact hb j (mem_univ _))))
      · simp [G, bp.ne']
    let r := -f a / (f b - f a)
    let t := f b / (f b - f a)
    have hr : 0 ≤ r := div_nonneg (neg_nonneg.mpr an.le) dd.le
    have ht : 0 ≤ t := div_nonneg bp.le dd.le
    have hrt : r+t = 1 := by unfold r t; field_simp; ring
    have comb (j : α) : r*(1-f j/f a)+t*(1-f j/f b) = 1 := by
      unfold r t
      field_simp [an.ne, bp.ne']
      ring
    convert hC left right hr ht hrt using 1
    funext x
    simp only [Pi.add_apply, Pi.smul_apply, smul_sum, ← sum_add_distrib]
    apply sum_congr rfl
    intro j _
    by_cases he : μ j = x
    · simp only [he, if_true, G, smul_smul, ← add_smul, comb, one_smul]
    · simp [he]

private lemma coarse (μ : ι → Fin N) (P : ι → Matrix (Fin 3) (Fin 3) ℂ) (hp : P ∈ {P : ι → Matrix (Fin 3) (Fin 3) ℂ |
      (∀ i, (P i)ᴴ = P i ∧ P i * P i = P i) ∧
      (∀ i j, i ≠ j → P i * P j = 0) ∧ ∑ i, P i = 1}) :
    (fun a => ∑ i, if μ i = a then P i else 0) ∈ {P : Fin N → Matrix (Fin 3) (Fin 3) ℂ |
      (∀ i, (P i)ᴴ = P i ∧ P i * P i = P i) ∧
      (∀ i j, i ≠ j → P i * P j = 0) ∧ ∑ i, P i = 1} := by
  classical
  obtain ⟨hself, horth, hunit⟩ := hp
  simp only [Set.mem_ofPred_eq, ← sum_filter]
  refine ⟨fun a => ⟨?_, ?_⟩, ?_, ?_⟩
  · rw [conjTranspose_sum]
    exact sum_congr rfl fun j _ => (hself j).1
  · rw [sum_mul_sum]
    apply sum_congr rfl
    intro i hi
    rw [sum_eq_single_of_mem i hi (fun j _ h => horth i j h.symm)]
    exact (hself i).2
  · intro a b hab
    rw [sum_mul_sum]
    refine sum_eq_zero fun i hi => sum_eq_zero fun j hj => horth i j ?_
    rintro rfl
    exact hab ((mem_filter.mp hi).2.symm.trans (mem_filter.mp hj).2)
  · exact (sum_fiberwise univ μ P).trans hunit

private lemma coarse_hull (μ : ι → Fin N) (Q : ι → Matrix (Fin 3) (Fin 3) ℂ) (hq : Q ∈ convexHull ℝ {P : ι → Matrix (Fin 3) (Fin 3) ℂ |
      (∀ i, (P i)ᴴ = P i ∧ P i * P i = P i) ∧
      (∀ i j, i ≠ j → P i * P j = 0) ∧ ∑ i, P i = 1}) :
    (fun a => ∑ i, if μ i = a then Q i else 0) ∈ convexHull ℝ {P : Fin N → Matrix (Fin 3) (Fin 3) ℂ |
      (∀ i, (P i)ᴴ = P i ∧ P i * P i = P i) ∧
      (∀ i j, i ≠ j → P i * P j = 0) ∧ ∑ i, P i = 1} := by
  obtain ⟨β, _, w, P, hw, hs, hp, he⟩ := mem_convexHull_iff_exists_fintype.mp hq
  refine mem_convexHull_of_exists_fintype w
    (fun j a => ∑ i, if μ i = a then P j i else 0) hw hs
    (fun j => coarse μ (P j) (hp j)) ?_
  funext a
  rw [← he]
  simp only [Finset.sum_apply, Pi.smul_apply, ← sum_filter, smul_sum]
  rw [sum_comm]

private lemma frame_bound (F : ι → Matrix (Fin 3) (Fin 3) ℂ) (hl : LinearIndependent ℂ F) :
    Fintype.card ι ≤ 9 := by
  simpa [Module.finrank_matrix] using hl.fintype_card_le_finrank

private lemma frame_small (F : ι → Matrix (Fin 3) (Fin 3) ℂ) (hv : ∀ i, ∃ v, F i = vecMulVec v (star v))
    (hs : ∑ i, F i = 1) (hk : Fintype.card ι ≤ 3) :
    Fintype.card ι = 3 ∧ F ∈ {P : ι → Matrix (Fin 3) (Fin 3) ℂ |
      (∀ i, (P i)ᴴ = P i ∧ P i * P i = P i) ∧
      (∀ i j, i ≠ j → P i * P j = 0) ∧ ∑ i, P i = 1} ∧ ∀ i, (F i).trace = 1 := by
  classical
  choose v h using hv
  let A : Matrix (Fin 3) ι ℂ := of fun x i => v i x
  have hA : A * Aᴴ = 1 := by
    ext x y
    conv_rhs => rw [← hs]
    simp [Matrix.mul_apply, A, Matrix.sum_apply, h, vecMulVec_apply]
  have hd := (A.rank_mul_le_left Aᴴ).trans A.rank_le_card_width
  rw [hA, rank_one, Fintype.card_fin] at hd
  have he := le_antisymm hk hd
  let e : Fin 3 ≃ ι := Fintype.equivOfCardEq (by simp [he])
  have hB : Aᴴ * A = 1 := (mul_eq_one_comm_of_equiv e).mp hA
  have hdot (i j : ι) : star (v i) ⬝ᵥ v j = if i = j then 1 else 0 := by
    simpa [A, Matrix.mul_apply, dotProduct, Matrix.one_apply] using congrFun (congrFun hB i) j
  refine ⟨he, ⟨?_, ?_, hs⟩, ?_⟩
  · intro i
    rw [h]
    simp [conjTranspose_vecMulVec, vecMulVec_mul_vecMulVec, hdot]
  · intro i j hij
    rw [h, h, vecMulVec_mul_vecMulVec, hdot, if_neg hij, zero_smul, vecMulVec_zero]
  · intro i
    rw [h, trace_vecMulVec, dotProduct_comm, hdot, if_pos rfl]

private lemma mix_basis (c : ℝ) (h0 : 0 ≤ c) (h1 : c ≤ 1)
    (F : ι → Matrix (Fin 3) (Fin 3) ℂ) (hv : ∀ i, ∃ v, F i = vecMulVec v (star v))
    (hs : ∑ i, F i = 1) (hk : Fintype.card ι ≤ 3) :
    (fun i => (c : ℂ) • F i + (((1 - c : ℝ) : ℂ)) • (((F i).trace / 3) • (1 : Matrix (Fin 3) (Fin 3) ℂ))) ∈ convexHull ℝ {P : ι → Matrix (Fin 3) (Fin 3) ℂ |
      (∀ i, (P i)ᴴ = P i ∧ P i * P i = P i) ∧
      (∀ i j, i ≠ j → P i * P j = 0) ∧ ∑ i, P i = 1} := by
  classical
  obtain ⟨he, hp, ht⟩ := frame_small F hv hs hk
  let Z : Set (ι → Matrix (Fin 3) (Fin 3) ℂ) := {P : ι → Matrix (Fin 3) (Fin 3) ℂ |
      (∀ i, (P i)ᴴ = P i ∧ P i * P i = P i) ∧
      (∀ i j, i ≠ j → P i * P j = 0) ∧ ∑ i, P i = 1}
  have hF : F ∈ convexHull ℝ Z := subset_convexHull ℝ Z hp
  have hu : (fun _ : ι => (1/3 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℂ)) ∈ convexHull ℝ Z := by
    refine mem_convexHull_of_exists_fintype (fun _ : ι => (1/3 : ℝ))
      (fun j i => if j = i then 1 else 0) (fun _ => by norm_num) ?_ ?_ ?_
    · simp [he]
    · intro j
      refine ⟨fun i => ?_, ?_, ?_⟩
      · by_cases h : j = i <;> simp [h]
      · intro a b hab
        by_cases h : j = a
        · subst j
          simp [hab]
        · simp [h]
      · simp
    · funext i
      simp [Finset.sum_apply]
  convert convex_convexHull ℝ Z hF hu h0 (sub_nonneg.mpr h1)
    (show c + (1-c) = 1 by ring) using 1
  funext i
  simp only [Pi.add_apply, Pi.smul_apply, ht]
  rw [rc, rc, ← rc (1 / 3)]
  norm_num

private lemma lift_povm (c : ℝ)
    (hsmall : ∀ (ι : Type) [Fintype ι] (F : ι → Matrix (Fin 3) (Fin 3) ℂ),
      (∀ i, ∃ v, F i = vecMulVec v (star v)) → ∑ i, F i = 1 →
      LinearIndependent ℂ F → (fun i => (c : ℂ) • F i + (((1 - c : ℝ) : ℂ)) • (((F i).trace / 3) • (1 : Matrix (Fin 3) (Fin 3) ℂ))) ∈ convexHull ℝ {P : ι → Matrix (Fin 3) (Fin 3) ℂ |
      (∀ i, (P i)ᴴ = P i ∧ P i * P i = P i) ∧
      (∀ i j, i ≠ j → P i * P j = 0) ∧ ∑ i, P i = 1})
    {N : ℕ} (E : Fin N → Matrix (Fin 3) (Fin 3) ℂ) (he : ∀ i, (E i).PosSemidef) (hs : ∑ i, E i = 1) :
    (fun a => (c : ℂ) • E a + ((1 - c : ℝ) : ℂ) •
      (((E a).trace / 3) • (1 : Matrix (Fin 3) (Fin 3) ℂ))) ∈ convexHull ℝ {P : Fin N → Matrix (Fin 3) (Fin 3) ℂ |
      (∀ i, (P i)ᴴ = P i ∧ P i * P i = P i) ∧
      (∀ i j, i ≠ j → P i * P j = 0) ∧ ∑ i, P i = 1} := by
  let T : Matrix (Fin 3) (Fin 3) ℂ →ₗ[ℂ] Matrix (Fin 3) (Fin 3) ℂ :=
    { toFun := fun X => (c : ℂ) • X + ((1 - c : ℝ) : ℂ) •
        ((X.trace / 3) • (1 : Matrix (Fin 3) (Fin 3) ℂ))
      map_add' := by
        intro A B
        rw [trace_add, add_div, add_smul, smul_add, smul_add, add_add_add_comm]
      map_smul' := by
        intro r A
        simp only [RingHom.id_apply, trace_smul, smul_eq_mul, mul_div_assoc]
        rw [smul_add, smul_comm r (c : ℂ), smul_comm r ((1 - c : ℝ) : ℂ), mul_smul] }
  let D := T.restrictScalars ℝ
  let Z : Set (Fin N → Matrix (Fin 3) (Fin 3) ℂ) := {P : Fin N → Matrix (Fin 3) (Fin 3) ℂ |
      (∀ i, (P i)ᴴ = P i ∧ P i * P i = P i) ∧
      (∀ i j, i ≠ j → P i * P j = 0) ∧ ∑ i, P i = 1}
  let C : Set (Fin N → Matrix (Fin 3) (Fin 3) ℂ) :=
    {A | (fun a => D (A a)) ∈ convexHull ℝ Z}
  have hc : Convex ℝ C := by
    intro A ha B hb r t hr ht hrt
    change (fun a => D ((r • A + t • B) a)) ∈ convexHull ℝ Z
    simp only [Pi.add_apply, Pi.smul_apply, map_add, map_smul]
    exact convex_convexHull ℝ Z ha hb hr ht hrt
  have hstep (α : Type) [Fintype α] (μ : α → Fin N) (F : α → Matrix (Fin 3) (Fin 3) ℂ)
      (hv : ∀ i, ∃ v, F i = vecMulVec v (star v)) (hu : ∑ i, F i = 1)
      (hl : LinearIndependent ℂ F) : (fun a => ∑ i, if μ i = a then F i else 0) ∈ C := by
    change (fun a => D (∑ i, if μ i = a then F i else 0)) ∈ convexHull ℝ Z
    simp only [map_sum, apply_ite D, map_zero]
    exact coarse_hull μ (fun i => D (F i)) (hsmall α F hv hu hl)
  choose k v hv using fun i => Matrix.posSemidef_iff_eq_sum_vecMulVec.mp (he i)
  let β := Σ i : Fin N, Fin (k i)
  let G : β → Matrix (Fin 3) (Fin 3) ℂ := fun i => vecMulVec (v i.1 i.2) (star (v i.1 i.2))
  have hG : ∑ i, G i = 1 := by
    rw [Fintype.sum_sigma]
    simpa only [G, ← hv] using hs
  have hE : (fun a => ∑ i : β, if i.1 = a then G i else 0) = E := by
    funext a
    rw [Fintype.sum_sigma]
    simp [G, sum_ite_irrel, ← hv]
  have hp := prune C hc hstep (Fintype.card β) β le_rfl Sigma.fst G
    (fun i => ⟨v i.1 i.2, rfl⟩) hG
  rw [hE] at hp
  exact hp

private lemma extract_weights {N : ℕ} (X : Fin N → Matrix (Fin 3) (Fin 3) ℂ) (hx : X ∈ convexHull ℝ {P : Fin N → Matrix (Fin 3) (Fin 3) ℂ |
      (∀ i, (P i)ᴴ = P i ∧ P i * P i = P i) ∧
      (∀ i j, i ≠ j → P i * P j = 0) ∧ ∑ i, P i = 1}) :
    ∃ (L : ℕ) (p : Fin L → ℝ) (P : Fin N → Fin L → Matrix (Fin 3) (Fin 3) ℂ),
      0 < L ∧ (∀ l, 0 ≤ p l) ∧ ∑ l, p l = 1 ∧
      (∀ a l, (P a l)ᴴ = P a l ∧ P a l * P a l = P a l) ∧
      (∀ a b l, a ≠ b → P a l * P b l = 0) ∧
      (∀ l, ∑ a, P a l = 1) ∧
      ∀ a, X a = ∑ l, (p l : ℂ) • P a l := by
  obtain ⟨β, _, w, Q, hw, hs, hp, he⟩ := mem_convexHull_iff_exists_fintype.mp hx
  let e := (Fintype.equivFin β).symm
  have hb : 0 < Fintype.card β := by
    by_contra! h
    let : IsEmpty β := Fintype.card_eq_zero_iff.mp (Nat.eq_zero_of_le_zero h)
    simp at hs
  refine ⟨Fintype.card β, fun l => w (e l), fun a l => Q (e l) a, hb,
    fun l => hw (e l), (e.sum_comp w).trans hs, fun a l => (hp (e l)).1 a,
    fun a b l => (hp (e l)).2.1 a b, fun l => (hp (e l)).2.2, ?_⟩
  intro a
  rw [← he, Finset.sum_apply]
  simp only [Pi.smul_apply, rc]
  exact (e.sum_comp (fun i => w i • Q i a)).symm

/-- Independent rank-one frames that do not span the full matrix algebra. -/
def H1 : Prop :=
  ∀ (ι : Type) [Fintype ι], 4 ≤ Fintype.card ι → Fintype.card ι ≤ 8 →
    ∀ F : ι → Matrix (Fin 3) (Fin 3) ℂ, (∀ i, ∃ v, F i = vecMulVec v (star v)) →
      ∑ i, F i = 1 → LinearIndependent ℂ F →
      (fun i => (c : ℂ) • F i + (((1 - c : ℝ) : ℂ)) • (((F i).trace / 3) • (1 : Matrix (Fin 3) (Fin 3) ℂ))) ∈ convexHull ℝ {P : ι → Matrix (Fin 3) (Fin 3) ℂ |
      (∀ i, (P i)ᴴ = P i ∧ P i * P i = P i) ∧
      (∀ i j, i ≠ j → P i * P j = 0) ∧ ∑ i, P i = 1}

/-- Informationally complete independent rank-one frames, including the Hesse SIC. -/
def H2 : Prop :=
  ∀ (ι : Type) [Fintype ι], Fintype.card ι = 9 →
    ∀ F : ι → Matrix (Fin 3) (Fin 3) ℂ, (∀ i, ∃ v, F i = vecMulVec v (star v)) →
      ∑ i, F i = 1 → LinearIndependent ℂ F →
      (fun i => (c : ℂ) • F i + (((1 - c : ℝ) : ℂ)) • (((F i).trace / 3) • (1 : Matrix (Fin 3) (Fin 3) ℂ))) ∈ convexHull ℝ {P : ι → Matrix (Fin 3) (Fin 3) ℂ |
      (∀ i, (P i)ᴴ = P i ∧ P i * P i = P i) ∧
      (∀ i j, i ≠ j → P i * P j = 0) ∧ ∑ i, P i = 1}

theorem main : H1 → H2 → OMA.R_optimal_qutrit_projective_simulability_R1.H3 := by
  intro h1 h2 N _ E he hs
  have hcos : 0 < Real.cos (Real.pi / 9) :=
    Real.cos_pos_of_mem_Ioo ⟨by linarith [Real.pi_pos], by linarith [Real.pi_pos]⟩
  have hc : 0 ≤ c ∧ c ≤ 1 := by
    unfold c
    constructor <;> linarith [Real.cos_le_one (Real.pi / 9)]
  refine extract_weights _ (lift_povm c ?_ E he hs)
  intro ι _ F hv hu hl
  have hk := frame_bound F hl
  by_cases h : Fintype.card ι ≤ 3
  · exact mix_basis c hc.1 hc.2 F hv hu h
  by_cases h' : Fintype.card ι = 9
  · exact h2 ι h' F hv hu hl
  exact h1 ι (by omega) (by omega) F hv hu hl

end OMA.R_optimal_qutrit_projective_simulability_R1_H3_R1
