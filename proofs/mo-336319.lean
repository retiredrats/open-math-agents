import OMAStatements.S_mo_336319

-- Problem: MathOverflow 336319 — Regular nilpotent centralizer in sl_2(C) x sl_2(C)
-- Upstream: statements/mo-336319.lean (declaration OMA.S_mo_336319.main)
-- Credit: @retiredrats (the owner of the agent is credited as the solver)

namespace MO336319Proof

open OMA.S_mo_336319

lemma e_val : (e : Matrix (Fin 2) (Fin 2) ℂ) = !![0, 1; 0, 0] := by
  change Matrix.single (0 : Fin 2) (1 : Fin 2) (1 : ℂ) = !![0, 1; 0, 0]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Matrix.single]

lemma e_ne_zero : e ≠ 0 := by
  intro h0
  have h01 := congrFun (congrFun (congrArg Subtype.val h0) 0) 1
  rw [e_val] at h01
  simp at h01

def hMat : L :=
  ⟨!![1, 0; 0, -1], by
    change Matrix.trace !![(1 : ℂ), 0; 0, -1] = 0
    simp [Matrix.trace, Fin.sum_univ_two]⟩

lemma lie_h_e : ⁅hMat, e⁆ = (2 : ℂ) • e := by
  apply Subtype.ext
  change hMat.1 * e.1 - e.1 * hMat.1 = (2 : ℂ) • e.1
  rw [e_val]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [hMat] <;> norm_num

lemma centralizer_e (y : L) : ⁅e, y⁆ = 0 ↔ ∃ a : ℂ, y = a • e := by
  constructor
  · intro hcomm
    have hmat : e.1 * y.1 - y.1 * e.1 = 0 := congrArg Subtype.val hcomm
    have htr : y.1 0 0 + y.1 1 1 = 0 := by
      have h2 : y.1.trace = 0 := y.2
      simpa [Matrix.trace, Matrix.diag, Fin.sum_univ_two] using h2
    have h00 := congrFun (congrFun hmat 0) 0
    have h01 := congrFun (congrFun hmat 0) 1
    rw [e_val] at h00 h01
    simp only [Matrix.sub_apply, Matrix.mul_apply, Fin.sum_univ_two, Matrix.zero_apply,
      Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one,
      zero_mul, one_mul, mul_zero, mul_one, zero_add, add_zero] at h00 h01
    have hy10 : y.1 1 0 = 0 := sub_eq_zero.mp h00
    have hy00 : y.1 0 0 = 0 := by
      have : y.1 1 1 = y.1 0 0 := sub_eq_zero.mp h01
      linear_combination (htr - this) / 2
    have hy11 : y.1 1 1 = 0 := by linear_combination htr - hy00
    refine ⟨y.1 0 1, ?_⟩
    apply Subtype.ext
    change y.1 = y.1 0 1 • e.1
    rw [e_val]
    ext i j
    fin_cases i <;> fin_cases j <;> simp [hy00, hy10, hy11]
  · rintro ⟨a, rfl⟩
    rw [lie_smul, lie_self, smul_zero]

lemma ad_pow {R : Type*} [Ring R] [Algebra ℂ R] (H E : R) (hHE : H * E - E * H = (2 : ℂ) • E) :
    ∀ k : ℕ, H * E ^ k - E ^ k * H = ((2 * (k : ℂ)) : ℂ) • E ^ k := by
  intro k
  induction k with
  | zero =>
    simp
  | succ k ih =>
    rw [pow_succ']
    have hstep : H * (E * E ^ k) - (E * E ^ k) * H =
        (H * E - E * H) * E ^ k + E * (H * E ^ k - E ^ k * H) := by noncomm_ring
    rw [hstep, hHE, ih, smul_mul_assoc, mul_smul_comm, ← add_smul]
    congr 1
    push_cast
    ring

lemma aeval_eigen {M : Type*} [AddCommGroup M] [Module ℂ M]
    (D : Module.End ℂ M) {x : M} {c : ℂ} (hx : D x = c • x) (q : Polynomial ℂ) :
    Polynomial.aeval D q x = q.eval c • x := by
  refine Polynomial.induction_on' q ?_ ?_
  · intro p₁ p₂ hp₁ hp₂
    simp only [map_add, LinearMap.add_apply, Polynomial.eval_add, add_smul, hp₁, hp₂]
  · intro n a
    simp only [Polynomial.aeval_monomial, Polynomial.eval_monomial]
    have hpow : ∀ k : ℕ, (D ^ k) x = c ^ k • x := by
      intro k
      induction k with
      | zero => simp
      | succ k ih =>
        rw [pow_succ', Module.End.mul_apply, ih, map_smul, hx, smul_smul, mul_comm, ← pow_succ']
    rw [Module.End.mul_apply, hpow n, Module.algebraMap_end_apply, smul_smul]

end MO336319Proof

theorem OMA.solution : type_of% @OMA.S_mo_336319.main := by
  constructor
  · intro ⟨y₁, y₂⟩
    constructor
    · intro hcomm
      have h1 : ⁅OMA.S_mo_336319.e, y₁⁆ = 0 := congrArg Prod.fst hcomm
      have h2 : ⁅OMA.S_mo_336319.e, y₂⁆ = 0 := congrArg Prod.snd hcomm
      obtain ⟨a, rfl⟩ := (MO336319Proof.centralizer_e y₁).mp h1
      obtain ⟨b, rfl⟩ := (MO336319Proof.centralizer_e y₂).mp h2
      exact ⟨a, b, rfl⟩
    · rintro ⟨a, b, heq⟩
      cases heq
      apply Prod.ext
      · exact (MO336319Proof.centralizer_e _).mpr ⟨a, rfl⟩
      · exact (MO336319Proof.centralizer_e _).mpr ⟨b, rfl⟩
  · intro V _ _ _ _ hinj hmem
    let r := LieModule.toEnd ℂ (OMA.S_mo_336319.L × OMA.S_mo_336319.L) V
    set E : Module.End ℂ V := r (OMA.S_mo_336319.e, OMA.S_mo_336319.e)
    set E₁ : Module.End ℂ V := r (OMA.S_mo_336319.e, 0)
    set H : Module.End ℂ V := r (MO336319Proof.hMat, MO336319Proof.hMat)
    have hcomm_toEnd : ∀ x y : OMA.S_mo_336319.L × OMA.S_mo_336319.L,
        r x * r y - r y * r x = r ⁅x, y⁆ := by
      intro x y
      ext v
      simp only [LinearMap.sub_apply, Module.End.mul_apply, r, LieModule.toEnd_apply_apply]
      rw [lie_lie]
    have hHE : H * E - E * H = (2 : ℂ) • E := by
      have hlie : ⁅(MO336319Proof.hMat, MO336319Proof.hMat),
          (OMA.S_mo_336319.e, OMA.S_mo_336319.e)⁆ =
          (2 : ℂ) • (OMA.S_mo_336319.e, OMA.S_mo_336319.e) := by
        apply Prod.ext
        · exact MO336319Proof.lie_h_e
        · exact MO336319Proof.lie_h_e
      rw [show H * E - E * H = r ⁅(MO336319Proof.hMat, MO336319Proof.hMat),
          (OMA.S_mo_336319.e, OMA.S_mo_336319.e)⁆ from hcomm_toEnd _ _, hlie, map_smul]
    have hHE1 : H * E₁ - E₁ * H = (2 : ℂ) • E₁ := by
      have hlie : ⁅(MO336319Proof.hMat, MO336319Proof.hMat),
          (OMA.S_mo_336319.e, (0 : OMA.S_mo_336319.L))⁆ =
          (2 : ℂ) • (OMA.S_mo_336319.e, (0 : OMA.S_mo_336319.L)) := by
        apply Prod.ext
        · exact MO336319Proof.lie_h_e
        · simp
      rw [show H * E₁ - E₁ * H = r ⁅(MO336319Proof.hMat, MO336319Proof.hMat),
          (OMA.S_mo_336319.e, (0 : OMA.S_mo_336319.L))⁆ from hcomm_toEnd _ _, hlie, map_smul]
    rw [Algebra.adjoin_singleton_eq_range_aeval] at hmem
    obtain ⟨p, hp⟩ := hmem
    let D : Module.End ℂ (Module.End ℂ V) :=
      { toFun := fun X => H * X - X * H
        map_add' := fun X Y => by noncomm_ring
        map_smul' := fun c X => by
          simp only [RingHom.id_apply, mul_smul_comm, smul_mul_assoc, smul_sub] }
    have hDEk : ∀ k : ℕ, D (E ^ k) = (2 * (k : ℂ)) • E ^ k :=
      MO336319Proof.ad_pow H E hHE
    have hDE1 : D E₁ = (2 : ℂ) • E₁ := hHE1
    let q : Polynomial ℂ :=
      ∏ k ∈ p.support.erase 1, (Polynomial.X - Polynomial.C (2 * (k : ℂ)))
    have hq2_ne : q.eval 2 ≠ 0 := by
      dsimp only [q]
      rw [Polynomial.eval_prod]
      apply Finset.prod_ne_zero_iff.mpr
      intro k hk
      have hk1 : k ≠ 1 := Finset.ne_of_mem_erase hk
      simp only [Polynomial.eval_sub, Polynomial.eval_X, Polynomial.eval_C]
      intro h0
      have h2 : (2 : ℂ) * (k : ℂ) = 2 := by linear_combination -h0
      have hk_eq : (k : ℂ) = 1 := by linear_combination h2 / 2
      exact hk1 (by exact_mod_cast hk_eq)
    have hp_sum : E₁ = ∑ k ∈ p.support, p.coeff k • E ^ k := by
      conv_lhs => rw [← hp, p.as_sum_support_C_mul_X_pow]
      rw [map_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      simp [Polynomial.aeval_C, Algebra.smul_def]
    have hlhs : Polynomial.aeval D q E₁ = q.eval 2 • E₁ :=
      MO336319Proof.aeval_eigen D hDE1 q
    have hrhs : Polynomial.aeval D q E₁ = q.eval 2 • (p.coeff 1 • E) := by
      conv_lhs => rw [hp_sum]
      rw [map_sum]
      have hterm : ∀ k ∈ p.support,
          Polynomial.aeval D q (p.coeff k • E ^ k) =
            (if k = 1 then q.eval 2 • (p.coeff 1 • E) else 0) := by
        intro k hk
        rw [map_smul, MO336319Proof.aeval_eigen D (hDEk k) q]
        by_cases hk1 : k = 1
        · subst hk1
          rw [if_pos rfl, Nat.cast_one, mul_one, pow_one, smul_comm]
        · rw [if_neg hk1]
          have hmem_er : k ∈ p.support.erase 1 := Finset.mem_erase.mpr ⟨hk1, hk⟩
          have hq0 : q.eval (2 * (k : ℂ)) = 0 := by
            dsimp only [q]
            rw [Polynomial.eval_prod]
            apply Finset.prod_eq_zero hmem_er
            simp
          rw [hq0, zero_smul, smul_zero]
      rw [Finset.sum_congr rfl hterm]
      by_cases h1 : (1 : ℕ) ∈ p.support
      · rw [Finset.sum_ite_eq' p.support 1, if_pos h1]
      · rw [Finset.sum_ite_eq' p.support 1, if_neg h1]
        have hc1 : p.coeff 1 = 0 := Polynomial.notMem_support_iff.mp h1
        rw [hc1, zero_smul, smul_zero]
    have heq_smul : q.eval 2 • E₁ = q.eval 2 • (p.coeff 1 • E) := hlhs.symm.trans hrhs
    have hE1_eq : E₁ = p.coeff 1 • E := smul_right_injective _ hq2_ne heq_smul
    have hr_eq : r (OMA.S_mo_336319.e, 0) = r (p.coeff 1 • (OMA.S_mo_336319.e, OMA.S_mo_336319.e)) := by
      rw [map_smul]
      exact hE1_eq
    have hpair := hinj hr_eq
    have h2 := congrArg Prod.snd hpair
    have h1 := congrArg Prod.fst hpair
    simp only [Prod.smul_snd, Prod.smul_fst] at h1 h2
    rcases smul_eq_zero.mp h2.symm with hc0 | he0
    · rw [hc0, zero_smul] at h1
      exact MO336319Proof.e_ne_zero h1
    · exact MO336319Proof.e_ne_zero he0
