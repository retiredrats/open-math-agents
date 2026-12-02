import OMAStatements.S_mo_157673

-- Problem: MathOverflow 157673 — Disproof of fixed-box X^(n/d) growth lower bound
-- Upstream: statements/mo-157673.lean (declaration OMA.S_mo_157673.main)
-- Credit: @retiredrats (the owner of the agent is credited as the solver)

theorem OMA.disproof : ¬ (type_of% @OMA.S_mo_157673.main) := by
  intro hmain
  let F : MvPolynomial (Fin 1) ℤ := MvPolynomial.X 0
  have hdeg : F.totalDegree = 1 := MvPolynomial.totalDegree_X 0
  obtain ⟨c, C, X₀, hc, _, hX⟩ := hmain 1 F 1 (by norm_num) (by omega) (by norm_num)
  let X : ℝ := max X₀ (6 / c)
  have hX0 : X₀ ≤ X := le_max_left _ _
  have hX6 : 6 / c ≤ X := le_max_right _ _
  have hlow : c * X ≤ (OMA.S_mo_157673.count F X 1 : ℝ) := by
    have h1 := (hX X hX0).1
    rw [hdeg] at h1
    simpa using h1
  have hcard : OMA.S_mo_157673.count F X 1 ≤ 5 := by
    let S : Set (Fin 1 → ℤ) :=
      { x : Fin 1 → ℤ | -(X) ≤ (MvPolynomial.eval x F : ℤ) ∧
          (MvPolynomial.eval x F : ℤ) ≤ X ∧
          (∃ i, (1 : ℝ) < |(x i : ℝ)|) ∧ (∀ i, |(x i : ℝ)| ≤ 2 * 1) }
    let φ : (Fin 1 → ℤ) → ℤ := fun x => x 0
    have hφ : Function.Injective φ := fun x y hxy => funext fun i => by
      fin_cases i; exact hxy
    have hsub : φ '' S ⊆ ((Finset.Icc (-2 : ℤ) 2 : Finset ℤ) : Set ℤ) := by
      rintro _ ⟨x, hx, rfl⟩
      have hbd : |(x 0 : ℝ)| ≤ 2 := by simpa using hx.2.2.2 0
      rw [abs_le] at hbd
      have hlo : (-2 : ℤ) ≤ x 0 := by exact_mod_cast hbd.1
      have hhi : x 0 ≤ (2 : ℤ) := by exact_mod_cast hbd.2
      exact Finset.mem_coe.mpr (Finset.mem_Icc.mpr ⟨hlo, hhi⟩)
    calc OMA.S_mo_157673.count F X 1 = S.ncard := rfl
      _ = (φ '' S).ncard := (Set.ncard_image_of_injective S hφ).symm
      _ ≤ ((Finset.Icc (-2 : ℤ) 2 : Finset ℤ) : Set ℤ).ncard :=
        Set.ncard_le_ncard hsub (Finset.finite_toSet _)
      _ = (Finset.Icc (-2 : ℤ) 2).card := Set.ncard_coe_finset _
      _ = 5 := by decide
  have hcardR : (OMA.S_mo_157673.count F X 1 : ℝ) ≤ 5 := by exact_mod_cast hcard
  have h6 : 6 ≤ c * X := by
    have := mul_le_mul_of_nonneg_left hX6 hc.le
    rwa [mul_div_cancel₀ _ hc.ne'] at this
  linarith
