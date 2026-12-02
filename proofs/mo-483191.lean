import OMAStatements.S_mo_483191

-- Problem: MathOverflow 483191 — Cumulative Fourier integral positivity criterion for even real functions
-- Upstream: statements/mo-483191.lean (declaration OMA.S_mo_483191.main)
-- Credit: @retiredrats (the owner of the agent is credited as the solver)

open MeasureTheory Set
open scoped FourierTransform RealInnerProductSpace

theorem OMA.solution : type_of% @OMA.S_mo_483191.main := by
  intro f heven hcont hf_int hF_int
  let fc : ℝ → ℂ := fun y => (f y : ℂ)
  let g : ℝ → ℝ := fun t => (𝓕 fc t).re
  have hfc_int : Integrable fc := Complex.ofRealCLM.integrable_comp hf_int
  have hterm_int : ∀ t : ℝ,
      Integrable (fun y : ℝ => Complex.exp (↑(-2 * Real.pi * ⟪y, t⟫) * Complex.I) • fc y) := by
    intro t
    refine hf_int.norm.mono' ?_ (Filter.Eventually.of_forall fun y => ?_)
    · exact ((Complex.continuous_exp.comp
        ((Complex.continuous_ofReal.comp (by fun_prop)).mul continuous_const)).smul
        (Complex.continuous_ofReal.comp hcont)).aestronglyMeasurable
    · rw [smul_eq_mul, norm_mul, Complex.norm_exp_ofReal_mul_I, one_mul,
        Complex.norm_real]
  have hre_pt : ∀ t y : ℝ,
      (Complex.exp (↑(-2 * Real.pi * ⟪y, t⟫) * Complex.I) • fc y).re =
        Real.cos (2 * Real.pi * y * t) * f y := by
    intro t y
    rw [smul_eq_mul, RCLike.inner_apply]
    simp only [fc, conj_trivial, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, mul_zero,
      sub_zero, Complex.exp_ofReal_mul_I_re]
    congr 1
    rw [show -2 * Real.pi * (t * y) = -(2 * Real.pi * y * t) by ring, Real.cos_neg]
  have him_pt : ∀ t y : ℝ,
      (Complex.exp (↑(-2 * Real.pi * ⟪y, t⟫) * Complex.I) • fc y).im =
        -Real.sin (2 * Real.pi * y * t) * f y := by
    intro t y
    rw [smul_eq_mul, RCLike.inner_apply]
    simp only [fc, conj_trivial, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, mul_zero,
      zero_add, Complex.exp_ofReal_mul_I_im]
    congr 1
    rw [show -2 * Real.pi * (t * y) = -(2 * Real.pi * y * t) by ring, Real.sin_neg]
  have hre_eq : ∀ t : ℝ, g t = ∫ y, Real.cos (2 * Real.pi * y * t) * f y := by
    intro t
    change (𝓕 fc t).re = _
    rw [Real.fourier_eq']
    have hcomp := (Complex.reCLM.integral_comp_comm (hterm_int t)).symm
    simpa only [Complex.reCLM_apply, hre_pt t] using hcomp
  have him_eq : ∀ t : ℝ, (𝓕 fc t).im = ∫ y, -Real.sin (2 * Real.pi * y * t) * f y := by
    intro t
    rw [Real.fourier_eq']
    have hcomp := (Complex.imCLM.integral_comp_comm (hterm_int t)).symm
    simpa only [Complex.imCLM_apply, him_pt t] using hcomp
  have him_zero : ∀ t : ℝ, (𝓕 fc t).im = 0 := by
    intro t
    rw [him_eq t]
    let h : ℝ → ℝ := fun y => -Real.sin (2 * Real.pi * y * t) * f y
    have hodd : ∀ y, h (-y) = -h y := by
      intro y
      simp only [h, heven y]
      have : 2 * Real.pi * -y * t = -(2 * Real.pi * y * t) := by ring
      rw [this, Real.sin_neg]
      ring
    have hneg : ∫ y, h y = -(∫ y, h y) := by
      have hcomp_neg : ∫ y, h (-y) = ∫ y, h y :=
        (Measure.measurePreserving_neg (volume : Measure ℝ)).integral_comp
          (MeasurableEquiv.neg ℝ).measurableEmbedding h
      calc ∫ y, h y = ∫ y, h (-y) := hcomp_neg.symm
        _ = ∫ y, -h y := by simp_rw [hodd]
        _ = -(∫ y, h y) := MeasureTheory.integral_neg h
    linarith
  refine ⟨him_zero, ?_⟩
  have hg_even : ∀ t : ℝ, g (-t) = g t := by
    intro t
    rw [hre_eq (-t), hre_eq t]
    refine integral_congr_ae (Filter.Eventually.of_forall fun y => ?_)
    dsimp only
    have : 2 * Real.pi * y * -t = -(2 * Real.pi * y * t) := by ring
    rw [this, Real.cos_neg]
  have hg_int : Integrable g := Complex.reCLM.integrable_comp hF_int
  have hg_tot : ∫ t, g t = f 0 := by
    have hinv : 𝓕⁻ (𝓕 fc) 0 = fc 0 :=
      hfc_int.fourierInv_fourier_eq hF_int (Complex.continuous_ofReal.comp hcont).continuousAt
    have hinv_eq : 𝓕⁻ (𝓕 fc) 0 = ∫ t, 𝓕 fc t := by
      rw [Real.fourierInv_eq']
      simp
    have hre_tot := Complex.reCLM.integral_comp_comm hF_int
    have h1 : ∫ t, g t = (∫ t, 𝓕 fc t).re := by
      simpa only [Complex.reCLM_apply] using hre_tot
    rw [h1, ← hinv_eq, hinv]
    rfl
  have hneg_set : ∀ a : ℝ, ∫ t in Iic (-a), g t = ∫ t in Ici a, g t := by
    intro a
    have hmp := Measure.measurePreserving_neg (volume : Measure ℝ)
    have hpre : Neg.neg ⁻¹' Ici a = Iic (-a) := by
      ext t; simp
    have h1 := hmp.setIntegral_preimage_emb (MeasurableEquiv.neg ℝ).measurableEmbedding g (Ici a)
    rw [hpre] at h1
    calc ∫ t in Iic (-a), g t = ∫ t in Iic (-a), g (-t) := by simp_rw [hg_even]
      _ = ∫ t in Ici a, g t := h1
  have hg_half_Iic : ∫ t in Iic (0 : ℝ), g t = f 0 / 2 := by
    have heq : ∫ t in Iic (0 : ℝ), g t = ∫ t in Ici (0 : ℝ), g t := by
      simpa using hneg_set 0
    have hunion : (∫ t in Iic (0 : ℝ), g t) + (∫ t in Ioi (0 : ℝ), g t) = ∫ t, g t := by
      rw [← setIntegral_union (Iic_disjoint_Ioi le_rfl) measurableSet_Ioi hg_int.integrableOn
        hg_int.integrableOn, Iic_union_Ioi, Measure.restrict_univ]
    have hIoi : ∫ t in Ioi (0 : ℝ), g t = ∫ t in Ici (0 : ℝ), g t :=
      setIntegral_congr_set Ioi_ae_eq_Ici
    linarith
  have hg_half_Ici : ∫ t in Ici (0 : ℝ), g t = f 0 / 2 := by
    have heq : ∫ t in Iic (0 : ℝ), g t = ∫ t in Ici (0 : ℝ), g t := by
      simpa using hneg_set 0
    linarith
  have hfubini : ∀ x : ℝ, 0 ≤ x →
      ∫ t in Ioc 0 x, g t = ∫ y, f y * OMA.S_mo_483191.sineKernel x y := by
    intro x hx
    let μx : Measure ℝ := volume.restrict (Ioc 0 x)
    have : IsFiniteMeasure μx :=
      ⟨by simp [μx, Real.volume_Ioc]⟩
    have hK_int : Integrable (fun p : ℝ × ℝ => Real.cos (2 * Real.pi * p.2 * p.1) * f p.2)
        (μx.prod volume) := by
      have hdom : Integrable (fun p : ℝ × ℝ => (1 : ℝ) * ‖f p.2‖) (μx.prod volume) :=
        (integrable_const (1 : ℝ)).mul_prod hf_int.norm
      refine hdom.mono' ?_ (Filter.Eventually.of_forall fun p => ?_)
      · exact ((Real.continuous_cos.comp (by fun_prop)).mul
          (hcont.comp continuous_snd)).aestronglyMeasurable
      · rw [one_mul, norm_mul, Real.norm_eq_abs, Real.norm_eq_abs]
        exact mul_le_of_le_one_left (abs_nonneg _) (Real.abs_cos_le_one _)
    have hswap : ∫ t in Ioc 0 x, g t =
        ∫ y, ∫ t in Ioc 0 x, Real.cos (2 * Real.pi * y * t) * f y := by
      calc ∫ t in Ioc 0 x, g t
          = ∫ t in Ioc 0 x, ∫ y, Real.cos (2 * Real.pi * y * t) * f y := by
            simp_rw [hre_eq]
        _ = ∫ y, ∫ t in Ioc 0 x, Real.cos (2 * Real.pi * y * t) * f y :=
            MeasureTheory.integral_integral_swap hK_int
    rw [hswap]
    refine integral_congr_ae (Filter.Eventually.of_forall fun y => ?_)
    dsimp only
    rw [integral_mul_const, mul_comm, ← intervalIntegral.integral_of_le hx]
    congr 1
    by_cases hy : y = 0
    · subst hy
      simp [OMA.S_mo_483191.sineKernel]
    · have hc : 2 * Real.pi * y ≠ 0 := by
        exact mul_ne_zero (mul_ne_zero two_ne_zero Real.pi_ne_zero) hy
      have hderiv : ∀ t ∈ uIcc (0 : ℝ) x,
          HasDerivAt (fun s => Real.sin (2 * Real.pi * y * s) / (2 * Real.pi * y))
            (Real.cos (2 * Real.pi * y * t)) t := by
        intro t _
        have h1 : HasDerivAt (fun s => 2 * Real.pi * y * s) (2 * Real.pi * y) t := by
          simpa using (hasDerivAt_id t).const_mul (2 * Real.pi * y)
        have h2 : HasDerivAt (fun s => Real.sin (2 * Real.pi * y * s))
            (Real.cos (2 * Real.pi * y * t) * (2 * Real.pi * y)) t :=
          (Real.hasDerivAt_sin (2 * Real.pi * y * t)).comp t h1
        have h3 := h2.div_const (2 * Real.pi * y)
        rwa [mul_div_cancel_right₀ _ hc] at h3
      have hint : IntervalIntegrable (fun s => Real.cos (2 * Real.pi * y * s)) volume 0 x :=
        (Real.continuous_cos.comp (continuous_const.mul continuous_id)).intervalIntegrable 0 x
      rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hint]
      simp [OMA.S_mo_483191.sineKernel, hy]
  have hIic_pos : ∀ x : ℝ, 0 ≤ x →
      ∫ t in Iic x, g t = f 0 / 2 + ∫ y, f y * OMA.S_mo_483191.sineKernel x y := by
    intro x hx
    have hsplit : ∫ t in Iic x, g t =
        (∫ t in Iic (0 : ℝ), g t) + (∫ t in Ioc 0 x, g t) := by
      rw [← setIntegral_union (Iic_disjoint_Ioc le_rfl) measurableSet_Ioc
        hg_int.integrableOn hg_int.integrableOn, Iic_union_Ioc_eq_Iic hx]
    rw [hsplit, hg_half_Iic, hfubini x hx]
  have hIic_neg : ∀ x : ℝ, 0 ≤ x →
      ∫ t in Iic (-x), g t = f 0 / 2 - ∫ y, f y * OMA.S_mo_483191.sineKernel x y := by
    intro x hx
    rw [hneg_set x]
    have hsplit : (∫ t in Ioc 0 x, g t) + (∫ t in Ioi x, g t) = ∫ t in Ioi (0 : ℝ), g t := by
      rw [← setIntegral_union Ioc_disjoint_Ioi_same measurableSet_Ioi
        hg_int.integrableOn hg_int.integrableOn, Ioc_union_Ioi_eq_Ioi hx]
    have h1 : ∫ t in Ioi x, g t = ∫ t in Ici x, g t := setIntegral_congr_set Ioi_ae_eq_Ici
    have h2 : ∫ t in Ioi (0 : ℝ), g t = ∫ t in Ici (0 : ℝ), g t :=
      setIntegral_congr_set Ioi_ae_eq_Ici
    rw [h1, h2, hg_half_Ici, hfubini x hx] at hsplit
    linarith
  constructor
  · intro hpos x hx
    have hp := hpos x
    have hn := hpos (-x)
    rw [hIic_pos x hx] at hp
    rw [hIic_neg x hx] at hn
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  · intro hbd x
    by_cases hx : 0 ≤ x
    · rw [hIic_pos x hx]
      have h := abs_le.mp (hbd x hx)
      linarith
    · push Not at hx
      have hy : 0 ≤ -x := by linarith
      have hx_eq : x = -(-x) := (neg_neg x).symm
      rw [hx_eq, hIic_neg (-x) hy]
      have h := abs_le.mp (hbd (-x) hy)
      linarith
