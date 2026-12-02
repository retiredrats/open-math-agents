import OMAStatements.S_mo_159834

namespace MO159834Proof

open Filter Topology

def ramp (n : ℕ) (x : ℝ) : ℝ :=
  max (0 : ℝ) (min (1 : ℝ) (((n : ℝ) + 1) * x + 1))

lemma ramp_continuous (n : ℕ) : Continuous (ramp n) :=
  continuous_const.max (continuous_const.min ((continuous_const.mul continuous_id).add continuous_const))

lemma ramp_mem_Icc (n : ℕ) (x : ℝ) : ramp n x ∈ Set.Icc (0 : ℝ) 1 :=
  ⟨le_max_left _ _, max_le (by norm_num) (min_le_left _ _)⟩

lemma ramp_eq_one {n : ℕ} {x : ℝ} (hx : 0 ≤ x) : ramp n x = 1 := by
  have h1 : (1 : ℝ) ≤ ((n : ℝ) + 1) * x + 1 := by
    have hn : (0 : ℝ) ≤ (n : ℝ) + 1 := by positivity
    nlinarith
  simp [ramp, min_eq_left h1]

lemma ramp_eq_zero {n : ℕ} {x : ℝ} (hx : ((n : ℝ) + 1) * x + 1 ≤ 0) : ramp n x = 0 := by
  have h1 : min (1 : ℝ) (((n : ℝ) + 1) * x + 1) ≤ 0 := le_trans (min_le_right _ _) hx
  simp [ramp, max_eq_left h1]

lemma ramp_tendsto_I (x : ℝ) :
    Tendsto (fun n => ramp n x) atTop (𝓝 (OMA.S_mo_159834.I x)) := by
  by_cases hx : 0 ≤ x
  · have hI : OMA.S_mo_159834.I x = 1 := if_pos hx
    rw [hI]
    have hEq : (fun n => ramp n x) = fun _ => (1 : ℝ) := funext fun n => ramp_eq_one hx
    rw [hEq]
    exact tendsto_const_nhds
  · have hlt : x < 0 := lt_of_not_ge hx
    have hI : OMA.S_mo_159834.I x = 0 := if_neg hx
    rw [hI]
    obtain ⟨N, hN⟩ := exists_nat_gt (1 / (-x))
    refine tendsto_const_nhds.congr' ?_
    rw [Filter.EventuallyEq, Filter.eventually_atTop]
    refine ⟨N, fun n hn => ?_⟩
    symm
    apply ramp_eq_zero
    have hpos : (0 : ℝ) < -x := neg_pos.mpr hlt
    have hN' : 1 / (-x) < (n : ℝ) + 1 := by
      have : (N : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hn
      linarith
    have hmul := (div_lt_iff₀ hpos).mp hN'
    linarith

lemma ramp_tendsto_atBot (n : ℕ) : Tendsto (ramp n) atBot (𝓝 0) := by
  refine tendsto_const_nhds.congr' ?_
  rw [Filter.EventuallyEq, Filter.eventually_atBot]
  refine ⟨-(1 / ((n : ℝ) + 1)), fun x hx => ?_⟩
  symm
  apply ramp_eq_zero
  have hn : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  have hmul : ((n : ℝ) + 1) * x ≤ ((n : ℝ) + 1) * (-(1 / ((n : ℝ) + 1))) :=
    mul_le_mul_of_nonneg_left hx (le_of_lt hn)
  have hcancel : ((n : ℝ) + 1) * (-(1 / ((n : ℝ) + 1))) = -1 := by
    field_simp
  linarith

lemma ramp_tendsto_atTop (n : ℕ) : Tendsto (ramp n) atTop (𝓝 1) := by
  refine tendsto_const_nhds.congr' ?_
  rw [Filter.EventuallyEq, Filter.eventually_atTop]
  exact ⟨0, fun x hx => (ramp_eq_one hx).symm⟩

lemma main_proof : ¬ ∀ f : ℕ → ℝ → ℝ,
    (∀ n, Continuous (f n)) →
    (∀ n x, f n x ∈ Set.Icc (0 : ℝ) 1) →
    (∀ x, Tendsto (fun n => f n x) atTop (𝓝 (OMA.S_mo_159834.I x))) →
    (∀ n, Tendsto (f n) atBot (𝓝 0)) →
    (∀ n, Tendsto (f n) atTop (𝓝 1)) →
    OMA.S_mo_159834.EpiConverges f OMA.S_mo_159834.I := by
  intro hall
  have hepi := hall ramp ramp_continuous ramp_mem_Icc ramp_tendsto_I ramp_tendsto_atBot ramp_tendsto_atTop
  have h0 := (hepi 0).1
  let u : ℕ → ℝ := fun n => -(1 / ((n : ℝ) + 1))
  have hu_tendsto : Tendsto u atTop (𝓝 (0 : ℝ)) := by
    have h1 : Tendsto (fun n : ℕ => (n : ℝ) + 1) atTop atTop :=
      (tendsto_atTop_add_const_right atTop (1 : ℝ)) tendsto_natCast_atTop_atTop
    have h2 : Tendsto (fun n : ℕ => 1 / ((n : ℝ) + 1)) atTop (𝓝 (0 : ℝ)) :=
      tendsto_const_nhds.div_atTop h1
    simpa [u] using h2.neg
  have hle := h0 u hu_tendsto
  have hval : ∀ n : ℕ, ramp n (u n) = 0 := by
    intro n
    apply ramp_eq_zero
    have hn : ((n : ℝ) + 1) ≠ 0 := by positivity
    have hcancel : ((n : ℝ) + 1) * u n = -1 := by
      dsimp only [u]
      field_simp
    linarith
  have hfun : (fun n => ((ramp n (u n) : ℝ) : EReal)) = fun _ => (0 : EReal) :=
    funext fun n => by simp [hval n]
  rw [hfun, Filter.liminf_const] at hle
  have hI0 : ((OMA.S_mo_159834.I 0 : ℝ) : EReal) = (1 : EReal) := by
    simp [OMA.S_mo_159834.I]
  rw [hI0] at hle
  exact not_le_of_gt (show (0 : EReal) < (1 : EReal) by norm_num) hle

end MO159834Proof

theorem OMA.solution : type_of% @OMA.S_mo_159834.main :=
  MO159834Proof.main_proof
