import OMAReductions.R_fermionic_k_body_purity_slater_maximal_R1

/-!
Balanced cut. A small integral certificate removes the first remaining
case k = 15 using the imported three-copy contraction from Aquila §8.
For larger k we optimize purity, then the size of a coordinate. Restricting
purity to a determinant line and two tangent inequalities show that every
maximizer violating the conjecture must have determinant fidelity < 1/16,
conditional on the contraction lemma below. The proof of the vanishing
of the single-substitution coefficients is included.

The two elementary block thresholds correspond to two and four substitutions.
The remaining optimizer assertion concerns only the delocalized regime.
-/

open BigOperators Finset
open OMA.S_fermionic_k_body_purity_slater_maximal

namespace OMA.R_fermionic_k_body_purity_slater_maximal_R1_H2_R2

lemma low_tangent {s u : ℝ} (hs : 0 ≤ s) (hu : 0 ≤ u) (h : 30*u ≤ 7*s) :
    (s-3*u/4)*(s^2-s/15*(s+3*u/4)+23/2*u^2) ≤ 14*(s/15*(s+3*u/4)^2) := by
  have aux : 0 ≤ 12*s^2+(72*s-69*u)*(7*s-30*u) := by
    have hz : 0 ≤ 72*s-69*u := by linarith
    have hw : 0 ≤ 7*s-30*u := by linarith
    positivity
  linear_combination (u/240)*aux

lemma high_tangent {s u : ℝ} (hs : 0 ≤ s) (h : 7*s ≤ 30*u) :
    (s-3*u/4)*(s^2-s/15*(s+3*u/4)+7/2*u^2) ≤ 10*(s/15*(s+3*u/4)^2) := by
  have hl : 0 ≤ 21*u^2-102/5*s*u+231/25*s^2 := by
    nlinarith only [sq_nonneg (35*u-17*s), sq_nonneg s]
  have hw : 0 ≤ 30*u-7*s := by linarith
  have aux : 0 ≤ 17/25*s^3+(30*u-7*s)*(21*u^2-102/5*s*u+231/25*s^2) :=
    add_nonneg (by positivity) (mul_nonneg hw hl)
  linear_combination aux / 240

lemma split_envelope {F s u z : ℝ} (hF : 0 < F) (hs : 0 < s) (hu : 0 ≤ u) (hus : u ≤ s)
    (hz : F*(s/15*(s+3*u/4)^2) ≤ (s-3*u/4)*z)
    (hlo : 14*z < F*(s^2-s/15*(s+3*u/4)+23/2*u^2))
    (hhi : 10*z < F*(s^2-s/15*(s+3*u/4)+7/2*u^2)) : False := by
  have hw : 0 < s-3*u/4 := by linarith
  rcases le_total (30*u) (7*s) with h | h
  · have h₁ := mul_lt_mul_of_pos_left hlo hw
    have h₂ := mul_le_mul_of_nonneg_left (low_tangent hs.le hu h) hF.le
    linarith only [hz,h₁,h₂]
  · have h₁ := mul_lt_mul_of_pos_left hhi hw
    have h₂ := mul_le_mul_of_nonneg_left (high_tangent hs.le h) hF.le
    linarith only [hz,h₁,h₂]

lemma ray_stationary {F s t r b R : ℝ}
    (hle : ∀ v : ℝ, v^4 + 4*r*v^2 + 4*b*v + R ≤ F*(s+v^2)^2)
    (heq : t^4 + 4*r*t^2 + 4*b*t + R = F*(s+t^2)^2) :
    b = t*(F*(s+t^2)-t^2-2*r) := by
  let L := fun v : ℝ => v^4 + 4*r*v^2 + 4*b*v + R - F*(s+v^2)^2
  have hx : IsLocalMax L t := by
    apply Filter.Eventually.of_forall
    intro v
    change L v ≤ L t
    dsimp [L]
    rw [heq, sub_self]
    exact sub_nonpos.mpr (hle v)
  have h := hasDerivAt_id' t
  have hd := (((((h.pow 4).add ((h.pow 2).const_mul (4*r))).add
    (h.const_mul (4*b))).add_const R).sub ((((h.pow 2).const_add s).pow 2).const_mul F))
  have hzero := hx.hasDerivAt_eq_zero hd
  norm_num at hzero
  linarith only [hzero]

lemma strict_energy {F s g r R : ℝ} (hF : 1 < F) (hsg : s=1-g)
    (hg : 1 ≤ 16*g) (hr : 0 ≤ r) (hR : R=F*(1-4*g)+3*g^2+4*g*r) :
    R < F*(s^2-2*g*s+4*g*r) := by
  have hg0 : 0 < g := by linarith
  subst s
  rw [hR]
  have aux : 0 < (F-1)*(3*g^2+4*g*r) :=
    mul_pos (by linarith) (by positivity)
  linarith only [aux]

lemma mixed_lower {F g s t r u z b : ℝ}
    (hF : 1 < F) (hsg : s=1-g) (ht : t^2=g)
    (hg : 1 ≤ 16*g) (hu : 0 ≤ u) (hus : u ≤ s)
    (hr : 0 ≤ r) (hq : 4*r ≤ s-3*u/4) (hz : 0 ≤ z)
    (hb : b=t*(F-g-2*r)) (hc : b^2 ≤ r*z) :
    F*(s/15*(s+3*u/4)^2) ≤ (s-3*u/4)*z := by
  have hF0 : 0 < F := by linarith
  have hg0 : 0 < g := by linarith
  have hs : 0 ≤ s := hu.trans hus
  have h1 : (g+2*r)^2 ≤ 1 := by
    have hl : 0 ≤ g+2*r := by positivity
    have hh : g+2*r ≤ 1 := by linarith
    nlinarith only [hl,hh]
  have h2 : F*(s-2*r)^2 ≤ (F-g-2*r)^2 := by
    rw [hsg]
    have hx := mul_nonneg (sub_nonneg.mpr hF.le) (sub_nonneg.mpr (h1.trans hF.le))
    linarith only [hx]
  calc
    _ = 4*(s/15)*(F*((s+3*u/4)/2)^2) := by ring
    _ ≤ 4*g*(F*(s-2*r)^2) := by
      gcongr <;> linarith
    _ ≤ 4*g*(F-g-2*r)^2 := mul_le_mul_of_nonneg_left h2 (by positivity)
    _ = 4*b^2 := by rw [hb,mul_pow,ht];ring
    _ ≤ (s-3*u/4)*z := by linarith only [hc,mul_le_mul_of_nonneg_right hq hz]

lemma residual_upper {F g s r u R : ℝ}
    (hF : 1 < F) (hsg : s=1-g) (hg : 1 ≤ 16*g)
    (hu : 0 ≤ u) (hus : u ≤ s) (hr : 0 ≤ r) (hq : 4*r ≤ s-3*u/4)
    (hR : R=F*(1-4*g)+3*g^2+4*g*r) :
    R < F*(s^2-s/15*(s+3*u/4)) := by
  have hg0 : 0 < g := by linarith
  have hs : 0 ≤ s := hu.trans hus
  apply (strict_energy hF hsg hg hr hR).trans_le
  apply mul_le_mul_of_nonneg_left _ (by linarith : 0 ≤ F)
  have h1 := mul_le_mul_of_nonneg_left hq hg0.le
  have h2 := mul_le_mul_of_nonneg_right (show s/15 ≤ g by linarith)
    (show 0 ≤ s+3*u/4 by positivity)
  linarith only [h1,h2]

lemma no_large_corner {F g s t r u z a c b R : ℝ}
    (hF : 1 < F) (hsg : s=1-g) (ht : t^2=g)
    (hg : 1 ≤ 16*g) (hu : 0 ≤ u) (hus : u ≤ s)
    (hr : 0 ≤ r) (hq : 4*r ≤ s-3*u/4) (hz : 0 ≤ z)
    (hb : b=t*(F-g-2*r)) (hc : b^2 ≤ r*z) (hac : z ≤ a*c)
    (hy : c^2 ≤ F*u^2) (hR : R=F*(1-4*g)+3*g^2+4*g*r)
    (hE : 2*a^2+4*z+c^2 ≤ R) : False := by
  have hupper := residual_upper hF hsg hg hu hus hr hq hR
  have hs : 0 < s := by
    by_contra! hs'
    have hzero : s=0 := by linarith
    rw [hzero] at hupper
    nlinarith only [hupper,hE,hz,sq_nonneg a,sq_nonneg c]
  refine split_envelope (by linarith : 0 < F) hs hu hus
    (mixed_lower hF hsg ht hg hu hus hr hq hz hb hc) ?_ ?_
  · nlinarith only [hupper,hE,hy,hac,sq_nonneg (2*a-5*c)]
  · nlinarith only [hupper,hE,hy,hac,sq_nonneg (2*a-3*c)]

lemma compact_unit (n d : ℕ) :
    IsCompact {Ψ : (Fin n → Fin d) → ℂ | Antisymmetric Ψ ∧ ∑ f, ‖Ψ f‖^2=1} := by
  have halt : IsClosed {Ψ : (Fin n → Fin d) → ℂ | Antisymmetric Ψ} := by
    unfold Antisymmetric
    simp only [Set.ofPred_forall]
    refine isClosed_iInter fun σ => isClosed_iInter fun f => isClosed_eq ?_ ?_ <;> fun_prop
  have hunit : IsClosed {Ψ : (Fin n → Fin d) → ℂ | ∑ f, ‖Ψ f‖^2=1} :=
    isClosed_eq (by fun_prop) continuous_const
  apply (isCompact_closedBall (0 : (Fin n → Fin d) → ℂ) 1).of_isClosed_subset (halt.inter hunit)
  intro Ψ hΨ
  rw [Metric.mem_closedBall, dist_zero_right,pi_norm_le_iff_of_nonneg zero_le_one]
  intro f
  have h₀ := single_le_sum (s:=univ) (f:=fun i => ‖Ψ i‖^2)
    (fun i _ => sq_nonneg _) (mem_univ f)
  have h₁ : ∑ i, ‖Ψ i‖^2 = 1 := hΨ.2
  nlinarith only [h₀,h₁,norm_nonneg (Ψ f)]

lemma continuous_purity (k d : ℕ) :
    Continuous (fun Ψ : (Fin (k+k) → Fin d) → ℂ => purity Ψ) := by
  unfold purity rdm
  fun_prop

lemma find_optimizer {d k : ℕ}
    (Ψ : (Fin (k+k) → Fin d) → ℂ) (ha : Antisymmetric Ψ) (hn : ∑ f, ‖Ψ f‖^2=1) :
    ∃ Φ : (Fin (k+k) → Fin d) → ℂ, Antisymmetric Φ ∧ (∑ f, ‖Φ f‖^2)=1 ∧
      (∀ Ω : (Fin (k+k) → Fin d) → ℂ, Antisymmetric Ω → ∑ f, ‖Ω f‖^2=1 →
        purity Ω ≤ purity Φ) ∧
      ∃ e : Fin (k+k) → Fin d, 0 < ‖Φ e‖ ∧
        ∀ Ω : (Fin (k+k) → Fin d) → ℂ, Antisymmetric Ω → ∑ f, ‖Ω f‖^2=1 →
          purity Ω=purity Φ → ∀ f, ‖Ω f‖ ≤ ‖Φ e‖ := by
  let I := Fin (k+k) → Fin d
  let S := {Φ : I → ℂ | Antisymmetric Φ ∧ ∑ f, ‖Φ f‖^2=1}
  have hS : IsCompact S := compact_unit (k+k) d
  obtain ⟨X,hX,hm⟩ := hS.exists_isMaxOn ⟨Ψ,ha,hn⟩ (continuous_purity k d).continuousOn
  let T := S ∩ {Ω : I → ℂ | purity Ω=purity X}
  have hT : IsCompact T := hS.inter_right (isClosed_eq (continuous_purity k d) continuous_const)
  obtain ⟨Φ,⟨hΦ,hF⟩,hu⟩ := hT.exists_isMaxOn ⟨X,hX,rfl⟩ continuous_norm.continuousOn
  change purity Φ = purity X at hF
  have hx : ∃ e : Fin (k+k) → Fin d, 0 < ‖Φ e‖ := by
    by_contra! h
    have hnull : ∀ f, ‖Φ f‖ = 0 := fun f => (h f).antisymm (norm_nonneg _)
    have hunit : ∑ f, ‖Φ f‖^2 = 1 := hΦ.2
    simp [hnull] at hunit
  obtain ⟨f,hf⟩ := hx
  obtain ⟨e,_,he⟩ := exists_max_image univ (fun i => ‖Φ i‖) ⟨f,mem_univ _⟩
  refine ⟨Φ,hΦ.1,hΦ.2,?_,e,hf.trans_le (he f (mem_univ f)),?_⟩
  · intro Ω hΩ h1
    rw [hF]
    exact hm (show Ω ∈ S from ⟨hΩ,h1⟩)
  · intro Ω hΩ h1 heq i
    have hle : ‖Ω‖ ≤ ‖Φ‖ := hu (show Ω ∈ T from ⟨⟨hΩ,h1⟩,heq.trans hF⟩)
    have hmΦ : ‖Φ‖ ≤ ‖Φ e‖ := (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr
      (fun j => he j (mem_univ _))
    exact (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mp (hle.trans hmΦ) i

lemma scale_purity {d k : ℕ} (Ω : (Fin (k+k) → Fin d) → ℂ) (t : ℝ) :
    purity (fun f => (t:ℂ)*Ω f) = (t^2)^2 * purity Ω := by
  have hr (I J : Fin k → Fin d) :
      rdm (fun f => (t:ℂ)*Ω f) I J = (t:ℂ)^2 * rdm Ω I J := by
    unfold rdm
    rw [mul_sum]
    apply sum_congr rfl
    intro L _
    rw [star_mul]
    simp only [Complex.star_def,Complex.conj_ofReal]
    ring
  unfold purity
  simp_rw [hr, norm_mul,norm_pow,Complex.norm_real,Real.norm_eq_abs,sq_abs,mul_pow,
    mul_sum]

lemma homogeneous_max {d k : ℕ} (Φ : (Fin (k+k) → Fin d) → ℂ)
    (hmax : ∀ Ω : (Fin (k+k) → Fin d) → ℂ, Antisymmetric Ω → ∑ f, ‖Ω f‖^2=1 →
        purity Ω ≤ purity Φ)
    (Ω : (Fin (k+k) → Fin d) → ℂ) (ha : Antisymmetric Ω) :
    purity Ω ≤ purity Φ * (∑ f, ‖Ω f‖^2)^2 := by
  let S := ∑ f, ‖Ω f‖^2
  have hS : 0 ≤ S := sum_nonneg fun f _ => sq_nonneg _
  rcases hS.eq_or_lt with h | h
  · have hz : ∀ f, Ω f=0 := by
      intro f
      have hle : ‖Ω f‖^2 ≤ S := single_le_sum (s:=univ) (f:=fun i => ‖Ω i‖^2)
        (fun i _ => sq_nonneg _) (mem_univ f)
      rw [← norm_eq_zero]
      nlinarith only [hle,h,norm_nonneg (Ω f)]
    have hzero : Ω = fun _ => 0 := funext hz
    rw [hzero]
    simp [purity,rdm]
  let t := (Real.sqrt S)⁻¹
  have ht : t^2=S⁻¹ := by dsimp [t]; rw [inv_pow, Real.sq_sqrt hS]
  have hA : Antisymmetric (fun f => (t:ℂ)*Ω f) := by
    intro σ f
    dsimp only
    rw [ha σ]
    ring
  have hu : ∑ f, ‖(t:ℂ)*Ω f‖^2=1 := by
    simp_rw [norm_mul,mul_pow,Complex.norm_real,Real.norm_eq_abs,sq_abs,←mul_sum,ht]
    exact inv_mul_cancel₀ h.ne'
  have hp := hmax _ hA hu
  rw [scale_purity,ht,inv_pow,inv_mul_le_iff₀ (by positivity : 0 < S^2)] at hp
  exact hp.trans_eq (mul_comm _ _)

section
variable {I : Type*} [Fintype I] [DecidableEq I]

lemma transport_inner (U : I → I → ℂ)
    (hU : ∀ x y, ∑ i, U i x * star (U i y) = if x=y then 1 else 0)
    (f g : I → ℂ) :
    (∑ i, (∑ x, U i x*f x)*star (∑ y, U i y*g y)) = ∑ x, f x*star (g x) := by
  simp only [star_sum,star_mul]
  calc
    _ = ∑ i, ∑ x, ∑ y, (U i x*star (U i y))*(f x*star (g y)) := by
      simp_rw [sum_mul,mul_sum]
      refine sum_congr rfl fun i _ => sum_congr rfl fun x _ => sum_congr rfl fun y _ => ?_
      ring
    _ = ∑ x, ∑ y, (∑ i, U i x*star (U i y))*(f x*star (g y)) := by
      rw [sum_comm]
      apply sum_congr rfl
      intro x _
      rw [sum_comm]
      simp_rw [sum_mul]
    _ = _ := by simp only [hU]; simp

lemma transport_norm (U : I → I → ℂ)
    (hU : ∀ x y, ∑ i, U i x * star (U i y) = if x=y then 1 else 0)
    (f : I → ℂ) :
    (∑ i, ‖∑ x, U i x*f x‖^2) = ∑ x, ‖f x‖^2 := by
  apply Complex.ofReal_injective
  have hs (z : ℂ) : (↑(‖z‖^2) : ℂ) = z*star z := by
    rw [Complex.ofReal_pow]
    exact (Complex.mul_conj' z).symm
  simp only [Complex.ofReal_sum,hs]
  exact transport_inner U hU f f

lemma transport_star (U : I → I → ℂ)
    (hU : ∀ x y, ∑ i, U i x * star (U i y) = if x=y then 1 else 0)
    (x y : I) :
    (∑ i, star (U i x)*star (star (U i y))) = if x=y then 1 else 0 := by
  simp only [star_star]
  simpa only [mul_comm,eq_comm] using hU y x

lemma transport_gram (U : I → I → ℂ)
    (hU : ∀ x y, ∑ i, U i x * star (U i y) = if x=y then 1 else 0)
    (A : I → I → ℂ) :
    let B := fun i j => ∑ y, U j y*(∑ x, U i x * A x y)
    (∑ i, ∑ j, ‖∑ l, B i l * star (B j l)‖^2) =
      ∑ i, ∑ j, ‖∑ l, A i l * star (A j l)‖^2 := by
  intro B
  let G := fun i j => ∑ l, A i l * star (A j l)
  have hG (i j : I) : (∑ l, B i l * star (B j l)) =
      ∑ y, star (U j y) * (∑ x, U i x*G x y) := by
    dsimp only [B]
    rw [transport_inner U hU (fun y => ∑ x, U i x*A x y) (fun y => ∑ x, U j x*A x y)]
    dsimp only [G]
    simp only [star_sum,star_mul]
    simp_rw [mul_sum,sum_mul]
    rw [sum_comm]
    apply sum_congr rfl
    intro y _
    rw [sum_comm]
    refine sum_congr rfl fun x _ => sum_congr rfl fun l _ => ?_
    ring
  simp_rw [hG]
  have h₁ (i : I) : (∑ j, ‖∑ y, star (U j y)*(∑ x, U i x*G x y)‖^2) =
      ∑ y, ‖∑ x, U i x*G x y‖^2 :=
    transport_norm (fun j y => star (U j y)) (transport_star U hU) _
  simp_rw [h₁]
  rw [sum_comm]
  conv_rhs => rw [sum_comm]
  apply sum_congr rfl
  intro j _
  exact transport_norm U hU (fun x => G x j)

end

lemma tensor_transport {d n : ℕ} (U : Fin d → Fin d → ℂ)
    (hU : ∀ x y, ∑ i, U i x * star (U i y) = if x=y then 1 else 0)
    (x y : Fin n → Fin d) :
    (∑ i : Fin n → Fin d, (∏ j, U (i j) (x j)) * star (∏ j, U (i j) (y j))) =
      if x=y then 1 else 0 := by
  rw [← show (∏ j, ∑ a, U a (x j)*star (U a (y j))) =
      ∑ i : Fin n → Fin d, (∏ j, U (i j) (x j)) * star (∏ j, U (i j) (y j)) from by
    rw [Fintype.prod_sum (fun j a => U a (x j)*star (U a (y j)))]
    apply sum_congr rfl
    intro i _
    rw [prod_mul_distrib,star_prod]]
  simp_rw [hU]
  by_cases he : x=y
  · subst y
    simp
  · rw [if_neg he]
    obtain ⟨j,hj⟩ := Function.ne_iff.mp he
    exact prod_eq_zero (mem_univ j) (if_neg hj)

lemma tensor_alt {d n : ℕ} (U : Fin d → Fin d → ℂ)
    (Ψ : (Fin n → Fin d) → ℂ) (ha : Antisymmetric Ψ) :
    Antisymmetric (fun f => ∑ g, (∏ j, U (f j) (g j))*Ψ g) := by
  intro σ f
  dsimp only
  let e := Equiv.arrowCongr σ.symm (Equiv.refl (Fin d))
  rw [← e.sum_comp (fun g => (∏ j, U ((f ∘ σ) j) (g j))*Ψ g),mul_sum]
  apply sum_congr rfl
  intro g _
  change (∏ j, U (f (σ j)) (g (σ j)))*Ψ (g ∘ σ)=_
  rw [Equiv.prod_comp σ (fun j => U (f j) (g j)),ha σ]
  ring

lemma tensor_purity {d k : ℕ} (U : Fin d → Fin d → ℂ)
    (hU : ∀ x y, ∑ i, U i x * star (U i y) = if x=y then 1 else 0)
    (Ψ : (Fin (k+k) → Fin d) → ℂ) :
    purity (fun f => ∑ g, (∏ j, U (f j) (g j))*Ψ g) = purity Ψ := by
  let W := fun (x y : Fin k → Fin d) => ∏ j, U (x j) (y j)
  let A := fun x y : Fin k → Fin d => Ψ (Fin.append x y)
  let B := fun i j : Fin k → Fin d => ∑ y, W j y*(∑ x, W i x * A x y)
  have hB (i j : Fin k → Fin d) :
      (∑ g, (∏ p, U ((Fin.append i j) p) (g p))*Ψ g) = B i j := by
    rw [← (Fin.appendEquiv (α:=Fin d) k k).sum_comp
      (fun g => (∏ p, U ((Fin.append i j) p) (g p))*Ψ g),Fintype.sum_prod_type,sum_comm]
    dsimp only [B]
    apply sum_congr rfl
    intro y _
    rw [mul_sum]
    apply sum_congr rfl
    intro x _
    change (∏ p, U ((Fin.append i j) p) ((Fin.append x y) p))*Ψ (Fin.append x y)=_
    rw [Fin.prod_univ_add]
    simp only [Fin.append_left,Fin.append_right,W,A]
    ring
  unfold purity rdm
  simp_rw [hB]
  exact transport_gram W (tensor_transport U hU) A

lemma rotation_coeff (x y : ℂ) (hx : 0 < ‖x‖) (hy : y ≠ 0) :
    ∃ α β : ℂ, α*star α+β*star β=1 ∧ ‖x‖ < ‖α*x+β*y‖ := by
  let r := Real.sqrt (‖x‖^2+‖y‖^2)
  have hr : 0 < r := Real.sqrt_pos.mpr (by positivity)
  have hrc : (r : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hr.ne'
  have hsq : r^2=‖x‖^2+‖y‖^2 := Real.sq_sqrt (by positivity)
  have hc : x*star x + y*star y = (r : ℂ)^2 := by
    rw [←Complex.ofReal_pow,hsq,Complex.ofReal_add,Complex.ofReal_pow,Complex.ofReal_pow]
    exact congrArg₂ (·+·) (Complex.mul_conj' x) (Complex.mul_conj' y)
  refine ⟨star x/r,star y/r,?_,?_⟩
  · rw [star_div₀,star_div₀,star_star,star_star,show star (r:ℂ)=(r:ℂ) by simp]
    field_simp
    linear_combination hc
  · have hv : star x/(r:ℂ)*x+star y/(r:ℂ)*y=(r:ℂ) := by
      field_simp
      linear_combination hc
    rw [hv,Complex.norm_real,Real.norm_eq_abs,abs_of_pos hr]
    have hy0 : 0 < ‖y‖ := norm_pos_iff.mpr hy
    nlinarith [sq_pos_of_pos hy0]

lemma rotation_unitary {d : ℕ} (a b : Fin d) (hab : a ≠ b)
    (α β : ℂ) (hn : α*star α+β*star β=1) :
    let U := fun i j : Fin d =>
      if i=a then (if j=a then α else if j=b then β else 0)
      else if i=b then (if j=a then -star β else if j=b then star α else 0)
      else if i=j then (1:ℂ) else 0
    ∀ x y, ∑ i, U i x*star (U i y) = if x=y then 1 else 0 := by
  intro U x y
  let s := (univ.erase a).erase b
  have tail : (∑ i ∈ s, U i x*star (U i y)) =
      if x ∈ s then (if x=y then (1:ℂ) else 0) else 0 := by
    calc
      _ = ∑ i ∈ s, if i=x then (if i=y then (1:ℂ) else 0) else 0 := by
        apply sum_congr rfl
        intro i hi
        obtain ⟨hb,hi⟩ := mem_erase.mp hi
        obtain ⟨ha,_⟩ := mem_erase.mp hi
        dsimp only [U]
        rw [if_neg ha,if_neg hb,if_neg ha,if_neg hb]
        split <;> split <;> simp
      _ = _ := by rw [sum_ite_eq']
  rw [← add_sum_erase _ _ (mem_univ a),
      ← add_sum_erase _ _ (show b ∈ univ.erase a from mem_erase.mpr ⟨hab.symm,mem_univ _⟩),tail]
  have h' : α*(starRingEnd ℂ) α + β*(starRingEnd ℂ) β = 1 := hn
  by_cases hxa : x=a <;> by_cases hxb : x=b <;> by_cases hya : y=a <;>
    by_cases hyb : y=b <;> simp_all [U,s,hab.symm] <;>
    first | exact Ne.symm (by assumption) | linear_combination h' | ring

lemma rotation_component {d n : ℕ} (U : Fin d → Fin d → ℂ)
    (Ψ : (Fin n → Fin d) → ℂ) (g f : Fin n → Fin d) (j : Fin n)
    (hne : g j ≠ f j) (heq : ∀ i, i ≠ j → g i=f i) (α β : ℂ)
    (hfocus : ∀ z, U (g j) z = if z=g j then α else if z=f j then β else 0)
    (hrest : ∀ i, i ≠ j → ∀ z, U (g i) z = if g i=z then 1 else 0) :
    (∑ x, (∏ i, U (g i) (x i))*Ψ x) = α*Ψ g+β*Ψ f := by
  have h (x : Fin n → Fin d) :
      (∏ i, U (g i) (x i)) = (if x=g then α else 0)+(if x=f then β else 0) := by
    by_cases ha : ∀ i, i ≠ j → g i=x i
    · have hg : x=g ↔ x j = g j := by
        constructor
        · intro he;rw [he]
        · intro he
          funext i
          by_cases hi : i=j
          · exact hi.symm ▸ he
          · exact (ha i hi).symm
      have hf : x=f ↔ x j = f j := by
        constructor
        · intro he;rw [he]
        · intro he
          funext i
          by_cases hi : i=j
          · exact hi.symm ▸ he
          · exact (ha i hi).symm.trans (heq i hi)
      have hsingle : (∏ i, U (g i) (x i))=U (g j) (x j) := by
        refine prod_eq_single_of_mem j (mem_univ _) ?_
        intro i _ hi
        rw [hrest i hi,if_pos (ha i hi)]
      rw [hsingle,hfocus,if_congr hg rfl rfl,if_congr hf rfl rfl]
      by_cases hgj : x j=g j
      · rw [if_pos hgj,if_pos hgj,if_neg (by rw [hgj]; exact hne),add_zero]
      · rw [if_neg hgj,if_neg hgj,zero_add]
    · push Not at ha
      obtain ⟨i,hi,hi'⟩ := ha
      have hxg : x ≠ g := by intro he; exact hi' (congrFun he.symm i)
      have hxf : x ≠ f := by intro he; exact hi' ((heq i hi).trans (congrFun he.symm i))
      have hv : U (g i) (x i) = 0 := by rw [hrest i hi,if_neg hi']
      rw [prod_eq_zero (mem_univ i) hv,if_neg hxg,if_neg hxf,add_zero]
  simp_rw [h,add_mul,sum_add_distrib]
  simp

lemma one_slot_zero {d k : ℕ} (Ψ : (Fin (k+k) → Fin d) → ℂ)
    (ha : Antisymmetric Ψ) (hn : ∑ f, ‖Ψ f‖^2=1)
    (g f : Fin (k+k) → Fin d) (j : Fin (k+k))
    (hg : 0 < ‖Ψ g‖) (hne : g j ≠ f j) (heq : ∀ i, i ≠ j → g i=f i)
    (hgi : Function.Injective g) (hfi : Function.Injective f)
    (hcoord : ∀ Ω : (Fin (k+k) → Fin d) → ℂ, Antisymmetric Ω → ∑ f, ‖Ω f‖^2=1 →
        purity Ω=purity Ψ → ∀ x, ‖Ω x‖ ≤ ‖Ψ g‖) : Ψ f=0 := by
  by_contra hbad
  obtain ⟨α,β,hu,hgain⟩ := rotation_coeff (Ψ g) (Ψ f) hg hbad
  let U := fun i l : Fin d =>
    if i=g j then (if l=g j then α else if l=f j then β else 0)
    else if i=f j then (if l=g j then -star β else if l=f j then star α else 0)
    else if i=l then (1:ℂ) else 0
  have hU : ∀ x y, ∑ i, U i x*star (U i y) = if x=y then 1 else 0 :=
    rotation_unitary _ _ hne _ _ hu
  have hrest (i : Fin (k+k)) (hi : i ≠ j) (z : Fin d) :
      U (g i) z = if g i=z then 1 else 0 := by
    have h₁ : g i ≠ g j := fun h => hi (hgi h)
    have h₂ : g i ≠ f j := by rw [heq i hi];exact fun h => hi (hfi h)
    dsimp only [U]
    rw [if_neg h₁,if_neg h₂]
  let W := fun (x y : Fin (k+k) → Fin d) => ∏ j, U (x j) (y j)
  have hnorm := (transport_norm W (tensor_transport U hU) Ψ).trans hn
  have hle := hcoord _ (tensor_alt U Ψ ha) hnorm (tensor_purity U hU Ψ) g
  rw [rotation_component U Ψ g f j hne heq α β (fun z => by dsimp only [U]; rw [if_pos rfl]) hrest] at hle
  exact hgain.not_ge hle

lemma injection_of_amplitude {n d : ℕ} (Ψ : (Fin n → Fin d) → ℂ)
    (ha : Antisymmetric Ψ) (f : Fin n → Fin d) (hf : Ψ f ≠ 0) : Function.Injective f := by
  intro i j hij
  by_contra hne
  have hs : f ∘ Equiv.swap i j = f := by
    funext l
    by_cases hi : l=i
    · subst l; simp [hij]
    by_cases hj : l=j
    · subst l; simp [hij]
    simp [Equiv.swap_apply_of_ne_of_ne hi hj]
  have hp := ha (Equiv.swap i j) f
  rw [hs,Equiv.Perm.sign_swap hne] at hp
  norm_num at hp
  exact hf (by linear_combination hp / 2)

lemma equal_amplitude {n d : ℕ} (Ψ : (Fin n → Fin d) → ℂ)
    (ha : Antisymmetric Ψ) (e g : Fin n → Fin d)
    (hi : Function.Injective g) (hs : ∀ i, g i ∈ univ.image e) : ‖Ψ g‖=‖Ψ e‖ := by
  have hv (i : Fin n) : ∃ x, e x=g i := by
    obtain ⟨x,_,hx⟩ := mem_image.mp (hs i)
    exact ⟨x,hx⟩
  choose σ hσ using hv
  have hinj : Function.Injective σ := by
    intro x y hx
    exact hi ((hσ x).symm.trans ((congrArg e hx).trans (hσ y)))
  let π := Equiv.ofBijective σ (Finite.injective_iff_bijective.mp hinj)
  have hge : g=e ∘ π := funext fun i => (hσ i).symm
  rw [hge,ha π]
  rcases Int.units_eq_one_or (Equiv.Perm.sign π) with h | h <;> simp [h]

lemma normal_coordinates {d k : ℕ}
    (Φ : (Fin (k+k) → Fin d) → ℂ) (ha : Antisymmetric Φ) (hn : ∑ f, ‖Φ f‖^2=1)
    (e : Fin (k+k) → Fin d) (he : 0 < ‖Φ e‖)
    (hcoord : ∀ Ω : (Fin (k+k) → Fin d) → ℂ, Antisymmetric Ω → ∑ f, ‖Ω f‖^2=1 →
        purity Ω=purity Φ → ∀ f, ‖Ω f‖ ≤ ‖Φ e‖) :
    Function.Injective e ∧
      ∀ f : Fin (k+k) → Fin d, (univ.filter fun i => f i ∉ univ.image e).card=1 → Φ f=0 := by
  have hei := injection_of_amplitude Φ ha e (norm_pos_iff.mp he)
  refine ⟨hei,?_⟩
  intro f hs
  by_contra hf
  have hfi := injection_of_amplitude Φ ha f hf
  obtain ⟨j,hj⟩ := card_eq_one.mp hs
  have hjout : f j ∉ univ.image e :=
    (mem_filter.mp (show j ∈ univ.filter (fun i => f i ∉ univ.image e) by rw [hj];simp)).2
  have heout : ∃ a ∈ univ.image e, a ∉ univ.image f := by
    by_contra! h
    have hsub : univ.image e ⊆ univ.image f := fun a ha => h a ha
    have hcard : #(univ.image f) ≤ #(univ.image e) := by
      rw [card_image_of_injective _ hfi,card_image_of_injective _ hei]
    have hset := eq_of_subset_of_card_le hsub hcard
    exact hjout (by rw [hset];exact mem_image_of_mem _ (mem_univ j))
  obtain ⟨a,hae,haf⟩ := heout
  let g := Function.update f j a
  have hgj : g j=a := Function.update_self _ _ _
  have hneq (i) : a ≠ f i := by
    intro h
    exact haf (h.symm ▸ mem_image_of_mem f (mem_univ i))
  have hgeq (i) (hi : i ≠ j) : g i=f i := Function.update_of_ne hi _ _
  have hgi : Function.Injective g := by
    intro x y heq
    by_cases hx : x=j
    · by_cases hy : y=j
      · exact hx.trans hy.symm
      rw [hx,hgj,hgeq _ hy] at heq
      exact (hneq y heq).elim
    by_cases hy : y=j
    · rw [hy,hgj,hgeq _ hx] at heq
      exact (hneq x heq.symm).elim
    rw [hgeq _ hx,hgeq _ hy] at heq
    exact hfi heq
  have hge (i) : g i ∈ univ.image e := by
    by_cases hi : i=j
    · rw [hi,hgj]
      exact hae
    rw [hgeq i hi]
    by_contra hb
    have hh : i ∈ univ.filter (fun j => f j ∉ univ.image e) := mem_filter.mpr ⟨mem_univ i,hb⟩
    rw [hj] at hh
    exact hi (mem_singleton.mp hh)
  have hv := equal_amplitude Φ ha e g hgi hge
  have hne : g j ≠ f j := by rw [hgj];exact hneq j
  apply hf
  apply one_slot_zero Φ ha hn g f j (he.trans_eq hv.symm) hne hgeq hgi hfi
  intro Ω haΩ hnΩ hΩ x
  rw [hv]
  exact hcoord Ω haΩ hnΩ hΩ x

set_option maxRecDepth 100000 in
set_option maxHeartbeats 0 in
lemma arithmetic_15 :
    ∃ D : ℤ, ∃ L : Fin 16 → Fin 16 → ℤ,
      0 < D ∧ (∀ c b, L c b = -L b c) ∧
      (∀ c i, 0 ≤ D*((if c=0 then 1 else 0)-(if c=Fin.last 15 ∧ i=Fin.last 15 then 1 else 0)) +
        ∑ b, L c b * (∑ r : Fin 16, if r.val ≤ b.val then
          (-1:ℤ)^r.val * (i.val.choose r.val : ℤ) *
            ((15-c.val+i.val).choose r.val : ℤ) * ((15-i.val).choose (b.val-r.val) : ℤ)
          else 0)) := by
  let L : Fin 16 → Fin 16 → ℤ := ![![0, -3656461495706, -188612132810, -30417157953, -742916683, -359470379, -400566317, -473128912, -384539170, -247278151, -142722047, -102339610, -124297904, -204837821, -417290860, -1259505087],
    ![3656461495706, 0, 3299873956, -165057423, 145217237, 37056740, 31378716, 17629680, 11349158, 2475178, 194842, 2272691, 3035208, 2783752, 5658443, 43636548],
    ![188612132810, -3299873956, 0, -182837564, -18565736, -2165248, -1666003, -1506036, -613304, -278991, -86707, -256802, -13077, -159341, -1656408, -8501953],
    ![30417157953, 165057423, 182837564, 0, 790462, 253556, 169668, 37553, 64165, 17358, -4158, -19538, -29924, -56607, 697152, 5027995],
    ![742916683, -145217237, 18565736, -790462, 0, -50098, -10804, -3587, 6746, 7501, 2053, -705, -7051, -34680, -158324, -1436951],
    ![359470379, -37056740, 2165248, -253556, 50098, 0, 1602, -1913, 1267, -779, 3595, 688, 6892, 9274, 30203, 442038],
    ![400566317, -31378716, 1666003, -169668, 10804, -1602, 0, -3553, 1411, -2906, 790, -5023, -3610, -14682, -49526, -562135],
    ![473128912, -17629680, 1506036, -37553, 3587, 1913, 3553, 0, 1795, 138, 2558, 1621, 4888, 12346, 66449, 655473],
    ![384539170, -11349158, 613304, -64165, -6746, -1267, -1411, -1795, 0, -636, 44, -2393, -4761, -12823, -60201, -710784],
    ![247278151, -2475178, 278991, -17358, -7501, 779, 2906, -138, 636, 0, 2058, 3198, 5144, 9019, 54464, 547391],
    ![142722047, -194842, 86707, 4158, -2053, -3595, -790, -2558, -44, -2058, 0, -2970, -3251, -14444, -62780, -479719],
    ![102339610, -2272691, 256802, 19538, 705, -688, 5023, -1621, 2393, -3198, 2970, 0, 7698, 1927, 61038, 1423152],
    ![124297904, -3035208, 13077, 29924, 7051, -6892, 3610, -4888, 4761, -5144, 3251, -7698, 0, -21182, -220561, -3539619],
    ![204837821, -2783752, 159341, 56607, 34680, -9274, 14682, -12346, 12823, -9019, 14444, -1927, 21182, 0, 110487, 9480691],
    ![417290860, -5658443, 1656408, -697152, 158324, -30203, 49526, -66449, 60201, -54464, 62780, -61038, 220561, -110487, 0, -27677512],
    ![1259505087, -43636548, 8501953, -5027995, 1436951, -442038, 562135, -655473, 710784, -547391, 479719, -1423152, 3539619, -9480691, 27677512, 0]]
  exact ⟨100000000000000,L,by decide,by decide,by decide⟩

/-- Block contraction estimates about a coordinate determinant. No maximizing
hypothesis enters here. The two-sided outer block uses at least four
substitutions because the single substitutions vanish. -/
def H1 : Prop :=
  ∀ (d k : ℕ), 16 ≤ k → k+k ≤ d →
  ∀ (Φ : (Fin (k+k) → Fin d) → ℂ), Antisymmetric Φ → ∑ f, ‖Φ f‖^2=1 →
  ∀ e : Fin (k+k) → Fin d, 0 < ‖Φ e‖ → Function.Injective e →
    let h := fun f : Fin (k+k) → Fin d => (univ.filter fun i => f i ∉ univ.image e).card
    (∀ f, h f=1 → Φ f=0) →
    let g := ((k+k).factorial : ℝ)*‖Φ e‖^2
    let C := ((k+k).choose k : ℝ)
    let T := fun f => if 4 ≤ h f then Φ f else 0
    let u := ∑ f, ‖T f‖^2
    let A := fun (v : ℝ) f => if h f=0 then ((v/Real.sqrt g : ℝ):ℂ)*Φ f else Φ f
    Antisymmetric T ∧ u ≤ 1-g ∧
    ∃ r b R z a c : ℝ, 0 ≤ r ∧ 4*r ≤ 1-g-3*u/4 ∧
      0 ≤ z ∧ b^2 ≤ r*z ∧ z ≤ a*c ∧ c^2 ≤ C*purity T ∧ 2*a^2+4*z+c^2 ≤ R ∧
      ∀ v : ℝ, Antisymmetric (A v) ∧ (∑ f, ‖A v f‖^2) = 1-g+v^2 ∧
        C*purity (A v) = v^4+4*r*v^2+4*b*v+R

/-- The remaining delocalized optimizer problem. Every coefficient of
every co-maximizer has squared determinant amplitude below one sixteenth. -/
def H2 : Prop :=
  ∀ (d k : ℕ), 16 ≤ k → k+k ≤ d →
  ∀ (Φ : (Fin (k+k) → Fin d) → ℂ), Antisymmetric Φ → ∑ f, ‖Φ f‖^2=1 →
    (∀ Ω : (Fin (k+k) → Fin d) → ℂ, Antisymmetric Ω → ∑ f, ‖Ω f‖^2=1 →
        purity Ω ≤ purity Φ) →
    (∀ Ω : (Fin (k+k) → Fin d) → ℂ, Antisymmetric Ω → ∑ f, ‖Ω f‖^2=1 →
        purity Ω=purity Φ → ∀ f, 16 * (((k+k).factorial : ℝ)*‖Ω f‖^2) < 1) →
    purity Φ ≤ 1 / ((k+k).choose k : ℝ)

set_option maxHeartbeats 1800000 in
lemma diffuse_of_violation (h₁ : H1)
    {d k : ℕ} (hk : 16 ≤ k) (hd : k+k ≤ d)
    (Φ : (Fin (k+k) → Fin d) → ℂ) (ha : Antisymmetric Φ) (hn : ∑ f, ‖Φ f‖^2=1)
    (hmax : ∀ Ω : (Fin (k+k) → Fin d) → ℂ, Antisymmetric Ω → ∑ f, ‖Ω f‖^2=1 →
        purity Ω ≤ purity Φ)
    (e : Fin (k+k) → Fin d) (he : 0 < ‖Φ e‖)
    (hcoord : ∀ Ω : (Fin (k+k) → Fin d) → ℂ, Antisymmetric Ω → ∑ f, ‖Ω f‖^2=1 →
        purity Ω=purity Φ → ∀ f, ‖Ω f‖ ≤ ‖Φ e‖)
    (hbad : 1 / ((k+k).choose k : ℝ) < purity Φ) :
    16 * (((k+k).factorial : ℝ)*‖Φ e‖^2) < 1 := by
  by_contra! hg
  obtain ⟨hinj,hzero⟩ := normal_coordinates Φ ha hn e he hcoord
  let g := ((k+k).factorial : ℝ)*‖Φ e‖^2
  let C := ((k+k).choose k : ℝ)
  let F := C*purity Φ
  let t := Real.sqrt g
  let h := fun f : Fin (k+k) → Fin d => (univ.filter fun i => f i ∉ univ.image e).card
  let T := fun f => if 4 ≤ h f then Φ f else 0
  let u := ∑ f, ‖T f‖^2
  let A := fun (v : ℝ) f => if h f=0 then ((v/t : ℝ):ℂ)*Φ f else Φ f
  change 1 ≤ 16*g at hg
  have hg0 : 0 < g := by linarith
  have ht : t^2=g := Real.sq_sqrt hg0.le
  have ht0 : t ≠ 0 := (Real.sqrt_pos.mpr hg0).ne'
  have hAt : A t = Φ := by funext f; simp only [A,div_self ht0,Complex.ofReal_one,one_mul,ite_self]
  have hC : 0 < C := by
    dsimp [C]
    exact_mod_cast Nat.choose_pos (by omega : k ≤ k+k)
  have hF : 1 < F := by
    change 1/C < purity Φ at hbad
    exact ((div_lt_iff₀ hC).mp hbad).trans_eq (mul_comm _ _)
  obtain ⟨hT,hus,r,b,R,z,a,c,hr,hq,hz,hb,hac,hy,hR,hray⟩ :=
    h₁ d k hk hd Φ ha hn e he hinj hzero
  change ∀ v : ℝ, Antisymmetric (A v) ∧ (∑ f, ‖A v f‖^2) = 1-g+v^2 ∧
      C*purity (A v) = v^4+4*r*v^2+4*b*v+R at hray
  have hbound := homogeneous_max Φ hmax
  have hpoly (v : ℝ) : v^4+4*r*v^2+4*b*v+R ≤ F*(1-g+v^2)^2 := by
    obtain ⟨hav,hnv,hpv⟩ := hray v
    rw [←hpv,←hnv]
    exact (mul_le_mul_of_nonneg_left (hbound _ hav) hC.le).trans_eq
      (mul_assoc _ _ _).symm
  have heval := (hray t).2.2
  rw [hAt] at heval
  change F = t^4+4*r*t^2+4*b*t+R at heval
  have hequal : t^4+4*r*t^2+4*b*t+R=F*(1-g+t^2)^2 := by
    rw [←heval,ht];ring
  have hder := ray_stationary hpoly hequal
  rw [ht,sub_add_cancel,mul_one] at hder
  have hres : R=F*(1-4*g)+3*g^2+4*g*r := by
    rw [hder,show t^4=(t^2)^2 by ring,ht] at heval
    rw [←ht] at heval ⊢
    linarith only [heval]
  have hcap : c^2 ≤ F*u^2 := by
    apply hy.trans
    exact (mul_le_mul_of_nonneg_left (hbound T hT) hC.le).trans_eq
      (mul_assoc _ _ _).symm
  have hu : 0 ≤ u := sum_nonneg fun f _ => sq_nonneg _
  exact no_large_corner hF rfl ht hg hu hus hr hq hz hder hb hac hcap hres hR

lemma from_diffuse (h₁ : H1) (h₂ : H2)
    {d k : ℕ} (hk : 16 ≤ k) (hd : k+k ≤ d)
    (Ψ : (Fin (k+k) → Fin d) → ℂ) (ha : Antisymmetric Ψ) (hn : ∑ f, ‖Ψ f‖^2=1) :
    purity Ψ ≤ 1 / ((k+k).choose k : ℝ) := by
  obtain ⟨Φ,hΦ,hnΦ,hm,e,he,hu⟩ := find_optimizer Ψ ha hn
  apply (hm Ψ ha hn).trans
  by_contra! hbad
  have hsmall := diffuse_of_violation h₁ hk hd Φ hΦ hnΦ hm e he hu hbad
  apply hbad.not_ge
  refine h₂ d k hk hd Φ hΦ hnΦ hm ?_
  intro Ω haΩ hnΩ heq f
  apply lt_of_le_of_lt _ hsmall
  have hle := hu Ω haΩ hnΩ heq f
  gcongr

theorem main : H1 → H2 → OMA.R_fermionic_k_body_purity_slater_maximal_R1.H2 := by
  intro h₁ h₂ d k hk hl _ hd Ψ ha hn
  by_cases hk16 : 16 ≤ k
  · exact from_diffuse h₁ h₂ hk16 hd Ψ ha hn
  have h15 : k=15 := by omega
  subst k
  let C : ℝ := (Nat.choose (15+15) 15:ℝ)
  let P : ℝ := C^2 * purity Ψ
  have hC : 0 < C := by
    dsimp [C]
    exact_mod_cast Nat.choose_pos (by omega : 15 ≤ 15+15)
  obtain ⟨u,hu,hs,hP,hQ⟩ := FermionH1.H1_proof d 15 15 (by decide) le_rfl hd Ψ ha hn
  obtain ⟨D,L,hD,hsk,hR⟩ := arithmetic_15
  have hPC : P ≤ C := AquilaGeneral.middle_cut_bound (k:=15) (a:=15)
    D L hD hsk hR u hu hs C P hC hP hQ
  change purity Ψ ≤ 1/C
  apply (le_div_iff₀ hC).mpr
  apply le_of_mul_le_mul_left _ hC
  change C^2*purity Ψ ≤ C at hPC
  linarith only [hPC]

end OMA.R_fermionic_k_body_purity_slater_maximal_R1_H2_R2
