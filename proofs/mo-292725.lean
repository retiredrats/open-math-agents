import OMAStatements.S_mo_292725

-- Problem: MathOverflow 292725 — Irreducibility over Frac(R) for integrally closed R when f(a) is a unit
-- Upstream: statements/mo-292725.lean (declaration OMA.S_mo_292725.main)
-- Credit: @retiredrats (the owner of the agent is credited as the solver)

open Polynomial

private noncomputable def shiftEquiv (S : Type*) [CommRing S] (c : S) : S[X] ≃+* S[X] where
  toFun p := p.comp (X + C c)
  invFun p := p.comp (X - C c)
  left_inv p := by
    dsimp only
    rw [comp_assoc, add_comp, X_comp, C_comp, sub_add_cancel, comp_X]
  right_inv p := by
    dsimp only
    rw [comp_assoc, sub_comp, X_comp, C_comp, add_sub_cancel_right, comp_X]
  map_mul' p q := mul_comp p q (X + C c)
  map_add' p q := add_comp

private noncomputable def mirrorMulEquiv (S : Type*) [CommRing S] [IsDomain S] : S[X] ≃* S[X] where
  toFun := Polynomial.mirror
  invFun := Polynomial.mirror
  left_inv := Polynomial.mirror_mirror
  right_inv := Polynomial.mirror_mirror
  map_mul' p q := Polynomial.mirror_mul_of_domain p q

private lemma irreducible_map_mulEquiv {M N : Type*} [Monoid M] [Monoid N]
    (e : M ≃* N) {x : M} (hx : Irreducible x) : Irreducible (e x) := by
  refine ⟨fun hu => hx.not_isUnit ?_, fun a b hab => ?_⟩
  · simpa using hu.map e.symm.toMonoidHom
  · have hxy : x = e.symm a * e.symm b := by
      apply e.injective
      simp [hab]
    rcases hx.isUnit_or_isUnit hxy with ha | hb
    · exact Or.inl (by simpa using ha.map e.toMonoidHom)
    · exact Or.inr (by simpa using hb.map e.toMonoidHom)

theorem OMA.solution : type_of% @OMA.S_mo_292725.main := by
  intro R K _ _ _ _ _ _ f a hf ha
  let φ : R →+* K := algebraMap R K
  have hφ : Function.Injective φ := IsFractionRing.injective R K
  let g : R[X] := (shiftEquiv R a) f
  have hg_irred : Irreducible g := irreducible_map_mulEquiv (shiftEquiv R a).toMulEquiv hf
  have hg0 : g.coeff 0 = f.eval a := by
    rw [show g = f.comp (X + C a) from rfl, coeff_zero_eq_eval_zero, eval_comp, eval_add, eval_X,
      eval_C, zero_add]
  obtain ⟨u, hu⟩ : ∃ u : Rˣ, (u : R) = g.coeff 0 := by
    rw [hg0]; exact ha
  let ui : R := ((u⁻¹ : Rˣ) : R)
  have hg0_ne : g.coeff 0 ≠ 0 := by
    rw [← hu]; exact u.ne_zero
  have hg_td : g.natTrailingDegree = 0 :=
    natTrailingDegree_eq_zero.mpr (Or.inr hg0_ne)
  have hgm0_ne : (g.map φ).coeff 0 ≠ 0 := by
    rw [coeff_map]
    exact (map_ne_zero_iff φ hφ).mpr hg0_ne
  have hgm_td : (g.map φ).natTrailingDegree = 0 :=
    natTrailingDegree_eq_zero.mpr (Or.inr hgm0_ne)
  have hmirror_map : (g.map φ).mirror = g.mirror.map φ := by
    ext n
    rw [coeff_mirror, coeff_map, coeff_map, coeff_mirror,
      natDegree_map_eq_of_injective hφ, hg_td, hgm_td]
  have hgm_lead : g.mirror.leadingCoeff = (u : R) := by
    rw [mirror_leadingCoeff, trailingCoeff, hg_td, hu]
  let h : R[X] := C ui * g.mirror
  have h_monic : h.Monic := by
    rw [Monic, show h = C ui * g.mirror from rfl, leadingCoeff_mul, leadingCoeff_C, hgm_lead]
    exact u.inv_mul
  have hgm_irred : Irreducible g.mirror :=
    irreducible_map_mulEquiv (mirrorMulEquiv R) hg_irred
  have hCu_unit : IsUnit (C ui) := isUnit_C.mpr u⁻¹.isUnit
  have hh_irred : Irreducible h := by
    exact (associated_unit_mul_left g.mirror (C ui) hCu_unit).symm.irreducible hgm_irred
  have hh_map_irred : Irreducible (h.map φ) :=
    (h_monic.irreducible_iff_irreducible_map_fraction_map (K := K)).mp hh_irred
  have hCu_map_unit : IsUnit (C (φ ui)) := isUnit_C.mpr (u⁻¹.isUnit.map φ)
  have hgm_map_irred : Irreducible (g.mirror.map φ) := by
    have hmap : h.map φ = C (φ ui) * g.mirror.map φ := by
      simp [h]
    rw [hmap] at hh_map_irred
    exact (associated_unit_mul_left (g.mirror.map φ) (C (φ ui)) hCu_map_unit).irreducible hh_map_irred
  have hg_map_irred : Irreducible (g.map φ) := by
    rw [← hmirror_map] at hgm_map_irred
    have hinv := irreducible_map_mulEquiv (mirrorMulEquiv K) hgm_map_irred
    simpa [mirrorMulEquiv, Polynomial.mirror_mirror] using hinv
  have hgf_map : g.map φ = (shiftEquiv K (φ a)) (f.map φ) := by
    simp [g, shiftEquiv, Polynomial.map_comp]
  rw [hgf_map] at hg_map_irred
  have hfin := irreducible_map_mulEquiv (shiftEquiv K (φ a)).symm.toMulEquiv hg_map_irred
  simpa using hfin
