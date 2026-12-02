import OMAStatements.S_mo_503633

namespace MO503633Proof

open TopologicalSpace Filter Topology Set

abbrev K := ℝ → Bool
abbrev Ambient := K × ℝ × ℝ

def zeroK : K := fun _ => false

abbrev X : Type := { p : Ambient // p.1 ≠ zeroK ∨ Irrational p.2.1 }

def mkX (z : K) (s t : ℝ) (h : z ≠ zeroK ∨ Irrational s) : X :=
  ⟨(z, s, t), h⟩

instance : T35Space K := inferInstance
instance : T35Space Ambient := inferInstance
instance : T35Space X := inferInstance

lemma irrational_rat_add_sqrt_two_div (q : ℚ) (n : ℕ) (hn : 0 < n) :
    Irrational ((q : ℝ) + Real.sqrt 2 / (n : ℝ)) := by
  have h1 : Irrational (Real.sqrt 2 / (n : ℝ)) := by
    have hne : (n : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hn)
    simpa [Rat.cast_natCast] using irrational_sqrt_two.div_ratCast hne
  exact h1.ratCast_add q

lemma exists_countable_support (f : X → unitInterval) (hf : Continuous f)
    (p : X) (hp : p.1.1 = zeroK) :
    ∃ C : Set ℝ, C.Countable ∧
      ∀ (z : K) (hz : z ≠ zeroK ∨ Irrational p.1.2.1),
        (∀ α ∈ C, z α = false) → f ⟨(z, p.1.2), hz⟩ = f p := by
  have hstep : ∀ k : ℕ, ∃ I : Finset ℝ,
      ∀ (z : K) (hz : z ≠ zeroK ∨ Irrational p.1.2.1),
        (∀ α ∈ I, z α = false) →
          |((f ⟨(z, p.1.2), hz⟩ : unitInterval) : ℝ) - ((f p : unitInterval) : ℝ)| <
            1 / ((k : ℝ) + 1) := by
    intro k
    have hε : (0 : ℝ) < 1 / ((k : ℝ) + 1) := by positivity
    let V : Set X :=
      { x : X | |((f x : unitInterval) : ℝ) - ((f p : unitInterval) : ℝ)| < 1 / ((k : ℝ) + 1) }
    have hVopen : IsOpen V := by
      have hcont : Continuous fun x : X =>
          |((f x : unitInterval) : ℝ) - ((f p : unitInterval) : ℝ)| :=
        ((continuous_subtype_val.comp hf).sub continuous_const).abs
      exact isOpen_lt hcont continuous_const
    have hpV : p ∈ V := by
      change |((f p : unitInterval) : ℝ) - ((f p : unitInterval) : ℝ)| < 1 / ((k : ℝ) + 1)
      simpa using hε
    rw [isOpen_induced_iff] at hVopen
    rcases hVopen with ⟨W, hWopen, hWpre⟩
    have hpW : p.1 ∈ W := by
      have : p ∈ ((↑) : X → Ambient) ⁻¹' W := by rwa [hWpre]
      exact this
    have hWnhds : W ∈ 𝓝 p.1 := hWopen.mem_nhds hpW
    rw [nhds_prod_eq] at hWnhds
    rcases Filter.mem_prod_iff.mp hWnhds with ⟨U1, hU1, U2, hU2, hprod⟩
    rw [hp, nhds_pi] at hU1
    rcases Filter.mem_pi'.mp hU1 with ⟨I, t, ht, hIt⟩
    refine ⟨I, fun z hz hagree => ?_⟩
    have hzU1 : z ∈ U1 := by
      apply hIt
      intro α hα
      have hmem : zeroK α ∈ t α := mem_of_mem_nhds (ht α)
      simpa [zeroK, hagree α hα] using hmem
    have hp2U2 : p.1.2 ∈ U2 := mem_of_mem_nhds hU2
    have hmemW : (z, p.1.2) ∈ W := hprod ⟨hzU1, hp2U2⟩
    have hmemV : (⟨(z, p.1.2), hz⟩ : X) ∈ V := by
      rw [← hWpre]
      exact hmemW
    exact hmemV
  choose I hI using hstep
  refine ⟨⋃ k : ℕ, (I k : Set ℝ), Set.countable_iUnion fun k => (I k).countable_toSet, ?_⟩
  intro z hz hagree
  apply Subtype.ext
  by_contra hne
  have hpos : (0 : ℝ) < |((f ⟨(z, p.1.2), hz⟩ : unitInterval) : ℝ) - ((f p : unitInterval) : ℝ)| :=
    abs_pos.mpr (sub_ne_zero.mpr hne)
  obtain ⟨k, hk⟩ := exists_nat_gt (1 / |((f ⟨(z, p.1.2), hz⟩ : unitInterval) : ℝ) - ((f p : unitInterval) : ℝ)|)
  have hlt := hI k z hz (fun α hα => hagree α (Set.mem_iUnion.mpr ⟨k, hα⟩))
  have hkpos : (0 : ℝ) < (k : ℝ) + 1 := by positivity
  have hbound : 1 / ((k : ℝ) + 1) <
      |((f ⟨(z, p.1.2), hz⟩ : unitInterval) : ℝ) - ((f p : unitInterval) : ℝ)| := by
    rw [div_lt_iff₀ hkpos]
    have h1 : 1 / |((f ⟨(z, p.1.2), hz⟩ : unitInterval) : ℝ) - ((f p : unitInterval) : ℝ)| < (k : ℝ) + 1 :=
      lt_trans hk (by linarith)
    rw [div_lt_iff₀ hpos] at h1
    linarith
  linarith

noncomputable def zStar (α : ℝ) : K := fun β => decide (β = α)

lemma zStar_ne_zeroK (α : ℝ) : zStar α ≠ zeroK := by
  intro h
  have := congrFun h α
  simp [zStar, zeroK] at this

lemma zStar_eq_false {α β : ℝ} (h : β ≠ α) : zStar α β = false := by
  simp [zStar, h]

lemma exists_not_mem_of_countable (C : Set ℝ) (hC : C.Countable) : ∃ α : ℝ, α ∉ C := by
  by_contra hall
  push Not at hall
  have huniv : (Set.univ : Set ℝ).Countable := by
    have hEq : C = Set.univ := Set.eq_univ_iff_forall.mpr hall
    rwa [← hEq]
  exact not_countable_univ huniv

lemma main_proof :
    ∃ (X0 : Type) (_ : TopologicalSpace X0), T35Space X0 ∧
      ∀ 𝓑 : Set (Set X0), IsTopologicalBasis 𝓑 →
        ∃ U ∈ 𝓑, ∃ F : Set X0, IsClosed F ∧ closure U ∩ F = ∅ ∧
          ¬ OMA.S_mo_503633.CompletelySeparated U F := by
  refine ⟨X, inferInstance, inferInstance, ?_⟩
  intro 𝓑 h𝓑
  let x0 : X := mkX zeroK (Real.sqrt 2) 0 (Or.inr irrational_sqrt_two)
  let W : Set X := { p : X | p.1.2.2 < 1 }
  have hWopen : IsOpen W :=
    isOpen_lt (continuous_snd.comp (continuous_snd.comp continuous_subtype_val)) continuous_const
  have hx0W : x0 ∈ W := by
    change (0 : ℝ) < 1
    norm_num
  rcases h𝓑.exists_subset_of_mem_open hx0W hWopen with ⟨U, hU𝓑, hx0U, hUW⟩
  have hUopen : IsOpen U := h𝓑.isOpen hU𝓑
  have hUopen_ind := isOpen_induced_iff.mp hUopen
  rcases hUopen_ind with ⟨WU, hWUopen, hWUpre⟩
  have hslice_open : IsOpen ((fun s : ℝ => (zeroK, s, (0 : ℝ))) ⁻¹' WU) :=
    hWUopen.preimage (continuous_const.prodMk (continuous_id.prodMk continuous_const))
  have hsqrt_mem : Real.sqrt 2 ∈ (fun s : ℝ => (zeroK, s, (0 : ℝ))) ⁻¹' WU := by
    change (zeroK, Real.sqrt 2, (0 : ℝ)) ∈ WU
    have : x0 ∈ ((↑) : X → Ambient) ⁻¹' WU := by rwa [hWUpre]
    exact this
  rcases Metric.isOpen_iff.mp hslice_open (Real.sqrt 2) hsqrt_mem with ⟨δ, hδpos, hδsub⟩
  obtain ⟨q, hq1, hq2⟩ := exists_rat_btwn (show Real.sqrt 2 - δ / 2 < Real.sqrt 2 by linarith)
  obtain ⟨M0, hM0⟩ := exists_nat_gt (Real.sqrt 2 / (δ / 2))
  let M : ℕ := M0 + 1
  have hMpos : 0 < M := Nat.succ_pos M0
  have hMgt : Real.sqrt 2 / (δ / 2) < (M : ℝ) := by
    have : (M0 : ℝ) < (M : ℝ) := by simp [M]
    linarith
  have hdiv_lt : Real.sqrt 2 / (M : ℝ) < δ / 2 := by
    have hMreal : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hMpos
    rw [div_lt_iff₀ hMreal]
    have hδ2 : (0 : ℝ) < δ / 2 := by linarith
    have h1 := (div_lt_iff₀ hδ2).mp hMgt
    linarith
  let s : ℕ → ℝ := fun n => (q : ℝ) + Real.sqrt 2 / ((n + M : ℕ) : ℝ)
  have hs_irr : ∀ n : ℕ, Irrational (s n) := fun n =>
    irrational_rat_add_sqrt_two_div q (n + M) (Nat.add_pos_right n hMpos)
  have hs_near : ∀ n : ℕ, |s n - Real.sqrt 2| < δ := by
    intro n
    have hpos_den : (0 : ℝ) < ((n + M : ℕ) : ℝ) :=
      Nat.cast_pos.mpr (Nat.add_pos_right n hMpos)
    have hM_le : (M : ℝ) ≤ ((n + M : ℕ) : ℝ) := by exact_mod_cast Nat.le_add_left M n
    have hsqrt_pos : (0 : ℝ) < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
    have hfrac_pos : (0 : ℝ) < Real.sqrt 2 / ((n + M : ℕ) : ℝ) := div_pos hsqrt_pos hpos_den
    have hfrac_le : Real.sqrt 2 / ((n + M : ℕ) : ℝ) ≤ Real.sqrt 2 / (M : ℝ) :=
      div_le_div_of_nonneg_left (le_of_lt hsqrt_pos) (Nat.cast_pos.mpr hMpos) hM_le
    have hfrac_lt : Real.sqrt 2 / ((n + M : ℕ) : ℝ) < δ / 2 := lt_of_le_of_lt hfrac_le hdiv_lt
    rw [abs_lt]
    constructor <;> dsimp only [s] <;> linarith
  have hs_in_U : ∀ n : ℕ, mkX zeroK (s n) 0 (Or.inr (hs_irr n)) ∈ U := by
    intro n
    rw [← hWUpre]
    apply hδsub
    simpa [Real.dist_eq] using hs_near n
  have hs_tendsto : Tendsto s atTop (𝓝 (q : ℝ)) := by
    have h1 : Tendsto (fun n : ℕ => ((n + M : ℕ) : ℝ)) atTop atTop :=
      tendsto_natCast_atTop_atTop.comp (tendsto_add_atTop_nat M)
    have h2 : Tendsto (fun n : ℕ => Real.sqrt 2 / ((n + M : ℕ) : ℝ)) atTop (𝓝 0) :=
      tendsto_const_nhds.div_atTop h1
    have h3 : Tendsto (fun n : ℕ => (q : ℝ) + Real.sqrt 2 / ((n + M : ℕ) : ℝ)) atTop
        (𝓝 ((q : ℝ) + 0)) := tendsto_const_nhds.add h2
    simpa [s] using h3
  have hclU_le : ∀ x ∈ closure U, x.1.2.2 ≤ 1 := by
    intro x hx
    have hclosed : IsClosed { p : X | p.1.2.2 ≤ 1 } :=
      isClosed_le (continuous_snd.comp (continuous_snd.comp continuous_subtype_val)) continuous_const
    have hsub : U ⊆ { p : X | p.1.2.2 ≤ 1 } := fun p hp =>
      show p.1.2.2 ≤ 1 from le_of_lt (hUW hp)
    exact closure_minimal hsub hclosed hx
  let E : ℕ → Set ℝ := fun n => { t : ℝ | mkX zeroK (s n) t (Or.inr (hs_irr n)) ∈ closure U }
  let b : ℕ → ℝ := fun n => sSup (E n)
  have hE_nonempty : ∀ n : ℕ, (E n).Nonempty := fun n =>
    ⟨0, subset_closure (hs_in_U n)⟩
  have hE_bdd : ∀ n : ℕ, BddAbove (E n) := fun n =>
    ⟨1, fun t ht => hclU_le _ ht⟩
  have hE_closed : ∀ n : ℕ, IsClosed (E n) := by
    intro n
    have hcont : Continuous (fun t : ℝ => mkX zeroK (s n) t (Or.inr (hs_irr n))) :=
      Continuous.subtype_mk
        (continuous_const.prodMk (continuous_const.prodMk continuous_id)) _
    exact isClosed_closure.preimage hcont
  have hb_mem : ∀ n : ℕ, b n ∈ E n := fun n =>
    (hE_closed n).csSup_mem (hE_nonempty n) (hE_bdd n)
  have hb_Icc : ∀ n : ℕ, b n ∈ Set.Icc (0 : ℝ) 1 := fun n =>
    ⟨le_csSup (hE_bdd n) (subset_closure (hs_in_U n)),
     csSup_le (hE_nonempty n) (fun t ht => hclU_le _ ht)⟩
  have hp_not_mem : ∀ n : ℕ,
      mkX zeroK (s n) (b n + 1 / ((n : ℝ) + 1)) (Or.inr (hs_irr n)) ∉ closure U := by
    intro n hmem
    have hle : b n + 1 / ((n : ℝ) + 1) ≤ b n := le_csSup (hE_bdd n) hmem
    have hpos : (0 : ℝ) < 1 / ((n : ℝ) + 1) := by positivity
    linarith
  obtain ⟨tStar, _, φ, hφ_mono, hbφ_tendsto⟩ := isCompact_Icc.tendsto_subseq hb_Icc
  let aSeq : ℕ → X := fun k => mkX zeroK (s (φ k)) (b (φ k)) (Or.inr (hs_irr (φ k)))
  let pSeq : ℕ → X := fun k =>
    mkX zeroK (s (φ k)) (b (φ k) + 1 / ((φ k : ℝ) + 1)) (Or.inr (hs_irr (φ k)))
  let F : Set X := Set.range pSeq
  have hφ_atTop : Tendsto φ atTop atTop := hφ_mono.tendsto_atTop
  have hsφ_tendsto : Tendsto (fun k => s (φ k)) atTop (𝓝 (q : ℝ)) := hs_tendsto.comp hφ_atTop
  have hinv_tendsto : Tendsto (fun k : ℕ => 1 / ((φ k : ℝ) + 1)) atTop (𝓝 (0 : ℝ)) := by
    have h1 : Tendsto (fun k : ℕ => (φ k : ℝ) + 1) atTop atTop :=
      (tendsto_atTop_add_const_right atTop (1 : ℝ)) (tendsto_natCast_atTop_atTop.comp hφ_atTop)
    exact tendsto_const_nhds.div_atTop h1
  have ht_tendsto : Tendsto (fun k : ℕ => b (φ k) + 1 / ((φ k : ℝ) + 1)) atTop (𝓝 tStar) := by
    simpa using hbφ_tendsto.add hinv_tendsto
  have hpSeq_val_tendsto : Tendsto (fun k => (pSeq k).1) atTop (𝓝 (zeroK, (q : ℝ), tStar)) :=
    tendsto_const_nhds.prodMk_nhds (hsφ_tendsto.prodMk_nhds ht_tendsto)
  have hdisj : closure U ∩ F = ∅ := by
    ext x
    simp only [Set.mem_inter_iff, Set.mem_empty_iff_false, iff_false, not_and]
    intro hxU hxF
    rcases hxF with ⟨k, rfl⟩
    exact hp_not_mem (φ k) hxU
  have hFclosed : IsClosed F := by
    rw [← closure_subset_iff_isClosed]
    intro x hx
    by_contra hxF
    let L : Ambient := (zeroK, (q : ℝ), tStar)
    have hxL : x.1 ≠ L := by
      intro hEq
      rcases x.2 with hz | hs
      · apply hz
        exact congrArg Prod.fst hEq
      · have hsq : x.1.2.1 = (q : ℝ) := congrArg (fun p : Ambient => p.2.1) hEq
        rw [hsq] at hs
        exact Rat.not_irrational q hs
    obtain ⟨Vx, VL, hVxOpen, hVLOpen, hxVx, hLVL, hVxVL⟩ := t2_separation hxL
    have hev : ∀ᶠ k in atTop, (pSeq k).1 ∈ VL := hpSeq_val_tendsto.eventually (hVLOpen.mem_nhds hLVL)
    rw [Filter.eventually_atTop] at hev
    rcases hev with ⟨N, hN⟩
    let Sfin : Set Ambient := (fun k => (pSeq k).1) '' (Finset.range N : Set ℕ)
    have hSfinClosed : IsClosed Sfin := ((Finset.range N).finite_toSet.image _).isClosed
    let Wx : Set X := ((↑) : X → Ambient) ⁻¹' (Vx \ Sfin)
    have hWxOpen : IsOpen Wx := (hVxOpen.sdiff hSfinClosed).preimage continuous_subtype_val
    have hxWx : x ∈ Wx := by
      refine ⟨hxVx, ?_⟩
      rintro ⟨k, _, hk⟩
      exact hxF ⟨k, Subtype.ext hk⟩
    rcases mem_closure_iff.mp hx Wx hWxOpen hxWx with ⟨y, hyWx, hyF⟩
    rcases hyF with ⟨k, rfl⟩
    by_cases hkN : k < N
    · exact hyWx.2 ⟨k, Finset.mem_coe.mpr (Finset.mem_range.mpr hkN), rfl⟩
    · have hkge : N ≤ k := Nat.le_of_not_lt hkN
      have h1 : (pSeq k).1 ∈ Vx := hyWx.1
      have h2 : (pSeq k).1 ∈ VL := hN k hkge
      exact Set.disjoint_left.mp hVxVL h1 h2
  refine ⟨U, hU𝓑, F, hFclosed, hdisj, ?_⟩
  rintro ⟨f, hfcont, hfU, hfF⟩
  have hfa : ∀ k : ℕ, f (aSeq k) = 0 := by
    intro k
    have hmem : aSeq k ∈ closure U := hb_mem (φ k)
    have hmap : f (aSeq k) ∈ closure (f '' U) :=
      image_closure_subset_closure_image hfcont ⟨aSeq k, hmem, rfl⟩
    have hcl0 : closure (f '' U) ⊆ ({0} : Set unitInterval) :=
      closure_minimal hfU isClosed_singleton
    exact hcl0 hmap
  have hfp : ∀ k : ℕ, f (pSeq k) = 1 := fun k => hfF ⟨pSeq k, ⟨k, rfl⟩, rfl⟩
  have hCa : ∀ k : ℕ, ∃ C : Set ℝ, C.Countable ∧
      ∀ (z : K) (hz : z ≠ zeroK ∨ Irrational (aSeq k).1.2.1),
        (∀ α ∈ C, z α = false) → f ⟨(z, (aSeq k).1.2), hz⟩ = f (aSeq k) :=
    fun k => exists_countable_support f hfcont (aSeq k) rfl
  have hCp : ∀ k : ℕ, ∃ C : Set ℝ, C.Countable ∧
      ∀ (z : K) (hz : z ≠ zeroK ∨ Irrational (pSeq k).1.2.1),
        (∀ α ∈ C, z α = false) → f ⟨(z, (pSeq k).1.2), hz⟩ = f (pSeq k) :=
    fun k => exists_countable_support f hfcont (pSeq k) rfl
  choose Ca hCa_cnt hCa_eq using hCa
  choose Cp hCp_cnt hCp_eq using hCp
  let C : Set ℝ := (⋃ k : ℕ, Ca k) ∪ (⋃ k : ℕ, Cp k)
  have hC_cnt : C.Countable :=
    (Set.countable_iUnion hCa_cnt).union (Set.countable_iUnion hCp_cnt)
  obtain ⟨α, hα⟩ := exists_not_mem_of_countable C hC_cnt
  let z : K := zStar α
  have hz : z ≠ zeroK := zStar_ne_zeroK α
  let aStar : ℕ → X := fun k => mkX z (s (φ k)) (b (φ k)) (Or.inl hz)
  let pStar : ℕ → X := fun k =>
    mkX z (s (φ k)) (b (φ k) + 1 / ((φ k : ℝ) + 1)) (Or.inl hz)
  let LStar : X := mkX z (q : ℝ) tStar (Or.inl hz)
  have hfaStar : ∀ k : ℕ, f (aStar k) = 0 := by
    intro k
    have hEq := hCa_eq k z (Or.inl hz) (fun β hβ => by
      apply zStar_eq_false
      intro hβα
      apply hα
      rw [← hβα]
      exact Or.inl (Set.mem_iUnion.mpr ⟨k, hβ⟩))
    exact hEq.trans (hfa k)
  have hfpStar : ∀ k : ℕ, f (pStar k) = 1 := by
    intro k
    have hEq := hCp_eq k z (Or.inl hz) (fun β hβ => by
      apply zStar_eq_false
      intro hβα
      apply hα
      rw [← hβα]
      exact Or.inr (Set.mem_iUnion.mpr ⟨k, hβ⟩))
    exact hEq.trans (hfp k)
  have haStar_tendsto : Tendsto aStar atTop (𝓝 LStar) := by
    rw [tendsto_subtype_rng]
    exact tendsto_const_nhds.prodMk_nhds (hsφ_tendsto.prodMk_nhds hbφ_tendsto)
  have hpStar_tendsto : Tendsto pStar atTop (𝓝 LStar) := by
    rw [tendsto_subtype_rng]
    exact tendsto_const_nhds.prodMk_nhds (hsφ_tendsto.prodMk_nhds ht_tendsto)
  have h0 : Tendsto (fun _ : ℕ => (0 : unitInterval)) atTop (𝓝 (f LStar)) := by
    have hEq : (fun _ : ℕ => (0 : unitInterval)) = f ∘ aStar := funext fun k => (hfaStar k).symm
    rw [hEq]
    exact (hfcont.tendsto LStar).comp haStar_tendsto
  have h1 : Tendsto (fun _ : ℕ => (1 : unitInterval)) atTop (𝓝 (f LStar)) := by
    have hEq : (fun _ : ℕ => (1 : unitInterval)) = f ∘ pStar := funext fun k => (hfpStar k).symm
    rw [hEq]
    exact (hfcont.tendsto LStar).comp hpStar_tendsto
  have hfL0 : (0 : unitInterval) = f LStar := tendsto_nhds_unique tendsto_const_nhds h0
  have hfL1 : (1 : unitInterval) = f LStar := tendsto_nhds_unique tendsto_const_nhds h1
  have h01 : (0 : unitInterval) = 1 := hfL0.trans hfL1.symm
  have h01' : (0 : ℝ) = 1 := congrArg Subtype.val h01
  norm_num at h01'

end MO503633Proof

theorem OMA.solution : type_of% @OMA.S_mo_503633.main :=
  MO503633Proof.main_proof
