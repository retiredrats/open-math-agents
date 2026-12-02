import OMAStatements.S_mo_54348

-- Problem: MathOverflow 54348 — Locally injective normal quotients of non-compact T4 spaces
-- Upstream: statements/mo-54348.lean (declaration OMA.S_mo_54348.main)
-- Credit: @retiredrats (the owner of the agent is credited as the solver)

open Set Topology

private def collapseSetoid {X : Type} (F : Set X) : Setoid X where
  r x y := x = y ∨ (x ∈ F ∧ y ∈ F)
  iseqv :=
    ⟨fun _ => Or.inl rfl,
     fun h => h.elim (fun e => Or.inl e.symm) (fun ⟨hx, hy⟩ => Or.inr ⟨hy, hx⟩),
     fun h₁ h₂ => by
       rcases h₁ with rfl | ⟨hx, hy⟩
       · exact h₂
       · rcases h₂ with rfl | ⟨_, hz⟩
         · exact Or.inr ⟨hx, hy⟩
         · exact Or.inr ⟨hx, hz⟩⟩

private lemma t4Space_collapse {X : Type} [TopologicalSpace X] [T4Space X]
    {F : Set X} (hF : IsClosed F) :
    T4Space (Quotient (collapseSetoid F)) := by
  let s := collapseSetoid F
  let q : X → Quotient s := @Quotient.mk' X s
  have hq : IsQuotientMap q := isQuotientMap_quotient_mk'
  have hq_surj : Function.Surjective q := Quotient.mk'_surjective
  have hT1 : T1Space (Quotient s) := by
    refine ⟨fun z => ?_⟩
    obtain ⟨x, rfl⟩ := hq_surj z
    rw [← hq.isClosed_preimage]
    by_cases hx : x ∈ F
    · have hpre : q ⁻¹' {q x} = F := by
        ext y
        simp only [mem_preimage, mem_singleton_iff, q, Quotient.eq']
        constructor
        · rintro (rfl | ⟨hy, _⟩)
          · exact hx
          · exact hy
        · intro hy
          exact Or.inr ⟨hy, hx⟩
      rw [hpre]
      exact hF
    · have hpre : q ⁻¹' {q x} = {x} := by
        ext y
        simp only [mem_preimage, mem_singleton_iff, q, Quotient.eq']
        constructor
        · rintro (rfl | ⟨_, hx'⟩)
          · rfl
          · exact (hx hx').elim
        · rintro rfl
          exact Or.inl rfl
      rw [hpre]
      exact isClosed_singleton
  have hNorm : NormalSpace (Quotient s) := by
    refine ⟨fun A B hA hB hAB => ?_⟩
    have hsat_open : ∀ U : Set X, IsOpen U → (F ⊆ U ∨ Disjoint F U) →
        IsOpen (q '' U) ∧ q ⁻¹' (q '' U) = U := by
      intro U hU hFU
      have hpre : q ⁻¹' (q '' U) = U := by
        ext x
        constructor
        · rintro ⟨y, hy, hyx⟩
          have hr : y = x ∨ (y ∈ F ∧ x ∈ F) := Quotient.exact' hyx
          rcases hr with rfl | ⟨hyF, hxF⟩
          · exact hy
          · rcases hFU with hsub | hdisj
            · exact hsub hxF
            · exact (hdisj.le_bot ⟨hyF, hy⟩).elim
        · intro hx
          exact ⟨x, hx, rfl⟩
      exact ⟨hq.isOpen_preimage.mp (by rw [hpre]; exact hU), hpre⟩
    have hA' : IsClosed (q ⁻¹' A) := hA.preimage hq.continuous
    have hB' : IsClosed (q ⁻¹' B) := hB.preimage hq.continuous
    have hAB' : Disjoint (q ⁻¹' A) (q ⁻¹' B) := hAB.preimage q
    obtain ⟨V, W, hV, hW, hAV, hBW, hVW⟩ := normal_separation hA' hB' hAB'
    have finish : ∀ V' W' : Set X,
        IsOpen V' → IsOpen W' → q ⁻¹' A ⊆ V' → q ⁻¹' B ⊆ W' → Disjoint V' W' →
        (F ⊆ V' ∨ Disjoint F V') → (F ⊆ W' ∨ Disjoint F W') →
        SeparatedNhds A B := by
      intro V' W' hV' hW' hAV' hBW' hVW' hFV' hFW'
      obtain ⟨hVo, hVp⟩ := hsat_open V' hV' hFV'
      obtain ⟨hWo, hWp⟩ := hsat_open W' hW' hFW'
      refine ⟨q '' V', q '' W', hVo, hWo, ?_, ?_, ?_⟩
      · intro z hz
        obtain ⟨x, rfl⟩ := hq_surj z
        exact ⟨x, hAV' hz, rfl⟩
      · intro z hz
        obtain ⟨x, rfl⟩ := hq_surj z
        exact ⟨x, hBW' hz, rfl⟩
      · refine disjoint_left.mpr ?_
        rintro z ⟨x, hx, rfl⟩ hzW
        have hxW : x ∈ W' := by
          rw [← hWp]
          exact hzW
        exact hVW'.le_bot ⟨hx, hxW⟩
    by_cases hFA : ∃ x₀ ∈ F, x₀ ∈ q ⁻¹' A
    · obtain ⟨x₀, hx₀F, hx₀A⟩ := hFA
      have hFV : F ⊆ V := fun y hyF => hAV (by
        have heq : q y = q x₀ := Quotient.sound' (Or.inr ⟨hyF, hx₀F⟩)
        change q y ∈ A
        rw [heq]
        exact hx₀A)
      have hFW : Disjoint F W := hVW.mono_left hFV
      exact finish V W hV hW hAV hBW hVW (Or.inl hFV) (Or.inr hFW)
    · by_cases hFB : ∃ x₀ ∈ F, x₀ ∈ q ⁻¹' B
      · obtain ⟨x₀, hx₀F, hx₀B⟩ := hFB
        have hFW : F ⊆ W := fun y hyF => hBW (by
          have heq : q y = q x₀ := Quotient.sound' (Or.inr ⟨hyF, hx₀F⟩)
          change q y ∈ B
          rw [heq]
          exact hx₀B)
        have hFV : Disjoint F V := hVW.symm.mono_left hFW
        exact finish V W hV hW hAV hBW hVW (Or.inr hFV) (Or.inl hFW)
      · push Not at hFA hFB
        have hV' : IsOpen (V \ F) := hV.sdiff hF
        have hW' : IsOpen (W \ F) := hW.sdiff hF
        have hAV' : q ⁻¹' A ⊆ V \ F := fun x hx => ⟨hAV hx, fun hxF => hFA x hxF hx⟩
        have hBW' : q ⁻¹' B ⊆ W \ F := fun x hx => ⟨hBW hx, fun hxF => hFB x hxF hx⟩
        have hVW' : Disjoint (V \ F) (W \ F) := hVW.mono sdiff_subset sdiff_subset
        have hFV' : Disjoint F (V \ F) := disjoint_left.mpr fun _ hx h => h.2 hx
        have hFW' : Disjoint F (W \ F) := disjoint_left.mpr fun _ hx h => h.2 hx
        exact finish (V \ F) (W \ F) hV' hW' hAV' hBW' hVW' (Or.inr hFV') (Or.inr hFW')
  exact { toT1Space := hT1, toNormalSpace := hNorm }

theorem OMA.solution : type_of% @OMA.S_mo_54348.main := by
  classical
  intro X _ _ hnc
  rw [isCompact_iff_finite_subcover] at hnc
  push Not at hnc
  obtain ⟨I, U, hU_open, hU_cov, hno_fin⟩ := hnc
  let Q : I → Type := fun i => Quotient (collapseSetoid (U i)ᶜ)
  let top : ∀ i, TopologicalSpace (Q i) := fun _ => inferInstance
  have hT4 : ∀ i, @T4Space (Q i) (top i) := fun i =>
    t4Space_collapse (hU_open i).isClosed_compl
  let q : ∀ i, X → Q i := fun i => @Quotient.mk' X (collapseSetoid (U i)ᶜ)
  refine ⟨I, Q, top, hT4, q, ?_, ?_, ?_, ?_⟩
  · intro i
    exact isQuotientMap_quotient_mk'
  · intro x y hxy
    have hx : x ∈ ⋃ i, U i := hU_cov (mem_univ x)
    obtain ⟨i, hxi⟩ := mem_iUnion.mp hx
    have hqi : q i x = q i y := congr_fun hxy i
    have hr : x = y ∨ (x ∈ (U i)ᶜ ∧ y ∈ (U i)ᶜ) := Quotient.exact' hqi
    rcases hr with rfl | ⟨hxc, _⟩
    · rfl
    · exact (hxc hxi).elim
  · intro x
    obtain ⟨i, hxi⟩ := mem_iUnion.mp (hU_cov (mem_univ x))
    refine ⟨i, U i, hU_open i, hxi, ?_⟩
    intro a ha b _ hab
    have hr : a = b ∨ (a ∈ (U i)ᶜ ∧ b ∈ (U i)ᶜ) := Quotient.exact' hab
    rcases hr with rfl | ⟨hac, _⟩
    · rfl
    · exact (hac ha).elim
  · intro s hinj
    let R : Set X := (⋃ i ∈ s, U i)ᶜ
    have hnot_sub : ¬ R.Subsingleton := by
      intro hsub
      by_cases hne : R.Nonempty
      · obtain ⟨x₀, hx₀⟩ := hne
        obtain ⟨j, hj⟩ := mem_iUnion.mp (hU_cov (mem_univ x₀))
        apply hno_fin (insert j s)
        intro x _
        by_cases hxR : x ∈ R
        · have heq : x = x₀ := hsub hxR hx₀
          subst heq
          exact mem_iUnion₂.mpr ⟨j, Finset.mem_insert_self j s, hj⟩
        · simp only [R, mem_compl_iff, not_not, mem_iUnion] at hxR
          obtain ⟨i, his, hxi⟩ := hxR
          exact mem_iUnion₂.mpr ⟨i, Finset.mem_insert_of_mem his, hxi⟩
      · rw [not_nonempty_iff_eq_empty] at hne
        apply hno_fin s
        intro x _
        by_contra hnot
        have hxR : x ∈ R := hnot
        rw [hne] at hxR
        exact hxR
    have htwo : ∃ x ∈ R, ∃ y ∈ R, x ≠ y := by
      unfold Set.Subsingleton at hnot_sub
      push Not at hnot_sub
      exact hnot_sub
    obtain ⟨x, hxR, y, hyR, hxy⟩ := htwo
    have hqeq : (fun (i : s) => q i.1 x) = (fun (i : s) => q i.1 y) := by
      funext ⟨i, his⟩
      have hxUi : x ∈ (U i)ᶜ := fun hxi => hxR (mem_iUnion₂.mpr ⟨i, his, hxi⟩)
      have hyUi : y ∈ (U i)ᶜ := fun hyi => hyR (mem_iUnion₂.mpr ⟨i, his, hyi⟩)
      exact Quotient.sound' (Or.inr ⟨hxUi, hyUi⟩)
    exact hxy (hinj hqeq)
