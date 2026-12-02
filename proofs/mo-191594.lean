import OMAStatements.S_mo_191594

namespace MO191594Proof

open Topology Set Filter

private lemma isOpenMap_orbitQuotient
    {G X : Type*} [Group G] [TopologicalSpace G] [TopologicalSpace X]
    [MulAction G X] [ContinuousSMul G X] :
    IsOpenMap (Quotient.mk (MulAction.orbitRel G X)) := by
  intro O hO
  rw [isOpen_coinduced]
  have hpre : Quotient.mk (MulAction.orbitRel G X) ⁻¹'
      (Quotient.mk (MulAction.orbitRel G X) '' O) =
      ⋃ g : G, (fun x : X => g • x) ⁻¹' O := by
    ext x
    simp only [mem_preimage, mem_image, mem_iUnion]
    constructor
    · rintro ⟨y, hyO, hyx⟩
      have hrel : (MulAction.orbitRel G X).r y x := Quotient.exact hyx
      rcases hrel with ⟨g, hg⟩
      exact ⟨g, by simpa [hg] using hyO⟩
    · rintro ⟨g, hgx⟩
      refine ⟨g • x, hgx, Quotient.sound ?_⟩
      exact ⟨g, rfl⟩
  change IsOpen (Quotient.mk (MulAction.orbitRel G X) ⁻¹'
      (Quotient.mk (MulAction.orbitRel G X) '' O))
  rw [hpre]
  exact isOpen_iUnion fun g => hO.preimage (continuous_const_smul g)

private lemma exists_compact_open_subset
    {H : Type*} [TopologicalSpace H] [LocallyCompactSpace H] [T2Space H]
    [TotallyDisconnectedSpace H] {x : H} {U : Set H}
    (hU : IsOpen U) (hxU : x ∈ U) :
    ∃ C : Set H, IsCompact C ∧ IsOpen C ∧ x ∈ C ∧ C ⊆ U := by
  obtain ⟨s, comp, xs, sU⟩ := exists_compact_subset hU hxU
  let u : Set s := ((↑) : s → H) ⁻¹' interior s
  have u_open_in_s : IsOpen u := isOpen_interior.preimage continuous_subtype_val
  let x' : s := ⟨x, interior_subset xs⟩
  have hx'u : x' ∈ u := xs
  have : CompactSpace s := isCompact_iff_compactSpace.1 comp
  obtain ⟨V : Set s, hVclopen, hx'V, hVsub⟩ := compact_exists_isClopen_in_isOpen u_open_in_s hx'u
  refine ⟨((↑) : s → H) '' V, hVclopen.1.isCompact.image continuous_subtype_val, ?_,
    ⟨x', hx'V, rfl⟩, Subset.trans (image_subset_iff.mpr fun z _ => z.2) sU⟩
  let v : Set u := ((↑) : u → s) ⁻¹' V
  have hcomp_coe : ((↑) : u → H) = ((↑) : s → H) ∘ ((↑) : u → s) := rfl
  have f0 : Topology.IsEmbedding ((↑) : u → H) :=
    Topology.IsEmbedding.subtypeVal.comp Topology.IsEmbedding.subtypeVal
  have f1 : Topology.IsOpenEmbedding ((↑) : u → H) := by
    refine ⟨f0, ?_⟩
    have hrange : Set.range ((↑) : u → H) = interior s := by
      rw [hcomp_coe, Set.range_comp, Subtype.range_coe, Subtype.image_preimage_coe]
      exact Set.inter_eq_self_of_subset_right interior_subset
    rw [hrange]
    exact isOpen_interior
  have f2 : IsOpen v := hVclopen.2.preimage continuous_subtype_val
  have f3 : ((↑) : s → H) '' V = ((↑) : u → H) '' v := by
    rw [hcomp_coe, image_comp, Subtype.image_preimage_coe, inter_eq_self_of_subset_right hVsub]
  rw [f3]
  exact f1.isOpenMap v f2

lemma main_proof :
    ∀ (G X : Type*) [Group G] [TopologicalSpace G] [IsTopologicalGroup G]
      [SecondCountableTopology G] [LocallyCompactSpace G] [T2Space G]
      [TopologicalSpace X] [SecondCountableTopology X] [LocallyCompactSpace X]
      [MulAction G X] [ContinuousSMul G X] [TotallyDisconnectedSpace X]
      [T2Space (Quotient (MulAction.orbitRel G X))],
      (∀ A : Set X, IsClosed A → A.Nonempty →
        ∃ U : Set X, IsOpen U ∧ (U ∩ A).Nonempty ∧ T2Space ↥(U ∩ A)) →
      TotallyDisconnectedSpace (Quotient (MulAction.orbitRel G X)) := by
  intro G X _ _ _ _ _ _ _ _ _ _ _ _ _ hAH
  let Q := Quotient (MulAction.orbitRel G X)
  let π : X → Q := Quotient.mk (MulAction.orbitRel G X)
  have hπcont : Continuous π := continuous_quot_mk
  have hπopen : IsOpenMap π := isOpenMap_orbitQuotient
  have hπsurj : Function.Surjective π := Quotient.mk_surjective
  constructor
  intro S _ hSconn
  by_contra hnotSub
  rw [Set.not_subsingleton_iff] at hnotSub
  rcases hnotSub with ⟨q1, hq1S, q2, hq2S, hq12⟩
  let M : Set Q := closure S
  have hMclosed : IsClosed M := isClosed_closure
  have hMconn : IsPreconnected M := hSconn.closure
  have hq1M : q1 ∈ M := subset_closure hq1S
  have hq2M : q2 ∈ M := subset_closure hq2S
  let A : Set X := π ⁻¹' M
  have hAclosed : IsClosed A := hMclosed.preimage hπcont
  have hAnonempty : A.Nonempty := by
    rcases hπsurj q1 with ⟨x1, hx1⟩
    exact ⟨x1, by simpa [A, hx1] using hq1M⟩
  rcases hAH A hAclosed hAnonempty with ⟨U, hUopen, ⟨x0, hx0U, hx0A⟩, hT2UA⟩
  let q0 : Q := π x0
  have hq0M : q0 ∈ M := hx0A
  have hqstar : ∃ qStar ∈ M, qStar ≠ q0 := by
    by_cases h1 : q1 = q0
    · exact ⟨q2, hq2M, fun h2 => hq12 (h1.trans h2.symm)⟩
    · exact ⟨q1, hq1M, h1⟩
  rcases hqstar with ⟨qStar, hqStarM, hqStarNe⟩
  let W1 : Set Q := ({qStar} : Set Q)ᶜ
  have hW1open : IsOpen W1 := isClosed_singleton.isOpen_compl
  have hq0W1 : q0 ∈ W1 := hqStarNe.symm
  let H := ↥(U ∩ A)
  have : T2Space H := hT2UA
  have : TotallyDisconnectedSpace H := Subtype.totallyDisconnectedSpace
  have : LocallyCompactSpace H := ⟨fun y n hn => by
    rw [nhds_induced, Filter.mem_comap] at hn
    rcases hn with ⟨t, ht, htn⟩
    have htu : t ∩ U ∈ 𝓝 y.1 := Filter.inter_mem ht (hUopen.mem_nhds y.2.1)
    rcases LocallyCompactSpace.local_compact_nhds y.1 (t ∩ U) htu with ⟨K, hKnhds, hKsub, hKcomp⟩
    refine ⟨((↑) : H → X) ⁻¹' K, ?_, ?_, ?_⟩
    · rw [nhds_induced]
      exact Filter.preimage_mem_comap hKnhds
    · intro z hz
      exact htn (hKsub hz).1
    · rw [Topology.IsInducing.subtypeVal.isCompact_iff]
      have hEq : ((↑) : H → X) '' (((↑) : H → X) ⁻¹' K) = K ∩ A := by
        ext x
        simp only [mem_image, mem_preimage, mem_inter_iff, Subtype.exists]
        constructor
        · rintro ⟨w, hw, hwK, rfl⟩
          exact ⟨hwK, hw.2⟩
        · rintro ⟨hxK, hxA⟩
          exact ⟨x, ⟨(hKsub hxK).2, hxA⟩, hxK, rfl⟩
      rw [hEq]
      exact hKcomp.inter_right hAclosed⟩
  let y0 : H := ⟨x0, hx0U, hx0A⟩
  let O0 : Set H := ((↑) : H → X) ⁻¹' (π ⁻¹' W1)
  have hO0open : IsOpen O0 := (hW1open.preimage hπcont).preimage continuous_subtype_val
  have hy0O0 : y0 ∈ O0 := hq0W1
  obtain ⟨C, hCcomp, hCopen, hy0C, hCO0⟩ := exists_compact_open_subset hO0open hy0O0
  let CX : Set X := ((↑) : H → X) '' C
  have hCXcomp : IsCompact CX := hCcomp.image continuous_subtype_val
  have hCXsubA : CX ⊆ A := by
    rintro x ⟨y, _, rfl⟩
    exact y.2.2
  have hCXopenA : ∃ O : Set X, IsOpen O ∧ CX = O ∩ A := by
    rw [isOpen_induced_iff] at hCopen
    rcases hCopen with ⟨V, hVopen, hVpre⟩
    refine ⟨V ∩ U, hVopen.inter hUopen, ?_⟩
    ext x
    simp only [CX, mem_image, mem_inter_iff, Subtype.exists]
    constructor
    · rintro ⟨w, hw, hwC, rfl⟩
      have hwV : w ∈ V := by
        have : (⟨w, hw⟩ : H) ∈ ((↑) : H → X) ⁻¹' V := by rwa [hVpre]
        exact this
      exact ⟨⟨hwV, hw.1⟩, hw.2⟩
    · rintro ⟨⟨hxV, hxU⟩, hxA⟩
      refine ⟨x, ⟨hxU, hxA⟩, ?_, rfl⟩
      rw [← hVpre]
      exact hxV
  rcases hCXopenA with ⟨O, hOopen, hCXeq⟩
  let D : Set Q := π '' CX
  have hDclosed : IsClosed D := (hCXcomp.image hπcont).isClosed
  have hDsubM : D ⊆ M := by
    rintro q ⟨x, hxCX, rfl⟩
    exact hCXsubA hxCX
  have hDopenM : D = (π '' O) ∩ M := by
    rw [show D = π '' (O ∩ π ⁻¹' M) by rw [← hCXeq]]
    exact Set.image_inter_preimage π O M
  have hπOopen : IsOpen (π '' O) := hπopen O hOopen
  have hDcomplOpen : IsOpen Dᶜ := hDclosed.isOpen_compl
  have hMsub : M ⊆ (π '' O) ∪ Dᶜ := by
    intro q hqM
    by_cases hqD : q ∈ D
    · left
      rw [hDopenM] at hqD
      exact hqD.1
    · right
      exact hqD
  have hMhit1 : (M ∩ (π '' O)).Nonempty := by
    refine ⟨q0, hq0M, ?_⟩
    have hq0D : q0 ∈ D := ⟨x0, ⟨y0, hy0C, rfl⟩, rfl⟩
    rw [hDopenM] at hq0D
    exact hq0D.1
  have hMhit2 : (M ∩ Dᶜ).Nonempty := by
    refine ⟨qStar, hqStarM, ?_⟩
    intro hmem
    rcases hmem with ⟨x, ⟨y, hyC, rfl⟩, hyq⟩
    have hyW1 : π y.1 ∈ W1 := hCO0 hyC
    rw [hyq] at hyW1
    exact hyW1 rfl
  rcases hMconn (π '' O) Dᶜ hπOopen hDcomplOpen hMsub hMhit1 hMhit2 with ⟨q, hqM, hqO, hqDc⟩
  apply hqDc
  rw [hDopenM]
  exact ⟨hqO, hqM⟩

end MO191594Proof

theorem OMA.solution : type_of% @OMA.S_mo_191594.main :=
  MO191594Proof.main_proof
