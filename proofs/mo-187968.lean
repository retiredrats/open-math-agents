import OMAStatements.S_mo_187968

namespace MO187968

open scoped Topology
open Set Filter Topology

/-! ### 1. Strictly increasing tower of infinite types in `Type 0` -/

def Tower : ℕ → Type
  | 0 => ℕ
  | k + 1 => Set (Tower k)

instance towerInfinite : ∀ k : ℕ, Infinite (Tower k)
  | 0 => inferInstanceAs (Infinite ℕ)
  | k + 1 => by
      have := towerInfinite k
      exact Infinite.of_injective (fun x : Tower k => ({x} : Set (Tower k)))
        (fun a b h => Set.singleton_eq_singleton_iff.mp h)

lemma tower_mk_lt_succ (k : ℕ) : Cardinal.mk (Tower k) < Cardinal.mk (Tower (k + 1)) := by
  simpa [Tower, Cardinal.mk_set] using Cardinal.cantor (Cardinal.mk (Tower k))

lemma tower_mk_le_of_le {j k : ℕ} (h : j ≤ k) : Cardinal.mk (Tower j) ≤ Cardinal.mk (Tower k) := by
  induction k with
  | zero =>
      have hj : j = 0 := Nat.le_zero.mp h
      subst hj
      exact le_rfl
  | succ k ih =>
      rcases Nat.eq_or_lt_of_le h with rfl | hlt
      · exact le_rfl
      · exact (ih (Nat.lt_succ_iff.mp hlt)).trans (tower_mk_lt_succ k).le

lemma isPreconnected_subset_or {α : Type} [TopologicalSpace α] {s u v : Set α}
    (hs : IsPreconnected s) (hu : IsOpen u) (hv : IsOpen v) (hcov : s ⊆ u ∪ v)
    (hdisj : s ∩ (u ∩ v) = ∅) : s ⊆ u ∨ s ⊆ v := by
  by_contra h
  obtain ⟨hu_not, hv_not⟩ := not_or.mp h
  obtain ⟨x, hxs, hxu⟩ := Set.not_subset.mp hu_not
  obtain ⟨y, hys, hyv⟩ := Set.not_subset.mp hv_not
  have hxv : x ∈ v := (hcov hxs).resolve_left hxu
  have hyu : y ∈ u := (hcov hys).resolve_right hyv
  obtain ⟨z, hz⟩ := hs u v hu hv hcov ⟨y, hys, hyu⟩ ⟨x, hxs, hxv⟩
  rw [hdisj] at hz
  exact hz

/-! ### 2. Neighborhood-base cardinality invariant -/

def HasBase (X : Type) [TopologicalSpace X] (x : X) (α : Type) : Prop :=
  ∃ B : α → Set X, (∀ a, B a ∈ 𝓝 x) ∧ ∀ U ∈ 𝓝 x, ∃ a, B a ⊆ U

lemma hasBase_of_le_card {X : Type} [TopologicalSpace X] {x : X} {α β : Type}
    (hB : HasBase X x α) (hle : Cardinal.mk α ≤ Cardinal.mk β) : HasBase X x β := by
  rcases hB with ⟨B, hmem, hcov⟩
  rcases (Cardinal.le_def α β).mp hle with ⟨f⟩
  have hne : Nonempty α := by
    by_contra h
    have : IsEmpty α := not_nonempty_iff.mp h
    obtain ⟨a, _⟩ := hcov Set.univ Filter.univ_mem
    exact IsEmpty.false a
  classical
  let g : β → α := Function.invFun f
  refine ⟨fun b => B (g b), fun b => hmem (g b), fun U hU => ?_⟩
  rcases hcov U hU with ⟨a, ha⟩
  refine ⟨f a, ?_⟩
  simpa [g, Function.leftInverse_invFun f.injective a] using ha

lemma hasBase_homeomorph {X Y : Type} [TopologicalSpace X] [TopologicalSpace Y]
    (e : X ≃ₜ Y) {x : X} {α : Type} :
    HasBase Y (e x) α ↔ HasBase X x α := by
  constructor
  · rintro ⟨B, hmem, hcov⟩
    refine ⟨fun a => e ⁻¹' B a, ?_, ?_⟩
    · intro a
      exact e.continuous.continuousAt.preimage_mem_nhds (hmem a)
    · intro U hU
      have hU0 : U ∈ 𝓝 (e.symm (e x)) := by simpa [e.symm_apply_apply] using hU
      have hU' : e.symm ⁻¹' U ∈ 𝓝 (e x) := e.symm.continuous.continuousAt.preimage_mem_nhds hU0
      rcases hcov _ hU' with ⟨a, ha⟩
      refine ⟨a, fun z hz => ?_⟩
      have := ha hz
      simpa [Set.mem_preimage, e.symm_apply_apply] using this
  · rintro ⟨B, hmem, hcov⟩
    refine ⟨fun a => e.symm ⁻¹' B a, ?_, ?_⟩
    · intro a
      have h0 : B a ∈ 𝓝 (e.symm (e x)) := by simpa [e.symm_apply_apply] using hmem a
      exact e.symm.continuous.continuousAt.preimage_mem_nhds h0
    · intro U hU
      have hU' : e ⁻¹' U ∈ 𝓝 x := e.continuous.continuousAt.preimage_mem_nhds hU
      rcases hcov _ hU' with ⟨a, ha⟩
      refine ⟨a, fun z hz => ?_⟩
      have := ha hz
      simpa [Set.mem_preimage, e.apply_symm_apply] using this

lemma hasBase_subtype {X : Type} [TopologicalSpace X] {S : Set X} {x : S} {α : Type}
    (hB : HasBase X x.1 α) : HasBase S x α := by
  rcases hB with ⟨B, hmem, hcov⟩
  refine ⟨fun a => Subtype.val ⁻¹' B a,
    fun a => continuous_subtype_val.continuousAt.preimage_mem_nhds (hmem a), ?_⟩
  intro U hU
  rw [nhds_subtype_eq_comap, Filter.mem_comap] at hU
  rcases hU with ⟨V, hV, hVU⟩
  rcases hcov V hV with ⟨a, ha⟩
  exact ⟨a, (Set.preimage_mono ha).trans hVU⟩

lemma hasBase_of_retract_embed {X Y : Type} [TopologicalSpace X] [TopologicalSpace Y]
    {x : X} {y : Y} {α : Type} (i : X → Y) (p : Y → X)
    (hi : Continuous i) (hp : Continuous p) (hix : i x = y) (hpi : ∀ u, p (i u) = u)
    (hB : HasBase Y y α) : HasBase X x α := by
  rcases hB with ⟨B, hmem, hcov⟩
  refine ⟨fun a => i ⁻¹' B a, ?_, ?_⟩
  · intro a
    have h1 : B a ∈ 𝓝 (i x) := hix.symm ▸ hmem a
    exact hi.continuousAt.preimage_mem_nhds h1
  · intro U hU
    have hpy : p y = x := by rw [← hix, hpi]
    have hV : p ⁻¹' U ∈ 𝓝 y := by
      have : U ∈ 𝓝 (p y) := hpy.symm ▸ hU
      exact hp.continuousAt.preimage_mem_nhds this
    rcases hcov _ hV with ⟨a, ha⟩
    refine ⟨a, fun u hu => ?_⟩
    have := ha hu
    simpa [Set.mem_preimage, hpi] using this

lemma hasBase_prod {X Y : Type} [TopologicalSpace X] [TopologicalSpace Y]
    {x : X} {y : Y} {α β : Type}
    (hX : HasBase X x α) (hY : HasBase Y y β) : HasBase (X × Y) (x, y) (α × β) := by
  rcases hX with ⟨BX, hXm, hXc⟩
  rcases hY with ⟨BY, hYm, hYc⟩
  refine ⟨fun p => BX p.1 ×ˢ BY p.2, fun p => prod_mem_nhds (hXm p.1) (hYm p.2), ?_⟩
  intro U hU
  rw [nhds_prod_eq, Filter.mem_prod_iff] at hU
  rcases hU with ⟨V, hV, W, hW, hVW⟩
  rcases hXc V hV with ⟨a, ha⟩
  rcases hYc W hW with ⟨b, hb⟩
  exact ⟨(a, b), (Set.prod_mono ha hb).trans hVW⟩

lemma hasBase_pi_nat {Y : ℕ → Type} [∀ j, TopologicalSpace (Y j)]
    {x : ∀ j, Y j} {α : Type} [Infinite α]
    (hY : ∀ j, HasBase (Y j) (x j) α) : HasBase (∀ j, Y j) x α := by
  classical
  choose B hBmem hBcov using hY
  let idx := Σ J : Finset ℕ, J → α
  have hcard : Cardinal.mk idx ≤ Cardinal.mk α := by
    have hsum : Cardinal.mk idx = Cardinal.sum (fun J : Finset ℕ => Cardinal.mk (J → α)) := by
      simp [idx, Cardinal.mk_sigma]
    rw [hsum]
    have hle_each : ∀ J : Finset ℕ, Cardinal.mk (J → α) ≤ Cardinal.mk α := by
      intro J
      by_cases hJ : J.Nonempty
      · have h1 : Cardinal.mk (J → α) = Cardinal.mk α ^ Cardinal.mk J := by simp
        rw [h1, Cardinal.mk_coe_finset]
        exact le_of_eq (Cardinal.power_nat_eq (Cardinal.aleph0_le_mk α) (Finset.card_pos.mpr hJ))
      · have hJe : J = ∅ := Finset.not_nonempty_iff_eq_empty.mp hJ
        have hEmp : IsEmpty J := ⟨fun ⟨j, hj⟩ => by rw [hJe] at hj; exact Finset.notMem_empty j hj⟩
        have h1 : Cardinal.mk (J → α) = 1 := Cardinal.mk_eq_one (J → α)
        rw [h1]
        exact Cardinal.one_lt_aleph0.le.trans (Cardinal.aleph0_le_mk α)
    have hsum_const : Cardinal.sum (fun _ : Finset ℕ => Cardinal.mk α) =
        Cardinal.mk (Finset ℕ) * Cardinal.mk α := by
      simp [Cardinal.sum_const]
    calc
      Cardinal.sum (fun J : Finset ℕ => Cardinal.mk (J → α))
          ≤ Cardinal.sum (fun _ : Finset ℕ => Cardinal.mk α) := Cardinal.sum_le_sum _ _ hle_each
      _ = Cardinal.mk (Finset ℕ) * Cardinal.mk α := hsum_const
      _ ≤ Cardinal.aleph0 * Cardinal.mk α := by
            have hle : Cardinal.mk (Finset ℕ) ≤ Cardinal.aleph0 := Cardinal.mk_le_aleph0
            exact mul_le_mul_left hle (Cardinal.mk α)
      _ = Cardinal.mk α := Cardinal.aleph0_mul_eq (Cardinal.aleph0_le_mk α)
  have hBaseIdx : HasBase (∀ j, Y j) x idx := by
    refine ⟨fun p => (p.1 : Set ℕ).pi (fun j => if h : j ∈ p.1 then B j (p.2 ⟨j, h⟩) else Set.univ), ?_, ?_⟩
    · rintro ⟨J, f⟩
      rw [nhds_pi, Filter.mem_pi]
      refine ⟨J, J.finite_toSet, fun j => if h : j ∈ J then B j (f ⟨j, h⟩) else Set.univ, ?_, subset_rfl⟩
      intro j
      by_cases h : j ∈ J
      · simp [h, hBmem]
      · simp [h]
    · intro U hU
      rw [nhds_pi, Filter.mem_pi] at hU
      rcases hU with ⟨I, hIfin, t, ht, htU⟩
      let J : Finset ℕ := hIfin.toFinset
      have hchoose : ∀ j : J, ∃ a : α, B j.1 a ⊆ t j.1 := fun j => hBcov j.1 (t j.1) (ht j.1)
      choose f hf using hchoose
      refine ⟨⟨J, f⟩, fun z hz => htU fun j hj => ?_⟩
      have hjJ : j ∈ J := (Set.Finite.mem_toFinset hIfin).mpr hj
      have hz' := hz j hjJ
      simp only [hjJ, ↓reduceDIte] at hz'
      exact hf ⟨j, hjJ⟩ hz'
  exact hasBase_of_le_card hBaseIdx hcard

/-! ### 3. Alexandroff one-point compactification of discrete `α` -/

inductive Alex (α : Type) : Type
  | infty : Alex α
  | pt : α → Alex α

instance instTopologicalSpaceAlex (α : Type) : TopologicalSpace (Alex α) where
  IsOpen s := Alex.infty ∈ s → Set.Finite {a : α | Alex.pt a ∉ s}
  isOpen_univ := fun _ => by simp
  isOpen_inter s t hs ht hst := by
    have hsub : {a : α | Alex.pt a ∉ s ∩ t} ⊆ {a : α | Alex.pt a ∉ s} ∪ {a : α | Alex.pt a ∉ t} := by
      intro a ha
      simp only [Set.mem_setOf_eq, Set.mem_inter_iff, not_and_or] at ha
      exact ha
    exact ((hs hst.1).union (ht hst.2)).subset hsub
  isOpen_sUnion S hS h := by
    rcases h with ⟨s, hsS, hns⟩
    exact (hS s hsS hns).subset fun a ha hs => ha ⟨s, hsS, hs⟩

lemma isOpen_alex_iff {α : Type} {s : Set (Alex α)} :
    IsOpen s ↔ (Alex.infty ∈ s → Set.Finite {a : α | Alex.pt a ∉ s}) := Iff.rfl

instance instCompactSpaceAlex (α : Type) : CompactSpace (Alex α) := by
  refine ⟨isCompact_iff_finite_subcover.mpr fun {ι} U hU hcov => ?_⟩
  have hnone : (Alex.infty : Alex α) ∈ ⋃ i, U i := hcov (Set.mem_univ _)
  rcases Set.mem_iUnion.mp hnone with ⟨i₀, hi₀⟩
  have hfin : Set.Finite {a : α | Alex.pt a ∉ U i₀} := (isOpen_alex_iff.mp (hU i₀)) hi₀
  have hpick : ∀ a : {a : α | Alex.pt a ∉ U i₀}, ∃ i : ι, (Alex.pt a.1 : Alex α) ∈ U i := fun a =>
    Set.mem_iUnion.mp (hcov (Set.mem_univ _))
  classical
  choose f hf using hpick
  let F : Finset ι := insert i₀ (hfin.toFinset.attach.image fun a => f ⟨a.1, (Set.Finite.mem_toFinset hfin).mp a.2⟩)
  refine ⟨F, fun x _ => ?_⟩
  cases x with
  | infty => exact Set.mem_iUnion₂.mpr ⟨i₀, Finset.mem_insert_self _ _, hi₀⟩
  | pt a =>
      by_cases ha : (Alex.pt a : Alex α) ∈ U i₀
      · exact Set.mem_iUnion₂.mpr ⟨i₀, Finset.mem_insert_self _ _, ha⟩
      · refine Set.mem_iUnion₂.mpr ⟨f ⟨a, ha⟩, ?_, hf ⟨a, ha⟩⟩
        apply Finset.mem_insert_of_mem
        refine Finset.mem_image.mpr ⟨⟨a, (Set.Finite.mem_toFinset hfin).mpr ha⟩, Finset.mem_attach _ _, rfl⟩

instance instT2SpaceAlex (α : Type) : T2Space (Alex α) := by
  refine ⟨fun x y hxy => ?_⟩
  cases x with
  | pt a =>
      refine ⟨{Alex.pt a}, {Alex.pt a}ᶜ, ?_, ?_, rfl, hxy.symm, disjoint_compl_right⟩
      · intro h; simp at h
      · intro _
        refine (Set.finite_singleton a).subset fun b hb => ?_
        have hb' : Alex.pt b = Alex.pt a := by simpa using hb
        cases hb'
        rfl
  | infty =>
      cases y with
      | infty => exact (hxy rfl).elim
      | pt b =>
          refine ⟨{Alex.pt b}ᶜ, {Alex.pt b}, ?_, ?_, by simp, rfl, disjoint_compl_left⟩
          · intro _
            refine (Set.finite_singleton b).subset fun a ha => ?_
            have ha' : Alex.pt a = Alex.pt b := by simpa using ha
            cases ha'
            rfl
          · intro h; simp at h

lemma isOpen_alex_singleton_pt {α : Type} (a : α) : IsOpen ({Alex.pt a} : Set (Alex α)) := by
  intro h; simp at h

lemma isOpen_alex_compl_finset {α : Type} (F : Finset α) :
    IsOpen ((Alex.pt '' (F : Set α))ᶜ : Set (Alex α)) := by
  intro _
  refine F.finite_toSet.subset fun a ha => ?_
  have : Alex.pt a ∈ Alex.pt '' (F : Set α) := by simpa using ha
  rcases this with ⟨b, hb, hba⟩
  cases hba
  exact hb

lemma mem_nhds_alex_infty {α : Type} {U : Set (Alex α)} (hU : U ∈ 𝓝 (Alex.infty : Alex α)) :
    ∃ F : Finset α, (Alex.pt '' (F : Set α))ᶜ ⊆ U := by
  rcases mem_nhds_iff.mp hU with ⟨V, hVU, hVopen, hnoneV⟩
  have hfin : Set.Finite {a : α | Alex.pt a ∉ V} := (isOpen_alex_iff.mp hVopen) hnoneV
  refine ⟨hfin.toFinset, fun x hx => hVU ?_⟩
  cases x with
  | infty => exact hnoneV
  | pt a =>
      by_contra hnot
      apply hx
      exact ⟨a, (Set.Finite.mem_toFinset hfin).mpr hnot, rfl⟩

/-! ### 4. The Cone over `Alex α` -/

abbrev I := Set.Icc (0 : ℝ) 1

def zeroI : I := ⟨0, by norm_num, by norm_num⟩

def coneRel (α : Type) (p q : I × Alex α) : Prop :=
  (p.1 = zeroI ∧ q.1 = zeroI) ∨ p = q

def coneSetoid (α : Type) : Setoid (I × Alex α) where
  r := coneRel α
  iseqv :=
    { refl := fun _ => Or.inr rfl
      symm := fun h => h.elim (fun h => Or.inl ⟨h.2, h.1⟩) (fun h => Or.inr h.symm)
      trans := by
        rintro a b c (⟨ha, hb⟩ | rfl) (⟨_, hc⟩ | rfl)
        · exact Or.inl ⟨ha, hc⟩
        · exact Or.inl ⟨ha, hb⟩
        · exact Or.inl ⟨by assumption, hc⟩
        · exact Or.inr rfl }

def Cone (α : Type) : Type := Quotient (coneSetoid α)

instance instTopologicalSpaceCone (α : Type) : TopologicalSpace (Cone α) :=
  instTopologicalSpaceQuotient

def coneMk {α : Type} (t : I) (x : Alex α) : Cone α :=
  Quotient.mk (coneSetoid α) (t, x)

def apex (α : Type) : Cone α := coneMk zeroI Alex.infty

lemma coneMk_zero {α : Type} (x : Alex α) : coneMk zeroI x = apex α :=
  Quotient.sound (Or.inl ⟨rfl, rfl⟩)

lemma coneMk_eq_iff {α : Type} {t₁ t₂ : I} {x₁ x₂ : Alex α} :
    coneMk t₁ x₁ = coneMk t₂ x₂ ↔ (t₁ = zeroI ∧ t₂ = zeroI) ∨ (t₁ = t₂ ∧ x₁ = x₂) := by
  change Quotient.mk (coneSetoid α) (t₁, x₁) = Quotient.mk (coneSetoid α) (t₂, x₂) ↔ _
  rw [Quotient.eq]
  change coneRel α (t₁, x₁) (t₂, x₂) ↔ _
  simp [coneRel]

lemma continuous_coneMk {α : Type} : Continuous (fun p : I × Alex α => coneMk p.1 p.2) :=
  continuous_quotient_mk'

def height {α : Type} : Cone α → ℝ :=
  Quotient.lift (fun p : I × Alex α => p.1.1) (by
    rintro ⟨t₁, x₁⟩ ⟨t₂, x₂⟩ (⟨h1, h2⟩ | h)
    · rw [h1, h2]
    · cases h; rfl)

lemma continuous_height {α : Type} : Continuous (@height α) :=
  Continuous.quotient_lift (continuous_subtype_val.comp continuous_fst) _

lemma height_coneMk {α : Type} (t : I) (x : Alex α) : height (coneMk t x) = t.1 := rfl

lemma height_apex {α : Type} : height (apex α) = 0 := rfl

instance instCompactSpaceCone (α : Type) : CompactSpace (Cone α) :=
  Quotient.compactSpace

lemma isOpen_cone_image_pos {α : Type} {U : Set (I × Alex α)}
    (hUopen : IsOpen U) (hUpos : ∀ p ∈ U, 0 < p.1.1) :
    IsOpen ((fun p : I × Alex α => coneMk p.1 p.2) '' U) := by
  change IsOpen ((Quotient.mk (coneSetoid α)) ⁻¹' ((fun p : I × Alex α => coneMk p.1 p.2) '' U))
  have hpre : (Quotient.mk (coneSetoid α)) ⁻¹' ((fun p : I × Alex α => coneMk p.1 p.2) '' U) = U := by
    ext ⟨t, x⟩
    constructor
    · rintro ⟨⟨s, y⟩, hsy, heq⟩
      have heq' : coneMk s y = coneMk t x := heq
      rw [coneMk_eq_iff] at heq'
      rcases heq' with ⟨hs0, _⟩ | ⟨rfl, rfl⟩
      · have hpos := hUpos (s, y) hsy
        have hs0' : s.1 = 0 := congrArg Subtype.val hs0
        linarith
      · exact hsy
    · intro h
      exact ⟨(t, x), h, rfl⟩
  rw [hpre]
  exact hUopen

instance instT2SpaceCone (α : Type) : T2Space (Cone α) := by
  refine ⟨fun q₁ q₂ hne => ?_⟩
  refine Quotient.inductionOn₂ q₁ q₂ (fun ⟨t₁, x₁⟩ ⟨t₂, x₂⟩ hne => ?_) hne
  change coneMk t₁ x₁ ≠ coneMk t₂ x₂ at hne
  by_cases h1 : t₁.1 = 0
  · have h2 : 0 < t₂.1 := lt_of_le_of_ne t₂.2.1 (fun h0 => hne (by
      rw [coneMk_eq_iff]; left; exact ⟨Subtype.ext h1, Subtype.ext h0.symm⟩))
    refine ⟨height ⁻¹' Set.Iio (t₂.1 / 2), height ⁻¹' Set.Ioi (t₂.1 / 2),
      isOpen_Iio.preimage continuous_height, isOpen_Ioi.preimage continuous_height, ?_, ?_, ?_⟩
    · change t₁.1 < t₂.1 / 2; linarith
    · change t₂.1 / 2 < t₂.1; linarith
    · exact Set.disjoint_left.mpr fun _ ha hb => by
        simp only [Set.mem_preimage, Set.mem_Iio, Set.mem_Ioi] at ha hb; linarith
  · by_cases h2 : t₂.1 = 0
    · have h1p : 0 < t₁.1 := lt_of_le_of_ne t₁.2.1 (Ne.symm h1)
      refine ⟨height ⁻¹' Set.Ioi (t₁.1 / 2), height ⁻¹' Set.Iio (t₁.1 / 2),
        isOpen_Ioi.preimage continuous_height, isOpen_Iio.preimage continuous_height, ?_, ?_, ?_⟩
      · change t₁.1 / 2 < t₁.1; linarith
      · change t₂.1 < t₁.1 / 2; linarith
      · exact Set.disjoint_left.mpr fun _ ha hb => by
          simp only [Set.mem_preimage, Set.mem_Iio, Set.mem_Ioi] at ha hb; linarith
    · have h1p : 0 < t₁.1 := lt_of_le_of_ne t₁.2.1 (Ne.symm h1)
      have h2p : 0 < t₂.1 := lt_of_le_of_ne t₂.2.1 (Ne.symm h2)
      have hne' : (t₁, x₁) ≠ (t₂, x₂) := fun heq => hne (by
        rcases Prod.mk.inj heq with ⟨rfl, rfl⟩; rfl)
      obtain ⟨U, V, hUo, hVo, hU1, hV2, hUV⟩ := t2_separation hne'
      let posSet : Set (I × Alex α) := {p | 0 < p.1.1}
      have hposOpen : IsOpen posSet := isOpen_Ioi.preimage (continuous_subtype_val.comp continuous_fst)
      let U' := U ∩ posSet
      let V' := V ∩ posSet
      refine ⟨(fun p => coneMk p.1 p.2) '' U', (fun p => coneMk p.1 p.2) '' V',
        isOpen_cone_image_pos (hUo.inter hposOpen) (fun _ hp => hp.2),
        isOpen_cone_image_pos (hVo.inter hposOpen) (fun _ hp => hp.2),
        ⟨(t₁, x₁), ⟨hU1, h1p⟩, rfl⟩, ⟨(t₂, x₂), ⟨hV2, h2p⟩, rfl⟩, ?_⟩
      refine Set.disjoint_left.mpr ?_
      rintro _ ⟨⟨s₁, y₁⟩, ⟨hsU, hs1p⟩, rfl⟩ ⟨⟨s₂, y₂⟩, ⟨hsV, _⟩, heq⟩
      rw [coneMk_eq_iff] at heq
      rcases heq with ⟨_, hs10⟩ | ⟨rfl, rfl⟩
      · have hs10' : s₁.1 = 0 := congrArg Subtype.val hs10
        have hpos : 0 < s₁.1 := hs1p
        linarith
      · exact Set.disjoint_left.mp hUV hsU hsV

lemma hasBase_cone_apex (α : Type) : HasBase (Cone α) (apex α) ℕ := by
  refine ⟨fun n => height ⁻¹' Set.Iio (1 / ((n : ℝ) + 1)), ?_, ?_⟩
  · intro n
    refine (isOpen_Iio.preimage continuous_height).mem_nhds ?_
    change (0 : ℝ) < 1 / ((n : ℝ) + 1)
    positivity
  · intro W hW
    rcases mem_nhds_iff.mp hW with ⟨V, hVW, hVopen, hapexV⟩
    let V' : Set (I × Alex α) := (fun p => coneMk p.1 p.2) ⁻¹' V
    have hV'open : IsOpen V' := hVopen.preimage continuous_coneMk
    have hslice : ({zeroI} : Set I) ×ˢ (Set.univ : Set (Alex α)) ⊆ V' := by
      rintro ⟨t, x⟩ ⟨ht, _⟩
      simp only [Set.mem_singleton_iff] at ht
      subst ht
      change coneMk zeroI x ∈ V
      rwa [coneMk_zero]
    obtain ⟨U₁, U₂, hU₁o, _, hzeroU₁, hunivU₂, hprod⟩ :=
      generalized_tube_lemma isCompact_singleton isCompact_univ hV'open hslice
    have h0U₁ : zeroI ∈ U₁ := hzeroU₁ rfl
    have hU₁nhds : U₁ ∈ 𝓝 zeroI := hU₁o.mem_nhds h0U₁
    rw [Metric.mem_nhds_iff] at hU₁nhds
    rcases hU₁nhds with ⟨ε, hε, hball⟩
    obtain ⟨n, hn⟩ := exists_nat_one_div_lt hε
    refine ⟨n, fun q hq => hVW ?_⟩
    refine Quotient.inductionOn q (fun ⟨t, x⟩ hq => ?_) hq
    change t.1 < 1 / ((n : ℝ) + 1) at hq
    have htU₁ : t ∈ U₁ := hball (by
      rw [Metric.mem_ball, Subtype.dist_eq, Real.dist_eq]
      have ht0 : 0 ≤ t.1 := t.2.1
      rw [show zeroI.1 = 0 from rfl, sub_zero, abs_of_nonneg ht0]
      exact hq.trans hn)
    exact hprod (Set.mk_mem_prod htU₁ (hunivU₂ (Set.mem_univ x)))

lemma hasBase_cone_pt {α : Type} (t : I) (ht : 0 < t.1) (a : α) :
    HasBase (Cone α) (coneMk t (Alex.pt a)) ℕ := by
  let U : ℕ → Set (I × Alex α) := fun n =>
    {s : I | |s.1 - t.1| < 1 / ((n : ℝ) + 1) ∧ 0 < s.1} ×ˢ ({Alex.pt a} : Set (Alex α))
  refine ⟨fun n => (fun p => coneMk p.1 p.2) '' U n, ?_, ?_⟩
  · intro n
    have hopen : IsOpen (U n) := by
      refine IsOpen.prod ?_ (isOpen_alex_singleton_pt a)
      have h1 : IsOpen {s : I | |s.1 - t.1| < 1 / ((n : ℝ) + 1)} :=
        isOpen_Iio.preimage (continuous_abs.comp (continuous_subtype_val.sub continuous_const))
      have h2 : IsOpen {s : I | 0 < s.1} := isOpen_Ioi.preimage continuous_subtype_val
      exact h1.inter h2
    refine (isOpen_cone_image_pos hopen (fun _ hp => hp.1.2)).mem_nhds ?_
    refine ⟨(t, Alex.pt a), ⟨⟨?_, ht⟩, rfl⟩, rfl⟩
    simp only [sub_self, abs_zero]
    positivity
  · intro W hW
    have hpre : (fun p : I × Alex α => coneMk p.1 p.2) ⁻¹' W ∈ 𝓝 (t, Alex.pt a) :=
      continuous_coneMk.continuousAt.preimage_mem_nhds hW
    rw [nhds_prod_eq, Filter.mem_prod_iff] at hpre
    rcases hpre with ⟨V₁, hV₁, V₂, hV₂, hV⟩
    rw [Metric.mem_nhds_iff] at hV₁
    rcases hV₁ with ⟨ε, hε, hball⟩
    obtain ⟨n, hn⟩ := exists_nat_one_div_lt hε
    refine ⟨n, ?_⟩
    rintro _ ⟨⟨s, y⟩, ⟨⟨hsdist, _⟩, hy⟩, rfl⟩
    simp only [Set.mem_singleton_iff] at hy
    subst hy
    have hsV₁ : s ∈ V₁ := hball (by
      rw [Metric.mem_ball, Subtype.dist_eq, Real.dist_eq]
      exact hsdist.trans hn)
    exact hV (Set.mk_mem_prod hsV₁ (mem_of_mem_nhds hV₂))

lemma hasBase_cone_infty_upper {α : Type} [Infinite α] (t : I) (ht : 0 < t.1) :
    HasBase (Cone α) (coneMk t Alex.infty) α := by
  let U : ℕ × Finset α → Set (I × Alex α) := fun p =>
    {s : I | |s.1 - t.1| < 1 / ((p.1 : ℝ) + 1) ∧ 0 < s.1} ×ˢ ((Alex.pt '' (p.2 : Set α))ᶜ)
  have hB : HasBase (Cone α) (coneMk t Alex.infty) (ℕ × Finset α) := by
    refine ⟨fun p => (fun q => coneMk q.1 q.2) '' U p, ?_, ?_⟩
    · intro p
      have hopen : IsOpen (U p) := by
        refine IsOpen.prod ?_ (isOpen_alex_compl_finset p.2)
        have h1 : IsOpen {s : I | |s.1 - t.1| < 1 / ((p.1 : ℝ) + 1)} :=
          isOpen_Iio.preimage (continuous_abs.comp (continuous_subtype_val.sub continuous_const))
        have h2 : IsOpen {s : I | 0 < s.1} := isOpen_Ioi.preimage continuous_subtype_val
        exact h1.inter h2
      refine (isOpen_cone_image_pos hopen (fun _ hq => hq.1.2)).mem_nhds ?_
      refine ⟨(t, Alex.infty), ⟨⟨?_, ht⟩, ?_⟩, rfl⟩
      · simp only [sub_self, abs_zero]; positivity
      · rintro ⟨a, _, ha⟩; cases ha
    · intro W hW
      have hpre : (fun q : I × Alex α => coneMk q.1 q.2) ⁻¹' W ∈ 𝓝 (t, Alex.infty) :=
        continuous_coneMk.continuousAt.preimage_mem_nhds hW
      rw [nhds_prod_eq, Filter.mem_prod_iff] at hpre
      rcases hpre with ⟨V₁, hV₁, V₂, hV₂, hV⟩
      rw [Metric.mem_nhds_iff] at hV₁
      rcases hV₁ with ⟨ε, hε, hball⟩
      obtain ⟨n, hn⟩ := exists_nat_one_div_lt hε
      obtain ⟨F, hF⟩ := mem_nhds_alex_infty hV₂
      refine ⟨(n, F), ?_⟩
      rintro _ ⟨⟨s, y⟩, ⟨⟨hsdist, _⟩, hy⟩, rfl⟩
      have hsV₁ : s ∈ V₁ := hball (by
        rw [Metric.mem_ball, Subtype.dist_eq, Real.dist_eq]
        exact hsdist.trans hn)
      exact hV (Set.mk_mem_prod hsV₁ (hF hy))
  have hcard : Cardinal.mk (ℕ × Finset α) ≤ Cardinal.mk α := by
    rw [Cardinal.mk_prod, Cardinal.lift_id, Cardinal.lift_id, Cardinal.mk_nat,
      Cardinal.mk_finset_of_infinite]
    exact le_of_eq (Cardinal.aleph0_mul_eq (Cardinal.aleph0_le_mk α))
  exact hasBase_of_le_card hB hcard

lemma not_hasBase_cone_infty {α β : Type} [Infinite β] (hlt : Cardinal.mk β < Cardinal.mk α)
    (t : I) (ht : 0 < t.1) : ¬ HasBase (Cone α) (coneMk t Alex.infty) β := by
  rintro ⟨B, hmem, hcov⟩
  have hfin : ∀ b : β, ∃ F : Finset α, ∀ a : α, a ∉ F → coneMk t (Alex.pt a) ∈ B b := by
    intro b
    have hpre : (fun p : I × Alex α => coneMk p.1 p.2) ⁻¹' B b ∈ 𝓝 (t, Alex.infty) :=
      continuous_coneMk.continuousAt.preimage_mem_nhds (hmem b)
    rw [nhds_prod_eq, Filter.mem_prod_iff] at hpre
    rcases hpre with ⟨V₁, hV₁, V₂, hV₂, hV⟩
    obtain ⟨F, hF⟩ := mem_nhds_alex_infty hV₂
    refine ⟨F, fun a ha => hV (Set.mk_mem_prod (mem_of_mem_nhds hV₁) (hF ?_))⟩
    rintro ⟨a', ha', hEq⟩
    cases hEq
    exact ha ha'
  choose F hF using hfin
  let bad : Set α := ⋃ b : β, (F b : Set α)
  have hbadCard : Cardinal.mk bad < Cardinal.mk α := by
    have h1 : Cardinal.mk bad ≤ Cardinal.mk β * ⨆ b : β, Cardinal.mk (F b : Set α) :=
      Cardinal.mk_iUnion_le _
    have hsup : (⨆ b : β, Cardinal.mk (F b : Set α)) ≤ Cardinal.aleph0 :=
      ciSup_le' fun b => ((F b).finite_toSet.lt_aleph0).le
    have h2 : Cardinal.mk β * (⨆ b : β, Cardinal.mk (F b : Set α)) ≤ Cardinal.mk β * Cardinal.aleph0 :=
      mul_le_mul_right hsup (Cardinal.mk β)
    have h3 : Cardinal.mk β * Cardinal.aleph0 = Cardinal.mk β :=
      Cardinal.mul_aleph0_eq (Cardinal.aleph0_le_mk β)
    exact (h1.trans h2).trans_lt (by rwa [h3])
  have hex : ∃ a₀ : α, a₀ ∉ bad := by
    by_contra hall
    have hall' : ∀ a : α, a ∈ bad := fun a => by_contra fun ha => hall ⟨a, ha⟩
    have huniv : bad = Set.univ := Set.eq_univ_iff_forall.mpr hall'
    have : Cardinal.mk bad = Cardinal.mk α := by simp [huniv]
    exact hbadCard.ne this
  rcases hex with ⟨a₀, ha₀⟩
  have hne : coneMk t Alex.infty ≠ coneMk t (Alex.pt a₀) := by
    intro heq
    rw [coneMk_eq_iff] at heq
    rcases heq with ⟨ht0, _⟩ | ⟨_, hopt⟩
    · simp [ht0, zeroI] at ht
    · cases hopt
  have hopen : IsOpen ({coneMk t (Alex.pt a₀)}ᶜ : Set (Cone α)) := isClosed_singleton.isOpen_compl
  rcases hcov _ (hopen.mem_nhds hne) with ⟨b, hb⟩
  have ha₀Fb : a₀ ∉ F b := fun h => ha₀ (Set.mem_iUnion.mpr ⟨b, h⟩)
  exact hb (hF b a₀ ha₀Fb) rfl

def coneTail (α : Type) : Set (Cone α) :=
  {q | ∃ t : I, 0 < t.1 ∧ q = coneMk t Alex.infty}

lemma apex_not_mem_coneTail (α : Type) : apex α ∉ coneTail α := by
  rintro ⟨t, ht, heq⟩
  have h0 : height (apex α) = height (coneMk t Alex.infty) := congrArg height heq
  rw [height_apex, height_coneMk] at h0
  linarith

lemma coneMk_pt_not_mem_coneTail {α : Type} (t : I) (a : α) :
    coneMk t (Alex.pt a) ∉ coneTail α := by
  rintro ⟨s, hs, heq⟩
  rw [coneMk_eq_iff] at heq
  rcases heq with ⟨_, hs0⟩ | ⟨_, hopt⟩
  · simp [hs0, zeroI] at hs
  · cases hopt

lemma isConnected_coneTail (α : Type) : IsConnected (coneTail α) := by
  let f : Set.Ioc (0 : ℝ) 1 → Cone α := fun t => coneMk ⟨t.1, t.2.1.le, t.2.2⟩ Alex.infty
  have hfcont : Continuous f := by
    refine continuous_coneMk.comp (Continuous.prodMk ?_ continuous_const)
    exact continuous_subtype_val.subtype_mk _
  have himg : Set.range f = coneTail α := by
    ext q
    simp only [Set.mem_range, coneTail, Set.mem_setOf_eq, f]
    constructor
    · rintro ⟨⟨t, ht1, ht2⟩, rfl⟩
      exact ⟨⟨t, ht1.le, ht2⟩, ht1, rfl⟩
    · rintro ⟨⟨t, _, ht2⟩, ht1, rfl⟩
      exact ⟨⟨t, ht1, ht2⟩, rfl⟩
  rw [← himg]
  have hconn : IsConnected (Set.Ioc (0 : ℝ) 1) := isConnected_Ioc (by norm_num)
  have : ConnectedSpace (Set.Ioc (0 : ℝ) 1) := Subtype.connectedSpace hconn
  exact isConnected_range hfcont

lemma closure_coneTail (α : Type) : closure (coneTail α) = coneTail α ∪ {apex α} := by
  apply Set.Subset.antisymm
  · have hclosed : IsClosed (coneTail α ∪ {apex α}) := by
      have heq : coneTail α ∪ {apex α} = (fun t : I => coneMk t Alex.infty) '' Set.univ := by
        ext q
        simp only [Set.mem_union, coneTail, Set.mem_setOf_eq, Set.mem_singleton_iff, Set.mem_image,
          Set.mem_univ, true_and]
        constructor
        · rintro (⟨t, _, rfl⟩ | rfl)
          · exact ⟨t, rfl⟩
          · exact ⟨zeroI, rfl⟩
        · rintro ⟨t, rfl⟩
          by_cases ht : 0 < t.1
          · exact Or.inl ⟨t, ht, rfl⟩
          · right
            have ht0 : t = zeroI := Subtype.ext (le_antisymm (not_lt.mp ht) t.2.1)
            rw [ht0]; rfl
      rw [heq]
      have hcont : Continuous (fun t : I => coneMk t (Alex.infty : Alex α)) :=
        continuous_coneMk.comp (Continuous.prodMk continuous_id continuous_const)
      exact (isCompact_univ.image hcont).isClosed
    exact closure_minimal Set.subset_union_left hclosed
  · refine Set.union_subset subset_closure ?_
    rw [Set.singleton_subset_iff]
    let seq : ℕ → Cone α := fun n =>
      coneMk ⟨1 / ((n : ℝ) + 1), by positivity, by
        rw [div_le_one (by positivity)]; linarith⟩ Alex.infty
    have hmem : ∀ n, seq n ∈ coneTail α := fun n =>
      ⟨⟨1 / ((n : ℝ) + 1), by positivity, by rw [div_le_one (by positivity)]; linarith⟩, by positivity, rfl⟩
    have htend : Tendsto seq atTop (𝓝 (apex α)) := by
      have htendI : Tendsto (fun n : ℕ => (⟨1 / ((n : ℝ) + 1), by positivity, by
          rw [div_le_one (by positivity)]; linarith⟩ : I)) atTop (𝓝 zeroI) := by
        rw [tendsto_subtype_rng]
        change Tendsto (fun n : ℕ => 1 / ((n : ℝ) + 1)) atTop (𝓝 (0 : ℝ))
        exact tendsto_one_div_add_atTop_nhds_zero_nat
      have hcont : Continuous (fun t : I => coneMk t (Alex.infty : Alex α)) :=
        continuous_coneMk.comp (Continuous.prodMk continuous_id continuous_const)
      exact (hcont.tendsto zeroI).comp htendI
    exact mem_closure_of_tendsto htend (Eventually.of_forall hmem)

/-! ### 5. The Factor Space `Y k` -/

abbrev S1 : Type := AddCircle (1 : ℝ)

instance : Fact ((0 : ℝ) < 1) := ⟨by norm_num⟩

noncomputable def step (k : ℕ) (m : ZMod (2 ^ k)) : S1 :=
  (((m.val : ℝ) / ((2 ^ k : ℕ) : ℝ)) : S1)

lemma step_zero (k : ℕ) : step k 0 = 0 := by
  simp [step]

lemma step_add (k : ℕ) (a b : ZMod (2 ^ k)) : step k (a + b) = step k a + step k b := by
  have : NeZero (2 ^ k) := ⟨pow_ne_zero k (by norm_num)⟩
  simp only [step]
  rw [← QuotientAddGroup.mk_add]
  rw [QuotientAddGroup.eq]
  rw [AddSubgroup.mem_zmultiples_iff]
  have hval : (a + b).val = (a.val + b.val) % 2 ^ k := ZMod.val_add a b
  have hdiv : (a.val + b.val) = 2 ^ k * ((a.val + b.val) / 2 ^ k) + (a.val + b.val) % 2 ^ k :=
    (Nat.div_add_mod (a.val + b.val) (2 ^ k)).symm
  refine ⟨(((a.val + b.val) / 2 ^ k : ℕ) : ℤ), ?_⟩
  have hpos : ((2 ^ k : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (pow_ne_zero k (by norm_num))
  rw [zsmul_eq_mul, mul_one]
  have hcast : ((a.val : ℝ) + (b.val : ℝ)) =
      ((2 ^ k : ℕ) : ℝ) * (((a.val + b.val) / 2 ^ k : ℕ) : ℝ) + (((a + b).val : ℕ) : ℝ) := by
    rw [hval]
    exact_mod_cast hdiv
  have hmul : ((((a.val + b.val) / 2 ^ k : ℕ) : ℝ)) * ((2 ^ k : ℕ) : ℝ) =
      (-(((a + b).val : ℝ) / ((2 ^ k : ℕ) : ℝ)) + ((a.val : ℝ) / ((2 ^ k : ℕ) : ℝ) + (b.val : ℝ) / ((2 ^ k : ℕ) : ℝ))) * ((2 ^ k : ℕ) : ℝ) := by
    rw [add_mul, neg_mul, add_mul, div_mul_cancel₀ _ hpos, div_mul_cancel₀ _ hpos, div_mul_cancel₀ _ hpos]
    linarith
  have hres := mul_right_cancel₀ hpos hmul
  exact_mod_cast hres

lemma step_injective (k : ℕ) : Function.Injective (step k) := by
  have : NeZero (2 ^ k) := ⟨pow_ne_zero k (by norm_num)⟩
  intro a b hab
  simp only [step] at hab
  rw [QuotientAddGroup.eq, AddSubgroup.mem_zmultiples_iff] at hab
  rcases hab with ⟨z, hz⟩
  rw [zsmul_eq_mul, mul_one] at hz
  have hpos : (0 : ℝ) < ((2 ^ k : ℕ) : ℝ) := Nat.cast_pos.mpr (pow_pos (by norm_num) k)
  have ha : (a.val : ℝ) < ((2 ^ k : ℕ) : ℝ) := Nat.cast_lt.mpr (ZMod.val_lt a)
  have hb : (b.val : ℝ) < ((2 ^ k : ℕ) : ℝ) := Nat.cast_lt.mpr (ZMod.val_lt b)
  have hz' : (z : ℝ) * ((2 ^ k : ℕ) : ℝ) = (b.val : ℝ) - (a.val : ℝ) := by
    have hmul := congrArg (fun r => r * ((2 ^ k : ℕ) : ℝ)) hz
    rw [add_mul, neg_mul, div_mul_cancel₀ _ hpos.ne', div_mul_cancel₀ _ hpos.ne'] at hmul
    linarith
  have hlt1 : (z : ℝ) < 1 := by nlinarith
  have hgt1 : (-1 : ℝ) < (z : ℝ) := by nlinarith
  have hz0 : z = 0 := by
    have h1 : z < 1 := by exact_mod_cast hlt1
    have h2 : -1 < z := by exact_mod_cast hgt1
    omega
  have hab_real : (a.val : ℝ) = (b.val : ℝ) := by
    rw [hz0, Int.cast_zero, zero_mul] at hz'
    linarith
  have hab_nat : a.val = b.val := by exact_mod_cast hab_real
  exact ZMod.val_injective (2 ^ k) hab_nat

def roots (k : ℕ) : Set S1 := Set.range (step k)

lemma roots_finite (k : ℕ) : (roots k).Finite := by
  have : NeZero (2 ^ k) := ⟨pow_ne_zero k (by norm_num)⟩
  exact Set.finite_range (step k)

abbrev Y (k : ℕ) : Type :=
  {p : S1 × Cone (Tower (k + 1)) // p.2 = apex (Tower (k + 1)) ∨ p.1 ∈ roots k}

lemma isClosed_Y (k : ℕ) :
    IsClosed {p : S1 × Cone (Tower (k + 1)) | p.2 = apex (Tower (k + 1)) ∨ p.1 ∈ roots k} := by
  have h1 : IsClosed {p : S1 × Cone (Tower (k + 1)) | p.2 = apex (Tower (k + 1))} :=
    isClosed_singleton.preimage continuous_snd
  have h2 : IsClosed {p : S1 × Cone (Tower (k + 1)) | p.1 ∈ roots k} :=
    (roots_finite k).isClosed.preimage continuous_fst
  exact h1.union h2

instance instCompactSpaceY (k : ℕ) : CompactSpace (Y k) :=
  isCompact_iff_compactSpace.mp (isClosed_Y k).isCompact

noncomputable def yAction (k : ℕ) : AddAction (ZMod (2 ^ k)) (Y k) where
  vadd m y := ⟨(step k m + y.1.1, y.1.2), y.2.imp id (by
    rintro ⟨r, hr⟩
    refine ⟨m + r, ?_⟩
    rw [step_add, hr])⟩
  zero_vadd y := by
    apply Subtype.ext
    apply Prod.ext
    · change step k 0 + y.1.1 = y.1.1
      rw [step_zero, zero_add]
    · rfl
  add_vadd a b y := by
    apply Subtype.ext
    apply Prod.ext
    · change step k (a + b) + y.1.1 = step k a + (step k b + y.1.1)
      rw [step_add, add_assoc]
    · rfl

lemma continuous_yAction (k : ℕ) (m : ZMod (2 ^ k)) :
    Continuous (fun y : Y k => (yAction k).vadd m y) := by
  refine Continuous.subtype_mk ?_ _
  have h1 : Continuous (fun y : Y k => step k m + y.1.1) :=
    Continuous.add continuous_const (continuous_fst.comp continuous_subtype_val : Continuous fun y : Y k => y.1.1)
  exact h1.prodMk (continuous_snd.comp continuous_subtype_val)

lemma free_yAction (k : ℕ) (m : ZMod (2 ^ k)) (hm : m ≠ 0) (y : Y k) :
    (yAction k).vadd m y ≠ y := by
  intro heq
  have h1 : step k m + y.1.1 = y.1.1 := congrArg (fun z : Y k => z.1.1) heq
  have h2 : step k m = 0 := by simpa using h1
  have h3 : step k m = step k 0 := by rwa [step_zero]
  exact hm (step_injective k h3)

def P (k : ℕ) : Set (Y k) :=
  {y | y.1.2 ∈ coneTail (Tower (k + 1))}

def PSlice (k : ℕ) (m : ZMod (2 ^ k)) : Set (Y k) :=
  {y | y.1.1 = step k m ∧ y.1.2 ∈ coneTail (Tower (k + 1))}

def yBase (k : ℕ) : Y k := ⟨(0, apex (Tower (k + 1))), Or.inl rfl⟩

lemma yBase_not_mem_P (k : ℕ) : yBase k ∉ P k :=
  apex_not_mem_coneTail (Tower (k + 1))

lemma mem_P_iff_exists_slice {k : ℕ} {y : Y k} :
    y ∈ P k ↔ ∃ m : ZMod (2 ^ k), y ∈ PSlice k m := by
  constructor
  · intro hy
    rcases y.2 with hapex | ⟨m, hm⟩
    · exfalso
      rw [P, Set.mem_setOf_eq, hapex] at hy
      exact apex_not_mem_coneTail _ hy
    · exact ⟨m, hm.symm, hy⟩
  · rintro ⟨m, _, hy⟩
    exact hy

lemma isConnected_PSlice (k : ℕ) (m : ZMod (2 ^ k)) : IsConnected (PSlice k m) := by
  let f : Cone (Tower (k + 1)) → Y k := fun c => ⟨(step k m, c), Or.inr ⟨m, rfl⟩⟩
  have hfcont : Continuous f :=
    (Continuous.prodMk continuous_const continuous_id).subtype_mk _
  have himg : f '' coneTail (Tower (k + 1)) = PSlice k m := by
    ext y
    simp only [Set.mem_image, PSlice, Set.mem_setOf_eq, f]
    constructor
    · rintro ⟨c, hc, rfl⟩
      exact ⟨rfl, hc⟩
    · rintro ⟨h1, h2⟩
      refine ⟨y.1.2, h2, ?_⟩
      apply Subtype.ext
      exact Prod.ext h1.symm rfl
  rw [← himg]
  exact (isConnected_coneTail (Tower (k + 1))).image f hfcont.continuousOn

lemma isConnected_Y_compl_P_clean (k : ℕ) : IsConnected ((P k)ᶜ : Set (Y k)) := by
  let baseCircle : Set (Y k) := {y | y.1.2 = apex (Tower (k + 1))}
  have hcircle_sub : baseCircle ⊆ (P k)ᶜ := by
    intro y hy hP
    rw [P, Set.mem_setOf_eq, hy] at hP
    exact apex_not_mem_coneTail _ hP
  have hcircle_conn : IsConnected baseCircle := by
    let f : S1 → Y k := fun z => ⟨(z, apex (Tower (k + 1))), Or.inl rfl⟩
    have hfcont : Continuous f :=
      (Continuous.prodMk continuous_id continuous_const).subtype_mk _
    have hrange : Set.range f = baseCircle := by
      ext y
      simp only [Set.mem_range, baseCircle, Set.mem_setOf_eq, f]
      constructor
      · rintro ⟨z, rfl⟩; rfl
      · intro h
        refine ⟨y.1.1, Subtype.ext (Prod.ext rfl h.symm)⟩
    rw [← hrange]
    exact isConnected_range hfcont
  refine ⟨⟨yBase k, yBase_not_mem_P k⟩, ?_⟩
  intro U V hUo hVo hsub hU hV
  by_contra hEmpty
  have hdisj : ((P k)ᶜ : Set (Y k)) ∩ (U ∩ V) = ∅ := Set.not_nonempty_iff_eq_empty.mp hEmpty
  have hcircle_disj : baseCircle ∩ (U ∩ V) = ∅ := by
    ext z; constructor
    · intro ⟨hzc, hzuv⟩
      have : z ∈ ((P k)ᶜ : Set (Y k)) ∩ (U ∩ V) := ⟨hcircle_sub hzc, hzuv⟩
      rw [hdisj] at this; exact this
    · intro h; exact h.elim
  have hside := isPreconnected_subset_or hcircle_conn.isPreconnected hUo hVo
    (hcircle_sub.trans hsub) hcircle_disj
  have hseg_same : ∀ y ∈ ((P k)ᶜ : Set (Y k)),
      (baseCircle ⊆ U → y ∈ U) ∧ (baseCircle ⊆ V → y ∈ V) := by
    rintro ⟨⟨z, c⟩, hycond⟩ hy
    by_cases hc : c = apex (Tower (k + 1))
    · exact ⟨fun hU' => hU' hc, fun hV' => hV' hc⟩
    · have hzR : z ∈ roots k := hycond.resolve_left hc
      have hy' : (⟨(z, c), Or.inr hzR⟩ : Y k) ∈ (P k)ᶜ := hy
      change (baseCircle ⊆ U → (⟨(z, c), Or.inr hzR⟩ : Y k) ∈ U) ∧
        (baseCircle ⊆ V → (⟨(z, c), Or.inr hzR⟩ : Y k) ∈ V)
      revert hy' hc
      refine Quotient.inductionOn c fun ⟨t, x⟩ hc hy => ?_
      cases x with
      | infty =>
          exfalso
          have ht0 : 0 < t.1 := lt_of_le_of_ne t.2.1 (fun h0 => hc (by
            have : t = zeroI := Subtype.ext h0.symm
            change coneMk t Alex.infty = apex (Tower (k + 1))
            rw [this]; exact coneMk_zero Alex.infty))
          exact hy ⟨t, ht0, rfl⟩
      | pt a =>
          let seg : Set (Y k) := Set.range fun s : I => ⟨(z, coneMk s (Alex.pt a)), Or.inr hzR⟩
          have hseg_conn : IsConnected seg := by
            have hcont : Continuous (fun s : I => (⟨(z, coneMk s (Alex.pt a)), Or.inr hzR⟩ : Y k)) :=
              (Continuous.prodMk continuous_const
                (continuous_coneMk.comp (Continuous.prodMk continuous_id continuous_const))).subtype_mk _
            have : ConnectedSpace I := Subtype.connectedSpace (isConnected_Icc (by norm_num))
            exact isConnected_range hcont
          have hseg_sub : seg ⊆ (P k)ᶜ := by
            rintro _ ⟨s, rfl⟩ hP
            exact coneMk_pt_not_mem_coneTail s a hP
          have hseg_disj : seg ∩ (U ∩ V) = ∅ := by
            ext w; constructor
            · intro ⟨hws, hwuv⟩
              have : w ∈ ((P k)ᶜ : Set (Y k)) ∩ (U ∩ V) := ⟨hseg_sub hws, hwuv⟩
              rw [hdisj] at this; exact this
            · intro h; exact h.elim
          have hseg_or := isPreconnected_subset_or hseg_conn.isPreconnected hUo hVo
            (hseg_sub.trans hsub) hseg_disj
          have h0_mem : (⟨(z, apex (Tower (k + 1))), Or.inl rfl⟩ : Y k) ∈ seg :=
            ⟨zeroI, Subtype.ext (Prod.ext rfl (coneMk_zero (Alex.pt a)))⟩
          constructor
          · intro hbaseU
            rcases hseg_or with hsegU | hsegV
            · exact hsegU ⟨t, rfl⟩
            · exfalso
              have h0_U : (⟨(z, apex (Tower (k + 1))), Or.inl rfl⟩ : Y k) ∈ U := hbaseU rfl
              have h0_V : (⟨(z, apex (Tower (k + 1))), Or.inl rfl⟩ : Y k) ∈ V := hsegV h0_mem
              have : (⟨(z, apex (Tower (k + 1))), Or.inl rfl⟩ : Y k) ∈ ((P k)ᶜ : Set (Y k)) ∩ (U ∩ V) :=
                ⟨hcircle_sub rfl, h0_U, h0_V⟩
              rw [hdisj] at this; exact this
          · intro hbaseV
            rcases hseg_or with hsegU | hsegV
            · exfalso
              have h0_U : (⟨(z, apex (Tower (k + 1))), Or.inl rfl⟩ : Y k) ∈ U := hsegU h0_mem
              have h0_V : (⟨(z, apex (Tower (k + 1))), Or.inl rfl⟩ : Y k) ∈ V := hbaseV rfl
              have : (⟨(z, apex (Tower (k + 1))), Or.inl rfl⟩ : Y k) ∈ ((P k)ᶜ : Set (Y k)) ∩ (U ∩ V) :=
                ⟨hcircle_sub rfl, h0_U, h0_V⟩
              rw [hdisj] at this; exact this
            · exact hsegV ⟨t, rfl⟩
  rcases hside with hbaseU | hbaseV
  · rcases hV with ⟨y, hyP, hyV⟩
    have hyU : y ∈ U := (hseg_same y hyP).1 hbaseU
    have : y ∈ ((P k)ᶜ : Set (Y k)) ∩ (U ∩ V) := ⟨hyP, hyU, hyV⟩
    rw [hdisj] at this; exact this
  · rcases hU with ⟨y, hyP, hyU⟩
    have hyV : y ∈ V := (hseg_same y hyP).2 hbaseV
    have : y ∈ ((P k)ᶜ : Set (Y k)) ∩ (U ∩ V) := ⟨hyP, hyU, hyV⟩
    rw [hdisj] at this; exact this

lemma isConnected_Y (k : ℕ) : IsConnected (Set.univ : Set (Y k)) := by
  have hdense : closure ((P k)ᶜ : Set (Y k)) = Set.univ := by
    apply Set.eq_univ_iff_forall.mpr
    intro y
    by_cases hy : y ∈ P k
    · rcases y with ⟨⟨z, c⟩, hycond⟩
      rcases hy with ⟨t, ht, hc⟩
      dsimp only at hc
      subst hc
      have hzR : z ∈ roots k := hycond.resolve_left (fun h => apex_not_mem_coneTail _ ⟨t, ht, h.symm⟩)
      rw [mem_closure_iff]
      intro U hUo hyU
      let i : Cone (Tower (k + 1)) → Y k := fun q => ⟨(z, q), Or.inr hzR⟩
      have hicont : Continuous i := (Continuous.prodMk continuous_const continuous_id).subtype_mk _
      have hpre : i ⁻¹' U ∈ 𝓝 (coneMk t Alex.infty) := hicont.continuousAt.preimage_mem_nhds (hUo.mem_nhds hyU)
      have hpre2 : (fun p : I × Alex (Tower (k + 1)) => coneMk p.1 p.2) ⁻¹' (i ⁻¹' U) ∈ 𝓝 (t, Alex.infty) :=
        continuous_coneMk.continuousAt.preimage_mem_nhds hpre
      rw [nhds_prod_eq, Filter.mem_prod_iff] at hpre2
      rcases hpre2 with ⟨V₁, hV₁, V₂, hV₂, hV⟩
      obtain ⟨F, hF⟩ := mem_nhds_alex_infty hV₂
      obtain ⟨a, ha⟩ := Infinite.exists_notMem_finset F
      refine ⟨i (coneMk t (Alex.pt a)), ?_, ?_⟩
      · exact hV (Set.mk_mem_prod (mem_of_mem_nhds hV₁) (hF (by rintro ⟨b, hb, hba⟩; cases hba; exact ha hb)))
      · exact coneMk_pt_not_mem_coneTail t a
    · exact subset_closure hy
  rw [← hdense]
  exact (isConnected_Y_compl_P_clean k).closure

lemma closure_PSlice_zero (k : ℕ) : closure (PSlice k 0) ⊆ PSlice k 0 ∪ {yBase k} := by
  have hclosed : IsClosed (PSlice k 0 ∪ {yBase k}) := by
    have heq : PSlice k 0 ∪ {yBase k} =
        {y : Y k | y.1.1 = 0 ∧ y.1.2 ∈ closure (coneTail (Tower (k + 1)))} := by
      ext y
      rw [closure_coneTail]
      simp only [Set.mem_union, PSlice, step_zero, Set.mem_setOf_eq, Set.mem_singleton_iff]
      constructor
      · rintro (⟨h1, h2⟩ | rfl)
        · exact ⟨h1, Or.inl h2⟩
        · exact ⟨rfl, Or.inr rfl⟩
      · rintro ⟨h1, h2 | h2⟩
        · exact Or.inl ⟨h1, h2⟩
        · right; apply Subtype.ext; exact Prod.ext h1 h2
    rw [heq]
    exact (isClosed_singleton.preimage (continuous_fst.comp continuous_subtype_val)).inter
      (isClosed_closure.preimage (continuous_snd.comp continuous_subtype_val))
  exact closure_minimal Set.subset_union_left hclosed

lemma hasBase_S1 (z : S1) : HasBase S1 z ℕ := by
  refine ⟨fun n => Metric.ball z (1 / ((n : ℝ) + 1)), fun n => Metric.ball_mem_nhds z (by positivity), ?_⟩
  intro U hU
  rw [Metric.mem_nhds_iff] at hU
  rcases hU with ⟨ε, hε, hball⟩
  obtain ⟨n, hn⟩ := exists_nat_one_div_lt hε
  exact ⟨n, (Metric.ball_subset_ball hn.le).trans hball⟩

lemma hasBase_Y_of_not_mem_P {k : ℕ} {y : Y k} (hy : y ∉ P k) : HasBase (Y k) y ℕ := by
  have hcone : HasBase (Cone (Tower (k + 1))) y.1.2 ℕ := by
    rcases y with ⟨⟨z, c⟩, _⟩
    change c ∉ coneTail (Tower (k + 1)) at hy
    dsimp only
    revert hy
    refine Quotient.inductionOn c fun ⟨t, x⟩ hy => ?_
    by_cases ht : t.1 = 0
    · change HasBase (Cone (Tower (k + 1))) (coneMk t x) ℕ
      have h0 : coneMk t x = apex (Tower (k + 1)) := by
        unfold apex
        rw [coneMk_eq_iff]; left; exact ⟨Subtype.ext ht, rfl⟩
      rw [h0]
      exact hasBase_cone_apex _
    · have htp : 0 < t.1 := lt_of_le_of_ne t.2.1 (Ne.symm ht)
      cases x with
      | infty => exact (hy ⟨t, htp, rfl⟩).elim
      | pt a => exact hasBase_cone_pt t htp a
  have hprod : HasBase (S1 × Cone (Tower (k + 1))) y.1 (ℕ × ℕ) :=
    hasBase_prod (hasBase_S1 y.1.1) hcone
  have hnat : HasBase (S1 × Cone (Tower (k + 1))) y.1 ℕ := by
    refine hasBase_of_le_card hprod ?_
    simp [Cardinal.mk_prod, Cardinal.aleph0_mul_aleph0]
  exact hasBase_subtype hnat

lemma hasBase_Y_upper {k : ℕ} (y : Y k) : HasBase (Y k) y (Tower (k + 1)) := by
  by_cases hy : y ∈ P k
  · rcases hy with ⟨t, ht, hc⟩
    have hcone : HasBase (Cone (Tower (k + 1))) y.1.2 (Tower (k + 1)) := by
      rw [hc]
      exact hasBase_cone_infty_upper t ht
    have hprod : HasBase (S1 × Cone (Tower (k + 1))) y.1 (ℕ × Tower (k + 1)) :=
      hasBase_prod (hasBase_S1 y.1.1) hcone
    have hle : Cardinal.mk (ℕ × Tower (k + 1)) ≤ Cardinal.mk (Tower (k + 1)) := by
      rw [Cardinal.mk_prod, Cardinal.lift_id, Cardinal.lift_id, Cardinal.mk_nat]
      exact le_of_eq (Cardinal.aleph0_mul_eq (Cardinal.aleph0_le_mk _))
    exact hasBase_subtype (hasBase_of_le_card hprod hle)
  · exact hasBase_of_le_card (hasBase_Y_of_not_mem_P hy) (tower_mk_le_of_le (Nat.zero_le _))

lemma not_hasBase_Y_of_mem_P {k : ℕ} {y : Y k} (hy : y ∈ P k) : ¬ HasBase (Y k) y (Tower k) := by
  intro hB
  rcases hy with ⟨t, ht, hc⟩
  have hzR : y.1.1 ∈ roots k := y.2.resolve_left (fun h => apex_not_mem_coneTail _ (by rw [← h]; exact ⟨t, ht, hc⟩))
  let i : Cone (Tower (k + 1)) → Y k := fun c => ⟨(y.1.1, c), Or.inr hzR⟩
  let p : Y k → Cone (Tower (k + 1)) := fun w => w.1.2
  have hBcone : HasBase (Cone (Tower (k + 1))) (coneMk t Alex.infty) (Tower k) :=
    hasBase_of_retract_embed i p
      ((Continuous.prodMk continuous_const continuous_id).subtype_mk _)
      (continuous_snd.comp continuous_subtype_val)
      (by apply Subtype.ext; exact Prod.ext rfl hc.symm)
      (fun _ => rfl)
      hB
  exact not_hasBase_cone_infty (tower_mk_lt_succ k) t ht hBcone

/-! ### 6. The Product Space `X` -/

abbrev X : Type := ∀ k : ℕ, Y k

noncomputable def xAction (n : ℕ) : AddAction (ZMod (2 ^ n)) X where
  vadd m x := Function.update x n ((yAction n).vadd m (x n))
  zero_vadd x := by
    funext k
    by_cases hk : k = n
    · subst hk
      change Function.update x k ((yAction k).vadd 0 (x k)) k = x k
      rw [Function.update_self]
      exact (yAction k).zero_vadd (x k)
    · change Function.update x n ((yAction n).vadd 0 (x n)) k = x k
      rw [Function.update_of_ne hk]
  add_vadd a b x := by
    funext k
    by_cases hk : k = n
    · subst hk
      change Function.update x k ((yAction k).vadd (a + b) (x k)) k =
        Function.update (Function.update x k ((yAction k).vadd b (x k))) k
          ((yAction k).vadd a (Function.update x k ((yAction k).vadd b (x k)) k)) k
      rw [Function.update_self, Function.update_self, Function.update_self]
      exact (yAction k).add_vadd a b (x k)
    · change Function.update x n ((yAction n).vadd (a + b) (x n)) k =
        Function.update (Function.update x n ((yAction n).vadd b (x n))) n
          ((yAction n).vadd a (Function.update x n ((yAction n).vadd b (x n)) n)) k
      simp only [Function.update_of_ne hk]

lemma isFree_xAction (n : ℕ) : OMA.S_mo_187968.IsFreeAction (ZMod (2 ^ n)) X (xAction n) := by
  refine ⟨fun m => continuous_pi fun k => ?_, fun m hm x heq => ?_⟩
  · by_cases hk : k = n
    · subst hk
      change Continuous (fun z : X => (xAction k).vadd m z k)
      have hfn : (fun z : X => (xAction k).vadd m z k) = fun z => (yAction k).vadd m (z k) := by
        funext z; exact Function.update_self k _ z
      rw [hfn]
      exact (continuous_yAction k m).comp (continuous_apply k)
    · change Continuous (fun z : X => (xAction n).vadd m z k)
      have hfn : (fun z : X => (xAction n).vadd m z k) = fun z => z k := by
        funext z; exact Function.update_of_ne hk _ z
      rw [hfn]
      exact continuous_apply k
  · have h := congrFun heq n
    change Function.update x n ((yAction n).vadd m (x n)) n = x n at h
    rw [Function.update_self] at h
    exact free_yAction n m hm (x n) h

lemma hasBase_X_iff (x : X) (k : ℕ) :
    HasBase X x (Tower k) ↔ ∀ j : ℕ, k ≤ j → x j ∉ P j := by
  constructor
  · intro hB j hkj hjP
    let i : Y j → X := fun y => Function.update x j y
    let p : X → Y j := fun z => z j
    have hicont : Continuous i := continuous_pi fun l => by
      by_cases hl : l = j
      · subst hl
        have hfn : (fun y : Y l => i y l) = id := by funext y; exact Function.update_self l y x
        rw [hfn]; exact continuous_id
      · have hfn : (fun y : Y j => i y l) = fun _ => x l := by
          funext y; exact Function.update_of_ne hl y x
        rw [hfn]; exact continuous_const
    have hBj : HasBase (Y j) (x j) (Tower k) :=
      hasBase_of_retract_embed i p hicont (continuous_apply j)
        (Function.update_eq_self j x) (fun y => Function.update_self j y x) hB
    exact not_hasBase_Y_of_mem_P hjP (hasBase_of_le_card hBj (tower_mk_le_of_le hkj))
  · intro hall
    refine hasBase_pi_nat fun j => ?_
    by_cases hkj : k ≤ j
    · exact hasBase_of_le_card (hasBase_Y_of_not_mem_P (hall j hkj)) (tower_mk_le_of_le (Nat.zero_le k))
    · have hlt : j + 1 ≤ k := Nat.lt_of_not_ge hkj
      exact hasBase_of_le_card (hasBase_Y_upper (x j)) (tower_mk_le_of_le hlt)

def SLevel (k : ℕ) : Set X :=
  {x | ¬ HasBase X x (Tower k) ∧ HasBase X x (Tower (k + 1))}

def SSlice (k : ℕ) (m : ZMod (2 ^ k)) : Set X :=
  {x | x ∈ SLevel k ∧ (x k).1.1 = step k m}

lemma mem_SLevel_iff (k : ℕ) (x : X) :
    x ∈ SLevel k ↔ x k ∈ P k ∧ ∀ j : ℕ, k < j → x j ∉ P j := by
  simp only [SLevel, Set.mem_setOf_eq, hasBase_X_iff]
  constructor
  · rintro ⟨hnot, hall⟩
    refine ⟨?_, fun j hj => hall j hj⟩
    by_contra hk
    apply hnot
    intro j hkj
    rcases eq_or_lt_of_le hkj with rfl | hlt
    · exact hk
    · exact hall j hlt
  · rintro ⟨hkP, hall⟩
    refine ⟨fun h => h k le_rfl hkP, fun j hj => hall j hj⟩

lemma mem_SSlice_iff (k : ℕ) (m : ZMod (2 ^ k)) (x : X) :
    x ∈ SSlice k m ↔ x k ∈ PSlice k m ∧ ∀ j : ℕ, k < j → x j ∉ P j := by
  simp only [SSlice, Set.mem_setOf_eq, mem_SLevel_iff, PSlice]
  tauto

lemma isConnected_SSlice (k : ℕ) (m : ZMod (2 ^ k)) : IsConnected (SSlice k m) := by
  let T : ∀ j : ℕ, Set (Y j) := fun j =>
    if h : j = k then h ▸ PSlice k m else if k < j then (P j)ᶜ else Set.univ
  have heq : SSlice k m = Set.univ.pi T := by
    ext x
    simp only [mem_SSlice_iff, Set.mem_pi, Set.mem_univ, forall_true_left, T]
    constructor
    · rintro ⟨hk, hgt⟩ j
      by_cases hj : j = k
      · subst hj; simpa using hk
      · simp only [hj, ↓reduceDIte]
        split_ifs with hlt
        · exact hgt j hlt
        · trivial
    · intro h
      refine ⟨?_, fun j hlt => ?_⟩
      · simpa using h k
      · have hne : j ≠ k := ne_of_gt hlt
        have hj := h j
        simp only [hne, ↓reduceDIte, hlt, ↓reduceIte] at hj
        exact hj
  rw [heq]
  have hTconn : ∀ j, IsConnected (T j) := fun j => by
    dsimp only [T]
    by_cases hj : j = k
    · subst hj; simpa using isConnected_PSlice j m
    · simp only [hj, ↓reduceDIte]
      split_ifs
      · exact isConnected_Y_compl_P_clean j
      · exact isConnected_Y j
  refine ⟨?_, isPreconnected_univ_pi fun j => (hTconn j).isPreconnected⟩
  exact ⟨fun j => (hTconn j).nonempty.some, fun j _ => (hTconn j).nonempty.some_mem⟩

lemma SSlice_open_in_SLevel (k : ℕ) (m : ZMod (2 ^ k)) :
    ∃ U : Set X, IsOpen U ∧ SLevel k ∩ U = SSlice k m := by
  have hfin : (roots k \ {step k m}).Finite := (roots_finite k).diff
  let V : Set S1 := (roots k \ {step k m})ᶜ
  have hVo : IsOpen V := hfin.isClosed.isOpen_compl
  refine ⟨(fun x : X => (x k).1.1) ⁻¹' V,
    hVo.preimage (continuous_fst.comp (continuous_subtype_val.comp (continuous_apply k))), ?_⟩
  ext x
  simp only [Set.mem_inter_iff, Set.mem_preimage, SSlice, Set.mem_setOf_eq, V, Set.mem_compl_iff,
    Set.mem_diff, Set.mem_singleton_iff, not_and, not_not]
  constructor
  · rintro ⟨hx, hV⟩
    have hxR : (x k).1.1 ∈ roots k := by
      have hkP : x k ∈ P k := (mem_SLevel_iff k x).mp hx |>.1
      rcases mem_P_iff_exists_slice.mp hkP with ⟨m', hm', _⟩
      exact ⟨m', hm'.symm⟩
    exact ⟨hx, hV hxR⟩
  · rintro ⟨hx, hm⟩
    exact ⟨hx, fun _ => hm⟩

lemma SLevel_eq_iUnion_SSlice (k : ℕ) : SLevel k = ⋃ m : ZMod (2 ^ k), SSlice k m := by
  ext x
  simp only [Set.mem_iUnion, SSlice, Set.mem_setOf_eq]
  constructor
  · intro hx
    have hkP : x k ∈ P k := (mem_SLevel_iff k x).mp hx |>.1
    rcases mem_P_iff_exists_slice.mp hkP with ⟨m, hm, _⟩
    exact ⟨m, hx, hm⟩
  · rintro ⟨_, hx, _⟩; exact hx

lemma homeomorph_maps_SSlice (e : X ≃ₜ X) (k : ℕ) (m : ZMod (2 ^ k)) :
    ∃! m' : ZMod (2 ^ k), e '' SSlice k m = SSlice k m' := by
  have heS : ∀ x, e x ∈ SLevel k ↔ x ∈ SLevel k := fun x => by
    simp only [SLevel, Set.mem_setOf_eq, hasBase_homeomorph e]
  have himg_sub : e '' SSlice k m ⊆ SLevel k := by
    rintro _ ⟨x, hx, rfl⟩
    exact (heS x).mpr hx.1
  have himg_conn : IsConnected (e '' SSlice k m) :=
    (isConnected_SSlice k m).image e e.continuous.continuousOn
  rcases himg_conn.nonempty with ⟨y₀, hy₀⟩
  have hy₀S : y₀ ∈ SLevel k := himg_sub hy₀
  rw [SLevel_eq_iUnion_SSlice] at hy₀S
  rcases Set.mem_iUnion.mp hy₀S with ⟨m', hy₀m'⟩
  have hsub : e '' SSlice k m ⊆ SSlice k m' := by
    obtain ⟨U, hUo, hUeq⟩ := SSlice_open_in_SLevel k m'
    let V := ⋃ r ∈ ({m'}ᶜ : Set (ZMod (2 ^ k))), (SSlice_open_in_SLevel k r).choose
    have hVopen : IsOpen V := isOpen_biUnion fun r _ => (SSlice_open_in_SLevel k r).choose_spec.1
    have hcov : e '' SSlice k m ⊆ U ∪ V := by
      intro y hy
      have hyS : y ∈ SLevel k := himg_sub hy
      rw [SLevel_eq_iUnion_SSlice] at hyS
      rcases Set.mem_iUnion.mp hyS with ⟨r, hyr⟩
      by_cases hr : r = m'
      · subst hr
        left
        exact (hUeq.symm ▸ hyr).2
      · right
        exact Set.mem_iUnion₂.mpr ⟨r, hr, ((SSlice_open_in_SLevel k r).choose_spec.2.symm ▸ hyr).2⟩
    have hdisj : (e '' SSlice k m) ∩ (U ∩ V) = ∅ := by
      ext y
      simp only [Set.mem_inter_iff, Set.mem_empty_iff_false, iff_false, not_and]
      intro hy hyU hyV
      have hyS : y ∈ SLevel k := himg_sub hy
      have hym' : y ∈ SSlice k m' := hUeq ▸ ⟨hyS, hyU⟩
      rcases Set.mem_iUnion₂.mp hyV with ⟨r, hrm', hyVr⟩
      have hyr : y ∈ SSlice k r := (SSlice_open_in_SLevel k r).choose_spec.2 ▸ ⟨hyS, hyVr⟩
      exact hrm' (step_injective k (hym'.2.symm.trans hyr.2)).symm
    rcases isPreconnected_subset_or himg_conn.isPreconnected hUo hVopen hcov hdisj with hUside | hVside
    · intro y hy
      exact hUeq ▸ ⟨himg_sub hy, hUside hy⟩
    · exfalso
      have hy₀U : y₀ ∈ U := (hUeq.symm ▸ hy₀m').2
      have hy₀V : y₀ ∈ V := hVside hy₀
      have : y₀ ∈ (e '' SSlice k m) ∩ (U ∩ V) := ⟨hy₀, hy₀U, hy₀V⟩
      rw [hdisj] at this
      exact this
  have hsub_back : e.symm '' SSlice k m' ⊆ SSlice k m := by
    have heS' : ∀ x, e.symm x ∈ SLevel k ↔ x ∈ SLevel k := fun x => by
      simp only [SLevel, Set.mem_setOf_eq, hasBase_homeomorph e.symm]
    have himg'_sub : e.symm '' SSlice k m' ⊆ SLevel k := by
      rintro _ ⟨x, hx, rfl⟩; exact (heS' x).mpr hx.1
    have himg'_conn : IsConnected (e.symm '' SSlice k m') :=
      (isConnected_SSlice k m').image e.symm e.symm.continuous.continuousOn
    obtain ⟨x₀, hx₀⟩ := (isConnected_SSlice k m).nonempty
    have hx₀_in : x₀ ∈ e.symm '' SSlice k m' :=
      ⟨e x₀, hsub ⟨x₀, hx₀, rfl⟩, e.symm_apply_apply x₀⟩
    obtain ⟨U, hUo, hUeq⟩ := SSlice_open_in_SLevel k m
    let V := ⋃ r ∈ ({m}ᶜ : Set (ZMod (2 ^ k))), (SSlice_open_in_SLevel k r).choose
    have hVopen : IsOpen V := isOpen_biUnion fun r _ => (SSlice_open_in_SLevel k r).choose_spec.1
    have hcov : e.symm '' SSlice k m' ⊆ U ∪ V := by
      intro y hy
      have hyS : y ∈ SLevel k := himg'_sub hy
      rw [SLevel_eq_iUnion_SSlice] at hyS
      rcases Set.mem_iUnion.mp hyS with ⟨r, hyr⟩
      by_cases hr : r = m
      · subst hr; left; exact (hUeq.symm ▸ hyr).2
      · right; exact Set.mem_iUnion₂.mpr ⟨r, hr, ((SSlice_open_in_SLevel k r).choose_spec.2.symm ▸ hyr).2⟩
    have hdisj : (e.symm '' SSlice k m') ∩ (U ∩ V) = ∅ := by
      ext y
      simp only [Set.mem_inter_iff, Set.mem_empty_iff_false, iff_false, not_and]
      intro hy hyU hyV
      have hyS : y ∈ SLevel k := himg'_sub hy
      have hym : y ∈ SSlice k m := hUeq ▸ ⟨hyS, hyU⟩
      rcases Set.mem_iUnion₂.mp hyV with ⟨r, hrm, hyVr⟩
      have hyr : y ∈ SSlice k r := (SSlice_open_in_SLevel k r).choose_spec.2 ▸ ⟨hyS, hyVr⟩
      exact hrm (step_injective k (hym.2.symm.trans hyr.2)).symm
    rcases isPreconnected_subset_or himg'_conn.isPreconnected hUo hVopen hcov hdisj with hUside | hVside
    · intro y hy; exact hUeq ▸ ⟨himg'_sub hy, hUside hy⟩
    · exfalso
      have hx₀U : x₀ ∈ U := (hUeq.symm ▸ hx₀).2
      have hx₀V : x₀ ∈ V := hVside hx₀_in
      have : x₀ ∈ (e.symm '' SSlice k m') ∩ (U ∩ V) := ⟨hx₀_in, hx₀U, hx₀V⟩
      rw [hdisj] at this; exact this
  have heq_img : e '' SSlice k m = SSlice k m' := by
    apply Set.Subset.antisymm hsub
    intro y hy
    exact ⟨e.symm y, hsub_back ⟨y, hy, rfl⟩, e.apply_symm_apply y⟩
  refine ⟨m', heq_img, fun m'' hm'' => ?_⟩
  have hsame : SSlice k m'' = SSlice k m' := hm''.symm.trans heq_img
  rcases (isConnected_SSlice k m'').nonempty with ⟨z, hz⟩
  have hz' : z ∈ SSlice k m' := hsame ▸ hz
  exact step_injective k (hz.2.symm.trans hz'.2)

/-! ### 7. Divisibility of `Prufer2` and No Free Action on `X` -/

lemma prufer2_divisible (N : ℕ) (hN : 0 < N) (g : OMA.S_mo_187968.Prufer2) :
    ∃ u : OMA.S_mo_187968.Prufer2, N • u = g := by
  let a : ℕ := N.factorization 2
  let b : ℕ := N / 2 ^ a
  have hpow_dvd : 2 ^ a ∣ N := Nat.ordProj_dvd N 2
  have hNab : 2 ^ a * b = N := Nat.mul_div_cancel' hpow_dvd
  have hb_odd : Nat.Coprime b 2 := by
    have hnot : ¬ (2 ∣ b) := by
      intro h2b
      have h1 : 2 ^ (a + 1) ∣ N := by
        rw [pow_succ, ← hNab]
        exact mul_dvd_mul_left (2 ^ a) h2b
      have h2 := (Nat.Prime.pow_dvd_iff_le_factorization Nat.prime_two hN.ne').mp h1
      omega
    exact ((Nat.Prime.coprime_iff_not_dvd Nat.prime_two).mpr hnot).symm
  rcases g with ⟨q, hq⟩
  rcases AddCommGroup.mem_primaryComponent.mp hq with ⟨r, hr⟩
  obtain ⟨x, rfl⟩ := QuotientAddGroup.mk_surjective q
  let y : ℝ := x / ((2 ^ a : ℕ) : ℝ)
  let q₁ : S1 := (y : S1)
  have hq₁_pow : (2 ^ a) • q₁ = (x : S1) := by
    change (2 ^ a) • (QuotientAddGroup.mk y : S1) = QuotientAddGroup.mk x
    rw [← QuotientAddGroup.mk_nsmul, nsmul_eq_mul]
    have hpos : ((2 ^ a : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (pow_ne_zero a (by norm_num))
    have hmul : ((2 ^ a : ℕ) : ℝ) * y = x := mul_div_cancel₀ x hpos
    rw [hmul]
  have hq₁_mem : q₁ ∈ AddCommGroup.primaryComponent S1 2 := by
    rw [AddCommGroup.mem_primaryComponent]
    refine ⟨r + a, ?_⟩
    rw [add_comm r a, pow_add, mul_nsmul, hq₁_pow]
    exact hr
  let u₁ : OMA.S_mo_187968.Prufer2 := ⟨q₁, hq₁_mem⟩
  have hu₁_2a : (2 ^ a) • u₁ = ⟨(x : S1), hq⟩ := Subtype.ext hq₁_pow
  have hu₁_ord : (2 ^ (r + a)) • u₁ = 0 := by
    apply Subtype.ext
    change (2 ^ (r + a)) • q₁ = 0
    rw [add_comm r a, pow_add, mul_nsmul, hq₁_pow]
    exact hr
  have hcop : Nat.Coprime b (2 ^ (r + a)) := hb_odd.pow_right (r + a)
  have hbez : (b : ℤ) * Nat.gcdA b (2 ^ (r + a)) + (2 ^ (r + a) : ℤ) * Nat.gcdB b (2 ^ (r + a)) = 1 := by
    have := Nat.gcd_eq_gcd_ab b (2 ^ (r + a))
    rw [hcop.gcd_eq_one] at this
    exact this.symm
  let u : OMA.S_mo_187968.Prufer2 := (Nat.gcdA b (2 ^ (r + a))) • u₁
  refine ⟨u, ?_⟩
  have hbu : b • u = u₁ := by
    rw [← natCast_zsmul]
    change (b : ℤ) • ((Nat.gcdA b (2 ^ (r + a))) • u₁) = u₁
    rw [← mul_zsmul]
    have h1 : ((b : ℤ) * Nat.gcdA b (2 ^ (r + a))) = 1 - (Nat.gcdB b (2 ^ (r + a))) * ((2 ^ (r + a) : ℕ) : ℤ) := by
      push_cast; linarith
    rw [h1, sub_zsmul, one_zsmul, mul_zsmul, natCast_zsmul, hu₁_ord, zsmul_zero, neg_zero, add_zero]
  rw [← hNab, mul_comm (2 ^ a) b, mul_nsmul, hbu, hu₁_2a]

lemma prufer2_exists_ne_zero : ∃ g : OMA.S_mo_187968.Prufer2, g ≠ 0 := by
  let q : S1 := ((1 / 2 : ℝ) : S1)
  have hqmem : q ∈ AddCommGroup.primaryComponent S1 2 := by
    rw [AddCommGroup.mem_primaryComponent]
    refine ⟨1, ?_⟩
    change (2 ^ 1) • (QuotientAddGroup.mk (1 / 2 : ℝ) : S1) = 0
    rw [← QuotientAddGroup.mk_nsmul, nsmul_eq_mul]
    have : ((2 ^ 1 : ℕ) : ℝ) * (1 / 2 : ℝ) = (1 : ℝ) := by norm_num
    rw [this]
    exact AddCircle.coe_period (1 : ℝ)
  refine ⟨⟨q, hqmem⟩, ?_⟩
  intro h0
  have hq0 : q = 0 := congrArg Subtype.val h0
  change (QuotientAddGroup.mk (1 / 2 : ℝ) : S1) = QuotientAddGroup.mk (0 : ℝ) at hq0
  rw [QuotientAddGroup.eq, AddSubgroup.mem_zmultiples_iff] at hq0
  rcases hq0 with ⟨z, hz⟩
  rw [zsmul_eq_mul, mul_one] at hz
  have h1 : (z : ℝ) < 0 := by linarith
  have h2 : (-1 : ℝ) < (z : ℝ) := by linarith
  have h1' : z < 0 := by exact_mod_cast h1
  have h2' : -1 < z := by exact_mod_cast h2
  omega

def vStar : X := fun k => yBase k

lemma vStar_mem_closure_SSlice_zero (k : ℕ) : vStar ∈ closure (SSlice k 0) := by
  let tSeq : ℕ → I := fun n => ⟨1 / ((n : ℝ) + 1), by positivity, by
    rw [div_le_one (by positivity)]; linarith⟩
  let seq : ℕ → X := fun n =>
    Function.update vStar k ⟨(0, coneMk (tSeq n) Alex.infty), Or.inr ⟨0, step_zero k⟩⟩
  have hmem : ∀ n, seq n ∈ SSlice k 0 := fun n => by
    rw [mem_SSlice_iff]
    refine ⟨?_, fun j hj => ?_⟩
    · change (Function.update vStar k ⟨(0, coneMk (tSeq n) Alex.infty), Or.inr ⟨0, step_zero k⟩⟩ k).1.1 = step k 0 ∧
        (Function.update vStar k ⟨(0, coneMk (tSeq n) Alex.infty), Or.inr ⟨0, step_zero k⟩⟩ k).1.2 ∈ coneTail (Tower (k + 1))
      rw [Function.update_self]
      refine ⟨(step_zero k).symm, ⟨tSeq n, ?_, rfl⟩⟩
      change (0 : ℝ) < 1 / ((n : ℝ) + 1)
      positivity
    · have hne : j ≠ k := ne_of_gt hj
      change Function.update vStar k _ j ∉ P j
      rw [Function.update_of_ne hne]
      exact yBase_not_mem_P j
  have htend : Tendsto seq atTop (𝓝 vStar) := by
    rw [tendsto_pi_nhds]
    intro j
    by_cases hj : j = k
    · subst hj
      have hfn : (fun n => seq n j) = fun n =>
          (⟨(0, coneMk (tSeq n) Alex.infty), Or.inr ⟨0, step_zero j⟩⟩ : Y j) := by
        funext n; exact Function.update_self j _ vStar
      rw [hfn]
      change Tendsto _ atTop (𝓝 (yBase j))
      rw [tendsto_subtype_rng]
      refine tendsto_const_nhds.prodMk_nhds ?_
      have htendI : Tendsto tSeq atTop (𝓝 zeroI) := by
        rw [tendsto_subtype_rng]
        change Tendsto (fun n : ℕ => 1 / ((n : ℝ) + 1)) atTop (𝓝 (0 : ℝ))
        exact tendsto_one_div_add_atTop_nhds_zero_nat
      have hcont : Continuous (fun t : I => coneMk t (Alex.infty : Alex (Tower (j + 1)))) :=
        continuous_coneMk.comp (Continuous.prodMk continuous_id continuous_const)
      exact (hcont.tendsto zeroI).comp htendI
    · have hfn : (fun n => seq n j) = fun _ => vStar j := by
        funext n; exact Function.update_of_ne hj _ vStar
      rw [hfn]
      exact tendsto_const_nhds
  exact mem_closure_of_tendsto htend (Eventually.of_forall hmem)

lemma no_free_prufer2_action :
    ¬ ∃ a : AddAction OMA.S_mo_187968.Prufer2 X,
        OMA.S_mo_187968.IsFreeAction OMA.S_mo_187968.Prufer2 X a := by
  rintro ⟨a, hcont, hfree⟩
  let _ := a
  let homeo : OMA.S_mo_187968.Prufer2 → (X ≃ₜ X) := fun g =>
    { toFun := fun x => g +ᵥ x
      invFun := fun x => (-g) +ᵥ x
      left_inv := fun x => by simp [← add_vadd]
      right_inv := fun x => by simp [← add_vadd]
      continuous_toFun := hcont g
      continuous_invFun := hcont (-g) }
  have hfixSlice : ∀ (k : ℕ) (g : OMA.S_mo_187968.Prufer2),
      (homeo g) '' SSlice k 0 = SSlice k 0 := by
    intro k g
    have : NeZero (2 ^ k) := ⟨pow_ne_zero k (by norm_num)⟩
    let actMap : OMA.S_mo_187968.Prufer2 → ZMod (2 ^ k) → ZMod (2 ^ k) := fun h m =>
      (homeomorph_maps_SSlice (homeo h) k m).choose
    have hactSpec : ∀ h m, (homeo h) '' SSlice k m = SSlice k (actMap h m) := fun h m =>
      (homeomorph_maps_SSlice (homeo h) k m).choose_spec.1
    have hactUniq : ∀ h m m', (homeo h) '' SSlice k m = SSlice k m' → actMap h m = m' :=
      fun h m m' heq => ((homeomorph_maps_SSlice (homeo h) k m).choose_spec.2 m' heq).symm
    have hactZero : ∀ m, actMap 0 m = m := fun m => by
      apply hactUniq
      ext x
      simp [homeo]
    have hactAdd : ∀ h₁ h₂ m, actMap (h₁ + h₂) m = actMap h₁ (actMap h₂ m) := fun h₁ h₂ m => by
      apply hactUniq
      have hcomp : (homeo (h₁ + h₂) : X → X) = (homeo h₁) ∘ (homeo h₂) := by
        funext x; simp [homeo, add_vadd]
      rw [hcomp, Set.image_comp, hactSpec h₂ m, hactSpec h₁]
    let permOf : OMA.S_mo_187968.Prufer2 → Equiv.Perm (ZMod (2 ^ k)) := fun h =>
      { toFun := actMap h
        invFun := actMap (-h)
        left_inv := fun m => by rw [← hactAdd, neg_add_cancel, hactZero]
        right_inv := fun m => by rw [← hactAdd, add_neg_cancel, hactZero] }
    have hperm_add : ∀ h₁ h₂, permOf (h₁ + h₂) = permOf h₁ * permOf h₂ := fun h₁ h₂ => by
      ext m; exact hactAdd h₁ h₂ m
    have hperm_nsmul : ∀ (n : ℕ) (h : OMA.S_mo_187968.Prufer2),
        permOf (n • h) = (permOf h) ^ n := by
      intro n h
      induction n with
      | zero =>
          ext m; simp [permOf, hactZero]
      | succ n ih =>
          rw [succ_nsmul, hperm_add, ih, pow_succ]
    let N : ℕ := Fintype.card (Equiv.Perm (ZMod (2 ^ k)))
    have hNpos : 0 < N := Fintype.card_pos
    obtain ⟨u, hu⟩ := prufer2_divisible N hNpos g
    have hperm1 : permOf g = 1 := by
      rw [← hu, hperm_nsmul]
      exact pow_card_eq_one
    have h0 : actMap g 0 = 0 := congrArg (fun σ : Equiv.Perm (ZMod (2 ^ k)) => σ 0) hperm1
    rw [hactSpec g 0, h0]
  obtain ⟨g₀, hg₀⟩ := prufer2_exists_ne_zero
  have hvStar_base : HasBase X vStar (Tower 0) := by
    rw [hasBase_X_iff]
    intro j _
    exact yBase_not_mem_P j
  have hgvStar_base : HasBase X (g₀ +ᵥ vStar) (Tower 0) :=
    (hasBase_homeomorph (homeo g₀)).mpr hvStar_base
  have hgvStar_notP : ∀ k : ℕ, (g₀ +ᵥ vStar) k ∉ P k := by
    rw [hasBase_X_iff] at hgvStar_base
    intro k
    exact hgvStar_base k (Nat.zero_le k)
  have hfix : g₀ +ᵥ vStar = vStar := by
    funext k
    have hcl : g₀ +ᵥ vStar ∈ closure (SSlice k 0) := by
      have h1 : (homeo g₀) vStar ∈ (homeo g₀) '' closure (SSlice k 0) :=
        ⟨vStar, vStar_mem_closure_SSlice_zero k, rfl⟩
      rw [(homeo g₀).image_closure] at h1
      rwa [hfixSlice k g₀] at h1
    have hproj : (g₀ +ᵥ vStar) k ∈ closure (PSlice k 0) := by
      have hmem : (fun x : X => x k) (g₀ +ᵥ vStar) ∈ (fun x : X => x k) '' closure (SSlice k 0) :=
        ⟨g₀ +ᵥ vStar, hcl, rfl⟩
      have hsub := image_closure_subset_closure_image (continuous_apply k) (s := SSlice k 0)
      have himg : (fun x : X => x k) '' SSlice k 0 ⊆ PSlice k 0 := by
        rintro _ ⟨x, hx, rfl⟩
        exact ((mem_SSlice_iff k 0 x).mp hx).1
      exact (closure_mono himg) (hsub hmem)
    have hmemU := closure_PSlice_zero k hproj
    rcases hmemU with hPS | hbase
    · exfalso
      exact hgvStar_notP k hPS.2
    · exact hbase
  exact hfree g₀ hg₀ vStar hfix

end MO187968

theorem OMA.disproof : ¬ (type_of% @OMA.S_mo_187968.main) := by
  intro hmain
  have h := hmain MO187968.X (fun n => ⟨MO187968.xAction n, MO187968.isFree_xAction n⟩)
  exact MO187968.no_free_prufer2_action h
