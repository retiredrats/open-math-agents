import OMAReductions.R_piercing_the_chessboard_n_minus_1_lines_R1

-- Credit: @retiredrats
-- Agent: codex
-- Model: gpt-6.3-astra
-- Parent lattice-width formulation by @sturdy4days.
-- Corner deletion is related to Alkauskas, arXiv:2611.12329.
--
-- Reduce the unrestricted lower bound to two discrete coloring obstructions.
-- Only the values on {0,...,d} squared matter. Labels lie in {0,...,d-2}.
-- Monotone classes alone lose the metric information. Here each triple
-- satisfies a strict determinant test and every segment between equally
-- colored cells has no later label. All smaller squares obey the palette
-- bounds. Either a complete diagonal is labeled zero, or the four corners
-- have four distinct labels. Both coloring obstructions remain open.

namespace OMA.R_piercing_the_chessboard_n_minus_1_lines_R1_H2_R1

/- A discrete direction test. A strictly positive integral step in both
coordinates cannot have projection smaller than the width in that quadrant. -/
lemma positive_step (A B u v : ℤ) (ha : 0 ≤ A) (hb : 0 ≤ B)
    (hu : 1 ≤ u) (hv : 1 ≤ v) : A+B ≤ A*u+B*v := by
  exact add_le_add (le_mul_of_one_le_right ha hu) (le_mul_of_one_le_right hb hv)

/-- A color is nondecreasing or nonincreasing in the two grid coordinates.
This includes vertical and horizontal lines. -/
lemma two_orders (S : Finset (ℕ × ℕ)) (A B : ℤ)
    (h : ∀ p ∈ S, ∀ q ∈ S, A * ((p.1 : ℤ) - q.1) + B * ((p.2 : ℤ) - q.2) < |A| + |B|) :
    (∀ p ∈ S, ∀ q ∈ S, p.1 < q.1 → p.2 ≤ q.2) ∨
    (∀ p ∈ S, ∀ q ∈ S, p.1 < q.1 → q.2 ≤ p.2) := by
  rcases le_total 0 A with ha | ha <;> rcases le_total 0 B with hb | hb
  · right
    intro p hp q hq h1
    by_contra h2
    have hh := h q hq p hp
    rw [abs_of_nonneg ha, abs_of_nonneg hb] at hh
    exact (not_le.mpr hh) (positive_step A B _ _ ha hb (by omega) (by omega))
  · left
    intro p hp q hq h1
    by_contra h2
    have hh := h q hq p hp
    rw [abs_of_nonneg ha, abs_of_nonpos hb] at hh
    have hw := positive_step A (-B) ((q.1 : ℤ) - p.1) ((p.2 : ℤ) - q.2)
      ha (neg_nonneg.mpr hb) (by omega) (by omega)
    linarith only [hh, hw]
  · left
    intro p hp q hq h1
    by_contra h2
    have hh := h p hp q hq
    rw [abs_of_nonpos ha, abs_of_nonneg hb] at hh
    have hw := positive_step (-A) B ((q.1 : ℤ) - p.1) ((p.2 : ℤ) - q.2)
      (neg_nonneg.mpr ha) hb (by omega) (by omega)
    linarith only [hh, hw]
  · right
    intro p hp q hq h1
    by_contra h2
    have hh := h p hp q hq
    rw [abs_of_nonpos ha, abs_of_nonpos hb] at hh
    have hw := positive_step (-A) (-B) ((q.1 : ℤ) - p.1) ((q.2 : ℤ) - p.2)
      (neg_nonneg.mpr ha) (neg_nonneg.mpr hb) (by omega) (by omega)
    linarith only [hh, hw]

/- Multiply the determinant by each component of the normal and express it
as a difference of two projections. The lost unit in each integral width
inequality supplies strictness, including vertical and horizontal segments. -/
lemma discrete_area (A B x y u v : ℤ)
    (hD : 0 < |A| + |B|)
    (ha : |A*x + B*y| < |A| + |B|) (hb : |A*u + B*v| < |A| + |B|)
    (hn : 0 < |x| + |y| + (|u| + |v|)) :
    |x*v-y*u| < |x| + |y| + (|u| + |v|) := by
  let D := |A| + |B|
  have h₁ : |A| * |x*v-y*u| ≤ |A*x+B*y| * |v| + |A*u+B*v| * |y| := by
    rw [← abs_mul, ← abs_mul, ← abs_mul, show A*(x*v-y*u) =
      (A*x+B*y)*v - (A*u+B*v)*y by ring]
    exact abs_sub _ _
  have h₂ : |B| * |x*v-y*u| ≤ |A*u+B*v| * |x| + |A*x+B*y| * |u| := by
    rw [← abs_mul, ← abs_mul, ← abs_mul, show B*(x*v-y*u) =
      (A*u+B*v)*x - (A*x+B*y)*u by ring]
    exact abs_sub _ _
  apply lt_of_mul_lt_mul_left (a := D) _ hD.le
  have h₃ : |A*x+B*y| ≤ D-1 := by unfold D; omega
  have h₄ : |A*u+B*v| ≤ D-1 := by unfold D; omega
  have h₅ := mul_le_mul_of_nonneg_right h₃ (add_nonneg (abs_nonneg u) (abs_nonneg v))
  have h₆ := mul_le_mul_of_nonneg_right h₄ (add_nonneg (abs_nonneg x) (abs_nonneg y))
  unfold D at *
  linarith only [h₁,h₂,h₅,h₆,hn]

lemma triple_bound (S : Finset (ℕ × ℕ)) (A B : ℤ)
    (hD : 0 < |A| + |B|)
    (h : ∀ p ∈ S, ∀ q ∈ S, A * ((p.1 : ℤ) - q.1) + B * ((p.2 : ℤ) - q.2) < |A| + |B|)
    (p q r : ℕ × ℕ) (hp : p ∈ S) (hq : q ∈ S) (hr : r ∈ S) (hne : p ≠ r) :
    |((p.1 : ℤ) - q.1) * ((r.2 : ℤ) - q.2) -
        ((p.2 : ℤ) - q.2) * ((r.1 : ℤ) - q.1)| <
      |(p.1 : ℤ) - q.1| + |(p.2 : ℤ) - q.2| +
        (|(r.1 : ℤ) - q.1| + |(r.2 : ℤ) - q.2|) := by
  have step : ∀ u ∈ S, |A * ((u.1 : ℤ) - q.1) + B * ((u.2 : ℤ) - q.2)| < |A| + |B| := by
    intro u hu
    exact abs_lt.mpr ⟨by linarith only [h q hq u hu], h u hu q hq⟩
  apply discrete_area A B _ _ _ _ hD (step p hp) (step r hr)
  have hd : p.1 ≠ r.1 ∨ p.2 ≠ r.2 := by
    by_contra! hh
    exact hne (Prod.ext hh.1 hh.2)
  have h₁ := abs_sub_le (p.1 : ℤ) q.1 r.1
  have h₂ := abs_sub_le (p.2 : ℤ) q.2 r.2
  rw [abs_sub_comm (q.1 : ℤ) r.1] at h₁
  rw [abs_sub_comm (q.2 : ℤ) r.2] at h₂
  rcases hd with hx | hy
  · have hx' : 0 < |(p.1 : ℤ) - r.1| := abs_pos.mpr (by omega)
    linarith only [h₁, hx', abs_nonneg ((p.2 : ℤ) - q.2), abs_nonneg ((r.2 : ℤ) - q.2)]
  · have hy' : 0 < |(p.2 : ℤ) - r.2| := abs_pos.mpr (by omega)
    linarith only [h₂, hy', abs_nonneg ((p.1 : ℤ) - q.1), abs_nonneg ((r.1 : ℤ) - q.1)]

/-- Disjointify the cover by choosing just one witness at every cell. -/
lemma choose_labels (s : Finset (ℕ × ℕ)) (F : Finset (Finset (ℕ × ℕ)))
    (h : ∀ p ∈ s, ∃ S ∈ F, p ∈ S) :
    ∃ c : (ℕ × ℕ) → ℕ, (s.image c).card ≤ F.card ∧
      ∀ i ∈ s.image c, ∃ S ∈ F, ∀ p ∈ s, c p = i → p ∈ S := by
  classical
  let f : ↥s → ↥F := fun p =>
    ⟨Classical.choose (h p.1 p.2), (Classical.choose_spec (h p.1 p.2)).1⟩
  have hf (p : ↥s) : p.val ∈ (f p).val := (Classical.choose_spec (h p.1 p.2)).2
  let c := fun p => if hp : p ∈ s then (F.equivFin (f ⟨p,hp⟩)).val else 0
  have hc {p} (hp : p ∈ s) : c p = (F.equivFin (f ⟨p,hp⟩)).val := dif_pos hp
  refine ⟨c, ?_, ?_⟩
  · have sub : s.image c ⊆ Finset.range F.card := by
      intro i hi
      obtain ⟨p,hp,rfl⟩ := Finset.mem_image.mp hi
      rw [Finset.mem_range, hc hp]
      exact (F.equivFin (f ⟨p,hp⟩)).isLt
    simpa using Finset.card_le_card sub
  · intro i hi
    obtain ⟨q,hq,rfl⟩ := Finset.mem_image.mp hi
    refine ⟨(f ⟨q,hq⟩).val, (f ⟨q,hq⟩).property, ?_⟩
    intro p hp he
    rw [hc hp, hc hq] at he
    have eq := F.equivFin.injective (Fin.ext he)
    rw [← eq]
    exact hf ⟨p,hp⟩

lemma nest_square {x y w a b d : ℕ} (hx : a ≤ x) (hx' : x+w ≤ a+d)
    (hy : b ≤ y) (hy' : y+w ≤ b+d) :
    Finset.Icc x (x+w) ×ˢ Finset.Icc y (y+w) ⊆
      Finset.Icc a (a+d) ×ˢ Finset.Icc b (b+d) := by
  intro p hp
  simp only [Finset.mem_product, Finset.mem_Icc] at hp ⊢
  omega

/-- A crop retaining all but one row and one column sees every color.
The conclusion holds separately at all four corners. -/
lemma full_crops (a b d : ℕ) (hd : 3 ≤ d) (c : (ℕ × ℕ) → ℕ) :
    let box (x y w : ℕ) := Finset.Icc x (x+w) ×ˢ Finset.Icc y (y+w)
    let s := box a b d
    (s.image c).card < d →
    (∀ w : ℕ, 2 ≤ w → w < d → ∀ x y : ℕ,
        a ≤ x → x+w ≤ a+d → b ≤ y → y+w ≤ b+d →
        w ≤ ((box x y w).image c).card) →
    (s.image c).card = d-1 ∧
      ∀ x y : ℕ, a ≤ x → x ≤ a+1 → b ≤ y → y ≤ b+1 →
      (box x y (d-1)).image c = s.image c := by
  intro box s hsmall hmin
  have same (x y : ℕ) (hx : a ≤ x) (hx' : x ≤ a+1) (hy : b ≤ y) (hy' : y ≤ b+1) :
      (box x y (d-1)).image c = s.image c := by
    have H : box x y (d-1) ⊆ s := nest_square hx (by omega) hy (by omega)
    apply Finset.eq_of_subset_of_card_le (Finset.image_mono c H)
    have h := hmin (d-1) (by omega) (by omega) x y hx (by omega) hy (by omega)
    omega
  refine ⟨?_, same⟩
  have h := hmin (d-1) (by omega) (by omega) a b le_rfl (by omega) le_rfl (by omega)
  rw [same a b le_rfl (by omega) le_rfl (by omega)] at h
  omega

/-- A single color cannot contain both types of strict pairs. -/
lemma start_size (a b d : ℕ) (hd : 2 ≤ d) (c : (ℕ × ℕ) → ℕ) :
    let s := Finset.Icc a (a+d) ×ˢ Finset.Icc b (b+d)
    let up (i : ℕ) := ∀ p ∈ s, ∀ q ∈ s, c p = i → c q = i → p.1 < q.1 → p.2 ≤ q.2
    let down (i : ℕ) := ∀ p ∈ s, ∀ q ∈ s, c p = i → c q = i → p.1 < q.1 → q.2 ≤ p.2
    (s.image c).card < d → (∀ i ∈ s.image c, up i ∨ down i) → 3 ≤ d := by
  intro s up down hsmall hmono
  by_contra! hd'
  have h0 : (a,b) ∈ s := by
    simp only [s, Finset.mem_product, Finset.mem_Icc]
    omega
  have h1 : (a+d,b+d) ∈ s := by
    simp only [s, Finset.mem_product, Finset.mem_Icc]
    omega
  have h2 : (a,b+d) ∈ s := by
    simp only [s, Finset.mem_product, Finset.mem_Icc]
    omega
  have h3 : (a+d,b) ∈ s := by
    simp only [s, Finset.mem_product, Finset.mem_Icc]
    omega
  have he := Finset.card_le_one.mp (show (s.image c).card ≤ 1 by omega)
  have hc := Finset.mem_image_of_mem c h0
  have eq (q) (hq : q ∈ s) := he (c q) (Finset.mem_image_of_mem c hq) _ hc
  rcases hmono _ hc with hu | hl
  · have bad := hu _ h2 _ h3 (eq _ h2) (eq _ h3) (by dsimp; omega)
    dsimp at bad
    omega
  · have bad := hl _ h0 _ h1 rfl (eq _ h1) (by dsimp; omega)
    dsimp at bad
    omega

/-- The direction of any corner color is forced. For example, a color
at the southwest corner must reappear strictly to the northeast.
The corner deletion argument is related to the extremal cover argument
of Alkauskas, arXiv:2611.12329. Here it applies to arbitrary crops
after disjointifying the cover. -/
lemma forced_corners (a b d : ℕ) (hd : 3 ≤ d) (c : (ℕ × ℕ) → ℕ) :
    let box (x y w : ℕ) := Finset.Icc x (x+w) ×ˢ Finset.Icc y (y+w)
    let s := box a b d
    let up (i : ℕ) := ∀ p ∈ s, ∀ q ∈ s, c p = i → c q = i → p.1 < q.1 → p.2 ≤ q.2
    let down (i : ℕ) := ∀ p ∈ s, ∀ q ∈ s, c p = i → c q = i → p.1 < q.1 → q.2 ≤ p.2
    (∀ x y : ℕ, a ≤ x → x ≤ a+1 → b ≤ y → y ≤ b+1 →
      (box x y (d-1)).image c = s.image c) →
    ¬ down (c (a,b)) ∧ ¬ down (c (a+d,b+d)) ∧
      ¬ up (c (a,b+d)) ∧ ¬ up (c (a+d,b)) := by
  intro box s up down he
  have h0 : (a,b) ∈ s := by
    simp only [s, box, Finset.mem_product, Finset.mem_Icc]
    omega
  have h1 : (a+d,b+d) ∈ s := by
    simp only [s, box, Finset.mem_product, Finset.mem_Icc]
    omega
  have h2 : (a,b+d) ∈ s := by
    simp only [s, box, Finset.mem_product, Finset.mem_Icc]
    omega
  have h3 : (a+d,b) ∈ s := by
    simp only [s, box, Finset.mem_product, Finset.mem_Icc]
    omega
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro h
    have hi := Finset.mem_image_of_mem c h0
    rw [← he (a+1) (b+1) (by omega) (by omega) (by omega) (by omega)] at hi
    obtain ⟨q,hq,hcol⟩ := Finset.mem_image.mp hi
    have hq' : q ∈ s := nest_square (a := a) (b := b) (d := d)
      (x := (a+1)) (y := (b+1)) (w := d-1) (by omega) (by omega) (by omega) (by omega) hq
    simp only [box, Finset.mem_product, Finset.mem_Icc] at hq
    have bad := h (a,b) h0 q hq' rfl hcol (by dsimp; omega)
    dsimp at bad
    omega
  · intro h
    have hi := Finset.mem_image_of_mem c h1
    rw [← he a b (by omega) (by omega) (by omega) (by omega)] at hi
    obtain ⟨q,hq,hcol⟩ := Finset.mem_image.mp hi
    have hq' : q ∈ s := nest_square (a := a) (b := b) (d := d)
      (x := a) (y := b) (w := d-1) (by omega) (by omega) (by omega) (by omega) hq
    simp only [box, Finset.mem_product, Finset.mem_Icc] at hq
    have bad := h q hq' (a+d,b+d) h1 hcol rfl (by dsimp; omega)
    dsimp at bad
    omega
  · intro h
    have hi := Finset.mem_image_of_mem c h2
    rw [← he (a+1) b (by omega) (by omega) (by omega) (by omega)] at hi
    obtain ⟨q,hq,hcol⟩ := Finset.mem_image.mp hi
    have hq' : q ∈ s := nest_square (a := a) (b := b) (d := d)
      (x := (a+1)) (y := b) (w := d-1) (by omega) (by omega) (by omega) (by omega) hq
    simp only [box, Finset.mem_product, Finset.mem_Icc] at hq
    have bad := h (a,b+d) h2 q hq' rfl hcol (by dsimp; omega)
    dsimp at bad
    omega
  · intro h
    have hi := Finset.mem_image_of_mem c h3
    rw [← he a (b+1) (by omega) (by omega) (by omega) (by omega)] at hi
    obtain ⟨q,hq,hcol⟩ := Finset.mem_image.mp hi
    have hq' : q ∈ s := nest_square (a := a) (b := b) (d := d)
      (x := a) (y := (b+1)) (w := d-1) (by omega) (by omega) (by omega) (by omega) hq
    simp only [box, Finset.mem_product, Finset.mem_Icc] at hq
    have bad := h q hq' (a+d,b) h3 hcol rfl (by dsimp; omega)
    dsimp at bad
    omega

/-- In particular adjacent corners have distinct colors. -/
lemma adjacent (a b d : ℕ) (c : (ℕ × ℕ) → ℕ) :
    let s := Finset.Icc a (a+d) ×ˢ Finset.Icc b (b+d)
    let up (i : ℕ) := ∀ p ∈ s, ∀ q ∈ s, c p = i → c q = i → p.1 < q.1 → p.2 ≤ q.2
    let down (i : ℕ) := ∀ p ∈ s, ∀ q ∈ s, c p = i → c q = i → p.1 < q.1 → q.2 ≤ p.2
    (∀ i ∈ s.image c, up i ∨ down i) →
    (¬ down (c (a,b)) ∧ ¬ down (c (a+d,b+d)) ∧
      ¬ up (c (a,b+d)) ∧ ¬ up (c (a+d,b))) →
    c (a,b) ≠ c (a,b+d) ∧ c (a,b) ≠ c (a+d,b) ∧
      c (a+d,b+d) ≠ c (a,b+d) ∧ c (a+d,b+d) ≠ c (a+d,b) := by
  intro s up down hm hr
  obtain ⟨h00,h11,h01,h10⟩ := hr
  have h0 : (a,b) ∈ s := by simp [s]
  have h1 : (a+d,b+d) ∈ s := by simp [s]
  have u0 := (hm _ (Finset.mem_image_of_mem c h0)).resolve_right h00
  have u1 := (hm _ (Finset.mem_image_of_mem c h1)).resolve_right h11
  exact ⟨fun e => h01 (e ▸ u0), fun e => h10 (e ▸ u0),
    fun e => h01 (e ▸ u1), fun e => h10 (e ▸ u1)⟩

/-- The only possible locations of a color shared by opposite
corners are the central diagonal and its two immediate neighbors. -/
lemma narrow_band (a b d : ℕ) (hd : 3 ≤ d) (c : (ℕ × ℕ) → ℕ) :
    let s := Finset.Icc a (a+d) ×ˢ Finset.Icc b (b+d)
    (∀ p ∈ s, ∀ q ∈ s, ∀ r ∈ s, c p = c q → c r = c q → p ≠ r →
      |((p.1 : ℤ) - q.1) * ((r.2 : ℤ) - q.2) -
        ((p.2 : ℤ) - q.2) * ((r.1 : ℤ) - q.1)| <
      |(p.1 : ℤ) - q.1| + |(p.2 : ℤ) - q.2| +
        (|(r.1 : ℤ) - q.1| + |(r.2 : ℤ) - q.2|)) →
    (c (a,b) = c (a+d,b+d) → ∀ p ∈ s, c p = c (a,b) → |((p.2 : ℤ) - b) - ((p.1 : ℤ) - a)| < 2) ∧
      (c (a,b+d) = c (a+d,b) → ∀ p ∈ s, c p = c (a,b+d) → |((p.2 : ℤ) - b) + ((p.1 : ℤ) - a) - d| < 2) := by
  intro s ht
  have h0 : (a,b) ∈ s := by
    simp only [s, Finset.mem_product, Finset.mem_Icc]
    omega
  have h1 : (a+d,b+d) ∈ s := by
    simp only [s, Finset.mem_product, Finset.mem_Icc]
    omega
  have h2 : (a,b+d) ∈ s := by
    simp only [s, Finset.mem_product, Finset.mem_Icc]
    omega
  have h3 : (a+d,b) ∈ s := by
    simp only [s, Finset.mem_product, Finset.mem_Icc]
    omega
  constructor
  · intro he p hp hpc
    have hne : (a,b) ≠ (a+d,b+d) := by
      intro h
      have e := congrArg Prod.fst h
      dsimp at e
      omega
    have ha := ht _ h0 p hp _ h1 hpc.symm (he.symm.trans hpc.symm) hne
    simp only [s, Finset.mem_product, Finset.mem_Icc] at hp
    simp only [Nat.cast_add] at ha
    have det :
        ((a:ℤ) - p.1) * (((b:ℤ)+d) - p.2) - ((b:ℤ) - p.2) * ((a:ℤ) + d - p.1) =
          (d:ℤ) * (((p.2 : ℤ) - b) - ((p.1 : ℤ) - a)) := by ring
    rw [det, abs_mul, abs_of_nonneg (show 0 ≤ (d:ℤ) by omega),
      abs_of_nonpos (show (a:ℤ) - p.1 ≤ 0 by omega),
      abs_of_nonpos (show (b:ℤ) - p.2 ≤ 0 by omega),
      abs_of_nonneg (show 0 ≤ (a:ℤ) + d - p.1 by omega),
      abs_of_nonneg (show 0 ≤ ((b:ℤ)+d) - p.2 by omega)] at ha
    apply lt_of_mul_lt_mul_left (a := (d:ℤ)) _ (by omega)
    linarith only [ha]
  · intro he p hp hpc
    have hne : (a,b+d) ≠ (a+d,b) := by
      intro h
      have e := congrArg Prod.fst h
      dsimp at e
      omega
    have ha := ht _ h2 p hp _ h3 hpc.symm (he.symm.trans hpc.symm) hne
    simp only [s, Finset.mem_product, Finset.mem_Icc] at hp
    simp only [Nat.cast_add] at ha
    have det :
        ((a:ℤ) - p.1) * ((b:ℤ) - p.2) - (((b:ℤ)+d) - p.2) * ((a:ℤ) + d - p.1) =
          (d:ℤ) * (((p.2 : ℤ) - b) + ((p.1 : ℤ) - a) - d) := by ring
    rw [det, abs_mul, abs_of_nonneg (show 0 ≤ (d:ℤ) by omega),
      abs_of_nonpos (show (a:ℤ) - p.1 ≤ 0 by omega),
      abs_of_nonneg (show 0 ≤ ((b:ℤ)+d) - p.2 by omega),
      abs_of_nonneg (show 0 ≤ (a:ℤ) + d - p.1 by omega),
      abs_of_nonpos (show (b:ℤ) - p.2 ≤ 0 by omega)] at ha
    apply lt_of_mul_lt_mul_left (a := (d:ℤ)) _ (by omega)
    linarith only [ha]

/-- If a color misses a list as long as the palette, two list entries
must coincide in a different color. -/
lemma repeated_elsewhere (s : Finset (ℕ × ℕ)) (c : (ℕ × ℕ) → ℕ)
    (d i : ℕ) (hi : i ∈ s.image c) (hcard : (s.image c).card = d-1)
    (v : ℕ → ℕ × ℕ) (hv : ∀ x < d-1, v x ∈ s)
    (hmiss : ∀ x < d-1, c (v x) ≠ i) :
    ∃ x y : ℕ, x < y ∧ y < d-1 ∧ c (v x) = c (v y) ∧ c (v x) ≠ i := by
  have hs : ((s.image c).erase i).card < (Finset.range (d-1)).card := by
    rw [Finset.card_erase_of_mem hi, Finset.card_range]
    have hh := Finset.card_pos.mpr (show (s.image c).Nonempty from ⟨i,hi⟩)
    omega
  have hm : Set.MapsTo (fun x => c (v x)) ↑(Finset.range (d-1)) ↑((s.image c).erase i) := by
    intro x hx
    have hlt := Finset.mem_range.mp hx
    exact Finset.mem_erase.mpr ⟨hmiss x hlt, Finset.mem_image_of_mem c (hv x hlt)⟩
  obtain ⟨x,hx,y,hy,hne,he⟩ := Finset.exists_ne_map_eq_of_card_lt_of_maps_to hs hm
  rw [Finset.mem_range] at hx hy
  rcases lt_or_gt_of_ne hne with hl | hl
  · exact ⟨x,y,hl,hy,he,hmiss x hx⟩
  · exact ⟨y,x,hl,hx,he.symm,hmiss y hy⟩

/-- Both slope directions must have at least two distinct colors
forced to that direction by strict pairs. For a shared corner color,
compare with the parallel diagonal at distance two in grid units. -/
lemma other_direction_witness (a b d : ℕ) (hd : 3 ≤ d) (c : (ℕ × ℕ) → ℕ) :
    let s := Finset.Icc a (a+d) ×ˢ Finset.Icc b (b+d)
    let up (i : ℕ) := ∀ p ∈ s, ∀ q ∈ s, c p = i → c q = i → p.1 < q.1 → p.2 ≤ q.2
    let down (i : ℕ) := ∀ p ∈ s, ∀ q ∈ s, c p = i → c q = i → p.1 < q.1 → q.2 ≤ p.2
    (s.image c).card = d-1 →
    (¬ down (c (a,b)) ∧ ¬ down (c (a+d,b+d)) ∧
      ¬ up (c (a,b+d)) ∧ ¬ up (c (a+d,b))) →
    ((c (a,b) = c (a+d,b+d) → ∀ p ∈ s, c p = c (a,b) → |((p.2 : ℤ) - b) - ((p.1 : ℤ) - a)| < 2) ∧
      (c (a,b+d) = c (a+d,b) → ∀ p ∈ s, c p = c (a,b+d) → |((p.2 : ℤ) - b) + ((p.1 : ℤ) - a) - d| < 2)) →
    (∃ j ∈ s.image c, j ≠ c (a,b) ∧ ¬ down j) ∧
      (∃ k ∈ s.image c, k ≠ c (a,b+d) ∧ ¬ up k) := by
  intro s up down hcard hr hband
  have h0 : (a,b) ∈ s := by
    simp only [s, Finset.mem_product, Finset.mem_Icc]
    omega
  have h1 : (a+d,b+d) ∈ s := by
    simp only [s, Finset.mem_product, Finset.mem_Icc]
    omega
  have h2 : (a,b+d) ∈ s := by
    simp only [s, Finset.mem_product, Finset.mem_Icc]
    omega
  have h3 : (a+d,b) ∈ s := by
    simp only [s, Finset.mem_product, Finset.mem_Icc]
    omega
  have hc0 : c (a,b) ∈ s.image c := Finset.mem_image_of_mem c h0
  have hc1 : c (a+d,b+d) ∈ s.image c := Finset.mem_image_of_mem c h1
  have hc2 : c (a,b+d) ∈ s.image c := Finset.mem_image_of_mem c h2
  have hc3 : c (a+d,b) ∈ s.image c := Finset.mem_image_of_mem c h3
  constructor
  · by_cases he : c (a,b) = c (a+d,b+d)
    · let v (x : ℕ) := (a+x,b+2+x)
      have hv (x : ℕ) (hx : x < d-1) : v x ∈ s := by
        simp only [v, s, Finset.mem_product, Finset.mem_Icc]
        omega
      have miss (x : ℕ) (hx : x < d-1) : c (v x) ≠ c (a,b) := by
        intro heq
        have ht := hband.1 he _ (hv x hx) heq
        dsimp [v] at ht
        have hu := (abs_lt.mp ht).2
        omega
      obtain ⟨x,y,hxy,hy,hc,hne⟩ := repeated_elsewhere s c d _ hc0 hcard v hv miss
      have hx := hxy.trans hy
      refine ⟨c (v x), Finset.mem_image_of_mem c (hv _ hx), hne, ?_⟩
      intro hw
      have bad := hw _ (hv x hx) _ (hv y hy) rfl hc.symm (by dsimp [v]; omega)
      dsimp [v] at bad
      omega
    · exact ⟨_, hc1, Ne.symm he, hr.2.1⟩
  · by_cases he : c (a,b+d) = c (a+d,b)
    · let v (x : ℕ) := (a+x,b+d-2-x)
      have hv (x : ℕ) (hx : x < d-1) : v x ∈ s := by
        simp only [v, s, Finset.mem_product, Finset.mem_Icc]
        omega
      have miss (x : ℕ) (hx : x < d-1) : c (v x) ≠ c (a,b+d) := by
        intro heq
        have ht := hband.2 he _ (hv x hx) heq
        dsimp [v] at ht
        have hl := (abs_lt.mp ht).1
        omega
      obtain ⟨x,y,hxy,hy,hc,hne⟩ := repeated_elsewhere s c d _ hc2 hcard v hv miss
      have hx := hxy.trans hy
      refine ⟨c (v x), Finset.mem_image_of_mem c (hv _ hx), hne, ?_⟩
      intro hw
      have bad := hw _ (hv x hx) _ (hv y hy) rfl hc.symm (by dsimp [v]; omega)
      dsimp [v] at bad
      omega
    · exact ⟨_, hc3, Ne.symm he, hr.2.2.2⟩

/-- A counterexample needs four different forced colors. -/
lemma palette_lower (C : Finset ℕ) (up down : ℕ → Prop)
    (hm : ∀ i ∈ C, up i ∨ down i)
    (i k : ℕ) (hi : i ∈ C) (hk : k ∈ C) (hni : ¬ down i) (hnk : ¬ up k)
    (hj : ∃ j ∈ C, j ≠ i ∧ ¬ down j)
    (hl : ∃ l ∈ C, l ≠ k ∧ ¬ up l) :
    4 ≤ C.card := by
  obtain ⟨j,hj,hji,hnj⟩ := hj
  obtain ⟨l,hl,hlk,hnl⟩ := hl
  have ui := (hm _ hi).resolve_right hni
  have uj := (hm _ hj).resolve_right hnj
  have hik : i ≠ k := fun e => hnk (e ▸ ui)
  have hil : i ≠ l := fun e => hnl (e ▸ ui)
  have hjk : j ≠ k := fun e => hnk (e ▸ uj)
  have hjl : j ≠ l := fun e => hnl (e ▸ uj)
  have hsub : ({j,i,l,k} : Finset ℕ) ⊆ C := by
    intro x hx
    simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with rfl | rfl | rfl | rfl
    · exact hj
    · exact hi
    · exact hl
    · exact hk
  have hcard : ({j,i,l,k} : Finset ℕ).card = 4 := by
    simp [hji,hjk,hjl,hik,hil,hlk]
  exact hcard ▸ Finset.card_le_card hsub

/-- Transfer the normal-free conditions to any subboard in one go. -/
lemma transfer (s : Finset (ℕ × ℕ)) (c : (ℕ × ℕ) → ℕ)
    (h : ∀ i ∈ s.image c, ∃ S : Finset (ℕ × ℕ),
      (∀ p ∈ s, c p = i → p ∈ S) ∧
      ∃ A B : ℤ, 0 < |A| + |B| ∧
        ∀ p ∈ S, ∀ q ∈ S, A * ((p.1 : ℤ) - q.1) + B * ((p.2 : ℤ) - q.2) < |A| + |B|) :
    let up (i : ℕ) := ∀ p ∈ s, ∀ q ∈ s, c p = i → c q = i → p.1 < q.1 → p.2 ≤ q.2
    let down (i : ℕ) := ∀ p ∈ s, ∀ q ∈ s, c p = i → c q = i → p.1 < q.1 → q.2 ≤ p.2
    (∀ i ∈ s.image c, up i ∨ down i) ∧
    (∀ p ∈ s, ∀ q ∈ s, ∀ r ∈ s, c p = c q → c r = c q → p ≠ r →
      |((p.1 : ℤ) - q.1) * ((r.2 : ℤ) - q.2) -
        ((p.2 : ℤ) - q.2) * ((r.1 : ℤ) - q.1)| <
      |(p.1 : ℤ) - q.1| + |(p.2 : ℤ) - q.2| +
        (|(r.1 : ℤ) - q.1| + |(r.2 : ℤ) - q.2|)) := by
  intro up down
  constructor
  · intro i hi
    obtain ⟨S,hs,A,B,_,hw⟩ := h i hi
    rcases two_orders S A B hw with hu | hl
    · exact Or.inl fun p hp q hq ep eq => hu _ (hs p hp ep) _ (hs q hq eq)
    · exact Or.inr fun p hp q hq ep eq => hl _ (hs p hp ep) _ (hs q hq eq)
  · intro p hp q hq r hr ep er hne
    obtain ⟨S,hs,A,B,hD,hw⟩ := h (c q) (Finset.mem_image_of_mem c hq)
    exact triple_bound S A B hD hw p q r (hs p hp ep) (hs q hq rfl) (hs r hr er) hne

lemma translate_square (a b x y w : ℕ) :
    let box (x y w : ℕ) := Finset.Icc x (x+w) ×ˢ Finset.Icc y (y+w)
    (box x y w).image (fun p => (a+p.1,b+p.2)) = box (a+x) (b+y) w := by
  intro box
  ext p
  rw [Finset.mem_image]
  constructor
  · rintro ⟨q,hq,rfl⟩
    simp only [box, Finset.mem_product, Finset.mem_Icc] at hq ⊢
    omega
  · intro hp
    refine ⟨(p.1-a,p.2-b),?_,?_⟩
    · simp only [box, Finset.mem_product, Finset.mem_Icc] at hp ⊢
      omega
    · simp only [box, Finset.mem_product, Finset.mem_Icc] at hp
      exact Prod.ext (by dsimp; omega) (by dsimp; omega)

lemma index_colors (C : Finset ℕ) :
    ∃ f : ℕ → ℕ, Set.InjOn f C ∧ C.image f = Finset.range C.card := by
  let f := fun i => if hi : i ∈ C then (C.equivFin ⟨i,hi⟩).val else 0
  have hf {i} (hi : i ∈ C) : f i = (C.equivFin ⟨i,hi⟩).val := dif_pos hi
  have inj : Set.InjOn f C := by
    intro i hi j hj he
    rw [hf hi,hf hj] at he
    exact congrArg Subtype.val (C.equivFin.injective (Fin.ext he))
  refine ⟨f,inj,Finset.eq_of_subset_of_card_le ?_ ?_⟩
  · intro i hi
    obtain ⟨j,hj,rfl⟩ := Finset.mem_image.mp hi
    rw [hf hj,Finset.mem_range]
    exact (C.equivFin ⟨j,hj⟩).isLt
  · rw [Finset.card_range, Finset.card_image_iff.mpr inj]

/-- Translate to the origin and use exactly the labels 0 through d−2.
The cardinality of every cropped palette is preserved. -/
lemma normalize_board (a b d : ℕ) (c : (ℕ × ℕ) → ℕ) :
    let box (x y w : ℕ) := Finset.Icc x (x+w) ×ˢ Finset.Icc y (y+w)
    let s := box a b d
    (s.image c).card = d-1 →
    (∀ w : ℕ, 2 ≤ w → w < d → ∀ x y : ℕ,
        a ≤ x → x+w ≤ a+d → b ≤ y → y+w ≤ b+d →
        w ≤ ((box x y w).image c).card) →
    (∀ i ∈ s.image c, ∃ S : Finset (ℕ × ℕ),
      (∀ p ∈ s, c p = i → p ∈ S) ∧
      ∃ A B : ℤ, 0 < |A| + |B| ∧
        (∀ p ∈ S, ∀ q ∈ S, A * ((p.1 : ℤ) - q.1) + B * ((p.2 : ℤ) - q.2) < |A| + |B|)) →
    ∃ c : (ℕ × ℕ) → ℕ,
      let s := box 0 0 d
      s.image c = Finset.range (d-1) ∧
      (∀ w : ℕ, 2 ≤ w → w < d → ∀ x y : ℕ,
        x+w ≤ d → y+w ≤ d → w ≤ ((box x y w).image c).card) ∧
      (∀ i ∈ s.image c, ∃ S : Finset (ℕ × ℕ),
      (∀ p ∈ s, c p = i → p ∈ S) ∧
      ∃ A B : ℤ, 0 < |A| + |B| ∧
        (∀ p ∈ S, ∀ q ∈ S, A * ((p.1 : ℤ) - q.1) + B * ((p.2 : ℤ) - q.2) < |A| + |B|)) := by
  intro box s hcard hcrop hwidth
  let v := fun (p : ℕ × ℕ) => (a+p.1,b+p.2)
  obtain ⟨f,hinj,hrange⟩ := index_colors (s.image c)
  let c' : ℕ × ℕ → ℕ := f ∘ c ∘ v
  have him (x y w : ℕ) : (box x y w).image c' =
      ((box (a+x) (b+y) w).image c).image f := by
    have ht : (box x y w).image v = box (a+x) (b+y) w := translate_square a b x y w
    rw [← ht, Finset.image_image, Finset.image_image]
    rfl
  have hv : ∀ p ∈ box 0 0 d, v p ∈ s := by
    intro p hp
    simp only [box,s,v,Finset.mem_product,Finset.mem_Icc] at hp ⊢
    omega
  refine ⟨c',?_,?_,?_⟩
  · rw [him, Nat.add_zero, Nat.add_zero, ← hcard]
    exact hrange
  · intro w hw hw' x y hx hy
    have sub : box (a+x) (b+y) w ⊆ s :=
      nest_square (by omega) (by omega) (by omega) (by omega)
    have hj : Set.InjOn f ↑((box (a+x) (b+y) w).image c) :=
      hinj.mono (Finset.image_mono c sub)
    rw [him, Finset.card_image_iff.mpr hj]
    exact hcrop w hw hw' _ _ (by omega) (by omega) (by omega) (by omega)
  · intro i hi
    obtain ⟨r,hr,rfl⟩ := Finset.mem_image.mp hi
    have hmem := Finset.mem_image_of_mem c (hv r hr)
    obtain ⟨S,hS,A,B,hD,hw⟩ := hwidth _ hmem
    refine ⟨(box 0 0 d).filter (fun p => v p ∈ S),?_,A,B,hD,?_⟩
    · intro p hp he
      have he' := hinj (Finset.mem_image_of_mem c (hv p hp)) hmem he
      exact Finset.mem_filter.mpr ⟨hp,hS _ (hv p hp) he'⟩
    · intro p hp q hq
      have h := hw _ (Finset.mem_filter.mp hp).2 _ (Finset.mem_filter.mp hq).2
      simpa only [v, Nat.cast_add, add_sub_add_left_eq_sub] using h

lemma restrict_labels (s t : Finset (ℕ × ℕ)) (c : (ℕ × ℕ) → ℕ) (hst : t ⊆ s) :
    let good := fun (s : Finset (ℕ × ℕ)) (c : (ℕ × ℕ) → ℕ) =>
      ∀ i ∈ s.image c, ∃ S : Finset (ℕ × ℕ),
        (∀ p ∈ s, c p = i → p ∈ S) ∧
        ∃ A B : ℤ, 0 < |A| + |B| ∧
          (∀ p ∈ S, ∀ q ∈ S, A * ((p.1 : ℤ) - q.1) + B * ((p.2 : ℤ) - q.2) < |A| + |B|)
    good s c → good t c := by
  intro good h i hi
  obtain ⟨S,hS,hw⟩ := h _ (Finset.image_mono c hst hi)
  exact ⟨S,fun p hp he => hS p (hst hp) he, hw⟩

/-- Minimize over all admissible colorings, including any later reassignment
of cells. This lets us saturate one color without losing the crop bounds. -/
lemma minimal_grid (n : ℕ) (hn : 3 ≤ n) (c : (ℕ × ℕ) → ℕ)
    (hc : ((Finset.Icc 1 n ×ˢ Finset.Icc 1 n).image c).card < n-1) :
    let box (x y w : ℕ) := Finset.Icc x (x+w) ×ˢ Finset.Icc y (y+w)
    let good := fun (s : Finset (ℕ × ℕ)) (c : (ℕ × ℕ) → ℕ) =>
      ∀ i ∈ s.image c, ∃ S : Finset (ℕ × ℕ),
        (∀ p ∈ s, c p = i → p ∈ S) ∧
        ∃ A B : ℤ, 0 < |A| + |B| ∧
          (∀ p ∈ S, ∀ q ∈ S, A * ((p.1 : ℤ) - q.1) + B * ((p.2 : ℤ) - q.2) < |A| + |B|)
    good (Finset.Icc 1 n ×ˢ Finset.Icc 1 n) c →
    ∃ d, 3 ≤ d ∧
      (∃ c, (box 0 0 d).image c = Finset.range (d-1) ∧ good (box 0 0 d) c) ∧
      (∀ w : ℕ, 2 ≤ w → w < d → ∀ x y : ℕ,
      ∀ f : (ℕ × ℕ) → ℕ, good (box x y w) f → w ≤ ((box x y w).image f).card) := by
  classical
  intro box good hg
  let P (w : ℕ) := 2 ≤ w ∧ ∃ x y f, good (box x y w) f ∧ ((box x y w).image f).card < w
  have ex : ∃ w, P w := by
    refine ⟨n-1,by omega,1,1,c,?_⟩
    have he : box 1 1 (n-1) = Finset.Icc 1 n ×ˢ Finset.Icc 1 n := by
      unfold box
      rw [show 1+(n-1) = n by omega]
    rw [he]
    exact ⟨hg,hc⟩
  let d := Nat.find ex
  obtain ⟨hd,a,b,f,hf,hsmall⟩ := Nat.find_spec ex
  have hall : ∀ w : ℕ, 2 ≤ w → w < d → ∀ x y : ℕ,
      ∀ f : (ℕ × ℕ) → ℕ, good (box x y w) f → w ≤ ((box x y w).image f).card := by
    intro w hw hw' x y g hg'
    by_contra! hl
    exact Nat.find_min ex hw' ⟨hw,x,y,g,hg',hl⟩
  have hcrops : ∀ w : ℕ, 2 ≤ w → w < d → ∀ x y : ℕ,
        a ≤ x → x+w ≤ a+d → b ≤ y → y+w ≤ b+d →
        w ≤ ((box x y w).image f).card := by
    intro w hw hw' x y hx hx' hy hy'
    exact hall w hw hw' x y f
      (restrict_labels _ _ _ (nest_square hx hx' hy hy') hf)
  have hm := (transfer (box a b d) f hf).1
  have h3 := start_size a b d hd f hsmall hm
  have hcard := (full_crops a b d h3 f hsmall hcrops).1
  obtain ⟨c',hindex,_,hgood⟩ := normalize_board a b d f hcard hcrops hf
  exact ⟨d,h3,⟨c',hindex,hgood⟩,hall⟩

lemma projected_between (z : (ℕ × ℕ) → ℤ) (A B : ℤ)
    (hz : ∀ p, z p = A * p.1 + B * p.2)
    (p q r : ℕ × ℕ) (x y : ℕ) (hxy : 0 < x+y)
    (h₁ : x*p.1 + y*r.1 = (x+y)*q.1) (h₂ : x*p.2 + y*r.2 = (x+y)*q.2) :
    (z p ≤ z q ∧ z q ≤ z r) ∨ (z r ≤ z q ∧ z q ≤ z p) := by
  have e₁ : (x:ℤ)*p.1 + (y:ℤ)*r.1 = ((x:ℤ)+y)*q.1 := by exact_mod_cast h₁
  have e₂ : (x:ℤ)*p.2 + (y:ℤ)*r.2 = ((x:ℤ)+y)*q.2 := by exact_mod_cast h₂
  have he : (x:ℤ) * z p + y * z r = ((x:ℤ)+y) * z q := by
    rw [hz p,hz q,hz r]
    linarith only [congrArg (A * ·) e₁,congrArg (B * ·) e₂]
  have lower (t : ℤ) (hp : t ≤ z p) (hr : t ≤ z r) : t ≤ z q := by
    apply le_of_mul_le_mul_left _ (show 0 < (x:ℤ)+y by omega)
    rw [← he, add_mul]
    exact add_le_add (mul_le_mul_of_nonneg_left hp (by omega)) (mul_le_mul_of_nonneg_left hr (by omega))
  have upper (t : ℤ) (hp : z p ≤ t) (hr : z r ≤ t) : z q ≤ t := by
    apply le_of_mul_le_mul_left _ (show 0 < (x:ℤ)+y by omega)
    rw [← he, add_mul]
    exact add_le_add (mul_le_mul_of_nonneg_left hp (by omega)) (mul_le_mul_of_nonneg_left hr (by omega))
  rcases le_total (z p) (z r) with h | h
  · exact Or.inl ⟨lower _ le_rfl h,upper _ h le_rfl⟩
  · exact Or.inr ⟨lower _ h le_rfl,upper _ le_rfl h⟩

/-- Saturate a single class by its closed projection interval. Comparing
the two outer witnesses keeps the width strictly smaller than the norm. -/
lemma saturate (s S : Finset (ℕ × ℕ)) (hw : ∃ A B : ℤ, 0 < |A| + |B| ∧ (∀ p ∈ S, ∀ q ∈ S, A * ((p.1 : ℤ) - q.1) + B * ((p.2 : ℤ) - q.2) < |A| + |B|)) :
    ∃ T : Finset (ℕ × ℕ), (∀ p ∈ s, p ∈ S → p ∈ T) ∧
      (∃ A B : ℤ, 0 < |A| + |B| ∧ (∀ p ∈ T, ∀ q ∈ T, A * ((p.1 : ℤ) - q.1) + B * ((p.2 : ℤ) - q.2) < |A| + |B|)) ∧
      (∀ p ∈ T, ∀ q ∈ s, ∀ r ∈ T,
      ∀ x y : ℕ, 0 < x+y →
        x*p.1 + y*r.1 = (x+y)*q.1 → x*p.2 + y*r.2 = (x+y)*q.2 → q ∈ T) := by
  classical
  obtain ⟨A,B,hD,h⟩ := hw
  let z (p : ℕ × ℕ) : ℤ := A * p.1 + B * p.2
  let T := s.filter (fun p => ∃ u ∈ S, ∃ v ∈ S, z u ≤ z p ∧ z p ≤ z v)
  refine ⟨T,?_,⟨A,B,hD,?_⟩,?_⟩
  · intro p hp hps
    exact Finset.mem_filter.mpr ⟨hp,p,hps,p,hps,le_rfl,le_rfl⟩
  · intro p hp q hq
    obtain ⟨_,_,_,v,hv,_,hpv⟩ := Finset.mem_filter.mp hp
    obtain ⟨_,u,hu,_,_,huq,_⟩ := Finset.mem_filter.mp hq
    unfold z at hpv huq
    linarith only [h v hv u hu, hpv, huq]
  · intro p hp q hq r hr x y hxy h₁ h₂
    obtain ⟨_,u,hu,v,hv,hup,hpv⟩ := Finset.mem_filter.mp hp
    obtain ⟨_,w,hw,t,ht,hwr,hrt⟩ := Finset.mem_filter.mp hr
    apply Finset.mem_filter.mpr
    refine ⟨hq,?_⟩
    rcases projected_between z A B (fun _ => rfl) p q r x y hxy h₁ h₂ with h' | h'
    · exact ⟨u,hu,t,ht,hup.trans h'.1,h'.2.trans hrt⟩
    · exact ⟨w,hw,v,hv,hwr.trans h'.1,h'.2.trans hpv⟩

/-- Complete each projection interval independently, and give priority
to a class with property R if one occurs. -/
lemma priority_cover (s : Finset (ℕ × ℕ)) (C : Finset ℕ) (hz : 0 ∈ C)
    (R : Finset (ℕ × ℕ) → Prop) (c : ℕ × ℕ → ℕ) (hc : s.image c = C) :
    let good := fun (s : Finset (ℕ × ℕ)) (c : (ℕ × ℕ) → ℕ) =>
      ∀ i ∈ s.image c, ∃ S : Finset (ℕ × ℕ),
        (∀ p ∈ s, c p = i → p ∈ S) ∧
        ∃ A B : ℤ, 0 < |A| + |B| ∧
          (∀ p ∈ S, ∀ q ∈ S, A * ((p.1 : ℤ) - q.1) + B * ((p.2 : ℤ) - q.2) < |A| + |B|)
    let safe := fun T : Finset (ℕ × ℕ) =>
      (∃ A B : ℤ, 0 < |A| + |B| ∧ (∀ p ∈ T, ∀ q ∈ T, A * ((p.1 : ℤ) - q.1) + B * ((p.2 : ℤ) - q.2) < |A| + |B|)) ∧
      (∀ p ∈ T, ∀ q ∈ s, ∀ r ∈ T,
      ∀ x y : ℕ, 0 < x+y →
        x*p.1 + y*r.1 = (x+y)*q.1 → x*p.2 + y*r.2 = (x+y)*q.2 → q ∈ T)
    good s c →
    ∃ D : ℕ → Finset (ℕ × ℕ), (∀ i ∈ C, safe (D i)) ∧
      (∀ p ∈ s, ∃ i ∈ C, p ∈ D i) ∧
      ((∃ i ∈ C, R (D i)) → R (D 0)) := by
  classical
  intro good safe hg
  have ex (i : ℕ) : ∃ T, i ∈ C → safe T ∧ ∀ p ∈ s, c p = i → p ∈ T := by
    by_cases hi : i ∈ C
    · obtain ⟨S,hS,hw⟩ := hg i (hc.symm ▸ hi)
      obtain ⟨T,hT,hw',hs⟩ := saturate s S hw
      exact ⟨T,fun _ => ⟨⟨hw',hs⟩,fun p hp he => hT _ hp (hS p hp he)⟩⟩
    · exact ⟨∅,fun h => False.elim (hi h)⟩
  let F (i : ℕ) := Classical.choose (ex i)
  have hF (i : ℕ) (hi : i ∈ C) : safe (F i) ∧ ∀ p ∈ s, c p = i → p ∈ F i :=
    Classical.choose_spec (ex i) hi
  have hcover (p) (hp : p ∈ s) : ∃ i ∈ C, p ∈ F i := by
    have hi : c p ∈ C := hc ▸ Finset.mem_image_of_mem c hp
    exact ⟨_,hi,(hF _ hi).2 p hp rfl⟩
  by_cases h : ∃ i ∈ C, R (F i)
  · obtain ⟨i,hi,hR⟩ := h
    have hswap {j} (hj : j ∈ C) : Equiv.swap 0 i j ∈ C := by
      rw [Equiv.swap_apply_def]
      split
      · exact hi
      split
      · exact hz
      · exact hj
    refine ⟨fun j => F (Equiv.swap 0 i j),fun j hj => (hF _ (hswap hj)).1,?_,?_⟩
    · intro p hp
      obtain ⟨j,hj,hp'⟩ := hcover p hp
      refine ⟨_,hswap hj,?_⟩
      simpa only [Equiv.swap_apply_self] using hp'
    · intro _
      simpa only [Equiv.swap_apply_left] using hR
  · exact ⟨F,fun i hi => (hF i hi).1,hcover,fun h' => False.elim (h h')⟩

lemma first_available (s : Finset (ℕ × ℕ)) (C : Finset ℕ)
    (D : ℕ → Finset (ℕ × ℕ)) (h : ∀ p ∈ s, ∃ i ∈ C, p ∈ D i) :
    ∃ c : ℕ × ℕ → ℕ, ∀ p ∈ s,
      c p ∈ C ∧ p ∈ D (c p) ∧ ∀ j ∈ C, p ∈ D j → c p ≤ j := by
  classical
  let c := fun p => if hp : p ∈ s then Nat.find (h p hp) else 0
  refine ⟨c,?_⟩
  intro p hp
  have hc : c p = Nat.find (h p hp) := dif_pos hp
  rw [hc]
  have hv := Nat.find_spec (h p hp)
  exact ⟨hv.1,hv.2,fun _ hj h' => Nat.find_min' (h p hp) ⟨hj,h'⟩⟩

/-- A distinguished interval containing opposite corners is forced to
take a complete diagonal in the priority coloring. -/
lemma solid (d : ℕ) (hd : 3 ≤ d) (c : ℕ × ℕ → ℕ)
    (C : Finset ℕ) (hz : 0 ∈ C) (D : ℕ → Finset (ℕ × ℕ)) :
    let s := Finset.Icc 0 (0+d) ×ˢ Finset.Icc 0 (0+d)
    let safe := fun T : Finset (ℕ × ℕ) =>
      (∃ A B : ℤ, 0 < |A| + |B| ∧ (∀ p ∈ T, ∀ q ∈ T, A * ((p.1 : ℤ) - q.1) + B * ((p.2 : ℤ) - q.2) < |A| + |B|)) ∧
      (∀ p ∈ T, ∀ q ∈ s, ∀ r ∈ T,
      ∀ x y : ℕ, 0 < x+y →
        x*p.1 + y*r.1 = (x+y)*q.1 → x*p.2 + y*r.2 = (x+y)*q.2 → q ∈ T)
    let opp := fun T : Finset (ℕ × ℕ) =>
      ((0,0) ∈ T ∧ (d,d) ∈ T) ∨ ((0,d) ∈ T ∧ (d,0) ∈ T)
    safe (D 0) →
    (∀ p ∈ s,
      c p ∈ C ∧ p ∈ D (c p) ∧ ∀ j ∈ C, p ∈ D j → c p ≤ j) →
    opp (D 0) →
    (∀ t ≤ d, c (t,t) = 0) ∨ (∀ t ≤ d, c (t,d-t) = 0) := by
  intro s safe opp h0 hc ho
  have win (p) (hp : p ∈ s) (hp' : p ∈ D 0) : c p = 0 :=
    Nat.eq_zero_of_le_zero ((hc p hp).2.2 _ hz hp')
  rcases ho with ⟨hl,hr⟩ | ⟨hl,hr⟩
  · left
    intro t ht
    have ht' : (t,t) ∈ s := by simp [s,ht]
    apply win _ ht'
    apply h0.2 _ hl _ ht' _ hr (d-t) t (by omega)
    · dsimp
      rw [Nat.sub_add_cancel ht]
      simp [Nat.mul_comm]
    · dsimp
      rw [Nat.sub_add_cancel ht]
      simp [Nat.mul_comm]
  · right
    intro t ht
    have ht' : (t,d-t) ∈ s := by simp [s,ht]
    apply win _ ht'
    apply h0.2 _ hl _ ht' _ hr (d-t) t (by omega)
    · dsimp
      rw [Nat.sub_add_cancel ht]
      simp [Nat.mul_comm]
    · dsimp
      rw [Nat.sub_add_cancel ht]
      simp [Nat.mul_comm]

/-- Greedy assignment eliminates any interlacing along a lattice segment
in which a later color separates two occurrences of an earlier one. -/
lemma ordered_grid (d : ℕ) (hd : 3 ≤ d) (f : ℕ × ℕ → ℕ) :
    let s := Finset.Icc 0 (0+d) ×ˢ Finset.Icc 0 (0+d)
    let good := fun (s : Finset (ℕ × ℕ)) (c : (ℕ × ℕ) → ℕ) =>
      ∀ i ∈ s.image c, ∃ S : Finset (ℕ × ℕ),
        (∀ p ∈ s, c p = i → p ∈ S) ∧
        ∃ A B : ℤ, 0 < |A| + |B| ∧
          (∀ p ∈ S, ∀ q ∈ S, A * ((p.1 : ℤ) - q.1) + B * ((p.2 : ℤ) - q.2) < |A| + |B|)
    s.image f = Finset.range (d-1) →
    good s f →
    ∃ c : ℕ × ℕ → ℕ, s.image c ⊆ Finset.range (d-1) ∧ good s c ∧
      (∀ p ∈ s, ∀ q ∈ s, ∀ r ∈ s, c p = c r →
      ∀ x y : ℕ, 0 < x+y →
        x*p.1 + y*r.1 = (x+y)*q.1 → x*p.2 + y*r.2 = (x+y)*q.2 → c q ≤ c p) ∧
      (((∀ t ≤ d, c (t,t) = 0) ∨ (∀ t ≤ d, c (t,d-t) = 0)) ∨ (c (0,0) ≠ c (d,d) ∧ c (0,d) ≠ c (d,0))) := by
  intro s good hf hg
  let C := Finset.range (d-1)
  have hC : s.image f = C := hf
  have hz : 0 ∈ C := Finset.mem_range.mpr (by omega)
  let opp := fun T : Finset (ℕ × ℕ) =>
    ((0,0) ∈ T ∧ (d,d) ∈ T) ∨ ((0,d) ∈ T ∧ (d,0) ∈ T)
  obtain ⟨D,hD,hcov,hpriority⟩ := priority_cover s C hz opp f hC hg
  obtain ⟨c,hc⟩ := first_available s C D hcov
  have sub : s.image c ⊆ C := Finset.image_subset_iff.mpr (fun p hp => (hc p hp).1)
  refine ⟨c,sub,?_,?_,?_⟩
  · intro i hi
    refine ⟨D i,?_,(hD i (sub hi)).1⟩
    intro p hp he
    rw [← he]
    exact (hc _ hp).2.1
  · intro p hp q hq r hr he x y hxy hx hy
    have hi := (hc p hp).1
    have hr' : r ∈ D (c p) := he.symm ▸ (hc r hr).2.1
    apply (hc q hq).2.2 _ hi
    exact (hD _ hi).2 _ (hc p hp).2.1 _ hq _ hr' x y hxy hx hy
  · by_cases h : opp (D 0)
    · exact Or.inl (solid d hd c C hz D (hD 0 hz) hc h)
    right
    have h00 := hc (0,0) (by simp [s])
    have h01 := hc (0,d) (by simp [s])
    have h10 := hc (d,0) (by simp [s])
    have h11 := hc (d,d) (by simp [s])
    constructor
    · intro e
      exact h (hpriority ⟨_,h00.1,Or.inl ⟨h00.2.1,e.symm ▸ h11.2.1⟩⟩)
    · intro e
      exact h (hpriority ⟨_,h01.1,Or.inr ⟨h01.2.1,e.symm ▸ h10.2.1⟩⟩)

/-- A counterexample in which one full diagonal has the first color.
Its color cannot be used outside the three central parallel levels.
Rule out this boundary condition for ordered grid colorings. -/
def H1 : Prop :=
  ∀ d : ℕ, 5 ≤ d → ∀ c : ℕ × ℕ → ℕ,
    let box (x y w : ℕ) := Finset.Icc x (x+w) ×ˢ Finset.Icc y (y+w)
    let s := box 0 0 d
    let up (i : ℕ) := ∀ p ∈ s, ∀ q ∈ s, c p = i → c q = i → p.1 < q.1 → p.2 ≤ q.2
    let down (i : ℕ) := ∀ p ∈ s, ∀ q ∈ s, c p = i → c q = i → p.1 < q.1 → q.2 ≤ p.2
    s.image c = Finset.range (d-1) →
    (∀ w : ℕ, 2 ≤ w → w < d → ∀ x y : ℕ,
        x+w ≤ d → y+w ≤ d → w ≤ ((box x y w).image c).card) →
    (∀ i ∈ s.image c, up i ∨ down i) →
    (∀ p ∈ s, ∀ q ∈ s, ∀ r ∈ s, c p = c q → c r = c q → p ≠ r →
      |((p.1 : ℤ) - q.1) * ((r.2 : ℤ) - q.2) -
        ((p.2 : ℤ) - q.2) * ((r.1 : ℤ) - q.1)| <
      |(p.1 : ℤ) - q.1| + |(p.2 : ℤ) - q.2| +
        (|(r.1 : ℤ) - q.1| + |(r.2 : ℤ) - q.2|)) →
    (∀ p ∈ s, ∀ q ∈ s, ∀ r ∈ s, c p = c r →
      ∀ x y : ℕ, 0 < x+y →
        x*p.1 + y*r.1 = (x+y)*q.1 → x*p.2 + y*r.2 = (x+y)*q.2 → c q ≤ c p) →
    (¬ down (c (0,0)) ∧ ¬ down (c (d,d)) ∧
      ¬ up (c (0,d)) ∧ ¬ up (c (d,0))) →
    ((∃ j ∈ s.image c, j ≠ c (0,0) ∧ ¬ down j) ∧
      (∃ k ∈ s.image c, k ≠ c (0,d) ∧ ¬ up k)) →
    (c (0,0) ≠ c (0,d) ∧ c (0,0) ≠ c (d,0) ∧
      c (d,d) ≠ c (0,d) ∧ c (d,d) ≠ c (d,0)) →
    ((c (0,0) = c (d,d) → ∀ p ∈ s, c p = c (0,0) → |(p.2 : ℤ) - (p.1 : ℤ)| < 2) ∧
      (c (0,d) = c (d,0) → ∀ p ∈ s, c p = c (0,d) → |(p.2 : ℤ) + (p.1 : ℤ) - d| < 2)) →
    ((∀ t ≤ d, c (t,t) = 0) ∨ (∀ t ≤ d, c (t,d-t) = 0)) → False

/-- The four different corner colors case. Only a finite array matters
at each d. Neither normal vectors nor real coefficients occur. -/
def H2 : Prop :=
  ∀ d : ℕ, 5 ≤ d → ∀ c : ℕ × ℕ → ℕ,
    let box (x y w : ℕ) := Finset.Icc x (x+w) ×ˢ Finset.Icc y (y+w)
    let s := box 0 0 d
    let up (i : ℕ) := ∀ p ∈ s, ∀ q ∈ s, c p = i → c q = i → p.1 < q.1 → p.2 ≤ q.2
    let down (i : ℕ) := ∀ p ∈ s, ∀ q ∈ s, c p = i → c q = i → p.1 < q.1 → q.2 ≤ p.2
    s.image c = Finset.range (d-1) →
    (∀ w : ℕ, 2 ≤ w → w < d → ∀ x y : ℕ,
        x+w ≤ d → y+w ≤ d → w ≤ ((box x y w).image c).card) →
    (∀ i ∈ s.image c, up i ∨ down i) →
    (∀ p ∈ s, ∀ q ∈ s, ∀ r ∈ s, c p = c q → c r = c q → p ≠ r →
      |((p.1 : ℤ) - q.1) * ((r.2 : ℤ) - q.2) -
        ((p.2 : ℤ) - q.2) * ((r.1 : ℤ) - q.1)| <
      |(p.1 : ℤ) - q.1| + |(p.2 : ℤ) - q.2| +
        (|(r.1 : ℤ) - q.1| + |(r.2 : ℤ) - q.2|)) →
    (∀ p ∈ s, ∀ q ∈ s, ∀ r ∈ s, c p = c r →
      ∀ x y : ℕ, 0 < x+y →
        x*p.1 + y*r.1 = (x+y)*q.1 → x*p.2 + y*r.2 = (x+y)*q.2 → c q ≤ c p) →
    (¬ down (c (0,0)) ∧ ¬ down (c (d,d)) ∧
      ¬ up (c (0,d)) ∧ ¬ up (c (d,0))) →
    ((∃ j ∈ s.image c, j ≠ c (0,0) ∧ ¬ down j) ∧
      (∃ k ∈ s.image c, k ≠ c (0,d) ∧ ¬ up k)) →
    (c (0,0) ≠ c (0,d) ∧ c (0,0) ≠ c (d,0) ∧
      c (d,d) ≠ c (0,d) ∧ c (d,d) ≠ c (d,0)) →
    (c (0,0) ≠ c (d,d) ∧ c (0,d) ≠ c (d,0)) → False

lemma finish_grid (hsolid : H1) (hdistinct : H2)
    (d : ℕ) (hd : 3 ≤ d) (f : ℕ × ℕ → ℕ) :
    let box (x y w : ℕ) := Finset.Icc x (x+w) ×ˢ Finset.Icc y (y+w)
    let good := fun (s : Finset (ℕ × ℕ)) (c : (ℕ × ℕ) → ℕ) =>
      ∀ i ∈ s.image c, ∃ S : Finset (ℕ × ℕ),
        (∀ p ∈ s, c p = i → p ∈ S) ∧
        ∃ A B : ℤ, 0 < |A| + |B| ∧
          (∀ p ∈ S, ∀ q ∈ S, A * ((p.1 : ℤ) - q.1) + B * ((p.2 : ℤ) - q.2) < |A| + |B|)
    (box 0 0 d).image f = Finset.range (d-1) →
    good (box 0 0 d) f →
    (∀ w : ℕ, 2 ≤ w → w < d → ∀ x y : ℕ,
      ∀ f : (ℕ × ℕ) → ℕ, good (box x y w) f → w ≤ ((box x y w).image f).card) → False := by
  intro box good hindex hgood hmin
  let s := box 0 0 d
  obtain ⟨c,hsub,hgc,hgre,hcases⟩ := ordered_grid d hd f hindex hgood
  have hsmall : (s.image c).card < d := by
    have hh := Finset.card_le_card hsub
    rw [Finset.card_range] at hh
    have hl : (s.image c).card ≤ d-1 := hh
    omega
  have hcrops : ∀ w : ℕ, 2 ≤ w → w < d → ∀ x y : ℕ,
        x+w ≤ d → y+w ≤ d → w ≤ ((box x y w).image c).card := by
    intro w hw hw' x y hx hy
    have hs : box x y w ⊆ s :=
      nest_square (by omega) (by omega) (by omega) (by omega)
    exact hmin w hw hw' x y c (restrict_labels s _ _ hs hgc)
  have crops0 : ∀ w : ℕ, 2 ≤ w → w < d → ∀ x y : ℕ,
        0 ≤ x → x+w ≤ 0+d → 0 ≤ y → y+w ≤ 0+d →
        w ≤ ((box x y w).image c).card := by
    intro w hw hw' x y _ hx _ hy
    exact hcrops w hw hw' x y (by omega) (by omega)
  obtain ⟨hcard,hfull⟩ := full_crops 0 0 d hd c hsmall crops0
  have hsize : (s.image c).card = d-1 := hcard
  have hrange : s.image c = Finset.range (d-1) :=
    Finset.eq_of_subset_of_card_le hsub (by rw [Finset.card_range,hsize])
  obtain ⟨hmono,ht⟩ := transfer s c hgc
  have hr := forced_corners 0 0 d hd c hfull
  have ha := adjacent 0 0 d c hmono hr
  have hb := narrow_band 0 0 d hd c ht
  have hw := other_direction_witness 0 0 d hd c hcard hr hb
  have h00 : (0,0) ∈ s := by simp [s,box]
  have h01 : (0,d) ∈ s := by simp [s,box]
  have hfour := palette_lower (s.image c) _ _ hmono (c (0,0)) (c (0,0+d))
    (Finset.mem_image_of_mem c h00) (Finset.mem_image_of_mem c (by simpa using h01))
    hr.1 hr.2.2.1 hw.1 hw.2
  have h5 : 5 ≤ d := by omega
  rcases hcases with h | h
  · refine hsolid d h5 c hrange hcrops hmono ht hgre ?_ ?_ ?_ ?_ h
    · simpa only [Nat.zero_add] using hr
    · simpa only [Nat.zero_add] using hw
    · simpa only [Nat.zero_add] using ha
    · simpa only [Nat.zero_add, Nat.cast_zero, sub_zero] using hb
  · refine hdistinct d h5 c hrange hcrops hmono ht hgre ?_ ?_ ?_ h
    · simpa only [Nat.zero_add] using hr
    · simpa only [Nat.zero_add] using hw
    · simpa only [Nat.zero_add] using ha

theorem main : H1 → H2 → OMA.R_piercing_the_chessboard_n_minus_1_lines_R1.H2 := by
  intro hsolid hdistinct n hn F hcover hw
  by_contra! hsize
  let s := Finset.Icc 1 n ×ˢ Finset.Icc 1 n
  obtain ⟨c,hc,hlabels⟩ := choose_labels s F hcover
  have bound : (s.image c).card < n-1 := lt_of_le_of_lt hc hsize
  have hgood : ∀ i ∈ s.image c, ∃ S : Finset (ℕ × ℕ),
      (∀ p ∈ s, c p = i → p ∈ S) ∧
      ∃ A B : ℤ, 0 < |A| + |B| ∧
        (∀ p ∈ S, ∀ q ∈ S, A * ((p.1 : ℤ) - q.1) + B * ((p.2 : ℤ) - q.2) < |A| + |B|) := by
    intro i hi
    obtain ⟨S,hS,hmem⟩ := hlabels i hi
    obtain ⟨_,A,B,hpos,_,hwidth⟩ := hw S hS
    exact ⟨S,hmem,A,B,hpos,hwidth⟩
  obtain ⟨d,hd,⟨f,hindex,hgf⟩,hmin⟩ := minimal_grid n hn c bound hgood
  exact finish_grid hsolid hdistinct d hd f hindex hgf hmin

end OMA.R_piercing_the_chessboard_n_minus_1_lines_R1_H2_R1
