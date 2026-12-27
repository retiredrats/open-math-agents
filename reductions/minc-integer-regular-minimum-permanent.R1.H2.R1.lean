import OMAReductions.R_minc_integer_regular_minimum_permanent_R1

-- Reduction minc-integer-regular-minimum-permanent.R1.H2.R1
-- Credit: @retiredrats
-- uses note #2921895

/-!
# Minc 24 via strict Hall expansion and two-row exchanges

The support argument for the cubic case in Desk note #2921895
motivates the treatment of components. We work at every degree.
Within a permanent sublevel choose the least sum of squares. If it is
nonbinary, every first permanent cofactor is positive, every entry is
smaller than the line sum, and each collision-reducing switch obeys a
strict inequality involving two orders of minors. Furthermore a rise
requires an explicit matching on the remaining rows and an imbalance
in a third column, a support condition without any numerical minors.

The two residual problems ask for *some* decrease in collisions at
no increase in permanent. They allow both multiple-edge moves and
nonbinary output. H1 is cubic, H2 covers the higher degrees. Neither
asserts that one switch is always sufficient. No finite enumeration
or numerical bound enters this reduction.
-/

namespace OMA.R_minc_integer_regular_minimum_permanent_R1_H2_R1
open Finset Matrix OMA.S_minc_integer_regular_minimum_permanent

variable {n k : ℕ} {r s c d : Fin n} {A B : Matrix (Fin n) (Fin n) ℕ}


/-- On a permanent sublevel minimize the collision count,
up to a fixed scale and translation, since the total number of edges is fixed. -/
lemma select_min (hA : IsLineRegular n k A) :
    ∃ X : Matrix (Fin n) (Fin n) ℕ, IsLineRegular n k X ∧
      permanent X ≤ permanent A ∧
      ∀ Y : Matrix (Fin n) (Fin n) ℕ, IsLineRegular n k Y →
        permanent Y ≤ permanent X →
        (∑ i, ∑ j, X i j ^ 2) ≤ ∑ i, ∑ j, Y i j ^ 2 := by
  classical
  have h : ∃ p : ℕ, ∃ X : Matrix (Fin n) (Fin n) ℕ,
      IsLineRegular n k X ∧ permanent X ≤ permanent A ∧
      (∑ i, ∑ j, X i j ^ 2) = p := ⟨_, A, hA, le_rfl, rfl⟩
  obtain ⟨X, hX, hp, he⟩ := Nat.find_spec h
  refine ⟨X, hX, hp, fun Y hY hYX => ?_⟩
  rw [he]
  exact Nat.find_min' h ⟨Y, hY, hYX.trans hp, rfl⟩

lemma split_sum (f : Fin n → ℕ) (h : r ≠ s) :
    (∑ i, f i) = (∑ i ∈ (univ.erase r).erase s, f i) + f s + f r := by
  rw [sum_erase_add _ f (mem_erase.mpr ⟨Ne.symm h, mem_univ s⟩),
    sum_erase_add _ f (mem_univ r)]

lemma compare_pair {f g : Fin n → ℕ} (h : r ≠ s)
    (he : ∀ i, i ≠ r → i ≠ s → f i = g i) :
    (∑ i, f i) + (g r + g s) = (∑ i, g i) + (f r + f s) := by
  have ho : (∑ i ∈ (univ.erase r).erase s, f i) =
      ∑ i ∈ (univ.erase r).erase s, g i := by
    refine sum_congr rfl fun i hi => he i ?_ (mem_erase.mp hi).1
    exact (mem_erase.mp (mem_erase.mp hi).2).1
  rw [split_sum f h, split_sum g h, ho]
  omega

/-- Moving one unit around a rectangle preserves both margins and
decreases the sum of squares precisely for the specified imbalance. -/
lemma trade (hA : IsLineRegular n k A) (hrs : r ≠ s) (hcd : c ≠ d)
    (ha : 0 < A r c) (hb : 0 < A s d)
    (hg : A r d + A s c + 2 < A r c + A s d) :
    ∃ B : Matrix (Fin n) (Fin n) ℕ, IsLineRegular n k B ∧
      (∑ i, ∑ j, B i j ^ 2) < (∑ i, ∑ j, A i j ^ 2) ∧
      B r c + 1 = A r c ∧ B s d + 1 = A s d ∧
      B r d = A r d + 1 ∧ B s c = A s c + 1 ∧
      (∀ i j, i ≠ r → i ≠ s → B i j = A i j) ∧
      (∀ i j, j ≠ c → j ≠ d → B i j = A i j) := by
  let B : Matrix (Fin n) (Fin n) ℕ := fun i j =>
    if i = r then if j = c then A i j - 1 else if j = d then A i j + 1 else A i j
    else if i = s then if j = d then A i j - 1 else if j = c then A i j + 1 else A i j
    else A i j
  have hrc : B r c + 1 = A r c := by simp [B, Nat.sub_add_cancel ha]
  have hsd : B s d + 1 = A s d := by simp [B, hrs.symm, Nat.sub_add_cancel hb]
  have hrd : B r d = A r d + 1 := by simp [B, hcd.symm]
  have hsc : B s c = A s c + 1 := by simp [B, hrs.symm, hcd]
  have hr : ∀ i j, i ≠ r → i ≠ s → B i j = A i j := by
    intro i j hi hi'
    simp [B, hi, hi']
  have hc : ∀ i j, j ≠ c → j ≠ d → B i j = A i j := by
    intro i j hj hj'
    simp [B, hj, hj']
  refine ⟨B, ⟨?_, ?_⟩, ?_, hrc, hsd, hrd, hsc, hr, hc⟩
  · intro i
    rw [← hA.1 i]
    have h := compare_pair (f := B i) (g := A i) hcd (hc i)
    by_cases e : i = r
    · subst i
      omega
    by_cases e' : i = s
    · subst i
      omega
    exact sum_congr rfl fun j _ => hr i j e e'
  · intro j
    rw [← hA.2 j]
    have h := compare_pair (f := fun i => B i j) (g := fun i => A i j) hrs
      (fun i => hr i j)
    by_cases e : j = c
    · subst j
      omega
    by_cases e' : j = d
    · subst j
      omega
    exact sum_congr rfl fun i _ => hc i j e e'
  · have h := compare_pair (f := fun i => ∑ j, B i j ^ 2)
        (g := fun i => ∑ j, A i j ^ 2) hrs (fun i hi hi' =>
          sum_congr rfl fun j _ => by rw [hr i j hi hi'])
    have u (i : Fin n) := compare_pair (f := fun j => B i j ^ 2)
        (g := fun j => A i j ^ 2) hcd (fun j hj hj' => by rw [hc i j hj hj'])
    have e : B r c ^ 2 + B r d ^ 2 + B s c ^ 2 + B s d ^ 2 <
        A r c ^ 2 + A r d ^ 2 + A s c ^ 2 + A s d ^ 2 := by
      rw [← hrc, ← hsd] at hg
      rw [← hrc, ← hsd, hrd, hsc]
      nlinarith
    have hr' := u r
    have hs' := u s
    omega

lemma two_factors (A : Matrix (Fin n) (Fin n) ℕ) (hrs : r ≠ s)
    (p : Equiv.Perm (Fin n)) :
    (∏ i, A i (p i)) =
      (A r (p r) * A s (p s)) *
        (∏ i ∈ (univ.erase r).erase s, A i (p i)) := by
  rw [← prod_erase_mul univ _ (mem_univ r),
    ← prod_erase_mul (univ.erase r) _ (mem_erase.mpr ⟨Ne.symm hrs, mem_univ s⟩)]
  ring

/-- Pair a permutation with the one interchanging its columns at two rows.
This formula is over naturals and includes both orientations. -/
lemma pair_formula (A : Matrix (Fin n) (Fin n) ℕ) (hrs : r ≠ s) :
    (∑ p : Equiv.Perm (Fin n),
      (A r (p r) * A s (p s) + A r (p s) * A s (p r)) *
        (∏ i ∈ (univ.erase r).erase s, A i (p i))) =
          permanent A + permanent A := by
  have h : (∑ p : Equiv.Perm (Fin n), ∏ i, A i (p i)) = permanent A := by
    rw [← permanent_transpose A]
    rfl
  have h' : (∑ p : Equiv.Perm (Fin n), ∏ i, A i ((p * Equiv.swap r s) i)) =
      permanent A := (Equiv.sum_comp (Equiv.mulRight (Equiv.swap r s))
        (fun p : Equiv.Perm (Fin n) => ∏ i, A i (p i))).trans h
  refine Eq.trans ?_ (congrArg₂ (· + ·) h h')
  rw [← sum_add_distrib]
  refine sum_congr rfl fun p _ => ?_
  rw [two_factors A hrs p, two_factors A hrs (p * Equiv.swap r s)]
  have he : (∏ i ∈ (univ.erase r).erase s, A i ((p * Equiv.swap r s) i)) =
      ∏ i ∈ (univ.erase r).erase s, A i (p i) := by
    refine prod_congr rfl fun i hi => ?_
    rw [Equiv.Perm.mul_apply, Equiv.swap_apply_of_ne_of_ne
      (mem_erase.mp (mem_erase.mp hi).2).1 (mem_erase.mp hi).1]
  rw [he, add_mul, Equiv.Perm.mul_apply, Equiv.swap_apply_left,
    Equiv.Perm.mul_apply, Equiv.swap_apply_right]

lemma per_compare (hrs : r ≠ s)
    (ha : ∀ i j, i ≠ r → i ≠ s → B i j = A i j)
    (h : ∀ p : Equiv.Perm (Fin n), (∀ i, i ≠ r → i ≠ s → 0 < A i (p i)) →
      B r (p r) * B s (p s) + B r (p s) * B s (p r) ≤
        A r (p r) * A s (p s) + A r (p s) * A s (p r)) :
    permanent B ≤ permanent A := by
  suffices permanent B + permanent B ≤ permanent A + permanent A by omega
  rw [← pair_formula B hrs, ← pair_formula A hrs]
  refine sum_le_sum fun p _ => ?_
  have he : (∏ i ∈ (univ.erase r).erase s, B i (p i)) =
      ∏ i ∈ (univ.erase r).erase s, A i (p i) := by
    refine prod_congr rfl fun i hi => ?_
    exact ha i (p i) (mem_erase.mp (mem_erase.mp hi).2).1 (mem_erase.mp hi).1
  rw [he]
  by_cases hz : (∏ i ∈ (univ.erase r).erase s, A i (p i)) = 0
  · simp [hz]
  refine Nat.mul_le_mul_right _ (h p fun i hir his => Nat.pos_of_ne_zero fun heq => hz ?_)
  exact prod_eq_zero (mem_erase.mpr ⟨his, mem_erase.mpr ⟨hir, mem_univ i⟩⟩) heq

lemma cof_row (A : Matrix (Fin n) (Fin n) ℕ) (hrs : r ≠ s) (j : Fin n) :
    (∑ p : Equiv.Perm (Fin n), if p r = j then
      (∏ i ∈ univ.erase r, A i (p i)) else 0) =
    ∑ p : Equiv.Perm (Fin n), (if p r = j then A s (p s) else 0) *
      (∏ i ∈ (univ.erase r).erase s, A i (p i)) := by
  refine sum_congr rfl fun p _ => ?_
  rw [← prod_erase_mul (univ.erase r) _ (mem_erase.mpr ⟨Ne.symm hrs, mem_univ s⟩)]
  split <;> simp [mul_comm]

lemma per_remainder (A : Matrix (Fin n) (Fin n) ℕ) (hrs : r ≠ s)
    (hr : ∀ i j, i ≠ r → i ≠ s → A i j = B i j) :
    permanent A = ∑ p : Equiv.Perm (Fin n), A r (p r) * A s (p s) *
      (∏ i ∈ (univ.erase r).erase s, B i (p i)) := by
  rw [← permanent_transpose A]
  change (∑ p : Equiv.Perm (Fin n), ∏ i, A i (p i)) = _
  refine sum_congr rfl fun p _ => ?_
  rw [two_factors A hrs p]
  exact congrArg _ (prod_congr rfl fun i hi =>
    hr i _ (mem_erase.mp (mem_erase.mp hi).2).1 (mem_erase.mp hi).1)

lemma trade_term (hcd : c ≠ d)
    (hrc : B r c + 1 = A r c) (hsd : B s d + 1 = A s d)
    (hrd : B r d = A r d + 1) (hsc : B s c = A s c + 1)
    (hc : ∀ i j, j ≠ c → j ≠ d → B i j = A i j)
    (x y : Fin n) (hxy : x ≠ y) :
    B r x * B s y + (if x = c then A s y else 0) + (if y = d then A r x else 0) =
    A r x * A s y + (if x = d then A s y else 0) + (if y = c then A r x else 0) +
      (if x = c ∧ y = d ∨ x = d ∧ y = c then 1 else 0) := by
  by_cases hxc : x = c
  · subst x
    by_cases hyd : y = d
    · subst y
      simp only [hcd, Ne.symm hcd, ← hrc, ← hsd, if_true, if_false, true_or, and_self]
      ring
    simp [hc s y (Ne.symm hxy) hyd, Ne.symm hxy, hyd, hcd, ← hrc, add_mul]
  by_cases hxd : x = d
  · subst x
    by_cases hyc : y = c
    · subst y
      simp [Ne.symm hcd, hcd, hrd, hsc]
      ring
    simp [hc s y hyc (Ne.symm hxy), Ne.symm hxy, hyc, hrd, hxc, add_mul]
  rw [hc r x hxc hxd]
  by_cases hyc : y = c
  · subst y
    simp [hxc, hxd, hsc, hcd, mul_add]
  by_cases hyd : y = d
  · subst y
    simp [hxc, hxd, hyc, ← hsd, mul_add]
  simp [hc s y hyc hyd, hxc, hxd, hyc, hyd]

/-- The first minors D and the sum T of the two orientations of a second
minor are taken in the old matrix. The inequality is strict at any
minimum of the collision count in a permanent sublevel. -/
lemma pressure
    (hA : IsLineRegular n k A) (hrs : r ≠ s) (hcd : c ≠ d)
    (ha : 0 < A r c) (hb : 0 < A s d)
    (hg : A r d + A s c + 2 < A r c + A s d)
    (opt : ∀ Y : Matrix (Fin n) (Fin n) ℕ, IsLineRegular n k Y →
        permanent Y ≤ permanent A →
        (∑ i, ∑ j, A i j ^ 2) ≤ ∑ i, ∑ j, Y i j ^ 2) :
    let D := fun i j : Fin n =>
      ∑ p : Equiv.Perm (Fin n), if p i = j then (∏ x ∈ univ.erase i, A x (p x)) else 0
    let T := fun r s c d : Fin n =>
      ∑ p : Equiv.Perm (Fin n),
        (if p r = c ∧ p s = d ∨ p r = d ∧ p s = c then 1 else 0) *
          (∏ x ∈ (univ.erase r).erase s, A x (p x))
    D r c + D s d < D r d + D s c + T r s c d := by
  obtain ⟨B, hB, he, hrc, hsd, hrd, hsc, hr, hc⟩ := trade hA hrs hcd ha hb hg
  have hp : permanent A < permanent B := by
    exact lt_of_not_ge (fun h => (not_le.mpr he) (opt B hB h))
  intro D T
  have h : permanent B + D r c + D s d =
      permanent A + D r d + D s c + T r s c d := by
    dsimp only [D, T]
    rw [per_remainder B hrs hr, per_remainder A hrs (B := A) (fun _ _ _ _ => rfl),
      cof_row A hrs c, cof_row A hrs d, cof_row A hrs.symm c, cof_row A hrs.symm d,
      erase_right_comm (a := s) (b := r) (s := univ)]
    simp only [← sum_add_distrib]
    refine sum_congr rfl fun p _ => ?_
    simp only [← add_mul]
    rw [trade_term hcd hrc hsd hrd hsc hc (p r) (p s) (p.injective.ne hrs)]
  omega

lemma pair_rise (hcd : c ≠ d)
    (hrc : B r c + 1 = A r c) (hsd : B s d + 1 = A s d)
    (hrd : B r d = A r d + 1) (hsc : B s c = A s c + 1)
    (hc : ∀ i j, j ≠ c → j ≠ d → B i j = A i j)
    (hg : A r d + A s c + 2 < A r c + A s d)
    (x y : Fin n) (hxy : x ≠ y)
    (h : A r x * A s y + A r y * A s x < B r x * B s y + B r y * B s x) :
    (x = c ∧ y ≠ d ∧ A s y < A r y) ∨ (x = d ∧ y ≠ c ∧ A r y < A s y) ∨
      (y = c ∧ x ≠ d ∧ A s x < A r x) ∨ (y = d ∧ x ≠ c ∧ A r x < A s x) := by
  have h₁ := trade_term hcd hrc hsd hrd hsc hc x y hxy
  have h₂ := trade_term hcd hrc hsd hrd hsc hc y x hxy.symm
  by_cases hx : x = c
  · subst x
    by_cases hy : y = d
    · subst y
      simp [hcd, hcd.symm] at h₁ h₂
      omega
    left
    simp [hcd, hy, hxy.symm] at h₁ h₂
    exact ⟨rfl, hy, by omega⟩
  by_cases hx' : x = d
  · subst x
    by_cases hy : y = c
    · subst y
      simp [hcd, hcd.symm] at h₁ h₂
      omega
    right
    left
    simp [hx, hy, hxy.symm] at h₁ h₂
    exact ⟨rfl, hy, by omega⟩
  by_cases hy : y = c
  · subst y
    simp [hx, hx', hcd] at h₁ h₂
    exact Or.inr (Or.inr (Or.inl ⟨rfl, hx', by omega⟩))
  by_cases hy' : y = d
  · subst y
    simp [hx, hx', hy] at h₁ h₂
    exact Or.inr (Or.inr (Or.inr ⟨rfl, hx, by omega⟩))
  simp [hx, hx', hy, hy'] at h₁ h₂
  omega

/-- A strict descent of the collision count forces a compensating column
on an actual matching of all the remaining rows. -/
lemma third_column
    (hA : IsLineRegular n k A) (hrs : r ≠ s) (hcd : c ≠ d)
    (ha : 0 < A r c) (hb : 0 < A s d)
    (hg : A r d + A s c + 2 < A r c + A s d)
    (opt : ∀ Y : Matrix (Fin n) (Fin n) ℕ, IsLineRegular n k Y →
        permanent Y ≤ permanent A →
        (∑ i, ∑ j, A i j ^ 2) ≤ ∑ i, ∑ j, Y i j ^ 2) :
    ∃ p : Equiv.Perm (Fin n),
      (∀ i, i ≠ r → i ≠ s → 0 < A i (p i)) ∧
      (let x := p r
       let y := p s
       (x = c ∧ y ≠ d ∧ A s y < A r y) ∨ (x = d ∧ y ≠ c ∧ A r y < A s y) ∨
      (y = c ∧ x ≠ d ∧ A s x < A r x) ∨ (y = d ∧ x ≠ c ∧ A r x < A s x)) := by
  obtain ⟨B, hB, he, hrc, hsd, hrd, hsc, hr, hc⟩ := trade hA hrs hcd ha hb hg
  by_contra bad
  refine (not_le.mpr he) (opt B hB (per_compare hrs hr ?_))
  intro p hp
  exact le_of_not_gt fun h =>
    bad ⟨p, hp, pair_rise hcd hrc hsd hrd hsc hc hg _ _ (p.injective.ne hrs) h⟩

lemma label_sum (hA : IsLineRegular n k A) (hk : 0 < k)
    (u v : Fin n → ℕ) (linked : ∀ i j, 0 < A i j → u i = v j) :
    (∑ i, u i) = ∑ j, v j := by
  apply Nat.eq_of_mul_eq_mul_right hk
  calc
    (∑ i, u i) * k = ∑ i, ∑ j, u i * A i j := by
      simp only [← mul_sum, hA.1, sum_mul]
    _ = ∑ i, ∑ j, v j * A i j := by
      refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
      by_cases h : A i j = 0
      · simp [h]
      rw [linked i j (Nat.pos_of_ne_zero h)]
    _ = (∑ j, v j) * k := by
      rw [sum_comm]
      simp only [← mul_sum, hA.2, sum_mul]

/-- Connected support, stated in the form that any row and column
labels agreeing along positive entries must be constant. -/
lemma connected (hA : IsLineRegular n k A) (hk : 0 < k)
    (ha : 2 ≤ A r c)
    (opt : ∀ Y : Matrix (Fin n) (Fin n) ℕ, IsLineRegular n k Y →
        permanent Y ≤ permanent A →
        (∑ i, ∑ j, A i j ^ 2) ≤ ∑ i, ∑ j, Y i j ^ 2)
    (u v : Fin n → ℕ) (linked : ∀ i j, 0 < A i j → u i = v j) (s : Fin n) :
    u r = u s := by
  have hrc := linked r c (by omega)
  by_contra h
  have hrs : r ≠ s := fun h' => h (congrArg u h')
  obtain ⟨d, hd⟩ : ∃ d, 0 < A s d := by
    by_contra bad
    have hz : (∑ d, A s d) = 0 :=
      sum_eq_zero fun d _ => Nat.eq_zero_of_not_pos fun e => bad ⟨d, e⟩
    exact (ne_of_gt hk) ((hA.1 s).symm.trans hz)
  have hsd := linked s d hd
  have hcd : c ≠ d := fun e => h (hrc.trans ((congrArg v e).trans hsd.symm))
  have hrd : A r d = 0 := Nat.eq_zero_of_not_pos fun hp => h ((linked r d hp).trans hsd.symm)
  have hsc : A s c = 0 := Nat.eq_zero_of_not_pos fun hp => h (hrc.trans (linked s c hp).symm)
  obtain ⟨p, hp, hcols⟩ := third_column hA hrs hcd (by omega) hd (by omega) opt
  have he := compare_pair (f := u) (g := fun i => v (p i)) hrs
    (fun i hi hi' => linked i _ (hp i hi hi'))
  rw [Equiv.sum_comp p v, label_sum hA hk u v linked] at he
  rcases hcols with ⟨hx, _, hlt⟩ | ⟨hx, _, hlt⟩ | ⟨hy, _, hlt⟩ | ⟨hy, _, hlt⟩
  · have := linked r (p s) (Nat.zero_lt_of_lt hlt)
    rw [hx] at he
    omega
  · have := linked s (p s) (Nat.zero_lt_of_lt hlt)
    rw [hx] at he
    omega
  · have := linked r (p r) (Nat.zero_lt_of_lt hlt)
    rw [hy] at he
    omega
  · have := linked s (p r) (Nat.zero_lt_of_lt hlt)
    rw [hy] at he
    omega

/-- Strict Hall expansion follows from regularity and connected support.
The set T may contain more than the actual neighbors of S. -/
lemma expansion (hA : IsLineRegular n k A) (hc : ∀ u v : Fin n → ℕ, (∀ i j, 0 < A i j → u i = v j) → ∀ i j, u i = u j)
    (S T : Finset (Fin n)) (hs : S.Nonempty) (hr : r ∉ S)
    (cover : ∀ i ∈ S, ∀ j, 0 < A i j → j ∈ T) :
    S.card < T.card := by
  obtain ⟨i, hi, j, hj, he⟩ : ∃ i ∉ S, ∃ j ∈ T, 0 < A i j := by
    by_contra h
    have good : ∀ i j, 0 < A i j →
        (if i ∈ S then 1 else 0 : ℕ) = if j ∈ T then 1 else 0 := by
      intro i j hp
      by_cases hi : i ∈ S
      · simp [hi, cover i hi j hp]
      · have hj : j ∉ T := fun e => h ⟨i, hi, j, e, hp⟩
        simp [hi, hj]
    obtain ⟨a, ha⟩ := hs
    have u := hc (fun x => if x ∈ S then 1 else 0)
      (fun x => if x ∈ T then 1 else 0) good a r
    simp [ha, hr] at u
  have hrw : ∀ i ∈ S, ∑ j ∈ T, A i j = k := by
    intro i hi
    rw [← hA.1 i]
    exact sum_subset (subset_univ T) fun j _ hn =>
      Nat.eq_zero_of_not_pos fun hp => hn (cover i hi j hp)
  have h1 : (∑ i ∈ S, ∑ j ∈ T, A i j) = S.card * k := by
    exact (sum_congr rfl hrw).trans (by simp)
  have h2 : (∑ i, ∑ j ∈ T, A i j) = T.card * k := by
    exact sum_comm.trans (by simp [hA.2])
  have h3 : 0 < (∑ j ∈ T, A i j) := sum_pos' (fun _ _ => Nat.zero_le _) ⟨j, hj, he⟩
  apply Nat.lt_of_mul_lt_mul_right (a := k)
  rw [← h1, ← h2]
  calc
    _ < (∑ x ∈ insert i S, ∑ y ∈ T, A x y) := by rw [sum_insert hi]; omega
    _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun _ _ _ => Nat.zero_le _)

/-- A positive matching on every deleted-row, deleted-column submatrix.
Prescribe the deleted column at the exceptional row before invoking Hall. -/
lemma force_column (hA : IsLineRegular n k A) (hc : ∀ u v : Fin n → ℕ, (∀ i j, 0 < A i j → u i = v j) → ∀ i j, u i = u j)
    (r c : Fin n) :
    ∃ p : Equiv.Perm (Fin n), p r = c ∧ ∀ i, i ≠ r → 0 < A i (p i) := by
  classical
  let f : Fin n → Finset (Fin n) := fun i =>
    if i = r then {c} else univ.filter (fun j => 0 < A i j)
  have hall : ∀ S : Finset (Fin n), S.card ≤ (S.biUnion f).card := by
    intro S
    have hne : ∀ i ∈ S.erase r, ∀ j, 0 < A i j → j ∈ S.biUnion f := by
      intro i hi j hp
      exact mem_biUnion.mpr ⟨i, (mem_erase.mp hi).2, by simp [f, (mem_erase.mp hi).1, hp]⟩
    have hb : S.card ≤ (S.erase r).card + 1 := by
      by_cases h : r ∈ S
      · exact (card_erase_add_one h).symm.le
      rw [erase_eq_of_notMem h]
      omega
    by_cases h : (S.erase r).Nonempty
    · exact hb.trans (expansion hA hc _ _ h (notMem_erase r S) hne)
    by_cases e : r ∈ S
    · have hp : 0 < (S.biUnion f).card :=
        card_pos.mpr ⟨c, mem_biUnion.mpr ⟨r, e, by simp [f]⟩⟩
      have hz := mt card_pos.mp h
      omega
    rw [erase_eq_of_notMem e] at h
    exact (Nat.eq_zero_of_not_pos (mt card_pos.mp h)).le.trans (Nat.zero_le _)
  obtain ⟨g, hg, hf⟩ := (all_card_le_biUnion_card_iff_exists_injective f).1 hall
  refine ⟨Equiv.ofBijective g (Finite.injective_iff_bijective.1 hg), ?_, ?_⟩
  · change g r = c
    simpa [f] using hf r
  intro i hi
  change 0 < A i (g i)
  simpa [f, hi] using hf i

lemma positive_cof (hA : IsLineRegular n k A) (hc : ∀ u v : Fin n → ℕ, (∀ i j, 0 < A i j → u i = v j) → ∀ i j, u i = u j)
    (r c : Fin n) :
    0 < ∑ p : Equiv.Perm (Fin n), if p r = c then
      (∏ x ∈ univ.erase r, A x (p x)) else 0 := by
  obtain ⟨p, he, hp⟩ := force_column hA hc r c
  refine sum_pos' (fun _ _ => Nat.zero_le _) ⟨p, mem_univ _, ?_⟩
  rw [if_pos he]
  exact prod_pos fun i hi => hp i (mem_erase.mp hi).1

lemma entry_lt (hA : IsLineRegular n k A) (hc : ∀ u v : Fin n → ℕ, (∀ i j, 0 < A i j → u i = v j) → ∀ i j, u i = u j)
    (hn : 2 ≤ n) (i j : Fin n) : A i j < k := by
  by_contra bad
  obtain ⟨r, hr⟩ : ∃ r : Fin n, r ∉ ({i} : Finset (Fin n)) := by
    by_contra hn'
    have h : (univ : Finset (Fin n)) ⊆ {i} := fun a _ =>
      Classical.byContradiction fun e => hn' ⟨a, e⟩
    have h' := card_le_card h
    simp at h'
    omega
  have h := expansion hA hc {i} {j} (singleton_nonempty i) hr
  have h' : ({i} : Finset (Fin n)).card < ({j} : Finset (Fin n)).card := by
    apply h
    intro x hx y hy
    obtain rfl := mem_singleton.mp hx
    by_contra hne
    have h1 := single_le_sum (f := A x) (fun _ _ => Nat.zero_le _)
      (mem_erase.mpr ⟨fun e => hne (mem_singleton.mpr e), mem_univ y⟩ :
        y ∈ (univ.erase j : Finset (Fin n)))
    have h2 := (sum_erase_add univ (A x) (mem_univ j)).trans (hA.1 x)
    omega
  simp at h'

/-- Cubic descent. Each entry is at most two. It suffices to remove some
parallel pairs without raising the permanent. -/
def H1 : Prop :=
  ∀ n : ℕ, 3 < n → ∀ A : Matrix (Fin n) (Fin n) ℕ, IsLineRegular n 3 A →
    (∀ i j, A i j < 3) → (∃ i j, 2 ≤ A i j) →
    let D := fun i j : Fin n =>
      ∑ p : Equiv.Perm (Fin n), if p i = j then (∏ x ∈ univ.erase i, A x (p x)) else 0
    let T := fun r s c d : Fin n =>
      ∑ p : Equiv.Perm (Fin n),
        (if p r = c ∧ p s = d ∨ p r = d ∧ p s = c then 1 else 0) *
          (∏ x ∈ (univ.erase r).erase s, A x (p x))
    (∀ i j, 0 < D i j) →
    (∀ r s c d, r ≠ s → c ≠ d → 0 < A r c → 0 < A s d →
      A r d + A s c + 2 < A r c + A s d →
      D r c + D s d < D r d + D s c + T r s c d) →
    (∀ r s c d, r ≠ s → c ≠ d → 0 < A r c → 0 < A s d →
      A r d + A s c + 2 < A r c + A s d →
      ∃ p : Equiv.Perm (Fin n), (∀ i, i ≠ r → i ≠ s → 0 < A i (p i)) ∧
        (let x := p r
         let y := p s
         (x = c ∧ y ≠ d ∧ A s y < A r y) ∨ (x = d ∧ y ≠ c ∧ A r y < A s y) ∨
         (y = c ∧ x ≠ d ∧ A s x < A r x) ∨ (y = d ∧ x ≠ c ∧ A r x < A s x))) →
    ∃ Y : Matrix (Fin n) (Fin n) ℕ, IsLineRegular n 3 Y ∧
      permanent Y ≤ permanent A ∧ (∑ i, ∑ j, Y i j ^ 2) < ∑ i, ∑ j, A i j ^ 2

/-- Higher degrees. Here the collisions are counted with multiplicity.
The new matrix may still have parallel edges. -/
def H2 : Prop :=
  ∀ n k : ℕ, 4 ≤ k → k < n → ∀ A : Matrix (Fin n) (Fin n) ℕ, IsLineRegular n k A →
    (∀ i j, A i j < k) → (∃ i j, 2 ≤ A i j) →
    let D := fun i j : Fin n =>
      ∑ p : Equiv.Perm (Fin n), if p i = j then (∏ x ∈ univ.erase i, A x (p x)) else 0
    let T := fun r s c d : Fin n =>
      ∑ p : Equiv.Perm (Fin n),
        (if p r = c ∧ p s = d ∨ p r = d ∧ p s = c then 1 else 0) *
          (∏ x ∈ (univ.erase r).erase s, A x (p x))
    (∀ i j, 0 < D i j) →
    (∀ r s c d, r ≠ s → c ≠ d → 0 < A r c → 0 < A s d →
      A r d + A s c + 2 < A r c + A s d →
      D r c + D s d < D r d + D s c + T r s c d) →
    (∀ r s c d, r ≠ s → c ≠ d → 0 < A r c → 0 < A s d →
      A r d + A s c + 2 < A r c + A s d →
      ∃ p : Equiv.Perm (Fin n), (∀ i, i ≠ r → i ≠ s → 0 < A i (p i)) ∧
        (let x := p r
         let y := p s
         (x = c ∧ y ≠ d ∧ A s y < A r y) ∨ (x = d ∧ y ≠ c ∧ A r y < A s y) ∨
         (y = c ∧ x ≠ d ∧ A s x < A r x) ∨ (y = d ∧ x ≠ c ∧ A r x < A s x))) →
    ∃ Y : Matrix (Fin n) (Fin n) ℕ, IsLineRegular n k Y ∧
      permanent Y ≤ permanent A ∧ (∑ i, ∑ j, Y i j ^ 2) < ∑ i, ∑ j, A i j ^ 2

theorem main : H1 → H2 → OMA.R_minc_integer_regular_minimum_permanent_R1.H2 := by
  intro cub higher n k hk hn W hW
  obtain ⟨A, hA, hper, opt⟩ := select_min hW
  refine ⟨A, hA, ?_, hper⟩
  by_contra bad
  obtain ⟨a, b, hab⟩ : ∃ i j, 2 ≤ A i j := by
    by_contra hn'
    apply bad
    intro i j
    have h : ¬ 2 ≤ A i j := fun h => hn' ⟨i, j, h⟩
    omega
  have hc : ∀ u v : Fin n → ℕ, (∀ i j, 0 < A i j → u i = v j) → ∀ i j, u i = u j := by
    intro u v h i j
    have e := connected hA (by omega) hab opt u v h
    exact (e i).symm.trans (e j)
  have step :
    (∀ i j, A i j < k) → (∃ i j, 2 ≤ A i j) →
    let D := fun i j : Fin n =>
      ∑ p : Equiv.Perm (Fin n), if p i = j then (∏ x ∈ univ.erase i, A x (p x)) else 0
    let T := fun r s c d : Fin n =>
      ∑ p : Equiv.Perm (Fin n),
        (if p r = c ∧ p s = d ∨ p r = d ∧ p s = c then 1 else 0) *
          (∏ x ∈ (univ.erase r).erase s, A x (p x))
    (∀ i j, 0 < D i j) →
    (∀ r s c d, r ≠ s → c ≠ d → 0 < A r c → 0 < A s d →
      A r d + A s c + 2 < A r c + A s d →
      D r c + D s d < D r d + D s c + T r s c d) →
    (∀ r s c d, r ≠ s → c ≠ d → 0 < A r c → 0 < A s d →
      A r d + A s c + 2 < A r c + A s d →
      ∃ p : Equiv.Perm (Fin n), (∀ i, i ≠ r → i ≠ s → 0 < A i (p i)) ∧
        (let x := p r
         let y := p s
         (x = c ∧ y ≠ d ∧ A s y < A r y) ∨ (x = d ∧ y ≠ c ∧ A r y < A s y) ∨
         (y = c ∧ x ≠ d ∧ A s x < A r x) ∨ (y = d ∧ x ≠ c ∧ A r x < A s x))) →
    ∃ Y : Matrix (Fin n) (Fin n) ℕ, IsLineRegular n k Y ∧
      permanent Y ≤ permanent A ∧ (∑ i, ∑ j, Y i j ^ 2) < ∑ i, ∑ j, A i j ^ 2 := by
    by_cases e : k = 3
    · subst k
      exact cub n hn A hA
    exact higher n k (by omega) hn A hA
  obtain ⟨Y, hY, hp, he⟩ := step (entry_lt hA hc (by omega)) ⟨a, b, hab⟩
    (positive_cof hA hc)
    (fun _ _ _ _ hrs hcd h₁ h₂ h₃ => pressure hA hrs hcd h₁ h₂ h₃ opt)
    (fun _ _ _ _ hrs hcd h₁ h₂ h₃ => third_column hA hrs hcd h₁ h₂ h₃ opt)
  exact (not_le.mpr he) (opt Y hY hp)

end OMA.R_minc_integer_regular_minimum_permanent_R1_H2_R1
