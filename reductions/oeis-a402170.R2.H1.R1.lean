import OMAReductions.R_oeis_a402170_R2

-- Reduction of additive A402170, R2.H1, to two unweighted counts in row five.
-- Credit: @retiredrats. Parent criterion by @mariebks.
-- Row indices start at zero. Entries S are one more than the values in the paper.

open Real Finset OMA.S_oeis_a402170 OMA.R_oeis_a402170_R2
open scoped Classical goldenRatio
noncomputable section
namespace OMA.R_oeis_a402170_R2_H1_R1

-- Source: https://wiki.lefttosolve.com/api/lemmas/e94f2593419b3ce1b94e (via LTS Wiki)
-- The doubled distinct-label sum minSum is due to @qtyan0721.
/-- Distinct natural labels, in a doubled-sum form avoiding truncation. -/
lemma minSum (s : Finset ℕ) (f : ℕ → ℕ) (inj : Set.InjOn f ↑s) :
    s.card^2 ≤ 2*(∑ j ∈ s, f j) + s.card := by
  have aux (a : Finset ℕ) : a.card^2 ≤ 2*(∑ j ∈ a, j) + a.card := by
    induction a using Finset.induction_on_max with
    | empty => simp
    | insert x a lt ih =>
      have ne : x ∉ a := fun z => (lt x z).false
      have l : a.card ≤ x := (card_le_card (show a ⊆ range x from
        fun j hj => mem_range.mpr (lt _ hj))).trans_eq (card_range _)
      rw [card_insert_of_notMem ne,sum_insert ne]
      nlinarith
  have b := aux (s.image f)
  rw [card_image_of_injOn inj,sum_image inj] at b
  exact b

lemma minPos (s : Finset ℕ) (f : ℕ → ℕ)
    (hp : ∀ k ∈ s, 0 < f k) (hi : Set.InjOn f ↑s) :
    s.card^2 + s.card ≤ 2*(∑ k ∈ s, f k) := by
  let g := fun k => f k-1
  have ig : Set.InjOn g ↑s := by
    intro x hx y hy e
    have := hp x hx
    have := hp y hy
    apply hi hx hy
    unfold g at e; omega
  have a := minSum s g ig
  have b : (∑ k ∈ s, f k) = (∑ k ∈ s, g k) + s.card := by
    have e := sum_congr (s₁:=s) (s₂:=s) (f:=f) (g:=fun k => g k + 1) rfl
      (by intro k hk; unfold g; have := hp k hk; omega)
    simpa [sum_add_distrib] using e
  omega

set_option maxHeartbeats 12000000 in
/-- Two-sided row-three bounds. Write p(n,j) = S(n,j) - 1.
The inverse estimate follows from the row-two Beatty formula. For the
direct estimate use an omitted positive displacement p(3,j) - p(2,j).
The three injective positive coordinates p(2,j), p(3,j) - p(2,j), and
m+1-p(3,j) sum to m+1 on outputs at most m with p(3,j) > p(2,j). -/
lemma row_three_bounds {S : ℕ → ℕ → ℕ} (h : IsSumArray S) :
    ∀ j : ℕ, 3*j ≤ 8*(S 3 j-1)+3 ∧ 2*(S 3 j-1) ≤ 5*j+2 := by
  -- Source: https://wiki.lefttosolve.com/api/lemmas/3fbd63b69c12cc2a882e (via LTS Wiki)
  -- @qtyan0721: Beatty and third-row inverse estimates, specialized to S.
  -- The lower estimate is obtained from this inverse bound.
  let A (t : ℕ) : ℕ := ⌊φ * (t : ℝ)⌋₊
  let B (t : ℕ) : ℕ := A t + t

  have A0 : A 0 = 0 := by simp [A]
  have B0 : B 0 = 0 := by simp [B,A0]
  have aBounds (t : ℕ) : (A t : ℝ) ≤ φ * t ∧ φ * t < (A t : ℝ) + 1 := by
    exact ⟨Nat.floor_le (mul_nonneg goldenRatio_pos.le (Nat.cast_nonneg t)), Nat.lt_floor_add_one _⟩

  have aStrict {t : ℕ} (ht : 0 < t) : (A t : ℝ) < φ * t :=
    lt_of_le_of_ne (aBounds t).1 (goldenRatio_irrational.mul_natCast ht.ne' |>.ne_nat _).symm

  have bFloor (t : ℕ) : B t = ⌊φ ^ 2 * (t : ℝ)⌋₊ := by
    rw [goldenRatio_sq, add_mul, one_mul, Nat.floor_add_natCast (by exact mul_nonneg goldenRatio_pos.le (Nat.cast_nonneg t) : (0:ℝ) ≤ φ * t)]

  have aMono : StrictMono A := by
    apply strictMono_nat_of_lt_succ
    intro n
    have u := (aBounds n).1
    have v := (aBounds (n+1)).2
    push_cast at v
    have : (A n : ℝ) < A (n+1) := by linarith only [u,v,one_lt_goldenRatio]
    exact_mod_cast this

  have bMono : StrictMono B := by
    intro x y h
    have := aMono h
    unfold B
    omega

  have bStep (n : ℕ) : B n + 2 ≤ B (n+1) := by
    have h : A n < A (n+1) := aMono (Nat.lt_succ_self n)
    unfold B
    omega

  have bSandwich {s : ℕ} (hs : 0 < s) :
      A (A s) < B s ∧ B s < A (A s + 1) := by
    have aux : φ * (φ * (s : ℝ)) = φ * s + s := by
      rw [← mul_assoc, ← pow_two, goldenRatio_sq, add_mul, one_mul]
    have g := mul_lt_mul_of_pos_left (aStrict hs) (sub_pos.mpr one_lt_goldenRatio)
    have u := mul_lt_mul_of_pos_left (aBounds s).2 (sub_pos.mpr one_lt_goldenRatio)
    have v := (aBounds (A s + 1)).2
    push_cast at v
    have w : (B s : ℝ) = A s + (s : ℝ) := by simp [B]
    have l : (A (A s) : ℝ) < B s := by linarith only [aux,g,w,(aBounds (A s)).1]
    have r : (B s : ℝ) < A (A s + 1) := by linarith only [aux,u,w,v]
    exact ⟨by exact_mod_cast l, by exact_mod_cast r⟩

  have sep (t : ℕ) {s : ℕ} (hs : 0 < s) : A t ≠ B s := by
    rcases le_or_gt t (A s) with h|h
    · exact ((aMono.monotone h).trans_lt (bSandwich hs).1).ne
    · exact (lt_of_lt_of_le (bSandwich hs).2 (aMono.monotone h)).ne'

  have split (k : ℕ) : (∃ t, k = A t) ∨ (∃ s, 0 < s ∧ k = B s) := by
    by_cases yes : ∃ t, k = A t
    · exact Or.inl yes
    right
    let t : ℕ := ⌊((k:ℝ)+1)/φ⌋₊
    have h1 : (t:ℝ) * φ ≤ (k:ℝ)+1 :=
      (le_div_iff₀ goldenRatio_pos).mp (Nat.floor_le (div_nonneg (by positivity) goldenRatio_pos.le))
    have h2 : (k:ℝ) + 1 < ((t:ℝ)+1)*φ :=
      (div_lt_iff₀ goldenRatio_pos).mp (Nat.lt_floor_add_one _)
    have h3 : φ * (t:ℝ) < (k:ℝ)+1 := by
      refine lt_of_le_of_ne (by linarith only [h1]) ?_
      intro e
      by_cases ht : t = 0
      · rw [ht, Nat.cast_zero, mul_zero] at e
        linarith [(Nat.cast_nonneg k : (0:ℝ) ≤ k)]
      exact (goldenRatio_irrational.mul_natCast ht).ne_nat (k+1) (by push_cast; exact e)
    have h4 : φ * (t:ℝ) < (k:ℝ) := by
      by_contra! e
      exact yes ⟨t, ((Nat.floor_eq_iff (by exact mul_nonneg goldenRatio_pos.le (Nat.cast_nonneg t) : (0:ℝ) ≤ φ*t)).mpr ⟨e,h3⟩).symm⟩
    have lt : t < k := by
      have : (t:ℝ) < k := by nlinarith only [h4,one_lt_goldenRatio,(Nat.cast_nonneg t : (0:ℝ) ≤ t)]
      exact_mod_cast this
    refine ⟨k-t, by omega, ?_⟩
    rw [bFloor]
    symm
    apply (Nat.floor_eq_iff (by have := goldenRatio_pos; positivity : (0:ℝ) ≤ φ^2 * ((k-t:ℕ):ℝ))).mpr
    rw [Nat.cast_sub lt.le]
    have r1 := mul_lt_mul_of_pos_left h4 goldenRatio_pos
    have r2 := mul_lt_mul_of_pos_left h2 goldenRatio_pos
    have r3 := congrArg (fun x : ℝ => x * (t:ℝ)) goldenRatio_sq
    rw [goldenRatio_sq]
    constructor <;> linarith only [r1,r2,r3,goldenRatio_sq]

  have nextHigh (w : ℕ) : ∃ t, B w + 1 = A t := by
    rcases split (B w + 1) with h|⟨s,_,e⟩
    · exact h
    have hw : w < s := bMono.lt_iff_lt.mp (by omega)
    have := bMono.monotone (show w+1 ≤ s by omega)
    have := bStep w
    omega
  let p (S : ℕ → ℕ → ℕ) (n k : ℕ) := S n k - 1
  have border (n : ℕ) : p S n 0 = 0 := by simp [p,h.1]
  have top (k : ℕ) : p S 0 k = 0 := by simp [p,h.2.1]
  have plus (n k : ℕ) : S n k = p S n k + 1 := by
    have t : 1 ≤ S n k := by
      by_cases hn : n = 0
      · simp [hn,h.2.1]
      by_cases hk : k = 0
      · simp [hk,h.1]
      exact (h.2.2 n k (by omega) (by omega)).1.1
    unfold p; omega
  have legal {n k i j : ℕ} (hi : i < n) (hj : j < k) :
      p S n k + p S i j ≠ p S i k + p S n j := by
    have e := (h.2.2 n k (by omega) (by omega)).1.2 i hi j hj
    rw [plus n k, plus i j, plus i k, plus n j] at e
    omega
  have smaller {n k v : ℕ} (hn : 0 < n) (hv : v < p S n k) :
      ∃ i < n, ∃ j < k, v + p S i j = p S i k + p S n j := by
    have hk : 0 < k := Nat.pos_of_ne_zero (by intro e; rw [e,border] at hv; omega)
    by_contra! no
    have b : S n k ≤ v+1 := by
      apply (h.2.2 n k hn hk).2
      refine ⟨by omega, ?_⟩
      intro i hi j hj
      rw [plus i j,plus i k,plus n j]
      have := no i hi j hj
      omega
    rw [plus] at b; omega
  have inj {n : ℕ} (hn : 0 < n) : Function.Injective (p S n) := by
    have e {j k : ℕ} (a : j < k) : p S n k ≠ p S n j := by
      have q := legal hn a
      rw [top,top] at q; omega
    intro i j h'
    rcases lt_trichotomy i j with a|a|a
    · exact (e a h'.symm).elim
    · exact a
    · exact (e a h').elim
  have one (k : ℕ) : p S 1 k = k := by
    induction k using Nat.strong_induction_on with
    | h k ih =>
      rcases lt_trichotomy (p S 1 k) k with a|a|a
      · have := inj (n:=1) (by decide) (ih _ a)
        omega
      · exact a
      · obtain ⟨i,hi,j,hj,e⟩ := smaller (by decide : 0 < 1) a
        obtain rfl : i = 0 := by omega
        rw [top, top, ih _ hj] at e
        omega
  have unequal {j k : ℕ} (hj : j < k) : p S 2 k + j ≠ k + p S 2 j := by
    have e := legal (by decide : 1 < 2) hj
    rw [one,one] at e
    exact e

  have rowTwo (k : ℕ) :
      (∀ t, k = A t → p S 2 k = B t) ∧ (∀ t, k = B t → p S 2 k = A t) := by
    induction k using Nat.strong_induction_on with
    | h k ih =>
      have prev {i j : ℕ} (a : j < k) (b : i < 2) (v : ℕ)
          (e : v + p S i j = p S i k + p S 2 j) :
          v = p S 2 j ∨ v+j = k + p S 2 j := by
        rcases (show i = 0 ∨ i = 1 by omega) with rfl|rfl
        · rw [top,top] at e; omega
        · rw [one,one] at e; omega
      have avoid {j : ℕ} (hj : j < k) : p S 2 k ≠ p S 2 j := fun e =>
        hj.ne (inj (by decide) e).symm
      by_cases zero : k = 0
      · subst k
        constructor
        · intro t e
          have := aMono.injective (A0.trans e); subst t; simp [border,B0]
        · intro t e
          have := bMono.injective (B0.trans e); subst t; simp [border,A0]
      have earlier (j : ℕ) (hj : j < k) :
          (∃ u, j=A u ∧ p S 2 j=B u) ∨ (∃ u, 0<u ∧ j=B u ∧ p S 2 j=A u) := by
        rcases split j with ⟨u,e⟩|⟨u,hu,e⟩
        · exact Or.inl ⟨u,e,(ih j hj).1 _ e⟩
        · exact Or.inr ⟨u,hu,e,(ih j hj).2 _ e⟩
      constructor
      · intro t e
        have ht : 0 < t := by
          apply Nat.pos_of_ne_zero
          intro ht; subst t; simp [A0] at e; exact zero e
        have up : p S 2 k ≤ B t := by
          by_contra! bad
          obtain ⟨i,hi,j,hj,eq⟩ := smaller (by decide : 0<2) bad
          have ex := prev hj hi (B t) eq
          rcases earlier j hj with ⟨u,ej,eu⟩|⟨u,hu,ej,eu⟩
          · have : u < t := aMono.lt_iff_lt.mp (by omega)
            have := bMono this
            unfold B at *; omega
          · have := sep u ht
            unfold B at *; omega
        by_contra neq
        let x := p S 2 k
        have hx : x < B t := by dsimp [x]; omega
        by_cases a : k ≤ x
        · let u := x-k
          have ut : u < t := by dsimp [u]; unfold B at hx; omega
          have aj : A u < k := by have := aMono ut; omega
          have z := unequal aj
          rw [(ih _ aj).1 u rfl] at z
          unfold B at z; dsimp [u,x] at *; omega
        have lt : x < k := by omega
        have smallerB (u : ℕ) (eu : x=B u) : False := by
          have adj : A u < k := by unfold B at eu; omega
          exact avoid adj (eu.trans ((ih _ adj).1 _ rfl).symm)
        rcases split x with ⟨u,eu⟩|⟨u,_,eu⟩
        · have au : A u < k := by omega
          have bu : k < B u := by
            by_contra! bd
            rcases bd.eq_or_lt with b|b
            · have := sep t (show 0<u by
                apply Nat.pos_of_ne_zero
                intro hu; subst u; simp [B0] at b; omega)
              omega
            exact avoid b (eu.trans ((ih _ b).2 _ rfl).symm)
          let d := k-x
          have du : d < u := by dsimp [d]; unfold B at bu; omega
          have ad := aMono du
          have bd : B d < k := by unfold B; dsimp [d] at *; omega
          have z := unequal bd
          rw [(ih _ bd).2 _ rfl] at z
          unfold B at z; dsimp [d,x] at *; omega
        · exact smallerB u eu
      · intro t e
        have ht : 0 < t := by
          apply Nat.pos_of_ne_zero
          intro ht; subst t; simp [B0] at e; exact zero e
        have up : p S 2 k ≤ A t := by
          by_contra! bad
          obtain ⟨i,hi,j,hj,eq⟩ := smaller (by decide : 0<2) bad
          have ex := prev hj hi (A t) eq
          rcases earlier j hj with ⟨u,ej,eu⟩|⟨u,hu,ej,eu⟩
          · by_cases hu : u = 0
            · subst u; simp [A0,B0] at eu ej; have := aMono ht; rw [A0] at this; unfold B at e; omega
            have := sep t (show 0<u by omega)
            unfold B at *; omega
          · have : u < t := bMono.lt_iff_lt.mp (by omega)
            have := aMono this
            unfold B at *; omega
        by_contra neq
        have lt : p S 2 k < A t := by omega
        rcases split (p S 2 k) with ⟨u,eu⟩|⟨u,_,eu⟩
        · have := bMono (show u < t from aMono.lt_iff_lt.mp (by omega))
          have adj : B u < k := by omega
          exact avoid adj (eu.trans ((ih _ adj).2 u rfl).symm)
        · have adj : A u < k := by unfold B at eu e; omega
          exact avoid adj (eu.trans ((ih _ adj).1 u rfl).symm)
  /- The strong record property used here needs the displacement, not just the row value. -/
  have high {j t : ℕ} (hj : j < A t) :
      p S 2 j + A t < p S 2 (A t) + j := by
    rw [(rowTwo _).1 t rfl]
    rcases split j with ⟨u,eu⟩|⟨u,hu,eu⟩
    · rw [(rowTwo j).1 u eu]
      have : u < t := aMono.lt_iff_lt.mp (by omega)
      unfold B; omega
    · rw [(rowTwo j).2 u eu]
      unfold B at *; omega

  have low {j t : ℕ} (hj : j < B t) :
      p S 2 (B t) + j < p S 2 j + B t := by
    rw [(rowTwo _).2 t rfl]
    rcases split j with ⟨u,eu⟩|⟨u,hu,eu⟩
    · rw [(rowTwo j).1 u eu]
      have : t ≠ 0 := by intro z; simp [z,B0] at hj
      unfold B at *; omega
    · rw [(rowTwo j).2 u eu]
      have : u < t := bMono.lt_iff_lt.mp (by omega)
      unfold B at *; omega

  /- At a high column missing a prescribed value, either an earlier small
  output accounts for the delay, or some row of index ≥ 3 is responsible. -/
  have predecessor {n t w : ℕ} (hn : 1 ≤ n)
      (miss : ∀ j ≤ A t, p S n j ≠ w) :
      (∃ j ≤ A t, p S n j < w ∧ A t + p S n j ≤ j + w) ∨
      (∃ i, 3 ≤ i ∧ i < n ∧ ∃ j < A t, w + p S i j = p S i (A t) + p S n j) := by
    rcases lt_trichotomy (p S n (A t)) w with a|a|a
    · exact Or.inl ⟨A t,le_rfl,a,by omega⟩
    · exact (miss _ le_rfl a).elim
    obtain ⟨i,hi,j,hj,e⟩ := smaller hn a
    rcases (show i=0 ∨ i=1 ∨ i=2 ∨ 3 ≤ i by omega) with rfl|rfl|rfl|large
    · rw [top,top] at e
      exact (miss j hj.le (by omega)).elim
    · rw [one,one] at e
      exact Or.inl ⟨j,hj.le,by omega,by omega⟩
    · have := high hj
      exact Or.inl ⟨j,hj.le,by omega,by omega⟩
    · exact Or.inr ⟨i,large,hi,j,hj,e⟩

  /- A sufficient choice of checking columns. The checks use only rows 3,...,n-1.
  The upper bounds for other values are not hypotheses. -/
  have calendar {n : ℕ} (hn : 1 ≤ n) (f : ℕ → ℕ)
      (gap : ∀ x w, x < w → f x + w < f w + x)
      (good : ∀ w, 0 < w → ∃ t, f w = A t ∧
        ∀ i, 3 ≤ i → i < n → ∀ j < f w,
          w + p S i j ≠ p S i (f w) + p S n j) :
      ∀ w, ∃ k ≤ f w, p S n k = w := by
    intro w
    induction w using Nat.strong_induction_on with
    | h w ih =>
      by_cases hw : w = 0
      · subst w
        exact ⟨0,Nat.zero_le _,border n⟩
      by_contra! miss
      obtain ⟨t,ht,clean⟩ := good w (by omega)
      rw [ht] at clean miss
      rcases predecessor hn miss with ⟨j,_,small,delay⟩|⟨i,hi,hin,j,hj,e⟩
      · obtain ⟨k,hk,eq⟩ := ih _ small
        have eq' := inj hn eq
        have := gap _ _ small
        omega
      · exact clean i hi hin j hj e

  have thirdBound (w : ℕ) : ∃ k ≤ B w + 1, p S 3 k = w := by
    apply calendar (n:=3) (by decide) (fun x => B x + 1) _ _ w
    · intro x y xy
      have := aMono xy
      unfold B; omega
    · intro x _
      obtain ⟨t,e⟩ := nextHigh x
      exact ⟨t,e, by intro i l r; omega⟩
  have thirdInverse (k : ℕ) : k ≤ B (p S 3 k) + 1 := by
    obtain ⟨t,ht,eq⟩ := thirdBound (p S 3 k)
    exact (inj (n:=3) (by decide) eq) ▸ ht

  -- The missing displacement and the three-coordinate count give the upper estimate.
  /- All earlier differences avoid the given positive displacement. -/
  let Absent (S : ℕ → ℕ → ℕ) (t x : ℕ) :=
    ∀ j ≤ t, p S 3 j ≠ p S 2 j + x


  have absent_bound {x t : ℕ} (_hx : 0 < x) (hm : Absent S t x) {k : ℕ} (hk : k ≤ t) :
      (∀ r, k = A r → p S 3 k < k + r + x) ∧
      (∀ u, 0 < u → k = B u → p S 3 k ≤ k + A u + x) := by
    induction k using Nat.strong_induction_on with
    | h k ih =>
      have base (j : ℕ) (hj : j < k) := ih j hj (hj.le.trans hk)
      constructor
      · intro r kr
        have pr : p S 2 k = k + r := by rw [(rowTwo k).1 r kr]; unfold B; omega
        have prev (j : ℕ) (hj : j < k) : p S 3 j < j + r + x := by
          rcases split j with ⟨s,js⟩|⟨u,hu,ju⟩
          · have sr : s < r := aMono.lt_iff_lt.mp (by omega)
            have := (base j hj).1 s js
            omega
          · have ru : A u < r := aMono.lt_iff_lt.mp (by have := (bSandwich hu).1;omega)
            have := (base j hj).2 u hu ju
            omega
        by_contra! large
        have neq := hm k hk
        obtain ⟨i,hi,j,hj,e⟩ := smaller (n:=3) (k:=k) (v:=p S 2 k+x) (by decide) (by omega)
        have := prev j hj
        have ne := hm j (hj.le.trans hk)
        rcases (show i=0 ∨ i=1 ∨ i=2 by omega) with rfl|rfl|rfl
        · rw [top,top] at e; omega
        · rw [one,one] at e; omega
        · omega
      · intro u hu ku
        by_contra! large
        obtain ⟨i,hi,j,hj,e⟩ := smaller (n:=3) (k:=k) (v:=k+A u+x) (by decide) large
        have prev : p S 3 j < j + A u + x := by
          rcases split j with ⟨s,js⟩|⟨v,hv,jv⟩
          · have le : s < A u + 1 := aMono.lt_iff_lt.mp (by have := (bSandwich hu).2;omega)
            have := (base j hj).1 s js
            omega
          · have vu : A v < A u := aMono (bMono.lt_iff_lt.mp (by omega))
            have := (base j hj).2 v hv jv
            omega
        have gap := low (t:=u) (j:=j) (by omega)
        rw [← ku] at gap
        rcases (show i=0 ∨ i=1 ∨ i=2 by omega) with rfl|rfl|rfl
        · rw [top,top] at e; omega
        · rw [one,one] at e; omega
        · omega

  have index_le (r : ℕ) : 50*r ≤ 31*(A r+1) := by
    have phi_ge : 50 ≤ 31*φ := by nlinarith only [goldenRatio_sq,one_lt_goldenRatio]
    have a := mul_le_mul_of_nonneg_right phi_ge (Nat.cast_nonneg (α:=ℝ) r)
    have b : 50*(r:ℝ) ≤ 31*(A r+1:ℝ) := by linarith only [a,(aBounds r).2]
    exact_mod_cast b

  have lower3 (j : ℕ) : 3*j ≤ 8*p S 3 j + 3 := by
    have phi_le : 3*φ ≤ 5 := by nlinarith only [goldenRatio_sq, one_lt_goldenRatio]
    have a (x : ℕ) : 3*A x ≤ 5*x := by
      have y := mul_le_mul_of_nonneg_right phi_le (Nat.cast_nonneg (α:=ℝ) x)
      have z : (3:ℝ)*A x ≤ 5*x := by linarith only [y,(aBounds x).1]
      exact_mod_cast z
    have m := thirdInverse j
    unfold B at m
    have z := a (p S 3 j)
    omega

  have triple {m : ℕ} (s : Finset ℕ) (a b c : ℕ → ℕ)
      (pa : ∀ j ∈ s, 0 < a j) (pb : ∀ j ∈ s, 0 < b j) (pc : ∀ j ∈ s, 0 < c j)
      (ia : Set.InjOn a s) (ib : Set.InjOn b s) (ic : Set.InjOn c s)
      (eq : ∀ j ∈ s, a j+b j+c j=m+1) : 3*s.card ≤ 2*m := by
    have ta := minPos s a pa ia
    have tb := minPos s b pb ib
    have tc := minPos s c pc ic
    have v : (∑ j ∈ s, (a j+b j+c j)) = ∑ _j ∈ s, (m+1) := sum_congr rfl eq
    rw [sum_add_distrib,sum_add_distrib,sum_const,smul_eq_mul] at v
    by_cases h : s.card = 0
    · omega
    apply le_of_mul_le_mul_left _ (Nat.pos_of_ne_zero h)
    nlinarith only [ta,tb,tc,v,Nat.zero_le s.card]

  let good (S : ℕ → ℕ → ℕ) (k : ℕ) :=
    (Icc 1 k).filter fun j => p S 2 j < p S 3 j

  let lows (S : ℕ → ℕ → ℕ) (k m : ℕ) :=
    (Icc 1 k).filter fun j => p S 3 j ≤ m


  have hit_all {k : ℕ} {m : ℕ} (hm : 8*m+3 ≤ 3*k) : m ≤ (lows S k m).card := by
    have sub : Icc 1 m ⊆ (lows S k m).image (p S 3) := by
      intro y hy
      obtain ⟨pos,le⟩ := mem_Icc.mp hy
      obtain ⟨j,_,out⟩ := thirdBound y
      have a := lower3 j
      have nz : j ≠ 0 := by intro z;rw [z,border] at out;omega
      exact mem_image.mpr ⟨j,mem_filter.mpr ⟨mem_Icc.mpr ⟨by omega,by omega⟩,by omega⟩,out⟩
    simpa using (card_le_card sub).trans card_image_le

  have low_count (k m : ℕ) : 3*(good S k ∩ lows S k m).card ≤ 2*m := by
    let P := good S k ∩ lows S k m
    have spec (j : ℕ) (hj : j ∈ P) :
        1 ≤ j ∧ p S 2 j < p S 3 j ∧ p S 3 j ≤ m := by
      obtain ⟨a,b⟩ := mem_inter.mp hj
      exact ⟨(mem_Icc.mp (mem_filter.mp a).1).1,(mem_filter.mp a).2,(mem_filter.mp b).2⟩
    apply triple P (p S 2) (fun j => p S 3 j-p S 2 j) (fun j => m+1-p S 3 j)
    · intro j hj
      have := spec j hj
      have a := (inj (n:=2) (by decide)).ne (show j ≠ 0 by omega)
      rw [border] at a
      omega
    · intro j hj; have := spec j hj; omega
    · intro j hj; have := spec j hj; omega
    · exact (inj (n:=2) (by decide)).injOn
    · intro i hi j hj e
      dsimp at e
      have a := spec i hi
      have b := spec j hj
      rcases lt_trichotomy i j with lt|eq|gt
      · have := legal (by decide : 2 < 3) lt; omega
      · exact eq
      · have := legal (by decide : 2 < 3) gt; omega
    · intro i hi j hj e
      dsimp at e
      have a := spec i hi
      have b := spec j hj
      exact inj (n:=3) (by decide) (by omega)
    · intro j hj; have := spec j hj; omega

  have good_count {k : ℕ} (hk : 0 < k) : 24*(good S k).card ≤ 21*k+10 := by
    let m := (3*k-3)/8
    have h1 := hit_all (k:=k) (m:=m) (by dsimp [m];omega)
    have h2 := low_count k m
    have sub : good S k ∪ lows S k m ⊆ Icc 1 k :=
      union_subset (filter_subset _ _) (filter_subset _ _)
    have h3 : (good S k ∪ lows S k m).card ≤ k := (card_le_card sub).trans (by simp)
    have h4 := card_union_add_card_inter (good S k) (lows S k m)
    dsimp [m] at *
    omega

  have absent (k : ℕ) :
      ∃ x, 0 < x ∧ x ≤ (good S k).card+1 ∧ Absent S k x := by
    by_contra! bad
    let f (j : ℕ) := p S 3 j - p S 2 j
    have sub : Icc 1 ((good S k).card+1) ⊆ (good S k).image f := by
      intro x hx
      obtain ⟨pos,le⟩ := mem_Icc.mp hx
      have a := bad x pos le
      unfold Absent at a
      push Not at a
      obtain ⟨j,hj,e⟩ := a
      have z := border 3
      have nz : j ≠ 0 := by intro h0; rw [h0,z] at e; omega
      exact mem_image.mpr ⟨j, mem_filter.mpr ⟨mem_Icc.mpr ⟨by omega,hj⟩, by omega⟩,
        by unfold f;omega⟩
    have a := (card_le_card sub).trans card_image_le
    simp at a

  have upper (k : ℕ) : 2*p S 3 k ≤ 5*k+2 := by
    by_cases hk : k = 0
    · rw [hk,border];omega
    obtain ⟨x,hx,le,hm⟩ := absent k
    have a := absent_bound hx hm (Nat.le_refl k)
    have c := good_count (Nat.pos_of_ne_zero hk)
    rcases split k with ⟨r,kr⟩|⟨u,hu,ku⟩
    · have := a.1 r kr
      have := index_le r
      omega
    · have := a.2 u hu ku
      have := index_le (A u)
      have := (bSandwich hu).1
      omega

  exact fun j => ⟨lower3 j, upper j⟩

-- Source: https://github.com/lefttosolve2/open-math-agents/blob/main/reductions/oeis-a402170.R1.lean (via LTS Wiki)
-- @masmt555, theorem entry_upper, retained in its stated form.
/-- At most one positive value is excluded by each upper-left corner of a rectangle. -/
theorem entry_upper {S : ℕ → ℕ → ℕ} (h : IsSumArray S) (n k : ℕ) :
    S n k ≤ n*k+1 := by
  classical
  by_cases nz : n=0
  · subst n; simp [h.2.1]
  by_cases kz : k=0
  · subst k; simp [h.1]
  let pairs := range n ×ˢ range k
  let excluded (ij : ℕ × ℕ) := S ij.1 k + S n ij.2 - S ij.1 ij.2
  by_contra! large
  have sub : Icc 1 (n*k+1) ⊆ pairs.image excluded := by
    intro v hv
    obtain ⟨vlo,vhi⟩ := mem_Icc.mp hv
    have bad : ∃ i<n, ∃ j<k, v+S i j = S i k+S n j := by
      by_contra! clean
      have := (h.2.2 n k (by omega) (by omega)).2 ⟨vlo,clean⟩
      omega
    obtain ⟨i,hi,j,hj,e⟩ := bad
    exact mem_image.mpr ⟨(i,j),mem_product.mpr ⟨mem_range.mpr hi,mem_range.mpr hj⟩,
      by dsimp [excluded]; omega⟩
  have card := (card_le_card sub).trans (card_image_le (f:=excluded))
  simp [pairs, card_product] at card

lemma below (j z : ℚ) (hz : 0 < z) (hlt : z < j) :
    820 / j ≤ 400 * (z / j^2) + 260 / z + 60 / (j-z) := by
  have hj : 0 < j := hz.trans hlt
  have h : 0 < j-z := sub_pos.mpr hlt
  field_simp
  linarith only [mul_nonneg h.le (sq_nonneg (5*z-3*j)),
    mul_nonneg hj.le (sq_nonneg (170*z-99*j)), pow_nonneg hj.le 3]

lemma above (j z : ℚ) (hj : 0 < j) (hlt : j < z) :
    820 / j ≤ 400 * (z / j^2) + 260 / z + 32 / (z-j) := by
  have hz : 0 < z := hj.trans hlt
  have h : 0 < z-j := sub_pos.mpr hlt
  field_simp
  linarith only [mul_nonneg h.le (sq_nonneg (20*z-27*j)),
    mul_nonneg hj.le (sq_nonneg (520*z-697*j)), pow_nonneg hj.le 3]

lemma nonzero {S : ℕ → ℕ → ℕ} (h : IsSumArray S) {n j : ℕ}
    (hn : 0 < n) (hj : 0 < j) : 0 < S n j - 1 := by
  have a := pos h (n:=n) (k:=j)
  have b : S n j ≠ S n 0 := (row_inj h hn).ne (by omega)
  rw [h.1] at b
  omega

lemma not_diag {S : ℕ → ℕ → ℕ} (h : IsSumArray S) {n j : ℕ}
    (hn : 2 ≤ n) (hj : 0 < j) : S n j - 1 ≠ j := by
  have a := (h.2.2 n j (by omega) hj).1.2 1 (by omega) 0 hj
  rw [first h j, h.1, h.1] at a
  omega

lemma last_eq (t : ℕ) : Icc 1 (t+1) = insert (t+1) (Icc 1 t) := by
  ext j; simp [mem_Icc]; omega

lemma tail_cost (T : ℕ) : (∑ j ∈ Icc 1 T, 1 / (j:ℚ)^2) ≤ 2 - 2 / (T+1:ℚ) := by
  induction T with
  | zero => norm_num
  | succ t ih =>
    rw [last_eq, sum_insert (by simp)]
    push_cast
    have h : 1 / ((t:ℚ)+1)^2 ≤ 2 / (t+1:ℚ) - 2 / (t+1+1:ℚ) := by
      field_simp
      linarith only [Nat.cast_nonneg (α:=ℚ) t]
    linarith only [ih,h]

set_option maxHeartbeats 11000000 in
/-- The bound is uniform in the prefix. In each term j moves forward to k,
and the source coordinate j is injective on the selected columns. -/
lemma third_obstruction {S : ℕ → ℕ → ℕ} (h : IsSumArray S)
    {n v T : ℕ} (hn : 2 ≤ n) (hn' : n ≤ 5) (hv : 0 < v) {E : Finset ℕ}
    (hE : E ⊆ Icc 1 T)
    (he : ∀ k ∈ E, ∃ j, j < k ∧ v < S n j ∧ v + S 3 j = S 3 k + S n j) :
    1554 * (∑ k ∈ E, 1 / (k : ℚ)) ≤ 1101 * (∑ k ∈ Icc 1 T, 1 / (k : ℚ)) +
      800*((v-1:ℕ):ℚ) + 976 := by
  let u (j : ℕ) : ℚ := 1 / (j : ℚ)

  let mass (s : Finset ℕ) : ℚ := ∑ j ∈ s, u j

  let cost (p j : ℕ) : ℚ := (p : ℚ) / (j : ℚ)^2

  let charge (p z j : ℕ) : ℚ :=
    25*u p + 260*u z + 60*u (j-z) + 32*u (z-j)

  have u_nonneg (j : ℕ) : 0 ≤ u j := by unfold u; positivity

  have u_anti {i j : ℕ} (hi : 0 < i) (hij : i ≤ j) : u j ≤ u i := by
    unfold u
    exact one_div_le_one_div_of_le (by positivity) (by exact_mod_cast hij)
  have edge_price {p z j : ℕ} (hj : 0 < j) (hz : 0 < z) (hne : z ≠ j) :
      820*u j ≤ 400 * cost z j + charge p z j := by
    have hp := u_nonneg p
    rcases lt_or_gt_of_ne hne with h|h
    · have a := below (j:ℚ) z (by positivity) (by exact_mod_cast h)
      have b := u_nonneg (z-j)
      unfold charge cost u at *
      rw [Nat.cast_sub h.le]
      simp only [div_eq_mul_inv] at *
      linarith only [a,hp,b]
    · have a := above (j:ℚ) z (by positivity) (by exact_mod_cast h)
      have b := u_nonneg (j-z)
      unfold charge cost u at *
      rw [Nat.cast_sub h.le]
      simp only [div_eq_mul_inv] at *
      linarith only [a,hp,b]
  have mass_max {T : ℕ} {s : Finset ℕ} (hsize : s.card ≤ T)
      (hp : ∀ j ∈ s, 0 < j) : mass s ≤ mass (Icc 1 T) := by
    let t := Icc 1 T
    have small : (s \ t).card ≤ (t \ s).card := by
      have a := card_sdiff_add_card_inter s t
      have b := card_sdiff_add_card_inter t s
      rw [inter_comm t] at b
      have ht : t.card = T := by simp [t]
      omega
    have hi : mass (s \ t) ≤ (s \ t).card * u T := by
      calc
        _ ≤ ∑ _j ∈ s \ t, u T := by
          refine sum_le_sum fun j hj => ?_
          obtain ⟨hj,hn⟩ := mem_sdiff.mp hj
          have h0 := hp j hj
          have h1 : T < j := by simp [t,mem_Icc] at hn; omega
          exact u_anti (by have := card_pos.mpr ⟨j,hj⟩; omega) h1.le
        _ = _ := by simp
    have lo : (t \ s).card * u T ≤ mass (t \ s) := by
      calc
        _ = ∑ _j ∈ t \ s, u T := by simp
        _ ≤ _ := by
          refine sum_le_sum fun j hj => ?_
          obtain ⟨h1,h2⟩ := mem_Icc.mp (mem_sdiff.mp hj).1
          exact u_anti h1 h2
    have diff : mass (s \ t) ≤ mass (t \ s) :=
      hi.trans ((mul_le_mul_of_nonneg_right (by exact_mod_cast small) (u_nonneg T)).trans lo)
    have hs : mass (s \ t) + mass (s ∩ t) = mass s := by
      unfold mass; rw [add_comm, sum_inter_add_sum_sdiff]
    have ht : mass (t \ s) + mass (s ∩ t) = mass t := by
      unfold mass; rw [add_comm, inter_comm s, sum_inter_add_sum_sdiff]
    change mass s ≤ mass t
    linarith

  have count_cost (T : ℕ) (f : ℕ → ℕ)
      (hi : ∀ a b, 0 < f a → 0 < f b → f a = f b → a = b) :
      (∑ j ∈ Icc 1 T, u (f j)) ≤ mass (Icc 1 T) := by
    let s := (Icc 1 T).filter fun j => 0 < f j
    have hu : (∑ j ∈ s, u (f j)) = ∑ j ∈ Icc 1 T, u (f j) := by
      apply sum_filter_of_ne
      intro j _ h
      by_contra! hz
      exact h (by simp [u,Nat.eq_zero_of_le_zero hz])
    have hinj : Set.InjOn f s := by
      exact fun _ ha _ hb => hi _ _ (mem_filter.mp ha).2 (mem_filter.mp hb).2
    rw [← hu, ← sum_image hinj (f:=u)]
    apply mass_max
    · exact card_image_le.trans (le_trans (card_filter_le _ _) (by simp))
    · intro j hj
      obtain ⟨k,hk,rfl⟩ := mem_image.mp hj
      exact (mem_filter.mp hk).2

  have full_price {S : ℕ → ℕ → ℕ} (h : IsSumArray S)
      {i n : ℕ} (hi : 0 < i) (hn : 2 ≤ n) (T : ℕ) :
      (∑ j ∈ Icc 1 T, charge (S i j-1) (S n j-1) j) ≤ 377 * mass (Icc 1 T) := by
    have row (m : ℕ) (hm : 1 ≤ m) :
        (∑ j ∈ Icc 1 T, u (S m j-1)) ≤ mass (Icc 1 T) := by
      apply count_cost
      intro a b ha hb he
      exact row_inj h hm (by omega)
    have a := row i hi
    have b := row n (by omega)
    have c : (∑ j ∈ Icc 1 T, u (j - (S n j-1))) ≤ mass (Icc 1 T) := by
      apply count_cost
      intro x y hx hy he
      have := pos h (n:=n) (k:=x)
      have := pos h (n:=n) (k:=y)
      apply displacement_injective h hn
      dsimp
      omega
    have d : (∑ j ∈ Icc 1 T, u ((S n j-1) - j)) ≤ mass (Icc 1 T) := by
      apply count_cost
      intro x y hx hy he
      apply displacement_injective h hn
      dsimp
      omega
    simp only [charge,sum_add_distrib,← mul_sum]
    linarith only [a,b,c,d]
  have partial_cost {T : ℕ} {J : Finset ℕ} (hJ : J ⊆ Icc 1 T) (w : ℕ) :
      (∑ j ∈ J, cost w j) ≤ 2 * (w:ℚ) := by
    have a : (∑ j ∈ J, 1 / (j:ℚ)^2) ≤ 2 := by
      refine (sum_le_sum_of_subset_of_nonneg hJ (by intros; positivity)).trans ?_
      exact (tail_cost T).trans (sub_le_self _ (by positivity))
    simp only [cost,div_eq_mul_inv,one_mul,← mul_sum] at *
    rw [mul_comm (2:ℚ)]
    exact mul_le_mul_of_nonneg_left a (by positivity)
  have compare_edge {a b z j k v : ℕ} (hj : 0 < j) (hjk : j < k) (hv : 0 < v)
      (ha : 0 < a) (hb : 0 < b) (hz : 0 < z) (he : v+a = b+z) :
      cost (b-1) k + cost (z-1) j ≤ cost (a-1) j + cost (v-1) j := by
    have h : cost (b-1) k ≤ cost (b-1) j := by
      unfold cost
      gcongr
    apply (add_le_add_left h _).trans
    unfold cost
    rw [← add_div,← add_div,← Nat.cast_add,← Nat.cast_add]
    exact le_of_eq (by rw [show b-1+(z-1) = a-1+(v-1) by omega])
  let Drop (S : ℕ → ℕ → ℕ) (n v i k : ℕ) : Prop :=
    ∃ j, j < k ∧ v < S n j ∧ v + S i j = S i k + S n j

  have lifted {a j : ℕ} (hj : 0 < j) (ha : 0 < a) (hl : 3*j ≤ 8*a+3) :
      216*u j ≤ 400*cost a j + 25*u a + 84*cost 1 j := by
    have z : (3:ℚ)*j ≤ 8*a+3 := by exact_mod_cast hl
    unfold u cost
    push_cast
    field_simp
    linarith only [sq_nonneg (8*(a:ℚ)-3*j),
      mul_le_mul_of_nonneg_left z (Nat.cast_nonneg (α:=ℚ) a),
      Nat.cast_nonneg (α:=ℚ) a,
      mul_nonneg (Nat.cast_nonneg (α:=ℚ) a) (Nat.cast_nonneg (α:=ℚ) j)]

  have sink3 {p z j : ℕ} (hj : 0 < j) (hp : 0 < p) (hz : 0 < z) (hle : z ≤ 5*j)
      (hl : 3*j ≤ 8*p+3) :
      276*u j ≤ 400 * cost p j + charge p z j + 84*cost 1 j := by
    have a := lifted hj hp hl
    have b : 60*u j ≤ 260*u z + 32*u (z-j) := by
      rcases le_or_gt z j with h|h
      · linarith only [u_anti hz h,u_nonneg j,u_nonneg (z-j)]
      · have c := u_anti hz hle
        have d := u_anti (Nat.sub_pos_of_lt h) (show z-j ≤ 4*j by omega)
        have e : 5*u (5*j) = u j := by unfold u; push_cast; ring
        have f : 4*u (4*j) = u j := by unfold u; push_cast; ring
        linarith only [c,d,e,f]
    unfold charge
    linarith only [a,b,u_nonneg (j-z)]


  have extra_edge {p j : ℕ} (hj : 0 < j) (hp : 0 < p) (hl : 2*p ≤ 5*j+2) :
      10*u j ≤ 25*u p + 4*cost 1 j := by
    have z : (2:ℚ)*p ≤ 5*j+2 := by exact_mod_cast hl
    unfold u cost
    push_cast
    field_simp
    linarith only [sq_nonneg (2*(p:ℚ)-5*j),mul_le_mul_of_nonneg_left z
      (Nat.cast_nonneg (α:=ℚ) p)]

  have source3_price {p z j : ℕ} (hj : 0 < j) (hp : 0 < p)
      (hz : 0 < z) (hne : z ≠ j) (hl : 2*p ≤ 5*j+2) :
      830*u j ≤ 400 * cost z j + charge p z j + 4*cost 1 j := by
    have a := edge_price (p:=0) hj hz hne
    have b := extra_edge hj hp hl
    unfold charge at *
    have c : u 0 = 0 := by simp [u]
    linarith only [a,b,c]

  have prices3 {n T : ℕ} (hn : 2 ≤ n) (hn' : n ≤ 5)
      {J : Finset ℕ} (hJ : J ⊆ Icc 1 T) :
      554 * mass J - 101 * mass (Icc 1 T) ≤
        400 * ((∑ j ∈ J, cost (S n j-1) j) +
          ∑ j ∈ Icc 1 T \ J, cost (S 3 j-1) j) + 176 := by
    have hi : 0 < 3 := by decide
    let C := fun j => charge (S 3 j-1) (S n j-1) j
    have a : 830 * mass J ≤ 400 * (∑ j ∈ J, cost (S n j-1) j) + (∑ j ∈ J, C j) + 4*(∑ j ∈ J, cost 1 j) := by
      unfold mass
      rw [mul_sum,mul_sum,mul_sum,← sum_add_distrib,← sum_add_distrib]
      apply sum_le_sum
      intro j hj
      have hj' := (mem_Icc.mp (hJ hj)).1
      exact source3_price hj' (nonzero h hi hj') (nonzero h (by omega) hj') (not_diag h hn hj') ((row_three_bounds h j).2)
    have b : 276 * mass (Icc 1 T \ J) ≤
        400 * (∑ j ∈ Icc 1 T \ J, cost (S 3 j-1) j) + (∑ j ∈ Icc 1 T \ J, C j) + 84 * (∑ j ∈ Icc 1 T \ J, cost 1 j) := by
      unfold mass
      rw [mul_sum,mul_sum,mul_sum,← sum_add_distrib,← sum_add_distrib]
      apply sum_le_sum
      intro j hj
      have hj' := (mem_Icc.mp (mem_sdiff.mp hj).1).1
      have aux := Nat.mul_le_mul_right j hn'
      have bound := entry_upper h n j
      exact sink3 hj' (nonzero h hi hj') (nonzero h (by omega) hj') (by omega) ((row_three_bounds h j).1)
    have c : mass (Icc 1 T \ J) + mass J = mass (Icc 1 T) := sum_sdiff hJ
    have d : (∑ j ∈ Icc 1 T \ J, C j) + ∑ j ∈ J, C j ≤ 377 * mass (Icc 1 T) := by
      rw [sum_sdiff hJ]
      exact full_price h hi hn T
    have e := partial_cost (show Icc 1 T \ J ⊆ Icc 1 T from sdiff_subset) 1
    have f := partial_cost hJ 1
    norm_num at e f
    linarith only [a,b,c,d,e,f]


  have cap3 {j : ℕ} (hj : 0 < j) :
      cost (S 3 j-1) j ≤ (5/2:ℚ)*u j + cost 1 j := by
    have a : (2:ℚ)*((S 3 j-1:ℕ):ℚ) ≤ 5*(j:ℚ)+2 := by
      exact_mod_cast (show 2*(S 3 j-1) ≤ 5*j+2 from (row_three_bounds h j).2)
    unfold cost u
    push_cast
    field_simp
    linarith only [a]

  /- Single-color strengthening for row 3, also valid when the target row is 5. -/
  have estimate3 {n v T : ℕ} (hn : 2 ≤ n) (hn' : n ≤ 5)
      (hv : 0 < v) {E : Finset ℕ} (hE : E ⊆ Icc 1 T)
      (he : ∀ k ∈ E, Drop S n v 3 k) :
      1554 * mass E ≤ 1101 * mass (Icc 1 T) + 800*((v-1:ℕ):ℚ) + 976 := by
    have hi : 0 < 3 := by decide
    classical
    unfold Drop at he
    choose! j hj using he
    let J := E.image j
    have hp (k : ℕ) (hk : k ∈ E) : 0 < j k := by
      have c := (hj k hk).2.1
      by_contra! bad
      rw [show j k = 0 by omega,h.1] at c
      omega
    have inj : Set.InjOn j E := by
      intro k hk l hl eq
      have a := (hj k hk).2.2
      have b := (hj l hl).2.2
      rw [eq] at a
      exact OMA.R_oeis_a402170_R2.row_inj h hi (by omega)
    have hJ : J ⊆ Icc 1 T := by
      intro l hl
      obtain ⟨k,hk,rfl⟩ := mem_image.mp hl
      exact mem_Icc.mpr ⟨hp k hk,(hj k hk).1.le.trans (mem_Icc.mp (hE hk)).2⟩
    have hm : mass E ≤ mass J := by
      unfold mass
      rw [show J = E.image j by rfl,sum_image inj]
      exact sum_le_sum fun k hk => u_anti (hp k hk) (hj k hk).1.le
    let P := fun a => cost (S 3 a-1) a
    let Z := fun a => cost (S n a-1) a
    have hflow :
        (∑ k ∈ E, P k) + (∑ l ∈ J, Z l) ≤
        (∑ l ∈ J, P l) + ∑ l ∈ J, cost (v-1) l := by
      simp only [J, sum_image inj, ← sum_add_distrib]
      refine sum_le_sum fun k hk => ?_
      exact compare_edge (hp k hk) (hj k hk).1 hv (OMA.R_oeis_a402170_R2.pos h) (OMA.R_oeis_a402170_R2.pos h) (OMA.R_oeis_a402170_R2.pos h) (hj k hk).2.2
    have hcap : (∑ k ∈ Icc 1 T \ E, P k) ≤ (5/2:ℚ) * mass (Icc 1 T \ E) + 2 := by
      have u := partial_cost (show Icc 1 T \ E ⊆ Icc 1 T from sdiff_subset) 1
      norm_num at u
      refine le_trans ?_ (add_le_add (le_refl _) u)
      unfold mass
      rw [mul_sum,← sum_add_distrib]
      exact sum_le_sum fun k hk => cap3 (mem_Icc.mp (mem_sdiff.mp hk).1).1
    have hjp : (∑ l ∈ Icc 1 T \ J, P l) + ∑ l ∈ J, P l = ∑ l ∈ Icc 1 T, P l :=
      sum_sdiff hJ
    have hep : (∑ k ∈ Icc 1 T \ E, P k) + ∑ k ∈ E, P k = ∑ k ∈ Icc 1 T, P k :=
      sum_sdiff hE
    have hep' : mass (Icc 1 T \ E) + mass E = mass (Icc 1 T) := sum_sdiff hE
    have hc :
        (∑ l ∈ J, Z l) + ∑ l ∈ Icc 1 T \ J, P l ≤
        (5/2:ℚ) * (mass (Icc 1 T) - mass E) + 2*((v-1:ℕ):ℚ) + 2 := by
      rw [← hep',add_sub_cancel_right]
      linarith only [hflow,hcap,hjp,hep,partial_cost hJ (v-1)]
    have hprice : 554 * mass J - 101 * mass (Icc 1 T) ≤
        400 * ((∑ l ∈ J, Z l) + ∑ l ∈ Icc 1 T \ J, P l) + 176 := prices3 hn hn' hJ
    linarith only [hm,hprice,hc]

  exact estimate3 hn hn' hv hE he


/-- Finite summation by parts. A bound on every prefix count gives
a bound of the same slope for the harmonic mass, with a bounded error. -/
lemma harmonic_of_card (P : ℕ → Prop) [DecidablePred P] (C : ℕ)
    (bound : ∀ T : ℕ, 3 * ((Icc 1 T).filter P).card ≤ T + C) (T : ℕ) :
    3 * (∑ k ∈ (Icc 1 T).filter P, 1 / (k : ℚ)) ≤
      (∑ k ∈ Icc 1 T, 1 / (k : ℚ)) + C := by
  have slack (t : ℕ) : 0 ≤ (t:ℚ) + C - 3 * ((Icc 1 t).filter P).card := by
    exact sub_nonneg.mpr (by exact_mod_cast bound t)
  have fine :
      3 * (∑ k ∈ (Icc 1 T).filter P, 1 / (k:ℚ)) +
        ((T:ℚ) + C - 3 * ((Icc 1 T).filter P).card) / (T+1:ℚ) ≤
      (∑ k ∈ Icc 1 T, 1 / (k:ℚ)) + C := by
    induction T with
    | zero => simp
    | succ t ih =>
      have hd := div_le_div_of_nonneg_left (slack (t+1))
        (by positivity : (0:ℚ) < (t+1:ℚ)) (show (t+1:ℚ) ≤ ((t+1:ℕ):ℚ)+1 by push_cast; linarith)
      refine (add_le_add (le_refl _) hd).trans ?_
      have fresh : t+1 ∉ Icc 1 t := by simp
      have new : t+1 ∉ (Icc 1 t).filter P := by simp
      rw [last_eq, sum_insert fresh, filter_insert]
      have step := add_le_add_left ih (1 / (t+1:ℚ))
      split
      · rw [sum_insert new,card_insert_of_notMem new]
        push_cast
        convert step using 1 <;> first | rfl | ring
      · push_cast
        convert step using 1 <;> first | rfl | ring
  exact (le_add_of_nonneg_right (div_nonneg (slack T) (by positivity))).trans fine

/-- Transposition preserves the positive sum rule. -/
lemma transpose {S : ℕ → ℕ → ℕ} (h : IsSumArray S) :
    IsSumArray (fun n k => S k n) := by
  refine ⟨h.2.1,h.1,?_⟩
  intro n k hn hk
  have a := h.2.2 k n hk hn
  refine ⟨⟨a.1.1,?_⟩,?_⟩
  · intro i hi j hj
    have b := a.1.2 j hj i hi
    exact fun e => b (e.trans (Nat.add_comm _ _))
  · intro v hv
    apply a.2
    refine ⟨hv.1,?_⟩
    intro j hj i hi
    have b := hv.2 i hi j hj
    exact fun e => b (e.trans (Nat.add_comm _ _))

/-- Row five, columns blocked by a positive drop in row three.
An arbitrary additive error is allowed to depend on S and v. -/
def H1 : Prop :=
  ∀ S : ℕ → ℕ → ℕ, IsSumArray S → ∀ v : ℕ, 2 ≤ v → ∃ C : ℕ, ∀ T : ℕ,
    3 * ((Icc 1 T).filter fun k =>
      ∃ j, j < k ∧ v < S 5 j ∧ v + S 3 j = S 3 k + S 5 j).card ≤ T + C

/-- Row five, only the extra columns blocked by a positive drop in row four.
Only integer counts occur in these two questions. -/
def H2 : Prop :=
  ∀ S : ℕ → ℕ → ℕ, IsSumArray S → ∀ v : ℕ, 2 ≤ v → ∃ C : ℕ, ∀ T : ℕ,
    3 * ((Icc 1 T).filter fun k =>
      (∃ j, j < k ∧ v < S 5 j ∧ v + S 4 j = S 4 k + S 5 j) ∧
      ¬ (∃ j, j < k ∧ v < S 5 j ∧ v + S 3 j = S 3 k + S 5 j)).card ≤ T + C

section
set_option maxHeartbeats 1500000 in
theorem main : H1 → H2 → OMA.R_oeis_a402170_R2.H1 := by
  intro q3 q4
  let u (j : ℕ) : ℚ := 1 / (j : ℚ)

  let mass (s : Finset ℕ) : ℚ := ∑ j ∈ s, u j
  have u_anti {i j : ℕ} (hi : 0 < i) (hij : i ≤ j) : u j ≤ u i := by
    unfold u
    exact one_div_le_one_div_of_le (by positivity) (by exact_mod_cast hij)
  let Drop (S : ℕ → ℕ → ℕ) (n v i k : ℕ) : Prop :=
    ∃ j, j < k ∧ v < S n j ∧ v + S i j = S i k + S n j
  let obstruct (S : ℕ → ℕ → ℕ) (n v T : ℕ) : Finset ℕ :=
    (Icc 1 T).filter fun k => ∃ i, 3 ≤ i ∧ i < n ∧ Drop S n v i k

  let Test (S : ℕ → ℕ → ℕ) (n v : ℕ) : Prop :=
    ∃ T : ℕ, 18 * mass (obstruct S n v T) + 18 * ((n*(v-1) : ℕ) : ℚ) + 18 <
      13 * mass (Icc 1 T)
  have twice {t : ℕ} (ht : 0 < t) : mass (Icc 1 t) + 1 / 2 ≤ mass (Icc 1 (2*t)) := by
    let J := Icc 1 (2*t) \ Icc 1 t
    have sub : Icc 1 t ⊆ Icc 1 (2*t) := Icc_subset_Icc (by omega) (by omega)
    have hj : J.card = t := by simp [J,card_sdiff_of_subset sub]; omega
    have h : 1 / 2 ≤ mass J := by
      calc
        (1:ℚ) / 2 = ∑ _j ∈ J, u (2*t) := by
          rw [sum_const,nsmul_eq_mul,hj]
          unfold u
          push_cast
          field_simp
        _ ≤ _ := by
          apply sum_le_sum
          intro j h
          have a := mem_Icc.mp (mem_sdiff.mp h).1
          exact u_anti a.1 a.2
    have s : mass J + mass (Icc 1 t) = mass (Icc 1 (2*t)) := sum_sdiff sub
    linarith only [s,h]

  have lower (m : ℕ) : (m:ℚ)/2 ≤ mass (Icc 1 (2^m)) := by
    induction m with
    | zero => norm_num [mass,u]
    | succ m ih =>
      rw [pow_succ',Nat.cast_succ]
      linarith only [ih,twice (by positivity : 0 < 2^m)]

  have small_rows (S : ℕ → ℕ → ℕ) {n : ℕ} (hn : n ≤ 3) (v : ℕ) : Test S n v := by
    let m := 4*(n*(v-1)+1)
    let T := 2^m
    have he : obstruct S n v T = ∅ := by
      apply eq_empty_of_forall_notMem
      intro k hk
      obtain ⟨i,hi,hi',_⟩ := (mem_filter.mp hk).2
      omega
    refine ⟨T,?_⟩
    rw [he,show mass ∅ = 0 by simp [mass]]
    have a : (m:ℚ)/2 ≤ mass (Icc 1 T) := lower m
    unfold m at a
    push_cast at *
    linarith only [a,Nat.cast_nonneg (α:=ℚ) n,
      mul_nonneg (Nat.cast_nonneg (α:=ℚ) n) (Nat.cast_nonneg (α:=ℚ) (v-1))]
  have first_value {S : ℕ → ℕ → ℕ} (h : IsSumArray S) (n : ℕ) : Test S n 1 := by
    have h1 (a : ℕ) : S a 1 = a+1 := first (transpose h) a
    have he : obstruct S n 1 2 = ∅ := by
      apply eq_empty_of_forall_notMem
      intro k hk
      obtain ⟨hmem,i,_,hi,j,hj,hv,eq⟩ := mem_filter.mp hk
      have b := (mem_Icc.mp hmem).2
      have z : j ≠ 0 := by intro e; rw [e,h.1] at hv; omega
      rw [show j=1 by omega,h1 i,h1 n] at eq
      have p := pos h (n:=i) (k:=k)
      omega
    refine ⟨2,?_⟩
    rw [he,show Icc 1 2 = ({1,2}:Finset ℕ) by decide]
    norm_num [mass,u]

  intro S h n hn up v hv
  by_cases l : n ≤ 3
  · exact small_rows S l v
  by_cases v1 : v = 1
  · subst v; exact first_value h n
  rcases (show n = 4 ∨ n = 5 by omega) with rfl|rfl
  · let m := 700*v
    let T := 2^m
    have b : ∀ k ∈ obstruct S 4 v T, Drop S 4 v 3 k := by
      intro k hk
      obtain ⟨i,hi,hi',a⟩ := (mem_filter.mp hk).2
      rwa [show i=3 by omega] at a
    have e : 1554 * mass (obstruct S 4 v T) ≤
        1101 * mass (Icc 1 T) + 800*((v-1:ℕ):ℚ) + 976 :=
      third_obstruction h (by decide : 2 ≤ 4) (by decide) hv
        (show obstruct S 4 v T ⊆ Icc 1 T from filter_subset _ _) b
    have a : (m:ℚ)/2 ≤ mass (Icc 1 T) := lower m
    change Test S 4 v
    refine ⟨T,?_⟩
    have vp : (1:ℚ) ≤ v := by exact_mod_cast hv
    unfold m at a
    push_cast [Nat.cast_sub hv] at *
    linarith only [e,a,vp]
  · obtain ⟨C,hC⟩ := q3 S h v (by omega)
    obtain ⟨D,hD⟩ := q4 S h v (by omega)
    let m := 200*v + 12*(C+D)
    let T := 2^m
    let P := fun k => Drop S 5 v 3 k
    let Q := fun k => Drop S 5 v 4 k ∧ ¬ P k
    let E := (Icc 1 T).filter P
    let F := (Icc 1 T).filter Q
    have hE : 3 * mass E ≤ mass (Icc 1 T) + C := harmonic_of_card P C hC T
    have hF : 3 * mass F ≤ mass (Icc 1 T) + D := harmonic_of_card Q D hD T
    have hf : Disjoint E F := by
      exact disjoint_left.mpr fun _ a b => (mem_filter.mp b).2.2 (mem_filter.mp a).2
    have hu : obstruct S 5 v T = E ∪ F := by
      ext k
      simp only [obstruct,E,F,Q,P,mem_filter,mem_union]
      constructor
      · rintro ⟨a,i,hi,hi',e⟩
        rcases (show i=3 ∨ i=4 by omega) with rfl|rfl
        · exact .inl ⟨a,e⟩
        · by_cases z : Drop S 5 v 3 k
          · exact .inl ⟨a,z⟩
          · exact .inr ⟨a,e,z⟩
      · rintro (⟨a,e⟩|⟨a,e,_⟩)
        · exact ⟨a,3,by decide,by decide,e⟩
        · exact ⟨a,4,by decide,by decide,e⟩
    have combine : mass (obstruct S 5 v T) = mass E + mass F := by
      rw [hu]; exact sum_union hf
    have a : (m:ℚ)/2 ≤ mass (Icc 1 T) := lower m
    change Test S 5 v
    refine ⟨T,?_⟩
    have vp : (1:ℚ) ≤ v := by exact_mod_cast hv
    unfold m at a
    push_cast [Nat.cast_sub hv] at *
    linarith only [combine,a,hE,hF,vp]

end
end OMA.R_oeis_a402170_R2_H1_R1
end
