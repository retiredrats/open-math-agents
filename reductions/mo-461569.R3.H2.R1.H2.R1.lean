import OMAReductions.R_mo_461569_R3_H2_R1

-- Credit: @retiredrats
-- Source: https://mathoverflow.net/questions/461569
-- Parent odd branch by @derek1403, at
-- https://github.com/lefttosolve2/open-math-agents/blob/7e1f5cda9194ebad544c26575a89b5d15655f835/reductions/mo-461569.R3.H2.R1.lean
--
-- The unconditional theorem exact_splits classifies positive splits
-- n=x+y with s(x^2)+s(2*x*y)+s(y^2)=9, for decimal digit sum s.
-- Exactly the sums of three powers of ten and numbers 10^i+5*10^j
-- admit such a split. In particular each genuine exception gives
-- weight at least 18 for EVERY split, so its digits meet every
-- interval [m,2m) satisfying 10^(2m) <= n and 2n < 10^(3m).
--
-- H1/H2 reduce the remaining odd roots coprime to ten to products
-- u*(10^(d+1)*u +/- 2) of decimal weight eight under additional
-- digit and size constraints. H3 addresses the ending 5 using those
-- same gap constraints and a stricter digit bound on u and u^2.
-- This is independent of the modular sieve in PR 273944.

open Nat
namespace OMA.R_mo_461569_R3_H2_R1_H2_R1

lemma dec_weight (u : ℕ) : (digits 10 u).sum = u % 10 + (digits 10 (u / 10)).sum := by
  by_cases e : u = 0
  · simp [e]
  rw [digits_eq_cons_digits_div (by decide) e, List.sum_cons]

lemma sum_pos_of_pos {u : ℕ} (hu : 0 < u) : 0 < (digits 10 u).sum := by
  induction u using Nat.strong_induction_on with
  | h u ih =>
    rw [dec_weight]
    by_cases e : u / 10 = 0
    · omega
    have := ih (u / 10) (by omega) (by omega)
    omega

lemma sum_shift (u d : ℕ) : (digits 10 (10^d * u)).sum = (digits 10 u).sum := by
  induction d with
  | zero => simp
  | succ d ih =>
    rw [pow_succ',mul_assoc,dec_weight]
    simp [ih]

lemma sum_one {x : ℕ} (h : (digits 10 x).sum = 1) : ∃ a : ℕ, x = 10^a := by
  induction x using Nat.strong_induction_on with
  | h x ih =>
    have hx : 0 < x := by
      by_contra! e
      simp [show x = 0 by omega] at h
    rw [dec_weight] at h
    by_cases t : x / 10 = 0
    · simp [t] at h
      exact ⟨0,by rw [pow_zero]; omega⟩
    have := sum_pos_of_pos (u := x / 10) (by omega)
    obtain ⟨a,ha⟩ := ih (x / 10) (by omega) (by omega)
    exact ⟨a+1,by rw [pow_succ']; omega⟩

lemma sum_two {x : ℕ} (h : (digits 10 x).sum = 2) :
    ∃ a b : ℕ, a ≤ b ∧ x = 10^a + 10^b := by
  induction x using Nat.strong_induction_on with
  | h x ih =>
    have hx : 0 < x := by
      by_contra! e
      simp [show x = 0 by omega] at h
    rw [dec_weight] at h
    by_cases t : x / 10 = 0
    · simp [t] at h
      exact ⟨0,0,le_rfl,by rw [pow_zero]; omega⟩
    have := sum_pos_of_pos (u := x / 10) (by omega)
    by_cases e : x % 10 = 1
    · obtain ⟨b,hb⟩ := sum_one (x := x / 10) (by omega)
      exact ⟨0,b+1,Nat.zero_le _,by rw [pow_zero,pow_succ']; omega⟩
    obtain ⟨a,b,hab,he⟩ := ih (x / 10) (by omega) (by omega)
    exact ⟨a+1,b+1,by omega,by rw [pow_succ',pow_succ' 10 b]; omega⟩

lemma shift_unit {x : ℕ} (h : 0 < x) :
    ∃ i u : ℕ, x = 10^i*u ∧ u%10 ≠ 0 := by
  induction x using Nat.strong_induction_on with
  | h x ih =>
    by_cases e : x%10 = 0
    · obtain ⟨i,u,t,s⟩ := ih (x/10) (by omega) (by omega)
      exact ⟨i+1,u,by rw [pow_succ',mul_assoc]; omega,s⟩
    exact ⟨0,x,by simp,e⟩

lemma small_sq {x : ℕ} (hx : 0 < x) (hs : (digits 10 (x^2)).sum ≤ 7) :
    (digits 10 (x^2)).sum = 1 ∨ (digits 10 (x^2)).sum = 4 ∨ (digits 10 (x^2)).sum = 7 := by
  have hm : x^2 % 9 = (digits 10 (x^2)).sum % 9 := modEq_digits_sum 9 10 (by decide) _
  rw [Nat.pow_mod] at hm
  have h := sum_pos_of_pos (u := x^2) (by positivity)
  have ha : x%9 < 9 := Nat.mod_lt _ (by decide)
  interval_cases x%9 <;> norm_num at hm <;> omega

lemma lower_weight (u d : ℕ) :
    u / 10^d % 10 ≤ (digits 10 u).sum := by
  induction d generalizing u with
  | zero =>
    rw [pow_zero, Nat.div_one, dec_weight]
    omega
  | succ d ih =>
    rw [pow_succ', ← Nat.div_div_eq_div_mul, dec_weight]
    have := ih (u/10)
    omega

lemma middle_five (u d r q : ℕ) (h : u = r + (5 + 10*q)*10^d) (hr : r < 3*10^d) :
    5 ≤ (digits 10 u).sum := by
  have hp : 0 < 10^d := by positivity
  have lo : 5 + 10*q ≤ u / 10^d := (Nat.le_div_iff_mul_le hp).mpr (by omega)
  have hi : u / 10^d < 8 + 10*q := (Nat.div_lt_iff_lt_mul hp).mpr (by rw [h]; nlinarith)
  have := lower_weight u d
  omega

lemma spread (u a b : ℕ) (h : u = 1 + 5*(10^a + 10^b)) (ha : 0 < a) (hb : a < b) :
    5 ≤ (digits 10 (u^2)).sum := by
  obtain ⟨j,hj⟩ : ∃ j, b = a + (j+1) := ⟨b-a-1,by omega⟩
  obtain ⟨q,he⟩ : ∃ q : ℕ, u^2 = (1+10^(a+1)+10^(b+1))+(5+10*q)*10^(a+a) := by
    refine ⟨2 + 50*10^j + 250*(10^j)^2,?_⟩
    rw [h,hj,pow_succ 10 (a+(j+1)),pow_add 10 a (j+1),pow_succ,pow_succ,pow_add]
    ring
  have h1 : 10^(a+1) ≤ 10^(a+a) := Nat.pow_le_pow_right (by decide) (by omega)
  have h2 : 1 < 10^(a+a) := one_lt_pow₀ (by decide) (by omega)
  by_cases bl : b+1 ≤ a+a
  · have h3 : 10^(b+1) ≤ 10^(a+a) := Nat.pow_le_pow_right (by decide) bl
    exact middle_five (u^2) (a+a) _ q he (by omega)
  obtain ⟨g,hg⟩ : ∃ g, b = g + (a+a) := ⟨b-(a+a),by omega⟩
  apply middle_five (u^2) (a+a) (1+10^(a+1)) (q+10^g)
  · rw [he,hg,pow_succ 10 (g+(a+a)),pow_add 10 g (a+a)]
    ring
  · omega

lemma digit_floor (x : ℕ) : x%10 ≤ (digits 10 x).sum := by
  rw [dec_weight]
  omega

lemma single_ending {u : ℕ} (hu : u%10 ≠ 0) (h : (digits 10 (u^2)).sum = 1) :
    u = 1 := by
  obtain ⟨a,h⟩ := sum_one h
  cases a with
  | zero =>
    rw [pow_zero] at h
    nlinarith
  | succ a =>
    have hc : u^2%10 = 0 := by rw [h,pow_succ]; omega
    rw [Nat.pow_mod] at hc
    have := Nat.mod_lt u (by decide : 0 < 10)
    interval_cases u%10 <;> norm_num at hu <;> norm_num at hc

lemma twice_ending {u : ℕ} (hu : u%10 ≠ 0) (h : (digits 10 (2*u)).sum = 1) :
    u = 5 := by
  obtain ⟨a,h⟩ := sum_one h
  rcases a with _|(_|a)
  · rw [pow_zero] at h
    omega
  · rw [pow_one] at h
    omega
  · rw [pow_succ,pow_succ] at h
    omega

lemma no_five {u : ℕ} (hu : u%10 ≠ 0) (h : (digits 10 (u^2)).sum = 4) :
    ¬ 5 ∣ u := by
  intro hd
  have ht : u%10 = 5 := by omega
  have hi : u^2%10 ≤ 4 := (digit_floor (u^2)).trans h.le
  rw [Nat.pow_mod,ht] at hi
  norm_num at hi

lemma two_four_impossible {u v : ℕ} (hu : u%10 ≠ 0) (hv : v%10 ≠ 0)
    (hx : (digits 10 (u^2)).sum = 4) (hy : (digits 10 (v^2)).sum = 4)
    (h : (digits 10 (2*u*v)).sum = 1) : False := by
  obtain ⟨a,h⟩ := sum_one h
  rw [mul_assoc] at h
  cases a with
  | zero => rw [pow_zero] at h; omega
  | succ a =>
    rw [pow_succ] at h
    have hd : 5 ∣ u * v := by omega
    have hp : Nat.Prime 5 := by decide
    exact (hp.dvd_mul.mp hd).elim (no_five hu hx) (no_five hv hy)

lemma pair_of_fours {u : ℕ} (hu : u%10 ≠ 0)
    (h : (digits 10 (u^2)).sum = 4) (g : (digits 10 (2*u)).sum = 4) :
    ∃ a : ℕ, u = 10^a + 1 := by
  have hx : u^2 % 10 ≤ 4 := (digit_floor (u^2)).trans h.le
  have hy : 2*u % 10 ≤ 4 := (digit_floor (2*u)).trans g.le
  rw [Nat.pow_mod] at hx
  rw [Nat.mul_mod] at hy
  have hc : u%10 = 1 ∨ u%10 = 2 := by
    have := Nat.mod_lt u (by decide : 0 < 10)
    interval_cases u%10 <;> norm_num at hu <;> norm_num at hx <;> norm_num at hy <;> norm_num
  rcases hc with he | he
  · rw [dec_weight] at g
    obtain ⟨a,b,hab,ht⟩ := sum_two (x := 2*u/10) (by omega)
    have he' : 2*u%10 = 2 := by omega
    have hh := Nat.mod_add_div (2*u) 10
    rw [he',ht] at hh
    have heq : u = 1 + 5*(10^a + 10^b) := by omega
    rcases hab.eq_or_lt with e|e
    · subst b
      exact ⟨a+1,by rw [pow_succ]; omega⟩
    have ha : 0 < a := by
      by_contra! az
      obtain ⟨j,hj⟩ : ∃ j, b = j + 1 := ⟨b-1,by omega⟩
      rw [show a = 0 by omega,pow_zero,hj,pow_succ] at heq
      omega
    have := spread u a b heq ha e
    omega
  · have ht : u^2%10 = 4 := by rw [Nat.pow_mod,he]
    rw [dec_weight,ht] at h
    have hh : u^2/10 = 0 := by
      by_contra! e
      have := sum_pos_of_pos (u := u^2/10) (by omega)
      omega
    have heq : u^2 = 4 := by omega
    exact ⟨0,by rw [pow_zero]; nlinarith⟩

lemma pair_with_unit {u : ℕ} (hu : u%10 ≠ 0)
    (h : 1 + (digits 10 (2*u)).sum + (digits 10 (u^2)).sum = 9) :
    u = 5 ∨ ∃ a : ℕ, u = 10^a + 1 := by
  have hh : 0 < u := by omega
  have := sum_pos_of_pos (u := 2*u) (by positivity)
  rcases small_sq hh (by omega) with e | e | e
  · have ht := single_ending hu e
    subst u
    exfalso
    revert h
    decide
  · exact Or.inr (pair_of_fours hu e (by omega))
  · exact Or.inl (twice_ending hu (by omega))

theorem normalized {u v : ℕ} (hu : u%10 ≠ 0) (hv : v%10 ≠ 0)
    (h : (digits 10 (u^2)).sum + (digits 10 (2*u*v)).sum + (digits 10 (v^2)).sum = 9) :
    (u = 1 ∧ (v = 5 ∨ ∃ a : ℕ, v = 10^a + 1)) ∨
    (v = 1 ∧ (u = 5 ∨ ∃ a : ℕ, u = 10^a + 1)) := by
  have pu : 0 < u := by omega
  have pv : 0 < v := by omega
  have hu' := sum_pos_of_pos (u := u^2) (by positivity)
  have hv' := sum_pos_of_pos (u := v^2) (by positivity)
  have hm := sum_pos_of_pos (u := 2*u*v) (by positivity)
  have hd : u = 1 ∨ v = 1 := by
    rcases small_sq pu (by omega) with e|e|e
    · exact Or.inl (single_ending hu e)
    · rcases small_sq pv (by omega) with f|f|f
      · exact Or.inr (single_ending hv f)
      · exact (two_four_impossible hu hv e f (by omega)).elim
      · omega
    · exact Or.inr (single_ending hv (by omega))
  rcases hd with e|e
  · subst u
    rw [one_pow,mul_one,show (digits 10 1).sum = 1 by decide] at h
    exact Or.inl ⟨rfl,pair_with_unit hv h⟩
  · subst v
    rw [one_pow,mul_one,show (digits 10 1).sum = 1 by decide] at h
    exact Or.inr ⟨rfl,pair_with_unit hu (by omega)⟩

lemma no_carry_form {x y : ℕ} (hx : 0 < x) (hy : 0 < y)
    (h : (digits 10 (x^2)).sum + (digits 10 (2*x*y)).sum + (digits 10 (y^2)).sum = 9) :
    (∃ i j : ℕ, x+y = 10^i + 5*10^j) ∨
    (∃ i j k : ℕ, x+y = 10^i + 10^j + 10^k) := by
  obtain ⟨i,u,rfl,hu⟩ := shift_unit hx
  obtain ⟨j,v,rfl,hv⟩ := shift_unit hy
  rw [show (10^i*u)^2 = 10^(2*i)*u^2 by rw [mul_comm 2 i,pow_mul,mul_pow],
      show (10^j*v)^2 = 10^(2*j)*v^2 by rw [mul_comm 2 j,pow_mul,mul_pow],
      show 2*(10^i*u)*(10^j*v) = 10^(i+j)*(2*u*v) by rw [pow_add]; ring,
      sum_shift,sum_shift,sum_shift] at h
  rcases normalized hu hv h with ⟨rfl,rfl|⟨k,rfl⟩⟩ | ⟨rfl,rfl|⟨k,rfl⟩⟩
  · exact Or.inl ⟨i,j,by ring⟩
  · exact Or.inr ⟨i,j,j+k,by rw [pow_add];ring⟩
  · exact Or.inl ⟨j,i,by ring⟩
  · exact Or.inr ⟨j,i,i+k,by rw [pow_add];ring⟩

lemma append_weight (u v d : ℕ) (hu : u < 10^d) :
    (digits 10 (u + 10^d*v)).sum = (digits 10 u).sum + (digits 10 v).sum := by
  induction d generalizing u with
  | zero =>
    rw [pow_zero] at hu
    simp [show u = 0 by omega]
  | succ d ih =>
    rw [pow_succ'] at hu ⊢
    rw [mul_assoc,dec_weight,show (u+10*(10^d*v))%10 = u%10 by omega,
        show (u+10*(10^d*v))/10 = u/10 + 10^d*v by omega,
        ih _ (by omega),dec_weight u,add_assoc]

lemma shifted_square (a u : ℕ) :
    (digits 10 ((10^a*u)^2)).sum = (digits 10 (u^2)).sum := by
  rw [mul_pow, ← pow_mul, sum_shift]

lemma stepped (a : ℕ) :
    (digits 10 ((1+10^a)^2)).sum = 4 ∧
    (digits 10 (2*(1+10^a))).sum = 4 := by
  by_cases h : a = 0
  · subst a; decide
  have hv : 2 < 10^a :=
    lt_of_lt_of_le (by decide : 2 < 10^1) (Nat.pow_le_pow_right (by decide) (by omega))
  rw [show (1+10^a)^2 = 1+10^a*(2+10^a*1) by ring,
      show 2*(1+10^a) = 2 + 10^a * 2 by ring,
      append_weight 1 _ _ (by omega), append_weight 2 1 _ hv, append_weight 2 2 _ hv]
  decide

lemma carrier (i j u : ℕ) (hu : (digits 10 (2*u)).sum + (digits 10 (u^2)).sum = 8) :
    (digits 10 ((10^i)^2)).sum + (digits 10 (2*10^i*(10^j*u))).sum
      + (digits 10 ((10^j*u)^2)).sum = 9 := by
  rw [show 2*10^i*(10^j*u) = 10^(i+j)*(2*u) by rw [pow_add]; ring,
      sum_shift,shifted_square,
      show (10^i)^2 = 10^(i*2)*1 by rw [pow_mul,mul_one],
      sum_shift,show (digits 10 1).sum = 1 by decide]
  omega

theorem exact_splits (n : ℕ) :
    (∃ x y : ℕ, 0 < x ∧ 0 < y ∧ n = x+y ∧
      (digits 10 (x^2)).sum + (digits 10 (2*x*y)).sum + (digits 10 (y^2)).sum = 9) ↔
    (∃ i j : ℕ, n = 10^i + 5*10^j) ∨
    (∃ i j k : ℕ, n = 10^i + 10^j + 10^k) := by
  constructor
  · rintro ⟨x,y,hx,hy,rfl,h⟩
    exact no_carry_form hx hy h
  rintro (⟨i,j,rfl⟩ | ⟨i,j,k,rfl⟩)
  · exact ⟨10^i,10^j*5,by positivity,by positivity,by ring,carrier i j 5 (by decide)⟩
  obtain ⟨d,c,he⟩ : ∃ d c : ℕ, 10^j + 10^k = 10^d*(1+10^c) := by
    rcases le_total j k with h|h
    · obtain ⟨c,rfl⟩ := Nat.exists_eq_add_of_le h
      exact ⟨j,c,by rw [pow_add]; ring⟩
    · obtain ⟨c,rfl⟩ := Nat.exists_eq_add_of_le h
      exact ⟨k,c,by rw [pow_add]; ring⟩
  obtain ⟨ha,hb⟩ := stepped c
  exact ⟨10^i,10^d*(1+10^c),by positivity,by positivity,
    by rw [add_assoc,he],carrier i d _ (by omega)⟩

lemma strict_weight {n x y : ℕ} (hn : (digits 10 (n^2)).sum = 9)
    (hx : 0 < x) (_hy : 0 < y) (e : n = x + y)
    (hh : (digits 10 (x^2)).sum + (digits 10 (2*x*y)).sum + (digits 10 (y^2)).sum ≠ 9) :
    18 ≤ (digits 10 (x^2)).sum + (digits 10 (2*x*y)).sum + (digits 10 (y^2)).sum := by
  have hd := modEq_digits_sum 9 10 (by decide) (n^2)
  rw [hn] at hd
  have hs := ((modEq_digits_sum 9 10 (by decide) (x^2)).add
    (modEq_digits_sum 9 10 (by decide) (2*x*y))).add
    (modEq_digits_sum 9 10 (by decide) (y^2))
  rw [show x^2+2*x*y+y^2 = n^2 by rw [e]; ring] at hs
  have hm : 9 % 9 = ((digits 10 (x^2)).sum + (digits 10 (2*x*y)).sum +
      (digits 10 (y^2)).sum) % 9 := hd.symm.trans hs
  have := sum_pos_of_pos (u := x^2) (by positivity)
  omega

lemma split_or_carry {n : ℕ} (hn : (digits 10 (n^2)).sum = 9)
    (hn' : ¬ ((∃ i j : ℕ, n = 10^i + 5*10^j) ∨ (∃ i j k : ℕ, n = 10^i + 10^j + 10^k))) :
    ∀ x y : ℕ, 0 < x → 0 < y → n = x + y →
      18 ≤ (digits 10 (x^2)).sum + (digits 10 (2*x*y)).sum + (digits 10 (y^2)).sum := by
  intro x y hx hy e
  exact strict_weight hn hx hy e (fun h => hn' ((exact_splits n).mp ⟨x,y,hx,hy,e,h⟩))

lemma gap {n : ℕ} (hn : (digits 10 (n^2)).sum = 9)
    (hc : ∀ x y : ℕ, 0 < x → 0 < y → n = x + y →
      18 ≤ (digits 10 (x^2)).sum + (digits 10 (2*x*y)).sum + (digits 10 (y^2)).sum)
    (x y d : ℕ) (hx : 0 < x) (hy : 0 < y) (e : n = x + 10^d*y) :
    10^d ≤ x^2 ∨ 10^d ≤ 2*x*y := by
  by_contra! bad
  have hi := hc x (10^d*y) hx (by positivity) e
  rw [show 2*x*(10^d*y) = 10^d*(2*x*y) by ring,sum_shift,shifted_square] at hi
  rw [e,show (x+10^d*y)^2 = x^2+10^d*(2*x*y+10^d*y^2) by ring,
      append_weight _ _ _ bad.1, append_weight _ _ _ bad.2] at hn
  omega

theorem middle_block {n : ℕ} (ho : Odd n) (hn : (digits 10 (n^2)).sum = 9)
    (hc : ∀ x y : ℕ, 0 < x → 0 < y → n = x + y →
      18 ≤ (digits 10 (x^2)).sum + (digits 10 (2*x*y)).sum + (digits 10 (y^2)).sum)
    (m : ℕ) (hm : 1 ≤ m) (hl : 10^(2*m) ≤ n) (hu : 2*n < 10^(3*m)) :
    10^m ≤ n % 10^(2*m) := by
  let x := n % 10^(2*m)
  let y := n / 10^(2*m)
  have he : n = x + 10^(2*m) * y := (Nat.mod_add_div n _).symm
  have hx : 0 < x := by
    obtain ⟨j,hj⟩ : ∃ j, 2*m = j+1 := ⟨2*m-1,by omega⟩
    rw [hj,pow_succ',mul_assoc] at he
    obtain ⟨a,ha⟩ := ho
    omega
  have hy : 1 ≤ y := (Nat.le_div_iff_mul_le (by positivity : 0 < 10^(2*m))).mpr (by simpa)
  have ht : 2*y < 10^m := by
    have hg : 10^(2*m)*(2*y) < 10^(2*m)*10^m := by
      rw [← pow_add,show 2*m+m = 3*m by omega]
      nlinarith
    exact Nat.lt_of_mul_lt_mul_left hg
  change 10^m ≤ x
  by_contra! h
  have hd := gap hn hc x y (2*m) hx hy he
  rw [mul_comm 2 m,pow_mul] at hd
  rcases hd with l|l
  · nlinarith
  · nlinarith [Nat.mul_lt_mul_of_lt_of_lt h ht]

lemma positive_tail {u d : ℕ} (hu : 0 < u) (hd : 0 < d)
    (hn : (digits 10 ((10^d*u+1)^2)).sum = 9)
    (hc : ∀ x y : ℕ, 0 < x → 0 < y → 10^d*u+1 = x + y →
      18 ≤ (digits 10 (x^2)).sum + (digits 10 (2*x*y)).sum + (digits 10 (y^2)).sum) :
    10^d ≤ 2*u ∧ 17 ≤ (digits 10 (2*u)).sum + (digits 10 (u^2)).sum ∧
      (digits 10 (u*(10^d*u+2))).sum = 8 := by
  have hh : 1 < 10^d := one_lt_pow₀ (by decide) hd.ne'
  have g := gap hn hc 1 u d (by decide) hu (by omega)
  have h := hc 1 (10^d*u) (by decide) (by positivity) (by omega)
  rw [show 2*1*(10^d*u) = 10^d*(2*u) by ring,
      sum_shift,shifted_square,show (digits 10 (1^2)).sum = 1 by decide] at h
  rw [show (10^d*u+1)^2 = 1 + 10^d*(u*(10^d*u+2)) by ring,
      append_weight 1 _ d hh, show (digits 10 1).sum = 1 by decide] at hn
  rw [one_pow,mul_one] at g
  omega

lemma negative_tail {u d : ℕ} (hu : 0 < u)
    (hn : (digits 10 ((10^(d+1)*u-1)^2)).sum = 9) :
    10^d < 2*u ∧ (digits 10 (u*(10^(d+1)*u-2))).sum = 8 := by
  have hh : 1 < 10^(d+1) := one_lt_pow₀ (by decide) (by omega)
  have hm : 2 ≤ 10^(d+1)*u := by nlinarith
  obtain ⟨s,hs⟩ : ∃ s, 10^(d+1)*u = s+2 := ⟨10^(d+1)*u-2,by omega⟩
  rw [hs,show s+2-1=s+1 by omega,show (s+1)^2 = 1 + 10^(d+1)*(u*s) by
         rw [← mul_assoc,hs];ring,
      append_weight 1 _ _ hh,show (digits 10 1).sum = 1 by decide] at hn
  have h8 : (digits 10 (u*s)).sum = 8 := by omega
  refine ⟨?_,by rw [hs,Nat.add_sub_cancel]; exact h8⟩
  by_contra! h
  obtain ⟨r,hr⟩ : ∃ r, 10^d = 2*u+r := Nat.exists_eq_add_of_le h
  obtain ⟨q,hq⟩ : ∃ q, 10*u^2 = q+1 := ⟨10*u^2-1, (Nat.sub_add_cancel (show 0 < 10*u^2 by positivity)).symm⟩
  have he : u*s = r + 10^d*q := by
    rw [pow_succ] at hs
    nlinarith [congrArg (fun t => t*u) hs,congrArg (fun t => 10^d*t) hq]
  have hl : 9 ≤ (digits 10 q).sum := by
    have := digit_floor q
    omega
  rw [he,append_weight _ _ _ (by omega)] at h8
  omega

lemma five_tail {u : ℕ} (hu : 0 < u)
    (hn : (digits 10 ((10*u+5)^2)).sum = 9)
    (hc : ∀ x y : ℕ, 0 < x → 0 < y → 10*u+5 = x + y →
      18 ≤ (digits 10 (x^2)).sum + (digits 10 (2*x*y)).sum + (digits 10 (y^2)).sum) :
    11 ≤ (digits 10 u).sum + (digits 10 (u^2)).sum ∧
      ∃ a b : ℕ, a ≤ b ∧ u*(u+1) = 10^a+10^b := by
  have h := hc 5 (10*u) (by decide) (by omega) (by omega)
  rw [show 2*5*(10*u) = 10^2*u by ring, sum_shift,
      show 10*u=10^1*u by rw [pow_one], shifted_square,
      show (digits 10 (5^2)).sum = 7 by decide] at h
  rw [show (10*u+5)^2 = 25 + 10^2*(u*(u+1)) by ring,
      append_weight _ _ _ (by decide),show (digits 10 25).sum = 7 by decide] at hn
  obtain ⟨a,b,hab,e⟩ := sum_two (x := u*(u+1)) (by omega)
  exact ⟨by omega,a,b,hab,e⟩

lemma odd_shape {n : ℕ} (ho : Odd n)
    (h : (∃ i j : ℕ, n = 10^i + 5*10^j) ∨ (∃ i j k : ℕ, n = 10^i + 10^j + 10^k)) :
    (∃ a b, b ≤ a ∧ n = 10^a + 10^b + 1) ∨
    (∃ a, n = 5 * 10^a + 1) ∨ (∃ a, n = 10^a + 5) := by
  obtain ⟨q,hq⟩ := ho
  have order : ∀ i j : ℕ, n = 10^i + 10^j + 1 →
      ∃ a b : ℕ, b ≤ a ∧ n = 10^a+10^b+1 := by
    intro i j he
    rcases le_total j i with l | l
    · exact ⟨i,j,l,he⟩
    · exact ⟨j,i,l,by omega⟩
  rcases h with ⟨i,j,h⟩ | ⟨i,j,k,h⟩
  · right
    by_cases a : i = 0
    · rw [a,pow_zero] at h
      exact Or.inl ⟨j,by omega⟩
    by_cases b : j = 0
    · rw [b,pow_zero] at h
      exact Or.inr ⟨i,by omega⟩
    obtain ⟨s,hs⟩ : ∃ s, i=s+1 := ⟨i-1,by omega⟩
    obtain ⟨t,ht⟩ : ∃ t, j=t+1 := ⟨j-1,by omega⟩
    rw [hs,ht,pow_succ,pow_succ] at h
    omega
  left
  by_cases a : i = 0
  · rw [a,pow_zero] at h
    exact order j k (by omega)
  by_cases b : j = 0
  · rw [b,pow_zero] at h
    exact order i k (by omega)
  by_cases c : k = 0
  · rw [c,pow_zero] at h
    exact order i j (by omega)
  obtain ⟨s,hs⟩ : ∃ s, i=s+1 := ⟨i-1,by omega⟩
  obtain ⟨t,ht⟩ : ∃ t, j=t+1 := ⟨j-1,by omega⟩
  obtain ⟨v,hv⟩ : ∃ v, k=v+1 := ⟨k-1,by omega⟩
  rw [hs,ht,hv,pow_succ,pow_succ,pow_succ] at h
  omega

lemma last_digit {n : ℕ} (ho : Odd n) (h : 375501 < n)
    (hs : (digits 10 (n^2)).sum = 9) :
    n%10 = 1 ∨ n%10 = 9 ∨ n%10 = 5 := by
  have hf : n^2%10 < 9 := by
    have hq : 10 ≤ n^2 := by nlinarith
    have := sum_pos_of_pos (u := n^2/10) (by omega)
    rw [dec_weight] at hs
    omega
  rw [Nat.pow_mod] at hf
  obtain ⟨q,hq⟩ := ho
  have ht : n%10 = 1 ∨ n%10 = 3 ∨ n%10 = 5 ∨ n%10 = 7 ∨ n%10 = 9 := by omega
  rcases ht with e|e|e|e|e <;> rw [e] at hf ⊢ <;> norm_num at hf <;> norm_num

def H1 : Prop := ∀ d u : ℕ, u%10 ≠ 0 → 375501 < 10^(d+1)*u+1 →
  10^(d+1) ≤ 2*u → 17 ≤ (digits 10 (2*u)).sum + (digits 10 (u^2)).sum →
  (∀ m : ℕ, 1 ≤ m → 10^(2*m) ≤ 10^(d+1)*u+1 → 2*(10^(d+1)*u+1) < 10^(3*m) →
    10^m ≤ (10^(d+1)*u+1) % 10^(2*m)) →
  (digits 10 (u*(10^(d+1)*u+2))).sum ≠ 8

def H2 : Prop := ∀ d u : ℕ, u%10 ≠ 0 → 375501 < 10^(d+1)*u-1 →
  10^d < 2*u →
  (∀ m : ℕ, 1 ≤ m → 10^(2*m) ≤ 10^(d+1)*u-1 → 2*(10^(d+1)*u-1) < 10^(3*m) →
    10^m ≤ (10^(d+1)*u-1) % 10^(2*m)) →
  (digits 10 (u*(10^(d+1)*u-2))).sum ≠ 8

def H3 : Prop := ∀ u : ℕ, 375501 < 10*u+5 →
  11 ≤ (digits 10 u).sum + (digits 10 (u^2)).sum →
  (∀ m : ℕ, 1 ≤ m → 10^(2*m) ≤ 10*u+5 → 2*(10*u+5) < 10^(3*m) →
    10^m ≤ (10*u+5) % 10^(2*m)) →
  ∀ a b : ℕ, a ≤ b → u*(u+1) ≠ 10^a+10^b

theorem main : H1 → H2 → H3 → OMA.R_mo_461569_R3_H2_R1.H2 := by
  intro h1 h2 h3 n hn ho hs _
  by_cases ht : (∃ i j : ℕ, n = 10^i + 5*10^j) ∨ (∃ i j k : ℕ, n = 10^i + 10^j + 10^k)
  · exact Or.inr (odd_shape ho ht)
  exfalso
  have hc := split_or_carry hs ht
  have hg := middle_block ho hs hc
  rcases last_digit ho hn hs with he|he|he
  · obtain ⟨d,u,eq,hu⟩ := shift_unit (x := n/10) (by omega)
    have h : n = 10^(d+1)*u+1 := by rw [pow_succ',mul_assoc]; omega
    subst n
    obtain ⟨l,a,b⟩ := positive_tail (u := u) (by omega) (by omega) hs hc
    exact h1 d u hu hn l a hg b
  · obtain ⟨d,u,eq,hu⟩ := shift_unit (x := (n+1)/10) (by omega)
    have h : n = 10^(d+1)*u-1 := by rw [pow_succ',mul_assoc]; omega
    subst n
    obtain ⟨l,a⟩ := negative_tail (u := u) (d := d) (by omega) hs
    exact h2 d u hu hn l hg a
  · obtain ⟨u,h⟩ : ∃ u, n = 10*u+5 := ⟨n/10,by omega⟩
    subst n
    obtain ⟨l,a,b,t,e⟩ := five_tail (u := u) (by omega) hs hc
    exact h3 u hn l hg a b t e

end OMA.R_mo_461569_R3_H2_R1_H2_R1
