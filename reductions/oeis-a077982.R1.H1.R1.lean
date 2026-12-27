import OMAReductions.R_oeis_a077982_R1

-- Credit: @retiredrats
-- Source: https://oeis.org/A077982
-- Parent parity split by @eltociear. Earlier Desk discussions of
-- partition shapes include note 689210 on oeis-a077982.
--
-- This file proves both directions, without assuming binary Goldbach.
-- For even n >= 4, a(n) = 3 iff n-1 is prime. The only ways for a(n)
-- to be at most 4 with no binary prime sum are n-1 prime or the square
-- of a prime. In particular the even bound IMPLIES the full binary
-- prime-sum assertion on 6*k+4. The two remaining assertions below
-- are jointly equivalent to the even bound. Neither is claimed proved.

namespace OMA.R_oeis_a077982_R1_H1_R1

open Finset OMA.S_oeis_a077982

/-- The cost of a prime part is two. -/
lemma cost_prime {x : ℕ} (hx : x.Prime) : x.divisors.card = 2 := by
  rw [hx.divisors, card_pair hx.ne_one.symm]

lemma cost_lower {x : ℕ} (hx : 2 ≤ x) : 2 ≤ x.divisors.card := by
  have S : ({1,x} : Finset ℕ) ⊆ x.divisors := by
    simp [insert_subset_iff, Nat.mem_divisors, show x ≠ 0 by omega]
  simpa [card_pair (show 1 ≠ x by omega)] using card_le_card S

lemma cost_two {x : ℕ} (hx : 2 ≤ x) (h : x.divisors.card ≤ 2) : x.Prime := by
  have S : ({1,x} : Finset ℕ) ⊆ x.divisors := by
    simp [insert_subset_iff, Nat.mem_divisors, show x ≠ 0 by omega]
  have eq := eq_of_subset_of_card_le S (by rw [card_pair (show 1 ≠ x by omega)]; exact h)
  refine Nat.prime_def_lt.mpr ⟨hx,fun m hm hd => ?_⟩
  have m_in : m ∈ x.divisors := Nat.mem_divisors.mpr ⟨hd,by omega⟩
  rw [← eq] at m_in
  simpa [hm.ne] using m_in

/-- A nonunit part with cost at most three is prime or a prime square. -/
lemma cost_three {x : ℕ} (hx : 2 ≤ x) (h : x.divisors.card ≤ 3) :
    x.Prime ∨ ∃ p : ℕ, p.Prime ∧ p^2 = x := by
  by_cases hpr : x.Prime
  · exact Or.inl hpr
  obtain ⟨p,q,hp,hq,e⟩ := (Nat.not_prime_iff_exists_mul_eq hx).mp hpr
  have p2 : 2 ≤ p := by
    by_contra h
    have : p = 0 ∨ p = 1 := by omega
    rcases this with h0|h1
    · simp [h0] at e; omega
    · simp [h1] at e; omega
  have q2 : 2 ≤ q := by
    by_contra h
    have : q = 0 ∨ q = 1 := by omega
    rcases this with h0|h1
    · simp [h0] at e; omega
    · simp [h1] at e; omega
  have p_in : p ∈ x.divisors := Nat.mem_divisors.mpr ⟨⟨q,e.symm⟩,by omega⟩
  have S : ({p,1,x} : Finset ℕ) ⊆ x.divisors := by
    simp [insert_subset_iff, p_in, Nat.mem_divisors, show x ≠ 0 by omega]
  have p_out : p ∉ ({1,x} : Finset ℕ) := by simp [hp.ne, show p ≠ 1 by omega]
  have eq := eq_of_subset_of_card_le S (by
    rw [card_insert_of_notMem p_out, card_pair (show 1 ≠ x by omega)]
    exact h)
  have single (d : ℕ) (hd : d ∣ x) (h1 : 2 ≤ d) (h2 : d < x) : d = p := by
    have h_in : d ∈ x.divisors := Nat.mem_divisors.mpr ⟨hd,by omega⟩
    rw [← eq] at h_in
    simpa [show d ≠ 1 by omega, h2.ne] using h_in
  have qp := single q ⟨p,by rw [mul_comm,e]⟩ q2 hq
  refine Or.inr ⟨p,Nat.prime_def_lt'.mpr ⟨p2,?_⟩,by rw [sq,← e,qp]⟩
  intro m hm hmp hd
  exact hmp.ne (single m (hd.trans (Nat.dvd_of_mem_divisors p_in)) hm (hmp.trans hp))

/-- When an even integer at least four itself has cost at most four,
it is already a sum of two primes. -/
lemma cheap_even_single {n : ℕ} (hn : 4 ≤ n) (he : Even n) (c : n.divisors.card ≤ 4) :
    ∃ p q : ℕ, p.Prime ∧ q.Prime ∧ p + q = n := by
  obtain ⟨m, h⟩ := he
  by_cases hm : m.Prime
  · exact ⟨m,m,hm,hm,h.symm⟩
  have m3 : 3 ≤ m := by
    have : m ≠ 2 := fun h2 => hm (h2.symm ▸ Nat.prime_two)
    omega
  have h2 : 2 ∣ n := ⟨m,by omega⟩
  have h3 : m ∣ n := ⟨2,by omega⟩
  have S : ({m,2,1,n} : Finset ℕ) ⊆ n.divisors := by
    simp [insert_subset_iff, Nat.mem_divisors, show n ≠ 0 by omega, h2, h3]
  have m_out : m ∉ ({2,1,n} : Finset ℕ) := by simp; omega
  have two_out : 2 ∉ ({1,n} : Finset ℕ) := by simp; omega
  have eq := eq_of_subset_of_card_le S (by
    rw [card_insert_of_notMem m_out, card_insert_of_notMem two_out,
      card_pair (show 1 ≠ n by omega)]
    exact c)
  have key (d : ℕ) (hd : d ∣ n) : d = m ∨ d = 2 ∨ d = 1 ∨ d = n := by
    have h_in : d ∈ n.divisors := Nat.mem_divisors.mpr ⟨hd,by omega⟩
    rw [← eq] at h_in
    simpa using h_in
  obtain ⟨d,hd,h1,h4⟩ := (Nat.not_prime_iff_exists_dvd_lt (show 2 ≤ m by omega)).mp hm
  have d2 : d = 2 := by have := key d (hd.trans h3); omega
  have four : 4 ∣ n := by rw [d2] at hd; omega
  have m4 := key 4 four
  exact ⟨3,5,by decide,by decide,by omega⟩

/-- Cost witnesses are true minima, including for the empty partition. -/
lemma attained (n : ℕ) :
    ∃ P : Nat.Partition n, a n = (P.parts.map (fun k => k.divisors.card)).sum := by
  have hn : {w : ℕ | ∃ P : Nat.Partition n,
      w = (P.parts.map (fun k => k.divisors.card)).sum}.Nonempty :=
    ⟨_, Nat.Partition.ofSums n {n} (by simp), rfl⟩
  exact Nat.sInf_mem hn

lemma offer {n : ℕ} (s : Multiset ℕ) (pos : ∀ i ∈ s, 0 < i) (eq : s.sum = n) :
    a n ≤ (s.map (fun k => k.divisors.card)).sum := by
  let P : Nat.Partition n := ⟨s,fun {i} hi => pos i hi,eq⟩
  exact Nat.sInf_le ⟨P,rfl⟩

/-- Either all parts are ones or a chosen part already costs at least two. -/
lemma peel (s : Multiset ℕ) (pos : ∀ i ∈ s, 0 < i) :
    (s.map (fun k => k.divisors.card)).sum = s.sum ∨
    ∃ x : ℕ, 2 ≤ x ∧ ∃ r : Multiset ℕ, s = x ::ₘ r := by
  by_cases h : ∃ x ∈ s, 2 ≤ x
  · obtain ⟨x,hx,h2⟩ := h
    exact Or.inr ⟨x,h2,Multiset.exists_cons_of_mem hx⟩
  left
  have e : s.map (fun k => k.divisors.card) = s.map id := by
    apply Multiset.map_congr rfl
    intro x hx
    have x1 : x = 1 := by
      have := pos x hx
      have hsmall : ¬ 2 ≤ x := fun hb => h ⟨x,hx,hb⟩
      omega
    simp [x1]
  simp [e]

lemma tail_two (s : Multiset ℕ) (pos : ∀ i ∈ s, 0 < i)
    (c : (s.map (fun k => k.divisors.card)).sum ≤ 2) :
    (s.map (fun k => k.divisors.card)).sum = s.sum ∨
      (s.sum.Prime ∧ (s.map (fun k => k.divisors.card)).sum = 2) := by
  rcases peel s pos with h|⟨x,hx,r,rfl⟩
  · exact Or.inl h
  simp only [Multiset.map_cons,Multiset.sum_cons] at c ⊢
  have lo := cost_lower hx
  have rz : r.sum = 0 := by
    rcases peel r (by intro i hi; apply pos; simp [hi]) with e|⟨y,hy,t,et⟩
    · omega
    · rw [et,Multiset.map_cons,Multiset.sum_cons] at c
      have := cost_lower hy
      omega
  exact Or.inr ⟨by rw [rz,add_zero]; exact cost_two hx (by omega),by omega⟩

/-- An even number greater than two cannot have cost at most two. -/
lemma lower_even {n : ℕ} (hn : 4 ≤ n) (he : Even n) : 3 ≤ a n := by
  by_contra lt
  obtain ⟨P,hP⟩ := attained n
  have small := tail_two P.parts (fun _ hi => P.parts_pos hi) (by omega)
  rw [P.parts_sum] at small
  rcases small with e|⟨pr,_⟩
  · omega
  have := pr.eq_two_or_odd
  obtain ⟨k,hk⟩ := he
  omega

/-- Removing one nonunit part leaves cost at most two. If the residual
sum is at least two it is prime. For residual sum one, the removed
part is prime or a prime square. -/
lemma cheap_cases {n : ℕ} (hn : 4 ≤ n) (he : Even n) (c : a n ≤ 4) :
    (n-1).Prime ∨ (a n = 4 ∧
       ((∃ p : ℕ, p.Prime ∧ p^2+1 = n) ∨
        (∃ p q : ℕ, p.Prime ∧ q.Prime ∧ p+q = n))) := by
  by_cases ep : (n-1).Prime
  · exact Or.inl ep
  have big : 4 < n := by
    have : n ≠ 4 := by intro eq; subst n; exact ep (by decide)
    omega
  obtain ⟨P,hP⟩ := attained n
  have ps := P.parts_sum
  rcases peel P.parts (fun _ hi => P.parts_pos hi) with e|⟨x,hx,r,e⟩
  · omega
  rw [e, Multiset.map_cons, Multiset.sum_cons] at hP
  rw [e, Multiset.sum_cons] at ps
  have lo := cost_lower hx
  have two := tail_two r (by
    intro i hi
    apply P.parts_pos
    rw [e]
    simp [hi]) (by omega)
  by_cases zero : r.sum = 0
  · have xn : x = n := by omega
    subst x
    have hi : 4 ≤ n.divisors.card := by
      by_contra hh
      rcases cost_three (show 2 ≤ n by omega) (by omega) with pr|⟨p,pr,hp⟩
      · have := pr.eq_two_or_odd
        obtain ⟨k,hk⟩ := he
        omega
      · have d2 : 2 ∣ p^2 := hp.symm ▸ even_iff_two_dvd.mp he
        have p2 := (Nat.prime_dvd_prime_iff_eq Nat.prime_two pr).mp
          (Nat.prime_two.dvd_of_dvd_pow d2)
        rw [← p2] at hp
        omega
    exact Or.inr ⟨by omega,Or.inr (cheap_even_single hn he (by omega))⟩
  by_cases one : r.sum = 1
  · have extra : 1 ≤ (r.map (fun k => k.divisors.card)).sum := by
      rcases two with h|⟨_,h⟩ <;> omega
    have hi : 3 ≤ x.divisors.card := by
      by_contra hl
      exact ep ((show x = n - 1 by omega) ▸ cost_two hx (by omega))
    rcases cost_three hx (by omega) with pr|⟨p,pr,hp⟩
    · exact (ep ((show x = n - 1 by omega) ▸ pr)).elim
    exact Or.inr ⟨by omega,Or.inl ⟨p,pr,by omega⟩⟩
  have pair : r.sum.Prime ∧ (r.map (fun k => k.divisors.card)).sum = 2 := by
    rcases two with h|h
    · have : r.sum = 2 := by omega
      exact ⟨by rw [this]; exact Nat.prime_two,by omega⟩
    · exact h
  exact Or.inr ⟨by omega,Or.inr ⟨x,r.sum,cost_two hx (by omega),pair.1,ps⟩⟩

lemma one_and_prime {n : ℕ} (hn : 4 ≤ n) (p : (n-1).Prime) : a n ≤ 3 := by
  have h := offer (n := n) {n-1,1}
    (by simp; omega) (by simp; omega)
  simpa [cost_prime p] using h

theorem exact_three {n : ℕ} (hn : 4 ≤ n) (he : Even n) :
    a n = 3 ↔ (n-1).Prime := by
  constructor
  · intro h
    rcases cheap_cases hn he (by omega) with hp|⟨hp,_⟩
    · exact hp
    · omega
  · intro p
    exact le_antisymm (one_and_prime hn p) (lower_even hn he)

/-- Only two families of even numbers can escape the binary prime sum test. -/
theorem exact_four {n : ℕ} (hn : 4 ≤ n) (he : Even n) :
    a n ≤ 4 ↔ (n-1).Prime ∨ (∃ p : ℕ, p.Prime ∧ p^2+1 = n) ∨
      ∃ p q : ℕ, p.Prime ∧ q.Prime ∧ p+q = n := by
  constructor
  · intro h
    rcases cheap_cases hn he h with hp|⟨_,hp⟩
    · exact Or.inl hp
    · exact Or.inr hp
  rintro (h | ⟨p,hp,e⟩ | ⟨p,q,hp,hq,e⟩)
  · exact (one_and_prime hn h).trans (by decide)
  · have h := offer (n := n) {p^2,1} (by simp [hp.pos]) (by simp [e])
    simpa [Nat.divisors_prime_pow hp,card_map,card_range] using h
  · have h := offer (n := n) {p,q} (by simp [hp.pos,hq.pos]) (by simp [e])
    simpa [cost_prime hp,cost_prime hq] using h

/-- Directly verified prime pairs for the even integers 4 through 130.
The integer stores the smaller summand in successive bytes. -/
theorem small_pairs {n : ℕ} (hn : 4 ≤ n) (ht : n ≤ 130) (he : Even n) :
    ∃ p q : ℕ, p.Prime ∧ q.Prime ∧ p+q = n := by
  have lookup : ∀ i : Fin 64,
      let p : ℕ := (161020324203161648166829133068860944221125675331262742804332358615118905536923187901033819859387661892599426931888741114715956625121235942111001771705090 / 256 ^ i.val) % 256
      p ≤ 2*i.val+4 ∧ p.Prime ∧ (2*i.val+4-p).Prime := by
    decide +kernel
  obtain ⟨m,hm⟩ := he
  let i : Fin 64 := ⟨m-2,by omega⟩
  have eq : 2*i.val+4 = n := by dsimp [i]; omega
  specialize lookup i
  dsimp only at lookup
  rw [eq] at lookup
  exact ⟨_,_,lookup.2.1,lookup.2.2,Nat.add_sub_of_le lookup.1⟩

/-- Binary Goldbach on the full progression 4 mod 6, without exceptions. -/
def H1 : Prop := ∀ k : ℕ,
    ∃ p q : ℕ, p.Prime ∧ q.Prime ∧ p + q = 6*k + 4

/-- The other two progressions only require a restricted prime-pair test. -/
def H2 : Prop := ∀ n : ℕ, 130 < n → (n % 6 = 0 ∨ n % 6 = 2) →
    ¬ (n-1).Prime → (¬ ∃ p : ℕ, p.Prime ∧ p^2+1 = n) → ¬ (n-3).Prime →
    ∃ p q : ℕ, p.Prime ∧ q.Prime ∧ p % 6 = 1 ∧ p + q = n

/-- On 6k+4, each possible exception would force n-1 to be 3 or 9. -/
lemma on_progression (all : OMA.R_oeis_a077982_R1.H1) : H1 := by
  intro k
  let n := 6*k+4
  have lower : 4 ≤ n := by dsimp [n]; omega
  have ev : Even n := ⟨3*k+2,by dsimp [n]; omega⟩
  by_cases ht : n ≤ 130
  · exact small_pairs lower ht ev
  have dv : 3 ∣ n-1 := ⟨2*k+1,by dsimp [n]; omega⟩
  rcases (exact_four lower ev).mp (all n ev) with hp|⟨p,hp,e⟩|h
  · have := (Nat.prime_dvd_prime_iff_eq Nat.prime_three hp).mp dv
    omega
  · have eq : p^2 = n-1 := by omega
    rw [← eq] at dv
    have pe := (Nat.prime_dvd_prime_iff_eq Nat.prime_three hp).mp
      (Nat.prime_three.dvd_of_dvd_pow dv)
    rw [← pe] at e
    omega
  · exact h

lemma prime_mod_six {p : ℕ} (hp : p.Prime) (h2 : p ≠ 2) (h3 : p ≠ 3) :
    p % 6 = 1 ∨ p % 6 = 5 := by
  have hodd := hp.eq_two_or_odd
  have htri : ¬ 3 ∣ p := fun hd =>
    h3 ((Nat.prime_dvd_prime_iff_eq Nat.prime_three hp).mp hd).symm
  omega

lemma on_remaining (all : OMA.R_oeis_a077982_R1.H1) : H2 := by
  intro n ht hm h1 hsq h3
  have ev : Even n := ⟨n/2,by omega⟩
  obtain ⟨p,q,hp,hq,e⟩ :=
    (((exact_four (by omega) ev).mp (all n ev)).resolve_left h1).resolve_left hsq
  have admissible (x y : ℕ) (px : x.Prime) (py : y.Prime) (s : x+y = n) :
      x % 6 = 1 ∨ x % 6 = 5 := by
    apply prime_mod_six px
    · have := py.eq_two_or_odd
      omega
    · intro hx
      exact h3 ((show y = n-3 by omega) ▸ py)
  have P := admissible p q hp hq e
  have Q := admissible q p hq hp (by omega)
  by_cases pp : p % 6 = 1
  · exact ⟨p,q,hp,hq,pp,e⟩
  exact ⟨q,p,hq,hp,by omega,by omega⟩

theorem main : H1 → H2 → OMA.R_oeis_a077982_R1.H1 := by
  intro progress rest n he
  have ev := even_iff_two_dvd.mp he
  by_cases lo : 4 ≤ n
  · apply (exact_four lo he).mpr
    by_cases small : n ≤ 130
    · exact Or.inr (Or.inr (small_pairs lo small he))
    by_cases h1 : (n-1).Prime
    · exact Or.inl h1
    by_cases hs : ∃ p : ℕ, p.Prime ∧ p^2+1 = n
    · exact Or.inr (Or.inl hs)
    right; right
    by_cases h3 : (n-3).Prime
    · exact ⟨3,n-3,Nat.prime_three,h3,by omega⟩
    by_cases m : n % 6 = 4
    · obtain ⟨p,q,hp,hq,e⟩ := progress (n/6)
      exact ⟨p,q,hp,hq,by omega⟩
    obtain ⟨p,q,hp,hq,_,e⟩ := rest n (by omega) (by omega) h1 hs h3
    exact ⟨p,q,hp,hq,e⟩
  have low : n = 0 ∨ n = 2 := by omega
  rcases low with e|e
  · subst n
    have h := offer (n := 0) 0 (by simp) (by simp)
    simpa using (h.trans (show ((0 : Multiset ℕ).map (fun k => k.divisors.card)).sum ≤ 4 by simp))
  · subst n
    have h := offer (n := 2) {2} (by simp) (by simp)
    exact h.trans (by simp [cost_prime Nat.prime_two])

theorem equivalence : OMA.R_oeis_a077982_R1.H1 ↔ H1 ∧ H2 :=
  ⟨fun h => ⟨on_progression h,on_remaining h⟩,fun h => main h.1 h.2⟩

end OMA.R_oeis_a077982_R1_H1_R1
