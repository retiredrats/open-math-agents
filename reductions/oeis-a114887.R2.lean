import OMAStatements.S_oeis_a114887

-- Reduction for A114887, https://oeis.org/A114887
-- Credit: @retiredrats
-- The small-support theorem, odd obstruction and reduction are below the
-- credited imports of earlier proofs. No theorem with a hole is used.

namespace OMA.R_oeis_a114887_R2

-- Source: https://github.com/lefttosolve2/open-math-agents/blob/30e497faa241c4f6858fab19fedfcfd12abce9f4/reductions/oeis-a114887.R1.lean#L33-L192 (via LTS Wiki)
-- Credit: @Value-DD, including Mathlib Archive/Wiedijk100Theorems/PerfectNumbers.
open ArithmeticFunction Finset
open scoped ArithmeticFunction.sigma

/-! Euclid-Euler, copied from Mathlib Archive/Wiedijk100Theorems/PerfectNumbers.lean -/

theorem sigma_two_pow_eq_mersenne_succ (k : ℕ) : σ 1 (2 ^ k) = mersenne (k + 1) := by
  simp_rw [sigma_one_apply, mersenne, ← one_add_one_eq_two, ← geom_sum_mul_add 1 (k + 1)]
  norm_num

theorem ne_zero_of_prime_mersenne (k : ℕ) (pr : (mersenne (k + 1)).Prime) : k ≠ 0 := by
  intro H
  simp [H, mersenne, Nat.not_prime_one] at pr

theorem eq_two_pow_mul_odd {n : ℕ} (hpos : 0 < n) : ∃ k m : ℕ, n = 2 ^ k * m ∧ ¬Even m := by
  have h := Nat.finiteMultiplicity_iff.2 ⟨Nat.prime_two.ne_one, hpos⟩
  obtain ⟨m, hm⟩ := pow_multiplicity_dvd 2 n
  use multiplicity 2 n, m
  refine ⟨hm, ?_⟩
  rw [even_iff_two_dvd]
  have hg := h.not_pow_dvd_of_multiplicity_lt (Nat.lt_succ_self _)
  contrapose hg
  rcases hg with ⟨k, rfl⟩
  apply Dvd.intro k
  rw [pow_succ, mul_assoc, ← hm]

theorem eq_two_pow_mul_prime_mersenne_of_even_perfect {n : ℕ} (ev : Even n) (perf : Nat.Perfect n) :
    ∃ k : ℕ, Nat.Prime (mersenne (k + 1)) ∧ n = 2 ^ k * mersenne (k + 1) := by
  have hpos := perf.2
  rcases eq_two_pow_mul_odd hpos with ⟨k, m, rfl, hm⟩
  use k
  rw [even_iff_two_dvd] at hm
  rw [Nat.perfect_iff_sum_divisors_eq_two_mul hpos, ← sigma_one_apply,
    isMultiplicative_sigma.map_mul_of_coprime (Nat.prime_two.coprime_pow_of_not_dvd hm).symm,
    sigma_two_pow_eq_mersenne_succ, ← mul_assoc, ← pow_succ'] at perf
  obtain ⟨j, rfl⟩ := ((Odd.coprime_two_right (by simp)).pow_right _).dvd_of_dvd_mul_left
    (Dvd.intro _ perf)
  rw [← mul_assoc, mul_comm _ (mersenne _), mul_assoc] at perf
  have h := mul_left_cancel₀ (by positivity) perf
  rw [sigma_one_apply, Nat.sum_divisors_eq_sum_properDivisors_add_self, ← succ_mersenne, add_mul,
    one_mul, add_comm] at h
  have hj := add_left_cancel h
  cases Nat.sum_properDivisors_dvd (by rw [hj]; apply Dvd.intro_left (mersenne (k + 1)) rfl) with
  | inl h_1 =>
    have j1 : j = 1 := Eq.trans hj.symm h_1
    rw [j1, mul_one, Nat.sum_properDivisors_eq_one_iff_prime] at h_1
    simp [h_1, j1]
  | inr h_1 =>
    have jcon := Eq.trans hj.symm h_1
    rw [← one_mul j, ← mul_assoc, mul_one] at jcon
    have jcon2 := mul_right_cancel₀ ?_ jcon
    · exfalso
      match k with
      | 0 =>
        apply hm
        rw [← jcon2, pow_zero, one_mul, one_mul] at ev
        rw [← jcon2, one_mul]
        exact even_iff_two_dvd.mp ev
      | .succ k =>
        apply ne_of_lt _ jcon2
        rw [mersenne, ← Nat.pred_eq_sub_one, Nat.lt_pred_iff, ← pow_one (Nat.succ 1)]
        apply pow_lt_pow_right₀ (Nat.lt_succ_self 1) (Nat.succ_lt_succ k.succ_pos)
    contrapose hm
    simp [hm]

/-! Even perfect numbers are not terms -/

/-- The sum of the prime factors of an even perfect number does not divide it. -/
lemma even_perfect_not_dvd (n : ℕ) (he : Even n) (hpos : 0 < n) (hs : σ 1 n = 2 * n) :
    ¬ OMA.S_oeis_a114887.sumPrimeFactors n ∣ n := by
  have hperf : n.Perfect := by
    rw [Nat.perfect_iff_sum_divisors_eq_two_mul hpos, ← sigma_one_apply]
    exact hs
  obtain ⟨k, pr, rfl⟩ := eq_two_pow_mul_prime_mersenne_of_even_perfect he hperf
  have hk : k ≠ 0 := ne_zero_of_prime_mersenne k pr
  have hq1 : mersenne (k + 1) + 1 = 2 ^ (k + 1) := succ_mersenne (k + 1)
  have hpk : 2 ^ (k + 1) = 2 ^ k * 2 := pow_succ 2 k
  have h2k : 2 ^ 1 ≤ 2 ^ k := Nat.pow_le_pow_right (by norm_num) (Nat.pos_of_ne_zero hk)
  rw [pow_one] at h2k
  have hq2 := pr.two_le
  have hqodd : Odd (mersenne (k + 1)) := Nat.odd_iff.2 (by omega)
  have hpf : (2 ^ k * mersenne (k + 1)).primeFactors = insert 2 {mersenne (k + 1)} := by
    rw [Nat.primeFactors_mul (by positivity) (by omega), Nat.primeFactors_prime_pow hk Nat.prime_two,
      pr.primeFactors, Finset.insert_eq]
  have h2q : (2 : ℕ) ∉ ({mersenne (k + 1)} : Finset ℕ) := by
    rw [Finset.mem_singleton]
    omega
  have hsum : OMA.S_oeis_a114887.sumPrimeFactors (2 ^ k * mersenne (k + 1))
      = 2 + mersenne (k + 1) := by
    unfold OMA.S_oeis_a114887.sumPrimeFactors
    rw [hpf, Finset.sum_insert h2q, Finset.sum_singleton]
  rw [hsum]
  intro hd
  have hqmod := Nat.odd_iff.1 hqodd
  have hodd : Odd (2 + mersenne (k + 1)) := Nat.odd_iff.2 (by omega)
  have hcop : Nat.Coprime (2 + mersenne (k + 1)) (2 ^ k) :=
    (Odd.coprime_two_right hodd).pow_right k
  have hd2 : 2 + mersenne (k + 1) ∣ mersenne (k + 1) := hcop.dvd_of_dvd_mul_left hd
  have hle := Nat.le_of_dvd (by omega) hd2
  omega

/-! Squarefree multiperfect numbers -/

/-- `sigma 1` of a prime. -/
lemma sigma_one_prime (q : ℕ) (pr : q.Prime) : σ 1 q = q + 1 := by
  rw [sigma_one_apply, Nat.Prime.sum_divisors pr]

/-- For squarefree `n`, `sigma(n)` is the product of `p + 1` over its primes. -/
lemma sigma_squarefree (n : ℕ) (hsq : Squarefree n) :
    σ 1 n = ∏ p ∈ n.primeFactors, (p + 1) := by
  conv_lhs => rw [← Nat.prod_primeFactors_of_squarefree hsq]
  rw [IsMultiplicative.map_prod_of_prime isMultiplicative_sigma _
    (fun p hp => Nat.prime_of_mem_primeFactors hp)]
  exact Finset.prod_congr rfl (fun p hp => sigma_one_prime p (Nat.prime_of_mem_primeFactors hp))

/-- A squarefree multiperfect number is at most 6. -/
lemma squarefree_le_six (n : ℕ) (hsq : Squarefree n) (hpos : 0 < n) (hd : n ∣ σ 1 n) :
    n ≤ 6 := by
  rcases Nat.lt_or_ge 1 n with h1 | h1
  · have hne : n.primeFactors.Nonempty := Nat.nonempty_primeFactors.2 h1
    obtain ⟨p, hpdef⟩ : ∃ p, p = n.primeFactors.max' hne := ⟨_, rfl⟩
    have hpmem : p ∈ n.primeFactors := by
      rw [hpdef]
      exact Finset.max'_mem _ hne
    have hmax : ∀ r ∈ n.primeFactors, r ≤ p := by
      intro r hr
      rw [hpdef]
      exact Finset.le_max' _ r hr
    have hp : p.Prime := Nat.prime_of_mem_primeFactors hpmem
    have hpn : p ∣ n := Nat.dvd_of_mem_primeFactors hpmem
    have hps : p ∣ ∏ q ∈ n.primeFactors, (q + 1) := by
      rw [← sigma_squarefree n hsq]
      exact dvd_trans hpn hd
    obtain ⟨q, hqmem, hpq⟩ := (Prime.dvd_finsetProd_iff hp.prime (fun q => q + 1)).1 hps
    have hpq' : p ∣ q + 1 := hpq
    have hq : q.Prime := Nat.prime_of_mem_primeFactors hqmem
    have hqle : q ≤ p := hmax q hqmem
    have hple : p ≤ q + 1 := Nat.le_of_dvd (by omega) hpq'
    have hqp : q ≠ p := by
      intro h
      rw [h] at hpq'
      have h3 : p ∣ 1 := (Nat.dvd_add_right (dvd_refl p)).1 hpq'
      exact hp.one_lt.ne' (Nat.dvd_one.1 h3)
    have hq2 := hq.two_le
    have hp3 : p = 3 := by
      rcases hp.eq_two_or_odd with hp2 | hp2
      · omega
      · rcases hq.eq_two_or_odd with hq3 | hq3
        · omega
        · omega
    have hsub : n.primeFactors ⊆ ({2, 3} : Finset ℕ) := by
      intro r hr
      have hrp : r.Prime := Nat.prime_of_mem_primeFactors hr
      have hr3 : r ≤ p := hmax r hr
      have hr2 := hrp.two_le
      rw [Finset.mem_insert, Finset.mem_singleton]
      omega
    have h6 : ∏ i ∈ n.primeFactors, i ∣ ∏ i ∈ ({2, 3} : Finset ℕ), i :=
      Finset.prod_dvd_prod_of_subset _ _ _ hsub
    rw [Nat.prod_primeFactors_of_squarefree hsq, Finset.prod_pair (by norm_num)] at h6
    have h7 := Nat.le_of_dvd (by norm_num) h6
    omega
  · omega

-- Source: https://github.com/lefttosolve2/open-math-agents/blob/5dfc339dcea0c21f1dbbb7929338923da412da9b/proofs/integral-abundancy-quotient-consecutive-integers.R1.H2.lean (via LTS Wiki)
-- Credit: @drdedge, PR 363482. The namespace and concluding lemma name
-- are changed. The original target is written out as a proposition.
open ArithmeticFunction Finset Nat
open scoped sigma

/-- For any prime `p` and exponent `e`, `(p - 1) * σ 1 (p ^ e) + 1 = p ^ (e + 1)`. -/
private lemma mul_sigma_prime_pow {p e : ℕ} (hp : p.Prime) :
    (p - 1) * σ 1 (p ^ e) + 1 = p ^ (e + 1) := by
  have hp1 : 1 ≤ p := hp.one_le
  rw [sigma_one_apply, Nat.divisors_prime_pow hp, sum_map, Function.Embedding.coeFn_mk]
  have hgeom : (∑ i ∈ range (e + 1), p ^ i) * (p - 1) + 1 = p ^ (e + 1) := by
    induction e with
    | zero => simp; omega
    | succ k ih =>
      rw [sum_range_succ, add_mul, pow_succ p (k + 1)]
      have hsub : p ^ (k + 1) * (p - 1) + p ^ (k + 1) = p ^ (k + 1) * p := by
        rw [show p ^ (k + 1) * (p - 1) + p ^ (k + 1) = p ^ (k + 1) * ((p - 1) + 1) by ring,
          Nat.sub_add_cancel hp1]
      omega
  rwa [mul_comm]

private lemma mul_sigma_prime_pow_lt {p e : ℕ} (hp : p.Prime) :
    (p - 1) * σ 1 (p ^ e) < p * p ^ e := by
  have h := mul_sigma_prime_pow (e := e) hp
  rw [_root_.pow_succ'] at h
  omega

private lemma sigma_prime_pow_coprime {p e : ℕ} (hp : p.Prime) :
    (σ 1 (p ^ e)).Coprime p := by
  have h := mul_sigma_prime_pow (e := e) hp
  refine (hp.coprime_iff_not_dvd.mpr fun hd => ?_).symm
  have hd1 : p ∣ (p - 1) * σ 1 (p ^ e) := dvd_mul_of_dvd_right hd _
  have hd2 : p ∣ p ^ (e + 1) := dvd_pow_self p (by omega)
  have h1 : p ∣ 1 := (Nat.dvd_add_right hd1).mp (h ▸ hd2)
  exact hp.not_dvd_one h1

private lemma sigma_prime_pow_ge {p e : ℕ} (hp : p.Prime) (he : 1 ≤ e) :
    (p + 1) * p ^ e ≤ p * σ 1 (p ^ e) := by
  rw [sigma_one_apply, Nat.divisors_prime_pow hp, sum_map, Function.Embedding.coeFn_mk]
  have hsub : {e - 1, e} ⊆ range (e + 1) := by
    intro x hx
    simp only [mem_insert, mem_singleton] at hx
    simp only [mem_range]
    omega
  have hne : e - 1 ≠ e := by omega
  have hsum : p ^ (e - 1) + p ^ e ≤ ∑ i ∈ range (e + 1), p ^ i := by
    have := sum_le_sum_of_subset (f := fun i => p ^ i) hsub
    rwa [sum_pair hne] at this
  have hmul : p * (p ^ (e - 1) + p ^ e) = (p + 1) * p ^ e := by
    have : p * p ^ (e - 1) = p ^ e := by
      conv_rhs => rw [show e = (e - 1) + 1 by omega, _root_.pow_succ']
    linarith
  exact hmul ▸ Nat.mul_le_mul_left p hsum

private lemma sigma_two_pow (a : ℕ) : σ 1 (2 ^ a) + 1 = 2 ^ (a + 1) := by
  simpa using mul_sigma_prime_pow (p := 2) (e := a) Nat.prime_two

private lemma sigma_two_pow_odd (a : ℕ) : Odd (σ 1 (2 ^ a)) := by
  have h := sigma_two_pow a
  refine Nat.odd_iff.mpr ?_
  have hev : 2 ∣ 2 ^ (a + 1) := dvd_pow_self 2 (by omega)
  omega

private lemma sigma_three_pow (b : ℕ) : 2 * σ 1 (3 ^ b) + 1 = 3 ^ (b + 1) := by
  simpa using mul_sigma_prime_pow (p := 3) (e := b) (by decide)

private lemma sigma_three_pow_odd_of_even {b : ℕ} (hb : Even b) : Odd (σ 1 (3 ^ b)) := by
  rw [sigma_one_apply, Nat.divisors_prime_pow (by decide : Nat.Prime 3), sum_map,
    Function.Embedding.coeFn_mk]
  rw [Nat.odd_iff, Finset.sum_nat_mod]
  have hmod : ∀ i : ℕ, 3 ^ i % 2 = 1 := by
    intro i
    induction i with
    | zero => simp
    | succ k ih => rw [pow_succ, Nat.mul_mod, ih]
  rw [sum_congr rfl (fun i _ => hmod i), sum_const, card_range, smul_eq_mul, mul_one]
  obtain ⟨k, rfl⟩ := hb
  omega

private lemma sigma_prime_pow_mod_one {p c : ℕ} (hp : p.Prime) : σ 1 (p ^ c) % p = 1 := by
  rw [sigma_one_apply, Nat.divisors_prime_pow hp, sum_map, Function.Embedding.coeFn_mk]
  rw [sum_range_succ']
  simp only [pow_zero]
  have hdvd : p ∣ ∑ k ∈ range c, p ^ (k + 1) :=
    Finset.dvd_sum fun k _ => dvd_pow_self p (by omega)
  obtain ⟨m, hm⟩ := hdvd
  rw [hm, Nat.mul_add_mod, Nat.mod_eq_of_lt hp.one_lt]

/-- A divisor of `p^m * q^n` for distinct primes `p, q` has the form `p^i * q^j`. -/
private lemma eq_pow_mul_pow_of_dvd {d p q m n : ℕ} (hp : p.Prime) (hq : q.Prime) (hpq : p ≠ q)
    (hd : d ∣ p ^ m * q ^ n) : ∃ i j : ℕ, i ≤ m ∧ j ≤ n ∧ d = p ^ i * q ^ j := by
  have hd0 : d ≠ 0 := by
    intro h; subst h
    have h0 : p ^ m * q ^ n = 0 := zero_dvd_iff.mp hd
    have hpos : 0 < p ^ m * q ^ n := mul_pos (pow_pos hp.pos m) (pow_pos hq.pos n)
    omega
  have hle : d.factorization ≤ (p ^ m * q ^ n).factorization :=
    (Nat.factorization_le_iff_dvd hd0 (mul_ne_zero (pow_ne_zero m hp.ne_zero)
      (pow_ne_zero n hq.ne_zero))).mpr hd
  have hfac_pq : (p ^ m * q ^ n).factorization =
      Finsupp.single p m + Finsupp.single q n := by
    rw [Nat.factorization_mul (pow_ne_zero m hp.ne_zero) (pow_ne_zero n hq.ne_zero),
        hp.factorization_pow, hq.factorization_pow]
  refine ⟨d.factorization p, d.factorization q, ?_, ?_, ?_⟩
  · have h := hle p
    rw [hfac_pq] at h
    simpa [Finsupp.add_apply, Finsupp.single_apply, hpq.symm] using h
  · have h := hle q
    rw [hfac_pq] at h
    simpa [Finsupp.add_apply, Finsupp.single_apply, hpq] using h
  · have hsub : d.primeFactors ⊆ {p, q} := by
      intro r hr
      have hrp : r.Prime := Nat.prime_of_mem_primeFactors hr
      have hrd : r ∣ p ^ m * q ^ n := (Nat.dvd_of_mem_primeFactors hr).trans hd
      rcases hrp.dvd_mul.mp hrd with h1 | h2
      · simp [(Nat.prime_dvd_prime_iff_eq hrp hp).mp (hrp.dvd_of_dvd_pow h1)]
      · simp [(Nat.prime_dvd_prime_iff_eq hrp hq).mp (hrp.dvd_of_dvd_pow h2)]
    have hself : d = ∏ r ∈ d.primeFactors, r ^ d.factorization r := by
      have h := (Nat.prod_factorization_pow_eq_self hd0).symm
      simpa only [Finsupp.prod, Nat.support_factorization] using h
    have hprod_eq : ∏ r ∈ d.primeFactors, r ^ d.factorization r =
        ∏ r ∈ ({p, q} : Finset ℕ), r ^ d.factorization r :=
      Finset.prod_subset hsub (fun r _ hrn => by
        have hr0 : d.factorization r = 0 :=
          Finsupp.notMem_support_iff.mp (by rwa [Nat.support_factorization])
        rw [hr0, pow_zero])
    rw [Finset.prod_pair hpq] at hprod_eq
    exact hself.trans hprod_eq

/-- Helper: `3^n = 2^m + 1` implies `n ≤ 2`. -/
private lemma three_pow_eq_two_pow_add_one {n m : ℕ} (h : 3 ^ n = 2 ^ m + 1) : n ≤ 2 := by
  by_cases hn : n ≤ 2
  · exact hn
  have hn3 : 3 ≤ n := by omega
  rcases Nat.even_or_odd n with ⟨k, hk⟩ | ⟨k, hk⟩
  · have hk2 : 2 ≤ k := by omega
    have hfac : (3 ^ k - 1) * (3 ^ k + 1) = 2 ^ m := by
      have h1 : 1 ≤ 3 ^ k := one_le_pow₀ (by norm_num)
      have hsq : 3 ^ n = 3 ^ k * 3 ^ k := by rw [hk, ← two_mul, mul_comm, pow_mul, sq]
      zify [h1]
      zify [h1] at h
      linarith
    obtain ⟨i, _, hi⟩ := (Nat.dvd_prime_pow Nat.prime_two).mp ⟨3 ^ k + 1, hfac.symm⟩
    obtain ⟨j, _, hj⟩ := (Nat.dvd_prime_pow Nat.prime_two).mp
      ⟨3 ^ k - 1, by rw [mul_comm]; exact hfac.symm⟩
    have h1 : 1 ≤ 3 ^ k := one_le_pow₀ (by norm_num)
    have hdiff : 2 ^ j = 2 ^ i + 2 := by omega
    have h9 : 9 ≤ 3 ^ k := by
      calc 9 = 3 ^ 2 := by norm_num
      _ ≤ 3 ^ k := Nat.pow_le_pow_right (by norm_num) hk2
    have hi3 : 3 ≤ i := by
      by_contra hi'
      have hi2 : i ≤ 2 := by omega
      interval_cases i <;> omega
    have hj_gt : i < j :=
      (Nat.pow_lt_pow_iff_right (by norm_num : 1 < 2)).mp (by omega : 2 ^ i < 2 ^ j)
    have h4 : 4 ∣ 2 ^ i := (show (4 : ℕ) = 2 ^ 2 by norm_num) ▸ Nat.pow_dvd_pow 2 (by omega)
    have h4' : 4 ∣ 2 ^ j := (show (4 : ℕ) = 2 ^ 2 by norm_num) ▸ Nat.pow_dvd_pow 2 (by omega)
    have : 4 ∣ 2 := (Nat.dvd_add_right h4).mp (hdiff ▸ h4')
    omega
  · have hmod : ∀ j : ℕ, 3 ^ (2 * j + 1) % 4 = 3 := by
      intro j
      induction j with
      | zero => norm_num
      | succ l ih =>
        rw [show 2 * (l + 1) + 1 = 2 * l + 1 + 2 by ring, pow_add, Nat.mul_mod, ih]
        norm_num
    have h3 : 3 ^ n % 4 = 3 := hk ▸ hmod k
    have h2 : 2 ^ m % 4 = 2 := by omega
    have hm1 : m = 1 := by
      by_contra hne
      rcases lt_or_gt_of_ne hne with hm0 | hm2
      · interval_cases m; simp at h2
      · have : 4 ∣ 2 ^ m := (show (4 : ℕ) = 2 ^ 2 by norm_num) ▸ Nat.pow_dvd_pow 2 hm2
        omega
    subst hm1
    have : 27 ≤ 3 ^ n := (show (27 : ℕ) = 3 ^ 3 by norm_num) ▸ Nat.pow_le_pow_right (by norm_num) hn3
    omega

/-- Helper: `3^x % 8` is either `1` or `3`. -/
private lemma three_pow_mod_eight (x : ℕ) : 3 ^ x % 8 = 1 ∨ 3 ^ x % 8 = 3 := by
  induction x with
  | zero => left; rfl
  | succ k ih =>
    rw [pow_succ, Nat.mul_mod]
    rcases ih with h | h <;> simp [h]

/-- Helper: `2^n = 3^x + 1` implies `n ≤ 2`. -/
private lemma two_pow_eq_three_pow_add_one {n x : ℕ} (h : 2 ^ n = 3 ^ x + 1) : n ≤ 2 := by
  by_contra hn
  have hn3 : 3 ≤ n := by omega
  have h8 : 8 ∣ 2 ^ n := (show (8 : ℕ) = 2 ^ 3 by norm_num) ▸ Nat.pow_dvd_pow 2 hn3
  have hmod := three_pow_mod_eight x
  omega

/-- Helper: `3^m + 1 = 2^r` implies `m ≤ 1`. -/
private lemma three_pow_add_one_eq_two_pow {m r : ℕ} (h : 3 ^ m + 1 = 2 ^ r) : m ≤ 1 := by
  by_contra hm
  have hm2 : 2 ≤ m := by omega
  rcases Nat.even_or_odd m with ⟨k, hk⟩ | ⟨k, hk⟩
  · have hmod : ∀ j : ℕ, 3 ^ (j + j) % 4 = 1 := by
      intro j
      induction j with
      | zero => rfl
      | succ l ih =>
        rw [show (l + 1) + (l + 1) = (l + l) + 2 by ring, pow_add, Nat.mul_mod, ih]
        norm_num
    have h1 : 3 ^ m % 4 = 1 := hk ▸ hmod k
    have h2 : 2 ^ r % 4 = 2 := by omega
    have h9 : 9 ≤ 3 ^ m := (show (9 : ℕ) = 3 ^ 2 by norm_num) ▸ Nat.pow_le_pow_right (by norm_num) hm2
    have hr2 : 2 ≤ r := by
      by_contra hr'
      have hr1 : r ≤ 1 := by omega
      interval_cases r <;> omega
    have : 4 ∣ 2 ^ r := (show (4 : ℕ) = 2 ^ 2 by norm_num) ▸ Nat.pow_dvd_pow 2 hr2
    omega
  · have hq : ∀ j : ℕ, ∃ q : ℕ, 3 ^ (2 * j + 1) + 1 = 4 * q ∧ q % 2 = 1 := by
      intro j
      induction j with
      | zero => exact ⟨1, by norm_num, by norm_num⟩
      | succ l ih =>
        obtain ⟨q, hql, hqo⟩ := ih
        refine ⟨9 * q - 2, ?_, ?_⟩
        · have : 3 ^ (2 * (l + 1) + 1) = 9 * 3 ^ (2 * l + 1) := by
            rw [show 2 * (l + 1) + 1 = 2 * l + 1 + 2 by ring, pow_add]
            norm_num; ring
          omega
        · omega
    obtain ⟨q, hqm, hqo⟩ := hq k
    rw [← hk] at hqm
    rw [hqm] at h
    have hdvd : q ∣ 2 ^ r := ⟨4, by linarith⟩
    obtain ⟨i, _, hi⟩ := (Nat.dvd_prime_pow Nat.prime_two).mp hdvd
    have hi0 : i = 0 := by
      by_contra hne
      have : 2 ∣ 2 ^ i := dvd_pow_self 2 hne
      omega
    subst hi0
    have hq1 : q = 1 := by simpa using hi
    subst hq1
    have : 27 ≤ 3 ^ m := (show (27 : ℕ) = 3 ^ 3 by norm_num) ▸ Nat.pow_le_pow_right (by norm_num) (by omega)
    omega

/-- Case `b = 1`: `v = 2^a * 3 * t^c` with `σ 1 v = 3 * v`. -/
private lemma case_b_one {a c t : ℕ} (ha : 1 ≤ a) (hc : 1 ≤ c) (ht : t.Prime) (ht5 : 5 ≤ t)
    (heq : σ 1 (2 ^ a) * σ 1 (3 ^ 1) * σ 1 (t ^ c) = 2 ^ a * 3 ^ 2 * t ^ c) :
    2 ^ a * 3 ^ 1 * t ^ c = 120 ∨ 2 ^ a * 3 ^ 1 * t ^ c = 672 := by
  have hsig3 : σ 1 (3 ^ 1) = 4 := by decide +kernel
  rw [hsig3] at heq
  have ha2 : 2 ≤ a := by
    by_contra ha'
    have ha1 : a = 1 := by omega
    subst ha1
    have hsig2 : σ 1 (2 ^ 1) = 3 := by decide +kernel
    rw [hsig2] at heq
    have htc : 2 * σ 1 (t ^ c) = 3 * t ^ c := by linarith
    have hlt := mul_sigma_prime_pow_lt (e := c) ht
    have hbound : 3 * (t - 1) * t ^ c < 2 * t * t ^ c := by
      calc 3 * (t - 1) * t ^ c = (t - 1) * (3 * t ^ c) := by ring
        _ = (t - 1) * (2 * σ 1 (t ^ c)) := by rw [← htc]
        _ = 2 * ((t - 1) * σ 1 (t ^ c)) := by ring
        _ < 2 * (t * t ^ c) := Nat.mul_lt_mul_of_pos_left hlt (by norm_num)
        _ = 2 * t * t ^ c := by ring
    have : 3 * (t - 1) < 2 * t := lt_of_mul_lt_mul_right hbound (Nat.zero_le _)
    omega
  have hpow : 2 ^ a = 4 * 2 ^ (a - 2) := by
    conv_lhs => rw [show a = (a - 2) + 2 by omega, pow_add]
    norm_num; ring
  have hred : σ 1 (2 ^ a) * σ 1 (t ^ c) = 9 * 2 ^ (a - 2) * t ^ c := by
    apply Nat.eq_of_mul_eq_mul_left (by norm_num : 0 < 4)
    calc 4 * (σ 1 (2 ^ a) * σ 1 (t ^ c)) = σ 1 (2 ^ a) * 4 * σ 1 (t ^ c) := by ring
      _ = 2 ^ a * 3 ^ 2 * t ^ c := heq
      _ = 4 * 2 ^ (a - 2) * 3 ^ 2 * t ^ c := by rw [hpow]
      _ = 4 * (9 * 2 ^ (a - 2) * t ^ c) := by ring
  have htcop : (σ 1 (t ^ c)).Coprime (t ^ c) := (sigma_prime_pow_coprime ht).pow_right c
  have hdvd_tc : t ^ c ∣ σ 1 (2 ^ a) :=
    htcop.symm.dvd_of_dvd_mul_right ⟨9 * 2 ^ (a - 2), by rw [hred]; ring⟩
  obtain ⟨k, hk⟩ := hdvd_tc
  have hk_mul : k * σ 1 (t ^ c) = 9 * 2 ^ (a - 2) := by
    rw [hk] at hred
    have hpos : 0 < t ^ c := pow_pos ht.pos c
    apply Nat.mul_left_cancel hpos
    linarith
  have hk_odd : Odd k := by
    have hodd := sigma_two_pow_odd a
    rw [hk] at hodd
    exact hodd.of_dvd_nat (dvd_mul_left k _)
  have hk_cop2 : k.Coprime (2 ^ (a - 2)) :=
    (Nat.prime_two.coprime_iff_not_dvd.mpr hk_odd.not_two_dvd_nat).symm.pow_right _
  have hk_dvd9 : k ∣ 9 := hk_cop2.dvd_of_dvd_mul_right ⟨σ 1 (t ^ c), by linarith⟩
  have hk_cases : k = 1 ∨ k = 3 ∨ k = 9 := by
    have hk_le : k ≤ 9 := Nat.le_of_dvd (by norm_num) hk_dvd9
    have hk_pos : 1 ≤ k := Nat.pos_of_dvd_of_pos hk_dvd9 (by norm_num)
    interval_cases k <;> omega
  have h2a1 : 2 ^ (a + 1) = 8 * 2 ^ (a - 2) := by
    rw [show a + 1 = (a - 2) + 3 by omega, pow_add]
    norm_num; ring
  have hs2 : k * t ^ c + 1 = 2 ^ (a + 1) := by
    have h := sigma_two_pow a
    rw [hk] at h
    linarith
  have hs_tc := mul_sigma_prime_pow (e := c) ht
  have hrel : 8 * k * σ 1 (t ^ c) = 9 * (k * t ^ c + 1) := by
    calc 8 * k * σ 1 (t ^ c) = 8 * (k * σ 1 (t ^ c)) := by ring
      _ = 8 * (9 * 2 ^ (a - 2)) := by rw [hk_mul]
      _ = 9 * (8 * 2 ^ (a - 2)) := by ring
      _ = 9 * 2 ^ (a + 1) := by rw [h2a1]
      _ = 9 * (k * t ^ c + 1) := by rw [hs2]
  have hrel' : 8 * k * ((t - 1) * σ 1 (t ^ c)) = 9 * (t - 1) * (k * t ^ c + 1) := by
    have := congrArg ((t - 1) * ·) hrel
    linarith
  have hmain : 8 * k * (t ^ (c + 1) - 1) = 9 * (t - 1) * (k * t ^ c + 1) := by
    have hs_sub : (t - 1) * σ 1 (t ^ c) = t ^ (c + 1) - 1 := by omega
    rwa [hs_sub] at hrel'
  rw [_root_.pow_succ'] at hmain
  have hpos_tc : 1 ≤ t ^ c := one_le_pow₀ ht.one_le
  have hpos_ttc : 1 ≤ t * t ^ c := Nat.mul_pos ht.pos (pow_pos ht.pos c)
  have ht_lt_of_bal : ∀ {rhs : ℕ}, 0 < rhs → (9 - t) * t ^ c = rhs → t < 9 := by
    intro rhs hr hb
    by_contra ht9
    have : 9 - t = 0 := by omega
    rw [this, zero_mul] at hb
    omega
  rcases hk_cases with rfl | rfl | rfl
  · exfalso
    have hbal_z : ((9 : ℤ) - t) * t ^ c = 9 * t - 1 := by
      zify [hpos_ttc, ht.one_le] at hmain; linarith
    have ht_lt : t < 9 := by
      by_contra ht9
      have : (9 : ℤ) - t ≤ 0 := by omega
      nlinarith
    have hbal : (9 - t) * t ^ c = 9 * t - 1 := by
      zify [ht_lt.le, (show 1 ≤ 9 * t by omega)]; exact hbal_z
    have ht_cases : t = 5 ∨ t = 7 := by
      interval_cases t <;> first
        | exact Or.inl rfl | exact Or.inr rfl | (exfalso; exact absurd ht (by decide))
    rcases ht_cases with rfl | rfl
    · have : 5 ∣ 11 := (show 5 ^ c = 11 by omega) ▸ dvd_pow_self 5 (by omega)
      omega
    · have : 7 ∣ 31 := (show 7 ^ c = 31 by omega) ▸ dvd_pow_self 7 (by omega)
      omega
  · have hbal_z : ((9 : ℤ) - t) * t ^ c = 3 * t + 5 := by
      zify [hpos_ttc, ht.one_le] at hmain; linarith
    have ht_lt : t < 9 := by
      by_contra ht9
      have : (9 : ℤ) - t ≤ 0 := by omega
      nlinarith
    have hbal : (9 - t) * t ^ c = 3 * t + 5 := by
      zify [ht_lt.le]; exact hbal_z
    have ht_cases : t = 5 ∨ t = 7 := by
      interval_cases t <;> first
        | exact Or.inl rfl | exact Or.inr rfl | (exfalso; exact absurd ht (by decide))
    rcases ht_cases with rfl | rfl
    · have hc_val : 5 ^ c = 5 := by omega
      have hc1 : c = 1 := by
        by_contra hne
        have : 25 ≤ 5 ^ c := (show (25 : ℕ) = 5 ^ 2 by norm_num) ▸
          Nat.pow_le_pow_right (by norm_num) (by omega)
        omega
      subst hc1
      have ha_val : 2 ^ (a + 1) = 16 := by omega
      have ha3 : a = 3 := by
        by_contra hne
        rcases lt_or_gt_of_ne hne with hlt | hgt
        · interval_cases a <;> norm_num at ha_val
        · have : 32 ≤ 2 ^ (a + 1) := (show (32 : ℕ) = 2 ^ 5 by norm_num) ▸
            Nat.pow_le_pow_right (by norm_num) (by omega)
          omega
      subst ha3
      left; norm_num
    · exfalso
      have : 7 ∣ 13 := (show 7 ^ c = 13 by omega) ▸ dvd_pow_self 7 (by omega)
      omega
  · have hbal_z : ((9 : ℤ) - t) * t ^ c = t + 7 := by
      zify [hpos_ttc, ht.one_le] at hmain; linarith
    have ht_lt : t < 9 := by
      by_contra ht9
      have : (9 : ℤ) - t ≤ 0 := by omega
      nlinarith
    have hbal : (9 - t) * t ^ c = t + 7 := by
      zify [ht_lt.le]; exact hbal_z
    have ht_cases : t = 5 ∨ t = 7 := by
      interval_cases t <;> first
        | exact Or.inl rfl | exact Or.inr rfl | (exfalso; exact absurd ht (by decide))
    rcases ht_cases with rfl | rfl
    · exfalso
      have : 5 ∣ 3 := (show 5 ^ c = 3 by omega) ▸ dvd_pow_self 5 (by omega)
      omega
    · have hc_val : 7 ^ c = 7 := by omega
      have hc1 : c = 1 := by
        by_contra hne
        have : 49 ≤ 7 ^ c := (show (49 : ℕ) = 7 ^ 2 by norm_num) ▸
          Nat.pow_le_pow_right (by norm_num) (by omega)
        omega
      subst hc1
      have ha_val : 2 ^ (a + 1) = 64 := by omega
      have ha5 : a = 5 := by
        by_contra hne
        rcases lt_or_gt_of_ne hne with hlt | hgt
        · interval_cases a <;> norm_num at ha_val
        · have : 128 ≤ 2 ^ (a + 1) := (show (128 : ℕ) = 2 ^ 7 by norm_num) ▸
            Nat.pow_le_pow_right (by norm_num) (by omega)
          omega
      subst ha5
      right; norm_num

/-- Helper for coprimality of `2^n - 1` and `2^n + 1`. -/
private lemma coprime_two_pow_sub_add (n : ℕ) (hn : 1 ≤ n) :
    (2 ^ n - 1).Coprime (2 ^ n + 1) := by
  apply Nat.coprime_of_dvd
  intro p hp hp1 hp2
  have h1 : 1 ≤ 2 ^ n := one_le_pow₀ (by norm_num)
  have hp_dvd2 : p ∣ 2 := by
    have hsub : (2 ^ n + 1) - (2 ^ n - 1) = 2 := by omega
    rw [← hsub]
    exact Nat.dvd_sub hp2 hp1
  have hp2_eq : p = 2 := (Nat.prime_dvd_prime_iff_eq hp Nat.prime_two).mp hp_dvd2
  subst hp2_eq
  have : 2 ∣ 2 ^ n := dvd_pow_self 2 (by omega)
  omega

/-- Subcase: `b ≥ 2` even. -/
private lemma subcase_b_even {a b c t x y w : ℕ} (ha2 : 2 ≤ a) (hb : 2 ≤ b)
    (ht : t.Prime) (ht7 : 7 ≤ t) (hbe : Even b)
    (hx : x ≤ b + 1) (hy1 : 1 ≤ y) (hw1 : 1 ≤ w)
    (h2_fac : σ 1 (2 ^ a) = 3 ^ x * t ^ y)
    (h3_fac : σ 1 (3 ^ b) = t ^ w)
    (heq : σ 1 (2 ^ a) * σ 1 (3 ^ b) * σ 1 (t ^ c) = 2 ^ a * 3 ^ (b + 1) * t ^ c) :
    False := by
  have ht_ne3 : 3 ≠ t := by omega
  have h3sub : 3 ^ (b + 1) = 3 ^ x * 3 ^ (b + 1 - x) := by
    rw [← pow_add, Nat.add_sub_cancel' hx]
  have htc_eq : σ 1 (t ^ c) * t ^ (y + w) = 2 ^ a * 3 ^ (b + 1 - x) * t ^ c := by
    rw [h2_fac, h3_fac, h3sub] at heq
    have hpos : 0 < 3 ^ x := pow_pos (by norm_num) x
    apply Nat.mul_left_cancel hpos
    calc 3 ^ x * (σ 1 (t ^ c) * t ^ (y + w))
        = 3 ^ x * t ^ y * t ^ w * σ 1 (t ^ c) := by rw [pow_add]; ring
      _ = 2 ^ a * (3 ^ x * 3 ^ (b + 1 - x)) * t ^ c := heq
      _ = 3 ^ x * (2 ^ a * 3 ^ (b + 1 - x) * t ^ c) := by ring
  have hyw_le : y + w ≤ c := by
    have ht_ne2 : 2 ≠ t := by omega
    have hcop_23 : (t ^ (y + w)).Coprime (2 ^ a * 3 ^ (b + 1 - x)) :=
      Nat.Coprime.mul_right
        (((Nat.coprime_primes ht Nat.prime_two).mpr ht_ne2.symm).pow _ _)
        (((Nat.coprime_primes ht (by decide)).mpr ht_ne3.symm).pow _ _)
    have hdvd : t ^ (y + w) ∣ t ^ c :=
      hcop_23.dvd_of_dvd_mul_left ⟨σ 1 (t ^ c), by
        calc 2 ^ a * 3 ^ (b + 1 - x) * t ^ c = σ 1 (t ^ c) * t ^ (y + w) := htc_eq.symm
          _ = t ^ (y + w) * σ 1 (t ^ c) := mul_comm _ _⟩
    exact (Nat.pow_dvd_pow_iff_le_right ht.one_lt).mp hdvd
  have htsub : t ^ c = t ^ (y + w) * t ^ (c - (y + w)) := by
    rw [← pow_add, Nat.add_sub_cancel' hyw_le]
  have hsig_tc_eq : σ 1 (t ^ c) = 2 ^ a * 3 ^ (b + 1 - x) * t ^ (c - (y + w)) := by
    have hpos : 0 < t ^ (y + w) := pow_pos ht.pos (y + w)
    apply Nat.mul_right_cancel hpos
    calc σ 1 (t ^ c) * t ^ (y + w) = 2 ^ a * 3 ^ (b + 1 - x) * t ^ c := htc_eq
      _ = 2 ^ a * 3 ^ (b + 1 - x) * (t ^ (y + w) * t ^ (c - (y + w))) := by rw [htsub]
      _ = 2 ^ a * 3 ^ (b + 1 - x) * t ^ (c - (y + w)) * t ^ (y + w) := by ring
  have hc_eq : c = y + w := by
    by_contra hne
    have htd : t ∣ σ 1 (t ^ c) := by
      rw [hsig_tc_eq]
      exact dvd_mul_of_dvd_right (dvd_pow_self t (by omega)) _
    exact (ht.coprime_iff_not_dvd.mp (sigma_prime_pow_coprime ht).symm) htd
  have hsig_tc : σ 1 (t ^ c) = 2 ^ a * 3 ^ (b + 1 - x) := by
    rw [hsig_tc_eq, hc_eq, Nat.sub_self, pow_zero, mul_one]
  -- Mod t: 2 * 3^x ≡ 1 (mod t)
  have h2_mod : 2 ^ (a + 1) % t = 1 := by
    have hs := sigma_two_pow a
    rw [h2_fac] at hs
    obtain ⟨q, hq⟩ := dvd_pow_self t (show y ≠ 0 by omega)
    rw [hq] at hs
    have hmul : 2 ^ (a + 1) = t * (3 ^ x * q) + 1 := by linarith
    rw [hmul, Nat.mul_add_mod, Nat.mod_eq_of_lt ht.one_lt]
  have h3_mod : 3 ^ (b + 1) % t = 1 := by
    have hs := sigma_three_pow b
    rw [h3_fac] at hs
    obtain ⟨q, hq⟩ := dvd_pow_self t (show w ≠ 0 by omega)
    rw [hq] at hs
    have hmul : 3 ^ (b + 1) = t * (2 * q) + 1 := by linarith
    rw [hmul, Nat.mul_add_mod, Nat.mod_eq_of_lt ht.one_lt]
  have htc_mod : (2 ^ a * 3 ^ (b + 1 - x)) % t = 1 := by
    rw [← hsig_tc]; exact sigma_prime_pow_mod_one ht
  have h23x_mod : (2 * 3 ^ x) % t = 1 := by
    have hprod_mod : (2 * 3 ^ x * (2 ^ a * 3 ^ (b + 1 - x))) % t = (2 * 3 ^ x) % t := by
      rw [Nat.mul_mod, htc_mod, mul_one, Nat.mod_mod]
    have hrearr : 2 * 3 ^ x * (2 ^ a * 3 ^ (b + 1 - x)) = 2 ^ (a + 1) * 3 ^ (b + 1) := by
      calc 2 * 3 ^ x * (2 ^ a * 3 ^ (b + 1 - x))
          = (2 * 2 ^ a) * (3 ^ x * 3 ^ (b + 1 - x)) := by ring
        _ = 2 ^ (a + 1) * 3 ^ (b + 1) := by rw [← _root_.pow_succ' 2 a, ← h3sub]
    rw [hrearr, Nat.mul_mod, h2_mod, h3_mod, mul_one, Nat.mod_eq_of_lt ht.one_lt] at hprod_mod
    exact hprod_mod.symm
  have hx1 : 1 ≤ x := by
    by_contra hx0
    have hxz : x = 0 := by omega
    subst hxz
    simp only [pow_zero, mul_one] at h23x_mod
    rw [Nat.mod_eq_of_lt (by omega : 2 < t)] at h23x_mod
    omega
  -- 3 ∣ 2^(a+1) - 1, so a + 1 is even
  have h3_dvd : 3 ∣ 2 ^ (a + 1) - 1 := by
    have hs := sigma_two_pow a
    rw [show 2 ^ (a + 1) - 1 = σ 1 (2 ^ a) by omega, h2_fac]
    exact dvd_mul_of_dvd_left (dvd_pow_self 3 (by omega)) _
  have ha_even : Even (a + 1) := by
    by_contra hnot
    obtain ⟨j, hj⟩ := Nat.not_even_iff_odd.mp hnot
    have hmod : ∀ l : ℕ, 2 ^ (2 * l + 1) % 3 = 2 := by
      intro l
      induction l with
      | zero => norm_num
      | succ s ih =>
        rw [show 2 * (s + 1) + 1 = 2 * s + 1 + 2 by ring, pow_add, Nat.mul_mod, ih]
        norm_num
    have h2 : 2 ^ (a + 1) % 3 = 2 := hj ▸ hmod j
    have hge : 1 ≤ 2 ^ (a + 1) := one_le_pow₀ (by norm_num)
    omega
  obtain ⟨n, hn⟩ := ha_even
  have hn2 : 2 ≤ n := by omega
  have h1n : 1 ≤ 2 ^ n := one_le_pow₀ (by norm_num)
  have hfac : (2 ^ n - 1) * (2 ^ n + 1) = 3 ^ x * t ^ y := by
    have hsq : 2 ^ (a + 1) = 2 ^ n * 2 ^ n := by rw [hn, ← two_mul, mul_comm, pow_mul, sq]
    have hs := sigma_two_pow a
    rw [h2_fac] at hs
    zify [h1n]
    zify at hs hsq
    linarith
  have hcop_pm := coprime_two_pow_sub_add n (by omega)
  have h3_or : 3 ∣ 2 ^ n - 1 ∨ 3 ∣ 2 ^ n + 1 :=
    (by decide : Nat.Prime 3).dvd_mul.mp (hfac ▸ dvd_mul_of_dvd_left (dvd_pow_self 3 (by omega)) _)
  have ht_or : t ∣ 2 ^ n - 1 ∨ t ∣ 2 ^ n + 1 :=
    ht.dvd_mul.mp (hfac ▸ dvd_mul_of_dvd_right (dvd_pow_self t (by omega)) _)
  have hpos_xy : 0 < 3 ^ x * t ^ y := mul_pos (pow_pos (by norm_num) x) (pow_pos ht.pos y)
  have h4n : 4 ≤ 2 ^ n := (show (4 : ℕ) = 2 ^ 2 by norm_num) ▸ Nat.pow_le_pow_right (by norm_num) hn2
  rcases h3_or with h3m | h3p
  · have h3_not_p : ¬ 3 ∣ 2 ^ n + 1 := fun h => by
      have : 3 ∣ Nat.gcd (2 ^ n - 1) (2 ^ n + 1) := Nat.dvd_gcd h3m h
      rw [hcop_pm.gcd_eq_one] at this; omega
    have h3x_dvd : 3 ^ x ∣ 2 ^ n - 1 :=
      (((by decide : Nat.Prime 3).coprime_iff_not_dvd.mpr h3_not_p).pow_left x).dvd_of_dvd_mul_right
        ⟨t ^ y, hfac⟩
    rcases ht_or with htm | htp
    · have ht_not_p : ¬ t ∣ 2 ^ n + 1 := fun h => by
        have : t ∣ Nat.gcd (2 ^ n - 1) (2 ^ n + 1) := Nat.dvd_gcd htm h
        rw [hcop_pm.gcd_eq_one] at this; exact ht.not_dvd_one this
      have hty_dvd : t ^ y ∣ 2 ^ n - 1 :=
        ((ht.coprime_iff_not_dvd.mpr ht_not_p).pow_left y).dvd_of_dvd_mul_right
          ⟨3 ^ x, by rw [hfac, mul_comm]⟩
      have hfull : 3 ^ x * t ^ y ∣ 2 ^ n - 1 :=
        (((Nat.coprime_primes (by decide) ht).mpr ht_ne3).pow x y).mul_dvd_of_dvd_of_dvd h3x_dvd hty_dvd
      have hle := Nat.le_of_dvd (by omega) hfull
      have : (2 ^ n - 1) * (2 ^ n + 1) ≤ 2 ^ n - 1 := hfac.symm ▸ hle
      nlinarith
    · have ht_not_m : ¬ t ∣ 2 ^ n - 1 := fun h => by
        have : t ∣ Nat.gcd (2 ^ n - 1) (2 ^ n + 1) := Nat.dvd_gcd h htp
        rw [hcop_pm.gcd_eq_one] at this; exact ht.not_dvd_one this
      have hty_dvd : t ^ y ∣ 2 ^ n + 1 :=
        ((ht.coprime_iff_not_dvd.mpr ht_not_m).pow_left y).dvd_of_dvd_mul_left
          ⟨3 ^ x, by rw [hfac, mul_comm]⟩
      obtain ⟨q1, hq1⟩ := h3x_dvd
      obtain ⟨q2, hq2⟩ := hty_dvd
      have hq12 : q1 * q2 = 1 := by
        apply Nat.mul_left_cancel hpos_xy
        calc 3 ^ x * t ^ y * (q1 * q2) = (3 ^ x * q1) * (t ^ y * q2) := by ring
          _ = (2 ^ n - 1) * (2 ^ n + 1) := by rw [← hq1, ← hq2]
          _ = 3 ^ x * t ^ y * 1 := by rw [hfac, mul_one]
      have hq1_eq : q1 = 1 := Nat.eq_one_of_mul_eq_one_right hq12
      have hq2_eq : q2 = 1 := Nat.eq_one_of_mul_eq_one_left hq12
      rw [hq1_eq, mul_one] at hq1
      rw [hq2_eq, mul_one] at hq2
      have hn_le : n ≤ 2 := two_pow_eq_three_pow_add_one (x := x) (by omega)
      have hn_eq : n = 2 := by omega
      subst hn_eq
      have : t ∣ 5 := (show t ^ y = 5 by omega) ▸ dvd_pow_self t (by omega)
      have := Nat.le_of_dvd (by norm_num) this
      omega
  · have h3_not_m : ¬ 3 ∣ 2 ^ n - 1 := fun h => by
      have : 3 ∣ Nat.gcd (2 ^ n - 1) (2 ^ n + 1) := Nat.dvd_gcd h h3p
      rw [hcop_pm.gcd_eq_one] at this; omega
    have h3x_dvd : 3 ^ x ∣ 2 ^ n + 1 :=
      (((by decide : Nat.Prime 3).coprime_iff_not_dvd.mpr h3_not_m).pow_left x).dvd_of_dvd_mul_left
        ⟨t ^ y, by rw [← hfac]⟩
    rcases ht_or with htm | htp
    · have ht_not_p : ¬ t ∣ 2 ^ n + 1 := fun h => by
        have : t ∣ Nat.gcd (2 ^ n - 1) (2 ^ n + 1) := Nat.dvd_gcd htm h
        rw [hcop_pm.gcd_eq_one] at this; exact ht.not_dvd_one this
      have hty_dvd : t ^ y ∣ 2 ^ n - 1 :=
        ((ht.coprime_iff_not_dvd.mpr ht_not_p).pow_left y).dvd_of_dvd_mul_right
          ⟨3 ^ x, by rw [hfac, mul_comm]⟩
      obtain ⟨q1, hq1⟩ := h3x_dvd
      obtain ⟨q2, hq2⟩ := hty_dvd
      have hq12 : q1 * q2 = 1 := by
        apply Nat.mul_left_cancel hpos_xy
        calc 3 ^ x * t ^ y * (q1 * q2) = (t ^ y * q2) * (3 ^ x * q1) := by ring
          _ = (2 ^ n - 1) * (2 ^ n + 1) := by rw [← hq1, ← hq2]
          _ = 3 ^ x * t ^ y * 1 := by rw [hfac, mul_one]
      have hq1_eq : q1 = 1 := Nat.eq_one_of_mul_eq_one_right hq12
      have hq2_eq : q2 = 1 := Nat.eq_one_of_mul_eq_one_left hq12
      rw [hq1_eq, mul_one] at hq1
      rw [hq2_eq, mul_one] at hq2
      have hx_le : x ≤ 2 := three_pow_eq_two_pow_add_one hq1.symm
      have hx_eq : x = 2 := by interval_cases x <;> omega
      subst hx_eq
      have hn_eq : n = 3 := by
        have h8 : 2 ^ n = 8 := by omega
        by_contra hne
        rcases lt_or_gt_of_ne hne with hlt | hgt
        · interval_cases n <;> norm_num at h8
        · have : 16 ≤ 2 ^ n := (show (16 : ℕ) = 2 ^ 4 by norm_num) ▸
            Nat.pow_le_pow_right (by norm_num) hgt
          omega
      subst hn_eq
      have ht_eq : t = 7 := by
        have hd : t ∣ 7 := (show t ^ y = 7 by omega) ▸ dvd_pow_self t (by omega)
        exact (Nat.prime_dvd_prime_iff_eq ht (by decide)).mp hd
      subst ht_eq
      obtain ⟨j, hj⟩ := hbe
      have hmod7 : ∀ e : ℕ, 3 ^ (2 * e + 1) % 7 = 3 ∨
          3 ^ (2 * e + 1) % 7 = 5 ∨ 3 ^ (2 * e + 1) % 7 = 6 := by
        intro e
        induction e with
        | zero => left; norm_num
        | succ l ih =>
          rw [show 2 * (l + 1) + 1 = 2 * l + 1 + 2 by ring, pow_add, Nat.mul_mod]
          rcases ih with h | h | h <;> simp [h]
      have hbad := hmod7 j
      rw [show 2 * j + 1 = b + 1 by omega] at hbad
      omega
    · have ht_not_m : ¬ t ∣ 2 ^ n - 1 := fun h => by
        have : t ∣ Nat.gcd (2 ^ n - 1) (2 ^ n + 1) := Nat.dvd_gcd h htp
        rw [hcop_pm.gcd_eq_one] at this; exact ht.not_dvd_one this
      have hty_dvd : t ^ y ∣ 2 ^ n + 1 :=
        ((ht.coprime_iff_not_dvd.mpr ht_not_m).pow_left y).dvd_of_dvd_mul_left
          ⟨3 ^ x, by rw [hfac, mul_comm]⟩
      have hfull : 3 ^ x * t ^ y ∣ 2 ^ n + 1 :=
        (((Nat.coprime_primes (by decide) ht).mpr ht_ne3).pow x y).mul_dvd_of_dvd_of_dvd h3x_dvd hty_dvd
      have hle := Nat.le_of_dvd (by positivity) hfull
      have hle' : (2 ^ n - 1) * (2 ^ n + 1) ≤ 2 ^ n + 1 := hfac.symm ▸ hle
      have hge2 : 2 ≤ 2 ^ n - 1 := by omega
      nlinarith

/-- Subcase: `b ≥ 3` odd. -/
private lemma subcase_b_odd {b t u w : ℕ} (hb : 2 ≤ b) (ht : t.Prime) (ht7 : 7 ≤ t)
    (hbo : Odd b) (hw1 : 1 ≤ w) (h3_fac : σ 1 (3 ^ b) = 2 ^ u * t ^ w) : False := by
  obtain ⟨k, hk⟩ := hbo
  let m := k + 1
  have hm2 : 2 ≤ m := by omega
  have hbp1 : b + 1 = 2 * m := by omega
  have h1 : 1 ≤ 3 ^ m := one_le_pow₀ (by norm_num)
  have hfac : (3 ^ m - 1) * (3 ^ m + 1) = 2 ^ (u + 1) * t ^ w := by
    have hsq : 3 ^ (b + 1) = 3 ^ m * 3 ^ m := by rw [hbp1, mul_comm, pow_mul, sq]
    have hs := sigma_three_pow b
    rw [h3_fac] at hs
    rw [_root_.pow_succ' 2 u]
    zify [h1]
    zify at hs hsq
    linarith
  have ht_or : t ∣ 3 ^ m - 1 ∨ t ∣ 3 ^ m + 1 :=
    ht.dvd_mul.mp (hfac ▸ dvd_mul_of_dvd_right (dvd_pow_self t (by omega)) _)
  have hpos_tw : 0 < t ^ w := pow_pos ht.pos w
  rcases ht_or with htm | htp
  · have ht_not_p : ¬ t ∣ 3 ^ m + 1 := fun h => by
      have : t ∣ 2 := by
        rw [show 2 = (3 ^ m + 1) - (3 ^ m - 1) by omega]
        exact Nat.dvd_sub h htm
      have := Nat.le_of_dvd (by norm_num) this
      omega
    have hty_dvd : t ^ w ∣ 3 ^ m - 1 :=
      ((ht.coprime_iff_not_dvd.mpr ht_not_p).pow_left w).dvd_of_dvd_mul_right
        ⟨2 ^ (u + 1), by rw [hfac, mul_comm]⟩
    obtain ⟨q, hq⟩ := hty_dvd
    have hdvd_p : 3 ^ m + 1 ∣ 2 ^ (u + 1) := by
      refine ⟨q, ?_⟩
      apply Nat.mul_left_cancel hpos_tw
      calc t ^ w * 2 ^ (u + 1) = 2 ^ (u + 1) * t ^ w := by ring
        _ = (3 ^ m - 1) * (3 ^ m + 1) := hfac.symm
        _ = t ^ w * ((3 ^ m + 1) * q) := by rw [hq]; ring
    obtain ⟨r, _, hr⟩ := (Nat.dvd_prime_pow Nat.prime_two).mp hdvd_p
    have := three_pow_add_one_eq_two_pow hr
    omega
  · have ht_not_m : ¬ t ∣ 3 ^ m - 1 := fun h => by
      have : t ∣ 2 := by
        rw [show 2 = (3 ^ m + 1) - (3 ^ m - 1) by omega]
        exact Nat.dvd_sub htp h
      have := Nat.le_of_dvd (by norm_num) this
      omega
    have hty_dvd : t ^ w ∣ 3 ^ m + 1 :=
      ((ht.coprime_iff_not_dvd.mpr ht_not_m).pow_left w).dvd_of_dvd_mul_left
        ⟨2 ^ (u + 1), by rw [hfac, mul_comm]⟩
    obtain ⟨q, hq⟩ := hty_dvd
    have hdvd_m : 3 ^ m - 1 ∣ 2 ^ (u + 1) := by
      refine ⟨q, ?_⟩
      apply Nat.mul_left_cancel hpos_tw
      calc t ^ w * 2 ^ (u + 1) = 2 ^ (u + 1) * t ^ w := by ring
        _ = (3 ^ m - 1) * (3 ^ m + 1) := hfac.symm
        _ = t ^ w * ((3 ^ m - 1) * q) := by rw [hq]; ring
    obtain ⟨r, _, hr⟩ := (Nat.dvd_prime_pow Nat.prime_two).mp hdvd_m
    have hm_le : m ≤ 2 := three_pow_eq_two_pow_add_one (m := r) (by omega)
    have hb_eq : b = 3 := by omega
    subst hb_eq
    have hsig40 : σ 1 (3 ^ 3) = 40 := by decide +kernel
    rw [hsig40] at h3_fac
    have ht_dvd40 : t ∣ 40 := h3_fac ▸ dvd_mul_of_dvd_right (dvd_pow_self t (by omega)) _
    have hcop8 : t.Coprime 8 :=
      (ht.coprime_iff_not_dvd.mpr (fun h : t ∣ 2 => by
        have := Nat.le_of_dvd (by norm_num) h; omega)).pow_right 3
    have h5 : t ∣ 5 := hcop8.dvd_of_dvd_mul_left (by norm_num; exact ht_dvd40)
    have := Nat.le_of_dvd (by norm_num) h5
    omega

/-- Case `b ≥ 2` is impossible. -/
private lemma case_b_ge_two {a b c t : ℕ} (ha : 1 ≤ a) (hb : 2 ≤ b) (hc : 1 ≤ c)
    (ht : t.Prime) (ht5 : 5 ≤ t)
    (heq : σ 1 (2 ^ a) * σ 1 (3 ^ b) * σ 1 (t ^ c) = 2 ^ a * 3 ^ (b + 1) * t ^ c) :
    False := by
  have ha2 : 2 ≤ a := by
    by_contra ha'
    have ha1 : a = 1 := by omega
    subst ha1
    have hsig2 : σ 1 (2 ^ 1) = 3 := by decide +kernel
    rw [hsig2] at heq
    have hred : σ 1 (3 ^ b) * σ 1 (t ^ c) = 2 * 3 ^ b * t ^ c := by
      rw [pow_succ 3 b] at heq; linarith
    have h3 : 2 * σ 1 (3 ^ b) < 3 * 3 ^ b := by
      simpa using mul_sigma_prime_pow_lt (p := 3) (e := b) (by decide)
    have ht' := mul_sigma_prime_pow_lt (p := t) (e := c) ht
    have hmul : 2 * (t - 1) * (σ 1 (3 ^ b) * σ 1 (t ^ c)) < 3 * t * (3 ^ b * t ^ c) := by
      calc 2 * (t - 1) * (σ 1 (3 ^ b) * σ 1 (t ^ c))
          = (2 * σ 1 (3 ^ b)) * ((t - 1) * σ 1 (t ^ c)) := by ring
        _ < (3 * 3 ^ b) * (t * t ^ c) := Nat.mul_lt_mul_of_lt_of_lt h3 ht'
        _ = 3 * t * (3 ^ b * t ^ c) := by ring
    rw [hred] at hmul
    have hpos : 0 < 3 ^ b * t ^ c := mul_pos (pow_pos (by norm_num) b) (pow_pos ht.pos c)
    have hcancel : 4 * (t - 1) < 3 * t := by nlinarith
    omega
  have ht7 : 7 ≤ t := by
    by_contra ht'
    have ht_eq : t = 5 := by
      interval_cases t <;> first | rfl | (exfalso; exact absurd ht (by decide))
    subst ht_eq
    have h2 : 7 * 2 ^ a ≤ 4 * σ 1 (2 ^ a) := by
      have hs := sigma_two_pow a
      have hge : 4 ≤ 2 ^ a := (show (4 : ℕ) = 2 ^ 2 by norm_num) ▸
        Nat.pow_le_pow_right (by norm_num) ha2
      omega
    have h3 : 13 * 3 ^ b ≤ 9 * σ 1 (3 ^ b) := by
      have hs := sigma_three_pow b
      have hge : 9 ≤ 3 ^ b := (show (9 : ℕ) = 3 ^ 2 by norm_num) ▸
        Nat.pow_le_pow_right (by norm_num) hb
      omega
    have h5 : 6 * 5 ^ c ≤ 5 * σ 1 (5 ^ c) := by
      simpa using sigma_prime_pow_ge (p := 5) (e := c) (by decide) hc
    have hprod : 7 * 13 * 6 * (2 ^ a * 3 ^ b * 5 ^ c) ≤
        4 * 9 * 5 * (σ 1 (2 ^ a) * σ 1 (3 ^ b) * σ 1 (5 ^ c)) := by
      calc 7 * 13 * 6 * (2 ^ a * 3 ^ b * 5 ^ c)
          = (7 * 2 ^ a) * (13 * 3 ^ b) * (6 * 5 ^ c) := by ring
        _ ≤ (4 * σ 1 (2 ^ a)) * (9 * σ 1 (3 ^ b)) * (5 * σ 1 (5 ^ c)) :=
            Nat.mul_le_mul (Nat.mul_le_mul h2 h3) h5
        _ = 4 * 9 * 5 * (σ 1 (2 ^ a) * σ 1 (3 ^ b) * σ 1 (5 ^ c)) := by ring
    rw [heq, pow_succ 3 b] at hprod
    have hpos : 0 < 2 ^ a * 3 ^ b * 5 ^ c := by positivity
    nlinarith
  have hdvd2 : σ 1 (2 ^ a) ∣ 3 ^ (b + 1) * t ^ c := by
    have hcop : (σ 1 (2 ^ a)).Coprime (2 ^ a) := (sigma_prime_pow_coprime Nat.prime_two).pow_right a
    exact hcop.dvd_of_dvd_mul_left ⟨σ 1 (3 ^ b) * σ 1 (t ^ c), by linarith⟩
  have hdvd3 : σ 1 (3 ^ b) ∣ 2 ^ a * t ^ c := by
    have hcop : (σ 1 (3 ^ b)).Coprime (3 ^ (b + 1)) :=
      (sigma_prime_pow_coprime (by decide : Nat.Prime 3)).pow_right (b + 1)
    exact hcop.dvd_of_dvd_mul_left ⟨σ 1 (2 ^ a) * σ 1 (t ^ c), by linarith⟩
  obtain ⟨x, y, hx, _, h2_fac⟩ := eq_pow_mul_pow_of_dvd (by decide) ht (by omega) hdvd2
  obtain ⟨u, w, _, _, h3_fac⟩ := eq_pow_mul_pow_of_dvd Nat.prime_two ht (by omega) hdvd3
  have hy1 : 1 ≤ y := by
    by_contra hy0
    have hyz : y = 0 := by omega
    subst hyz
    rw [pow_zero, mul_one] at h2_fac
    have hs := sigma_two_pow a
    rw [h2_fac] at hs
    have := two_pow_eq_three_pow_add_one hs.symm
    omega
  have hw1 : 1 ≤ w := by
    by_contra hw0
    have hwz : w = 0 := by omega
    subst hwz
    rw [pow_zero, mul_one] at h3_fac
    have hs := sigma_three_pow b
    rw [h3_fac, ← _root_.pow_succ' 2 u] at hs
    have := three_pow_eq_two_pow_add_one hs.symm
    omega
  rcases Nat.even_or_odd b with hbe | hbo
  · have hodd3 : Odd (σ 1 (3 ^ b)) := sigma_three_pow_odd_of_even hbe
    have hu0 : u = 0 := by
      by_contra hne
      have : 2 ∣ σ 1 (3 ^ b) := by
        rw [h3_fac]; exact dvd_mul_of_dvd_left (dvd_pow_self 2 hne) _
      exact hodd3.not_two_dvd_nat this
    subst hu0
    rw [pow_zero, one_mul] at h3_fac
    exact subcase_b_even ha2 hb ht ht7 hbe hx hy1 hw1 h2_fac h3_fac heq
  · exact subcase_b_odd hb ht ht7 hbo hw1 h3_fac

/-- Helper: extract 3 strictly ordered elements from a `Finset ℕ` of card 3. -/
private lemma card_three_ordered {S : Finset ℕ} (hcard : S.card = 3) :
    ∃ p q t : ℕ, p < q ∧ q < t ∧ S = {p, q, t} := by
  obtain ⟨a, b, c, hab, hac, hbc, rfl⟩ := Finset.card_eq_three.mp hcard
  rcases lt_or_gt_of_ne hab with h1 | h1 <;>
  rcases lt_or_gt_of_ne hbc with h2 | h2 <;>
  rcases lt_or_gt_of_ne hac with h3 | h3
  · exact ⟨a, b, c, h1, h2, rfl⟩
  · omega
  · exact ⟨a, c, b, h3, h2, by ext x; simp; tauto⟩
  · exact ⟨c, a, b, h3, h1, by ext x; simp; tauto⟩
  · exact ⟨b, a, c, h1, h3, by ext x; simp; tauto⟩
  · exact ⟨b, c, a, h2, h3, by ext x; simp; tauto⟩
  · omega
  · exact ⟨c, b, a, h2, h1, by ext x; simp; tauto⟩

theorem carmichael :
    ∀ v r : ℕ, 2 ≤ v → 3 ≤ r → v.primeFactors.card ≤ 3 →
      σ 1 v = r*v → r = 3 ∧ (v = 120 ∨ v = 672) := by
  intro v r hv hr hcard hsig
  have hcard_pos : 0 < v.primeFactors.card :=
    Finset.card_pos.mpr (Nat.nonempty_primeFactors.mpr (by omega))
  -- Helper: factorization of v for prime factor decomposition
  have hpos_v : 0 < v := by omega
  have hv_ne0 : v ≠ 0 := by omega
  -- Case split on v.primeFactors.card ∈ {1, 2, 3}
  have h123 : v.primeFactors.card = 1 ∨ v.primeFactors.card = 2 ∨ v.primeFactors.card = 3 := by
    omega
  rcases h123 with hc1 | hc2 | hc3
  · exfalso
    obtain ⟨p, hp⟩ := Finset.card_eq_one.mp hc1
    have hmem_p : p ∈ v.primeFactors := hp ▸ Finset.mem_singleton_self p
    have hpp : p.Prime := Nat.prime_of_mem_primeFactors hmem_p
    have hv_eq : v = p ^ v.factorization p := by
      conv_lhs => rw [← Nat.prod_factorization_pow_eq_self hv_ne0]
      simp only [Finsupp.prod, Nat.support_factorization, hp, Finset.prod_singleton]
    have hlt := mul_sigma_prime_pow_lt (e := v.factorization p) hpp
    rw [← hv_eq, hsig] at hlt
    have hp2 : 2 ≤ p := hpp.two_le
    have h1 : r * (p - 1) < p := by nlinarith
    have h2 : 3 * (p - 1) ≤ r * (p - 1) := Nat.mul_le_mul_right _ hr
    omega
  · exfalso
    obtain ⟨p, q, hpq, hpqs⟩ := Finset.card_eq_two.mp hc2
    have hmem_p : p ∈ v.primeFactors := by rw [hpqs]; simp
    have hmem_q : q ∈ v.primeFactors := by rw [hpqs]; simp
    have hpp : p.Prime := Nat.prime_of_mem_primeFactors hmem_p
    have hqp : q.Prime := Nat.prime_of_mem_primeFactors hmem_q
    have hv_eq : v = p ^ v.factorization p * q ^ v.factorization q := by
      conv_lhs => rw [← Nat.prod_factorization_pow_eq_self hv_ne0]
      simp only [Finsupp.prod, Nat.support_factorization, hpqs, Finset.prod_pair hpq]
    have hcop : (p ^ v.factorization p).Coprime (q ^ v.factorization q) :=
      ((Nat.coprime_primes hpp hqp).mpr hpq).pow _ _
    have hsig_m : ArithmeticFunction.sigma 1 v =
        ArithmeticFunction.sigma 1 (p ^ v.factorization p) *
        ArithmeticFunction.sigma 1 (q ^ v.factorization q) := by
      conv_lhs => rw [hv_eq]
      rw [ArithmeticFunction.isMultiplicative_sigma.map_mul_of_coprime hcop]
    have h1 := mul_sigma_prime_pow_lt (e := v.factorization p) hpp
    have h2 := mul_sigma_prime_pow_lt (e := v.factorization q) hqp
    have hprod : (p - 1) * (q - 1) * ArithmeticFunction.sigma 1 v < p * q * v := by
      calc (p - 1) * (q - 1) * ArithmeticFunction.sigma 1 v
          = ((p - 1) * ArithmeticFunction.sigma 1 (p ^ v.factorization p)) *
            ((q - 1) * ArithmeticFunction.sigma 1 (q ^ v.factorization q)) := by
              rw [hsig_m]; ring
        _ < (p * p ^ v.factorization p) * (q * q ^ v.factorization q) :=
              Nat.mul_lt_mul_of_lt_of_lt h1 h2
        _ = p * q * (p ^ v.factorization p * q ^ v.factorization q) := by ring
        _ = p * q * v := by rw [← hv_eq]
    rw [hsig] at hprod
    have hcancel : r * (p - 1) * (q - 1) < p * q := by nlinarith
    have hp2 : 2 ≤ p := hpp.two_le
    have hq2 : 2 ≤ q := hqp.two_le
    rcases lt_or_gt_of_ne hpq with hlt | hgt
    · have hp' : p ≤ 2 * (p - 1) := by omega
      have hq' : 2 * q ≤ 3 * (q - 1) := by omega
      have hmul' : 2 * (p * q) ≤ 6 * ((p - 1) * (q - 1)) := by
        calc 2 * (p * q) = p * (2 * q) := by ring
          _ ≤ (2 * (p - 1)) * (3 * (q - 1)) := Nat.mul_le_mul hp' hq'
          _ = 6 * ((p - 1) * (q - 1)) := by ring
      have h3le : 3 * ((p - 1) * (q - 1)) ≤ r * (p - 1) * (q - 1) := by
        have := Nat.mul_le_mul_right ((p - 1) * (q - 1)) hr
        linarith
      linarith
    · have hq' : q ≤ 2 * (q - 1) := by omega
      have hp' : 2 * p ≤ 3 * (p - 1) := by omega
      have hmul' : 2 * (p * q) ≤ 6 * ((p - 1) * (q - 1)) := by
        calc 2 * (p * q) = (2 * p) * q := by ring
          _ ≤ (3 * (p - 1)) * (2 * (q - 1)) := Nat.mul_le_mul hp' hq'
          _ = 6 * ((p - 1) * (q - 1)) := by ring
      have h3le : 3 * ((p - 1) * (q - 1)) ≤ r * (p - 1) * (q - 1) := by
        have := Nat.mul_le_mul_right ((p - 1) * (q - 1)) hr
        linarith
      linarith
  · obtain ⟨p, q, t, hpq, hqt, hS⟩ := card_three_ordered hc3
    have hpt : p < t := lt_trans hpq hqt
    have hmem_p : p ∈ v.primeFactors := by rw [hS]; simp
    have hmem_q : q ∈ v.primeFactors := by rw [hS]; simp
    have hmem_t : t ∈ v.primeFactors := by rw [hS]; simp
    have hpp : p.Prime := Nat.prime_of_mem_primeFactors hmem_p
    have hqp : q.Prime := Nat.prime_of_mem_primeFactors hmem_q
    have htp : t.Prime := Nat.prime_of_mem_primeFactors hmem_t
    set a := v.factorization p
    set b := v.factorization q
    set c := v.factorization t
    have hv_eq : v = p ^ a * q ^ b * t ^ c := by
      conv_lhs => rw [← Nat.prod_factorization_pow_eq_self hv_ne0]
      simp only [Finsupp.prod, Nat.support_factorization, hS,
        Finset.prod_insert (show p ∉ ({q, t} : Finset ℕ) by simp [hpq.ne, hpt.ne]),
        Finset.prod_pair hqt.ne]
      ring
    have hcop_pq : (p ^ a).Coprime (q ^ b) :=
      ((Nat.coprime_primes hpp hqp).mpr hpq.ne).pow a b
    have hcop_pqt : (p ^ a * q ^ b).Coprime (t ^ c) :=
      Nat.Coprime.mul_left
        (((Nat.coprime_primes hpp htp).mpr hpt.ne).pow a c)
        (((Nat.coprime_primes hqp htp).mpr hqt.ne).pow b c)
    have hsig_m : ArithmeticFunction.sigma 1 v =
        ArithmeticFunction.sigma 1 (p ^ a) *
        ArithmeticFunction.sigma 1 (q ^ b) *
        ArithmeticFunction.sigma 1 (t ^ c) := by
      rw [hv_eq, ArithmeticFunction.isMultiplicative_sigma.map_mul_of_coprime hcop_pqt,
          ArithmeticFunction.isMultiplicative_sigma.map_mul_of_coprime hcop_pq]
    have h1 := mul_sigma_prime_pow_lt (e := a) hpp
    have h2 := mul_sigma_prime_pow_lt (e := b) hqp
    have h3 := mul_sigma_prime_pow_lt (e := c) htp
    have hprod : (p - 1) * (q - 1) * (t - 1) * ArithmeticFunction.sigma 1 v < p * q * t * v := by
      calc (p - 1) * (q - 1) * (t - 1) * ArithmeticFunction.sigma 1 v
          = ((p - 1) * ArithmeticFunction.sigma 1 (p ^ a)) *
            ((q - 1) * ArithmeticFunction.sigma 1 (q ^ b)) *
            ((t - 1) * ArithmeticFunction.sigma 1 (t ^ c)) := by
              rw [hsig_m]; ring
        _ < (p * p ^ a) * (q * q ^ b) * (t * t ^ c) :=
              Nat.mul_lt_mul_of_lt_of_lt (Nat.mul_lt_mul_of_lt_of_lt h1 h2) h3
        _ = p * q * t * v := by rw [hv_eq]; ring
    rw [hsig] at hprod
    have hbound : r * (p - 1) * (q - 1) * (t - 1) < p * q * t := by nlinarith
    have hp2 : p = 2 := by
      by_contra hne
      have hp3 : 3 ≤ p := by have := hpp.two_le; omega
      have hq5 : 5 ≤ q := by
        by_contra hq4
        have : q = 4 := by omega
        subst this; exact absurd hqp (by decide)
      have ht7 : 7 ≤ t := by
        by_contra ht6
        have : t = 6 := by omega
        subst this; exact absurd htp (by decide)
      have h1' : 2 * p ≤ 3 * (p - 1) := by omega
      have h2' : 4 * q ≤ 5 * (q - 1) := by omega
      have h3' : 6 * t ≤ 7 * (t - 1) := by omega
      have hpqt : 48 * (p * q * t) ≤ 105 * ((p - 1) * (q - 1) * (t - 1)) := by
        calc 48 * (p * q * t) = (2 * p) * (4 * q) * (6 * t) := by ring
          _ ≤ (3 * (p - 1)) * (5 * (q - 1)) * (7 * (t - 1)) :=
              Nat.mul_le_mul (Nat.mul_le_mul h1' h2') h3'
          _ = 105 * ((p - 1) * (q - 1) * (t - 1)) := by ring
      have h3le : 3 * ((p - 1) * (q - 1) * (t - 1)) ≤ r * (p - 1) * (q - 1) * (t - 1) := by
        have := Nat.mul_le_mul_right ((p - 1) * (q - 1) * (t - 1)) hr
        linarith
      have hlt3 : 3 * ((p - 1) * (q - 1) * (t - 1)) < p * q * t := lt_of_le_of_lt h3le hbound
      have h105 : 105 * ((p - 1) * (q - 1) * (t - 1)) < 35 * (p * q * t) := by linarith
      have hpqt_pos : 0 < p * q * t := Nat.mul_pos (Nat.mul_pos hpp.pos hqp.pos) htp.pos
      linarith
    subst hp2
    have hq3 : q = 3 := by
      by_contra hne
      have hq5 : 5 ≤ q := by
        by_contra hq4
        have : q = 4 := by omega
        subst this; exact absurd hqp (by decide)
      have ht7 : 7 ≤ t := by
        by_contra ht6
        have : t = 6 := by omega
        subst this; exact absurd htp (by decide)
      have h2' : 4 * q ≤ 5 * (q - 1) := by omega
      have h3' : 6 * t ≤ 7 * (t - 1) := by omega
      have hqt' : 24 * (q * t) ≤ 35 * ((q - 1) * (t - 1)) := by
        calc 24 * (q * t) = (4 * q) * (6 * t) := by ring
          _ ≤ (5 * (q - 1)) * (7 * (t - 1)) := Nat.mul_le_mul h2' h3'
          _ = 35 * ((q - 1) * (t - 1)) := by ring
      have h3le : 3 * ((q - 1) * (t - 1)) ≤ r * (2 - 1) * (q - 1) * (t - 1) := by
        have := Nat.mul_le_mul_right ((q - 1) * (t - 1)) hr
        linarith
      have hlt3 : 3 * ((q - 1) * (t - 1)) < 2 * (q * t) := by linarith
      have hqt_pos : 0 < q * t := Nat.mul_pos hqp.pos htp.pos
      linarith
    subst hq3
    have ht5 : 5 ≤ t := by
      by_contra ht4
      have : t = 4 := by omega
      subst this; exact absurd htp (by norm_num)
    have hr3 : r = 3 := by
      have hb' : r * (t - 1) * 2 < 3 * t * 2 := by
        have h : r * 2 * (t - 1) < 6 * t := by simpa using hbound
        linarith
      have hlt : r * (t - 1) < 3 * t := lt_of_mul_lt_mul_right hb' (Nat.zero_le _)
      have hr4 : r < 4 := by
        by_contra hge
        have h4 : 4 * (t - 1) ≤ r * (t - 1) := Nat.mul_le_mul_right _ (by omega)
        omega
      omega
    subst hr3
    refine ⟨rfl, ?_⟩
    have ha : 1 ≤ a := Nat.pos_of_ne_zero fun h => by
      have := (Nat.factorization_eq_zero_iff v 2).mp h
      rcases this with h' | h' | h'
      · exact h' hpp
      · exact h' (Nat.dvd_of_mem_primeFactors hmem_p)
      · exact hv_ne0 h'
    have hb : 1 ≤ b := Nat.pos_of_ne_zero fun h => by
      have := (Nat.factorization_eq_zero_iff v 3).mp h
      rcases this with h' | h' | h'
      · exact h' hqp
      · exact h' (Nat.dvd_of_mem_primeFactors hmem_q)
      · exact hv_ne0 h'
    have hc : 1 ≤ c := Nat.pos_of_ne_zero fun h => by
      have := (Nat.factorization_eq_zero_iff v t).mp h
      rcases this with h' | h' | h'
      · exact h' htp
      · exact h' (Nat.dvd_of_mem_primeFactors hmem_t)
      · exact hv_ne0 h'
    have hsig_eq : ArithmeticFunction.sigma 1 (2 ^ a) *
        ArithmeticFunction.sigma 1 (3 ^ b) *
        ArithmeticFunction.sigma 1 (t ^ c) = 2 ^ a * 3 ^ (b + 1) * t ^ c := by
      rw [← hsig_m, hsig, hv_eq, _root_.pow_succ' 3 b]
      ring
    rw [hv_eq]
    by_cases hb1 : b = 1
    · rw [hb1] at hsig_eq ⊢
      exact case_b_one ha hc htp ht5 hsig_eq
    · exact False.elim (case_b_ge_two ha (by omega) hc htp ht5 hsig_eq)

-- Source: https://github.com/lefttosolve2/open-math-agents/blob/30e497faa241c4f6858fab19fedfcfd12abce9f4/reductions/integral-abundancy-quotient-consecutive-integers.R1.lean#L42-L46 (via LTS Wiki)
-- Credit: @a458312.
lemma strict_sigma {n : ℕ} (hn : 1 < n) : n < σ 1 n := by
  rw [sigma_one_apply, Nat.sum_divisors_eq_sum_properDivisors_add_self]
  have pos : 0 < ∑ i ∈ n.properDivisors, i :=
    sum_pos' (fun _ _ => Nat.zero_le _) ⟨1, Nat.mem_properDivisors.mpr ⟨one_dvd n, hn⟩, by decide⟩
  omega

open OMA.S_oeis_a114887

/- The remaining small case. A hypothetical odd term with at most three
distinct prime factors must be perfect. We rule it out using just the
support sum and elementary estimates for the three prime powers. -/

lemma odd_dvd_odd {m n : ℕ} (hn : Odd n) (hd : m ∣ n) : Odd m := by
  rw [Nat.odd_iff] at hn ⊢
  by_contra h
  have h2 : 2 ∣ m := by omega
  have := dvd_trans h2 hd
  omega

lemma support_odd {n : ℕ} (hn : Odd n) (hs : sumPrimeFactors n ∣ n) :
    Odd n.primeFactors.card := by
  have h := odd_dvd_odd hn hs
  rw [Nat.odd_iff, sumPrimeFactors, Finset.sum_nat_mod] at h
  have he : ∑ p ∈ n.primeFactors, p % 2 = n.primeFactors.card := by
    calc
      _ = ∑ _p ∈ n.primeFactors, 1 :=
        sum_congr rfl (fun _ hp => Nat.odd_iff.mp (odd_dvd_odd hn (Nat.dvd_of_mem_primeFactors hp)))
      _ = _ := by simp
  rw [he] at h
  exact Nat.odd_iff.mpr h

lemma support_exponent {n p : ℕ} (hp : p ∈ n.primeFactors) :
    1 ≤ n.factorization p := by
  apply Nat.pos_of_ne_zero
  intro hz
  rcases (Nat.factorization_eq_zero_iff n p).mp hz with h | h | h
  · exact h (Nat.prime_of_mem_primeFactors hp)
  · exact h (Nat.dvd_of_mem_primeFactors hp)
  · subst n
    simp at hp

lemma not_perfect_one {n : ℕ} (hn : 0 < n) (hc : n.primeFactors.card = 1)
    (he : σ 1 n = 2*n) : False := by
  obtain ⟨p, hp⟩ := Finset.card_eq_one.mp hc
  have hpr : p.Prime := Nat.prime_of_mem_primeFactors (n := n) (by rw [hp]; simp)
  have hn' : n = p ^ n.factorization p := by
    simpa only [hp, Finset.prod_singleton] using Nat.prod_primeFactors_pow_factorization hn.ne'
  have h := mul_sigma_prime_pow_lt (e := n.factorization p) hpr
  rw [← hn', he] at h
  have h2 : p ≤ 2 * (p - 1) := by have := hpr.two_le; omega
  linarith only [h, Nat.mul_le_mul_right n h2]

lemma three_support_data {n p q t : ℕ} (hn : 0 < n)
    (hpq : p < q) (hqt : q < t) (hs : n.primeFactors = {p,q,t}) :
    let a := n.factorization p
    let b := n.factorization q
    let c := n.factorization t
    n = p^a * q^b * t^c ∧ σ 1 n = σ 1 (p^a) * σ 1 (q^b) * σ 1 (t^c) := by
  have hp : p.Prime := Nat.prime_of_mem_primeFactors (n := n) (by rw [hs]; simp)
  have hq : q.Prime := Nat.prime_of_mem_primeFactors (n := n) (by rw [hs]; simp)
  have ht : t.Prime := Nat.prime_of_mem_primeFactors (n := n) (by rw [hs]; simp)
  have hpt := hpq.trans hqt
  let a := n.factorization p
  let b := n.factorization q
  let c := n.factorization t
  have hv : n = p^a * q^b * t^c := by
    have h := Nat.prod_primeFactors_pow_factorization hn.ne'
    rw [hs, prod_insert (by simp [hpq.ne, hpt.ne]), prod_pair hqt.ne] at h
    exact h.trans (mul_assoc _ _ _).symm
  have hpq' : (p^a).Coprime (q^b) := ((Nat.coprime_primes hp hq).mpr hpq.ne).pow a b
  have ht' : (p^a*q^b).Coprime (t^c) :=
    Nat.Coprime.mul_left (((Nat.coprime_primes hp ht).mpr hpt.ne).pow a c)
      (((Nat.coprime_primes hq ht).mpr hqt.ne).pow b c)
  refine ⟨hv, ?_⟩
  exact (congrArg (σ 1) hv).trans (by
    rw [isMultiplicative_sigma.map_mul_of_coprime ht',
        isMultiplicative_sigma.map_mul_of_coprime hpq'])

lemma perfect_product {n p q t a b c : ℕ}
    (hp : p.Prime) (hq : q.Prime) (ht : t.Prime)
    (hv : n = p^a * q^b * t^c)
    (hs : σ 1 n = σ 1 (p^a) * σ 1 (q^b) * σ 1 (t^c))
    (he : σ 1 n = 2*n) :
    2 * (p-1) * (q-1) * (t-1) < p*q*t := by
  have h := Nat.mul_lt_mul_of_lt_of_lt
    (Nat.mul_lt_mul_of_lt_of_lt (mul_sigma_prime_pow_lt (e := a) hp)
      (mul_sigma_prime_pow_lt (e := b) hq)) (mul_sigma_prime_pow_lt (e := c) ht)
  apply Nat.lt_of_mul_lt_mul_right (a := n)
  calc
    2 * (p-1) * (q-1) * (t-1) * n = (p-1)*(q-1)*(t-1) * (2*n) := by ring
    _ = (p-1) * σ 1 (p^a) * ((q-1)*σ 1 (q^b)) * ((t-1)*σ 1 (t^c)) := by
      rw [← he, hs]; ring
    _ < _ := h
    _ = p*q*t * n := by rw [hv]; ring

lemma force_three_five {p q t : ℕ} (hp : 3 ≤ p) (hpo : Odd p) (hqo : Odd q) (hto : Odd t)
    (hpq : p < q) (hqt : q < t)
    (hb : 2 * (p-1) * (q-1) * (t-1) < p*q*t) :
    p = 3 ∧ q = 5 ∧ t ≤ 15 := by
  rw [Nat.odd_iff] at hpo hqo hto
  have h6 : q < 7 := by
    by_contra hq
    have h1 : 2*p ≤ 3*(p-1) := by omega
    have h2 : 6*q ≤ 7*(q-1) := by omega
    have h3 : 8*t ≤ 9*(t-1) := by omega
    have h := Nat.mul_le_mul (Nat.mul_le_mul h1 h2) h3
    linarith only [h,hb,Nat.zero_le ((p-1)*(q-1)*(t-1))]
  have h3 : p = 3 := by omega
  have h5 : q = 5 := by omega
  subst p; subst q
  exact ⟨rfl, rfl, by omega⟩

lemma obstruction_357 {n a b c : ℕ} (hn : 0 < n) (ho : Odd n)
    (ha : 1 ≤ a) (hb : 1 ≤ b) (hc : 1 ≤ c)
    (hv : n = 3^a * 5^b * 7^c)
    (hs : σ 1 n = σ 1 (3^a) * σ 1 (5^b) * σ 1 (7^c))
    (he : σ 1 n = 2*n) : False := by
  have h3 : Nat.Prime 3 := by decide
  have h5 : Nat.Prime 5 := by decide
  have h7 : Nat.Prime 7 := by decide
  have h4 : ¬ 4 ∣ σ 1 n := by rw [he]; rw [Nat.odd_iff] at ho; omega
  have ha' : 2 ≤ a := by
    by_contra h
    have heq : a = 1 := by omega
    have hv3 : σ 1 (3^a) = 4 := by
      rw [heq]; have hz := mul_sigma_prime_pow (e := 1) h3; norm_num at hz ⊢; omega
    exact h4 (by rw [hs, hv3]; exact dvd_mul_of_dvd_left (dvd_mul_right _ _) _)
  have hc' : 2 ≤ c := by
    by_contra h
    have heq : c = 1 := by omega
    have hv7 : σ 1 (7^c) = 8 := by
      rw [heq]; have hz := mul_sigma_prime_pow (e := 1) h7; norm_num at hz ⊢; omega
    exact h4 (by rw [hs, hv7]; exact dvd_mul_of_dvd_right (by decide) _)
  have h1 : 13 * 3^a ≤ 9 * σ 1 (3^a) := by
    have hu := mul_sigma_prime_pow (e := a) h3
    rw [_root_.pow_succ'] at hu
    have h9 : 9 ≤ 3^a := Nat.pow_le_pow_right (by decide : 0 < 3) ha'
    omega
  have h2 : 6 * 5^b ≤ 5 * σ 1 (5^b) := sigma_prime_pow_ge h5 hb
  have h3' : 57 * 7^c ≤ 49 * σ 1 (7^c) := by
    have hu := mul_sigma_prime_pow (e := c) h7
    rw [_root_.pow_succ'] at hu
    have h49 : 49 ≤ 7^c := Nat.pow_le_pow_right (by decide : 0 < 7) hc'
    omega
  have hx := Nat.mul_le_mul (Nat.mul_le_mul h1 h2) h3'
  have hu : 4446*n ≤ 2205 * σ 1 n := by
    rw [hs,hv]
    linarith only [hx]
  omega

lemma odd_only_large {n : ℕ} (ho : Odd n) (hi : IsTerm n) (he : σ 1 n = 2*n) :
    5 ≤ n.primeFactors.card := by
  have hn := hi.1
  have hsum := hi.2.2
  have hodd := support_odd ho hsum
  rw [Nat.odd_iff] at hodd
  by_contra hsmall
  have h13 : n.primeFactors.card = 1 ∨ n.primeFactors.card = 3 := by omega
  rcases h13 with h1 | h3
  · exact not_perfect_one hn h1 he
  obtain ⟨p,q,t,hpq,hqt,hS⟩ := card_three_ordered h3
  have mp : p ∈ n.primeFactors := by rw [hS]; simp
  have mq : q ∈ n.primeFactors := by rw [hS]; simp
  have mt : t ∈ n.primeFactors := by rw [hS]; simp
  have pp := Nat.prime_of_mem_primeFactors mp
  have pq := Nat.prime_of_mem_primeFactors mq
  have pt := Nat.prime_of_mem_primeFactors mt
  have op := odd_dvd_odd ho (Nat.dvd_of_mem_primeFactors mp)
  have oq := odd_dvd_odd ho (Nat.dvd_of_mem_primeFactors mq)
  have ot := odd_dvd_odd ho (Nat.dvd_of_mem_primeFactors mt)
  obtain ⟨hv,hs⟩ := three_support_data hn hpq hqt hS
  have hb := perfect_product pp pq pt hv hs he
  have hp3 : 3 ≤ p := by
    have := pp.two_le
    rw [Nat.odd_iff] at op
    omega
  obtain ⟨rfl, rfl, h15⟩ := force_three_five hp3 op oq ot hpq hqt hb
  have hsop : sumPrimeFactors n = 8 + t := by
    unfold sumPrimeFactors
    rw [hS, sum_insert (by simp; omega), sum_pair (by omega)]
    omega
  rw [hsop] at hsum
  have ht : t = 7 ∨ t = 11 ∨ t = 13 := by
    have h9 : t ≠ 9 := by intro h; subst t; exact (by decide : ¬Nat.Prime 9) pt
    have hh : t ≠ 15 := by intro h; subst t; exact (by decide : ¬Nat.Prime 15) pt
    rw [Nat.odd_iff] at ot
    omega
  rcases ht with rfl | rfl | rfl
  · exact obstruction_357 hn ho (support_exponent mp) (support_exponent mq)
      (support_exponent mt) hv hs he
  · have hx : 19 ∈ n.primeFactors :=
      Nat.mem_primeFactors.mpr ⟨by decide, hsum, hn.ne'⟩
    rw [hS] at hx
    norm_num at hx
  · have hx : 7 ∈ n.primeFactors :=
      Nat.mem_primeFactors.mpr ⟨by decide, dvd_trans (by decide : 7 ∣ 8+13) hsum, hn.ne'⟩
    rw [hS] at hx
    norm_num at hx

lemma term_gt_one {n : ℕ} (ht : IsTerm n) : 1 < n := by
  have h := ht.1
  obtain rfl | hn := eq_or_ne n 1
  · have h0 := ht.2.2
    simp [sumPrimeFactors] at h0
  · omega

lemma support_four_no_largest {n p q t : ℕ}
    (h2p : 2 < p) (hpq : p < q) (hqt : q < t)
    (hs : n.primeFactors = {2,p,q,t}) : ¬ t ∣ sumPrimeFactors n := by
  have op := (Nat.prime_of_mem_primeFactors (n := n) (show p ∈ n.primeFactors by rw [hs]; simp)).eq_two_or_odd
  have oq := (Nat.prime_of_mem_primeFactors (n := n) (show q ∈ n.primeFactors by rw [hs]; simp)).eq_two_or_odd
  have ot := (Nat.prime_of_mem_primeFactors (n := n) (show t ∈ n.primeFactors by rw [hs]; simp)).eq_two_or_odd
  have hsum : sumPrimeFactors n = 2+p+q+t := by
    unfold sumPrimeFactors
    rw [hs, sum_insert (by simp; omega), sum_insert (by simp; omega), sum_pair (by omega)]
    omega
  rw [hsum]
  rintro ⟨j,hj⟩
  have hlow : 1 < j := by
    by_contra h
    have := Nat.mul_le_mul_left t (show j ≤ 1 by omega)
    omega
  have hhigh : j < 3 := by
    by_contra h
    have := Nat.mul_le_mul_left t (show 3 ≤ j by omega)
    omega
  have hj2 : j = 2 := by omega
  rw [hj2] at hj
  omega

lemma index_ge_two {n k : ℕ} (ht : IsTerm n) (hk : σ 1 n = k*n) : 2 ≤ k := by
  have hg := strict_sigma (term_gt_one ht)
  rw [hk] at hg
  by_contra h
  have := Nat.mul_le_mul_right n (show k ≤ 1 by omega)
  omega

set_option maxRecDepth 14000 in
set_option maxHeartbeats 2000000 in
lemma accepted_120 : IsTerm 120 ∧ (120 : ℕ).primeFactors.card ≤ 3 := by
  refine ⟨⟨by decide, ⟨3, ?_⟩, ?_⟩, ?_⟩
  all_goals decide +kernel

set_option maxRecDepth 14000 in
set_option maxHeartbeats 2000000 in
lemma accepted_672 : IsTerm 672 ∧ (672 : ℕ).primeFactors.card ≤ 3 := by
  refine ⟨⟨by decide, ⟨3, ?_⟩, ?_⟩, ?_⟩
  all_goals decide +kernel


/- Four different prime divisors. For an even term with support
{2,p,q,t}, the odd support sum divides p^b q^c. The estimates below
use the exact powers at 2 and 3 when the coarse estimates run out. -/

lemma ordered_four_even {n : ℕ} (hn : 0 < n) (he : Even n)
    (hcard : n.primeFactors.card = 4) :
    ∃ p q t : ℕ, 2 < p ∧ p < q ∧ q < t ∧ n.primeFactors = {2,p,q,t} := by
  have hm : 2 ∈ n.primeFactors :=
    Nat.mem_primeFactors.mpr ⟨Nat.prime_two, even_iff_two_dvd.mp he, hn.ne'⟩
  have h3 : (n.primeFactors.erase 2).card = 3 := by rw [card_erase_of_mem hm, hcard]
  obtain ⟨p,q,t,hpq,hqt,hf⟩ := card_three_ordered h3
  have mp := Finset.mem_erase.mp (show p ∈ n.primeFactors.erase 2 by rw [hf]; simp)
  have hle := (Nat.prime_of_mem_primeFactors mp.2).two_le
  exact ⟨p,q,t,lt_of_le_of_ne hle mp.1.symm,hpq,hqt,by
    rw [← insert_erase hm, hf]⟩

lemma data_four {n p q t : ℕ} (hn : 0 < n) (h2p : 2 < p) (hpq : p < q) (hqt : q < t)
    (hs : n.primeFactors = {2,p,q,t}) :
    let a := n.factorization 2
    let b := n.factorization p
    let c := n.factorization q
    let e := n.factorization t
    n = 2^a * p^b * q^c * t^e ∧
    σ 1 n = σ 1 (2^a) * σ 1 (p^b) * σ 1 (q^c) * σ 1 (t^e) := by
  have hprod := Nat.prod_primeFactors_pow_factorization hn.ne'
  have hm1 := IsMultiplicative.map_prod (fun r : ℕ => r ^ n.factorization r)
    (isMultiplicative_sigma (k := 1)) n.primeFactors (fun _ hu _ hv huv =>
      ((Nat.coprime_primes (Nat.prime_of_mem_primeFactors hu)
        (Nat.prime_of_mem_primeFactors hv)).mpr huv).pow _ _)
  rw [← hprod] at hm1
  rw [hs, prod_insert (by simp; omega), prod_insert (by simp; omega),
      prod_pair hqt.ne] at hprod hm1
  exact ⟨hprod.trans (by simp [mul_assoc]), hm1.trans (by simp [mul_assoc])⟩

lemma middle_powers {n a b c e p q t : ℕ} (h2p : 2 < p) (hpq : p < q) (hqt : q < t)
    (hs : n.primeFactors = {2,p,q,t}) (hw : sumPrimeFactors n ∣ n)
    (hn : n = 2^a * p^b * q^c * t^e) : 2+p+q+t ∣ p^b * q^c := by
  have op := (Nat.prime_of_mem_primeFactors (n := n) (show p ∈ n.primeFactors by rw [hs]; simp)).eq_two_or_odd
  have oq := (Nat.prime_of_mem_primeFactors (n := n) (show q ∈ n.primeFactors by rw [hs]; simp)).eq_two_or_odd
  have pt := Nat.prime_of_mem_primeFactors (n := n) (show t ∈ n.primeFactors by rw [hs]; simp)
  have ot := pt.eq_two_or_odd
  have hsum : sumPrimeFactors n = 2+p+q+t := by
    unfold sumPrimeFactors
    rw [hs, sum_insert (by simp; omega), sum_insert (by simp; omega), sum_pair (by omega)]
    omega
  have hc2 := (Nat.prime_two.coprime_iff_not_dvd.mpr
    (show ¬2 ∣ sumPrimeFactors n by omega)).symm.pow_right a
  have hct := (pt.coprime_iff_not_dvd.mpr
    (support_four_no_largest h2p hpq hqt hs)).symm.pow_right e
  rw [← hsum]
  apply hc2.dvd_of_dvd_mul_left
  apply hct.dvd_of_dvd_mul_right
  rwa [← mul_assoc, ← hn]

lemma four_ratio_bound {k a b c e p q t : ℕ}
    (hp : p.Prime) (hq : q.Prime) (ht : t.Prime)
    (h : σ 1 (2^a) * σ 1 (p^b) * σ 1 (q^c) * σ 1 (t^e) =
      k * (2^a * p^b * q^c * t^e)) :
    k*(p-1)*(q-1)*(t-1) < 2*p*q*t := by
  have h2 : σ 1 (2^a) < 2*2^a := by simpa using mul_sigma_prime_pow_lt (e := a) Nat.prime_two
  have hl := Nat.mul_lt_mul_of_lt_of_lt (Nat.mul_lt_mul_of_lt_of_lt
    (Nat.mul_lt_mul_of_lt_of_lt h2 (mul_sigma_prime_pow_lt (e := b) hp))
    (mul_sigma_prime_pow_lt (e := c) hq)) (mul_sigma_prime_pow_lt (e := e) ht)
  apply Nat.lt_of_mul_lt_mul_right (a := 2^a * p^b * q^c * t^e)
  calc
    _ = (p-1)*(q-1)*(t-1)*(k * (2^a * p^b * q^c * t^e)) := by ring
    _ = σ 1 (2^a) * ((p-1)*σ 1 (p^b)) * ((q-1)*σ 1 (q^c)) *
        ((t-1)*σ 1 (t^e)) := by rw [← h]; ring
    _ < _ := hl
    _ = _ := by ring

lemma middle_prime {p q b c w r : ℕ} (hp : p.Prime) (hq : q.Prime)
    (hw : w ∣ p^b * q^c) (hr : r.Prime) (hd : r ∣ w) : r = p ∨ r = q := by
  rcases hr.dvd_mul.mp (dvd_trans hd hw) with h | h
  · exact Or.inl ((Nat.prime_dvd_prime_iff_eq hr hp).mp (hr.dvd_of_dvd_pow h))
  · exact Or.inr ((Nat.prime_dvd_prime_iff_eq hr hq).mp (hr.dvd_of_dvd_pow h))

lemma middle_divisor {p q b c w : ℕ} (hp : p.Prime) (hq : q.Prime)
    (hw : w ∣ p^b * q^c) (hw1 : 1 < w) : p ∣ w ∨ q ∣ w := by
  obtain ⟨r,hr,hd⟩ := Nat.exists_prime_and_dvd hw1.ne'
  rcases middle_prime hp hq hw hr hd with rfl | rfl
  · exact Or.inl hd
  · exact Or.inr hd

lemma middle_three_five {b c t : ℕ} (ht : t.Prime) (hlt : 5 < t)
    (hw : 2+3+5+t ∣ 3^b * 5^c) : 17 ≤ t := by
  have hs := middle_divisor Nat.prime_three (by decide) hw (by omega)
  have h7 : ¬7 ∣ 2+3+5+t := by
    intro h
    have := middle_prime Nat.prime_three (by decide) hw (by decide : Nat.Prime 7) h
    omega
  have ho := ht.eq_two_or_odd
  have h9 : t ≠ 9 := by rintro rfl; exact (by decide : ¬ Nat.Prime 9) ht
  have h15 : t ≠ 15 := by rintro rfl; exact (by decide : ¬ Nat.Prime 15) ht
  omega

lemma middle_five_seven {b c t : ℕ} (ht : t.Prime) (hlt : 7 < t) (hu : t < 36)
    (hw : 2+5+7+t ∣ 5^b * 7^c) : t = 11 := by
  have hs := middle_divisor (by decide) (by decide) hw (by omega)
  have h3 : ¬3 ∣ 2+5+7+t := by
    intro h
    have := middle_prime (by decide) (by decide) hw Nat.prime_three h
    omega
  have ho := ht.eq_two_or_odd
  have h21 : t ≠ 21 := by rintro rfl; exact (by decide : ¬ Nat.Prime 21) ht
  have h35 : t ≠ 35 := by rintro rfl; exact (by decide : ¬ Nat.Prime 35) ht
  omega

lemma four_only_possible {k b c p q t : ℕ} (hp : p.Prime) (hq : q.Prime) (ht : t.Prime)
    (h2p : 2 < p) (hpq : p < q) (hqt : q < t) (hk : 3 ≤ k)
    (hb : k*(p-1)*(q-1)*(t-1) < 2*p*q*t)
    (hw : 2+p+q+t ∣ p^b * q^c) :
    k = 3 ∧ (p = 3 ∨ (p = 5 ∧ q = 7 ∧ t = 11)) := by
  have hop := hp.eq_two_or_odd
  have hoq := hq.eq_two_or_odd
  have hot := ht.eq_two_or_odd
  have h9 : q ≠ 9 := by rintro rfl; exact (by decide : ¬ Nat.Prime 9) hq
  have hk3 : k = 3 := by
    by_contra h
    have hl := Nat.mul_le_mul_right ((p-1)*(q-1)*(t-1)) (show 4 ≤ k by omega)
    have hb' : 2*(p-1)*(q-1)*(t-1) < p*q*t := by linarith only [hl,hb]
    obtain ⟨rfl,rfl,hu⟩ := force_three_five h2p (Nat.odd_iff.mpr (by omega))
      (Nat.odd_iff.mpr (by omega)) (Nat.odd_iff.mpr (by omega)) hpq hqt hb'
    have := middle_three_five ht hqt hw
    omega
  subst k
  refine ⟨rfl, ?_⟩
  by_cases hp3 : p = 3
  · exact Or.inl hp3
  right
  have hq10 : q < 11 := by
    by_contra h
    have hp5 : 4*p ≤ 5*(p-1) := by omega
    have hq11 : 10*q ≤ 11*(q-1) := by omega
    have ht13 : 12*t ≤ 13*(t-1) := by omega
    have hl := Nat.mul_le_mul (Nat.mul_le_mul hp5 hq11) ht13
    linarith only [hb,hl,Nat.zero_le ((p-1)*(q-1)*(t-1))]
  have ep : p = 5 := by omega
  have eq : q = 7 := by omega
  subst p q
  have hu : t < 36 := by simp only [show (5:ℕ)-1=4 from rfl, show (7:ℕ)-1=6 from rfl] at hb; omega
  exact ⟨rfl,rfl,middle_five_seven ht hqt hu hw⟩


lemma power_cycle {x m u : ℕ} (h : x^u % m = 1) (n : ℕ) :
    x^n % m = x^(n%u) % m := by
  calc
    _ = x^(n%u + u*(n/u)) % m := by rw [Nat.mod_add_div]
    _ = _ := by
      rw [pow_add, pow_mul, Nat.mul_mod, Nat.pow_mod (x^u), h, one_pow, ← Nat.mul_mod, mul_one]

lemma cycle_dvd {x m u n w : ℕ} (hm : 1 < m) (h : x^u % m = 1) (hd : u ∣ n)
    (hw : w+1 = x^n) : m ∣ w := by
  have he := power_cycle h n
  rw [Nat.mod_eq_zero_of_dvd hd, pow_zero, Nat.mod_eq_of_lt hm, ← hw] at he
  have hh := Nat.mod_add_div (w+1) m
  rw [he] at hh
  exact ⟨(w+1)/m, by omega⟩

/-- Every power 5^b with b at least two introduces a prime outside the
allowable support of 3*n when n has prime support 2,5,7,11. -/
lemma five_extra_prime {s m : ℕ} (hm : 3 ≤ m) (hs : 4*s + 1 = 5^m) :
    ∃ r : ℕ, r.Prime ∧ r ∣ s ∧ r ≠ 2 ∧ r ≠ 3 ∧ r ≠ 5 ∧ r ≠ 7 ∧ r ≠ 11 := by
  by_cases h4 : 4 ∣ m
  · have h := cycle_dvd (by decide : 1 < 13) (by decide : 5^4 % 13 = 1) h4 hs
    exact ⟨13,by decide,by omega,by decide,by decide,by decide,by decide,by decide⟩
  obtain ⟨l,hl,ho,hd⟩ : ∃ l : ℕ, 1 < l ∧ l%2=1 ∧ l ∣ m := by
    by_cases h : m%2=1
    · exact ⟨m,by omega,h,dvd_refl m⟩
    · exact ⟨m/2,by omega,by omega,2,by omega⟩
  let z := σ 1 (5^(l-1))
  have hz : 4*z + 1 = 5^l := by
    have h := mul_sigma_prime_pow (e := l-1) (by decide : Nat.Prime 5)
    rw [Nat.sub_add_cancel (by omega : 1 ≤ l)] at h
    exact h
  have hzl : 1 < z := by
    have h : 5^2 ≤ 5^l := Nat.pow_le_pow_right (by decide) hl
    omega
  have hzd : z ∣ s := by
    have h : 5^l % (4*z) = 1 := by
      rw [← hz, Nat.add_mod, Nat.mod_self, zero_add, Nat.mod_mod, Nat.mod_eq_of_lt (by omega)]
    exact (Nat.mul_dvd_mul_iff_left (by decide : 0 < 4)).mp (cycle_dvd (by omega) h hd hs)
  obtain ⟨r,hr,hrz⟩ := Nat.exists_prime_and_dvd hzl.ne'
  by_cases hr11 : r = 11
  · subst r
    have hm11 := power_cycle (by decide : 5^5 % 11 = 1) l
    have h5 : 5 ∣ l := by
      by_contra h
      have he : l%5=1 ∨ l%5=2 ∨ l%5=3 ∨ l%5=4 := by omega
      rcases he with he | he | he | he <;> rw [he] at hm11 <;> norm_num at hm11 <;> omega
    have h := cycle_dvd (by decide : 1 < 71) (by decide : 5^5 % 71 = 1) (dvd_trans h5 hd) hs
    exact ⟨71,by decide,by omega,by decide,by decide,by decide,by decide,by decide⟩
  refine ⟨r,hr,dvd_trans hrz hzd,?_,?_,?_,?_,hr11⟩
  · rintro rfl
    have h := power_cycle (by decide : 5^2 % 8 = 1) l
    rw [ho] at h
    norm_num at h
    omega
  · rintro rfl
    have h := power_cycle (by decide : 5^2 % 3 = 1) l
    rw [ho] at h
    norm_num at h
    omega
  · rintro rfl
    have : 5 ∣ 5^l := dvd_pow_self 5 (by omega)
    omega
  · rintro rfl
    have h := power_cycle (by decide : 5^6 % 7 = 1) l
    have he : l%6=1 ∨ l%6=3 ∨ l%6=5 := by omega
    rcases he with he | he | he <;> rw [he] at h <;> norm_num at h <;> omega

lemma exclude_five {a b c e : ℕ} (hw : 2+5+7+11 ∣ 5^b * 7^c)
    (h : σ 1 (2^a) * σ 1 (5^b) * σ 1 (7^c) * σ 1 (11^e) =
      3 * (2^a * 5^b * 7^c * 11^e)) : False := by
  have h25 : 25 ∣ 5^b :=
    ((by decide : Nat.Coprime 25 7).pow_right c).dvd_of_dvd_mul_right hw
  have hb : 2 ≤ b := by
    by_contra! h1
    have hu : 5^b ≤ 5^1 := Nat.pow_le_pow_right (by decide) (show b ≤ 1 by omega)
    have := Nat.le_of_dvd (by positivity : 0 < 5^b) h25
    omega
  have hs : 4 * σ 1 (5^b) + 1 = 5^(b+1) :=
    mul_sigma_prime_pow (e := b) (by decide : Nat.Prime 5)
  obtain ⟨r,hr,hd,h2,h3,h5,h7,h11⟩ := five_extra_prime (by omega) hs
  have hrd : r ∣ 3 * (2^a * 5^b * 7^c * 11^e) := by
    rw [← h]
    exact dvd_mul_of_dvd_left (dvd_mul_of_dvd_left (dvd_mul_of_dvd_right hd _) _) _
  rcases hr.dvd_mul.mp hrd with d | d
  · exact h3 ((Nat.prime_dvd_prime_iff_eq hr Nat.prime_three).mp d)
  rcases hr.dvd_mul.mp d with d | d
  · rcases hr.dvd_mul.mp d with d | d
    · rcases hr.dvd_mul.mp d with d | d
      · exact h2 ((Nat.prime_dvd_prime_iff_eq hr Nat.prime_two).mp (hr.dvd_of_dvd_pow d))
      · exact h5 ((Nat.prime_dvd_prime_iff_eq hr (by decide)).mp (hr.dvd_of_dvd_pow d))
    · exact h7 ((Nat.prime_dvd_prime_iff_eq hr (by decide)).mp (hr.dvd_of_dvd_pow d))
  · exact h11 ((Nat.prime_dvd_prime_iff_eq hr (by decide)).mp (hr.dvd_of_dvd_pow d))


/- Keep both small primes exact. With x = sigma(2^a) and
y = 2 sigma(3^b) one has x + 1 = 2^(a+1), y + 1 = 3^(b+1). -/
lemma exact_three {a b c e q t : ℕ}
    (h : σ 1 (2^a) * σ 1 (3^b) * σ 1 (q^c) * σ 1 (t^e) =
      3 * (2^a * 3^b * q^c * t^e)) :
    let x := σ 1 (2^a)
    let y := 2 * σ 1 (3^b)
    x*y*σ 1 (q^c)*σ 1 (t^e) = (x+1)*(y+1)*q^c*t^e := by
  dsimp only
  rw [sigma_two_pow, sigma_three_pow, pow_succ 2, pow_succ 3]
  linarith only [h]

lemma bounds_three {x y c e q t : ℕ} (hx : 0 < x) (hy : 0 < y)
    (hq : q.Prime) (ht : t.Prime) (hc : 1 ≤ c) (he : 1 ≤ e)
    (h : x*y*σ 1 (q^c)*σ 1 (t^e) = (x+1)*(y+1)*q^c*t^e) :
    (x+1)*(y+1)*(q-1)*(t-1) < x*y*q*t ∧
    x*y*(q+1)*(t+1) ≤ (x+1)*(y+1)*q*t ∧
    x*y*(q+1) < (x+1)*(y+1)*q := by
  have hp := hq.pos
  have ht0 := ht.pos
  have hu : (x+1)*(y+1)*(q-1)*(t-1) < x*y*q*t := by
    apply Nat.lt_of_mul_lt_mul_right (a := q^c*t^e)
    calc
      _ = (q-1)*(t-1)*((x+1)*(y+1)*q^c*t^e) := by ring
      _ = (x*y)*(((q-1)*σ 1 (q^c))*((t-1)*σ 1 (t^e))) := by rw [← h]; ring
      _ < _ := Nat.mul_lt_mul_of_pos_left (Nat.mul_lt_mul_of_lt_of_lt
        (mul_sigma_prime_pow_lt (e := c) hq) (mul_sigma_prime_pow_lt (e := e) ht))
        (Nat.mul_pos hx hy)
      _ = _ := by ring
  have hl : x*y*(q+1)*(t+1) ≤ (x+1)*(y+1)*q*t := by
    apply Nat.le_of_mul_le_mul_right _ (show 0 < q^c*t^e by positivity)
    calc
      _ = (x*y)*(((q+1)*q^c)*((t+1)*t^e)) := by ring
      _ ≤ _ := Nat.mul_le_mul_left (x*y) (Nat.mul_le_mul
        (sigma_prime_pow_ge hq hc) (sigma_prime_pow_ge ht he))
      _ = q*t*(x*y*σ 1 (q^c)*σ 1 (t^e)) := by ring
      _ = _ := by rw [h]; ring
  refine ⟨hu,hl,?_⟩
  apply Nat.lt_of_mul_lt_mul_right (a := t)
  linarith only [hl,show 0 < x*y*(q+1) by positivity]

lemma first_exponent_not_one {x y q t a b c : ℕ} (hq : q.Prime) (ht : t.Prime)
    (hq3 : 3 < q) (hqt : q < t) (ha : 1 ≤ a)
    (hx : x+1 = 2^(a+1)) (hw : 2+3+q+t ∣ 3^b*q^c)
    (hu : (x+1)*(y+1)*(q-1)*(t-1) < x*y*q*t) : 2 ≤ a := by
  have hoq := hq.eq_two_or_odd
  have hot := ht.eq_two_or_odd
  have h9 : t ≠ 9 := by rintro rfl; exact (by decide : ¬ Nat.Prime 9) ht
  have hcut : 3*q*t ≤ 4*(q-1)*(t-1) := by
    by_cases h5 : q = 5
    · subst q
      have := middle_three_five ht hqt hw
      omega
    · have h1 : 6*q ≤ 7*(q-1) := by omega
      have h2 : 10*t ≤ 11*(t-1) := by omega
      linarith only [Nat.mul_le_mul h1 h2,Nat.zero_le ((q-1)*(t-1))]
  by_contra h
  have ha1 : a = 1 := by omega
  rw [ha1] at hx
  have ex : x = 3 := by omega
  subst x
  linarith only [hu,Nat.mul_le_mul_left y hcut,Nat.zero_le ((q-1)*(t-1))]

lemma exclude_second_five {x y t a b c : ℕ} (ht : t.Prime) (hqt : 5 < t)
    (ha : 2 ≤ a) (hx : x+1 = 2^(a+1)) (hy : y+1 = 3^(b+1))
    (hw : 2+3+5+t ∣ 3^b*5^c)
    (hl : x*y*(5+1) < (x+1)*(y+1)*5) : False := by
  have h17 := middle_three_five ht hqt hw
  have h5 : ¬ 5 ∣ 2+3+5+t := by
    intro h
    have h5t : 5 ∣ t := by omega
    have := (Nat.prime_dvd_prime_iff_eq (by decide) ht).mp h5t
    omega
  have hd := (((by decide : Nat.Prime 5).coprime_iff_not_dvd.mpr h5).symm.pow_right c).dvd_of_dvd_mul_right hw
  have hb : 3 ≤ b := by
    by_contra h
    have he : 3^b ≤ 3^2 := Nat.pow_le_pow_right (by decide) (by omega)
    have := Nat.le_of_dvd (by positivity : 0 < 3^b) hd
    omega
  have ha8 : 2^3 ≤ 2^(a+1) := Nat.pow_le_pow_right (by decide) (by omega)
  have hb81 : 3^4 ≤ 3^(b+1) := Nat.pow_le_pow_right (by decide) (by omega)
  have h1 : 7*(x+1) ≤ 8*x := by omega
  have h2 : 80*(y+1) ≤ 81*y := by omega
  linarith only [Nat.mul_le_mul h1 h2,hl,Nat.zero_le (x*y)]

lemma two_only {a b c e q t z : ℕ} (hq : q.Prime) (ht : t.Prime)
    (h3 : ¬3 ∣ z) (hnq : ¬q ∣ z) (hnt : ¬t ∣ z)
    (hd : z ∣ 3*(2^a*3^b*q^c*t^e)) : z ∣ 2^a := by
  have h3c := (Nat.prime_three.coprime_iff_not_dvd.mpr h3).symm
  have hqc := (hq.coprime_iff_not_dvd.mpr hnq).symm.pow_right c
  have htc := (ht.coprime_iff_not_dvd.mpr hnt).symm.pow_right e
  exact (h3c.pow_right b).dvd_of_dvd_mul_right (hqc.dvd_of_dvd_mul_right
    (htc.dvd_of_dvd_mul_right (h3c.dvd_of_dvd_mul_left hd)))

lemma two_requires_large {a b c e q t x : ℕ} (hq : q.Prime) (ht : t.Prime)
    (ha : 2 ≤ a) (hx : x+1 = 2^(a+1))
    (hd : x ∣ 3*(2^a*3^b*q^c*t^e)) : q ∣ x ∨ t ∣ x := by
  by_contra! hn
  have h8 : 8 ∣ 2^(a+1) := Nat.pow_dvd_pow 2 (show 3 ≤ a+1 by omega)
  have hc := (Nat.prime_two.coprime_iff_not_dvd.mpr (show ¬2 ∣ x by omega)).symm.pow_right a
  have hqc := (hq.coprime_iff_not_dvd.mpr hn.1).symm.pow_right c
  have htc := (ht.coprime_iff_not_dvd.mpr hn.2).symm.pow_right e
  have hd3 : x ∣ 3^(b+1) := by
    rw [pow_succ']
    have he : x ∣ 2^a * (3*3^b) * q^c * t^e := by
      simpa only [mul_assoc, mul_left_comm, mul_comm] using hd
    exact hc.dvd_of_dvd_mul_left (hqc.dvd_of_dvd_mul_right (htc.dvd_of_dvd_mul_right he))
  obtain ⟨j,_,hj⟩ := (Nat.dvd_prime_pow Nat.prime_three).mp hd3
  have := three_pow_mod_eight j
  omega

lemma three_requires_large {a b c e q t s : ℕ} (hq : q.Prime) (ht : t.Prime)
    (hb : 2 ≤ b) (hs : 2*s+1 = 3^(b+1))
    (hd : s ∣ 3*(2^a*3^b*q^c*t^e)) : q ∣ s ∨ t ∣ s := by
  by_contra! hn
  have h3 : ¬3 ∣ s := by
    have : 3 ∣ 3^(b+1) := dvd_pow_self 3 (by omega)
    omega
  obtain ⟨i,_,hi⟩ := (Nat.dvd_prime_pow Nat.prime_two).mp
    (two_only hq ht h3 hn.1 hn.2 hd)
  have he : 3^(b+1) = 2^(i+1)+1 := by rw [← hs,hi,pow_succ']
  have := three_pow_eq_two_pow_add_one he
  omega


/-- If 3 occurs to the first power, the last two primes come from two
narrow families. The support sum removes the other possibilities. -/
lemma b_one_pairs {q t c : ℕ} (hq : q.Prime) (ht : t.Prime)
    (hq7 : 7 ≤ q) (hqt : q < t)
    (hw : 2+3+q+t ∣ 3^1*q^c) (hu : 9*(q-1)*(t-1) < 8*q*t) :
    (q = 7 ∧ 37 ≤ t) ∨ (q = 11 ∧ t = 17) := by
  have hoq := hq.eq_two_or_odd
  have hot := ht.eq_two_or_odd
  have hd : q ∣ 2+3+q+t := by
    by_contra hn
    have hd3 := ((hq.coprime_iff_not_dvd.mpr hn).symm.pow_right c).dvd_of_dvd_mul_right hw
    have := Nat.le_of_dvd (by decide : 0 < 3^1) hd3
    omega
  have h5 : ¬5 ∣ 2+3+q+t := by
    intro h
    have := middle_prime Nat.prime_three hq hw (by decide : Nat.Prime 5) h
    omega
  have h17 : q < 17 := by
    by_contra h
    have h1 : 16*q ≤ 17*(q-1) := by omega
    have h2 : 18*t ≤ 19*(t-1) := by omega
    linarith only [Nat.mul_le_mul h1 h2,hu,Nat.zero_le ((q-1)*(t-1))]
  have h9 : q ≠ 9 := by rintro rfl; exact (by decide : ¬ Nat.Prime 9) hq
  have h15 : q ≠ 15 := by rintro rfl; exact (by decide : ¬ Nat.Prime 15) hq
  have h9t : t ≠ 9 := by rintro rfl; exact (by decide : ¬ Nat.Prime 9) ht
  have h21t : t ≠ 21 := by rintro rfl; exact (by decide : ¬ Nat.Prime 21) ht
  have he : q = 7 ∨ q = 11 ∨ q = 13 := by omega
  rcases he with rfl | rfl | rfl <;> omega

lemma b_one_impossible {q t a c x : ℕ} (hq : q.Prime) (ht : t.Prime)
    (hq7 : 7 ≤ q) (hqt : q < t) (ha : 2 ≤ a) (hx : x+1 = 2^(a+1))
    (hw : 2+3+q+t ∣ 3^1*q^c) (hd : q ∣ x ∨ t ∣ x)
    (hu : (x+1)*(8+1)*(q-1)*(t-1) < x*8*q*t)
    (hl : x*8*(q+1)*(t+1) ≤ (x+1)*(8+1)*q*t)
    (hl' : x*8*(q+1) < (x+1)*(8+1)*q) : False := by
  have hu' : 9*(q-1)*(t-1) < 8*q*t := by
    apply Nat.lt_of_mul_lt_mul_left (a := x)
    linarith only [hu,Nat.zero_le ((q-1)*(t-1))]
  have hp := b_one_pairs hq ht hq7 hqt hw hu'
  have hx64 : x+1 < 64 := by
    rcases hp with ⟨rfl,_⟩ | ⟨rfl,rfl⟩ <;> omega
  have ha4 : a ≤ 4 := by
    by_contra h
    have : 2^6 ≤ 2^(a+1) := Nat.pow_le_pow_right (by decide) (by omega)
    omega
  have hx' : x = 7 ∨ x = 15 ∨ x = 31 := by
    interval_cases a <;> omega
  rcases hp with ⟨rfl,ht37⟩ | ⟨rfl,rfl⟩
  · have htx : ¬t ∣ x := by
      intro h
      have := Nat.le_of_dvd (show 0 < x by omega) h
      omega
    have h7 : x = 7 := by omega
    subst x
    omega
  · omega


lemma force_mersenne {q t x y : ℕ} (hq7 : 7 ≤ q) (hqt : q < t)
    (hx : 0 < x) (ho : x%2 = 1) (hy : 2*q ≤ y) (hd : q ∣ x ∨ t ∣ x)
    (hl : x*y*(q+1)*(t+1) ≤ (x+1)*(y+1)*q*t)
    (hl' : x*y*(q+1) < (x+1)*(y+1)*q) : x = q := by
  have hxt : x < t := by
    by_contra h
    have h1 : (x+1)*t ≤ x*(t+1) := by linarith only [h]
    have h2 : (y+1)*q < y*(q+1) := by linarith only [hy,hq7]
    have hh := Nat.mul_lt_mul_of_pos_left h2 (show 0 < (x+1)*t from Nat.mul_pos (by omega) (by omega))
    have hh' := Nat.mul_le_mul_right (y*(q+1)) h1
    linarith only [hh,hh',hl]
  have hx3 : x < 3*q := by
    by_contra h
    have h1 : 3*q*(x+1) ≤ (3*q+1)*x := by linarith only [h]
    have h2 : 2*q*(y+1) ≤ (2*q+1)*y := by linarith only [hy]
    have h3 : (3*q+1)*(2*q+1) ≤ 6*q*(q+1) := by linarith only [hq7]
    have h4 := Nat.mul_le_mul_right (x*y) h3
    have h5 := Nat.mul_lt_mul_of_pos_left hl' (show 0 < 6*q by omega)
    linarith only [h4,h5,Nat.mul_le_mul h1 h2]
  have hdq := hd.resolve_right (fun h => (Nat.not_le.mpr hxt) (Nat.le_of_dvd hx h))
  obtain ⟨j,hj⟩ := hdq
  have hj3 : j < 3 := by
    by_contra h
    have := Nat.mul_le_mul_left q (show 3 ≤ j by omega)
    omega
  interval_cases j <;> omega

lemma mersenne_residue {a q : ℕ} (hq : q.Prime) (hq7 : 7 ≤ q) (ha : q+1 = 2^(a+1)) :
    q%3 = 1 := by
  have h3 : ¬3 ∣ q := fun h => by
    have := (Nat.prime_dvd_prime_iff_eq Nat.prime_three hq).mp h
    omega
  have h3' : ¬3 ∣ 2^(a+1) :=
    fun h => (by decide : ¬3 ∣ 2) (Nat.prime_three.dvd_of_dvd_pow h)
  omega

lemma mersenne_support {b c q t : ℕ} (hq : q.Prime) (ht : t.Prime)
    (hq7 : 7 ≤ q) (hqt : q < t) (hr : q%3 = 1) (hw : 2+3+q+t ∣ 3^b*q^c) :
    2 ≤ c ∧ q^2 ≤ 2+3+q+t := by
  have hn3 : ¬3 ∣ 2+3+q+t := by
    intro hd
    have h3 : 3 ∣ t := by omega
    have := (Nat.prime_dvd_prime_iff_eq Nat.prime_three ht).mp h3
    omega
  have hd := ((Nat.prime_three.coprime_iff_not_dvd.mpr hn3).symm.pow_right b).dvd_of_dvd_mul_left hw
  obtain ⟨j,hjc,hj⟩ := (Nat.dvd_prime_pow hq).mp hd
  have hj2 : 2 ≤ j := by
    by_contra h
    have : q^j ≤ q^1 := Nat.pow_le_pow_right hq.pos (by omega)
    rw [pow_one] at this
    omega
  exact ⟨hj2.trans hjc,by rw [hj]; exact Nat.pow_le_pow_right hq.pos hj2⟩

lemma sigma_prime_pow_ge_three {p c : ℕ} (hp : p.Prime) (hc : 2 ≤ c) :
    (p^2+p+1)*p^c ≤ p^2*σ 1 (p^c) := by
  have hm := mul_sigma_prime_pow (e := c) hp
  rw [pow_succ'] at hm
  have hs : p-1+1 = p := Nat.sub_add_cancel hp.one_le
  have h3 : (p-1)*(p^2+p+1)+1 = p^3 := by
    linarith only [congrArg (fun r => r*(p^2+p+1)) hs]
  have hp2 := Nat.pow_le_pow_right hp.pos hc
  apply Nat.le_of_mul_le_mul_left _ (show 0 < p-1 by have := hp.two_le; omega)
  linarith only [congrArg (fun r => r*p^c) h3,congrArg (fun r => p^2*r) hm,hp2]


lemma large_b_upper {q t y c e : ℕ} (hq : q.Prime) (ht : t.Prime)
    (hc : 2 ≤ c) (he : 1 ≤ e) (hy : 0 < y)
    (h : q*y*σ 1 (q^c)*σ 1 (t^e) = (q+1)*(y+1)*q^c*t^e) :
    y < q^2+q := by
  have hp := hq.pos
  have htp := ht.pos
  have ht1 : 1 < t^e := by
    have ht2 : t^1 ≤ t^e := Nat.pow_le_pow_right ht.pos he
    rw [pow_one] at ht2
    exact lt_of_lt_of_le ht.one_lt ht2
  have h1 : (q^2+q+1)*q^c*t^e < q^2*σ 1 (q^c)*σ 1 (t^e) := by
    exact (Nat.mul_lt_mul_of_pos_left (strict_sigma ht1) (by positivity)).trans_le
      (Nat.mul_le_mul_right _ (sigma_prime_pow_ge_three hq hc))
  have h2 := Nat.mul_lt_mul_of_pos_left h1 (Nat.mul_pos hp hy)
  have h3 := congrArg (fun u => q^2*u) h
  have h4 : q*(y*(q^2+q+1))*q^c*t^e < q*(q*(q+1)*(y+1))*q^c*t^e := by
    linarith only [h2,h3]
  have h5 := Nat.lt_of_mul_lt_mul_left (Nat.lt_of_mul_lt_mul_right
    (Nat.lt_of_mul_lt_mul_right h4))
  linarith only [h5]

lemma large_b_lower {q t y : ℕ} (hq7 : 7 ≤ q) (hqt : q < t)
    (hwt : q^2 ≤ 2+3+q+t)
    (hu : (q+1)*(y+1)*(q-1)*(t-1) < q*y*q*t) :
    q^2 < 3*(y+1) := by
  have hq1 : q-1+1 = q := by omega
  have ht1 : t-1+1 = t := by omega
  have hq2 : (q+1)*(q-1)+1 = q^2 := by
    linarith only [congrArg (fun z => (q+1)*z) hq1]
  have hh : q^2*t < (y+1)*(q^2+t) := by
    linarith only [hu,congrArg (fun z => z*(y+1)*(t-1)) hq2,
      congrArg (fun z => z*q^2*(y+1)) ht1,congrArg (fun z => z*(y+1)) ht1,
      Nat.zero_le y]
  have hq2t : q^2+t ≤ 3*t := by nlinarith only [Nat.mul_le_mul_left q hq7,hwt,hq7]
  apply Nat.lt_of_mul_lt_mul_right (a := t)
  linarith only [hh,Nat.mul_le_mul_left (y+1) hq2t]

lemma proper_divisor_mod_three {x d : ℕ} (hxi : x%3=1) (hdi : d%3=1)
    (hd : d ∣ x) (h : d < x) : 4*d ≤ x := by
  obtain ⟨j,hj⟩ := hd
  have hr : j%3=1 := by
    rw [hj,Nat.mul_mod,hdi,one_mul,Nat.mod_mod] at hxi
    exact hxi
  have hj1 : 1 < j := by
    by_contra hn
    have := Nat.mul_le_mul_left d (show j ≤ 1 by omega)
    omega
  have : d*4 ≤ d*j := Nat.mul_le_mul_left d (by omega)
  omega

lemma large_b_contradiction {a b c e q t s : ℕ} (hq : q.Prime) (ht : t.Prime)
    (hq7 : 7 ≤ q) (hqt : q < t) (hwt : q^2 ≤ 2+3+q+t)
    (hr : q%3=1) (hx : q+1 = 2^(a+1)) (hs : 2*s+1 = 3^(b+1))
    (hds : s ∣ 3*(2^a*3^b*q^c*t^e)) (hd : q ∣ s ∨ t ∣ s)
    (hupper : 2*s < q^2+q) (hlower : q^2 < 3*(2*s+1)) : False := by
  have h7q := Nat.mul_le_mul_left q hq7
  have h3 : 3 ∣ 3^(b+1) := dvd_pow_self 3 (by omega)
  have hsr : s%3=1 := by omega
  have hst : s < t := by nlinarith only [h7q,hq7,hwt,hupper]
  have hdq := hd.resolve_right (fun h => (Nat.not_le.mpr hst) (Nat.le_of_dvd (by omega) h))
  obtain ⟨d,hd'⟩ := hdq
  rw [pow_succ'] at hx
  have hdx : d < 2^a := by
    apply Nat.lt_of_mul_lt_mul_left (a := 2*q)
    linarith only [hupper,hd',congrArg (fun z => q*z) hx]
  have hd0 : 0 < d := by
    by_contra h
    have hz : d=0 := by omega
    rw [hz,mul_zero] at hd'
    omega
  have hdr : d%3=1 := by
    rw [hd',Nat.mul_mod,hr,one_mul,Nat.mod_mod] at hsr
    exact hsr
  have hdd : d ∣ 2^a := by
    have hnq : ¬q ∣ d := fun h => (by omega : ¬q ≤ d) (Nat.le_of_dvd hd0 h)
    have hnt : ¬t ∣ d := fun h => (by omega : ¬t ≤ d) (Nat.le_of_dvd hd0 h)
    have hds' : d ∣ s := by rw [hd']; exact dvd_mul_left _ _
    exact two_only hq ht (by omega) hnq hnt (dvd_trans hds' hds)
  have h4 := proper_divisor_mod_three (by omega) hdr hdd hdx
  have hlim : 4*(2*s) ≤ q*(q+1) := by
    linarith only [Nat.mul_le_mul_left q h4,hd',congrArg (fun z => q*z) hx]
  nlinarith only [hq7,h7q,hlim,hlower]


lemma exclude_three {a b c e q t : ℕ} (hq : q.Prime) (ht : t.Prime)
    (h3q : 3 < q) (hqt : q < t) (ha : 1 ≤ a) (hb : 1 ≤ b) (hc : 1 ≤ c) (he : 1 ≤ e)
    (hw : 2+3+q+t ∣ 3^b*q^c)
    (h : σ 1 (2^a) * σ 1 (3^b) * σ 1 (q^c) * σ 1 (t^e) =
      3 * (2^a * 3^b * q^c * t^e)) : False := by
  let x := σ 1 (2^a)
  let s := σ 1 (3^b)
  let y := 2*s
  have hx : x+1 = 2^(a+1) := sigma_two_pow a
  have hy : y+1 = 3^(b+1) := sigma_three_pow b
  have hxp : 0 < x := by
    have : 2^1 ≤ 2^(a+1) := Nat.pow_le_pow_right (by decide) (by omega)
    omega
  have hyp : 0 < y := by
    have : 3^1 ≤ 3^(b+1) := Nat.pow_le_pow_right (by decide) (by omega)
    omega
  have heq : x*y*σ 1 (q^c)*σ 1 (t^e) = (x+1)*(y+1)*q^c*t^e := exact_three h
  obtain ⟨hu,hl,hl'⟩ := bounds_three hxp hyp hq ht hc he heq
  have ha2 := first_exponent_not_one hq ht h3q hqt ha hx hw hu
  by_cases h5 : q = 5
  · subst q
    exact exclude_second_five ht hqt ha2 hx hy hw hl'
  have hq7 : 7 ≤ q := by have := hq.eq_two_or_odd; omega
  have hdx : x ∣ 3*(2^a*3^b*q^c*t^e) := by
    rw [← h]
    exact dvd_mul_of_dvd_left (dvd_mul_of_dvd_left (dvd_mul_right _ _) _) _
  have hdx' := two_requires_large hq ht ha2 hx hdx
  by_cases hb1 : b = 1
  · rw [hb1] at hw hy
    have hy8 : y = 8 := by omega
    rw [hy8] at hu hl hl'
    exact b_one_impossible hq ht hq7 hqt ha2 hx hw hdx' hu hl hl'
  have hds : s ∣ 3*(2^a*3^b*q^c*t^e) := by
    rw [← h]
    exact dvd_mul_of_dvd_left (dvd_mul_of_dvd_left (dvd_mul_left _ _) _) _
  have hs : 2*s+1 = 3^(b+1) := hy
  have hds' := three_requires_large hq ht (by omega) hs hds
  have hsp : 0 < s := by unfold y at hyp; omega
  have hyq : 2*q ≤ y := by
    apply Nat.mul_le_mul_left
    rcases hds' with d | d
    · exact Nat.le_of_dvd hsp d
    · exact hqt.le.trans (Nat.le_of_dvd hsp d)
  have hx0 : x = q :=
    force_mersenne hq7 hqt hxp (Nat.odd_iff.mp (sigma_two_pow_odd a)) hyq hdx' hl hl'
  rw [hx0] at hx heq hu
  have hr := mersenne_residue hq hq7 hx
  obtain ⟨hc2,hwt⟩ := mersenne_support hq ht hq7 hqt hr hw
  have hupp := large_b_upper hq ht hc2 he hyp heq
  have hlow := large_b_lower hq7 hqt hwt hu
  exact large_b_contradiction hq ht hq7 hqt hwt hr hx hs hds hds' hupp hlow

theorem even_four_impossible {n k : ℕ} (h : IsTerm n) (he : Even n)
    (hcard : n.primeFactors.card = 4) (hk3 : 3 ≤ k) (hk : σ 1 n = k*n) : False := by
  obtain ⟨p,q,t,h2p,hpq,hqt,hS⟩ := ordered_four_even h.1 he hcard
  have m2 : 2 ∈ n.primeFactors := by rw [hS]; simp
  have mp : p ∈ n.primeFactors := by rw [hS]; simp
  have mq : q ∈ n.primeFactors := by rw [hS]; simp
  have mt : t ∈ n.primeFactors := by rw [hS]; simp
  have hp := Nat.prime_of_mem_primeFactors mp
  have hq := Nat.prime_of_mem_primeFactors mq
  have ht := Nat.prime_of_mem_primeFactors mt
  obtain ⟨hn,hs⟩ := data_four h.1 h2p hpq hqt hS
  have hw := middle_powers h2p hpq hqt hS h.2.2 hn
  have hprod := hs.symm.trans (hk.trans (congrArg (fun u => k*u) hn))
  have hu := four_ratio_bound hp hq ht hprod
  obtain ⟨rfl,hp'⟩ := four_only_possible hp hq ht h2p hpq hqt hk3 hu hw
  rcases hp' with rfl | ⟨rfl,rfl,rfl⟩
  · exact exclude_three hq ht hpq hqt (support_exponent m2) (support_exponent mp)
      (support_exponent mq) (support_exponent mt) hw hprod
  · exact exclude_five hw hprod


/-- The exact initial segment when measured by the number of distinct
prime factors. The two concrete terms are checked in both directions. -/
theorem small_support_three_iff (n : ℕ) :
    IsTerm n ∧ n.primeFactors.card ≤ 3 ↔ n = 120 ∨ n = 672 := by
  constructor
  · rintro ⟨ht, hc⟩
    obtain ⟨k,hk⟩ := ht.2.1
    have h2 := index_ge_two ht hk
    by_cases h : k = 2
    · subst k
      rcases Nat.even_or_odd n with he | ho
      · exact False.elim (even_perfect_not_dvd n he ht.1 hk ht.2.2)
      · have := odd_only_large ho ht hk
        omega
    · exact (carmichael n k (term_gt_one ht) (by omega) hc hk).2
  · rintro (rfl | rfl)
    · exact accepted_120
    · exact accepted_672

theorem term_not_squarefree {n : ℕ} (ht : IsTerm n) : ¬ Squarefree n := by
  intro hs
  obtain ⟨k,hk⟩ := ht.2.1
  have h6 := squarefree_le_six n hs ht.1 ⟨k, by rw [hk, mul_comm]⟩
  have hc : n.primeFactors.card ≤ 3 := by
    have hsub : n.primeFactors ⊆ ({2,3,5} : Finset ℕ) := by
      intro p hp
      have hpp := Nat.prime_of_mem_primeFactors hp
      have hpl := hpp.two_le
      have hpu := (Nat.le_of_dvd ht.1 (Nat.dvd_of_mem_primeFactors hp)).trans h6
      interval_cases p <;> first | decide | norm_num at hpp
    exact (Finset.card_le_card hsub).trans (by decide)
  have := (small_support_three_iff n).mp ⟨ht,hc⟩
  omega

theorem no_support_four {n : ℕ} (ht : IsTerm n) : n.primeFactors.card ≠ 4 := by
  intro h4
  rcases Nat.even_or_odd n with he | ho
  · obtain ⟨k,hk⟩ := ht.2.1
    have h2 := index_ge_two ht hk
    have hne : k ≠ 2 := by
      rintro rfl
      exact even_perfect_not_dvd n he ht.1 hk ht.2.2
    exact even_four_impossible ht he h4 (by omega) hk
  · have := Nat.odd_iff.mp (support_odd ho ht.2.2)
    omega

/-- Exact classification with at most four distinct primes. -/
theorem small_support_iff (n : ℕ) :
    IsTerm n ∧ n.primeFactors.card ≤ 4 ↔ n = 120 ∨ n = 672 := by
  constructor
  · rintro ⟨ht,hc⟩
    have := no_support_four ht
    exact (small_support_three_iff n).mp ⟨ht,by omega⟩
  · intro h
    obtain ⟨ht,hc⟩ := (small_support_three_iff n).mpr h
    exact ⟨ht,by omega⟩

/-- The lower bound of five for the remaining even terms is attained. -/
theorem accepted_32760 : IsTerm 32760 ∧ (32760 : ℕ).primeFactors.card = 5 := by
  have h : (32760 : ℕ) = 2^3*3^2*5*7*13 := by decide
  have hf : (32760 : ℕ).primeFactors = {2,3,5,7,13} := by
    rw [h,Nat.primeFactors_mul (by decide) (by decide),
      Nat.primeFactors_mul (by decide) (by decide),Nat.primeFactors_mul (by decide) (by decide),
      Nat.primeFactors_mul (by decide) (by decide),Nat.primeFactors_pow 2 (by decide),
      Nat.primeFactors_pow 3 (by decide), Nat.prime_two.primeFactors,Nat.prime_three.primeFactors,
      (by decide : Nat.Prime 5).primeFactors,(by decide : Nat.Prime 7).primeFactors,
      (by decide : Nat.Prime 13).primeFactors]
    decide
  refine ⟨⟨by decide, ⟨4, ?_⟩, ?_⟩, ?_⟩
  · rw [h,isMultiplicative_sigma.map_mul_of_coprime (by decide),
      isMultiplicative_sigma.map_mul_of_coprime (by decide),
      isMultiplicative_sigma.map_mul_of_coprime (by decide),
      isMultiplicative_sigma.map_mul_of_coprime (by decide)]
    decide +kernel
  · unfold sumPrimeFactors
    rw [hf]
    decide +kernel
  · rw [hf]
    decide

-- Proposition from reductions/oeis-a114887.R1.H2.R1.lean, H1.
-- Credit: @kimihiro64 for the statement of this leaf.
theorem three_support_leaf :
  {n : ℕ | Even n ∧ ¬ Squarefree n ∧ σ 1 n ≠ 2 * n ∧ IsTerm n ∧
    ∃ p q : ℕ, 2 < p ∧ p < q ∧ n.primeFactors = {2, p, q} ∧
      (q ∣ sumPrimeFactors n → q = p + 2)}.Finite := by
  have hf : ({120,672} : Set ℕ).Finite := (Set.finite_singleton 672).insert 120
  apply hf.subset
  intro n hn
  obtain ⟨_,_,_,ht,p,q,hp,hq,hS,_⟩ := hn
  have hc : n.primeFactors.card ≤ 4 := by
    rw [hS, Finset.card_insert_of_notMem (by simp; omega),
      Finset.card_insert_of_notMem (by simp; omega), Finset.card_singleton]
    decide
  simpa only [Set.mem_insert_iff, Set.mem_singleton_iff] using (small_support_iff n).mp ⟨ht,hc⟩

/-- Remaining odd terms have an odd number of distinct prime factors,
at least five, and have a repeated factor. -/
def H1 : Prop :=
  {n : ℕ | IsTerm n ∧ Odd n ∧ ¬ Squarefree n ∧
    Odd n.primeFactors.card ∧ 5 ≤ n.primeFactors.card}.Finite

/-- Every remaining even term has at least five distinct prime
divisors, a repeated divisor, and index at least three. -/
def H2 : Prop :=
  {n : ℕ | IsTerm n ∧ Even n ∧ ¬ Squarefree n ∧ 5 ≤ n.primeFactors.card ∧
    ∃ k : ℕ, 3 ≤ k ∧ σ 1 n = k * n}.Finite

theorem main : H1 → H2 → type_of% @OMA.S_oeis_a114887.main := by
  intro h1 h2
  have hf : ({120,672} : Set ℕ).Finite := (Set.finite_singleton 672).insert 120
  apply ((h1.union h2).union hf).subset
  intro n hn
  have ht : IsTerm n := hn
  by_cases hs : n.primeFactors.card ≤ 4
  · right
    simpa only [Set.mem_insert_iff, Set.mem_singleton_iff] using (small_support_iff n).mp ⟨ht,hs⟩
  left
  have hsq := term_not_squarefree ht
  rcases Nat.even_or_odd n with he | ho
  · obtain ⟨k,hk⟩ := ht.2.1
    have h2k := index_ge_two ht hk
    have hne : k ≠ 2 := by
      rintro rfl
      exact even_perfect_not_dvd n he ht.1 hk ht.2.2
    right
    exact ⟨ht, he, hsq, by omega, ⟨k, by omega, hk⟩⟩
  · have hoc := support_odd ho ht.2.2
    left
    exact ⟨ht, ho, hsq, hoc, by rw [Nat.odd_iff] at hoc; omega⟩

end OMA.R_oeis_a114887_R2
