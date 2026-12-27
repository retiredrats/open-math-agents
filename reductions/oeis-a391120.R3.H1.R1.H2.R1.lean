import OMAReductions.R_oeis_a391120_R3_H1_R1

/-!
# Restricting the first nonzero place above 25
Source: https://oeis.org/A391120
Credit: @retiredrats
The finite extension argument builds on the sieve of @PythonProgrammer77
in the imported reduction, with the lifting method credited there to
@Cameron-Lyons and the block decomposition of @Zac0dev.

The original simultaneous tests force the last two digits to be 25.
Write a = 25 + P*u with P = 10^s and u not a multiple of ten.
For s at least 9, the block starting at P gives linear tests on u.
If 1408000*u < P the next quadratic block has no incoming carry,
and a second nine-position certificate eliminates every possible u.
-/

namespace OMA.R_oeis_a391120_R3_H1_R1_H2_R1

open OMA.R_oeis_a391120_R3_H1_R1

set_option maxRecDepth 20000 in
set_option maxHeartbeats 0 in
private lemma tree (u : ℕ) (le : u%10 ≠ 0)
    (T : ℕ → ℕ → Bool)
    (seen : ∀ j < 9, T j (u%10^(j+1)) = true)
    (cert :
      let walk := Nat.rec (motive := fun _ => List ℕ) [0] (fun j l =>
        (l.flatMap fun x => (List.range 10).map fun d => x + 10^j*d).filter
          (fun y => y%10 != 0 && T j y))
      walk 9 = []) : False := by
  let walk := Nat.rec (motive := fun _ => List ℕ) [0] (fun j l =>
      (l.flatMap fun x => (List.range 10).map fun d => x + 10^j*d).filter
        (fun y => y%10 != 0 && T j y))
  have h : ∀ s ≤ 9, u%10^s ∈ walk s := by
    intro s
    induction s with
    | zero => simp [walk, Nat.mod_one]
    | succ j ih =>
      intro hs
      change _ ∈ ((_ : List ℕ).filter (fun y => y%10 != 0 && T j y))
      apply List.mem_filter.mpr
      constructor
      · refine List.mem_flatMap.mpr ⟨_, ih (by omega), ?_⟩
        refine List.mem_map.mpr ⟨u / 10^j % 10, List.mem_range.mpr (by omega), ?_⟩
        rw [pow_succ, Nat.mod_mul]
      · rw [Bool.and_eq_true]
        refine ⟨?_, seen j hs⟩
        simp only [pow_succ, Nat.mod_mul_left_mod, bne_iff_ne]
        exact le
  have hc : walk 9 = [] := cert
  have hm := h 9 le_rfl
  rw [hc] at hm
  exact List.not_mem_nil hm

private lemma digit {u j : ℕ} (k m n : ℕ) :
    k * (u % 10^(j+1))^m * n / 10^j % 10 = k*u^m*n / 10^j % 10 :=
  sameDigit ((((Nat.mod_modEq u (10^(j+1))).pow m).mul_left k).mul_right n)

set_option maxRecDepth 20000 in
set_option maxHeartbeats 0 in
private lemma low (u : ℕ) (le : u%10 ≠ 0)
    (h : ∀ k ≤ 11, ∀ j < 9, k*u*2^(k-1) / 10^j % 10 ≠ 9 ∧
      k.choose 2*u^2*2^(k-2) / 10^j % 10 ≠ 9 ∧ k.choose 3*u^3*2^(k-3) / 10^j % 10 ≠ 9) :
    u % 100 = 25 := by
  by_contra ha
  apply tree u le (fun j x => (j == 0 || x % 100 != 25) &&
    (List.range 12).all fun k => k*x*2^(k-1)/10^j%10 != 9 &&
      k.choose 2*x^2*2^(k-2)/10^j%10 != 9 &&
      k.choose 3*x^3*2^(k-3)/10^j%10 != 9)
  · intro j hj
    rw [Bool.and_eq_true]
    constructor
    · by_cases h0 : j = 0
      · simp [h0]
      have eq : (u%10^(j+1))%100 = u%100 :=
        Nat.mod_mod_of_dvd _ (show 10^2 ∣ 10^(j+1) from pow_dvd_pow 10 (by omega))
      simp [eq, ha]
    · rw [List.all_eq_true]
      intro k hk
      obtain ⟨a,b,c⟩ := h k (by have := List.mem_range.mp hk; omega) j hj
      have eq := digit (u:=u) (j:=j) k 1 (2^(k-1))
      simp only [pow_one] at eq
      simp only [Bool.and_eq_true, bne_iff_ne, eq, digit]
      exact ⟨⟨a,b⟩,c⟩
  · decide +kernel

set_option maxRecDepth 20000 in
set_option maxHeartbeats 0 in
private lemma narrow (u : ℕ) (le : u%10 ≠ 0)
    (h : ∀ k ≤ 11, ∀ j < 9, k*u*2^(k-1) / 10^j % 10 ≠ 9 ∧
      (50*k.choose 2)*u*2^(k-2) / 10^j % 10 ≠ 9 ∧
      (1875*k.choose 3)*u*2^(k-3) / 10^j % 10 ≠ 9 ∧
      k.choose 2*u^2*2^(k-2) / 10^j % 10 ≠ 9) : False := by
  apply tree u le (fun j x => (List.range 12).all fun k =>
      k*x*2^(k-1)/10^j%10 != 9 &&
      (50*k.choose 2)*x*2^(k-2)/10^j%10 != 9 &&
      (1875*k.choose 3)*x*2^(k-3)/10^j%10 != 9 &&
      k.choose 2*x^2*2^(k-2)/10^j%10 != 9)
  · intro j hj
    rw [List.all_eq_true]
    intro k hk
    obtain ⟨a,b,c,d⟩ := h k (by have := List.mem_range.mp hk; omega) j hj
    have e (m n : ℕ) : m*(u%10^(j+1))*n/10^j%10 = m*u*n/10^j%10 := by
      simpa only [pow_one] using digit (u:=u) (j:=j) m 1 n
    simp only [Bool.and_eq_true, bne_iff_ne, e, digit]
    exact ⟨⟨⟨a,b⟩,c⟩,d⟩
  · decide +kernel

private lemma readBlock (t x y z s j : ℕ) (e : t = x + 10^s*(y+10^s*z))
    (hx : x < 10^s) (hj : j < s) :
    t / 10^(s+j) % 10 = y / 10^j % 10 := by
  rw [pow_add, ← Nat.div_div_eq_div_mul, e, Nat.add_mul_div_left _ _ (by positivity),
    Nat.div_eq_of_lt hx, zero_add]
  apply sameDigit
  exact (show y + 10^s*z ≡ y [MOD 10^s] by
    rw [add_comm]; exact Nat.ModEq.modulus_mul_add).of_dvd (pow_dvd_pow 10 hj)

private lemma size_coeff (k : ℕ) (hk : k ≤ 11) :
    k*2^(k-1) ≤ 11264 ∧ k.choose 2*2^(k-2) ≤ 28160 ∧ k.choose 3*2^(k-3) ≤ 42240 := by
  have f : ∀ i : Fin 12, i.val*2^(i.val-1) ≤ 11264 ∧
      i.val.choose 2*2^(i.val-2) ≤ 28160 ∧ i.val.choose 3*2^(i.val-3) ≤ 42240 := by
    decide +kernel
  exact f ⟨k,by omega⟩

private lemma split10 (v : ℕ) (p : 0 < v) :
    ∃ t u : ℕ, u%10 ≠ 0 ∧ v = 10^t*u := by
  induction v using Nat.strong_induction_on with
  | h v ih =>
    by_cases hz : v%10 = 0
    · obtain ⟨t,u,hu,e⟩ := ih (v/10) (by omega) (by omega)
      refine ⟨t+1,u,hu,?_⟩
      rw [pow_succ, mul_comm (10^t), mul_assoc, ← e]
      omega
    exact ⟨0,v,hz,by simp⟩

set_option maxHeartbeats 1400000 in
private lemma derivatives (u s r : ℕ) (hs : 9 ≤ s)
    (hu : u % 10 ≠ 0)
    (hq : 28160*(25 + 10^s*u)^2 < 10^r)
    (miss : ∀ k ≤ 11, ∀ j < r, k*(25+10^s*u)*2^(k-1) / 10^j % 10 ≠ 9 ∧
      k.choose 2*(25+10^s*u)^2*2^(k-2) / 10^j % 10 ≠ 9 ∧
      k.choose 3*(25+10^s*u)^3*2^(k-3) / 10^j % 10 ≠ 9) :
    10^s ≤ 1408000*u ∧
    ∀ k ≤ 11, ∀ j < 9, k*u*2^(k-1) / 10^j % 10 ≠ 9 ∧
      (50*k.choose 2)*u*2^(k-2) / 10^j % 10 ≠ 9 ∧
      (1875*k.choose 3)*u*2^(k-3) / 10^j % 10 ≠ 9 := by
  have ps : 10^9 ≤ 10^s := Nat.pow_le_pow_right (by decide) hs
  have hu' : 1 ≤ u := by omega
  have h2 : s+s < r := by
    apply (Nat.pow_lt_pow_iff_right (by decide : 1 < 10)).mp
    rw [pow_add]
    have h0 : 10^s ≤ 25 + 10^s*u := by
      have := Nat.mul_le_mul_left (10^s) hu'
      simpa only [mul_one] using this.trans (Nat.le_add_left _ 25)
    have hi := Nat.pow_le_pow_left h0 2
    rw [sq (10^s)] at hi
    omega
  have core : ∀ k ≤ 11, ∀ j < 9, k*u*2^(k-1) / 10^j % 10 ≠ 9 ∧
      (50*k.choose 2)*u*2^(k-2) / 10^j % 10 ≠ 9 ∧
      (1875*k.choose 3)*u*2^(k-3) / 10^j % 10 ≠ 9 := by
    intro k hk j hj
    obtain ⟨hl,hq',hc⟩ := size_coeff k hk
    obtain ⟨a,b,c⟩ := miss k hk (s+j) (by omega)
    rw [readBlock _ (25*(k*2^(k-1))) (k*u*2^(k-1)) 0 s j
        (by ring) (by omega) (by omega)] at a
    rw [readBlock _ (625*(k.choose 2*2^(k-2))) ((50*k.choose 2)*u*2^(k-2))
        (k.choose 2*u^2*2^(k-2)) s j (by ring) (by omega) (by omega)] at b
    rw [readBlock _ (15625*(k.choose 3*2^(k-3))) ((1875*k.choose 3)*u*2^(k-3))
        (k.choose 3*2^(k-3)*(75*u^2+10^s*u^3)) s j (by ring) (by omega) (by omega)] at c
    exact ⟨a,b,c⟩
  refine ⟨?_, core⟩
  by_contra! short
  apply narrow u hu
  intro k hk j hj
  obtain ⟨a,b,c⟩ := core k hk j hj
  refine ⟨a,b,c,?_⟩
  let q := k.choose 2*2^(k-2)
  have hq' : q ≤ 28160 := (size_coeff k hk).2.1
  have qsmall : q*50*u < 10^s :=
    lt_of_le_of_lt (Nat.mul_le_mul_right _ (show q*50 ≤ 1408000 by omega)) short
  have h1 : q*(25+10^s*u)^2 / 10^s = q*50*u + 10^s*(k.choose 2*u^2*2^(k-2)) := by
    rw [show q*(25+10^s*u)^2 = q*625 + 10^s*(q*50*u + 10^s*(k.choose 2*u^2*2^(k-2)))
        by unfold q; ring, Nat.add_mul_div_left _ _ (by positivity),
        Nat.div_eq_of_lt (show q*625 < 10^s by omega), zero_add]
  have allpos : q*(25+10^s*u)^2 / 10^(s+(s+j)) % 10 ≠ 9 := by
    by_cases h : s+(s+j) < r
    · rw [show q*(25+10^s*u)^2 = k.choose 2*(25+10^s*u)^2*2^(k-2) by unfold q; ring]
      exact (miss k hk _ h).2.1
    have ht := lt_of_le_of_lt (Nat.mul_le_mul_right ((25+10^s*u)^2) hq') hq
    rw [Nat.div_eq_of_lt (ht.trans_le (Nat.pow_le_pow_right (by decide) (by omega)))]
    decide
  rw [pow_add 10 s (s+j), ← Nat.div_div_eq_div_mul, h1, pow_add, ← Nat.div_div_eq_div_mul,
      Nat.add_mul_div_left _ _ (by positivity), Nat.div_eq_of_lt qsmall, zero_add] at allpos
  exact allpos

/-- A nonzero digit occurs between the hundreds and the hundred-millions. -/
def H1 : Prop :=
  ∀ a r : ℕ, a % 100 = 25 → a % 1000000000 ≠ 25 →
    0 < r → 28160*a^2 < 10^r → 1000*10^r ≤ a^3 →
    (∀ k ≤ 11, ∀ j < r, k*a*2^(k-1) / 10^j % 10 ≠ 9 ∧
      k.choose 2*a^2*2^(k-2) / 10^j % 10 ≠ 9 ∧
      k.choose 3*a^3*2^(k-3) / 10^j % 10 ≠ 9) →
    ∃ k ≤ 11, 9 ∈ Nat.digits 10 ((2+10^r*a)^k / (10^r)^4)

/-- A longer zero gap must have a large upper part. Its first nine digits
obey three families of simultaneous linear tests. -/
def H2 : Prop :=
  ∀ s u r : ℕ, 9 ≤ s → u % 10 ≠ 0 → 10^s ≤ 1408000*u →
    (∀ k ≤ 11, ∀ j < 9, k*u*2^(k-1) / 10^j % 10 ≠ 9 ∧
      (50*k.choose 2)*u*2^(k-2) / 10^j % 10 ≠ 9 ∧
      (1875*k.choose 3)*u*2^(k-3) / 10^j % 10 ≠ 9) →
    let a := 25+10^s*u
    0 < r → 28160*a^2 < 10^r → 1000*10^r ≤ a^3 →
    (∀ k ≤ 11, ∀ j < r, k*a*2^(k-1) / 10^j % 10 ≠ 9 ∧
      k.choose 2*a^2*2^(k-2) / 10^j % 10 ≠ 9 ∧
      k.choose 3*a^3*2^(k-3) / 10^j % 10 ≠ 9) →
    ∃ k ≤ 11, 9 ∈ Nat.digits 10 ((2+10^r*a)^k / (10^r)^4)

theorem main : H1 → H2 → OMA.R_oeis_a391120_R3_H1_R1.H2 := by
  intro h1 h2 a r hr ha hq hc miss
  have big : 28160000 < a := by
    by_contra! hh
    have h := Nat.mul_le_mul_right (a^2) hh
    rw [← pow_succ'] at h
    change a^3 ≤ 28160000*a^2 at h
    omega
  have r9 : 9 ≤ r := by
    by_contra! h
    have hx := Nat.pow_le_pow_right (by decide : 0 < 10) h.le
    have hy := Nat.pow_le_pow_left big.le 2
    norm_num at hx hy
    omega
  have suf := low a ha (fun k hk j hj => miss k hk j (by omega))
  by_cases he : a % 1000000000 = 25
  · obtain ⟨t,u,hu,eq⟩ := split10 (a / 1000000000) (by
      have e := Nat.mod_add_div a 1000000000
      omega)
    have ea : a = 25 + 10^(9+t)*u := by
      have e := Nat.mod_add_div a 1000000000
      rw [he,eq] at e
      rw [pow_add, mul_assoc]
      exact e.symm
    subst a
    obtain ⟨bd,der⟩ := derivatives u (9+t) r (by omega) hu hq miss
    exact h2 (9+t) u r (by omega) hu bd der hr hq hc miss
  · exact h1 a r suf he hr hq hc miss

end OMA.R_oeis_a391120_R3_H1_R1_H2_R1
