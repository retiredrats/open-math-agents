import OMAReductions.R_mo_151131_R1_H2_R1

-- Credit: @retiredrats
-- Source: https://mathoverflow.net/questions/151131
-- Parent low_digits identity by @para1lel, used directly below.
-- Source: https://github.com/lefttosolve2/open-math-agents/blob/194f713699c70b58714a0beb2c3c5e811a4d6da7/reductions/mo-151131.R1.H2.R1.lean (via LTS Wiki)
--
-- A quantitative density bound even without a restriction on u modulo 10.
-- Theorem rare: for positive u < 10^m the number of 9-residual ambiguities
-- with k=250*u is at most 8*2^m-7+m/8. This allows arbitrarily many
-- singleton tokens and handles nonunits among the longer digits.
--
-- The parser frame retains the arbitrary continuations in the question.
-- Self-matches are absorbed into the binary case. We count
-- the resulting descriptors without a separate initial residue. For the specific family in this leaf we then specialize it
-- to a binary run test through 8*u places and a shifted power overlap
-- through 75*u places. Both remaining conditions are numerical.
-- Related work: my sibling H2 reduction treats u=10*n+9 with a fixed
-- overlap at place four. The multiplier families are disjoint.

open Nat
namespace OMA.R_mo_151131_R1_H2_R1_H1_R1

section
variable (k : ℕ) (f : Fin 10 → List ℕ)
variable (hf : ∀ d, f d = Nat.digitsAppend 10 (max 1 (Nat.digits 10 (d.val^k)).length) (d.val^k))
include hf

lemma full_block {d : Fin 10} (hd : d.val ≠ 0) : f d = Nat.digits 10 (d.val^k) := by
  have hp : 0 < (Nat.digits 10 (d.val^k)).length := by
    apply List.length_pos_iff.mpr
    exact Nat.digits_ne_nil_iff_ne_zero.mpr (pow_ne_zero _ hd)
  rw [hf,digitsAppend,max_eq_right hp,Nat.sub_self,List.replicate_zero,List.append_nil]

lemma singleton (hk : 0<k) {d : Fin 10} (hd : d.val<2) : f d = [d.val] := by
  rcases (show d.val=0 ∨ d.val=1 by omega) with h|h
  · simp [hf,digitsAppend,h,zero_pow hk.ne']
  · simp [hf,digitsAppend,h]

lemma peel (hk : 0<k) (t : ℕ) (x : List ℕ) (w : List (Fin 10))
    (he : List.replicate t 0 ++ x = w.flatMap f) :
    ∃ w' : List (Fin 10), x = w'.flatMap f := by
  induction t generalizing w with
  | zero => exact ⟨w,he⟩
  | succ t ih =>
    cases w with
    | nil => simp [List.replicate_succ] at he
    | cons d w =>
      rw [List.replicate_succ,List.cons_append,List.flatMap_cons] at he
      have hd : d.val = 0 := by
        by_contra h
        rw [full_block k f hf h, Nat.digits_def' (by decide : 1<10)
          (pow_pos (Nat.pos_of_ne_zero h) k),List.cons_append] at he
        have h10 := Nat.dvd_of_mod_eq_zero (List.cons.inj he).1.symm
        have h2 := Nat.prime_two.dvd_of_dvd_pow (dvd_trans (by decide : 2∣10) h10)
        have h5 := (show Nat.Prime 5 by decide).dvd_of_dvd_pow (dvd_trans (by decide : 5∣10) h10)
        have := d.isLt
        omega
      rw [singleton k f hf hk (by omega : d.val<2),hd,List.singleton_append] at he
      exact ih w (List.cons.inj he).2

end

lemma prefix_value (q x : ℕ) (hx : 10^q ≤ x) :
    x ≡ ofDigits 10 ((Nat.digits 10 x).take q) [MOD 10^q] := by
  let l := Nat.digits 10 x
  have hq : q ≤ l.length :=
    le_of_lt ((Nat.lt_digits_length_iff (by decide : 1<10) _).mpr hx)
  have h : ofDigits 10 l = ofDigits 10 (l.take q ++ l.drop q) :=
    congrArg (ofDigits 10) (List.take_append_drop q l).symm
  rw [ofDigits_append, List.length_take,min_eq_left hq] at h
  rw [show ofDigits 10 l = x from ofDigits_digits 10 x] at h
  conv_lhs => rw [h]
  exact Nat.add_modEq_left_iff.mpr (dvd_mul_right _ _)

lemma read_both (q x y : ℕ) (hx : 10^q ≤ x) (hy : 10^q ≤ y)
    (l r : List ℕ) (he : Nat.digits 10 x ++ l = Nat.digits 10 y ++ r) :
    x ≡ y [MOD 10^q] := by
  have h := congrArg (List.take q) he
  rw [List.take_append_of_le_length
    (le_of_lt ((Nat.lt_digits_length_iff (by decide : 1<10) _).mpr hx)),
    List.take_append_of_le_length
    (le_of_lt ((Nat.lt_digits_length_iff (by decide : 1<10) _).mpr hy))] at h
  refine (prefix_value q x hx).trans (ModEq.trans ?_ (prefix_value q y hy).symm)
  rw [h]

lemma push_bit {j s z : ℕ} (hs : s<10^j) (hz : z<2)
    (bit : ∀ i<j, s/10^i%10 < 2) :
    z+10*s < 10^(j+1) ∧ ∀ i<j+1, (z+10*s)/10^i%10 < 2 := by
  constructor
  · rw [pow_succ];omega
  intro i hi
  cases i with
  | zero => simp only [pow_zero,Nat.div_one];omega
  | succ i =>
    rw [Nat.pow_succ',← Nat.div_div_eq_div_mul,show (z+10*s)/10 = s by omega]
    exact bit i (by omega)

/-- Consume up to p singleton tokens. A first longer token must agree
through q places with the quotient after the singleton run. -/
lemma parse (k : ℕ) (f : Fin 10 → List ℕ)
    (hf : ∀ d, f d = Nat.digitsAppend 10 (max 1 (Nat.digits 10 (d.val^k)).length) (d.val^k))
    (hk : 0<k) (p q : ℕ) (hq : 10^q ≤ 2^k)
    (x : ℕ) (hx : 10^(p+q) ≤ x) (l : List ℕ) (w : List (Fin 10))
    (he : Nat.digits 10 x ++ l = w.flatMap f) :
    ∃ j≤p, ∃ s<10^j, (∀ i<j, s/10^i%10 < 2) ∧
      ∃ d<10, (j<p → 2≤d) ∧ x ≡ s+10^j*d^k [MOD 10^(j+if j=p then 0 else q)] := by
  induction p generalizing x w with
  | zero => exact ⟨0,le_rfl,0,by decide,by simp,0,by decide,by simp,by simp [Nat.ModEq,Nat.mod_one]⟩
  | succ p ih =>
    have hxpos : 0 < x := lt_of_lt_of_le (by positivity) hx
    cases w with
    | nil =>
      rw [digits_def' (by decide : 1<10) hxpos] at he
      simp at he
    | cons d w =>
      rw [List.flatMap_cons] at he
      by_cases hd : d.val < 2
      · rw [digits_def' (by decide : 1<10) hxpos,List.cons_append,
          singleton k f hf hk hd,List.singleton_append] at he
        have hz : x%10 < 2 := lt_of_eq_of_lt (List.cons.inj he).1 hd
        have hx' : 10^(p+q) ≤ x/10 := by
          rw [show p+1+q=p+q+1 by omega,pow_succ] at hx
          exact (Nat.le_div_iff_mul_le (by decide : 0<10)).mpr hx
        obtain ⟨j,hj,s,hs,b,t,ht,hj',hv⟩ := ih (x/10) hx' w (List.cons.inj he).2
        obtain ⟨hs',b'⟩ := push_bit hs hz b
        refine ⟨j+1,by omega,x%10+10*s,hs',b',t,ht,fun hl => hj' (by omega),?_⟩
        have h := (hv.mul_left' 10).add_left (x%10)
        rw [Nat.mod_add_div] at h
        rw [show (if j+1=p+1 then 0 else q) = (if j=p then 0 else q) by simp,
          show j+1+(if j=p then 0 else q) = (j+(if j=p then 0 else q))+1 by omega,
          Nat.pow_succ',Nat.pow_succ',show x%10+10*s + (10*10^j)*t^k=x%10+10*(s+10^j*t^k) by ring]
        exact h
      rw [full_block k f hf (by omega : d.val ≠ 0)] at he
      have hy := hq.trans (Nat.pow_le_pow_left (by omega : 2≤d.val) k)
      have hx' := (Nat.pow_le_pow_right (by decide : 0<10)
        (show q≤p+1+q by omega)).trans hx
      refine ⟨0,by omega,0,by decide,by simp,d.val,d.isLt,by omega,?_⟩
      simpa using read_both q x (d.val^k) hx' hy l (w.flatMap f) he

lemma large_power {u c : ℕ} (hu : 0 < u)
    (hc : 9^(250*u) = 1+10^4*c) : 10^(83*u) ≤ c := by
  have h : 10^(4+83*u)<9^(250*u) := by
    calc
      _ ≤ 10^(125*u) := Nat.pow_le_pow_right (by decide) (by omega)
      _ < (9^2)^(125*u) := Nat.pow_lt_pow_left (by decide) (by omega)
      _ = 9^(250*u) := by rw [← pow_mul]; congr 1;omega
  rw [hc,pow_add] at h
  omega

/-- Necessary conditions for a parse, uniformly in the multiplier u.
The binary tail and the overlapping block can have different test lengths. -/
lemma frame (u p q : ℕ) (hu : 0<u) (hp : p≤8*u) (hq : q≤75*u)
    (v w : List (Fin 10)) :
    let k := 250*u
    let f := fun d : Fin 10 => Nat.digitsAppend 10 (max 1 (Nat.digits 10 (d.val^k)).length) (d.val^k)
    (f 9).drop 1 ++ v.flatMap f = w.flatMap f →
    ∃ j≤p, ∃ s<10^j, (∀ i<j, s/10^i%10 < 2) ∧
      ∃ d<10, (j<p → 2≤d) ∧
        9^k ≡ 1+10^4*(s+10^j*d^k) [MOD 10^(4+(j+if j=p then 0 else q))] := by
  intro k f h
  obtain ⟨c,hc,_⟩ := OMA.R_mo_151131_R1_H2_R1.low_digits 0 u
  have he : 9^k = 1+10^4*c := by simpa only [pow_zero,mul_one] using hc
  have hs := large_power hu he
  have hpos : 0<c := lt_of_lt_of_le (by positivity) hs
  rw [full_block k f (fun _ => rfl) (by decide : (9:Fin 10).val ≠ 0)] at h
  change (Nat.digits 10 (9^k)).drop 1 ++ v.flatMap f = w.flatMap f at h
  rw [he,show 10^4*c = 10*(10^3*c) by ring,
    Nat.digits_add 10 (by decide) 1 _ (by decide) (Or.inl (by decide))] at h
  simp only [List.drop_succ_cons,List.drop_zero] at h
  rw [digits_base_pow_mul (by decide) hpos,List.append_assoc] at h
  have hk : 0<k := by unfold k;omega
  obtain ⟨w',hw⟩ := peel k f (fun _ => rfl) hk 3 _ _ h
  have hq' : 10^q ≤ 2^k := by
    calc
      _ ≤ 10^(3*(25*u)) := Nat.pow_le_pow_right (by decide) (by omega)
      _ = (10^3)^(25*u) := pow_mul _ _ _
      _ ≤ (2^10)^(25*u) := Nat.pow_le_pow_left (by decide) _
      _ = 2^k := by rw [← pow_mul]; congr 1;unfold k;omega
  have hx := (Nat.pow_le_pow_right (by decide : 0<10)
    (show p+q ≤ 83*u by omega)).trans hs
  obtain ⟨j,hj,s,hs',b,d,hd,hj',hc'⟩ :=
    parse k f (fun _ => rfl) hk p q hq' c hx _ w' hw
  refine ⟨j,hj,s,hs',b,d,hd,hj',?_⟩
  rw [he, Nat.pow_add 10]
  exact (hc'.mul_left' (10^4)).add_left 1

/-- Periods valid even for digits divisible by 2 or 5. The factor of d
on either side grows by one power for each extra decimal place. -/
lemma step_period {d a x : ℕ} (hx : 1≤x)
    (h : d^(a+2)*x ≡ d^(a+2) [MOD 10^(a+2)])
    (h0 : d*x ≡ d [MOD 10]) :
    d^(a+3)*x^10 ≡ d^(a+3) [MOD 10^(a+3)] := by
  obtain ⟨z,hz⟩ := Nat.exists_eq_add_of_le hx
  rw [hz,mul_add,mul_one,Nat.add_modEq_left_iff] at h h0
  let c := 45+120*z+210*z^2+252*z^3+210*z^4+120*z^5+45*z^6+10*z^7+z^8
  have e : d^(a+3)*x^10 = d^(a+3) + (d^(a+2)*z)*(10*d+(d*z)*c) := by
    rw [hz]
    dsimp only [c]
    ring
  rw [e,Nat.add_modEq_left_iff,pow_succ 10 (a+2)]
  exact Nat.mul_dvd_mul h (dvd_add (dvd_mul_right _ _) (dvd_mul_of_dvd_left h0 _))

lemma period_ten (d : ℕ) (hd : d<10) (t : ℕ) :
    d*d^(20*t) ≡ d [MOD 10] := by
  induction t with
  | zero => simp [Nat.ModEq]
  | succ t ih =>
    have h : d*d^20 ≡ d [MOD 10] := by interval_cases d <;> decide
    rw [show 20*(t+1)=20*t+20 by omega,Nat.pow_add d (20*t) 20,←mul_assoc]
    exact (ih.mul_right _).trans h

lemma period_all (d : ℕ) (hd : d<10) (t a : ℕ) :
    d^(a+2)*d^(20*t*10^a) ≡ d^(a+2) [MOD 10^(a+2)] := by
  induction a with
  | zero =>
    rw [pow_zero,mul_one]
    induction t with
    | zero => simp [Nat.ModEq]
    | succ t ih =>
      have h : d^2*d^20 ≡ d^2 [MOD 10^2] := by interval_cases d <;> decide
      rw [show 20*(t+1)=20*t+20 by omega,Nat.pow_add d (20*t) 20,←mul_assoc]
      exact (ih.mul_right _).trans h
  | succ a ih =>
    by_cases hz : d=0
    · simp [hz,Nat.ModEq]
    rw [pow_succ 10 a,←mul_assoc (20*t),pow_mul d _ 10]
    apply step_period (Nat.pow_pos (Nat.pos_of_ne_zero hz)) ih
    rw [mul_assoc 20]
    exact period_ten d hd _

lemma stable_block {u a : ℕ} (hu : a+2 ≤ 250*u) (d : ℕ) (hd : d<10) (t : ℕ) :
    d^(250*u+250*10^(a+1)*t) ≡ d^(250*u) [MOD 10^(a+2)] := by
  obtain ⟨r,hr⟩ := Nat.exists_eq_add_of_le hu
  have eq : 250*u+250*10^(a+1)*t=(a+2+20*(125*t)*10^a)+r := by rw [hr];ring
  rw [eq,hr,Nat.pow_add d _ r,Nat.pow_add d (a+2) _,Nat.pow_add d (a+2) r]
  exact (period_all d hd (125*t) a).mul_right _

lemma first_place {d s j u m : ℕ}
    (h : 9^(250*u) ≡ 1 + 10^4 * (s+10^j*d^(250*u)) [MOD 10^(4+(m+1))]) :
    u ≡ s+10^j*d^(250*u) [MOD 10] := by
  obtain ⟨c,hc,hc'⟩ := OMA.R_mo_151131_R1_H2_R1.low_digits 0 u
  rw [pow_zero,mul_one,zero_add] at hc
  rw [hc,Nat.pow_add 10 4] at h
  have hs : c ≡ s+10^j*d^(250*u) [MOD 10^(m+1)] :=
    Nat.ModEq.mul_left_cancel' (by decide : 10^4 ≠ 0)
      (Nat.ModEq.add_left_cancel' 1 h)
  exact (show u ≡ c [MOD 10] from hc'.symm).trans (hs.of_dvd (dvd_pow_self 10 (by omega)))

lemma parity_power {d k : ℕ} (hd : d<10) (hk : 0<k) : d^k ≡ d [MOD 2] := by
  induction k, hk using Nat.le_induction with
  | base => simp [Nat.ModEq]
  | succ k _ ih =>
    rw [pow_succ]
    exact (ih.mul_right d).trans (by interval_cases d <;> decide)

lemma base_lock {d s j u v : ℕ} (hd : d<10) (hu0 : 0<u) (huv : u≤v)
    (hu : u ≡ s+10^j*d^(250*u) [MOD 10])
    (hv : v ≡ s+10^j*d^(250*v) [MOD 10]) :
    u ≡ v [MOD 10] := by
  have h2 : 2∣10 := by decide
  have hp : d^(250*u) ≡ d^(250*v) [MOD 2] :=
    (parity_power hd (by omega)).trans (parity_power hd (by omega)).symm
  have h : u ≡ v [MOD 2] := (hu.of_dvd h2).trans
    (((hp.mul_left (10^j)).add_left s).trans (hv.of_dvd h2).symm)
  obtain ⟨t,ht⟩ := h.dvd'
  have he : 250*v=250*u+20*(25*t) := by omega
  have hd' : d^(250*v) ≡ d^(250*u) [MOD 10] := by
    obtain ⟨r,hr⟩ := Nat.exists_eq_add_of_le (show 1≤250*u by omega)
    rw [he,hr,Nat.pow_add d (1+r),Nat.pow_add d 1 r,pow_one,mul_comm d (d^r),mul_assoc]
    exact (period_ten d hd (25*t)).mul_left _
  exact hu.trans (((hd'.symm.mul_left (10^j)).add_left s).trans hv.symm)

lemma refine_place {d s j u v a : ℕ} (hd : d<10) (hu0 : a+2 ≤ 250*u)
    (huv : u ≤ v) (hold : u ≡ v [MOD 10^(a+1)])
    (hu : 9^(250*u) ≡ 1 + 10^4 * (s+10^j*d^(250*u)) [MOD 10^(4+(a+2))])
    (hv : 9^(250*v) ≡ 1 + 10^4 * (s+10^j*d^(250*v)) [MOD 10^(4+(a+2))]) :
    u ≡ v [MOD 10^(a+2)] := by
  obtain ⟨t,ht⟩ := hold.dvd'
  have he : v = u + 10^(a+1)*t := by omega
  have ek : 250*v = 250*u + 250*10^(a+1)*t := by rw [he];ring
  have td : d^(250*v) ≡ d^(250*u) [MOD 10^(a+2)] := by
    rw [ek]
    exact stable_block hu0 d hd t
  have e : 9^(250*v) ≡ 9^(250*u) [MOD 10^(4+(a+2))] := by
    refine hv.trans (ModEq.trans ?_ hu.symm)
    rw [pow_add]
    exact ((((td.mul_left (10^j)).add_left s).mul_left' (10^4))).add_left 1
  obtain ⟨c,hc,hc'⟩ := OMA.R_mo_151131_R1_H2_R1.low_digits (a+1) t
  rw [ek,Nat.pow_add 9,hc,mul_add,mul_one,Nat.add_modEq_left_iff] at e
  have hp : 10^(a+1+4)*10 ∣ 10^(a+1+4) * (9^(250*u)*c) := by
    rw [← pow_succ,show a+1+4+1=4+(a+2) by omega,mul_left_comm]
    exact e
  have hcc : 10 ∣ c :=
    ((show Nat.Coprime 10 9 by decide).pow_right (250*u)).dvd_of_dvd_mul_left
      (Nat.dvd_of_mul_dvd_mul_left (by positivity : 0 < 10^(a+1+4)) hp)
  have htt : 10 ∣ t := Nat.dvd_of_mod_eq_zero (hc'.symm.trans (Nat.mod_eq_zero_of_dvd hcc))
  rw [he,left_modEq_add_iff,pow_succ 10 (a+1)]
  exact Nat.mul_dvd_mul_left (10^(a+1)) htt

/-- A binary prefix and a following digit determine the entire multiplier modulo a power of ten. -/
lemma digit_lock {d s j u v m : ℕ} (hd : d<10)
    (hu0 : m+1 ≤ 250*u) (hv0 : m+1 ≤ 250*v)
    (hu : 9^(250*u) ≡ 1 + 10^4 * (s+10^j*d^(250*u)) [MOD 10^(4+(m+1))])
    (hv : 9^(250*v) ≡ 1 + 10^4 * (s+10^j*d^(250*v)) [MOD 10^(4+(m+1))]) :
    u ≡ v [MOD 10^(m+1)] := by
  induction m with
  | zero =>
    rcases le_total u v with hle | hle
    · exact base_lock hd (by omega) hle (first_place hu) (first_place hv)
    · exact (base_lock hd (by omega) hle (first_place hv) (first_place hu)).symm
  | succ a ih =>
    have dvd : 10^(4+(a+1)) ∣ 10^(4+(a+2)) := pow_dvd_pow 10 (by omega)
    have h := ih (by omega) (by omega) (hu.of_dvd dvd) (hv.of_dvd dvd)
    rcases le_total u v with hle|hle
    · exact refine_place hd hu0 hle h hu hv
    · exact (refine_place hd hv0 hle h.symm hv hu).symm

open Finset
open scoped Classical

/-- Exactly the initial binary digits matter here. Leading zeros in
the ordinary (most-significant-first) notation are permitted. -/
lemma binary_count (j : ℕ) :
    ((range (10^j)).filter fun s => ∀ i<j, s/10^i%10 < 2).card ≤ 2^j := by
  induction j with
  | zero => simp
  | succ j ih =>
    let S := (range (10^j)).filter fun s => ∀ i<j, s/10^i%10 < 2
    let T := (range (10^(j+1))).filter fun s => ∀ i<j+1, s/10^i%10 < 2
    have hs : T ⊆ S.image (fun s => 10*s) ∪ S.image (fun s => 1+10*s) := by
      intro s h
      obtain ⟨h1,h2⟩ := mem_filter.mp h
      have hl := mem_range.mp h1
      rw [pow_succ] at hl
      have hmem : s/10∈S := by
        refine mem_filter.mpr ⟨mem_range.mpr (by omega),?_⟩
        intro i hi
        rw [Nat.div_div_eq_div_mul,← Nat.pow_succ']
        exact h2 _ (by omega)
      have head := h2 0 (by omega)
      rw [pow_zero,Nat.div_one] at head
      apply mem_union.mpr
      rcases (show s%10=0 ∨ s%10=1 by omega) with h0|h0
      · exact Or.inl (mem_image.mpr ⟨s/10,hmem,by omega⟩)
      · exact Or.inr (mem_image.mpr ⟨s/10,hmem,by omega⟩)
    have h := (card_le_card hs).trans (card_union_le _ _)
    have h' := h.trans (Nat.add_le_add (card_image_le.trans ih) (card_image_le.trans ih))
    rw [pow_succ 2 j]
    simpa only [Nat.mul_two] using h'

lemma prefix_table (m : ℕ) :
    ∃ T : Finset (ℕ × ℕ), T.card + 1 ≤ 2 * 2^m ∧
      ∀ j ≤ m, ∀ s<10^j, (∀ i<j, s/10^i%10 < 2) → (j,s)∈T := by
  induction m with
  | zero =>
    refine ⟨{(0,0)},by simp,?_⟩
    intro j hj s hs _
    have e : j=0 := by omega
    subst j
    have : s=0 := by simp at hs;omega
    simp [this]
  | succ m ih =>
    obtain ⟨T,hT,pT⟩ := ih
    let S := (range (10^(m+1))).filter fun s => ∀ i < m+1, s/10^i%10 < 2
    refine ⟨T ∪ S.image (fun s => (m+1,s)),?_,?_⟩
    · have h := (card_union_le T (S.image (fun s => (m+1,s)))).trans
        (Nat.add_le_add_left (card_image_le.trans (binary_count (m+1))) T.card)
      simp only [pow_succ] at h ⊢
      omega
    intro j hj s hs hb
    apply mem_union.mpr
    by_cases h : j ≤ m
    · exact Or.inl (pT j h s hs hb)
    have : j=m+1 := by omega
    subst j
    exact Or.inr (mem_image.mpr ⟨s,mem_filter.mpr ⟨mem_range.mpr hs,hb⟩,rfl⟩)

lemma same_place {i r x y : ℕ} (h : x ≡ y [MOD 10^r]) (hi : i<r) :
    x/10^i%10 = y/10^i%10 := by
  have he := h.of_dvd (pow_dvd_pow 10 (show i+1≤r from hi))
  rw [pow_succ] at he
  rw [←Nat.mod_mul_right_div_self,←Nat.mod_mul_right_div_self y]
  exact congrArg (fun z => z / 10^i) he

lemma shift_place {j t s : ℕ} (hs : s<10^j) (x : ℕ) :
    (s+10^j*x)/10^(j+t)%10=x/10^t%10 := by
  rw [pow_add,←Nat.div_div_eq_div_mul,Nat.add_mul_div_left _ _ (by positivity : 0<10^j),
    Nat.div_eq_of_lt hs,zero_add]

/-- A shifted match with the very same block forces the whole tested
tail to be binary, even if the first match started after no singleton. -/
lemma self_match {u j s m : ℕ} (hs : s<10^j) (bit : ∀ i<j, s/10^i%10<2)
    (he : 9^(250*u) ≡ 1+10^4*(s+10^j*9^(250*u)) [MOD 10^(4+m)]) :
    ∃ r<10^m, (∀ i < m, r/10^i%10<2) ∧ 9^(250*u) ≡ 1+10^4*r [MOD 10^(4+m)] := by
  obtain ⟨c,hc,_⟩ := OMA.R_mo_151131_R1_H2_R1.low_digits 0 u
  rw [pow_zero,mul_one,zero_add] at hc
  rw [hc,Nat.pow_add 10 4] at he ⊢
  have h : c ≡ (s+10^j)+10^(j+4)*c [MOD 10^m] := by
    rw [show (s+10^j)+10^(j+4)*c=s+10^j*(1+10^4*c) by ring]
    exact Nat.ModEq.mul_left_cancel' (by decide : 10^4 ≠ 0)
      (Nat.ModEq.add_left_cancel' 1 he)
  have ht : s+10^j<10^(j+4) := by rw [pow_add]; omega
  have hb : ∀ i<j+4, (s+10^j)/10^i%10<2 := by
    intro i _
    rcases lt_or_ge i j with hi | hi
    · have hj : s+10^j ≡ s [MOD 10^j] := Nat.add_modEq_left_iff.mpr (dvd_refl _)
      rw [same_place hj hi]
      exact bit i hi
    obtain ⟨t,rfl⟩ := Nat.exists_eq_add_of_le hi
    rw [← mul_one (10^j),shift_place hs]
    exact lt_of_le_of_lt ((Nat.mod_le _ _).trans (Nat.div_le_self _ _)) (by decide)
  have hc' : ∀ i < m, c/10^i%10<2 := by
    intro i
    induction i using Nat.strong_induction_on with
    | h i ih =>
      intro hi
      rw [same_place h hi]
      rcases lt_or_ge i (j+4) with hz | hz
      · rw [same_place (Nat.add_modEq_left_iff.mpr (dvd_mul_right _ _)) hz]
        exact hb i hz
      obtain ⟨t,rfl⟩ := Nat.exists_eq_add_of_le hz
      rw [shift_place ht]
      exact ih t (by omega) (by omega)
  refine ⟨c%10^m,Nat.mod_lt _ (by positivity),?_,?_⟩
  · intro i hi
    rw [same_place (Nat.mod_modEq c (10^m)) hi]
    exact hc' i hi
  exact ((Nat.mod_modEq c (10^m)).symm.mul_left' (10^4)).add_left 1

lemma alternatives (u p q : ℕ) (hu : 0<u) (hp : p≤8*u) (hq : q≤75*u) (hpq : p≤q)
    (v w : List (Fin 10)) :
    let k := 250*u
    let f := fun d : Fin 10 => Nat.digitsAppend 10 (max 1 (Nat.digits 10 (d.val^k)).length) (d.val^k)
    (f 9).drop 1 ++ v.flatMap f = w.flatMap f →
    (∃ r<10^p, (∀ i<p, r/10^i%10<2) ∧ 9^k ≡ 1+10^4*r [MOD 10^(4+p)]) ∨
    (∃ j<p, ∃ s<10^j, (∀ i<j, s/10^i%10 < 2) ∧
      ∃ d<9, 2≤d ∧ 9^k ≡ 1+10^4*(s+10^j*d^k) [MOD 10^(4+(j+q))]) := by
  intro k f h
  obtain ⟨j,hj,s,hs,b,d,hd,hl,he⟩ := frame u p q hu hp hq v w h
  rcases hj.eq_or_lt with e | e
  · subst j
    rw [if_pos rfl,add_zero] at he
    refine Or.inl ⟨s,hs,b,he.trans ?_⟩
    rw [Nat.pow_add 10 4]
    exact (Nat.add_modEq_left_iff.mpr (dvd_mul_right _ _) |>.mul_left' (10^4)).add_left 1
  rw [if_neg e.ne] at he
  by_cases h9 : d=9
  · subst d
    exact Or.inl (self_match hs b (he.of_dvd (pow_dvd_pow 10 (by omega))))
  exact Or.inr ⟨j,e,s,hs,b,d,by omega,hl e,he⟩

lemma magnitude (m : ℕ) (U : Finset ℕ)
    (bound : ∀ u ∈ U, m+1 ≤ 8*u ∧ u < 10^(m+1))
    (bad : ∀ u ∈ U, let k := 250*u
      let f := fun d : Fin 10 => Nat.digitsAppend 10 (max 1 (Nat.digits 10 (d.val^k)).length) (d.val^k)
      ∃ v w : List (Fin 10), (f 9).drop 1 ++ v.flatMap f = w.flatMap f) :
    U.card + 7 ≤ 8*2^(m+1) := by
  obtain ⟨T,hT,pT⟩ := prefix_table m
  let D := (range 7).image fun e => e+2
  let S := (range (10^(m+1))).filter fun s => ∀ i < m+1, s/10^i%10 < 2
  let B := S.image fun s => ((m+1,s),0)
  let V := (T ×ˢ D) ∪ B
  have key : ∀ u ∈ U, ∃ z ∈ V, z.2<10 ∧
      9^(250*u) ≡ 1+10^4*(z.1.2+10^z.1.1*z.2^(250*u)) [MOD 10^(4+(m+1))] := by
    intro u hu
    have hm := (bound u hu).1
    obtain ⟨v,w,hw⟩ := bad u hu
    rcases alternatives u (m+1) (m+1) (by omega) hm (by omega) le_rfl v w hw with
      ⟨s,hs,bit,he⟩ | ⟨j,hj,s,hs,bit,d,hd,hl,he⟩
    · refine ⟨((m+1,s),0),mem_union.mpr (Or.inr (mem_image.mpr
        ⟨s,mem_filter.mpr ⟨mem_range.mpr hs,bit⟩,rfl⟩)),by simp,?_⟩
      simpa only [zero_pow (by omega : 250*u ≠ 0),mul_zero,add_zero] using he
    · refine ⟨((j,s),d),?_,show d<10 by omega,?_⟩
      · apply mem_union.mpr
        refine Or.inl (mem_product.mpr ⟨pT j (by omega) s hs bit,?_⟩)
        exact mem_image.mpr ⟨d-2,mem_range.mpr (by omega),by omega⟩
      exact he.of_dvd (pow_dvd_pow 10 (by omega))
  let g := fun u => if h : u∈U then (key u h).choose else ((0,0),0)
  have hg : ∀ u ∈ U, g u ∈ V ∧ (g u).2<10 ∧
      9^(250*u) ≡ 1+10^4*((g u).1.2+10^(g u).1.1*(g u).2^(250*u)) [MOD 10^(4+(m+1))] := by
    intro u hu
    simp only [g,dif_pos hu]
    exact (key u hu).choose_spec
  have hinj : Set.InjOn g (U : Set ℕ) := by
    intro u hu v hv huv
    obtain ⟨_,_,heu⟩ := hg u hu
    obtain ⟨_,hd,hev⟩ := hg v hv
    obtain ⟨hu₀,hu₁⟩ := bound u hu
    obtain ⟨hv₀,hv₁⟩ := bound v hv
    rw [huv] at heu
    have e : u%10^(m+1) = v%10^(m+1) := digit_lock hd (by omega) (by omega) heu hev
    rwa [Nat.mod_eq_of_lt hu₁,Nat.mod_eq_of_lt hv₁] at e
  have n : U.card ≤ V.card :=
    card_le_card_of_injOn g (fun u h => (hg u h).1) hinj
  have hD : D.card ≤ 7 := card_image_le.trans (by simp)
  have hB : B.card ≤ 2^(m+1) := card_image_le.trans (binary_count (m+1))
  have h := n.trans (card_union_le (T ×ˢ D) B)
  rw [card_product] at h
  have hp := Nat.mul_le_mul_left T.card hD
  rw [pow_succ] at hB ⊢
  omega

/-- Uniform quantitative density bound for all 9-residuals at exponent
250*u. At most 8*2^m - 7 + floor(m/8) multipliers u in [1,10^m) are exceptional. -/
theorem rare (m : ℕ) (U : Finset ℕ)
    (bound : ∀ u ∈ U, 0 < u ∧ u < 10^m)
    (bad : ∀ u ∈ U, let k := 250*u
      let f := fun d : Fin 10 => Nat.digitsAppend 10 (max 1 (Nat.digits 10 (d.val^k)).length) (d.val^k)
      ∃ v w : List (Fin 10), (f 9).drop 1 ++ v.flatMap f = w.flatMap f) :
    U.card + 7 ≤ 8*2^m + m/8 := by
  cases m with
  | zero =>
    have e : U=∅ := by
      apply eq_empty_iff_forall_notMem.mpr
      intro u hu
      obtain ⟨h,h'⟩ := bound u hu
      rw [pow_zero] at h'
      omega
    simp [e]
  | succ m =>
    let S := U.filter fun u => m+1≤8*u
    have h := magnitude m S
      (fun u hu => ⟨(mem_filter.mp hu).2,(bound u (mem_filter.mp hu).1).2⟩)
      (fun u hu => bad u (mem_filter.mp hu).1)
    let T := (range ((m+1)/8)).image fun i => i+1
    have cov : U ⊆ S ∪ T := by
      intro u hu
      apply mem_union.mpr
      by_cases e : m+1≤8*u
      · exact Or.inl (mem_filter.mpr ⟨hu,e⟩)
      have := (bound u hu).1
      exact Or.inr (mem_image.mpr ⟨u-1,mem_range.mpr (by omega),by omega⟩)
    have ht : T.card ≤ (m+1)/8 := card_image_le.trans (by simp)
    have hc := (card_le_card cov).trans (card_union_le _ _)
    omega

/-- For u=10^a*(10*n+1), the next 8u digits of 9^(250u) after the
initial four positions cannot all be in {0,1}. -/
def H1 : Prop :=
  ∀ a n : ℕ, let u := 10^a*(10*n+1)
    ∀ s<10^(8*u), (∀ i<8*u, s/10^i%10 < 2) →
      ¬ 9^(250*u) ≡ 1+10^4*s [MOD 10^(4+8*u)]

/-- Exclude matches through 75u places with d^(250u) for 2<=d<=8 after a shorter
run of singleton digits. The 75u-place threshold works even for d=2. -/
def H2 : Prop :=
  ∀ a n : ℕ, let u := 10^a*(10*n+1)
    ∀ j<8*u, ∀ s<10^j, (∀ i<j, s/10^i%10 < 2) →
      ∀ d : ℕ, 2≤d → d<9 →
      ¬ 9^(250*u) ≡ 1+10^4*(s+10^j*d^(250*u)) [MOD 10^(4+(j+75*u))]

theorem main : H1 → H2 → OMA.R_mo_151131_R1_H2_R1.H1 := by
  intro left right a n
  let u := 10^a*(10*n+1)
  have hu : 0 < u := by unfold u; positivity
  have eq : 250*10^a*(10*n+1)=250*u := mul_assoc _ _ _
  dsimp only
  rw [eq]
  intro v w h
  rcases alternatives u (8*u) (75*u) hu le_rfl le_rfl (by omega) v w h with
    ⟨s,hs,b,he⟩ | ⟨j,hj,s,hs,b,d,hd,hl,he⟩
  · exact left a n s hs b he
  exact right a n j hj s hs b d hl hd he

end OMA.R_mo_151131_R1_H2_R1_H1_R1
