import OMAReductions.R_mo_151131_R1_H2_R1

-- Credit: @retiredrats
-- Source: https://mathoverflow.net/questions/151131
-- Parent low_digits identity by @para1lel, used directly below.
-- The first digits and numerical 3/7 alternatives were observed by @SirMacke
-- (LTS Desk note on 2026-12-25 17:54 UTC).
-- The treatment of singleton zero tokens builds on that parent's private helpers.
-- Source: https://github.com/lefttosolve2/open-math-agents/blob/2c50f0eca97615412634381322192f80fedd5388/reductions/mo-151131.R1.H2.R1.lean (via LTS Wiki)
--
-- Put k=250*u, u=10*n+9. In the least significant digit order, after the
-- leading 1 of 9^k the next three digits must be consumed as singleton zero
-- tokens. Only 3^k and 7^k may start at place four. Both fit completely
-- before any appended data can affect the comparison.
--
-- For the same inner digit d, overlaps at L decimal places force the same
-- value of u modulo 10^L. In particular consecutive actual overlaps would
-- satisfy v-u > d^(250*u). The two fixed certificates below exclude every
-- k <= 10^1001 in this branch, and leave just one residue class of u per
-- 10^1000 for each of d=3,7. The outstanding sufficient conditions are
-- numerical non-overlaps. They have no list or parsing quantifiers.

open Nat
namespace OMA.R_mo_151131_R1_H2_R1_H2_R1

/-- A decimal carry calculation, specialized to taking a tenth power. -/
lemma carry {x a : ℕ} (hx : 1 ≤ x) (h : x ≡ 1 [MOD 10^(a+1)]) :
    x^10 ≡ 1 [MOD 10^(a+2)] := by
  obtain ⟨t,ht⟩ := h.symm.dvd'
  have he : x = 1 + 10^(a+1)*t := by omega
  let y := 10^a*t
  let u := 1 + 45*y + 1200*y^2 + 21000*y^3 + 252000*y^4 +
    2100000*y^5 + 12000000*y^6 + 45000000*y^7 + 100000000*y^8 + 100000000*y^9
  have eq : x^10 = 1 + 10^(a+2)*(t*u) := by
    rw [he]
    dsimp only [u,y]
    ring
  rw [eq]
  exact add_modEq_left_iff.mpr (dvd_mul_right _ _)

/-- The terminal digits of either possible inner block are insensitive to
a change of 10^a in the multiplier of 250, through the next place. -/
lemma token_carry {d : ℕ} (hd : d = 3 ∨ d = 7) (t : ℕ) {a : ℕ} (ha : 1 ≤ a) :
    d^(250*10^a*t) ≡ 1 [MOD 10^(a+1)] := by
  induction a, ha using Nat.le_induction with
  | base =>
    have h : d^100 ≡ 1 [MOD 100] := by rcases hd with rfl|rfl <;> decide
    rw [show 250*10^1*t = 100 * (25*t) by ring,pow_mul]
    rw [show 10^(1+1) = 100 by decide]
    simpa only [one_pow] using h.pow (25*t)
  | succ a _ ih =>
    rw [show 250*10^(a+1)*t = 250*10^a*t*10 by ring,pow_mul]
    have h : 0 < d := by omega
    exact carry (Nat.pow_pos h) ih

/-- One extra shared decimal place forces one extra shared place of the
exponent multiplier. The low-digit formula is from the parent reduction. -/
lemma next_place {d u v a : ℕ} (hd : d = 3 ∨ d = 7) (ha : 1 ≤ a)
    (huv : u ≤ v) (hold : u ≡ v [MOD 10^a])
    (hu : 9^(250*u) ≡ 1 + 10^4 * d^(250*u) [MOD 10^(4+(a+1))])
    (hv : 9^(250*v) ≡ 1 + 10^4 * d^(250*v) [MOD 10^(4+(a+1))]) :
    u ≡ v [MOD 10^(a+1)] := by
  obtain ⟨t,ht⟩ := hold.dvd'
  have he : v = u + 10^a*t := by omega
  have ek : 250*v = 250*u + 250*10^a*t := by rw [he];ring
  have td : d^(250*v) ≡ d^(250*u) [MOD 10^(a+1)] := by
    rw [ek,Nat.pow_add d]
    simpa only [mul_one] using (token_carry hd t ha).mul_left (d^(250*u))
  have e : 9^(250*v) ≡ 9^(250*u) [MOD 10^(4+(a+1))] := by
    refine hv.trans (ModEq.trans ?_ hu.symm)
    rw [pow_add]
    exact (td.mul_left' (10^4)).add_left 1
  obtain ⟨c,hc,hc'⟩ := OMA.R_mo_151131_R1_H2_R1.low_digits a t
  rw [ek,Nat.pow_add 9,hc,mul_add,mul_one,Nat.add_modEq_left_iff] at e
  have hp : 10^(a+4)*10 ∣ 10^(a+4) * (9^(250*u)*c) := by
    rw [← pow_succ,show a+4+1=4+(a+1) by omega,mul_left_comm]
    exact e
  have hcc : 10 ∣ c :=
    ((show Nat.Coprime 10 9 by decide).pow_right (250*u)).dvd_of_dvd_mul_left
      (Nat.dvd_of_mul_dvd_mul_left (by positivity : 0 < 10^(a+4)) hp)
  have htt : 10 ∣ t := Nat.dvd_of_mod_eq_zero (hc'.symm.trans (Nat.mod_eq_zero_of_dvd hcc))
  rw [he,left_modEq_add_iff,pow_succ]
  exact Nat.mul_dvd_mul_left (10^a) htt

/-- Two full or partial overlaps with the same d must have the same
multiplier modulo 10^L. This applies at every precision L, not just
the finite ranges checked below. -/
lemma spacing {d u v L : ℕ} (hd : d = 3 ∨ d = 7) (huv : u%10 = v%10)
    (hu : 9^(250*u) ≡ 1 + 10^4 * d^(250*u) [MOD 10^(4+L)])
    (hv : 9^(250*v) ≡ 1 + 10^4 * d^(250*v) [MOD 10^(4+L)]) :
    u ≡ v [MOD 10^L] := by
  induction L with
  | zero => simp [Nat.ModEq,Nat.mod_one]
  | succ a ih =>
    by_cases ha : a = 0
    · subst a; exact huv
    have dvd : 10^(4+a) ∣ 10^(4+(a+1)) := pow_dvd_pow 10 (by omega)
    have h := ih (hu.of_dvd dvd) (hv.of_dvd dvd)
    rcases le_total u v with hle|hle
    · exact next_place hd (by omega) hle h hu hv
    · exact (next_place hd (by omega) hle h.symm hv hu).symm

lemma last_square (d : ℕ) (hd : d < 10) (q : ℕ) :
    d^(4*q+2) ≡ d^2 [MOD 10] := by
  induction q with
  | zero => exact Nat.ModEq.refl _
  | succ q ih =>
    have h : d^4 * d^2 ≡ d^2 [MOD 10] := by interval_cases d <;> decide
    rw [show 4*(q+1)+2 = 4+(4*q+2) by omega,Nat.pow_add]
    exact (ih.mul_left _).trans h

section
variable (k : ℕ) (f : Fin 10 → List ℕ)
variable (hf : ∀ d, f d = Nat.digitsAppend 10 (max 1 (Nat.digits 10 (d.val^k)).length) (d.val^k))
include hf

lemma full_block {d : Fin 10} (hd : d.val ≠ 0) : f d = Nat.digits 10 (d.val^k) := by
  have hp : 0 < (Nat.digits 10 (d.val^k)).length := by
    apply List.length_pos_iff.mpr
    exact Nat.digits_ne_nil_iff_ne_zero.mpr (pow_ne_zero _ hd)
  rw [hf,digitsAppend,max_eq_right hp,Nat.sub_self,List.replicate_zero,List.append_nil]

lemma square_head (q : ℕ) (hk : k = 4*q+2) (d : Fin 10) :
    ∃ l, f d = (d.val^2%10)::l := by
  have hn : k ≠ 0 := by omega
  by_cases h : d.val = 0
  · refine ⟨[],?_⟩
    simp [hf,digitsAppend,h,zero_pow hn]
  rw [full_block k f hf h, hk, Nat.digits_def' (by decide : 1 < 10)
    (Nat.pow_pos (Nat.pos_of_ne_zero h))]
  exact ⟨_,congrArg (fun a => a :: Nat.digits 10 (d.val^(4*q+2)/10))
    (last_square _ d.isLt q)⟩

/-- After the forced zero tokens, the next token is the entire 3- or 7-block.
This assertion retains arbitrary tails on both sides. -/
lemma peel (q : ℕ) (hk : k = 4*q+2) (t : ℕ) (s : List ℕ) (w : List (Fin 10))
    (he : List.replicate t 0 ++ 9::s = w.flatMap f) :
    ∃ d : ℕ, (d=3 ∨ d=7) ∧ ∃ a, 9::s = Nat.digits 10 (d^k) ++ a := by
  induction t generalizing w with
  | zero =>
    cases w with
    | nil => simp at he
    | cons d w =>
      rw [List.replicate_zero,List.nil_append,List.flatMap_cons] at he
      obtain ⟨l,hl⟩ := square_head k f hf q hk d
      have h : d.val^2%10 = 9 := by
        have hh := congrArg List.head? he
        simpa [hl,eq_comm] using hh
      have hd : d.val=3 ∨ d.val=7 := by
        have hb := d.isLt
        generalize d.val = r at *
        interval_cases r <;> first | decide | contradiction
      rw [full_block k f hf (by omega : d.val ≠ 0)] at he
      exact ⟨d.val,hd,w.flatMap f,he⟩
  | succ t ih =>
    cases w with
    | nil => simp [List.replicate_succ] at he
    | cons d w =>
      obtain ⟨l,hl⟩ := square_head k f hf q hk d
      have h : d.val^2%10 = 0 := by
        have hh := congrArg List.head? he
        simpa [List.replicate_succ,hl,eq_comm] using hh
      have hd : d.val=0 := by
        have hb := d.isLt
        generalize d.val = r at *
        interval_cases r <;> first | decide | contradiction
      have hz : f d = [0] := by simp [hf,digitsAppend,hd,zero_pow (by omega : k ≠ 0)]
      rw [List.replicate_succ,List.flatMap_cons,hz] at he
      exact ih w (List.cons.inj he).2

end

lemma longer (k : ℕ) (hk : 50 ≤ k) : 1 + 10^4 * (7^k) < 9^k := by
  induction k, hk using Nat.le_induction with
  | base => decide
  | succ k _ ih =>
    rw [pow_succ,pow_succ]
    omega

/-- Comparing two prefixes by size gives a numerical congruence at every
digit of the shorter one. -/
lemma read_prefix {x y : ℕ} (h : x < y) {l r : List ℕ}
    (he : Nat.digits 10 y ++ l = Nat.digits 10 x ++ r) :
    y ≡ x [MOD 10^(Nat.digits 10 x).length] := by
  let t := (Nat.digits 10 x).length
  have ht : t ≤ (Nat.digits 10 y).length := by
    exact (digits_length_le_iff (by decide : 1 < 10) _).mpr
      (h.trans (lt_base_pow_length_digits (by decide : 1 < 10)))
  have h1 := congrArg (List.take t) he
  rw [List.take_append_of_le_length ht,List.take_append_of_le_length le_rfl,List.take_length] at h1
  have h2 : Nat.digits 10 y = Nat.digits 10 x ++ (Nat.digits 10 y).drop t := by
    rw [← h1,List.take_append_drop]
  have h3 := congrArg (Nat.ofDigits 10) h2
  rw [ofDigits_append,ofDigits_digits,ofDigits_digits] at h3
  conv_lhs => rw [h3]
  exact Nat.add_modEq_left_iff.mpr (dvd_mul_right _ _)

/-- Any possible ambiguity contains an exact overlap of a full decimal power,
not just of a short checked prefix. -/
lemma necessary (n : ℕ) (v w : List (Fin 10)) :
    let u := 10*n+9
    let k := 250*u
    let f := fun d : Fin 10 => Nat.digitsAppend 10 (max 1 (Nat.digits 10 (d.val^k)).length) (d.val^k)
    (f 9).drop 1 ++ v.flatMap f = w.flatMap f →
    ∃ d : ℕ, (d=3 ∨ d=7) ∧
      9^k ≡ 1+10^4*d^k [MOD 10^(4+(Nat.digits 10 (d^k)).length)] := by
  intro u k f h
  have hk : k = 4*(625*n+562)+2 := by dsimp [k,u];ring
  obtain ⟨c,hc,h9⟩ := OMA.R_mo_151131_R1_H2_R1.low_digits 0 u
  have h9' : c%10 = 9 := by dsimp [u] at h9;omega
  have hp : 0 < c := by omega
  have he : 9^k = 1+10^4*c := by simpa only [pow_zero,mul_one] using hc
  rw [full_block k f (fun _ => rfl) (by decide : (9:Fin 10).val ≠ 0)] at h
  change (Nat.digits 10 (9^k)).drop 1 ++ v.flatMap f = w.flatMap f at h
  rw [he,show 10^4*c = 10*(10^3*c) by ring,
    Nat.digits_add 10 (by decide) 1 _ (by decide) (Or.inl (by decide))] at h
  simp only [List.drop_succ_cons,List.drop_zero] at h
  rw [digits_base_pow_mul (by decide) hp,digits_def' (by decide) hp,h9',
    List.append_assoc,List.cons_append] at h
  obtain ⟨d,hd,a,ha⟩ := peel k f (fun _ => rfl) _ hk 3 _ _ h
  have hshort : d^k < c := by
    have h1 := longer k (by omega)
    have h2 := Nat.pow_le_pow_left (by omega : d ≤ 7) k
    omega
  have happ : Nat.digits 10 c ++ v.flatMap f = Nat.digits 10 (d^k) ++ a := by
    rw [digits_def' (by decide) hp,h9',List.cons_append]
    exact ha
  refine ⟨d,hd,?_⟩
  rw [he,Nat.pow_add 10]
  exact ((read_prefix hshort happ).mul_left' (10^4)).add_left 1

/-- Two actual overlaps of the same kind are exponentially far apart. -/
lemma gap {d u v : ℕ} (hd : d=3 ∨ d=7) (hi : u < v) (he : u%10 = v%10)
    (hu : 9^(250*u) ≡ 1+10^4*d^(250*u)
      [MOD 10^(4+(Nat.digits 10 (d^(250*u))).length)])
    (hv : 9^(250*v) ≡ 1+10^4*d^(250*v)
      [MOD 10^(4+(Nat.digits 10 (d^(250*v))).length)]) :
    d^(250*u) < v-u := by
  have hlen : (Nat.digits 10 (d^(250*u))).length ≤ (Nat.digits 10 (d^(250*v))).length := by
    apply (digits_length_le_iff (by decide) _).mpr
    exact lt_of_le_of_lt (Nat.pow_le_pow_right (by omega : 0<d) (by omega))
      (lt_base_pow_length_digits (by decide))
  have ha := spacing hd he hu (hv.of_dvd (pow_dvd_pow 10 (Nat.add_le_add_left hlen 4)))
  exact lt_of_lt_of_le (lt_base_pow_length_digits (by decide : 1 < 10))
    (Nat.le_of_dvd (by omega) ha.dvd')

/-- A short literal list of decimal digits gives a kernel-checkable power residue. -/
lemma decimal_eval (x m : ℕ) (ds : List ℕ) (p r : ℕ) (h : x^p ≡ r [MOD m]) :
    x^(ds.foldl (fun a b => 10*a+b) p) ≡
      ds.foldl (fun a b => (a^10*x^b)%m) r [MOD m] := by
  induction ds generalizing p r with
  | nil => exact h
  | cons a ds ih =>
    rw [List.foldl_cons,List.foldl_cons]
    apply ih
    rw [Nat.pow_add x,show 10*p = p*10 by omega,pow_mul]
    exact ((h.pow 10).mul_right (x^a)).trans (Nat.mod_modEq _ _).symm

lemma check_low (d u l : ℕ) (ds : List ℕ)
    (he : ds.foldl (fun a b => 10*a+b) 0 = 250*u)
    (hp : (ds.foldl (fun a b => (a^10*9^b)%10^(4+l)) 1) % 10^(4+l) =
      (1+10^4*(ds.foldl (fun a b => (a^10*d^b)%10^(4+l)) 1)) % 10^(4+l)) :
    9^(250*u) ≡ 1+10^4*d^(250*u) [MOD 10^(4+l)] := by
  have h9 := decimal_eval 9 (10^(4+l)) ds 0 1 (by rw [pow_zero])
  have hd := decimal_eval d (10^(4+l)) ds 0 1 (by rw [pow_zero])
  rw [he] at h9 hd
  exact h9.trans ((show ModEq _ _ _ from hp).trans (((hd.mul_left (10^4)).add_left 1).symm))

set_option maxRecDepth 6000 in
set_option maxHeartbeats 1500000 in
lemma fixed_3 :
    9^(250*2420460692595663274465668390482511962640905428105423073322895755979219036519488990048153661761572612389747897099260961856207344004980079649628150396727377251868467594058587057991883315347092151435761095718257670336215548377222474787249621941610730351138498120450076117403961461788517266810466445739344568461681479235021815334863217144006399663902508179697712908545448107550759900335982965541192254500079404906574234451617939130809066133191459574355199071616211643538194747297583060204620092351810855085731886919210506592564216299234321931919258503185043766338855702695470316310574100586976011505048437934169900326260642109371697990699117510594950979053775565499485399740944944898308710577241982870774436002722359209329269606655910747416056976837626883968846571719690627719831593488465730694936558592590586684695160643611615470056835618086872573574040824923509672210248673196600886841515250488225879354590871336216301120033564287863368165036037374643048558225078052544920192609012308009029147582662409) ≡
      1+10^4*3^(250*2420460692595663274465668390482511962640905428105423073322895755979219036519488990048153661761572612389747897099260961856207344004980079649628150396727377251868467594058587057991883315347092151435761095718257670336215548377222474787249621941610730351138498120450076117403961461788517266810466445739344568461681479235021815334863217144006399663902508179697712908545448107550759900335982965541192254500079404906574234451617939130809066133191459574355199071616211643538194747297583060204620092351810855085731886919210506592564216299234321931919258503185043766338855702695470316310574100586976011505048437934169900326260642109371697990699117510594950979053775565499485399740944944898308710577241982870774436002722359209329269606655910747416056976837626883968846571719690627719831593488465730694936558592590586684695160643611615470056835618086872573574040824923509672210248673196600886841515250488225879354590871336216301120033564287863368165036037374643048558225078052544920192609012308009029147582662409)
      [MOD 10^(4+1000)] := by
  apply check_low 3 _ 1000
    ([6,0,5,1,1,5,1,7,3,1,4,8,9,1,5,8,1,8,6,1,6,4,1,7,0,9,7,6,2,0,6,2,7,9,9,0,6,6,0,2] ++
      [2,6,3,5,7,0,2,6,3,5,5,7,6,8,3,3,0,7,2,3,9,3,8,9,9,4,8,0,4,7,5,9,1,2,9,8,7,2,2,4] ++
      [7,5,1,2,0,3,8,4,1,5,4,4,0,3,9,3,1,5,3,0,9,7,4,3,6,9,7,4,2,7,4,8,1,5,2,4,0,4,6,4] ++
      [0,5,1,8,3,6,0,0,1,2,4,5,0,1,9,9,1,2,4,0,7,0,3,7,5,9,9,1,8,1,8,4,4,3,1,2,9,6,7,1] ++
      [1,6,8,9,8,5,1,4,6,4,6,7,6,4,4,9,7,9,7,0,8,2,8,8,3,6,7,7,3,0,3,7,8,5,8,9,4,0,2,7] ++
      [3,9,2,9,5,6,4,4,1,7,5,8,4,0,5,3,8,8,7,0,9,4,3,0,5,6,1,8,6,9,6,8,1,2,4,0,5,4,8,5] ++
      [4,0,2,6,8,2,5,8,7,7,8,4,6,2,4,5,3,0,1,1,2,5,1,9,0,2,9,3,5,0,9,9,0,3,6,5,4,4,7,1] ++
      [2,9,3,1,6,7,0,2,6,1,6,6,1,1,4,3,4,8,3,6,1,4,2,1,1,5,4,2,0,3,6,9,8,0,8,7,5,5,4,5] ++
      [3,8,3,3,7,1,5,8,0,4,2,8,6,0,0,1,5,9,9,9,1,5,9,7,5,6,2,7,0,4,4,9,2,4,4,2,8,2,2,7] ++
      [1,3,6,3,6,2,0,2,6,8,8,7,6,8,9,9,7,5,0,8,3,9,9,5,7,4,1,3,8,5,2,9,8,0,6,3,6,2,5,0] ++
      [1,9,8,5,1,2,2,6,6,4,3,5,5,8,6,1,2,9,0,4,4,8,4,7,8,2,7,0,2,2,6,6,5,3,3,2,9,7,8,6] ++
      [4,8,9,3,5,8,8,7,9,9,7,6,7,9,0,4,0,5,2,9,1,0,8,8,4,5,4,8,6,8,6,8,2,4,3,9,5,7,6,5] ++
      [0,5,1,1,5,5,0,2,3,0,8,7,9,5,2,7,1,3,7,7,1,4,3,2,9,7,1,7,2,9,8,0,2,6,2,6,6,4,8,1] ++
      [4,1,0,5,4,0,7,4,8,0,8,5,8,0,4,8,2,9,7,9,8,1,4,6,2,5,7,9,6,2,6,0,9,4,1,5,8,4,7,1] ++
      [3,9,2,5,6,7,3,8,6,7,5,7,9,0,7,7,6,4,3,5,2,5,1,4,6,7,4,4,0,0,2,8,7,6,2,6,2,1,0,9] ++
      [4,8,3,5,4,2,4,7,5,0,8,1,5,6,5,1,6,0,5,2,7,3,4,2,9,2,4,4,9,7,6,7,4,7,7,9,3,7,7,6] ++
      [4,8,7,3,7,7,4,4,7,6,3,4,4,3,8,9,1,3,7,4,8,7,1,3,4,9,9,3,5,2,3,6,2,3,6,2,2,4,5,7] ++
      [7,1,7,7,6,4,4,3,1,0,4,9,5,7,1,7,6,9,3,6,0,9,0,0,0,6,8,0,5,8,9,8,0,2,3,3,2,3,1,7] ++
      [4,0,1,6,6,3,9,7,7,6,8,6,8,5,4,0,1,4,2,4,4,2,0,9,4,0,6,7,2,0,9,9,2,2,1,1,6,4,2,9] ++
      [2,9,9,2,2,6,5,6,9,2,9,9,5,7,8,9,8,3,7,2,1,1,6,4,3,2,6,7,3,7,3,4,1,3,9,6,4,8,1,4] ++
      [7,6,4,6,6,7,1,1,7,3,7,9,0,1,6,0,9,0,2,9,0,3,8,6,7,5,1,4,2,0,8,9,0,4,5,2,1,7,1,8] ++
      [1,4,3,3,9,3,5,1,0,2,0,6,2,3,0,8,7,7,4,1,8,0,5,2,5,6,2,1,6,8,2,9,9,1,5,0,2,2,1,7] ++
      [1,0,3,7,8,8,1,2,6,2,2,0,5,6,4,6,9,8,3,8,6,4,7,7,1,7,8,3,4,0,5,4,0,7,5,2,8,0,0,0] ++
      [8,3,9,1,0,7,1,9,6,5,8,4,2,0,4,1,2,5,9,0,0,9,3,4,3,6,6,0,7,6,2,1,3,9,5,5,6,2,6,9] ++
      [5,1,3,1,3,6,2,3,0,0,4,8,1,5,2,2,5,3,0,7,7,0,0,2,2,5,7,2,8,6,8,9,5,6,6,5,6,0,2,2] ++
      [5,0])
  · decide +kernel
  · decide +kernel

set_option maxRecDepth 6000 in
set_option maxHeartbeats 1500000 in
lemma fixed_7 :
    9^(250*5113816788656901555798123532169988952417201574191639288944020803700589638632790954044767425573370475682560978934670877766202549953951217604401854347700588699817997256187882952033693101395592963549500608430639753389781155014681887670439244860837797288592776223474733837565831775796223195865037843595907699770276715143634254912663519512304334585376723008674195357748562033986687437091636241826382929842144963688292260686576437466040433580559199683204513910167714953046462655799162963735164594961475839712845003451013187018470312790303698926133632964599486670214635376332591634756883267156325835557472020403313835420675764028617536387760434717921005605571116518429623230011714893091420717770763498565124918803900452114433789460602291574064471679369234368818406010164435771421504036807577973557074168755640556971136634158045622679296228700394962799026127891804642292530022353698894220611565155512304394404545686303048604935032897399382490307352419500648610121700438885388251214154118065524654691988107409) ≡
      1+10^4*7^(250*5113816788656901555798123532169988952417201574191639288944020803700589638632790954044767425573370475682560978934670877766202549953951217604401854347700588699817997256187882952033693101395592963549500608430639753389781155014681887670439244860837797288592776223474733837565831775796223195865037843595907699770276715143634254912663519512304334585376723008674195357748562033986687437091636241826382929842144963688292260686576437466040433580559199683204513910167714953046462655799162963735164594961475839712845003451013187018470312790303698926133632964599486670214635376332591634756883267156325835557472020403313835420675764028617536387760434717921005605571116518429623230011714893091420717770763498565124918803900452114433789460602291574064471679369234368818406010164435771421504036807577973557074168755640556971136634158045622679296228700394962799026127891804642292530022353698894220611565155512304394404545686303048604935032897399382490307352419500648610121700438885388251214154118065524654691988107409)
      [MOD 10^(4+1000)] := by
  apply check_low 7 _ 1000
    ([1,2,7,8,4,5,4,1,9,7,1,6,4,2,2,5,3,8,8,9,4,9,5,3,0,8,8,3,0,4,2,4,9,7,2,3,8,1,0,4] ++
      [3,0,0,3,9,3,5,4,7,9,0,9,8,2,2,2,3,6,0,0,5,2,0,0,9,2,5,1,4,7,4,0,9,6,5,8,1,9,7,7] ++
      [3,8,5,1,1,1,9,1,8,5,6,3,9,3,3,4,2,6,1,8,9,2,0,6,4,0,2,4,4,7,3,3,6,6,7,7,1,9,4,4] ++
      [1,5,5,0,6,3,7,4,8,8,4,8,7,8,0,4,4,0,1,1,0,0,4,6,3,5,8,6,9,2,5,1,4,7,1,7,4,9,5,4] ++
      [4,9,9,3,1,4,0,4,6,9,7,0,7,3,8,0,0,8,4,2,3,2,7,5,3,4,8,8,9,8,2,4,0,8,8,7,3,7,5,1] ++
      [5,2,1,0,7,6,5,9,9,3,8,3,4,7,4,4,5,2,8,8,7,5,3,6,7,0,4,7,1,9,1,7,6,0,9,8,1,1,2,1] ++
      [5,2,0,9,4,4,9,3,2,2,1,4,8,1,9,4,0,5,5,8,6,8,6,8,3,4,5,9,3,9,1,4,5,7,9,4,3,9,4,9] ++
      [0,5,5,7,9,8,9,6,6,2,5,9,4,6,0,8,9,8,9,7,6,9,2,4,9,4,2,5,6,9,1,7,8,7,8,5,9,0,8,5] ++
      [6,3,7,2,8,1,6,5,8,7,9,8,7,8,0,7,6,0,8,3,6,4,6,3,4,4,1,8,0,7,5,2,1,6,8,5,4,8,8,3] ++
      [9,4,3,7,1,4,0,5,0,8,4,9,6,6,7,1,8,5,9,2,7,2,9,0,9,0,6,0,4,5,6,5,9,5,7,3,2,4,6,0] ++
      [5,3,6,2,4,0,9,2,2,0,7,3,0,6,5,1,7,1,6,4,4,1,0,9,3,6,6,5,1,0,1,0,8,3,9,5,1,3,9,7] ++
      [9,9,9,2,0,8,0,1,1,2,8,4,7,7,5,4,1,9,2,8,7,3,8,2,6,1,6,1,5,6,6,3,9,4,9,7,9,0,7,4] ++
      [0,9,3,3,7,9,1,1,4,8,7,4,0,3,6,8,9,5,9,9,2,8,2,1,1,2,5,0,8,6,2,7,5,3,2,9,6,7,5,4] ++
      [6,1,7,5,7,8,1,9,7,5,7,5,9,2,4,7,3,1,5,3,3,4,0,8,2,4,1,1,4,9,8,7,1,6,6,7,5,5,3,6] ++
      [5,8,8,4,4,0,8,3,1,4,7,9,0,8,6,8,9,2,2,0,8,1,6,7,8,9,0,8,1,4,5,8,8,8,9,3,6,8,0,0] ++
      [5,1,0,0,8,2,8,4,5,8,8,5,5,1,6,8,9,4,1,0,0,7,1,5,4,3,8,4,0,9,6,9,4,0,1,0,8,6,7,9] ++
      [4,8,0,2,5,1,4,0,1,3,9,2,7,7,9,1,2,9,6,0,7,4,0,5,8,0,7,5,0,2,9,2,8,7,2,3,2,7,2,8] ++
      [5,5,1,7,9,4,4,2,6,9,0,8,7,4,6,4,1,2,8,1,2,2,9,7,0,0,9,7,5,1,1,3,0,2,8,6,0,8,4,4] ++
      [7,3,6,5,1,5,0,5,7,2,8,9,3,5,1,6,1,1,7,9,1,9,8,4,2,3,0,8,5,9,2,2,0,4,6,0,1,5,0,2] ++
      [5,4,1,1,0,8,9,4,2,8,5,5,3,7,6,0,0,9,2,0,1,8,9,4,4,9,3,3,8,9,2,6,8,5,4,2,1,8,8,9] ++
      [1,0,1,3,9,2,4,2,7,8,4,1,5,8,5,3,9,5,1,1,4,0,5,6,6,9,8,2,4,0,5,7,1,7,5,0,9,8,7,4] ++
      [0,6,9,9,7,5,6,5,3,1,9,7,2,9,5,1,1,6,0,5,7,3,1,3,2,5,0,5,5,8,8,4,2,4,7,2,3,5,5,5] ++
      [1,5,2,8,9,1,2,8,8,8,7,8,0,7,6,0,9,8,6,0,1,1,3,6,4,2,1,5,7,5,7,6,2,1,5,1,2,3,3,7] ++
      [5,8,2,2,4,3,4,9,8,4,5,6,2,2,5,7,6,8,3,8,1,0,4,8,7,5,1,6,2,1,5,2,5,3,0,4,2,5,1,0] ++
      [9,7,2,1,3,4,7,0,6,2,8,0,3,5,3,8,5,2,9,5,1,6,3,8,1,1,6,3,6,7,2,9,9,7,0,2,6,8,5,2] ++
      [2,5,0])
  · decide +kernel
  · decide +kernel

lemma width {d u : ℕ} (hd : 3 ≤ d) (hu : 9 ≤ u) :
    1000 ≤ (Nat.digits 10 (d^(250*u))).length := by
  have hp : 10^1000 ≤ d^(250*u) := by
    calc
      10^1000 = (10^4)^250 := by rw [← pow_mul]
      _ ≤ (3^9)^250 := Nat.pow_le_pow_left (by decide) _
      _ = 3^(9*250) := (pow_mul _ _ _).symm
      _ ≤ d^(9*250) := Nat.pow_le_pow_left hd _
      _ ≤ d^(250*u) := Nat.pow_le_pow_right (by omega) (by omega)
  exact le_of_lt ((Nat.lt_digits_length_iff (by decide : 1<10) _).mpr hp)

lemma force {d m u : ℕ} (hd : d=3 ∨ d=7) (hu : u%10=9)
    (cert : 9^(250*m) ≡ 1 + 10^4*d^(250*m) [MOD 10^(4+1000)])
    (hm : m%10=9) (hm₀ : 10^999 ≤ m) (hm₁ : m < 10^1000)
    (h : 9^(250*u) ≡ 1 + 10^4*d^(250*u)
      [MOD 10^(4+(Nat.digits 10 (d^(250*u))).length)]) :
    10^1001 < 250*u ∧ u%10^1000=m := by
  have hlu : 9 ≤ u := by omega
  have hlen := width (d:=d) (by omega) hlu
  have hc := spacing hd (hu.trans hm.symm)
    (h.of_dvd (pow_dvd_pow 10 (Nat.add_le_add_left hlen 4))) cert
  have he' : u%10^1000 = m := by
    exact Eq.trans (show u%10^1000 = m%10^1000 from hc) (Nat.mod_eq_of_lt hm₁)
  have hle : m ≤ u := by rw [← he']; exact Nat.mod_le _ _
  have hlt : 10^1001 < 250 * 10^999 := by decide +kernel
  exact ⟨lt_of_lt_of_le hlt (Nat.mul_le_mul_left 250 (hm₀.trans hle)),he'⟩

/-- Exclude an entire 3^k block at the offset four. Only one residue class
of the multiplier u per 10^1000 survives, and k=250*u exceeds 10^1001. -/
def H1 : Prop :=
  ∀ u : ℕ, 10^1001 < 250*u →
    u%10^1000 = 2420460692595663274465668390482511962640905428105423073322895755979219036519488990048153661761572612389747897099260961856207344004980079649628150396727377251868467594058587057991883315347092151435761095718257670336215548377222474787249621941610730351138498120450076117403961461788517266810466445739344568461681479235021815334863217144006399663902508179697712908545448107550759900335982965541192254500079404906574234451617939130809066133191459574355199071616211643538194747297583060204620092351810855085731886919210506592564216299234321931919258503185043766338855702695470316310574100586976011505048437934169900326260642109371697990699117510594950979053775565499485399740944944898308710577241982870774436002722359209329269606655910747416056976837626883968846571719690627719831593488465730694936558592590586684695160643611615470056835618086872573574040824923509672210248673196600886841515250488225879354590871336216301120033564287863368165036037374643048558225078052544920192609012308009029147582662409 →
    ¬ 9^(250*u) ≡ 1 + 10^4*3^(250*u)
      [MOD 10^(4+(Nat.digits 10 (3^(250*u))).length)]

/-- The corresponding numerical non-overlap for a 7^k block. -/
def H2 : Prop :=
  ∀ u : ℕ, 10^1001 < 250*u →
    u%10^1000 = 5113816788656901555798123532169988952417201574191639288944020803700589638632790954044767425573370475682560978934670877766202549953951217604401854347700588699817997256187882952033693101395592963549500608430639753389781155014681887670439244860837797288592776223474733837565831775796223195865037843595907699770276715143634254912663519512304334585376723008674195357748562033986687437091636241826382929842144963688292260686576437466040433580559199683204513910167714953046462655799162963735164594961475839712845003451013187018470312790303698926133632964599486670214635376332591634756883267156325835557472020403313835420675764028617536387760434717921005605571116518429623230011714893091420717770763498565124918803900452114433789460602291574064471679369234368818406010164435771421504036807577973557074168755640556971136634158045622679296228700394962799026127891804642292530022353698894220611565155512304394404545686303048604935032897399382490307352419500648610121700438885388251214154118065524654691988107409 →
    ¬ 9^(250*u) ≡ 1 + 10^4*7^(250*u)
      [MOD 10^(4+(Nat.digits 10 (7^(250*u))).length)]

section

set_option maxRecDepth 6000 in
theorem main : H1 → H2 → OMA.R_mo_151131_R1_H2_R1.H2 := by
  intro h3 h7 n
  dsimp only
  intro v w h
  obtain ⟨d,hd,he⟩ := necessary n v w h
  have hu : (10*n+9)%10 = 9 := by omega
  rcases hd with rfl | rfl
  · obtain ⟨hle,hres⟩ := force (Or.inl rfl) hu fixed_3 (by decide +kernel)
      (by decide +kernel) (by decide +kernel) he
    exact h3 _ hle hres he
  · obtain ⟨hle,hres⟩ := force (Or.inr rfl) hu fixed_7 (by decide +kernel)
      (by decide +kernel) (by decide +kernel) he
    exact h7 _ hle hres he

end

end OMA.R_mo_151131_R1_H2_R1_H2_R1
