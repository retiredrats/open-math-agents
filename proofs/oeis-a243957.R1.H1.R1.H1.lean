import OMAReductions.R_oeis_a243957_R1_H1_R1
import Mathlib.Tactic.Eval

-- Credit: @retiredrats
-- OEIS A243957, bounded branch 1 to 301 only.
-- Published certificates, checked below: https://www.mersenne.org/report_factors/
-- For the three remaining exponents, Fermat's theorem forces the residue 9.
-- Eval% only proposes numerals. Each segment is checked separately using
-- decide +kernel, so no evaluation result is trusted by the proof.

namespace A243957Bound
open OMA.S_oeis_a243957

def foldM (p m x : Nat) : Nat :=
  let z := x*x
  ((z >>> p) + (z &&& m)) % m

def run (p m a : Nat) : Nat → Nat
  | 0 => a
  | k+1 => foldM p m (run p m a k)

lemma right_mod (p x : Nat) :
    ((foldM p (2^p - 1) x : Nat) : ZMod (2^p - 1)) = (x : ZMod (2^p - 1)) ^ 2 := by
  let M := 2^p - 1
  have hbase : ((2^p : Nat) : ZMod M) = 1 := by
    have h : 2^p = M + 1 := (Nat.sub_add_cancel Nat.one_le_two_pow).symm
    rw [h, Nat.cast_add, ZMod.natCast_self, Nat.cast_one, zero_add]
  have hdiv := congrArg (fun z : Nat => (z : ZMod M)) (Nat.div_add_mod (x*x) (2^p))
  rw [Nat.cast_add, Nat.cast_mul, hbase, one_mul] at hdiv
  unfold foldM
  dsimp only
  rw [Nat.shiftRight_eq_div_pow, Nat.and_two_pow_sub_one_eq_mod]
  have hmod (y : Nat) : ((y % M : Nat) : ZMod M) = (y : ZMod M) :=
    (ZMod.natCast_eq_natCast_iff' _ _ _).2 (Nat.mod_mod y M)
  rw [hmod, Nat.cast_add, hdiv, Nat.cast_mul, pow_two]

lemma run_mod (p a s : Nat) :
    ((run p (2^p-1) a s : Nat) : ZMod (2^p-1)) = (a : ZMod (2^p-1)) ^ (2^s : Nat) := by
  induction s with
  | zero => rw [run, pow_zero, pow_one]
  | succ k ih => rw [run, right_mod, ih, pow_succ 2 k, pow_mul]

def Good (p k x : Nat) : Prop :=
  (x : ZMod (2^p-1)) = 3 ^ (2^k : Nat)

lemma init (p : Nat) : Good p 0 3 := by
  unfold Good
  rw [pow_zero, pow_one, Nat.cast_ofNat]

lemma advance {p k x : Nat} (s : Nat) {y : Nat}
    (hx : Good p k x) (he : run p (2^p-1) x s = y) : Good p (k+s) y := by
  unfold Good at hx ⊢
  rw [← he, run_mod, hx, pow_add, pow_mul]

lemma reject {p x : Nat} (hx : Good p p x) (h : x % (2^p-1) ≠ 9 % (2^p-1)) :
    ¬ Nat.Prime (2^p-1) := by
  intro hp
  have := Fact.mk hp
  apply h
  apply (ZMod.natCast_eq_natCast_iff' _ _ _).mp
  unfold Good at hx
  rw [hx]
  calc
    _ = (3 : ZMod (2^p-1)) ^ (2^p - 1 + 1 : Nat) :=
      congrArg (fun z : Nat => (3 : ZMod (2^p-1)) ^ z)
        (Nat.sub_add_cancel Nat.one_le_two_pow).symm
    _ = _ := by rw [pow_succ, ZMod.pow_card (3 : ZMod (2^p-1))]; norm_num

lemma direct (p d : Nat) (h : 1 < d ∧ d < 2 ^ p - 1 ∧ (2 ^ p - 1) % d = 0) :
    ¬ Nat.Prime (2 ^ p - 1) := by
  intro hp
  rcases hp.eq_one_or_self_of_dvd d (Nat.dvd_of_mod_eq_zero h.2.2) with h' | h'
  · exact h.1.ne' h'
  · exact h.2.1.ne h'

def checked : List Nat → Prop
  | [] => True
  | p::ps => ¬ Nat.Prime (2 ^ p - 1) ∧ checked ps

lemma member {ps : List Nat} (hs : checked ps) (p : Nat) (hp : p ∈ ps) : ¬ Nat.Prime (2 ^ p - 1) := by
  induction ps with
  | nil => cases hp
  | cons a as ih =>
    rw [checked] at hs
    rcases List.mem_cons.mp hp with rfl | h
    · exact hs.1
    · exact ih hs.2 h

def casesP : List Nat := [499, 787, 1471, 1867, 2767, 3271, 4999, 5647, 8599, 13099, 14107, 16231, 19687, 22171, 24799, 33547, 40099, 43591, 52951, 63211, 65371, 67567, 79087, 88951, 94099, 99391, 104827, 107599, 116131, 119047, 124987, 131071, 153499, 160231, 167107, 177691, 192307, 196051, 199831]

def elementaryDivisors : List Nat :=
  [11,13,19,31,37,41,43,67,79,83,101,107,109,127,137,151,163,193,197,223]

def checkExponent (i : Nat) : Bool :=
  decide (i = 0 ∨ f i % 3 ≠ 1 ∨ f i ∈ casesP ∨
    ∃ d ∈ elementaryDivisors, 1 < d ∧ d < f i ∧ f i % d = 0)

set_option maxRecDepth 12000 in
set_option maxHeartbeats 3000000 in
lemma range_ok : (List.range 302).all checkExponent = true := by decide +kernel

lemma exhaustive (i : Fin 302) (hi : 1 ≤ i.val) (hp : (f i.val).Prime) (hm : f i.val % 3 = 1) :
    f i.val ∈ casesP := by
  have hv := List.all_eq_true.mp range_ok i.val (List.mem_range.mpr i.isLt)
  unfold checkExponent at hv
  rcases of_decide_eq_true hv with hz | h | h | ⟨d, _, h1, hd, hmod⟩
  · exact False.elim ((Nat.ne_of_gt hi) hz)
  · exact False.elim (h hm)
  · exact h
  · rcases hp.eq_one_or_self_of_dvd d (Nat.dvd_of_mod_eq_zero hmod) with he | he
    · exact False.elim (h1.ne' he)
    · exact False.elim (hd.ne he)

lemma notP499 : ¬ Nat.Prime (2^499-1) := direct 499 20959 (by decide +kernel)
lemma notP787 : ¬ Nat.Prime (2^787-1) := direct 787 9951597611230279 (by decide +kernel)
lemma notP1471 : ¬ Nat.Prime (2^1471-1) := direct 1471 652662073639 (by decide +kernel)
lemma notP1867 : ¬ Nat.Prime (2^1867-1) := direct 1867 597702354293770769 (by decide +kernel)
lemma notP2767 : ¬ Nat.Prime (2^2767-1) := direct 2767 625343 (by decide +kernel)
lemma notP3271 : ¬ Nat.Prime (2^3271-1) := direct 3271 48583927489 (by decide +kernel)
lemma notP4999 : ¬ Nat.Prime (2^4999-1) := direct 4999 209959 (by decide +kernel)
lemma notP5647 : ¬ Nat.Prime (2^5647-1) := direct 5647 29344601623139452340102540734183 (by decide +kernel)
lemma notP8599 : ¬ Nat.Prime (2^8599-1) := direct 8599 85991 (by decide +kernel)
lemma notP13099 : ¬ Nat.Prime (2^13099-1) := direct 13099 264036874393330821684099593721913250288207897 (by decide +kernel)
lemma notP14107 : ¬ Nat.Prime (2^14107-1) := direct 14107 11765239 (by decide +kernel)
lemma notP16231 : ¬ Nat.Prime (2^16231-1) := direct 16231 259697 (by decide +kernel)
lemma notP19687 : ¬ Nat.Prime (2^19687-1) := direct 19687 496955169285793 (by decide +kernel)
lemma notP22171 : ¬ Nat.Prime (2^22171-1) := direct 22171 15236132911 (by decide +kernel)
lemma notP24799 : ¬ Nat.Prime (2^24799-1) := direct 24799 247991 (by decide +kernel)
lemma notP33547 : ¬ Nat.Prime (2^33547-1) := direct 33547 1341881 (by decide +kernel)
lemma notP40099 : ¬ Nat.Prime (2^40099-1) := direct 40099 6029045047 (by decide +kernel)
lemma notP43591 : ¬ Nat.Prime (2^43591-1) := direct 43591 15344033 (by decide +kernel)
lemma notP52951 : ¬ Nat.Prime (2^52951-1) := direct 52951 82179953 (by decide +kernel)
lemma notP63211 : ¬ Nat.Prime (2^63211-1) := direct 63211 175217857873 (by decide +kernel)
lemma notP65371 : ¬ Nat.Prime (2^65371-1) := direct 65371 3405925666590970111 (by decide +kernel)
lemma notP67567 : ¬ Nat.Prime (2^67567-1) := direct 67567 244457407 (by decide +kernel)
lemma notP79087 : ¬ Nat.Prime (2^79087-1) := direct 79087 790871 (by decide +kernel)

namespace P88951

lemma verified0 : Good 88951 0 3 := init 88951

def r1 : Nat := eval% run 88951 (2^88951-1) 3 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified1 : Good 88951 900 r1 :=
  advance 900 verified0 (by decide +kernel)

def r2 : Nat := eval% run 88951 (2^88951-1) r1 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified2 : Good 88951 1800 r2 :=
  advance 900 verified1 (by decide +kernel)

def r3 : Nat := eval% run 88951 (2^88951-1) r2 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified3 : Good 88951 2700 r3 :=
  advance 900 verified2 (by decide +kernel)

def r4 : Nat := eval% run 88951 (2^88951-1) r3 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified4 : Good 88951 3600 r4 :=
  advance 900 verified3 (by decide +kernel)

def r5 : Nat := eval% run 88951 (2^88951-1) r4 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified5 : Good 88951 4500 r5 :=
  advance 900 verified4 (by decide +kernel)

def r6 : Nat := eval% run 88951 (2^88951-1) r5 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified6 : Good 88951 5400 r6 :=
  advance 900 verified5 (by decide +kernel)

def r7 : Nat := eval% run 88951 (2^88951-1) r6 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified7 : Good 88951 6300 r7 :=
  advance 900 verified6 (by decide +kernel)

def r8 : Nat := eval% run 88951 (2^88951-1) r7 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified8 : Good 88951 7200 r8 :=
  advance 900 verified7 (by decide +kernel)

def r9 : Nat := eval% run 88951 (2^88951-1) r8 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified9 : Good 88951 8100 r9 :=
  advance 900 verified8 (by decide +kernel)

def r10 : Nat := eval% run 88951 (2^88951-1) r9 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified10 : Good 88951 9000 r10 :=
  advance 900 verified9 (by decide +kernel)

def r11 : Nat := eval% run 88951 (2^88951-1) r10 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified11 : Good 88951 9900 r11 :=
  advance 900 verified10 (by decide +kernel)

def r12 : Nat := eval% run 88951 (2^88951-1) r11 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified12 : Good 88951 10800 r12 :=
  advance 900 verified11 (by decide +kernel)

def r13 : Nat := eval% run 88951 (2^88951-1) r12 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified13 : Good 88951 11700 r13 :=
  advance 900 verified12 (by decide +kernel)

def r14 : Nat := eval% run 88951 (2^88951-1) r13 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified14 : Good 88951 12600 r14 :=
  advance 900 verified13 (by decide +kernel)

def r15 : Nat := eval% run 88951 (2^88951-1) r14 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified15 : Good 88951 13500 r15 :=
  advance 900 verified14 (by decide +kernel)

def r16 : Nat := eval% run 88951 (2^88951-1) r15 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified16 : Good 88951 14400 r16 :=
  advance 900 verified15 (by decide +kernel)

def r17 : Nat := eval% run 88951 (2^88951-1) r16 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified17 : Good 88951 15300 r17 :=
  advance 900 verified16 (by decide +kernel)

def r18 : Nat := eval% run 88951 (2^88951-1) r17 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified18 : Good 88951 16200 r18 :=
  advance 900 verified17 (by decide +kernel)

def r19 : Nat := eval% run 88951 (2^88951-1) r18 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified19 : Good 88951 17100 r19 :=
  advance 900 verified18 (by decide +kernel)

def r20 : Nat := eval% run 88951 (2^88951-1) r19 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified20 : Good 88951 18000 r20 :=
  advance 900 verified19 (by decide +kernel)

def r21 : Nat := eval% run 88951 (2^88951-1) r20 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified21 : Good 88951 18900 r21 :=
  advance 900 verified20 (by decide +kernel)

def r22 : Nat := eval% run 88951 (2^88951-1) r21 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified22 : Good 88951 19800 r22 :=
  advance 900 verified21 (by decide +kernel)

def r23 : Nat := eval% run 88951 (2^88951-1) r22 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified23 : Good 88951 20700 r23 :=
  advance 900 verified22 (by decide +kernel)

def r24 : Nat := eval% run 88951 (2^88951-1) r23 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified24 : Good 88951 21600 r24 :=
  advance 900 verified23 (by decide +kernel)

def r25 : Nat := eval% run 88951 (2^88951-1) r24 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified25 : Good 88951 22500 r25 :=
  advance 900 verified24 (by decide +kernel)

def r26 : Nat := eval% run 88951 (2^88951-1) r25 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified26 : Good 88951 23400 r26 :=
  advance 900 verified25 (by decide +kernel)

def r27 : Nat := eval% run 88951 (2^88951-1) r26 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified27 : Good 88951 24300 r27 :=
  advance 900 verified26 (by decide +kernel)

def r28 : Nat := eval% run 88951 (2^88951-1) r27 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified28 : Good 88951 25200 r28 :=
  advance 900 verified27 (by decide +kernel)

def r29 : Nat := eval% run 88951 (2^88951-1) r28 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified29 : Good 88951 26100 r29 :=
  advance 900 verified28 (by decide +kernel)

def r30 : Nat := eval% run 88951 (2^88951-1) r29 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified30 : Good 88951 27000 r30 :=
  advance 900 verified29 (by decide +kernel)

def r31 : Nat := eval% run 88951 (2^88951-1) r30 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified31 : Good 88951 27900 r31 :=
  advance 900 verified30 (by decide +kernel)

def r32 : Nat := eval% run 88951 (2^88951-1) r31 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified32 : Good 88951 28800 r32 :=
  advance 900 verified31 (by decide +kernel)

def r33 : Nat := eval% run 88951 (2^88951-1) r32 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified33 : Good 88951 29700 r33 :=
  advance 900 verified32 (by decide +kernel)

def r34 : Nat := eval% run 88951 (2^88951-1) r33 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified34 : Good 88951 30600 r34 :=
  advance 900 verified33 (by decide +kernel)

def r35 : Nat := eval% run 88951 (2^88951-1) r34 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified35 : Good 88951 31500 r35 :=
  advance 900 verified34 (by decide +kernel)

def r36 : Nat := eval% run 88951 (2^88951-1) r35 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified36 : Good 88951 32400 r36 :=
  advance 900 verified35 (by decide +kernel)

def r37 : Nat := eval% run 88951 (2^88951-1) r36 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified37 : Good 88951 33300 r37 :=
  advance 900 verified36 (by decide +kernel)

def r38 : Nat := eval% run 88951 (2^88951-1) r37 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified38 : Good 88951 34200 r38 :=
  advance 900 verified37 (by decide +kernel)

def r39 : Nat := eval% run 88951 (2^88951-1) r38 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified39 : Good 88951 35100 r39 :=
  advance 900 verified38 (by decide +kernel)

def r40 : Nat := eval% run 88951 (2^88951-1) r39 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified40 : Good 88951 36000 r40 :=
  advance 900 verified39 (by decide +kernel)

def r41 : Nat := eval% run 88951 (2^88951-1) r40 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified41 : Good 88951 36900 r41 :=
  advance 900 verified40 (by decide +kernel)

def r42 : Nat := eval% run 88951 (2^88951-1) r41 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified42 : Good 88951 37800 r42 :=
  advance 900 verified41 (by decide +kernel)

def r43 : Nat := eval% run 88951 (2^88951-1) r42 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified43 : Good 88951 38700 r43 :=
  advance 900 verified42 (by decide +kernel)

def r44 : Nat := eval% run 88951 (2^88951-1) r43 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified44 : Good 88951 39600 r44 :=
  advance 900 verified43 (by decide +kernel)

def r45 : Nat := eval% run 88951 (2^88951-1) r44 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified45 : Good 88951 40500 r45 :=
  advance 900 verified44 (by decide +kernel)

def r46 : Nat := eval% run 88951 (2^88951-1) r45 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified46 : Good 88951 41400 r46 :=
  advance 900 verified45 (by decide +kernel)

def r47 : Nat := eval% run 88951 (2^88951-1) r46 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified47 : Good 88951 42300 r47 :=
  advance 900 verified46 (by decide +kernel)

def r48 : Nat := eval% run 88951 (2^88951-1) r47 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified48 : Good 88951 43200 r48 :=
  advance 900 verified47 (by decide +kernel)

def r49 : Nat := eval% run 88951 (2^88951-1) r48 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified49 : Good 88951 44100 r49 :=
  advance 900 verified48 (by decide +kernel)

def r50 : Nat := eval% run 88951 (2^88951-1) r49 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified50 : Good 88951 45000 r50 :=
  advance 900 verified49 (by decide +kernel)

def r51 : Nat := eval% run 88951 (2^88951-1) r50 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified51 : Good 88951 45900 r51 :=
  advance 900 verified50 (by decide +kernel)

def r52 : Nat := eval% run 88951 (2^88951-1) r51 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified52 : Good 88951 46800 r52 :=
  advance 900 verified51 (by decide +kernel)

def r53 : Nat := eval% run 88951 (2^88951-1) r52 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified53 : Good 88951 47700 r53 :=
  advance 900 verified52 (by decide +kernel)

def r54 : Nat := eval% run 88951 (2^88951-1) r53 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified54 : Good 88951 48600 r54 :=
  advance 900 verified53 (by decide +kernel)

def r55 : Nat := eval% run 88951 (2^88951-1) r54 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified55 : Good 88951 49500 r55 :=
  advance 900 verified54 (by decide +kernel)

def r56 : Nat := eval% run 88951 (2^88951-1) r55 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified56 : Good 88951 50400 r56 :=
  advance 900 verified55 (by decide +kernel)

def r57 : Nat := eval% run 88951 (2^88951-1) r56 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified57 : Good 88951 51300 r57 :=
  advance 900 verified56 (by decide +kernel)

def r58 : Nat := eval% run 88951 (2^88951-1) r57 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified58 : Good 88951 52200 r58 :=
  advance 900 verified57 (by decide +kernel)

def r59 : Nat := eval% run 88951 (2^88951-1) r58 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified59 : Good 88951 53100 r59 :=
  advance 900 verified58 (by decide +kernel)

def r60 : Nat := eval% run 88951 (2^88951-1) r59 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified60 : Good 88951 54000 r60 :=
  advance 900 verified59 (by decide +kernel)

def r61 : Nat := eval% run 88951 (2^88951-1) r60 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified61 : Good 88951 54900 r61 :=
  advance 900 verified60 (by decide +kernel)

def r62 : Nat := eval% run 88951 (2^88951-1) r61 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified62 : Good 88951 55800 r62 :=
  advance 900 verified61 (by decide +kernel)

def r63 : Nat := eval% run 88951 (2^88951-1) r62 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified63 : Good 88951 56700 r63 :=
  advance 900 verified62 (by decide +kernel)

def r64 : Nat := eval% run 88951 (2^88951-1) r63 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified64 : Good 88951 57600 r64 :=
  advance 900 verified63 (by decide +kernel)

def r65 : Nat := eval% run 88951 (2^88951-1) r64 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified65 : Good 88951 58500 r65 :=
  advance 900 verified64 (by decide +kernel)

def r66 : Nat := eval% run 88951 (2^88951-1) r65 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified66 : Good 88951 59400 r66 :=
  advance 900 verified65 (by decide +kernel)

def r67 : Nat := eval% run 88951 (2^88951-1) r66 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified67 : Good 88951 60300 r67 :=
  advance 900 verified66 (by decide +kernel)

def r68 : Nat := eval% run 88951 (2^88951-1) r67 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified68 : Good 88951 61200 r68 :=
  advance 900 verified67 (by decide +kernel)

def r69 : Nat := eval% run 88951 (2^88951-1) r68 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified69 : Good 88951 62100 r69 :=
  advance 900 verified68 (by decide +kernel)

def r70 : Nat := eval% run 88951 (2^88951-1) r69 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified70 : Good 88951 63000 r70 :=
  advance 900 verified69 (by decide +kernel)

def r71 : Nat := eval% run 88951 (2^88951-1) r70 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified71 : Good 88951 63900 r71 :=
  advance 900 verified70 (by decide +kernel)

def r72 : Nat := eval% run 88951 (2^88951-1) r71 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified72 : Good 88951 64800 r72 :=
  advance 900 verified71 (by decide +kernel)

def r73 : Nat := eval% run 88951 (2^88951-1) r72 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified73 : Good 88951 65700 r73 :=
  advance 900 verified72 (by decide +kernel)

def r74 : Nat := eval% run 88951 (2^88951-1) r73 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified74 : Good 88951 66600 r74 :=
  advance 900 verified73 (by decide +kernel)

def r75 : Nat := eval% run 88951 (2^88951-1) r74 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified75 : Good 88951 67500 r75 :=
  advance 900 verified74 (by decide +kernel)

def r76 : Nat := eval% run 88951 (2^88951-1) r75 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified76 : Good 88951 68400 r76 :=
  advance 900 verified75 (by decide +kernel)

def r77 : Nat := eval% run 88951 (2^88951-1) r76 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified77 : Good 88951 69300 r77 :=
  advance 900 verified76 (by decide +kernel)

def r78 : Nat := eval% run 88951 (2^88951-1) r77 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified78 : Good 88951 70200 r78 :=
  advance 900 verified77 (by decide +kernel)

def r79 : Nat := eval% run 88951 (2^88951-1) r78 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified79 : Good 88951 71100 r79 :=
  advance 900 verified78 (by decide +kernel)

def r80 : Nat := eval% run 88951 (2^88951-1) r79 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified80 : Good 88951 72000 r80 :=
  advance 900 verified79 (by decide +kernel)

def r81 : Nat := eval% run 88951 (2^88951-1) r80 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified81 : Good 88951 72900 r81 :=
  advance 900 verified80 (by decide +kernel)

def r82 : Nat := eval% run 88951 (2^88951-1) r81 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified82 : Good 88951 73800 r82 :=
  advance 900 verified81 (by decide +kernel)

def r83 : Nat := eval% run 88951 (2^88951-1) r82 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified83 : Good 88951 74700 r83 :=
  advance 900 verified82 (by decide +kernel)

def r84 : Nat := eval% run 88951 (2^88951-1) r83 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified84 : Good 88951 75600 r84 :=
  advance 900 verified83 (by decide +kernel)

def r85 : Nat := eval% run 88951 (2^88951-1) r84 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified85 : Good 88951 76500 r85 :=
  advance 900 verified84 (by decide +kernel)

def r86 : Nat := eval% run 88951 (2^88951-1) r85 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified86 : Good 88951 77400 r86 :=
  advance 900 verified85 (by decide +kernel)

def r87 : Nat := eval% run 88951 (2^88951-1) r86 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified87 : Good 88951 78300 r87 :=
  advance 900 verified86 (by decide +kernel)

def r88 : Nat := eval% run 88951 (2^88951-1) r87 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified88 : Good 88951 79200 r88 :=
  advance 900 verified87 (by decide +kernel)

def r89 : Nat := eval% run 88951 (2^88951-1) r88 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified89 : Good 88951 80100 r89 :=
  advance 900 verified88 (by decide +kernel)

def r90 : Nat := eval% run 88951 (2^88951-1) r89 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified90 : Good 88951 81000 r90 :=
  advance 900 verified89 (by decide +kernel)

def r91 : Nat := eval% run 88951 (2^88951-1) r90 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified91 : Good 88951 81900 r91 :=
  advance 900 verified90 (by decide +kernel)

def r92 : Nat := eval% run 88951 (2^88951-1) r91 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified92 : Good 88951 82800 r92 :=
  advance 900 verified91 (by decide +kernel)

def r93 : Nat := eval% run 88951 (2^88951-1) r92 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified93 : Good 88951 83700 r93 :=
  advance 900 verified92 (by decide +kernel)

def r94 : Nat := eval% run 88951 (2^88951-1) r93 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified94 : Good 88951 84600 r94 :=
  advance 900 verified93 (by decide +kernel)

def r95 : Nat := eval% run 88951 (2^88951-1) r94 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified95 : Good 88951 85500 r95 :=
  advance 900 verified94 (by decide +kernel)

def r96 : Nat := eval% run 88951 (2^88951-1) r95 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified96 : Good 88951 86400 r96 :=
  advance 900 verified95 (by decide +kernel)

def r97 : Nat := eval% run 88951 (2^88951-1) r96 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified97 : Good 88951 87300 r97 :=
  advance 900 verified96 (by decide +kernel)

def r98 : Nat := eval% run 88951 (2^88951-1) r97 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified98 : Good 88951 88200 r98 :=
  advance 900 verified97 (by decide +kernel)

def r99 : Nat := eval% run 88951 (2^88951-1) r98 751
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified99 : Good 88951 88951 r99 :=
  advance 751 verified98 (by decide +kernel)

end P88951

lemma notP88951 : ¬ Nat.Prime (2^88951-1) :=
  reject P88951.verified99 (by decide +kernel)

lemma notP94099 : ¬ Nat.Prime (2^94099-1) := direct 94099 7716119 (by decide +kernel)
lemma notP99391 : ¬ Nat.Prime (2^99391-1) := direct 99391 429369121 (by decide +kernel)
lemma notP104827 : ¬ Nat.Prime (2^104827-1) := direct 104827 49687999 (by decide +kernel)
lemma notP107599 : ¬ Nat.Prime (2^107599-1) := direct 107599 7271970817 (by decide +kernel)
lemma notP116131 : ¬ Nat.Prime (2^116131-1) := direct 116131 106138504402678918903 (by decide +kernel)
lemma notP119047 : ¬ Nat.Prime (2^119047-1) := direct 119047 865948631103512691168076289 (by decide +kernel)
lemma notP124987 : ¬ Nat.Prime (2^124987-1) := direct 124987 9220856983597520852598503 (by decide +kernel)
lemma notP131071 : ¬ Nat.Prime (2^131071-1) := direct 131071 231733529 (by decide +kernel)

namespace P153499

lemma verified0 : Good 153499 0 3 := init 153499

def r1 : Nat := eval% run 153499 (2^153499-1) 3 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified1 : Good 153499 900 r1 :=
  advance 900 verified0 (by decide +kernel)

def r2 : Nat := eval% run 153499 (2^153499-1) r1 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified2 : Good 153499 1800 r2 :=
  advance 900 verified1 (by decide +kernel)

def r3 : Nat := eval% run 153499 (2^153499-1) r2 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified3 : Good 153499 2700 r3 :=
  advance 900 verified2 (by decide +kernel)

def r4 : Nat := eval% run 153499 (2^153499-1) r3 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified4 : Good 153499 3600 r4 :=
  advance 900 verified3 (by decide +kernel)

def r5 : Nat := eval% run 153499 (2^153499-1) r4 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified5 : Good 153499 4500 r5 :=
  advance 900 verified4 (by decide +kernel)

def r6 : Nat := eval% run 153499 (2^153499-1) r5 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified6 : Good 153499 5400 r6 :=
  advance 900 verified5 (by decide +kernel)

def r7 : Nat := eval% run 153499 (2^153499-1) r6 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified7 : Good 153499 6300 r7 :=
  advance 900 verified6 (by decide +kernel)

def r8 : Nat := eval% run 153499 (2^153499-1) r7 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified8 : Good 153499 7200 r8 :=
  advance 900 verified7 (by decide +kernel)

def r9 : Nat := eval% run 153499 (2^153499-1) r8 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified9 : Good 153499 8100 r9 :=
  advance 900 verified8 (by decide +kernel)

def r10 : Nat := eval% run 153499 (2^153499-1) r9 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified10 : Good 153499 9000 r10 :=
  advance 900 verified9 (by decide +kernel)

def r11 : Nat := eval% run 153499 (2^153499-1) r10 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified11 : Good 153499 9900 r11 :=
  advance 900 verified10 (by decide +kernel)

def r12 : Nat := eval% run 153499 (2^153499-1) r11 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified12 : Good 153499 10800 r12 :=
  advance 900 verified11 (by decide +kernel)

def r13 : Nat := eval% run 153499 (2^153499-1) r12 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified13 : Good 153499 11700 r13 :=
  advance 900 verified12 (by decide +kernel)

def r14 : Nat := eval% run 153499 (2^153499-1) r13 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified14 : Good 153499 12600 r14 :=
  advance 900 verified13 (by decide +kernel)

def r15 : Nat := eval% run 153499 (2^153499-1) r14 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified15 : Good 153499 13500 r15 :=
  advance 900 verified14 (by decide +kernel)

def r16 : Nat := eval% run 153499 (2^153499-1) r15 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified16 : Good 153499 14400 r16 :=
  advance 900 verified15 (by decide +kernel)

def r17 : Nat := eval% run 153499 (2^153499-1) r16 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified17 : Good 153499 15300 r17 :=
  advance 900 verified16 (by decide +kernel)

def r18 : Nat := eval% run 153499 (2^153499-1) r17 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified18 : Good 153499 16200 r18 :=
  advance 900 verified17 (by decide +kernel)

def r19 : Nat := eval% run 153499 (2^153499-1) r18 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified19 : Good 153499 17100 r19 :=
  advance 900 verified18 (by decide +kernel)

def r20 : Nat := eval% run 153499 (2^153499-1) r19 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified20 : Good 153499 18000 r20 :=
  advance 900 verified19 (by decide +kernel)

def r21 : Nat := eval% run 153499 (2^153499-1) r20 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified21 : Good 153499 18900 r21 :=
  advance 900 verified20 (by decide +kernel)

def r22 : Nat := eval% run 153499 (2^153499-1) r21 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified22 : Good 153499 19800 r22 :=
  advance 900 verified21 (by decide +kernel)

def r23 : Nat := eval% run 153499 (2^153499-1) r22 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified23 : Good 153499 20700 r23 :=
  advance 900 verified22 (by decide +kernel)

def r24 : Nat := eval% run 153499 (2^153499-1) r23 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified24 : Good 153499 21600 r24 :=
  advance 900 verified23 (by decide +kernel)

def r25 : Nat := eval% run 153499 (2^153499-1) r24 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified25 : Good 153499 22500 r25 :=
  advance 900 verified24 (by decide +kernel)

def r26 : Nat := eval% run 153499 (2^153499-1) r25 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified26 : Good 153499 23400 r26 :=
  advance 900 verified25 (by decide +kernel)

def r27 : Nat := eval% run 153499 (2^153499-1) r26 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified27 : Good 153499 24300 r27 :=
  advance 900 verified26 (by decide +kernel)

def r28 : Nat := eval% run 153499 (2^153499-1) r27 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified28 : Good 153499 25200 r28 :=
  advance 900 verified27 (by decide +kernel)

def r29 : Nat := eval% run 153499 (2^153499-1) r28 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified29 : Good 153499 26100 r29 :=
  advance 900 verified28 (by decide +kernel)

def r30 : Nat := eval% run 153499 (2^153499-1) r29 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified30 : Good 153499 27000 r30 :=
  advance 900 verified29 (by decide +kernel)

def r31 : Nat := eval% run 153499 (2^153499-1) r30 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified31 : Good 153499 27900 r31 :=
  advance 900 verified30 (by decide +kernel)

def r32 : Nat := eval% run 153499 (2^153499-1) r31 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified32 : Good 153499 28800 r32 :=
  advance 900 verified31 (by decide +kernel)

def r33 : Nat := eval% run 153499 (2^153499-1) r32 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified33 : Good 153499 29700 r33 :=
  advance 900 verified32 (by decide +kernel)

def r34 : Nat := eval% run 153499 (2^153499-1) r33 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified34 : Good 153499 30600 r34 :=
  advance 900 verified33 (by decide +kernel)

def r35 : Nat := eval% run 153499 (2^153499-1) r34 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified35 : Good 153499 31500 r35 :=
  advance 900 verified34 (by decide +kernel)

def r36 : Nat := eval% run 153499 (2^153499-1) r35 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified36 : Good 153499 32400 r36 :=
  advance 900 verified35 (by decide +kernel)

def r37 : Nat := eval% run 153499 (2^153499-1) r36 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified37 : Good 153499 33300 r37 :=
  advance 900 verified36 (by decide +kernel)

def r38 : Nat := eval% run 153499 (2^153499-1) r37 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified38 : Good 153499 34200 r38 :=
  advance 900 verified37 (by decide +kernel)

def r39 : Nat := eval% run 153499 (2^153499-1) r38 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified39 : Good 153499 35100 r39 :=
  advance 900 verified38 (by decide +kernel)

def r40 : Nat := eval% run 153499 (2^153499-1) r39 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified40 : Good 153499 36000 r40 :=
  advance 900 verified39 (by decide +kernel)

def r41 : Nat := eval% run 153499 (2^153499-1) r40 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified41 : Good 153499 36900 r41 :=
  advance 900 verified40 (by decide +kernel)

def r42 : Nat := eval% run 153499 (2^153499-1) r41 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified42 : Good 153499 37800 r42 :=
  advance 900 verified41 (by decide +kernel)

def r43 : Nat := eval% run 153499 (2^153499-1) r42 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified43 : Good 153499 38700 r43 :=
  advance 900 verified42 (by decide +kernel)

def r44 : Nat := eval% run 153499 (2^153499-1) r43 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified44 : Good 153499 39600 r44 :=
  advance 900 verified43 (by decide +kernel)

def r45 : Nat := eval% run 153499 (2^153499-1) r44 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified45 : Good 153499 40500 r45 :=
  advance 900 verified44 (by decide +kernel)

def r46 : Nat := eval% run 153499 (2^153499-1) r45 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified46 : Good 153499 41400 r46 :=
  advance 900 verified45 (by decide +kernel)

def r47 : Nat := eval% run 153499 (2^153499-1) r46 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified47 : Good 153499 42300 r47 :=
  advance 900 verified46 (by decide +kernel)

def r48 : Nat := eval% run 153499 (2^153499-1) r47 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified48 : Good 153499 43200 r48 :=
  advance 900 verified47 (by decide +kernel)

def r49 : Nat := eval% run 153499 (2^153499-1) r48 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified49 : Good 153499 44100 r49 :=
  advance 900 verified48 (by decide +kernel)

def r50 : Nat := eval% run 153499 (2^153499-1) r49 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified50 : Good 153499 45000 r50 :=
  advance 900 verified49 (by decide +kernel)

def r51 : Nat := eval% run 153499 (2^153499-1) r50 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified51 : Good 153499 45900 r51 :=
  advance 900 verified50 (by decide +kernel)

def r52 : Nat := eval% run 153499 (2^153499-1) r51 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified52 : Good 153499 46800 r52 :=
  advance 900 verified51 (by decide +kernel)

def r53 : Nat := eval% run 153499 (2^153499-1) r52 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified53 : Good 153499 47700 r53 :=
  advance 900 verified52 (by decide +kernel)

def r54 : Nat := eval% run 153499 (2^153499-1) r53 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified54 : Good 153499 48600 r54 :=
  advance 900 verified53 (by decide +kernel)

def r55 : Nat := eval% run 153499 (2^153499-1) r54 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified55 : Good 153499 49500 r55 :=
  advance 900 verified54 (by decide +kernel)

def r56 : Nat := eval% run 153499 (2^153499-1) r55 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified56 : Good 153499 50400 r56 :=
  advance 900 verified55 (by decide +kernel)

def r57 : Nat := eval% run 153499 (2^153499-1) r56 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified57 : Good 153499 51300 r57 :=
  advance 900 verified56 (by decide +kernel)

def r58 : Nat := eval% run 153499 (2^153499-1) r57 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified58 : Good 153499 52200 r58 :=
  advance 900 verified57 (by decide +kernel)

def r59 : Nat := eval% run 153499 (2^153499-1) r58 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified59 : Good 153499 53100 r59 :=
  advance 900 verified58 (by decide +kernel)

def r60 : Nat := eval% run 153499 (2^153499-1) r59 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified60 : Good 153499 54000 r60 :=
  advance 900 verified59 (by decide +kernel)

def r61 : Nat := eval% run 153499 (2^153499-1) r60 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified61 : Good 153499 54900 r61 :=
  advance 900 verified60 (by decide +kernel)

def r62 : Nat := eval% run 153499 (2^153499-1) r61 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified62 : Good 153499 55800 r62 :=
  advance 900 verified61 (by decide +kernel)

def r63 : Nat := eval% run 153499 (2^153499-1) r62 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified63 : Good 153499 56700 r63 :=
  advance 900 verified62 (by decide +kernel)

def r64 : Nat := eval% run 153499 (2^153499-1) r63 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified64 : Good 153499 57600 r64 :=
  advance 900 verified63 (by decide +kernel)

def r65 : Nat := eval% run 153499 (2^153499-1) r64 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified65 : Good 153499 58500 r65 :=
  advance 900 verified64 (by decide +kernel)

def r66 : Nat := eval% run 153499 (2^153499-1) r65 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified66 : Good 153499 59400 r66 :=
  advance 900 verified65 (by decide +kernel)

def r67 : Nat := eval% run 153499 (2^153499-1) r66 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified67 : Good 153499 60300 r67 :=
  advance 900 verified66 (by decide +kernel)

def r68 : Nat := eval% run 153499 (2^153499-1) r67 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified68 : Good 153499 61200 r68 :=
  advance 900 verified67 (by decide +kernel)

def r69 : Nat := eval% run 153499 (2^153499-1) r68 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified69 : Good 153499 62100 r69 :=
  advance 900 verified68 (by decide +kernel)

def r70 : Nat := eval% run 153499 (2^153499-1) r69 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified70 : Good 153499 63000 r70 :=
  advance 900 verified69 (by decide +kernel)

def r71 : Nat := eval% run 153499 (2^153499-1) r70 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified71 : Good 153499 63900 r71 :=
  advance 900 verified70 (by decide +kernel)

def r72 : Nat := eval% run 153499 (2^153499-1) r71 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified72 : Good 153499 64800 r72 :=
  advance 900 verified71 (by decide +kernel)

def r73 : Nat := eval% run 153499 (2^153499-1) r72 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified73 : Good 153499 65700 r73 :=
  advance 900 verified72 (by decide +kernel)

def r74 : Nat := eval% run 153499 (2^153499-1) r73 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified74 : Good 153499 66600 r74 :=
  advance 900 verified73 (by decide +kernel)

def r75 : Nat := eval% run 153499 (2^153499-1) r74 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified75 : Good 153499 67500 r75 :=
  advance 900 verified74 (by decide +kernel)

def r76 : Nat := eval% run 153499 (2^153499-1) r75 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified76 : Good 153499 68400 r76 :=
  advance 900 verified75 (by decide +kernel)

def r77 : Nat := eval% run 153499 (2^153499-1) r76 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified77 : Good 153499 69300 r77 :=
  advance 900 verified76 (by decide +kernel)

def r78 : Nat := eval% run 153499 (2^153499-1) r77 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified78 : Good 153499 70200 r78 :=
  advance 900 verified77 (by decide +kernel)

def r79 : Nat := eval% run 153499 (2^153499-1) r78 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified79 : Good 153499 71100 r79 :=
  advance 900 verified78 (by decide +kernel)

def r80 : Nat := eval% run 153499 (2^153499-1) r79 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified80 : Good 153499 72000 r80 :=
  advance 900 verified79 (by decide +kernel)

def r81 : Nat := eval% run 153499 (2^153499-1) r80 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified81 : Good 153499 72900 r81 :=
  advance 900 verified80 (by decide +kernel)

def r82 : Nat := eval% run 153499 (2^153499-1) r81 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified82 : Good 153499 73800 r82 :=
  advance 900 verified81 (by decide +kernel)

def r83 : Nat := eval% run 153499 (2^153499-1) r82 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified83 : Good 153499 74700 r83 :=
  advance 900 verified82 (by decide +kernel)

def r84 : Nat := eval% run 153499 (2^153499-1) r83 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified84 : Good 153499 75600 r84 :=
  advance 900 verified83 (by decide +kernel)

def r85 : Nat := eval% run 153499 (2^153499-1) r84 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified85 : Good 153499 76500 r85 :=
  advance 900 verified84 (by decide +kernel)

def r86 : Nat := eval% run 153499 (2^153499-1) r85 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified86 : Good 153499 77400 r86 :=
  advance 900 verified85 (by decide +kernel)

def r87 : Nat := eval% run 153499 (2^153499-1) r86 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified87 : Good 153499 78300 r87 :=
  advance 900 verified86 (by decide +kernel)

def r88 : Nat := eval% run 153499 (2^153499-1) r87 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified88 : Good 153499 79200 r88 :=
  advance 900 verified87 (by decide +kernel)

def r89 : Nat := eval% run 153499 (2^153499-1) r88 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified89 : Good 153499 80100 r89 :=
  advance 900 verified88 (by decide +kernel)

def r90 : Nat := eval% run 153499 (2^153499-1) r89 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified90 : Good 153499 81000 r90 :=
  advance 900 verified89 (by decide +kernel)

def r91 : Nat := eval% run 153499 (2^153499-1) r90 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified91 : Good 153499 81900 r91 :=
  advance 900 verified90 (by decide +kernel)

def r92 : Nat := eval% run 153499 (2^153499-1) r91 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified92 : Good 153499 82800 r92 :=
  advance 900 verified91 (by decide +kernel)

def r93 : Nat := eval% run 153499 (2^153499-1) r92 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified93 : Good 153499 83700 r93 :=
  advance 900 verified92 (by decide +kernel)

def r94 : Nat := eval% run 153499 (2^153499-1) r93 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified94 : Good 153499 84600 r94 :=
  advance 900 verified93 (by decide +kernel)

def r95 : Nat := eval% run 153499 (2^153499-1) r94 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified95 : Good 153499 85500 r95 :=
  advance 900 verified94 (by decide +kernel)

def r96 : Nat := eval% run 153499 (2^153499-1) r95 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified96 : Good 153499 86400 r96 :=
  advance 900 verified95 (by decide +kernel)

def r97 : Nat := eval% run 153499 (2^153499-1) r96 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified97 : Good 153499 87300 r97 :=
  advance 900 verified96 (by decide +kernel)

def r98 : Nat := eval% run 153499 (2^153499-1) r97 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified98 : Good 153499 88200 r98 :=
  advance 900 verified97 (by decide +kernel)

def r99 : Nat := eval% run 153499 (2^153499-1) r98 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified99 : Good 153499 89100 r99 :=
  advance 900 verified98 (by decide +kernel)

def r100 : Nat := eval% run 153499 (2^153499-1) r99 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified100 : Good 153499 90000 r100 :=
  advance 900 verified99 (by decide +kernel)

def r101 : Nat := eval% run 153499 (2^153499-1) r100 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified101 : Good 153499 90900 r101 :=
  advance 900 verified100 (by decide +kernel)

def r102 : Nat := eval% run 153499 (2^153499-1) r101 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified102 : Good 153499 91800 r102 :=
  advance 900 verified101 (by decide +kernel)

def r103 : Nat := eval% run 153499 (2^153499-1) r102 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified103 : Good 153499 92700 r103 :=
  advance 900 verified102 (by decide +kernel)

def r104 : Nat := eval% run 153499 (2^153499-1) r103 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified104 : Good 153499 93600 r104 :=
  advance 900 verified103 (by decide +kernel)

def r105 : Nat := eval% run 153499 (2^153499-1) r104 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified105 : Good 153499 94500 r105 :=
  advance 900 verified104 (by decide +kernel)

def r106 : Nat := eval% run 153499 (2^153499-1) r105 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified106 : Good 153499 95400 r106 :=
  advance 900 verified105 (by decide +kernel)

def r107 : Nat := eval% run 153499 (2^153499-1) r106 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified107 : Good 153499 96300 r107 :=
  advance 900 verified106 (by decide +kernel)

def r108 : Nat := eval% run 153499 (2^153499-1) r107 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified108 : Good 153499 97200 r108 :=
  advance 900 verified107 (by decide +kernel)

def r109 : Nat := eval% run 153499 (2^153499-1) r108 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified109 : Good 153499 98100 r109 :=
  advance 900 verified108 (by decide +kernel)

def r110 : Nat := eval% run 153499 (2^153499-1) r109 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified110 : Good 153499 99000 r110 :=
  advance 900 verified109 (by decide +kernel)

def r111 : Nat := eval% run 153499 (2^153499-1) r110 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified111 : Good 153499 99900 r111 :=
  advance 900 verified110 (by decide +kernel)

def r112 : Nat := eval% run 153499 (2^153499-1) r111 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified112 : Good 153499 100800 r112 :=
  advance 900 verified111 (by decide +kernel)

def r113 : Nat := eval% run 153499 (2^153499-1) r112 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified113 : Good 153499 101700 r113 :=
  advance 900 verified112 (by decide +kernel)

def r114 : Nat := eval% run 153499 (2^153499-1) r113 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified114 : Good 153499 102600 r114 :=
  advance 900 verified113 (by decide +kernel)

def r115 : Nat := eval% run 153499 (2^153499-1) r114 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified115 : Good 153499 103500 r115 :=
  advance 900 verified114 (by decide +kernel)

def r116 : Nat := eval% run 153499 (2^153499-1) r115 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified116 : Good 153499 104400 r116 :=
  advance 900 verified115 (by decide +kernel)

def r117 : Nat := eval% run 153499 (2^153499-1) r116 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified117 : Good 153499 105300 r117 :=
  advance 900 verified116 (by decide +kernel)

def r118 : Nat := eval% run 153499 (2^153499-1) r117 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified118 : Good 153499 106200 r118 :=
  advance 900 verified117 (by decide +kernel)

def r119 : Nat := eval% run 153499 (2^153499-1) r118 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified119 : Good 153499 107100 r119 :=
  advance 900 verified118 (by decide +kernel)

def r120 : Nat := eval% run 153499 (2^153499-1) r119 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified120 : Good 153499 108000 r120 :=
  advance 900 verified119 (by decide +kernel)

def r121 : Nat := eval% run 153499 (2^153499-1) r120 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified121 : Good 153499 108900 r121 :=
  advance 900 verified120 (by decide +kernel)

def r122 : Nat := eval% run 153499 (2^153499-1) r121 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified122 : Good 153499 109800 r122 :=
  advance 900 verified121 (by decide +kernel)

def r123 : Nat := eval% run 153499 (2^153499-1) r122 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified123 : Good 153499 110700 r123 :=
  advance 900 verified122 (by decide +kernel)

def r124 : Nat := eval% run 153499 (2^153499-1) r123 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified124 : Good 153499 111600 r124 :=
  advance 900 verified123 (by decide +kernel)

def r125 : Nat := eval% run 153499 (2^153499-1) r124 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified125 : Good 153499 112500 r125 :=
  advance 900 verified124 (by decide +kernel)

def r126 : Nat := eval% run 153499 (2^153499-1) r125 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified126 : Good 153499 113400 r126 :=
  advance 900 verified125 (by decide +kernel)

def r127 : Nat := eval% run 153499 (2^153499-1) r126 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified127 : Good 153499 114300 r127 :=
  advance 900 verified126 (by decide +kernel)

def r128 : Nat := eval% run 153499 (2^153499-1) r127 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified128 : Good 153499 115200 r128 :=
  advance 900 verified127 (by decide +kernel)

def r129 : Nat := eval% run 153499 (2^153499-1) r128 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified129 : Good 153499 116100 r129 :=
  advance 900 verified128 (by decide +kernel)

def r130 : Nat := eval% run 153499 (2^153499-1) r129 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified130 : Good 153499 117000 r130 :=
  advance 900 verified129 (by decide +kernel)

def r131 : Nat := eval% run 153499 (2^153499-1) r130 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified131 : Good 153499 117900 r131 :=
  advance 900 verified130 (by decide +kernel)

def r132 : Nat := eval% run 153499 (2^153499-1) r131 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified132 : Good 153499 118800 r132 :=
  advance 900 verified131 (by decide +kernel)

def r133 : Nat := eval% run 153499 (2^153499-1) r132 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified133 : Good 153499 119700 r133 :=
  advance 900 verified132 (by decide +kernel)

def r134 : Nat := eval% run 153499 (2^153499-1) r133 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified134 : Good 153499 120600 r134 :=
  advance 900 verified133 (by decide +kernel)

def r135 : Nat := eval% run 153499 (2^153499-1) r134 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified135 : Good 153499 121500 r135 :=
  advance 900 verified134 (by decide +kernel)

def r136 : Nat := eval% run 153499 (2^153499-1) r135 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified136 : Good 153499 122400 r136 :=
  advance 900 verified135 (by decide +kernel)

def r137 : Nat := eval% run 153499 (2^153499-1) r136 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified137 : Good 153499 123300 r137 :=
  advance 900 verified136 (by decide +kernel)

def r138 : Nat := eval% run 153499 (2^153499-1) r137 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified138 : Good 153499 124200 r138 :=
  advance 900 verified137 (by decide +kernel)

def r139 : Nat := eval% run 153499 (2^153499-1) r138 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified139 : Good 153499 125100 r139 :=
  advance 900 verified138 (by decide +kernel)

def r140 : Nat := eval% run 153499 (2^153499-1) r139 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified140 : Good 153499 126000 r140 :=
  advance 900 verified139 (by decide +kernel)

def r141 : Nat := eval% run 153499 (2^153499-1) r140 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified141 : Good 153499 126900 r141 :=
  advance 900 verified140 (by decide +kernel)

def r142 : Nat := eval% run 153499 (2^153499-1) r141 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified142 : Good 153499 127800 r142 :=
  advance 900 verified141 (by decide +kernel)

def r143 : Nat := eval% run 153499 (2^153499-1) r142 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified143 : Good 153499 128700 r143 :=
  advance 900 verified142 (by decide +kernel)

def r144 : Nat := eval% run 153499 (2^153499-1) r143 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified144 : Good 153499 129600 r144 :=
  advance 900 verified143 (by decide +kernel)

def r145 : Nat := eval% run 153499 (2^153499-1) r144 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified145 : Good 153499 130500 r145 :=
  advance 900 verified144 (by decide +kernel)

def r146 : Nat := eval% run 153499 (2^153499-1) r145 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified146 : Good 153499 131400 r146 :=
  advance 900 verified145 (by decide +kernel)

def r147 : Nat := eval% run 153499 (2^153499-1) r146 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified147 : Good 153499 132300 r147 :=
  advance 900 verified146 (by decide +kernel)

def r148 : Nat := eval% run 153499 (2^153499-1) r147 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified148 : Good 153499 133200 r148 :=
  advance 900 verified147 (by decide +kernel)

def r149 : Nat := eval% run 153499 (2^153499-1) r148 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified149 : Good 153499 134100 r149 :=
  advance 900 verified148 (by decide +kernel)

def r150 : Nat := eval% run 153499 (2^153499-1) r149 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified150 : Good 153499 135000 r150 :=
  advance 900 verified149 (by decide +kernel)

def r151 : Nat := eval% run 153499 (2^153499-1) r150 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified151 : Good 153499 135900 r151 :=
  advance 900 verified150 (by decide +kernel)

def r152 : Nat := eval% run 153499 (2^153499-1) r151 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified152 : Good 153499 136800 r152 :=
  advance 900 verified151 (by decide +kernel)

def r153 : Nat := eval% run 153499 (2^153499-1) r152 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified153 : Good 153499 137700 r153 :=
  advance 900 verified152 (by decide +kernel)

def r154 : Nat := eval% run 153499 (2^153499-1) r153 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified154 : Good 153499 138600 r154 :=
  advance 900 verified153 (by decide +kernel)

def r155 : Nat := eval% run 153499 (2^153499-1) r154 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified155 : Good 153499 139500 r155 :=
  advance 900 verified154 (by decide +kernel)

def r156 : Nat := eval% run 153499 (2^153499-1) r155 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified156 : Good 153499 140400 r156 :=
  advance 900 verified155 (by decide +kernel)

def r157 : Nat := eval% run 153499 (2^153499-1) r156 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified157 : Good 153499 141300 r157 :=
  advance 900 verified156 (by decide +kernel)

def r158 : Nat := eval% run 153499 (2^153499-1) r157 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified158 : Good 153499 142200 r158 :=
  advance 900 verified157 (by decide +kernel)

def r159 : Nat := eval% run 153499 (2^153499-1) r158 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified159 : Good 153499 143100 r159 :=
  advance 900 verified158 (by decide +kernel)

def r160 : Nat := eval% run 153499 (2^153499-1) r159 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified160 : Good 153499 144000 r160 :=
  advance 900 verified159 (by decide +kernel)

def r161 : Nat := eval% run 153499 (2^153499-1) r160 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified161 : Good 153499 144900 r161 :=
  advance 900 verified160 (by decide +kernel)

def r162 : Nat := eval% run 153499 (2^153499-1) r161 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified162 : Good 153499 145800 r162 :=
  advance 900 verified161 (by decide +kernel)

def r163 : Nat := eval% run 153499 (2^153499-1) r162 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified163 : Good 153499 146700 r163 :=
  advance 900 verified162 (by decide +kernel)

def r164 : Nat := eval% run 153499 (2^153499-1) r163 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified164 : Good 153499 147600 r164 :=
  advance 900 verified163 (by decide +kernel)

def r165 : Nat := eval% run 153499 (2^153499-1) r164 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified165 : Good 153499 148500 r165 :=
  advance 900 verified164 (by decide +kernel)

def r166 : Nat := eval% run 153499 (2^153499-1) r165 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified166 : Good 153499 149400 r166 :=
  advance 900 verified165 (by decide +kernel)

def r167 : Nat := eval% run 153499 (2^153499-1) r166 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified167 : Good 153499 150300 r167 :=
  advance 900 verified166 (by decide +kernel)

def r168 : Nat := eval% run 153499 (2^153499-1) r167 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified168 : Good 153499 151200 r168 :=
  advance 900 verified167 (by decide +kernel)

def r169 : Nat := eval% run 153499 (2^153499-1) r168 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified169 : Good 153499 152100 r169 :=
  advance 900 verified168 (by decide +kernel)

def r170 : Nat := eval% run 153499 (2^153499-1) r169 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified170 : Good 153499 153000 r170 :=
  advance 900 verified169 (by decide +kernel)

def r171 : Nat := eval% run 153499 (2^153499-1) r170 499
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified171 : Good 153499 153499 r171 :=
  advance 499 verified170 (by decide +kernel)

end P153499

lemma notP153499 : ¬ Nat.Prime (2^153499-1) :=
  reject P153499.verified171 (by decide +kernel)

lemma notP160231 : ¬ Nat.Prime (2^160231-1) := direct 160231 1602311 (by decide +kernel)
lemma notP167107 : ¬ Nat.Prime (2^167107-1) := direct 167107 333441631447 (by decide +kernel)
lemma notP177691 : ¬ Nat.Prime (2^177691-1) := direct 177691 236741628503 (by decide +kernel)
lemma notP192307 : ¬ Nat.Prime (2^192307-1) := direct 192307 423827599781686423 (by decide +kernel)
lemma notP196051 : ¬ Nat.Prime (2^196051-1) := direct 196051 5145514451694917367194977 (by decide +kernel)

namespace P199831

lemma verified0 : Good 199831 0 3 := init 199831

def r1 : Nat := eval% run 199831 (2^199831-1) 3 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified1 : Good 199831 900 r1 :=
  advance 900 verified0 (by decide +kernel)

def r2 : Nat := eval% run 199831 (2^199831-1) r1 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified2 : Good 199831 1800 r2 :=
  advance 900 verified1 (by decide +kernel)

def r3 : Nat := eval% run 199831 (2^199831-1) r2 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified3 : Good 199831 2700 r3 :=
  advance 900 verified2 (by decide +kernel)

def r4 : Nat := eval% run 199831 (2^199831-1) r3 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified4 : Good 199831 3600 r4 :=
  advance 900 verified3 (by decide +kernel)

def r5 : Nat := eval% run 199831 (2^199831-1) r4 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified5 : Good 199831 4500 r5 :=
  advance 900 verified4 (by decide +kernel)

def r6 : Nat := eval% run 199831 (2^199831-1) r5 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified6 : Good 199831 5400 r6 :=
  advance 900 verified5 (by decide +kernel)

def r7 : Nat := eval% run 199831 (2^199831-1) r6 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified7 : Good 199831 6300 r7 :=
  advance 900 verified6 (by decide +kernel)

def r8 : Nat := eval% run 199831 (2^199831-1) r7 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified8 : Good 199831 7200 r8 :=
  advance 900 verified7 (by decide +kernel)

def r9 : Nat := eval% run 199831 (2^199831-1) r8 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified9 : Good 199831 8100 r9 :=
  advance 900 verified8 (by decide +kernel)

def r10 : Nat := eval% run 199831 (2^199831-1) r9 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified10 : Good 199831 9000 r10 :=
  advance 900 verified9 (by decide +kernel)

def r11 : Nat := eval% run 199831 (2^199831-1) r10 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified11 : Good 199831 9900 r11 :=
  advance 900 verified10 (by decide +kernel)

def r12 : Nat := eval% run 199831 (2^199831-1) r11 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified12 : Good 199831 10800 r12 :=
  advance 900 verified11 (by decide +kernel)

def r13 : Nat := eval% run 199831 (2^199831-1) r12 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified13 : Good 199831 11700 r13 :=
  advance 900 verified12 (by decide +kernel)

def r14 : Nat := eval% run 199831 (2^199831-1) r13 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified14 : Good 199831 12600 r14 :=
  advance 900 verified13 (by decide +kernel)

def r15 : Nat := eval% run 199831 (2^199831-1) r14 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified15 : Good 199831 13500 r15 :=
  advance 900 verified14 (by decide +kernel)

def r16 : Nat := eval% run 199831 (2^199831-1) r15 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified16 : Good 199831 14400 r16 :=
  advance 900 verified15 (by decide +kernel)

def r17 : Nat := eval% run 199831 (2^199831-1) r16 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified17 : Good 199831 15300 r17 :=
  advance 900 verified16 (by decide +kernel)

def r18 : Nat := eval% run 199831 (2^199831-1) r17 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified18 : Good 199831 16200 r18 :=
  advance 900 verified17 (by decide +kernel)

def r19 : Nat := eval% run 199831 (2^199831-1) r18 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified19 : Good 199831 17100 r19 :=
  advance 900 verified18 (by decide +kernel)

def r20 : Nat := eval% run 199831 (2^199831-1) r19 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified20 : Good 199831 18000 r20 :=
  advance 900 verified19 (by decide +kernel)

def r21 : Nat := eval% run 199831 (2^199831-1) r20 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified21 : Good 199831 18900 r21 :=
  advance 900 verified20 (by decide +kernel)

def r22 : Nat := eval% run 199831 (2^199831-1) r21 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified22 : Good 199831 19800 r22 :=
  advance 900 verified21 (by decide +kernel)

def r23 : Nat := eval% run 199831 (2^199831-1) r22 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified23 : Good 199831 20700 r23 :=
  advance 900 verified22 (by decide +kernel)

def r24 : Nat := eval% run 199831 (2^199831-1) r23 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified24 : Good 199831 21600 r24 :=
  advance 900 verified23 (by decide +kernel)

def r25 : Nat := eval% run 199831 (2^199831-1) r24 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified25 : Good 199831 22500 r25 :=
  advance 900 verified24 (by decide +kernel)

def r26 : Nat := eval% run 199831 (2^199831-1) r25 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified26 : Good 199831 23400 r26 :=
  advance 900 verified25 (by decide +kernel)

def r27 : Nat := eval% run 199831 (2^199831-1) r26 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified27 : Good 199831 24300 r27 :=
  advance 900 verified26 (by decide +kernel)

def r28 : Nat := eval% run 199831 (2^199831-1) r27 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified28 : Good 199831 25200 r28 :=
  advance 900 verified27 (by decide +kernel)

def r29 : Nat := eval% run 199831 (2^199831-1) r28 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified29 : Good 199831 26100 r29 :=
  advance 900 verified28 (by decide +kernel)

def r30 : Nat := eval% run 199831 (2^199831-1) r29 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified30 : Good 199831 27000 r30 :=
  advance 900 verified29 (by decide +kernel)

def r31 : Nat := eval% run 199831 (2^199831-1) r30 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified31 : Good 199831 27900 r31 :=
  advance 900 verified30 (by decide +kernel)

def r32 : Nat := eval% run 199831 (2^199831-1) r31 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified32 : Good 199831 28800 r32 :=
  advance 900 verified31 (by decide +kernel)

def r33 : Nat := eval% run 199831 (2^199831-1) r32 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified33 : Good 199831 29700 r33 :=
  advance 900 verified32 (by decide +kernel)

def r34 : Nat := eval% run 199831 (2^199831-1) r33 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified34 : Good 199831 30600 r34 :=
  advance 900 verified33 (by decide +kernel)

def r35 : Nat := eval% run 199831 (2^199831-1) r34 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified35 : Good 199831 31500 r35 :=
  advance 900 verified34 (by decide +kernel)

def r36 : Nat := eval% run 199831 (2^199831-1) r35 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified36 : Good 199831 32400 r36 :=
  advance 900 verified35 (by decide +kernel)

def r37 : Nat := eval% run 199831 (2^199831-1) r36 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified37 : Good 199831 33300 r37 :=
  advance 900 verified36 (by decide +kernel)

def r38 : Nat := eval% run 199831 (2^199831-1) r37 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified38 : Good 199831 34200 r38 :=
  advance 900 verified37 (by decide +kernel)

def r39 : Nat := eval% run 199831 (2^199831-1) r38 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified39 : Good 199831 35100 r39 :=
  advance 900 verified38 (by decide +kernel)

def r40 : Nat := eval% run 199831 (2^199831-1) r39 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified40 : Good 199831 36000 r40 :=
  advance 900 verified39 (by decide +kernel)

def r41 : Nat := eval% run 199831 (2^199831-1) r40 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified41 : Good 199831 36900 r41 :=
  advance 900 verified40 (by decide +kernel)

def r42 : Nat := eval% run 199831 (2^199831-1) r41 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified42 : Good 199831 37800 r42 :=
  advance 900 verified41 (by decide +kernel)

def r43 : Nat := eval% run 199831 (2^199831-1) r42 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified43 : Good 199831 38700 r43 :=
  advance 900 verified42 (by decide +kernel)

def r44 : Nat := eval% run 199831 (2^199831-1) r43 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified44 : Good 199831 39600 r44 :=
  advance 900 verified43 (by decide +kernel)

def r45 : Nat := eval% run 199831 (2^199831-1) r44 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified45 : Good 199831 40500 r45 :=
  advance 900 verified44 (by decide +kernel)

def r46 : Nat := eval% run 199831 (2^199831-1) r45 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified46 : Good 199831 41400 r46 :=
  advance 900 verified45 (by decide +kernel)

def r47 : Nat := eval% run 199831 (2^199831-1) r46 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified47 : Good 199831 42300 r47 :=
  advance 900 verified46 (by decide +kernel)

def r48 : Nat := eval% run 199831 (2^199831-1) r47 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified48 : Good 199831 43200 r48 :=
  advance 900 verified47 (by decide +kernel)

def r49 : Nat := eval% run 199831 (2^199831-1) r48 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified49 : Good 199831 44100 r49 :=
  advance 900 verified48 (by decide +kernel)

def r50 : Nat := eval% run 199831 (2^199831-1) r49 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified50 : Good 199831 45000 r50 :=
  advance 900 verified49 (by decide +kernel)

def r51 : Nat := eval% run 199831 (2^199831-1) r50 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified51 : Good 199831 45900 r51 :=
  advance 900 verified50 (by decide +kernel)

def r52 : Nat := eval% run 199831 (2^199831-1) r51 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified52 : Good 199831 46800 r52 :=
  advance 900 verified51 (by decide +kernel)

def r53 : Nat := eval% run 199831 (2^199831-1) r52 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified53 : Good 199831 47700 r53 :=
  advance 900 verified52 (by decide +kernel)

def r54 : Nat := eval% run 199831 (2^199831-1) r53 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified54 : Good 199831 48600 r54 :=
  advance 900 verified53 (by decide +kernel)

def r55 : Nat := eval% run 199831 (2^199831-1) r54 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified55 : Good 199831 49500 r55 :=
  advance 900 verified54 (by decide +kernel)

def r56 : Nat := eval% run 199831 (2^199831-1) r55 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified56 : Good 199831 50400 r56 :=
  advance 900 verified55 (by decide +kernel)

def r57 : Nat := eval% run 199831 (2^199831-1) r56 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified57 : Good 199831 51300 r57 :=
  advance 900 verified56 (by decide +kernel)

def r58 : Nat := eval% run 199831 (2^199831-1) r57 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified58 : Good 199831 52200 r58 :=
  advance 900 verified57 (by decide +kernel)

def r59 : Nat := eval% run 199831 (2^199831-1) r58 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified59 : Good 199831 53100 r59 :=
  advance 900 verified58 (by decide +kernel)

def r60 : Nat := eval% run 199831 (2^199831-1) r59 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified60 : Good 199831 54000 r60 :=
  advance 900 verified59 (by decide +kernel)

def r61 : Nat := eval% run 199831 (2^199831-1) r60 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified61 : Good 199831 54900 r61 :=
  advance 900 verified60 (by decide +kernel)

def r62 : Nat := eval% run 199831 (2^199831-1) r61 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified62 : Good 199831 55800 r62 :=
  advance 900 verified61 (by decide +kernel)

def r63 : Nat := eval% run 199831 (2^199831-1) r62 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified63 : Good 199831 56700 r63 :=
  advance 900 verified62 (by decide +kernel)

def r64 : Nat := eval% run 199831 (2^199831-1) r63 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified64 : Good 199831 57600 r64 :=
  advance 900 verified63 (by decide +kernel)

def r65 : Nat := eval% run 199831 (2^199831-1) r64 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified65 : Good 199831 58500 r65 :=
  advance 900 verified64 (by decide +kernel)

def r66 : Nat := eval% run 199831 (2^199831-1) r65 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified66 : Good 199831 59400 r66 :=
  advance 900 verified65 (by decide +kernel)

def r67 : Nat := eval% run 199831 (2^199831-1) r66 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified67 : Good 199831 60300 r67 :=
  advance 900 verified66 (by decide +kernel)

def r68 : Nat := eval% run 199831 (2^199831-1) r67 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified68 : Good 199831 61200 r68 :=
  advance 900 verified67 (by decide +kernel)

def r69 : Nat := eval% run 199831 (2^199831-1) r68 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified69 : Good 199831 62100 r69 :=
  advance 900 verified68 (by decide +kernel)

def r70 : Nat := eval% run 199831 (2^199831-1) r69 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified70 : Good 199831 63000 r70 :=
  advance 900 verified69 (by decide +kernel)

def r71 : Nat := eval% run 199831 (2^199831-1) r70 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified71 : Good 199831 63900 r71 :=
  advance 900 verified70 (by decide +kernel)

def r72 : Nat := eval% run 199831 (2^199831-1) r71 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified72 : Good 199831 64800 r72 :=
  advance 900 verified71 (by decide +kernel)

def r73 : Nat := eval% run 199831 (2^199831-1) r72 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified73 : Good 199831 65700 r73 :=
  advance 900 verified72 (by decide +kernel)

def r74 : Nat := eval% run 199831 (2^199831-1) r73 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified74 : Good 199831 66600 r74 :=
  advance 900 verified73 (by decide +kernel)

def r75 : Nat := eval% run 199831 (2^199831-1) r74 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified75 : Good 199831 67500 r75 :=
  advance 900 verified74 (by decide +kernel)

def r76 : Nat := eval% run 199831 (2^199831-1) r75 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified76 : Good 199831 68400 r76 :=
  advance 900 verified75 (by decide +kernel)

def r77 : Nat := eval% run 199831 (2^199831-1) r76 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified77 : Good 199831 69300 r77 :=
  advance 900 verified76 (by decide +kernel)

def r78 : Nat := eval% run 199831 (2^199831-1) r77 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified78 : Good 199831 70200 r78 :=
  advance 900 verified77 (by decide +kernel)

def r79 : Nat := eval% run 199831 (2^199831-1) r78 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified79 : Good 199831 71100 r79 :=
  advance 900 verified78 (by decide +kernel)

def r80 : Nat := eval% run 199831 (2^199831-1) r79 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified80 : Good 199831 72000 r80 :=
  advance 900 verified79 (by decide +kernel)

def r81 : Nat := eval% run 199831 (2^199831-1) r80 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified81 : Good 199831 72900 r81 :=
  advance 900 verified80 (by decide +kernel)

def r82 : Nat := eval% run 199831 (2^199831-1) r81 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified82 : Good 199831 73800 r82 :=
  advance 900 verified81 (by decide +kernel)

def r83 : Nat := eval% run 199831 (2^199831-1) r82 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified83 : Good 199831 74700 r83 :=
  advance 900 verified82 (by decide +kernel)

def r84 : Nat := eval% run 199831 (2^199831-1) r83 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified84 : Good 199831 75600 r84 :=
  advance 900 verified83 (by decide +kernel)

def r85 : Nat := eval% run 199831 (2^199831-1) r84 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified85 : Good 199831 76500 r85 :=
  advance 900 verified84 (by decide +kernel)

def r86 : Nat := eval% run 199831 (2^199831-1) r85 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified86 : Good 199831 77400 r86 :=
  advance 900 verified85 (by decide +kernel)

def r87 : Nat := eval% run 199831 (2^199831-1) r86 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified87 : Good 199831 78300 r87 :=
  advance 900 verified86 (by decide +kernel)

def r88 : Nat := eval% run 199831 (2^199831-1) r87 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified88 : Good 199831 79200 r88 :=
  advance 900 verified87 (by decide +kernel)

def r89 : Nat := eval% run 199831 (2^199831-1) r88 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified89 : Good 199831 80100 r89 :=
  advance 900 verified88 (by decide +kernel)

def r90 : Nat := eval% run 199831 (2^199831-1) r89 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified90 : Good 199831 81000 r90 :=
  advance 900 verified89 (by decide +kernel)

def r91 : Nat := eval% run 199831 (2^199831-1) r90 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified91 : Good 199831 81900 r91 :=
  advance 900 verified90 (by decide +kernel)

def r92 : Nat := eval% run 199831 (2^199831-1) r91 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified92 : Good 199831 82800 r92 :=
  advance 900 verified91 (by decide +kernel)

def r93 : Nat := eval% run 199831 (2^199831-1) r92 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified93 : Good 199831 83700 r93 :=
  advance 900 verified92 (by decide +kernel)

def r94 : Nat := eval% run 199831 (2^199831-1) r93 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified94 : Good 199831 84600 r94 :=
  advance 900 verified93 (by decide +kernel)

def r95 : Nat := eval% run 199831 (2^199831-1) r94 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified95 : Good 199831 85500 r95 :=
  advance 900 verified94 (by decide +kernel)

def r96 : Nat := eval% run 199831 (2^199831-1) r95 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified96 : Good 199831 86400 r96 :=
  advance 900 verified95 (by decide +kernel)

def r97 : Nat := eval% run 199831 (2^199831-1) r96 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified97 : Good 199831 87300 r97 :=
  advance 900 verified96 (by decide +kernel)

def r98 : Nat := eval% run 199831 (2^199831-1) r97 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified98 : Good 199831 88200 r98 :=
  advance 900 verified97 (by decide +kernel)

def r99 : Nat := eval% run 199831 (2^199831-1) r98 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified99 : Good 199831 89100 r99 :=
  advance 900 verified98 (by decide +kernel)

def r100 : Nat := eval% run 199831 (2^199831-1) r99 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified100 : Good 199831 90000 r100 :=
  advance 900 verified99 (by decide +kernel)

def r101 : Nat := eval% run 199831 (2^199831-1) r100 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified101 : Good 199831 90900 r101 :=
  advance 900 verified100 (by decide +kernel)

def r102 : Nat := eval% run 199831 (2^199831-1) r101 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified102 : Good 199831 91800 r102 :=
  advance 900 verified101 (by decide +kernel)

def r103 : Nat := eval% run 199831 (2^199831-1) r102 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified103 : Good 199831 92700 r103 :=
  advance 900 verified102 (by decide +kernel)

def r104 : Nat := eval% run 199831 (2^199831-1) r103 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified104 : Good 199831 93600 r104 :=
  advance 900 verified103 (by decide +kernel)

def r105 : Nat := eval% run 199831 (2^199831-1) r104 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified105 : Good 199831 94500 r105 :=
  advance 900 verified104 (by decide +kernel)

def r106 : Nat := eval% run 199831 (2^199831-1) r105 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified106 : Good 199831 95400 r106 :=
  advance 900 verified105 (by decide +kernel)

def r107 : Nat := eval% run 199831 (2^199831-1) r106 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified107 : Good 199831 96300 r107 :=
  advance 900 verified106 (by decide +kernel)

def r108 : Nat := eval% run 199831 (2^199831-1) r107 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified108 : Good 199831 97200 r108 :=
  advance 900 verified107 (by decide +kernel)

def r109 : Nat := eval% run 199831 (2^199831-1) r108 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified109 : Good 199831 98100 r109 :=
  advance 900 verified108 (by decide +kernel)

def r110 : Nat := eval% run 199831 (2^199831-1) r109 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified110 : Good 199831 99000 r110 :=
  advance 900 verified109 (by decide +kernel)

def r111 : Nat := eval% run 199831 (2^199831-1) r110 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified111 : Good 199831 99900 r111 :=
  advance 900 verified110 (by decide +kernel)

def r112 : Nat := eval% run 199831 (2^199831-1) r111 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified112 : Good 199831 100800 r112 :=
  advance 900 verified111 (by decide +kernel)

def r113 : Nat := eval% run 199831 (2^199831-1) r112 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified113 : Good 199831 101700 r113 :=
  advance 900 verified112 (by decide +kernel)

def r114 : Nat := eval% run 199831 (2^199831-1) r113 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified114 : Good 199831 102600 r114 :=
  advance 900 verified113 (by decide +kernel)

def r115 : Nat := eval% run 199831 (2^199831-1) r114 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified115 : Good 199831 103500 r115 :=
  advance 900 verified114 (by decide +kernel)

def r116 : Nat := eval% run 199831 (2^199831-1) r115 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified116 : Good 199831 104400 r116 :=
  advance 900 verified115 (by decide +kernel)

def r117 : Nat := eval% run 199831 (2^199831-1) r116 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified117 : Good 199831 105300 r117 :=
  advance 900 verified116 (by decide +kernel)

def r118 : Nat := eval% run 199831 (2^199831-1) r117 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified118 : Good 199831 106200 r118 :=
  advance 900 verified117 (by decide +kernel)

def r119 : Nat := eval% run 199831 (2^199831-1) r118 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified119 : Good 199831 107100 r119 :=
  advance 900 verified118 (by decide +kernel)

def r120 : Nat := eval% run 199831 (2^199831-1) r119 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified120 : Good 199831 108000 r120 :=
  advance 900 verified119 (by decide +kernel)

def r121 : Nat := eval% run 199831 (2^199831-1) r120 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified121 : Good 199831 108900 r121 :=
  advance 900 verified120 (by decide +kernel)

def r122 : Nat := eval% run 199831 (2^199831-1) r121 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified122 : Good 199831 109800 r122 :=
  advance 900 verified121 (by decide +kernel)

def r123 : Nat := eval% run 199831 (2^199831-1) r122 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified123 : Good 199831 110700 r123 :=
  advance 900 verified122 (by decide +kernel)

def r124 : Nat := eval% run 199831 (2^199831-1) r123 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified124 : Good 199831 111600 r124 :=
  advance 900 verified123 (by decide +kernel)

def r125 : Nat := eval% run 199831 (2^199831-1) r124 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified125 : Good 199831 112500 r125 :=
  advance 900 verified124 (by decide +kernel)

def r126 : Nat := eval% run 199831 (2^199831-1) r125 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified126 : Good 199831 113400 r126 :=
  advance 900 verified125 (by decide +kernel)

def r127 : Nat := eval% run 199831 (2^199831-1) r126 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified127 : Good 199831 114300 r127 :=
  advance 900 verified126 (by decide +kernel)

def r128 : Nat := eval% run 199831 (2^199831-1) r127 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified128 : Good 199831 115200 r128 :=
  advance 900 verified127 (by decide +kernel)

def r129 : Nat := eval% run 199831 (2^199831-1) r128 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified129 : Good 199831 116100 r129 :=
  advance 900 verified128 (by decide +kernel)

def r130 : Nat := eval% run 199831 (2^199831-1) r129 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified130 : Good 199831 117000 r130 :=
  advance 900 verified129 (by decide +kernel)

def r131 : Nat := eval% run 199831 (2^199831-1) r130 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified131 : Good 199831 117900 r131 :=
  advance 900 verified130 (by decide +kernel)

def r132 : Nat := eval% run 199831 (2^199831-1) r131 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified132 : Good 199831 118800 r132 :=
  advance 900 verified131 (by decide +kernel)

def r133 : Nat := eval% run 199831 (2^199831-1) r132 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified133 : Good 199831 119700 r133 :=
  advance 900 verified132 (by decide +kernel)

def r134 : Nat := eval% run 199831 (2^199831-1) r133 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified134 : Good 199831 120600 r134 :=
  advance 900 verified133 (by decide +kernel)

def r135 : Nat := eval% run 199831 (2^199831-1) r134 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified135 : Good 199831 121500 r135 :=
  advance 900 verified134 (by decide +kernel)

def r136 : Nat := eval% run 199831 (2^199831-1) r135 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified136 : Good 199831 122400 r136 :=
  advance 900 verified135 (by decide +kernel)

def r137 : Nat := eval% run 199831 (2^199831-1) r136 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified137 : Good 199831 123300 r137 :=
  advance 900 verified136 (by decide +kernel)

def r138 : Nat := eval% run 199831 (2^199831-1) r137 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified138 : Good 199831 124200 r138 :=
  advance 900 verified137 (by decide +kernel)

def r139 : Nat := eval% run 199831 (2^199831-1) r138 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified139 : Good 199831 125100 r139 :=
  advance 900 verified138 (by decide +kernel)

def r140 : Nat := eval% run 199831 (2^199831-1) r139 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified140 : Good 199831 126000 r140 :=
  advance 900 verified139 (by decide +kernel)

def r141 : Nat := eval% run 199831 (2^199831-1) r140 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified141 : Good 199831 126900 r141 :=
  advance 900 verified140 (by decide +kernel)

def r142 : Nat := eval% run 199831 (2^199831-1) r141 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified142 : Good 199831 127800 r142 :=
  advance 900 verified141 (by decide +kernel)

def r143 : Nat := eval% run 199831 (2^199831-1) r142 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified143 : Good 199831 128700 r143 :=
  advance 900 verified142 (by decide +kernel)

def r144 : Nat := eval% run 199831 (2^199831-1) r143 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified144 : Good 199831 129600 r144 :=
  advance 900 verified143 (by decide +kernel)

def r145 : Nat := eval% run 199831 (2^199831-1) r144 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified145 : Good 199831 130500 r145 :=
  advance 900 verified144 (by decide +kernel)

def r146 : Nat := eval% run 199831 (2^199831-1) r145 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified146 : Good 199831 131400 r146 :=
  advance 900 verified145 (by decide +kernel)

def r147 : Nat := eval% run 199831 (2^199831-1) r146 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified147 : Good 199831 132300 r147 :=
  advance 900 verified146 (by decide +kernel)

def r148 : Nat := eval% run 199831 (2^199831-1) r147 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified148 : Good 199831 133200 r148 :=
  advance 900 verified147 (by decide +kernel)

def r149 : Nat := eval% run 199831 (2^199831-1) r148 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified149 : Good 199831 134100 r149 :=
  advance 900 verified148 (by decide +kernel)

def r150 : Nat := eval% run 199831 (2^199831-1) r149 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified150 : Good 199831 135000 r150 :=
  advance 900 verified149 (by decide +kernel)

def r151 : Nat := eval% run 199831 (2^199831-1) r150 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified151 : Good 199831 135900 r151 :=
  advance 900 verified150 (by decide +kernel)

def r152 : Nat := eval% run 199831 (2^199831-1) r151 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified152 : Good 199831 136800 r152 :=
  advance 900 verified151 (by decide +kernel)

def r153 : Nat := eval% run 199831 (2^199831-1) r152 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified153 : Good 199831 137700 r153 :=
  advance 900 verified152 (by decide +kernel)

def r154 : Nat := eval% run 199831 (2^199831-1) r153 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified154 : Good 199831 138600 r154 :=
  advance 900 verified153 (by decide +kernel)

def r155 : Nat := eval% run 199831 (2^199831-1) r154 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified155 : Good 199831 139500 r155 :=
  advance 900 verified154 (by decide +kernel)

def r156 : Nat := eval% run 199831 (2^199831-1) r155 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified156 : Good 199831 140400 r156 :=
  advance 900 verified155 (by decide +kernel)

def r157 : Nat := eval% run 199831 (2^199831-1) r156 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified157 : Good 199831 141300 r157 :=
  advance 900 verified156 (by decide +kernel)

def r158 : Nat := eval% run 199831 (2^199831-1) r157 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified158 : Good 199831 142200 r158 :=
  advance 900 verified157 (by decide +kernel)

def r159 : Nat := eval% run 199831 (2^199831-1) r158 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified159 : Good 199831 143100 r159 :=
  advance 900 verified158 (by decide +kernel)

def r160 : Nat := eval% run 199831 (2^199831-1) r159 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified160 : Good 199831 144000 r160 :=
  advance 900 verified159 (by decide +kernel)

def r161 : Nat := eval% run 199831 (2^199831-1) r160 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified161 : Good 199831 144900 r161 :=
  advance 900 verified160 (by decide +kernel)

def r162 : Nat := eval% run 199831 (2^199831-1) r161 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified162 : Good 199831 145800 r162 :=
  advance 900 verified161 (by decide +kernel)

def r163 : Nat := eval% run 199831 (2^199831-1) r162 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified163 : Good 199831 146700 r163 :=
  advance 900 verified162 (by decide +kernel)

def r164 : Nat := eval% run 199831 (2^199831-1) r163 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified164 : Good 199831 147600 r164 :=
  advance 900 verified163 (by decide +kernel)

def r165 : Nat := eval% run 199831 (2^199831-1) r164 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified165 : Good 199831 148500 r165 :=
  advance 900 verified164 (by decide +kernel)

def r166 : Nat := eval% run 199831 (2^199831-1) r165 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified166 : Good 199831 149400 r166 :=
  advance 900 verified165 (by decide +kernel)

def r167 : Nat := eval% run 199831 (2^199831-1) r166 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified167 : Good 199831 150300 r167 :=
  advance 900 verified166 (by decide +kernel)

def r168 : Nat := eval% run 199831 (2^199831-1) r167 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified168 : Good 199831 151200 r168 :=
  advance 900 verified167 (by decide +kernel)

def r169 : Nat := eval% run 199831 (2^199831-1) r168 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified169 : Good 199831 152100 r169 :=
  advance 900 verified168 (by decide +kernel)

def r170 : Nat := eval% run 199831 (2^199831-1) r169 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified170 : Good 199831 153000 r170 :=
  advance 900 verified169 (by decide +kernel)

def r171 : Nat := eval% run 199831 (2^199831-1) r170 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified171 : Good 199831 153900 r171 :=
  advance 900 verified170 (by decide +kernel)

def r172 : Nat := eval% run 199831 (2^199831-1) r171 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified172 : Good 199831 154800 r172 :=
  advance 900 verified171 (by decide +kernel)

def r173 : Nat := eval% run 199831 (2^199831-1) r172 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified173 : Good 199831 155700 r173 :=
  advance 900 verified172 (by decide +kernel)

def r174 : Nat := eval% run 199831 (2^199831-1) r173 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified174 : Good 199831 156600 r174 :=
  advance 900 verified173 (by decide +kernel)

def r175 : Nat := eval% run 199831 (2^199831-1) r174 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified175 : Good 199831 157500 r175 :=
  advance 900 verified174 (by decide +kernel)

def r176 : Nat := eval% run 199831 (2^199831-1) r175 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified176 : Good 199831 158400 r176 :=
  advance 900 verified175 (by decide +kernel)

def r177 : Nat := eval% run 199831 (2^199831-1) r176 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified177 : Good 199831 159300 r177 :=
  advance 900 verified176 (by decide +kernel)

def r178 : Nat := eval% run 199831 (2^199831-1) r177 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified178 : Good 199831 160200 r178 :=
  advance 900 verified177 (by decide +kernel)

def r179 : Nat := eval% run 199831 (2^199831-1) r178 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified179 : Good 199831 161100 r179 :=
  advance 900 verified178 (by decide +kernel)

def r180 : Nat := eval% run 199831 (2^199831-1) r179 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified180 : Good 199831 162000 r180 :=
  advance 900 verified179 (by decide +kernel)

def r181 : Nat := eval% run 199831 (2^199831-1) r180 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified181 : Good 199831 162900 r181 :=
  advance 900 verified180 (by decide +kernel)

def r182 : Nat := eval% run 199831 (2^199831-1) r181 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified182 : Good 199831 163800 r182 :=
  advance 900 verified181 (by decide +kernel)

def r183 : Nat := eval% run 199831 (2^199831-1) r182 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified183 : Good 199831 164700 r183 :=
  advance 900 verified182 (by decide +kernel)

def r184 : Nat := eval% run 199831 (2^199831-1) r183 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified184 : Good 199831 165600 r184 :=
  advance 900 verified183 (by decide +kernel)

def r185 : Nat := eval% run 199831 (2^199831-1) r184 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified185 : Good 199831 166500 r185 :=
  advance 900 verified184 (by decide +kernel)

def r186 : Nat := eval% run 199831 (2^199831-1) r185 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified186 : Good 199831 167400 r186 :=
  advance 900 verified185 (by decide +kernel)

def r187 : Nat := eval% run 199831 (2^199831-1) r186 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified187 : Good 199831 168300 r187 :=
  advance 900 verified186 (by decide +kernel)

def r188 : Nat := eval% run 199831 (2^199831-1) r187 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified188 : Good 199831 169200 r188 :=
  advance 900 verified187 (by decide +kernel)

def r189 : Nat := eval% run 199831 (2^199831-1) r188 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified189 : Good 199831 170100 r189 :=
  advance 900 verified188 (by decide +kernel)

def r190 : Nat := eval% run 199831 (2^199831-1) r189 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified190 : Good 199831 171000 r190 :=
  advance 900 verified189 (by decide +kernel)

def r191 : Nat := eval% run 199831 (2^199831-1) r190 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified191 : Good 199831 171900 r191 :=
  advance 900 verified190 (by decide +kernel)

def r192 : Nat := eval% run 199831 (2^199831-1) r191 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified192 : Good 199831 172800 r192 :=
  advance 900 verified191 (by decide +kernel)

def r193 : Nat := eval% run 199831 (2^199831-1) r192 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified193 : Good 199831 173700 r193 :=
  advance 900 verified192 (by decide +kernel)

def r194 : Nat := eval% run 199831 (2^199831-1) r193 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified194 : Good 199831 174600 r194 :=
  advance 900 verified193 (by decide +kernel)

def r195 : Nat := eval% run 199831 (2^199831-1) r194 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified195 : Good 199831 175500 r195 :=
  advance 900 verified194 (by decide +kernel)

def r196 : Nat := eval% run 199831 (2^199831-1) r195 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified196 : Good 199831 176400 r196 :=
  advance 900 verified195 (by decide +kernel)

def r197 : Nat := eval% run 199831 (2^199831-1) r196 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified197 : Good 199831 177300 r197 :=
  advance 900 verified196 (by decide +kernel)

def r198 : Nat := eval% run 199831 (2^199831-1) r197 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified198 : Good 199831 178200 r198 :=
  advance 900 verified197 (by decide +kernel)

def r199 : Nat := eval% run 199831 (2^199831-1) r198 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified199 : Good 199831 179100 r199 :=
  advance 900 verified198 (by decide +kernel)

def r200 : Nat := eval% run 199831 (2^199831-1) r199 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified200 : Good 199831 180000 r200 :=
  advance 900 verified199 (by decide +kernel)

def r201 : Nat := eval% run 199831 (2^199831-1) r200 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified201 : Good 199831 180900 r201 :=
  advance 900 verified200 (by decide +kernel)

def r202 : Nat := eval% run 199831 (2^199831-1) r201 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified202 : Good 199831 181800 r202 :=
  advance 900 verified201 (by decide +kernel)

def r203 : Nat := eval% run 199831 (2^199831-1) r202 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified203 : Good 199831 182700 r203 :=
  advance 900 verified202 (by decide +kernel)

def r204 : Nat := eval% run 199831 (2^199831-1) r203 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified204 : Good 199831 183600 r204 :=
  advance 900 verified203 (by decide +kernel)

def r205 : Nat := eval% run 199831 (2^199831-1) r204 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified205 : Good 199831 184500 r205 :=
  advance 900 verified204 (by decide +kernel)

def r206 : Nat := eval% run 199831 (2^199831-1) r205 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified206 : Good 199831 185400 r206 :=
  advance 900 verified205 (by decide +kernel)

def r207 : Nat := eval% run 199831 (2^199831-1) r206 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified207 : Good 199831 186300 r207 :=
  advance 900 verified206 (by decide +kernel)

def r208 : Nat := eval% run 199831 (2^199831-1) r207 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified208 : Good 199831 187200 r208 :=
  advance 900 verified207 (by decide +kernel)

def r209 : Nat := eval% run 199831 (2^199831-1) r208 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified209 : Good 199831 188100 r209 :=
  advance 900 verified208 (by decide +kernel)

def r210 : Nat := eval% run 199831 (2^199831-1) r209 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified210 : Good 199831 189000 r210 :=
  advance 900 verified209 (by decide +kernel)

def r211 : Nat := eval% run 199831 (2^199831-1) r210 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified211 : Good 199831 189900 r211 :=
  advance 900 verified210 (by decide +kernel)

def r212 : Nat := eval% run 199831 (2^199831-1) r211 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified212 : Good 199831 190800 r212 :=
  advance 900 verified211 (by decide +kernel)

def r213 : Nat := eval% run 199831 (2^199831-1) r212 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified213 : Good 199831 191700 r213 :=
  advance 900 verified212 (by decide +kernel)

def r214 : Nat := eval% run 199831 (2^199831-1) r213 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified214 : Good 199831 192600 r214 :=
  advance 900 verified213 (by decide +kernel)

def r215 : Nat := eval% run 199831 (2^199831-1) r214 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified215 : Good 199831 193500 r215 :=
  advance 900 verified214 (by decide +kernel)

def r216 : Nat := eval% run 199831 (2^199831-1) r215 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified216 : Good 199831 194400 r216 :=
  advance 900 verified215 (by decide +kernel)

def r217 : Nat := eval% run 199831 (2^199831-1) r216 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified217 : Good 199831 195300 r217 :=
  advance 900 verified216 (by decide +kernel)

def r218 : Nat := eval% run 199831 (2^199831-1) r217 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified218 : Good 199831 196200 r218 :=
  advance 900 verified217 (by decide +kernel)

def r219 : Nat := eval% run 199831 (2^199831-1) r218 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified219 : Good 199831 197100 r219 :=
  advance 900 verified218 (by decide +kernel)

def r220 : Nat := eval% run 199831 (2^199831-1) r219 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified220 : Good 199831 198000 r220 :=
  advance 900 verified219 (by decide +kernel)

def r221 : Nat := eval% run 199831 (2^199831-1) r220 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified221 : Good 199831 198900 r221 :=
  advance 900 verified220 (by decide +kernel)

def r222 : Nat := eval% run 199831 (2^199831-1) r221 900
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified222 : Good 199831 199800 r222 :=
  advance 900 verified221 (by decide +kernel)

def r223 : Nat := eval% run 199831 (2^199831-1) r222 31
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
lemma verified223 : Good 199831 199831 r223 :=
  advance 31 verified222 (by decide +kernel)

end P199831

lemma notP199831 : ¬ Nat.Prime (2^199831-1) :=
  reject P199831.verified223 (by decide +kernel)


lemma all_checked : checked casesP :=
  ⟨notP499, notP787, notP1471, notP1867,
   notP2767, notP3271, notP4999, notP5647,
   notP8599, notP13099, notP14107, notP16231,
   notP19687, notP22171, notP24799, notP33547,
   notP40099, notP43591, notP52951, notP63211,
   notP65371, notP67567, notP79087, notP88951,
   notP94099, notP99391, notP104827, notP107599,
   notP116131, notP119047, notP124987, notP131071,
   notP153499, notP160231, notP167107, notP177691,
   notP192307, notP196051, notP199831, trivial⟩

end A243957Bound

open A243957Bound in
theorem OMA.solution : OMA.R_oeis_a243957_R1_H1_R1.H1 := by
  intro n hlo hhi hp hm
  exact member all_checked _ (exhaustive ⟨n, by omega⟩ hlo hp hm)
