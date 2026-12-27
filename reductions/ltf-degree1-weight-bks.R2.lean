import OMAStatements.S_ltf_degree1_weight_bks
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

-- Credit: @retiredrats
-- Source problem: https://lefttosolve.com/p/ltf-degree1-weight-bks
-- The one-half benchmark is classical (Gotsman and Linial, 1994).
-- For context see https://arxiv.org/abs/2608.27908. The proof below is self-contained.
--
-- Minimize the raw squared Chow norm over strict threshold tables on a fixed cube.
-- Write V_x=f(x)(1,x), C=sum_x V_x. For any unit-margin separator u put
-- c_x=<V_x,C>, r_x=<V_x,u>, d=n+1. The key constraint is c_x <= d*r_x
-- simultaneously for every x and every such u. If it fails, changing the
-- separator along the Chow direction and perturbing by just one signed row
-- flips a single vertex with c_x>d and decreases the norm by 4(c_x-d).
--
-- A two-part Poincare inequality also gives the classical bound ||C||^2 >= 4^n/2.
-- Summing the pointwise constraint forces average absolute margin >= 2^n/(2d)
-- in EVERY unit-margin representation of a minimum.
-- The remaining strict Chow-predictor branch is finite at each n and involves
-- no arbitrary real weights. The other branch is confined to the narrow cells
-- above. The original convention on ties is handled by an explicit bias shift.

open Finset OMA.S_ltf_degree1_weight_bks
noncomputable section
namespace OMA.R_ltf_degree1_weight_bks_R2

section
variable {X I : Type} [Fintype X] [Fintype I]

/-- Raise the smallest contaminated margin until a row with an excessive
score is tight. The auxiliary epsilon selects a single vertex in the next lemma. -/
lemma tight_row (a r : X → ℝ) {d : ℝ} (hd : 1 ≤ d) (hr : ∀ x, 1 ≤ r x)
    (y : X) (hy : d * r y < a y) :
    ∃ (δ t : ℝ) (x : X), 0 < δ ∧ d < a x ∧
      t * r x - a x = (d-1)*δ ∧ ∀ z, (d-1)*δ ≤ t * r z - a z := by
  let δ := (a y / r y - d) / d
  have pr (x : X) : 0 < r x := lt_of_lt_of_le zero_lt_one (hr _)
  have pd : 0 < d := lt_of_lt_of_le zero_lt_one hd
  have hδ : 0 < δ := div_pos (sub_pos.mpr ((lt_div_iff₀ (pr y)).mpr hy)) pd
  have ed : d*δ = a y / r y - d := mul_div_cancel₀ _ pd.ne'
  let f := fun z => (a z + (d-1)*δ) / r z
  obtain ⟨x,_,h⟩ := exists_max_image univ f ⟨y,mem_univ y⟩
  have h1 : a y / r y ≤ f x := by
    refine le_trans ?_ (h y (mem_univ y))
    exact div_le_div_of_nonneg_right
      (le_add_of_nonneg_right (mul_nonneg (sub_nonneg.mpr hd) hδ.le)) (pr y).le
  have hx : f x * r x = a x + (d-1)*δ := div_mul_cancel₀ _ (pr x).ne'
  have hp : 0 ≤ f x := by linarith only [ed,h1,pd,mul_pos pd hδ]
  refine ⟨δ,f x,x,hδ,?_,?_,?_⟩
  · linarith only [ed,h1,hx,hδ,mul_le_mul_of_nonneg_left (hr x) hp]
  · linarith only [hx]
  · intro z
    have h2 := (div_le_iff₀ (pr z)).mp (show (a z + (d-1)*δ)/r z ≤ f x from h z (mem_univ z))
    linarith only [h2]

/-- If pointwise domination fails, the violating face contains a row which
can be flipped alone by another strict linear separator. -/
lemma flip_vectors (V : X → I → ℝ) (C u : I → ℝ) {d : ℝ}
    (hd : 1 ≤ d)
    (diag : ∀ x, ∑ i, V x i * V x i = d)
    (off : ∀ x z, z ≠ x → ∑ i, V x i * V z i ≤ d-2)
    (hu : ∀ x, 1 ≤ ∑ i, V x i * u i)
    (y : X) (hy : d * (∑ i, V y i * u i) < ∑ i, V y i * C i) :
    ∃ (x : X) (w : I → ℝ), d < ∑ i, V x i * C i ∧
      (∑ i, V x i * w i) < 0 ∧ ∀ z, z ≠ x → 0 < ∑ i, V z i * w i := by
  let a := fun z => ∑ i, V z i * C i
  let r := fun z => ∑ i, V z i * u i
  obtain ⟨δ,t,x,hδ,hx,he,h⟩ := tight_row a r hd hu y hy
  let w := fun i => t*u i - C i - δ * V x i
  have hw (z : X) : ∑ i, V z i * w i = t * r z - a z - δ * ∑ i, V x i * V z i := by
    dsimp only [r,a]
    rw [mul_sum,mul_sum,← sum_sub_distrib,← sum_sub_distrib]
    apply sum_congr rfl
    intro i _
    dsimp only [w]
    ring
  refine ⟨x,w,hx,?_,?_⟩
  · rw [hw,he,diag]
    linarith only [hδ]
  · intro z hz
    rw [hw]
    linarith only [h z,mul_le_mul_of_nonneg_left (off x z hz) hδ.le,hδ]

/-- Squared Chow norm strictly decreases under the selected flip. -/
lemma lower_by_flip (V : I → ℝ) (C : I → ℝ) {d : ℝ}
    (diag : ∑ i, V i * V i = d) (h : d < ∑ i, V i * C i) :
    ∑ i, (C i - 2*V i)^2 < ∑ i, (C i)^2 := by
  have h1 (i : I) : (C i - 2*V i)^2 =
      (C i)^2 - 4*(V i * C i) + 4*(V i * V i) := by ring
  simp_rw [h1]
  rw [sum_add_distrib,sum_sub_distrib,← mul_sum,← mul_sum,diag]
  linarith only [h]

end

section
variable {X I : Type} [Fintype X] [Fintype I]

lemma sign_not (b : Bool) : sign (!b) = -sign b := by
  cases b <;> simp [sign]

lemma sign_square (b : Bool) : sign b * sign b = 1 := by
  cases b <;> simp [sign]

lemma normalize [Nonempty X] (V : X → I → ℝ) (u : I → ℝ)
    (hu : ∀ x, 0 < ∑ i, V x i * u i) :
    ∃ w : I → ℝ, ∀ x, 1 ≤ ∑ i, V x i * w i := by
  obtain ⟨y,_,h⟩ := exists_min_image univ (fun x => ∑ i, V x i * u i) univ_nonempty
  refine ⟨fun i => u i / (∑ j, V y j * u j),?_⟩
  intro x
  simp_rw [← mul_div_assoc,div_eq_mul_inv]
  rw [← sum_mul,← div_eq_mul_inv]
  exact (one_le_div (hu y)).mpr (h x (mem_univ x))

/-- Since signs take only two values, minimize over a finite set of tables.
The minimizer is simultaneously constrained by every margin-one separator. -/
lemma min_table [Nonempty X] (z : X → I → ℝ) {d : ℝ}
    (hd : 1 ≤ d)
    (diag : ∀ x, ∑ i, z x i * z x i = d)
    (off : ∀ x y, y ≠ x → ∀ a b : Bool,
      ∑ i, (sign a * z x i) * (sign b * z y i) ≤ d-2)
    (f : X → Bool) (u : I → ℝ) (hf : ∀ x, 0 < ∑ i, sign (f x) * z x i * u i) :
    ∃ g : X → Bool,
      (∑ i, (∑ x, sign (g x) * z x i)^2) ≤ ∑ i, (∑ x, sign (f x) * z x i)^2 ∧
      (∃ w : I → ℝ, ∀ x, 1 ≤ ∑ i, sign (g x) * z x i * w i) ∧
      ∀ w : I → ℝ, (∀ x, 1 ≤ ∑ i, sign (g x) * z x i * w i) →
        ∀ x, (∑ i, sign (g x) * z x i * (∑ y, sign (g y)*z y i)) ≤
          d * (∑ i, sign (g x) * z x i * w i) := by
  classical
  let V := fun (g : X → Bool) x i => sign (g x) * z x i
  let P := fun g => ∃ w : I → ℝ, ∀ x, 0 < ∑ i, V g x i * w i
  let Q := fun g => ∑ i, (∑ x, V g x i)^2
  let A := univ.filter P
  have hA : f ∈ A := mem_filter.mpr ⟨mem_univ _,u,hf⟩
  obtain ⟨g,hg,hmin⟩ := exists_min_image A Q ⟨f,hA⟩
  obtain ⟨v,hv⟩ := (mem_filter.mp hg).2
  refine ⟨g,hmin f hA,normalize (V g) v hv,?_⟩
  let C : I → ℝ := fun i => ∑ x, V g x i
  have hgdiag (x) : ∑ i, V g x i * V g x i = d := by
    refine Eq.trans ?_ (diag x)
    apply sum_congr rfl
    intro i _
    dsimp only [V]
    rw [mul_mul_mul_comm,sign_square,one_mul]
  have hgoff (x y) (h : y ≠ x) : ∑ i, V g x i * V g y i ≤ d-2 := off x y h _ _
  intro w hw y
  by_contra! he
  obtain ⟨x,W,hx,h1,h2⟩ := flip_vectors (V g) C w hd hgdiag hgoff hw y he
  let g' := fun t => if t = x then !g t else g t
  have hs : g' ∈ A := by
    refine mem_filter.mpr ⟨mem_univ _,W,?_⟩
    intro t
    by_cases ht : t = x
    · subst t
      simp only [V,g',ite_true,sign_not,neg_mul,sum_neg_distrib,neg_pos]
      exact h1
    · simpa only [V,g',if_neg ht] using h2 t ht
  have hcol (i : I) : ∑ t, V g' t i = C i - 2 * V g x i := by
    unfold C
    rw [← sum_erase_add _ _ (mem_univ x), ← sum_erase_add _ (fun t => V g t i) (mem_univ x)]
    have hr : ∑ t ∈ univ.erase x, V g' t i = ∑ t ∈ univ.erase x, V g t i := by
      refine sum_congr rfl ?_
      intro t ht
      simp only [V,g',if_neg (ne_of_mem_erase ht)]
    rw [hr]
    have hgt : V g' x i = - V g x i := by simp only [V,g',ite_true,sign_not,neg_mul]
    rw [hgt]
    ring
  have bad : Q g' < Q g := by
    unfold Q
    simp_rw [hcol]
    exact lower_by_flip (V g x) C (hgdiag x) hx
  exact (hmin g' hs).not_gt bad

end

lemma cube_sum {n : ℕ} (F : Bits (n+1) → ℝ) :
    ∑ x, F x = ∑ y : Bits n, (F (Fin.cons (α := fun _ => Bool) true y) +
      F (Fin.cons (α := fun _ => Bool) false y)) := by
  rw [← Equiv.sum_comp (Fin.consEquiv (fun _ : Fin (n+1) => Bool)) F,
    Fintype.sum_prod_type,Fintype.sum_bool,sum_add_distrib]
  rfl

lemma anti_sum {n : ℕ} (F : Bits n → ℝ) :
    ∑ x : Bits n, F (fun i => !x i) = ∑ x, F x := by
  let e : Bits n ≃ Bits n := {
    toFun := fun x i => !x i
    invFun := fun x i => !x i
    left_inv := by intro x; simp
    right_inv := by intro x; simp }
  exact Equiv.sum_comp e F

lemma anti_cons {n : ℕ} (b : Bool) (x : Bits n) :
    (fun i => !Fin.cons (α := fun _ => Bool) b x i) =
      Fin.cons (α := fun _ => Bool) (!b) (fun i => !x i) := by
  funext i
  cases i using Fin.cases <;> simp

lemma turn_cons_zero {n : ℕ} (b : Bool) (x : Bits n) :
    (fun i => if i=0 then !Fin.cons (α := fun _ => Bool) b x i else Fin.cons (α := fun _ => Bool) b x i) =
      Fin.cons (α := fun _ => Bool) (!b) x := by
  funext i
  cases i using Fin.cases <;> simp

lemma turn_cons_succ {n : ℕ} (b : Bool) (x : Bits n) (j : Fin n) :
    (fun i => if i=j.succ then !Fin.cons (α := fun _ => Bool) b x i else Fin.cons (α := fun _ => Bool) b x i) =
      Fin.cons (α := fun _ => Bool) b (fun i => if i=j then !x i else x i) := by
  funext i
  cases i using Fin.cases <;> simp [Ne.symm (Fin.succ_ne_zero j)]

/-- The signed sum and difference of the two first-bit slices diagonalize the
coordinate differences. -/
lemma edge_split {n : ℕ} (F : Bits (n+1) → ℝ) :
    let E := fun (k : ℕ) (A : Bits k → ℝ) =>
      ∑ i : Fin k, ∑ x : Bits k, (A x - A (fun j => if j=i then !x j else x j))^2
    let g := fun y : Bits n => F (Fin.cons (α := fun _ => Bool) true y) + F (Fin.cons (α := fun _ => Bool) false y)
    let h := fun y : Bits n => F (Fin.cons (α := fun _ => Bool) true y) - F (Fin.cons (α := fun _ => Bool) false y)
    2 * E (n+1) F = E n g + E n h + 4 * ∑ y, (h y)^2 := by
  dsimp only
  rw [Fin.sum_univ_succ,mul_add,add_comm (2 * _)]
  congr 1
  · rw [mul_sum,← sum_add_distrib]
    refine sum_congr rfl ?_
    intro i _
    rw [cube_sum,mul_sum,← sum_add_distrib]
    refine sum_congr rfl ?_
    intro y _
    simp only [turn_cons_succ]
    ring
  · rw [cube_sum,mul_sum,mul_sum]
    refine sum_congr rfl ?_
    intro y _
    simp only [turn_cons_zero,Bool.not_true,Bool.not_false]
    ring

lemma antipode_split {n : ℕ} (F : Bits (n+1) → ℝ) :
    let A := fun (k : ℕ) (f : Bits k → ℝ) =>
      ∑ x : Bits k, (f x - f (fun j => !x j))^2
    let g := fun y : Bits n => F (Fin.cons (α := fun _ => Bool) true y) + F (Fin.cons (α := fun _ => Bool) false y)
    let h := fun y : Bits n => F (Fin.cons (α := fun _ => Bool) true y) - F (Fin.cons (α := fun _ => Bool) false y)
    2 * A (n+1) F = A n g - A n h + 4 * ∑ y, (h y)^2 := by
  dsimp only
  let h := fun y : Bits n => F (Fin.cons (α := fun _ => Bool) true y) - F (Fin.cons (α := fun _ => Bool) false y)
  have h1 : 4 * ∑ y, (h y)^2 = 2 * ∑ y : Bits n, ((h y)^2 + (h (fun j => !y j))^2) := by
    rw [sum_add_distrib,anti_sum (fun y => (h y)^2)]
    ring
  rw [cube_sum,h1,mul_sum,mul_sum,← sum_sub_distrib,← sum_add_distrib]
  refine sum_congr rfl ?_
  intro y _
  simp only [h,anti_cons,Bool.not_true,Bool.not_false]
  ring

lemma squares_split {n : ℕ} (F : Bits (n+1) → ℝ) :
    let g := fun y : Bits n => F (Fin.cons (α := fun _ => Bool) true y) + F (Fin.cons (α := fun _ => Bool) false y)
    let h := fun y : Bits n => F (Fin.cons (α := fun _ => Bool) true y) - F (Fin.cons (α := fun _ => Bool) false y)
    2 * (∑ x, (F x)^2) = (∑ y, (g y)^2) + ∑ y, (h y)^2 := by
  dsimp only
  rw [cube_sum,mul_sum,← sum_add_distrib]
  refine sum_congr rfl ?_
  intro y _
  ring

lemma energy_algebra {N D A S T Dg Ag Sg Tg Dh Ah Sh : ℝ}
    (hn : 0 ≤ N)
    (ig : Ag ≤ Dg ∧ 8*N*Sg ≤ N*(Dg + Ag) + 8*Tg^2)
    (ih : Ah ≤ Dh) (ha : 0 ≤ Ah)
    (d : 2*D = Dg + Dh + 4*Sh)
    (a : 2*A = Ag - Ah + 4*Sh)
    (s : 2*S = Sg + Sh)
    (t : T = Tg) :
    A ≤ D ∧ 8*(N*2)*S ≤ N*2*(D+A) + 8*T^2 := by
  rw [t]
  constructor
  · linarith only [ig.1,ih,ha,d,a]
  · linarith only [ig.2,mul_le_mul_of_nonneg_left ih hn,congrArg (N*·) s,
      congrArg (N*·) d,congrArg (N*·) a]

/-- On the cube, the coordinate energy dominates the antipodal energy.
Adding the antipodal energy gives twice the usual Poincare constant.
The two assertions propagate together under the first-bit decomposition. -/
lemma cube_energy (n : ℕ) (F : Bits n → ℝ) :
    let D := fun (k : ℕ) (F : Bits k → ℝ) =>
      ∑ i : Fin k, ∑ x : Bits k, (F x - F (fun j => if j=i then !x j else x j))^2
    let A := fun (k : ℕ) (F : Bits k → ℝ) =>
      ∑ x : Bits k, (F x - F (fun j => !x j))^2
    let N := (2:ℝ)^n
    A n F ≤ D n F ∧ 8*N*(∑ x, (F x)^2) ≤ N*(D n F + A n F) + 8*(∑ x, F x)^2 := by
  induction n with
  | zero =>
    have h (x : Bits 0) : (fun j => !x j) = x := by funext j;exact Fin.elim0 j
    dsimp only
    simp [h]
  | succ n ih =>
    let g := fun y : Bits n => F (Fin.cons (α := fun _ => Bool) true y) + F (Fin.cons (α := fun _ => Bool) false y)
    let h := fun y : Bits n => F (Fin.cons (α := fun _ => Bool) true y) - F (Fin.cons (α := fun _ => Bool) false y)
    dsimp only
    rw [pow_succ]
    have ha : 0 ≤ ∑ x : Bits n, (h x - h (fun j => !x j))^2 :=
      sum_nonneg (fun _ _ => sq_nonneg _)
    exact energy_algebra (by positivity) (ih g) (ih h).1 ha
      (edge_split F) (antipode_split F) (squares_split F) (cube_sum F)

lemma cube_size (n : ℕ) : (Fintype.card (Bits n) : ℝ) = (2:ℝ)^n := by
  simp [Bits]

lemma affine_square (n : ℕ) (w : Fin n → ℝ) (b : ℝ) :
    ∑ x : Bits n, (b + ∑ i, w i * sign (x i))^2 =
      (2:ℝ)^n * (b^2 + ∑ i, (w i)^2) := by
  induction n generalizing b with
  | zero => simp
  | succ n ih =>
    rw [cube_sum]
    simp only [Fin.sum_univ_succ,Fin.cons_zero,Fin.cons_succ]
    have ht : sign true = 1 := rfl
    have hf : sign false = -1 := rfl
    simp only [ht,hf,mul_one,mul_neg,← add_assoc]
    rw [sum_add_distrib,ih (fun i => w i.succ) (b+w 0),
      ih (fun i => w i.succ) (b + -w 0),pow_succ]
    ring

lemma flip_bound {n : ℕ} (w : Fin n → ℝ) (b : ℝ) (i : Fin n) (x : Bits n) :
    let L := fun x : Bits n => b + ∑ i, w i * sign (x i)
    (|L x| - |L (fun j => if j=i then !x j else x j)|)^2 ≤ 4 * (w i)^2 := by
  let L := fun x : Bits n => b + ∑ i, w i * sign (x i)
  let y := fun j => if j=i then !x j else x j
  have eq : L x - L y = 2*w i*sign (x i) := by
    dsimp only [L]
    rw [add_sub_add_left_eq_sub,← sum_sub_distrib,sum_eq_single i]
    · simp only [y,ite_true,sign_not]
      ring
    · intro j _ hji
      simp only [y,if_neg hji,sub_self]
    · simp
  change (|L x| - |L y|)^2 ≤ _
  refine le_trans (sq_le_sq.mpr (abs_abs_sub_abs_le_abs_sub (L x) (L y))) ?_
  rw [eq,mul_pow, sq (sign (x i)),sign_square]
  exact le_of_eq (by ring)

lemma anti_bound {n : ℕ} (w : Fin n → ℝ) (b : ℝ) (x : Bits n) :
    let L := fun x : Bits n => b + ∑ i, w i * sign (x i)
    (|L x| - |L (fun j => !x j)|)^2 ≤ 4 * b^2 := by
  let L := fun x : Bits n => b + ∑ i, w i * sign (x i)
  let y := fun j => !x j
  have eq : L x - (- L y) = 2*b := by
    simp only [L,y,sign_not,mul_neg,sum_neg_distrib]
    ring
  change (|L x| - |L y|)^2 ≤ _
  rw [← abs_neg (L y)]
  refine le_trans (sq_le_sq.mpr (abs_abs_sub_abs_le_abs_sub (L x) (-L y))) ?_
  rw [eq]
  exact le_of_eq (by ring)

/-- Elementary unnormalized Khintchine inequality on the affine cube. -/
lemma affine_khintchine (n : ℕ) (w : Fin n → ℝ) (b : ℝ) :
    ((2:ℝ)^n)^2 * (b^2 + ∑ i, (w i)^2) ≤
      2 * (∑ x : Bits n, |b + ∑ i, w i * sign (x i)|)^2 := by
  let L := fun x : Bits n => b + ∑ i, w i * sign (x i)
  let F := fun x => |L x|
  let D := fun (k : ℕ) (F : Bits k → ℝ) =>
      ∑ i : Fin k, ∑ x : Bits k, (F x - F (fun j => if j=i then !x j else x j))^2
  let A := fun (k : ℕ) (F : Bits k → ℝ) =>
      ∑ x : Bits k, (F x - F (fun j => !x j))^2
  have hd : D n F ≤ (2:ℝ)^n * 4 * (∑ i, (w i)^2) := by
    unfold D
    rw [mul_sum]
    apply sum_le_sum
    intro i _
    refine le_trans (sum_le_sum (fun x _ => flip_bound w b i x)) ?_
    rw [sum_const,card_univ,nsmul_eq_mul,cube_size,mul_assoc]
  have ha : A n F ≤ (2:ℝ)^n * 4 * b^2 := by
    refine le_trans (sum_le_sum (fun x _ => anti_bound w b x)) ?_
    rw [sum_const,card_univ,nsmul_eq_mul,cube_size,mul_assoc]
  have h : 8 * (2:ℝ)^n * (∑ x, (F x)^2) ≤
      (2:ℝ)^n * (D n F + A n F) + 8*(∑ x, F x)^2 := (cube_energy n F).2
  have he : ∑ x, (F x)^2 = (2:ℝ)^n * (b^2 + ∑ i, (w i)^2) := by
    simp only [F,sq_abs]
    exact affine_square n w b
  rw [he] at h
  have hn : 0 ≤ (2:ℝ)^n := by positivity
  change _ ≤ 2 * (∑ x, F x)^2
  linarith only [h,mul_le_mul_of_nonneg_left (add_le_add hd ha) hn]

lemma sign_abs_one (b : Bool) : |sign b| = 1 := by
  cases b <;> simp [sign]

lemma diag_cube (n : ℕ) (x : Bits n) :
    let z := fun (x : Bits n) (i : Option (Fin n)) => i.elim (1:ℝ) (fun j => sign (x j))
    ∑ i, z x i * z x i = (n:ℝ)+1 := by
  dsimp only
  rw [Fintype.sum_option]
  simp [sign_square,add_comm]

lemma off_cube (n : ℕ) (x y : Bits n) (hne : y ≠ x) (a b : Bool) :
    let z := fun (x : Bits n) (i : Option (Fin n)) => i.elim (1:ℝ) (fun j => sign (x j))
    ∑ i, (sign a * z x i) * (sign b * z y i) ≤ (n:ℝ)+1-2 := by
  let z := fun (x : Bits n) (i : Option (Fin n)) => i.elim (1:ℝ) (fun j => sign (x j))
  let F := fun i => (sign a * z x i) * (sign b * z y i)
  have h (i) : F i ≤ 1 := by
    refine (le_abs_self _).trans ?_
    cases i <;> simp [F,z,abs_mul,sign_abs_one]
  have exists_neg : ∃ i, F i = -1 := by
    by_cases hab : a=b
    · subst b
      obtain ⟨j,hj⟩ := Function.ne_iff.mp hne
      refine ⟨some j,?_⟩
      dsimp [F,z]
      rw [mul_mul_mul_comm,sign_square]
      cases hx : x j <;> cases hy : y j <;> simp [sign,hx,hy] at hj ⊢
    · refine ⟨none,?_⟩
      cases a <;> cases b <;> simp [F,z,sign] at hab ⊢
  obtain ⟨i,hi⟩ := exists_neg
  have he : ∑ j ∈ univ.erase i, F j ≤ n := by
    refine le_trans (sum_le_sum (fun j _ => h j)) ?_
    simp
  change ∑ i, F i ≤ _
  rw [← sum_erase_add _ _ (mem_univ i),hi]
  linarith only [he]

/-- The intercept handles every tie in the original definition by a single
positive shift smaller than all the nonzero negative margins. -/
lemma tie_shift {X : Type} [Fintype X] [Nonempty X] (L : X → ℝ) :
    ∃ δ : ℝ, ∀ x, 0 < (if 0 ≤ L x then 1 else -1) * (L x+δ) := by
  classical
  let h := fun x => if L x < 0 then -L x else 1
  have pos (x) : 0 < h x := by
    unfold h
    split <;> linarith
  obtain ⟨z,_,hm⟩ := exists_min_image univ h univ_nonempty
  refine ⟨h z/2,?_⟩
  intro x
  by_cases hx : 0 ≤ L x
  · rw [if_pos hx]
    linarith [pos z]
  · rw [if_neg hx]
    have hr : h z ≤ -L x := by
      have hx' := hm x (mem_univ x)
      rwa [show h x = -L x by exact if_pos (lt_of_not_ge hx)] at hx'
    linarith [pos z]

lemma strict_cube (n : ℕ) (w : Fin n → ℝ) (b : ℝ) :
    let z := fun (x : Bits n) (i : Option (Fin n)) => i.elim (1:ℝ) (fun j => sign (x j))
    ∃ f : Bits n → Bool, (∀ x, sign (f x) = out w b x) ∧
      ∃ u : Option (Fin n) → ℝ, ∀ x, 0 < ∑ i, sign (f x)*z x i*u i := by
  classical
  let L := fun x : Bits n => b + ∑ i, w i * sign (x i)
  let f := fun x => decide (0 ≤ L x)
  have he (x) : sign (f x) = out w b x := by simp [sign,f,L,out]
  obtain ⟨δ,hδ⟩ := tie_shift L
  refine ⟨f,he,fun i => i.elim (b+δ) w,?_⟩
  intro x
  rw [Fintype.sum_option]
  have h (i : Fin n) : sign (f x) * sign (x i) * w i =
      sign (f x) * (w i * sign (x i)) := by ring
  simp only [Option.elim_none,Option.elim_some,h,mul_one,← mul_sum,← mul_add]
  rw [he,show b+δ+(∑ i, w i * sign (x i)) = L x + δ by dsimp [L]; ring]
  exact hδ x

section
variable {X I : Type} [Fintype X] [Fintype I]

lemma sum_rows (V : X → I → ℝ) (u : I → ℝ) :
    ∑ x, ∑ i, V x i * u i = ∑ i, (∑ x, V x i) * u i := by
  rw [sum_comm]
  simp only [sum_mul]

lemma sum_chow (V : X → I → ℝ) :
    ∑ x, ∑ i, V x i * (∑ y, V y i) = ∑ i, (∑ x, V x i)^2 := by
  rw [sum_rows]
  simp only [sq]

lemma khintchine_cauchy {N : ℝ} (C u : I → ℝ)
    (hp : 0 < ∑ i, C i * u i)
    (h : N^2 * (∑ i, (u i)^2) ≤ 2 * (∑ i, C i * u i)^2) :
    N^2 ≤ 2 * ∑ i, (C i)^2 := by
  have cs := sum_mul_sq_le_sq_mul_sq univ C u
  have up : 0 < ∑ i, (u i)^2 := by
    have h1 := sum_nonneg (s := univ) (fun i _ => sq_nonneg (u i))
    by_contra! hz
    rw [le_antisymm hz h1,mul_zero] at cs
    exact (sq_pos_of_pos hp).not_ge cs
  exact le_of_mul_le_mul_right (by linarith only [cs,h]) up

end

/-- Recover the classical one-half lower bound, in the normalization used here,
with the constant Fourier coefficient treated as the extra coordinate. -/
lemma half_bound {n : ℕ} (f : Bits n → Bool) (u : Option (Fin n) → ℝ) :
    let V := fun (x : Bits n) (i : Option (Fin n)) =>
      sign (f x) * i.elim (1:ℝ) (fun j => sign (x j))
    (∀ x, 1 ≤ ∑ i, V x i * u i) →
      ((2:ℝ)^n)^2 ≤ 2 * ∑ i, (∑ x, V x i)^2 := by
  let V := fun (x : Bits n) (i : Option (Fin n)) =>
      sign (f x) * i.elim (1:ℝ) (fun j => sign (x j))
  let L := fun x : Bits n => u none + ∑ i : Fin n, u (some i) * sign (x i)
  let C := fun i => ∑ x, V x i
  intro _ hu
  have eq (x) : ∑ i, V x i * u i = |L x| := by
    have hh (i : Fin n) : sign (f x) * sign (x i) * u (some i) =
        sign (f x) * (u (some i) * sign (x i)) := by ring
    have h : ∑ i, V x i * u i = sign (f x) * L x := by
      rw [Fintype.sum_option]
      simp only [V,L,Option.elim_none,Option.elim_some,hh,mul_one,← mul_sum,← mul_add]
    rw [← abs_of_nonneg (show 0 ≤ ∑ i, V x i*u i from le_trans zero_le_one (hu x)),
        h,abs_mul,sign_abs_one,one_mul]
  have hpos : 0 < ∑ i, C i * u i := by
    change 0 < ∑ i, (∑ x, V x i)*u i
    rw [← sum_rows]
    exact sum_pos (fun x _ => lt_of_lt_of_le zero_lt_one (hu x)) univ_nonempty
  apply khintchine_cauchy C u hpos
  have hs : (∑ i, C i * u i) = ∑ x, |L x| := by
    unfold C
    rw [← sum_rows]
    exact sum_congr rfl (fun x _ => eq x)
  rw [hs,Fintype.sum_option]
  exact affine_khintchine n (fun i => u (some i)) (u none)

/-- The minimum's signed Chow scores are dominated by any margin-one representation.
Summing this and using the one-half bound forces an exponential average margin. -/
lemma narrow {n : ℕ} (f : Bits n → Bool) (u : Option (Fin n) → ℝ) :
    let V := fun (x : Bits n) (i : Option (Fin n)) =>
      sign (f x) * i.elim (1:ℝ) (fun j => sign (x j))
    let r := fun x => ∑ i, V x i * u i
    let c := fun x => ∑ i, V x i * ∑ y, V y i
    (∀ x, 1 ≤ r x) → (∀ x, c x ≤ ((n:ℝ)+1)*r x) →
      ((2:ℝ)^n)^2 ≤ 2*((n:ℝ)+1)*∑ x, r x := by
  let V := fun (x : Bits n) (i : Option (Fin n)) =>
      sign (f x) * i.elim (1:ℝ) (fun j => sign (x j))
  intro _ _ _ hu hc
  have h : ∑ x, ∑ i, V x i * (∑ y, V y i) ≤ ∑ x, ((n:ℝ)+1)*(∑ i, V x i*u i) :=
    sum_le_sum (fun x _ => hc x)
  rw [sum_chow,← mul_sum] at h
  rw [mul_assoc]
  exact le_trans (half_bound f u hu) (mul_le_mul_of_nonneg_left h (by norm_num))

lemma small_chow {X I : Type} [Fintype X] [Fintype I] [Nonempty X]
    (V : X → I → ℝ) {d : ℝ}
    (h : ∀ u : I → ℝ, (∀ x, 1 ≤ ∑ i, V x i * u i) →
      ∀ x, (∑ i, V x i * (∑ y, V y i)) ≤ d * (∑ i, V x i * u i))
    (hp : ∀ x, 0 < ∑ i, V x i * (∑ y, V y i)) :
    ∃ x, (∑ i, V x i * (∑ y, V y i)) ≤ d := by
  let C := fun i => ∑ y, V y i
  let c := fun x => ∑ i, V x i * C i
  obtain ⟨x,_,hx⟩ := exists_min_image univ c univ_nonempty
  let u := fun i => C i / c x
  have eq (y) : ∑ i, V y i * u i = c y / c x := by
    dsimp only [c,u]
    simp_rw [← mul_div_assoc,div_eq_mul_inv,← sum_mul]
  have hpos : 0 < c x := hp x
  have hu (y) : 1 ≤ ∑ i, V y i * u i := by
    rw [eq]
    exact (one_le_div hpos).mpr (hx y (mem_univ y))
  have he := h u hu x
  rw [eq,div_self hpos.ne',mul_one] at he
  exact ⟨x,he⟩

/-- A finite, unweighted branch. The signed Chow score c predicts the table
strictly, with a positive margin at most n+1 somewhere. -/
def H1 : Prop :=
  ∀ (n : ℕ) (f : Bits n → Bool),
    let V := fun (x : Bits n) (i : Option (Fin n)) =>
      sign (f x) * i.elim (1:ℝ) (fun j => sign (x j))
    let c := fun x => ∑ i, V x i * ∑ y, V y i
    (∀ x, 0 < c x) → (∃ x, c x ≤ (n:ℝ)+1) →
    (2 / Real.pi) * ((2:ℝ)^n)^2 ≤ ∑ x, c x

/-- The other branch has a point where the Chow score fails to predict strictly.
Every unit-margin presentation must meet both the pointwise domination bound
and the exponential average-margin bound. -/
def H2 : Prop :=
  ∀ (n : ℕ) (f : Bits n → Bool),
    let V := fun (x : Bits n) (i : Option (Fin n)) =>
      sign (f x) * i.elim (1:ℝ) (fun j => sign (x j))
    let c := fun x => ∑ i, V x i * ∑ y, V y i
    let r := fun (u : Option (Fin n) → ℝ) x => ∑ i, V x i * u i
    (∃ x, c x ≤ 0) →
    (∃ u, ∀ x, 1 ≤ r u x) →
    (∀ u, (∀ x, 1 ≤ r u x) →
      (∀ x, c x ≤ ((n:ℝ)+1) * r u x) ∧
      ((2:ℝ)^n)^2 ≤ 2*((n:ℝ)+1)*∑ x, r u x) →
    (2 / Real.pi) * ((2:ℝ)^n)^2 ≤ ∑ x, c x

section

theorem main : H1 → H2 → type_of% @OMA.S_ltf_degree1_weight_bks.main := by
  intro h1 h2 n w b
  let z := fun (x : Bits n) (i : Option (Fin n)) => i.elim (1:ℝ) (fun j => sign (x j))
  obtain ⟨f,hf,u,hu⟩ := strict_cube n w b
  obtain ⟨g,hmin,hunit,hdom⟩ :=
    min_table z (show (1:ℝ) ≤ (n:ℝ)+1 by simp) (diag_cube n) (off_cube n) f u hu
  let V := fun (x : Bits n) (i : Option (Fin n)) => sign (g x) * z x i
  let c := fun x => ∑ i, V x i * ∑ y, V y i
  have step : (2 / Real.pi) * ((2:ℝ)^n)^2 ≤ ∑ x, c x := by
    by_cases hp : ∀ x, 0 < c x
    · exact h1 n g hp (small_chow V hdom hp)
    · push Not at hp
      refine h2 n g hp hunit ?_
      intro v hv
      exact ⟨hdom v hv,narrow g v hv (hdom v hv)⟩
  unfold c at step
  rw [sum_chow] at step
  refine le_trans step (le_trans hmin ?_)
  rw [Fintype.sum_option]
  simp only [z,Option.elim_none,Option.elim_some,mul_one,hf,le_refl]

end

end OMA.R_ltf_degree1_weight_bks_R2
