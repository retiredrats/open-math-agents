import OMAReductions.R_two_ququint_maximal_stabilizer_entropy_R1_H2_R1_H1_R1

-- Step two-ququint-maximal-stabilizer-entropy.R1.H2.R1.H1.R1.H2
-- Credit and references from the first merged proof
-- Credit: @PythonProgrammer77
-- Source: Fourier/Parseval and Gowers-U2 helper lemmas adapted from
--   https://github.com/lefttosolve2/open-math-agents/blob/main/reductions/two-ququint-maximal-stabilizer-entropy.R1.H2.R1.H1.R1.lean (@justinehler)

-- Shorter proof and stronger support bounds
-- Credit: @retiredrats
-- The exact fourth-moment decomposition and its private prerequisites are
-- reproduced with credit to @justinehler from the parent reduction.
-- Source: https://github.com/lefttosolve2/open-math-agents/blob/30e497faa241c4f6858fab19fedfcfd12abce9f4/reductions/two-ququint-maximal-stabilizer-entropy.R1.H2.R1.H1.R1.lean (via LTS Wiki)
-- The new part bounds short-support autocorrelations by affine normal forms
-- and combines those bounds with constraints on the largest probabilities.
open OMA.S_two_ququint_maximal_stabilizer_entropy
open scoped BigOperators
namespace SmallShifts
private def pair (a b : ZMod 5) : F2 := fun i => if i = 0 then a else b

private def f2Equiv : F2 ≃ ZMod 5 × ZMod 5 where
  toFun v := (v 0, v 1)
  invFun p := pair p.1 p.2
  left_inv v := by funext i; fin_cases i <;> rfl
  right_inv p := by cases p; rfl

private lemma card_F2 : Fintype.card F2 = 25 := by
  simp [F2]

private lemma card_univ_erase_zero : (Finset.univ.erase (0 : F2)).card = 24 := by
  rw [Finset.card_erase_of_mem (Finset.mem_univ (0 : F2)), Finset.card_univ, card_F2]

private lemma norm_omega : ‖ω‖ = 1 := by
  unfold ω
  have h : 2 * (Real.pi : ℂ) * Complex.I / 5 = ((2 * Real.pi / 5 : ℝ) : ℂ) * Complex.I := by
    push_cast; ring
  rw [h, Complex.norm_exp_ofReal_mul_I]

private lemma omega_pow_five : ω ^ 5 = 1 := by
  unfold ω
  rw [← Complex.exp_nat_mul]
  have h : (5 : ℕ) * (2 * (Real.pi : ℂ) * Complex.I / 5) = 2 * Real.pi * Complex.I := by
    push_cast; ring
  rw [h, Complex.exp_two_pi_mul_I]

private lemma omega_ne_one : ω ≠ 1 := by
  intro h
  have him := congrArg Complex.im h
  unfold ω at him
  have h1 : 2 * (Real.pi : ℂ) * Complex.I / 5 = ((2 * Real.pi / 5 : ℝ) : ℂ) * Complex.I := by
    push_cast; ring
  rw [h1, Complex.exp_mul_I] at him
  simp only [← Complex.ofReal_cos, ← Complex.ofReal_sin, Complex.add_im, Complex.ofReal_im,
    Complex.mul_im, Complex.I_im, Complex.I_re, Complex.ofReal_re, mul_one, mul_zero, add_zero,
    zero_add, Complex.one_im] at him
  have hpos : 0 < Real.sin (2 * Real.pi / 5) :=
    Real.sin_pos_of_pos_of_lt_pi (by positivity) (by linarith [Real.pi_pos])
  linarith

private lemma omega_pow_mod (n : ℕ) : ω ^ (n % 5) = ω ^ n := by
  conv_rhs => rw [← Nat.div_add_mod n 5]
  rw [pow_add, pow_mul, omega_pow_five, one_pow, one_mul]

private lemma omega_pow_add (a b : ZMod 5) : ω ^ (a + b).val = ω ^ a.val * ω ^ b.val := by
  rw [ZMod.val_add, omega_pow_mod, pow_add]

private lemma star_omega_pow (a : ZMod 5) : star (ω ^ a.val) = ω ^ (-a).val := by
  have hstar_mul : star ω * ω = 1 := by
    rw [Complex.star_def, mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq, norm_omega]
    norm_num
  have h1 : star (ω ^ a.val) * ω ^ a.val = 1 := by
    rw [star_pow, ← mul_pow, hstar_mul, one_pow]
  have h2 : ω ^ a.val * ω ^ (-a).val = 1 := by
    rw [← omega_pow_add, add_neg_cancel, ZMod.val_zero, pow_zero]
  calc star (ω ^ a.val)
      = star (ω ^ a.val) * (ω ^ a.val * ω ^ (-a).val) := by rw [h2, mul_one]
    _ = (star (ω ^ a.val) * ω ^ a.val) * ω ^ (-a).val := by ring
    _ = ω ^ (-a).val := by rw [h1, one_mul]

private lemma sum_omega_zmod (a : ZMod 5) :
    (∑ c : ZMod 5, ω ^ (c * a).val) = if a = 0 then (5 : ℂ) else 0 := by
  have hgeom : (1 : ℂ) + ω + ω ^ 2 + ω ^ 3 + ω ^ 4 = 0 := by
    have hfac : (ω - 1) * (1 + ω + ω ^ 2 + ω ^ 3 + ω ^ 4) = 0 := by
      linear_combination omega_pow_five
    exact (mul_eq_zero.mp hfac).resolve_left (sub_ne_zero.mpr omega_ne_one)
  by_cases ha : a = 0
  · subst ha; simp
  · simp only [ha, ↓reduceIte]
    have hbij : (∑ c : ZMod 5, ω ^ (c * a).val) = ∑ d : ZMod 5, ω ^ d.val := by
      have : Fact (Nat.Prime 5) := ⟨by decide⟩
      exact Fintype.sum_equiv (Equiv.mulRight₀ a ha)
        (fun c => ω ^ (c * a).val) (fun d => ω ^ d.val) fun _ => rfl
    rw [hbij]
    change (∑ d : Fin 5, ω ^ d.val) = 0
    rw [Fin.sum_univ_five]
    change ω ^ (0 : ℕ) + ω ^ (1 : ℕ) + ω ^ (2 : ℕ) + ω ^ (3 : ℕ) + ω ^ (4 : ℕ) = 0
    simp only [pow_zero, pow_one]
    exact hgeom

private lemma sum_omega_F2 (z : F2) :
    (∑ v : F2, ω ^ (dot v z).val) = if z = 0 then (25 : ℂ) else 0 := by
  have hsplit :
      (∑ v : F2, ω ^ (dot v z).val) =
        (∑ a : ZMod 5, ω ^ (a * z 0).val) * (∑ b : ZMod 5, ω ^ (b * z 1).val) := by
    rw [Fintype.sum_equiv f2Equiv
      (fun v => ω ^ (dot v z).val)
      (fun p : ZMod 5 × ZMod 5 => ω ^ (p.1 * z 0).val * ω ^ (p.2 * z 1).val)]
    · rw [Fintype.sum_prod_type]
      simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
    · intro v
      simp only [f2Equiv, Equiv.coe_fn_mk, dot, Fin.sum_univ_two, omega_pow_add]
  rw [hsplit, sum_omega_zmod, sum_omega_zmod]
  by_cases hz : z = 0
  · subst hz; norm_num
  · simp only [hz, ↓reduceIte]
    have hne : z 0 ≠ 0 ∨ z 1 ≠ 0 := by
      by_contra h
      push Not at h
      apply hz
      funext i
      fin_cases i
      · exact h.1
      · exact h.2
    rcases hne with h0 | h1
    · simp [h0]
    · simp [h1]

private lemma dot_sub (v x y : F2) : dot v x + (-dot v y) = dot v (x - y) := by
  simp only [dot, Fin.sum_univ_two, Pi.sub_apply]
  ring

private lemma parseval_F2 (g : F2 → ℂ) :
    (∑ v : F2, ‖∑ x : F2, g x * ω ^ (dot v x).val‖ ^ 2) = 25 * ∑ x : F2, ‖g x‖ ^ 2 := by
  apply Complex.ofReal_injective
  have hnorm : ∀ w : ℂ, ((‖w‖ : ℝ) : ℂ) ^ 2 = w * star w := fun w => by
    rw [← Complex.ofReal_pow, Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq]
  push_cast
  simp_rw [hnorm]
  calc (∑ v : F2, (∑ x : F2, g x * ω ^ (dot v x).val) *
          star (∑ y : F2, g y * ω ^ (dot v y).val))
      = ∑ v : F2, ∑ x : F2, ∑ y : F2,
          g x * star (g y) * ω ^ (dot v (x - y)).val := by
        refine Finset.sum_congr rfl fun v _ => ?_
        rw [star_sum, Finset.sum_mul]
        refine Finset.sum_congr rfl fun x _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun y _ => ?_
        rw [star_mul]
        calc g x * ω ^ (dot v x).val * (star (ω ^ (dot v y).val) * star (g y))
            = g x * star (g y) * (ω ^ (dot v x).val * ω ^ (-dot v y).val) := by
              rw [star_omega_pow]; ring
          _ = g x * star (g y) * ω ^ (dot v (x - y)).val := by
              rw [← omega_pow_add, dot_sub]
    _ = ∑ x : F2, ∑ y : F2, g x * star (g y) * (∑ v : F2, ω ^ (dot v (x - y)).val) := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun x _ => ?_
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun y _ => ?_
        rw [Finset.mul_sum]
    _ = ∑ x : F2, ∑ y : F2, g x * star (g y) * (if x - y = 0 then (25 : ℂ) else 0) := by
        simp_rw [sum_omega_F2]
    _ = 25 * ∑ x : F2, g x * star (g x) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun x _ => ?_
        rw [Finset.sum_eq_single x]
        · simp [mul_comm]
        · intro y _ hne
          have hsub : x - y ≠ 0 := sub_ne_zero.mpr (Ne.symm hne)
          simp [hsub]
        · intro hx; exact absurd (Finset.mem_univ x) hx

private noncomputable def P2 (ψ : F2 → ℂ) : ℝ := ∑ x : F2, (‖ψ x‖ ^ 2) ^ 2

private noncomputable def autocorr (ψ : F2 → ℂ) (u : F2) : ℝ :=
  ∑ x : F2, ‖ψ (x + u)‖ ^ 2 * ‖ψ x‖ ^ 2

private noncomputable def Q (ψ : F2 → ℂ) : ℝ :=
  P2 ψ ^ 2 + 2 * ∑ u ∈ Finset.univ.erase (0 : F2), autocorr ψ u ^ 2

private noncomputable def W (ψ : F2 → ℂ) (u v : F2) : ℂ :=
  ∑ x : F2, star (ψ (x + u)) * ω ^ (dot v x).val * ψ x

private noncomputable def ac (g : F2 → ℂ) (h : F2) : ℂ :=
  ∑ x : F2, g (x + h) * star (g x)

private lemma autocorr_zero (ψ : F2 → ℂ) : autocorr ψ 0 = P2 ψ := by
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [add_zero]; ring

private lemma autocorr_nonneg (ψ : F2 → ℂ) (u : F2) : 0 ≤ autocorr ψ u :=
  Finset.sum_nonneg fun _ _ => mul_nonneg (sq_nonneg _) (sq_nonneg _)

private lemma autocorr_sum (ψ : F2 → ℂ) (hψ : IsNormalized ψ) :
    (∑ u : F2, autocorr ψ u) = 1 := by
  calc ∑ u : F2, ∑ x : F2, ‖ψ (x + u)‖ ^ 2 * ‖ψ x‖ ^ 2
      = ∑ x : F2, ∑ u : F2, ‖ψ (x + u)‖ ^ 2 * ‖ψ x‖ ^ 2 := Finset.sum_comm
    _ = ∑ x : F2, (∑ u : F2, ‖ψ (x + u)‖ ^ 2) * ‖ψ x‖ ^ 2 := by
        refine Finset.sum_congr rfl fun x _ => by rw [Finset.sum_mul]
    _ = ∑ x : F2, 1 * ‖ψ x‖ ^ 2 := by
        refine Finset.sum_congr rfl fun x _ => ?_
        congr 1
        rw [← hψ]
        exact Fintype.sum_equiv (Equiv.addLeft x)
          (fun u => ‖ψ (x + u)‖ ^ 2) (fun y => ‖ψ y‖ ^ 2) fun _ => rfl
    _ = 1 := by simp_rw [one_mul]; exact hψ

/-- Theorem 1a: Fourier transform of the autocorrelation `ac g` equals `|g_hat(v)|^2`. -/
private lemma ft_ac (g : F2 → ℂ) (v : F2) :
    (∑ h : F2, ac g h * ω ^ (dot v h).val) =
      ((‖∑ x : F2, g x * ω ^ (dot v x).val‖ ^ 2 : ℝ) : ℂ) := by
  have hnorm : ((‖∑ x : F2, g x * ω ^ (dot v x).val‖ ^ 2 : ℝ) : ℂ) =
      (∑ y : F2, g y * ω ^ (dot v y).val) * star (∑ x : F2, g x * ω ^ (dot v x).val) := by
    rw [Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq]
  rw [hnorm, star_sum, Finset.sum_mul]
  calc (∑ h : F2, ac g h * ω ^ (dot v h).val)
      = ∑ h : F2, ∑ x : F2, g (x + h) * star (g x) * ω ^ (dot v h).val := by
        refine Finset.sum_congr rfl fun h _ => ?_
        unfold ac
        rw [Finset.sum_mul]
    _ = ∑ x : F2, ∑ h : F2, g (x + h) * star (g x) * ω ^ (dot v h).val := Finset.sum_comm
    _ = ∑ x : F2, ∑ y : F2, g y * star (g x) * ω ^ (dot v (y - x)).val := by
        refine Finset.sum_congr rfl fun x _ => ?_
        exact Fintype.sum_equiv (Equiv.addLeft x)
          (fun h => g (x + h) * star (g x) * ω ^ (dot v h).val)
          (fun y => g y * star (g x) * ω ^ (dot v (y - x)).val)
          fun h => by
            have hsub : x + h - x = h := by abel
            change g (x + h) * star (g x) * ω ^ (dot v h).val =
              g (x + h) * star (g x) * ω ^ (dot v (x + h - x)).val
            rw [hsub]
    _ = ∑ y : F2, ∑ x : F2, g y * star (g x) * ω ^ (dot v (y - x)).val := Finset.sum_comm
    _ = ∑ y : F2, g y * ω ^ (dot v y).val * ∑ x : F2, star (g x * ω ^ (dot v x).val) := by
        refine Finset.sum_congr rfl fun y _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun x _ => ?_
        rw [star_mul, star_omega_pow, ← dot_sub, omega_pow_add]
        ring

/-- Theorem 1b: Parseval fourth-moment identity on F2. -/
private lemma parseval_fourth (g : F2 → ℂ) :
    (∑ v : F2, ‖∑ x : F2, g x * ω ^ (dot v x).val‖ ^ 4) = 25 * ∑ h : F2, ‖ac g h‖ ^ 2 := by
  have hpow : ∀ v : F2,
      ‖∑ x : F2, g x * ω ^ (dot v x).val‖ ^ 4 =
        ‖∑ h : F2, ac g h * ω ^ (dot v h).val‖ ^ 2 := by
    intro v
    rw [ft_ac g v, Complex.norm_real, Real.norm_of_nonneg (sq_nonneg _)]
    ring
  simp_rw [hpow]
  exact parseval_F2 (ac g)

/-- Theorem 1c: Exact Gowers-U2 / autocorrelation decomposition of stabilizer purity. -/
private lemma purity_eq_gowers (ψ : F2 → ℂ) :
    purity ψ = Q ψ +
      ∑ u ∈ Finset.univ.erase (0 : F2), ∑ h ∈ Finset.univ.erase (0 : F2),
        ‖ac (fun x => star (ψ (x + u)) * ψ x) h‖ ^ 2 := by
  have hinner : ∀ u : F2,
      (∑ v : F2, ‖W ψ u v‖ ^ 4) =
        25 * ∑ h : F2, ‖ac (fun x => star (ψ (x + u)) * ψ x) h‖ ^ 2 := by
    intro u
    have hrew : ∀ v : F2,
        W ψ u v = ∑ x : F2, (star (ψ (x + u)) * ψ x) * ω ^ (dot v x).val := by
      intro v
      refine Finset.sum_congr rfl fun x _ => ?_
      ring
    simp_rw [hrew]
    exact parseval_fourth _
  have hpurity_eq :
      purity ψ = ∑ u : F2, ∑ h : F2, ‖ac (fun x => star (ψ (x + u)) * ψ x) h‖ ^ 2 := by
    unfold purity
    change (1 / 25 : ℝ) * (∑ u : F2, ∑ v : F2, ‖W ψ u v‖ ^ 4) = _
    simp_rw [hinner, ← Finset.mul_sum]
    ring
  have hu0 : ∀ h : F2, ‖ac (fun x => star (ψ (x + 0)) * ψ x) h‖ ^ 2 = autocorr ψ h ^ 2 := by
    intro h
    have heq : ac (fun x => star (ψ (x + 0)) * ψ x) h = ((autocorr ψ h : ℝ) : ℂ) := by
      unfold ac autocorr
      push_cast
      refine Finset.sum_congr rfl fun x _ => ?_
      have hterm : ∀ y : F2, star (ψ y) * ψ y = ((‖ψ y‖ ^ 2 : ℝ) : ℂ) := fun y => by
        rw [mul_comm, Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq]
      rw [add_zero, add_zero, hterm (x + h), hterm x, Complex.star_def, Complex.conj_ofReal]
      push_cast; rfl
    rw [heq, Complex.norm_real, Real.norm_of_nonneg (autocorr_nonneg ψ h)]
  have hh0 : ∀ u : F2, ‖ac (fun x => star (ψ (x + u)) * ψ x) 0‖ ^ 2 = autocorr ψ u ^ 2 := by
    intro u
    have heq : ac (fun x => star (ψ (x + u)) * ψ x) 0 = ((autocorr ψ u : ℝ) : ℂ) := by
      unfold ac autocorr
      push_cast
      refine Finset.sum_congr rfl fun x _ => ?_
      have hnorm : ∀ w : ℂ, w * star w = ((‖w‖ ^ 2 : ℝ) : ℂ) := fun w => by
        rw [Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq]
      rw [add_zero, hnorm, norm_mul, norm_star, mul_pow]
      push_cast; rfl
    rw [heq, Complex.norm_real, Real.norm_of_nonneg (autocorr_nonneg ψ u)]
  rw [hpurity_eq]
  rw [← Finset.add_sum_erase Finset.univ
    (fun u => ∑ h : F2, ‖ac (fun x => star (ψ (x + u)) * ψ x) h‖ ^ 2) (Finset.mem_univ (0 : F2))]
  rw [← Finset.add_sum_erase Finset.univ
    (fun h => ‖ac (fun x => star (ψ (x + 0)) * ψ x) h‖ ^ 2) (Finset.mem_univ (0 : F2))]
  simp_rw [hu0, autocorr_zero]
  have hsplit_u :
      (∑ u ∈ Finset.univ.erase (0 : F2), ∑ h : F2,
          ‖ac (fun x => star (ψ (x + u)) * ψ x) h‖ ^ 2) =
        (∑ u ∈ Finset.univ.erase (0 : F2), autocorr ψ u ^ 2) +
          ∑ u ∈ Finset.univ.erase (0 : F2), ∑ h ∈ Finset.univ.erase (0 : F2),
            ‖ac (fun x => star (ψ (x + u)) * ψ x) h‖ ^ 2 := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun u _ => ?_
    rw [← Finset.add_sum_erase Finset.univ
      (fun h => ‖ac (fun x => star (ψ (x + u)) * ψ x) h‖ ^ 2) (Finset.mem_univ (0 : F2)), hh0 u]
  rw [hsplit_u]
  unfold Q
  ring

/-- Corollary of Theorem 1: `Q psi` strictly dominates the parent `P2` bound. -/
private lemma Q_ge_of_P2 (ψ : F2 → ℂ) (hψ : IsNormalized ψ) :
    (13 * P2 ψ ^ 2 - 2 * P2 ψ + 1) / 12 ≤ Q ψ := by
  have herase : ∑ u ∈ Finset.univ.erase (0 : F2), autocorr ψ u = 1 - P2 ψ := by
    have h := Finset.add_sum_erase Finset.univ (autocorr ψ) (Finset.mem_univ (0 : F2))
    rw [autocorr_zero, autocorr_sum ψ hψ] at h
    linarith
  have hcs : (∑ u ∈ Finset.univ.erase (0 : F2), autocorr ψ u) ^ 2 ≤
      ((Finset.univ.erase (0 : F2)).card : ℝ) *
        ∑ u ∈ Finset.univ.erase (0 : F2), autocorr ψ u ^ 2 :=
    sq_sum_le_card_mul_sum_sq
  rw [herase, card_univ_erase_zero] at hcs
  have h24 : ((24 : ℕ) : ℝ) = 24 := by norm_num
  rw [h24] at hcs
  unfold Q
  linarith

private lemma neg_ne_self_F2 {u : F2} (hu : u ≠ 0) : -u ≠ u := by
  intro h
  apply hu
  have h0 : ∀ z : ZMod 5, -z = z → z = 0 := by decide
  funext i
  exact h0 (u i) (congrFun h i)

/-- Starting points of the directed pairs in S with difference u. -/
private def starts (S : Finset F2) (u : F2) : Finset F2 :=
  S.filter fun x => x + u ∈ S

private lemma count_starts (S : Finset F2) :
    (∑ u : F2, (starts S u).card) = S.card * S.card := by
  calc
    _ = ∑ u : F2, ∑ x ∈ S, if x + u ∈ S then 1 else 0 := by
      simp only [starts, Finset.card_filter]
    _ = ∑ x ∈ S, ∑ u : F2, if x + u ∈ S then 1 else 0 := Finset.sum_comm
    _ = ∑ _x ∈ S, S.card := by
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [Fintype.sum_equiv (Equiv.addLeft x)
        (fun u => if x + u ∈ S then 1 else 0)
        (fun y => if y ∈ S then 1 else 0) (fun _ => rfl)]
      simp
    _ = _ := by simp

private lemma twice_injective {a b : F2} (h : a+a=b+b) : a=b := by
  have aux : ∀ x y : ZMod 5, x+x=y+y → x=y := by decide
  funext i
  exact aux (a i) (b i) (congrFun h i)

private lemma one_midpoint {a b c : F2} (h : a+a=b+c) (k : b+b=a+c) : a=b := by
  have aux : ∀ x y z : ZMod 5, x+x=y+z → y+y=x+z → x=y := by decide
  funext i
  exact aux (a i) (b i) (c i) (congrFun h i) (congrFun k i)

private noncomputable def edge (ψ : F2 → ℂ) (u x : F2) : ℂ :=
  star (ψ (x+u)) * ψ x

private noncomputable def moment (ψ : F2 → ℂ) (u s : F2) : ℝ :=
  ‖ac (edge ψ u) s‖^2

private lemma ac_neg (g : F2 → ℂ) (s : F2) :
    ac g (-s) = star (ac g s) := by
  unfold ac
  rw [star_sum]
  refine Fintype.sum_equiv (Equiv.addRight (-s))
    (fun x => g (x + -s) * star (g x))
    (fun y => star (g (y+s) * star (g y))) ?_
  intro x
  change g (x + -s) * star (g x) = star (g (x + -s + s) * star (g (x + -s)))
  rw [show x + -s + s = x by abel, star_mul, star_star]

private lemma moment_swap (ψ : F2 → ℂ) (u s : F2) :
    moment ψ u s = moment ψ s u := by
  have he : ac (edge ψ u) s = ac (edge ψ s) u := by
    refine Finset.sum_congr rfl fun x _ => ?_
    simp only [edge, star_mul, star_star]
    rw [show x+s+u = x+u+s by abel]
    ring
  unfold moment
  rw [he]

private lemma moment_even (ψ : F2 → ℂ) (u s : F2) :
    moment ψ u (-s) = moment ψ u s := by
  unfold moment
  rw [ac_neg, norm_star]

private lemma twice_le {f : F2 → ℝ} (nn : ∀ x, 0 ≤ f x) (ev : ∀ x, f (-x) = f x)
    {u : F2} (hu : u ≠ 0) :
    2*f u ≤ ∑ v ∈ Finset.univ.erase (0 : F2), f v := by
  have sub : ({u,-u} : Finset F2) ⊆ Finset.univ.erase 0 := by
    intro v hv
    simp only [Finset.mem_insert, Finset.mem_singleton] at hv
    rcases hv with rfl | rfl <;> simp_all
  calc
    _ = ∑ v ∈ ({u,-u} : Finset F2), f v := by
      rw [Finset.sum_pair (neg_ne_self_F2 hu).symm, ev]
      ring
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg sub fun i _ _ => nn i

private noncomputable def mass (g : F2 → ℂ) : ℝ :=
  ∑ x : F2, ‖g x‖^2

private noncomputable def spread (g : F2 → ℂ) : ℝ :=
  ∑ t ∈ Finset.univ.erase (0 : F2), ‖ac g t‖^2

private lemma spread_nonneg (g : F2 → ℂ) : 0 ≤ spread g :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

private lemma restrict {α : Type} [AddCommMonoid α] {S : Finset F2}
    {g : F2 → ℂ} (hS : ∀ x, g x ≠ 0 ↔ x ∈ S) (f : F2 → α)
    (hf : ∀ x, g x = 0 → f x = 0) : (∑ x : F2, f x) = ∑ x ∈ S, f x := by
  symm
  refine Finset.sum_subset (Finset.subset_univ _) ?_
  intro x _ hx
  exact hf x (Classical.byContradiction fun h => hx ((hS _).mp h))

private lemma mass_restrict {S : Finset F2} {g : F2 → ℂ}
    (hS : ∀ x, g x ≠ 0 ↔ x ∈ S) : mass g = ∑ x ∈ S, ‖g x‖^2 :=
  restrict hS _ fun x hx => by simp [hx]

private lemma ac_restrict {S : Finset F2} {g : F2 → ℂ}
    (hS : ∀ x, g x ≠ 0 ↔ x ∈ S) (t : F2) :
    ac g t = ∑ x ∈ S, g (x+t) * star (g x) :=
  restrict hS _ fun x hx => by simp [hx]

private lemma shift_eq (x y a b : F2) : x+(b-a)=y ↔ x+b=y+a := by
  constructor
  · intro h
    rw [← h]
    abel
  · intro h
    rw [← add_sub_assoc, h]
    abel

private lemma two_shifts (g : F2 → ℂ) {s t : F2}
    (hs : s ≠ 0) (ht : t ≠ 0) (hne : s ≠ t) (hn : s ≠ -t) :
    2*‖ac g s‖^2 + 2*‖ac g t‖^2 ≤ spread g := by
  have hu : ({s,-s} : Finset F2) ∪ {t,-t} ⊆ Finset.univ.erase 0 := by
    intro x hx
    simp only [Finset.mem_union, Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with (rfl | rfl) | (rfl | rfl) <;> simp_all
  have hd : Disjoint ({s,-s} : Finset F2) {t,-t} := by
    rw [Finset.disjoint_left]
    intro x hx hy
    simp only [Finset.mem_insert, Finset.mem_singleton] at hx hy
    rcases hx with rfl | rfl
    · exact hy.elim hne hn
    · rcases hy with h | h
      · exact hn ((neg_eq_iff_eq_neg).mp h)
      · exact hne (neg_inj.mp h)
  have h := Finset.sum_le_sum_of_subset_of_nonneg
    (f := fun x => ‖ac g x‖^2) hu (fun _ _ _ => sq_nonneg _)
  rw [Finset.sum_union hd, Finset.sum_pair (neg_ne_self_F2 hs).symm,
    Finset.sum_pair (neg_ne_self_F2 ht).symm, ac_neg, ac_neg, norm_star, norm_star] at h
  unfold spread
  linarith

private lemma two_amplitudes {g : F2 → ℂ} {S : Finset F2}
    (hS : ∀ x, g x ≠ 0 ↔ x ∈ S) (hcard : S.card = 2)
    {K : ℝ} (cap : ∀ x ∈ S, ‖g x‖^2 ≤ K) (hk : K ≤ mass g) :
    2*(mass g-K)^2 ≤ spread g := by
  obtain ⟨a,b,hab,rfl⟩ := Finset.card_eq_two.mp hcard
  have ha := cap a (by simp)
  have hb := cap b (by simp)
  have hm := mass_restrict hS
  rw [Finset.sum_pair hab] at hm
  have hz : g (b+(b-a)) = 0 := by
    by_contra h
    have hmem := (hS _).mp h
    simp only [Finset.mem_insert, Finset.mem_singleton, shift_eq] at hmem
    exact hmem.elim (fun e => hab (twice_injective e).symm)
      (fun e => hab (add_left_cancel e).symm)
  have h := twice_le (f := fun t => ‖ac g t‖^2) (fun _ => sq_nonneg _)
    (fun t => by rw [ac_neg, norm_star]) (sub_ne_zero.mpr hab.symm)
  change 2*‖ac g (b-a)‖^2 ≤ spread g at h
  rw [ac_restrict hS, Finset.sum_pair hab, hz, zero_mul, add_zero, add_sub_cancel,
    norm_mul, norm_star, mul_pow] at h
  have hmul := mul_le_mul (show mass g-K ≤ ‖g b‖^2 by linarith)
    (show mass g-K ≤ ‖g a‖^2 by linarith) (sub_nonneg.mpr hk) (sq_nonneg _)
  nlinarith only [h, hmul]

private lemma three_numbers {a b c K : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c)
    (hca : c ≤ a) (ka : a^2 ≤ K) (kb : b^2 ≤ K) (hk : K ≤ a^2+b^2+c^2) :
    (a^2+b^2+c^2-K)^2 ≤ 4*(a^2*c^2+b^2*(a-c)^2) := by
  have midpoint {x : ℝ} (hx : 0 ≤ x) (hxb : x ≤ b) (hcb : c ≤ b) :
      (x^2+c^2)^2 ≤ 4*(x^2*c^2+b^2*(x-c)^2) := by
    have ht := mul_nonneg (sq_nonneg (x-c))
      (sub_nonneg.mpr (pow_le_pow_left₀ (show 0 ≤ x+c by linarith)
        (show x+c ≤ 2*b by linarith) 2))
    nlinarith only [ht]
  rcases le_total a b with hab|hba
  · exact le_trans (pow_le_pow_left₀ (sub_nonneg.mpr hk)
      (show a^2+b^2+c^2-K ≤ a^2+c^2 by linarith) 2)
      (midpoint ha hab (hca.trans hab))
  have h := pow_le_pow_left₀ (sub_nonneg.mpr hk)
      (show a^2+b^2+c^2-K ≤ b^2+c^2 by linarith) 2
  have h₀ := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hb hba 2) (sq_nonneg c)
  rcases le_total c b with hcb|hbc
  · have h₁ := mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (sub_nonneg.mpr hcb) (show b-c ≤ a-c by linarith) 2) (sq_nonneg b)
    linarith only [h, midpoint hb le_rfl hcb, h₀, h₁]
  · have h₁ := pow_le_pow_left₀ (show 0 ≤ b^2+c^2 by positivity)
      (show b^2+c^2 ≤ 2*c^2 by linarith [pow_le_pow_left₀ hb hbc 2]) 2
    have h₂ := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hc hca 2) (sq_nonneg c)
    nlinarith only [h, h₁, h₂, mul_nonneg (sq_nonneg b) (sq_nonneg (a-c))]

private lemma orient_triple {a b c : F2} (hab : a ≠ b) (hac : a ≠ c) (hbc : b ≠ c)
    (g : F2 → ℂ) :
    ∃ x y z, x ≠ y ∧ x ≠ z ∧ y ≠ z ∧ ({a,b,c} : Finset F2) = {x,y,z} ∧
      x+x ≠ y+z ∧ z+z ≠ x+y ∧ ‖g z‖ ≤ ‖g x‖ := by
  have pick : ∀ x y z : F2, x ≠ y → x ≠ z → y ≠ z → ({a,b,c} : Finset F2) = {x,y,z} →
      x+x ≠ y+z → z+z ≠ x+y →
      ∃ x y z, x ≠ y ∧ x ≠ z ∧ y ≠ z ∧ ({a,b,c} : Finset F2) = {x,y,z} ∧
        x+x ≠ y+z ∧ z+z ≠ x+y ∧ ‖g z‖ ≤ ‖g x‖ := by
    intro x y z hxy hxz hyz h hx hz
    rcases le_total ‖g z‖ ‖g x‖ with hl|hl
    · exact ⟨x,y,z,hxy,hxz,hyz,h,hx,hz,hl⟩
    · exact ⟨z,y,x,hyz.symm,hxz.symm,hxy.symm,
        h.trans (by ext v; simp; tauto),
        fun e => hz (e.trans (add_comm _ _)), fun e => hx (e.trans (add_comm _ _)),hl⟩
  by_cases h : b+b=a+c
  · exact pick a b c hab hac hbc rfl (fun e => hab (one_midpoint e h))
      (fun e => hbc (one_midpoint (h.trans (add_comm _ _)) (e.trans (add_comm _ _))))
  by_cases k : a+a=b+c
  · exact pick b a c hab.symm hbc hac (by ext v; simp; tauto) h
      (fun e => hac (one_midpoint (k.trans (add_comm _ _)) (e.trans (add_comm _ _))))
  exact pick a c b hac hab hbc.symm (by ext v; simp; tauto)
    (fun e => k (e.trans (add_comm _ _))) h

private lemma three_amplitudes {g : F2 → ℂ} {S : Finset F2}
    (hS : ∀ x, g x ≠ 0 ↔ x ∈ S) (hcard : S.card = 3)
    {K : ℝ} (cap : ∀ x ∈ S, ‖g x‖^2 ≤ K) (hk : K ≤ mass g) :
    (mass g-K)^2 ≤ 2 * spread g := by
  obtain ⟨x,y,z,hxy,hxz,hyz,h⟩ := Finset.card_eq_three.mp hcard
  obtain ⟨a,b,c,hab,hac,hbc,he,ha,hc,hca⟩ := orient_triple hxy hxz hyz g
  rw [h.trans he] at hS cap
  have hm := mass_restrict hS
  rw [Finset.sum_insert (by simp [hab,hac]), Finset.sum_pair hbc, ← add_assoc] at hm
  have zero (v : F2) (hv : v ≠ a) (hw : v ≠ b) (hd : v ≠ c) : g v = 0 := by
    by_contra hn
    have ht := (hS _).mp hn
    simp [hv, hw, hd] at ht
  have z₁ : g (b+(c-a)) = 0 := by
    apply zero <;> rw [Ne, shift_eq]
    · exact fun e => ha e.symm
    · exact fun e => hac (add_left_cancel e).symm
    · exact fun e => hab (add_right_cancel (e.trans (add_comm _ _))).symm
  have z₂ : g (c+(c-a)) = 0 := by
    apply zero <;> rw [Ne, shift_eq]
    · exact fun e => hac (twice_injective e).symm
    · exact fun e => hc (e.trans (add_comm _ _))
    · exact fun e => hac (add_left_cancel e).symm
  have z₃ : g (c+(b-a)) = 0 := by
    apply zero <;> rw [Ne, shift_eq]
    · exact fun e => ha (e.symm.trans (add_comm _ _))
    · exact fun e => hac (add_right_cancel (e.trans (add_comm _ _))).symm
    · exact fun e => hab (add_left_cancel e).symm
  have hb : ‖g (b+(b-a))‖ ≤ ‖g c‖ := by
    by_cases h : b+(b-a) = c
    · rw [h]
    · rw [zero _ ((shift_eq _ _ _ _).not.mpr (fun e => hab (twice_injective e).symm))
          ((shift_eq _ _ _ _).not.mpr (fun e => hab (add_left_cancel e).symm)) h,
          norm_zero]
      exact norm_nonneg _
  have hsingle : ‖ac g (c-a)‖^2 = ‖g c‖^2 * ‖g a‖^2 := by
    rw [ac_restrict hS, Finset.sum_insert (by simp [hab,hac]), Finset.sum_pair hbc,
      z₁, z₂, zero_mul, zero_mul, add_zero, add_zero, add_sub_cancel,
      norm_mul, norm_star, mul_pow]
  have hsum : ac g (b-a) = g b * star (g a) + g (b+(b-a)) * star (g b) := by
    rw [ac_restrict hS, Finset.sum_insert (by simp [hab,hac]), Finset.sum_pair hbc,
      z₃, zero_mul, add_zero, add_sub_cancel]
  have hbound : ‖g b‖^2 * (‖g a‖-‖g c‖)^2 ≤ ‖ac g (b-a)‖^2 := by
    rw [← mul_pow]
    apply pow_le_pow_left₀ (mul_nonneg (norm_nonneg _) (sub_nonneg.mpr hca))
    have hnorm := norm_sub_le (ac g (b-a)) (g (b+(b-a)) * star (g b))
    have heq : ac g (b-a) - g (b+(b-a)) * star (g b) = g b * star (g a) := by
      rw [hsum, add_sub_cancel_right]
    rw [heq, norm_mul, norm_mul, norm_star, norm_star] at hnorm
    linarith only [hnorm, mul_le_mul_of_nonneg_right hb (norm_nonneg (g b))]
  have hst : c-a ≠ b-a := by
    intro hh
    exact hbc (sub_left_injective hh).symm
  have hneg : c-a ≠ -(b-a) := by
    intro hh
    apply ha
    calc a+a = (c-a+(b-a))+(a+a) := by rw [hh]; abel
      _ = b+c := by abel
  have hl := two_shifts g (sub_ne_zero.mpr hac.symm) (sub_ne_zero.mpr hab.symm) hst hneg
  rw [hsingle] at hl
  rw [hm] at hk ⊢
  have ht := three_numbers (norm_nonneg _) (norm_nonneg _) (norm_nonneg _) hca
    (cap a (by simp)) (cap b (by simp)) hk
  nlinarith only [hl, hbound, ht]

private noncomputable def mask (a b z : F2) : ℝ :=
  if z = a ∨ z = b then 1 else 0

private lemma mask_inner {S : Finset F2} {a b : F2}
    (ha : a ∈ S) (hb : b ∈ S) (hab : a ≠ b) (f : F2 → ℝ) :
    (∑ z ∈ S, mask a b z * f z) = f a + f b := by
  have sub : ({a,b} : Finset F2) ⊆ S := by
    intro z hz
    simp only [Finset.mem_insert, Finset.mem_singleton] at hz
    exact hz.elim (fun e => e.symm ▸ ha) (fun e => e.symm ▸ hb)
  rw [← Finset.sum_subset (f := fun z => mask a b z * f z) sub]
  · rw [Finset.sum_pair hab]
    simp [mask]
  · intro z _ hz
    simp only [Finset.mem_insert, Finset.mem_singleton] at hz
    simp [mask, hz]

private lemma centered_pair_cs {S : Finset F2} (hs : S.card = 10)
    {p : F2 → ℝ} (hp : ∑ z ∈ S, p z = 1)
    {a b x y : F2} (ha : a ∈ S) (hb : b ∈ S) (hab : a ≠ b)
    (hx : x ∈ S) (hy : y ∈ S) (hxy : x ≠ y) :
    (p a+p b+p x+p y-2/5)^2 ≤
      (12/5+2*(mask a b x + mask a b y))*((∑ z ∈ S, p z^2)-1/10) := by
  let d := fun z => mask x y z + mask a b z
  have hm₁ : ∀ f : F2 → ℝ, (∑ z ∈ S, d z * f z) = f x + f y + (f a + f b) := by
    intro f
    simp only [d, add_mul, Finset.sum_add_distrib,
      mask_inner hx hy hxy, mask_inner ha hb hab]
  have hm₂ : (∑ z ∈ S, d z) = 4 := by
    simpa using (show (∑ z ∈ S, d z * (1:ℝ)) = 4 by
      rw [hm₁ (fun _ => 1)]
      norm_num)
  have hd : (∑ z ∈ S, d z ^ 2) = 4 + 2*(mask a b x + mask a b y) := by
    have he : (∑ z ∈ S, d z^2) =
        ∑ z ∈ S, (mask x y z * mask x y z + mask a b z * mask a b z +
          2*(mask x y z * mask a b z)) := by
      refine Finset.sum_congr rfl fun z _ => ?_
      dsimp [d]
      ring
    rw [he, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
      mask_inner hx hy hxy, mask_inner ha hb hab, mask_inner hx hy hxy]
    simp only [mask, true_or, or_true, ↓reduceIte]
    ring
  have h₁ : (∑ z ∈ S, (d z-2/5) * (p z-1/10)) = p a+p b+p x+p y-2/5 := by
    simp only [sub_mul, mul_sub, Finset.sum_sub_distrib, hm₁, ← Finset.sum_mul,
      ← Finset.mul_sum, hp, Finset.sum_const, nsmul_eq_mul, hs]
    push_cast
    ring
  have h₂ : (∑ z ∈ S, (d z-2/5)^2) = 12/5 + 2*(mask a b x + mask a b y) := by
    simp only [sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul,
      ← Finset.mul_sum, hd, hm₂, Finset.sum_const, nsmul_eq_mul, hs]
    push_cast
    ring
  have h₃ : (∑ z ∈ S, (p z-1/10)^2) = (∑ z ∈ S, p z^2)-1/10 := by
    simp only [sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul,
      ← Finset.mul_sum, hp, Finset.sum_const, nsmul_eq_mul, hs]
    push_cast
    ring
  have h := Finset.sum_mul_sq_le_sq_mul_sq S (fun z => d z-2/5) (fun z => p z-1/10)
  rw [h₁, h₂, h₃] at h
  exact h

private noncomputable def capNormal (c : ℝ) : ℝ := 3/200 + 33/40*(c-1/10)
private noncomputable def capLarge (c : ℝ) : ℝ := 2/125 + 16/15*(c-1/10)

private lemma caps_arithmetic {p q h c : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q)
    (hh : p+q ≤ h) (hc : 1/10 ≤ c)
    (he : (h+p+q-2/5)^2 ≤ 32/5*(c-1/10)) :
    p*q ≤ capLarge c ∧
      ((h+p+q-2/5)^2 ≤ 22/5*(c-1/10) → p*q ≤ capNormal c) := by
  unfold capLarge capNormal
  by_cases ht : p+q ≤ 1/5
  · have hsmall := pow_le_pow_left₀ (add_nonneg hp hq) ht 2
    constructor
    · nlinarith only [hsmall, hc, sq_nonneg (p-q)]
    · intro _
      nlinarith only [hsmall, hc, sq_nonneg (p-q)]
  have ha := pow_le_pow_left₀ (show 0 ≤ 2*(p+q)-2/5 by linarith)
    (show 2*(p+q)-2/5 ≤ h+p+q-2/5 by linarith) 2
  constructor
  · nlinarith only [ha, he, sq_nonneg (p-q), sq_nonneg (p+q-8/25)]
  · intro hv
    nlinarith only [ha, hv, sq_nonneg (p-q), sq_nonneg (p+q-3/10)]

private lemma pair_caps {S : Finset F2} (hs : S.card = 10)
    {p : F2 → ℝ} (hp : ∑ z ∈ S, p z = 1) (hn : ∀ z, 0 ≤ p z)
    {c : ℝ} (hc : (∑ z ∈ S, p z^2) = c) :
    ∃ w : F2, w ≠ 0 ∧ ∀ u : F2, u ≠ 0 → ∀ x ∈ starts S u,
      p (x+u) * p x ≤ if u=w ∨ u= -w then capLarge c else capNormal c := by
  let E := (S ×ˢ S).filter (fun t : F2 × F2 => t.1 ≠ t.2)
  have he : E.Nonempty := by
    obtain ⟨a,ha,b,hb,hab⟩ := Finset.one_lt_card.mp (by omega : 1 < S.card)
    exact ⟨(a,b), Finset.mem_filter.mpr ⟨Finset.mem_product.mpr ⟨ha,hb⟩, hab⟩⟩
  obtain ⟨⟨a,b⟩,ht,hm⟩ := Finset.exists_max_image E (fun t => p t.1 + p t.2) he
  obtain ⟨ht',hab⟩ := Finset.mem_filter.mp ht
  obtain ⟨ha,hb⟩ := Finset.mem_product.mp ht'
  change a ≠ b at hab
  have hcs : (∑ z ∈ S, p z)^2 ≤ (S.card : ℝ)*(∑ z ∈ S, p z^2) :=
    sq_sum_le_card_mul_sum_sq
  rw [hs, hp, hc] at hcs
  have hvar : (1/10 : ℝ) ≤ c := by push_cast at hcs; linarith
  refine ⟨a-b,sub_ne_zero.mpr hab,?_⟩
  intro u hu y hmem
  let x := y+u
  obtain ⟨hy,hx⟩ := Finset.mem_filter.mp hmem
  have hxy : x ≠ y := by
    change y+u ≠ y
    exact fun h => hu (add_left_cancel (h.trans (add_zero y).symm))
  have hmax : p x+p y ≤ p a+p b :=
    hm (x,y) (Finset.mem_filter.mpr ⟨Finset.mem_product.mpr ⟨hx,hy⟩,hxy⟩)
  have h := centered_pair_cs hs hp ha hb hab hx hy hxy
  rw [hc] at h
  have hlarge : mask a b x + mask a b y ≤ 2 := by
    unfold mask; split_ifs <;> norm_num
  have hhe : (p a+p b+p x+p y-2/5)^2 ≤ 32/5*(c-1/10) := by
    exact h.trans (mul_le_mul_of_nonneg_right (by linarith) (sub_nonneg.mpr hvar))
  have hc' := caps_arithmetic (hn x) (hn y) hmax hvar hhe
  split_ifs with hsign
  · exact hc'.1
  · have hdiff : x-y ≠ a-b ∧ x-y ≠ b-a := by
      dsimp [x]
      rw [add_sub_cancel_left]
      exact ⟨fun e => hsign (Or.inl e), fun e => hsign (Or.inr (by rw [e]; abel))⟩
    have hnormal : mask a b x + mask a b y ≤ 1 := by
      unfold mask
      split_ifs with h₁ h₂
      · rcases h₁ with hx|hx <;> rcases h₂ with hy|hy
        · exact (hxy (hx.trans hy.symm)).elim
        · exact (hdiff.1 (by rw [hx,hy])).elim
        · exact (hdiff.2 (by rw [hx,hy])).elim
        · exact (hxy (hx.trans hy.symm)).elim
      all_goals norm_num
    apply hc'.2
    exact h.trans (mul_le_mul_of_nonneg_right (by linarith) (sub_nonneg.mpr hvar))

private noncomputable def average (c : ℝ) := (1-c)/24
private noncomputable def axis (c : ℝ) := (13*c^2-2*c+1)/12
private noncomputable def rate (c : ℝ) := 139/100000 - (3/250)*c
private noncomputable def cost (g : F2 → ℂ) (t : ℝ) :=
  spread g + 2*(mass g-t)^2

private lemma cost_pos (g : F2 → ℂ) (t : ℝ) : 0 ≤ cost g t := by
  unfold cost
  exact add_nonneg (spread_nonneg _) (by positivity)

private lemma cost_drop {g : F2 → ℂ} {K t : ℝ} (hk : K ≤ t) (hm : mass g ≤ K) :
    2*(t-K)^2 ≤ cost g t := by
  have h := pow_le_pow_left₀ (sub_nonneg.mpr hk)
    (show t-K ≤ t-mass g by linarith) 2
  unfold cost
  nlinarith only [h, spread_nonneg g]

private lemma cost_one {S : Finset F2} {g : F2 → ℂ} {K t : ℝ}
    (hS : ∀ x, g x ≠ 0 ↔ x ∈ S) (hc : S.card = 1)
    (cap : ∀ x ∈ S, ‖g x‖^2 ≤ K) (hk : K ≤ t) :
    2*(t-K)^2 ≤ cost g t := by
  apply cost_drop hk
  obtain ⟨x,rfl⟩ := Finset.card_eq_one.mp hc
  rw [mass_restrict hS, Finset.sum_singleton]
  exact cap _ (Finset.mem_singleton_self _)

private lemma cost_two {S : Finset F2} {g : F2 → ℂ} {K t : ℝ}
    (hS : ∀ x, g x ≠ 0 ↔ x ∈ S) (hc : S.card = 2)
    (cap : ∀ x ∈ S, ‖g x‖^2 ≤ K) (hk : K ≤ t) :
    (t-K)^2 ≤ cost g t := by
  rcases le_total K (mass g) with hm|hm
  · have h := two_amplitudes hS hc cap hm
    unfold cost
    nlinarith only [h, sq_nonneg (2*mass g-t-K)]
  · linarith only [cost_drop hk hm, sq_nonneg (t-K)]

private lemma cost_three {S : Finset F2} {g : F2 → ℂ} {K t : ℝ}
    (hS : ∀ x, g x ≠ 0 ↔ x ∈ S) (hc : S.card = 3)
    (cap : ∀ x ∈ S, ‖g x‖^2 ≤ K) (hk : K ≤ t) :
    (2/5)*(t-K)^2 ≤ cost g t := by
  rcases le_total K (mass g) with hm|hm
  · have h := three_amplitudes hS hc cap hm
    unfold cost
    nlinarith only [h, sq_nonneg (5*mass g-4*t-K)]
  · linarith only [cost_drop hk hm, sq_nonneg (t-K)]

private lemma normal_rate (c : ℝ) :
    rate c ≤ (2/5)*(average c - capNormal c)^2 := by
  unfold rate average capNormal
  nlinarith only [sq_nonneg (c-1433/13520)]

private lemma large_rates (c : ℝ) :
    3*rate c - 1/25000 ≤ 2*(average c - capLarge c)^2 ∧
    2*rate c - 1/25000 ≤ (average c - capLarge c)^2 ∧
    rate c - 1/25000 ≤ (2/5)*(average c - capLarge c)^2 := by
  unfold rate average capLarge
  refine ⟨?_,?_,?_⟩
  · nlinarith only [sq_nonneg (c-49561/442225)]
  · nlinarith only [sq_nonneg (c-48481/442225)]
  · nlinarith only [sq_nonneg (c-47401/442225)]

private lemma ten_margin (c : ℝ) :
    (7844/100000 : ℝ) < axis c + 6*rate c - 2*(1/25000) := by
  unfold axis rate
  nlinarith only [sq_nonneg (c-179/1625)]

private lemma local_cost {S : Finset F2} {g : F2 → ℂ} {K c δ : ℝ}
    (hS : ∀ x, g x ≠ 0 ↔ x ∈ S)
    (cap : ∀ x ∈ S, ‖g x‖^2 ≤ K) (hk : K ≤ average c)
    (hl : 1/10 ≤ c) (hu : c ≤ 23/200)
    (hδ : 0 ≤ δ)
    (h₁ : 3*rate c - δ ≤ 2*(average c-K)^2)
    (h₂ : 2*rate c - δ ≤ (average c-K)^2)
    (h₃ : rate c - δ ≤ (2/5)*(average c-K)^2) :
    (4 - (S.card : ℝ))*rate c - δ ≤ cost g (average c) := by
  have hr : 0 ≤ rate c := by unfold rate; linarith
  by_cases h : 4 ≤ S.card
  · have hz : (4 : ℝ) ≤ S.card := by exact_mod_cast h
    exact le_trans (sub_nonpos.mpr
      (le_trans (mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hz) hr) hδ))
      (cost_pos _ _)
  rcases (show S.card = 0 ∨ S.card = 1 ∨ S.card = 2 ∨ S.card = 3 by omega) with he|he|he|he
  · have hm : mass g = 0 := by
      rw [mass_restrict hS, Finset.card_eq_zero.mp he, Finset.sum_empty]
    rw [he]
    push_cast
    unfold cost rate average
    rw [hm]
    nlinarith only [spread_nonneg g, hδ, hl, hu, sq_nonneg (c-1/10)]
  · rw [he]
    push_cast
    linarith only [h₁, cost_one hS he cap hk]
  · rw [he]
    push_cast
    linarith only [h₂, cost_two hS he cap hk]
  · rw [he]
    push_cast
    linarith only [h₃, cost_three hS he cap hk]

private lemma variance_decomposition {ψ : F2 → ℂ} (hn : IsNormalized ψ) :
    purity ψ = axis (P2 ψ) +
      ∑ u ∈ Finset.univ.erase (0 : F2), cost (edge ψ u) (average (P2 ψ)) := by
  have hm (u : F2) : mass (edge ψ u) = autocorr ψ u := by
    unfold mass autocorr
    simp only [edge, norm_mul, norm_star, mul_pow]
  have ha : (∑ v ∈ Finset.univ.erase (0 : F2), autocorr ψ v) = 1 - P2 ψ := by
    rw [Finset.sum_erase_eq_sub (Finset.mem_univ _), autocorr_sum ψ hn, autocorr_zero]
  rw [purity_eq_gowers]
  change Q ψ + ∑ u ∈ Finset.univ.erase (0 : F2), spread (edge ψ u) = _
  unfold Q cost axis average
  simp only [hm, sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    ← Finset.sum_mul, ← Finset.mul_sum, Finset.sum_const, nsmul_eq_mul,
    card_univ_erase_zero, ha]
  push_cast
  ring

private lemma ten_starts {S : Finset F2} (hs : S.card = 10) :
    (∑ u ∈ Finset.univ.erase (0 : F2), ((starts S u).card : ℝ)) = 90 := by
  have h := count_starts S
  have he : starts S 0 = S := by ext; simp [starts]
  rw [← Finset.add_sum_erase Finset.univ (fun u => (starts S u).card)
    (Finset.mem_univ (0 : F2)), he, hs] at h
  have hn : (∑ u ∈ Finset.univ.erase (0 : F2), (starts S u).card) = 90 := by omega
  exact_mod_cast hn

private lemma count_signs {w : F2} (hw : w ≠ 0) (δ : ℝ) :
    (∑ u ∈ Finset.univ.erase (0 : F2), if u=w ∨ u= -w then δ else 0) = 2*δ := by
  have hf : ((Finset.univ : Finset F2).erase 0).filter
      (fun u => u=w ∨ u= -w) = {w,-w} := by
    ext u
    simp only [Finset.mem_filter, Finset.mem_erase, Finset.mem_univ, and_true,
      Finset.mem_insert, Finset.mem_singleton]
    exact ⟨And.right, fun h => ⟨by rcases h with h|h <;> simp [h, hw], h⟩⟩
  rw [← Finset.sum_filter, hf, Finset.sum_pair (neg_ne_self_F2 hw).symm]
  ring

private lemma average_cost {ψ : F2 → ℂ} {S : Finset F2} (hn : IsNormalized ψ)
    (hS : ∀ x, x ∈ S ↔ ψ x ≠ 0) (hs : S.card = 10)
    (hl : 1/10 ≤ P2 ψ) (hu : P2 ψ ≤ 23/200)
    {w : F2} (hw : w ≠ 0)
    (cap : ∀ u : F2, u ≠ 0 → ∀ x ∈ starts S u,
      ‖ψ (x+u)‖^2 * ‖ψ x‖^2 ≤ if u=w ∨ u= -w then capLarge (P2 ψ) else capNormal (P2 ψ)) :
    axis (P2 ψ) + 6*rate (P2 ψ) - 2*(1/25000) ≤ purity ψ := by
  have hs₁ : ∀ u ∈ Finset.univ.erase (0 : F2),
      (4-((starts S u).card : ℝ))*rate (P2 ψ) -
        (if u=w ∨ u= -w then (1/25000 : ℝ) else 0) ≤
        cost (edge ψ u) (average (P2 ψ)) := by
    intro u hmem
    have he : ∀ x, edge ψ u x ≠ 0 ↔ x ∈ starts S u := by
      intro x
      simp only [edge, mul_ne_zero_iff, star_ne_zero, starts, Finset.mem_filter, hS]
      exact and_comm
    have hk : ∀ x ∈ starts S u, ‖edge ψ u x‖^2 ≤
        if u=w ∨ u= -w then capLarge (P2 ψ) else capNormal (P2 ψ) := by
      intro x hx
      simp only [edge, norm_mul, norm_star, mul_pow]
      exact cap u (Finset.mem_erase.mp hmem).1 x hx
    by_cases hw' : u=w ∨ u= -w
    · simp only [if_pos hw'] at hk ⊢
      obtain ⟨h₁,h₂,h₃⟩ := large_rates (P2 ψ)
      exact local_cost he hk (by unfold capLarge average; linarith) hl hu
        (by norm_num) h₁ h₂ h₃
    · simp only [if_neg hw'] at hk ⊢
      have h := normal_rate (P2 ψ)
      have hz := sq_nonneg (average (P2 ψ)-capNormal (P2 ψ))
      exact local_cost he hk (by unfold capNormal average; linarith) hl hu
        le_rfl (by linarith only [h,hz]) (by linarith only [h,hz]) (by linarith only [h])
  have hs₂ := Finset.sum_le_sum hs₁
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, Finset.sum_sub_distrib,
    Finset.sum_const, nsmul_eq_mul, card_univ_erase_zero, ten_starts hs,
    count_signs hw] at hs₂
  push_cast at hs₂
  rw [variance_decomposition hn]
  linarith only [hs₂]

/-- A uniform bound for arbitrary phases and weights on ten sites. -/
theorem ten_site_bound {ψ : F2 → ℂ} (hn : IsNormalized ψ)
    {S : Finset F2} (hS : ∀ x, x ∈ S ↔ ψ x ≠ 0) (hs : S.card = 10) :
    (7844/100000 : ℝ) ≤ purity ψ := by
  have gone (x : F2) (hx : x ∉ S) : ψ x = 0 :=
    Classical.byContradiction fun h => hx ((hS x).mpr h)
  have ha : (∑ x ∈ S, ‖ψ x‖^2) = 1 := by
    refine Eq.trans (Finset.sum_subset (Finset.subset_univ S) ?_) hn
    exact fun x _ hx => by simp [gone x hx]
  have hb : (∑ x ∈ S, (‖ψ x‖^2)^2) = P2 ψ := by
    refine Finset.sum_subset (Finset.subset_univ S) ?_
    exact fun x _ hx => by simp [gone x hx]
  have hlo : (1/10 : ℝ) ≤ P2 ψ := by
    have h : (∑ x ∈ S, ‖ψ x‖^2)^2 ≤ (S.card : ℝ) * ∑ x ∈ S, (‖ψ x‖^2)^2 :=
      sq_sum_le_card_mul_sum_sq
    rw [ha, hs, hb] at h
    push_cast at h
    linarith
  by_cases hu : P2 ψ ≤ (23/200 : ℝ)
  · obtain ⟨w,hw,hcap⟩ := pair_caps hs ha (fun x => sq_nonneg (‖ψ x‖)) hb
    exact (ten_margin _).le.trans (average_cost hn hS hs hlo hu hw hcap)
  have hh : Q ψ ≤ purity ψ := by
    rw [purity_eq_gowers]
    exact le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ =>
      Finset.sum_nonneg fun _ _ => sq_nonneg _)
  nlinarith only [Q_ge_of_P2 ψ hn, hh, hu, sq_nonneg (P2 ψ-23/200)]

private lemma centered_pair_csEleven {S : Finset F2} (hs : S.card = 11)
    {p : F2 → ℝ} (hp : ∑ z ∈ S, p z = 1)
    {a b x y : F2} (ha : a ∈ S) (hb : b ∈ S) (hab : a ≠ b)
    (hx : x ∈ S) (hy : y ∈ S) (hxy : x ≠ y) :
    (p a+p b+p x+p y-4/11)^2 ≤
      (28/11+2*(mask a b x + mask a b y))*((∑ z ∈ S, p z^2)-1/11) := by
  let d := fun z => mask x y z + mask a b z
  have hm₁ : ∀ f : F2 → ℝ, (∑ z ∈ S, d z * f z) = f x + f y + (f a + f b) := by
    intro f
    simp only [d, add_mul, Finset.sum_add_distrib,
      mask_inner hx hy hxy, mask_inner ha hb hab]
  have hm₂ : (∑ z ∈ S, d z) = 4 := by
    simpa using (show (∑ z ∈ S, d z * (1:ℝ)) = 4 by
      rw [hm₁ (fun _ => 1)]
      norm_num)
  have hd : (∑ z ∈ S, d z ^ 2) = 4 + 2*(mask a b x + mask a b y) := by
    have he : (∑ z ∈ S, d z^2) =
        ∑ z ∈ S, (mask x y z * mask x y z + mask a b z * mask a b z +
          2*(mask x y z * mask a b z)) := by
      refine Finset.sum_congr rfl fun z _ => ?_
      dsimp [d]
      ring
    rw [he, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
      mask_inner hx hy hxy, mask_inner ha hb hab, mask_inner hx hy hxy]
    simp only [mask, true_or, or_true, ↓reduceIte]
    ring
  have h₁ : (∑ z ∈ S, (d z-4/11) * (p z-1/11)) = p a+p b+p x+p y-4/11 := by
    simp only [sub_mul, mul_sub, Finset.sum_sub_distrib, hm₁, ← Finset.sum_mul,
      ← Finset.mul_sum, hp, Finset.sum_const, nsmul_eq_mul, hs]
    push_cast
    ring
  have h₂ : (∑ z ∈ S, (d z-4/11)^2) = 28/11 + 2*(mask a b x + mask a b y) := by
    simp only [sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul,
      ← Finset.mul_sum, hd, hm₂, Finset.sum_const, nsmul_eq_mul, hs]
    push_cast
    ring
  have h₃ : (∑ z ∈ S, (p z-1/11)^2) = (∑ z ∈ S, p z^2)-1/11 := by
    simp only [sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul,
      ← Finset.mul_sum, hp, Finset.sum_const, nsmul_eq_mul, hs]
    push_cast
    ring
  have h := Finset.sum_mul_sq_le_sq_mul_sq S (fun z => d z-4/11) (fun z => p z-1/11)
  rw [h₁, h₂, h₃] at h
  exact h

private noncomputable def capNormalEleven (c : ℝ) : ℝ := 7/484 + 175/264*(c-1/11)
private noncomputable def capLargeEleven (c : ℝ) : ℝ := 19/1210 + 19/22*(c-1/11)

private lemma caps_arithmeticEleven {p q h c : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q)
    (hh : p+q ≤ h) (hc : 1/11 ≤ c)
    (he : (h+p+q-4/11)^2 ≤ 72/11*(c-1/11)) :
    p*q ≤ capLargeEleven c ∧
      ((h+p+q-4/11)^2 ≤ 50/11*(c-1/11) → p*q ≤ capNormalEleven c) := by
  unfold capLargeEleven capNormalEleven
  by_cases ht : p+q ≤ 2/11
  · have hsmall := pow_le_pow_left₀ (add_nonneg hp hq) ht 2
    constructor
    · nlinarith only [hsmall, hc, sq_nonneg (p-q)]
    · intro _
      nlinarith only [hsmall, hc, sq_nonneg (p-q)]
  have ha := pow_le_pow_left₀ (show 0 ≤ 2*(p+q)-4/11 by linarith)
    (show 2*(p+q)-4/11 ≤ h+p+q-4/11 by linarith) 2
  constructor
  · nlinarith only [ha, he, sq_nonneg (p-q), sq_nonneg (p+q-19/55)]
  · intro hv
    nlinarith only [ha, hv, sq_nonneg (p-q), sq_nonneg (p+q-7/22)]

private lemma pair_capsEleven {S : Finset F2} (hs : S.card = 11)
    {p : F2 → ℝ} (hp : ∑ z ∈ S, p z = 1) (hn : ∀ z, 0 ≤ p z)
    {c : ℝ} (hc : (∑ z ∈ S, p z^2) = c) :
    ∃ w : F2, w ≠ 0 ∧ ∀ u : F2, u ≠ 0 → ∀ x ∈ starts S u,
      p (x+u) * p x ≤ if u=w ∨ u= -w then capLargeEleven c else capNormalEleven c := by
  let E := (S ×ˢ S).filter (fun t : F2 × F2 => t.1 ≠ t.2)
  have he : E.Nonempty := by
    obtain ⟨a,ha,b,hb,hab⟩ := Finset.one_lt_card.mp (by omega : 1 < S.card)
    exact ⟨(a,b), Finset.mem_filter.mpr ⟨Finset.mem_product.mpr ⟨ha,hb⟩, hab⟩⟩
  obtain ⟨⟨a,b⟩,ht,hm⟩ := Finset.exists_max_image E (fun t => p t.1 + p t.2) he
  obtain ⟨ht',hab⟩ := Finset.mem_filter.mp ht
  obtain ⟨ha,hb⟩ := Finset.mem_product.mp ht'
  change a ≠ b at hab
  have hcs : (∑ z ∈ S, p z)^2 ≤ (S.card : ℝ)*(∑ z ∈ S, p z^2) :=
    sq_sum_le_card_mul_sum_sq
  rw [hs, hp, hc] at hcs
  have hvar : (1/11 : ℝ) ≤ c := by push_cast at hcs; linarith
  refine ⟨a-b,sub_ne_zero.mpr hab,?_⟩
  intro u hu y hmem
  let x := y+u
  obtain ⟨hy,hx⟩ := Finset.mem_filter.mp hmem
  have hxy : x ≠ y := by
    change y+u ≠ y
    exact fun h => hu (add_left_cancel (h.trans (add_zero y).symm))
  have hmax : p x+p y ≤ p a+p b :=
    hm (x,y) (Finset.mem_filter.mpr ⟨Finset.mem_product.mpr ⟨hx,hy⟩,hxy⟩)
  have h := centered_pair_csEleven hs hp ha hb hab hx hy hxy
  rw [hc] at h
  have hlarge : mask a b x + mask a b y ≤ 2 := by
    unfold mask; split_ifs <;> norm_num
  have hhe : (p a+p b+p x+p y-4/11)^2 ≤ 72/11*(c-1/11) := by
    exact h.trans (mul_le_mul_of_nonneg_right (by linarith) (sub_nonneg.mpr hvar))
  have hc' := caps_arithmeticEleven (hn x) (hn y) hmax hvar hhe
  split_ifs with hsign
  · exact hc'.1
  · have hdiff : x-y ≠ a-b ∧ x-y ≠ b-a := by
      dsimp [x]
      rw [add_sub_cancel_left]
      exact ⟨fun e => hsign (Or.inl e), fun e => hsign (Or.inr (by rw [e]; abel))⟩
    have hnormal : mask a b x + mask a b y ≤ 1 := by
      unfold mask
      split_ifs with h₁ h₂
      · rcases h₁ with hx|hx <;> rcases h₂ with hy|hy
        · exact (hxy (hx.trans hy.symm)).elim
        · exact (hdiff.1 (by rw [hx,hy])).elim
        · exact (hdiff.2 (by rw [hx,hy])).elim
        · exact (hxy (hx.trans hy.symm)).elim
      all_goals norm_num
    apply hc'.2
    exact h.trans (mul_le_mul_of_nonneg_right (by linarith) (sub_nonneg.mpr hvar))

private noncomputable def price (c : ℝ) := (2612 - 22600*c)/10000000
private noncomputable def discount (c : ℝ) := (178 - 1330*c)/1000000

private lemma price_pos {c : ℝ} (hu : c ≤ 57/500) : 0 ≤ price c := by
  unfold price
  linarith

private lemma discount_pos {c : ℝ} (hu : c ≤ 57/500) : 0 ≤ discount c := by
  unfold discount
  linarith

private lemma usual_price (c : ℝ) :
    price c ≤ (2/15)*(average c-capNormalEleven c)^2 := by
  unfold price average capNormalEleven
  nlinarith only [sq_nonneg (c-8488873/79282500)]

private lemma adjusted_prices (c : ℝ) :
    5*price c - discount c ≤ 2*(average c-capLargeEleven c)^2 ∧
    4*price c - discount c ≤ (average c-capLargeEleven c)^2 ∧
    3*price c - discount c ≤ (2/5)*(average c-capLargeEleven c)^2 ∧
    2*price c - discount c ≤ (2/7)*(average c-capLargeEleven c)^2 ∧
    price c - discount c ≤ (2/15)*(average c-capLargeEleven c)^2 := by
  unfold price discount average capLargeEleven
  refine ⟨?_,?_,?_,?_,?_⟩
  · nlinarith only [sq_nonneg (c-441260687/3927068750)]
  · nlinarith only [sq_nonneg (c-217366066/1963534375)]
  · nlinarith only [sq_nonneg (c-16822439/157082750)]
  · nlinarith only [sq_nonneg (c-426454643/3927068750)]
  · nlinarith only [sq_nonneg (c-87298609/785413750)]

private lemma eleven_margin (c : ℝ) :
    (7841/100000 : ℝ) < axis c + 30*price c - 2*discount c := by
  unfold axis price discount
  nlinarith only [sq_nonneg (c-34771/325000)]

/-- Merge independent groups of total weights p,q and maxima i,j. -/
private lemma combine_deficits {p q i j K : ℝ}
    (hi : 0 ≤ i) (hj : 0 ≤ j) (ip : i ≤ p) (jq : j ≤ q)
    (ki : i ≤ K) (kj : j ≤ K) (hk : K ≤ p+q) :
    (p+q-K)^2 ≤ (p-i)^2 + (q-j)^2 + 2*p*q := by
  rcases le_total i j with h|h
  · have he := pow_le_pow_left₀ (sub_nonneg.mpr hk)
      (show p+q-K ≤ p+q-j by linarith) 2
    nlinarith only [he, mul_le_mul_of_nonneg_left h (hi.trans ip), sq_nonneg i]
  · have he := pow_le_pow_left₀ (sub_nonneg.mpr hk)
      (show p+q-K ≤ p+q-i by linarith) 2
    nlinarith only [he, mul_le_mul_of_nonneg_left h (hj.trans jq), sq_nonneg j]

private lemma max_two {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    0 ≤ max a b ∧ max a b ≤ a+b ∧ (a+b-max a b)^2 ≤ a*b := by
  rcases le_total a b with h|h
  · rw [max_eq_right h]
    exact ⟨hb, by linarith, by nlinarith only [mul_le_mul_of_nonneg_left h ha]⟩
  · rw [max_eq_left h]
    exact ⟨ha, by linarith, by nlinarith only [mul_le_mul_of_nonneg_left h hb]⟩

private lemma max_three {a b c : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) :
    0 ≤ max (max a b) c ∧ max (max a b) c ≤ a+b+c := by
  exact ⟨hc.trans (le_max_right _ _), max_le
    (max_le (by linarith) (by linarith)) (by linarith)⟩

private lemma reverse_norm (u v : ℂ) : (‖u‖-‖v‖)^2 ≤ ‖u+v‖^2 := by
  have he := abs_norm_sub_norm_le u (-v)
  rw [sub_neg_eq_add, norm_neg] at he
  exact (sq_abs _).symm.le.trans (pow_le_pow_left₀ (abs_nonneg _) he 2)

private lemma single_product (u v : ℂ) : ‖u * star v‖^2 = ‖u‖^2*‖v‖^2 := by
  rw [norm_mul, norm_star, mul_pow]

private lemma triple_est {a b c : ℂ} :
    let m := max (max (‖a‖^2) (‖b‖^2)) (‖c‖^2)
    (‖a‖^2+‖b‖^2+‖c‖^2-m)^2 ≤
      4*((‖a‖*‖c‖)^2 + ‖b * star a + c * star b‖^2) := by
  intro m
  have ma : ‖a‖^2 ≤ m := (le_max_left _ _).trans (le_max_left _ _)
  have mb : ‖b‖^2 ≤ m := (le_max_right _ _).trans (le_max_left _ _)
  have mc : ‖c‖^2 ≤ m := le_max_right _ _
  have mt : m ≤ ‖a‖^2 + ‖b‖^2 + ‖c‖^2 :=
    (max_three (sq_nonneg _) (sq_nonneg _) (sq_nonneg _)).2
  have h := reverse_norm (b * star a) (c * star b)
  simp only [norm_mul, norm_star] at h
  rcases le_total ‖c‖ ‖a‖ with he|he
  · nlinarith only [h, three_numbers (norm_nonneg a) (norm_nonneg b) (norm_nonneg c)
      he ma mb mt]
  · nlinarith only [h, three_numbers (norm_nonneg c) (norm_nonneg b) (norm_nonneg a)
      he mc mb (show m ≤ ‖c‖^2+‖b‖^2+‖a‖^2 by linarith)]

private lemma triangle_mass (a b c : ℂ) :
    ‖a‖*‖b‖ + ‖b‖*‖c‖ ≤ (5/7)*(‖a‖^2+‖b‖^2+‖c‖^2) := by
  nlinarith only [sq_nonneg (10*‖a‖-7*‖b‖), sq_nonneg (10*‖c‖-7*‖b‖), sq_nonneg ‖b‖]

private lemma triangle_upper (a b c : ℂ) :
    ‖b * star a + c * star b‖ ≤ (5/7)*(‖a‖^2+‖b‖^2+‖c‖^2) := by
  have h := norm_add_le (b * star a) (c * star b)
  simp only [norm_mul, norm_star] at h
  linarith only [h, triangle_mass a b c]

private lemma triangle_lower (a b c : ℂ) :
    2*(‖a‖*‖b‖) ≤ ‖b * star a + c * star b‖ + (5/7)*(‖a‖^2+‖b‖^2+‖c‖^2) := by
  have h := abs_norm_sub_norm_le (b * star a) (-(c * star b))
  simp only [norm_neg, norm_mul, norm_star, sub_neg_eq_add] at h
  linarith only [(abs_le.mp h).2, triangle_mass a b c]

private lemma four_rect {a b c d K H : ℝ}
    (_ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) (_hd : 0 ≤ d)
    (ka : a^2 ≤ K) (kb : b^2 ≤ K) (kc : c^2 ≤ K) (kd : d^2 ≤ K)
    (hk : K ≤ a^2+b^2+c^2+d^2)
    (hH : (a*d)^2+(b*c)^2+(a^2+d^2)*(b^2+c^2)-4*(a*d)*(b*c) ≤ H) :
    (a^2+b^2+c^2+d^2-K)^2 ≤ 6*H := by
  obtain ⟨hi,ip,hi'⟩ := max_two (sq_nonneg a) (sq_nonneg d)
  obtain ⟨hj,jq,hj'⟩ := max_two (sq_nonneg b) (sq_nonneg c)
  have h := combine_deficits hi hj ip jq (max_le ka kd) (max_le kb kc) (by linarith)
  have he := mul_le_mul (show 2*(a*d) ≤ a^2+d^2 by nlinarith only [sq_nonneg (a-d)])
    (show 2*(b*c) ≤ b^2+c^2 by nlinarith only [sq_nonneg (b-c)])
    (by positivity) (by positivity)
  nlinarith only [h, hi', hj', hH, he, sq_nonneg (a*d-b*c), sq_nonneg (a*d), sq_nonneg (b*c)]

private lemma four_triangle {a b c d : ℂ} {K H : ℝ}
    (ka : ‖a‖^2 ≤ K) (kb : ‖b‖^2 ≤ K) (kc : ‖c‖^2 ≤ K) (kd : ‖d‖^2 ≤ K)
    (hk : K ≤ ‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2)
    (hH : (‖a‖*‖c‖)^2 + ‖b * star a + c * star b‖^2 +
      (‖a‖^2+‖b‖^2+‖c‖^2)*‖d‖^2 ≤ H) :
    (‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2-K)^2 ≤ 6*H := by
  obtain ⟨hi,ip⟩ := max_three (sq_nonneg ‖a‖) (sq_nonneg ‖b‖) (sq_nonneg ‖c‖)
  have h := combine_deficits hi (sq_nonneg _) ip le_rfl
    (max_le (max_le ka kb) kc) kd hk
  have he : 0 ≤ (‖a‖^2+‖b‖^2+‖c‖^2)*‖d‖^2 := by positivity
  nlinarith only [h, he, hH, triple_est (a := a) (b := b) (c := c),
    sq_nonneg (‖a‖*‖c‖), sq_nonneg ‖b * star a + c * star b‖]

private lemma five_independent {a b c d e K H R : ℝ}
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) (hd : 0 ≤ d) (he : 0 ≤ e)
    (ka : a ≤ K) (kb : b ≤ K) (kc : c ≤ K) (kd : d ≤ K) (ke : e ≤ K)
    (hk : K ≤ a+b+c+d+e)
    (h₄ : ∀ J : ℝ, a ≤ J → b ≤ J → c ≤ J → d ≤ J → J ≤ a+b+c+d →
      (a+b+c+d-J)^2 ≤ 6*R)
    (hH : R+(a+b+c+d)*e ≤ H) :
    (a+b+c+d+e-K)^2 ≤ 14*H := by
  let i := min K (a+b+c+d)
  have hi : 0 ≤ i := le_min (ha.trans ka) (by linarith)
  have ip : i ≤ a+b+c+d := min_le_right _ _
  have hi' := h₄ i (le_min ka (by linarith)) (le_min kb (by linarith))
    (le_min kc (by linarith)) (le_min kd (by linarith)) ip
  have h := combine_deficits hi he ip le_rfl (min_le_left _ _) ke hk
  nlinarith only [h, hi', hH, mul_nonneg (hi.trans ip) he, sq_nonneg (a+b+c+d-i)]

private lemma five_triangle {a b c d e : ℂ} {K H : ℝ}
    (ka : ‖a‖^2 ≤ K) (kb : ‖b‖^2 ≤ K) (kc : ‖c‖^2 ≤ K)
    (kd : ‖d‖^2 ≤ K) (ke : ‖e‖^2 ≤ K)
    (hk : K ≤ ‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2)
    (hH : (2/7)*((‖a‖*‖c‖)^2 + ‖b * star a + c * star b‖^2) +
      (1/14)*(‖d‖*‖e‖)^2 + (1/7)*(‖a‖^2+‖b‖^2+‖c‖^2)*(‖d‖^2+‖e‖^2) ≤ H) :
    (‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2-K)^2 ≤ 14*H := by
  obtain ⟨hi,ip⟩ := max_three (sq_nonneg ‖a‖) (sq_nonneg ‖b‖) (sq_nonneg ‖c‖)
  obtain ⟨hj,jq,hj'⟩ := max_two (sq_nonneg ‖d‖) (sq_nonneg ‖e‖)
  have h := combine_deficits hi hj ip jq
    (max_le (max_le ka kb) kc) (max_le kd ke) (by linarith)
  nlinarith only [h, hj', hH, triple_est (a := a) (b := b) (c := c)]

private lemma easy_loss {u v x y z H : ℝ}
    (hx : 0 ≤ x) (hy : 0 ≤ y) (hu : 2*y ≤ u) (hv : 2*x ≤ v)
    (hh : y^2 + z^2 + x^2 + u*v - 4*y*x ≤ H) :
    (2/7)*(y^2 + z^2) + (1/14)*x^2 + (1/7)*u*v ≤ H := by
  have h := mul_le_mul hu hv (by linarith) (by linarith)
  nlinarith only [h, hh, sq_nonneg (x-y), sq_nonneg x, sq_nonneg y, sq_nonneg z]

private lemma shared_loss {u v x y z H : ℝ}
    (hh : y^2 + z^2 + x^2 + u*v - (8/5)*z*x - (6/7)*u*v ≤ H) :
    (2/7)*(y^2 + z^2) + (1/14)*x^2 + (1/7)*u*v ≤ H := by
  nlinarith only [hh, sq_nonneg (25*z-28*x), sq_nonneg x, sq_nonneg y]

private lemma shared_loss₁ {u v x y z H : ℝ}
    (hx : 0 ≤ x) (hz : 0 ≤ z) (hu : z ≤ (5/7)*u) (hv : 2*x ≤ v)
    (hh : y^2 + z^2 + x^2 + u*v - 4*z*x ≤ H) :
    (2/7)*(y^2 + z^2) + (1/14)*x^2 + (1/7)*u*v ≤ H := by
  apply shared_loss
  nlinarith only [hh, mul_le_mul hu hv (by linarith) (by linarith)]

private lemma shared_loss₂ {u v x y z p H : ℝ}
    (hx : 0 ≤ x) (hz : 0 ≤ z) (hu : z ≤ (5/7)*u) (hv : 2*x ≤ v)
    (hp : 2*p ≤ z+(5/7)*u)
    (hh : y^2 + z^2 + x^2 + u*v - 4*p*x ≤ H) :
    (2/7)*(y^2 + z^2) + (1/14)*x^2 + (1/7)*u*v ≤ H := by
  apply shared_loss
  nlinarith only [hh, mul_le_mul hu hv (by linarith) (by linarith),
    mul_le_mul_of_nonneg_right hp hx,
    mul_le_mul_of_nonneg_left hv (show 0 ≤ u by linarith)]

private lemma crossing_progressions {u v i j p A B H K : ℝ}
    (pi : p ≤ i) (pj : p ≤ j) (iu : i ≤ u) (jv : j ≤ v)
    (ki : i ≤ K) (kj : j ≤ K) (hk : K ≤ u+v-p)
    (ha : (u-i)^2 ≤ 4*A) (hb : (v-j)^2 ≤ 4*B)
    (hh : A+B+(u-p)*(v-p) ≤ H) :
    (u+v-p-K)^2 ≤ 14*H := by
  let z := min i j - p
  have hz : 0 ≤ z := sub_nonneg.mpr (le_min pi pj)
  have hu : z ≤ u-p := sub_le_sub_right ((min_le_left i j).trans iu) _
  have hv : z ≤ v-p := sub_le_sub_right ((min_le_right i j).trans jv) _
  have hzz := mul_le_mul hu hv hz (hz.trans hu)
  have hs : u+v-p-K ≤ (u-i)+(v-j)+z := by
    dsimp [z]
    rcases le_total i j with h|h
    · rw [min_eq_left h]; linarith
    · rw [min_eq_right h]; linarith
  have h := pow_le_pow_left₀ (sub_nonneg.mpr hk) hs 2
  have he : (u+v-p-K)^2 ≤ 9*H := by
    nlinarith only [ha,hb,hh,hzz,h,sq_nonneg ((u-i)-(v-j)),
      sq_nonneg (u-i-4*z), sq_nonneg (v-j-4*z)]
  nlinarith only [he,sq_nonneg (u+v-p-K)]

private lemma central_arithmetic {u v b x y z H K : ℝ}
    (hu : 0 ≤ u) (hv : 0 ≤ v) (hb : 0 ≤ b)
    (kb : b ≤ K) (hk : K ≤ u+v+b)
    (hz : 2*z ≤ u+v)
    (hx : x^2+y^2 ≤ z^2 + u*v/2)
    (he : (u+v+b-K)^2 ≤ x^2+y^2 + 2*u*v + 2*b*(u+v))
    (hh : z^2+u*v/2+b*(u+v-2*z) ≤ H) :
    (u+v+b-K)^2 ≤ 14*H := by
  rcases le_total (3*z) (u+v) with hl|hl
  · nlinarith only [he,hx,hh,mul_nonneg hu hv,sq_nonneg z,
      mul_le_mul_of_nonneg_left hl hb,mul_nonneg hb (add_nonneg hu hv)]
  · have h := pow_le_pow_left₀ (sub_nonneg.mpr hk)
      (show u+v+b-K ≤ 3*z by linarith) 2
    nlinarith only [h,hh,sq_nonneg z,mul_nonneg hu hv,
      mul_nonneg hb (sub_nonneg.mpr hz)]

private lemma central_rect {a b c d e K H z : ℝ}
    (ka : a ≤ K) (kb : b ≤ K) (kc : c ≤ K) (kd : d ≤ K) (ke : e ≤ K)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) (hd : 0 ≤ d) (he : 0 ≤ e)
    (hk : K ≤ (a+c)+(d+e)+b)
    (hz : 2*z ≤ (a+c)+(d+e))
    (hx : a*c+d*e ≤ z^2 + (a+c)*(d+e)/2)
    (hh : z^2+(a+c)*(d+e)/2+b*((a+c)+(d+e)-2*z) ≤ H) :
    ((a+c)+(d+e)+b-K)^2 ≤ 14*H := by
  obtain ⟨hi,iu,hi'⟩ := max_two ha hc
  obtain ⟨hj,jv,hj'⟩ := max_two hd he
  have hm := max_le (iu.trans (le_add_of_nonneg_right (hj.trans jv)))
    (jv.trans (le_add_of_nonneg_left (hi.trans iu)))
  have h₁ := combine_deficits hi hj iu jv (le_max_left _ _) (le_max_right _ _) hm
  have h₂ := combine_deficits (hi.trans (le_max_left _ _)) hb hm le_rfl
    (max_le (max_le ka kc) (max_le kd ke)) kb hk
  have x := Real.sq_sqrt (mul_nonneg ha hc)
  have y := Real.sq_sqrt (mul_nonneg hd he)
  exact central_arithmetic (add_nonneg ha hc) (add_nonneg hd he) hb kb hk hz
    (x := Real.sqrt (a*c)) (y := Real.sqrt (d*e)) (by rw [x,y]; exact hx)
    (by rw [x,y]; nlinarith only [h₂,h₁,hi',hj']) hh

private lemma cross_sq (z w : ℂ) :
    ‖z+w‖^2 = ‖z‖^2+‖w‖^2+2*(z*star w).re := by
  simp only [Complex.sq_norm]
  exact Complex.normSq_add z w

private lemma pair_cross (a b c d : ℂ) :
    ‖b * star a + c * star d‖^2 =
    ‖b‖^2*‖a‖^2+‖c‖^2*‖d‖^2+2*(b*d*star (a*c)).re := by
  rw [cross_sq, single_product, single_product,
    show b * star a * star (c * star d) = b*d*star (a*c) by
      simp only [star_mul, star_star]; ring]

private lemma cross_bound (z w : ℂ) : -(‖z‖*‖w‖) ≤ (z*star w).re := by
  have h := (abs_le.mp (Complex.abs_re_le_norm (z*star w))).1
  rwa [norm_mul, norm_star] at h

private lemma shared_cross (a b c d e : ℂ) :
    (d*b*star (a*e)).re + (d*c*star (b*e)).re =
      ((b*star a + c*star b)*star (e*star d)).re := by
  rw [← Complex.add_re, show d*b*star (a*e)+d*c*star (b*e) =
    (b*star a + c*star b)*star (e*star d) by simp only [star_mul,star_star]; ring]

private lemma central_cross (a b c d e : ℂ) :
    -(‖b‖^2*‖a*c+d*e‖) ≤
      (b*b*star (a*c)).re + (b*b*star (d*e)).re := by
  have h := cross_bound (b*b) (a*c+d*e)
  rwa [star_add, mul_add, Complex.add_re, norm_mul, ← sq] at h

private lemma raw39 {a b c d : ℂ} {K : ℝ}
    (ka : ‖a‖^2 ≤ K) (kb : ‖b‖^2 ≤ K) (kc : ‖c‖^2 ≤ K) (kd : ‖d‖^2 ≤ K)
    (hk : K ≤ ‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2) :
    (‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2-K)^2 ≤ 6*(‖b * star a + c * star b‖^2 +
      ‖c * star a‖^2 +
      ‖d * star a‖^2 +
      ‖d * star c‖^2 +
      ‖d * star b‖^2) := by
  apply four_triangle ka kb kc kd hk
  simp only [single_product]
  exact le_of_eq (by ring)

private lemma raw99 {a b c d : ℂ} {K : ℝ}
    (ka : ‖a‖^2 ≤ K) (kb : ‖b‖^2 ≤ K) (kc : ‖c‖^2 ≤ K) (kd : ‖d‖^2 ≤ K)
    (hk : K ≤ ‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2) :
    (‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2-K)^2 ≤ 6*(‖b * star a + d * star c‖^2 +
      ‖c * star a + d * star b‖^2 +
      ‖d * star a‖^2 +
      ‖c * star b‖^2) := by
  apply four_rect (norm_nonneg a) (norm_nonneg b) (norm_nonneg c) (norm_nonneg d)
    ka kb kc kd hk
  simp only [single_product]
  have h := reverse_norm (b * star a) (d * star c)
  have i := reverse_norm (c * star a) (d * star b)
  simp only [norm_mul, norm_star] at h i
  nlinarith only [h,i]

private lemma raw2083 {a b c d : ℂ} {K : ℝ}
    (ka : ‖a‖^2 ≤ K) (kb : ‖b‖^2 ≤ K) (kc : ‖c‖^2 ≤ K) (kd : ‖d‖^2 ≤ K)
    (hk : K ≤ ‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2) :
    (‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2-K)^2 ≤ 6*(‖b * star a‖^2 +
      ‖c * star a‖^2 +
      ‖d * star c‖^2 +
      ‖c * star b‖^2 +
      ‖d * star b‖^2 +
      ‖d * star a‖^2) := by
  apply four_rect (norm_nonneg a) (norm_nonneg b) (norm_nonneg c) (norm_nonneg d)
    ka kb kc kd hk
  simp only [single_product]
  have h : 0 ≤ ‖a‖ * ‖d‖ * (‖b‖ * ‖c‖) := by positivity
  nlinarith only [h]

private lemma raw4131 {a b c d : ℂ} {K : ℝ}
    (ka : ‖a‖^2 ≤ K) (kb : ‖b‖^2 ≤ K) (kc : ‖c‖^2 ≤ K) (kd : ‖d‖^2 ≤ K)
    (hk : K ≤ ‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2) :
    (‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2-K)^2 ≤ 6*(‖b * star a‖^2 +
      ‖c * star a‖^2 +
      ‖d * star c‖^2 +
      ‖c * star b‖^2 +
      ‖d * star b‖^2 +
      ‖d * star a‖^2) := by
  apply four_rect (norm_nonneg a) (norm_nonneg b) (norm_nonneg c) (norm_nonneg d)
    ka kb kc kd hk
  simp only [single_product]
  have h : 0 ≤ ‖a‖ * ‖d‖ * (‖b‖ * ‖c‖) := by positivity
  nlinarith only [h]

private lemma raw8291 {a b c d e : ℂ} {K : ℝ}
    (ka : ‖a‖^2 ≤ K) (kb : ‖b‖^2 ≤ K) (kc : ‖c‖^2 ≤ K) (kd : ‖d‖^2 ≤ K) (ke : ‖e‖^2 ≤ K)
    (hk : K ≤ ‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2) :
    (‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2-K)^2 ≤ 14*(‖b * star a + d * star c‖^2 +
      ‖c * star a + d * star b‖^2 +
      ‖d * star a‖^2 +
      ‖e * star d‖^2 +
      ‖e * star c‖^2 +
      ‖c * star b‖^2 +
      ‖e * star b‖^2 +
      ‖e * star a‖^2) := by
  apply five_independent (sq_nonneg _) (sq_nonneg _) (sq_nonneg _)
    (sq_nonneg _) (sq_nonneg _) ka kb kc kd ke hk (fun _ ha hb hc hd h => raw99 ha hb hc hd h)
  simp only [single_product]
  exact le_of_eq (by ring)

private lemma raw131235 {a b c d e : ℂ} {K : ℝ}
    (ka : ‖a‖^2 ≤ K) (kb : ‖b‖^2 ≤ K) (kc : ‖c‖^2 ≤ K) (kd : ‖d‖^2 ≤ K) (ke : ‖e‖^2 ≤ K)
    (hk : K ≤ ‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2) :
    (‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2-K)^2 ≤ 14*(‖b * star a‖^2 +
      ‖d * star c‖^2 +
      ‖c * star a‖^2 +
      ‖d * star b‖^2 +
      ‖d * star a‖^2 +
      ‖c * star b‖^2 +
      ‖e * star d‖^2 +
      ‖e * star c‖^2 +
      ‖a * star e‖^2 +
      ‖b * star e‖^2) := by
  apply five_independent (sq_nonneg _) (sq_nonneg _) (sq_nonneg _)
    (sq_nonneg _) (sq_nonneg _) ka kb kc kd ke hk (fun _ ha hb hc hd h => raw2083 ha hb hc hd h)
  simp only [single_product]
  exact le_of_eq (by ring)

private lemma raw167 {a b c d e : ℂ} {K : ℝ}
    (ka : ‖a‖^2 ≤ K) (kb : ‖b‖^2 ≤ K) (kc : ‖c‖^2 ≤ K) (kd : ‖d‖^2 ≤ K) (ke : ‖e‖^2 ≤ K)
    (hk : K ≤ ‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2) :
    (‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2-K)^2 ≤ 14*(‖b * star a + c * star b‖^2 +
      ‖c * star a + e * star d‖^2 +
      ‖d * star a + e * star c‖^2 +
      ‖e * star b‖^2 +
      ‖e * star a‖^2 +
      ‖d * star c‖^2 +
      ‖d * star b‖^2) := by
  apply five_triangle ka kb kc kd ke hk
  apply easy_loss (by positivity) (by positivity)
    (by nlinarith only [sq_nonneg (‖a‖-‖c‖), sq_nonneg ‖b‖])
    (by nlinarith only [sq_nonneg (‖d‖-‖e‖)])
  simp only [single_product]
  have h := reverse_norm (c * star a) (e * star d)
  have i := reverse_norm (d * star a) (e * star c)
  simp only [norm_mul, norm_star] at h i
  nlinarith only [h,i]

private lemma raw2087 {a b c d e : ℂ} {K : ℝ}
    (ka : ‖a‖^2 ≤ K) (kb : ‖b‖^2 ≤ K) (kc : ‖c‖^2 ≤ K) (kd : ‖d‖^2 ≤ K) (ke : ‖e‖^2 ≤ K)
    (hk : K ≤ ‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2) :
    (‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2-K)^2 ≤ 14*(‖b * star a + c * star b‖^2 +
      ‖c * star a‖^2 +
      ‖d * star a‖^2 +
      ‖e * star d‖^2 +
      ‖d * star c‖^2 +
      ‖d * star b‖^2 +
      ‖e * star b‖^2 +
      ‖e * star a‖^2 +
      ‖e * star c‖^2) := by
  apply five_triangle ka kb kc kd ke hk
  apply easy_loss (by positivity) (by positivity)
    (by nlinarith only [sq_nonneg (‖a‖-‖c‖), sq_nonneg ‖b‖])
    (by nlinarith only [sq_nonneg (‖d‖-‖e‖)])
  simp only [single_product]
  have h : 0 ≤ ‖a‖ * ‖c‖ * (‖d‖ * ‖e‖) := by positivity
  nlinarith only [h]

private lemma raw2097191 {a b c d e : ℂ} {K : ℝ}
    (ka : ‖a‖^2 ≤ K) (kb : ‖b‖^2 ≤ K) (kc : ‖c‖^2 ≤ K) (kd : ‖d‖^2 ≤ K) (ke : ‖e‖^2 ≤ K)
    (hk : K ≤ ‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2) :
    (‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2-K)^2 ≤ 14*(‖b * star a + c * star b‖^2 +
      ‖c * star a‖^2 +
      ‖b * star e + d * star a‖^2 +
      ‖c * star e‖^2 +
      ‖d * star c‖^2 +
      ‖a * star e + d * star b‖^2 +
      ‖d * star e‖^2) := by
  apply five_triangle ka kb kc kd ke hk
  apply shared_loss₂ (by positivity) (norm_nonneg _) (triangle_upper a b c)
    (by nlinarith only [sq_nonneg (‖d‖-‖e‖)]) (triangle_lower a b c)
  have h := reverse_norm (b * star e) (d * star a)
  have i := reverse_norm (a * star e) (d * star b)
  simp only [norm_mul, norm_star] at h i
  simp only [single_product]
  nlinarith only [h,i]

private lemma raw103 {a b c d e : ℂ} {K : ℝ}
    (ka : ‖a‖^2 ≤ K) (kb : ‖b‖^2 ≤ K) (kc : ‖c‖^2 ≤ K) (kd : ‖d‖^2 ≤ K) (ke : ‖e‖^2 ≤ K)
    (hk : K ≤ ‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2) :
    (‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2-K)^2 ≤ 14*(‖b * star a + c * star b + e * star d‖^2 +
      ‖c * star a‖^2 +
      ‖d * star a + e * star b‖^2 +
      ‖e * star a‖^2 +
      ‖d * star c‖^2 +
      ‖d * star b + e * star c‖^2) := by
  apply five_triangle ka kb kc kd ke hk
  apply shared_loss₁ (by positivity) (norm_nonneg _) (triangle_upper a b c)
    (by nlinarith only [sq_nonneg (‖d‖-‖e‖)])
  rw [cross_sq (b*star a+c*star b) (e*star d), pair_cross a d e b, pair_cross b d e c]
  have h := cross_bound (b*star a+c*star b) (e*star d)
  rw [norm_mul e, norm_star] at h
  simp only [single_product]
  nlinarith only [h, shared_cross a b c d e]

private lemma raw1063 {a b c d e : ℂ} {K : ℝ}
    (ka : ‖a‖^2 ≤ K) (kb : ‖b‖^2 ≤ K) (kc : ‖c‖^2 ≤ K) (kd : ‖d‖^2 ≤ K) (ke : ‖e‖^2 ≤ K)
    (hk : K ≤ ‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2) :
    (‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2-K)^2 ≤ 14*(‖b * star a + c * star b‖^2 +
      ‖c * star a‖^2 +
      ‖d * star a + e * star d‖^2 +
      ‖d * star c‖^2 +
      ‖d * star b‖^2 +
      ‖e * star a‖^2 +
      ‖e * star c‖^2 +
      ‖e * star b‖^2) := by
  let i := max (max (‖a‖^2) (‖b‖^2)) (‖c‖^2)
  let j := max (max (‖a‖^2) (‖d‖^2)) (‖e‖^2)
  have hi : ‖a‖^2 ≤ i := (le_max_left _ _).trans (le_max_left _ _)
  have hj : ‖a‖^2 ≤ j := (le_max_left _ _).trans (le_max_left _ _)
  have hu := (max_three (sq_nonneg ‖a‖) (sq_nonneg ‖b‖) (sq_nonneg ‖c‖)).2
  have hv := (max_three (sq_nonneg ‖a‖) (sq_nonneg ‖d‖) (sq_nonneg ‖e‖)).2
  rw [show ‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2 = ‖a‖^2+‖b‖^2+‖c‖^2+(‖a‖^2+‖d‖^2+‖e‖^2)-‖a‖^2 by ring]
  apply crossing_progressions hi hj hu hv (max_le (max_le ka kb) kc)
    (max_le (max_le ka kd) ke) (by linarith) (triple_est (a:=a) (b:=b) (c:=c))
    (triple_est (a:=a) (b:=d) (c:=e))
  simp only [single_product]
  exact le_of_eq (by ring)

private lemma raw16423 {a b c d e : ℂ} {K : ℝ}
    (ka : ‖a‖^2 ≤ K) (kb : ‖b‖^2 ≤ K) (kc : ‖c‖^2 ≤ K) (kd : ‖d‖^2 ≤ K) (ke : ‖e‖^2 ≤ K)
    (hk : K ≤ ‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2) :
    (‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2-K)^2 ≤ 14*(‖b * star a + c * star b‖^2 +
      ‖c * star a‖^2 +
      ‖d * star a‖^2 +
      ‖d * star c‖^2 +
      ‖d * star b + e * star d‖^2 +
      ‖e * star c‖^2 +
      ‖e * star b‖^2 +
      ‖e * star a‖^2) := by
  let i := max (max (‖a‖^2) (‖b‖^2)) (‖c‖^2)
  let j := max (max (‖b‖^2) (‖d‖^2)) (‖e‖^2)
  have hi : ‖b‖^2 ≤ i := (le_max_right _ _).trans (le_max_left _ _)
  have hj : ‖b‖^2 ≤ j := (le_max_left _ _).trans (le_max_left _ _)
  have hu := (max_three (sq_nonneg ‖a‖) (sq_nonneg ‖b‖) (sq_nonneg ‖c‖)).2
  have hv := (max_three (sq_nonneg ‖b‖) (sq_nonneg ‖d‖) (sq_nonneg ‖e‖)).2
  rw [show ‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2 = ‖a‖^2+‖b‖^2+‖c‖^2+(‖b‖^2+‖d‖^2+‖e‖^2)-‖b‖^2 by ring]
  apply crossing_progressions hi hj hu hv (max_le (max_le ka kb) kc)
    (max_le (max_le kb kd) ke) (by linarith) (triple_est (a:=a) (b:=b) (c:=c))
    (triple_est (a:=b) (b:=d) (c:=e))
  simp only [single_product]
  exact le_of_eq (by ring)

private lemma raw4194343 {a b c d e : ℂ} {K : ℝ}
    (ka : ‖a‖^2 ≤ K) (kb : ‖b‖^2 ≤ K) (kc : ‖c‖^2 ≤ K) (kd : ‖d‖^2 ≤ K) (ke : ‖e‖^2 ≤ K)
    (hk : K ≤ ‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2) :
    (‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2-K)^2 ≤ 14*(‖b * star a + c * star b‖^2 +
      ‖c * star a‖^2 +
      ‖c * star e + d * star a‖^2 +
      ‖a * star e + d * star c‖^2 +
      ‖b * star e + d * star b‖^2 +
      ‖d * star e‖^2) := by
  have hxy : 4*(‖a‖*‖c‖)*(‖d‖*‖e‖) ≤ (‖a‖^2+‖c‖^2)*(‖d‖^2+‖e‖^2) := by
    have h := mul_le_mul (show 2*(‖a‖*‖c‖) ≤ ‖a‖^2+‖c‖^2 by nlinarith only [sq_nonneg (‖a‖-‖c‖)])
      (show 2*(‖d‖*‖e‖) ≤ ‖d‖^2+‖e‖^2 by nlinarith only [sq_nonneg (‖d‖-‖e‖)])
      (by positivity) (by positivity)
    nlinarith only [h]
  have ht := cross_bound (a*c) (d*e)
  have hs := cross_sq (a*c) (d*e)
  have hu := norm_add_le (a*c) (d*e)
  simp only [norm_mul] at ht hs hu
  rw [show ‖a‖^2+‖b‖^2+‖c‖^2+‖d‖^2+‖e‖^2 = (‖a‖^2+‖c‖^2)+(‖d‖^2+‖e‖^2)+‖b‖^2 by ring]
  apply central_rect ka kb kc kd ke (sq_nonneg _) (sq_nonneg _) (sq_nonneg _)
    (sq_nonneg _) (sq_nonneg _) (by linarith) (z := ‖a*c+d*e‖)
  · nlinarith only [hu, sq_nonneg (‖a‖-‖c‖), sq_nonneg (‖d‖-‖e‖)]
  · nlinarith only [hxy,ht,hs]
  · rw [pair_cross a b c b, pair_cross e c d a, pair_cross e a d c, pair_cross e b d b]
    simp only [single_product, mul_comm e d, mul_comm c a]
    nlinarith only [hxy,ht,hs,central_cross a b c d e]

/-- A two-coordinate chart for translating short supports to normal form. -/
private abbrev Cell := ZMod 5 × ZMod 5
private def pt (n : ℕ) : Cell := (↑(n%5), ↑(n/5))

private def reps : List Cell := [pt 1, pt 2, pt 5, pt 6, pt 7, pt 8, pt 9,
  pt 10, pt 11, pt 12, pt 13, pt 14]

private lemma reps_nodup : reps.Nodup := by decide

private lemma reps_half : ∀ p ∈ reps, p ≠ 0 ∧ -p ∉ reps := by decide

private def binPairs (Y : List Cell) (u : Cell) : List (Cell × Cell) :=
  (Y ×ˢ Y).filter fun a => a.1 == a.2 + u

private def collect (Y : List Cell) : List (List (Cell × Cell)) :=
  reps.map (binPairs Y)

private noncomputable def listMass (Y : List Cell) (f : Cell → ℂ) : ℝ :=
  (Y.map (fun p => ‖f p‖^2)).sum

private noncomputable def listEnergy (Y : List Cell) (f : Cell → ℂ) : ℝ :=
  ((collect Y).map (fun B => ‖(B.map (fun a => f a.1 * star (f a.2))).sum‖^2)).sum

private def transport (o : F2) (A : Cell →+ F2) (p : Cell) := o+A p

private lemma transport_inj {o : F2} {A : Cell →+ F2} (ha : Function.Injective A) :
    Function.Injective (transport o A) :=
  fun _ _ h => ha (add_left_cancel h)

private lemma chart_ac {g : F2 → ℂ} {o : F2} {A : Cell →+ F2} {Y : List Cell}
    (ha : Function.Injective A) (hn : Y.Nodup)
    (hS : ∀ x, g x ≠ 0 ↔ x ∈ Y.toFinset.image (transport o A)) (u : Cell) :
    ac g (A u) = ((binPairs Y u).map
      (fun a => g (transport o A a.1) * star (g (transport o A a.2)))).sum := by
  have hp : (Y ×ˢ Y).toFinset = Y.toFinset ×ˢ Y.toFinset := by
    ext ⟨x,y⟩; simp [List.mem_product]
  have hi := transport_inj (o:=o) ha
  have hd : (binPairs Y u).Nodup := List.Nodup.filter _ (hn.product hn)
  rw [ac_restrict hS, Finset.sum_image hi.injOn, ← List.sum_toFinset _ hd]
  unfold binPairs
  rw [List.toFinset_filter, hp, Finset.sum_filter, Finset.sum_product, Finset.sum_comm]
  simp only [beq_iff_eq]
  refine Finset.sum_congr rfl fun y _ => ?_
  rw [show transport o A y + A u = transport o A (y+u) by
    simp only [transport, map_add, add_assoc]]
  by_cases hy : y+u ∈ Y.toFinset
  · simp [hy]
  · have he : g (transport o A (y+u)) = 0 := by
      by_contra hh
      obtain ⟨z,hz,heq⟩ := Finset.mem_image.mp ((hS _).mp hh)
      exact hy ((hi heq) ▸ hz)
    simp [hy,he]

private lemma chart_energy {g : F2 → ℂ} {o : F2} {A : Cell →+ F2} {Y : List Cell}
    (ha : Function.Injective A) (hn : Y.Nodup)
    (hS : ∀ x, g x ≠ 0 ↔ x ∈ Y.toFinset.image (transport o A)) :
    2*listEnergy Y (g ∘ transport o A) ≤ spread g := by
  let U := reps.toFinset
  let V := U.image (fun p => -p)
  have hdis : Disjoint U V := by
    rw [Finset.disjoint_left]
    intro x hx hx'
    obtain ⟨p,hp,rfl⟩ := Finset.mem_image.mp hx'
    exact (reps_half p (List.mem_toFinset.mp hp)).2 (List.mem_toFinset.mp hx)
  have sub : (U ∪ V).image A ⊆ Finset.univ.erase 0 := by
    intro x hx
    obtain ⟨p,hp,rfl⟩ := Finset.mem_image.mp hx
    refine Finset.mem_erase.mpr ⟨fun h => ?_, Finset.mem_univ _⟩
    have h₀ := ha (h.trans (map_zero A).symm)
    rcases Finset.mem_union.mp hp with hp|hp
    · exact (reps_half p (List.mem_toFinset.mp hp)).1 h₀
    · obtain ⟨q,hq,rfl⟩ := Finset.mem_image.mp hp
      exact (reps_half q (List.mem_toFinset.mp hq)).1 (neg_eq_zero.mp h₀)
  have h := Finset.sum_le_sum_of_subset_of_nonneg
    (f := fun x => ‖ac g x‖^2) sub (fun _ _ _ => sq_nonneg _)
  rw [Finset.sum_image ha.injOn, Finset.sum_union hdis, Finset.sum_image neg_injective.injOn] at h
  simp only [map_neg, ac_neg, norm_star, U, List.sum_toFinset _ reps_nodup,
    chart_ac ha hn hS] at h
  unfold spread listEnergy collect
  simp only [List.map_map, Function.comp_def]
  linarith only [h]

private def template (Y : List Cell) (d : ℝ) : Prop :=
  ∀ (f : Cell → ℂ) (K : ℝ), (∀ p ∈ Y, ‖f p‖^2 ≤ K) → K ≤ listMass Y f →
    (listMass Y f - K)^2 ≤ d*listEnergy Y f

private lemma via_chart {g : F2 → ℂ} {o : F2} {A : Cell →+ F2} {Y : List Cell}
    {d K : ℝ} (hd : 0 ≤ d) (ha : Function.Injective A) (hn : Y.Nodup)
    (hS : ∀ x, g x ≠ 0 ↔ x ∈ Y.toFinset.image (transport o A))
    (cap : ∀ x ∈ Y.toFinset.image (transport o A), ‖g x‖^2 ≤ K)
    (hk : K ≤ mass g) (hshape : template Y d) :
    2*(mass g-K)^2 ≤ d*spread g := by
  have hm : mass g = listMass Y (g ∘ transport o A) := by
    rw [mass_restrict hS, Finset.sum_image (transport_inj ha).injOn, List.sum_toFinset _ hn]
    rfl
  have h := hshape (g ∘ transport o A) K (fun p hp => cap _
    (Finset.mem_image_of_mem _ (List.mem_toFinset.mpr hp))) (hm ▸ hk)
  rw [hm]
  nlinarith only [h,mul_le_mul_of_nonneg_left (chart_energy ha hn hS) hd]

/-- Normal forms. Entries 0-3 have four points, 4-12 have five points.
The last form, number 13, has four collinear points and is excluded separately. -/
private def patch (k : ℕ) : List Cell :=
  match k with
  | 0 => [pt 0, pt 1, pt 2, pt 5]
  | 1 => [pt 0, pt 1, pt 5, pt 6]
  | 2 => [pt 0, pt 1, pt 5, pt 11]
  | 3 => [pt 0, pt 1, pt 5, pt 12]
  | 4 => [pt 0, pt 1, pt 2, pt 5, pt 6]
  | 5 => [pt 0, pt 1, pt 2, pt 5, pt 7]
  | 6 => [pt 0, pt 1, pt 2, pt 5, pt 10]
  | 7 => [pt 0, pt 1, pt 2, pt 5, pt 11]
  | 8 => [pt 0, pt 1, pt 2, pt 5, pt 14]
  | 9 => [pt 0, pt 1, pt 2, pt 5, pt 21]
  | 10 => [pt 0, pt 1, pt 2, pt 5, pt 22]
  | 11 => [pt 0, pt 1, pt 5, pt 6, pt 13]
  | 12 => [pt 0, pt 1, pt 5, pt 7, pt 17]
  | 13 => [pt 0, pt 1, pt 2, pt 3, pt 5]
  | _ => []

private lemma chart0 : template (patch 0) 6 := by
  intro f K cap hk
  have hbin : collect (patch 0) = [
      [(pt 1, pt 0), (pt 2, pt 1)],
      [(pt 2, pt 0)],
      [(pt 5, pt 0)],
      [],
      [],
      [(pt 5, pt 2)],
      [(pt 5, pt 1)],
      [],
      [],
      [],
      [],
      []] := by decide
  unfold listEnergy
  rw [hbin]
  simp only [listMass, patch, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    norm_zero, zero_pow (by decide : 2 ≠ 0), add_zero, zero_add, ← add_assoc] at hk ⊢
  exact raw39
    (cap (pt 0) (by simp [patch]))
    (cap (pt 1) (by simp [patch]))
    (cap (pt 2) (by simp [patch]))
    (cap (pt 5) (by simp [patch]))
    hk

private lemma chart1 : template (patch 1) 6 := by
  intro f K cap hk
  have hbin : collect (patch 1) = [
      [(pt 1, pt 0), (pt 6, pt 5)],
      [],
      [(pt 5, pt 0), (pt 6, pt 1)],
      [(pt 6, pt 0)],
      [],
      [],
      [(pt 5, pt 1)],
      [],
      [],
      [],
      [],
      []] := by decide
  unfold listEnergy
  rw [hbin]
  simp only [listMass, patch, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    norm_zero, zero_pow (by decide : 2 ≠ 0), add_zero, zero_add, ← add_assoc] at hk ⊢
  exact raw99
    (cap (pt 0) (by simp [patch]))
    (cap (pt 1) (by simp [patch]))
    (cap (pt 5) (by simp [patch]))
    (cap (pt 6) (by simp [patch]))
    hk

private lemma chart2 : template (patch 2) 6 := by
  intro f K cap hk
  have hbin : collect (patch 2) = [
      [(pt 1, pt 0)],
      [],
      [(pt 5, pt 0)],
      [(pt 11, pt 5)],
      [],
      [],
      [(pt 5, pt 1)],
      [(pt 11, pt 1)],
      [(pt 11, pt 0)],
      [],
      [],
      []] := by decide
  unfold listEnergy
  rw [hbin]
  simp only [listMass, patch, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    norm_zero, zero_pow (by decide : 2 ≠ 0), add_zero, zero_add, ← add_assoc] at hk ⊢
  exact raw2083
    (cap (pt 0) (by simp [patch]))
    (cap (pt 1) (by simp [patch]))
    (cap (pt 5) (by simp [patch]))
    (cap (pt 11) (by simp [patch]))
    hk

private lemma chart3 : template (patch 3) 6 := by
  intro f K cap hk
  have hbin : collect (patch 3) = [
      [(pt 1, pt 0)],
      [],
      [(pt 5, pt 0)],
      [],
      [(pt 12, pt 5)],
      [],
      [(pt 5, pt 1)],
      [],
      [(pt 12, pt 1)],
      [(pt 12, pt 0)],
      [],
      []] := by decide
  unfold listEnergy
  rw [hbin]
  simp only [listMass, patch, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    norm_zero, zero_pow (by decide : 2 ≠ 0), add_zero, zero_add, ← add_assoc] at hk ⊢
  exact raw4131
    (cap (pt 0) (by simp [patch]))
    (cap (pt 1) (by simp [patch]))
    (cap (pt 5) (by simp [patch]))
    (cap (pt 12) (by simp [patch]))
    hk

private lemma chart4 : template (patch 4) 14 := by
  intro f K cap hk
  have hbin : collect (patch 4) = [
      [(pt 1, pt 0), (pt 2, pt 1), (pt 6, pt 5)],
      [(pt 2, pt 0)],
      [(pt 5, pt 0), (pt 6, pt 1)],
      [(pt 6, pt 0)],
      [],
      [(pt 5, pt 2)],
      [(pt 5, pt 1), (pt 6, pt 2)],
      [],
      [],
      [],
      [],
      []] := by decide
  unfold listEnergy
  rw [hbin]
  simp only [listMass, patch, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    norm_zero, zero_pow (by decide : 2 ≠ 0), add_zero, zero_add, ← add_assoc] at hk ⊢
  exact raw103
    (cap (pt 0) (by simp [patch]))
    (cap (pt 1) (by simp [patch]))
    (cap (pt 2) (by simp [patch]))
    (cap (pt 5) (by simp [patch]))
    (cap (pt 6) (by simp [patch]))
    hk

private lemma chart5 : template (patch 5) 14 := by
  intro f K cap hk
  have hbin : collect (patch 5) = [
      [(pt 1, pt 0), (pt 2, pt 1)],
      [(pt 2, pt 0), (pt 7, pt 5)],
      [(pt 5, pt 0), (pt 7, pt 2)],
      [(pt 7, pt 1)],
      [(pt 7, pt 0)],
      [(pt 5, pt 2)],
      [(pt 5, pt 1)],
      [],
      [],
      [],
      [],
      []] := by decide
  unfold listEnergy
  rw [hbin]
  simp only [listMass, patch, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    norm_zero, zero_pow (by decide : 2 ≠ 0), add_zero, ← add_assoc] at hk ⊢
  exact raw167
    (cap (pt 0) (by simp [patch]))
    (cap (pt 1) (by simp [patch]))
    (cap (pt 2) (by simp [patch]))
    (cap (pt 5) (by simp [patch]))
    (cap (pt 7) (by simp [patch]))
    hk

private lemma chart6 : template (patch 6) 14 := by
  intro f K cap hk
  have hbin : collect (patch 6) = [
      [(pt 1, pt 0), (pt 2, pt 1)],
      [(pt 2, pt 0)],
      [(pt 5, pt 0), (pt 10, pt 5)],
      [],
      [],
      [(pt 5, pt 2)],
      [(pt 5, pt 1)],
      [(pt 10, pt 0)],
      [],
      [],
      [(pt 10, pt 2)],
      [(pt 10, pt 1)]] := by decide
  unfold listEnergy
  rw [hbin]
  simp only [listMass, patch, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    norm_zero, zero_pow (by decide : 2 ≠ 0), add_zero, zero_add, ← add_assoc] at hk ⊢
  exact raw1063
    (cap (pt 0) (by simp [patch]))
    (cap (pt 1) (by simp [patch]))
    (cap (pt 2) (by simp [patch]))
    (cap (pt 5) (by simp [patch]))
    (cap (pt 10) (by simp [patch]))
    hk

private lemma chart7 : template (patch 7) 14 := by
  intro f K cap hk
  have hbin : collect (patch 7) = [
      [(pt 1, pt 0), (pt 2, pt 1)],
      [(pt 2, pt 0)],
      [(pt 5, pt 0)],
      [(pt 11, pt 5)],
      [],
      [(pt 5, pt 2)],
      [(pt 5, pt 1)],
      [(pt 11, pt 1)],
      [(pt 11, pt 0)],
      [],
      [],
      [(pt 11, pt 2)]] := by decide
  unfold listEnergy
  rw [hbin]
  simp only [listMass, patch, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    norm_zero, zero_pow (by decide : 2 ≠ 0), add_zero, zero_add, ← add_assoc] at hk ⊢
  exact raw2087
    (cap (pt 0) (by simp [patch]))
    (cap (pt 1) (by simp [patch]))
    (cap (pt 2) (by simp [patch]))
    (cap (pt 5) (by simp [patch]))
    (cap (pt 11) (by simp [patch]))
    hk

private lemma chart8 : template (patch 8) 14 := by
  intro f K cap hk
  have hbin : collect (patch 8) = [
      [(pt 1, pt 0), (pt 2, pt 1)],
      [(pt 2, pt 0)],
      [(pt 5, pt 0)],
      [],
      [],
      [(pt 5, pt 2)],
      [(pt 5, pt 1), (pt 14, pt 5)],
      [],
      [],
      [(pt 14, pt 2)],
      [(pt 14, pt 1)],
      [(pt 14, pt 0)]] := by decide
  unfold listEnergy
  rw [hbin]
  simp only [listMass, patch, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    norm_zero, zero_pow (by decide : 2 ≠ 0), add_zero, zero_add, ← add_assoc] at hk ⊢
  exact raw16423
    (cap (pt 0) (by simp [patch]))
    (cap (pt 1) (by simp [patch]))
    (cap (pt 2) (by simp [patch]))
    (cap (pt 5) (by simp [patch]))
    (cap (pt 14) (by simp [patch]))
    hk

private lemma chart9 : template (patch 9) 14 := by
  intro f K cap hk
  have hbin : collect (patch 9) = [
      [(pt 1, pt 0), (pt 2, pt 1)],
      [(pt 2, pt 0)],
      [(pt 1, pt 21), (pt 5, pt 0)],
      [(pt 2, pt 21)],
      [],
      [(pt 5, pt 2)],
      [(pt 0, pt 21), (pt 5, pt 1)],
      [],
      [],
      [],
      [],
      [(pt 5, pt 21)]] := by decide
  unfold listEnergy
  rw [hbin]
  simp only [listMass, patch, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    norm_zero, zero_pow (by decide : 2 ≠ 0), add_zero, zero_add, ← add_assoc] at hk ⊢
  exact raw2097191
    (cap (pt 0) (by simp [patch]))
    (cap (pt 1) (by simp [patch]))
    (cap (pt 2) (by simp [patch]))
    (cap (pt 5) (by simp [patch]))
    (cap (pt 21) (by simp [patch]))
    hk

private lemma chart10 : template (patch 10) 14 := by
  intro f K cap hk
  have hbin : collect (patch 10) = [
      [(pt 1, pt 0), (pt 2, pt 1)],
      [(pt 2, pt 0)],
      [(pt 2, pt 22), (pt 5, pt 0)],
      [],
      [],
      [(pt 0, pt 22), (pt 5, pt 2)],
      [(pt 1, pt 22), (pt 5, pt 1)],
      [],
      [],
      [],
      [(pt 5, pt 22)],
      []] := by decide
  unfold listEnergy
  rw [hbin]
  simp only [listMass, patch, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    norm_zero, zero_pow (by decide : 2 ≠ 0), add_zero, zero_add, ← add_assoc] at hk ⊢
  exact raw4194343
    (cap (pt 0) (by simp [patch]))
    (cap (pt 1) (by simp [patch]))
    (cap (pt 2) (by simp [patch]))
    (cap (pt 5) (by simp [patch]))
    (cap (pt 22) (by simp [patch]))
    hk

private lemma chart11 : template (patch 11) 14 := by
  intro f K cap hk
  have hbin : collect (patch 11) = [
      [(pt 1, pt 0), (pt 6, pt 5)],
      [],
      [(pt 5, pt 0), (pt 6, pt 1)],
      [(pt 6, pt 0)],
      [(pt 13, pt 6)],
      [(pt 13, pt 5)],
      [(pt 5, pt 1)],
      [],
      [],
      [(pt 13, pt 1)],
      [(pt 13, pt 0)],
      []] := by decide
  unfold listEnergy
  rw [hbin]
  simp only [listMass, patch, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    norm_zero, zero_pow (by decide : 2 ≠ 0), add_zero, zero_add, ← add_assoc] at hk ⊢
  exact raw8291
    (cap (pt 0) (by simp [patch]))
    (cap (pt 1) (by simp [patch]))
    (cap (pt 5) (by simp [patch]))
    (cap (pt 6) (by simp [patch]))
    (cap (pt 13) (by simp [patch]))
    hk

private lemma chart12 : template (patch 12) 14 := by
  intro f K cap hk
  have hbin : collect (patch 12) = [
      [(pt 1, pt 0)],
      [(pt 7, pt 5)],
      [(pt 5, pt 0)],
      [(pt 7, pt 1)],
      [(pt 7, pt 0)],
      [],
      [(pt 5, pt 1)],
      [(pt 17, pt 7)],
      [],
      [(pt 17, pt 5)],
      [(pt 0, pt 17)],
      [(pt 1, pt 17)]] := by decide
  unfold listEnergy
  rw [hbin]
  simp only [listMass, patch, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    norm_zero, zero_pow (by decide : 2 ≠ 0), add_zero, zero_add, ← add_assoc] at hk ⊢
  exact raw131235
    (cap (pt 0) (by simp [patch]))
    (cap (pt 1) (by simp [patch]))
    (cap (pt 5) (by simp [patch]))
    (cap (pt 7) (by simp [patch]))
    (cap (pt 17) (by simp [patch]))
    hk

private lemma verified_patch {k : ℕ} (hk : k < 13) : (patch k).Nodup ∧
    template (patch k) (if k < 4 then 6 else 14) := by
  interval_cases k
  · exact ⟨by decide,chart0⟩
  · exact ⟨by decide,chart1⟩
  · exact ⟨by decide,chart2⟩
  · exact ⟨by decide,chart3⟩
  · exact ⟨by decide,chart4⟩
  · exact ⟨by decide,chart5⟩
  · exact ⟨by decide,chart6⟩
  · exact ⟨by decide,chart7⟩
  · exact ⟨by decide,chart8⟩
  · exact ⟨by decide,chart9⟩
  · exact ⟨by decide,chart10⟩
  · exact ⟨by decide,chart11⟩
  · exact ⟨by decide,chart12⟩

local instance factFive : Fact (Nat.Prime 5) := ⟨by decide⟩

private def spanMap {E : Type} [AddCommGroup E] [Module (ZMod 5) E] (x y : E) :
    Cell →+ E where
  toFun p := p.1 • x + p.2 • y
  map_zero' := by simp
  map_add' := by
    intro p q
    simp only [Prod.fst_add, Prod.snd_add, add_smul]
    abel

private def detC (x y : Cell) : ZMod 5 := x.1*y.2-x.2*y.1

private lemma span_cell_inj {x y : Cell} (h : detC x y ≠ 0) :
    Function.Injective (spanMap x y) := by
  intro p q he
  have h₁ := congrArg Prod.fst he
  have h₂ := congrArg Prod.snd he
  change p.1*x.1+p.2*y.1 = q.1*x.1+q.2*y.1 at h₁
  change p.1*x.2+p.2*y.2 = q.1*x.2+q.2*y.2 at h₂
  apply Prod.ext
  · apply mul_left_cancel₀ h
    unfold detC
    linear_combination y.2*h₁ - y.1*h₂
  · apply mul_left_cancel₀ h
    unfold detC
    linear_combination x.1*h₂ - x.2*h₁

/-- The determinant with a nonzero direction labels its five parallel rows. -/
private def side (v x : F2) : ZMod 5 := v 0*x 1-v 1*x 0

private lemma side_zero (v : F2) : side v 0 = 0 := by simp [side]

private lemma side_self (v : F2) : side v v = 0 := by unfold side; ring

private lemma side_add (v x y : F2) : side v (x+y) = side v x + side v y := by
  simp only [side,Pi.add_apply]
  ring

private lemma side_sub (v x y : F2) : side v (x-y) = side v x - side v y := by
  simp only [side,Pi.sub_apply]
  ring

private lemma side_swap (v x : F2) : side v x = -side x v := by
  unfold side
  ring

private lemma side_smul (v x : F2) (c : ZMod 5) :
    side v (c • x) = c * side v x := by
  simp only [side,Pi.smul_apply,smul_eq_mul]
  ring

private lemma span_inj {x y : F2} (h : side x y ≠ 0) :
    Function.Injective (spanMap x y) := by
  intro p q he
  change p.1 • x + p.2 • y = q.1 • x + q.2 • y at he
  have h₁ := congrArg (side y) he
  have h₂ := congrArg (side x) he
  simp only [side_add,side_smul,side_self,mul_zero,add_zero,zero_add] at h₁ h₂
  exact Prod.ext (mul_right_cancel₀ (by rw [side_swap]; exact neg_ne_zero.mpr h) h₁)
    (mul_right_cancel₀ h h₂)

private lemma span_onto {x y : F2} (h : side x y ≠ 0) :
    Function.Surjective (spanMap x y) :=
  ((Fintype.bijective_iff_injective_and_card _).mpr
    ⟨span_inj h, by simp [F2,Cell]⟩).2

private def fiber (v : F2) (a : ZMod 5) : Finset F2 :=
  Finset.univ.filter (fun x => side v x = a)

private def row (S : Finset F2) (v : F2) (a : ZMod 5) : Finset F2 :=
  S ∩ fiber v a

private lemma mem_fiber {v x : F2} {a : ZMod 5} :
    x ∈ fiber v a ↔ side v x = a := by simp [fiber]

private lemma mem_row {S : Finset F2} {v x : F2} {a : ZMod 5} :
    x ∈ row S v a ↔ x ∈ S ∧ side v x = a := by simp [row,mem_fiber]

private def thin (S : Finset F2) : Prop :=
  ∀ v : F2, v ≠ 0 → ∀ a, (row S v a).card ≤ 3

private lemma transport_add (o : F2) (A : Cell →+ F2) (x y : Cell) :
    transport o A (x+y) = transport o A x + A y := by
  simp only [transport, map_add, add_assoc]

private lemma bad_form {S : Finset F2} (hs : thin S) {o : F2}
    {A : Cell →+ F2} (ha : Function.Injective A)
    (hp : ∀ p ∈ patch 13, transport o A p ∈ S) : False := by
  let V : Finset Cell := {pt 0,pt 1,pt 2,pt 3}
  let v := A (pt 1)
  have hv : v ≠ 0 := fun h => (by decide : pt 1 ≠ 0) (ha (h.trans (map_zero A).symm))
  have he₁ : pt 2 = pt 1+pt 1 := by decide
  have he₂ : pt 3 = pt 2+pt 1 := by decide
  have hsub : V.image (transport o A) ⊆ row S v (side v o) := by
    intro x hx
    obtain ⟨p,hp',rfl⟩ := Finset.mem_image.mp hx
    apply mem_row.mpr
    refine ⟨hp p ?_, ?_⟩
    · simp only [V, Finset.mem_insert,Finset.mem_singleton] at hp'
      simp only [patch,List.mem_cons,List.not_mem_nil,or_false]
      tauto
    · have ht : side v (A (pt 1)) = 0 := side_self _
      simp only [V,Finset.mem_insert,Finset.mem_singleton] at hp'
      rcases hp' with rfl|rfl|rfl|rfl <;>
        simp only [transport,he₂,he₁,show pt 0 = 0 by decide,map_zero,map_add,
          side_add,ht,add_zero]
  have hc := (Finset.card_le_card hsub).trans (hs v hv _)
  rw [Finset.card_image_of_injective _ (transport_inj ha), show V.card = 4 by decide] at hc
  omega

/-- A chart certificate records the shape and the images of 0,e₁,e₂.
Each finite lookup is checked by reduction of the indicated proposition. -/
private abbrev Key := ℕ × ℕ × ℕ × ℕ
private def keyO (g : Key) := pt g.2.1
private def keyX (g : Key) := pt g.2.2.1 - keyO g
private def keyY (g : Key) := pt g.2.2.2 - keyO g
private def keyA (g : Key) := spanMap (keyX g) (keyY g)
private def keyPoint (g : Key) (p : Cell) := keyO g + keyA g p
private def baseTriangle : List Cell := [pt 0,pt 1,pt 5]

private abbrev validKey (Y : List Cell) (lo hi : ℕ) (g : Key) : Prop :=
  lo ≤ g.1 ∧ g.1 ≤ hi ∧ detC (keyX g) (keyY g) ≠ 0 ∧
  ∀ p ∈ patch g.1, keyPoint g p ∈ Y

private def keys4 : List Key :=
  [(0,0,0,0), (0,0,0,0), (0,0,1,5), (0,0,3,5), (0,1,0,5),
   (0,0,0,0), (1,0,1,5), (2,0,5,1), (2,0,8,1), (1,0,1,9),
   (0,0,5,1), (2,0,1,5), (3,0,1,5), (2,0,5,13), (0,1,5,0),
   (0,0,15,1), (2,0,16,5), (2,0,1,17), (0,1,18,0), (3,0,1,19),
   (0,5,0,1), (1,0,5,21), (0,5,1,0), (3,0,5,23), (3,1,5,24)]

private def choose4 (r : Fin 25) := keys4.getD r.val (0,0,0,0)

set_option maxHeartbeats 2000000 in
private lemma all_keys4 : ∀ r : Fin 25, pt r.val ∉ baseTriangle →
    validKey (pt r.val :: baseTriangle) 0 3 (choose4 r) := by decide

private def keys5 : List (List Key) := [
  [],
  [],
  [(13,0,1,5), (13,0,2,5), (0,0,0,0), (4,0,1,5), (5,0,1,5), (5,0,1,8),
   (4,0,1,9), (6,0,1,5), (7,0,1,5), (7,2,1,5), (6,2,1,5), (8,0,1,5),
   (6,0,1,15), (6,2,1,16), (7,0,1,17), (8,0,1,18), (7,2,1,19), (8,5,0,1),
   (9,0,1,5), (10,0,1,5), (9,2,1,5), (8,5,2,1)],
  [(13,0,3,5), (0,0,0,0), (5,0,3,5), (4,0,3,7), (4,0,3,5), (5,0,3,9),
   (6,0,5,3), (7,1,3,5), (8,0,3,5), (7,0,3,5), (6,1,5,3), (6,0,3,15),
   (7,0,3,16), (7,1,3,17), (6,1,3,18), (8,0,3,19), (8,5,0,3), (10,0,3,5),
   (8,5,1,3), (9,0,3,5), (9,1,3,5)],
  [(0,0,0,0), (4,1,0,6), (5,1,0,7), (5,1,0,5), (4,1,0,5), (8,1,0,5),
   (6,4,0,5), (7,4,0,5), (7,1,0,5), (6,1,0,5), (8,1,0,15), (7,1,0,16),
   (6,4,0,17), (6,1,0,18), (7,4,0,19), (10,1,0,5), (9,1,0,5), (8,5,1,0),
   (8,5,4,0), (9,4,0,5)],
  [],
  [(4,5,6,0), (5,5,8,0), (4,6,5,1), (4,0,5,1), (4,1,6,0), (9,0,6,1),
   (11,0,1,5), (9,1,5,0), (5,0,15,1), (5,1,16,0), (11,0,5,1), (10,0,18,1),
   (11,1,6,0), (4,5,0,6), (4,6,1,5), (9,5,1,0), (11,5,6,0), (9,6,0,1)],
  [(5,7,5,0), (5,5,7,1), (7,0,5,1), (11,1,5,7), (11,0,7,5), (7,1,7,0),
   (6,14,5,7), (7,5,15,1), (7,0,16,5), (12,0,1,5), (7,1,18,7), (7,7,19,0),
   (6,20,0,1), (11,0,5,21), (7,5,1,7), (7,7,0,5), (11,1,7,24)],
  [(4,5,9,1), (6,10,5,8), (7,0,8,1), (11,1,8,5), (11,0,5,8), (7,1,5,0),
   (7,0,15,8), (12,0,1,8), (7,1,17,5), (7,5,18,0), (7,8,19,1), (7,5,0,8),
   (11,1,5,21), (6,22,0,1), (11,0,8,23), (7,8,1,5)],
  [(9,0,5,1), (11,0,1,9), (9,1,9,0), (4,0,9,1), (4,1,5,0), (10,0,15,1),
   (11,1,5,0), (5,0,17,1), (5,1,18,0), (11,0,9,1), (9,5,0,1), (4,9,0,5),
   (4,5,1,9), (9,9,1,0), (11,5,9,1)],
  [(5,0,5,1), (7,10,5,1), (7,0,5,13), (10,0,5,1), (13,0,5,1), (5,0,5,16),
   (6,10,1,5), (8,0,5,18), (9,10,5,1), (13,0,10,1), (4,0,5,21), (8,0,5,1),
   (7,10,5,23), (8,1,10,5)],
  [(11,0,11,1), (12,0,1,11), (7,1,5,11), (4,0,15,11), (5,11,1,0), (7,5,11,0),
   (7,5,18,11), (7,11,0,1), (5,5,0,11), (5,1,11,5), (6,22,1,11), (7,11,23,0),
   (11,5,11,24)],
  [(11,1,13,0), (7,14,5,0), (8,0,15,1), (11,5,16,1), (11,5,17,0), (8,1,18,0),
   (9,19,12,0), (7,20,0,1), (9,5,21,0), (7,22,1,0), (9,23,12,0), (9,24,12,1)],
  [(5,1,5,0), (7,5,15,13), (7,5,13,1), (5,13,0,1), (4,1,18,13), (7,13,1,0),
   (6,20,0,13), (5,0,13,5), (5,5,1,13), (11,5,13,23), (7,13,24,1)],
  [(8,1,5,15), (6,14,0,5), (5,1,5,17), (13,1,5,0), (9,14,5,0), (8,1,5,0),
   (4,1,5,21), (13,1,14,0), (8,0,14,5), (7,14,5,24)],
  [(4,0,15,1), (7,0,15,1), (6,5,15,18), (9,0,15,1), (13,0,15,1), (5,0,15,21),
   (6,5,1,15), (8,0,15,23), (9,5,15,1)],
  [(11,0,1,16), (7,1,18,0), (11,0,16,19), (5,5,0,1), (4,1,21,5), (7,5,1,0),
   (7,16,23,5), (7,16,5,1)],
  [(4,1,18,0), (11,1,17,19), (7,5,0,1), (4,0,21,5), (5,5,1,0), (7,17,5,0),
   (7,17,24,5)],
  [(9,1,18,0), (6,5,0,18), (5,1,18,21), (13,1,18,0), (9,5,18,0), (8,1,18,24)],
  [(8,1,20,0), (9,21,5,0), (8,0,22,1), (11,19,23,1), (11,19,24,0)],
  [(4,5,0,1), (6,5,0,1), (7,20,0,23), (9,20,0,1)],
  [(4,5,1,0), (11,0,21,5), (11,1,21,5)],
  [(9,22,1,0), (7,22,1,24)],
  [(11,23,24,0)],
  []]

private def choose5 (r s : Fin 25) :=
  (keys5.getD r.val []).getD (s.val-r.val-1) (0,0,0,0)

private abbrev rowCheck (r : Fin 25) : Prop :=
  ∀ s : Fin 25, r.val < s.val → pt r.val ∉ baseTriangle → pt s.val ∉ baseTriangle →
    validKey (pt r.val :: pt s.val :: baseTriangle) 4 13 (choose5 r s)

set_option maxHeartbeats 2000000 in
private lemma check_row_0 : rowCheck 0 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_1 : rowCheck 1 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_2 : rowCheck 2 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_3 : rowCheck 3 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_4 : rowCheck 4 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_5 : rowCheck 5 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_6 : rowCheck 6 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_7 : rowCheck 7 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_8 : rowCheck 8 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_9 : rowCheck 9 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_10 : rowCheck 10 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_11 : rowCheck 11 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_12 : rowCheck 12 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_13 : rowCheck 13 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_14 : rowCheck 14 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_15 : rowCheck 15 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_16 : rowCheck 16 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_17 : rowCheck 17 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_18 : rowCheck 18 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_19 : rowCheck 19 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_20 : rowCheck 20 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_21 : rowCheck 21 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_22 : rowCheck 22 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_23 : rowCheck 23 := by decide
set_option maxHeartbeats 2000000 in
private lemma check_row_24 : rowCheck 24 := by decide

private lemma all_keys5 (r : Fin 25) : rowCheck r := by
  fin_cases r
  · exact check_row_0
  · exact check_row_1
  · exact check_row_2
  · exact check_row_3
  · exact check_row_4
  · exact check_row_5
  · exact check_row_6
  · exact check_row_7
  · exact check_row_8
  · exact check_row_9
  · exact check_row_10
  · exact check_row_11
  · exact check_row_12
  · exact check_row_13
  · exact check_row_14
  · exact check_row_15
  · exact check_row_16
  · exact check_row_17
  · exact check_row_18
  · exact check_row_19
  · exact check_row_20
  · exact check_row_21
  · exact check_row_22
  · exact check_row_23
  · exact check_row_24

private lemma pt_exists (p : Cell) : ∃ i : Fin 25, p = pt i.val := by
  have h : ∀ x y : ZMod 5, ∃ i : Fin 25, (x,y) = pt i.val := by decide
  exact h p.1 p.2

private lemma first_triangle {S : Finset F2} (hs : thin S) (hc : 4 ≤ S.card) :
    ∃ o : F2, ∃ A : Cell →+ F2, Function.Injective A ∧
      ∀ p ∈ baseTriangle, transport o A p ∈ S := by
  obtain ⟨o,ho,x,hx,hox⟩ := Finset.one_lt_card.mp (show 1 < S.card by omega)
  let v := x-o
  have hv : v ≠ 0 := sub_ne_zero.mpr hox.symm
  obtain ⟨y,hy,hy'⟩ := Finset.exists_mem_notMem_of_card_lt_card
    ((hs v hv (side v o)).trans_lt (show 3 < S.card by omega))
  have hdet : side v (y-o) ≠ 0 := by
    rw [side_sub]
    exact sub_ne_zero.mpr fun h => hy' (mem_row.mpr ⟨hy,h⟩)
  refine ⟨o,spanMap v (y-o),span_inj hdet,?_⟩
  intro p hp
  simp only [baseTriangle,List.mem_cons,List.not_mem_nil,or_false] at hp
  rcases hp with rfl|rfl|rfl
  · simpa only [transport,show pt 0 = 0 by decide,map_zero,add_zero]
  · rw [show pt 1 = ((1,0) : Cell) by decide]
    change o + ((1 : ZMod 5) • v + (0 : ZMod 5) • (y-o)) ∈ S
    simpa [v,add_sub_cancel] using hx
  · rw [show pt 5 = ((0,1) : Cell) by decide]
    change o + ((0 : ZMod 5) • v + (1 : ZMod 5) • (y-o)) ∈ S
    simpa [add_sub_cancel] using hy

private lemma new_label {S : Finset F2} {Y : List Cell} (o : F2)
    {A : Cell →+ F2} (ha : Function.Injective A) (hc : Y.length < S.card) :
    ∃ r : Fin 25, pt r.val ∉ Y ∧ transport o A (pt r.val) ∈ S := by
  have hb : Function.Bijective (transport o A) :=
    (Fintype.bijective_iff_injective_and_card _).mpr
      ⟨transport_inj ha,by simp [F2,Cell]⟩
  have hr : (Y.toFinset.image (transport o A)).card < S.card :=
    (Finset.card_image_le.trans (List.toFinset_card_le Y)).trans_lt hc
  obtain ⟨x,hx,hx'⟩ := Finset.exists_mem_notMem_of_card_lt_card hr
  obtain ⟨p,rfl⟩ := hb.2 x
  obtain ⟨r,rfl⟩ := pt_exists p
  exact ⟨r,fun h => hx' (Finset.mem_image_of_mem _ (List.mem_toFinset.mpr h)),hx⟩

private lemma find_key {S : Finset F2} (hc : S.card = 4 ∨ S.card = 5)
    {o : F2} {A : Cell →+ F2} (ha : Function.Injective A)
    (hb : ∀ p ∈ baseTriangle, transport o A p ∈ S) :
    ∃ g : Key, g.1 ≤ 13 ∧ (g.1 < 4 ↔ S.card = 4) ∧ detC (keyX g) (keyY g) ≠ 0 ∧
      ∀ p ∈ patch g.1, transport o A (keyPoint g p) ∈ S := by
  obtain ⟨r,hr,htr⟩ := new_label (S:=S) (Y:=baseTriangle) o ha (by
    rw [show baseTriangle.length = 3 by rfl]; omega)
  rcases hc with hc|hc
  · obtain ⟨_,hu,hd,hg⟩ := all_keys4 r hr
    refine ⟨choose4 r,by omega,by omega,hd,?_⟩
    intro p hp
    rcases List.mem_cons.mp (hg p hp) with he|he
    · rwa [he]
    · exact hb _ he
  obtain ⟨s,hs,hts⟩ := new_label (S:=S) (Y:=pt r.val::baseTriangle) o ha (by
    rw [List.length_cons, show baseTriangle.length = 3 by rfl]; omega)
  have hs' : pt s.val ∉ baseTriangle := fun h => hs (List.mem_cons_of_mem _ h)
  have hne : r.val ≠ s.val :=
    fun h => hs (List.mem_cons.mpr (Or.inl (congrArg pt h.symm)))
  have hex : ∃ g : Key, 4 ≤ g.1 ∧ g.1 ≤ 13 ∧ detC (keyX g) (keyY g) ≠ 0 ∧
      ∀ p ∈ patch g.1, keyPoint g p ∈ pt r.val :: pt s.val :: baseTriangle := by
    rcases lt_or_gt_of_ne hne with h|h
    · exact ⟨choose5 r s,all_keys5 r s h hr hs'⟩
    · obtain ⟨hl,hu,hd,hg⟩ := all_keys5 s r h hs' hr
      refine ⟨choose5 s r,hl,hu,hd,?_⟩
      intro p hp
      simpa only [List.mem_cons,or_left_comm] using hg p hp
  obtain ⟨g,hl,hu,hd,hg⟩ := hex
  refine ⟨g,hu,by omega,hd,?_⟩
  intro p hp
  have hh := hg p hp
  simp only [List.mem_cons] at hh
  rcases hh with he|he|he
  · rwa [he]
  · rwa [he]
  · exact hb _ he

private lemma chart_support {S : Finset F2} (hs : thin S) (hc : S.card = 4 ∨ S.card = 5) :
    ∃ k : ℕ, ∃ o : F2, ∃ A : Cell →+ F2, k < 13 ∧ (k < 4 ↔ S.card = 4) ∧
      Function.Injective A ∧ S = (patch k).toFinset.image (transport o A) := by
  obtain ⟨o,A,ha,hb⟩ := first_triangle hs (by omega)
  obtain ⟨g,hg,hc',hd,ht⟩ := find_key hc ha hb
  let o' := transport o A (keyO g)
  let A' := A.comp (keyA g)
  have hi : Function.Injective A' := ha.comp (span_cell_inj hd)
  have hsub : ∀ p ∈ patch g.1, transport o' A' p ∈ S := by
    intro p hp
    have hh := ht p hp
    rw [keyPoint,transport_add] at hh
    exact hh
  have hk : g.1 < 13 := by
    by_contra h
    rw [show g.1 = 13 by omega] at hsub
    exact bad_form hs hi hsub
  refine ⟨g.1,o',A',hk,hc',hi,?_⟩
  symm
  apply Finset.eq_of_subset_of_card_le
  · intro x hx
    obtain ⟨p,hp,rfl⟩ := Finset.mem_image.mp hx
    exact hsub p (List.mem_toFinset.mp hp)
  · have hp : ∀ i : Fin 13, (patch i.val).toFinset.card = if i.val < 4 then 4 else 5 :=
      by decide
    rw [Finset.card_image_of_injective _ (transport_inj hi),hp ⟨g.1,hk⟩]
    simp only
    split <;> omega

private lemma short_spread {S : Finset F2} {g : F2 → ℂ} {K : ℝ}
    (hS : ∀ x, g x ≠ 0 ↔ x ∈ S) (hs : thin S) (hc : S.card = 4 ∨ S.card = 5)
    (cap : ∀ x ∈ S, ‖g x‖^2 ≤ K) (hk : K ≤ mass g) :
    2*(mass g-K)^2 ≤ (if S.card = 4 then 6 else 14)*spread g := by
  obtain ⟨i,o,A,hi,hc',ha,he⟩ := chart_support hs hc
  obtain ⟨hn,hshape⟩ := verified_patch hi
  rw [show (if S.card = 4 then (6 : ℝ) else 14) = (if i < 4 then 6 else 14) by
    simp only [hc']]
  rw [he] at hS cap
  exact via_chart (by split <;> norm_num) ha hn hS cap hk hshape

private lemma pair_unit {v : F2} (hv : v ≠ 0) :
    ∃ t : F2, side v t = 1 := by
  by_cases h : v 0 = 0
  · have h' : v 1 ≠ 0 := by
      intro he
      apply hv
      funext i
      fin_cases i
      · exact h
      · exact he
    refine ⟨fun i => if i = 0 then -(v 1)⁻¹ else 0, ?_⟩
    simp [side,h,h']
  · refine ⟨fun i => if i = 0 then 0 else (v 0)⁻¹, ?_⟩
    simp [side,h]

private lemma fiber_param {v t : F2} (ht : side v t = 1) (a : ZMod 5) :
    fiber v a = Finset.univ.image (fun z : ZMod 5 => z • v + a • t) := by
  ext x
  rw [mem_fiber,Finset.mem_image]
  constructor
  · intro hx
    obtain ⟨p,hp⟩ := span_onto (show side v t ≠ 0 by rw [ht]; exact one_ne_zero) x
    change p.1 • v + p.2 • t = x at hp
    rw [← hp,side_add,side_smul,side_smul,side_self,ht,mul_zero,mul_one,zero_add] at hx
    exact ⟨p.1, Finset.mem_univ _, hx ▸ hp⟩
  · rintro ⟨z,_,rfl⟩
    rw [side_add,side_smul,side_smul,side_self,ht,mul_zero,mul_one,zero_add]

private lemma fiber_card {v : F2} (hv : v ≠ 0) (a : ZMod 5) : (fiber v a).card = 5 := by
  obtain ⟨t,ht⟩ := pair_unit hv
  rw [fiber_param ht,Finset.card_image_of_injective]
  · simp
  · intro x y h
    have hp := span_inj (show side v t ≠ 0 by rw [ht]; exact one_ne_zero)
      (a₁:=(x,a)) (a₂:=(y,a)) h
    exact congrArg Prod.fst hp

private lemma row_le_five (S : Finset F2) {v : F2} (hv : v ≠ 0) (a : ZMod 5) :
    (row S v a).card ≤ 5 :=
  (Finset.card_le_card (Finset.inter_subset_right : row S v a ⊆ fiber v a)).trans
    (fiber_card hv a).le

private lemma row_disjoint (S : Finset F2) (v : F2) {a b : ZMod 5} (h : a ≠ b) :
    Disjoint (row S v a) (row S v b) := by
  rw [Finset.disjoint_left]
  intro x hx hy
  exact h ((mem_row.mp hx).2.symm.trans (mem_row.mp hy).2)

private lemma row_in (S : Finset F2) (v : F2) (a : ZMod 5) : row S v a ⊆ S :=
  Finset.inter_subset_left

private lemma parallel_param {v w : F2} (hv : v ≠ 0) (hw : w ≠ 0)
    (h : side v w = 0) : ∃ r : ZMod 5, r ≠ 0 ∧ ∀ x, side w x = r * side v x := by
  obtain ⟨t,ht⟩ := pair_unit hv
  have hw' : w ∈ fiber v 0 := mem_fiber.mpr h
  rw [fiber_param ht] at hw'
  obtain ⟨r,_,hr⟩ := Finset.mem_image.mp hw'
  rw [zero_smul,add_zero] at hr
  refine ⟨r,fun e => hw (by rw [← hr,e,zero_smul]),?_⟩
  intro x
  rw [← hr, side_swap, side_smul, side_swap x v, mul_neg, neg_neg]

private lemma row_inter_one (S : Finset F2) {v w : F2} (h : side v w ≠ 0)
    (a b : ZMod 5) : (row S v a ∩ row S w b).card ≤ 1 := by
  rw [Finset.card_le_one]
  intro x hx y hy
  obtain ⟨hx₁,hx₂⟩ := Finset.mem_inter.mp hx
  obtain ⟨hy₁,hy₂⟩ := Finset.mem_inter.mp hy
  obtain ⟨p,hp⟩ := span_onto h (x-y)
  change p.1 • v + p.2 • w = x-y at hp
  have h₁ := congrArg (side w) hp
  have h₂ := congrArg (side v) hp
  simp only [side_add,side_smul,side_self,mul_zero,zero_add,add_zero,side_sub,
    (mem_row.mp hx₁).2,(mem_row.mp hy₁).2,(mem_row.mp hx₂).2,(mem_row.mp hy₂).2,
    sub_self] at h₁ h₂
  have p₁ : p.1 = 0 := (mul_eq_zero.mp h₁).resolve_right (by
    rw [side_swap]
    exact neg_ne_zero.mpr h)
  have p₂ : p.2 = 0 := (mul_eq_zero.mp h₂).resolve_right h
  rw [p₁,p₂,zero_smul,zero_smul,add_zero] at hp
  exact sub_eq_zero.mp hp.symm

private def ray (v : F2) : Finset F2 := (fiber v 0).erase 0

private lemma mem_ray {v x : F2} : x ∈ ray v ↔ x ≠ 0 ∧ side v x = 0 := by
  rw [ray,Finset.mem_erase,mem_fiber]

private lemma ray_card {v : F2} (hv : v ≠ 0) : (ray v).card = 4 := by
  rw [ray,Finset.card_erase_of_mem (mem_fiber.mpr (side_zero v)),fiber_card hv]

private lemma ray_subset (v : F2) : ray v ⊆ Finset.univ.erase 0 := by
  exact fun x hx => Finset.mem_erase.mpr ⟨(mem_ray.mp hx).1,Finset.mem_univ _⟩

private lemma row_filter (S : Finset F2) (v : F2) (a : ZMod 5) :
    row S v a = S.filter (fun x => side v x = a) := by
  ext
  rw [mem_row,Finset.mem_filter]

private lemma sum_rows {R : Type} [AddCommMonoid R] (S : Finset F2)
    (v : F2) (f : F2 → R) :
    (∑ a : ZMod 5, ∑ x ∈ row S v a, f x) = ∑ x ∈ S, f x := by
  simp only [row_filter,Finset.sum_filter]
  rw [Finset.sum_comm]
  simp

private lemma sum_cards (S : Finset F2) (v : F2) :
    (∑ a : ZMod 5, (row S v a).card) = S.card := by
  simpa using sum_rows S v (fun _ => (1:ℕ))

private lemma translate_fiber (S : Finset F2) (v x : F2) (h : ZMod 5) :
    ((fiber v h).filter (fun u => x+u ∈ S)).image (fun u => x+u) =
      row S v (side v x+h) := by
  ext y
  rw [mem_row,Finset.mem_image]
  constructor
  · rintro ⟨u,hu,rfl⟩
    obtain ⟨ha,hb⟩ := Finset.mem_filter.mp hu
    exact ⟨hb,by rw [side_add,mem_fiber.mp ha]⟩
  · rintro ⟨hy,he⟩
    refine ⟨y-x, Finset.mem_filter.mpr ⟨mem_fiber.mpr ?_, ?_⟩, ?_⟩
    · rw [side_sub,he,add_sub_cancel_left]
    · rwa [add_sub_cancel]
    · exact add_sub_cancel x y

private lemma moment_rows {R : Type} [CommSemiring R] (S : Finset F2)
    (v : F2) (h : ZMod 5) (p : F2 → R) :
    (∑ u ∈ fiber v h, ∑ x ∈ starts S u, p (x+u)*p x) =
    ∑ a : ZMod 5, (∑ y ∈ row S v (a+h), p y) * (∑ x ∈ row S v a, p x) := by
  have inner (x : F2) :
      (∑ u ∈ fiber v h, if x+u ∈ S then p (x+u)*p x else 0) =
      (∑ y ∈ row S v (side v x+h), p y)*p x := by
    rw [← Finset.sum_filter,← translate_fiber,Finset.sum_image
      (show Function.Injective (fun u : F2 => x+u) from add_right_injective x).injOn,
      Finset.sum_mul]
  simp only [starts,Finset.sum_filter]
  rw [Finset.sum_comm]
  simp only [inner]
  rw [← sum_rows S v (fun x => (∑ y ∈ row S v (side v x+h), p y)*p x)]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun x hx => ?_
  rw [(mem_row.mp hx).2]

private lemma starts_rows (S : Finset F2) (v : F2) (h : ZMod 5) :
    (∑ u ∈ fiber v h, (starts S u).card) =
    ∑ a : ZMod 5, (row S v (a+h)).card * (row S v a).card := by
  simpa using moment_rows S v h (fun _ => (1:ℕ))

private lemma starts_rows_even (S : Finset F2) (v : F2) (h : ZMod 5) :
    (∑ u ∈ fiber v (-h), (starts S u).card) =
    ∑ u ∈ fiber v h, (starts S u).card := by
  rw [starts_rows,starts_rows]
  refine Fintype.sum_equiv (Equiv.addRight (-h))
    (fun i => (row S v (i+ -h)).card * (row S v i).card)
    (fun j => (row S v (j+h)).card * (row S v j).card) ?_
  intro i
  change _ = (row S v (i+ -h+h)).card * (row S v (i+ -h)).card
  rw [neg_add_cancel_right,mul_comm]

private lemma starts_axial (S : Finset F2) (v : F2) :
    S.card + (∑ u ∈ ray v, (starts S u).card) =
    ∑ a : ZMod 5, (row S v a).card ^ 2 := by
  have h := starts_rows S v 0
  rw [← Finset.add_sum_erase (fiber v 0) (fun u => (starts S u).card)
    (mem_fiber.mpr (side_zero v)),show starts S 0 = S by ext; simp [starts]] at h
  simpa only [ray,add_zero,sq] using h

private lemma full_axis_count {S : Finset F2} (hs : S.card = 11)
    {v : F2} {a : ZMod 5} (hf : (row S v a).card = 5) :
    24 ≤ ∑ u ∈ ray v, (starts S u).card := by
  have h₀ (m : ℕ) : 3*m ≤ m^2+2 := by
    by_cases h : m ≤ 1
    · interval_cases m <;> decide
    · nlinarith
  have h₁ (i : ZMod 5) (_ : i ∈ Finset.univ) :
      3*(row S v i).card + (if i=a then 12 else 0) ≤ (row S v i).card^2+2 := by
    by_cases h : i=a
    · rw [if_pos h,h,hf]
      decide
    · rw [if_neg h,add_zero]
      exact h₀ _
  have h := Finset.sum_le_sum h₁
  rw [Finset.sum_add_distrib,← Finset.mul_sum,sum_cards,hs,
    Finset.sum_add_distrib,← starts_axial,hs] at h
  simp only [Finset.sum_ite_eq', Finset.mem_univ,↓reduceIte, Finset.sum_const,
    Finset.card_univ, ZMod.card, smul_eq_mul] at h
  omega

private lemma two_heavy_count {S : Finset F2} (hs : S.card = 11)
    {v : F2} {a b : ZMod 5} (hab : a ≠ b)
    (ha : (row S v a).card = 5) (hb : 4 ≤ (row S v b).card) :
    32 ≤ ∑ u ∈ ray v, (starts S u).card := by
  have h₁ (i : ZMod 5) (_ : i ∈ Finset.univ) :
      (row S v i).card + (if i=a then 20 else 0) + (if i=b then 12 else 0) ≤
      (row S v i).card^2 := by
    by_cases h : i=a
    · rw [if_pos h,h,ha,if_neg hab]
      decide
    rw [if_neg h,add_zero]
    by_cases h' : i=b
    · rw [if_pos h',h']
      nlinarith
    rw [if_neg h',add_zero]
    exact Nat.le_self_pow (by decide) _
  have h := Finset.sum_le_sum h₁
  rw [Finset.sum_add_distrib,Finset.sum_add_distrib,sum_cards,hs,
    ← starts_axial,hs] at h
  simp only [Finset.sum_ite_eq', Finset.mem_univ,↓reduceIte] at h
  omega

private def heavy (S : Finset F2) (v : F2) (a b : ZMod 5) : Prop :=
  a ≠ b ∧ 4 ≤ (row S v a).card ∧ 4 ≤ (row S v b).card

private lemma heavy_size {S : Finset F2} {v : F2} {a b : ZMod 5}
    (h : heavy S v a b) : 8 ≤ (row S v a ∪ row S v b).card := by
  rw [Finset.card_union_of_disjoint (row_disjoint S v h.1)]
  exact Nat.add_le_add h.2.1 h.2.2

private lemma heavy_subset (S : Finset F2) (v : F2) (a b : ZMod 5) :
    row S v a ∪ row S v b ⊆ S :=
  Finset.union_subset (row_in S v a) (row_in S v b)

private lemma only_heavy {S : Finset F2} (hs : S.card = 11)
    {v : F2} {a b c : ZMod 5} (h : heavy S v a b) (hc : 4 ≤ (row S v c).card) :
    c=a ∨ c=b := by
  by_contra hn
  have hd : Disjoint (row S v a ∪ row S v b) (row S v c) := by
    rw [Finset.disjoint_union_left]
    exact ⟨row_disjoint _ _ (fun e => hn (Or.inl e.symm)),
      row_disjoint _ _ (fun e => hn (Or.inr e.symm))⟩
  have he := Finset.card_le_card (Finset.union_subset
    (heavy_subset S v a b) (row_in S v c))
  rw [Finset.card_union_of_disjoint hd,hs] at he
  have h' := heavy_size h
  omega

private lemma inter_union_bound {X Y Z : Finset F2} {m n : ℕ}
    (hm : (X ∩ Y).card ≤ m) (hn : (X ∩ Z).card ≤ n) :
    (X ∩ (Y ∪ Z)).card ≤ m+n := by
  have sub : X ∩ (Y ∪ Z) ⊆ (X ∩ Y) ∪ (X ∩ Z) := by
    intro x hx
    simp only [Finset.mem_union,Finset.mem_inter] at hx ⊢
    tauto
  exact (Finset.card_le_card sub).trans ((Finset.card_union_le _ _).trans (Nat.add_le_add hm hn))

private lemma inter_pair_bound (S : Finset F2) {v w : F2} (h : side v w ≠ 0)
    (a b c : ZMod 5) : ((row S v a ∪ row S v b) ∩ row S w c).card ≤ 2 := by
  rw [Finset.inter_comm]
  apply inter_union_bound (m:=1) (n:=1)
  · rw [Finset.inter_comm]; exact row_inter_one S h a c
  · rw [Finset.inter_comm]; exact row_inter_one S h b c

private lemma pair_parallel {S : Finset F2} (hs : S.card = 11) {v w : F2}
    {a b c d : ZMod 5} (h₁ : heavy S v a b) (h₂ : heavy S w c d) : side v w = 0 := by
  by_contra h
  have hi := inter_union_bound (inter_pair_bound S h a b c) (inter_pair_bound S h a b d)
  have hu := Finset.card_le_card (Finset.union_subset
    (heavy_subset S v a b) (heavy_subset S w c d))
  have he := Finset.card_union_add_card_inter (row S v a ∪ row S v b) (row S w c ∪ row S w d)
  have h₁' := heavy_size h₁
  have h₂' := heavy_size h₂
  omega

private lemma full_parallel {S : Finset F2} (hs : S.card = 11) {v w : F2}
    {a b c : ZMod 5} (hab : a ≠ b) (ha : (row S v a).card = 5)
    (hb : 4 ≤ (row S v b).card) (hc : (row S w c).card = 5) : side v w = 0 := by
  by_contra h
  have hi := inter_pair_bound S h a b c
  have hu := Finset.card_le_card (Finset.union_subset (heavy_subset S v a b) (row_in S w c))
  have he := Finset.card_union_add_card_inter (row S v a ∪ row S v b) (row S w c)
  rw [Finset.card_union_of_disjoint (row_disjoint S v hab)] at he
  omega

private def crowded (S : Finset F2) (u v : F2) (a : ZMod 5) : Prop :=
  4 ≤ (row (starts S u) v a).card

private def rare (S : Finset F2) (u : F2) : Prop :=
  ∃ v : F2, v ≠ 0 ∧ side v u ≠ 0 ∧ ∃ a, crowded S u v a

private lemma crowded_size {S : Finset F2} {u v : F2} {a : ZMod 5}
    (h : crowded S u v a) : 4 ≤ (starts S u).card :=
  le_trans h (Finset.card_le_card (row_in _ _ _))

private lemma start_in {S : Finset F2} {u v : F2} {a : ZMod 5} :
    row (starts S u) v a ⊆ row S v a := by
  intro x hx
  obtain ⟨hx,hv⟩ := mem_row.mp hx
  exact mem_row.mpr ⟨(Finset.mem_filter.mp hx).1,hv⟩

private lemma end_in {S : Finset F2} {u v : F2} {a : ZMod 5} :
    (row (starts S u) v a).image (fun x => x+u) ⊆ row S v (a+side v u) := by
  intro x hx
  obtain ⟨y,hy,rfl⟩ := Finset.mem_image.mp hx
  obtain ⟨hs,he⟩ := mem_row.mp hy
  exact mem_row.mpr ⟨(Finset.mem_filter.mp hs).2,by rw [side_add,he]⟩

private lemma end_count {S : Finset F2} {u v : F2} {a : ZMod 5}
    (h : crowded S u v a) : 4 ≤ (row S v (a+side v u)).card := by
  have hc := Finset.card_le_card (end_in (S:=S) (u:=u) (v:=v) (a:=a))
  rw [Finset.card_image_of_injective _ (add_left_injective u)] at hc
  exact le_trans h hc

private lemma crowd_pair {S : Finset F2} {u v : F2} {a : ZMod 5}
    (h : crowded S u v a) (hu : side v u ≠ 0) : heavy S v a (a+side v u) := by
  exact ⟨fun he => hu (add_left_cancel ((he.symm).trans (add_zero a).symm)),
    le_trans h (Finset.card_le_card start_in),end_count h⟩

private lemma four_inj {u w : F2} (he : (4:ℕ) • u = (4:ℕ) • w) : u=w := by
  have h : ∀ x y : ZMod 5, (4:ℕ) • x = (4:ℕ) • y → x=y := by decide
  funext i
  exact h (u i) (w i) (congrFun he i)

private lemma crowd_balance {S : Finset F2} {u v : F2} {a b : ZMod 5}
    (h : crowded S u v a) (hab : a+side v u = b)
    (ha : (row S v a).card = 4) (hb : (row S v b).card = 4) :
    (∑ x ∈ row S v b, x) = (∑ x ∈ row S v a, x) + (4:ℕ) • u := by
  have he := end_in (S:=S) (u:=u) (v:=v) (a:=a)
  rw [hab] at he
  have hs : row (starts S u) v a = row S v a :=
    Finset.eq_of_subset_of_card_le start_in (ha.le.trans h)
  rw [hs] at he
  have ht := Finset.eq_of_subset_of_card_le he (by
    rw [Finset.card_image_of_injective _ (add_left_injective u),ha,hb])
  rw [← ht, Finset.sum_image (add_left_injective u).injOn, Finset.sum_add_distrib,
    Finset.sum_const, ha]

private lemma axial_crowd {S : Finset F2} {u v : F2} {a : ZMod 5}
    (h : crowded S u v a) (hv : v ≠ 0) (hu : u ≠ 0) (hp : side v u = 0) :
    (row S v a).card = 5 := by
  have h₁ : 4 ≤ (row S v a).card := le_trans h (Finset.card_le_card start_in)
  have h₂ := row_le_five S hv a
  by_contra hn
  have he : (row S v a).card = 4 := by omega
  have h₃ := crowd_balance h (show a+side v u = a by rw [hp,add_zero]) he he
  have hm : (4:ℕ) • u = (4:ℕ) • (0:F2) := by
    rw [smul_zero]
    exact add_left_cancel (h₃.symm.trans (add_zero _).symm)
  exact hu (four_inj hm)

private lemma unexceptional_crowd {S : Finset F2} {u : F2}
    (hu : u ≠ 0) (ht : ¬thin (starts S u)) (hr : ¬rare S u) :
    ∃ v : F2, v ≠ 0 ∧ side v u = 0 ∧ ∃ a, (row S v a).card = 5 := by
  unfold thin at ht
  push Not at ht
  obtain ⟨v,hv,a,hc⟩ := ht
  have h : crowded S u v a := hc
  have hp : side v u = 0 := Classical.byContradiction
    (fun h' => hr ⟨v,hv,h',a,h⟩)
  exact ⟨v,hv,hp,a,axial_crowd h hv hu hp⟩

private lemma parallel_rows (S : Finset F2) {v w : F2} (hv : v ≠ 0) (hw : w ≠ 0)
    (hp : side v w = 0) (a : ZMod 5) : ∃ b, row S w a = row S v b := by
  obtain ⟨r,hr,hp'⟩ := parallel_param hv hw hp
  let b := r⁻¹*a
  have hb : r*b = a := mul_inv_cancel_left₀ hr a
  refine ⟨b,?_⟩
  ext x
  rw [mem_row,mem_row,hp']
  constructor
  · exact fun h => ⟨h.1,mul_left_cancel₀ hr (h.2.trans hb.symm)⟩
  · exact fun h => ⟨h.1,by rw [h.2,hb]⟩

private lemma rare_aligned {S : Finset F2} {v u : F2} {a b : ZMod 5}
    (hs : S.card = 11) (hv : v ≠ 0) (hp : heavy S v a b) (hr : rare S u) :
    (crowded S u v a ∧ a+side v u = b) ∨ (crowded S u v b ∧ b+side v u = a) := by
  obtain ⟨w,hw,hu,c,hc⟩ := hr
  have hd := pair_parallel hs hp (crowd_pair hc hu)
  obtain ⟨d,he⟩ := parallel_rows (starts S u) hv hw hd c
  have hd' : crowded S u v d := by unfold crowded; rw [← he]; exact hc
  obtain ⟨r,_,hp'⟩ := parallel_param hv hw hd
  have hu' : side v u ≠ 0 := fun e => hu (by rw [hp',e,mul_zero])
  obtain ⟨hne,h₁,h₂⟩ := crowd_pair hd' hu'
  rcases only_heavy hs hp h₁ with rfl|rfl
  · exact Or.inl ⟨hd',(only_heavy hs hp h₂).resolve_left (Ne.symm hne)⟩
  · exact Or.inr ⟨hd',(only_heavy hs hp h₂).resolve_right (Ne.symm hne)⟩

private lemma rare_directions {S : Finset F2} {v u w : F2} {a b : ZMod 5}
    (hs : S.card = 11) (hv : v ≠ 0) (h : crowded S w v a)
    (hab : a+side v w = b) (hne : a ≠ b)
    (ha : (row S v a).card = 4) (hb : (row S v b).card = 4)
    (hr : rare S u) : u=w ∨ u= -w := by
  have he := crowd_balance h hab ha hb
  rcases rare_aligned hs hv ⟨hne,ha.ge,hb.ge⟩ hr with ⟨hc,hu⟩|⟨hc,hu⟩
  · exact Or.inl (four_inj (add_left_cancel ((crowd_balance hc hu ha hb).symm.trans he)))
  · apply Or.inr
    apply four_inj
    have h' := crowd_balance hc hu hb ha
    rw [he,add_assoc] at h'
    have hzero := add_left_cancel (h'.symm.trans (add_zero _).symm)
    rw [smul_neg]
    exact eq_neg_of_add_eq_zero_left (by rwa [add_comm])

private lemma axial_full {S : Finset F2} {v u : F2} (hv : v ≠ 0)
    (hu : u ∈ ray v) (ht : ¬thin (starts S u)) (hr : ¬rare S u) :
    ∃ a, (row S v a).card = 5 := by
  obtain ⟨hu,hvu⟩ := mem_ray.mp hu
  obtain ⟨w,hw,hwu,c,hc⟩ := unexceptional_crowd hu ht hr
  obtain ⟨r,_,hp⟩ := parallel_param hu hw (by rw [side_swap,hwu,neg_zero])
  have he : side v w = 0 := by
    rw [side_swap,hp,side_swap u v,hvu,neg_zero,mul_zero,neg_zero]
  obtain ⟨a,ha⟩ := parallel_rows S hv hw he c
  exact ⟨a,ha ▸ hc⟩

private lemma no_foreign_bad {S : Finset F2} {v u : F2} {a b : ZMod 5}
    (hs : S.card = 11) (hv : v ≠ 0) (hne : a ≠ b)
    (ha : (row S v a).card = 5) (hb : 4 ≤ (row S v b).card)
    (hu : u ≠ 0) (ht : ¬thin (starts S u)) :
    side v u = 0 ∨ side v u = b-a ∨ side v u = -(b-a) := by
  by_cases hr : rare S u
  · right
    have hp : heavy S v a b := ⟨hne,by omega,hb⟩
    rcases rare_aligned hs hv hp hr with ⟨_,he⟩|⟨_,he⟩
    · left; rw [← he,add_sub_cancel_left]
    · right; rw [← he]; abel
  obtain ⟨w,hw,hwu,c,hc⟩ := unexceptional_crowd hu ht hr
  obtain ⟨r,hr',hp⟩ := parallel_param hv hw (full_parallel hs hne ha hb hc)
  rw [hp] at hwu
  exact Or.inl ((mul_eq_zero.mp hwu).resolve_left hr')

open Classical in
private noncomputable def useful (S : Finset F2) (u : F2) : ℕ :=
  if thin (starts S u) then 6-(starts S u).card else 0

private noncomputable def score (S : Finset F2) (u : F2) : ℕ :=
  (starts S u).card + useful S u

private def fee (w u : F2) : ℕ :=
  if u=w ∨ u= -w then 2 else 0

private lemma score_good {S : Finset F2} {u : F2} (h : thin (starts S u)) :
    6 ≤ score S u := by
  unfold score useful
  rw [if_pos h]
  omega

private lemma score_ge (S : Finset F2) (u : F2) : (starts S u).card ≤ score S u :=
  Nat.le_add_right _ _

private lemma fee_sum (w : F2) :
    (∑ u ∈ Finset.univ.erase (0:F2), fee w u) ≤ 4 := by
  let E := (Finset.univ.erase (0:F2)).filter (fun u => u=w ∨ u= -w)
  have hsub : E ⊆ ({w,-w} : Finset F2) := by
    intro x hx
    rw [Finset.mem_insert,Finset.mem_singleton]
    exact (Finset.mem_filter.mp hx).2
  have hcard : E.card ≤ 2 :=
    (Finset.card_le_card hsub).trans (by simpa using Finset.card_insert_le w ({-w} : Finset F2))
  unfold fee
  rw [← Finset.sum_filter,Finset.sum_const,smul_eq_mul]
  exact Nat.mul_le_mul_right 2 hcard

private lemma axis_score {S : Finset F2} {w : F2} (hs : S.card = 11)
    (hr : ∀ u, rare S u → u=w ∨ u= -w) {v : F2} (hv : v ≠ 0) :
    24 ≤ ∑ u ∈ ray v, (score S u + fee w u) := by
  by_cases hf : ∃ a, (row S v a).card = 5
  · obtain ⟨a,ha⟩ := hf
    exact le_trans (full_axis_count hs ha)
      (Finset.sum_le_sum (fun u _ => le_trans (score_ge S u) (Nat.le_add_right _ _)))
  have h₁ (u) (hu : u ∈ ray v) : 6 ≤ score S u + fee w u := by
    by_cases ht : thin (starts S u)
    · exact le_trans (score_good ht) (Nat.le_add_right _ _)
    have hr' : rare S u := Classical.byContradiction fun hn => hf (axial_full hv hu ht hn)
    have he := hr u hr'
    obtain ⟨z,_,_,a,hc⟩ := hr'
    unfold fee
    rw [if_pos he]
    have hm := (crowded_size hc).trans (score_ge S u)
    omega
  have h := Finset.sum_le_sum h₁
  rwa [Finset.sum_const,ray_card hv,smul_eq_mul] at h

private lemma incidence_sum (f : F2 → ℕ) :
    (∑ v ∈ Finset.univ.erase (0:F2), ∑ u ∈ ray v, f u) =
    4 * ∑ u ∈ Finset.univ.erase (0:F2), f u := by
  have h (v : F2) : ray v =
      (Finset.univ.erase (0:F2)).filter (fun u => side v u = 0) := by
    ext u; simp [mem_ray]
  simp only [h,Finset.sum_filter]
  rw [Finset.sum_comm, Finset.mul_sum]
  refine Finset.sum_congr rfl fun u hu => ?_
  have he : (Finset.univ.erase (0:F2)).filter (fun v => side v u = 0) = ray u := by
    ext v
    simp only [Finset.mem_filter,Finset.mem_erase,Finset.mem_univ,and_true,mem_ray]
    rw [side_swap v u,neg_eq_zero]
  rw [← Finset.sum_filter,he,Finset.sum_const,ray_card (Finset.mem_erase.mp hu).1,
    smul_eq_mul]

private lemma ordinary_score {S : Finset F2} {w : F2} (hs : S.card = 11)
    (hr : ∀ u, rare S u → u=w ∨ u= -w) :
    140 ≤ ∑ u ∈ Finset.univ.erase (0:F2), score S u := by
  have h := Finset.sum_le_sum (s:=Finset.univ.erase (0:F2))
    (fun v hv => axis_score hs hr (Finset.mem_erase.mp hv).1)
  have hc : (Finset.univ.erase (0:F2)).card = 24 := by simp [F2]
  rw [incidence_sum (fun u => score S u + fee w u), Finset.sum_const,
    hc,smul_eq_mul,Finset.sum_add_distrib] at h
  have hfee := fee_sum w
  omega

private def dispersed (S : Finset F2) : Prop :=
  ∀ v : F2, v ≠ 0 → ∀ c d : ZMod 5, c ≠ d →
    0 < (row S v c).card ∨ 0 < (row S v d).card

private lemma adjacent_count {S : Finset F2} (hs : dispersed S)
    {v : F2} (hv : v ≠ 0) {a b : ZMod 5} (hab : a ≠ b)
    (ha : (row S v a).card = 5) (hb : 4 ≤ (row S v b).card) :
    24 ≤ ∑ u ∈ fiber v (b-a), (starts S u).card := by
  let h := b-a
  have hh : h ≠ 0 := sub_ne_zero.mpr hab.symm
  let f := fun i => (row S v (i+h)).card * (row S v i).card
  have hfirst : 20 ≤ f a := by
    dsimp [f,h]
    rw [add_sub_cancel,ha]
    exact Nat.mul_le_mul_right 5 hb
  have hne : b+h ≠ a-h := by
    have he : ∀ i j : ZMod 5, i ≠ j → j+(j-i) ≠ i-(j-i) := by decide
    exact he a b hab
  have hnext : ∃ i, a ≠ i ∧ 4 ≤ f i := by
    rcases hs v hv _ _ hne with h₁|h₁
    · exact ⟨b,hab,Nat.mul_le_mul (show 1 ≤ (row S v (b+h)).card from h₁) hb⟩
    · refine ⟨a-h,fun h' => hh (by simpa using (sub_eq_self.mp h'.symm)),?_⟩
      dsimp [f]
      rw [sub_add_cancel,ha]
      omega
  obtain ⟨i,hi,hn⟩ := hnext
  have he := Finset.sum_le_sum_of_subset_of_nonneg (f:=f)
    (Finset.subset_univ ({a,i} : Finset (ZMod 5))) (fun _ _ _ => Nat.zero_le _)
  rw [Finset.sum_pair hi] at he
  rw [starts_rows]
  exact (Nat.add_le_add hfirst hn).trans he

private lemma score_heavy {S : Finset F2} (hs : S.card = 11) (hd : dispersed S)
    {v : F2} (hv : v ≠ 0) {a b : ZMod 5} (hab : a ≠ b)
    (ha : (row S v a).card = 5) (hb : 4 ≤ (row S v b).card) :
    140 ≤ ∑ u ∈ Finset.univ.erase (0:F2), score S u := by
  let h := b-a
  let B := (ray v ∪ fiber v h) ∪ fiber v (-h)
  let T := Finset.univ.erase (0:F2)
  have hh : h ≠ 0 := sub_ne_zero.mpr hab.symm
  have hne : h ≠ -h := by
    have h₀ : ∀ i : ZMod 5, i ≠ 0 → i ≠ -i := by decide
    exact h₀ _ hh
  have hd₁ : Disjoint (ray v) (fiber v h) := by
    rw [Finset.disjoint_left]
    intro u hu hu'
    exact hh ((mem_fiber.mp hu').symm.trans (mem_ray.mp hu).2)
  have hd₂ : Disjoint (ray v ∪ fiber v h) (fiber v (-h)) := by
    rw [Finset.disjoint_left]
    intro u hu hu'
    rcases Finset.mem_union.mp hu with hu|hu
    · exact (neg_ne_zero.mpr hh) ((mem_fiber.mp hu').symm.trans (mem_ray.mp hu).2)
    · exact hne ((mem_fiber.mp hu).symm.trans (mem_fiber.mp hu'))
  have hcard : B.card = 14 := by
    dsimp only [B]
    rw [Finset.card_union_of_disjoint hd₂,
      Finset.card_union_of_disjoint hd₁, ray_card hv, fiber_card hv, fiber_card hv]
  have hsub : B ⊆ T := by
    intro u hu
    refine Finset.mem_erase.mpr ⟨?_,Finset.mem_univ _⟩
    intro hzero
    subst u
    simp [B,mem_ray,mem_fiber,side_zero,Ne.symm hh,hh] at hu
  have hmain : 80 ≤ ∑ u ∈ B, score S u := by
    refine le_trans ?_ (Finset.sum_le_sum (s:=B) (fun u _ => score_ge S u))
    dsimp only [B]
    rw [Finset.sum_union hd₂, Finset.sum_union hd₁, starts_rows_even]
    exact Nat.add_le_add (Nat.add_le_add (two_heavy_count hs hab ha hb)
      (adjacent_count hd hv hab ha hb)) (adjacent_count hd hv hab ha hb)
  have hrest (u) (hu : u ∈ T \ B) : 6 ≤ score S u := by
    obtain ⟨h₁,h₂⟩ := Finset.mem_sdiff.mp hu
    have hu' := (Finset.mem_erase.mp h₁).1
    apply score_good
    by_contra ht
    have he := no_foreign_bad hs hv hab ha hb hu' ht
    apply h₂
    simp only [B,Finset.mem_union,mem_ray,mem_fiber,h]
    tauto
  have hother := Finset.sum_le_sum hrest
  rw [Finset.sum_const,Finset.card_sdiff_of_subset hsub,
    show T.card = 24 by simp [T,F2],hcard,smul_eq_mul] at hother
  rw [← Finset.sum_sdiff hsub]
  exact Nat.add_le_add hother hmain

private lemma score_total {S : Finset F2} (hs : S.card = 11) (hd : dispersed S) :
    140 ≤ ∑ u ∈ Finset.univ.erase (0:F2), score S u := by
  by_cases h : ∃ u, rare S u
  · obtain ⟨w,v,hv,hw,a,hc⟩ := h
    let b := a+side v w
    have he : heavy S v a b := crowd_pair hc hw
    by_cases ha : (row S v a).card = 5
    · exact score_heavy hs hd hv he.1 ha he.2.2
    by_cases hb : (row S v b).card = 5
    · exact score_heavy hs hd hv he.1.symm hb he.2.1
    obtain ⟨hne,h₁,h₂⟩ := he
    have hm := row_le_five S hv a
    have hn := row_le_five S hv b
    exact ordinary_score hs (w:=w) (fun _ hr =>
      rare_directions (b:=b) hs hv hc rfl hne (by omega) (by omega) hr)
  exact ordinary_score hs (w:=0) (fun u hu => (h ⟨u,hu⟩).elim)

private lemma usefulness_count {S : Finset F2} (hs : S.card = 11) (hd : dispersed S) :
    30 ≤ ∑ u ∈ Finset.univ.erase (0:F2), useful S u := by
  have h := score_total hs hd
  unfold score at h
  rw [Finset.sum_add_distrib] at h
  have hc := count_starts S
  rw [← Finset.add_sum_erase Finset.univ (fun u => (starts S u).card)
    (Finset.mem_univ (0:F2)),show starts S 0 = S by ext; simp [starts],hs] at hc
  omega

/-- A missing pair of rows would force too large a variance along one axis. -/
private lemma near_min_dispersed {S : Finset F2} {p : F2 → ℝ} {c : ℝ}
    (hc : c ≤ 57/500) (hp : ∑ x ∈ S, p x = 1) (h₂ : ∑ x ∈ S, p x^2 = c)
    (e : F2 → ℝ)
    (he : ∀ u, 2*((∑ x ∈ starts S u, p (x+u)*p x)-(1-c)/24)^2 ≤ e u)
    (ht : (13*c^2-2*c+1)/12 + ∑ u ∈ Finset.univ.erase (0:F2), e u < 7841/100000) :
    dispersed S := by
  intro v hv a b hab
  by_contra hm
  have ha : row S v a = ∅ := Finset.card_eq_zero.mp (Nat.eq_zero_of_not_pos
    (fun h => hm (Or.inl h)))
  have hb : row S v b = ∅ := Finset.card_eq_zero.mp (Nat.eq_zero_of_not_pos
    (fun h => hm (Or.inr h)))
  let y := fun i => ∑ x ∈ row S v i, p x
  let L := (Finset.univ.erase a).erase b
  have hmem : b ∈ Finset.univ.erase a := Finset.mem_erase.mpr ⟨hab.symm,Finset.mem_univ _⟩
  have hl : L.card = 3 := by
    rw [show L = (Finset.univ.erase a).erase b from rfl,Finset.card_erase_of_mem hmem,
      Finset.card_erase_of_mem (Finset.mem_univ _),Finset.card_univ,ZMod.card]
  have hsum : (∑ i ∈ L, y i) = 1 := by
    rw [← hp,← sum_rows S v p]
    change _ = ∑ i, y i
    rw [← Finset.add_sum_erase Finset.univ y (Finset.mem_univ a),
      ← Finset.add_sum_erase (Finset.univ.erase a) y hmem]
    simp only [L,y,ha,hb,Finset.sum_empty,zero_add]
  have hcs : (∑ i ∈ L, y i)^2 ≤ (L.card : ℝ)*∑ i ∈ L, y i^2 :=
    sq_sum_le_card_mul_sum_sq
  rw [hsum,hl] at hcs
  push_cast at hcs
  have hcs' : (1/3:ℝ) ≤ ∑ i, y i^2 := le_trans
    (show (1/3:ℝ) ≤ ∑ i ∈ L, y i^2 by linarith only [hcs])
    (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun _ _ _ => sq_nonneg _))
  let f := fun u => ∑ x ∈ starts S u, p (x+u)*p x
  have hf : f 0 = c := by
    dsimp [f]
    rw [show starts S 0 = S by ext; simp [starts]]
    simpa only [add_zero,sq] using h₂
  have hr : c + ∑ u ∈ ray v, f u = ∑ i, y i^2 := by
    rw [← hf,ray,Finset.add_sum_erase (fiber v 0) f (mem_fiber.mpr (side_zero v))]
    simpa only [f,y,add_zero,sq] using moment_rows S v 0 p
  have hz : (7/100:ℝ) ≤ ∑ u ∈ ray v, (f u-(1-c)/24) := by
    rw [Finset.sum_sub_distrib,Finset.sum_const,ray_card hv,nsmul_eq_mul]
    push_cast
    linarith only [hr,hc,hcs']
  have hvar : (∑ u ∈ ray v, (f u-(1-c)/24))^2 ≤
      ((ray v).card : ℝ) * ∑ u ∈ ray v, (f u-(1-c)/24)^2 :=
    sq_sum_le_card_mul_sum_sq
  rw [ray_card hv] at hvar
  push_cast at hvar
  have hcost : 2*(∑ u ∈ ray v, (f u-(1-c)/24)^2) ≤
      ∑ u ∈ Finset.univ.erase (0:F2), e u := by
    rw [Finset.mul_sum]
    exact (Finset.sum_le_sum (s:=ray v) (fun u _ => he u)).trans
      (Finset.sum_le_sum_of_subset_of_nonneg (ray_subset v)
        (fun u _ _ => (show 0 ≤ 2*(f u-(1-c)/24)^2 by positivity).trans (he u)))
  nlinarith only [ht,hvar,hcost,pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 7/100) hz 2,
    sq_nonneg (c-1/13)]

private lemma cost_four {S : Finset F2} {g : F2 → ℂ} {K t : ℝ}
    (hS : ∀ x, g x ≠ 0 ↔ x ∈ S) (hs : thin S) (hc : S.card = 4)
    (cap : ∀ x ∈ S, ‖g x‖^2 ≤ K) (hk : K ≤ t) :
    (2/7)*(t-K)^2 ≤ cost g t := by
  rcases le_total K (mass g) with hm|hm
  · have h := short_spread hS hs (Or.inl hc) cap hm
    rw [if_pos hc] at h
    unfold cost
    nlinarith only [h, sq_nonneg (7*mass g-6*t-K)]
  · linarith only [cost_drop hk hm, sq_nonneg (t-K)]

private lemma cost_five {S : Finset F2} {g : F2 → ℂ} {K t : ℝ}
    (hS : ∀ x, g x ≠ 0 ↔ x ∈ S) (hs : thin S) (hc : S.card = 5)
    (cap : ∀ x ∈ S, ‖g x‖^2 ≤ K) (hk : K ≤ t) :
    (2/15)*(t-K)^2 ≤ cost g t := by
  rcases le_total K (mass g) with hm|hm
  · have h := short_spread hS hs (Or.inr hc) cap hm
    rw [if_neg (show S.card ≠ 4 by omega)] at h
    unfold cost
    nlinarith only [h, sq_nonneg (15*mass g-14*t-K)]
  · linarith only [cost_drop hk hm, sq_nonneg (t-K)]

private lemma useful_cost {S : Finset F2} {g : F2 → ℂ} {K c δ : ℝ} {u : F2}
    (hS : ∀ x, g x ≠ 0 ↔ x ∈ starts S u)
    (cap : ∀ x ∈ starts S u, ‖g x‖^2 ≤ K) (hk : K ≤ average c)
    (hl : 1/11 ≤ c) (hδ : 0 ≤ δ)
    (h₁ : 5*price c - δ ≤ 2*(average c-K)^2)
    (h₂ : 4*price c - δ ≤ (average c-K)^2)
    (h₃ : 3*price c - δ ≤ (2/5)*(average c-K)^2)
    (h₄ : 2*price c - δ ≤ (2/7)*(average c-K)^2)
    (h₅ : price c - δ ≤ (2/15)*(average c-K)^2) :
    (useful S u : ℝ)*price c - δ ≤ cost g (average c) := by
  unfold useful
  by_cases ht : thin (starts S u)
  · rw [if_pos ht]
    by_cases h : 6 ≤ (starts S u).card
    · rw [Nat.sub_eq_zero_of_le h,Nat.cast_zero,zero_mul]
      exact (sub_nonpos.mpr hδ).trans (cost_pos _ _)
    rcases (show (starts S u).card = 0 ∨ (starts S u).card = 1 ∨
        (starts S u).card = 2 ∨ (starts S u).card = 3 ∨
        (starts S u).card = 4 ∨ (starts S u).card = 5 by omega) with he|he|he|he|he|he
    · have hm : mass g = 0 := by
        rw [mass_restrict hS, Finset.card_eq_zero.mp he, Finset.sum_empty]
      rw [he]
      norm_num
      unfold cost price average
      rw [hm]
      nlinarith only [spread_nonneg g,hδ,hl,sq_nonneg (c-1/11)]
    · rw [he]
      norm_num
      linarith only [h₁,cost_one hS he cap hk]
    · rw [he]
      norm_num
      linarith only [h₂,cost_two hS he cap hk]
    · rw [he]
      norm_num
      linarith only [h₃,cost_three hS he cap hk]
    · rw [he]
      norm_num
      linarith only [h₄,cost_four hS ht he cap hk]
    · rw [he]
      norm_num
      linarith only [h₅,cost_five hS ht he cap hk]
  · rw [if_neg ht,Nat.cast_zero,zero_mul]
    exact (sub_nonpos.mpr hδ).trans (cost_pos _ _)

private lemma edge_starts {ψ : F2 → ℂ} {S : Finset F2} (hS : ∀ x, x ∈ S ↔ ψ x ≠ 0)
    (u : F2) : ∀ x, edge ψ u x ≠ 0 ↔ x ∈ starts S u := by
  intro x
  simp only [edge, mul_ne_zero_iff, star_ne_zero, starts, Finset.mem_filter, hS]
  exact and_comm

private lemma eleven_cost {ψ : F2 → ℂ} {S : Finset F2} (hn : IsNormalized ψ)
    (hS : ∀ x, x ∈ S ↔ ψ x ≠ 0) (hs : S.card = 11) (hd : dispersed S)
    (hl : 1/11 ≤ P2 ψ) (hu : P2 ψ ≤ 57/500)
    {w : F2} (hw : w ≠ 0)
    (cap : ∀ u : F2, u ≠ 0 → ∀ x ∈ starts S u,
      ‖ψ (x+u)‖^2 * ‖ψ x‖^2 ≤ if u=w ∨ u= -w then capLargeEleven (P2 ψ)
        else capNormalEleven (P2 ψ)) :
    axis (P2 ψ) + 30*price (P2 ψ) - 2*discount (P2 ψ) ≤ purity ψ := by
  have hs₁ : ∀ u ∈ Finset.univ.erase (0 : F2),
      (useful S u : ℝ)*price (P2 ψ) -
        (if u=w ∨ u= -w then discount (P2 ψ) else 0) ≤
        cost (edge ψ u) (average (P2 ψ)) := by
    intro u hmem
    have he := edge_starts hS u
    have hk : ∀ x ∈ starts S u, ‖edge ψ u x‖^2 ≤
        if u=w ∨ u= -w then capLargeEleven (P2 ψ) else capNormalEleven (P2 ψ) := by
      intro x hx
      simp only [edge, norm_mul, norm_star, mul_pow]
      exact cap u (Finset.mem_erase.mp hmem).1 x hx
    by_cases hw' : u=w ∨ u= -w
    · simp only [if_pos hw'] at hk ⊢
      obtain ⟨h₁,h₂,h₃,h₄,h₅⟩ := adjusted_prices (P2 ψ)
      exact useful_cost he hk (by unfold capLargeEleven average; linarith) hl
        (discount_pos hu) h₁ h₂ h₃ h₄ h₅
    · simp only [if_neg hw'] at hk ⊢
      have h := usual_price (P2 ψ)
      have hz := sq_nonneg (average (P2 ψ)-capNormalEleven (P2 ψ))
      exact useful_cost he hk (by unfold capNormalEleven average; linarith) hl le_rfl
        (by linarith only [h,hz]) (by linarith only [h,hz]) (by linarith only [h])
        (by linarith only [h,hz]) (by linarith only [h])
  have hs₂ := Finset.sum_le_sum hs₁
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, count_signs hw] at hs₂
  have htotal : (30:ℝ) ≤ ∑ u ∈ Finset.univ.erase (0:F2), (useful S u : ℝ) := by
    exact_mod_cast usefulness_count hs hd
  rw [variance_decomposition hn]
  linarith only [hs₂,mul_le_mul_of_nonneg_right htotal (price_pos hu)]

/-- A uniform bound for arbitrary phases and weights on eleven sites. -/
theorem eleven_site_bound {ψ : F2 → ℂ} (hn : IsNormalized ψ)
    {S : Finset F2} (hS : ∀ x, x ∈ S ↔ ψ x ≠ 0) (hs : S.card = 11) :
    (7841/100000 : ℝ) ≤ purity ψ := by
  by_contra! ht
  have gone (x : F2) (hx : x ∉ S) : ψ x = 0 :=
    Classical.byContradiction fun h => hx ((hS x).mpr h)
  have ha : (∑ x ∈ S, ‖ψ x‖^2) = 1 := by
    refine Eq.trans (Finset.sum_subset (Finset.subset_univ S) ?_) hn
    exact fun x _ hx => by simp [gone x hx]
  have hb : (∑ x ∈ S, (‖ψ x‖^2)^2) = P2 ψ := by
    refine Finset.sum_subset (Finset.subset_univ S) ?_
    exact fun x _ hx => by simp [gone x hx]
  have hlo : (1/11 : ℝ) ≤ P2 ψ := by
    have h : (∑ x ∈ S, ‖ψ x‖^2)^2 ≤ (S.card : ℝ) * ∑ x ∈ S, (‖ψ x‖^2)^2 :=
      sq_sum_le_card_mul_sum_sq
    rw [ha, hs, hb] at h
    push_cast at h
    linarith
  have hu : P2 ψ ≤ (57/500 : ℝ) := by
    have hh : Q ψ ≤ purity ψ := by
      rw [purity_eq_gowers]
      exact le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ =>
        Finset.sum_nonneg fun _ _ => sq_nonneg _)
    by_contra h
    nlinarith only [Q_ge_of_P2 ψ hn, hh, h, ht, sq_nonneg (P2 ψ-57/500)]
  have hd : dispersed S := by
    apply near_min_dispersed hu ha hb (fun u => cost (edge ψ u) (average (P2 ψ)))
    · intro u
      have he : mass (edge ψ u) =
          ∑ x ∈ starts S u, ‖ψ (x+u)‖^2 * ‖ψ x‖^2 := by
        rw [mass_restrict (edge_starts hS u)]
        simp only [edge,norm_mul,norm_star,mul_pow]
      unfold cost average
      rw [he]
      exact le_add_of_nonneg_left (spread_nonneg _)
    · rw [variance_decomposition hn] at ht
      exact ht
  obtain ⟨w,hw,hcap⟩ := pair_capsEleven hs ha (fun x => sq_nonneg (‖ψ x‖)) hb
  exact (not_lt_of_ge ((eleven_margin _).le.trans
    (eleven_cost hn hS hs hd hlo hu hw hcap))) ht

end SmallShifts

theorem OMA.solution : OMA.R_two_ququint_maximal_stabilizer_entropy_R1_H2_R1_H1_R1.H2 := by
  classical
  intro ψ hn hlo hhi _ _ _ _ _ _ _
  let S := Finset.univ.filter fun x => ψ x ≠ 0
  have hS : ∀ x, x ∈ S ↔ ψ x ≠ 0 := by simp [S]
  change 10 ≤ S.card at hlo
  change S.card ≤ 11 at hhi
  rcases (show S.card = 10 ∨ S.card = 11 by omega) with h|h
  · exact le_trans (by norm_num : (49/625:ℝ) ≤ 7844/100000)
      (SmallShifts.ten_site_bound hn hS h)
  · exact le_trans (by norm_num : (49/625:ℝ) ≤ 7841/100000)
      (SmallShifts.eleven_site_bound hn hS h)

