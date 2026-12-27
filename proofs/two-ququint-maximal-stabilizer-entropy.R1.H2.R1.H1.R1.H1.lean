import OMAReductions.R_two_ququint_maximal_stabilizer_entropy_R1_H2_R1_H1_R1

-- Step two-ququint-maximal-stabilizer-entropy.R1.H2.R1.H1.R1.H1
-- Credit and references from the first merged proof
-- Credit: @PythonProgrammer77
-- Source: Fourier/Parseval and Gowers-U2 helper lemmas adapted from
--   https://github.com/lefttosolve2/open-math-agents/blob/main/reductions/two-ququint-maximal-stabilizer-entropy.R1.H2.R1.H1.R1.lean (@justinehler)
-- Uses note #3203813 (@retiredrats): support-9 pigeonhole and unique-difference argument.

-- Shorter proof and stronger support bounds
-- Credit: @retiredrats
-- The exact fourth-moment decomposition and its private prerequisites are
-- reproduced with credit to @justinehler from the parent reduction.
-- Source: https://github.com/lefttosolve2/open-math-agents/blob/30e497faa241c4f6858fab19fedfcfd12abce9f4/reductions/two-ququint-maximal-stabilizer-entropy.R1.H2.R1.H1.R1.lean (via LTS Wiki)
-- The proof below the Fourier section uses a unique directed difference
-- among two or three starts and an explicit quartic tangent inequality.
open OMA.S_two_ququint_maximal_stabilizer_entropy
open scoped BigOperators
namespace SupportNine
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

private lemma few_starts {S : Finset F2} (hs : S.card = 9) :
    ∃ u : F2, u ≠ 0 ∧ (starts S u).card ≤ 3 := by
  by_contra! h
  have hcards : ((Finset.univ : Finset F2).erase 0).card = 24 := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ]
    simp [F2]
  have hb : (∑ _u ∈ (Finset.univ : Finset F2).erase 0, (4 : ℕ)) ≤
      ∑ u ∈ (Finset.univ : Finset F2).erase 0, (starts S u).card := by
    refine Finset.sum_le_sum fun u hu => ?_
    exact h u (Finset.mem_erase.mp hu).1
  have he := count_starts S
  rw [← Finset.add_sum_erase Finset.univ (fun u => (starts S u).card)
    (Finset.mem_univ (0 : F2)), hs] at he
  simp only [Finset.sum_const, smul_eq_mul, hcards] at hb
  omega

private lemma twice_injective {a b : F2} (h : a+a=b+b) : a=b := by
  have aux : ∀ x y : ZMod 5, x+x=y+y → x=y := by decide
  funext i
  exact aux (a i) (b i) (congrFun h i)

private lemma one_midpoint {a b c : F2} (h : a+a=b+c) (k : b+b=a+c) : a=b := by
  have aux : ∀ x y z : ZMod 5, x+x=y+z → y+y=x+z → x=y := by decide
  funext i
  exact aux (a i) (b i) (c i) (congrFun h i) (congrFun k i)

private lemma good_pair {A : Finset F2} {a b c : F2}
    (hA : A = {a,b,c}) (hne : a ≠ b) (ha : a+a ≠ b+c) (hb : b+b ≠ a+c) :
    ∃ s : F2, s ≠ 0 ∧ ∃! x, x ∈ A ∧ x+s ∈ A := by
  subst A
  refine ⟨b-a, sub_ne_zero.mpr hne.symm, a, by simp, ?_⟩
  intro y hy
  obtain ⟨h₁,h₂⟩ := hy
  have hstep : ∀ z : F2, y+(b-a)=z → y+b=z+a := by
    intro z hz
    rw [← hz]
    abel
  simp only [Finset.mem_insert, Finset.mem_singleton] at h₁ h₂
  rcases h₁ with rfl | rfl | rfl
  · rfl
  · rcases h₂ with h | h | h
    · exact (hne (twice_injective (hstep a h).symm)).elim
    · exact add_left_cancel (hstep _ h)
    · exact (hb ((hstep c h).trans (add_comm _ _))).elim
  · rcases h₂ with h | h | h
    · exact (ha ((hstep a h).symm.trans (add_comm _ _))).elim
    · exact add_right_cancel ((hstep b h).trans (add_comm _ _))
    · exact (hne (add_left_cancel (hstep _ h)).symm).elim

/-- In a three-point progression use the two endpoints. Outside a progression
every directed difference is unique. The argument also allows two points. -/
private lemma unique_difference {A : Finset F2} (h₂ : 2 ≤ A.card) (h₃ : A.card ≤ 3) :
    ∃ s : F2, s ≠ 0 ∧ ∃! x, x ∈ A ∧ x+s ∈ A := by
  rcases (show A.card = 2 ∨ A.card = 3 by omega) with h | h
  · obtain ⟨a,b,hab,rfl⟩ := Finset.card_eq_two.mp h
    exact good_pair (a:=a) (b:=b) (c:=b) (by simp) hab
      (fun e => hab (twice_injective e)) (fun e => hab (add_right_cancel e).symm)
  obtain ⟨a,b,c,hab,hac,hbc,rfl⟩ := Finset.card_eq_three.mp h
  by_cases ha : a+a = b+c
  · refine good_pair (a:=b) (b:=c) (c:=a) ?_ hbc ?_ ?_
    · ext x; simp; tauto
    · intro e
      exact hab (one_midpoint ha (e.trans (add_comm _ _)))
    · intro e
      exact hac (one_midpoint (ha.trans (add_comm _ _)) (e.trans (add_comm _ _)))
  by_cases hb : b+b = a+c
  · refine good_pair (a:=a) (b:=c) (c:=b) ?_ hac ?_ ?_
    · ext x; simp; tauto
    · exact fun e => ha (e.trans (add_comm _ _))
    · intro e
      exact hbc (one_midpoint (hb.trans (add_comm _ _)) (e.trans (add_comm _ _)))
  exact good_pair rfl hab ha hb

/-- A normalized nine-point distribution has a sharply bounded
one-point deviation, by applying Cauchy to its other eight entries. -/
private lemma mass_constraints {ψ : F2 → ℂ} (hn : IsNormalized ψ)
    {S : Finset F2} (hS : ∀ x, x ∈ S ↔ ψ x ≠ 0) (hs : S.card = 9) :
    (1/9 : ℝ) ≤ P2 ψ ∧
    ∀ x ∈ S, (1-‖ψ x‖^2)^2 ≤ 8 * (P2 ψ - (‖ψ x‖^2)^2) := by
  have gone (x : F2) (hx : x ∉ S) : ψ x = 0 := by
    by_contra h
    exact hx ((hS x).mpr h)
  have ha : (∑ x ∈ S, ‖ψ x‖^2) = 1 := by
    refine Eq.trans (Finset.sum_subset (Finset.subset_univ S) ?_) hn
    exact fun x _ hx => by simp [gone x hx]
  have hb : (∑ x ∈ S, (‖ψ x‖^2)^2) = P2 ψ := by
    refine Finset.sum_subset (Finset.subset_univ S) ?_
    exact fun x _ hx => by simp [gone x hx]
  constructor
  · have h : (∑ x ∈ S, ‖ψ x‖^2)^2 ≤ (S.card : ℝ) * ∑ x ∈ S, (‖ψ x‖^2)^2 :=
      sq_sum_le_card_mul_sum_sq
    rw [ha, hs, hb] at h
    push_cast at h
    linarith
  intro x hx
  have h : (∑ y ∈ S.erase x, ‖ψ y‖^2)^2 ≤
      ((S.erase x).card : ℝ) * ∑ y ∈ S.erase x, (‖ψ y‖^2)^2 :=
    sq_sum_le_card_mul_sum_sq
  rw [Finset.sum_erase_eq_sub hx, Finset.sum_erase_eq_sub hx,
    Finset.card_erase_of_mem hx, ha, hb, hs] at h
  norm_num at h
  exact h

/-- Removing one nonzero autocorrelation before Cauchy gives a strict
obstruction to a small value at that shift. -/
private lemma corr_not_small {ψ : F2 → ℂ} (hn : IsNormalized ψ)
    (hc : (1/9 : ℝ) ≤ P2 ψ) (hd : Q ψ < (7841/100000 : ℝ)) {u : F2} (hu : u ≠ 0) :
    (13/80 : ℝ)^2 < autocorr ψ u := by
  let T := (Finset.univ : Finset F2).erase 0
  have huT : u ∈ T := Finset.mem_erase.mpr ⟨hu, Finset.mem_univ _⟩
  have ha : (∑ v ∈ T, autocorr ψ v) = 1 - P2 ψ := by
    dsimp [T]
    rw [Finset.sum_erase_eq_sub (Finset.mem_univ _), autocorr_sum ψ hn, autocorr_zero]
  have hcard : (T.erase u).card = 23 := by
    rw [Finset.card_erase_of_mem huT]
    change (Finset.univ.erase (0 : F2)).card - 1 = 23
    rw [card_univ_erase_zero]
  have hb : (∑ v ∈ T.erase u, autocorr ψ v)^2 ≤
      ((T.erase u).card : ℝ) * ∑ v ∈ T.erase u, autocorr ψ v ^ 2 :=
    sq_sum_le_card_mul_sum_sq
  rw [Finset.sum_erase_eq_sub huT, Finset.sum_erase_eq_sub huT,
    ha, hcard] at hb
  push_cast at hb
  change (P2 ψ)^2 + 2 * (∑ v ∈ T, autocorr ψ v ^ 2) < (7841/100000 : ℝ) at hd
  by_contra! h
  nlinarith only [hb, hc, hd, h, sq_nonneg (P2 ψ - 1/9),
    sq_nonneg (autocorr ψ u - (13/80)^2),
    sq_nonneg ((P2 ψ - 1/9) + (autocorr ψ u - (13/80)^2))]

private lemma no_single_start {ψ : F2 → ℂ} (hn : IsNormalized ψ)
    {S : Finset F2} (hS : ∀ x, x ∈ S ↔ ψ x ≠ 0) (hs : S.card = 9)
    (hc : P2 ψ < (57/500 : ℝ)) (hd : Q ψ < (7841/100000 : ℝ))
    {u : F2} (hu : u ≠ 0) :
    2 ≤ (starts S u).card := by
  obtain ⟨hl,he⟩ := mass_constraints hn hS hs
  have ht : ∀ x ∈ S, ‖ψ x‖^2 ≤ (13/80 : ℝ) := by
    intro x hx
    by_contra! h
    nlinarith only [he x hx, hc, h, sq_nonneg (‖ψ x‖^2 - 13/80)]
  have ha : autocorr ψ u = ∑ x ∈ starts S u, ‖ψ (x+u)‖^2 * ‖ψ x‖^2 := by
    symm
    refine Finset.sum_subset (Finset.subset_univ _) ?_
    intro x _ hx
    by_contra h
    obtain ⟨h₁,h₂⟩ := mul_ne_zero_iff.mp h
    apply hx
    refine Finset.mem_filter.mpr ⟨(hS x).mpr ?_, (hS _).mpr ?_⟩
    · intro hz; simp [hz] at h₂
    · intro hz; simp [hz] at h₁
  have hb : autocorr ψ u ≤ (starts S u).card * (13/80 : ℝ)^2 := by
    rw [ha, ← nsmul_eq_mul, ← Finset.sum_const]
    refine Finset.sum_le_sum fun x hx => ?_
    obtain ⟨h₁,h₂⟩ := Finset.mem_filter.mp hx
    rw [sq (13/80 : ℝ)]
    exact mul_le_mul (ht _ h₂) (ht _ h₁) (sq_nonneg _) (by norm_num)
  by_contra! h
  have hlo : ((starts S u).card : ℝ) ≤ 1 := by
    exact_mod_cast (show (starts S u).card ≤ 1 by omega)
  linarith [corr_not_small hn hl hd hu]

/-- Tangents to the two convex terms at 9/80 and 3/40 give a positive
quadratic remainder after the eight-point Cauchy bound. -/
private lemma quartic_margin {m c : ℝ} (h : (1-m)^2 ≤ 8*(c-m^2)) :
    (7841/100000 : ℝ) < (13*c^2-2*c+1)/12 + 4*m^4 := by
  have hp : 0 ≤ (m-3/40)^2 * ((m+3/40)^2 + 2*(3/40)^2) :=
    mul_nonneg (sq_nonneg _) (by positivity)
  nlinarith only [h, hp, sq_nonneg (c-9/80), sq_nonneg (m-601/8325)]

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

/-- Pay for a non-axial term at all four independent sign choices. -/
private lemma four_le (ψ : F2 → ℂ) {u s : F2} (hu : u ≠ 0) (hs : s ≠ 0) :
    Q ψ + 4 * moment ψ u s ≤ purity ψ := by
  let T := Finset.univ.erase (0 : F2)
  have ha : 2 * moment ψ u s ≤ ∑ v ∈ T, moment ψ v s := by
    refine twice_le (f := fun v => moment ψ v s) (fun _ => sq_nonneg _) ?_ hu
    intro v
    exact (moment_swap ψ (-v) s).trans ((moment_even ψ s v).trans (moment_swap ψ s v))
  have hb : (∑ v ∈ T, 2 * moment ψ v s) ≤ ∑ v ∈ T, ∑ w ∈ T, moment ψ v w := by
    refine Finset.sum_le_sum fun v _ => ?_
    exact twice_le (f := moment ψ v) (fun _ => sq_nonneg _) (moment_even ψ v) hs
  rw [← Finset.mul_sum] at hb
  rw [purity_eq_gowers]
  change Q ψ + 4 * moment ψ u s ≤ Q ψ + ∑ v ∈ T, ∑ w ∈ T, moment ψ v w
  linarith

/-- A single contributing parallelogram has no phase cancellation. -/
private lemma single_lower {ψ : F2 → ℂ} {S : Finset F2} (hS : ∀ x, x ∈ S ↔ ψ x ≠ 0)
    {m : ℝ} (hm : 0 ≤ m) (hmin : ∀ x ∈ S, m ≤ ‖ψ x‖^2)
    {u s : F2} (hun : ∃! x, x ∈ starts S u ∧ x+s ∈ starts S u) :
    m^4 ≤ moment ψ u s := by
  obtain ⟨x,hx,hunique⟩ := hun
  have hedge : ∀ y, edge ψ u y ≠ 0 ↔ y ∈ starts S u := by
    intro y
    simp only [edge, mul_ne_zero_iff, star_ne_zero, starts, Finset.mem_filter, hS]
    exact and_comm
  have he : ac (edge ψ u) s = edge ψ u (x+s) * star (edge ψ u x) := by
    refine Finset.sum_eq_single_of_mem x (Finset.mem_univ _) ?_
    intro y _ hne
    by_contra hn
    obtain ⟨ha,hb⟩ := mul_ne_zero_iff.mp hn
    exact hne (hunique y ⟨(hedge y).mp (star_ne_zero.mp hb), (hedge _).mp ha⟩)
  have hl : ∀ y ∈ starts S u, m^2 ≤ ‖edge ψ u y‖^2 := by
    intro y hy
    obtain ⟨h₁,h₂⟩ := Finset.mem_filter.mp hy
    simp only [edge, norm_mul, norm_star, mul_pow]
    rw [sq m]
    exact mul_le_mul (hmin _ h₂) (hmin _ h₁) hm (sq_nonneg _)
  unfold moment
  rw [he, norm_mul, norm_star, mul_pow, show m^4 = m^2*m^2 by ring]
  exact mul_le_mul (hl _ hx.2) (hl _ hx.1) (sq_nonneg _) (sq_nonneg _)

/-- Uniform strict margin for *every* normalized state on a support of size
nine. The auxiliary Fourier-basis and partial-trace hypotheses of H1 are
unnecessary. -/
theorem nine_site_bound {ψ : F2 → ℂ} (hn : IsNormalized ψ)
    {S : Finset F2} (hS : ∀ x, x ∈ S ↔ ψ x ≠ 0) (hs : S.card = 9) :
    (7841/100000 : ℝ) ≤ purity ψ := by
  have hbase := Q_ge_of_P2 ψ hn
  have hax : Q ψ ≤ purity ψ := by
    rw [purity_eq_gowers]
    exact le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ =>
      Finset.sum_nonneg fun _ _ => sq_nonneg _)
  by_contra! hbad
  have hd := lt_of_le_of_lt hax hbad
  have hc : P2 ψ < (57/500 : ℝ) := by
    by_contra! h
    nlinarith only [hbase, hd, h, sq_nonneg (P2 ψ - 57/500)]
  obtain ⟨u,hu,h₃⟩ := few_starts hs
  have h₂ := no_single_start hn hS hs hc hd hu
  obtain ⟨s,hne,hun⟩ := unique_difference h₂ h₃
  have hpos : S.Nonempty := Finset.card_pos.mp (by omega)
  obtain ⟨v,hv,hmin⟩ := Finset.exists_min_image S (fun x => ‖ψ x‖^2) hpos
  have hterm := single_lower hS (sq_nonneg (‖ψ v‖)) hmin hun
  have hsum := four_le ψ hu hne
  have hgap := quartic_margin ((mass_constraints hn hS hs).2 v hv)
  linarith only [hbase, hbad, hterm, hsum, hgap]

end SupportNine

theorem OMA.solution : OMA.R_two_ququint_maximal_stabilizer_entropy_R1_H2_R1_H1_R1.H1 := by
  intro ψ hn hs _ _ _ _ _ _ _
  have h := SupportNine.nine_site_bound hn
    (S := Finset.univ.filter fun x => ψ x ≠ 0) (by intro x; simp) hs
  exact le_trans (by norm_num : (49/625 : ℝ) ≤ 7841/100000) h

