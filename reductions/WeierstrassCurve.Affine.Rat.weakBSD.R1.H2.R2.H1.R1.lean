import OMAReductions.R_WeierstrassCurve_Affine_Rat_weakBSD_R1_H2_R2

-- Credit: @retiredrats
/-! Finite characters separating points of order two give a common bound for
all dyadic torsion layers. Only their restrictions to the order-two elements
need to separate them from zero. -/

namespace OMA.R_WeierstrassCurve_Affine_Rat_weakBSD_R1_H2_R2_H1_R1

/-- The order-two layer is finite (the statement proved in sibling PR #3742). -/
def H1 : Prop :=
  ∀ (E : WeierstrassCurve.Affine ℚ) [E.IsElliptic],
    Finite {x : E.tateShafarevich // (2 : ℕ) • x = 0}

/-- Each nonzero order-two class has nonzero image under some finite cyclic character. -/
def H2 : Prop :=
  ∀ (E : WeierstrassCurve.Affine ℚ) [E.IsElliptic] (x : E.tateShafarevich),
    x ≠ 0 → (2 : ℕ) • x = 0 → ∃ k : ℕ, ∃ χ : E.tateShafarevich →+ ZMod (2 ^ k), χ x ≠ 0

/-- A homomorphism that detects order-two elements detects every dyadic torsion layer. -/
private theorem detects_layers {A B : Type*} [AddCommGroup A] [AddCommGroup B]
    (f : A →+ B) (h : ∀ x : A, (2 : ℕ) • x = 0 → f x = 0 → x = 0)
    (n : ℕ) (x : A) (hx : (2 ^ n : ℕ) • x = 0) (hf : f x = 0) : x = 0 := by
  induction n generalizing x with
  | zero => simpa using hx
  | succ n ih =>
    apply h x _ hf
    apply ih (2 • x)
    · rwa [smul_smul, ← pow_succ]
    · simp [hf]

theorem main : H1 → H2 → OMA.R_WeierstrassCurve_Affine_Rat_weakBSD_R1_H2_R2.H1 := by
  intro hFinite hSeparate E _
  classical
  let A : Type := E.tateShafarevich
  let I := {x : A // x ≠ 0 ∧ (2 : ℕ) • x = 0}
  let : Finite {x : A // (2 : ℕ) • x = 0} := hFinite E
  let : Finite I := Finite.of_injective
    (fun x : I ↦ (⟨x.val, x.property.2⟩ : {x : A // (2 : ℕ) • x = 0}))
    (fun _ _ h ↦ Subtype.ext (congrArg (fun z : {x : A // (2 : ℕ) • x = 0} ↦ z.val) h))
  choose k χ hk using fun i : I ↦ hSeparate E i.val i.property.1 i.property.2
  let B := (i : I) → ZMod (2 ^ k i)
  let f : A →+ B := AddMonoidHom.pi χ
  have detects (x : A) (hx : (2 : ℕ) • x = 0) (hf : f x = 0) : x = 0 := by
    by_contra h
    let i : I := ⟨x, h, hx⟩
    exact hk i (congrFun hf i)
  refine ⟨Nat.card B, fun n ↦ Nat.card_le_card_of_injective
    (fun x : {x : A // (2 ^ n : ℕ) • x = 0} ↦ f x.val) ?_⟩
  intro x y h
  change f x.val = f y.val at h
  apply Subtype.ext
  exact sub_eq_zero.mp (detects_layers f detects n (x.val - y.val)
    (by rw [nsmul_sub, x.property, y.property, sub_zero])
    (by rw [map_sub, h, sub_self]))

end OMA.R_WeierstrassCurve_Affine_Rat_weakBSD_R1_H2_R2_H1_R1
