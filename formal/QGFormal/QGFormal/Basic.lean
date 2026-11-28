import Mathlib

/-!
# Logical cores of the finiteness analysis

Machine-checked statements used in the manuscript
"On the finiteness of the Hilbert space in the null-cone quantization of gravity:
edge modes and zero-point focusing".

Each statement is elementary.  The file verifies the inference steps on which the
critique of arXiv:2611.34924v1 rests.  It does not formalize the analytic inputs
(form inequalities, direct integral decompositions, Williamson's theorem).

* `finite_of_summable_of_le`           (Lemma 1, scalar form)
* `card_mul_le_sum`                    (Lemma 1, bound on the number of terms)
* `finite_of_summable_diagonal`        (Lemma 1, for a family of unit vectors)
* `finiteDimensional_of_summable_diagonal_hilbertBasis` (Lemma 1, dimension statement)
* `not_summable_diagonal_of_infinite`  (contrapositive used in Section 3)
* `not_finiteDimensional_of_orthonormal_nat`
* `range_not_finiteDimensional_of_commuting_orbit`  (last step of Corollary 2)
* `phase_integral_zero`                (orthogonality integral of the phase family)
* arithmetic identities for the logarithmic coefficient of Section 5.3 of the source
-/

open Filter
open scoped InnerProductSpace

namespace QG

/-- **Lemma 1 (scalar form).** A summable real family that is bounded below by a
positive constant has a finite index set. -/
theorem finite_of_summable_of_le {ι : Type*} (f : ι → ℝ) (c : ℝ) (hc : 0 < c)
    (hf : ∀ i, c ≤ f i) (hs : Summable f) : Finite ι := by
  have h0 : Tendsto f cofinite (nhds 0) := hs.tendsto_cofinite_zero
  have hev : ∀ᶠ i in cofinite, f i < c := h0.eventually (gt_mem_nhds hc)
  have hfin : {i | ¬ f i < c}.Finite := by
    simpa [Filter.eventually_cofinite] using hev
  have huniv : {i | ¬ f i < c} = Set.univ := by
    ext i
    simpa using hf i
  rw [huniv] at hfin
  exact Set.finite_univ_iff.mp hfin

/-- **Lemma 1 (bound).** For a finite family bounded below by `c`, the number of
terms times `c` is at most the sum. -/
theorem card_mul_le_sum {ι : Type*} [Fintype ι] (f : ι → ℝ) (c : ℝ)
    (hf : ∀ i, c ≤ f i) : (Fintype.card ι : ℝ) * c ≤ ∑ i, f i := by
  have h := Finset.card_nsmul_le_sum Finset.univ f c (fun i _ => hf i)
  simpa [nsmul_eq_mul] using h

variable {𝕜 E : Type*} [RCLike 𝕜] [NormedAddCommGroup E] [InnerProductSpace 𝕜 E]

/-- **Lemma 1 (Hilbert-space form).** Let `T` be any map with
`c ‖x‖² ≤ Re ⟪x, T x⟫` for some `c > 0`.  If the diagonal sum of `T` over a
family of unit vectors is summable, the family is finite.  In particular a
weight operator bounded below by a positive constant has a convergent trace
only on a finite-dimensional space. -/
theorem finite_of_summable_diagonal {ι : Type*} (T : E → E) (v : ι → E) (c : ℝ)
    (hc : 0 < c) (hT : ∀ x : E, c * ‖x‖ ^ 2 ≤ RCLike.re ⟪x, T x⟫_𝕜)
    (hv : ∀ i, ‖v i‖ = 1)
    (hs : Summable fun i => RCLike.re ⟪v i, T (v i)⟫_𝕜) : Finite ι := by
  refine finite_of_summable_of_le _ c hc (fun i => ?_) hs
  have h := hT (v i)
  simpa [hv i] using h

/-- **Lemma 1 (dimension statement).** If the diagonal sum of `T` over a Hilbert
basis is summable and `T` is bounded below by `c > 0`, the space is finite
dimensional. -/
theorem finiteDimensional_of_summable_diagonal_hilbertBasis {ι : Type*}
    (b : HilbertBasis ι 𝕜 E) (T : E → E) (c : ℝ) (hc : 0 < c)
    (hT : ∀ x : E, c * ‖x‖ ^ 2 ≤ RCLike.re ⟪x, T x⟫_𝕜)
    (hs : Summable fun i => RCLike.re ⟪b i, T (b i)⟫_𝕜) : FiniteDimensional 𝕜 E := by
  have hfin : Finite ι :=
    finite_of_summable_diagonal (𝕜 := 𝕜) T (fun i => b i) c hc hT
      (fun i => b.orthonormal.1 i) hs
  haveI : Fintype ι := Fintype.ofFinite ι
  exact Module.Basis.finiteDimensional_of_finite b.toOrthonormalBasis.toBasis

/-- Contrapositive of Lemma 1: on an infinite family of unit vectors the diagonal
sum of an operator bounded below by `c > 0` does not converge. -/
theorem not_summable_diagonal_of_infinite {ι : Type*} [Infinite ι] (T : E → E)
    (v : ι → E) (c : ℝ) (hc : 0 < c)
    (hT : ∀ x : E, c * ‖x‖ ^ 2 ≤ RCLike.re ⟪x, T x⟫_𝕜) (hv : ∀ i, ‖v i‖ = 1) :
    ¬ Summable fun i => RCLike.re ⟪v i, T (v i)⟫_𝕜 := fun hs =>
  (finite_of_summable_diagonal (𝕜 := 𝕜) T v c hc hT hv hs).false

/-- An orthonormal sequence cannot live in a finite-dimensional space. -/
theorem not_finiteDimensional_of_orthonormal_nat (v : ℕ → E) (hv : Orthonormal 𝕜 v) :
    ¬ FiniteDimensional 𝕜 E := by
  intro h
  have hli : LinearIndependent 𝕜 v := hv.linearIndependent
  exact (hli.finite).false

/-- **Algebraic core of Theorem 2.** Let `P` be a linear map (the spectral
projection of the clock), `W n` linear maps commuting with `P` (functions of an
observable that commutes with the clock), and `ψ` a vector fixed by `P`.  If the
orbit `n ↦ W n ψ` is orthonormal, the range of `P` is infinite dimensional. -/
theorem range_not_finiteDimensional_of_commuting_orbit (P : E →ₗ[𝕜] E)
    (W : ℕ → E →ₗ[𝕜] E) (ψ : E) (hPψ : P ψ = ψ)
    (hcomm : ∀ n x, P (W n x) = W n (P x))
    (horth : Orthonormal 𝕜 fun n => W n ψ) :
    ¬ FiniteDimensional 𝕜 (LinearMap.range P) := by
  let w : ℕ → LinearMap.range P := fun n => ⟨W n ψ, ⟨W n ψ, by rw [hcomm, hPψ]⟩⟩
  have hw : Orthonormal 𝕜 w := by
    classical
    rw [orthonormal_iff_ite] at horth ⊢
    intro i j
    have := horth i j
    simpa [w, Submodule.coe_inner] using this
  exact not_finiteDimensional_of_orthonormal_nat w hw

/-- The orthogonality integral behind the phase family `Ψ_n = exp(2π i n F) ψ`. -/
theorem phase_integral_zero (k : ℤ) (hk : k ≠ 0) :
    ∫ s in (0 : ℝ)..1, Complex.exp ((2 * Real.pi * Complex.I * k) * s) = 0 := by
  have hc : (2 * Real.pi * Complex.I * k : ℂ) ≠ 0 := by
    have hpi : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
    have hk' : (k : ℂ) ≠ 0 := by exact_mod_cast hk
    simp [hpi, hk', Complex.I_ne_zero]
  rw [integral_exp_mul_complex hc]
  have h1 : Complex.exp (2 * Real.pi * Complex.I * k) = 1 := by
    have := Complex.exp_int_mul_two_pi_mul_I k
    simpa [mul_comm, mul_left_comm, mul_assoc] using this
  simp [h1]

/-! ### Arithmetic of the logarithmic coefficient (source eqs. (5.61), (5.68), (5.69)) -/

/-- (5.68): `q = 257/302` is the solution of `q/(1-q) = 2 (106/45 + 1/2)`. -/
theorem q_value : (257 / 302 : ℚ) / (1 - 257 / 302) = 2 * (106 / 45 + 1 / 2) := by norm_num

/-- (5.69): the fixed-mass coefficient. -/
theorem fixed_mass_coefficient :
    (257 / 302 : ℚ) / (2 * (1 - 257 / 302)) - 1 / 2 = 106 / 45 := by norm_num

/-- (5.67c): the heat-kernel bookkeeping `(53/45) (4π)⁻² (8π · 8π) (1/2) = 106/45`
after cancelling `π²`. -/
theorem heat_kernel_bookkeeping : (53 / 45 : ℚ) * (64 / 16) * (1 / 2) = 106 / 45 := by norm_num

/-- (5.61): `q = x² (2 - q)` gives `q = 2x²/(1+x²)`. -/
theorem q_of_x (x q : ℝ) (h : q = x ^ 2 * (2 - q)) : q = 2 * x ^ 2 / (1 + x ^ 2) := by
  have hpos : (1 + x ^ 2) ≠ 0 := by positivity
  field_simp
  nlinarith [h]

/-- Power-law weights: if the thermal weight density in the dimensionless area is
`s^p` on `[0, s⋆]`, the mean is `(p+1)/(p+2) · s⋆`.  With `p + 1 = 257/90` this gives
`⟨s⟩/s⋆ = 257/347`, the value implied by (5.61) and (5.68). -/
theorem mean_area_fraction : ((257 / 90 : ℚ)) / (257 / 90 + 1) = 257 / 347 := by norm_num

theorem x_sq_from_q : (257 / 302 : ℚ) / (2 - 257 / 302) = 257 / 347 := by norm_num

end QG
