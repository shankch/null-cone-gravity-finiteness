import Mathlib

/-!
# Elementary steps of the trace model (Section 8 of the manuscript)

Machine-checked statements used in Section 8 ("A crossed product reading of the framework: a finite trace") of the manuscript.
Each statement is elementary.  The analytic inputs (the theorem of Takesaki on crossed products,
the Bisognano-Wichmann property, the Cardy formula) are not formalized.

* `unruh_times_boost_charge`     `2π · A/(8πG) = A/(4G)`
* `free_area_ge_corner_area`     the free area density is at least the corner area density
* `free_area_excess_factor`      factorization used in the exact first law of the free area
* `twisted_transformation_jet`   transformation law of `T_b = -p q' + a q'' + b p'` (jet identity)
* `untwisted_no_central_term`    the same law at `b = 0` has no central term
* `corner_commutator_vanishes`   `[f,g]'` vanishes where `f` and `g` vanish
* `sugawara_jet`                 transformation law of the twisted Sugawara density (jet identity)
* `cardy_btz`                    Cardy formula with `c = 3ℓ/2G` gives `2π r₊/4G`
* `cardy_sugawara`               Cardy formula with `c = 6kq²`, `L₀ = J²/k` gives `2π q J`
* `trace_one_cell`               `∫₀ˢ eᵗ dt = eˢ - 1`
* `trace_integrand_le`           `eᵗ tⁿ ≤ eˢ sⁿ` for `0 ≤ t ≤ s`
* `resolution_correction_le_one` `(1 + log r)/r ≤ 1` for `r > 0`
* `thermal_mean_lt`              `n s/(n+1) < s`
* `energy_sign`                  sign of `1/β² - 1`
-/

namespace QG2

open Real

/-- The Unruh factor `2π` times the boost charge `A/(8πG)` is `A/(4G)`. -/
theorem unruh_times_boost_charge (A G : ℝ) (hG : 0 < G) :
    2 * π * (A / (8 * π * G)) = A / (4 * G) := by
  have hpi : π ≠ 0 := Real.pi_ne_zero
  have hG' : G ≠ 0 := ne_of_gt hG
  field_simp
  ring

/-- With the cap at `ε ρ` and the clock reading `u ≥ (1-ε) ρ`, the free area density
`(ε ρ + u)²` is at least the corner area density `ρ²`. -/
theorem free_area_ge_corner_area (eps rho u : ℝ) (hr : 0 ≤ rho)
    (hu : (1 - eps) * rho ≤ u) : rho ^ 2 ≤ (eps * rho + u) ^ 2 := by
  have h1 : rho ≤ eps * rho + u := by nlinarith
  have h2 : 0 ≤ eps * rho + u := le_trans hr h1
  nlinarith

/-- Factorization behind the exact first law: if `ρ_f - ρ = I` then
`ρ_f² - ρ² = (2ρ I) · (ρ_f + ρ)/(2ρ)`. -/
theorem free_area_excess_factor (rho rhof I : ℝ) (hr : 0 < rho) (h : rhof - rho = I) :
    rhof ^ 2 - rho ^ 2 = (2 * rho * I) * ((rhof + rho) / (2 * rho)) := by
  have hr' : rho ≠ 0 := ne_of_gt hr
  subst h
  field_simp
  ring

/-- Jet form of the transformation law.  With `δq = -(g q' + b g')` and
`δp = -((g p)' + a g'')`, the density `T = -p q' + a q'' + b p'` changes by
`-(g T' + 2 g' T) - 2ab g'''`.  The variables `q1 q2 q3` stand for the derivatives of `q`,
`p0 p1 p2` for `p` and its derivatives, `g0 … g3` for `g` and its derivatives. -/
theorem twisted_transformation_jet (a b q1 q2 q3 p0 p1 p2 g0 g1 g2 g3 : ℝ) :
    (-(-(g1 * p0 + g0 * p1 + a * g2)) * q1
        - p0 * (-(g1 * q1 + g0 * q2 + b * g2))
        + a * (-(g2 * q1 + 2 * g1 * q2 + g0 * q3 + b * g3))
        + b * (-(g2 * p0 + 2 * g1 * p1 + g0 * p2 + a * g3)))
      = -(g0 * (-p1 * q1 - p0 * q2 + a * q3 + b * p2)
          + 2 * g1 * (-p0 * q1 + a * q2 + b * p1))
        - 2 * a * b * g3 := by
  ring

/-- At `b = 0` the transformation law has no central term, for every `a`. -/
theorem untwisted_no_central_term (a q1 q2 q3 p0 p1 g0 g1 g2 : ℝ) :
    (-(-(g1 * p0 + g0 * p1 + a * g2)) * q1
        - p0 * (-(g1 * q1 + g0 * q2))
        + a * (-(g2 * q1 + 2 * g1 * q2 + g0 * q3)))
      = -(g0 * (-p1 * q1 - p0 * q2 + a * q3) + 2 * g1 * (-p0 * q1 + a * q2)) := by
  ring

/-- The derivative of the commutator `f g' - g f'` is `f g'' - g f''`.  It vanishes at a point
where `f` and `g` vanish.  (`f0 g0` are the values, `f2 g2` the second derivatives.) -/
theorem corner_commutator_vanishes (f0 g0 f2 g2 : ℝ) (hf : f0 = 0) (hg : g0 = 0) :
    f0 * g2 - g0 * f2 = 0 := by
  rw [hf, hg]; ring

/-- Jet form of the transformation law of the twisted Sugawara density `T = (2π/k) J² + q J'`
under `δJ = (g J)' - (k q/4π) g''`: the central term is `-(6 k q²/(24π)) g'''`. -/
theorem sugawara_jet (k q J0 J1 J2 g0 g1 g2 g3 : ℝ) (hk : k ≠ 0) :
    (2 * π / k) * (2 * J0 * (g1 * J0 + g0 * J1 - (k * q / (4 * π)) * g2))
        + q * (g2 * J0 + 2 * g1 * J1 + g0 * J2 - (k * q / (4 * π)) * g3)
      = g0 * ((2 * π / k) * (2 * J0 * J1) + q * J2)
        + 2 * g1 * ((2 * π / k) * J0 ^ 2 + q * J1)
        - (6 * k * q ^ 2 / (24 * π)) * g3 := by
  have hpi : π ≠ 0 := Real.pi_ne_zero
  field_simp
  ring

/-- Cardy formula for the BTZ black hole with the Brown-Henneaux central charge
`c = 3ℓ/(2G)`, `L₀ = (r₊+r₋)²/(16Gℓ)`, `L̄₀ = (r₊-r₋)²/(16Gℓ)`:
the entropy is `2π r₊/(4G)`. -/
theorem cardy_btz (G ell rp rm : ℝ) (hG : 0 < G) (hl : 0 < ell) (hm : 0 ≤ rm) (h : rm ≤ rp) :
    2 * π * Real.sqrt ((3 * ell / (2 * G)) * ((rp + rm) ^ 2 / (16 * G * ell)) / 6)
      + 2 * π * Real.sqrt ((3 * ell / (2 * G)) * ((rp - rm) ^ 2 / (16 * G * ell)) / 6)
      = 2 * π * rp / (4 * G) := by
  have hG' : G ≠ 0 := ne_of_gt hG
  have hl' : ell ≠ 0 := ne_of_gt hl
  have h1 : (3 * ell / (2 * G)) * ((rp + rm) ^ 2 / (16 * G * ell)) / 6 = ((rp + rm) / (8 * G)) ^ 2 := by
    field_simp; ring
  have h2 : (3 * ell / (2 * G)) * ((rp - rm) ^ 2 / (16 * G * ell)) / 6 = ((rp - rm) / (8 * G)) ^ 2 := by
    field_simp; ring
  have p1 : 0 ≤ (rp + rm) / (8 * G) := by
    apply div_nonneg <;> nlinarith
  have p2 : 0 ≤ (rp - rm) / (8 * G) := by
    apply div_nonneg <;> nlinarith
  rw [h1, h2, Real.sqrt_sq p1, Real.sqrt_sq p2]
  field_simp
  ring

/-- Cardy formula for a twisted Sugawara generator: with `c = 6 k q²` and `L₀ = J²/k`
the entropy `2π √(c L₀/6)` equals `2π q J`.  The level `k` cancels. -/
theorem cardy_sugawara (k q J : ℝ) (hk : 0 < k) (hq : 0 ≤ q) (hJ : 0 ≤ J) :
    2 * π * Real.sqrt ((6 * k * q ^ 2) * (J ^ 2 / k) / 6) = 2 * π * q * J := by
  have hk' : k ≠ 0 := ne_of_gt hk
  have h1 : (6 * k * q ^ 2) * (J ^ 2 / k) / 6 = (q * J) ^ 2 := by
    field_simp
  rw [h1, Real.sqrt_sq (mul_nonneg hq hJ)]
  ring

/-- One cell: the trace of the area projection is `∫₀ˢ eᵗ dt = eˢ - 1`. -/
theorem trace_one_cell (s : ℝ) : ∫ t in (0:ℝ)..s, Real.exp t = Real.exp s - 1 := by
  rw [integral_exp, Real.exp_zero]

/-- Integrand bound behind `τ_n(s) ≤ eˢ sⁿ/(n-1)!`. -/
theorem trace_integrand_le (n : ℕ) (t s : ℝ) (ht : 0 ≤ t) (hts : t ≤ s) :
    Real.exp t * t ^ n ≤ Real.exp s * s ^ n := by
  have h1 : Real.exp t ≤ Real.exp s := Real.exp_le_exp.mpr hts
  have h2 : t ^ n ≤ s ^ n := pow_le_pow_left₀ ht hts n
  have h3 : 0 ≤ t ^ n := pow_nonneg ht n
  have h4 : 0 ≤ Real.exp s := (Real.exp_pos s).le
  exact mul_le_mul h1 h2 h3 h4

/-- The resolution correction `(1 + log r)/r` is at most one. -/
theorem resolution_correction_le_one (r : ℝ) (hr : 0 < r) : (1 + Real.log r) / r ≤ 1 := by
  rw [div_le_one hr]
  have := Real.log_le_sub_one_of_pos hr
  linarith

/-- Mean area of the state proportional to `e^{-ŝ}` on the area projection. -/
theorem thermal_mean_lt (n : ℕ) (s : ℝ) (hs : 0 < s) : (n : ℝ) * s / ((n : ℝ) + 1) < s := by
  have hn : (0:ℝ) < (n : ℝ) + 1 := by positivity
  rw [div_lt_iff₀ hn]
  nlinarith

/-- Sign of the energy density of the state `ρ^β`: positive for `β < 1`, negative for `β > 1`,
zero at `β = 1`. -/
theorem energy_sign (beta : ℝ) (hb : 0 < beta) :
    (beta < 1 → 0 < 1 / beta ^ 2 - 1) ∧ (1 < beta → 1 / beta ^ 2 - 1 < 0) ∧
      (beta = 1 → 1 / beta ^ 2 - 1 = 0) := by
  have hb2 : 0 < beta ^ 2 := by positivity
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_⟩
  · have : beta ^ 2 < 1 := by nlinarith
    have : 1 < 1 / beta ^ 2 := by rw [lt_div_iff₀ hb2]; linarith
    linarith
  · have : 1 < beta ^ 2 := by nlinarith
    have : 1 / beta ^ 2 < 1 := by rw [div_lt_one hb2]; exact this
    linarith
  · subst h; norm_num

end QG2
