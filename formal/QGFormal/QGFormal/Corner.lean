import Mathlib

/-!
# Elementary steps of the corner cell model

Machine-checked statements used in the Section "A test: joint restriction of the corner pair"
of the manuscript.  Each statement is elementary.  The analytic inputs (the trace formula for
the time- and band-limiting operator, the Paley-Wiener argument, the Chernoff bound on the
volume of the clock region) are not formalized.

* `trace_count_le_exp`            the trace count `x^n/n!` is at most `e^x` for every `n`
* `pow_div_le_exp_div_e`          `(c/n)^n ≤ exp (c/e)`
* `unit_box_subset_clock_region`  the clock region contains the unit box
* `clock_region_total_le`         the clock bound implies the bound on the total area
* `integer_cells_excluded`        integer areas: no nonzero configuration beyond `n = x`
* `zero_one_cells_saturate`       integer areas: cells of area zero or one are allowed at `n ≤ x`
* `choose_le_four_pow`            integer areas: at most `4^N` configurations for `n ≤ N`
* `integer_weight_fixed_point`    `1/(e^a - 1) = 1` at `a = log 2`
-/

open Finset

namespace QG

/-- The trace count of `n` cells, `x^n/n!`, is bounded by `e^x` uniformly in `n`. -/
theorem trace_count_le_exp (x : ℝ) (hx : 0 ≤ x) (n : ℕ) :
    x ^ n / (n.factorial : ℝ) ≤ Real.exp x :=
  Real.pow_div_factorial_le_exp x hx n

/-- `(c/n)^n ≤ exp (c/e)` for `c ≥ 0` and `n ≥ 1`.  With `c = v⋆ x` this bounds the trace
count of the clock region uniformly in the number of cells. -/
theorem pow_div_le_exp_div_e (c : ℝ) (hc : 0 ≤ c) (n : ℕ) (hn : 0 < n) :
    (c / n) ^ n ≤ Real.exp (c / Real.exp 1) := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have he : 0 < Real.exp 1 := Real.exp_pos 1
  have hy0 : 0 ≤ c / n := div_nonneg hc hn'.le
  have key : c / n ≤ Real.exp (c / n / Real.exp 1) := by
    have h := Real.add_one_le_exp (c / n / Real.exp 1 - 1)
    have h2 : Real.exp (c / n / Real.exp 1 - 1)
        = Real.exp (c / n / Real.exp 1) / Real.exp 1 := by
      rw [Real.exp_sub]
    rw [h2] at h
    have h3 : c / n / Real.exp 1 ≤ Real.exp (c / n / Real.exp 1) / Real.exp 1 := by linarith
    have h4 := mul_le_mul_of_nonneg_right h3 he.le
    rwa [div_mul_cancel₀ _ he.ne', div_mul_cancel₀ _ he.ne'] at h4
  calc (c / n) ^ n ≤ (Real.exp (c / n / Real.exp 1)) ^ n := pow_le_pow_left₀ hy0 key n
    _ = Real.exp (n * (c / n / Real.exp 1)) := by rw [← Real.exp_nat_mul]
    _ = Real.exp (c / Real.exp 1) := by
        congr 1
        field_simp

/-- `0 ≤ t ≤ 1` implies `t ≤ √t`. -/
theorem le_sqrt_of_le_one (t : ℝ) (h0 : 0 ≤ t) (h1 : t ≤ 1) : t ≤ Real.sqrt t := by
  have hs : Real.sqrt t ≤ 1 := by
    have := Real.sqrt_le_sqrt h1
    simpa using this
  have hsq : Real.sqrt t * Real.sqrt t = t := Real.mul_self_sqrt h0
  nlinarith [Real.sqrt_nonneg t]

/-- `1 ≤ x` implies `√x ≤ x`. -/
theorem sqrt_le_self_of_one_le (x : ℝ) (hx : 1 ≤ x) : Real.sqrt x ≤ x := by
  have h0 : 0 ≤ x := by linarith
  have hsq : Real.sqrt x * Real.sqrt x = x := Real.mul_self_sqrt h0
  have h1 : 1 ≤ Real.sqrt x := by
    have := Real.sqrt_le_sqrt hx
    simpa using this
  nlinarith

/-- The clock region `∑ t ≤ ∑ √t` contains the unit box. -/
theorem unit_box_subset_clock_region {ι : Type*} (s : Finset ι) (t : ι → ℝ)
    (h : ∀ i ∈ s, 0 ≤ t i ∧ t i ≤ 1) : ∑ i ∈ s, t i ≤ ∑ i ∈ s, Real.sqrt (t i) :=
  Finset.sum_le_sum fun i hi => le_sqrt_of_le_one (t i) (h i hi).1 (h i hi).2

/-- The clock bound implies the bound on the total: `∑ t ≤ ∑ √t` gives `∑ t ≤ n`. -/
theorem clock_region_total_le {ι : Type*} (s : Finset ι) (t : ι → ℝ)
    (h0 : ∀ i ∈ s, 0 ≤ t i) (h : ∑ i ∈ s, t i ≤ ∑ i ∈ s, Real.sqrt (t i)) :
    ∑ i ∈ s, t i ≤ (s.card : ℝ) := by
  have hS0 : 0 ≤ ∑ i ∈ s, t i := Finset.sum_nonneg h0
  have hcs : (∑ i ∈ s, Real.sqrt (t i)) ^ 2 ≤ (s.card : ℝ) * ∑ i ∈ s, Real.sqrt (t i) ^ 2 :=
    sq_sum_le_card_mul_sum_sq
  have hsq : ∑ i ∈ s, Real.sqrt (t i) ^ 2 = ∑ i ∈ s, t i :=
    Finset.sum_congr rfl fun i hi => Real.sq_sqrt (h0 i hi)
  rw [hsq] at hcs
  have hle : (∑ i ∈ s, t i) ^ 2 ≤ (∑ i ∈ s, Real.sqrt (t i)) ^ 2 := pow_le_pow_left₀ hS0 h 2
  have hc0 : (0 : ℝ) ≤ s.card := Nat.cast_nonneg _
  by_contra hlt
  push Not at hlt
  nlinarith

/-- Integer cell areas with clock constant `c < 1` (more cells than quanta) admit only the
configuration in which every cell has area zero. -/
theorem integer_cells_excluded {ι : Type*} (s : Finset ι) (m : ι → ℕ) (c : ℝ)
    (hc0 : 0 ≤ c) (hc1 : c < 1)
    (h : ∑ i ∈ s, (m i : ℝ) ≤ c * ∑ i ∈ s, Real.sqrt (m i)) : ∀ i ∈ s, m i = 0 := by
  by_contra hne
  push Not at hne
  obtain ⟨j, hj, hmj⟩ := hne
  have term : ∀ i ∈ s, c * Real.sqrt (m i) ≤ (m i : ℝ) := by
    intro i _
    rcases Nat.eq_zero_or_pos (m i) with h0 | hpos
    · simp [h0]
    · have h1 : (1 : ℝ) ≤ m i := by exact_mod_cast hpos
      have hsq := sqrt_le_self_of_one_le (m i : ℝ) h1
      have hsn := Real.sqrt_nonneg (m i : ℝ)
      nlinarith
  have strict : c * Real.sqrt (m j) < (m j : ℝ) := by
    have hpos : 0 < m j := Nat.pos_of_ne_zero hmj
    have h1 : (1 : ℝ) ≤ m j := by exact_mod_cast hpos
    have hsq := sqrt_le_self_of_one_le (m j : ℝ) h1
    have hsp : 0 < Real.sqrt (m j : ℝ) := Real.sqrt_pos.mpr (by linarith)
    nlinarith
  have hlt : ∑ i ∈ s, c * Real.sqrt (m i) < ∑ i ∈ s, (m i : ℝ) :=
    Finset.sum_lt_sum term ⟨j, hj, strict⟩
  rw [← Finset.mul_sum] at hlt
  linarith

/-- Integer cell areas equal to zero or one saturate the clock bound with constant one.
They are therefore allowed whenever the number of cells does not exceed the number of quanta. -/
theorem zero_one_cells_saturate {ι : Type*} (s : Finset ι) (m : ι → ℕ)
    (h : ∀ i ∈ s, m i = 0 ∨ m i = 1) :
    ∑ i ∈ s, (m i : ℝ) = ∑ i ∈ s, Real.sqrt (m i) := by
  apply Finset.sum_congr rfl
  intro i hi
  rcases h i hi with h0 | h1
  · simp [h0]
  · simp [h1]

/-- The number of ways to place at most `N` quanta in `n ≤ N` cells is at most `4^N`. -/
theorem choose_le_four_pow (N n : ℕ) (h : n ≤ N) : (N + n).choose n ≤ 4 ^ N := by
  calc (N + n).choose n ≤ 2 ^ (N + n) := Nat.choose_le_two_pow _ _
    _ ≤ 2 ^ (N + N) := Nat.pow_le_pow_right (by norm_num) (by omega)
    _ = 4 ^ N := by
        rw [← two_mul, pow_mul]
        norm_num

/-- The weight of one cell with integer area, `1/(e^a - 1)`, equals one at `a = log 2`. -/
theorem integer_weight_fixed_point : 1 / (Real.exp (Real.log 2) - 1) = (1 : ℝ) := by
  rw [Real.exp_log (by norm_num)]
  norm_num

end QG
