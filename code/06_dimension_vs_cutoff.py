"""
Dimension of the clock-selected radiative space as a function of the mode cutoff.

Model: linearized radiative data on the capped cone with fixed corner data, as in
04_clock_uv.py.  The clock obeys  u_bar/rho_S >= (1-eps) + Xhat  with
Xhat = sum_modes nu_k (n_k + 1/2).  By the min-max principle the number of
clock eigenvalues below l is at most
      D_up(N, J) = #{ occupation numbers n : sum_k nu_k (n_k + 1/2) <= Delta },
with Delta = l/rho_S - (1-eps).  D_up is finite for every cutoff and vanishes once
the zero-point value E0(N, J) exceeds Delta.

We evaluate log D_up with a Chernoff bound, which is tight to leading order, and
record its maximum over cutoffs.
Run: ~/projects/openolive/ops/capped 4 .venv/bin/python code/06_dimension_vs_cutoff.py
"""
import json
import numpy as np
from scipy import optimize

import clock_lib as lib

out = {}
Delta = 0.5


def log_Dup(nus_tilde, J, s, Delta):
    """Chernoff bound on log #{n : sum nu (n + 1/2) <= Delta} for 2 (J^2+2J-3) copies of the radial spectrum."""
    deg = 2 * (J * J + 2 * J - 3)
    nu = (16 * np.pi ** 2 / s) * nus_tilde
    E0 = deg * 0.5 * nu.sum()
    R = Delta - E0
    if R <= 0:
        return -np.inf, E0

    def phi(logb):
        b = np.exp(logb)
        return b * R - deg * np.sum(np.log1p(-np.exp(-b * nu)))

    r = optimize.minimize_scalar(phi, bounds=(-15.0, 25.0), method="bounded")
    return r.fun, E0


spectra = {N: lib.radial_spectrum(N) for N in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)}
print(f"lowest radial frequency nu~_1 for N=1: {spectra[1][0]:.5f}")

print(f"\nlog D_up(N, J) at s = 1e4, Delta = {Delta}  (rows N, columns J;  '--' means the space is empty)")
s = 1.0e4
Js = (2, 4, 8, 16, 32, 64, 128)
print("      " + "".join(f"J={J:<8d}" for J in Js))
grid = {}
for N in (1, 2, 4, 8, 16, 32):
    line = f"N={N:<3d} "
    for J in Js:
        val, E0 = log_Dup(spectra[N], J, s, Delta)
        grid[(N, J)] = val
        line += ("   --     " if not np.isfinite(val) else f"{val:9.1f} ")
    print(line)
out["grid_s1e4"] = {f"{k[0]},{k[1]}": (None if not np.isfinite(v) else float(v)) for k, v in grid.items()}
print("Along each row and each column the bound first increases and then the space becomes empty.")

print("\nmaximum over cutoffs of log D_up, as a function of s")
rows = []
for s in (1e3, 1e4, 1e5, 1e6, 1e7):
    best = (-np.inf, None, None)
    for N, nt in spectra.items():
        # largest J with E0 < Delta, then scan below it
        c = 2 * (16 * np.pi ** 2 / s) * 0.5 * nt.sum()
        Jmax = int(np.sqrt(max(Delta / c + 4, 4))) + 2
        for J in sorted(set(int(x) for x in np.linspace(2, Jmax, 400))):
            val, E0 = log_Dup(nt, J, s, Delta)
            if val > best[0]:
                best = (val, N, J)
    rows.append((s, best[0], best[1], best[2]))
    print(f"   s={s:8.0e}   max log D_up = {best[0]:12.1f}  at N={best[1]}, J={best[2]}   "
          f"ratio to s: {best[0] / s:7.4f}   modes used: {2 * best[1] * (best[2] ** 2 + 2 * best[2] - 3)}")
rows = np.array(rows, dtype=float)
expo = np.polyfit(np.log(rows[:, 0]), np.log(rows[:, 1]), 1)[0]
print(f"   fitted scaling of the maximum: s^{expo:.3f}")
out["max_rows"] = rows.tolist()
out["max_exponent"] = float(expo)
print("   The maximizing cutoff keeps few radial pairs and about s angular modes.  The value depends on the")
print("   regulator and on Delta.  It is an upper bound for a regulated model, not a count of physical states.")

print("\nexact binomial counts for one radial pair per harmonic (M = 2 D_J identical oscillators)")
from scipy.special import gammaln
nu1 = spectra[1][0]
phi = (1 + 5 ** 0.5) / 2
exact_rows = []
for s in (1e3, 1e4, 1e5):
    nu = 16 * np.pi ** 2 * nu1 / s
    best = (-np.inf, None, None)
    for J in range(2, 400):
        M = 2 * (J * J + 2 * J - 3)
        n = int(np.floor((Delta - M * nu / 2) / nu + 1e-12))
        if n < 0:
            break
        val = gammaln(n + M + 1) - gammaln(n + 1) - gammaln(M + 1)
        if val > best[0]:
            best = (val, J, M)
    asym = 2 * np.log(phi) * Delta / nu
    exact_rows.append((s, float(best[0]), best[1], best[2], float(asym)))
    print(f"   s={s:8.0e}   max over J of log binom(n+M, M) = {best[0]:9.1f} at J={best[1]} (M={best[2]})   2 ln(phi) Delta/nu = {asym:9.1f}")
out["exact_binomial"] = exact_rows
print("   lowest radial frequency versus N: " + ", ".join(f"N={N}: {spectra[N][0]:.4f}" for N in (1, 2, 8, 32)))
json.dump(out, open("logs/06_dimension_vs_cutoff.json", "w"), indent=1)
