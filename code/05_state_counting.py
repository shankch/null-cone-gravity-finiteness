"""
State counting implied by arXiv:2611.34924v1, Appendix D.3 and Section 5.3.

 (a) The source bounds the number d(s) of graviton states at fixed dimensionless
     area s by  log d(s) <~ 1 + (s Q*)^(3/4), eq. (D.46c), using mode costs
     nu(k, j) ~ (k + j(j+1)/k)/s from (D.41) and the constraint sum n_i nu_i <= Q*.
     We evaluate the count directly with a Chernoff (saddle point) bound and fit
     the exponent.
 (b) Section 5.3 states exp[a s* + o(s*)] states below area a s*, eq. (5.64).
     We compare this with the radiative count.
 (c) The source asserts after (D.46) that Q* is bounded in terms of the clock
     slack.  We exhibit radiative profiles with fixed clock and unbounded Q.
Run: .venv/bin/python code/05_state_counting.py
"""
import json
import numpy as np
from scipy import optimize

out = {}

# ------------------------------------------------------------------ (a)
print("(a) number of graviton Fock states with sum n_i nu_i <= Q*,  nu(k,j) = (k + j(j+1)/k)/s")


def log_count(s, Qstar=1.0):
    """Chernoff bound  log d <= min_beta [beta Q* - sum_i log(1 - exp(-beta nu_i))] (tight to leading order)."""
    # only modes with beta*nu < 40 contribute; with beta ~ s^(3/4) this means k, j <~ 40 s^(1/4)
    kmax = int(60 * s ** 0.25) + 50
    jmax = int(60 * s ** 0.25) + 50
    k = np.arange(1, kmax + 1, dtype=float)[:, None]
    j = np.arange(2, jmax + 1, dtype=float)[None, :]
    nu = (k + j * (j + 1) / k) / s
    deg = 2 * (2 * j + 1)                      # two polarizations, 2j+1 values of m

    def phi(logb):
        b = np.exp(logb)
        x = b * nu
        m = x < 40
        return b * Qstar - np.sum((deg * np.ones_like(nu))[m] * np.log1p(-np.exp(-x[m])))

    r = optimize.minimize_scalar(phi, bounds=(np.log(1e-3), np.log(1e6)), method="bounded")
    return r.fun, np.exp(r.x)


rows = []
for s in (1e2, 1e3, 1e4, 1e5, 1e6, 1e7):
    lc, beta = log_count(s)
    rows.append((s, lc, beta))
    print(f"   s={s:8.0f}   log d(s) <= {lc:10.2f}   beta*={beta:8.2f}   log d / s = {lc / s:7.4f}   log d / s^(3/4) = {lc / s ** 0.75:6.3f}")
rows = np.array(rows)
expo = np.polyfit(np.log(rows[:, 0]), np.log(rows[:, 1]), 1)
print(f"   fitted exponent: log d(s) ~ s^{expo[0]:.3f}   (source (D.46c): 3/4)")
out["count_rows"] = rows.tolist()
out["fitted_exponent"] = float(expo[0])
Cfit = float(np.mean(rows[-3:, 1] / rows[-3:, 0] ** 0.75))
print(f"   log d(s) ~ C s^(3/4) with C ~ {Cfit:.2f} for Q* = 1")

# ------------------------------------------------------------------ (b)
print("\n(b) comparison with the statement (5.64): dim(area <= a s*) = exp[a s* + o(s*)]")
print("    Radiative states at fixed corner and cap data supply at most exp[C s^(3/4)].  In the source the")
print("    factor exp(s) is attached to the weights from the Euclidean action of a disk at the corner.")
for s in (1e3, 1e6, 1e12, 1e77):
    print(f"    s={s:8.1e}:  log of radiative count <= {Cfit * s ** 0.75:10.3e},   s = {s:10.3e},"
          f"   ratio = {Cfit * s ** 0.75 / s:8.2e}")
out["C_three_quarters"] = Cfit

# ------------------------------------------------------------------ (c)
print("\n(c) clock slack versus the cost functional Q of (D.40)")
print("    profile: (d_v h)^2 = 4X/delta on [1-delta, 1], zero elsewhere, on every generator")
eps = 0.1
v = np.concatenate([np.linspace(eps, 0.9, 20001)[:-1], 1 - np.logspace(-1, -9, 400001)])
v = np.append(v, 1.0)


def clock_and_Q(X, delta):
    dh2 = np.where(v >= 1 - delta, 4 * X / delta, 0.0)
    Xi = np.concatenate([[0.0], np.cumsum(0.25 * 0.5 * ((v * dh2)[1:] + (v * dh2)[:-1]) * np.diff(v))])
    clock = np.trapezoid(np.exp(Xi), v)                      # u*/rho_S, eq. (3.27)
    Qrad = np.trapezoid(v ** 2 * dh2 / 8, v)                 # radial part of (D.40)
    return clock, Qrad, Xi[-1]


Delta = 0.3
print(f"    target clock slack Delta = u*/rho_S - (1-eps) = {Delta}")
crow = []
for delta in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
    f = lambda X: clock_and_Q(X, delta)[0] - (1 - eps) - Delta
    X = optimize.brentq(f, 1e-6, 60.0)
    c, Q, Xi1 = clock_and_Q(X, delta)
    crow.append((delta, X, Xi1, Q, c - (1 - eps)))
    print(f"    delta={delta:7.0e}   Xi(1)={Xi1:7.3f}   Q_rad={Q:7.3f}   slack={c - (1 - eps):.4f}")
out["Q_unbounded"] = crow
print("    Q_rad grows logarithmically in 1/delta at fixed clock slack.  The clock bound alone does not")
print("    bound Q, so the count of (a) rests on a condition additional to the projector P_D.")

json.dump(out, open("logs/05_state_counting.json", "w"), indent=1)
