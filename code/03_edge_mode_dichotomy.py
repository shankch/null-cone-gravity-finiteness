"""
Edge-mode test of the finiteness claim of arXiv:2611.34924v1 (Section 5.2).

The paper defines H_D = 1_{[0,l]}(clock) H_omega and claims dim H_D < infinity.
In its reduced symplectic form (A.14), (A.16) the corner area density K(y) is
conjugate to a boost variable lambda(y) and the clock (4.26) does not depend
on lambda.  This script tests the consequences in three ways.

 A. Exact corner clock (5.15) for one l=1 area-density mode q.  The clock is
    a multiplication operator in q.  We verify the closed form, construct the
    family Psi_n = exp(2 pi i n F(q)) psi of the paper's own JT prologue (2.14)
    inside the clock-selected subspace, and check its Gram matrix.
 B. Rank of the spectral projection in truncated bases of growing size M for
    (i) the paper-type clock, independent of the conjugate momentum, and
    (ii) a control clock that depends on both q and p.
 C. s-wave check in Schwarzschild: lambda as a function of the mass at fixed
    area for an untrapped cap, and independence of the null clock from the mass.
Run: .venv/bin/python code/03_edge_mode_dichotomy.py
"""
import json
import numpy as np
import sympy as sp
from scipy import integrate, optimize
from scipy.linalg import eigvalsh_tridiagonal

out = {}
rng = np.random.default_rng(7)

# ------------------------------------------------------------------ A
print("A. exact corner clock with one area-density mode f_S = q cos(theta)")


def a_over_sqrt4piA_numeric(q):
    th = np.linspace(0.0, np.pi, 20001)
    w = np.sin(th) * 2 * np.pi
    num = integrate.simpson(np.exp(q * np.cos(th) / 2) * w, x=th)
    den = integrate.simpson(np.exp(q * np.cos(th)) * w, x=th)
    return num / np.sqrt(den) / np.sqrt(4 * np.pi)


def a_closed(q):
    q = np.asarray(q, dtype=float)
    x = np.where(np.abs(q) < 1e-8, 1.0, np.tanh(q / 2) / (q / 2 + (q == 0)))
    return np.sqrt(x)


errs = [abs(a_over_sqrt4piA_numeric(q) - a_closed(q)) for q in (0.3, 1.7, 4.0, 9.0)]
print(f"   a(q)/sqrt(4 pi A) = sqrt(tanh(q/2)/(q/2)); max abs deviation from quadrature = {max(errs):.2e}")
print("   clock(q)/l_min = sqrt((q/2)/tanh(q/2)), l_min = (1-eps) sqrt(A/4 pi)")


def clock_ratio(q):
    return 1.0 / a_closed(q)


def qmax(L):
    """largest |q| with clock(q) <= L * l_min"""
    if L <= 1:
        return 0.0
    return optimize.brentq(lambda q: clock_ratio(q) - L, 1e-9, 1e4)


for L in (1.01, 1.1, 1.5, 2.0):
    print(f"   l/l_min = {L:4.2f}  ->  allowed window |q| <= {qmax(L):8.4f}")
out["qmax"] = {str(L): qmax(L) for L in (1.01, 1.1, 1.5, 2.0)}

# JT-type orthonormal family inside the selected subspace, cf. (2.14)
L = 1.5
Q = qmax(L)
dq = 1.0
grid = np.linspace(-Q, Q, 400001)
psi2 = np.exp(-grid ** 2 / (2 * dq ** 2))
psi2 /= integrate.simpson(psi2, x=grid)
F = integrate.cumulative_trapezoid(psi2, grid, initial=0.0)
F /= F[-1]
ns = np.arange(-6, 7)
gram = np.array([[integrate.simpson(np.exp(2j * np.pi * (n - m) * F) * psi2, x=grid) for n in ns] for m in ns])
dev = np.max(np.abs(gram - np.eye(len(ns))))
print(f"   Gram matrix of Psi_n = exp(2 pi i n F(q)) psi, n=-6..6, inside window |q|<={Q:.3f}:")
print(f"   max |G - 1| = {dev:.2e}.  All Psi_n satisfy clock <= l by construction.")
print("   The family extends to all integers n, so the selected subspace is infinite dimensional.")
out["gram_max_dev"] = float(dev)

# ------------------------------------------------------------------ B
print("\nB. rank of 1[clock <= l] in truncated bases of dimension M (edge mode) x 12 (radiative)")
print("   (i)  paper-type clock   u = l_min * c(q) * exp(gamma (n + 1/2)),  independent of p")
print("   (ii) control clock      u = l_min * (1 + kappa (N_q + 1/2)) * exp(gamma (n + 1/2)), N_q ~ (q^2+p^2)/2")
gamma = 0.15
kappa = 0.02          # strength of the (q^2+p^2)/2 term in the control clock
nrad = np.arange(12)
rows = []
for M in (50, 100, 200, 400, 800, 1600, 3200, 6400):
    # q in the first M oscillator states of width dq: q = dq (a + a^dagger), a Jacobi matrix with
    # zero diagonal and off-diagonal dq*sqrt(n).  Its eigenvalues are computed stably.
    qeig = eigvalsh_tridiagonal(np.zeros(M), dq * np.sqrt(np.arange(1, M)))
    u1 = np.outer(clock_ratio(qeig), np.exp(gamma * (nrad + 0.5)))
    rank1 = int(np.sum(u1 <= L))
    # control: (q^2+p^2)/2 is diagonal in the same basis, proportional to N + 1/2
    Nq = np.arange(M)
    u2 = np.outer(1 + kappa * (Nq + 0.5), np.exp(gamma * (nrad + 0.5)))
    rank2 = int(np.sum(u2 <= L))
    rows.append((M, rank1, rank2))
    print(f"   M={M:5d}   rank(i)={rank1:5d}   rank(ii)={rank2:3d}")
out["rank_table"] = rows
r = np.array(rows, dtype=float)
slope = np.polyfit(np.log(r[:, 0]), np.log(r[:, 1]), 1)[0]
print(f"   rank(i) grows as M^{slope:.2f} without bound (continuous spectrum, Gauss-Hermite node density).")
print("   rank(ii) saturates at a finite nonzero value (compact resolvent, finite Liouville volume).")
out["rank_growth_exponent"] = float(slope)

# ------------------------------------------------------------------ C
print("\nC. s-wave sector in Schwarzschild")
r, m, rS = sp.symbols("r m r_S", positive=True)
f = 1 - 2 * m / r
# ingoing EF coordinates (v, r): l = d_v + (f/2) d_r (outgoing), n = -d_r (ingoing), l.n = -1
l_r, n_r = f / 2, -1
ldotn = -1
# area coordinate on each null boundary: v_j = r / r_S, so d/dv_j = r_S * (tangent)/(tangent^r)
inner = (rS ** 2 * ldotn / (l_r * n_r)).subs(r, rS)
lam = sp.simplify(-sp.log(sp.Abs(inner)))
lam_expected = sp.log(1 - 2 * m / rS) - sp.log(2 * rS ** 2)
num_dev = max(abs(float((lam - lam_expected).subs({m: mv, rS: 3.0}))) for mv in (0.1, 0.5, 1.2))
print("   lambda = -log|d_{v_L} . d_{v_R}| at the sphere r = r_S:")
print("   lambda = log(1 - 2m/r_S) - log(2 r_S^2);  max numeric deviation =", f"{num_dev:.1e}")
print("   The null clock equals (1-eps) r_S for every m, since r is affine on radial null rays")
print("   (verified symbolically in 01_verify_identities.py).")
eps_cap = 0.1
print(f"   With an untrapped cap, 2m < eps r_S (eps = {eps_cap}), lambda covers an interval of length")
print(f"   |ln(1-eps)| = {abs(np.log(1 - eps_cap)):.4f} at fixed area.  The clock does not fix lambda in this window.")
print("   The family is bounded.  The noncompact direction of the conjugate variable lambda - gamma is the")
print("   frame rapidity gamma, see Section 4.2 of the manuscript.")
vals = [(mv, float(lam_expected.subs({m: mv, rS: 1.0}))) for mv in (0.0, 0.01, 0.02, 0.03, 0.04, 0.049)]
for mv, lv in vals:
    print(f"      m/r_S = {mv:6.4f}   lambda + log 2 = {lv + np.log(2):9.5f}")
out["lambda_of_m"] = vals

json.dump(out, open("logs/03_edge_mode_dichotomy.json", "w"), indent=1)
