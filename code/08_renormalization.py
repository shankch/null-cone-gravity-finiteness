"""
Subtractions of the zero-point focusing, in the linearized model of 04_clock_uv.py.

Three subtractions are compared (units of 16 pi^2 / s per harmonic and polarization):

 (i)   Wick ordering in one reference state: X_ren = X - <X>_ref.
       The spectrum of X_ren starts at E0 - <X>_ref <= 0, so positivity is lost.
 (ii)  Subtraction of the lowest spectral value of the averaged delay: X - E0 >= 0.
       Its spectral subspaces below Delta have rank >= 1 + 2 D_J (see manuscript).
 (iii) Pointwise subtraction of c_y(v) = inf spec Xi_y(v), which keeps Xi_y(v) - c_y(v) >= 0
       and therefore keeps the inequalities (S5.21).  The averaged linear bound becomes
           u/b - (1-eps) >= X - avg c  >= (32 pi^2 / s) D_J g~(N),
           g~(N) = e0~[K] - (1/4 pi) Int_eps^1 dv e0~[F_v]  >= 0,
       where F_v is the form of Xi(v).  g~ >= 0 because the lowest spectral value of a sum
       of positive forms is at least the sum of the lowest values.

No regulator is added to any form.  Lowest spectral values are computed from the
eigenvalues of omega^{-1} F, which are well defined for degenerate F.
Run: ~/projects/openolive/ops/capped 4 .venv/bin/python code/08_renormalization.py
"""
import json
import numpy as np
from numpy.polynomial.legendre import leggauss

from clock_lib import EPS, VQ, WQ, radial_matrices, normal_modes

out = {"eps": EPS}


def zero_point(om, F):
    """(1/2) sum of the symplectic eigenvalues of the positive semidefinite form F."""
    w = np.linalg.eigvals(np.linalg.solve(om, F))
    return 0.5 * np.sum(np.abs(w.imag)) / 2.0      # eigenvalues come in pairs +-i nu


def forms(N):
    om, K, F1, e, dh = radial_matrices(2 * N)
    return om, K, e, dh


_GX, _GW = leggauss(800)


def F_of_v(Nb, vc):
    """F_v = (1/2) Int_eps^v w h_m' h_n' dw with a Gauss-Legendre rule on [eps, v] (no masking)."""
    w_nodes = 0.5 * (vc - EPS) * _GX + 0.5 * (vc + EPS)
    w_wts = 0.5 * (vc - EPS) * _GW
    n = np.arange(1, Nb + 1)[:, None]
    t = (w_nodes - EPS) / (1 - EPS)
    e = np.sin(n * np.pi * t)
    de = (n * np.pi / (1 - EPS)) * np.cos(n * np.pi * t)
    dh = de / w_nodes - e / w_nodes ** 2
    return (dh * (w_wts * w_nodes)) @ dh.T / 2


print("check: zero_point(K) equals e0~(N) from the normal-mode routine")
for N in (4, 16):
    om, K, e, dh = forms(N)
    nus, _ = normal_modes(om, K)
    print(f"   N={N:3d}  zero_point(K)={zero_point(om, K):.6f}   (1/2) sum nu~={0.5 * nus.sum():.6f}")

print("\n(i) Wick ordering in the vacuum of the unweighted null energy Int (x')^2 dv")
N = 16
om, K, e, dh = forms(N)
n = np.arange(1, 2 * N + 1)[:, None]
t = (VQ - EPS) / (1 - EPS)
de = (n * np.pi / (1 - EPS)) * np.cos(n * np.pi * t)
Kref = (de * WQ) @ de.T
_, covRef = normal_modes(om, Kref)
EX_ref = 0.5 * np.trace(K @ covRef)
EX_own = zero_point(om, K)
print(f"   N={N}: <X>_ref = {EX_ref:.4f}, lowest value of X = {EX_own:.4f}, lowest value of X_ren = {EX_own - EX_ref:.4f}")
out["wick"] = {"N": N, "X_ref": float(EX_ref), "X_min": float(EX_own)}

print("\n(iii) pointwise subtraction: residual g~(N) = e0~[K] - (1/4 pi) Int dv e0~[F_v]")
rows = []
for nv in (80, 160):
    xg, wg = leggauss(nv)
    vs = 0.5 * (1 - EPS) * xg + 0.5 * (1 + EPS)
    ws = 0.5 * (1 - EPS) * wg
    for N in (2, 4, 8, 16, 32, 64):
        om, K, e, dh = forms(N)
        eK = zero_point(om, K)
        integral = sum(w * zero_point(om, F_of_v(2 * N, v)) for v, w in zip(vs, ws)) / (4 * np.pi)
        g = eK - integral
        rows.append((nv, N, eK, integral, g))
        print(f"   v-nodes={nv:3d}  N={N:3d}  e0~[K]={eK:10.5f}  (1/4pi)Int e0~[F_v]={integral:10.5f}  g~={g:9.5f}  g~/N={g / N:7.4f}  g~/e0~={g / eK:6.3f}")
out["pointwise"] = rows
r = np.array([x for x in rows if x[0] == 160], dtype=float)
p = np.polyfit(np.log(r[2:, 1]), np.log(r[2:, 4]), 1)
print(f"   fit over N = 8..64 (160 v-nodes): g~(N) ~ {np.exp(p[1]):.4f} * N^{p[0]:.3f}")
out["g_fit"] = {"prefactor": float(np.exp(p[1])), "exponent": float(p[0])}
print("   The residual is positive and grows with N.  The pointwise subtraction keeps positivity,")
print("   and the linear lower bound (32 pi^2/s) D_J g~(N) still grows without bound in J and in N.")

json.dump(out, open("logs/08_renormalization.json", "w"), indent=1)
