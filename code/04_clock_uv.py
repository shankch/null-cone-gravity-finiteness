"""
Ultraviolet behaviour of the gravitational clock of arXiv:2611.34924v1.

Setting.  Fixed corner data (uniform rho_S = b), linearized radiative data
h^alpha(v, y) on the capped cone v in [eps, 1], two polarizations, angular
harmonics 2 <= j <= J (2j+1 modes each), N canonical radial pairs per harmonic.

From the source:
  symplectic form (A.14), (3.42):  Omega = rho_S^2/(16 pi G) * Int dOmega Int v^2 d(h') ^ d(h) dv
  focusing integral (3.26c):       Xi_y(v) = (1/4) Int_eps^v s sum_alpha (d_s h^alpha)^2 ds
  clock (3.27), (4.26):            u_bar/rho_S = (1/4 pi) Int dOmega Int_eps^1 exp(Xi_y(v)) dv

Since exp(X) >= 1 + X for self-adjoint X, the clock obeys the operator bound
  u_bar/rho_S >= (1 - eps) + Xhat,   Xhat = (1/16 pi) sum_{I,alpha} Int s(1-s) (d_s h_I)^2 ds >= 0.
Xhat is a positive quadratic form on a finite-dimensional phase space, so its
spectrum is bounded below by its zero-point value E0(N, J).  This script
computes E0 exactly (Williamson normal form) and checks the consequences by
Monte Carlo sampling of the nonlinear clock.
Run: .venv/bin/python code/04_clock_uv.py
"""
import json
import numpy as np
from numpy.polynomial.legendre import leggauss

from clock_lib import EPS, VQ, WQ, radial_matrices, normal_modes

out = {"eps": EPS}
rng = np.random.default_rng(11)

print("1. radial zero-point value of the averaged linearized clock delay")
print("   nu_k = (16 pi^2 / s) nu~_k ;   e0~(N) = (1/2) sum_{k<=N} nu~_k   (N canonical pairs)")
tab = []
for N in (2, 4, 8, 16, 32, 64):
    om, K, F, _, _ = radial_matrices(2 * N)
    nus, cov = normal_modes(om, K)
    e0 = 0.5 * nus.sum()
    chk = 0.5 * np.trace(K @ cov)                   # <X> in its own ground state
    xi1 = 0.5 * np.trace(F @ cov)                   # <Xi(1)> (per unit Y_I^2) in that state
    tab.append((N, e0, chk, xi1, nus.min(), nus.max()))
    print(f"   N={N:3d}  e0~={e0:10.5f}  (1/2)Tr(K Sigma)={chk:10.5f}  nu~_min={nus.min():.4f}  nu~_max={nus.max():8.3f}")
tab = np.array(tab)
p = np.polyfit(np.log(tab[2:, 0]), np.log(tab[2:, 1]), 1)
print(f"   fit e0~(N) ~ {np.exp(p[1]):.4f} * N^{p[0]:.3f}   (N = 8..64)")
c_eps = (np.log(1 / EPS) - (1 - EPS)) / (32 * (1 - EPS) ** 2)
print(f"   Weyl-law estimate: e0~(N)/N^2 -> [ln(1/eps) - (1-eps)] / (32 (1-eps)^2) = {c_eps:.5f}")
print("   numerical e0~(N)/N^2: " + "  ".join(f"N={int(r[0])}: {r[1] / r[0] ** 2:.5f}" for r in tab))
out["weyl_constant"] = float(c_eps)
out["radial_table"] = tab.tolist()
out["e0_fit"] = {"prefactor": float(np.exp(p[1])), "exponent": float(p[0])}


def E0(N, J, s):
    om, K, _, _, _ = radial_matrices(2 * N)
    nus, _ = normal_modes(om, K)
    return 2 * (J * J + 2 * J - 3) * (16 * np.pi ** 2 / s) * 0.5 * nus.sum()


print("\n2. state-independent lower bound  u_bar/rho_S - (1-eps) >= E0(N,J) = 2 (J^2+2J-3) (16 pi^2/s) e0~(N)")
s_ref = 1.0e6
for (N, J) in ((4, 4), (8, 8), (16, 16), (32, 32), (64, 64)):
    print(f"   s=1e6  N={N:3d} J={J:3d}  modes={2 * N * (J * J + 2 * J - 3):7d}  E0={E0(N, J, s_ref):10.4e}")
out["E0_examples"] = [[N, J, E0(N, J, s_ref)] for (N, J) in ((4, 4), (8, 8), (16, 16), (32, 32), (64, 64))]
c0, a0 = np.exp(p[1]), p[0]
print("   With the fit, E0 > Delta once  N^%.2f (J^2+2J-3) > s Delta / %.1f." % (a0, 32 * np.pi ** 2 * c0))
for label, s in (("s = 1e6", 1e6), ("solar-mass horizon, s ~ 1e77", 1e77)):
    NJ_fit = (s / (32 * np.pi ** 2 * c0)) ** (1 / (a0 + 2))
    NJ_weyl = (s / (32 * np.pi ** 2 * c_eps)) ** 0.25
    print(f"   {label}: for N = J and Delta = 1 the selected space is empty beyond N = J ~ {NJ_weyl:.2e} (Weyl law; fitted exponent gives {NJ_fit:.2e})")
out["critical_cutoff_weyl"] = {"s1e6": float((1e6 / (32 * np.pi ** 2 * c_eps)) ** 0.25), "s1e77": float((1e77 / (32 * np.pi ** 2 * c_eps)) ** 0.25)}
print("   exact check at s = 1e6: " + ", ".join(f"E0(N=J={n})={E0(n, n, 1e6):.3f}" for n in (14, 15, 16, 17)))
print("   Hence for every fixed l the projector 1[u_bar <= l] vanishes identically at large cutoff.")

# ------------------------------------------------------------ renormalization
print("\n3. Wick ordering in one reference state does not preserve positivity")
N = 16
om, K, F, e, dh = radial_matrices(2 * N)
nus, covX = normal_modes(om, K)
# reference Gaussian state: ground state of the unweighted null energy  (1/2) Int (x')^2 dv
Kref = None
n = np.arange(1, 2 * N + 1)[:, None]
t = (VQ - EPS) / (1 - EPS)
de = (n * np.pi / (1 - EPS)) * np.cos(n * np.pi * t)
Kref = (de * WQ) @ de.T
_, covRef = normal_modes(om, Kref)
EX_ref = 0.5 * np.trace(K @ covRef)
EX_own = 0.5 * np.trace(K @ covX)
print(f"   N={N}: <X> in the null-energy vacuum = {EX_ref:.5f},  ground value of X = {EX_own:.5f}  (units 16 pi^2/s)")
print(f"   X normal ordered in the null-energy vacuum has expectation {EX_own - EX_ref:.5f} < 0 in the ground state of X.")
print("   Other subtractions (pointwise lowest spectral value, averaged lowest value) are analysed in 08_renormalization.py.")
out["renormalization"] = {"N": N, "X_in_null_vacuum": float(EX_ref), "X_ground": float(EX_own)}

# ------------------------------------------------------------ Monte Carlo
print("\n4. Monte Carlo of the nonlinear clock (3.27) under Gaussian (Wigner) sampling, cf. source (5.9)")


def real_sph_harm(J, theta, phi):
    """real scalar harmonics 2 <= j <= J on a grid; returns array (n_modes, n_theta, n_phi)."""
    from scipy.special import sph_harm_y
    Ys = []
    for j in range(2, J + 1):
        for mm in range(0, j + 1):
            Y = sph_harm_y(j, mm, theta[:, None], phi[None, :])
            if mm == 0:
                Ys.append(Y.real)
            else:
                Ys.append(np.sqrt(2) * Y.real)
                Ys.append(np.sqrt(2) * Y.imag)
    return np.array(Ys)


def clock_samples(N, J, s, nsamp, nonlinear=True):
    om, K, F, e, dh = radial_matrices(2 * N)
    _, cov = normal_modes(om, K)
    cov = cov * (16 * np.pi ** 2 / s)               # Omega/hbar = (s/16 pi^2) omega
    Lc = np.linalg.cholesky(cov + 1e-14 * np.eye(2 * N) * np.trace(cov))
    xg, wg = leggauss(J + 3)
    theta = np.arccos(xg)
    phi = np.linspace(0, 2 * np.pi, 2 * J + 4, endpoint=False)
    Y = real_sph_harm(J, theta, phi)                # (nm, nth, nph)
    nm = Y.shape[0]
    wang = (wg[:, None] * np.ones_like(phi)[None, :]) * (2 * np.pi / len(phi)) / (4 * np.pi)
    sub = slice(None, None, 6)                       # coarser radial grid for the field
    v, wv = VQ[sub], None
    order = np.argsort(v)
    v = v[order]
    dhv = dh[:, sub][:, order]
    hv = (e[:, sub][:, order]) / v
    res = np.empty(nsamp)
    for it in range(nsamp):
        xi = (Lc @ rng.standard_normal((2 * N, 2 * nm))).reshape(2 * N, 2, nm)
        d1 = np.einsum("nm,nr->mr", xi[:, 0, :], dhv)      # (nm, nv)  d_v h^1 coefficients
        d2 = np.einsum("nm,nr->mr", xi[:, 1, :], dhv)
        D1 = np.einsum("mr,mtp->tpr", d1, Y)
        D2 = np.einsum("mr,mtp->tpr", d2, Y)
        if nonlinear:
            h1 = np.einsum("nm,nr->mr", xi[:, 0, :], hv)
            H1 = np.einsum("mr,mtp->tpr", h1, Y)
            dens = D1 ** 2 + np.exp(2 * H1) * D2 ** 2      # (4.21c): g = diag(1, exp(2 z^1))
        else:
            dens = D1 ** 2 + D2 ** 2
        integrand = 0.25 * v * dens
        Xi = np.concatenate([np.zeros(integrand.shape[:2] + (1,)),
                             np.cumsum(0.5 * (integrand[..., 1:] + integrand[..., :-1]) * np.diff(v), axis=-1)], axis=-1)
        radial = np.trapezoid(np.exp(np.minimum(Xi, 600.0)), v, axis=-1) + (v[0] - EPS) + (1 - v[-1])
        res[it] = np.sum(wang * radial)
    return res


s_mc, J_mc, Delta = 2.0e4, 6, 0.5
print(f"   s = {s_mc:.0e}, J = {J_mc}, eps = {EPS}; probability that u_bar/rho_S <= (1-eps) + {Delta}")
mc_rows = []
for N in (2, 4, 6, 8, 12, 16):
    u = clock_samples(N, J_mc, s_mc, 300)
    prob = float(np.mean(u <= (1 - EPS) + Delta))
    lb = (1 - EPS) + E0(N, J_mc, s_mc)
    mc_rows.append((N, float(np.median(u)), float(u.min()), prob, lb))
    print(f"   N={N:3d}  median u_bar/rho_S={np.median(u):10.3e}  min={u.min():10.3e}  "
          f"P(allowed)={prob:5.3f}   quantum bound (1-eps)+E0={lb:8.4f}")
out["monte_carlo"] = {"s": s_mc, "J": J_mc, "Delta": Delta, "rows": mc_rows}
print("   Sampling treats the clock as a classical function, so single samples may lie below the quantum")
print("   bound, which constrains the operator spectrum.  Both evaluations agree on the conclusion:")
print("   the allowed probability drops from one to zero as the radial cutoff grows at fixed l.")
print("   The limits of large cutoff and large l do not commute.")

json.dump(out, open("logs/04_clock_uv.json", "w"), indent=1)
