"""
Shared routines for the linearized null-cone radiative model (used by scripts 04 and 06).

Radial variable x(v) = v h(v) on [EPS, 1] with Dirichlet ends, sine basis.
  omega_mn = Int (e_m' e_n - e_n' e_m) dv           antisymmetric form, Omega/hbar = (s/16 pi^2) omega
  K_mn     = (1/8 pi) Int s (1-s) h_m' h_n' ds      averaged linearized clock delay  X = (1/2) xi^T K xi
  F_mn     = (1/2) Int s h_m' h_n' ds               focusing at the corner         Xi(1) = (1/2) xi^T F xi
"""
import numpy as np
from numpy.polynomial.legendre import leggauss

EPS = 0.1

GL_X, GL_W = leggauss(1200)
VQ = 0.5 * (1 - EPS) * GL_X + 0.5 * (1 + EPS)      # quadrature nodes on [eps, 1]
WQ = 0.5 * (1 - EPS) * GL_W


def radial_matrices(Nb):
    """sine basis e_n(v) = sin(n pi t), t = (v-eps)/(1-eps), n = 1..Nb, for x = v h."""
    n = np.arange(1, Nb + 1)[:, None]
    t = (VQ - EPS) / (1 - EPS)
    e = np.sin(n * np.pi * t)
    de = (n * np.pi / (1 - EPS)) * np.cos(n * np.pi * t)
    dh = de / VQ - e / VQ ** 2                       # d/dv (x/v)
    # omega_mn = Int (e_m' e_n - e_n' e_m) dv   (antisymmetric)
    om = (de * WQ) @ e.T
    om = om - om.T
    # averaged clock-delay form  X = (1/2) xi^T K xi,  K = (1/8 pi) Int s(1-s) h_m' h_n' ds
    K = (dh * (WQ * VQ * (1 - VQ))) @ dh.T / (8 * np.pi)
    # pointwise focusing at the corner: Xi(1) = (1/2) xi^T F xi, F = (1/2) Int s h_m' h_n' ds
    F = (dh * (WQ * VQ)) @ dh.T / 2
    return om, K, F, e, dh


def normal_modes(om, K):
    """frequencies nu_tilde (for Omega/hbar = omega) and ground-state covariance of H = (1/2) xi^T K xi."""
    A = np.linalg.solve(om, K)
    w, V = np.linalg.eig(A)
    idx = np.where(w.imag > 0)[0]
    nus, cov = [], np.zeros_like(K)
    for i in idx:
        v = V[:, i]
        nrm = (1j * np.conj(v) @ om @ v)
        if nrm.real < 0:
            v = np.conj(v)
            nrm = (1j * np.conj(v) @ om @ v)
        v = v / np.sqrt(nrm.real)
        nus.append(abs(w[i].imag))
        cov += np.real(np.outer(v, np.conj(v)))
    return np.sort(np.array(nus)), cov




def radial_spectrum(N):
    """sorted frequencies nu~_k, k = 1..N, of the averaged clock-delay form for N canonical pairs."""
    om, K, _, _, _ = radial_matrices(2 * N)
    nus, _ = normal_modes(om, K)
    return nus
