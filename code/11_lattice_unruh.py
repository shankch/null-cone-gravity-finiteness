#!/usr/bin/env python3
"""
11_lattice_unruh.py   (paper 2, Section 4)

Lattice test of the three properties of the field algebra near a corner that the
trace construction uses.  Model: free fermions on an infinite chain at half filling,
H = -(1/2) sum_j (c_j^dag c_{j+1} + h.c.), Fermi velocity 1, central charge c = 1.
Region A: an interval of L sites.  rho_A = exp(-K_A)/Z from the correlation matrix.

Part 1.  The state rho_A^beta / Tr rho_A^beta.  Conformal field theory predicts the
         energy density
             e_beta(x) - e_vac = (c / 24 pi) (1/beta^2 - 1) [ L / (x (L - x)) ]^2 ,
         which is the Unruh factor 2 pi in lattice form: the state is regular at the
         end points for beta = 1 only.
Part 2.  Fluctuations of the one-sided modular Hamiltonian K_A:
             Var(K_A) = (c/3) ln L + const   (grows without bound).
Part 3.  The single-particle modular energies become dense: spacing ~ pi^2 / ln L.

Output: logs/11_lattice_unruh.json, logs/11_lattice_unruh.log
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "logs", "11_lattice_unruh.log")
OUT = os.path.join(ROOT, "logs", "11_lattice_unruh.json")
_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _lines.append(s)


res = {"checks": []}


def check(name, ok, detail=""):
    res["checks"].append({"name": name, "ok": bool(ok), "detail": str(detail)})
    say(("PASS " if ok else "FAIL ") + name + ("   " + str(detail) if detail else ""))


def corr(L):
    i = np.arange(L)
    d = i[:, None] - i[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        C = np.sin(np.pi * d / 2.0) / (np.pi * d)
    C[d == 0] = 0.5
    return C


def spectrum(L):
    nu, V = np.linalg.eigh(corr(L))
    return nu, V


TINY = 1e-15


def occ_beta(nu, beta):
    """occupation numbers of rho_A^beta / Tr rho_A^beta in the eigenbasis of rho_A"""
    n = np.zeros_like(nu)
    lo, hi = nu < TINY, nu > 1 - TINY
    mid = ~(lo | hi)
    x = nu[mid]
    n[mid] = 1.0 / (1.0 + ((1 - x) / x) ** beta)
    n[hi] = 1.0
    return n


# ----------------------------------------------------------------------------
say("=" * 78)
say("Part 1: energy density of rho_A^beta, compared with (1/24 pi)(1/beta^2 - 1)[L/(x(L-x))]^2")
BETAS = [0.5, 0.6, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0, 3.0]
part1 = {}
for L in (1000, 2000):
    nu, V = spectrum(L)
    rows = []
    for beta in BETAS:
        n = occ_beta(nu, beta)
        Cb = (V * n) @ V.T
        e = -np.diagonal(Cb, 1)                    # bond energy <h_j>, bond j between sites j, j+1
        de = e + 1.0 / np.pi                       # minus the vacuum value -1/pi
        # smooth the staggered lattice component: average of neighbouring bonds
        des = 0.25 * (de[:-2] + 2 * de[1:-1] + de[2:])
        x = np.arange(2, L - 1).astype(float)      # centre of bond j (sites at half-integers)
        geom = (L / (x * (L - x))) ** 2
        if abs(beta - 1) < 1e-12:
            rows.append({"beta": beta, "max_abs_de": float(np.max(np.abs(de)))})
            continue
        pred = (1.0 / (24 * np.pi)) * (1 / beta ** 2 - 1) * geom
        ratio = des / pred
        win = (x >= 20) & (x <= L - 20)
        mid = (x >= L / 4) & (x <= 3 * L / 4)
        # least-squares coefficient: des = kappa * (1/beta^2 - 1) * geom
        kappa = float(np.sum(des[win] * geom[win]) / np.sum(geom[win] ** 2) / (1 / beta ** 2 - 1))
        stag = 0.5 * np.abs(de[1:] - de[:-1])           # alternating component before the average
        xs = np.arange(1, L - 1).astype(float) + 0.5
        sm = np.abs(pred)
        rows.append({"beta": beta,
                     "stagger_over_smooth_x20": float(stag[19] / sm[x == 20][0]),
                     "stagger_over_smooth_x100": float(stag[99] / sm[x == 100][0]),
                     "stagger_over_smooth_x300": float(stag[299] / sm[x == 300][0]),
                     "ratio_at_x20": float(ratio[x == 20][0]),
                     "ratio_at_x100": float(ratio[x == 100][0]),
                     "ratio_mid_mean": float(np.mean(ratio[mid])),
                     "kappa_fit_times_24pi": kappa * 24 * np.pi,
                     "raw_stagger_at_x100": float(abs(de[99] - de[100]))})
        say(f"  L={L:5d} beta={beta:5.2f}  ratio(x=20)={rows[-1]['ratio_at_x20']:.4f}  ratio(x=100)={rows[-1]['ratio_at_x100']:.4f}"
            f"  mean ratio (middle half)={rows[-1]['ratio_mid_mean']:.4f}   24 pi kappa_fit={rows[-1]['kappa_fit_times_24pi']:.4f}")
    part1[str(L)] = rows
res["part1"] = part1
r2000 = [r for r in part1["2000"] if "kappa_fit_times_24pi" in r]
check("1.1 consistency of the reconstruction at beta = 1 (an identity, not a test)",
      [r for r in part1["2000"] if "max_abs_de" in r][0]["max_abs_de"] < 1e-9)
say("  alternating component over the uniform law at x = 20, 100, 300 (L = 2000):")
for r in r2000:
    say(f"     beta={r['beta']:5.2f}: {r['stagger_over_smooth_x20']:8.2f} {r['stagger_over_smooth_x100']:8.2f} {r['stagger_over_smooth_x300']:8.2f}")
check("1.2 coefficient of the 1/x^2 law equals c/(24 pi) with c = 1, within 2 percent, for all beta",
      all(abs(r["kappa_fit_times_24pi"] - 1) < 0.02 for r in r2000),
      "24 pi kappa: " + ", ".join(f"{r['kappa_fit_times_24pi']:.4f}" for r in r2000))
check("1.3 the energy density at fixed distance from the end point is nonzero for every beta != 1",
      all(abs(r["ratio_at_x20"]) > 0.5 for r in r2000))

# ----------------------------------------------------------------------------
say("=" * 78)
say("Part 1b: direct test of the factor 2 pi (Bisognano-Wichmann form of the modular Hamiltonian)")
# K_A = sum_ij h_ij c_i^dag c_j with h = ln[(1 - C)/C]; near an end point the continuum form
# 2 pi int x(L-x)/L T_00 dx gives the nearest-neighbour element h_{x,x+1} = -pi x (L - x)/L.
# The eigenvalues of C approach 0 and 1 exponentially, so extended precision is required.
import mpmath as mp
mp.mp.dps = 70
Lbw = 40
Cm = mp.matrix(Lbw, Lbw)
for i in range(Lbw):
    for j in range(Lbw):
        d = i - j
        Cm[i, j] = mp.mpf(1) / 2 if d == 0 else mp.sin(mp.pi * d / 2) / (mp.pi * d)
Ev, Q = mp.eigsy(Cm)
hmat = Q * mp.diag([mp.log((1 - e) / e) for e in Ev]) * Q.T
bw = []
for xb in (1, 2, 3, 5, 10, 20):
    val = hmat[xb - 1, xb]
    pred_bw = -mp.pi * xb * (Lbw - xb) / Lbw
    bw.append({"x": xb, "h_nn": float(val), "prediction": float(pred_bw), "ratio": float(val / pred_bw)})
    say(f"  bond x={xb:2d}: h = {float(val):10.6f}   -pi x (L-x)/L = {float(pred_bw):10.6f}   ratio = {float(val / pred_bw):.4f}")
res["part1b_bisognano_wichmann"] = {"L": Lbw, "digits": 70, "rows": bw}
check("1b the nearest-neighbour element of K_A at the end point equals -pi x(L-x)/L within 0.2 percent (factor 2 pi)",
      abs(bw[0]["ratio"] - 1) < 2e-3, f"ratio at x = 1: {bw[0]['ratio']:.4f}")

# ----------------------------------------------------------------------------
say("=" * 78)
say("Part 2: entropy and variance of the modular Hamiltonian versus L")
part2 = []
for L in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
    nu, _ = spectrum(L)
    x = nu[(nu > 1e-14) & (nu < 1 - 1e-14)]
    S = float(-np.sum(x * np.log(x) + (1 - x) * np.log(1 - x)))
    eps = np.log((1 - x) / x)
    var = float(np.sum(eps ** 2 * x * (1 - x)))
    # spacing of the modular energies near zero
    e_sorted = np.sort(eps)
    k0 = np.searchsorted(e_sorted, 0.0)
    spacing = float(e_sorted[k0] - e_sorted[k0 - 1])
    part2.append({"L": L, "S": S, "Var_K": var, "spacing": spacing})
    say(f"  L={L:5d}  S={S:.6f}  Var(K)={var:.6f}  level spacing at zero={spacing:.5f}  spacing*ln(L)={spacing * np.log(L):.4f}")
res["part2"] = part2
Ls = np.array([r["L"] for r in part2], float)
Ss = np.array([r["S"] for r in part2])
Vs = np.array([r["Var_K"] for r in part2])
slopeS = np.polyfit(np.log(Ls[3:]), Ss[3:], 1)
slopeV = np.polyfit(np.log(Ls[3:]), Vs[3:], 1)
res["fit_S"] = {"slope": float(slopeS[0]), "const": float(slopeS[1])}
res["fit_Var"] = {"slope": float(slopeV[0]), "const": float(slopeV[1])}
say(f"  fit S      = {slopeS[0]:.5f} ln L + {slopeS[1]:.5f}   (CFT: 1/3, lattice constant 0.7261)")
say(f"  fit Var(K) = {slopeV[0]:.5f} ln L + {slopeV[1]:.5f}   (CFT: 1/3)")
check("2.1 entropy grows as (1/3) ln L", abs(slopeS[0] - 1 / 3) < 0.003, f"slope {slopeS[0]:.5f}")
check("2.2 variance of K_A grows as (1/3) ln L", abs(slopeV[0] - 1 / 3) < 0.01, f"slope {slopeV[0]:.5f}")

# ----------------------------------------------------------------------------
say("=" * 78)
say("Part 3: spacing of the modular energies")
sp_ = np.array([r["spacing"] for r in part2])
# asymptotic form  spacing = pi^2 / (ln L + const)
inv = np.pi ** 2 / sp_
fit3 = np.polyfit(np.log(Ls[3:]), inv[3:], 1)
res["fit_spacing"] = {"slope_of_pi2_over_spacing": float(fit3[0]), "const": float(fit3[1])}
say(f"  pi^2/spacing = {fit3[0]:.4f} ln L + {fit3[1]:.4f}   (asymptotic slope 1)")
check("3.1 pi^2/spacing grows linearly in ln L with slope 1", abs(fit3[0] - 1) < 0.03, f"slope {fit3[0]:.4f}")

n_ok = sum(c["ok"] for c in res["checks"])
res["summary"] = f"{n_ok}/{len(res['checks'])} checks passed"
say("=" * 78)
say(res["summary"])
with open(OUT, "w") as fh:
    json.dump(res, fh, indent=1)
with open(LOG, "w") as fh:
    fh.write("\n".join(_lines) + "\n")
sys.exit(0 if n_ok == len(res["checks"]) else 1)
