#!/usr/bin/env python3
"""
16_jt_count_test.py   (Section 8: what turns a trace into a count in two dimensions)

Two-sided Jackiw-Teitelboim gravity, H = P^2/2 + 2 exp(-L), L = renormalized length
(the clock variable of the source in this model).  Generalized eigenfunctions
    phi_k(L) = sqrt(rho(k)) K_{2ik}(4 e^{-L/2}),   rho(k) = (4/pi^2) k sinh(2 pi k),
are delta-normalized in k and behave as sqrt(2/pi) cos(k L + delta(k)) at large L.

Question.  How many independent states have energy k <= k_* and clock L <= L_b ?

Perturbative theory (continuous spectrum): the operator  T = P_E 1[L <= L_b] P_E  has
about L_b k_*/pi eigenvalues near one.  The number grows without bound with L_b.

Completed theory (known in two dimensions): the spectrum is discrete with level density
D(k) = e^{S_0} rho(k).  The energy window holds N_w = e^{S_0} int_0^{k_*} rho levels.
The length states |L> = sum_i phi_{k_i}(L)/sqrt(D(k_i)) |i> are then overcomplete.
The same operator T = int_{L <= L_b} |L><L| dL is an N_w x N_w matrix.

Measured: the number of eigenvalues of T above 1/2, and the naive sum over clock
states Tr T, as functions of L_b, for several N_w and three level statistics.

Output: logs/16_jt_count_test.json, logs/16_jt_count_test.log
"""
import json, os, sys, math
import numpy as np
import mpmath as mp
from scipy.special import loggamma, digamma
from scipy.optimize import brentq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "logs", "16_jt_count_test.log")
OUT = os.path.join(ROOT, "logs", "16_jt_count_test.json")
_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _lines.append(s)


res = {"checks": []}


def check(name, ok, detail=""):
    res["checks"].append({"name": name, "ok": bool(ok), "detail": str(detail)})
    say(("PASS " if ok else "FAIL ") + name + ("   " + str(detail) if detail else ""))


KSTAR = 1.0


def rho(k):
    return (4 / np.pi ** 2) * k * np.sinh(2 * np.pi * k)


def Ncum(k):
    """int_0^k rho"""
    return (4 / np.pi ** 2) * (2 * np.pi * k * np.cosh(2 * np.pi * k) - np.sinh(2 * np.pi * k)) / (4 * np.pi ** 2)


def delta(k):
    return np.imag(loggamma(2j * k)) - 2 * k * np.log(2.0)


def ddelta(k):
    return 2 * np.real(digamma(2j * k)) - 2 * np.log(2.0)


def T_pert(k, Lb):
    """kernel int_{-inf}^{Lb} phi_k phi_k' dL from the Wronskian, asymptotic wavefunctions at Lb (Lb >= 12)"""
    a = k * Lb + delta(k)
    K1, K2 = np.meshgrid(k, k, indexing="ij")
    A1, A2 = np.meshgrid(a, a, indexing="ij")
    with np.errstate(divide="ignore", invalid="ignore"):
        T = (2 / np.pi) * (K1 * np.sin(A1) * np.cos(A2) - K2 * np.cos(A1) * np.sin(A2)) / (K1 ** 2 - K2 ** 2)
    d = (Lb + ddelta(k)) / np.pi + np.sin(2 * a) / (2 * np.pi * k)
    T[np.arange(len(k)), np.arange(len(k))] = d
    return T


# ----------------------------------------------------------------------------
say("=" * 78)
say("Part 0: checks of the kernel")
# (a) asymptotic form against the exact Bessel function
mp.mp.dps = 30
errs = []
for k in (0.2, 0.6, 1.0):
    for L in (12.0, 20.0):
        exact = float(mp.sqrt(rho(k)) * mp.re(mp.besselk(2j * k, 4 * mp.exp(-L / 2))))
        asym = math.sqrt(2 / math.pi) * math.cos(k * L + float(delta(k)))
        errs.append(abs(exact - asym))
check("0.1 phi_k(L) = sqrt(2/pi) cos(kL + delta(k)) for L >= 12", max(errs) < 2e-4, f"max error {max(errs):.1e}")
# (b) diagonal formula against the off-diagonal one
kk = np.array([0.4, 0.4 * (1 + 1e-6)])
Tm = T_pert(kk, 30.0)
check("0.2 diagonal of the kernel is the limit of the off-diagonal formula", abs(Tm[0, 1] - Tm[0, 0]) < 1e-4,
      f"{Tm[0, 1]:.6f} vs {Tm[0, 0]:.6f}")
# (c) the kernel against direct quadrature of exact wavefunctions


def phi_exact(k, L):
    return float(mp.sqrt(rho(k)) * mp.re(mp.besselk(2j * k, 4 * mp.exp(-L / 2))))


Lq = np.linspace(-8.0, 14.0, 4401)
f1 = np.array([phi_exact(0.5, x) for x in Lq])
f2 = np.array([phi_exact(0.8, x) for x in Lq])
quad = float(np.trapezoid(f1 * f2, Lq))
form = T_pert(np.array([0.5, 0.8]), 14.0)[0, 1]
check("0.3 Wronskian formula equals direct quadrature of the exact wavefunctions", abs(quad - form) < 2e-4,
      f"{quad:.6f} vs {form:.6f}")

# ----------------------------------------------------------------------------
# perturbative operator on a quadrature grid in k (the number of nodes follows L_b)
def count_pert(Lb):
    n = max(400, int(1.2 * Lb))
    xg, wg = np.polynomial.legendre.leggauss(n)
    kg = 0.5 * KSTAR * (xg + 1)
    wk = 0.5 * KSTAR * wg
    T = T_pert(kg, Lb) * np.sqrt(np.outer(wk, wk))
    ev = np.linalg.eigvalsh(T)
    return int(np.sum(ev > 0.5)), float(np.sum(ev)), float(ev.max())


def levels(Nw, kind, rng):
    """N_w levels in (0, k_*] with density e^{S0} rho, and the density at each level"""
    eS0 = Nw / Ncum(KSTAR)
    if kind == "picket":
        u = np.arange(Nw) + 0.5
    elif kind == "poisson":
        u = np.sort(rng.uniform(0, Nw, size=Nw))
    else:  # GUE statistics: central eigenvalues of a random Hermitian matrix, unfolded with the semicircle
        n = 4 * Nw
        A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        H = (A + A.conj().T) / 2
        ev = np.linalg.eigvalsh(H) / math.sqrt(n)          # semicircle of radius 2

        def cdf(x):
            x = np.clip(x, -2, 2)
            return n * (0.5 + x * np.sqrt(4 - x * x) / (4 * np.pi) + np.arcsin(x / 2) / np.pi)
        uu = cdf(ev) - (n / 2 - Nw / 2)
        u = uu[(uu > 0) & (uu < Nw)]                       # the levels that fall in the window (about N_w)
    k = np.array([brentq(lambda t: eS0 * Ncum(t) - ui, 1e-9, KSTAR) for ui in u])
    k = k[np.concatenate(([True], np.diff(k) > 1e-10))]   # drop exact duplicates
    return k, eS0 * rho(k), eS0


def count_fixed(lev, Lb):
    k, D, eS0 = lev
    T = T_pert(k, Lb) / np.sqrt(np.outer(D, D))
    ev = np.linalg.eigvalsh(T)
    return int(np.sum(ev > 0.5)), float(np.sum(ev)), float(ev.min()), float(ev.max()), len(k)


def predicted(Nw, Lb):
    """int_0^{k_*} min(D(k), L_b/pi) dk with D = e^{S0} rho: one state per level where the levels are sparse,
    one state per unit of phase space volume where they are dense"""
    eS0 = Nw / Ncum(KSTAR)
    kk = np.linspace(1e-6, KSTAR, 20001)
    return float(np.trapezoid(np.minimum(eS0 * rho(kk), Lb / np.pi), kk))


say("=" * 78)
say("Part 1: number of states with k <= 1 and clock L <= L_b")
rng = np.random.default_rng(20261128)
LBS = [12, 20, 30, 45, 60, 90, 120, 180, 240, 360, 480, 720, 960, 1440, 1920, 2880]
pert = [count_pert(Lb) for Lb in LBS]
res["Lb"] = LBS
res["perturbative"] = [{"Lb": Lb, "n_half": p[0], "trace": p[1], "max_eig": p[2]} for Lb, p in zip(LBS, pert)]
say("  L_b:                 " + " ".join(f"{Lb:5d}" for Lb in LBS))
say("  perturbative count:  " + " ".join(f"{p[0]:5d}" for p in pert))
say("  L_b k_*/pi:          " + " ".join(f"{Lb * KSTAR / np.pi:5.0f}" for Lb in LBS))
comp = {}
for Nw in (20, 40, 80):
    say(f"  N_w={Nw:3d} prediction:  " + " ".join(f"{predicted(Nw, Lb):5.0f}" for Lb in LBS) +
        f"   (saturation at L_b = pi D(k_*) = {np.pi * Nw / Ncum(KSTAR) * rho(KSTAR):.0f})")
    for kind in ("gue", "picket", "poisson"):
        lev = levels(Nw, kind, rng)
        rows = [count_fixed(lev, Lb) for Lb in LBS]
        comp[f"{Nw}_{kind}"] = [{"Lb": Lb, "n_half": r[0], "trace": r[1], "min_eig": r[2], "max_eig": r[3], "levels": r[4],
                                 "predicted": predicted(Nw, Lb)} for Lb, r in zip(LBS, rows)]
        say(f"  N_w={Nw:3d} {kind:8s}:    " + " ".join(f"{r[0]:5d}" for r in rows) + f"   (levels in the window: {rows[0][4]})")
res["completed"] = comp

p_counts = np.array([p[0] for p in pert], float)
dev = max(abs(p_counts[j] - LBS[j] * KSTAR / np.pi) for j in range(len(LBS)))
check("1.1 perturbative count equals L_b k_*/pi within 2 states: it grows without bound", dev <= 2.0, f"largest deviation {dev:.2f}")
worst_p, worst_g = 0.0, 0.0
for Nw in (20, 40, 80):
    for r in comp[f"{Nw}_picket"]:
        worst_p = max(worst_p, abs(r["n_half"] - r["predicted"]))
    for r in comp[f"{Nw}_gue"]:
        worst_g = max(worst_g, abs(r["n_half"] - r["predicted"]) / max(4.0, r["predicted"]))
check("1.2 completed theory, equally spaced levels: count = int min(D(k), L_b/pi) dk within 1.5 states", worst_p <= 1.5,
      f"largest deviation {worst_p:.2f}")
check("1.2b completed theory, random-matrix levels: the same law within 20 percent", worst_g < 0.2,
      f"largest relative deviation {worst_g:.3f}")
ok = all(comp[f"{Nw}_picket"][-1]["n_half"] == comp[f"{Nw}_picket"][-1]["levels"] for Nw in (20, 40, 80))
ok &= all(comp[f"{Nw}_gue"][-1]["n_half"] >= 0.97 * comp[f"{Nw}_gue"][-1]["levels"] for Nw in (20, 40, 80))
check("1.3 the count saturates at the number of levels once L_b exceeds pi D(k_*) "
      "(exactly for equal spacing, at least 97 percent for random-matrix levels)", ok)
r40 = comp["40_picket"]
check("1.4 the naive sum over clock states (Tr T) keeps growing linearly after the count has saturated",
      r40[-1]["trace"] > 5 * 40 and abs(r40[-1]["trace"] / r40[-2]["trace"] - LBS[-1] / LBS[-2]) < 0.05,
      f"N_w = 40: Tr T = {r40[-2]['trace']:.0f} at L_b = {LBS[-2]}, {r40[-1]['trace']:.0f} at L_b = {LBS[-1]}")
check("1.5 equal spacing, three and six times the saturation point: every eigenvalue of T exceeds one",
      r40[-1]["min_eig"] > 1.0 and comp["20_picket"][-1]["min_eig"] > 1.0,
      f"smallest eigenvalue {r40[-1]['min_eig']:.2f} (N_w = 40), {comp['20_picket'][-1]['min_eig']:.2f} (N_w = 20)")
say("  Poisson statistics: counts at the largest L_b are " +
    ", ".join(f"{comp[f'{Nw}_poisson'][-1]['n_half']} of {comp[f'{Nw}_poisson'][-1]['levels']}" for Nw in (20, 40, 80)) +
    " (near-degenerate levels are resolved only at larger L_b)")

# ----------------------------------------------------------------------------
say("=" * 78)
say("Part 1b: saturation for equally spaced and for random-matrix levels")
sat = []
for Nw in (20, 40, 80):
    Lsat = float(np.pi * Nw / Ncum(KSTAR) * rho(KSTAR))
    lev = levels(Nw, "picket", rng)
    row = {"Nw": Nw, "L_sat": Lsat, "picket": [], "gue": []}
    for mult in (1.0, 1.2, 2.0, 3.0):
        c = count_fixed(lev, mult * Lsat)
        row["picket"].append({"mult": mult, "fraction": c[0] / c[4], "min_eig": c[2]})
    for seed in range(3):
        lev_g = levels(Nw, "gue", np.random.default_rng(1000 + 10 * Nw + seed))
        for mult in (1.0, 2.0, 3.0):
            c = count_fixed(lev_g, mult * Lsat)
            row["gue"].append({"seed": seed, "mult": mult, "fraction": c[0] / c[4], "min_eig": c[2]})
    sat.append(row)
    say(f"  N_w={Nw:3d}  equal spacing: " + "  ".join(f"{q_['mult']:.1f}x: {q_['fraction']:.2f}, min eig {q_['min_eig']:.2f}" for q_ in row["picket"]))
    for mult in (1.0, 2.0, 3.0):
        fr = [q_["fraction"] for q_ in row["gue"] if q_["mult"] == mult]
        me = [q_["min_eig"] for q_ in row["gue"] if q_["mult"] == mult]
        say(f"           random matrix, {mult:.0f}x: fraction above 1/2 = " + ", ".join(f"{x_:.2f}" for x_ in fr) +
            "   smallest eigenvalue = " + ", ".join(f"{x_:.2f}" for x_ in me))
res["saturation"] = sat
fr1 = [q_["fraction"] for r_ in sat for q_ in r_["gue"] if q_["mult"] == 1.0]
fr3 = [q_["fraction"] for r_ in sat for q_ in r_["gue"] if q_["mult"] == 3.0]
res["gue_fraction_at_saturation"] = {"min": min(fr1), "median": float(np.median(fr1)), "max": max(fr1)}
res["gue_fraction_at_3x"] = {"min": min(fr3), "median": float(np.median(fr3)), "max": max(fr3)}
check("1.6 random-matrix levels: at L_b = pi D(k_*) between 80 and 100 percent of the levels are resolved",
      min(fr1) > 0.8, f"min {min(fr1):.2f}, median {np.median(fr1):.2f}, max {max(fr1):.2f}")
check("1.7 random-matrix levels: at three times that bound at least 95 percent are resolved", min(fr3) >= 0.95,
      f"min {min(fr3):.2f}, median {np.median(fr3):.2f}")
pm = [q_["min_eig"] for r_ in sat for q_ in r_["picket"] if q_["mult"] == 2.0]
check("1.8 equal spacing: the smallest eigenvalue of T is about two at twice the saturation point",
      all(1.6 < x_ < 2.4 for x_ in pm), ", ".join(f"{x_:.2f}" for x_ in pm))

# ----------------------------------------------------------------------------
say("=" * 78)
say("Part 2: the count against the trace")
p2 = []
for eS0 in (1.0, 5.0, 25.0):
    for ks in (0.5, 1.0, 1.5):
        size = float(Ncum(ks))
        p2.append({"eS0": eS0, "k_star": ks, "trace_int_rho": size, "levels": eS0 * size,
                   "entropy_of_count": math.log(eS0 * size), "2pi_k": 2 * math.pi * ks})
        say(f"  e^S0={eS0:5.1f} k_*={ks:3.1f}: int rho = {size:9.3f}   levels = {eS0 * size:10.1f}   ln(levels) = {math.log(eS0 * size):7.3f}   2 pi k_* = {2 * math.pi * ks:6.3f}")
res["part2"] = p2
say("  (the number of levels is an input: it is e^{S_0} times the trace by construction)")

n_ok = sum(c["ok"] for c in res["checks"])
res["summary"] = f"{n_ok}/{len(res['checks'])} checks passed"
say("=" * 78)
say(res["summary"])
with open(OUT, "w") as fh:
    json.dump(res, fh, indent=1)
with open(LOG, "w") as fh:
    fh.write("\n".join(_lines) + "\n")
sys.exit(0 if n_ok == len(res["checks"]) else 1)
