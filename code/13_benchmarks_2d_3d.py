#!/usr/bin/env python3
"""
13_benchmarks_2d_3d.py   (paper 2, Section 6)

Two cases in which the exact answer is known.

Part 1 (two dimensions, JT gravity).  Two-sided pure JT gravity is the quantum
        mechanics H = P^2/2 + 2 exp(-L) on L^2(R, dL) (Harlow and Jafferis).
        1a  The number of states below a fixed energy grows linearly with the
            infrared box: the bounded-energy subspace is infinite dimensional.
        1b  The spectral measure seen from a fixed point L0 converges, and equals
            (4/pi^2) k sinh(2 pi k) K_{2ik}(4 e^{-L0/2})^2 dk  (Kontorovich-Lebedev).
            As L0 -> -infinity the k dependence is k sinh(2 pi k): the density
            of states sinh(2 pi sqrt(2E)) of the Euclidean disk.
        1c  Trace of the bounded-energy projection with that density: finite, with
            exponent 2 pi k = 2 pi sqrt(2E).
Part 2 (three dimensions).
        2a  Cardy formula with the Brown-Henneaux central charge equals A/4G for the
            BTZ black hole (symbolic identity).
        2b  The exact density of Virasoro primaries rho_0(P) = 4 sqrt2 sinh(2 pi b P)
            sinh(2 pi P/b) versus the Cardy exponent.
        2c  Heisenberg current with a twisted Sugawara generator: the level cancels in
            the Cardy formula and the entropy is 2 pi q J_0.

Output: logs/13_benchmarks_2d_3d.json, logs/13_benchmarks_2d_3d.log
"""
import json, os, sys, math
import numpy as np
import sympy as sp
import mpmath as mp
from scipy.linalg import eigh_tridiagonal
from scipy.integrate import quad

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "logs", "13_benchmarks_2d_3d.log")
OUT = os.path.join(ROOT, "logs", "13_benchmarks_2d_3d.json")
_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _lines.append(s)


res = {"checks": []}


def check(name, ok, detail=""):
    res["checks"].append({"name": name, "ok": bool(ok), "detail": str(detail)})
    say(("PASS " if ok else "FAIL ") + name + ("   " + str(detail) if detail else ""))


# ----------------------------------------------------------------------------
# Part 1: Liouville quantum mechanics
# ----------------------------------------------------------------------------
say("=" * 78)
say("Part 1: H = P^2/2 + 2 exp(-L) on a box [Lmin, Lmax]")
LMIN, HSTEP = -7.0, 0.01
KMAX = 1.5
EMAX = 0.5 * KMAX ** 2


def solve(Lmax):
    L = np.arange(LMIN + HSTEP, Lmax, HSTEP)
    diag = 1.0 / HSTEP ** 2 + 2.0 * np.exp(-L)
    off = -0.5 / HSTEP ** 2 * np.ones(len(L) - 1)
    E, V = eigh_tridiagonal(diag, off, select="v", select_range=(0.0, EMAX))
    V = V / math.sqrt(HSTEP)                       # unit norm in L^2(dL)
    return L, E, V


def Kik(k, x):
    return float(mp.re(mp.besselk(2j * k, x)))


def ldos_exact(k, L0):
    return (4 / math.pi ** 2) * k * math.sinh(2 * math.pi * k) * Kik(k, 4 * math.exp(-L0 / 2)) ** 2


windows = [(0.3, 0.6), (0.6, 0.9), (0.9, 1.2), (1.2, 1.5)]
part1 = []
for Lmax in (40.0, 80.0, 160.0, 320.0, 640.0):
    L, E, V = solve(Lmax)
    k = np.sqrt(2 * E)
    row = {"Lmax": Lmax, "N_states_below_E": int(len(E)), "N_over_box": len(E) / (Lmax - LMIN)}
    for L0 in (0.0, 2.0):
        j0 = int(np.argmin(np.abs(L - L0)))
        w = V[j0, :] ** 2
        vals = []
        for (k1, k2) in windows:
            num = float(np.sum(w[(k >= k1) & (k < k2)]))
            ex, _ = quad(lambda kk: ldos_exact(kk, L[j0]), k1, k2, epsabs=1e-12, epsrel=1e-10)
            vals.append({"window": [k1, k2], "lattice": num, "exact": ex, "ratio": num / ex})
        row[f"L0={L0}"] = vals
    part1.append(row)
    say(f"  Lmax={Lmax:6.1f}  states with k <= {KMAX}: {row['N_states_below_E']:5d}   per unit box length {row['N_over_box']:.4f}"
        f"   (free value kmax/pi = {KMAX / math.pi:.4f})")
    for L0 in (0.0, 2.0):
        say(f"      spectral measure at L0={L0}: " +
            "  ".join(f"[{v_['window'][0]},{v_['window'][1]}): {v_['ratio']:.4f}" for v_ in row[f'L0={L0}']))
res["part1"] = part1
Ns = [r["N_states_below_E"] for r in part1]
check("1a number of states below fixed energy doubles when the box doubles",
      all(abs(Ns[i + 1] / Ns[i] - 2) < 0.1 for i in range(len(Ns) - 1)), str(Ns))
last = part1[-1]
check("1b spectral measure at a fixed point converges to (4/pi^2) k sinh(2 pi k) K_{2ik}^2 dk",
      all(abs(v_["ratio"] - 1) < 0.02 for L0 in (0.0, 2.0) for v_ in last[f"L0={L0}"]))
# k dependence at L0 -> -infinity: K_nu(x)^2 ~ (pi/2x) e^{-2x} [1 + (4 nu^2 - 1)/(4x)], nu = 2ik
rat = []
for L0 in (-4.0, -6.0, -8.0, -10.0):
    x = 4 * mp.exp(-L0 / 2)
    r1 = float((mp.re(mp.besselk(1j, x)) / mp.re(mp.besselk(3j, x))) ** 2)     # k = 0.5 and k = 1.5
    lead = 1 + 4 * (1.5 ** 2 - 0.5 ** 2) / float(x)
    rat.append({"L0": L0, "x": float(x), "K_ratio_k0.5_over_k1.5": r1, "asymptotic": lead})
    say(f"  L0={L0:5.1f}: K_(2ik)(x)^2 ratio between k = 0.5 and k = 1.5: {r1:.6f}   1 + 8/x = {lead:.6f}")
res["part1_asymptotic"] = rat
check("1b' the Bessel factor loses its k dependence as L0 -> -infinity (ratio = 1 + 8/x + O(1/x^2))",
      abs(rat[-1]["K_ratio_k0.5_over_k1.5"] - 1) < 0.02
      and all(abs(r_["K_ratio_k0.5_over_k1.5"] - r_["asymptotic"]) < 60 / r_["x"] ** 2 for r_ in rat))
# 1c: trace of the bounded-energy projection with density sinh(2 pi sqrt(2E)) dE = k sinh(2 pi k) dk
tr = []
for kk in (1.0, 2.0, 4.0, 8.0):
    val = (2 * math.pi * kk * math.cosh(2 * math.pi * kk) - math.sinh(2 * math.pi * kk)) / (4 * math.pi ** 2)
    num, _ = quad(lambda t: t * math.sinh(2 * math.pi * t), 0, kk, epsrel=1e-12)
    tr.append({"k": kk, "trace": val, "quad": num, "ln_trace": math.log(val), "2pi_k": 2 * math.pi * kk})
    say(f"  k={kk:4.1f}  int_0^k t sinh(2 pi t) dt = {val:.6e}   ln = {math.log(val):.4f}   2 pi k = {2 * math.pi * kk:.4f}")
res["part1_trace"] = tr
check("1c closed form of the trace and exponent 2 pi k",
      all(abs(t_["trace"] / t_["quad"] - 1) < 1e-9 for t_ in tr) and abs(tr[-1]["ln_trace"] / tr[-1]["2pi_k"] - 1) < 0.05)

# ----------------------------------------------------------------------------
# Part 2: three dimensions
# ----------------------------------------------------------------------------
say("=" * 78)
say("Part 2: three dimensions")
G, ell, rp, rm = sp.symbols("G ell r_p r_m", positive=True)
c = 3 * ell / (2 * G)
M = (rp ** 2 + rm ** 2) / (8 * G * ell ** 2)
J = rp * rm / (4 * G * ell)
L0 = (M * ell + J) / 2
L0b = (M * ell - J) / 2
x1 = sp.factor(c * L0 / 6)
x2 = sp.factor(c * L0b / 6)
say("  c L0/6 =", x1, "   c L0bar/6 =", x2)
check("2a.1 c L0/6 = ((r_+ + r_-)/(8G))^2", sp.simplify(x1 - ((rp + rm) / (8 * G)) ** 2) == 0)
check("2a.2 c L0bar/6 = ((r_+ - r_-)/(8G))^2", sp.simplify(x2 - ((rp - rm) / (8 * G)) ** 2) == 0)
S_cardy = 2 * sp.pi * (rp + rm) / (8 * G) + 2 * sp.pi * (rp - rm) / (8 * G)     # r_+ >= r_-
check("2a.3 Cardy entropy = 2 pi r_+/(4G) = A/(4G)", sp.simplify(S_cardy - 2 * sp.pi * rp / (4 * G)) == 0)

p2b = []
for cc in (25.0, 100.0, 1000.0):
    Q = math.sqrt((cc - 1) / 6)
    bq = (Q - math.sqrt(Q * Q - 4)) / 2
    for hfac in (0.5, 2.0, 10.0):
        h = (cc - 1) / 24 * (1 + hfac)          # above the black hole threshold (c-1)/24
        P = math.sqrt(h - (cc - 1) / 24)
        ln_rho = math.log(4 * math.sqrt(2)) + float(mp.log(mp.sinh(2 * math.pi * bq * P))) + float(mp.log(mp.sinh(2 * math.pi * P / bq)))
        cardy = 2 * math.pi * math.sqrt((cc - 1) / 6 * (h - (cc - 1) / 24))
        p2b.append({"c": cc, "h_over_threshold": 1 + hfac, "ln_rho0": ln_rho, "cardy": cardy, "ratio": ln_rho / cardy})
        say(f"  c={cc:7.1f}  h/(c-1)*24={1 + hfac:5.1f}  ln rho_0 = {ln_rho:.4f}   2 pi sqrt((c-1)/6 (h-(c-1)/24)) = {cardy:.4f}   ratio {ln_rho / cardy:.5f}")
res["part2b"] = p2b
check("2b exact density of primaries has the Cardy exponent (ratio -> 1 at large c)",
      all(abs(r_["ratio"] - 1) < 0.02 for r_ in p2b if r_["c"] >= 100))

k, J0, qq = sp.symbols("k J_0 q", positive=True)
# twisted Sugawara: T = J^2/k + q J', {J(x), J(x')} = (k/2) delta'  =>  classical c = 6 k q^2 (c/12 = k q^2/2), L_0 = J_0^2/k
c_sug = 6 * k * qq ** 2
S_sug = 2 * sp.pi * sp.sqrt(c_sug * (J0 ** 2 / k) / 6)
check("2c Cardy entropy of the twisted Sugawara generator = 2 pi q J_0 (level cancels)",
      sp.simplify(S_sug - 2 * sp.pi * qq * J0) == 0)
# verify the central charge of the twisted Sugawara generator from the transformation law.
# Local normalization that matches the modes [J_m, J_n] = (k/2) m delta_{m+n}:
#   {J(x), J(x')} = (k/4 pi) delta'(x - x'),   T = (2 pi/k) J^2 + q J'.
x = sp.symbols("x", real=True)
Jf = sp.Function("J")(x)
gf = sp.Function("g")(x)
Tdens = 2 * sp.pi * Jf ** 2 / k + qq * sp.diff(Jf, x)
dH = sp.diff(gf * Tdens, Jf) - sp.diff(gf * qq, x)          # functional derivative of int g T
dJ = k / (4 * sp.pi) * sp.diff(dH, x)
check("2c.1 delta_g J = (g J)' - (k q/4 pi) g''",
      sp.simplify(sp.expand(dJ - sp.diff(gf * Jf, x) + k * qq / (4 * sp.pi) * sp.diff(gf, x, 2))) == 0)
eps_ = sp.symbols("epsilon")
Jv = Jf + eps_ * dJ
dT = sp.diff(2 * sp.pi * Jv ** 2 / k + qq * sp.diff(Jv, x), eps_).subs(eps_, 0).doit()
target = gf * sp.diff(Tdens, x) + 2 * sp.diff(gf, x) * Tdens - (c_sug / (24 * sp.pi)) * sp.diff(gf, x, 3)
check("2c.2 delta_g T = g T' + 2 g' T - (c/24 pi) g''' with c = 6 k q^2",
      sp.simplify(sp.expand(dT - target)) == 0)
res["sugawara_central_charge"] = "c = 6 k q^2, L_0 = J_0^2/k, Cardy entropy 2 pi q J_0"

n_ok = sum(c_["ok"] for c_ in res["checks"])
res["summary"] = f"{n_ok}/{len(res['checks'])} checks passed"
say("=" * 78)
say(res["summary"])
with open(OUT, "w") as fh:
    json.dump(res, fh, indent=1)
with open(LOG, "w") as fh:
    fh.write("\n".join(_lines) + "\n")
sys.exit(0 if n_ok == len(res["checks"]) else 1)
