#!/usr/bin/env python3
"""
15_weight_fluctuations.py   (paper 2, Section 4.4)

Fluctuations of a smeared energy  O_w = int w(x) T(x) dx  near a corner at x = 0.
Conformal field theory: <T(x) T(y)> ~ c / (x - y)^4, so the variance of O_w is
finite when w vanishes to second order at the corner, and grows as
(c / 24 pi^2) ln L when w vanishes to first order (a boost).

The clock energy E_c and the boost energy E_K of Proposition 2 have weights
v(1-v) and v^2(1-v).  Both vanish to first order at the corner, and their
difference v(1-v)^2 vanishes to second order.  The test below shows on a lattice
that the difference has finite fluctuations, while each energy alone does not.

Model: free fermions on an infinite chain at half filling (c = 1, Fermi velocity 1).
A segment of L sites next to the corner has physical length 1, lattice spacing 1/L.
    O_w = L * sum_j w(j/L) h_j ,   h_j = -(1/2)(c_j^dag c_{j+1} + h.c.)
    Var(O_w) = L^2 ( Tr[M^2 G] - Tr[M G M G] ),  M the one-body matrix of sum_j w_j h_j,
    G_ab = <c_a^dag c_b> = sin(pi (a-b)/2) / (pi (a-b)).

Output: logs/15_weight_fluctuations.json, logs/15_weight_fluctuations.log
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "logs", "15_weight_fluctuations.log")
OUT = os.path.join(ROOT, "logs", "15_weight_fluctuations.json")
_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _lines.append(s)


res = {"checks": []}


def check(name, ok, detail=""):
    res["checks"].append({"name": name, "ok": bool(ok), "detail": str(detail)})
    say(("PASS " if ok else "FAIL ") + name + ("   " + str(detail) if detail else ""))


def G_matrix(n):
    i = np.arange(n)
    d = i[:, None] - i[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        G = np.sin(np.pi * d / 2.0) / (np.pi * d)
    G[d == 0] = 0.5
    return G


def variance(w):
    """Var of L * sum_j w_j h_j for bonds j = 1..L (sites 0..L)"""
    L = len(w)
    n = L + 1
    G = G_matrix(n)
    # M = sum_j w_j * (-1/2)(E_{j,j+1} + E_{j+1,j}); products with a tridiagonal matrix done by shifts
    def Mdot(A):
        out = np.zeros_like(A)
        out[:-1, :] += (-0.5 * w)[:, None] * A[1:, :]
        out[1:, :] += (-0.5 * w)[:, None] * A[:-1, :]
        return out
    MG = Mdot(G)
    t1 = np.trace(Mdot(MG))          # Tr[M M G]
    t2 = np.sum(MG * MG.T)           # Tr[M G M G]
    return L ** 2 * (t1 - t2)


WEIGHTS = {
    "first order at the corner: x (1-x)^3": lambda x: x * (1 - x) ** 3,
    "second order at the corner: x^2 (1-x)^3": lambda x: x ** 2 * (1 - x) ** 3,
    "third order at the corner: x^3 (1-x)^3": lambda x: x ** 3 * (1 - x) ** 3,
}
Ls = [64, 128, 256, 512, 1024, 2048, 4096]
table = {}
say("=" * 78)
say("Variance of O_w = int w T dx on a segment of L sites (physical length 1)")
for name, f in WEIGHTS.items():
    vals = []
    for L in Ls:
        x = (np.arange(1, L + 1)) / L          # bond j sits at distance j/L from the corner
        vals.append(float(variance(f(x))))
    table[name] = vals
    say(f"  {name}")
    say("     L:   " + "  ".join(f"{L:8d}" for L in Ls))
    say("     Var: " + "  ".join(f"{v:.4e}" for v in vals))
res["L"] = Ls
res["variance"] = table

v1 = np.array(table["first order at the corner: x (1-x)^3"])
v2 = np.array(table["second order at the corner: x^2 (1-x)^3"])
v3 = np.array(table["third order at the corner: x^3 (1-x)^3"])
lnL = np.log(np.array(Ls, float))
slope1 = np.polyfit(lnL[2:], v1[2:], 1)
pred = 1.0 / (24 * np.pi ** 2)
res["slope_first_order"] = float(slope1[0])
res["slope_prediction_c_over_24pi2"] = pred
say(f"  first order: Var = {slope1[0]:.6f} ln L + {slope1[1]:.6f}    prediction for the slope: 1/(24 pi^2) = {pred:.6f}")
check("1 a weight of first order at the corner has a variance that grows as (1/24 pi^2) ln L",
      abs(slope1[0] / pred - 1) < 0.03, f"slope/prediction = {slope1[0] / pred:.4f}")
inc2 = abs(v2[-1] - v2[-2])
inc3 = abs(v3[-1] - v3[-2])
inc1 = abs(v1[-1] - v1[-2])
res["last_increment"] = {"first": float(inc1), "second": float(inc2), "third": float(inc3)}
say(f"  change of the variance from L = 2048 to L = 4096: first order {inc1:.2e}, second order {inc2:.2e}, third order {inc3:.2e}")
check("2 a weight of second order at the corner has a variance that converges",
      inc2 < 0.02 * inc1 and abs(v2[-1] - v2[-3]) < 0.03 * abs(v1[-1] - v1[-3]))
check("3 a weight of third order at the corner has a variance that converges", inc3 < 0.02 * inc1)

# continuum value of the convergent variances: (c/8 pi^2) * regularized int int w(x) w(y)/(x-y)^4,
# equivalently (c/48 pi^2) int_0^inf k^3 |w_hat(k)|^2 dk / pi ... evaluated here by Fourier transform
def continuum_var(f, n=1 << 16, box=8.0):
    x = (np.arange(n) - n // 2) * (box / n)
    w = np.where((x > 0) & (x < 1), f(np.clip(x, 0, 1)), 0.0)
    wk = np.fft.fft(np.fft.ifftshift(w)) * (box / n)
    k = 2 * np.pi * np.fft.fftfreq(n, d=box / n)
    # <T(x)T(y)> for c = 1 (both chiralities): (1/(4 pi^2)) /(x-y)^4 with Fourier transform (1/(4 pi^2)) (pi/6) |k|^3
    return float(np.sum(np.abs(wk) ** 2 * np.abs(k) ** 3) * (2 * np.pi / box) / (2 * np.pi) * (1 / (4 * np.pi ** 2)) * (np.pi / 6))


c2 = continuum_var(WEIGHTS["second order at the corner: x^2 (1-x)^3"])
c3 = continuum_var(WEIGHTS["third order at the corner: x^3 (1-x)^3"])
res["continuum"] = {"second": c2, "third": c3}
say(f"  continuum values from <TT> = (1/4 pi^2)/(x-y)^4: second order {c2:.5f} (lattice {v2[-1]:.5f}), third order {c3:.5f} (lattice {v3[-1]:.5f})")
check("4 the convergent variances agree with the continuum two-point function of T within 3 percent",
      abs(v2[-1] / c2 - 1) < 0.03 and abs(v3[-1] / c3 - 1) < 0.03, f"ratios {v2[-1] / c2:.4f}, {v3[-1] / c3:.4f}")

# ----------------------------------------------------------------------------
say("=" * 78)
say("Part 2: the weights of Section 8.1 themselves (corner at x = 0, tip at x = 1, v = 1 - x)")
EXTRA = {
    "E_c - E_K with the tip: v (1-v)^2 = (1-x) x^2": lambda x: (1 - x) * x ** 2,
    "E_K - E_CKV with the tip: v^2 (1-v)^2 = (1-x)^2 x^2": lambda x: (1 - x) ** 2 * x ** 2,
    "E_c - E_K with a sharp cap at v = 0.1": lambda x: np.where(x <= 0.9, (1 - x) * x ** 2, 0.0),
}
extra = {}
LX = [128, 512, 2048]
for name, f in EXTRA.items():
    vals = []
    for L in LX:
        x = (np.arange(1, L + 1)) / L
        vals.append(float(variance(f(x))))
    extra[name] = vals
    say(f"  {name}")
    say("     L:   " + "  ".join(f"{L:10d}" for L in LX))
    say("     Var: " + "  ".join(f"{v_:.4e}" for v_ in vals))
res["extra_L"] = LX
res["extra_variance"] = extra
e1 = extra["E_c - E_K with the tip: v (1-v)^2 = (1-x) x^2"]
slope_tip = (e1[2] - e1[0]) / (np.log(LX[2]) - np.log(LX[0]))
res["slope_Ec_minus_EK_tip"] = float(slope_tip)
check("5 the variance of E_c - E_K grows as (1/24 pi^2) ln L: the clock weight is of first order at the tip",
      abs(slope_tip / pred - 1) < 0.03, f"slope/prediction = {slope_tip / pred:.4f}")
e2 = extra["E_K - E_CKV with the tip: v^2 (1-v)^2 = (1-x)^2 x^2"]
check("6 the variance of E_K - E_CKV converges (second order at both ends)", abs(e2[2] - e2[1]) < 1e-3 * e2[2])
e3 = extra["E_c - E_K with a sharp cap at v = 0.1"]
check("7 with a sharp cap the variance grows as a power of L", e3[2] / e3[1] > 10 and e3[1] / e3[0] > 10,
      f"ratios {e3[1] / e3[0]:.1f}, {e3[2] / e3[1]:.1f}")

n_ok = sum(c["ok"] for c in res["checks"])
res["summary"] = f"{n_ok}/{len(res['checks'])} checks passed"
say("=" * 78)
say(res["summary"])
with open(OUT, "w") as fh:
    json.dump(res, fh, indent=1)
with open(LOG, "w") as fh:
    fh.write("\n".join(_lines) + "\n")
sys.exit(0 if n_ok == len(res["checks"]) else 1)
