"""
Joint restriction of the corner pair: a test in the corner cell model.

Model.  The sphere of generators is divided into n cells of equal solid angle.
Cell i carries the pair (k_i, mu_i): k_i = (area of the cell)/(8 pi G) >= 0 and mu_i is the
cell average of lambda - gamma, with [mu_i, k_j] = i hbar delta_ij.
We use t_i = k_i Lambda / (2 pi hbar), the area of the cell in units of 16 pi^2 G hbar / Lambda.
A window of width Lambda on every mu_i is the projection with kernel  prod_i sinc(t_i - t_i')
(normalized sinc).  A region C of areas gives T = 1_C  Pi_window  1_C.

x = (Lambda / 4 pi^2) s   where s = A / (4 G hbar) is the dimensionless area bound.

Parts
 1  one cell: spectrum of the time- and band-limiting operator, trace = x
 2  two and three cells on the simplex  sum t_i <= x : trace = x^n / n!
 3  the clock region  sum t_i <= sqrt(x/n) sum sqrt(t_i): volume constant v_*
 4  dependence of the trace (Liouville volume) on the angular resolution n
 5  states with concentration >= 1/2 in the window: lower bound from product boxes,
    upper bounds from the one-cell weighted operator, vanishing at one cell per unit
 6  compact conjugate variable (integer areas, m >= 0 and m >= 1): exact counts, growth rates
 7  the weight exp(-s_hat): partition function zeta^n, entropy per cell
 8  window widths singled out by the criteria, and the spherical window

Run: .venv/bin/python code/09_joint_restriction.py
"""
import json
import math
from fractions import Fraction

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import integrate, optimize, special
from scipy.special import roots_legendre

OUT = {}
rng = np.random.default_rng(20261127)


def gl(m, a=0.0, b=1.0):
    u, w = leggauss(m)
    return 0.5 * (b - a) * (u + 1.0) + a, 0.5 * (b - a) * w


def nystrom(points, weights):
    """Eigenvalues of the kernel prod_i sinc(t_i - t_i') on a weighted point set."""
    K = np.ones((len(weights), len(weights)))
    for d in range(points.shape[1]):
        K *= np.sinc(points[:, d][:, None] - points[:, d][None, :])
    sw = np.sqrt(weights)
    return np.linalg.eigvalsh(sw[:, None] * K * sw[None, :])[::-1]


def cell_spectrum(c, m=None):
    """Eigenvalues of sinc(t - t') on [0, c].  Shannon number c."""
    m = m or int(6 * c) + 80
    t, w = gl(m, 0.0, c)
    return nystrom(t[:, None], w)


# ----------------------------------------------------------------------------- 1
print("1. One cell: sinc kernel on [0, x]")
print("   x      trace     #(lam>1/2)   lam_0            1-lam_0      sum lam^2")
rows = []
for c in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
    lam = cell_spectrum(c)
    rows.append([c, float(lam.sum()), int((lam > 0.5).sum()), float(lam[0]), float(1 - lam[0]), float((lam ** 2).sum())])
    print(f"   {c:5.1f}  {lam.sum():9.6f}  {int((lam > 0.5).sum()):6d}      {lam[0]:.12f}  {1 - lam[0]:.3e}   {(lam ** 2).sum():.4f}")
OUT["one_cell"] = rows
# convergence of the quadrature
l1, l2 = cell_spectrum(8.0, 100), cell_spectrum(8.0, 200)
OUT["one_cell_quadrature_change"] = float(np.max(np.abs(l1[:12] - l2[:12])))
print(f"   change of the first 12 eigenvalues between 100 and 200 nodes at x=8: {OUT['one_cell_quadrature_change']:.2e}")

# ----------------------------------------------------------------------------- 2
print("\n2. Simplex  sum t_i <= x  with n = 2, 3 cells (Duffy map, Gauss-Legendre)")


def simplex_nodes(n, x, m):
    u, w = gl(m)
    if n == 2:
        U1, U2 = np.meshgrid(u, u, indexing="ij")
        W = np.outer(w, w) * x ** 2 * (1 - U1)
        P = np.stack([x * U1, x * (1 - U1) * U2], -1).reshape(-1, 2)
        return P, W.ravel()
    U1, U2, U3 = np.meshgrid(u, u, u, indexing="ij")
    W = w[:, None, None] * w[None, :, None] * w[None, None, :] * x ** 3 * (1 - U1) ** 2 * (1 - U2)
    P = np.stack([x * U1, x * (1 - U1) * U2, x * (1 - U1) * (1 - U2) * U3], -1).reshape(-1, 3)
    return P, W.ravel()


print("   n   x     nodes   trace      x^n/n!     #(lam>1/2)   #(lam>0.9)   lam_0")
rows = []
for n, x, m in ((2, 6.0, 40), (2, 6.0, 56), (2, 12.0, 56), (2, 12.0, 72), (3, 5.0, 14), (3, 5.0, 18), (3, 8.0, 18)):
    P, W = simplex_nodes(n, x, m)
    lam = nystrom(P, W)
    vol = x ** n / math.factorial(n)
    rows.append([n, x, len(W), float(lam.sum()), vol, int((lam > 0.5).sum()), int((lam > 0.9).sum()), float(lam[0])])
    print(f"   {n}  {x:5.1f}  {len(W):6d}  {lam.sum():9.4f}  {vol:9.4f}   {int((lam > 0.5).sum()):6d}      {int((lam > 0.9).sum()):6d}     {lam[0]:.10f}")
OUT["simplex"] = rows

# ----------------------------------------------------------------------------- 3
print("\n3. Clock region  sum tau_i <= sum sqrt(tau_i)  (tau_i = n t_i / x)")


def I_beta(b):
    return 1.0 / b + math.exp(b / 4) * math.sqrt(math.pi / b) * (1 + math.erf(math.sqrt(b) / 2)) / 2


# check the closed form of I(beta) = int_0^inf exp(-beta (tau - sqrt tau)) d tau
chk = max(abs(I_beta(b) - integrate.quad(lambda u: 2 * u * math.exp(-b * (u * u - u)), 0, np.inf)[0]) for b in (0.5, 1.0, 2.5, 6.0))
res = optimize.minimize_scalar(I_beta, bounds=(0.2, 10.0), method="bounded", options={"xatol": 1e-12})
beta_star, v_star = float(res.x), float(res.fun)
OUT["I_beta_check"] = chk
OUT["beta_star"], OUT["v_star"], OUT["v_star_over_e"] = beta_star, v_star, v_star / math.e
print(f"   closed form of I(beta) agrees with quadrature within {chk:.1e}")
print(f"   v_* = min_beta I(beta) = {v_star:.6f} at beta = {beta_star:.5f};   v_*/e = {v_star / math.e:.6f}")

# exact V_1 and V_2 (disc of radius 1/sqrt 2 centred at (1/2,1/2), weight 4 u1 u2)
def V2_exact():
    def inner(u1):
        d = 0.5 - (u1 - 0.5) ** 2
        if d <= 0:
            return 0.0
        hi, lo = 0.5 + math.sqrt(d), max(0.0, 0.5 - math.sqrt(d))
        return 2 * u1 * (hi * hi - lo * lo)
    return integrate.quad(inner, 0.0, 0.5 + math.sqrt(0.5), limit=200, points=[0.5 - math.sqrt(0.25), 1.0])[0]


# tilted Monte Carlo: tau_i i.i.d. with density exp(-beta g)/I, g = tau - sqrt(tau)
ug = np.linspace(0.0, 0.5 + 12.0 / math.sqrt(2 * beta_star), 400001)
pdf = 2 * ug * np.exp(-beta_star * (ug * ug - ug))
cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(ug))])
cdf /= cdf[-1]


def V_mc(n, nsamp=400000, batch=100000):
    acc, acc2, tot = 0.0, 0.0, 0
    for _ in range(nsamp // batch):
        u = np.interp(rng.random((batch, n)), cdf, ug)
        G = (u * u - u).sum(1)
        wgt = np.where(G <= 0, np.exp(beta_star * G), 0.0)
        acc += wgt.sum()
        acc2 += (wgt ** 2).sum()
        tot += batch
    mean = acc / tot
    err = math.sqrt(max(acc2 / tot - mean ** 2, 0.0) / tot)
    return n * math.log(v_star) + math.log(mean), err / mean


lnV = {1: 0.0}
v2 = V2_exact()
lnV[2] = math.log(v2)
mc1, e1 = V_mc(1)
mc2, e2 = V_mc(2)
print(f"   V_1 = 1 exactly; tilted Monte Carlo gives {math.exp(mc1):.5f} (rel. err {e1:.1e})")
print(f"   V_2 = {v2:.6f} by quadrature; tilted Monte Carlo gives {math.exp(mc2):.5f} (rel. err {e2:.1e})")
OUT["V1_mc"], OUT["V2_quad"], OUT["V2_mc"] = math.exp(mc1), v2, math.exp(mc2)
rows = []
print("   n     ln V_n     V_n^(1/n)   rel. MC error")
for n in list(range(3, 21)) + list(range(22, 114, 2)) + [128]:
    lv, er = V_mc(n, nsamp=400000 if n <= 20 or n == 128 else 100000)
    lnV[n] = lv
    rows.append([n, lv, math.exp(lv / n), er])
    if n in (3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128):
        print(f"   {n:3d}  {lv:9.4f}   {math.exp(lv / n):.5f}    {er:.1e}")
OUT["V_n"] = rows

# ----------------------------------------------------------------------------- 4
print("\n4. Trace count as a function of the angular resolution n")


def ln_simplex(n, x):
    return n * math.log(x) - math.lgamma(n + 1)


def ln_clock(n, x):
    if n in lnV:
        return n * math.log(x / n) + lnV[n]
    return None


rows = []
print("   x      max_n ln(x^n/n!)   at n    /x        max_n ln Tr(clock)  at n    /x      first n with x^n/n! < 1/2")
for x in (10.0, 20.0, 40.0, 80.0):
    ns = np.arange(1, int(6 * x))
    ls = np.array([ln_simplex(int(n), x) for n in ns])
    i = int(np.argmax(ls))
    n_empty = int(ns[np.argmax((ls < math.log(0.5)) & (ns > x))])
    cl = [(ln_clock(int(n), x), int(n)) for n in ns if int(n) in lnV]
    cmax, cn = max(cl)
    rows.append([x, float(ls[i]), int(ns[i]), float(ls[i] / x), cmax, cn, cmax / x, n_empty, n_empty / x])
    print(f"   {x:5.1f}  {ls[i]:10.3f}        {int(ns[i]):4d}   {ls[i] / x:.4f}    {cmax:10.3f}        {cn:4d}   {cmax / x:.4f}    {n_empty:5d}  (= {n_empty / x:.3f} x)")
OUT["trace_vs_n"] = rows
OUT["curves_x"] = 40.0
OUT["curve_simplex"] = [[int(n), ln_simplex(int(n), 40.0)] for n in range(1, 130)]
OUT["curve_clock"] = [[int(n), ln_clock(int(n), 40.0)] for n in sorted(lnV) if n <= 128]
print(f"   limits: simplex rate 1, clock rate v_*/e = {v_star / math.e:.4f}")

# ----------------------------------------------------------------------------- 5
print("\n5. States with concentration >= 1/2 in the window")
print("   5a. lower bound from the product box [0, x/n]^n")
THETA = 0.5
L = math.log(1 / THETA)


def ln_box_count(x, n, bins_per_cell=40):
    """ln of #{(j_1..j_n): prod lam_{j_i}(x/n) >= THETA}, rounded down (each cost rounded up)."""
    lam = cell_spectrum(x / n)
    D = bins_per_cell * n + 400
    delta = L / D
    cost = np.where(lam > 1 - 1e-13, 0.0, -np.log(np.clip(lam, 1e-300, 1.0)))
    b = np.maximum(1, np.ceil(cost / delta - 1e-12)).astype(np.int64)
    b = b[b <= D]
    if len(b) == 0:
        return -np.inf
    p = np.bincount(b, minlength=D + 1).astype(float)
    result, base, k, shift = np.zeros(D + 1), p.copy(), n, 0.0
    result[0] = 1.0
    bshift = 0.0
    while k:
        if k & 1:
            result = np.convolve(result, base)[: D + 1]
            shift += bshift
            m = result.max()
            if m == 0:
                return -np.inf
            result /= m
            shift += math.log(m)
        k >>= 1
        if k:
            base = np.convolve(base, base)[: D + 1]
            bshift *= 2
            m = base.max()
            if m == 0:
                base[:] = 0
            else:
                base /= m
                bshift += math.log(m)
    tot = result.sum()
    return shift + math.log(tot) if tot > 0 else -np.inf


rows, curve = [], []
print("   x       best n   x/n     ln N_box    ln N_box / x    ln(x^n/n!) at that n")
for x in (10.0, 20.0, 40.0, 80.0, 160.0):
    best = (-np.inf, 0)
    for n in range(1, int(x) + 1):
        if x / n > 40:
            continue
        v = ln_box_count(x, n)
        if x == 40.0:
            curve.append([n, None if not np.isfinite(v) else float(v)])
        if v > best[0]:
            best = (v, n)
    rows.append([x, best[1], x / best[1], float(best[0]), float(best[0] / x), ln_simplex(best[1], x)])
    print(f"   {x:6.1f}  {best[1]:5d}   {x / best[1]:6.2f}  {best[0]:9.3f}   {best[0] / x:.4f}         {ln_simplex(best[1], x):9.3f}")
OUT["fidelity_box"] = rows
OUT["curve_fidelity_x40"] = curve

print("   5b. one-cell weighted operator G_1(beta): kernel exp(-beta t/2) sinc(t-t') exp(-beta t'/2) on t >= 0")
print("       computed in the dual variable: kernel 1/(beta + 2 pi i (w - w')) on [-1/2, 1/2]")
_nodes = {}


def dual_spectrum(beta, m=None):
    """Nonzero spectrum of G_1(beta), largest first.  Trace = 1/beta."""
    m = m or int(60 / beta) + 200
    if m not in _nodes:
        u, w = roots_legendre(m)
        _nodes[m] = (0.5 * u, 0.5 * w)
    om, w = _nodes[m]
    K = 1.0 / (beta + 2j * np.pi * (om[:, None] - om[None, :]))
    sw = np.sqrt(w)
    return np.clip(np.linalg.eigvalsh(sw[:, None] * K * sw[None, :])[::-1], 0.0, None)


rows = []
print("       beta       r_0 = ||G_1||     (1 - r_0)/beta")
for b in (1.0, 0.5, 0.25, 0.125, 1 / 16, 1 / 32, 1 / 64):
    r0 = float(dual_spectrum(b)[0])
    rows.append([b, r0, (1 - r0) / b])
    print(f"       {b:8.5f}   {r0:.8f}       {(1 - r0) / b:.4f}")
OUT["r0_table"] = rows
OUT["r0_grid_check"] = float(abs(dual_spectrum(1 / 16)[0] - dual_spectrum(1 / 16, 2000)[0]))
print(f"       change of r_0(1/16) between 1160 and 2000 nodes: {OUT['r0_grid_check']:.1e}")

# norm bound  ||T|| <= [exp(beta x/n) r_0(beta)]^n ; at n = x this is exp(-kappa(1) n)
o = optimize.minimize_scalar(lambda lb: math.exp(lb) + math.log(dual_spectrum(math.exp(lb))[0]),
                             bounds=(math.log(0.03), math.log(1.0)), method="bounded", options={"xatol": 1e-4})
kappa1, beta_k = float(-o.fun), float(math.exp(o.x))
OUT["kappa_1"], OUT["kappa_1_beta"], OUT["x_no_state_at_n_eq_x"] = kappa1, beta_k, math.log(1 / THETA) / kappa1
print(f"   5c. at n = x:  ||T|| <= exp(-kappa n) with kappa = {kappa1:.5f} (beta = {beta_k:.4f});")
print(f"       no state with concentration >= 1/2 at n = x once x > {math.log(1 / THETA) / kappa1:.1f}")

# upper bounds on N_theta: trace bound, norm bound, Schatten bound
BETAS = np.geomspace(0.04, 2.5, 34)
QS = np.array([1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0])
SPEC = [dual_spectrum(float(b)) for b in BETAS]
LNR0 = np.array([math.log(sp[0]) for sp in SPEC])
LNTRQ = np.array([[math.log(np.sum(sp[sp > 0] ** q)) for q in QS] for sp in SPEC])


def ln_upper(x, n):
    """Upper bound on ln N_theta(T) for n cells (area bound or clock region).  -inf means N = 0."""
    if np.min(BETAS * x + n * LNR0) < math.log(THETA):
        return -np.inf
    schatten = np.min(QS[None, :] * (L + BETAS[:, None] * x) + n * LNTRQ)
    return min(float(schatten), L + ln_simplex(n, x))


rows = []
print("   5d. bracket on max_n ln N_{1/2}:   x     lower (5a)   upper    upper/x   best n of the upper bound   trace bound")
lower = {r[0]: r[3] for r in OUT["fidelity_box"]}
for x in (10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0, 1280.0):
    ups = [(ln_upper(x, n), n) for n in range(1, int(1.6 * x) + 2)]
    ub, nb = max(ups)
    n_zero = next(n for n in range(int(x / 2), int(3 * x)) if not np.isfinite(ln_upper(x, n)))
    tb = L + x
    rows.append([x, lower.get(x), float(ub), float(ub / x), nb, n_zero, tb])
    lo = f"{lower[x]:8.2f}" if x in lower else "    --  "
    print(f"                                     {x:6.0f}   {lo}   {ub:8.2f}   {ub / x:.3f}       {nb:5d}                 {tb:8.2f}     (N = 0 from n = {n_zero})")
OUT["concentration_bracket"] = rows
OUT["curve_upper_x40"] = [[n, (None if not np.isfinite(ln_upper(40.0, n)) else float(ln_upper(40.0, n)))] for n in range(1, 60)]

# ----------------------------------------------------------------------------- 6
print("\n6. Compact conjugate variable: integer areas m_i >= 0, clock  sum m <= sqrt(x/n) sum sqrt(m)")


def partitions_upto(N):
    """All partitions (non-increasing tuples of positive integers) of 1..N."""
    out = []

    def rec(remaining, maxpart, acc):
        if acc:
            out.append(tuple(acc))
        for p in range(min(remaining, maxpart), 0, -1):
            acc.append(p)
            rec(remaining - p, p, acc)
            acc.pop()

    rec(N, N, [])
    return out


def periodic_counts(x, nmax):
    parts = partitions_upto(int(math.floor(x + 1e-9)))
    counts = [0] * (nmax + 1)
    counts1 = [0] * (nmax + 1)          # all cells nonzero
    fact = [math.factorial(i) for i in range(nmax + 1)]
    for p in parts:
        s1, s2, r = sum(p), sum(math.sqrt(q) for q in p), len(p)
        mult = 1
        run = 1
        for a, b in zip(p, p[1:]):
            if a == b:
                run += 1
            else:
                mult *= fact[run]
                run = 1
        mult *= fact[run]
        for n in range(r, nmax + 1):
            if s1 <= math.sqrt(x / n) * s2 * (1 + 1e-12):
                counts[n] += fact[n] // (mult * fact[n - r])
                if n == r:
                    counts1[n] += fact[n] // mult
    return counts, counts1


def chernoff_rate(r, mmin=0):
    """r * inf_beta ln sum_{m >= mmin} exp(-beta (m - sqrt(m/r)))  with r = n/x <= 1."""
    mm = np.arange(mmin, 4000)
    g = mm - np.sqrt(mm / r)
    f = lambda lb: special.logsumexp(-math.exp(lb) * g)
    o = optimize.minimize_scalar(f, bounds=(-8.0, 8.0), method="bounded", options={"xatol": 1e-10})
    return r * o.fun


rr = np.linspace(0.05, 1.0, 381)
rates = np.array([chernoff_rate(r) for r in rr])
ib = int(np.argmax(rates))
o = optimize.minimize_scalar(lambda r: -chernoff_rate(r), bounds=(max(0.05, rr[ib] - 0.01), min(1.0, rr[ib] + 0.01)), method="bounded", options={"xatol": 1e-10})
c_per, r_per = float(-o.fun), float(o.x)
if rates[-1] > c_per:
    c_per, r_per = float(rates[-1]), 1.0
OUT["periodic_rate"], OUT["periodic_rate_at_r"], OUT["periodic_rate_at_r1"] = c_per, r_per, float(rates[-1])
print(f"   m >= 0, Chernoff rate: sup_r r inf_beta ln sum_m e^(-beta(m - sqrt(m/r))) = {c_per:.5f} at n/x = {r_per:.4f}  (value at n = x: {rates[-1]:.5f} = ln 2)")
rates1 = np.array([chernoff_rate(r, 1) for r in rr])
ib1 = int(np.argmax(rates1))
o1 = optimize.minimize_scalar(lambda r: -chernoff_rate(r, 1), bounds=(max(0.05, rr[ib1] - 0.01), min(1.0, rr[ib1] + 0.01)), method="bounded", options={"xatol": 1e-10})
c_per1, r_per1 = float(-o1.fun), float(o1.x)
OUT["periodic_rate_m_ge_1"], OUT["periodic_rate_m_ge_1_at_r"] = c_per1, r_per1
print(f"   m >= 1, Chernoff rate: {c_per1:.5f} at n/x = {r_per1:.4f}")
rows = []
print("   x     m>=0: max_n ln P_n  at n   /x     P_x = 2^x - 1   P_(x+1)     m>=1: max_n ln P_n  at n   /x")
for x in (8, 16, 24, 32, 40, 48):
    cnt, cnt1 = periodic_counts(float(x), x + 2)
    vals = [(math.log(c) if c > 0 else -np.inf, n) for n, c in enumerate(cnt) if n >= 1]
    best = max(vals)
    best1 = max((math.log(c) if c > 0 else -np.inf, n) for n, c in enumerate(cnt1) if n >= 1)
    rows.append([x, best[0], best[1], best[0] / x, str(cnt[x]), str(2 ** x - 1), cnt[x + 1], best1[0], best1[1], best1[0] / x])
    print(f"   {x:3d}   {best[0]:9.3f}        {best[1]:4d}  {best[0] / x:.4f}   {cnt[x] == 2 ** x - 1}            {cnt[x + 1]}          {best1[0]:9.3f}        {best1[1]:4d}  {best1[0] / x:.4f}")
    if x == 40:
        OUT["curve_periodic_x40"] = [[n, (math.log(c) if c > 0 else None)] for n, c in enumerate(cnt) if n >= 1]
OUT["periodic_exact"] = rows

# ----------------------------------------------------------------------------- 7
print("\n7. The weight exp(-s_hat) on the window-restricted corner sector")


def weighted_cell(z):
    """Trace, mean of s_hat per cell, entropy and top eigenvalue of G_1(beta = 1/z)."""
    r = dual_spectrum(1.0 / z)
    r = r[r > 1e-15]
    p = r / r.sum()
    return float(r.sum()), 1.0, float(-(p * np.log(p)).sum()), float(r[0])


rows = []
print("   zeta = Lambda/4pi^2   trace     <s> per cell (exact)   entropy per cell h   1 + ln zeta    top eigenvalue")
for z in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
    tr, ms, ent, top = weighted_cell(z)
    rows.append([z, tr, ms, ent, 1 + math.log(z), top])
    print(f"   {z:6.2f}            {tr:8.5f}   {ms:8.5f}       {ent:8.5f}         {1 + math.log(z):8.5f}   {top:.5f}")
OUT["weighted_cell"] = rows
zf = optimize.brentq(lambda z: weighted_cell(z)[2] - 1.0, 0.3, 3.0, xtol=1e-6)
OUT["z_entropy_equals_area"] = float(zf)
print(f"   entropy per cell equals <s> per cell (= 1) at z = {zf:.4f}")
a_bm = math.log(2)
OUT["periodic_fixed_point"] = {"a": a_bm, "Lambda": 4 * math.pi ** 2 / a_bm, "area_quantum_in_G_hbar": 4 * a_bm,
                               "entropy_per_cell": 2 * a_bm, "s_per_cell": 2 * a_bm}
print(f"   integer areas, nonzero cells: z = 1/(e^a - 1) = 1 at a = ln 2; area quantum = 4 ln 2 G hbar = {4 * a_bm:.4f} G hbar")
print(f"      entropy per cell = <s> per cell = 2 ln 2 = {2 * a_bm:.4f}")

# ----------------------------------------------------------------------------- 8
print("\n8. Window widths")
four_pi2 = 4 * math.pi ** 2
OUT["Lambda_required"] = {
    "trace_count_area_bound": four_pi2,
    "trace_count_clock": four_pi2 * math.e / v_star,
    "integer_areas_m_ge_0_clock_at_least": four_pi2 / c_per,
    "integer_areas_m_ge_1_clock_at_least": four_pi2 / c_per1,
    "entropy_equals_mean_area_window": four_pi2 * zf,
    "weight_fixed_point_box": four_pi2,
    "weight_fixed_point_integer_m_ge_1": four_pi2 / a_bm,
}
for k, v in OUT["Lambda_required"].items():
    print(f"   Lambda singled out by {k:40s}: {v:8.3f}")
eps = 0.1
lam_geo = abs(math.log(1 - eps))
OUT["s_wave"] = {"epsilon": eps, "window": lam_geo, "states_per_unit_s": lam_geo / four_pi2}
print(f"   s-wave window of the thought experiment at epsilon = {eps}: |ln(1-eps)| = {lam_geo:.5f}")
print(f"   number of s-wave states = {lam_geo / four_pi2:.6f} s")

json.dump(OUT, open("logs/09_joint_restriction.json", "w"), indent=1)
print("\nwritten logs/09_joint_restriction.json")
