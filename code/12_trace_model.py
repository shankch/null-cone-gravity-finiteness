#!/usr/bin/env python3
"""
12_trace_model.py   (paper 2, Section 5)

Trace model of the corner: n cells, each with a variable X_i >= 0 (free area of the
cell in units 4 G hbar) and the trace density  c0 * exp(X_i) dX_i  that the Unruh
property fixes.  The area projection is  P = 1[sum_i X_i <= s].

Part 1.  tau_n(s) = int_{simplex} exp(sum X) d^n X = int_0^s e^t t^{n-1}/(n-1)! dt.
         Closed forms, the recursion, two-sided bounds, three independent evaluations.
Part 2.  Entropy of the normalized projection and its coefficient of s as a function
         of the resolution r = s/n.  Asymptotic form 1 + (1 + ln(c0 r))/r.
Part 3.  The state proportional to exp(-s_hat) of the source: entropy
         <s_hat> + n ln s - ln n!  and its form in terms of <s_hat>.
Part 4.  Clock region  sum X_i <= sqrt(s/n) sum sqrt(X_i)  with the same density:
         quadrature (n = 2), importance sampling (n = 2..8), Laplace formula.
Part 5.  Comparison with the flat density of paper 1 and matching conditions for a
         refinement with discrete areas.

Output: logs/12_trace_model.json, logs/12_trace_model.log
"""
import json, os, sys, math
import numpy as np
from scipy.integrate import quad, dblquad
from scipy.special import gammaln, logsumexp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "logs", "12_trace_model.log")
OUT = os.path.join(ROOT, "logs", "12_trace_model.json")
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
# Part 1
# ----------------------------------------------------------------------------
def ln_tau_series(n, s):
    """ln of sum_{m>=0} s^(m+n) / (m! (n-1)! (m+n))  (all terms positive)"""
    M = int(s + 12 * math.sqrt(s + 1) + 60)
    m = np.arange(0, M + 1)
    lt = (m + n) * math.log(s) - gammaln(m + 1) - gammaln(n) - np.log(m + n)
    return float(logsumexp(lt))


def h_factor(n, s):
    """h = int_0^s e^{-u} (1 - u/s)^{n-1} du, so that tau = e^s s^{n-1}/(n-1)! * h"""
    val, _ = quad(lambda u: math.exp(-u) * (1 - u / s) ** (n - 1), 0, s, epsabs=1e-13, epsrel=1e-12, limit=400)
    return val


def ln_tau(n, s):
    return s + (n - 1) * math.log(s) - gammaln(n) + math.log(h_factor(n, s))


def tau_recursion(n, s):
    t = math.exp(s) - 1.0
    for k in range(2, n + 1):
        t = math.exp(s) * s ** (k - 1) / math.factorial(k - 1) - t
    return t


say("=" * 78)
say("Part 1: tau_n(s)")
p1 = []
worst = 0.0
for n, s in [(1, 3.0), (2, 3.0), (3, 7.5), (5, 12.0), (8, 20.0), (12, 30.0)]:
    a_ = ln_tau(n, s)
    b_ = ln_tau_series(n, s)
    c_ = math.log(tau_recursion(n, s))
    direct, _ = quad(lambda t: math.exp(t + (n - 1) * math.log(t) - gammaln(n)) if t > 0 else 0.0, 0, s,
                     epsabs=0, epsrel=1e-12, limit=400)
    d_ = math.log(direct)
    worst = max(worst, abs(a_ - b_), abs(a_ - c_), abs(a_ - d_))
    p1.append({"n": n, "s": s, "ln_tau": a_, "series": b_, "recursion": c_, "direct": d_})
    say(f"  n={n:3d} s={s:5.1f}  ln tau = {a_:.10f}  series {b_:.10f}  recursion {c_:.10f}  quadrature {d_:.10f}")
res["part1"] = p1
check("1.1 four evaluations of tau_n(s) agree", worst < 1e-8, f"max difference {worst:.2e}")
check("1.2 tau_1(s) = e^s - 1", abs(math.exp(ln_tau(1, 3.0)) - (math.exp(3.0) - 1)) < 1e-9)
ok = True
for n in (2, 5, 20, 80):
    for s in (10.0, 100.0, 400.0):
        h = h_factor(n, s)
        ok &= (h <= 1.0 + 1e-12) and (h >= 1 - (n - 1) / s - 1e-12)
check("1.3 bounds 1 - (n-1)/s <= tau_n(s) (n-1)! e^{-s} s^{1-n} <= 1", ok)

# ----------------------------------------------------------------------------
# Part 2
# ----------------------------------------------------------------------------
say("=" * 78)
say("Part 2: coefficient of s in the entropy ln tau_n(s), resolution r = s/n, c0 = 1")
p2 = []
for r in (1, 2, 5, 10, 30, 100, 1000):
    row = {"r": r, "asymptotic": 1 + (1 + math.log(r)) / r}
    for s in (1e3, 1e4, 1e5):
        n = int(round(s / r))
        if n < 1:
            continue
        row[f"s={int(s)}"] = ln_tau_series(n, s) / s
    p2.append(row)
    say(f"  r={r:5d}  " + "  ".join(f"{k}: {v:.6f}" for k, v in row.items() if k.startswith("s=")) +
        f"   1+(1+ln r)/r = {row['asymptotic']:.6f}")
res["part2"] = p2
check("2.1 coefficient tends to 1 + (1 + ln r)/r at fixed r",
      all(abs(row["s=100000"] - row["asymptotic"]) < 2e-4 for row in p2))
check("2.2 coefficient within 1 percent of one for cells of 1000 units", abs(p2[-1]["s=100000"] - 1) < 0.01)
# fixed n: the coefficient of s tends to one
p2b = []
for n in (1, 3, 10, 30):
    row = {"n": n}
    for s in (1e2, 1e3, 1e4, 1e5):
        row[f"s={int(s)}"] = ln_tau_series(n, s) / s
    p2b.append(row)
    say(f"  fixed n={n:3d}  " + "  ".join(f"{k}: {v:.6f}" for k, v in row.items() if k.startswith("s=")))
res["part2_fixed_n"] = p2b
check("2.3 at fixed n the coefficient tends to one", all(abs(r_["s=100000"] - 1) < 4e-3 for r_ in p2b))
# dependence on c0 and on the choice of projection
def coeff_simplex(r, c0, s=1e5):
    n = int(round(s / r))
    return (ln_tau_series(n, s) + n * math.log(c0)) / s


def coeff_box(r, c0):
    """box X_i <= s/n (pointwise clock bound): ln trace = n ln c0 + s + n ln(1 - e^{-s/n})"""
    return 1 + math.log(c0 * (1 - math.exp(-r))) / r


p2c = []
for c0 in (0.1, 1.0, 10.0):
    for r in (0.2, 1, 10, 100, 1000):
        p2c.append({"c0": c0, "r": r, "simplex": coeff_simplex(r, c0, s=2e4), "simplex_formula": 1 + (1 + math.log(c0 * r)) / r,
                    "box": coeff_box(r, c0)})
    say("  c0=%5.1f  simplex: " % c0 + "  ".join(f"r={q_['r']}: {q_['simplex']:.4f}" for q_ in p2c[-5:]))
    say("            box:     " + "  ".join(f"r={q_['r']}: {q_['box']:.6f}" for q_ in p2c[-5:]))
res["part2_c0_and_box"] = p2c
check("2.5 the correction to the coefficient is negative for c0 r < 1/e (simplex)",
      [q_ for q_ in p2c if q_["c0"] == 1.0 and q_["r"] == 0.2][0]["simplex"] < 0
      and [q_ for q_ in p2c if q_["c0"] == 0.1 and q_["r"] == 1][0]["simplex"] < 1)
check("2.6 box projection with c0 = 1: correction below 1e-5 for cells of ten units",
      abs(coeff_box(10, 1.0) - 1) < 1e-5, f"{coeff_box(10, 1.0) - 1:.2e}")
lt = [ln_tau_series(n, 400.0) for n in (400, 4000, 40000)]
res["fixed_s_many_cells"] = {"s": 400, "n": [400, 4000, 40000], "ln_tau": lt}
say(f"  ln tau_n(400) for n = 400, 4000, 40000: {lt[0]:.1f}, {lt[1]:.1f}, {lt[2]:.1f}")
check("2.7 at fixed s the trace of the simplex tends to zero as n grows", lt[2] < lt[1] < 0 < lt[0])
# supremum over n: coefficient 1 + c0
s = 400.0
best = max((ln_tau_series(n, s), n) for n in range(1, 1400))
res["sup_over_n"] = {"s": s, "max_ln_tau": best[0], "argmax_n": best[1], "ratio": best[0] / s}
say(f"  sup over n at s = {s:.0f}: ln tau = {best[0]:.3f} at n = {best[1]}, ratio {best[0] / s:.4f} (limit 2 for c0 = 1)")
check("2.4 with n unrestricted the exponent is (1 + c0) s, attained near n = c0 s",
      abs(best[0] / s - 2) < 0.02 and abs(best[1] / s - 1) < 0.1)

# ----------------------------------------------------------------------------
# Part 3
# ----------------------------------------------------------------------------
say("=" * 78)
say("Part 3: the state proportional to exp(-s_hat) on the area projection")
p3 = []
for n in (1, 2, 3, 5, 10):
    s = 500.0
    # density relative to the trace: rho = e^{-X}/Z on the simplex, Z = s^n/n!
    lnZ = n * math.log(s) - gammaln(n + 1)
    mean = n * s / (n + 1)
    S = mean + lnZ
    form = mean + n * math.log(mean) + n * math.log((n + 1) / n) - gammaln(n + 1)
    p3.append({"n": n, "s": s, "mean_s": mean, "entropy": S, "form": form})
    say(f"  n={n:3d}  <s> = {mean:.4f}  S = {S:.6f}  <s> + n ln<s> + n ln((n+1)/n) - ln n! = {form:.6f}")
res["part3"] = p3
check("3.1 S = <s> + n ln <s> + n ln((n+1)/n) - ln n!", max(abs(r_["entropy"] - r_["form"]) for r_ in p3) < 1e-9)
# Monte Carlo confirmation of <s> for the flat distribution on the simplex
rng = np.random.default_rng(20261128)
n = 5
x = rng.dirichlet(np.ones(n + 1), size=400000)[:, :n].sum(axis=1)   # uniform on the solid simplex
check("3.2 <s>/s = n/(n+1) for the uniform distribution on the simplex (Monte Carlo, n = 5)",
      abs(x.mean() - n / (n + 1)) < 2e-3, f"{x.mean():.5f} vs {n / (n + 1):.5f}")
res["source_log_coefficient"] = {"q": "257/302", "q_over_2(1-q)": 257 / 90}
say(f"  source: log coefficient q/(2(1-q)) = 257/90 = {257 / 90:.4f}; model: n (canonical) or n-1 (projection)")

# ----------------------------------------------------------------------------
# Part 4
# ----------------------------------------------------------------------------
say("=" * 78)
say("Part 4: clock region with the density exp(sum X)")


def laplace_clock(n, s):
    return s + 0.5 * (n - 1) * math.log(4 * math.pi * s) - 0.5 * n * math.log(n)


def quad_clock_n2(s):
    """exact integral for n = 2 in the variables w_i = sqrt(X_i n / s): region |w - 1/2|^2 <= 1/2, w >= 0.
    Returns ln of the integral; the factor e^s is taken out of the integrand."""
    n = 2
    R = math.sqrt(n) / 2

    def integrand(rho, th):
        w1 = 0.5 + rho * math.cos(th)
        w2 = 0.5 + rho * math.sin(th)
        if w1 <= 0 or w2 <= 0:
            return 0.0
        return math.exp((s / n) * (w1 * w1 + w2 * w2) - s) * (2 * s / n) ** 2 * w1 * w2 * rho
    val, _ = dblquad(integrand, -math.pi / 4, 3 * math.pi / 4, lambda th: 0, lambda th: R, epsabs=1e-13, epsrel=1e-10)
    val2, _ = dblquad(integrand, 3 * math.pi / 4, 7 * math.pi / 4, lambda th: 0, lambda th: R, epsabs=1e-13, epsrel=1e-10)
    return s + math.log(val + val2)


def mc_clock(n, s, nsamp=2_000_000, seed=1):
    """importance sampling around the point of largest area w = (1,...,1)"""
    rng = np.random.default_rng(seed)
    e0 = np.ones(n) / math.sqrt(n)
    # orthonormal basis of the tangent space
    Q, _ = np.linalg.qr(np.column_stack([e0, rng.normal(size=(n, n - 1))]))
    T = Q[:, 1:]
    lam = 2 * s / math.sqrt(n)
    sig = math.sqrt(n / (2 * s)) * 1.15
    delta = rng.exponential(1 / lam, size=nsamp)
    y = rng.normal(scale=sig, size=(nsamp, n - 1))
    w = 1.0 - np.outer(delta, e0) + y @ T.T
    inside = (np.sum((w - 0.5) ** 2, axis=1) <= n / 4) & np.all(w > 0, axis=1)
    lng = math.log(lam) - lam * delta - 0.5 * np.sum(y ** 2, axis=1) / sig ** 2 - (n - 1) * math.log(sig * math.sqrt(2 * math.pi))
    with np.errstate(divide="ignore", invalid="ignore"):
        lnf = (s / n) * np.sum(w ** 2, axis=1) + n * math.log(2 * s / n) + np.sum(np.log(np.where(w > 0, w, 1.0)), axis=1)
    lw = np.where(inside, lnf - lng, -np.inf)
    m = lw.max()
    est = m + math.log(np.mean(np.exp(lw - m)))
    # standard error on the log
    ww = np.exp(lw - m)
    se = float(np.std(ww) / math.sqrt(nsamp) / np.mean(ww))
    return float(est), se


p4 = []
for s in (20.0, 60.0):
    exact2 = quad_clock_n2(s)
    mc2, se2 = mc_clock(2, s, seed=11)
    p4.append({"n": 2, "s": s, "quadrature": exact2, "monte_carlo": mc2, "mc_se": se2, "laplace": laplace_clock(2, s)})
    say(f"  n=2 s={s:5.1f}  quadrature {exact2:.5f}  Monte Carlo {mc2:.5f} +- {se2:.5f}  Laplace {laplace_clock(2, s):.5f}")
check("4.1 n = 2: importance sampling agrees with quadrature", all(abs(r_["quadrature"] - r_["monte_carlo"]) < 6 * r_["mc_se"] + 2e-3 for r_ in p4))
p4b = []
for n in (2, 3, 4, 6, 8):
    for s in (100.0, 400.0, 1600.0):
        mc, se = mc_clock(n, s, seed=100 + n)
        lap = laplace_clock(n, s)
        area = ln_tau(n, s)
        p4b.append({"n": n, "s": s, "monte_carlo": mc, "mc_se": se, "laplace": lap, "diff": mc - lap, "area_region": area})
        say(f"  n={n:2d} s={s:7.1f}  ln tau_clock = {mc:.4f} +- {se:.4f}   Laplace {lap:.4f}   difference {mc - lap:+.4f}   area region {area:.4f}")
res["part4_n2"] = p4
res["part4"] = p4b
ok = True
for n in (2, 3, 4, 6, 8):
    d = [r_["diff"] for r_ in p4b if r_["n"] == n]
    ok &= abs(d[-1]) < abs(d[0]) + 0.02 and abs(d[-1]) < 0.05 * n
check("4.2 ln tau_clock approaches s + ((n-1)/2) ln(4 pi s) - (n/2) ln n as s grows", ok)
check("4.3 clock region is contained in the area region (trace is smaller)", all(r_["monte_carlo"] < r_["area_region"] for r_ in p4b))

# ----------------------------------------------------------------------------
# Part 5
# ----------------------------------------------------------------------------
say("=" * 78)
say("Part 5: comparison with the flat density and matching conditions")
p5 = {
    "flat_density_paper1": "Tr = (zeta s)^n / n!  with zeta = Lambda/(4 pi^2): exponent zeta*s after maximizing over n",
    "unruh_density": "tau = c0^n e^s s^(n-1)/(n-1)! * h: exponent s at fixed n, for every c0",
    "area_quantum_matching_G_hbar": {
        "Bekenstein-Mukhanov, degeneracy 2^(N-1)": 4 * math.log(2),
        "integer cells m>=0, corner clock (upper limit)": 4 * 0.8165,
        "integer cells m>=0, corner clock (lower limit, rate ln 2)": 4 * math.log(2),
        "integer cells m>=1, corner clock (upper limit)": 4 * 0.6355,
    },
}
for k, v_ in p5["area_quantum_matching_G_hbar"].items():
    say(f"  area quantum for an exponent equal to s: {k}: {v_:.3f} G hbar")
res["part5"] = p5

n_ok = sum(c["ok"] for c in res["checks"])
res["summary"] = f"{n_ok}/{len(res['checks'])} checks passed"
say("=" * 78)
say(res["summary"])
with open(OUT, "w") as fh:
    json.dump(res, fh, indent=1)
with open(LOG, "w") as fh:
    fh.write("\n".join(_lines) + "\n")
sys.exit(0 if n_ok == len(res["checks"]) else 1)
