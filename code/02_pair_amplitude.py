"""
Test of the graviton pair amplitude of arXiv:2611.34924v1, eqs. (4.32)-(4.34).

Claim under test: summing radial modes at finite G_N gives a finite closed form,
while expanding first in G_N gives a logarithmic UV divergence, and this
illustrates how the theory avoids perturbative nonrenormalizability.

What we compute:
  (a) the exact sum and its closed form,
  (b) the termwise expansion in g = 1/s (proportional to G_N at fixed area)
      to all orders, showing a tower of power divergences N^(m-1),
  (c) a control with a G_N independent time shift tau, showing the amplitude
      is then exactly of order G_N^2 with no higher orders,
  (d) the same structure for a free scalar field, which has no gravity in it.
Run: .venv/bin/python code/02_pair_amplitude.py
"""
import json
import mpmath as mp

mp.mp.dps = 30
out = {}


def amp_exact(s):
    """(4.33): 2 sum_k (Delta q_k)^4 exp(-2ik/s), (Delta q_k)^2 = 1/(2 s k)."""
    return mp.polylog(2, mp.exp(-2j / s)) / (2 * s ** 2)


def amp_partial(s, N):
    return mp.fsum(mp.exp(-2j * k / s) / k ** 2 for k in range(1, N + 1)) / (2 * s ** 2)


# (a) convergence is absolute and independent of the phase
print("(a) exact sum versus partial sums, s = 50")
s = mp.mpf(50)
for N in (10, 100, 1000, 10000):
    err = abs(amp_partial(s, N) - amp_exact(s))
    bound = (mp.zeta(2) - mp.fsum(1 / mp.mpf(k) ** 2 for k in range(1, N + 1))) / (2 * s ** 2)
    print(f"   N={N:6d}  |partial-exact|={mp.nstr(err, 4)}  tail of sum 1/k^2 /(2s^2)={mp.nstr(bound, 4)}")
print("   The bound uses only sum 1/k^2 < infinity. The phase plays no role in convergence.")

# (b) termwise expansion in g = 1/s
print("\n(b) coefficient of g^(2+m) in the termwise expansion, truncated at N modes")
print("    c_m(N) = (1/2) (-2i)^m / m! * sum_{k<=N} k^(m-2)")
rows = []
for N in (10 ** 2, 10 ** 3, 10 ** 4, 10 ** 5):
    row = [N]
    for m in range(0, 5):
        S = mp.fsum(mp.mpf(k) ** (m - 2) for k in range(1, N + 1))
        row.append(abs((-2j) ** m / mp.factorial(m) * S / 2))
    rows.append(row)
    print("    N=%7d " % N + "  ".join(f"|c_{m}|={mp.nstr(row[m + 1], 5)}" for m in range(5)))
out["termwise_coefficients"] = [[float(x) for x in r] for r in rows]
print("    m=0 converges, m=1 grows like log N, m>=2 grows like N^(m-1).")
print("    The paper reports only m=1, eq. (4.34). Every higher order diverges faster.")

# exact small-g structure: non-analytic term g^3 log g
print("\n    exact asymptotics: A(s) = pi^2/(12 s^2) - pi/(2 s^3) - i[1+log(s/2)]/s^3 + 1/(2 s^4) + ...")
for sv in (20, 200, 2000):
    s = mp.mpf(sv)
    asym = mp.pi ** 2 / (12 * s ** 2) - mp.pi / (2 * s ** 3) - 1j * (1 + mp.log(s / 2)) / s ** 3 + 1 / (2 * s ** 4)
    print(f"    s={sv:5d}  rel. error of asymptotic form = {mp.nstr(abs(asym - amp_exact(s)) / abs(amp_exact(s)), 3)}")

# (c) control: G-independent shift tau
print("\n(c) control with a G_N independent time shift tau (phase exp(-2 i k tau)):")
print("    A_tau(s) = Li_2(exp(-2 i tau)) / (2 s^2), exactly quadratic in g = 1/s.")
tau = mp.mpf("0.37")
vals = [(sv, mp.polylog(2, mp.exp(-2j * tau)) / (2 * mp.mpf(sv) ** 2) * mp.mpf(sv) ** 2) for sv in (10, 100, 1000)]
for sv, v in vals:
    print(f"    s={sv:5d}  s^2 A_tau = {mp.nstr(v, 12)}")
print("    s^2 A_tau is independent of s. No G_N^3 term exists and no divergence appears.")
print("    The G_N^3 log N term of (4.34) is produced by choosing the shift 1/(s omega_1),")
print("    which depends on G_N through s = A/(4 G_N hbar).")

# (d) free massless scalar in 1+1 dimensions on a circle, no gravity
print("\n(d) free scalar on a circle of length 2 pi, modes omega_k = k, <q_k^2> = hbar/(2 k):")
print("    <:phi_+^2:(t) :phi_+^2:(0)>_c per chirality = 2 sum_k (hbar/2k)^2 exp(-2 i k t)")
print("                                              = (hbar^2/2) Li_2(exp(-2 i t)).")
hb = mp.mpf(1)
for t in ("0.5", "0.05", "0.005"):
    t = mp.mpf(t)
    exact = hb ** 2 / 2 * mp.polylog(2, mp.exp(-2j * t))
    lead = hb ** 2 / 2 * (mp.pi ** 2 / 6 - mp.pi * t - 2j * t * (1 - mp.log(2 * t)))
    print(f"    t={mp.nstr(t, 3):6s}  exact={mp.nstr(exact, 8)}   pi^2/6 - pi t - 2it(1-log 2t) form={mp.nstr(lead, 8)}")
print("    Identifying t = 1/s reproduces (4.33) up to the prefactor. The t log t term is the")
print("    short distance singularity of a free composite operator. It is unrelated to graviton")
print("    interactions, which are absent from the Gaussian computation.")

json.dump(out, open("logs/02_pair_amplitude.json", "w"), indent=1)
