# Independent investigation of "An algebraic quantization of gravity from the null cone"

> **Note for readers of the public repository.** The local toolchain (`.venv/`, `tools/`, the Mathlib build in `formal/QGFormal/.lake/`) and the third-party papers under `literature/` are not included. Install the Python packages from `requirements.txt`, install Tectonic and Lean 4 (elan), and run `lake exe cache get` in `formal/QGFormal` before `bash run_all.sh`.

Source under study: V. Chandrasekaran, arXiv:2611.34924v1 [hep-th], submitted 2026-11-25.

This directory contains a critical analysis of the source, independent verification of its formulas, machine-checked proofs of the logical steps at issue, numerical tests of its main claims, and a research manuscript that reports the findings.

## Outcome in brief

| Claim of the source | Our finding | Where |
|---|---|---|
| Classical null-cone phase space, clock, edge modes | Correct in all 28 formulas tested | `code/01_verify_identities.py` |
| Hilbert space of a bounded diamond is finite dimensional | The proof rests on a premise (a convergent trace) that is equivalent to the conclusion, and the same steps contradict the source's own Fock space. Under stated hypotheses the clock-selected space is zero or infinite dimensional, because the clock does not involve the variable conjugate to the area density | manuscript Sec. 3, 4; Lean; `code/03_*` |
| Positive clock operator bounds the area | In a linearized model its zero-point value grows as N²J²/s, so the selected space is empty at large cutoff. Three subtractions were examined and none gives a finite nonzero space | manuscript Sec. 5; `code/04_*`, `code/08_*` |
| Finite pair amplitude shows ultraviolet finiteness | Free Gaussian sum; the logarithm comes from a coupling-dependent time shift | manuscript Sec. 6.1; `code/02_*` |
| Bekenstein-Hawking entropy and Sen's logarithm from a trace | The factor exp(s) enters through the Euclidean corner action; the coefficient is the one-loop heat kernel coefficient; the source's own count of graviton states is exp[O(s^(3/4))] | manuscript Sec. 6.2, 6.3; `code/05_*` |
| (Our test of a repair) Restrict the variable conjugate to the area density to a window of width Λ | In a cell model of the corner the phase-space volume of the restricted sector is finite at every angular resolution and at most exp[(Λ/4π²)s*]. An exact window selects the zero space. The number of states at fixed concentration in the window vanishes at high resolution and grows more slowly than every exponential of the area. A compact conjugate variable (integer areas) gives an exponential count whose exponent is proportional to the period. The model fixes neither the width nor the period, so it does not explain the coefficient 1/4 | manuscript Sec. 7; Lean (`Corner.lean`); `code/09_*` |
| (A crossed-product reading of the framework) Keep the radiative field in the free-fall vacuum, as in perturbative treatments | The clock measures a free area, which exceeds the corner area by an energy flux through an exact identity. A cell model of this kind has, by construction, an algebra of type II-infinity: a sector of bounded free area has infinitely many states and a finite trace. Under an identification that holds at first order near the corner, the exponent of the trace is s* at fixed number of cells, with no free width; the dependence on the number of cells is strong and a free constant multiplies it. The mechanism is the established crossed-product one (Witten; Chandrasekaran, Longo, Penington, Witten; Chandrasekaran and Flanagan 2026). It gives a trace, not a count of states. For smooth reparametrizations of the null generators there is no classical central charge | manuscript Sec. 8; Lean (`Trace.lean`); `code/10_*` to `code/15_*` |
| (Where a count comes from, in a solvable case) Jackiw-Teitelboim gravity in two dimensions | With a continuous spectrum the number of independent states with bounded energy and bounded clock is the phase-space volume and grows without bound. With the discrete spectrum of the known completion it is the integral of min(level density, L_b/pi): it saturates at the number of levels, the clock states become overcomplete, and the count is e^(S0) times the trace. The discrete spectrum is taken from the literature; no four-dimensional analogue is derived | manuscript Sec. 8.6; `code/16_jt_count_test.py` |

Research direction chosen (Phase III of the project guidance): the classical framework is kept, the quantum claims are corrected, and the remaining gaps are stated as open problems. The evidence does not justify a claim to have solved quantum gravity, for the source or for this work.

## Layout

```
project_guidance                     task description supplied by the user
literature/
  chandrasekaran_2611.34924/         PDF, TeX source, compiled copy used for equation numbers
  foundational/sen_1205.0971/        Sen's paper, used to check the logarithmic coefficient
  metadata/                          arXiv and Crossref records for every cited work
code/                                scripts 01-16 and clock_lib.py
logs/                                text and JSON output of every script, build logs
formal/QGFormal/                     Lean 4 project (Mathlib), files QGFormal/Basic.lean, Corner.lean and Trace.lean
manuscript/                          LaTeX source, figures, refs.bib, main.pdf
tools/                               project-local Tectonic and Lean toolchain (elan)
run_all.sh                           regenerates everything
```

## Reproducing the results

Requirements already installed in this directory: Python 3.11 virtual environment `.venv` (NumPy 2.4, SciPy 1.17, SymPy 1.14, mpmath 1.3, Matplotlib), Tectonic 0.15 in `tools/`, Lean 4.36.0 with Mathlib in `tools/elan_home` and `formal/QGFormal/.lake`.

```
bash run_all.sh
```

The whole run takes about three minutes plus the Lean build (seconds once the Mathlib cache is present). To rebuild the environment from scratch:

```
python3.11 -m venv .venv && .venv/bin/pip install numpy scipy sympy mpmath matplotlib
# Tectonic: https://tectonic-typesetting.github.io ; Lean: https://lean-lang.org (elan), then
cd formal/QGFormal && lake exe cache get && lake build
```

Random sampling uses fixed seeds (`code/03_*`: 7, `code/04_*`: 11, `code/09_*`: 20261127, `code/10_*` and `code/12_*`: 20261128 and fixed per-case seeds). No result depends on a GPU.

## Distinguishing proofs from numerical evidence

- **Machine-checked (Lean, 38 theorems):** the trace lemma (finiteness, bound, dimension statement) and its contrapositive, the infinite-dimension criterion for a projection commuting with an orthonormal orbit, the phase integral, the arithmetic of the logarithmic coefficient, the elementary inequalities of the corner cell model (Section 7), and the elementary identities and inequalities of Section 8 (free area, transformation law as a polynomial identity, Cardy identities, bounds on the trace integrand). These are elementary steps. The analytic inputs are not formalized. See Appendix A of the manuscript.
- **Proved in the text, with analytic inputs from the literature:** Lemma 1, Propositions 1 to 13, Theorems 1 to 5, Corollaries 1 and 2. Theorem 5 and Proposition 12 concern the trace model of Section 8; they hold for the algebra as defined and rest on cited theorems on crossed products, and their physical reading rests on the assumptions (A1) to (A5). Proposition 13 concerns smooth reparametrizations of the spin-0 pair alone. Theorems 1 and 2 and Corollary 1 are conditional on two stated hypotheses about the representation. Theorem 3 and Proposition 4 concern a linearized model. Theorem 4, Corollary 2 and Propositions 8 to 10 concern a cell model of the corner sector.
- **Known results reproduced as checks (Section 8):** the Unruh factor 2 pi in the modular Hamiltonian of a fermion chain (to 0.06 percent at the end point), the energy law for the uniform component of the states rho^beta, the logarithmic growth of the variance of the modular Hamiltonian, the Kontorovich-Lebedev spectral measure of Liouville quantum mechanics, the Cardy formula for the BTZ black hole.
- **Numerical evidence only (Section 8.6):** the law for the number of independent clock states in Jackiw-Teitelboim gravity with a discrete spectrum (within one state for equally spaced levels, within 15 percent for random-matrix levels).
- **Numerical evidence only:** the Weyl-law constant (Estimate 1, checked to 5 percent at N = 64 and by an independent rerun to 2 percent at N = 256), the growth of the residual g~(N), the Monte Carlo of the nonlinear clock, the fitted exponent 0.76 of the state count, and in Section 7 the constants 0.8154, 0.8165 and 0.6355, the volumes V_n, the bounds on the count at fixed concentration (Table 3), and the entropy function h.
- **Heuristic or by analogy:** Tests 2 and 3 of Section 3.4 of the manuscript.
- **Readings of the source:** Test 1 of Section 3.4 depends on our reading that the source's proof uses the clock only through the bound on the area.

## Items that need the submitting author

- Author name, affiliation (Independent Researcher) and contact address are set in `manuscript/main.tex`.
- A decision on the disclosure statement about AI assistance in the acknowledgements.
- arXiv category and endorsement.

## Licence

- Code (`code/`, `formal/`, `run_all.sh`): MIT licence, see `LICENSE`.
- Paper, figures and other written material: CC BY 4.0, see `LICENSE-CC-BY-4.0.md`.
