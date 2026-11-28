#!/bin/bash
# Regenerates every numerical result, the formal proofs, the figures and the manuscript PDF.
# Usage:  bash run_all.sh
# Heavy steps run inside a 4 GB memory cap when the wrapper is available (shared workstation).
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python
CAP=""
if [ -x "$HOME/projects/openolive/ops/capped" ]; then CAP="$HOME/projects/openolive/ops/capped 4"; fi

mkdir -p logs manuscript/figures

echo "== 1/4 numerical and symbolic checks"
$PY code/01_verify_identities.py          | tee logs/01_verify_identities.log | tail -1
$PY code/02_pair_amplitude.py             > logs/02_pair_amplitude.log
$PY code/03_edge_mode_dichotomy.py        > logs/03_edge_mode_dichotomy.log
$CAP $PY code/04_clock_uv.py              > logs/04_clock_uv.log
$CAP $PY code/05_state_counting.py        > logs/05_state_counting.log
$CAP $PY code/06_dimension_vs_cutoff.py   > logs/06_dimension_vs_cutoff.log
$CAP $PY code/08_renormalization.py      > logs/08_renormalization.log
$CAP $PY code/09_joint_restriction.py     > logs/09_joint_restriction.log
$CAP $PY code/07_make_figures.py          | tail -1
# Section 8 (finite trace): each script prints its count of passed checks and writes its own log
$PY code/10_lightray_algebra.py           | tail -1
$CAP $PY code/11_lattice_unruh.py         | tail -1
$CAP $PY code/12_trace_model.py           | tail -1
$CAP $PY code/13_benchmarks_2d_3d.py      | tail -1
$CAP $PY code/15_weight_fluctuations.py   | tail -1
$CAP $PY code/16_jt_count_test.py         | tail -1
$PY code/14_make_figures2.py              | tail -1

echo "== 2/4 formal proofs (Lean 4 + Mathlib)"
export ELAN_HOME="$PWD/tools/elan_home"
export PATH="$ELAN_HOME/bin:$PATH"
( cd formal/QGFormal && lake build 2>&1 | tee ../../logs/lean_build.log | tail -1 )
if grep -q "sorry" formal/QGFormal/QGFormal/Basic.lean formal/QGFormal/QGFormal/Corner.lean formal/QGFormal/QGFormal/Trace.lean; then echo "ERROR: sorry found"; exit 1; fi
echo "no sorry in Basic.lean, Corner.lean and Trace.lean"

echo "== 3/4 manuscript"
( cd manuscript && ../tools/tectonic --keep-logs main.tex > ../logs/compile_manuscript.log 2>&1 && pdfinfo main.pdf | grep Pages )

echo "== 4/4 done.  Logs are in logs/, the paper is manuscript/main.pdf"
