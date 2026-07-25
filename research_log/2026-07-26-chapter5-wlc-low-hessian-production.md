# Chapter 5 WLC: rigorous retained-low source Hessian

## Result

The fixed-mass response Hessian on the retained interaction-energy frame

```text
(P2, P4, P6, P8)
```

has been reconstructed at the authoritative `l_p=10`, aggregate-`L400`
Chapter 5 nematic source.  All ten axis and pair-sum directions closed under
`PYTHONWARNINGS=error`.

The exact interval matrix is

\[
\begin{pmatrix}
[0.455211654305,0.455228480045] &
[0.203916004742,0.203942768276] &
[0.0767936966731,0.0768154871766] &
[0.0236483787667,0.0236684366027]\\
[0.203916004742,0.203942768276] &
[0.140282934532,0.140286240494] &
[0.0645488475566,0.0645550427143] &
[0.0228215945899,0.0228267028360]\\
[0.0767936966731,0.0768154871766] &
[0.0645488475566,0.0645550427143] &
[0.0413381768158,0.0413393840427] &
[0.0184306007941,0.0184332096032]\\
[0.0236483787667,0.0236684366027] &
[0.0228215945899,0.0228267028360] &
[0.0184306007941,0.0184332096032] &
[0.0120177664066,0.0120184922562]
\end{pmatrix}.
\]

## Tight spectral enclosure

The direct absolute-row-sum theorem gives the valid but loose bound

```text
maximum absolute row sum = 0.759655172100.
```

For a symmetric response matrix this loss is unnecessary.  Write every
matrix in the interval family as

```text
H = C + E,
```

where `C` is the binary64 midpoint matrix.  Arb encloses both extreme
eigenvalues of the exact binary64 matrix, and exact rational endpoint
subtraction bounds `E`.  Weyl's inequality then gives

```text
midpoint spectral upper          = 0.575349184590
interval perturbation upper      = 0.0000427188060725
complete operator-norm upper     = 0.575391903396
complete operator-norm upper < 1 = true.
```

The corresponding low-block inverse bound is

```text
||(I-B_LL)^(-1)|| <= 2.35511288645.
```

This closes the previously open `center_low_block_certified` input.

## Repeated-eigenvalue robustness

The generic Arb symmetric-spectrum helper previously requested isolated
simple eigenvalues.  A matrix with a repeated eigenvalue could therefore
raise even though a maximum spectral bound exists.  The evaluator now asks
Arb to retain multiplicities and falls back to an interval Gershgorin upper
when a cluster still cannot be isolated.  A repeated-eigenvalue regression
test covers that path.

## Effect on the preconditioned radii target

Substituting the rigorous spectral upper, rather than the much looser row
sum, into the existing conditional source target gives

```text
low variation trial              = 0.0964917743151
high response trial              = 0.0714522697811
weighted contraction upper       = 0.934805243459
low invariance slack lower       = 0.0000746479962
high invariance slack lower      = 0.000100100477
rectangle inside working ball    = true
algebraic radii inequalities     = closed.
```

The source certificate itself remains open because the full finite-ball
variation and the continuum high response are independent inputs.  The
calculation above shows that the newly rigorous center Hessian does not
destroy the intended preconditioned radii budget.

## Claim boundary

Closed:

- all ten source-center second-response directions;
- exact symmetric Hessian reconstruction;
- a directed interval perturbation norm;
- Arb enclosure of the midpoint spectral extremes;
- the strict retained-low center contraction.

Still open:

```text
P2468 Hessian variation on the working ball = false
uniform P10/P12+ high response              = false
preconditioned continuum source             = false
continuum angular root error                 = false
```

## Reproduction

```bash
PYTHONWARNINGS=error PYTHONPATH=src .venv/bin/python \
  scripts/run_chapter5_wlc_low_hessian_directions_l400.py \
  --direction-index 0

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONWARNINGS=error PYTHONPATH=src \
  .venv/bin/python -m pytest -q \
  tests/test_chapter5_wlc_low_hessian_reconstruction.py \
  tests/test_chapter5_wlc_low_hessian_runner.py \
  tests/test_chapter6_wlc_high_resolvent.py
```
