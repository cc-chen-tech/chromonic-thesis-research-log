# Chapter 5 WLC: Arb full-sphere finite response atlas

## Result

At the baseline

```text
beta = 1, J = 0, d = 1, U = 0, l_p = 10,
```

the symmetry-canonicalized full-sphere degree-12 WLC response has a rigorous
interval certificate at the low-mode projection of the authoritative
degree-400 center.  Every nonrotational
block, and every eigenvalue below the leading eigenvalue in the two rotational
blocks, has normalized `I-B_m` separation at least

```text
gamma = 0.4.
```

This is a finite-center, binary-Gaunt arithmetic theorem.  The degree-400
cache is bound to the calculation by source signature
`29117930dca121996003f70c1820aaafe7d4459eca138b32889936290c6e1ff5`.
After projection, the scalar fixed-mass activity residual is
`4.76e-14`, while the omitted angular modes leave maximum field residual
`1.47e-7`.  Because this displayed center is not an exact stationary root,
the leading rotational
eigenvalue is not yet identified with an exact zero mode by this certificate
alone.  The result does not yet transfer the operator to the enclosed
continuum stationary source, replace the binary64 Gaunt data by exact
continuum coefficients, or enclose the degree-14-and-above full-sphere tail.

## Response coordinate

Let `chi_m` be the fixed-molecular-density WLC susceptibility in one signed
spherical-harmonic order and let `W_m` be the positive diagonal interaction
weight.  The Arb directional jet returns the quadratic response

```text
B_m = W_m^(1/2) chi_m W_m^(1/2).
```

The response-normalized Hessian is isospectral to

```text
I - B_m.
```

This identity was first regression-tested at degree 4 against the independent
full-sphere finite-difference implementation.  The reconstructed Arb midpoint
and the existing response matrix agree to less than `1e-6`; this comparison is
a coordinate/sign regression, not the interval proof itself.

## Signed-order reduction

At an axisymmetric source the unperturbed generator preserves signed harmonic
order.  A second derivative in one fixed order only visits the axisymmetric
source sector and that signed-order sector.  The checker validates the
binary64 selection defects before applying this reduction.  At degree 12 the
largest discarded selection-rule defect is

```text
8.31319415087e-16.
```

The exact mathematical selection rule is rotational.  The displayed defect
records floating construction error and is not silently identified with an
exact continuum Gaunt enclosure.

For a block of dimension `k`, axes and pair sums reconstruct its symmetric
response from `k(k+1)/2` Arb rays.  Across all signed orders
`m=-12,...,12`, the atlas contains

```text
25 signed-order blocks,
245 directional jets.
```

Every jet sums all aggregate lengths through the exact finite-matrix
resolvent.  The largest response-entry interval radius is

```text
4.09443780574e-13.
```

## Physical curvature proof

For every block except `m=+/-1`, interval `LDL^T` is applied directly to

```text
(1-gamma) I - B_m.
```

Positive pivots imply `I-B_m >= gamma I`.

The rotational blocks contain one exact Goldstone eigenvalue in the stationary
rotationally invariant problem, so a direct strict bound on the whole block
would be wrong.  The fixed-mass response is a covariance Schur complement and
is positive semidefinite.  For any unit trial rotation vector `y`,

```text
lambda_2(B_m) <= trace(B_m) - <y,B_m y>.
```

The Arb trace upper bound and Rayleigh lower bound give

```text
trace(B_+/-1) - Rayleigh(B_+/-1) <= 0.075507512114,
```

which is well below `1-gamma=0.6`.  This bounds every eigenvalue below the
leading one without constructing a floating-point quotient projector.  Once a
source-transfer enclosure reaches the exact rotationally invariant stationary
source, the exact leading eigenvalue is the Goldstone eigenvalue one; that
transfer is deliberately not claimed here.

The weakest direct interval pivot occurs in the axisymmetric block and remains
positive:

```text
minimum displayed m=0 pivot lower = 0.144779028398.
```

## Claim boundary

Closed:

- exact-in-aggregate-length Arb response rays for every degree-12 signed-order
  block;
- interval reconstruction of every finite response block;
- retained rotation-reduced spectral separation `0.4` at the
  symmetry-canonicalized degree-12 projection of the authoritative degree-400
  center;
- trace-Rayleigh handling of the two rotational blocks without pretending
  that the displayed nonzero-residual center already has an exact Goldstone
  projector.

Still open:

```text
transfer to exact continuum stationary source = false
exact continuum Gaunt transfer               = false
degree-14-and-above full-sphere tail          = false
continuum q=0 coercivity                      = false
finite-q material stability                   = not identifiable in the
                                                homogeneous model
```

## Reproduction

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONWARNINGS=error \
PYTHONPATH=src \
.venv/bin/python scripts/check_chapter5_wlc_arb_full_sphere_finite.py
```

The authoritative run exits zero and ends with

```text
finite_center_rotation_reduced_atlas_certified=true
exact_stationary_source_transferred=false
exact_continuum_gaunt_transferred=false
continuum_high_tail_enclosed=false
continuum_coercivity=false
check=passed: finite full-sphere Arb atlas certified
```
