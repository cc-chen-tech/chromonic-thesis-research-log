# Chapter 5 ODF Quadrature Baseline

## Question

Chapter 5.4.5 leaves two Onsager nematic questions open:

```text
What is the eigenvalue/eigenfunction of the operator G_hat(theta)?
How does one solve the self-consistent equation for H(theta)?
```

The immediate numerical route is to avoid a symbolic eigenfunction first and
represent the orientation distribution function directly on an angular grid.
This note records the first invariant checks for that grid.

## Choice

Use an up-down symmetric, axisymmetric variable:

```text
mu = cos(theta) in [0, 1]
integral_0^1 f(mu) dmu = 1
S = integral_0^1 P2(mu) f(mu) dmu
```

The quadrature is Gauss-Legendre on `[0, 1]`. This exactly integrates low-order
polynomials such as `P2(mu)` at the tested grid sizes and gives a clean baseline
for the later Onsager kernel iteration.

## Baseline Calculation

Command:

```bash
PYTHONPATH=src python3 scripts/check_chapter5_odf_basics.py
```

Output:

```text
Chapter 5 ODF baseline checks
grid=Gauss-Legendre, mu=cos(theta) in [0, 1], points=96

case          normalization    nematic_order_S   orientational_entropy
isotropic     1.000000000000   0.000000000000    0.000000000000
aligned_test  1.000000000000   0.711563068138    1.215795258745
```

## Interpretation

This does not yet solve the Onsager self-consistency equations. It establishes
the numerical substrate needed for them:

- normalized ODFs on a stable angular quadrature,
- an isotropic ODF with zero nematic order,
- a Boltzmann-style aligned test distribution with positive nematic order,
- the relative orientational entropy integral `integral f log f`.

The next step is to add a kernel action for the Onsager excluded-volume operator
and then test that a natural-iteration update preserves normalization while
lowering a discretized free energy.
