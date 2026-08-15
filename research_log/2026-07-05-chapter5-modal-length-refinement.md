# Chapter 5 Modal Length-Cutoff Refinement

## Question

The Chapter 5 single-phase modal root has now passed two numerical closure
checks:

```text
1. even-Legendre mode cutoff: P6/P8/P10,
2. angular quadrature refinement: 32/40/48 orientation points.
```

The next cutoff is the aggregate length truncation. The residual sums over
lengths `l = 1,...,lmax`; a usable Chapter 5 closure should not depend
sensitively on a particular `lmax`.

## Method

Use the same above-critical branch location as the previous refinement checks,
but define the `d rho` values from the largest tested length cutoff:

```text
beta = 1
stacking_energy = 1.4
lmax reference = 14
d rho factors = 1.2, 1.3, 1.4, 1.5
d rho values =
  4.56936668523
  4.95014724233
  5.33092779943
  5.71170835653
```

For each length cutoff, solve the same branch and then the same finite modal
system at the deepest branch point:

```text
lmax = 10, 12, 14
grid = 40 Gauss-Legendre orientation points
unknowns = (c0,c2,c4,c6,c8,beta lambda_1)
residual = (r0,r2,r4,r6,r8,r_scalar)
```

The `lmax = 14` result is the reference.

## Result

Reference solution:

```text
lmax = 14
beta lambda_1 = -5.83802912952
c0 =  0.819101549841
c2 =  0.106130888140
c4 = -0.00478145620491
c6 =  0.000390731032795
c8 = -0.0000377470478506
```

Refinement table:

```text
lmax  branch  root  residual  coefficient error  beta-lambda error
10    True    True  6.63e-13  7.46e-13          8.35e-14
12    True    True  6.63e-13  3.25e-15          8.88e-16
14    True    True  6.63e-13  0                 0
```

## Interpretation

For the tested branch segment, the length cutoff is not the limiting error:

```text
lmax 10 -> 14 coefficient error: 7.46e-13
lmax 12 -> 14 coefficient error: 3.25e-15
lmax 10 -> 14 beta lambda_1 error: 8.35e-14
lmax 12 -> 14 beta lambda_1 error: 8.88e-16
```

This means the current single-phase solution is controlled by the modal and
orientation approximations already studied, not by the aggregate-length cutoff
over `lmax = 10..14`.

## Boundary

This does not solve the full I-N coexistence problem. It strengthens only the
single-phase Chapter 5 Onsager closure. The remaining steps are:

```text
1. direct modal continuation, without first solving the full angular-grid
   branch at each d rho,
2. embedding the modal single-phase solve inside phase-resolved I-N
   coexistence,
3. computing binodal, length fractionation, phase fraction, and phase length
   distributions from one thermodynamic residual.
```
