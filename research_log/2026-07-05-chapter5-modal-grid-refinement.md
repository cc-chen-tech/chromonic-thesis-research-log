# Chapter 5 Modal Angular-Grid Refinement

## Question

The previous cutoff refinement showed that the Chapter 5 single-phase modal
root is stable when the even-Legendre basis is enlarged from `P6` to `P8` and
`P10`. The next risk is angular-quadrature dependence:

```text
Do the modal coefficients and beta lambda_1 remain stable when the axisymmetric
angular grid is refined?
```

This matters because the modal root is evaluated through quadrature over
orientation. A finite-dimensional closure is only useful for the later I-N
coexistence problem if it is not an artifact of one angular grid.

## Method

Use the same above-critical branch as the native modal-root and cutoff checks:

```text
beta = 1
stacking_energy = 1.4
lmax = 12
d rho factors = 1.2, 1.3, 1.4, 1.5
```

For each angular grid, continue the full single-phase branch to the deepest
point and then solve the same finite modal system:

```text
unknowns = (c0,c2,c4,c6,c8,beta lambda_1)
residual = (r0,r2,r4,r6,r8,r_scalar)
```

The grids are:

```text
32, 40, 48 Gauss-Legendre points
```

The 48-point result is used as the reference.

## Result

Reference solution:

```text
grid = 48
beta lambda_1 = -5.83803223888
c0 =  0.819101967152
c2 =  0.106130464705
c4 = -0.00478182463494
c6 =  0.000391155234072
c8 = -0.0000380648672541
```

Refinement table:

```text
grid  branch  root  residual  coefficient error  beta-lambda error
32    True    True  5.71e-13  1.26e-6           8.96e-6
40    True    True  6.61e-13  4.24e-7           3.11e-6
48    True    True  7.17e-13  0                 0
```

## Interpretation

The modal root is stable under this angular-grid refinement:

```text
32 -> 48 coefficient error: 1.26e-6
40 -> 48 coefficient error: 4.24e-7
32 -> 48 beta lambda_1 error: 8.96e-6
40 -> 48 beta lambda_1 error: 3.11e-6
```

Together with the cutoff refinement, this strengthens the finite-dimensional
reading of the Chapter 5 single-phase Onsager equation:

```text
H(mu) = c0 P0 + c2 P2 + c4 P4 + c6 P6 + c8 P8 + ...
```

with low-order coefficients that are stable both under mode enrichment and
under angular quadrature refinement at the tested branch point.

## Boundary

This is still a single-phase check. It does not yet prove the full Chapter 5
I-N binodal. The remaining steps before treating this as the coexistence
backend are:

```text
1. length-cutoff refinement in lmax,
2. direct modal continuation across d rho,
3. embedding the modal single-phase solve inside phase-resolved I-N coexistence,
4. checking length fractionation and phase fraction under the same
   thermodynamic free-energy residual.
```
