# Chapter 5 Native Modal Residual

## Question

The solved Chapter 5 field `H(mu)` is compact in even Legendre modes. The next
step toward closing the thesis self-consistent equations is to define the
residual directly in those modal variables rather than only projecting a solved
grid field afterward.

## Unknowns

Use the finite modal parameterization:

```text
H(mu) = c0 P0(mu) + c2 P2(mu) + c4 P4(mu) + c6 P6(mu)
```

with scalar unknown:

```text
beta lambda_1
```

For a given vector `(c0,c2,c4,c6,beta lambda_1)`, reconstruct `H(mu)`, evaluate
the full Chapter 5 single-phase residual, and project the field residual back
onto the same Legendre basis:

```text
r_l = <H - H_update, P_l> / <P_l, P_l>
```

The final equation is the existing scalar length-distribution residual.

## Result

Using the projected coefficients from the solved grid branch gives:

```text
d_rho          r0              r2              r4              r6              scalar          max_abs
4.56936668591  2.1105677e-10   9.9654984e-10  -1.4153276e-09   3.8015276e-09  -6.6419448e-10  3.8015276e-09
4.95014724307  8.3880604e-09   2.9873195e-08  -3.1061856e-08   6.0132260e-08  -2.6735026e-08  6.0132260e-08
5.33092780022  5.6430957e-08   1.7410940e-07  -1.4848982e-07   2.2827336e-07  -1.8004140e-07  2.2827336e-07
5.71170835738  2.0535963e-07   5.9762719e-07  -4.4451665e-07   5.7799502e-07  -6.3639458e-07  6.3639458e-07
```

## Interpretation

This gives the finite Chapter 5 modal residual:

```text
R(c0,c2,c4,c6,beta lambda_1) = (r0,r2,r4,r6,r_scalar)
```

The projected solved branch is nearly zero under this residual, with maximum
absolute residual below `6.4e-7` over the tested points. Therefore the modal
system is not just a descriptive fit to `H(mu)`; it is compatible with the
actual self-consistent field update and scalar `lambda_1` equation.

## Boundary

This still evaluates the modal residual at coefficients obtained from the grid
root. The remaining closure step is a native nonlinear solve in modal space:

```text
solve R(c0,c2,c4,c6,beta lambda_1) = 0
```

and then compare the modal solution against the grid solution under angular
grid, maximum mode, and length cutoff refinement.
