# Chapter 5 Native Modal Root

## Question

The modal residual

```text
R(c0,c2,c4,c6,beta lambda_1)
```

has been defined. The remaining Chapter 5 single-phase closure question is
whether this finite residual can be solved directly, without treating the full
angular grid values `H(mu_i)` as independent unknowns.

## Solver

The native modal solver uses damped Newton iteration on:

```text
unknowns = (c0,c2,c4,c6,beta lambda_1)
residual = (r0,r2,r4,r6,r_scalar)
```

where `r_l` is the projected self-consistent field residual and `r_scalar` is
the existing length-distribution scalar residual.

For this first check, each branch point starts from a lightly perturbed version
of the projected grid-root coefficients.

## Result

```text
d_rho          converged  iterations  max_abs_residual   max_coeff_error   beta_lambda_error
4.56936668591  True       3           1.7763568394e-15   1.51870784698e-08 1.5783552243e-10
4.95014724307  True       3           2.86881629563e-13  2.9860625772e-07  7.37103533766e-09
5.33092780022  True       3           9.45465927771e-13  1.28138030996e-06 6.09203345547e-08
5.71170835738  True       3           1.51612056243e-12  3.46389023786e-06 2.75077675305e-07
```

The solved modal coefficients at the deepest tested point are:

```text
c0 = 0.819100100933
c2 = 0.106127925775
c4 = -0.00477993398099
c6 = 0.000389313940247
beta lambda_1 = -5.83802354775
```

## Interpretation

This is the first native finite-dimensional solution of the Chapter 5
single-phase Onsager self-consistency problem in the Legendre basis. It closes:

```text
H(mu) self-consistency
beta lambda_1 scalar normalization / length-distribution equation
```

without using every angular grid value as an independent unknown.

The result also calibrates the finite truncation: `P0,P2,P4,P6` is already
sufficient to reproduce the grid branch at residual level around `1e-12` for
these tested points, with coefficient differences from the projected grid root
remaining below `3.5e-6`.

## Boundary

This is still a single-phase branch solver. The next checks are:

```text
1. mode cutoff refinement: P6 vs P8 vs P10
2. angular grid refinement
3. length cutoff refinement
4. direct modal continuation from one d_rho point to the next
5. embedding the modal single-phase solve into I-N coexistence
```

Only after those checks should this be treated as the final Chapter 5
single-phase closure backend.
