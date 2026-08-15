# Chapter 5 Direct Modal Continuation

## Question

The single-phase Chapter 5 Onsager closure has passed:

```text
1. native finite-modal root solving,
2. Legendre mode-cutoff refinement,
3. angular-grid refinement,
4. aggregate-length cutoff refinement.
```

The remaining single-phase issue is whether the nonlinear solve can be run
directly as a modal continuation problem, rather than first solving a full
angular-grid branch and then projecting the result.

## Method

Use the finite modal unknown vector

```text
unknowns = (c0,c2,c4,c6,c8,beta lambda_1)
H(mu) = c0 P0 + c2 P2 + c4 P4 + c6 P6 + c8 P8
```

and continue directly over the same branch points:

```text
beta = 1
stacking_energy = 1.4
lmax = 12
grid = 40 Gauss-Legendre orientation points
d rho factors = 1.2, 1.3, 1.4, 1.5
```

The initial modal state is not a full grid solution:

```text
c0 = isotropic H0 at first d rho
c2 = 0.04
c4 = c6 = c8 = 0
beta lambda_1 = isotropic beta lambda_1
```

Each `d rho` step uses the previous modal root as the next initial condition.
The full angular-grid branch is used only as an external reference after the
modal branch has been solved.

## Result

Direct modal branch:

```text
d rho          converged  iterations  residual   coeff error vs grid projection  beta-lambda error
4.56936668591  True       4           9.84e-12   1.53e-9                         8.54e-12
4.95014724307  True       5           2.22e-15   5.38e-10                        1.08e-11
5.33092780022  True       4           8.00e-13   1.40e-8                         5.40e-10
5.71170835738  True       4           2.49e-14   7.26e-8                         4.38e-9
```

Deepest-point modal coefficients:

```text
c0 =  0.819101549829
c2 =  0.106130888173
c4 = -0.00478145620812
c6 =  0.000390731033195
c8 = -0.0000377470479022
```

## Interpretation

This closes the Chapter 5 single-phase Onsager self-consistency problem as a
direct finite-dimensional continuation problem:

```text
R(c0,c2,c4,c6,c8,beta lambda_1; d rho) = 0.
```

The solve no longer requires treating every angular-grid value `H(mu_i)` as an
independent unknown. The angular grid remains only the quadrature backend used
to evaluate modal residuals.

The comparison to the projected full-grid branch shows that direct continuation
tracks the same physical branch to high accuracy over the tested interval.

## Boundary

This completes the current single-phase modal-backend checks for Chapter 5.
It does not by itself solve the two-phase I-N binodal. The next step is to use
this modal single-phase backend inside a phase-resolved coexistence residual
that solves for:

```text
rho_I, rho_N, phi_N, length distributions, pressure equality, and
length-resolved chemical-potential equality.
```
