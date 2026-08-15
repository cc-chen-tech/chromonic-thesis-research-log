# Chapter 5 Modal Cutoff Refinement

## Question

The native modal root closes the Chapter 5 single-phase Onsager equations in
the finite basis

```text
H(mu) = c0 P0(mu) + c2 P2(mu) + c4 P4(mu) + c6 P6(mu).
```

The immediate risk is that this is only a low-order fit to a grid solution,
rather than a stable finite-dimensional closure. The first refinement check is
therefore:

```text
Do the low Legendre coefficients and beta lambda_1 stabilize when P8 and P10
are added to the unknown vector?
```

## Method

Use the same continued above-critical branch as the native modal-root check:

```text
beta = 1
stacking_energy = 1.4
lmax = 12
d rho = 1.5 d rho_c = 5.71170835738
```

At the deepest branch point, solve three finite residual systems:

```text
P0,P2,P4,P6,beta lambda_1
P0,P2,P4,P6,P8,beta lambda_1
P0,P2,P4,P6,P8,P10,beta lambda_1
```

Each system uses the same Chapter 5 modal residual:

```text
R = (r0,r2,...,r_L,r_scalar)
```

where `r_l` is the Legendre projection of the self-consistent field residual
and `r_scalar` is the length-distribution normalization residual.

## Result

The P10 solution is used as the reference:

```text
reference beta lambda_1 = -5.83802327258
reference coefficients =
  c0  =  0.819100716813
  c2  =  0.106131387887
  c4  = -0.0047807238477
  c6  =  0.000389958569149
  c8  = -0.0000371911197935
  c10 =  0.00000311943653693
```

Refinement table:

```text
max degree  converged  iterations  residual       low-mode error  beta-lambda error
6           True       2           1.33e-15       3.46e-6         2.75e-7
8           True       1           5.71e-13       6.13e-8         3.89e-9
10          True       1           9.77e-15       0               0
```

## Interpretation

The low modes are stable under cutoff refinement:

```text
P6 -> P10 low-mode coefficient error: 3.46e-6
P8 -> P10 low-mode coefficient error: 6.13e-8
P6 -> P10 beta lambda_1 error:       2.75e-7
P8 -> P10 beta lambda_1 error:       3.89e-9
```

The added tail modes are also small:

```text
|c8|  = 3.72e-5
|c10| = 3.12e-6
```

This supports the finite-dimensional reading of the Chapter 5 single-phase
Onsager self-consistency equations: at the tested branch point, the solution is
not merely a grid artifact or a P6-only accident. The effective closure can be
treated as a controlled even-Legendre modal root, with P6 already giving the
dominant solution and P8/P10 supplying quantified corrections.

## Boundary

This resolves the first refinement question for the single-phase modal root.
It does not yet close:

```text
1. angular-grid refinement,
2. length-cutoff refinement,
3. direct modal continuation from one d rho point to the next,
4. two-phase I-N coexistence and length fractionation.
```

Those checks are required before using the modal solver as the final Chapter 5
coexistence backend.
