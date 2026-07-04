# 2026-07-04 Chapter 4 Bordered Hessian

## Thesis Equations Used

Source: Chapter 4, especially equations 4.2-4.4 and the conclusion in 4.39.

For the stacking plus translation free energy, the second derivative block is

```text
d^2 L / (d n_i d n_j) = k_B T * (delta_ij / n_j - 1 / N_m)
```

The single constraint is

```text
g(n_1, ..., n_L) = sum_l l n_l - N
```

so the bordered Hessian has first row/column

```text
[0, 1, 2, ..., L]
```

With one constraint, the Chapter 4 minimum criterion requires the leading
principal minors from order 3 through `L + 1` to be negative.

## Implementation

Added `chromonic.hessian` with:

- `bordered_hessian_matrix(...)`,
- `leading_principal_minors(...)`,
- `tangent_space_eigenvalues(...)`,
- `bordered_hessian_check(...)`.

The code uses `k_B = 1`, so `k_B T = 1 / beta`.

## Additional Numerical Check

In addition to the bordered-Hessian sign pattern, the code also projects the
unbordered free-energy Hessian onto the tangent space

```text
sum_l l delta n_l = 0
```

and checks that the projected eigenvalues are positive. This is a direct finite
dimensional check of local constrained convexity.

## Current Scope

This is a finite `Lmax` check for the translation-energy isotropic solution. The
thesis argues that all isotropic formulations share the same second derivative
structure, so this is the first computational version of that argument rather
than a complete symbolic induction proof.

## Next Step

Extend the Hessian check to the other Chapter 3 distributions and add a short
script comparing leading-minor signs across stack, translation, and rotation
baselines.
