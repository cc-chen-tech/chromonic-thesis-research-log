# 2026-07-04 Chapter 3 Derivative Identities

## Thesis Equations Used

Source: Chapter 3.4, equations 3.112-3.114.

With `k_B = 1`, so `T = 1 / beta`, the identities are

```text
stacking only:
J = - d(beta lambda_1)/d beta * <l>

stacking + translation:
J + 3/(2 beta) = - d(beta lambda_1)/d beta * <l>

stacking + translation + rotation:
J + 3/beta = - d(beta lambda_1)/d beta * <l>
```

## Implementation

The code now exposes `derivative_identity(...)`, which:

1. solves the requested model at `beta - step`, `beta`, and `beta + step`,
2. computes a central finite difference for `d(beta lambda_1)/d beta`,
3. multiplies by the model's average length at the center point,
4. reports the left-hand side, right-hand side, and residual.

The default finite-difference step is

```text
step = 1e-4
```

## Why This Matters

The previous scripts reproduced the length distributions. These derivative
checks test the reduced-free-energy claim

```text
A = -J N - lambda_1 N
```

because the identities are derived from differentiating `beta A` with respect
to `beta`.

That reduced-free-energy structure is reused later in the thesis for nematic
phase arguments, so it should be part of the baseline numerical evidence before
moving to Chapter 5.

## Verification Added

Tests now check the identities for:

- stacking-only model,
- stacking plus translation model,
- stacking plus translation plus rotation model.

The reproduction script also prints an identity table for human inspection.
