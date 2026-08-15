# Chapter 5 Landau Asymptotic Branch

## Question

The derivative-tensor calculation gave the corrected local coefficient

```text
b2_tensor = +6.15951262315,
```

while the old fixed-amplitude branch fit gave

```text
epsilon ~= 3.69292125142 A - 6.20267972571 A^2.
```

The sign disagreement was previously interpreted as a missing mixed
third-order contraction. The intercept-augmented fit already warned that the
negative coefficient was not stable. This pass tests the actual asymptotic
branch.

## Root Cause of the Old Branch

The finite azimuthal kernel matrix does not preserve the isotropic modal
residual exactly. On the canonical 56-point angular grid and 192-point
azimuthal quadrature, the analytic isotropic state has a residual baseline

```text
max |R_iso| = 9.15415648979e-07.
```

This is small for an ordinary nonlinear solve, but it is independent of the
P2 amplitude. In a Landau calculation the residual is divided by `A^2`, so at
`A = 5e-5` the baseline appears at order `10^2`. The old solver therefore
used diverging stable-mode coefficients to cancel a quadrature artifact and
converged to a root with `epsilon` not tending to zero.

## Symmetry-Restored Coordinates

Let `x_iso(epsilon)` be the exact analytic isotropic Chapter 5 state at

```text
d_rho = d_rho_c (1 + epsilon).
```

Write the nematic state as

```text
x = x_iso(epsilon) + A e2 + A^2 y,
epsilon = A eta.
```

Here `e2` is the critical P2 direction, while `y` contains the stable
`P0`, `P4`, `P6`, and `beta lambda_1` coordinates. The unknowns `y` and
`eta` remain finite as `A -> 0`.

The Onsager operator is applied analytically in the Legendre basis,

```text
Khat P_l = lambda_l P_l,
```

rather than through the two-dimensional azimuthal kernel matrix. The length
partition sums are still evaluated by Gauss-Legendre quadrature. The solved
incremental equation is

```text
[R_exact(x, epsilon) - R_exact(x_iso(epsilon), epsilon)] / A^2 = 0.
```

This preserves the continuum isotropic symmetry and avoids subtracting two
kernel-matrix residuals whose common quadrature offset is larger than the
Landau signal.

## Result

Run:

```text
PYTHONPATH=src:. python scripts/check_chapter5_landau_asymptotic_branch.py
```

The smallest window gives

```text
A = 5e-5, 1e-4, 2e-4, 4e-4
eta = epsilon/A
    = 3.62745344982, 3.62776132120,
      3.62837731378, 3.62961008554

b1_fit              = 3.62714516526
b1_derivative        = 3.62714510977
b2_fit               = 6.16201242289
b2_b1_anchored       = 6.16220826970
b2_derivative_tensor = 6.15951262315
relative b2 error    = 4.05844e-4
max physical residual = 3.11e-15
```

Doubling the window to

```text
A = 1e-4, 2e-4, 4e-4, 8e-4
```

gives

```text
b2_fit = 6.16818570000.
```

The two smallest-window estimates differ by only `0.00617`. Larger windows
drift smoothly to `6.18069` and `6.20637`, which is the expected finite-
amplitude contamination rather than a sign instability.

## Theory Conclusion

The local Chapter 5 branch is therefore

```text
epsilon = 3.62714511 A + 6.16 A^2 + O(A^3),
```

for the canonical parameter set. The corrected derivative-tensor assembly was
already right. The old negative `b2` and the apparent missing cubic projection
`-5.1996` were consequences of fitting a quadrature-offset branch, not missing
Lyapunov-Schmidt physics.

The nonzero linear term in `epsilon(A)` is the signature of the quadratic
term in the projected amplitude equation, equivalently the cubic invariant in
the local free-energy expansion. This local result identifies the branch
geometry but does not by itself locate the first-order I-N binodal. That still
requires the phase-resolved free energy, chemical-potential equality, pressure
equality, and length-resolved lever rule.

## Verification

```text
PYTHONPATH=src:. pytest -q tests/test_chapter5_residual.py \
  -k "asymptotic_branch or asymptotic_b2"

2 passed
```
