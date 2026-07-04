# Chapter 5 Multi-Step Fixed-Point Stability Check

## Question

The previous step checked only one nonlinear fixed-point update near the
Chapter 5 isotropic branch. This note asks a slightly stronger question:

```text
If the same finite residual is iterated several times, does it separate the
stable and unstable sides of the P2 threshold?
```

This is still a local branch-neighborhood check. It is not yet a full nonlinear
nematic branch construction.

## Diagnostic

The fixed-point result now records an anisotropy norm:

```text
anisotropy_norm = max_mu |H(mu) - <H>|
```

This measures distance from the best constant field and therefore gives a
simple isotropic-neighborhood diagnostic independent of only the `P_2`
projection.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_fixed_point_multistep.py
```

## Current Output

For `beta = 1`, `J = 1.4`, `Lmax = 12`,
`d_rho_crit = 3.80780557159`, initial `P_2` amplitude `0.001`, and 40
undamped fixed-point steps:

```text
case   d_rho          initial_p2  final_p2       p2_ratio      anisotropy_ratio
below  3.61741529301  0.001       0.000407101756 0.4071017559  0.4075323004
above  3.99819585017  0.001       0.002100210721 2.1002107213  2.0989816467
```

## Interpretation

The finite nonlinear iteration now reproduces the expected local stability
classification from the analytic `P_2` condition:

```text
d rho < d rho critical:  anisotropy contracts toward the isotropic branch
d rho > d rho critical:  anisotropy grows away from the isotropic branch
```

The "above" run is intentionally not reported as a converged nematic solution.
It only shows that the isotropic branch is locally unstable under the closed
`H(mu), beta lambda_1` map.

## Next Step

The next mathematical step is to turn this local instability evidence into a
controlled nonlinear branch solve. That requires replacing plain fixed-point
iteration with a root or continuation method for:

```text
R_H(H, beta lambda_1; d rho) = 0
R_lambda(H, beta lambda_1; d rho) = 0
```

The natural acceptance target is a nonconstant solution above the critical
point with both the field residual and scalar residual below tolerance.
