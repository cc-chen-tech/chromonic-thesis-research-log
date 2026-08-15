# Chapter 5 Activity Coupled Cloud-Shadow/Modal Gauss-Newton Step

Date: 2026-07-07

## Purpose

The previous diagnostic defined the coupled cloud-shadow/modal residual but did
not move the state.  This check adds the first numerical corrector step: a
finite-difference Gauss-Newton descent on the 42-dimensional residual with
respect to 29 unconstrained variables:

```text
[log rho_cloud,l, log rho_shadow,l, cloud modal coefficients, beta lambda_1]
```

This is not yet a complete continuation solver.  It is a proof that the
coupled residual has a usable local descent direction from the current
activity midpoint boundary state.

## Reproducible Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_gauss_newton.py
```

## Output

```text
chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_gauss_newton
step_kind=coupled_cloud_shadow_modal_gauss_newton_step
state_size=29
residual_size=42
jacobian_shape=42x29
accepted=1
accepted_damping=0.125
initial_max_abs_residual=7.0776893863
accepted_max_abs_residual=6.19297814329
residual_reduction_factor=1.14285715572
accepted_max_abs_cloud_shadow_residual=1.80347199738
accepted_max_abs_modal_residual=2.50987284289e-08
accepted_max_abs_stationarity_residual=6.19297814329
next_problem=iterate_coupled_cloud_shadow_modal_newton
```

## Interpretation

The finite-difference Jacobian has shape `42 x 29`, matching the proposed
state and residual layout.  A damped step with damping `0.125` lowers the max
residual from `7.0776893863` to `6.19297814329`, so the coupled system is not
stuck at the current sequential cloud-shadow/modal state.

The decrease is not yet a solved binodal.  The step mainly reduces the
stationarity-dominated residual while allowing the cloud-shadow block to rise
to `1.80`.  This indicates that the next implementation should add residual
scaling and iterate the damped Gauss-Newton corrector, rather than treating one
unscaled least-squares step as a physical solution.

The current conclusion is therefore:

```text
sequential fixed-ODF/cloud update: insufficient
coupled residual: explicit
one-step coupled descent: available
full scaled continuation/root solve: still open
```
