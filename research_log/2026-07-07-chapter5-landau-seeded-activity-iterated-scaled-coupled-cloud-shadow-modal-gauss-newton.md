# Chapter 5 Activity Iterated Scaled Coupled Cloud-Shadow/Modal Gauss-Newton

Date: 2026-07-07

## Purpose

The one-step scaled corrector showed a balanced descent direction.  This
diagnostic iterates the same block-scaled Gauss-Newton corrector for up to four
steps, using the state

```text
[log rho_cloud,l, log rho_shadow,l, cloud modal coefficients, beta lambda_1]
```

and the 42-dimensional residual

```text
[cloud-shadow mu_l/Pi, cloud modal residual, cloud stationarity, shadow stationarity]
```

The purpose is to check whether the coupled Chapter 5 activity cloud-shadow
problem is locally solvable when density variables and modal variables are
updated together.

## Reproducible Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_activity_iterated_scaled_coupled_cloud_shadow_modal_gauss_newton.py
```

## Output

```text
chapter5_landau_seeded_activity_iterated_scaled_coupled_cloud_shadow_modal_gauss_newton
iteration_kind=iterated_scaled_coupled_cloud_shadow_modal_gauss_newton
state_size=29
residual_size=42
jacobian_shape=42x29
iterations=3
accepted_steps=3
converged=1
scaled_residual_history=1,0.968750002498,0.00776845898605,1.43932738153e-07
raw_residual_history=7.0776893863,6.85651161066,1.11139796033e-06,1.01871121316e-06
cloud_shadow_residual_history=1.6370829627e-05,1.58355464066e-05,1.27176118525e-07,1.02140518266e-14
stationarity_residual_history=7.0776893863,6.85651161066,1.11139796033e-06,1.01871121316e-06
damping_history=0.03125,1,1
final_scaled_residual=1.43932738153e-07
final_max_abs_residual=1.01871121316e-06
final_max_abs_cloud_shadow_residual=1.02140518266e-14
final_max_abs_modal_residual=1.04155577883e-16
final_max_abs_stationarity_residual=1.01871121316e-06
next_problem=continue_scaled_newton_or_continuation
```

## Interpretation

This is the first local near-closure of the activity cloud-shadow/modal system.
The scaled residual drops monotonically from `1` to `1.44e-7` in three accepted
steps.  The cloud-shadow coexistence block closes to `1.0e-14`, and the modal
block closes to `1.0e-16`; the remaining raw residual is the stationarity block
at about `1.0e-6`.

This is not yet a full phase diagram or global binodal continuation.  It is a
local Newton closure at one activity midpoint, built from the Landau-seeded
branch and the current two-channel activity mechanism.  The next step is to
wrap this corrector in continuation over activity and record cloud/shadow
length distributions, fractionation, and phase-boundary trends.
