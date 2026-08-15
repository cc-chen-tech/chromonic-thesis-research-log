# Chapter 5 Activity Coupled Cloud-Shadow/Modal Residual

Date: 2026-07-07

## Purpose

The target-activity cloud modal update closes the nematic modal equation, but
it does not close the cloud-shadow coexistence and stationarity system.  This
diagnostic assembles the explicit residual vector that the next Newton or
continuation step must solve.

The residual blocks are:

```text
[cloud-shadow mu_l and Pi residuals,
 cloud modal residuals,
 cloud length-stationarity residuals,
 shadow length-stationarity residuals]
```

For the current `lmax = 12` and modal degrees `(0, 2, 4, 6)`, this gives a
`13 + 5 + 12 + 12 = 42` dimensional residual.

## Reproducible Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_residual.py
```

## Output

```text
chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_residual
residual_kind=coupled_cloud_shadow_modal_residual
cloud_phase=nematic
shadow_phase=isotropic
cloud_shadow_residual_size=13
modal_residual_size=5
cloud_stationarity_size=12
shadow_stationarity_size=12
residual_vector_size=42
max_abs_cloud_shadow_residual=1.6370829627e-05
max_abs_modal_residual=1.07069908495e-12
max_abs_stationarity_residual=7.0776893863
max_abs_residual=7.0776893863
cloud_shadow_pressure_residual=4.60913431866e-08
next_problem=newton_solve_coupled_cloud_shadow_modal_residual
```

## Interpretation

The modal block is essentially closed (`1.07e-12`), but the combined residual
is still dominated by length-stationarity (`7.08`).  Updating the cloud ODF
also moves the cloud-shadow chemical-potential block to `1.64e-5`, so the
previous small cloud-shadow residual cannot be treated as invariant under the
modal update.

The next Chapter 5 solve should therefore be a coupled root on the density and
modal variables, not a sequential pipeline of:

```text
fixed-ODF cloud-shadow solve -> single-phase modal update
```

The solver target is now explicit; the remaining work is to choose the state
layout and run a damped Newton/continuation method against this 42-dimensional
residual.
