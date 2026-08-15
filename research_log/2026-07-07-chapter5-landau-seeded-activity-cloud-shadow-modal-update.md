# Chapter 5 Activity Cloud-Shadow Local Modal Update

Date: 2026-07-07

## Purpose

The previous stationarity-gap diagnostic showed that the activity
cloud-shadow boundary has a small cloud-shadow chemical-potential/pressure
residual, but a large two-phase stationarity residual.  This check performs
the next local operation: re-solve the nematic cloud modal equation at the
target activity by replacing `J` with `J + Delta J_eff,N(a)`, while keeping the
cloud-shadow densities fixed.

This is deliberately not a full coupled solve.  It tests whether a local
target-activity ODF update alone can close the remaining gap.

## Reproducible Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_activity_cloud_shadow_modal_update.py
```

## Output

```text
chapter5_landau_seeded_activity_cloud_shadow_modal_update
update_kind=activity_cloud_shadow_single_phase_modal_update
target_activity=1.48722916967
base_d_rho=3.8458836273
beta_effective_stacking_shift=3.5476834567e-06
effective_stacking_energy=1.40000354768
modal_converged=1
modal_max_abs_residual=1.07069908495e-12
modal_p2_coefficient=0.00273721432175
previous_cloud_stationarity=7.07770080194
updated_cloud_stationarity=7.0776893863
retained_shadow_stationarity=7.07768106598
max_abs_updated_joint_residual=7.0776893863
stationarity_reduction_factor=1.00000161291
next_problem=coupled_cloud_shadow_modal_corrector
```

## Interpretation

The target-activity modal equation itself closes cleanly: the modal residual is
`1.07e-12`.  However, the two-phase stationarity residual remains about
`7.08`; the local update only changes the cloud block in the sixth decimal
place.  Therefore the remaining Chapter 5 problem is not just "recompute
`H(theta)` at the new activity."  The density variables, cloud/shadow
assignment, and modal ODF must be solved together in a coupled
cloud-shadow/modal corrector.

The next residual should combine:

```text
[cloud-shadow mu_l and Pi residuals,
 cloud modal residuals,
 cloud length stationarity residuals,
 shadow length stationarity residuals]
```

with the phase densities and modal coefficients updated in the same Newton or
continuation step.
