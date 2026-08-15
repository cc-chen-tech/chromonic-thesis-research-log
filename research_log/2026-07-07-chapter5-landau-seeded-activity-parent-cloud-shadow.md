# Chapter 5 Landau-Seeded Activity Parent Cloud-Shadow Boundary

## Purpose

The fixed-ODF activity parent corrector reduced the midpoint residual but drove
the phase fraction to

```text
phi_N = 1.
```

This note converts that boundary state into an explicit cloud-shadow residual
using the existing Chapter 5 convention:

```text
pressure residual = Pi_cloud - Pi_shadow.
```

The goal is to stop treating the boundary solution as an interior binodal and
route it to the correct next problem.

## Implementation

The new diagnostic is

```text
diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary(...)
```

It wraps two existing Chapter 5 tools:

```text
diagnose_chapter5_parent_binodal_boundary_collapse(...)
evaluate_chapter5_cloud_shadow_residual_from_boundary_root(...)
```

and stores the activity-specific source corrector, the boundary classification,
the cloud-shadow residual, and the recommended next problem.

## Reproducible Check

Command:

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_activity_parent_cloud_shadow.py
```

Output:

```text
chapter5_landau_seeded_activity_parent_cloud_shadow
boundary_kind=activity_parent_corrector_cloud_shadow_boundary
collapse_classification=boundary_incomplete
next_problem=explicit_cloud_shadow_continuation
recommended_next_problem=isotropic_shadow_from_nematic_cloud
cloud_shadow_problem=isotropic_shadow_from_nematic_cloud
cloud_phase=nematic
shadow_phase=isotropic
cloud_fraction=1
shadow_fraction=0
cloud_mean_length=1.10345050484
shadow_mean_length=1.10344006815
fractionation_ratio=0.999990541769
max_abs_cloud_shadow_residual=7.48471986611e-08
max_parent_cloud_distribution_residual=5.93202375517e-08
pressure_residual=4.60913458511e-08
max_stationarity_residual=7.07770080194
```

## Interpretation

The activity midpoint fixed-ODF correction is now explicitly classified as a
cloud-shadow boundary state:

```text
nematic cloud / isotropic shadow.
```

The cloud-shadow chemical-potential/pressure residual is small
(`7.48e-8`), and the parent-cloud distribution mismatch is also small
(`5.93e-8`). This means the density/logit part of the fixed-ODF problem is
closed at the boundary.

The remaining problem is not another density-only parent correction. The large
stationarity residual (`7.08`) says that the cloud-shadow state must be coupled
back to a target-activity ODF/modal solve. The correct next Chapter 5 task is
therefore:

```text
explicit cloud-shadow continuation + modal/ODF update
```

rather than forcing an interior parent-binodal interpretation.
