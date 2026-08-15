# Chapter 5 Landau-Seeded Activity Cloud-Shadow Stationarity Gap

Date: 2026-07-07

## Purpose

The activity-parent fixed-ODF corrector reaches a boundary state that is better
classified as a nematic-cloud/isotropic-shadow problem.  The cloud-shadow
chemical-potential and pressure residual is already small, but that does not by
itself close the target-activity ODF problem.  This diagnostic appends the
cloud and shadow length-stationarity residuals to the cloud-shadow residual so
the remaining closure target is explicit.

## Reproducible Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_activity_cloud_shadow_stationarity.py
```

## Output

```text
chapter5_landau_seeded_activity_cloud_shadow_stationarity
gap_kind=activity_cloud_shadow_stationarity_gap
cloud_shadow_residual_size=13
cloud_stationarity_size=12
shadow_stationarity_size=12
residual_vector_size=37
max_abs_cloud_shadow_residual=7.48471986611e-08
max_abs_stationarity_residual=7.07770080194
max_abs_residual=7.07770080194
stationarity_dominates=1
next_problem=target_activity_modal_odf_update
```

## Interpretation

The joint residual has dimension `13 + 12 + 12 = 37`: twelve length-resolved
cloud-shadow chemical-potential residuals, one cloud-shadow pressure residual,
and one length-stationarity block for each phase.  The cloud-shadow residual is
below `1e-6`, but the stationarity block dominates at `7.08`.  Therefore the
current boundary state is not a solved target-activity ODF/cloud-shadow
solution.  The next Chapter 5 closure should update the modal/ODF variables at
fixed target activity, rather than repeating another density-only fixed-ODF
parent-binodal correction.
