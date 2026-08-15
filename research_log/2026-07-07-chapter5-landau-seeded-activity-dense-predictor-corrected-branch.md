# Chapter 5: dense predictor-corrected activity branch

## Question

The two-point predictor-corrected continuation closed the selected activity
midpoints, but it did not yet say whether every available activity interval in
the current Landau-seeded parent tangent can be used for a binodal/fractionation
branch.

## Method

I added
`diagnose_chapter5_landau_seeded_activity_dense_predictor_corrected_scaled_cloud_shadow_modal_continuation`.
It scans all available activity intervals, probes for the first interval whose
scaled cloud-shadow/modal corrector converges, then continues the resolved
tail with the same corrected-delta predictor:

```text
current local state + previous corrected state - previous local state
```

Unresolved intervals are not hidden. They are recorded as
`rejected_interval_indices` so the branch can be used as evidence without
claiming that the low-activity endpoint is solved.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation.py
```

The dense diagnostic reports:

```text
continuation_kind=dense_predictor_corrected_scaled_activity_cloud_shadow_modal_continuation
attempted_interval_indices=0,1,2
rejected_interval_indices=0
point_count=2
activity_values=1.48722917767,14.0238523914
fractionation_ratios=1.00000925832,1.00003643596
max_final_scaled_residual=2.81609021582e-08
max_final_cloud_shadow_residual=1.42108547152e-14
max_final_modal_residual=8.881784197e-16
max_final_stationarity_residual=1.73503421763e-06
```

The resolved points are:

```text
interval=1
activity=1.48722917767
initial_source=local_update_state
converged=1
final_scaled=3.34702191361e-09
fractionation=1.00000925832

interval=2
activity=14.0238523914
initial_source=previous_corrected_delta_state
converged=1
final_scaled=2.81609021582e-08
fractionation=1.00003643596
```

The rejected low-activity interval is also informative. In the current model
and discretization it produces a stationarity-dominated residual instead of a
corrected cloud-shadow/modal root, so it should not be folded into the phase
diagram as if it were solved.

## Interpretation

This is a stronger Chapter 5 result than the previous local closure: the
current code now constructs a resolved activity branch, records which interval
is outside the present corrector's basin, and carries length-fractionation
diagnostics along the converged branch. It is still not the final I-N phase
diagram. The next step is to convert the resolved branch into an explicit
binodal/fractionation table and then add adaptive subdivision around the
rejected low-activity interval if that region is physically required.

