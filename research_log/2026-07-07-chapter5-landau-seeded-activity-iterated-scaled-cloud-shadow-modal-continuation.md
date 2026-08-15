# Chapter 5 Activity Iterated Scaled Cloud-Shadow/Modal Continuation

Date: 2026-07-07

## Purpose

The previous step produced a local near-closure at one activity midpoint.  This
diagnostic wraps that corrector into a small activity continuation scaffold.
It applies the iterated block-scaled cloud-shadow/modal corrector to selected
activity midpoints and records the corrected cloud/shadow length distributions.

This is still not a global binodal.  It is the first reproducible branch-level
output that reports activity, corrected length fractionation, and residual
quality in the same object.

## Reproducible Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_activity_iterated_scaled_cloud_shadow_modal_continuation.py
```

## Output

```text
chapter5_landau_seeded_activity_iterated_scaled_cloud_shadow_modal_continuation
continuation_kind=iterated_scaled_activity_cloud_shadow_modal_continuation
point_count=2
activity_values=1.48722916967,14.0238523614
fractionation_ratios=1.00000925832,1.00003643623
cloud_mean_lengths=1.10290016021,1.10073154341
shadow_mean_lengths=1.1028899493,1.10069143837
max_final_scaled_residual=0.000108797267943
max_final_cloud_shadow_residual=1.7782459949e-09
max_final_modal_residual=8.881784197e-16
max_final_stationarity_residual=1.73887875121e-06
point	interval=1	activity=1.48722916967	converged=1	final_scaled=1.43932738153e-07	fractionation=1.00000925832	cloud_mean=1.10290016021	shadow_mean=1.1028899493	cloud_shadow_residual=1.02140518266e-14	stationarity_residual=1.01871121316e-06
point	interval=2	activity=14.0238523614	converged=0	final_scaled=0.000108797267943	fractionation=1.00003643623	cloud_mean=1.10073154341	shadow_mean=1.10069143837	cloud_shadow_residual=1.7782459949e-09	stationarity_residual=1.73887875121e-06
next_problem=continue_activity_cloud_shadow_modal_branch
```

## Interpretation

The two corrected activity midpoints show increasing nematic/isotropic mean
length fractionation:

```text
1.00000925832 -> 1.00003643623
```

The cloud-shadow coexistence block remains small, with maximum final residual
`1.78e-9`, and the modal block is at numerical precision.  The second point
does not satisfy the strict scaled convergence tolerance within four
iterations, but its scaled residual is already `1.09e-4`; this is adequate as
a continuation scaffold and should be refined by allowing more steps or using
the previous corrected point as a predictor.

The next Chapter 5 task is no longer just to close one activity point.  It is
to implement a predictor-corrector continuation over activity that reuses the
previous corrected state and records the full cloud/shadow length distributions
and phase-boundary trends.
