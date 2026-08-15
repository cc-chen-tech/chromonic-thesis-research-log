# Chapter 5: bidirectional recovered activity binodal branch

## Question

The dense forward predictor-corrector branch rejected activity interval `0`.
The diagnostic question is whether that rejection means there is no local
cloud-shadow/modal root there, or only that the local forward initialization is
outside the corrector basin.

## Method

I added
`diagnose_chapter5_landau_seeded_activity_bidirectional_predictor_corrected_scaled_cloud_shadow_modal_continuation`.
It first builds the resolved forward dense branch, then starts from the first
converged interval and applies the same corrected-delta predictor backward:

```text
current local state + previous corrected state - previous local state
```

The branch is accepted point-by-point only when the scaled residual is below
the dense tolerance and the Gauss-Newton corrector reports convergence.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation.py
```

The bidirectional branch reports:

```text
continuation_kind=bidirectional_predictor_corrected_scaled_activity_cloud_shadow_modal_continuation
attempted_interval_indices=0,1,2
point_count=3
activity_values=1.06049973728,1.48722917767,14.0238523914
fractionation_ratios=1.00000234123,1.00000925832,1.00003643596
max_final_scaled_residual=2.81609021582e-08
max_final_cloud_shadow_residual=1.42108547152e-14
max_final_modal_residual=2.22044604925e-15
max_final_stationarity_residual=1.73503421763e-06
```

The recovered low-activity point is:

```text
interval=0
activity=1.06049973728
initial_source=previous_corrected_delta_state
converged=1
final_scaled=2.78984260712e-08
fractionation=1.00000234123
I_mean=1.1040058267
N_mean=1.10400841143
cloud_shadow_residual=1.42108547152e-14
stationarity_residual=9.29564222929e-07
```

The rendered I/N table now has three rows:

```text
activity_values=1.06049973728,1.48722917767,14.0238523914
fractionation_ratios=1.00000234123,1.00000925832,1.00003643596
isotropic_mean_lengths=1.1040058267,1.1028899493,1.1006914388
nematic_mean_lengths=1.10400841143,1.10290016021,1.10073154355
```

## Interpretation

The low-activity forward rejection was a basin/initialization failure, not
evidence that the local cloud-shadow/modal root is absent. A bidirectional
corrected-delta continuation recovers all three current activity intervals and
produces a residual-closed three-row I/N length-fractionation table. This is a
stronger Chapter 5 binodal/fractionation result than the earlier forward-only
table. It is still not the final physical concentration phase diagram, because
the aggregate-density totals remain internal log-state-scaled values and still
need a physical concentration mapping.

