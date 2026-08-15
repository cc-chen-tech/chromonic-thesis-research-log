# Chapter 5 Landau-Seeded Activity Parent Residual Replay

## Purpose

The previous activity-parent predictor produced a target-activity log-state,
but its residual vector was only a secant-interpolated diagnostic. This note
connects that predicted state to the existing true fixed-ODF parent-binodal
residual evaluator:

```text
evaluate_chapter5_parent_binodal_residual_from_log_state(...)
```

The replay evaluates both:

- the raw residual with no activity stacking correction;
- the corrected residual with
  `Delta mu_l^N = beta Delta J_eff,N(a) l`.

This is still not a Newton-corrected binodal. It is the residual-evaluation
half needed before a corrector can be trusted.

## Implementation

The new diagnostic is

```text
diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay(...)
```

It takes a predicted activity log-state plus fixed isotropic/nematic
single-phase diagnostics. If no parent distribution is supplied, it predicts
the parent distribution by secant interpolation between the adjacent seed
parents in log activity. If no stacking shift is supplied, it similarly
interpolates `beta Delta J_eff,N`.

The output stores:

- predicted parent aggregate densities;
- raw fixed-ODF residual;
- corrected fixed-ODF residual;
- raw and corrected maximum residual norms;
- the maximum correction shift applied to the residual vector.

## Reproducible Check

Command:

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_activity_parent_residual_replay.py
```

Output:

```text
chapter5_landau_seeded_activity_parent_residual_replay
replay_kind=activity_parent_log_state_true_residual_replay
fixed_odf_reference=interval_end
endpoint_activity=1.96668435053
endpoint_beta_shift=3.58712560229e-06
endpoint_max_abs_raw_residual=4.30455084626e-05
endpoint_max_abs_corrected_residual=1.24344978758e-12
endpoint_max_abs_correction_shift=4.30455072262e-05
midpoint_activity=1.48722916967
midpoint_parent_fraction=0.5
midpoint_beta_shift=3.5476834567e-06
midpoint_max_abs_raw_residual=0.00211415424095
midpoint_max_abs_corrected_residual=0.00207158203947
midpoint_max_lever_rule_residual=1.15259200895e-06
midpoint_pressure_residual=-3.38293739688e-08
```

## Interpretation

At the endpoint, the true fixed-ODF evaluator reproduces the existing corrected
seed residual: adding the activity-dependent nematic stacking shift reduces the
raw residual from `4.30e-5` to `1.24e-12`.

At the midpoint, using the interval-end fixed ODF as the reference still leaves
a corrected residual of about `2.07e-3`. This is useful: the predictor is now
connected to a real residual, and the remaining task is no longer vague. The
next step is a Newton corrector that evaluates this same residual at the target
activity and updates

```text
[log rho_l^I, log rho_l^N, logit phi_N]
```

against a fixed predicted parent distribution. A later version should also
replace the fixed endpoint ODF with a target-activity modal/ODF update.
