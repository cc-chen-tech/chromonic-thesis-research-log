# Chapter 5: predictor-corrected scaled activity cloud-shadow/modal continuation

## Question

The previous two-point activity continuation reinitialized every midpoint from
the local interval endpoint. That closed the first activity point but left the
second point above the strict scaled tolerance. The next question was whether a
continuation predictor can transport the corrected state from one activity
point to the next.

## Method

I added
`diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation`.
For the first point it uses the local cloud-shadow/modal update state. For
later points it seeds the corrector with

```text
current local state + previous corrected state - previous local state
```

This transports the previous corrected displacement rather than copying the
previous activity state directly. A direct copy was tested and was not robust,
because the raw activity-dependent local state changes enough that the
stationarity block can become the dominant error.

The state vector is still

```text
[log rho_cloud,l, log rho_shadow,l, modal coefficients, beta lambda_1]
```

and the corrector remains the same block-scaled damped Gauss-Newton iteration.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation.py
```

Using the repository default Python, the local continuation gives:

```text
activity_values=1.48722917767,14.0238523914
fractionation_ratios=1.00000925832,1.00003643593
max_final_scaled_residual=0.000108820307703
max_final_cloud_shadow_residual=1.77862258255e-09
max_final_modal_residual=2.22044604925e-15
max_final_stationarity_residual=1.74106925677e-06
```

The predictor-corrected continuation gives:

```text
activity_values=1.48722917767,14.0238523914
fractionation_ratios=1.00000925832,1.00003643596
max_final_scaled_residual=2.81609021582e-08
max_final_cloud_shadow_residual=1.42108547152e-14
max_final_modal_residual=8.881784197e-16
max_final_stationarity_residual=1.73503421763e-06
scaled_residual_improvement=0.000108792146801
```

The second point changes from unconverged in the local scaffold to converged in
the predictor-corrected scaffold:

```text
interval=2
initial_source=previous_corrected_delta_state
final_scaled=2.81609021582e-08
cloud_shadow_residual=1.42108547152e-14
stationarity_residual=1.73503421763e-06
```

## Interpretation

This is a real advance over a single-point closure: the corrected
cloud-shadow/modal residual can now be continued across at least two activity
midpoints while preserving length fractionation and phase identities. It is
still not a complete Chapter 5 binodal. The missing step is to extend the
predictor-corrector over a denser activity grid with adaptive step control and
then use the resulting branch to form the I-N coexistence/fractionation phase
diagram.

