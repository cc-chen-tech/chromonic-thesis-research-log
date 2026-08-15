# Chapter 5 Landau-Seeded Activity Parent Continuation Tangent

## Question

The parent-binodal log-state seed fixes the solver variables:

```text
[log rho_l^I, log rho_l^N, logit phi_N].
```

To turn the seed table into a continuation route, we also need predictor
directions as activity changes. This diagnostic computes secant tangents:

```text
d state / d log a
d residual / d log a
```

between adjacent activity seed points.

## Implementation

Added:

```text
Chapter5LandauSeededActivityParentLogStateContinuationTangent
diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(...)
scripts/check_chapter5_landau_seeded_activity_parent_continuation_tangent.py
```

## Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_activity_parent_continuation_tangent.py
```

## Output

```text
chapter5_landau_seeded_activity_parent_continuation_tangent
tangent_kind=activity_parent_log_state_secant_tangent
max_endpoint_state_reconstruction_error=0
max_endpoint_residual_reconstruction_error=3.23117426779e-27
max_abs_state_tangent=0.538017258864
max_abs_residual_tangent=2.25345384093e-10

activity_start  activity_end   delta_log_activity  state_size  fractionation_tangent  aggregate_density_tangent  state_error
1               1.12465968548  0.1174804881        25          1.66920805202e-05     0.00940999910021           0
1.12465968548   1.96668435053  0.5588685659        25          1.23690497447e-05     0.00327138641662           0
1.96668435053   100            3.92882113199       25          6.91280840716e-06     0.000917274674304          0
```

## Interpretation

The secant predictor is now explicit in the same 25-dimensional log-state
layout needed by the parent-binodal solver. It exactly reconstructs adjacent
seed endpoints, and the fractionation tangent is positive on all intervals.

This still is not a corrected Newton continuation. It is the predictor half:
the next step is a corrector that evaluates the full parent-binodal residual
after a predicted activity step and solves for the residual back to zero.

## Next Step

Implement a predictor-corrector diagnostic:

```text
1. choose a target activity between or beyond existing seeds;
2. predict state using d state / d log a;
3. evaluate the parent-binodal residual;
4. run Newton correction in [log rho_l^I, log rho_l^N, logit phi_N].
```

That will start replacing the fixed low-order activity table with an actual
continuation solve.
