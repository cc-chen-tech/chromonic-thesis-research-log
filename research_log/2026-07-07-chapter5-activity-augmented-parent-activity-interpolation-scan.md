# Chapter 5 activity-augmented parent activity interpolation scan

## Purpose

The previous parent diagnostics handled two cases:

1. project one parent onto each resolved activity tie-line;
2. recover a synthetic parent family already generated on one known tie-line.

Those tests still choose among discrete activity rows. The next parent-control
step needs a continuous activity seed. This note adds a local interpolation
diagnostic between adjacent activity rows:

```text
x_I(t) = (1 - t) x_I(a_0) + t x_I(a_1)
x_N(t) = (1 - t) x_N(a_0) + t x_N(a_1)
x_parent ~= (1 - phi) x_I(t) + phi x_N(t)
log a(t) = (1 - t) log a_0 + t log a_1
```

For each interval the diagnostic scans `t` and analytically projects the parent
onto the interpolated I-N tie-line to recover `phi`.

## Diagnostic

Script:

```text
PYTHONPATH=src:. python scripts/check_chapter5_activity_augmented_parent_activity_interpolation_scan.py
```

Output:

```text
chapter5_activity_augmented_parent_activity_interpolation_scan
scan_kind=activity_augmented_parent_activity_interpolation_scan
target_interpolation_fraction=0.4
best_interpolation_fraction=0.4
target_phase_fraction=0.65
best_phase_fraction=0.65
lower_activity=1.48722917767
upper_activity=14.0238523914
best_activity=3.64899838443
best_interval_index=0
best_l2_lever_rule_residual=2.18555131371e-19
best_max_abs_lever_rule_residual=2.16840434497e-19
on_interpolated_tie_line=True
endpoint_best_row_index=0
endpoint_best_l2_distance=0.000928555930987
endpoint_best_max_abs_distance=0.000713747214599
```

## Interpretation

The constructed parent is deliberately between the two resolved activity rows:

```text
t = 0.4,
phi_N = 0.65.
```

The old discrete row scan cannot place it exactly on either endpoint tie-line:

```text
nearest endpoint L2 distance = 9.29e-4.
```

The new interpolation scan recovers the continuous seed:

```text
t = 0.4,
phi_N = 0.65,
a = 3.64899838443,
max residual = 2.17e-19.
```

This is still not a full parent-controlled binodal solve because the phase
states are linearly interpolated rather than recomputed from stationarity,
chemical-potential equality, and pressure equality. Its role is narrower and
useful: when an external parent falls between two resolved activity rows, it
provides the initial activity and phase fraction for the next nonlinear
continuation/corrector.
