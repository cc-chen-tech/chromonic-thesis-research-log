# Chapter 5 activity-augmented parent tie-line family scan

## Purpose

The previous table-level diagnostic mapped one external parent distribution to
the nearest resolved activity tie-line. The next step is to test a controlled
family of parents generated on the same resolved tie-line:

```text
x_parent(phi) = (1 - phi) x_I(a_target) + phi x_N(a_target).
```

This checks whether the augmented phase table can recover a whole parent path,
not just one point. It is still a finite-dimensional lever-rule diagnostic, but
it is closer to the parent-controlled binodal continuation needed for Chapter 5
fractionation.

## Diagnostic

Script:

```text
PYTHONPATH=src:. python scripts/check_chapter5_activity_augmented_parent_tie_line_family_scan.py
```

Output:

```text
chapter5_activity_augmented_parent_tie_line_family_scan
family_kind=activity_augmented_parent_tie_line_family_scan
target_row_index=1
target_activity=14.0238523914
parent_count=3
max_best_l2_lever_rule_residual=1.82695385285e-16
max_best_abs_lever_rule_residual=1.38777878078e-16
monotone_phase_fraction_recovered=True
parent_phi,best_row,best_activity,best_phi,l2_distance,max_abs_distance,on_tie
0.25,1,14.0238523914,0.249999999999,2.84476718071e-17,2.77555756156e-17,True
0.5,1,14.0238523914,0.499999999998,5.75070221195e-17,5.55111512313e-17,True
0.75,1,14.0238523914,0.749999999994,1.82695385285e-16,1.38777878078e-16,True
```

## Interpretation

For parents constructed on the second resolved activity row, the scan recovers
the same row for all three parent phase fractions:

```text
a_target = 14.0238523914,
best_row = 1,
phi_recovered = 0.25, 0.5, 0.75.
```

The maximum residual over the whole family is at numerical roundoff:

```text
max L2 residual = 1.83e-16,
max absolute residual = 1.39e-16.
```

This confirms that the finite activity table and lever-rule projection are now
internally consistent for a one-dimensional parent path on a known tie-line.
The remaining Chapter 5 step is harder: replace this synthetic on-tie family
with external parent compositions or activity-controlled parents, then continue
the activity and phase states until the tie-line distance is minimized or driven
to zero.
