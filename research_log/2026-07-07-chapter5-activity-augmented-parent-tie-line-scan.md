# Chapter 5 activity-augmented parent tie-line scan

## Purpose

The previous parent tie-line diagnostic asked whether one external parent
length distribution lies on one fixed I-N tie-line. For a phase diagram, the
parent must instead be compared against the whole resolved activity phase
table.

This note adds a table-level scan:

```text
for each activity row:
  minimize || (1 - phi) x_I(a) + phi x_N(a) - x_parent ||
select nearest tie-line.
```

This is still not a full parent-controlled binodal continuation, but it is the
first diagnostic that maps one external parent distribution to the nearest
resolved activity tie-line and phase fraction.

## Diagnostic

Script:

```text
PYTHONPATH=src:. python scripts/check_chapter5_activity_augmented_parent_tie_line_scan.py
```

Output:

```text
chapter5_activity_augmented_parent_tie_line_scan
scan_kind=activity_augmented_parent_tie_line_scan
row_count=2
best_row_index=1
best_activity=14.0238523914
best_phase_fraction=0.749999999994
best_l2_lever_rule_residual=1.82695385285e-16
best_max_abs_lever_rule_residual=1.38777878078e-16
on_any_tie_line=True
activity,l2_distance,max_abs_distance,best_phase_fraction,on_tie_line
1.48722917767,0.00232677565558,0.00178870343912,0,False
14.0238523914,1.82695385285e-16,1.38777878078e-16,0.749999999994,True
```

## Interpretation

The constructed parent distribution is a `phi_N = 0.75` mixture on the second
resolved activity row. The scan correctly selects that row:

```text
a = 14.0238523914,
phi_N = 0.749999999994,
max lever-rule residual = 1.39e-16.
```

The first activity tie-line cannot represent the same parent by changing only
phase fraction:

```text
l2 distance = 0.00232677565558,
max distance = 0.00178870343912,
best phi_N = 0.
```

This matters for the Chapter 5 I-N/fractionation problem because it separates
two cases:

1. the parent lies on a resolved tie-line and only the phase fraction must be
   read off;
2. the parent lies off every current tie-line, so activity and phase states must
   be continued rather than forcing the lever rule at fixed phase compositions.

The remaining step is to use this distance as an outer continuation objective
over physical parent concentration/activity, instead of treating the current
two-row table as a final phase diagram.
