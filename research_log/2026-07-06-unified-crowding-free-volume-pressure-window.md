# Unified Crowding Free-Volume Pressure Window

## Question

The free-volume mechanism gives

```text
epsilon_res = beta Pi_c Delta v1.
```

The previous note used one representative `beta Pi_c = 0.25`.  This note asks
how large the crowding osmotic pressure must be before the required
free-volume anisotropy looks small.

## Scan

Use the Chapter 5 cloud-shadow target:

```text
epsilon_res = 0.00311502250949
S_N - S_I = 0.8
```

and scan

```text
beta Pi_c = 0.025, 0.1, 0.25, 1.0.
```

The required phase-to-phase free-volume difference is

```text
Delta v_between = epsilon_res (S_N - S_I) / beta Pi_c.
```

With the working feasibility rule

```text
Delta v_between <= 0.05,
```

the results are:

```text
beta Pi_c    Delta v_between    feasible
0.025        0.0996807203037    False
0.1          0.0249201800759    True
0.25         0.00996807203037   True
1.0          0.00249201800759   True
```

## Interpretation

This turns the reservoir mechanism into a parameter-window constraint:
for this representative site-volume scale, very weak crowding pressure
(`beta Pi_c = 0.025`) would require too much anisotropic free-volume release,
but `beta Pi_c >= 0.1` makes the required nematic-isotropic free-volume
difference less than `0.05`.

The result still does not calibrate a specific solvent or crowder.  It defines
the next physical target: estimate `beta Pi_c` and `Delta v_between` for a
candidate solvent/counterion/crowding geometry, then check whether it lands in
this feasible window while preserving the pressure-only character of the
reservoir channel.

## Reproduction

```bash
PYTHONPATH=src python3 scripts/check_unified_order_coupled_langmuir_reservoir.py
PYTHONPATH=src python3 -m pytest \
  tests/test_unified_free_energy.py::test_unified_crowding_free_volume_pressure_window_reports_feasibility
```
