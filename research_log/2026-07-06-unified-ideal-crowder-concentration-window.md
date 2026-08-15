# Unified Ideal-Crowder Concentration Window

## Question

The crowding/free-volume mechanism is now constrained by a pressure window.
This note maps that pressure window to a direct concentration scan using the
minimal ideal-crowder model

```text
beta Pi_c = c_crowder v_site.
```

## Setup

Use the same Chapter 5 cloud-shadow reservoir target and free-volume
feasibility rule:

```text
epsilon_res = 0.00311502250949
S_N - S_I = 0.8
Delta v_between <= 0.05
```

Choose a representative site-volume scale:

```text
v_site = 2.0
```

and scan:

```text
c_crowder = 0.01, 0.05, 0.125, 0.5.
```

## Result

The ideal-crowder map gives:

```text
c_crowder    beta Pi_c    feasible
0.01         0.02         False
0.05         0.10         True
0.125        0.25         True
0.5          1.00         True
```

The minimum feasible concentration in this toy scale is therefore:

```text
c_crowder,min = 0.05
```

## Interpretation

This is not yet a material-specific calibration.  It converts the mechanism
into a directly checkable concentration threshold: once a solvent/crowder model
provides `v_site` and the actual concentration scale, the Chapter 5 reservoir
closure can be tested without refitting `epsilon_res`.

The next physical step is to replace the ideal relation with a calibrated
osmotic equation of state or a specific depletion/counterion/free-volume
geometry.  The algebraic target remains unchanged: the model must land at
`beta Pi_c >= 0.1` or otherwise provide a larger allowed
`Delta v_between` than the current `0.05` working bound.

## Reproduction

```bash
PYTHONPATH=src python3 scripts/check_unified_order_coupled_langmuir_reservoir.py
PYTHONPATH=src python3 -m pytest \
  tests/test_unified_free_energy.py::test_unified_ideal_crowder_concentration_window_maps_to_pressure_feasibility
```
