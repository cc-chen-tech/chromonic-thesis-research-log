# Unified Virial Crowder Concentration Window

## Question

The ideal-crowder concentration map uses

```text
beta Pi_c = c_crowder v_site.
```

This note adds the first non-ideal correction:

```text
beta Pi_c = c_crowder v_site + B2 c_crowder^2.
```

The goal is to see how excluded-volume-like crowder repulsion shifts the
concentration threshold needed to close the Chapter 5 cloud-shadow reservoir
offset.

## Setup

Use the same target and feasibility rule:

```text
epsilon_res = 0.00311502250949
S_N - S_I = 0.8
Delta v_between <= 0.05
```

Representative EOS parameters:

```text
v_site = 2.0
B2 = 20.0
```

Scan:

```text
c_crowder = 0.01, 0.04, 0.05, 0.125.
```

## Result

```text
c_crowder    ideal term    virial term    beta Pi_c    feasible
0.01         0.020         0.0020         0.0220       False
0.04         0.080         0.0320         0.1120       True
0.05         0.100         0.0500         0.1500       True
0.125        0.250         0.3125         0.5625       True
```

The minimum feasible concentration shifts from the ideal representative value

```text
c_crowder,min,ideal = 0.05
```

to

```text
c_crowder,min,virial = 0.04.
```

## Interpretation

This is the first concentration-level correction beyond the ideal osmotic
pressure model.  A positive second virial coefficient raises `beta Pi_c` at
fixed `c_crowder`, so the crowding/free-volume reservoir mechanism can reach
the Chapter 5 pressure target at lower concentration.

The result is still a diagnostic, not a calibrated material model.  The next
step is to fit or estimate `B2` from the chosen solvent/crowder/counterion
system, then replay the resulting concentration threshold through the Chapter
5 cloud-shadow residual without refitting the reservoir offset.

## Reproduction

```bash
PYTHONPATH=src python3 scripts/check_unified_order_coupled_langmuir_reservoir.py
PYTHONPATH=src python3 -m pytest \
  tests/test_unified_free_energy.py::test_unified_virial_crowder_concentration_window_lowers_threshold
```
