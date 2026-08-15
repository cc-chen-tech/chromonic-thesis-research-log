# Chapter 6 Counterion-Release Salt-Window Sensitivity

## Question

The counterion-release inversion gives

```text
nu_release = 0.0200 counterions/monomer
```

for the `1 mM -> 100 mM` salt window. This note checks how much that target
depends on the chosen salt window.

## Method

Hold the missing molecular-channel coefficient fixed:

```text
Delta k_N = -0.0921303655465
```

and evaluate

```text
nu_release = -Delta k_N / log(c_ref / c_s)
```

for one-, two-, and three-decade salt windows.

## Numerical Result

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

The salt-window sensitivity section reports

```text
salt_mM  reference_salt_mM  log_salt_ratio  released_counterions_per_monomer
1        10                 2.30258509299   0.0400117093726
1        100                4.60517018599   0.0200058546863
1        1000               6.90775527898   0.0133372364575

min_released_counterions_per_monomer=0.0133372364575
max_released_counterions_per_monomer=0.0400117093726
```

## Interpretation

The inferred counterion release remains small across reasonable salt windows:

```text
about 0.013...0.040 counterions per monomer
```

The `1 mM -> 100 mM` value is not a singular artifact; it is the middle of a
simple logarithmic family. A microscopic counterion model therefore needs to
explain an effective release fraction of only a few percent of one elementary
counterion per monomer.

## Boundary

This still assumes the release free energy is logarithmic in salt. A full
counterion-binding model should next replace this inversion with a binding or
screening equation and check whether it naturally produces a release fraction
in this `0.013...0.040` range.
