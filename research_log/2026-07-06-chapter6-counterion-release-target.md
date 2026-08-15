# Chapter 6 Counterion-Release Target

## Question

The Chapter 6 molecular-channel ledger says the missing length-linear
coefficient is

```text
Delta k_N = -0.0921303655465
```

with the osmotic offset preserved. This note tests the simplest counterion
release interpretation:

```text
Delta k_N = -nu_release log(c_ref / c_s)
```

where `nu_release` is the number of released counterions per monomer in the
nematic molecular channel.

## Inversion

Use the same salt window as the screened mechanism ledger:

```text
c_s = 1 mM
c_ref = 100 mM
log(c_ref / c_s) = 4.60517018599
```

Then

```text
nu_release = -Delta k_N / log(c_ref / c_s)
```

## Numerical Result

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

The counterion-release section reports

```text
salt_mM=1
reference_salt_mM=100
log_salt_ratio=4.60517018599
released_counterions_per_monomer=0.0200058546863
target_additional_molecular_coefficient=-0.0921303655465
predicted_additional_molecular_coefficient=-0.0921303655465
residual=0
osmotic_offset_preserved=True
```

## Interpretation

A counterion-release mechanism would need only about

```text
0.020 counterions per monomer
```

over the `1 mM -> 100 mM` salt window to explain the missing molecular-channel
coefficient. That is a small and therefore plausible coefficient-level target.
It also preserves the previous constraint that the pressure-only osmotic offset
should not be amplified.

## Boundary

This is not yet a microscopic counterion theory. It is an inversion target. A
real model must explain why the nematic molecular channel releases or
effectively mobilizes about `0.02` counterions per monomer, and then pass the
existing molecular-channel candidate score before the full Chapter 6 root is
rerun.
