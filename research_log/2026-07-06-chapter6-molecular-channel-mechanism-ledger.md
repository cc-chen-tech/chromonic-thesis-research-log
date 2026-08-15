# Chapter 6 Molecular-Channel Mechanism Ledger

## Question

The candidate score says a plausible Chapter 6 mechanism must strengthen the
length-linear molecular channel without amplifying the pressure-only osmotic
offset. This note converts that statement into the coefficient budget a
microscopic derivation must hit.

## Ledger

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

The mechanism-ledger section reports

```text
beta=1
screened_molecular_coefficient=-0.00786861475766
target_molecular_coefficient=-0.0999989803041
additional_molecular_coefficient=-0.0921303655465
screened_stacking_shift=-0.00786861475766
equivalent_stacking_shift=-0.0999989803041
additional_stacking_shift=-0.0921303655465
fixed_osmotic_offset=0.03
osmotic_offset_preserved=True
```

## Interpretation

At `beta = 1`, the molecular channel can be read as an effective stacking or
effective-diameter contribution to the length-linear chemical potential:

```text
mu_l extra = k_N l
```

The current low-salt screened bridge supplies only

```text
k_N screened = -0.00787
```

while the Chapter 6 target needs

```text
k_N target = -0.10000
```

So the missing microscopic contribution is

```text
Delta k_N = -0.09213
```

with the osmotic offset held at

```text
omega_N = 0.03
```

This is now the coefficient-level target for a microscopic mechanism:
effective stacking, effective diameter, counterion release coupled to aggregate
length, or length-dependent screened excluded volume must produce roughly this
additional negative length-linear term.

## Boundary

This still does not derive `Delta k_N`. It gives a small, testable target for
the next derivation. A proposed microscopic term should first show how it
generates `Delta k_N ~= -0.09213` without changing `omega_N`, then be run
through the existing candidate score and, only after that, the full Chapter 6
cloud/shadow root.
