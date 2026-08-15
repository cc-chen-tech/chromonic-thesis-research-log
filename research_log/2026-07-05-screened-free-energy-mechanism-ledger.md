# Screened Free-Energy Mechanism Ledger

## Question

The screened free-energy model now predicts a cloud root, but its coefficients
are still calibrated. This log records the physical sign and salt-trend
constraints that any microscopic solvent, counterion, crowding, stacking, or
effective-diameter derivation must satisfy.

## Ledger

The fitted model is

```text
k_N(lambda_D) =
    0.00419916406282
    - 0.0112900762695 b_short
    - 0.00696414537084 b_long

omega_N(lambda_D) =
    0.00853602053886
    + 0.000526289741419 b_short
    + 0.000324635385886 b_long
```

with

```text
b_short = exp(-1.37369573512 nm / lambda_D)
b_long  = exp(-10.7241363203 nm / lambda_D)
```

The sign ledger is therefore

```text
k_short     < 0
k_long      < 0
omega_short > 0
omega_long  > 0
```

These signs have thermodynamic meaning in the Chapter 5 residual:

- `k_N` shifts the length-resolved nematic chemical potential by `k_N l`.
- `omega_N` shifts the nematic free-energy density and therefore changes
  pressure by `-omega_N` without changing the length-resolved chemical
  potentials.

## Salt Trend

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter5_two_scale_screened_free_energy_response.py
```

For the `1...100 mM` salt window:

```text
mechanism_all_channel_signs_consistent=True
low_salt_k_N=-0.00786997900862
high_salt_k_N=0.00149440952718
low_salt_omega_N=0.00909862667496
high_salt_omega_N=0.00866210335098
molecular_excess_salt_delta=0.0093643885358
osmotic_offset_salt_delta=-0.000436523323973
```

So increasing salt has two fitted effects:

```text
k_N increases
omega_N decreases
```

Equivalently, low salt gives a more negative molecular excess coefficient and
a larger osmotic offset.

## Candidate Assignments

The current minimal assignment is:

```text
short channel -> stacking or effective-diameter response
long channel  -> counterion, solvent, or crowding osmotic response
```

This assignment is not yet a derivation. It is a falsification target. A
candidate microscopic model should be rejected if it predicts the opposite
signs or the opposite salt trends for the two free-energy channels.

## Boundary

This ledger advances the mechanism problem from a verbal explanation to a
testable sign-and-trend target. It does not yet identify the microscopic
origin of the two length scales. The next step is to derive candidate formulas
for `k_short`, `k_long`, `omega_short`, and `omega_long` from screened
electrostatics, counterion release, crowding free volume, or effective-diameter
renormalization, then run the predicted cloud-root test without fitting those
coefficients.
