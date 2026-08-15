# Chapter 5 Near-Critical Affine Coexistence Correction

## Question

The near-critical modal branch can now be mapped into the I-N residual ledger.
The remaining gap is length-resolved chemical-potential equality:

```text
mu_l^N - mu_l^I != 0.
```

This note asks whether that residual has a complex length dependence or whether
it is mainly an affine length channel:

```text
mu_l^N - mu_l^I ~= b_0 + b_1 l.
```

If the residual is affine, then the missing near-critical mechanism can be
expressed as a nematic aggregate excess `a_N` plus a nematic molecular/stacking
shift `k_N l`.

## Implementation

Added:

```text
diagnose_chapter5_near_critical_affine_coexistence_correction(...)
```

For each near-critical residual point, it computes:

```text
mu_l^N - mu_l^I = b_0 + b_1 l + nonaffine_l

a_N_required = -b_0
k_N_required = -b_1
```

and reports the corrected nonaffine residual:

```text
mu_l^N - mu_l^I + a_N_required + k_N_required l.
```

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_near_critical_affine_correction.py
```

## Output

```text
chapter5_near_critical_affine_correction
critical_d_rho=3.80780557159
source_max_chemical_potential_residual=4.97001485584e-05
max_corrected_chemical_potential_residual=8.89005801483e-15
max_required_aggregate_excess_magnitude=2.30322158451e-11

reduced_distance  d_rho          fractionation_ratio  a_N_required       k_N_required       nonaffine_mu_residual
0.002             3.81542118273  1.00000051282        2.30322158451e-11  3.49165894367e-06  8.89005801483e-15
0.005             3.82684459945  1.0000024738         5.53119830311e-13  3.50824289382e-06  4.21626573715e-15
0.01              3.8458836273   1.00000938648        8.10664512544e-14  3.58712560001e-06  7.1799594807e-15
0.02              3.88396168302  1.00003654567        4.66926159161e-12  4.14167865706e-06  7.03916905233e-15
```

## Interpretation

The near-critical coexistence chemical-potential residual is essentially
affine in length. After subtracting `a_N + k_N l`, the remaining nonaffine
residual is at `1e-14` scale.

The required aggregate excess is negligible:

```text
|a_N| <= 2.4e-11.
```

The active missing channel is instead a small positive molecular/stacking
shift:

```text
k_N ~= 3.5e-6 ... 4.1e-6.
```

This is a useful physical simplification. Near the `P_2` threshold, the
Chapter 5 binodal gap is not a complicated arbitrary length function. It is
almost exactly a length-linear chemical-potential mismatch.

## Consequence

For the near-critical binodal/cloud calculation, the next mechanism can be
parameterized minimally as:

```text
F_missing,N = k_N sum_l l rho_l^N
```

with no meaningful pressure contribution and no meaningful aggregate-count
constant shift at this resolution.

This still is not a physical derivation of `k_N`; it is the coefficient target
that solvent, counterion, crowding, or effective-stacking theory must explain.

## Next Step

Use `k_N` as the continuation/control variable in the near-critical cloud
problem:

```text
unknowns:
  rho_I, rho_N, k_N, maybe phase/cloud fraction

conditions:
  low-order or full length-resolved mu_l equality,
  pressure equality,
  modal nematic stationarity,
  parent/cloud constraint.
```

If that cloud root closes with `k_N` in the `1e-6` scale, the next task is to
derive that coefficient from a microscopic solvent/counterion/crowding
free-energy term.
