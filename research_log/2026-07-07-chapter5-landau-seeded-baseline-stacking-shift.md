# Chapter 5 Landau-Seeded Baseline k_N as a Stacking Standard-State Shift

## Question

The two-channel ledger left a clean unresolved term:

```text
k_baseline = 3.49165894167e-06.
```

Counterion release can explain the logarithmic activity slope, but not this
activity-independent baseline. The next test is whether the baseline has the
same derivative shape as a nematic standard-state stacking shift per monomer.

## Derivative Assignment

Use:

```text
beta Delta J_eff,N = k_baseline
F_stack,baseline = beta Delta J_eff,N sum_l l rho_l^N
Delta mu_l = beta Delta J_eff,N l
Delta Pi = sum_l rho_l Delta mu_l - F_stack,baseline = 0.
```

This is not the aggregate-level constant `beta J` already present in the
single-phase stationarity equation. It is a length-linear standard-state shift,
equivalent to a molecular-excess channel with a stacking interpretation.

## Implementation

Added:

```text
Chapter5LandauSeededBaselineStackingShift
diagnose_chapter5_landau_seeded_baseline_stacking_shift(...)
scripts/check_chapter5_landau_seeded_baseline_stacking_shift.py
```

## Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_baseline_stacking_shift.py
```

## Output

```text
chapter5_landau_seeded_baseline_stacking_shift
mechanism_kind=nematic_standard_state_stacking_baseline
beta=1
base_stacking_energy=1.4
beta_effective_stacking_shift=3.49165894167e-06
effective_stacking_energy_shift=3.49165894167e-06
effective_stacking_energy=1.40000349166
max_baseline_shift_error=0
max_abs_pressure_shift=0

reduced_distance  activity       stacking_free_energy_density  stacking_pressure  max_shift_error
0.002             1              6.98332013944e-06             0                  0
0.005             1.12465968548  6.98332876681e-06             0                  0
0.01              1.96668435053  6.98335917891e-06             0                  0
0.02              100            6.98347866346e-06             0                  0
```

## Interpretation

The baseline channel can now be written without a naked residual parameter:

```text
J_eff,N = J + 3.49165894167e-06 / beta.
```

At `beta = 1` and `J = 1.4`, this gives:

```text
J_eff,N = 1.40000349166.
```

The assignment exactly reconstructs the baseline `Delta mu_l` and remains
pressure-neutral. The unresolved part has therefore moved one level deeper:
derive this tiny nematic standard-state stacking shift from solvent, crowding,
counterion binding, or screened electrostatic physics.

## Next Step

Build a microscopic response law for:

```text
Delta J_eff,N(c_s, phi_c, theta, S)
```

and require it to reproduce both:

```text
baseline:  beta Delta J_eff,N(a_min) = 3.49165894167e-06
slope:     d(beta Delta J_eff,N)/d log a = 1.41149987654e-07
```

while preserving the derivative ledger and pressure neutrality unless an
explicit reservoir grand-potential term is added.
