# Chapter 5 Landau-Seeded Two-Channel k_N Derivative Ledger

## Question

The previous replay split the required near-critical length channel into:

```text
k_N(a) = k_baseline + nu_eff log(a/a_min).
```

That still left a bookkeeping ambiguity: is the split only a fitted scalar
decomposition, or can each part be read as a separate thermodynamic derivative
contribution?

## Implementation

Added:

```text
Chapter5LandauSeededTwoChannelKNDerivativeLedger
diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(...)
scripts/check_chapter5_landau_seeded_two_channel_kN_ledger.py
```

For each activity point, the diagnostic creates two explicit contributions:

```text
baseline molecular length channel:
  F_b = k_baseline sum_l l rho_l^N
  Delta mu_l,b = k_baseline l
  Delta Pi_b = 0

counterion-release length channel:
  F_c = nu_eff log(a/a_min) sum_l l rho_l^N
  Delta mu_l,c = nu_eff log(a/a_min) l
  Delta Pi_c = 0
```

## Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_two_channel_kN_ledger.py
```

## Output

```text
chapter5_landau_seeded_two_channel_kN_derivative_ledger
ledger_kind=baseline_plus_release_derivative_contribution_ledger
max_combined_shift_error=6.77626357803e-21
max_abs_pressure_shift=0

reduced_distance  activity       baseline_f        release_f         combined_f        baseline_pressure  release_pressure  combined_pressure
0.002             1              6.98332013944e-06 0                 6.98332013944e-06 0                  0                 0
0.005             1.12465968548  6.98332876681e-06 3.3164790577e-08  7.01649355738e-06 0                  0                 0
0.01              1.96668435053  6.98335917891e-06 1.9093445032e-07  7.17429362923e-06 0                  0                 0
0.02              100            6.98347866346e-06 1.3000693612e-06  8.28354802466e-06 0                  0                 0
```

## Interpretation

This turns the two-channel replay into a real derivative ledger:

```text
F -> Delta mu_l -> Delta Pi
```

Both pieces are length-linear molecular terms, so they reconstruct the required
`Delta mu_l = k_N(a) l` while contributing no pressure shift. The counterion
release channel can account for the activity slope; the baseline channel is
still a distinct unresolved theoretical target.

## Next Step

Try to derive the baseline channel from a microscopic term rather than fitting
it:

```text
standard-state stacking shift
solvent-dependent aggregation free energy
finite-density crowding correction linearized in length
binding/electrostatic standard-state offset
```

Then replay that microscopic baseline through the same derivative ledger before
moving to the parent-binodal / cloud-shadow closure.
