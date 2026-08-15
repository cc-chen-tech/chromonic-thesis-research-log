# Chapter 5 Reduced-Landau k_N Standard-State Target

## Purpose

The reduced-Landau low-order I-N root closes only after adding a nematic
length-selective channel:

```text
Delta mu_l^N = k_N l.
```

This note converts that required channel into a derivative-consistent
free-energy target:

```text
F_mech,N = k_N sum_l l rho_l^N.
```

This is pressure-neutral because

```text
Delta Pi = sum_l rho_l Delta mu_l - Delta F = 0.
```

So the target is not an arbitrary residual patch; it is a standard-state
molecular free-energy channel that a microscopic solvent/counterion/crowding
model must derive.

## Command

```bash
PYTHONPATH=src:. python scripts/check_chapter5_reduced_landau_kN_standard_state_target.py
```

## Output

```text
chapter5_reduced_landau_kN_standard_state_target
mechanism_kind=reduced_landau_nematic_standard_state_kN_target
free_energy_form=F_mech,N = k_N sum_l l rho_l^N
required_nematic_linear_shift=3.58378053516e-06
required_standard_state_shift=3.58378053516e-06
free_energy_density=7.16760235038e-06
pressure_shift=0
max_replayed_residual=5.69676548772e-14
baseline_channel_is_pressure_neutral=True
first_chemical_potential_shift=3.58378053516e-06
last_chemical_potential_shift=4.30053664219e-05
```

## Interpretation

The reduced-Landau I-N handoff now has a precise mechanism target:

```text
Delta J_N = k_N / beta = 3.58378053516e-06.
```

For this near-critical point, the required channel is small and
pressure-neutral. It can be interpreted as a nematic standard-state stacking,
counterion-binding, or solvent/crowding molecular contribution, but the
microscopic derivation is still missing.

The next step is not to refit `k_N`; it is to derive

```text
Delta J_N(S, salt, solvent, crowding)
```

from a concrete partition function and replay it through the same residual
ledger.
