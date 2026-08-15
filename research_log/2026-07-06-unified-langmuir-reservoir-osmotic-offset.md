# Unified Langmuir Reservoir Osmotic Offset

## Question

The previous ideal activity ledger compressed the Chapter 5 nematic-cloud
pressure target into

```text
omega_cloud,N = 0.00122208136345
```

or, over `1 -> 100 mM`,

```text
chi_res = 2.65371596292e-4.
```

This note asks whether a simple phase-dependent Langmuir reservoir grand
potential can generate that offset with a small nematic/isotropic binding
difference.

## Model

Use

```text
omega(a) = Gamma log[(1 + K_N a)/(1 + K_I a)]
```

and measure the offset relative to the low-activity endpoint.  The diagnostic
fixes `K_I`, `Gamma`, and the activity window, then solves analytically for the
required multiplier `K_N / K_I`.

## Command

```bash
PYTHONPATH=src python3 scripts/check_unified_langmuir_reservoir_osmotic_offset.py
```

## Output

```text
unified_langmuir_reservoir_osmotic_offset
target_osmotic_offset_free_energy_density=0.00122208136345
isotropic_binding_constant=0.001
  model_form=omega = Gamma log[(1 + K_N a)/(1 + K_I a)]
  required_nematic_binding_multiplier=1.0136007541
  nematic_binding_constant=0.0010136007541
  high_activity_offset=0.00122208136345
  high_activity_pressure_shift=-0.00122208136345
  equivalent_log_activity_susceptibility=0.000265371596292
  changes_length_chemical_potentials=False
  can_close_cloud_shadow_pressure_target=True
  mechanism_sign=nematic_reservoir_binding_stronger
isotropic_binding_constant=0.01
  model_form=omega = Gamma log[(1 + K_N a)/(1 + K_I a)]
  required_nematic_binding_multiplier=1.00249512567
  nematic_binding_constant=0.0100249512567
  high_activity_offset=0.00122208136345
  high_activity_pressure_shift=-0.00122208136345
  equivalent_log_activity_susceptibility=0.000265371596292
  changes_length_chemical_potentials=False
  can_close_cloud_shadow_pressure_target=True
  mechanism_sign=nematic_reservoir_binding_stronger
isotropic_binding_constant=0.1
  model_form=omega = Gamma log[(1 + K_N a)/(1 + K_I a)]
  required_nematic_binding_multiplier=1.00149477115
  nematic_binding_constant=0.100149477115
  high_activity_offset=0.00122208136345
  high_activity_pressure_shift=-0.00122208136345
  equivalent_log_activity_susceptibility=0.000265371596292
  changes_length_chemical_potentials=False
  can_close_cloud_shadow_pressure_target=True
  mechanism_sign=nematic_reservoir_binding_stronger
```

## Interpretation

The target is small in this normalization.  Across a `1 -> 100 mM` activity
window and with `Gamma = 1`, the required phase dependence is only

```text
K_N / K_I = 1.0015...1.0136
```

for the tested baseline binding constants.  The sign is also specific:
the nematic cloud must have a slightly stronger reservoir coupling than the
isotropic shadow, so that increasing activity raises the nematic-cloud
grand-potential offset and lowers its pressure.

This is not yet a full microscopic counterion/solvent theory, but it makes the
next derivation sharply testable: derive a phase-dependent reservoir binding
constant whose nematic/isotropic ratio differs from unity at the `10^-3...10^-2`
level while leaving the leading length-resolved chemical-potential correction
small.
