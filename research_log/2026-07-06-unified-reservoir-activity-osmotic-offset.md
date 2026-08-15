# Unified Reservoir Activity Osmotic Offset

## Question

The cloud-shadow mechanism ledger says the Chapter 5 boundary target needs a
positive nematic-cloud grand-potential/osmotic offset,

```text
omega_cloud,N = 0.00122208136345.
```

This note maps that target onto the simplest ideal reservoir activity law,

```text
omega_cloud = chi_res log(a / a0).
```

## Command

```bash
PYTHONPATH=src python3 scripts/check_unified_reservoir_activity_osmotic_offset.py
```

## Output

```text
unified_reservoir_activity_osmotic_offset
target_osmotic_offset_free_energy_density=0.00122208136345
activity_window=1->10 salt_mM
  model_form=omega_cloud = chi_res log(a/a0)
  log_activity_ratio=2.30258509299
  required_reservoir_susceptibility=0.000530743192583
  high_activity_offset=0.00122208136345
  high_activity_pressure_shift=-0.00122208136345
  changes_length_chemical_potentials=False
  can_close_cloud_shadow_pressure_target=True
  susceptibility_sign=positive_offset_increases_with_activity
activity_window=1->100 salt_mM
  model_form=omega_cloud = chi_res log(a/a0)
  log_activity_ratio=4.60517018599
  required_reservoir_susceptibility=0.000265371596292
  high_activity_offset=0.00122208136345
  high_activity_pressure_shift=-0.00122208136345
  changes_length_chemical_potentials=False
  can_close_cloud_shadow_pressure_target=True
  susceptibility_sign=positive_offset_increases_with_activity
activity_window=1->1000 salt_mM
  model_form=omega_cloud = chi_res log(a/a0)
  log_activity_ratio=6.90775527898
  required_reservoir_susceptibility=0.000176914397528
  high_activity_offset=0.00122208136345
  high_activity_pressure_shift=-0.00122208136345
  changes_length_chemical_potentials=False
  can_close_cloud_shadow_pressure_target=True
  susceptibility_sign=positive_offset_increases_with_activity
```

## Interpretation

For a `1 -> 100 mM` salt-activity window, the required susceptibility is

```text
chi_res = 2.65371596292e-4.
```

This is a deliberately minimal mechanism target.  It does not claim that salt
activity alone is the microscopic source.  It says that any solvent, counterion,
or crowding reservoir explanation must produce a positive nematic-cloud
grand-potential response with susceptibility of order `1e-4...5e-4` over one to
three activity decades, while keeping the leading length-resolved chemical-
potential perturbation negligible.

That makes the next derivation concrete: start from a solvent/counterion/
crowding reservoir free energy, integrate out the reservoir variable, and check
whether the resulting phase-dependent grand-potential term has the sign and
susceptibility above.
