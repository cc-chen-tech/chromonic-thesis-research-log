# Unified Cloud-Shadow Osmotic Mechanism Targets

## Question

The Chapter 5 boundary-root diagnostic reduced the nematic-cloud / isotropic-
shadow closure to a positive nematic-cloud osmotic offset,

```text
omega_cloud,N = 0.00122208136345.
```

This note checks which already implemented unified mechanisms can satisfy that
target without destroying the already closed length-resolved chemical potentials.

## Command

```bash
PYTHONPATH=src python3 scripts/check_unified_cloud_shadow_osmotic_mechanism_targets.py
```

## Output

```text
unified_cloud_shadow_osmotic_mechanism_targets
target_osmotic_offset_free_energy_density=0.00122208136345
required_cloud_pressure_shift=-0.00122208136345
accepted_pure_offset_mechanism=reservoir_grand_potential_offset
next_mechanism_target=derive_positive_nematic_cloud_osmotic_offset
candidate=reservoir_grand_potential_offset
  mechanism_type=pure_osmotic_offset
  pressure_shift=-0.00122208136345
  pressure_direction_matches=True
  pressure_closure_fraction=1
  changes_length_chemical_potentials=False
  can_close_target=True
  status=exact_pressure_offset
candidate=counterion_molecular_channel
  mechanism_type=length_linear_counterion_free_energy
  pressure_shift=1.38777878078e-17
  pressure_direction_matches=False
  pressure_closure_fraction=-1.13558624023e-14
  changes_length_chemical_potentials=True
  can_close_target=False
  status=pressure_neutral
candidate=salt_screened_effective_diameter
  mechanism_type=excluded_volume_screening
  pressure_shift=-0.0299960620211
  pressure_direction_matches=True
  pressure_closure_fraction=24.5450613341
  changes_length_chemical_potentials=True
  can_close_target=False
  status=pressure_active_but_mu_coupled
```

## Interpretation

The mechanism target is now sharper:

- A pure reservoir/grand-potential offset has the correct thermodynamic shape:
  it lowers nematic-cloud pressure by `0.00122208136345` without changing
  length-resolved chemical potentials.
- The existing counterion molecular channel is pressure neutral.  It can change
  length slopes, but it cannot close this particular pressure residual.
- The salt-screened effective-diameter channel has the right pressure direction
  but is not a pure offset: it also changes the length-dependent excluded-
  volume chemical potentials.  On the tested state its pressure shift is about
  `24.5x` the needed magnitude.

Therefore the next microscopic derivation should not simply reuse the existing
length-linear counterion channel or raw screened-diameter response.  It should
derive a positive nematic-cloud grand-potential/osmotic term, plausibly from
solvent activity, counterion reservoir entropy, crowding reservoir pressure, or
a constrained salt/counterion model whose leading effect is pressure-like while
its length-dependent chemical-potential part is subleading or separately
cancelled.
