# Unified Order-Coupled Langmuir Reservoir

## Question

The Langmuir reservoir diagnostic showed that the Chapter 5 nematic-cloud
pressure target can be produced by a small phase-dependent binding multiplier,

```text
K_N / K_I = 1.0015...1.0136
```

over a `1 -> 100 mM` activity window.  This note maps that multiplier onto an
order-coupled binding law.

## Model

Use the pressure-only reservoir binding law

```text
ln K_alpha = ln K0 + epsilon_res S_alpha.
```

The positive sign is deliberate.  It is the opposite sign from the existing
counterion-release molecular-channel model, because this diagnostic is targeting
a nematic-cloud grand-potential offset, not a length-linear release term.

## Command

```bash
PYTHONPATH=src python3 scripts/check_unified_order_coupled_langmuir_reservoir.py
```

## Output

```text
unified_order_coupled_langmuir_reservoir
target_osmotic_offset_free_energy_density=0.00122208136345
binding_law=ln K_alpha = ln K0 + epsilon_res S_alpha
isotropic_binding_constant=0.001
  required_nematic_binding_multiplier=1.0136007541
  order_parameter_gap=0.8
  required_order_coupling=0.0168863675075
  reconstructed_high_activity_offset=0.00122208136345
  can_close_cloud_shadow_pressure_target=True
  compatible_with_pressure_only_target=True
  required_order_coupling_sign=positive_nematic_binding_coupling
isotropic_binding_constant=0.01
  required_nematic_binding_multiplier=1.00249512567
  order_parameter_gap=0.8
  required_order_coupling=0.00311502250949
  reconstructed_high_activity_offset=0.00122208136345
  can_close_cloud_shadow_pressure_target=True
  compatible_with_pressure_only_target=True
  required_order_coupling_sign=positive_nematic_binding_coupling
isotropic_binding_constant=0.1
  required_nematic_binding_multiplier=1.00149477115
  order_parameter_gap=0.8
  required_order_coupling=0.00186706886447
  reconstructed_high_activity_offset=0.00122208136345
  can_close_cloud_shadow_pressure_target=True
  compatible_with_pressure_only_target=True
  required_order_coupling_sign=positive_nematic_binding_coupling
```

## Interpretation

For `S_N - S_I = 0.8`, the needed coupling is small:

```text
epsilon_res = 0.00187...0.01689
```

over the tested `K_I = 0.1...0.001` range.  This makes the solvent/counterion/
crowding mechanism target highly specific:

1. the pressure-only reservoir channel must couple more strongly to the nematic
   cloud than to the isotropic shadow;
2. the required order coupling is only `10^-3...10^-2`;
3. this channel should remain separate from the counterion-release molecular
   channel, whose order-coupled Langmuir law has the opposite sign and changes
   length-resolved chemical potentials.

The next microscopic step is to derive this small positive `epsilon_res` from a
solvent/counterion/crowding free energy or to show that a particular mechanism
cannot naturally supply it.
