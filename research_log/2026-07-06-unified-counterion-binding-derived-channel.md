# Unified Counterion Binding-Derived Channel

## Question

The previous unified counterion diagnostic inserted the molecular coefficient
`k_c` directly.  The next theory step is to derive that coefficient from the
explicit two-channel counterion binding ledger:

```text
k_c =
    k_release
  + k_Langmuir
  + k_occupancy_bonus
  + k_extra_order_bonus.
```

This note checks that the derived `k_c` can be passed into the unified
`F -> mu_l, Pi` interface without changing its thermodynamic assignment.

## Command

```bash
PYTHONPATH=src python3 scripts/check_unified_counterion_binding_derived_channel.py
```

## Output

```text
unified_counterion_binding_derived_channel
source_model=chapter6_two_channel_counterion_binding
release_entropy_coefficient=-0.0921303655465
langmuir_site_free_energy_difference=0.0264981570198
occupancy_order_bonus_coefficient=-0.00108198204793
extra_order_bonus_coefficient=-0.0254161749719
derived_molecular_coefficient=-0.0921303655465
target_molecular_coefficient=-0.0921303655465
coefficient_residual=0
counterion_pressure=1.38777878078e-17
corrected_osmotic_pressure=0.909103934727
baseline_osmotic_pressure=0.909103934727
binding_law_is_pressure_neutral=True

length  counterion_mu       corrected_mu
1       -0.0921303655465    1.51830467404
2       -0.184260731093     1.00002310245
4       -0.368521462186     0.222742557189
```

## Interpretation

The unified molecular channel no longer needs to treat `k_c` as a free inserted
number for this representative salt window.  It is exactly reconstructed from
the two-channel binding ledger:

```text
-0.0921303655
+0.0264981570
-0.00108198205
-0.0254161750
= -0.0921303655.
```

The positive Langmuir binding cost partially cancels the release entropy, and
the occupancy plus extra order/electrostatic bonuses restore the required
negative molecular coefficient.

## Thermodynamic Check

Passing the derived coefficient into the unified free-energy ledger gives

```text
f_c = k_c rho_m,
mu_l,c = k_c l,
Pi_c = 0.
```

The pressure remains zero to numerical precision, and the total osmotic
pressure is unchanged.  This means the two-channel binding law has the correct
thermodynamic form for the negative molecular/effective-stacking channel.

## Consequence

The remaining microscopic problem is sharper than before:

- the occupancy channel must explain the small release fraction;
- the Langmuir term supplies a positive cost;
- a distinct order/electrostatic/packing bonus must supply the remaining
  negative free energy;
- any separate solvent or reservoir pressure must be added as a separate
  `omega_reservoir`, not hidden inside this molecular channel.
