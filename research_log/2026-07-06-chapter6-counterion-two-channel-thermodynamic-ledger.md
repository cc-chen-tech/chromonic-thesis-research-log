# Chapter 6 Counterion Two-Channel Thermodynamic Ledger

Date: 2026-07-06

## Question

The two-channel counterion model closed the Chapter 6 molecular coefficient
target, but only at the coefficient-ledger level.  To move it toward the real
`F -> mu_l, Pi` interface, the same terms must be written as free-energy
density contributions with length-resolved chemical potentials and pressure.

## Thermodynamic Form

For the current coefficient-level closure, each counterion component enters as
a length-linear molecular free-energy term:

```text
f_c = k_c sum_l rho_l l.
```

Therefore

```text
mu_l,c = d f_c / d rho_l = k_c l
Pi_c = sum_l rho_l mu_l,c - f_c = 0.
```

This matches the existing Chapter 6 molecular-excess convention: it shifts
length-resolved chemical potentials but does not directly create pressure.

## Numerical Check

For the representative `1 mM -> 100 mM` salt window, using

```text
lengths = [1, 2, 4]
densities = [0.45, 0.25, 0.1]
molecular_length_density = 1.35
```

the two-channel thermodynamic ledger gives:

```text
release_entropy_free_energy_density=-0.124375993488
langmuir_site_free_energy_density=0.0357725119767
occupancy_order_bonus_free_energy_density=-0.00146067576471
extra_order_bonus_free_energy_density=-0.034311836212
total_counterion_free_energy_density=-0.124375993488
```

and

```text
total_counterion_chemical_potentials=[-0.09213037, -0.18426073, -0.36852146]
total_counterion_pressure=1.39e-17
```

The pressure is zero to numerical precision, as expected for a term homogeneous
of degree one in the aggregate densities.

## Interpretation

This moves the counterion mechanism one step closer to a phase calculation:

- It now has explicit `f`, `mu_l`, and `Pi` entries.
- It preserves the intended `omega_N` pressure budget because the two-channel
  counterion term is length-linear and pressure-neutral.
- It can be compared directly against the existing `molecular_excess_coefficient`
  hook in Chapter 6.

The remaining step before using it in a cloud/shadow root is to decide whether
the extra order/electrostatic bonus should remain pressure-neutral or should
come from a reservoir variable with its own grand-potential term.  If the latter
is used, the model must add a matching osmotic pressure contribution rather than
silently reusing this pressure-neutral ledger.
