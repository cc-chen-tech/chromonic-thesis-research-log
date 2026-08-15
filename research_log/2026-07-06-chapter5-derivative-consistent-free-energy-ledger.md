# Chapter 5 Derivative-Consistent Free-Energy Ledger

## Purpose

The Chapter 5 common-tangent closure needs every physical mechanism to enter
through one phase free-energy density and then produce both

```text
mu_l = partial f / partial rho_l
Pi = sum_l rho_l mu_l - f.
```

This note records a small but important step toward that requirement: the
phase-state object now exposes an explicit derivative ledger for each
non-ideal term instead of only returning the final summed chemical potentials
and pressure.

## Implemented Ledger

`Chapter5CoexistencePhaseState` now carries

```text
derivative_contributions:
  name
  free_energy_density
  chemical_potential_shifts[l]
  pressure_shift
```

The pressure shift for each contribution is not independently assigned. It is
computed by the Legendre transform

```text
Delta Pi_term =
  sum_l rho_l Delta mu_l,term - Delta f_term.
```

The current ledger records:

```text
orientation_excess
kernel_excess
length_resolved_kernel_excess
parsons_lee_excluded_volume
unified_excluded_volume_and_meanfield
aggregate_excess
molecular_excess
osmotic_offset
```

This makes the previous diagnostic hooks auditable. For example:

- a linear molecular-excess term shifts `mu_l` by a length-proportional amount
  but is pressure neutral;
- a quadratic molecular-excess term shifts both `mu_l` and `Pi`;
- an osmotic offset shifts pressure through the free-energy Legendre transform
  while leaving `mu_l` unchanged;
- Parsons-Lee and length-resolved kernel terms have length-dependent
  derivative vectors, not just scalar pressure changes.

## Verification

Added test:

```text
test_chapter5_phase_state_exposes_derivative_consistent_term_ledger
```

The test checks:

```text
sum term free energies =
  structured.free_energy_density - ideal.free_energy_density

sum term chemical-potential shifts =
  structured.aggregate_chemical_potentials
  - ideal.aggregate_chemical_potentials

sum term pressure shifts =
  structured.osmotic_pressure - ideal.osmotic_pressure

each term pressure shift =
  dot(rho_l, Delta mu_l,term) - Delta f_term
```

Targeted verification:

```text
PYTHONPATH=src pytest -q \
  tests/test_chapter5_residual.py::test_chapter5_phase_state_exposes_derivative_consistent_term_ledger

1 passed
```

## Two-Phase Contribution Table

The ledger is now also available at the I-N residual level:

```text
chapter5_in_coexistence_derivative_contribution_table(
  isotropic,
  nematic,
)
```

For each matching term name in the two phase states, it reports:

```text
Delta f_term = f_term^N - f_term^I
Delta mu_l,term = mu_l,term^N - mu_l,term^I
Delta Pi_term = Pi_term^N - Pi_term^I
max_l |Delta mu_l,term|
```

This makes a future common-tangent diagnostic table straightforward:

```text
total Delta mu_l =
  sum_terms Delta mu_l,term

total Delta Pi =
  sum_terms Delta Pi_term

total Delta f =
  sum_terms Delta f_term.
```

Added test:

```text
test_chapter5_in_residual_splits_derivative_contributions_by_term
```

The test checks that the two-phase term table sums exactly to the difference
between the nematic and isotropic phase states when the two states share the
same base single-phase diagnostic but differ in nonideal free-energy terms.

## Boundary Cloud/Shadow Decomposition

The nontrivial parent-binodal/modal attempt currently collapses to a nematic
cloud boundary. The cloud/shadow residual produced by

```text
evaluate_chapter5_cloud_shadow_residual_from_boundary_root(...)
```

now carries its own `derivative_contributions` table. Unlike the phase-state
nonideal ledger, this boundary table also includes

```text
base_stack_mix_orient
```

because the observed cloud/shadow residual can contain a base contribution from
the ideal aggregate entropy, stacking term, and already-minimized orientational
structure even when all optional nonideal control terms are zero.

Added test:

```text
test_chapter5_cloud_shadow_boundary_residual_splits_terms
```

The test uses the existing nontrivial boundary-collapse attempt and verifies:

```text
sum_terms Delta mu_l,term =
  cloud mu_l - shadow mu_l

sum_terms Delta Pi_term =
  Pi_cloud - Pi_shadow
```

This is the first direct term-by-term decomposition of the current
boundary-collapse cloud/shadow residual. It separates what the base Chapter 5
model already contributes from what any future solvent, counterion, crowding,
Parsons-Lee, or mean-field control term contributes.

## Physical Response Summary

The cloud/shadow residual now has a compact response summary:

```text
diagnose_chapter5_cloud_shadow_physical_response_summary(residual)
```

For the current nontrivial boundary-collapse case, the summary identifies:

```text
dominant pressure term:
  base_stack_mix_orient

dominant chemical-potential term:
  base_stack_mix_orient

optional-control contribution:
  zero in the unmodified boundary attempt

required cloud response:
  positive cloud osmotic offset
```

The next physical target is therefore sharper than "add solvent/counterion":

```text
derive_positive_cloud_osmotic_offset_without_length_mu_distortion
```

This means a viable solvent, counterion, crowding, or reservoir term must
primarily shift the nematic-cloud grand-potential/pressure channel while not
spoiling the already small length-resolved chemical-potential residual.

## Unified Reservoir Mechanism Bridge

The response summary is now connected to the unified free-energy mechanism
ledger by

```text
diagnose_chapter5_cloud_shadow_unified_reservoir_mechanism(...)
```

This does three checks in one object:

```text
1. Read the Chapter 5 cloud/shadow residual and compute the required
   positive cloud osmotic offset.

2. Score that target with the unified cloud-shadow mechanism ledger, where
   the accepted pressure-only channel is a reservoir grand-potential offset.

3. Solve the order-coupled Langmuir reservoir model and replay it on the
   actual Chapter 5 residual.
```

For the current boundary-collapse target, the mechanism closes the pressure
residual while preserving the length-resolved chemical-potential residual
vector.  This matters theoretically because it keeps the Chapter 5 common
tangent structure intact: the new term acts as a cloud free-energy/grand
potential contribution, not as an arbitrary length-dependent `mu_l` patch.

The next derivation target is therefore

```text
derive_small_positive_order_coupled_reservoir_binding
```

rather than another numerical correction scan.

## Why This Matters for the Thesis Problem

The thesis Section 5.5 formulas for `n_iso,l` and `n_nem,l` are stationary
population formulas, but a physical binodal needs a length-resolved
common-tangent root:

```text
mu_l^I = mu_l^N
Pi_I = Pi_N
rho_l^0 = (1-v) rho_l^I + v rho_l^N
nematic ODF stationarity = 0.
```

The new derivative ledger is the local thermodynamic audit required before
solving that root. It prevents pressure-only and chemical-potential-only
diagnostic patches from being mistaken for a physical theory unless their
free-energy origin is explicit.

## Next Step

Use this ledger to rewrite the next common-tangent diagnostic table in terms of
physical contribution rows:

```text
term
Delta f_I, Delta f_N
Delta mu_l^I - Delta mu_l^N
Delta Pi_I - Delta Pi_N
residual component reduced by the term
```

That table should identify which physical free-energy term can plausibly close
the current length-resolved binodal residual without pushing the solution to a
phase-fraction boundary.
