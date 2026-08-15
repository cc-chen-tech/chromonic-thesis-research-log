# Chapter 5 Explicit-Density Phase State

## Question

The parent-binodal residual requires phase states with independently variable
length distributions:

```text
rho_l^I
rho_l^N
```

The older `chapter5_coexistence_phase_state(...)` interface only scaled the
single-phase length probabilities by one aggregate density. That was enough
for branch diagnostics, but not for a true length-fractionation solve.

## Implementation

Added:

```text
chapter5_coexistence_phase_state_from_densities(...)
```

The new constructor accepts explicit length-resolved aggregate densities and
uses the existing `F -> mu_l, Pi` phase-state ledger by converting

```text
aggregate_density = sum_l rho_l
length_probabilities_l = rho_l / aggregate_density
mean_length = sum_l l rho_l / aggregate_density
```

This preserves the old thermodynamic bookkeeping while removing the fixed
single-phase length-distribution constraint.

## Test

The focused test checks two conditions:

1. If `rho_l = rho_a p_l`, the new constructor matches the old aggregate-density
   constructor, including free energy, chemical potentials, and pressure.
2. If one biases the length densities directly, the phase state's
   `aggregate_count_densities`, aggregate density, molecule density, and length
   probabilities follow the explicit input.

## Boundary

This still does not solve the binodal. It supplies the missing state
parameterization needed by a later solver over

```text
rho_l^I, rho_l^N, v, nematic modal variables, solvent/counterion state
```

with the parent-binodal residual as the target.
