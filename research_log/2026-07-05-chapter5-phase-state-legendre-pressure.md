# Chapter 5 Phase-State Legendre Pressure

## Question

The phase-resolved thermodynamic closure requires the coexistence pressure to
come from the same free energy as the length-resolved chemical potentials:

```text
beta Pi = sum_l rho_l beta mu_l - beta f.
```

The previous coexistence scaffold stored

```text
Pi = rho_a
```

directly. That is correct for ideal aggregate mixing, but it hides the
thermodynamic source and makes pressure-only patches too easy to add.

## Code Change

`chapter5_coexistence_phase_state()` now constructs the current reduced
phase-state free-energy density:

```text
beta f =
  sum_l rho_l [
      log rho_l - 1
    + beta J
    - internal_log_factor_l
  ].
```

The current reduced chemical potential is still

```text
beta mu_l =
    log rho_l
  + beta J
  - internal_log_factor_l.
```

The osmotic pressure is now computed as

```text
beta Pi =
  sum_l rho_l beta mu_l - beta f.
```

For this reduced fixed-internal-factor model, the result still simplifies to

```text
beta Pi = sum_l rho_l = rho_a.
```

So the numerical value is unchanged, but the phase state now exposes:

```text
aggregate_count_densities
free_energy_density
pressure_from_free_energy
osmotic_pressure
```

## Verification

```bash
python3 -W error::RuntimeWarning -m pytest \
  tests/test_chapter5_residual.py -k phase_state_pressure_is_derived
```

Result:

```text
1 passed, 20 deselected
```

## Boundary

This does not solve the binodal and does not remove the equal-density
phase-fraction degeneracy. It only replaces an implicit ideal-pressure shortcut
with the correct thermodynamic identity.

The next implementation step is to replace the fixed `internal_log_factor_l`
surrogate with explicit phase-resolved free-energy terms:

```text
F_excluded[B_lm, G(phi)]
F_meanfield[S_l]
F_solvent/counterion
```

and to derive both `mu_l` and `Pi` from each term.
