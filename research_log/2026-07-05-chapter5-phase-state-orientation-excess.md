# Chapter 5 Phase-State Orientation Excess

## Question

The previous low-order density/fraction residual used an
orientation-structured term

```text
f_ex = a S^2 rho_a^2
```

directly inside the residual vector. That showed how to break the equal-density
phase-fraction degeneracy, but it still lived at the residual layer.

This note moves that same term into the phase-state free-energy interface.

## Free-Energy Term

For each phase,

```text
beta f_orient-ex =
  a S_alpha^2 rho_a,alpha^2,
```

where `S_alpha` is currently the branch diagnostic's `P_2` amplitude and
`rho_a,alpha` is the aggregate density.

The free-energy derivatives are

```text
beta mu_orient-ex,l =
  partial beta f_orient-ex / partial rho_l
  = 2 a S_alpha^2 rho_a,alpha
```

under the current envelope-style approximation where `S_alpha` is held fixed
when differentiating with respect to `rho_l`.

The pressure contribution is

```text
beta Pi_orient-ex =
  rho_a beta mu_orient-ex - beta f_orient-ex
  = a S_alpha^2 rho_a,alpha^2.
```

## Code Change

`chapter5_coexistence_phase_state()` now accepts:

```text
orientation_excess_quadratic_coefficient
```

and exposes:

```text
orientation_excess_quadratic_coefficient
orientation_excess_free_energy_density
```

The low-order density/fraction residual now routes the orientation-structured
term through the phase states instead of adding its pressure and chemical
potential shifts manually.

## Verification

```bash
python3 -W error::RuntimeWarning -m pytest \
  tests/test_chapter5_residual.py \
  -k 'phase_state_orientation_excess or orientation_structured_excess or matching_excess_chemical_potential or low_order_density_fraction_residual'
```

Result:

```text
5 passed, 17 deselected
```

## Boundary

This is still not the full Onsager/Parsons-Lee excluded-volume term. It is a
controlled phase-structured scaffold that proves the coexistence phase state can
carry a non-ideal term from free energy to chemical potentials and pressure.

The next physical implementation should replace the scalar `S^2` diagnostic by
the explicit orientation kernel:

```text
A_alpha =
  sum_l,m rho_l rho_m B_lm[f]

beta f_excl =
  (d / 2) G(phi) A_alpha.
```

Only that next step can be interpreted as the true Chapter 5 Onsager/Parsons-Lee
coexistence pressure and chemical-potential contribution.
