# Chapter 5 Phase-Dependent Molecular Excess

## Question

The Parsons-Lee `B_lm` scan showed that positive finite-density excluded volume
does not replace the missing low-order coexistence closure. The current
residual needs a positive nematic length-proportional chemical-potential
contribution.

Instead of keeping this as a residual patch, this note rewrites it as a
phase-dependent molecular free-energy term:

```text
beta f_mol,alpha =
  k_alpha sum_l rho_l^alpha l.
```

Physically, this can represent a phase-dependent effective stacking free energy,
solvent/counterion penalty per molecule, or crowding cost per molecule.

## Derivatives

The length-resolved chemical potential is

```text
beta mu_mol,l^alpha =
  k_alpha l.
```

The pressure contribution is zero:

```text
beta Pi_mol =
  sum_l rho_l k_alpha l - k_alpha sum_l rho_l l
  = 0.
```

This is exactly the structure needed to adjust length fractionation without
changing pressure equality directly.

## Code Change

`chapter5_coexistence_phase_state()` now accepts:

```text
molecular_excess_coefficient
```

and exposes:

```text
molecular_excess_coefficient
molecular_excess_free_energy_density
```

`evaluate_chapter5_low_order_density_fraction_residual()` accepts separate
phase coefficients:

```text
isotropic_molecular_excess_coefficient
nematic_molecular_excess_coefficient
```

so phase-dependent effective stacking/solvent penalties are handled by the same
`F -> mu, Pi` interface as the Onsager and Parsons-Lee terms.

## Verification

```bash
python3 -W error::RuntimeWarning -m pytest \
  tests/test_chapter5_residual.py \
  -k 'molecular_excess_penalty_is_linear or low_order_density_fraction_residual_closes_with_nematic_molecular_excess'
```

Result:

```text
2 passed, 30 deselected
```

## Interpretation

At the tested equal-density branch point, choosing

```text
k_N = 0.000661668225711
k_I = 0
```

reproduces the old `nematic_linear_shift` closure, but now as a
free-energy-derived phase term. In this reduced branch, the length-resolved
chemical-potential residual is affine in `l`, so the same term closes the full
length grid to numerical tolerance, not only its constant and linear projection.

This does not prove the physical origin of `k_N`; it identifies the required
sign and functional form for solvent, counterion, crowding, or phase-dependent
stacking calibration.

## Boundary

This is a phase-state closure mechanism, not a full binodal. It must still be
calibrated or derived from a physical solvent/counterion/crowding model and
then embedded in a density/fraction solve that selects aggregate density and
phase fraction rather than inheriting the equal-density scaffold.
