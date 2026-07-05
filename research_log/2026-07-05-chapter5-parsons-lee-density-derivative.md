# Chapter 5 Parsons-Lee Density-Derivative Chemical Potential

## Question

The scaled-branch check showed that multiplying the Chapter 5 Onsager closure by
`G(phi)` changes the branch only weakly at the fitted packing fraction. The next
missing term in a modified Parsons-Lee free energy is the density derivative:

```text
F_excluded = G(phi) F_Onsager

mu_l receives:
    G(phi) dF_Onsager / dn_l
    + F_Onsager G'(phi) dphi / dn_l
```

This note implements and evaluates the second term as a first scaffold.

## Scaffold

Use the current reduced packing model

```text
phi = packing_length_scale * sum_l n_l l
dphi / dn_l = packing_length_scale * l
```

so the extra length-resolved chemical-potential shift is

```text
Delta mu_l^(G') =
    F_Onsager * G'(phi) * packing_length_scale * l
```

This isolates the density-derivative sign and scale. It is still not the full
binodal because `phi`, phase density, and the ODF/free-energy normalization must
eventually be calibrated physically.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_parsons_lee_density_derivative.py
```

## Current Output

```text
chapter5_parsons_lee_density_derivative
beta=1.0
stacking_energy=1.4
lmax=12
critical_d_rho=3.80780557159
d_rho=4.56936668591
total_molecule_density=2.13755890267
packing_fraction=4.07160550822e-05
packing_length_scale=1.90479219222e-05
parsons_lee_scale_derivative=1.25012215687
onsager_free_energy_density=-4.09040219548
target_linear_shift=0.000661668225711
density_derivative_projection=4.74288422999e-19,-9.74015947514e-05
linear_shift_ratio=-0.147206093578
projection_residual=4.20128341838e-19
```

## Interpretation

The density-derivative term is exactly low-order linear in this scaffold, but
its sign is opposite to the positive nematic length penalty required by the
current coexistence residual:

```text
target k = +6.61668225711e-4
G' derivative k = -9.74015947514e-5
ratio = -0.147206093578
```

This is a useful negative result. It means the missing coexistence correction is
not explained by simply adding the standard `F_Onsager G'(phi) dphi/dn_l` term
under the current reduced sign convention and packing model.

There are three plausible interpretations to check next:

```text
the reduced free-energy sign convention must be reconciled against the thesis
phi should depend on rod volume/diameter/ODF differently from molecule density
another physical term, such as solvent/counterion/crowding or mean-field attraction,
must supply the positive length penalty
```

## Next Step

Before adding more numerical knobs, derive the Chapter 5 coexistence chemical
potential from a written unified free energy with explicit sign conventions:

```text
F = F_stack + F_mix + F_orient + G(phi) F_excluded + F_meanfield + F_solvent
```

Then identify which term can produce a positive nematic length-proportional
chemical-potential shift while preserving pressure and molecule conservation.
