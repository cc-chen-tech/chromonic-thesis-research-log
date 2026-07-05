# Chapter 5 Nematic Length-Penalty Correction

## Question

The previous low-order I-N coexistence root closed the constant and linear
length-moment chemical-potential residuals by using an explicit raw linear
shift:

```text
delta mu_l^N = k l
```

This note replaces the unnamed shift interface with a named correction object:

```text
nematic_length_penalty:
    Delta mu_l^N = k l
```

The correction is a minimal surrogate for a length-proportional nematic excess
chemical-potential penalty. It can be read as the target scale that a later
solvent, counterion, crowding, finite-density, or coupled mean-field term must
explain. It is not yet a calibrated microscopic mechanism and it is not a
physical binodal by itself.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_nematic_length_penalty.py
```

## Current Output

For `beta = 1`, `J = 1.4`, `Lmax = 12`,
`d_rho = 1.2 d_rho_crit = 4.56936668591`, total molecule density
`2.13755890267`, and nematic fraction `0.5`:

```text
chapter5_nematic_length_penalty
beta=1.0
stacking_energy=1.4
lmax=12
critical_d_rho=3.80780557159
d_rho=4.56936668591
total_molecule_density=2.13755890267
nematic_fraction=0.5
aggregate_density=1.99918929429
correction_kind=nematic_length_penalty
correction_strength=0.000661668225711
max_chemical_potential_shift=0.00794001870853
converged=True
shifted_projection_coefficients=-1.3659376003e-12,3.62790727001e-19
pressure_residual=0
global_molecule_residual=4.4408920985e-16
phase_fraction_residual=0
max_chemical_potential_residual=1.37052348637e-12
```

## Interpretation

The named correction shows that the missing low-order physics has a small but
measurable length-proportional scale:

```text
k = 6.61668225711e-4
max_l Delta mu_l^N = 7.94001870853e-3
```

After this correction is applied, the two projected chemical-potential
residuals are closed to numerical tolerance while pressure and global molecule
conservation remain closed.

The important boundary is that the correction is still a surrogate. It says
what a physical term must approximately supply; it does not prove that any
particular microscopic effect supplies it.

## Next Step

Replace the surrogate by explicit model families and compare their induced
length dependence against the required scale:

```text
screened electrostatic or counterion term
solvent/crowding length penalty
finite-density excluded-volume correction
Maier-Saupe-like attraction coupled to length moments
```

The acceptance test should ask whether the physical term closes the same
low-order residual without forcing an unphysical aggregate-length distribution.
