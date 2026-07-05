# Chapter 5 Low-Order Coexistence Root

## Question

The previous coexistence scaffold exposed a length-resolved chemical-potential
mismatch. At the first above-critical branch point, that mismatch was almost
exactly affine in aggregate length:

```text
delta mu_l ~= c_0 + c_1 l
```

This note closes the first low-order I-N residual by allowing one explicit
linear length-shift control on the nematic aggregate chemical potential.

## Variables and Targets

The root helper uses:

```text
aggregate density shared by both phases
nematic phase fraction
nematic linear length shift
```

and closes these low-order targets:

```text
pressure_N - pressure_I = 0
global molecule conservation = 0
constant projection of delta mu_l = 0
linear projection of delta mu_l = 0
```

The linear shift is intentionally explicit. It should be read as a placeholder
for a later physical mechanism such as a solvent/counterion/crowding correction,
or a shared lambda-like term. It is not yet a calibrated physical parameter.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_low_order_coexistence_root.py
```

## Current Output

For `beta = 1`, `J = 1.4`, `Lmax = 12`,
`d_rho = 1.2 d_rho_crit = 4.56936668591`, total molecule density
`2.13755890267`, and nematic fraction `0.5`:

```text
aggregate_density=1.99918929429
nematic_linear_shift=0.000661668225711
converged=True
unshifted_projection_coefficients=-1.36593476837e-12,-0.000661668225711
shifted_projection_coefficients=-1.3659376003e-12,3.62790727001e-19
pressure_residual=0
global_molecule_residual=4.4408920985e-16
phase_fraction_residual=0
max_chemical_potential_residual=1.37052348637e-12
```

## Interpretation

This is the first finite low-order I-N coexistence closure target. It does not
yet prove a physical binodal, because the required linear length shift is an
external control. What it does prove is more limited and useful:

```text
the residual scaffold can be reduced to a small root problem
the pressure and conservation equations are explicit
the chemical-potential mismatch is controllable in low moments
the missing physics has a measurable linear-in-length scale
```

## Next Step

Replace the placeholder linear shift with an interpretable model term. Candidate
routes:

```text
solvent/counterion/crowding length-dependent free-energy correction
Maier-Saupe mean-field attraction term
finite-density Parsons-Lee correction coupled to branch diagnostics
```

The next test should not merely fit the linear coefficient; it should ask
whether a physical term can supply the required shift without destroying the
branch length distribution.
