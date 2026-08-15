# Chapter 5 Parsons-Lee Density/Fraction Scan

## Question

The phase-state free-energy interface now contains a finite-density
Parsons-Lee `B_lm` term:

```text
f_PL = (d / 2) G(phi) rho^T B rho.
```

The next question is whether this term can replace the artificial
`nematic_linear_shift` in the low-order I-N coexistence residual.

## Scan

The scan keeps the same above-critical Chapter 5 branch point and evaluates the
low-order density/fraction residual with

```text
nematic_linear_shift = 0
rho_I = rho_N = 2
nematic_fraction = 0.5
```

over:

```text
d in {0, 0.01, 0.05, 0.1, 0.25}
packing_length_scale in {0, 0.005, 0.01, 0.02, 0.04}
```

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter5_parsons_lee_density_fraction_residual.py
```

## Result

The best point in this positive-coefficient grid is the null Parsons-Lee point:

```text
coefficient=0
packing_length_scale=0
max_abs_residual=0.000661668225711
```

At the representative positive setting used in the previous diagnostic:

```text
coefficient=0.25
packing_length_scale=0.02
```

the residuals are:

```text
pressure_residual =  1.59613219353e-06
constant_residual =  0.0176045733875
linear_residual   = -0.0115788727211
max_abs_residual  =  0.0176045733875
```

So the Parsons-Lee term nearly cancels pressure mismatch at this equal-density
point but strongly worsens the projected chemical-potential residual.

## Interpretation

This is a negative result for the current branch and sign convention:

```text
positive Parsons-Lee finite-density excluded volume does not replace the
missing nematic linear shift.
```

That is physically plausible. Excluded-volume alignment favors long nematic
aggregates through the length-resolved `B_lm` derivative, while the low-order
coexistence residual currently needs an opposite positive nematic length
penalty.

## Boundary

This does not rule out Parsons-Lee corrections in the final model. It only says
that the finite-density Onsager/Parsons-Lee term alone is not the missing
coexistence closure mechanism for this branch point.

The next candidate terms should be sign-controlled solvent/counterion/crowding
or phase-dependent effective stacking terms, while retaining the Parsons-Lee
`B_lm` term as part of the baseline free energy.
