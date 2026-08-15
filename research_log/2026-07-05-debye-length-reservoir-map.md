# Debye-Length Reservoir Map for the One-Latent Cloud Branch

## Question

The salt-log map translated the one-latent cloud branch into an ionic-strength
response:

```text
dz_eff / d ln I ~= 0.2208
```

For electrostatic screening, a more physical coordinate is the Debye length.
Using the room-temperature aqueous estimate:

```text
lambda_D[nm] ~= 0.304 / sqrt(I[M])
```

this diagnostic asks what response in `ln(lambda_D)` reproduces the same cloud
branch.

## Map

Use:

```text
z_eff(lambda_D) = a + b ln(lambda_D / 1 nm)
```

with the same cloud branch and the same salt window:

```text
I = 1...100 mM
```

## Result

```text
unbounded_branch_converged = True
unbounded_branch_max_abs_residual = 3.80e-11
ionic_strength_min_mM = 1
ionic_strength_max_mM = 100
debye_prefactor_nm_sqrt_M = 0.304
debye_length_min_nm = 0.9613
debye_length_max_nm = 9.6133
effective_latent_min = -0.00385306
effective_latent_max = 1.01312765
log_debye_length_intercept = 0.99571042
log_debye_length_susceptibility = -0.44166911
max_reconstruction_error = 3.61e-16
```

```text
d_rho          I_mM        lambda_D_nm  required z
4.56936668591  1.000000    9.613324     -0.00385306
4.95014724307  2.150367    6.555673      0.16522639
5.33092780022  9.401943    3.135197      0.49101872
5.71170835738  100.000000  0.961332      1.01312765
```

## Interpretation

The cloud branch requires:

```text
dz_eff / d ln(lambda_D) ~= -0.442
```

This has the expected sign for stronger screening:

```text
I increases -> lambda_D decreases -> z_eff increases
```

The result converts the solvent/salt target into a length-scale target: over
the scanned branch, the effective reservoir coordinate changes by about one
unit as Debye length decreases from about `9.6 nm` to about `1.0 nm`.

## Boundary

This is still an effective map, not a microscopic electrostatic free energy.
The next theoretical step is to derive whether the Chapter 5 effective stacking
shift and osmotic offset can be expressed in terms of a screened electrostatic
length or counterion-release term whose logarithmic Debye-length sensitivity is
near `-0.44`.
