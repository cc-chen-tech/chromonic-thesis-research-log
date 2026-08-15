# Screened-Exponential Reservoir Map for the One-Latent Cloud Branch

## Question

The Debye-length diagnostic gave the effective requirement:

```text
d z_eff / d ln(lambda_D) ~= -0.442
```

The next question is whether a simple single-scale electrostatic screening
shape can reproduce the cloud-branch reservoir coordinate:

```text
z_eff(lambda_D) = z0 + A exp(-a / lambda_D)
```

This is a minimal screened-exponential candidate. It is closer to a microscopic
screening mechanism than the log-Debye fit, but still only a one-term
phenomenology.

## Result

Best one-length fit over the four cloud points:

```text
screening_decay_length_nm = 2.9834
offset = 1.07215
amplitude = -1.45838
max_reconstruction_error = 1.83e-2
rmse_reconstruction_error = 1.36e-2
```

```text
d_rho          I_mM        lambda_D_nm  basis       required z    reconstructed z  error
4.56936668591  1.000000    9.613324     0.733199   -0.00385306    0.00286575      0.00672
4.95014724307  2.150367    6.555673     0.634395    0.16522639    0.14695999      0.01827
5.33092780022  9.401943    3.135197     0.386131    0.49101872    0.50902226      0.01800
5.71170835738  100.000000  0.961332     0.044897    1.01312765    1.00667170      0.00646
```

## Interpretation

A single screened-exponential term captures the main trend with a physically
interpretable length scale:

```text
a ~= 3.0 nm
```

This is in the same range as the interior Debye lengths on the branch:

```text
lambda_D ~= 6.6 nm and 3.1 nm
```

However, the fit is not exact. The two middle points show opposite residuals
of about `1.8e-2` in `z_eff`, while the endpoints are closer. That curvature
pattern suggests that one exponential screening term is a useful first
candidate but probably not a complete solvent/counterion mechanism.

## Boundary

The next microscopic model should test one of:

1. a second screened term;
2. a counterion-release entropy term added to screened repulsion;
3. a crowding/free-volume term coupled to the same Debye coordinate.

The current single-term result is still useful because it supplies a concrete
length scale and residual target for those extensions.
