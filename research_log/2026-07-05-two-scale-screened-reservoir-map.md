# Two-Scale Screened Reservoir Map for the One-Latent Cloud Branch

## Question

The single screened-exponential map captured the main salt/screening trend but
left middle-point residuals near `1.8e-2` in the effective reservoir coordinate.

This diagnostic asks whether two screened channels can resolve that curvature:

```text
z_eff(lambda_D) =
    c0
  + c1 exp(-a1 / lambda_D)
  + c2 exp(-a2 / lambda_D)
```

To avoid a purely sub-molecular fitting artifact, the search constrains:

```text
a1, a2 >= 0.5 nm
```

## Result

```text
single_max_reconstruction_error = 1.8266e-2
two_scale_max_reconstruction_error = 1.0220e-7
two_scale_rmse_reconstruction_error = 6.5365e-8
short_decay_length_nm = 1.3737
long_decay_length_nm = 10.7241
offset = 1.30687
short_amplitude = -1.22611
long_amplitude = -0.75631
```

```text
d_rho          I_mM        lambda_D_nm  short basis  long basis   required z   reconstructed z  error
4.56936668591  1.000000    9.613324     0.866845     0.327735    -0.00385306  -0.00385300      5.48e-8
4.95014724307  2.150367    6.555673     0.810955     0.194786     0.16522639   0.16522628      1.02e-7
5.33092780022  9.401943    3.135197     0.645227     0.032694     0.49101872   0.49101878      5.92e-8
5.71170835738  100.000000  0.961332     0.239560     1.43e-5      1.01312765   1.01312764      1.18e-8
```

## Interpretation

With two screened channels, the effective reservoir coordinate is reconstructed
to `1e-7` scale over the tested cloud branch. This is more than a numerical
improvement over the single-channel fit: it gives two candidate physical
length scales:

```text
short channel: a1 ~= 1.4 nm
long channel:  a2 ~= 10.7 nm
```

Those scales suggest a concrete mechanism split. For example, a short-range
screened/contact-like contribution could couple to local stacking or effective
diameter, while a long-range channel could represent diffuse counterion or
osmotic/crowding response.

## Boundary

This is still a fitted two-channel response, not a microscopic derivation. The
next step is to assign the two channels to explicit free-energy terms and check
whether their derivatives reproduce both:

```text
k_N(z_eff) = beta Delta J_eff,N
omega_N(z_eff)
```

inside the one-latent cloud/shadow root without fitting each branch point.
