# Salt-Log Reservoir Map for the One-Latent Cloud Branch

## Question

The finite screening-coordinate map gave a response target but still used an
abstract coordinate `u`. The thesis explicitly asks how solvent concentration
or salt affects phase-transition conditions and nematic length distributions.

This diagnostic replaces `u` with a direct ionic-strength coordinate and asks:

```text
If the four-point cloud branch spans I = 1...100 mM, what log-salt response is
needed to reproduce the effective reservoir coordinate z?
```

## Map

Use the minimal logarithmic salt response:

```text
z_eff(I) = z0 + chi_I ln(I / 1 mM)
```

This is not yet a Debye-Huckel or counterion-release derivation. It is a
calibration target for such a derivation.

## Result

```text
unbounded_branch_converged = True
unbounded_branch_max_abs_residual = 3.80e-11
ionic_strength_min_mM = 1
ionic_strength_max_mM = 100
ionic_strength_span_ratio = 100
effective_latent_min = -0.00385306
effective_latent_max = 1.01312765
log_ionic_strength_intercept = -0.00385306
log_ionic_strength_susceptibility = 0.22083455
max_reconstruction_error = 5.55e-17
```

```text
d_rho          I_mM        required z    reconstructed z
4.56936668591  1.000000    -0.00385306   -0.00385306
4.95014724307  2.150367     0.16522639    0.16522639
5.33092780022  9.401943     0.49101872    0.49101872
5.71170835738  100.000000   1.01312765    1.01312765
```

## Interpretation

On this scale, the cloud branch requires:

```text
dz_eff / d ln I = 0.2208
```

The branch is highly nonlinear in salt concentration even though the effective
reservoir coordinate is linear in `ln I`: the two interior cloud points map to
about `2.15 mM` and `9.40 mM`.

This creates a concrete target for the Chapter 5 solvent/salt problem:

```text
microscopic screening/counterion/crowding theory
  -> effective Delta J_eff,N(I)
  -> omega_N(I)
  -> dz_eff / d ln I ~= 0.22 over 1...100 mM
```

## Boundary

This is still a calibrated response model, not a microscopic derivation. The
next theoretical step is to derive whether Debye screening, counterion release,
or crowding free volume gives the required sign and magnitude for
`dz_eff / d ln I`, and then insert that expression into the one-latent
cloud/shadow root instead of fitting `z` directly.
