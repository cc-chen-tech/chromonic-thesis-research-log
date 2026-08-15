# Screening Reservoir Map for the One-Latent Cloud Branch

## Question

The unbounded one-latent cloud branch showed that the four tested cloud/shadow
points close if the fitted reservoir coordinate is allowed to extend slightly
outside the original calibration interval:

```text
required z range: -0.00385 ... 1.01313
```

This diagnostic asks how large a finite physical reservoir response would need
to be to cover that effective range. The goal is not to claim a final
salt/counterion/crowding law, but to turn the endpoint continuation requirement
into a concrete target for such a law.

## Map

Use a finite physical coordinate `u` and a logit-response effective reservoir
coordinate:

```text
z_eff(u) = z0 + chi log(u / (1 - u))
```

The fit pins:

```text
u = 0.05 -> min required z
u = 0.95 -> max required z
```

This can be read as a generic screening/crowding response coordinate where the
physical state remains finite but the effective reservoir coordinate has a
slightly wider calibrated range.

## Result

```text
unbounded_branch_converged = True
unbounded_branch_max_abs_residual = 3.80e-11
physical_coordinate_min = 0.05
physical_coordinate_max = 0.95
effective_latent_min = -0.00385306
effective_latent_max = 1.01312765
lower_latent_extension = 0.00385306
upper_latent_extension = 0.01312765
logit_intercept = 0.50463730
logit_susceptibility = 0.17269516
max_reconstruction_error = 2.22e-16
```

```text
d_rho          u             required z    reconstructed z
4.56936668591  0.05000000    -0.00385306   -0.00385306
4.95014724307  0.12288642     0.16522639    0.16522639
5.33092780022  0.48029545     0.49101872    0.49101872
5.71170835738  0.95000000     1.01312765    1.01312765
```

## Interpretation

The current cloud branch does not require a large or singular reservoir
extension. A bounded physical coordinate covering `u = 0.05 ... 0.95` only needs
a logit susceptibility of about `0.173` in the effective reservoir coordinate.

This is a useful design target:

```text
physical reservoir model -> z_eff(u) -> k_N(z_eff), omega_N(z_eff)
```

A candidate solvent/salt/counterion/crowding model should be judged by whether
it can produce this response scale while preserving the already closed
cloud/shadow residuals.

## Boundary

This is still a phenomenological map. It does not derive `u` from ionic
strength, Debye length, counterion release, or crowding free volume. The next
theory step is to replace `u` with one of those physical variables and derive
whether the implied `chi ~= 0.173` is reasonable.
