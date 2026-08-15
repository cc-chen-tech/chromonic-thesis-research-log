# Chapter 6 Screened Scale Target

## Question

The amplitude-gap diagnostic showed that the Chapter 5 screened response has
the right sign in Chapter 6 but is too weak. This diagnostic asks a narrower
question: if the screened response shape is kept fixed, what single response
scale is needed to match the stronger Chapter 6 target fractionation?

## Method

Keep the Chapter 5 screened prediction at

```text
lambda_D = 9.61 nm
k_N = -0.00786861475766
omega_N = 0.00909856308006
```

and solve Chapter 6 roots with

```text
k_N(s) = s k_N
omega_N(s) = s omega_N
```

The diagnostic bisects `s` in `[1, 32]` until the scaled root matches the
target effective-root fractionation ratio from

```text
k_N = -0.10
omega_N = 0.03
```

## Numerical Result

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

The scale-to-target section reports

```text
response_scale=16.2890319824
scaled_k_N=-0.128172117445
scaled_omega_N=0.148206785005
target_fractionation_ratio=1.05488528828
scaled_fractionation_ratio=1.05488530266
fractionation_ratio_error=1.43861618174e-08
iterations=16
max_abs_residual=9.28146448587e-14
```

## Interpretation

The amplitude target can be phrased as a one-number falsification rule:

```text
Chapter 6 needs about a 16.29x stronger screened free-energy response
than the current Chapter 5-calibrated low-salt response, if the response
shape is kept fixed.
```

That one-scale replay reaches the desired fractionation, but it does so with
an osmotic offset much larger than the hand-selected target:

```text
scaled_omega_N = 0.1482
target_omega_N = 0.0300
```

So a realistic microscopic mechanism probably cannot be a uniform amplification
of both screened channels. It needs channel-specific physics: for example a
large molecular/effective-diameter or stacking response without an equally
large pressure-only osmotic offset, or a coupled mechanism that changes the
root through the length-dependent ODF rather than only through the two scalar
effective coefficients.

## Boundary

This is still not a microscopic derivation. It is a calibrated target for the
next candidate mechanisms. A proposed effective-diameter, counterion-release,
or crowding-pressure term should now be judged against both tests:

```text
sign target:       k channel negative, omega channel positive
amplitude target:  equivalent Chapter 6 response scale near 16.3, without
                   overproducing the pressure-only osmotic offset
```
