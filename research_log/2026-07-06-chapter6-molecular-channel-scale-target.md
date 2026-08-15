# Chapter 6 Molecular-Channel Scale Target

## Question

The uniform screened-response scale can reproduce the Chapter 6 target
fractionation, but it overproduces the pressure-only osmotic offset. This
diagnostic asks whether a channel-specific mechanism can do better: keep the
osmotic offset at the effective target value and scale only the molecular
channel.

## Method

At the same low-salt Debye length,

```text
lambda_D = 9.61 nm
screened k_N = -0.00786861475766
```

solve Chapter 6 roots with

```text
k_N(s) = s k_N
omega_N = 0.03
```

and bisect `s` until the fractionation ratio matches the effective target root.

## Numerical Result

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

The molecular-channel section reports

```text
molecular_response_scale=12.7085876465
scaled_k_N=-0.0999989803041
fixed_omega_N=0.03
osmotic_offset_amplification_against_target=1
target_fractionation_ratio=1.05488528828
scaled_fractionation_ratio=1.0548846371
fractionation_ratio_error=6.51176051747e-07
iterations=16
max_abs_residual=9.28146448587e-14
```

## Interpretation

This is the first sharper channel-specific mechanism target:

```text
Chapter 6 can match the strong fractionation without osmotic overproduction
if the molecular/effective-diameter channel is about 12.71x stronger than the
current Chapter 5 screened molecular response.
```

Compared with the uniform scale diagnostic,

```text
uniform scale:      s = 16.289, omega_N = 0.1482
molecular-only:     s = 12.709, omega_N = 0.0300
```

the molecular-only route is much better aligned with the effective
molecular/osmotic target. The likely microscopic target is therefore not a
large pressure-only solvent osmotic term, but a stronger length-linear channel:
effective stacking, effective diameter, counterion-release contribution to
aggregate length, or length-dependent screened excluded-volume correction.

## Boundary

This still calibrates the channel; it does not derive the channel. The next
candidate mechanism should predict a molecular-channel amplification near
`12.71x` from physical parameters, while keeping the osmotic offset near the
effective `0.03` target.
