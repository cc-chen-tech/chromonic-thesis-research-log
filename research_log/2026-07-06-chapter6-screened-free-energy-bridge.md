# Chapter 6 Screened Free-Energy Bridge

## Question

The Chapter 6 phase-dependent molecular/osmotic root used hand-selected
effective coefficients:

```text
k_N = -0.10
omega_N = 0.03
```

That closes a nontrivial length-fractionating root, but it does not yet connect
to solvent, salt, counterion, or screening physics. This check asks whether the
existing Chapter 5 two-channel screened free-energy model can be used directly
as a Chapter 6 mechanism input.

## Bridge

Use the Chapter 5 screened response

```text
b_short = exp(-a_short / lambda_D)
b_long  = exp(-a_long  / lambda_D)

k_N(lambda_D) =
    k_0 + k_short b_short + k_long b_long

omega_N(lambda_D) =
    omega_0 + omega_short b_short + omega_long b_long
```

then pass the predicted `k_N(lambda_D)` and `omega_N(lambda_D)` into the
Chapter 6 arbitrary-orientation cloud/shadow root. No Chapter 6 coefficient is
retuned.

## Numerical Result

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

At the low-salt Debye length used by the Chapter 5 mechanism ledger,

```text
lambda_D = 9.61 nm
predicted_k_N = -0.00786861475766
predicted_omega_N = 0.00909856308006
short_screened_basis = 0.866802257151
long_screened_basis = 0.327608788327
```

the Chapter 6 root gives

```text
converged=True
max_abs_residual=1.78027681486e-09
isotropic_cloud_densities=0.383009334465,0.212782963592,0.0851131854368
nematic_shadow_densities=0.385151067901,0.215169320891,0.0870329764582
isotropic_mean_length=1.6875
shadow_mean_length=1.69290160541
fractionation_ratio=1.00320095135
```

## Interpretation

The same screened free-energy interface can now drive both the Chapter 5 and
Chapter 6 residual systems:

```text
lambda_D -> k_N(lambda_D), omega_N(lambda_D) -> cloud/shadow root
```

But the transferred Chapter 5 coefficients produce only a weak Chapter 6
fractionation signal:

```text
screened bridge signal: 1.00320
hand-selected Chapter 6 signal: 1.05489
```

So this is a mechanism bridge, not a complete Chapter 6 explanation. The
calibrated Chapter 5 screened amplitudes have the right sign to enrich the
nematic shadow in longer rods, but their magnitude is far smaller than the
effective coefficients that generated the stronger Chapter 6 fractionation.

## Boundary

The next mechanism step is not another fitted replay. It is to derive whether
Chapter 6 needs different screened amplitudes because rigid-cylinder geometry,
effective diameter, counterion release, or solvent/crowding pressure couples
more strongly to the length-dependent ODF than in the current Chapter 5 branch.
