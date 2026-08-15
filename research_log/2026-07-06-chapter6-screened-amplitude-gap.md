# Chapter 6 Screened Amplitude Gap

## Question

The Chapter 5 two-channel screened free-energy model can drive the Chapter 6
arbitrary-orientation cylinder root, but it produces only weak length
fractionation. This diagnostic quantifies how far that screened response is
from the stronger effective Chapter 6 molecular/osmotic root.

## Comparison

Use the same Chapter 6 parent distribution, cylinder geometry, ODF solver, and
cloud/shadow residual for two cases:

```text
screened response:
    lambda_D = 9.61 nm
    k_N(lambda_D), omega_N(lambda_D) from the Chapter 5 screened model

target effective response:
    k_N = -0.10
    omega_N = 0.03
```

## Numerical Result

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

The new amplitude-gap section reports

```text
screened_k_N=-0.00786861475766
target_k_N=-0.1
molecular_coefficient_amplification=12.7087172367
screened_omega_N=0.00909856308006
target_omega_N=0.03
osmotic_offset_amplification=3.29722393921
screened_fractionation_signal=0.0032009513541
target_fractionation_signal=0.0548852882753
fractionation_signal_amplification=17.1465549468
max_abs_residual=1.78027681486e-09
```

## Interpretation

This turns the Chapter 6 mechanism problem into an amplitude target:

```text
required molecular-channel scale:  about 12.7 times the Chapter 5 screened value
required osmotic-channel scale:    about 3.30 times the Chapter 5 screened value
required fractionation signal:     about 17.1 times the screened bridge signal
```

The screened model has the correct qualitative sign: it makes the nematic
shadow longer. It is not strong enough quantitatively. A candidate microscopic
mechanism for Chapter 6 must therefore explain not just sign, but a much larger
coupling of screening, effective diameter, counterion release, or crowding
pressure into the length-dependent cylinder free energy.

## Boundary

This is a target diagnostic, not a new microscopic derivation. The next
candidate mechanism should predict these amplified coefficients from physical
parameters, then be rejected if it cannot approach this amplitude gap without
breaking pressure and chemical-potential equality.
