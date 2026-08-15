# Chapter 5 reduced-Landau k_N order-coupled binding target

## Purpose

The previous reduced-Landau handoff converted the residual low-order I-N
coexistence channel into a pressure-neutral nematic standard-state shift and
then into a two-state binding partition target. This note rewrites that binding
ratio as a one-parameter order-coupled penalty,

```text
ln K_alpha = ln K0 - chi S_alpha
```

where `S_alpha` is the molecular-weighted uniaxial order-parameter magnitude
computed from the Chapter 5 length-resolved Boltzmann ODFs.

## Diagnostic

Script:

```text
PYTHONPATH=src:. python scripts/check_chapter5_reduced_landau_kN_order_coupled_binding_target.py
```

Output:

```text
chapter5_reduced_landau_kN_order_coupled_binding_target
mechanism_kind=order_coupled_binding_penalty_target
binding_law=ln K_alpha = ln K0 - chi S_alpha
isotropic_order_parameter=0
nematic_order_parameter=0.00498712718186
order_parameter_gap=0.00498712718186
required_order_binding_penalty=0.00143721498421
reconstructed_binding_constant_ratio=0.999992832452
target_binding_constant_ratio=0.999992832452
binding_ratio_residual=0
reconstructed_standard_state_shift=3.58378053522e-06
target_standard_state_shift=3.58378053516e-06
standard_state_shift_residual=6.65475670175e-17
```

## Interpretation

At the fixed-amplitude reduced-Landau point `A=0.0027`, the nematic ODF has only
a small molecular-weighted uniaxial order magnitude,

```text
S_N - S_I = 0.00498712718186.
```

The previously required two-state binding ratio,

```text
K_N / K_I = 0.999992832452,
```

is therefore equivalent to

```text
chi = -log(K_N / K_I) / (S_N - S_I)
    = 0.00143721498421.
```

This converts the remaining reduced-Landau k_N target into a concrete
microscopic design requirement: a solvent, counterion, crowding, or stacking
mechanism must make binding or standard-state stabilization slightly less
favorable in the ordered nematic environment, with an order-coupled penalty of
about `1.44e-3 kBT` per unit uniaxial order in this near-critical regime.

This is not yet a microscopic derivation from salt or solvent parameters. It is
a closure target that any proposed microscopic mechanism must reproduce while
leaving the pressure-neutral length-channel replay intact.
