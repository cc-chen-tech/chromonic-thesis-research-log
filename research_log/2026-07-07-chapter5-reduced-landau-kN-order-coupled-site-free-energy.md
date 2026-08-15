# Chapter 5 reduced-Landau k_N order-coupled site free energy

## Purpose

The previous reduced-Landau target showed that the required pressure-neutral
length channel can be represented by an order-coupled binding law,

```text
ln K_alpha = ln K0 - chi S_alpha.
```

This note derives that law from an explicit Langmuir site free energy and
replays the resulting site grand-potential difference through the Chapter 5
I-N coexistence residual.

## Site free energy

Use the one-site free energy

```text
g_alpha(x) =
  x log x
  + (1 - x) log(1 - x)
  - x log(K0 a)
  + chi S_alpha x.
```

Stationarity gives

```text
log[x_alpha / (1 - x_alpha)] = log(K0 a) - chi S_alpha,
K_alpha = K0 exp(-chi S_alpha),
x_alpha = K_alpha a / (1 + K_alpha a).
```

The minimized site grand potential is

```text
g_alpha^* = -log(1 + K_alpha a).
```

Therefore the reduced-Landau standard-state target is

```text
Delta J_N = g_N^* - g_I^*
          = log[(1 + K_I a) / (1 + K_N a)].
```

## Diagnostic

Script:

```text
PYTHONPATH=src:. python scripts/check_chapter5_reduced_landau_kN_order_coupled_site_free_energy.py
```

Output:

```text
chapter5_reduced_landau_kN_order_coupled_site_free_energy
site_free_energy_form=x log x + (1 - x) log(1 - x) - x log(K0 a) + chi S x
activity=100
baseline_binding_constant=0.01
order_binding_penalty=0.00143721498421
isotropic_binding_constant=0.01
nematic_binding_constant=0.00999992832452
isotropic_occupancy=0.5
nematic_occupancy=0.499998208107
isotropic_site_grand_potential=-0.69314718056
nematic_site_grand_potential=-0.693143596779
max_abs_stationarity_residual=0
reconstructed_binding_constant_ratio=0.999992832452
binding_ratio_residual=0
reconstructed_standard_state_shift=3.58378053522e-06
standard_state_shift_residual=6.36621492827e-17
replayed_pressure_residual=-2.6645352591e-15
replayed_max_chemical_potential_residual=5.77315972805e-14
pressure_neutral_molecular_channel=True
free_energy_minimization_derives_binding_law=True
```

## Interpretation

At the near-critical reduced-Landau point, the missing Chapter 5 channel is
small enough that it corresponds to a tiny occupancy reduction:

```text
x_I = 0.5,
x_N = 0.499998208107.
```

Equivalently, a molecular environment that weakens nematic binding by

```text
K_N / K_I = 0.999992832452
```

or

```text
chi = 0.00143721498421
```

per unit uniaxial order magnitude reproduces the required
`Delta J_N = 3.58378053516e-06`. Replaying this minimized site grand-potential
difference as

```text
F_mech,N = Delta J_N sum_l l rho_l^N
```

keeps the Chapter 5 pressure-neutral molecular-channel structure intact:
pressure residual remains at floating-point zero and the full length-resolved
chemical-potential residual remains below `6e-14`.

This is stronger than a naked coefficient fit: any solvent, counterion,
crowding, or stacking microphysics proposed for the reduced-Landau Chapter 5
gap now has to derive this site-free-energy penalty or an equivalent
standard-state molecular free-energy difference.
