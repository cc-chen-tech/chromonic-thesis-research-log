# Chapter 6 Counterion Binding-Law Two-Scale Diagnostic

Date: 2026-07-06

## Question

The order-coupled counterion bonus diagnostic found that a bonus scale
`epsilon_order = 1.6533 kBT` can close the Chapter 6 molecular-channel target
if it is treated as an added free-energy term.  The next check is whether the
same parameter can also be the order-dependent Langmuir binding weakening in

```text
theta_alpha = K_alpha c_s / (1 + K_alpha c_s)
ln K_alpha = ln K0 - epsilon S_alpha.
```

## Result

Using `S_I = 0`, `S_N = 0.8`, `theta_I = 0.25`, `q_site = 2`, and
`epsilon = 1.65325878627`, the explicit binding law gives:

```text
binding_constant_baseline_per_mM=0.333333333333
order_coupling=1.65325878627
max_abs_coefficient_residual=2.27518075065
closes_within_tolerance=False
```

Pointwise:

```text
reference_salt_mM theta_N release_per_monomer coefficient_residual
10                0.0815688632 0.3368622736 -0.7238726514
100               0.0815688632 0.3368622736 -1.4995267010
1000              0.0815688632 0.3368622736 -2.2751807506
```

This badly over-releases counterions relative to the target
`0.0133...0.0400` per monomer.

## Release-Calibrated Binding Weakening

If the binding-law weakening is instead calibrated only to match the required
bound-fraction drop, the needed coupling is much smaller:

```text
min_release_matching_order_coupling=0.0448611087111
max_release_matching_order_coupling=0.137164970247
```

But then the available free-energy bonus is far too small:

```text
reference_salt_mM epsilon_theta bonus_deficit_per_released_counterion bonus_coefficient_deficit
10                0.1371649702 -1.2061284152 -0.0482592596
100               0.0676040880 -1.2704368481 -0.0254161750
1000              0.0448611087 -1.2915516902 -0.0172257303
```

## Interpretation

A single order-coupled Langmuir binding parameter cannot do both jobs:

- `epsilon ~= 1.65` supplies the needed free-energy bonus, but over-releases
  counterions by almost an order of magnitude.
- `epsilon_theta ~= 0.045...0.137` supplies the correct bound-fraction shift,
  but leaves `1.21...1.29 kBT` per released counterion of missing
  free-energy bonus.

The counterion mechanism therefore needs two distinguishable physical channels:

1. a weak occupancy channel that changes `theta_N - theta_I`, and
2. an additional order/electrostatic/packing free-energy channel that supplies
   the remaining bonus without further changing the number of released ions.

The next theory step is to write a two-channel binding free energy where
`epsilon_theta` controls `ln K_alpha` and a separate `epsilon_bonus` enters the
nematic molecular coefficient or local electrostatic free energy.  That model
must then be differentiated through the `F -> mu_l, Pi` interface.
