# Chapter 6 Counterion Two-Channel Binding Closure

Date: 2026-07-06

## Question

The explicit binding-law diagnostic ruled out the simplest single-parameter
model:

```text
theta_alpha = K_alpha c_s / (1 + K_alpha c_s)
ln K_alpha = ln K0 - epsilon S_alpha.
```

If `epsilon = 1.6533`, the model supplies the free-energy bonus but
over-releases counterions.  If `epsilon` is reduced to match the release
target, it no longer supplies the missing free-energy bonus.

The next minimal closure is therefore a two-channel model:

```text
ln K_alpha = ln K0 - epsilon_theta S_alpha
Delta k_extra = -nu_release epsilon_bonus (S_N - S_I).
```

Here `epsilon_theta` controls the actual occupancy shift, while
`epsilon_bonus` is an additional order/electrostatic/packing free-energy
channel that does not further change the number of released ions.

## Numerical Closure

Using the same diagnostic values

```text
S_I = 0
S_N = 0.8
theta_I = 0.25
q_site = 2
```

the two-channel closure gives:

```text
min_occupancy_order_coupling=0.0448611087111
max_occupancy_order_coupling=0.137164970247
min_bonus_order_coupling=1.50766051896
max_bonus_order_coupling=1.61443961277
max_abs_coefficient_residual=0
closes_within_tolerance=True
```

Pointwise:

```text
reference_salt_mM epsilon_theta epsilon_bonus release_per_monomer extra_bonus_coefficient residual
10                0.1371649702 1.5076605190 0.0400117094 -0.0482592596 0
100               0.0676040880 1.5880460602 0.0200058547 -0.0254161750 0
1000              0.0448611087 1.6144396128 0.0133372365 -0.0172257303 0
```

## Interpretation

This is a real closure of the current Chapter 6 counterion target at the
coefficient-ledger level:

- The weak occupancy channel remains small enough to match the release target.
- The stronger bonus channel supplies the missing Langmuir/free-energy cost.
- The two channels together reproduce the target
  `Delta k_N = -0.0921303655465` without changing the fixed `omega_N = 0.03`
  budget.

It is still not a final microscopic theory.  The next step is to assign the
extra bonus channel to a concrete physical mechanism, such as local
electrostatic stabilization, hydration/crowding free volume, or an
order-dependent effective stacking term, and then differentiate that two-channel
free energy through `F -> mu_l, Pi`.
