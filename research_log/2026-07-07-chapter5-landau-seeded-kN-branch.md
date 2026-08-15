# Chapter 5 Landau-Seeded k_N Target Branch

## Question

The Landau-seeded low-order coexistence root at one near-critical point closes
only after adding a nematic linear length channel:

```text
Delta mu_l^N = k_N l.
```

The next theory question is whether this required `k_N` is a stable local
target along the near-critical branch, or just a single-point artifact.

## Implementation

Added:

```text
Chapter5LandauSeededLowOrderCoexistenceBranchDiagnostic
diagnose_chapter5_landau_seeded_low_order_coexistence_branch(...)
scripts/check_chapter5_landau_seeded_low_order_branch.py
```

The branch diagnostic reuses the single-point Landau-seeded low-order root and
records:

```text
epsilon
d_rho
aggregate density
required k_N
fractionation ratio
modal / pressure / mu residuals
```

## Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_low_order_branch.py
```

## Output

```text
chapter5_landau_seeded_low_order_branch
branch_kind=landau_seeded_low_order_kN_target_branch
max_modal_residual=2.69020361543e-11
max_projected_mu_gap=2.69206609866e-11
max_full_length_mu_gap=2.69269051365e-11
linear_shift_slope=0.000270754921726
max_relative_linear_shift_fit_error=0.844913305538
linear_shift_affine_coefficients=3.33600884031e-06,3.74234905513e-05
max_relative_affine_shift_fit_error=0.034322228208

reduced_distance  d_rho          aggregate_density  required_k_N       linear_fit        affine_fit        fractionation_ratio
0.002             3.81542118273  1.81047746042      3.49165894167e-06  5.41509843452e-07 3.41085582141e-06 1.00000051281
0.005             3.82684459945  1.81158295171      3.50824131111e-06  1.35377460863e-06 3.52312629307e-06 1.0000024738
0.01              3.8458836273   1.81341122674      3.58712560229e-06  2.70754921726e-06 3.71024374582e-06 1.00000938648
0.02              3.88396168302  1.81701503487      4.14167865656e-06  5.41509843452e-06 4.08447865134e-06 1.00003654567
```

## Interpretation

The required length channel is monotone increasing across the tested
near-critical branch, and the fractionation ratio also increases monotonically.
The coexistence residuals remain closed at the numerical level:

```text
max modal residual      = 2.69e-11
max projected mu gap    = 2.69e-11
max full-length mu gap  = 2.69e-11
```

However, `k_N` is not well described by a through-origin scaling

```text
k_N ~= slope * epsilon.
```

That fit has about `84%` maximum relative error. A better local target is an
affine law:

```text
k_N(epsilon) ~= 3.33600884031e-06 + 3.74234905513e-05 epsilon
```

with about `3.4%` maximum relative error over
`epsilon = 0.002...0.02`.

This makes the next mechanism problem concrete: a solvent/salt/counterion or
crowding free-energy term must produce not merely an order-parameter-scaled
response, but a small baseline length-selective chemical-potential shift plus a
positive near-critical slope.

## Next Step

Use this `k_N(epsilon)` curve as the target for derivative-consistent mechanism
replay:

```text
candidate F_solvent/salt/crowding
  -> Delta mu_l^N
  -> projected k_N(epsilon)
  -> pressure consistency
  -> branch-level fractionation
```

This is the bridge from a mathematical low-order coexistence root to the
thesis question about solvent concentration, salt, counterions, and crowding.
