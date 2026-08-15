# Chapter 5 Landau-Seeded Low-Order Coexistence Root

## Question

The previous Landau-seeded parent-binodal diagnostic showed that a fixed trial
state still had a common-tangent gap. The next question is whether the same
near-critical nematic seed can be used to close a controlled I-N coexistence
root when density and the low-order length channel are allowed to adjust.

This is still not the final thesis binodal. It is a deliberately reduced
coexistence problem:

```text
pressure equality
global molecule-density constraint
constant/linear projection of mu_l^I - mu_l^N
modal stationarity of H(theta)
```

## Implementation

Added:

```text
Chapter5LandauSeededLowOrderCoexistenceRootDiagnostic
diagnose_chapter5_landau_seeded_low_order_coexistence_root(...)
scripts/check_chapter5_landau_seeded_low_order_root.py
```

The diagnostic:

1. fits the near-critical Landau amplitude relation;
2. predicts a `P_2` seed at a target `epsilon`;
3. solves the modal Chapter 5 self-consistency equations;
4. calls the existing low-order coexistence root;
5. reports the required nematic linear length shift and the remaining
   full-length chemical-potential gap.

## Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_low_order_root.py
```

## Output

```text
chapter5_landau_seeded_low_order_root
residual_kind=landau_seeded_low_order_projection_root
target_reduced_distance=0.01
d_rho=3.8458836273
landau_seed_p2_amplitude=0.00271985416997
modal_root_p2_amplitude=0.00273685218528
seed_to_root_relative_error=0.00621079041181
modal_root_converged=True
modal_max_abs_residual=1.23367982496e-12
low_order_converged=True
aggregate_density=1.81341122674
nematic_fraction=0.37
total_molecule_density=2
required_nematic_linear_shift=3.58712560229e-06
pressure_residual=8.881784197e-16
global_molecule_residual=0
projected_mu_gap=1.23707105166e-12
full_length_mu_gap=1.24250880851e-12
fractionation_ratio=1.00000938648
```

## Interpretation

This closes the first genuinely Landau-seeded I-N coexistence scaffold:

```text
P2 spectrum
  -> Landau A(epsilon)
  -> modal H(theta), beta lambda_1
  -> low-order common tangent root
```

At `epsilon = 0.01`, the Landau seed is within `0.62%` of the converged modal
root. The modal residual is `1.23e-12`, pressure equality is closed to
`8.9e-16`, and the full length-resolved chemical-potential gap is
`1.24e-12`.

The important caveat is the required channel:

```text
Delta mu_l^N includes k_N l
k_N = 3.58712560229e-06
```

So the mathematical low-order root is closed, but the physical theory is not
complete until this linear length channel is derived from solvent, salt,
counterion, crowding, or another microscopic free-energy mechanism. Without
that mechanism, this should be reported as a reduced coexistence scaffold, not
as the final predictive binodal.

## Next Step

Use this root as the local target for mechanism derivation:

```text
required k_N
  -> candidate solvent/counterion/crowding free-energy term
  -> derivative-consistent F -> mu_l, Pi replay
  -> branch-level fractionation and phase diagram
```
