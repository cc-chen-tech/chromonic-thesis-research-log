# Chapter 5 Landau-Seeded Parent-Binodal Residual

## Question

The Landau amplitude expansion gives a local nematic branch near the `P_2`
instability, but it is not yet an isotropic-nematic binodal. The next theory
step is to feed that local nematic seed into the actual Chapter 5
common-tangent ledger:

```text
Landau A(epsilon)
  -> modal H(theta), beta lambda_1
  -> F, mu_l, Pi
  -> parent-binodal residual
```

This keeps the distinction sharp:

```text
single-phase nematic closure != two-phase coexistence closure
```

## Implementation

Added:

```text
Chapter5LandauSeededParentBinodalResidualDiagnostic
diagnose_chapter5_landau_seeded_parent_binodal_residual(...)
scripts/check_chapter5_landau_seeded_parent_binodal_residual.py
```

The diagnostic:

1. fits the near-critical Landau relation from the local `P_2` branch;
2. predicts a target `P_2` amplitude;
3. uses that amplitude as the seed for the finite modal self-consistency root;
4. builds isotropic and nematic phase-state ledgers;
5. evaluates the full parent-binodal residual with length-resolved
   chemical-potential equality, pressure equality, lever rule, and modal
   stationarity.

It does not add solvent, salt, counterion, crowding, or reservoir patches.

## Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_parent_binodal_residual.py
```

## Output

```text
chapter5_landau_seeded_parent_binodal_residual
residual_kind=landau_seeded_common_tangent_gap
target_reduced_distance=0.01
d_rho=3.8458836273
landau_seed_p2_amplitude=0.00271985416997
modal_root_p2_amplitude=0.00273685218528
seed_to_root_relative_error=0.00621079041181
modal_root_converged=True
modal_max_abs_residual=1.23367982496e-12
max_lever_rule_residual=2.16840434497e-19
max_chemical_potential_residual=0.10007987143
pressure_residual=-0.2
combined_max_abs_residual=0.2
fractionation_ratio=1.00000938648
```

## Interpretation

The Landau amplitude is a useful local seed: at
`epsilon = d_rho/d_rho_c - 1 = 0.01`, the predicted `P_2` amplitude differs
from the converged modal root by only about `0.62%`, and the modal stationarity
block closes to `1.2e-12`.

The same state is not a binodal. With the fixed trial phase densities
`rho_I = 1.9`, `rho_N = 2.1`, and `phi_N = 0.37`, the lever rule is closed by
construction, but the common-tangent gap remains:

```text
max_l |mu_l^I - mu_l^N| = 0.10007987143
Pi_I - Pi_N             = -0.2
```

Thus the current theory status is:

```text
P2 spectrum              closed analytically
near-critical H(theta)   closed by Landau-seeded modal root
F -> mu_l, Pi ledger     executable
I-N binodal              still requires solving the common-tangent gap
```

This is the correct handoff from the partially analytic Chapter 5 solution to
the remaining length-resolved coexistence problem.

## Next Step

Use the Landau-seeded state as the initial condition for a cloud/binodal root
that varies the phase densities and fractionation variables until

```text
mu_l^I = mu_l^N
Pi_I   = Pi_N
lever rule holds
modal stationarity holds
```

without erasing the residual by an ad hoc pressure or chemical-potential patch.
