# Chapter 5 Near-Critical Pressure-Active Cloud Target

## Question

The near-critical `k_N` density scan showed a negative result:

```text
k_N l closes the length-linear chemical-potential gap,
but pressure equality still pins rho_N / rho_I = 1.
```

This note asks the next, narrower question:

```text
If we impose a nontrivial shadow density ratio, what pressure-active
free-energy terms are required to close the same Chapter 5 ledger?
```

This is not a binodal claim. It is a coefficient target for the next physical
solvent/counterion/crowding derivation.

## Free-Energy Form

For the nematic phase, the tested reservoir/free-energy correction is:

```text
F_extra,N =
    a_N rho_agg,N
  + k_N rho_mol,N
  + 1/2 q_N rho_mol,N^2
  + omega_N.
```

Its roles are separated:

```text
a_N      closes the aggregate chemical-potential constant mode
k_N      closes the length-linear molecular mode
q_N      adds a pressure-active finite-density molecular response
omega_N  offsets pressure without changing mu_l
```

All terms are inserted through `chapter5_coexistence_phase_state(...)`, then
verified through the same `chapter5_in_coexistence_residual(...)` ledger.

## Implementation

Added:

```text
diagnose_chapter5_near_critical_pressure_active_cloud_target(...)
```

For each near-critical point, the diagnostic:

1. sets the cloud limit `phi_N = 0`;
2. fixes `rho_I = 2.0` and target `rho_N / rho_I = 1.02`;
3. projects the uncorrected `mu_l^N - mu_l^I` onto `a_N + k_N l`;
4. adjusts `k_N` for the selected molecular quadratic coefficient `q_N`;
5. chooses `omega_N` so pressure equality closes in the same free-energy
   ledger.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_near_critical_pressure_active_cloud_target.py
```

## Output

```text
chapter5_near_critical_pressure_active_cloud_target
source_max_replayed_mu_residual=2.30429009207e-11
target_density_ratio=1.02
max_closed_residual=7.1054273576e-15

reduced_distance  density_ratio  a_N_required      k_N_required      q_N    omega_N_required  baseline_pressure  closed_pressure  closed_mu
0.002             1.02          -0.0198026272731  -0.00901070798147 0.004 0.0501569743947   0.04               0                7.1054273576e-15
0.005             1.02          -0.0198026272956  -0.00900520174702 0.004 0.0501446069603   0.04               0                7.1054273576e-15
0.01              1.02          -0.0198026272961  -0.00899607950654 0.004 0.0501242499362   0.04               0                7.1054273576e-15
0.02              1.02          -0.0198026272915  -0.00897782898735 0.004 0.0500844746306   0.04               0                7.1054273576e-15
```

## Interpretation

The closure is numerically exact at the tested level, but it is also
diagnostic of what remains unsolved.

The previous pressure-neutral `k_N` replay was too weak: it selected only
`rho_N/rho_I = 1`. A nontrivial cloud target requires:

```text
a_N ~= -0.0198
k_N ~= -0.0090
q_N = 0.004
omega_N ~= 0.0501
```

The signs matter:

- `a_N < 0` compensates the aggregate standard-potential gap introduced by
  raising the nematic shadow density.
- `k_N < 0` means the molecular channel must favor longer nematic aggregates
  strongly enough to offset the selected positive `q_N rho_mol,N` derivative.
- `omega_N > 0` is required because the target density ratio creates a positive
  nematic pressure excess; adding `+omega_N` to the nematic free-energy density
  lowers its pressure by `omega_N`.

## Consequence

The Chapter 5 near-critical cloud problem is now a finite coefficient problem:

```text
derive a_N, k_N, q_N, omega_N from solvent/salt/counterion/crowding physics
and solve rho_I, rho_N, reservoir state, and ODF stationarity together.
```

The next useful step is not to tune the four coefficients independently. It is
to propose one microscopic reservoir variable, derive all four responses from
that free energy, and check whether it reproduces the target signs and scales.
