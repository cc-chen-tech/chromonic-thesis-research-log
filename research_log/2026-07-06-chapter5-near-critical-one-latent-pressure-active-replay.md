# Chapter 5 Near-Critical One-Latent Pressure-Active Replay

## Question

The near-critical pressure-active cloud target showed that a prescribed
nontrivial density ratio,

```text
rho_N / rho_I = 1.02,
```

can be closed through the same Chapter 5 `F -> mu_l, Pi` ledger if the nematic
phase receives:

```text
a_N rho_agg,N + k_N rho_mol,N + 1/2 q_N rho_mol,N^2 + omega_N.
```

The remaining theoretical question is whether those coefficients look like
independent knobs, or whether they can plausibly come from one reservoir state
variable.

This note tests the minimal one-coordinate version.

## One-Latent Fit

Use the required molecular coefficient as the latent source:

```text
z = (k_N - min k_N) / (max k_N - min k_N).
```

Then fit the coefficient targets as:

```text
a_N(z)     = a_0 + a_1 z
k_N(z)     = k_0 + k_1 z
omega_N(z) = omega_0 + omega_1 z.
```

The fitted coefficients are not accepted on parameter error alone. They are
reinserted into `chapter5_coexistence_phase_state(...)` and verified by
`chapter5_in_coexistence_residual(...)`.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_near_critical_one_latent_pressure_active_replay.py
```

## Output

```text
chapter5_near_critical_one_latent_pressure_active_replay
latent_source=required_molecular_excess_coefficient
target_density_ratio=1.02
aggregate_intercept=-0.0198026272845
aggregate_slope=-1.1497915467e-11
molecular_intercept=-0.00901070798147
molecular_slope=3.2878994119e-05
osmotic_intercept=0.0501567773665
osmotic_slope=-7.24413273663e-05
max_parameter_error=2.96938822815e-07
max_replayed_residual=2.96938821975e-07
within_tolerance=True

reduced_distance  latent          a_error          k_error          omega_error      replayed_pressure  replayed_mu       max_replayed
0.002             0               1.13125585288e-11 1.73472347598e-18 1.97028103471e-07  1.97028102278e-07 1.13189457807e-11 1.97028102278e-07
0.005             0.167469674673  9.24076440367e-12 1.73472347598e-18 3.86807243805e-08 -3.86807261776e-08 9.24416099224e-12 3.86807261776e-08
0.01              0.444918566345  6.52036410975e-12 3.46944695195e-18 2.96938822815e-07 -2.96938821975e-07 6.52633502796e-12 2.96938821975e-07
0.02              1               4.44859080129e-12 3.46944695195e-18 1.3859144362e-07   1.38591442322e-07 4.45510295322e-12 1.38591442322e-07
```

## Interpretation

In this near-critical window, the pressure-active cloud target is effectively
one-dimensional:

```text
max parameter error  = 2.97e-7
max replay residual  = 2.97e-7
```

The fitted structure is simple:

```text
a_N(z)     nearly constant at -0.0198026273
k_N(z)     increases from -0.0090107 to -0.0089778
omega_N(z) decreases from 0.0501568 to 0.0500843
```

The residual is dominated by the weak nonlinearity in `omega_N(z)`, not by the
chemical-potential channels. Chemical-potential replay remains around
`1e-11`; pressure replay is at the `3e-7` level.

## Consequence

This does not derive the microscopic reservoir free energy yet, but it gives a
strict target for one:

```text
one reservoir coordinate z should make k_N less negative
while making omega_N slightly smaller and keeping a_N nearly fixed.
```

A solvent/salt/counterion/crowding mechanism that produces the opposite signs
or requires two independent coordinates would fail this near-critical target.
