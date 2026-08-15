# Chapter 5 Cloud-Shadow Unified Reservoir Replay

## Question

Does the order-coupled Langmuir reservoir mechanism close the actual Chapter 5
cloud-shadow boundary residual, or only the separate unified target ledger?

## Setup

Use the current parent-binodal modal attempt and reinterpret its boundary
collapse as the cloud-shadow problem:

```text
problem = isotropic_shadow_from_nematic_cloud
pressure residual = Pi_cloud - Pi_shadow
```

The boundary root already closes length-resolved chemical potentials to
machine-level tolerance, but leaves a small pressure mismatch:

```text
cloud_shadow_pressure_residual = +0.00122208136345
max_cloud_shadow_chemical_potential_residual = 1.854e-10
```

## Reservoir Model

Replay the unified order-coupled Langmuir reservoir:

```text
omega = Gamma log[(1 + K_N a)/(1 + K_I a)]
ln K_alpha = ln K0 + epsilon_res S_alpha
```

Representative parameters:

```text
low_activity = 1
high_activity = 100
K_I = 0.01
Gamma = 1
S_I = 0
S_N = 0.8
```

Solving the reservoir target gives:

```text
K_N / K_I = 1.00249512567
epsilon_res = 0.00311502250949
omega_cloud = 0.00122208136345
```

## Result

Applying this reservoir offset to the cloud phase gives:

```text
corrected_pressure_residual = Pi_cloud - omega_cloud - Pi_shadow
                            = 1.854e-10
max_corrected_chemical_potential_residual = 1.854e-10
max_corrected_cloud_shadow_residual = 1.854e-10
```

The length-resolved chemical-potential residual vector is copied unchanged.
Thus this mechanism closes the pressure part of the current Chapter 5
cloud-shadow residual without disturbing the already-closed chemical-potential
equalities.

The replay is now available through a higher-level bridge:

```text
diagnose_chapter5_cloud_shadow_unified_reservoir_mechanism(...)
```

That bridge returns the Chapter 5 physical-response summary, the unified
cloud-shadow mechanism ledger, the order-coupled Langmuir reservoir, and the
actual Chapter 5 replay.  Its acceptance flag is deliberately narrow:

```text
pressure target closed
chemical potentials preserved
reservoir compatible with a pressure-only target
```

This keeps the result tied to the theory requirement from the common-tangent
closure: the reservoir must enter as a free-energy/grand-potential mechanism
and must not repair pressure by silently changing the length-resolved
chemical-potential equalities.

## Interpretation

This is not yet a microscopic derivation.  It is a finite-dimensional closure
check showing that the pressure mismatch can be represented as a small
nematic-cloud grand-potential/reservoir term with positive order coupling.  The
required coupling has the opposite sign and much smaller magnitude than the
Chapter 6 counterion-release molecular channel, so it should remain a separate
pressure-only reservoir derivation target.

## Reproduction

```bash
PYTHONPATH=src python3 scripts/check_chapter5_cloud_shadow_unified_reservoir_replay.py
PYTHONPATH=src python3 -m pytest \
  tests/test_chapter5_residual.py::test_chapter5_cloud_shadow_unified_reservoir_replay_closes_boundary_pressure
```
