# Chapter 5 Reduced-Landau k_N Binding Partition Target

## Purpose

The previous note converted the reduced-Landau required `k_N` into a
pressure-neutral standard-state target. This note asks whether a minimal
two-state binding partition function can reproduce that target.

Use one site partition function per monomer:

```text
z_alpha = 1 + K_alpha a
g_alpha = -log z_alpha
```

Then the nematic standard-state penalty relative to isotropic is

```text
Delta J_N = g_N - g_I
          = log[(1 + K_I a)/(1 + K_N a)].
```

For the current reduced-Landau point, `Delta J_N` is positive. Therefore this
minimal mechanism requires slightly weaker nematic binding:

```text
K_N < K_I.
```

## Command

```bash
PYTHONPATH=src:. python scripts/check_chapter5_reduced_landau_kN_binding_partition_target.py
```

## Output

```text
chapter5_reduced_landau_kN_binding_partition_target
mechanism_kind=two_state_binding_standard_state_target
model_form=Delta J_N = log[(1 + K_I a)/(1 + K_N a)]
activity=100
isotropic_binding_constant=0.01
nematic_binding_constant=0.00999992832452
binding_constant_ratio=0.999992832452
isotropic_site_grand_potential=-0.69314718056
nematic_site_grand_potential=-0.693143596779
reconstructed_standard_state_shift=3.58378053522e-06
target_standard_state_shift=3.58378053516e-06
standard_state_shift_residual=6.36621492827e-17
replayed_residual_matches_standard_target=True
```

## Interpretation

This is a concrete partition-function mechanism target:

```text
K_N / K_I = 0.999992832452
```

at activity `a = 100` and `K_I = 0.01`.

The required change is tiny and thermodynamically feasible. But it is still a
target, not a molecular prediction: the next missing step is to derive this
small binding-constant reduction from a counterion, solvent, or crowding
microphysics model, and then replay the resulting `K_N/K_I` through the same
Chapter 5 residual ledger.
