# Chapter 5 Landau-Seeded k_N Counterion Equivalent

## Question

The activity replay established a molecular free-energy response

```text
F_mech = k_N(a) sum_l l rho_l^N
k_N(a) = k_0 + s log(a/a_0).
```

To connect this to the thesis question about salt and counterions, the next
step is to translate the logarithmic slope into an effective counterion-release
number per monomer.

## Sign Convention

Using the same convention as the Chapter 6 counterion diagnostics,

```text
Delta k_N = -nu log(a_ref/a).
```

If `a_ref = a_min`, then

```text
Delta k_N = nu log(a/a_min)
```

so the effective released counterions per monomer are numerically equal to the
activity slope.

## Implementation

Added:

```text
Chapter5LandauSeededKNCounterionEquivalent
diagnose_chapter5_landau_seeded_kN_counterion_equivalent(...)
scripts/check_chapter5_landau_seeded_kN_counterion_equivalent.py
```

## Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_kN_counterion_equivalent.py
```

## Output

```text
chapter5_landau_seeded_kN_counterion_equivalent
sign_convention=Delta k_N = -nu log(a_ref/a)
activity_slope=1.41149987654e-07
effective_released_counterions_per_monomer=1.41149987654e-07
charged_sites_per_monomer=1
isotropic_bound_fraction=0.5
required_bound_fraction_drop_per_site=1.41149987654e-07
nematic_bound_fraction=0.49999985885
binding_constant_ratio=0.9999994354
activity_slope_residual=0
baseline_nematic_linear_shift=3.49165894167e-06
baseline_requires_separate_channel=True
feasible=True
```

## Interpretation

The logarithmic activity slope is physically small:

```text
nu_eff = 1.41149987654e-07 counterions / monomer.
```

For one charged site per monomer and isotropic bound fraction `0.5`, this
requires a bound-fraction drop of only `1.41e-7` per site, giving

```text
theta_N = 0.49999985885
K_N / K_I = 0.9999994354.
```

So the slope part of the target is feasible as an effective counterion-release
or weak-binding response.

The important limitation is the baseline:

```text
k_0 = 3.49165894167e-06.
```

A pure release entropy slope cannot generate this baseline. It requires a
separate standard-state, solvent, stacking, crowding, or counterion-binding
free-energy channel. This keeps the mechanism problem honest:

```text
activity slope      -> tiny feasible counterion-release equivalent
baseline k_N offset -> still needs a separate microscopic source
```

## Next Step

Build a two-channel mechanism:

```text
k_N(a) = k_baseline + nu_eff log(a/a_min)
```

then replay both channels through the full derivative ledger and check whether
the pressure contribution remains compatible with the I-N coexistence root.
