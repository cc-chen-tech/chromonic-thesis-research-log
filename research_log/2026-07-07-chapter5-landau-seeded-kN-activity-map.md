# Chapter 5 Landau-Seeded k_N Activity Map

## Question

The near-critical Landau-seeded coexistence branch gives a required nematic
linear length channel

```text
Delta mu_l^N = k_N l.
```

The previous branch diagnostic fitted this target as a function of
`epsilon = d_rho/d_rho_c - 1`. To connect it to the thesis question about
solvent concentration, salt, counterions, and crowding, the next step is to
rewrite the same target as a response to an activity-like control variable.

This is not yet a microscopic derivation. It is the response curve that a
microscopic mechanism must reproduce.

## Implementation

Added:

```text
Chapter5LandauSeededKNActivityMap
diagnose_chapter5_landau_seeded_kN_activity_map(...)
scripts/check_chapter5_landau_seeded_kN_activity_map.py
```

The map uses a logarithmic activity coordinate:

```text
k_N(a) = k_N,min + s log(a/a_min)
```

where `a` can be interpreted as a salt, solvent, counterion, or crowding
activity scale once a microscopic model is chosen.

## Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_kN_activity_map.py
```

## Output

```text
chapter5_landau_seeded_kN_activity_map
map_name=log_activity_kN_target
activity_name=salt_mM
activity_min=1
activity_max=100
baseline_nematic_linear_shift=3.49165894167e-06
activity_slope=1.41149987654e-07
max_reconstructed_kN_error=0

reduced_distance  required_k_N       activity       reconstructed_k_N
0.002             3.49165894167e-06  1              3.49165894167e-06
0.005             3.50824131111e-06  1.12465968548  3.50824131111e-06
0.01              3.58712560229e-06  1.96668435053  3.58712560229e-06
0.02              4.14167865656e-06  100            4.14167865656e-06
```

## Interpretation

On a `1 -> 100` activity window, the required response is

```text
k_N(a) = 3.49165894167e-06
         + 1.41149987654e-07 log(a / 1)
```

for the tested near-critical target branch. This exactly reconstructs the
required `k_N` values by construction.

The important theoretical constraint is the baseline:

```text
k_N,min = 3.49165894167e-06
```

The missing physical mechanism cannot be only a pure order-parameter response
that vanishes at the lower activity endpoint. It must supply a small
length-selective baseline plus a positive logarithmic activity response.

## Next Step

A candidate microscopic term should now be judged against this map:

```text
F_mech[a, rho_l, H]
  -> Delta mu_l^N
  -> projected k_N(a)
  -> pressure contribution
  -> replay through the low-order and full parent-binodal ledgers
```

For a counterion-release model, for example, the next calculation is to ask
whether the required `activity_slope` corresponds to a physically reasonable
release number per monomer and whether the baseline can be generated without
destroying pressure equality.
