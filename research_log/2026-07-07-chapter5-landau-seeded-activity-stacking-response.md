# Chapter 5 Landau-Seeded Activity-Dependent Stacking Response

## Question

The previous step assigned the activity-independent baseline to a nematic
standard-state stacking shift. The counterion-equivalent step assigned the
log-activity slope to a tiny release number. The natural compact response law is
therefore:

```text
J_eff,N(a) = J + [k_baseline + nu_eff log(a/a_ref)] / beta.
```

The check here is whether this single `J_eff,N(a)` law exactly replaces the
two-channel `k_N(a)` replay in the derivative ledger.

## Implementation

Added:

```text
Chapter5LandauSeededActivityStackingResponse
diagnose_chapter5_landau_seeded_activity_stacking_response(...)
scripts/check_chapter5_landau_seeded_activity_stacking_response.py
```

The diagnostic takes the baseline-stacking ledger and reconstructs:

```text
Delta J_eff,N(a) = Delta J_0 + gamma log(a/a_ref)
beta Delta J_eff,N(a) = k_N(a)
Delta mu_l = beta Delta J_eff,N(a) l
Delta Pi = 0
```

## Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_activity_stacking_response.py
```

## Output

```text
chapter5_landau_seeded_activity_stacking_response
response_kind=activity_dependent_nematic_stacking_response
activity_name=salt_mM
activity_reference=1
baseline_stacking_shift=3.49165894167e-06
log_activity_stacking_slope=1.41149987654e-07
max_total_shift_error=6.77626357803e-21
max_abs_pressure_shift=0
max_replayed_residual=2.69269051365e-11

reduced_distance  activity       log_activity_ratio  delta_J_eff_N      J_eff_N          beta_delta_J_eff_N  pressure_shift  max_shift_error
0.002             1              0                   3.49165894167e-06  1.40000349166   3.49165894167e-06   0               0
0.005             1.12465968548  0.1174804881        3.50824131111e-06  1.40000350824   3.50824131111e-06   0               6.77626357803e-21
0.01              1.96668435053  0.676349054         3.58712560229e-06  1.40000358713   3.58712560229e-06   0               0
0.02              100            4.60517018599       4.14167865656e-06  1.40000414168   4.14167865656e-06   0               6.77626357803e-21
```

## Interpretation

The low-order near-critical coexistence target can now be written as:

```text
J_eff,N(a) = 1.4 + 3.49165894167e-06
             + 1.41149987654e-07 log(a / 1).
```

At the derivative-ledger level this exactly reconstructs the total
`Delta mu_l = k_N(a) l`, keeps `Delta Pi = 0`, and preserves the previous
low-order replay residual `2.69e-11`.

This is still not the full microscopic theory. It is the acceptance target for
one: a solvent, crowding, binding, or screened-electrostatic model must derive
the intercept and slope of `Delta J_eff,N(a)` rather than fit them after the
fact.

## Next Step

Build a microscopic candidate for:

```text
Delta J_eff,N(a, phi_c, theta, S)
```

and require its derivatives to reproduce:

```text
intercept: 3.49165894167e-06
log slope: 1.41149987654e-07
pressure:  0 unless an explicit reservoir grand-potential term is added
```

before using it in a parent-binodal or cloud-shadow root.
