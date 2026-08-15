# Chapter 5 Landau-Seeded Activity Parent Corrector

## Purpose

The previous residual replay connected the activity-parent predictor to the
true fixed-ODF parent-binodal residual. This note applies the next step:
finite-difference Newton correction in the 25-dimensional unconstrained state

```text
[log rho_l^I, log rho_l^N, logit phi_N].
```

The correction keeps the fixed interval-end ODF and the activity-dependent
nematic stacking shift

```text
Delta mu_l^N = beta Delta J_eff,N(a) l.
```

This tests whether the midpoint activity predictor can be corrected as a
fixed-ODF parent-binodal root.

## Implementation

The new diagnostic is

```text
diagnose_chapter5_landau_seeded_activity_parent_log_state_correction(...)
```

It wraps the existing fixed-ODF Newton solver

```text
solve_chapter5_parent_binodal_fixed_odf_root(...)
```

using:

- the parent distribution from the activity-parent residual replay;
- the predicted log-density/logit state as the initial point;
- the interpolated `beta Delta J_eff,N(a)` as the nematic molecular excess
  coefficient.

The finite-difference line search now skips invalid damped candidates that
underflow a density to zero or overflow a quadratic free-energy term.

## Reproducible Check

Command:

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_activity_parent_corrector.py
```

Output:

```text
chapter5_landau_seeded_activity_parent_corrector
correction_kind=activity_parent_log_state_fixed_odf_newton
target_activity=1.48722916967
initial_max_abs_residual=0.00207158203947
final_max_abs_residual=7.48471986611e-08
residual_reduction_factor=27677.4826116
converged=1
iterations=13
corrected_nematic_fraction=1
distance_to_nearest_phase_boundary=0
boundary_hit=1
max_lever_rule_residual=5.93202375517e-08
pressure_residual=-4.60913458511e-08
max_state_update=970.712384946
```

Residual history:

```text
0.00207158203947
0.00198149640303
0.00195053582865
0.00194291656953
0.000187844108486
6.91041876273e-05
2.54220372662e-05
9.35219983232e-06
3.44040752649e-06
1.26556863673e-06
4.65484499014e-07
1.71149363297e-07
1.61499343706e-07
7.48471986611e-08
```

## Interpretation

The fixed-ODF Newton corrector is numerically effective: it reduces the
midpoint corrected residual by about `2.77e4` and reaches `7.48e-8`.

But the corrected state hits the phase boundary:

```text
phi_N = 1
```

with a very large log-state update. This is not an interior I-N binodal. It is
a controlled boundary/cloud-shadow outcome of the fixed-ODF parent problem.

The next Chapter 5 step should therefore not be another fixed-ODF density-only
corrector. The missing piece is to couple the parent corrector to a
target-activity ODF/modal update, or else reformulate the continuation as a
cloud-shadow problem with the boundary phase fraction treated explicitly.
