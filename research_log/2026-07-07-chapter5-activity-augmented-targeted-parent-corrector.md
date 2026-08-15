# Chapter 5 activity-augmented targeted parent corrector

## Purpose

The previous diagnostic gave a continuous log-activity seed for an external
parent by interpolating between resolved activity tie-lines. That interpolation
does not by itself evaluate the nonlinear Chapter 5 equations.

This note adds the next bridge:

1. use the interpolated parent to obtain a continuous activity seed;
2. run the existing predictor-corrected cloud-shadow/modal continuation at
   that explicit activity, not only at fixed interval midpoints;
3. feed the external parent and recovered `phi_N` into the augmented Newton
   residual.

## Diagnostic

Script:

```text
PYTHONPATH=src:. python scripts/check_chapter5_activity_augmented_targeted_parent_corrector.py
```

Output:

```text
chapter5_activity_augmented_targeted_parent_corrector
target_activity=3.64899838443
target_phase_fraction=0.65
targeted_final_scaled_residual=0.000614193608273
targeted_cloud_shadow_residual=9.54508869513e-09
targeted_modal_residual=2.6645352591e-15
augmented_initial_max_abs_residual=0.0010868654939
augmented_final_max_abs_residual=0.0010868654939
augmented_initial_lever_residual=0.0010868654939
augmented_final_lever_residual=0.0010868654939
augmented_final_coupled_residual=2.21467887496e-06
augmented_final_phase_fraction=0.65
augmented_converged=False
activity_scan
scan_kind=targeted_parent_activity_corrector_scan
best_index=2
best_target_activity=4.01389822288
best_lever_rule_residual=0.00103998787159
best_augmented_residual=0.00103998787159
target_activity,lever_rule_residual,augmented_residual,coupled_residual,phase_fraction,converged
3.28409854599,0.0010651607872,0.0010651607872,2.06376502874e-05,0,False
3.64899838443,0.001086865442,0.001086865442,2.21329513783e-06,0.65,False
4.01389822288,0.00103998787159,0.00103998787159,0.000173813916149,4.91236352101e-76,False
activity_phase_grid
grid_kind=targeted_parent_activity_phase_corrector_grid
point_count=6
best_phase_fraction_seed=0.45
best_target_activity=4.01389822288
best_balanced_residual=0.00103745842035
best_lever_rule_residual=0.00103745842035
best_coupled_residual=0.000229472359251
phase_seed,target_activity,lever_rule_residual,coupled_residual,balanced_residual
0.45,3.28409854599,0.00106541504366,1.5376961386e-05,0.00106541504366
0.45,3.64899838443,0.00108088613512,2.21329513783e-06,0.00108088613512
0.45,4.01389822288,0.00103745842035,0.000229472359251,0.00103745842035
0.65,3.28409854599,0.0010651607872,2.06376502874e-05,0.0010651607872
0.65,3.64899838443,0.001086865442,2.21329513783e-06,0.001086865442
0.65,4.01389822288,0.00103998787159,0.000173813916149,0.00103998787159
outer_activity_phase_step
step_kind=outer_activity_phase_gauss_newton_step
initial_target_activity=3.64899838443
accepted_target_activity=3.64902007211
initial_phase_fraction_seed=0.65
accepted_phase_fraction_seed=3.6124523117e-72
initial_balanced_residual=0.001086865442
accepted_balanced_residual=0.00106743326332
initial_lever_rule_residual=0.001086865442
accepted_lever_rule_residual=0.00106743326332
initial_coupled_residual=2.21329513783e-06
accepted_coupled_residual=2.20973151066e-06
accepted_damping=1
step_accepted=True
jacobian_shape=(54, 2)
bounded_outer_activity_phase_step
step_kind=bounded_outer_activity_phase_gauss_newton_step
initial_target_activity=3.64899838443
accepted_target_activity=3.6489987233
initial_phase_fraction_seed=0.65
accepted_phase_fraction_seed=0.123361789085
initial_balanced_residual=0.001086865442
accepted_balanced_residual=0.00106740834044
initial_lever_rule_residual=0.001086865442
accepted_lever_rule_residual=0.00106740834044
initial_coupled_residual=2.21329513783e-06
accepted_coupled_residual=0.000427966207781
accepted_damping=0.015625
step_accepted=True
jacobian_shape=(54, 2)
phase_anchored_outer_activity_phase_step
step_kind=phase_anchored_outer_activity_phase_gauss_newton_step
initial_target_activity=3.64899838443
accepted_target_activity=3.66109872945
initial_phase_fraction_seed=0.65
accepted_phase_fraction_seed=0.649504045213
initial_balanced_residual=0.001086865442
accepted_balanced_residual=0.00106228203636
initial_lever_rule_residual=0.001086865442
accepted_lever_rule_residual=0.00106228203636
initial_coupled_residual=2.21329513783e-06
accepted_coupled_residual=0.000132651782216
accepted_damping=1
step_accepted=True
jacobian_shape=(55, 2)
iterated_phase_anchored_outer_activity_phase_root
root_kind=iterated_phase_anchored_outer_activity_phase_root
iteration_count=2
converged=False
initial_target_activity=3.64899838443
final_target_activity=3.66114358739
initial_phase_fraction_seed=0.65
final_phase_fraction_seed=0.649519696161
initial_balanced_residual=0.001086865442
final_balanced_residual=0.00106079643014
initial_lever_rule_residual=0.001086865442
final_lever_rule_residual=0.00106079643014
initial_coupled_residual=2.21329513783e-06
final_coupled_residual=0.000228433114287
residual_history=0.001086865442,0.00106228203636,0.00106079643014
activity_history=3.64899838443,3.66109872945,3.66114358739
phase_fraction_seed_history=0.65,0.649504045213,0.649519696161
accepted_damping_history=1,0.015625
step_accepted_history=True,True
combined_activity_phase_state_step
step_kind=combined_activity_phase_state_gauss_newton_step
initial_target_activity=3.66114358739
accepted_target_activity=2.26234945691
initial_phase_fraction=0
accepted_phase_fraction=0
initial_max_abs_residual=0.00106079643014
accepted_max_abs_residual=0.00106070779625
initial_lever_rule_residual=0.00106079643014
accepted_lever_rule_residual=0.00106070779625
initial_coupled_residual=0.000228433114287
accepted_coupled_residual=0.000228438973636
accepted_damping=0.0001220703125
step_accepted=True
unknown_vector_size=31
residual_size=54
jacobian_shape=(54, 31)
activity_jacobian_column_norm=4.37793919296e-06
phase_anchored_combined_activity_phase_state_step
step_kind=phase_anchored_combined_activity_phase_state_gauss_newton_step
initial_target_activity=3.66114358739
accepted_target_activity=3.66114358739
initial_phase_fraction=0
accepted_phase_fraction=0.65
initial_max_abs_residual=5297.81255647
accepted_max_abs_residual=0.00108438776176
initial_lever_rule_residual=0.00106079643014
accepted_lever_rule_residual=0.00108438776176
initial_coupled_residual=0.000228433114287
accepted_coupled_residual=0.000228433114287
accepted_damping=0
step_accepted=True
unknown_vector_size=31
residual_size=55
jacobian_shape=(55, 31)
activity_jacobian_column_norm=4.37793919296e-06
scaled_phase_anchored_combined_activity_phase_state_step
step_kind=scaled_phase_anchored_combined_activity_phase_state_gauss_newton_step
initial_target_activity=3.66114358739
accepted_target_activity=3.66114358739
initial_phase_fraction=0
accepted_phase_fraction=0.65
initial_max_abs_residual=5297.81255647
accepted_max_abs_residual=0.00108438776176
initial_scaled_max_abs_residual=5297.81255647
accepted_scaled_max_abs_residual=1.02223926378
initial_lever_rule_residual=0.00106079643014
accepted_lever_rule_residual=0.00108438776176
initial_coupled_residual=0.000228433114287
accepted_coupled_residual=0.000228433114287
coupled_scale=0.000228433114287
lever_rule_scale=0.00106079643014
phase_anchor_scale=1
accepted_damping=0
step_accepted=True
unknown_vector_size=31
residual_size=55
jacobian_shape=(55, 31)
activity_jacobian_column_norm=4.37793919296e-06
```

## Interpretation

The targeted activity continuation succeeds as a nonlinear residual bridge for
the phase equations:

```text
a = 3.64899838443,
cloud-shadow residual = 9.55e-09,
modal residual = 2.66e-15.
```

But the external parent generated by interpolating endpoint tie-lines is not
represented by the nonlinear corrected phase states at that activity:

```text
lever-rule residual = 1.0868654939e-03,
augmented converged = False.
```

This is an important negative result. It proves that the interpolation layer is
only a seed generator. The next Chapter 5 solve must include the external
parent lever rule in the continuation/corrector itself; otherwise the nonlinear
phase-state correction moves the I/N length distributions away from the
interpolated parent path.

## Activity scan

The same script now also scans nearby target activities using the full targeted
phase corrector plus the augmented external-parent corrector. The best scanned
lever-rule residual is smaller than the interpolation-seed residual:

```text
a = 4.01389822288,
lever residual = 1.03998787159e-03.
```

But this point does not solve the coupled problem:

```text
coupled residual = 1.73813916149e-04,
phi_N collapses to ~0,
augmented converged = False.
```

So the activity scan gives an outer objective but not a root. It exposes the
next finite-dimensional target: solve over activity and phase variables
together, with acceptance requiring both a small external-parent lever residual
and a small coupled cloud-shadow/modal residual.

## Activity-phase grid

The activity scan was extended to include the parent phase-fraction seed as a
second outer variable. The tested grid is

```text
phi_seed = 0.45, 0.65
a = 0.9 a_seed, a_seed, 1.1 a_seed
```

The best balanced point is

```text
phi_seed = 0.45,
a = 4.01389822288,
max(lever, coupled) = 1.03745842035e-03.
```

This improves the lever residual slightly relative to the one-dimensional
activity scan (`1.03998787159e-03`) but the improvement is small and the
coupled residual is still `2.29e-04`. The grid therefore confirms the same
conclusion in a stronger form: the next method should not keep expanding manual
scans. It should solve the joint residual over activity, phase fraction, and
phase-state variables directly.

## Outer Gauss-Newton step

The next diagnostic treats

```text
u = [log activity, logit phi_seed]
```

as a two-dimensional outer unknown and finite-differences the full augmented
residual after running the inner targeted phase-state corrector. Starting from
the interpolation seed, one damped least-squares step gives

```text
activity: 3.64899838443 -> 3.64902007211
phi_seed: 0.65 -> 3.61e-72
balanced residual: 1.086865442e-03 -> 1.06743326332e-03
```

This is the first actual outer Newton-style step for the external-parent
problem, not just a grid scan. It also exposes a problem: the residual descent
drives the phase-fraction seed to the boundary. The next version should add an
interior phase-fraction constraint, barrier, or explicit phase-fraction target
before iterating this step.

## Bounded outer step

Adding a simple line-search constraint

```text
0.05 <= phi_seed <= 0.95
```

prevents the full boundary collapse. The accepted damped step is

```text
activity: 3.64899838443 -> 3.6489987233
phi_seed: 0.65 -> 0.123361789085
balanced residual: 1.086865442e-03 -> 1.06740834044e-03
damping = 0.015625
```

This is slightly better than the unbounded step in balanced residual, but the
coupled residual rises from `2.21e-06` to `4.28e-04`. So a bound-only line
search is not yet a satisfactory joint binodal solver. It prevents the worst
phase-fraction collapse, but the next step still needs a real interior/barrier
term or a phase-fraction equation in the outer residual.

## Phase-anchored outer step

The next diagnostic appends one scalar residual to the outer problem:

```text
r_phi = w (phi_seed - phi_anchor),  w = 0.01,
phi_anchor = 0.65.
```

This changes the finite-difference outer Jacobian from `54 x 2` to `55 x 2`.
The accepted full step is

```text
activity: 3.64899838443 -> 3.66109872945
phi_seed: 0.65 -> 0.649504045213
balanced residual: 1.086865442e-03 -> 1.06228203636e-03
damping = 1
```

This is the best of the three one-step outer diagnostics so far in the narrow
sense that it lowers the balanced residual while keeping the phase-fraction
seed near the intended interior value. It is still not a root: the coupled
residual rises from `2.21e-06` to `1.33e-04`. The phase-anchor residual is
therefore a useful regularizer for the outer activity/phase variables, but the
next real solve must iterate a combined parent/activity/phase-state root and
judge acceptance on both lever-rule and coupled residual blocks.

## Iterated phase-anchored outer step

Iterating the same reduced outer step twice gives

```text
residual history:
1.086865442e-03 -> 1.06228203636e-03 -> 1.06079643014e-03

activity:
3.64899838443 -> 3.66109872945 -> 3.66114358739

phi_seed:
0.65 -> 0.649504045213 -> 0.649519696161
```

The second accepted step is heavily damped (`0.015625`) and the diagnostic does
not converge to the requested `1e-6` root tolerance. It confirms that the
phase-anchor regularizer gives a stable reduced outer iteration, but it also
sharpens the remaining failure: the lever-rule block sets the balanced residual
while the coupled block rises to `2.28e-04`.

Thus the next Chapter 5 target should not be another reduced outer activity
step. The residual vector should promote activity, phase fraction, and
cloud/shadow modal state variables into one combined parent-controlled root, so
line search can reject steps that improve the parent lever rule by degrading
the coupled cloud-shadow/modal equations.

## Combined activity/phase-state step

The next diagnostic promotes the reduced activity variable into the same
least-squares unknown vector as the cloud/shadow modal state and parent phase
fraction:

```text
x = [log activity, phase_state, phase_fraction_logit]
unknown size = 31
residual size = 54
jacobian shape = 54 x 31
```

The first Jacobian column is an actual activity derivative: perturbing it
rebuilds the target-activity update before evaluating the augmented
cloud-shadow/modal plus lever-rule residual. The measured column norm is

```text
||J_activity|| = 4.37793919296e-06.
```

With an interval-constrained line search, the accepted step is

```text
activity: 3.66114358739 -> 2.26234945691
max residual: 1.06079643014e-03 -> 1.06070779625e-03
lever residual: 1.06079643014e-03 -> 1.06070779625e-03
coupled residual: 2.28433114287e-04 -> 2.28438973636e-04
damping = 1.220703125e-04
```

This is the first combined parent/activity/phase-state Jacobian for the
external-parent Chapter 5 problem. It is not yet a satisfactory binodal solve:
the accepted step is extremely small, the residual improvement is only
`8.86e-08`, and the phase fraction reported by the augmented state is still on
the boundary. The next combined root must include an interior phase-fraction
equation or barrier directly in this 31-variable residual, otherwise the solver
continues to improve the parent lever rule while accepting boundary phase
fractions.

## Phase-anchored combined step

Appending an interior phase-fraction equation in logit space gives

```text
r_phi = w (logit(phi) - logit(phi_anchor)),
w = 0.01,
phi_anchor = 0.65.
```

This changes the combined residual from `54 x 31` to `55 x 31`. The logit-space
anchor is intentionally stronger than a direct `w(phi - phi_anchor)` term near
the boundary, because the latter has almost zero derivative when the augmented
parent corrector has collapsed to `phi = 0`.

The diagnostic accepts the explicit phase-anchor candidate:

```text
phi: 0 -> 0.65
activity: 3.66114358739 -> 3.66114358739
combined residual: 5.29781255647e+03 -> 1.08438776176e-03
lever residual: 1.06079643014e-03 -> 1.08438776176e-03
coupled residual: 2.28433114287e-04 -> 2.28433114287e-04
```

This is a useful correction to the previous combined step: the residual now
contains an actual interior phase-fraction equation, and the accepted state is
not a boundary phase-fraction state. The tradeoff is also clear. Pulling
`phi` back to `0.65` increases the lever-rule residual relative to the
unanchored combined step (`1.0607e-03 -> 1.0844e-03`). The next root should
therefore use a scaled/block-balanced merit function, not a raw max norm, so
the solver can reduce cloud-shadow/modal, parent lever-rule, and interior phase
constraints together rather than satisfying one block at the expense of the
others.

## Scaled phase-anchored combined merit

The same `55 x 31` residual was then evaluated with separate block scales:

```text
coupled_scale = 2.28433114287e-04
lever_rule_scale = 1.06079643014e-03
phase_anchor_scale = 1
```

This reports a scaled merit rather than only the raw max norm:

```text
scaled residual: 5.29781255647e+03 -> 1.02223926378
phi: 0 -> 0.65
activity: unchanged at 3.66114358739
```

The scaled diagnostic is an improvement in bookkeeping: the post-anchor state
is now interpretable as roughly one lever-scale away from closure, instead of
being compared directly to the huge logit-space boundary residual. It does not
yet improve the physical blocks beyond the explicit anchor candidate:

```text
lever residual: 1.06079643014e-03 -> 1.08438776176e-03
coupled residual: unchanged at 2.28433114287e-04
```

So the current state is clear. The combined residual now has the right blocks
and a block-scaled merit function, but only a one-step diagnostic exists. The
next Chapter 5 solve should iterate this scaled merit and use a line search
that requires acceptable movement in all three block ratios: coupled,
lever-rule, and interior phase fraction.

## Iterated scaled phase-anchored combined root

The one-step scaled merit has now been promoted to an iterated diagnostic over

```text
[log activity, phase_state, phase_fraction_logit].
```

With `max_iterations = 2`, the recorded history is

```text
scaled residual history = 5297.81255647, 1.02223926378, 1
raw residual history    = 5297.81255647, 0.00108438776176, 0.00108438776176
lever residual history  = 0.00106079643014, 0.00108438776176, 0.00108438776176
coupled history         = 0.000228433114287, 0.000228433114287, 0.000228433114287
phase fraction history  = 0, 0.65, 0.65
activity history        = 3.66114358739, 3.66114358739, 3.66114358739
damping history         = 0, 0
converged               = False
```

This is progress in the diagnostic structure, but not yet progress in the
physical root. The first step is still the explicit interior phase-fraction
anchor. The second step only reports the same state under a newly local block
scale, so the scaled merit becomes exactly one residual scale while the
activity, lever-rule block, and coupled cloud-shadow/modal block do not move.

The next correction should therefore tighten the acceptance rule. A useful
candidate must reduce the phase-anchor block and also avoid worsening the
lever-rule and coupled block ratios, or else use a fixed reference scale across
iterations so that the history is a single merit function rather than a sequence
of locally rescaled one-step diagnostics.

## Fixed-reference scaled root

The root-level scaled merit was then changed to keep the first block scales
fixed:

```text
reference_coupled_scale = 2.28433114287e-04
reference_lever_scale   = 1.06079643014e-03
reference_phase_scale   = 1
```

With those fixed scales, the same state gives

```text
fixed-scale residual history = 5297.81255647, 1.02223926378
iteration_count = 1
converged = False
activity history = 3.66114358739, 3.66114358739
phase fraction history = 0, 0.65
lever residual history = 1.06079643014e-03, 1.08438776176e-03
coupled history = 2.28433114287e-04, 2.28433114287e-04
```

This removes the misleading local-rescale step. The earlier iterated diagnostic
reported `5297.81255647 -> 1.02223926378 -> 1`, but the final `1` was only a
new local scale around the already anchored state. Under a fixed reference
scale, there is no second physical improvement. The next actual solver upgrade
is therefore not more outer iteration; it is a fixed-scale line search that
requires a candidate to reduce the root-level merit while controlling the
lever-rule and coupled block ratios.

## Fixed-scale damped-candidate line search

The fixed-reference diagnostic now also evaluates the damped Gauss-Newton
candidates against the same first-step scales. In the current external-parent
case, seven damped candidates remain inside the selected activity interval. The
best one is

```text
damping = 9.765625e-04
fixed-scale merit = 5292.63932718
lever residual = 1.06070326837e-03
coupled residual = 2.28247775411e-04
```

This explains the conflict. The damped Gauss-Newton candidate slightly improves
the physical lever-rule and coupled blocks relative to the zero-damping anchor
state:

```text
anchor lever residual = 1.08438776176e-03
candidate lever residual = 1.06070326837e-03
anchor coupled residual = 2.28433114287e-04
candidate coupled residual = 2.28247775411e-04
```

but it barely moves the huge phase-anchor residual from the boundary state, so
its fixed-scale merit remains `5292.63932718` rather than `1.02223926378`. The
current line-search outcome is therefore

```text
zero_damping_anchor_preferred_to_damped_candidates
```

The next solver should not just choose between the pure anchor and the raw
Gauss-Newton step. It needs a staged or constrained merit: first restore the
interior phase fraction, then restart the Gauss-Newton correction from that
interior state with fixed scales and explicit non-worsening conditions on the
lever-rule and coupled blocks.

## Staged interior restart and second-attempt stall

The staged diagnostic now explicitly separates the two operations:

1. Apply the zero-damping phase anchor to move from the boundary state to
   `phi = 0.65`.
2. Restart a combined Gauss-Newton step from that interior state.
3. Attempt a second interior restart only if the previous restart accepted a
   positive-damping candidate satisfying the physical non-worsening rule.

The measured result is

```text
stage_count = 2
interior_restart_iteration_count = 2
anchor_stage_final_scaled_residual = 1.02223926378
interior_restart_initial_phase_fraction = 0.65
interior_restart_initial_coupled_residual = 2.28433114287e-04
interior_restart_accepted_damping = 1.953125e-03
staged_scaled_residual_history = 5297.81255647, 1.02223926378, 0.999017839887
lever residual history = 1.06079643014e-03, 1.08438776176e-03, 1.08332271935e-03
coupled history = 2.28433114287e-04, 2.28433114287e-04, 2.27989382729e-04
converged = False
```

The first restart stage rejects zero damping and accepts the best positive
damping candidate satisfying the physical non-worsening rule:

```text
restart_line_search_outcome_history =
  positive_candidate_satisfies_physical_nonworsening,
  no_positive_restart_candidate_in_interval
restart_positive_candidate_count_history = 8, 0
restart_interval_stall_side_history =
  below_activity_interval,
  below_activity_interval
restart_out_of_interval_candidate_count_history = 9, 17
restart_below_interval_candidate_count_history = 9, 17
restart_above_interval_candidate_count_history = 0, 0
restart_nearest_out_of_interval_damping_history =
  3.90625e-03,
  1.52587890625e-05
restart_nearest_out_of_interval_log_activity_history =
  0.0566416096844,
  0.672218388866
restart_nearest_out_of_interval_boundary_gap_history =
  0.619707448593,
  0.00413066941108
restart_best_positive_damping_history = 1.953125e-03, nan
restart_best_positive_scaled_residual_history = 0.999017839887, inf
restart_best_positive_lever_rule_residual_history = 1.08332271935e-03, nan
restart_best_positive_coupled_residual_history = 2.27989382729e-04, nan
```

This is the first actual movement of the staged combined root after the
interior phase repair. It is still far from a closed binodal: the lever residual
is only slightly improved relative to the anchor state, and the root remains
unconverged. The second restart attempt is now diagnosed as a lower
activity-interval stall rather than a numerical convergence step: after the
first accepted positive-damping move, all seventeen tested positive damping
candidates fall below the selected continuation interval. The nearest rejected
candidate is only `0.00413066941108` in log-activity below the lower boundary,
so the next corrector should not blindly repeat the same local restart. It
should switch to the lower adjacent activity interval, enlarge/reparameterize
the continuation coordinate, or solve the parent/activity/phase variables with
a trust-region constraint that can move along the lower interval boundary while
preserving the physical non-worsening rule.

## Relaxed lower-boundary restart

To test whether the lower-boundary stall is a true physical obstruction or just
a continuation-interval obstruction, the staged diagnostic now accepts a small
log-activity relaxation. With `activity_interval_relaxation = 0.005`, the
second restart attempt includes the nearest lower-side candidate whose
unrelaxed boundary gap was `0.00413066941108`.

The relaxed result is

```text
relaxed_stage_count = 3
relaxed_interior_restart_iteration_count = 2
relaxed_activity_interval_relaxation = 0.005
relaxed_staged_scaled_residual_history =
  5297.81255647, 1.02223926378, 0.999017839887, 0.999992189658
relaxed_lever_rule_residual_history =
  1.06079643014e-03, 1.08438776176e-03, 1.08332271935e-03,
  1.08331425823e-03
relaxed_coupled_residual_history =
  2.28433114287e-04, 2.28433114287e-04, 2.27989382729e-04,
  2.27985891378e-04
relaxed_accepted_damping_history =
  0, 1.953125e-03, 1.52587890625e-05
relaxed_restart_line_search_outcome_history =
  positive_candidate_satisfies_physical_nonworsening,
  positive_candidate_satisfies_physical_nonworsening
relaxed_restart_positive_candidate_count_history = 8, 1
```

The second relaxed step is tiny, but it lowers both physical blocks:

```text
lever:  1.08332271935e-03 -> 1.08331425823e-03
coupled: 2.27989382729e-04 -> 2.27985891378e-04
```

The local scaled merit rises from `0.999017839887` to `0.999992189658` because
the second restart uses a new local scale, so the reliable comparison here is
the lever-rule and coupled residuals. This confirms that the strict second-step
failure was an activity-continuation boundary issue, not a proof that the
combined parent/activity/phase residual has no further physical descent
direction. The next solver should turn this diagnostic into a principled lower
adjacent-interval continuation or boundary trust-region corrector.

## Automatic nearest-boundary policy

The same relaxed step is now available as an automatic policy rather than a
manually chosen relaxation. With
`activity_interval_relaxation_policy = nearest_boundary_gap` and
`max_activity_interval_relaxation = 0.005`, the staged root keeps strict
in-interval behavior unless the nearest rejected boundary candidate is within
the allowed relaxation radius.

For the current parent state, the automatic policy records

```text
auto_activity_interval_relaxation_policy = nearest_boundary_gap
auto_max_activity_interval_relaxation = 0.005
auto_activity_interval_relaxation_used_history =
  0, 0.00413066941108
auto_restart_adjacent_interval_index_history =
  -1, 1
auto_restart_candidate_in_adjacent_interval_history =
  False, True
auto_stage_count = 3
auto_restart_line_search_outcome_history =
  positive_candidate_satisfies_physical_nonworsening,
  positive_candidate_satisfies_physical_nonworsening
auto_restart_positive_candidate_count_history = 8, 1
auto_final_scaled_max_abs_residual = 0.999992189658
auto_final_lever_rule_residual = 1.08331425823e-03
auto_final_coupled_residual = 2.27985891378e-04
```

This reproduces the manually relaxed result while using exactly the measured
nearest lower-boundary gap as the relaxation. The new adjacent-interval audit
also identifies the relaxed second-step candidate as belonging to tangent
interval `1`, immediately adjacent to the current interval `2`. The next
implementation step is therefore concrete: re-evaluate the second-step update
through interval `1` and continue the parent/activity/phase solve on that lower
adjacent interval, rather than accepting it as a controlled out-of-interval
candidate of interval `2`.

## Adjacent-interval re-evaluation

The relaxed second-step candidate is now also re-evaluated with the target
activity update built from the lower adjacent tangent interval `1`. This is a
stricter diagnostic than merely checking that the candidate log-activity lies
inside interval `1`.

The measured adjacent-interval replay is

```text
auto_restart_adjacent_interval_index_history = -1, 1
auto_restart_candidate_in_adjacent_interval_history = False, True
auto_restart_adjacent_interval_reevaluated_history = False, True
auto_restart_adjacent_interval_lever_rule_residual_history =
  nan, 1.08331425823e-03
auto_restart_adjacent_interval_coupled_residual_history =
  nan, 3.61984801245e-01
auto_restart_adjacent_interval_residual_delta_history =
  nan, 3.61756815354e-01
```

This is a useful negative result. The lever-rule residual is unchanged at the
reported precision, but the coupled residual becomes large when the same state
is evaluated through interval `1`. Therefore the lower-adjacent interval route
cannot be implemented by simply re-labeling the relaxed interval-`2` candidate
as an interval-`1` point. A real adjacent-interval continuation must rebuild
the update from interval `1` and then run a corrector on the phase-state
variables for that interval.

## Adjacent-interval corrective step

The next diagnostic starts exactly that interval-`1` correction from the
re-evaluated state. It constructs a scaled phase-anchored combined
Gauss-Newton step using the interval-`1` update and the same parent and phase
anchor.

The measured result is

```text
auto_restart_adjacent_interval_corrected_history = False, True
auto_restart_adjacent_interval_corrected_lever_rule_residual_history =
  nan, 1.08331425823e-03
auto_restart_adjacent_interval_corrected_coupled_residual_history =
  nan, 3.61984801245e-01
auto_restart_adjacent_interval_corrected_damping_history =
  nan, 0
```

This is another negative but useful result. The interval-`1` scaled corrector
does run, but its accepted damping is zero, so it cannot reduce the large
interval-`1` coupled residual from this inherited interval-`2` state. The next
continuation attempt therefore needs a different interval-`1` seed, likely by
starting from the interval-`1` endpoint or predictor state and then imposing
the external parent/phase constraint, rather than transplanting the already
corrected interval-`2` state.

## Adjacent-interval native seeded step

The staged diagnostic now also tries that different seed. When the relaxed
interval-`2` restart candidate falls into adjacent interval `1`, it rebuilds
the target-activity predictor-corrected cloud-shadow/modal state from interval
`1` itself, then applies the same external parent and phase anchor through the
scaled combined activity/phase-state step.

The measured result is

```text
auto_restart_adjacent_interval_seeded_history = False, True
auto_restart_adjacent_interval_seeded_lever_rule_residual_history =
  nan, 7.16374026601e-04
auto_restart_adjacent_interval_seeded_coupled_residual_history =
  nan, 1.08810627353e-06
auto_restart_adjacent_interval_seeded_damping_history =
  nan, 0
```

This changes the diagnosis. The lower-adjacent route is not intrinsically
bad; the inherited interval-`2` state was the bad seed. Rebuilding the
interval-`1` state from its own predictor-corrected branch reduces the coupled
residual from `3.61984801245e-01` to `1.08810627353e-06`, even though the
outer scaled step still accepts zero damping. The remaining open part is now
narrower: turn this interval-native seed into the accepted continuation state
and solve the residual lever-rule mismatch, rather than trying to repair the
transplanted interval-`2` state.

## Promoted adjacent native seed

The staged root now promotes the interval-native seeded state when it improves
both physical residual blocks relative to the relaxed interval-`2` restart
candidate. This is a physical-residual acceptance rule, not a local scaled
merit rule.

The measured promoted result is

```text
auto_restart_adjacent_interval_seeded_promoted_history = False, True
auto_final_scaled_max_abs_residual = 1
auto_final_lever_rule_residual = 7.16374026601e-04
auto_final_coupled_residual = 1.08810627353e-06
```

Before promotion, the automatic relaxed final residuals were
`1.08331425823e-03` for the lever-rule block and `2.27985891378e-04` for the
coupled block. Promotion therefore closes the coupled cloud-shadow/modal
residual by roughly two additional orders of magnitude and also improves the
external-parent lever-rule residual. The remaining Chapter 5 task is now a
lever-rule closure problem on the promoted lower-adjacent branch: adjust the
phase fraction or parent/activity continuation so the `7.16e-04` mismatch is
removed without losing the `1e-06` coupled closure.

## Phase-only lever-rule closure on the promoted branch

The promoted lower-adjacent state now also runs the analytic phase-only
lever-rule minimizer. This keeps the cloud/shadow state fixed, so the coupled
cloud-shadow/modal residual is unchanged, and solves the best least-squares
phase fraction for reconstructing the external parent from the two phase
length distributions.

The measured result is

```text
auto_restart_adjacent_interval_phase_optimized_history = False, True
auto_restart_adjacent_interval_phase_optimized_fraction_history =
  nan, 0.999999999999
auto_restart_adjacent_interval_phase_optimized_lever_rule_residual_history =
  nan, 7.13731586536e-04
auto_restart_adjacent_interval_phase_optimized_coupled_residual_history =
  nan, 1.08810627353e-06
auto_final_lever_rule_residual = 7.13731586536e-04
auto_final_coupled_residual = 1.08810627353e-06
```

This is a narrow negative result. The phase-only optimum is essentially the
shadow-phase endpoint (`phi -> 1`), and even that only lowers the lever-rule
block from `7.16374026601e-04` to `7.13731586536e-04`. Therefore the remaining
lever-rule mismatch is not a free phase-fraction problem. The external parent
is still slightly outside the promoted lower-adjacent tie-line segment, so the
next correction must move the activity/parent continuation or the phase-state
branch itself while preserving the `1e-06` coupled closure.

## Local activity probe on the promoted branch

The next diagnostic tests whether a small activity displacement along the
lower-adjacent interval can reduce the remaining external-parent lever-rule
mismatch. The probe evaluates three log-activity points in the adjacent
interval, using interval-native seeds and the same phase-only lever-rule
minimizer.

The measured result is

```text
auto_restart_adjacent_interval_activity_probe_history = False, True
auto_restart_adjacent_interval_activity_probe_count_history = 0, 3
auto_restart_adjacent_interval_activity_probe_best_activity_history =
  nan, 1.95857739115
auto_restart_adjacent_interval_activity_probe_best_lever_rule_residual_history =
  nan, 7.13731586536e-04
auto_restart_adjacent_interval_activity_probe_best_coupled_residual_history =
  nan, 1.08810627353e-06
auto_restart_adjacent_interval_activity_probe_best_phase_fraction_history =
  nan, 0.999999999999
```

The best local activity probe is the already-promoted activity. Thus a small
activity displacement inside this adjacent interval does not remove the
lever-rule mismatch. Together with the phase-only endpoint result, this points
to a larger continuation issue: the external parent is not on the local
lower-adjacent tie-line segment. The next useful step is a broader
parent/activity continuation or a re-targeted parent on the lower-adjacent
branch, not another infinitesimal activity or phase-fraction retry.

## Broad adjacent-interval activity scan

The local activity probe was then widened to a five-point scan over the whole
lower-adjacent activity interval. Each activity point is rebuilt from
interval-native seeds, corrected with the same targeted phase-state solver,
and then passed through the phase-only lever-rule minimizer. The scan is
diagnostic only: it does not replace the accepted branch state.

The measured result is

```text
auto_restart_adjacent_interval_activity_scan_history = False, True
auto_restart_adjacent_interval_activity_scan_count_history = 0, 5
auto_restart_adjacent_interval_activity_scan_best_activity_history =
  nan, 1.29330070365
auto_restart_adjacent_interval_activity_scan_best_lever_rule_residual_history =
  nan, 7.13718848032e-04
auto_restart_adjacent_interval_activity_scan_best_coupled_residual_history =
  nan, 1.94128271147e-06
auto_restart_adjacent_interval_activity_scan_best_phase_fraction_history =
  nan, 0.999999999999
```

This is another negative result, but sharper than the local probe. Moving the
activity across the adjacent interval improves the lever-rule residual only
microscopically, from `7.13731586536e-04` to `7.13718848032e-04`, while the
coupled residual worsens from `1.08810627353e-06` to `1.94128271147e-06`.
The optimum again sits at the shadow-phase endpoint. Therefore the remaining
lever-rule mismatch is not a local or interval-wide scalar activity problem.
The next Chapter 5 step should introduce a parent-family or parent-retargeting
continuation on the lower-adjacent branch, while keeping the coupled residual
near the current `1e-06` scale.

## Lower-adjacent parent retarget projection

The broad scan also defines the nearest retargeted parent on the resolved
lower-adjacent branch. This is not accepted as the original-parent solution.
It asks the inverse question: if the phase states and phase fraction are kept
at the best scanned lower-adjacent point, how far must the parent distribution
move before the lever rule closes exactly?

The measured result is

```text
auto_restart_adjacent_interval_parent_retarget_history = False, True
auto_restart_adjacent_interval_parent_retarget_best_activity_history =
  nan, 1.29330070365
auto_restart_adjacent_interval_parent_retarget_phase_fraction_history =
  nan, 0.999999999999
auto_restart_adjacent_interval_parent_retarget_required_shift_history =
  nan, 7.13718848032e-04
auto_restart_adjacent_interval_parent_retargeted_lever_rule_residual_history =
  nan, 0
auto_restart_adjacent_interval_parent_retarget_coupled_residual_history =
  nan, 1.94128271147e-06
```

Thus the lower-adjacent branch can close the lever rule only after replacing
the external parent by a nearby parent displaced by `7.13718848032e-04` in
maximum normalized length-fraction norm. The lever rule is then zero by
construction, while the coupled residual remains at the best scanned value.
This gives the next finite-dimensional target: follow a lower-adjacent
parent-family continuation whose parent shift starts at this measured vector,
then solve back toward the original parent without losing the `1e-06` coupled
closure.

## Fixed-state parent homotopy endpoint check

The retarget projection now also records a five-point parent homotopy between
the retargeted lower-adjacent parent and the original external parent while
holding the best scanned lower-adjacent phase state fixed. This is not a
continuation solve; it is an endpoint sanity check for the next solve.

The measured result is

```text
auto_restart_adjacent_interval_parent_homotopy_history = False, True
auto_restart_adjacent_interval_parent_homotopy_count_history = 0, 5
auto_restart_adjacent_interval_parent_homotopy_retarget_lever_rule_residual_history =
  nan, 0
auto_restart_adjacent_interval_parent_homotopy_original_lever_rule_residual_history =
  nan, 7.13718848032e-04
auto_restart_adjacent_interval_parent_homotopy_max_coupled_residual_history =
  nan, 1.94128271147e-06
```

As expected, the fixed-state homotopy has zero lever residual at the retargeted
parent and returns to the full `7.13718848032e-04` residual at the original
parent; the coupled residual is unchanged because the phase state is fixed.
Therefore the next nontrivial calculation must be a true parent-family
continuation in which activity, phase fraction, and phase-state variables move
with the parent homotopy parameter.

## Parent-homotopy corrector replay

The fixed-state homotopy was then replayed through the existing scaled
combined activity/phase-state corrector at five homotopy parameters. This is a
minimal continuation attempt: each homotopy parent is fed to the same
lower-adjacent best scanned activity and state as a local corrector seed.

The measured result is

```text
auto_restart_adjacent_interval_parent_homotopy_continuation_history = False, True
auto_restart_adjacent_interval_parent_homotopy_continuation_count_history = 0, 5
auto_restart_adjacent_interval_parent_homotopy_continuation_max_parameter_history =
  nan, 1
auto_restart_adjacent_interval_parent_homotopy_continuation_original_lever_rule_residual_history =
  nan, 7.13718848032e-04
auto_restart_adjacent_interval_parent_homotopy_continuation_original_coupled_residual_history =
  nan, 1.94128271147e-06
```

This attempt reaches the original-parent endpoint, but it does not reduce the
original-parent lever-rule residual relative to the fixed-state endpoint. The
current single-step corrector therefore behaves like a replay/evaluation at
this seed rather than a genuine parent-family branch solve.

## Parent-homotopy state-reuse replay

The next replay reuses the accepted activity, phase fraction, and phase-state
vector from one parent-homotopy point as the initial seed for the next point.
This tests whether the failure above is caused merely by restarting every
homotopy point from the same best scanned state.

The measured result is

```text
auto_restart_adjacent_interval_parent_homotopy_reuse_history = False, True
auto_restart_adjacent_interval_parent_homotopy_reuse_count_history = 0, 5
auto_restart_adjacent_interval_parent_homotopy_reuse_max_parameter_history =
  nan, 1
auto_restart_adjacent_interval_parent_homotopy_reuse_original_lever_rule_residual_history =
  nan, 7.13718848032e-04
auto_restart_adjacent_interval_parent_homotopy_reuse_original_coupled_residual_history =
  nan, 1.94128271147e-06
```

State reuse also reaches the original-parent endpoint but gives the same
residuals as the restart replay. Thus the current corrector is insensitive to
this parent-homotopy direction at the accepted lower-adjacent seed. The next
useful calculation is no longer another replay, but a sensitivity/Jacobian
diagnostic: measure the parent-homotopy residual derivative and the
state-variable Jacobian rank to see why the lever-rule block cannot be reduced
along this branch.

## Parent-homotopy sensitivity and lever-Jacobian rank

The sensitivity diagnostic finite-differences the lever-rule block at the
best scanned lower-adjacent state. It compares the parent-homotopy forcing
from the retargeted parent to the original parent with the local Jacobian of
the lever residual with respect to the current unknown vector
`(log activity, phase state, phase logit)`.

The measured result is

```text
auto_restart_adjacent_interval_parent_homotopy_sensitivity_history = False, True
auto_restart_adjacent_interval_parent_homotopy_parent_derivative_norm_history =
  nan, 7.13718848032e-04
auto_restart_adjacent_interval_parent_homotopy_lever_jacobian_rank_history =
  0, 9
auto_restart_adjacent_interval_parent_homotopy_lever_jacobian_column_norm_history =
  nan, 0.114407750212
auto_restart_adjacent_interval_parent_homotopy_projected_residual_history =
  nan, 1.95156391047e-18
```

This changes the diagnosis. The lever-rule block is not linearly unreachable:
projecting the original-parent lever residual onto the local lever Jacobian
reduces it to numerical zero. The failure of the current corrector therefore
comes from the coupled cloud-shadow/modal block, the phase-anchor block, or
the block-scaled merit/line-search acceptance, not from the lever rule alone.
The next solver should use a constrained or block-eliminated predictor:
first move in a lever-nullifying direction, then project back onto the coupled
cloud-shadow/modal manifold, rather than asking the existing single-step
scaled merit to discover that direction by itself.
