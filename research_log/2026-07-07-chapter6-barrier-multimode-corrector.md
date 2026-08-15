# Chapter 6: feasibility-barrier multimode corrector

## Question

The `P2,P4,P6` multimode corrector improved the simultaneous count/ODF route,
but the earlier split iteration exposed the key numerical hazard: fixed-ODF
count roots can run into the excluded-cell feasibility boundary. The next
solver-level question is whether the multimode simultaneous corrector can carry
an explicit remaining-cell feasibility margin while continuing to reduce the
coupled residual.

## Method

I added
`solve_chapter6_effective_excluded_cell_pair_matrix_barrier_multimode_corrector`.
It keeps the same state as the multimode corrector:

```text
[log cloud_total,
 log shadow_count_l,
 cloud a_lm,
 shadow a_lm]
```

with `m = 2,4,6`, but the line search now evaluates the minimum remaining-cell
fraction across cloud and shadow:

```text
min_alpha (total_lattice_cells_alpha - total_pair_excluded_cells_alpha)
          / total_lattice_cells_alpha
```

Candidate steps are accepted only if this fraction stays above a prescribed
`feasibility_margin_floor`. The current diagnostic uses
`feasibility_margin_floor = 0.05` and `barrier_weight = 0.1`, and records both
the residual target and the remaining-cell fraction history.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter6_arbitrary_orientation_entropy_closure.py
```

The barrier block reports:

```text
solver_kind=pair_matrix_cloud_shadow_barrier_multimode_corrector
mode_degrees=2,4,6
iterations=10
converged=0
initial_max_abs_residual=0.365004460162
final_max_abs_residual=1.13836147957e-05
initial_max_phase_residual=0.365004460162
final_max_phase_residual=1.13836147957e-05
initial_max_shadow_stationarity_residual=0.00646074751407
final_max_shadow_stationarity_residual=7.49301443337e-07
scaled_residual_history=1,0.999878498761,0.506099303417,0.125227418709,0.0467050738942,0.0171990992267,0.006329413372,0.00232893606237,0.000856874689282,0.000315250897303,0.00011597751525
raw_residual_history=0.365004460162,0.364960111668,0.184728503032,0.0202668614356,0.00138578286978,0.000162036293723,8.51598553941e-05,5.11094758604e-05,3.09313409055e-05,1.87409423553e-05,1.13836147957e-05
barrier_objective_history=1,0.999878498761,0.506099303417,0.125227418709,0.0467050738942,0.0171990992267,0.006329413372,0.00232893606237,0.000856874689282,0.000315250897303,0.00011597751525
remaining_cell_fraction_history=0.914513219287,0.914523391566,0.947068714274,0.967345967726,0.98010335216,0.987884877863,0.992631017501,0.995522668205,0.997281473105,0.998350064715,0.998998881528
min_remaining_cell_fraction=0.914513219287
feasibility_margin_floor=0.05
barrier_weight=0.1
corrected_cloud_counts=0.0164714411425,0.00549048038085
corrected_shadow_counts=0.0164715335283,0.00549077293039
corrected_cloud_mode_strengths=0.00183697548424,0.00594130862174,0.0243561358399;-0.00274997309737,-0.00899129099259,-0.0367783337769
corrected_shadow_mode_strengths=0.497016679499,0.477848641155,0.339744479136;8.86781678702,-4.79614163428,1.95277567469
next_problem=continue_barrier_multimode_branch_over_parent_or_activity
```

The targeted regression is:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter6_entropy.py -k "barrier_multimode_corrector"
```

It verifies that the barrier corrector improves the unconstrained six-step
multimode result, keeps all recorded remaining-cell fractions above the
feasibility floor, and lowers the barrier objective.

## Interpretation

This is the strongest simultaneous Chapter 6 corrector so far:

```text
P2-only simultaneous residual          = 1.81731980976e-04
P2/P4/P6 simultaneous residual         = 8.51598553941e-05
barrier P2/P4/P6 residual              = 1.13836147957e-05
barrier shadow stationarity residual   = 7.49301443337e-07
minimum remaining-cell fraction        = 0.914513219287
```

It nearly reaches the split-corrector scale while keeping a recorded feasibility
margin. Unlike the split iteration, it does not alternate between a fixed-ODF
count root and a fixed-count ODF correction; counts and ODF modes remain in one
state vector.

The current result is still a local corrector, not a phase diagram. The very
small corrected counts show that this diagnostic moved toward a dilute feasible
state. The next step is therefore continuation over parent density or activity:
use this barrier multimode corrector as the local Newton block, but constrain or
parameterize the continuation so the branch stays attached to the physical
cloud/shadow state rather than only minimizing the local residual at one point.
