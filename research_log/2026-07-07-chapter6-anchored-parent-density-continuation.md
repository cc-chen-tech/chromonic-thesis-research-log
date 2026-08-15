# Chapter 6: anchored parent-density continuation

## Question

The anchored barrier multimode corrector fixed the previous count-collapse
failure at one cloud-shadow state. The remaining Chapter 6 question is whether
that local block can be used as the start of a parent-density continuation,
rather than remaining a single-point residual minimizer.

## Method

I added
`continue_chapter6_effective_excluded_cell_pair_matrix_anchored_barrier_parent_density`.
For each prescribed parent-density scale factor, it calls the anchored
`P2,P4,P6` barrier corrector. The first point uses the supplied cloud/shadow
counts and mode strengths. Subsequent points use the previous corrected ODF
mode strengths and previous corrected shadow composition as the predictor,
rescaled to the next parent-density target.

The branch state is therefore:

```text
parent_density_scale -> anchored local corrector
previous corrected modes/composition -> next predictor
```

Each point still enforces:

```text
min remaining-cell fraction >= feasibility_margin_floor
min total-count fraction >= minimum_total_count_fraction
```

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter6_arbitrary_orientation_entropy_closure.py
```

The parent-density continuation block reports:

```text
solver_kind=pair_matrix_cloud_shadow_anchored_barrier_parent_density_continuation
parent_density_scale_factors=1,1.05
initial_max_abs_residuals=0.365004460162,0.0529838799844
final_max_abs_residuals=1.14038205972e-05,1.21815774826e-06
max_final_abs_residual=1.14038205972e-05
final_cloud_total_counts=1.75782848423,1.8414778129
final_shadow_total_counts=1.75781715321,1.84147747909
min_total_count_fraction=0.429355681001
minimum_total_count_fraction=0.25
min_remaining_cell_fraction=0.914513219287
feasibility_margin_floor=0.05
point_iterations=10,10
point_converged=0,0
next_problem=extend_anchored_parent_density_continuation_to_cloud_shadow_binodal
```

The targeted regression is:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter6_entropy.py -k "parent_density_continuation_tracks_branch"
```

It verifies that the branch contains both scale points, each point lowers its
raw residual, the maximum final residual remains below `2e-5`, total counts
increase with the parent-density scale, and both the total-count and
remaining-cell floors remain satisfied.

## Interpretation

This is the first Chapter 6 continuation step built on the arbitrary-ODF
pair-matrix entropy rather than on a fixed-ODF or aligned-cylinder reduction.
The second point starts much closer to closure because the predictor carries
the corrected modes and composition from the first point:

```text
scale 1.00 final residual = 1.14038205972e-05
scale 1.05 final residual = 1.21815774826e-06
```

This is still not a full cloud-shadow binodal. The density scale is prescribed
externally, the point correctors hit the current iteration cap, and the branch
has not yet solved for cloud/shadow identities, lever rule, or endpoint
conditions. The concrete next step is to turn this prescribed-scale
continuation into a binodal continuation where parent density, phase fraction,
pressure equality, chemical-potential equality, and ODF stationarity are solved
in one continuation system.
