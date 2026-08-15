# Chapter 6: anchored barrier multimode corrector

## Question

The feasibility-barrier `P2,P4,P6` simultaneous count/ODF corrector reduced the
raw coupled residual to the `1e-5` scale, but it did so by moving the two phases
to very small cylinder counts. That is a mathematically feasible local residual
minimum, not yet a physical cloud-shadow branch. The next question is whether
the same multimode residual can be improved while staying attached to the
initial cloud/shadow count scale.

## Method

I added
`solve_chapter6_effective_excluded_cell_pair_matrix_anchored_barrier_multimode_corrector`.
It uses the same finite-dimensional state as the barrier corrector:

```text
[log cloud_total,
 log shadow_count_l,
 cloud a_lm,
 shadow a_lm]
```

with even Legendre modes `m = 2,4,6`. The Newton least-squares vector still
contains pressure equality, length-resolved chemical-potential equality, and
cloud/shadow ODF stationarity residuals. The new ingredient is a log-total-count
anchor:

```text
sqrt(w) log(N_cloud / N_cloud0)
sqrt(w) log(N_shadow / N_shadow0)
```

and the line search rejects candidate steps unless both constraints hold:

```text
min remaining-cell fraction >= feasibility_margin_floor
min(N_cloud/N_cloud0, N_shadow/N_shadow0) >= minimum_total_count_fraction
```

The current diagnostic uses:

```text
feasibility_margin_floor = 0.05
minimum_total_count_fraction = 0.25
count_anchor_weight = 0.05
```

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter6_arbitrary_orientation_entropy_closure.py
```

The anchored barrier block reports:

```text
solver_kind=pair_matrix_cloud_shadow_anchored_barrier_multimode_corrector
mode_degrees=2,4,6
iterations=10
converged=0
initial_max_abs_residual=0.365004460162
final_max_abs_residual=1.14038205972e-05
initial_cloud_total_count=1.8
final_cloud_total_count=1.75782848423
initial_shadow_total_count=1.75
final_shadow_total_count=1.75781715321
total_count_fraction_history=1,0.999893683467,0.651699706387,0.429355681001,0.475704640337,0.52073497418,0.714803064563,0.837484948462,0.979320293172,0.976571380101,0.97657138013
min_total_count_fraction=0.429355681001
minimum_total_count_fraction=0.25
remaining_cell_fraction_history=0.914513219287,0.914523313522,0.946875610521,0.9653130024,0.961634166386,0.958064710061,0.942815078362,0.933312148452,0.922451907011,0.922666063524,0.922666063522
min_remaining_cell_fraction=0.914513219287
feasibility_margin_floor=0.05
count_anchor_weight=0.05
scaled_residual_history=1,0.999877811509,0.503021067659,0.054753968629,0.0486319789565,0.0429542594453,0.0220569087603,0.011237783609,0.0108337419309,0.00723365626079,0.00723365626079
raw_residual_history=0.365004460162,0.364959860818,0.183604933251,0.0199854427611,0.0177508892256,0.0156784962805,0.0080508700749,0.00410184113961,0.000135318032752,1.1403820686e-05,1.14038205972e-05
anchored_objective_history=1,0.99987781262,0.521298502156,0.124553312055,0.102268144335,0.0840973263766,0.0324944430857,0.0139379148646,0.0108582769843,0.00726275162212,0.00726275162206
corrected_cloud_counts=1.31837136318,0.439457121058
corrected_shadow_counts=1.31836138942,0.43945576379
corrected_cloud_mode_strengths=0.00747303164506,-0.0331162060753,0.0511979116675;-0.0106448225464,0.049738181592,-0.0772914950135
corrected_shadow_mode_strengths=0.228747080001,-0.152864570401,-0.0281693541187;-0.342040065227,0.220107729114,0.109401171075
next_problem=continue_anchored_barrier_branch_over_parent_density
```

The targeted regression is:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter6_entropy.py -k "anchored_barrier_corrector"
```

It verifies that the anchored corrector lowers the raw residual, keeps the
cloud and shadow total counts above `25%` of the starting totals, maintains the
remaining-cell feasibility floor, and lowers the anchored objective.

## Interpretation

This is a useful correction to the previous barrier result:

```text
unanchored barrier residual       = 1.13836147957e-05
unanchored final cloud total      = 0.0219619215234
unanchored final shadow total     = 0.0219623064587

anchored barrier residual         = 1.14038205972e-05
anchored final cloud total        = 1.75782848423
anchored final shadow total       = 1.75781715321
anchored min total-count fraction = 0.429355681001
```

The anchored solve keeps essentially the same residual scale as the unanchored
solve while preventing the low-density collapse. That makes it a better local
Newton block for the Chapter 6 arbitrary-orientation coexistence problem.

This is still not the full Chapter 6 solution. It is a local anchored
finite-dimensional closure. The next theoretical/numerical step is to continue
this anchored branch over parent density and check whether the cloud-shadow
identity, count scale, ODF modes, chemical-potential equality, and pressure
equality remain coherent along a physical branch.
