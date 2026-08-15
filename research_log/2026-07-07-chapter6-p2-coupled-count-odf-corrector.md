# Chapter 6: P2 coupled count/ODF corrector

## Question

The stationarity-corrected split iteration showed a useful boundary: alternating
between a fixed-ODF count root and a fixed-count ODF correction lowers the
coupled residual, but the next fixed-ODF count root can leave the excluded-cell
feasible domain. The next theoretical step is therefore to put count variables
and ODF variables into one residual system.

## Method

I added
`solve_chapter6_effective_excluded_cell_pair_matrix_p2_coupled_corrector`.
It is a finite-dimensional simultaneous corrector with state

```text
[log cloud_total,
 log shadow_count_l,
 cloud P2 Boltzmann strengths,
 shadow P2 Boltzmann strengths]
```

The ODF ansatz is

```text
f_l(mu) proportional to exp[a_l P2(mu)]
```

and the residual is the same Chapter 6 coupled ledger used elsewhere:

```text
pressure equality
length-resolved chemical-potential equality
cloud ODF Euler stationarity residual
shadow ODF Euler stationarity residual
```

The solver uses a finite-difference Jacobian and scaled least-squares line
search. Scaling is blockwise by the initial phase, cloud-stationarity, and
shadow-stationarity residuals, so this diagnostic checks whether all blocks can
enter one descent target rather than being solved in separate split steps.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter6_arbitrary_orientation_entropy_closure.py
```

The P2-coupled block reports:

```text
solver_kind=pair_matrix_cloud_shadow_p2_coupled_corrector
iterations=6
converged=0
initial_max_abs_residual=0.365004460162
final_max_abs_residual=0.000181731980976
initial_max_phase_residual=0.365004460162
final_max_phase_residual=0.000181731980976
initial_max_shadow_stationarity_residual=0.00646074751407
final_max_shadow_stationarity_residual=0.000113129343682
scaled_residual_history=1,0.999977236124,0.996447813987,0.566908962626,0.210749437587,0.0775646227785,0.0285430017222
raw_residual_history=0.365004460162,0.364994481592,0.36367570662,0.195024541391,0.0227628379826,0.000962904133734,0.000181731980976
corrected_cloud_counts=0.190930381482,0.063643460494
corrected_shadow_counts=0.190932248109,0.0636923901353
corrected_cloud_p2_strengths=-0.00981944681812,0.0147169342164
corrected_shadow_p2_strengths=0.544745352934,4.7062002645
next_problem=extend_p2_corrector_to_multimode_constrained_newton
```

The targeted regression is:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter6_entropy.py -k "p2_coupled_corrector"
```

It verifies that the corrector updates counts and ODF parameters together,
keeps counts positive, reduces the phase residual, reduces the shadow
stationarity residual, and lowers the scaled residual target.

## Interpretation

This is the first Chapter 6 solve in which phase counts and ODF parameters are
corrected by the same least-squares residual. It is weaker numerically than the
best split iteration in this small case: the split route reaches
`3.37201087852e-06` before the next root fails, while the P2-coupled route
reaches `1.81731980976e-04` in six accepted iterations. That is expected,
because the coupled route is restricted to one `P2` strength per length and is
not yet a full arbitrary-ODF Newton method.

The useful theoretical point is different: the residual now has the right shape
for a simultaneous Chapter 6 closure. The next step should extend the ODF state
from `P2` to a small even-Legendre basis, for example `P2,P4,P6`, and then add
the same positivity, normalization, and excluded-cell feasibility controls used
by the split diagnostic. At that point the arbitrary-orientation entropy problem
can be treated as one constrained root/least-squares system rather than as
separate phase and stationarity subproblems.
