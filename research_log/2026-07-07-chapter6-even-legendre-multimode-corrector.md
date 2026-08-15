# Chapter 6: even-Legendre multimode count/ODF corrector

## Question

The P2 coupled corrector put cloud/shadow counts and one ODF amplitude per
length into the same least-squares residual. That was the right solver shape,
but it still restricted the arbitrary-orientation ODF to one mode. The next
question is whether adding stable even Legendre modes can improve the same
simultaneous count/ODF closure.

## Method

I added
`solve_chapter6_effective_excluded_cell_pair_matrix_multimode_coupled_corrector`.
The state is

```text
[log cloud_total,
 log shadow_count_l,
 cloud a_lm,
 shadow a_lm]
```

where the ODF ansatz is

```text
f_l(mu) proportional to exp[sum_m a_lm P_m(mu)]
```

with even modes `m = 2,4,6` in the current check. The residual is unchanged
from the coupled Chapter 6 ledger:

```text
pressure equality
length-resolved chemical-potential equality
cloud ODF Euler stationarity residual
shadow ODF Euler stationarity residual
```

The least-squares target uses the same block scaling as the P2 corrector, with
a small stationarity-scale floor. That floor is needed because the initial cloud
ODF is almost stationary (`~4e-8`), and otherwise the extra high-order modes are
over-penalized before the phase residual can move.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter6_arbitrary_orientation_entropy_closure.py
```

The multimode block reports:

```text
solver_kind=pair_matrix_cloud_shadow_multimode_coupled_corrector
mode_degrees=2,4,6
iterations=6
converged=0
initial_max_abs_residual=0.365004460162
final_max_abs_residual=8.51598553941e-05
initial_max_phase_residual=0.365004460162
final_max_phase_residual=8.51598553941e-05
initial_max_shadow_stationarity_residual=0.00646074751407
final_max_shadow_stationarity_residual=4.08927417086e-05
scaled_residual_history=1,0.999878498761,0.506099303417,0.125227418709,0.0467050738942,0.0171990992267,0.006329413372
raw_residual_history=0.365004460162,0.364960111668,0.184728503032,0.0202668614356,0.00138578286978,0.000162036293723,8.51598553941e-05
corrected_cloud_counts=0.121596036209,0.0405320120696
corrected_shadow_counts=0.121600734076,0.0405479321309
corrected_cloud_mode_strengths=0.0018335873096,0.00595307230481,0.0243472503082;-0.00274496768463,-0.00900890341356,-0.0367649355068
corrected_shadow_mode_strengths=0.497017722911,0.478273131914,0.339084586423;8.84690656037,-4.78186495435,1.9485118016
next_problem=add_feasibility_barrier_and_continue_multimode_branch
```

The targeted regression is:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter6_entropy.py -k "multimode_coupled_corrector"
```

It checks that the `P2,P4,P6` corrector keeps counts positive, lowers the
scaled residual, and improves both the raw coupled residual and shadow
stationarity residual relative to the P2-only simultaneous corrector.

## Interpretation

The multimode corrector improves the simultaneous route:

```text
P2-only final max residual      = 1.81731980976e-04
P2/P4/P6 final max residual     = 8.51598553941e-05
P2-only shadow stationarity     = 1.13129343682e-04
P2/P4/P6 shadow stationarity    = 4.08927417086e-05
```

This is a genuine Chapter 6 improvement because the extra ODF modes reduce the
same coupled `F -> mu_l, Pi + Euler stationarity` residual, not a separate
postprocessing diagnostic.

It is still not the final arbitrary-orientation cylinder solution. The split
iteration reaches a smaller residual (`3.37201087852e-06`) before its next
fixed-ODF count root fails at the excluded-cell feasibility boundary. The
multimode route now has the right simultaneous state vector, but it still needs
feasibility barriers or constrained variables, adaptive damping, and branch
continuation before it can replace the split diagnostic as the main Chapter 6
solver.
