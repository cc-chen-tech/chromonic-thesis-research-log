# Chapter 6: cloud-shadow stationarity-corrected pair-matrix step

## Question

The pair-matrix arbitrary-orientation entropy now has two local ODF tools:
an energy-descent natural step and a stationarity-residual correction step.
The next Chapter 6 question is whether the stationarity corrector can be
linked to the two-phase cloud-shadow residual rather than only a single-phase
ODF state.

## Method

I added
`iterate_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_stationarity_corrected_once`.
It performs a split diagnostic:

```text
1. evaluate the initial cloud-shadow/ODF coupled residual
2. solve the fixed-ODF cloud-shadow count root
3. evaluate the coupled residual at the root counts
4. apply one stationarity-residual ODF correction to cloud and shadow at fixed counts
5. re-evaluate the coupled residual
```

This is not a simultaneous counts/ODF Newton solve. It is a bridge showing how
the pair-matrix arbitrary-orientation entropy residual enters the cloud-shadow
system.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter6_arbitrary_orientation_entropy_closure.py
```

The coupled diagnostic reports:

```text
step_kind=pair_matrix_cloud_shadow_stationarity_corrected_step
initial_max_phase_residual=0.365004460162
root_max_abs_residual=1.45988782378e-05
root_coupled_max_phase_residual=1.45988782378e-05
corrected_max_phase_residual=1.45929700146e-05
root_cloud_stationarity=1.38230293206e-10
corrected_cloud_stationarity=1.38230252223e-10
root_shadow_stationarity=1.52312343355e-05
corrected_shadow_stationarity=1.5231077218e-05
cloud_correction_accepted=1
shadow_correction_accepted=1
corrected_max_abs_residual=1.5231077218e-05
```

## Interpretation

The fixed-ODF root is still doing most of the phase-residual work. The new
piece is that the arbitrary-orientation ODF stationarity residual is now
corrected inside the two-phase cloud-shadow ledger rather than only in a
single-phase diagnostic. The improvement is small in this test case because
the cloud ODF is already nearly stationary and the shadow residual is already
around `1.5e-5`. The next real solver step remains a simultaneous constrained
Newton or least-squares corrector over counts and ODF parameters.

