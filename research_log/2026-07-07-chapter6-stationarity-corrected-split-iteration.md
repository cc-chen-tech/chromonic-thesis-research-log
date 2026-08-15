# Chapter 6: stationarity-corrected split iteration

## Question

The previous Chapter 6 pair-matrix step connected a fixed-ODF cloud-shadow root
to one ODF stationarity-residual correction. The next question is whether that
split step can be repeated, and where the split method breaks before a fully
coupled counts/ODF Newton solve is built.

## Method

I added
`iterate_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_stationarity_corrected_split`.
It repeats the diagnostic block:

```text
1. solve the fixed-ODF cloud-shadow count root
2. apply cloud and shadow stationarity-residual ODF corrections at fixed counts
3. re-evaluate phase and ODF stationarity residuals
4. use the corrected counts and ODFs as the next split-iteration state
```

The iteration records the corrected maximum coupled residual, phase residual,
cloud stationarity residual, and shadow stationarity residual at each accepted
split step. If the next fixed-ODF root leaves the excluded-cell feasible domain,
the routine stops with `termination_reason = root_failed`.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter6_arbitrary_orientation_entropy_closure.py
```

The split-iteration block reports:

```text
iteration_kind=pair_matrix_cloud_shadow_stationarity_corrected_split_iteration
iterations=2
converged=0
termination_reason=root_failed
initial_max_abs_residual=0.365004460162
final_max_abs_residual=3.37201087852e-06
corrected_max_abs_residual_history=0.365004460162,1.5231077218e-05,3.37201087852e-06
corrected_phase_residual_history=0.365004460162,1.45929700146e-05,3.37201087852e-06
corrected_cloud_stationarity_history=4.11751399365e-08,1.38230252223e-10,1.92651161277e-12
corrected_shadow_stationarity_history=0.00646074751407,1.5231077218e-05,2.12244971023e-07
next_problem=replace_split_iteration_with_coupled_newton
```

The targeted regression is:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter6_entropy.py -k "split_corrector_iteration"
```

It verifies that the routine accepts two improving split steps, records the
third-step root failure boundary, and leaves the final coupled residual below
`1e-5`.

## Interpretation

This is a real improvement over the single split step: the maximum coupled
residual falls from `0.365004460162` to `1.5231077218e-05` after the first step
and to `3.37201087852e-06` after the second step. The ODF stationarity block is
also strongly reduced, especially in the shadow phase:
`0.00646074751407 -> 1.5231077218e-05 -> 2.12244971023e-07`.

The failure is equally important. The third split root tries to solve the count
subproblem after the ODF correction has moved the state close to the
excluded-cell feasibility boundary, so the fixed-ODF count root is no longer a
reliable continuation method. The Chapter 6 arbitrary-orientation entropy
problem should therefore move to a simultaneous constrained Newton or
least-squares solve over counts and ODF parameters, with positivity,
normalization, and excluded-cell feasibility enforced in the same residual
system.
