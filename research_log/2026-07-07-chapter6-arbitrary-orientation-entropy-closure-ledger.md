# Chapter 6: arbitrary-orientation entropy closure ledger

## Question

Chapter 6 originally treats the rigid-cylinder mixing entropy mainly in the
aligned-cylinder limit. The unresolved theoretical bridge is how an arbitrary
orientation distribution enters the entropy, excluded cells, and variational
ODF stationarity conditions.

## Method

I added
`diagnose_chapter6_arbitrary_orientation_entropy_closure`. It uses the existing
pair-matrix effective-cell entropy:

```text
g_lm[f] = L_l + L_m - 1
          + 2 L_l L_m D <|sin gamma|>_lm / v_cell
```

and records:

```text
pair excluded-cell matrix
ODF Euler fields
stationarity residuals
fixed-count natural-relaxation energy history
next cloud-shadow coupling target
```

This makes the arbitrary-orientation entropy a finite-dimensional
`F -> variational derivative` object rather than only a prose correction to
the aligned-cylinder entropy.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter6_arbitrary_orientation_entropy_closure.py
```

The current diagnostic reports:

```text
closure_kind=chapter6_arbitrary_orientation_entropy_closure
pair_excluded_cell_matrix=3.93581589223,6.79512253326;6.79512253326,9.50284403154
max_pair_matrix_asymmetry=0
initial_free_energy_over_kbt=-11.0181273428
relaxed_free_energy_over_kbt=-11.0181854152
free_energy_reduction=5.80724413375e-05
```

The fixed-count natural iteration decreases the free energy monotonically:

```text
free_energy_history=-11.0181273428,-11.0181417119,-11.0181561797,-11.0181707471,-11.0181854152
```

but it does not yet behave like a Newton residual corrector:

```text
stationarity_residual_history=0.00960174417783,0.00963457825966,0.00966762235602,0.00970087856132,0.00973434899834
relaxation_converged=0
```

## Interpretation

This closes one piece of the Chapter 6 arbitrary-orientation entropy problem:
the aligned-cell entropy is now augmented by a symmetric ODF-dependent
pair-matrix excluded-cell term and has an executable variational derivative.
The current natural update is an energy-descent diagnostic, not a full
stationarity solver. The next Chapter 6 step is therefore to couple this
arbitrary-orientation entropy ledger to the cloud-shadow root with a proper
ODF residual corrector, or to replace the natural step by a residual-oriented
solver when stationarity closure is required.

