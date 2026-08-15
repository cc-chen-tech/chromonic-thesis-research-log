# Chapter 6: pair-matrix stationarity residual corrector

## Question

The arbitrary-orientation entropy closure ledger showed that the natural ODF
iteration decreases the pair-matrix free energy, but it does not decrease the
projected Euler stationarity residual. The next question is whether the
stationarity residual has a distinct local correction direction.

## Method

I added
`chapter6_effective_excluded_cell_pair_matrix_stationarity_correction_step`.
It evaluates the pair-matrix variational derivative, then tries damped steps
in the positive projected Euler-residual direction:

```text
f_l,new = normalize(f_l + alpha R_l)
```

where `R_l` is the gauge-projected stationarity residual. The step is accepted
only if the maximum stationarity residual decreases.

This is intentionally separate from the energy-descent natural step, because
the two directions are different in the effective-cell ledger.

## Reproducible check

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter6_arbitrary_orientation_entropy_closure.py
```

The residual corrector reports:

```text
step_kind=pair_matrix_stationarity_residual_correction_step
accepted=1
requested_damping=1
accepted_damping=1
initial_max_stationarity_residual=0.00960174417783
corrected_max_stationarity_residual=0.00947178199023
stationarity_residual_reduction=0.000129962187602
initial_free_energy_over_kbt=-11.0181273428
corrected_free_energy_over_kbt=-11.0180705327
free_energy_cost=5.68100203964e-05
```

For comparison, the natural energy-descent step lowers free energy but raises
the same max stationarity residual:

```text
free_energy_reduction=5.80724413375e-05
stationarity_residual_history=0.00960174417783,...,0.00973434899834
```

## Interpretation

This separates two numerical tasks in the Chapter 6 arbitrary-orientation
entropy problem. The natural iteration is useful for energy descent, while the
positive-residual step is useful for reducing the Euler stationarity residual.
A full cloud-shadow/ODF solver should not rely on one of these alone; it should
use a coupled Newton or constrained least-squares corrector that balances phase
residuals and ODF stationarity without losing the thermodynamic ledger.

