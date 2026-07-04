# Chapter 5 First Nonlinear Fixed-Point Step

## Question

The previous residual-Jacobian check verified the local derivative of the
finite Chapter 5 residual. This step adds the first actual damped fixed-point
iterator for the single-phase Onsager closure:

```text
given H_n(mu):
  solve R_lambda(H_n, beta lambda_1) = 0
  compute T(H_n, beta lambda_1)
  H_{n+1} = (1 - damping) H_n + damping T(H_n, beta lambda_1)
```

This is still not a full nonlinear nematic branch. It is the first executable
iteration that closes `H(mu)` and `beta lambda_1` together.

## Implemented Solver Piece

The new helper `solve_chapter5_single_phase_fixed_point` records:

```text
field
beta_lambda_1
field residual norm
scalar residual
P2 amplitude history
```

At every step, `beta lambda_1` is not held fixed. It is solved from the scalar
normalization residual for the current field.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_fixed_point_p2_step.py
```

## Current Output

For `beta = 1`, `J = 1.4`, `Lmax = 12`,
`d_rho_crit = 3.80780557159`, and initial `P2` amplitude `0.001`:

```text
case   d_rho          initial_p2  updated_p2       p2_ratio
below  3.61741529301  0.001       0.000977484481   0.977484480776
above  3.99819585017  0.001       0.001019442963   1.01944296306
```

## Interpretation

This is the first direct executable bridge from the analytic stability
calculation to the nonlinear fixed-point map:

```text
analytic P2 gain
  -> residual Jacobian P2 gain
  -> damped nonlinear fixed-point step
```

The one-step ratios differ slightly from the pure analytic gains because the
iterator now re-solves `beta lambda_1` for the perturbed field and evaluates
the full finite residual. The qualitative acceptance gate is satisfied:

```text
below critical: P2 amplitude contracts
above critical: P2 amplitude expands
```

## Next Step

Use the same iterator to run multiple damped iterations. The next acceptance
test should separate the two regimes:

```text
below critical: returns toward the isotropic fixed point
above critical: leaves the isotropic neighborhood and requires a nonlinear
                nematic branch solve
```

Only after that should the work claim a true numerical closure of the Chapter
5 single-phase Onsager equations.
