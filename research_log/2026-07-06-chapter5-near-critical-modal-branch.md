# Chapter 5 Near-Critical Nonlinear Modal Branch

## Question

After the `P_2` linearization identifies the isotropic instability, the next
question is whether the nonlinear Chapter 5 self-consistency equations actually
produce a nearby nematic branch.

This note checks the definition-consistent modal residual just above the
critical point:

```text
R_def(c_0, c_2, c_4, c_6, beta lambda_1) = 0.
```

## Implementation

Added:

```text
diagnose_chapter5_near_critical_modal_branch(...)
```

The diagnostic:

1. computes the `P_2` critical point;
2. samples `d_rho = d_rho_crit (1 + epsilon)`;
3. solves the nonlinear modal residual at each sampled point;
4. records the `P_2` coefficient, residual size, and a simple linear fit
   `c_2 ~= slope * epsilon`.

The solver is deliberately initialized at each point from the isotropic field
plus a small positive `P_2` seed. Reusing an already tiny near-critical root as
the next initial condition can drift back toward the nearly isotropic solution
instead of tracking the nontrivial branch.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_near_critical_modal_branch.py
```

## Output

```text
chapter5_near_critical_modal_branch
critical_d_rho=3.80780557159
converged=True
max_abs_residual=2.31001884288e-11
p2_linear_slope=0.272883485795
max_relative_linear_fit_error=0.110511321854

reduced_distance  d_rho          p2_coefficient    linear_fit       max_residual
0.002             3.81542118273  0.000491455567224 0.00054576697159 2.31001884288e-11
0.005             3.82684459945  0.00135638355287  0.00136441742897 5.3290705182e-13
0.01              3.8458836273   0.00273685212949  0.00272883485795 7.68274333041e-14
0.02              3.88396168302  0.00546110068959  0.0054576697159  4.66293670343e-12
```

## Interpretation

The nonlinear Chapter 5 modal residual has a resolved nematic branch just above
the `P_2` threshold. In this near-critical window, the `P_2` amplitude is
monotone and almost linear in the reduced distance from criticality.

This advances the single-phase closure beyond the linear eigenproblem:

```text
Ghat eigenbasis -> P2 instability -> nonlinear modal roots for H and lambda_1.
```

It still does not solve the I-N binodal. It provides the single-phase backend
that the binodal/root calculation should now use.

## Next Step

Use this near-critical branch as a controlled initial segment for cloud or
binodal continuation:

```text
single-phase modal roots
  -> F, mu_l, Pi phase-state ledger
  -> length-resolved I-N coexistence residual
  -> cloud/binodal continuation and fractionation.
```
