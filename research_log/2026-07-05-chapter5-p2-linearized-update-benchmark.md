# Chapter 5 P2 Linearized-Update Benchmark

## Question

The critical threshold note found the isotropic-branch point where:

```text
p2_gain = 1
```

This note turns that threshold into a concrete regression benchmark for the
future nonlinear `H(mu), lambda_1` solver. Before claiming a nonlinear nematic
branch, the code should reproduce the local linear behavior:

```text
below threshold: small P2 perturbation decays
above threshold: small P2 perturbation grows
```

## Implemented Diagnostic

The helper `diagnose_chapter5_p2_linearized_update` evaluates:

```text
updated_amplitude = p2_gain * initial_amplitude
```

where `p2_gain` is computed from the self-consistent isotropic branch, not from
the bare kernel alone.

This diagnostic is intentionally linear. It does not claim to solve the
post-bifurcation nonlinear field equation. It gives the first local check that
the nonlinear solver must respect.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_p2_isotropic_gain.py
```

## Current Output Around Criticality

For:

```text
beta = 1
J = 1.4
Lmax = 12
d_rho_crit = 3.80780557159
initial_amplitude = 0.001
```

the script reports:

```text
case   d_rho          p2_gain        updated_amplitude  grows
below  3.61741529301  0.979156715466 0.000979156715466 False
above  3.99819585017  1.02123704948  0.00102123704948  True
```

## Interpretation

This is a small but important closure step. The thesis's unresolved Chapter 5
problem is not just to name the `P_2` eigenmode; it is to solve the coupled
`H(theta), lambda_1` equations. The linearized-update benchmark gives the
nonlinear solver a local target:

```text
if d_rho < d_rho_crit, P2 should contract near isotropic;
if d_rho > d_rho_crit, P2 should expand near isotropic.
```

The benchmark also preserves the aggregate-length mechanism. The growth factor
is controlled by:

```text
d rho * m_2(alpha(d rho))
```

so a future solver that ignores the length distribution cannot satisfy this
benchmark for the right reason.

## Next Step

Implement a finite-dimensional nonlinear residual evaluator for:

```text
R_i = h_i - T_i(h, lambda_1)
R_lambda = -beta J + d rho H_excl^2 + log(sum_l A_l)
```

and verify that its numerical Jacobian near the isotropic branch reproduces
the below/above `P_2` behavior recorded here.
