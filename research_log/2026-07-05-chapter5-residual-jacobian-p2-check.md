# Chapter 5 Residual Jacobian P2 Check

## Question

The previous benchmark described the expected local behavior near the
isotropic branch:

```text
below d_rho_crit: P2 perturbation decays
above d_rho_crit: P2 perturbation grows
```

This step implements the finite-dimensional residual evaluator:

```text
R_i = h_i - T_i(h, beta lambda_1)
R_lambda = -beta J + d rho H_excl^2 + log(sum_l A_l)
```

and checks that its numerical Jacobian in the `P_2` direction reproduces the
analytic `P_2` gain.

## Implemented Residual

The helper `evaluate_chapter5_single_phase_residual` computes:

```text
Z_l = integral exp[-2 d rho l h(mu)] dmu
A_l = exp[-beta lambda_1 l] Z_l
T(h)(mu) =
  sum_l l exp[-beta lambda_1 l] Kbar[exp[-2 d rho l h]](mu)
  / sum_l A_l
R_field = h - T(h)
```

The scalar piece uses:

```text
H_excl^2 = sum_l p_l l integral f_l(mu) h(mu) dmu
p_l = A_l / sum_m A_m
R_lambda = -beta J + d rho H_excl^2 + log(sum_l A_l)
```

The isotropic branch from the linear-stability diagnostic gives a near-zero
field residual and scalar residual.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_residual_jacobian_p2.py
```

## Current Output

For `beta = 1`, `J = 1.4`, `Lmax = 12`, and
`d_rho_crit = 3.80780557159`:

```text
case   d_rho          analytic_gain  residual_jacobian_gain  difference
below  3.61741529301  0.979156715466 0.979158473023          1.7575571144e-06
above  3.99819585017  1.02123704948  1.02123881931           1.76983171252e-06
```

## Interpretation

This is the first direct bridge from the theory-first derivation to the actual
finite residual object. The residual's numerical Jacobian sees the same
below/above-threshold `P_2` behavior as the analytic length-moment formula.

This still does not solve the nonlinear nematic branch. It establishes the
local consistency check that the nonlinear solver must pass:

```text
linear theory -> finite residual Jacobian -> nonlinear iteration/root solve
```

## Next Step

Use the residual evaluator to build a damped nonlinear fixed-point/root solve
for `H(mu), beta lambda_1`. The first acceptance test should initialize near
the isotropic branch and verify:

```text
d_rho below critical: iteration returns toward isotropic
d_rho above critical: P2 component grows away from isotropic
```
