# Chapter 5 Landau Derivative Tensor

## Purpose

The previous Landau note fitted the near-critical branch:

```text
epsilon ~= b1 A + b2 A^2.
```

This note moves one step closer to a theory-derived coefficient. It computes
the leading divided Landau coefficient directly from finite differences of the
Chapter 5 modal residual at the `P2` threshold.

## Method

Use the modal unknown

```text
x = (c0, c2, c4, c6, beta lambda_1)
```

and the finite residual

```text
R(x; d_rho) = 0.
```

At the critical point, `c2` is the critical direction. The stable variables are

```text
(c0, c4, c6, beta lambda_1).
```

The diagnostic computes:

```text
J = D_x R
R_AA = D_AA R
L_epsilon = d/d epsilon [D_A R_2 along the isotropic branch]
```

Then it solves the second-order slaving equation

```text
J_stable y_2 = -0.5 Q R_AA
```

and forms the critical quadratic coefficient

```text
B = P [J y_2 + 0.5 R_AA].
```

The leading divided Landau coefficient is

```text
b1 = -B / L_epsilon,
epsilon ~= b1 A.
```

This is the derivative-tensor version of the branch-fit coefficient. It still
does not compute `b2`; that needs third and mixed residual derivatives.

## Command

```bash
PYTHONPATH=src:. python scripts/check_chapter5_landau_derivative_tensor.py
```

## Output

```text
chapter5_landau_derivative_tensor
critical_d_rho=3.80780557159
degrees=0,2,4,6
critical_mode_degree=2
critical_jacobian_coefficient=-7.30080584759e-06
adjoint_critical_covector=1.12573582757e-08,1,-6.9817594793e-08,-7.73017832633e-07,-2.67796175539e-09
adjoint_left_null_residual_norm=7.30080735009e-06
adjoint_projection_correction=-2.04058991926e-13
stable_block_condition_number=29.8478104404
second_derivative_critical_coefficient=3.05119848578
reduced_quadratic_coefficient=1.52559910923
linear_gain_epsilon_derivative=-0.420606031207
landau_linear_coefficient=3.62714510977
baseline_residual_norm=9.15449681048e-07
slaved_second_order_vector=1.06805078185,0,-0.392321163989,3.63088519711e-06,-2.34208103826e-06
slaved_mixed_epsilon_vector=2.19665797864e-08,0,-5.16446653539e-08,-8.44805321598e-07,-1.20124749054e-07
mixed_epsilon_slaving_residual_norm=1.05879118407e-22
third_derivative_critical_coefficient=-12.9681179252
adjoint_third_derivative_coefficient=-12.9681161638
cubic_projection_amplitudes=0.0005,0.0008,0.001,0.0014
cubic_adjoint_projection_estimates=-30.1412998462,-12.3476964326,-8.24148162394,-4.66600491249
cubic_adjoint_projection_spread=25.4752949337
cubic_projection_status=precision_limited_cubic_projection_not_full_b2
slaved_second_order_epsilon_derivative_vector=-0.0718123349888,0,-0.346924654457,-0.000454467017453,0.000312227679071
second_order_epsilon_derivative_residual_norm=8.881784197e-16
linear_gain_epsilon_second_derivative=-0.157763767983
reduced_quadratic_epsilon_derivative=1.25953625581
assembled_quadratic_coefficient_estimates=-63.2671942278,-20.9625145671,-11.1998994262,-2.69912567079
assembled_quadratic_coefficient_spread=60.568068557
assembled_quadratic_coefficient_status=precision_limited_lyapunov_schmidt_b2_estimate
refined_cubic_fit_amplitudes=0.0014,0.0016,0.0018,0.002,0.0022,0.0025,0.0027,0.003,0.0032
refined_cubic_projection_estimates=-4.66600491249,-3.79308744379,-3.19461934661,-2.76653987226,-2.44981074046,-2.10955548217,-1.942933318,-1.75268202954,-1.65446799384
refined_cubic_projection_coefficient=-6.17378522139
refined_cubic_projection_fit_residual=0.315499773282
refined_assembled_quadratic_coefficient=-6.28390619466
refined_assembled_quadratic_coefficient_status=window_fit_refined_b2_not_asymptotic_proof
```

## Interpretation

The derivative-tensor coefficient

```text
b1_tensor = 3.62714510977
```

is within about two percent of the branch-fit value

```text
b1_fit = 3.69350441612.
```

This is the first step from a numerical branch summary toward an analytic
Landau reduction of Chapter 5. The adjoint critical covector is normalized so
that its `P2` component is one, and its non-`P2` entries are below `1e-6`.
The adjoint projection changes the reduced quadratic coefficient by only
`2.04e-13`, so the current leading-coefficient discrepancy is not caused by
using the raw `P2` residual component as the critical projection. The remaining
`A epsilon` stable slaving vector is now also computed by solving

```text
J_stable y_11 = -Q d_epsilon(D_A R)
```

with residual `1.06e-22`. This closes the stable piece associated with
`R_Aepsilon`. The critical third derivative is also now computed:
`P R_AAA = -12.9681179252`, while the adjoint-projected value is
`-12.9681161638`. The epsilon derivative of the second-order slaving block is
now
`dy20/depsilon = (-0.0718123349888, 0, -0.346924654457, -0.000454467017453, 0.000312227679071)`,
with endpoint slaving residual `8.88e-16`. The direct adjoint-projected cubic
path `x0 +/- A P2 + A^2 y20` is now evaluated as a ladder; its estimates are
negative but range from `-30.1413` to `-4.6660`, so it is explicitly marked
`precision_limited_cubic_projection_not_full_b2`. The first assembled
Lyapunov-Schmidt `b2` ladder now combines this cubic projection with `L2` and
`B1 = d_epsilon B`; it gives
`(-63.2672, -20.9625, -11.1999, -2.6991)`. This brackets the
fixed-amplitude target `-6.2027`, but the spread `60.5681` is too large to
claim a tensor-derived coefficient. The remaining gap is therefore no longer
the absence of a formula skeleton. A medium-amplitude window fit
`C(A) = C0 + c2 A^2 + c4 A^4` over `A = 0.0014...0.0032` gives
`C0 = -6.17378522139` and a refined assembled value
`b2 = -6.28390619466`, within about `1.31%` of the reduced-branch target.
This is strong evidence that the tensor assembly is on the right branch, but
it is still marked `window_fit_refined_b2_not_asymptotic_proof`: the remaining
theory task is to justify the fitting window and show grid/step independence
before feeding the coefficient into the length-resolved binodal.

## Third-order stable slaving update

The linear-leak-corrected cubic projection makes the deeper missing term
visible. After subtracting `L0/A^2`, the adjoint cubic ladder stabilizes near
`-0.94`, but the assembled `b2` changes sign to `+6.15951262315`. The same
path has a non-negligible stable cubic residual

```text
Q R_3 = (3.7292759363, 0, -0.947028566615, -0.285627010745, -11.7512815205).
```

Solving the stable block gives the third-order stable slaving candidate

```text
z_3 = (-2.39228020867, 0, 1.08232886534, 0.297239587975, 3.56700049786),
```

with residual `4.44e-16` and adjoint projection leak `1.53e-11`. Therefore
the wrong-sign corrected `b2` is not mainly an adjoint-nullspace leakage
problem. The next derivation step is to audit exactly how this `z_3`, the
`epsilon y_20` correction, and the mixed derivatives enter the scalar
Lyapunov-Schmidt coefficient.

So the current status is:

```text
P2 eigenproblem: analytic
leading Landau coefficient: derivative-tensor numerical closure
quadratic Landau coefficient and binodal: still open
```
