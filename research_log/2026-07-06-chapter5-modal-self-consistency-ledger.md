# Chapter 5 Modal Self-Consistency Ledger

## Question

The Chapter 5 Onsager nematic problem is no longer only a question of the
linear `Ghat` eigenbasis. The nonlinear closure is the coupled system for
`H(theta)` and `lambda_1`. This note rewrites the finite modal root as an
auditable equation ledger:

```text
H_l = update_l,
0 = - beta J + d_rho h_excl_squared + log Z.
```

Here `H_l` are even Legendre coefficients of `H(mu)`.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_modal_self_consistency_ledger.py
```

## Output

```text
chapter5_modal_self_consistency_ledger
d_rho=4.18858612875
beta_lambda_1=-4.58486196072
field_equation=H_l = update_l
lambda_equation=0 = -beta J + d_rho h_excl_squared + log Z
stacking_term=-1.4
excluded_term=3.8701572824
log_partition_sum=-2.47015728234
scalar_residual=6.70956623594e-11
h_excl_squared=0.923977008815
max_abs_modal_residual=1.47898360225e-11
max_abs_residual=6.70956623594e-11

degree  H_l                 update_l            residual_l
0       0.852522286936      0.85252228695       -1.40333300536e-11
2       0.0263058041773     0.0263058041625      1.47898360225e-11
4      -0.000272442479909  -0.000272442482827    2.91797152847e-12
6       3.93125058781e-06   3.93125074924e-06   -1.61434234036e-13
```

The corresponding length probabilities are strongly concentrated but not
monodisperse:

```text
l=1: 0.921315904099
l=2: 0.0724410250104
l=3: 0.00574392427426
l=4: 0.000458960854376
```

## Interpretation

For this nontrivial nematic modal point:

- the field equation closes mode by mode through `P0, P2, P4, P6`;
- the `lambda_1` equation closes by cancellation of stacking, excluded-volume,
  and partition terms;
- the largest residual in the finite coupled system is below `7e-11`.

This is the finite-dimensional form of the thesis self-consistency problem:

```text
(c0, c2, c4, c6, beta lambda_1)
  -> H(mu)
  -> length-weighted Onsager update
  -> projected modal residuals plus scalar lambda residual.
```

## Consequence

The useful Chapter 5 answer to the original `Ghat/H/lambda_1` problem is:

1. Use spherical harmonics / Legendre modes for the bare `Ghat` operator.
2. Treat the nonlinear problem as a finite modal residual, not as a separate
   closed-form eigenfunction problem.
3. Solve the coupled modal coefficients and `beta lambda_1` together.

The remaining Chapter 5 core task is therefore the two-phase binodal: the
single-phase nematic self-consistency backend is now explicit and auditable.
