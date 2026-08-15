# Chapter 5 Legendre Mode Stability Ledger

## Question

The `G_hat`/Onsager angular operator spectrum is useful only if it connects
back to the thesis self-consistency equations for `H(theta)` and
`lambda_1`.  The previous checks established the `P_2` eigenvalue and the
finite residual linearization.  This note generalizes that bridge to multiple
even Legendre modes.

## Formula

For the half-range apolar kernel,

```text
Kbar[P_l] = lambda_l P_l.
```

Linearizing the definition-consistent Chapter 5 field update around the
isotropic branch gives, for each nonconstant even mode,

```text
gain_l = -2 d_rho lambda_l <l^2>,
R_l    = 1 - gain_l.
```

Here `R_l` is the residual Jacobian coefficient in that mode.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_legendre_mode_stability.py
```

## Output

```text
chapter5_legendre_mode_stability
critical_d_rho=3.80780557159
second_length_moment=1.33750478673
leading_degree=2
first_unstable_degree=2
all_higher_modes_stable=True

degree  eigenfunction_family      kernel_eigenvalue   update_gain      residual_jacobian_coefficient  is_unstable
2       even Legendre P_l(mu)     -0.0981747704247    1                -2.88657986403e-13             True
4       even Legendre P_l(mu)     -0.0122718463031    0.125            0.875                           False
6       even Legendre P_l(mu)     -0.00383495196971   0.0390625        0.9609375                       False
8       even Legendre P_l(mu)     -0.00167779148675   0.01708984375    0.98291015625                   False
```

## Interpretation

This makes the operator part of the thesis closure more precise:

```text
eigenfunctions: even Legendre modes P_l(mu)
eigenvalues: lambda_l from the half-range apolar Onsager kernel
self-consistency gain: -2 d_rho lambda_l <l^2>
```

At the critical isotropic branch, `P_2` is the only mode whose gain reaches
one.  Higher even modes are still stable by large margins.  This justifies the
near-critical modal solve emerging in the `P_2` channel and then acquiring
smaller `P_4,P_6,...` corrections nonlinearly.

## Consequence

The remaining Chapter 5 problem is no longer the linear `G_hat` eigenbasis.
The useful finite closure is:

```text
H(mu) = h_0 P_0 + h_2 P_2 + h_4 P_4 + ...
R_def(h_0,h_2,h_4,..., beta lambda_1) = 0.
```

The modal nonlinear root is therefore the correct single-phase backend for
the I-N coexistence and length-fractionation problem.
