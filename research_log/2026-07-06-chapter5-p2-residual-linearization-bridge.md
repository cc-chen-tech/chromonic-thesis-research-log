# Chapter 5 P2 Residual Linearization Bridge

## Question

The thesis asks what the useful eigenfunctions/eigenvalues of `Ghat` are and
how they help solve the self-consistent `H(theta), lambda_1` equations.

The answer is now split cleanly:

```text
Ghat / Kbar eigenfunctions:
  spherical harmonics, reduced to even Legendre modes P_0, P_2, ...

nonlinear solution:
  still requires the finite residual R_def(H, beta lambda_1) = 0.
```

This note checks that the analytic `P_2` eigenvalue of the Onsager kernel is
exactly the linearization seen by the actual Chapter 5 residual.

## Formula

For the half-range apolar axisymmetric kernel,

```text
Kbar[P_2] = lambda_2 P_2
lambda_2 = -pi / 32.
```

Linearizing the definition-consistent field update around the isotropic branch,

```text
H(mu) = H_0 + epsilon P_2(mu),
```

gives

```text
delta T_2 / delta H_2
  = -2 d rho lambda_2 <l^2>
  = d rho pi <l^2> / 16.
```

The residual is `R = H - T`, so the residual Jacobian in the `P_2` channel is

```text
delta R_2 / delta H_2 = 1 - d rho pi <l^2> / 16.
```

The critical point is therefore

```text
d rho pi <l^2> / 16 = 1.
```

## Implementation

Added:

```text
diagnose_chapter5_p2_residual_linearization(...)
```

It reports:

- `kernel_p2_eigenvalue`;
- isotropic-branch `<l^2>`;
- analytic update gain;
- finite-difference update gain from the actual residual evaluator;
- analytic residual Jacobian coefficient;
- finite-difference residual coefficient.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_p2_residual_linearization.py
```

## Output

```text
chapter5_p2_residual_linearization
kernel_eigenvalue=lambda_2=-pi/32
critical_d_rho=3.80780557159

case      d_rho          second_moment   analytic_gain  fd_update_gain  residual_coeff       fd_residual_coeff   gain_error
below     3.61741529301  1.37855451989   0.979156715466 0.979158473022  0.0208432845342     0.0208415269771     1.75755606657e-06
critical  3.80780557159  1.33750478673   1             1.00000176383   -2.88657986403e-13  -1.7638291709e-06   1.76382783423e-06
above     3.99819585017  1.3008661353    1.02123704948  1.02123881931   -0.021237049481    -0.0212388193127    1.76983066447e-06
```

## Interpretation

The linear part of the thesis problem is now closed:

```text
eigenfunction: P_2(cos theta)
eigenvalue: -pi / 32
growth condition: d rho pi <l^2> / 16 > 1
```

The finite residual sees the same threshold to `~2e-6` finite-difference error.

This does not solve the nonlinear nematic state, but it removes the ambiguity
around `Ghat`: `Ghat` supplies the Legendre basis and the isotropic instability
criterion. The nonlinear branch must still be solved by the modal/grid residual
for `(H, beta lambda_1)`.

## Next Step

The remaining Chapter 5 self-consistency work is no longer the linear
eigenproblem. It is:

```text
1. use the modal nonlinear root as the single-phase backend;
2. insert that backend into the length-resolved I-N binodal root;
3. continue cloud/binodal roots while tracking length fractionation.
```
