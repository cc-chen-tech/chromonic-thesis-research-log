# Chapter 5 Landau Projection Derivation

## Purpose

This note makes the Chapter 5 "partial analytic solution" precise. The goal is
not a closed formula for the full nonlinear `H(theta)`. The goal is a
controlled reduction near the isotropic instability:

```text
linear Ghat spectrum
  -> P2 critical eigenmode
  -> Lyapunov-Schmidt / Landau projection
  -> one scalar amplitude equation
  -> seed for length-resolved I-N coexistence
```

The previous amplitude note fitted the near-critical branch. This note records
the derivation structure behind that fit.

## 1. Definition-Consistent Fixed Point

Use `mu = cos(theta)` and the azimuth-averaged Onsager kernel

```text
Kbar[h](mu) = integral_0^1 K(mu,nu) h(nu) dnu.
```

For finite length cutoff `l = 1,...,L`, Chapter 5 gives the
definition-consistent field update

```text
T[h,lambda;d_rho](mu)
  =
  [sum_l l exp[-lambda l]
      integral K(mu,nu) exp[-2 d_rho l h(nu)] dnu]
  /
  [sum_l exp[-lambda l] Z_l[h]]

Z_l[h] = integral_0^1 exp[-2 d_rho l h(mu)] dmu.
```

The field residual is

```text
R_h(h,lambda;d_rho) = h - T[h,lambda;d_rho].
```

The scalar normalization residual is

```text
R_lambda(h,lambda;d_rho)
  = -beta J + d_rho H_excl^2[h,lambda] + log sum_l exp[-lambda l] Z_l[h].
```

The nonlinear single-phase problem is

```text
R(h,lambda;d_rho) = (R_h, R_lambda) = 0.
```

The printed quotient variant in the thesis, where the numerator lacks the
factor `l`, is not used here. The earlier residual-variant audit showed that
the definition-consistent route closes the finite modal residual, while the
literal printed variant leaves large residuals.

## 2. Isotropic Branch and Linear Spectrum

At the isotropic branch,

```text
h(mu) = h0
alpha = lambda + 2 d_rho h0
p_l = exp[-alpha l] / sum_m exp[-alpha m].
```

The scalar isotropic equation is

```text
-beta J + d_rho (pi/4) m1^2 + log sum_l exp[-alpha l] = 0,

m1 = sum_l l p_l.
```

The linearized field update on an even Legendre mode is diagonal:

```text
delta h = A P_n(mu)

D_h T[h0,lambda0;d_rho] delta h
  = g_n delta h,

g_n = -2 d_rho lambda_n m2,
m2 = sum_l l^2 p_l.
```

For the azimuth-averaged Onsager kernel,

```text
Kbar[P2] = lambda_2 P2,
lambda_2 = -pi/32.
```

Therefore

```text
g_2 = d_rho pi m2 / 16.
```

The P2 spinodal is the scalar condition

```text
g_2(d_rho_c) = 1.
```

For the current benchmark parameters

```text
beta = 1
J = 1.4
L = 12
```

the tested value is

```text
d_rho_c = 3.80780557159.
```

At this point the residual Jacobian has one critical direction,

```text
ker D_(h,lambda) R = span{P2},
```

while the higher even modes remain stable:

```text
P4 gain = 0.125
P6 gain = 0.0390625
P8 gain = 0.0170898
```

This is the analytic reason that the nonlinear branch should be parameterized
by a single leading amplitude `A = c2`.

## 3. Modal Ansatz Near Threshold

Let

```text
epsilon = d_rho / d_rho_c - 1.
```

Expand the field and scalar multiplier as

```text
h(mu)
  = h0(epsilon)
    + A P2(mu)
    + A^2 [u0_20 P0(mu) + u4_20 P4(mu)]
    + A epsilon [u0_11 P0(mu) + u4_11 P4(mu)]
    + A^3 [u2_30 P2(mu) + u6_30 P6(mu)]
    + ...

lambda
  = lambda0(epsilon)
    + A lambda_10
    + A^2 lambda_20
    + A epsilon lambda_11
    + ...
```

The exact bookkeeping can be chosen differently, but the important point is
structural:

- `P2` is the critical coordinate.
- `P0`, `P4`, `P6`, and `lambda` are slaved coordinates.
- The stable-mode block is invertible because `1 - g_4`, `1 - g_6`, ... are
  bounded away from zero at `d_rho_c`.

Thus the higher-mode equations can be solved order by order:

```text
Q R(h,lambda;d_rho) = 0
  -> u0_ij, u4_ij, u6_ij, lambda_ij as functions of A and epsilon.
```

Here `Q` projects away from the critical `P2` residual component.

## 4. Landau Amplitude Equation

After substituting the slaved solution into the critical projection,

```text
P R(h,lambda;d_rho) = 0,
```

where `P` projects onto the adjoint `P2` mode, the residual has the form

```text
0 = A [a epsilon + b A + c epsilon^2 + d epsilon A + e A^2 + ...].
```

Equivalently, the nonzero branch satisfies

```text
epsilon = b1 A + b2 A^2 + O(A^3).
```

This explains why the branch diagnostic uses

```text
A(epsilon) ~= a1 epsilon + a2 epsilon^2
epsilon    ~= b1 A + b2 A^2.
```

The quadratic term in the divided equation is allowed. There is no symmetry
requiring the amplitude residual to be even in `A`: positive `P2` rod alignment
and negative `P2` oblate ordering are physically distinct branches. Therefore
one should not impose a `sqrt(epsilon)` law by analogy with a symmetric
second-order transition.

## 5. Current Semi-Analytic Coefficients

The verified finite-modal branch gives

```text
A ~= 0.270544732355 epsilon + 0.135464860852 epsilon^2
```

and the divided Landau relation

```text
epsilon ~= 3.69350441612 A - 6.19029785676 A^2.
```

The maximum relative branch-prediction error over

```text
epsilon = 0.002, 0.005, 0.01, 0.02
```

is about `10%`. That error is acceptable for a local seed but not for final
coexistence claims.

## 6. What Is Analytic and What Is Not

Analytic:

- the kernel eigenbasis;
- `Kbar[P2] = -pi/32 P2`;
- the P2 gain `g_2 = d_rho pi m2 / 16`;
- the critical condition `g_2 = 1`;
- the existence of a one-amplitude local reduction, because the noncritical
  modal block is stable at threshold.

Semi-analytic / computational:

- the higher derivative tensors of `R`;
- the slaving coefficients for `P0`, `P4`, `P6`, and `lambda`;
- the numerical values of the Landau coefficients for a finite length cutoff;
- the final I-N cloud/binodal, because it also requires length-resolved
  chemical-potential equality, pressure equality, and the parent lever rule.

Not solved by this reduction:

- a closed-form `H(theta)` over the full nematic branch;
- the full first-order I-N coexistence location;
- the microscopic origin of the small nematic length-selective channel `k_N`
  used by the current low-order binodal closure.

## 7. Theory-First Next Step

The clean next theoretical step is to replace the branch fit by derivative
tensors of the finite residual:

```text
R_x, R_rho, R_xx, R_xrho, R_xxx at (h0,lambda0,d_rho_c)
```

then solve the slaving equations algebraically and compute `a,b,c,...`
directly. That would make the Landau coefficients a reproducible consequence
of the thesis residual rather than a fitted summary of nearby roots.

For coexistence, the amplitude equation should be used only as a local seed:

```text
epsilon -> A -> modal H(theta)
```

The acceptance gate remains the derivative-consistent common-tangent system:

```text
mu_l^I = mu_l^N for every l,
Pi_I = Pi_N,
rho_l^parent = (1-phi_N) rho_l^I + phi_N rho_l^N,
R_h^N = 0,
R_lambda^N = 0.
```
