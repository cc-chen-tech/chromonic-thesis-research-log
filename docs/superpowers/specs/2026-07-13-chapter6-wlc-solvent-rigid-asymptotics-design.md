# Chapter 6 WLC-Solvent Rigid Asymptotics Design

## Objective

Determine whether explicit hard-sphere solvent and the orientation-independent
spherocylinder terms change the Chapter 5 high-persistence exponents, and
derive the solvent-dependent prefactors without fitting finite-`l_p` binodal
tables.

The result is restricted to the homogeneous uniaxial, second-virial,
`U=0` WLC-solvent functional.  A fixed nonzero Maier-Saupe attraction is an
asymptotically relevant perturbation and is not absorbed into these formulas.

## Isotropic limiting state

Define

```text
d = D L_0^2,
a = pi(D+D_s)^2 L_0/4,
b = pi(D+D_s)^3/6,
c = 4 pi D^3/3,
E_ss = 4 pi D_s^3/3.
```

For an isotropic geometric length distribution, let `r` be the geometric
ratio, `rho` the molecular density, `rho_a=rho(1-r)` the aggregate density,
and `rho_s` the solvent density.  The annealed mass action, zero limiting
physical monomer chemical potential, and solvent reservoir condition are

```text
0 = log[rho(1-r)^2/r] + beta J
    + pi D^2 L_0 rho + c rho_a + b rho_s,           (1)
0 = log r + pi d rho/2 + pi D^2 L_0 rho_a
    + a rho_s,                                      (2)
mu_s^R = log rho_s + E_ss rho_s + a rho + b rho_a. (3)
```

Equations (1)-(3) are a closed three-dimensional root problem.  They replace
the Chapter 5 scalar condition `mu_I(rho_I*)=0`.

The limiting isotropic pressure is

```text
Pi_I* = rho_a + rho_s + pi d rho^2/4
        + pi D^2 L_0 rho rho_a
        + 2 pi D^3 rho_a^2/3
        + rho_s(a rho+b rho_a)
        + E_ss rho_s^2/2.                           (4)
```

## Nematic solvent expulsion

The Chapter 5 polar WLC boundary layer still fixes

```text
rho_N ~ R l_p^(1/5),
alpha ~ A l_p^(4/5).
```

The solvent equation in the nematic phase gives

```text
log rho_s,N = mu_s^R-a rho_N-b rho_a,N-E_ss rho_s,N
            = mu_s^R-a R l_p^(1/5)+o(l_p^(1/5)).   (5)
```

Thus a finite-size hard-sphere solvent is exponentially expelled from the
singular nematic boundary layer.  Its cross pressure is exponentially small.

## Leading powers and prefactors

The orientation-independent length term has two distinct roles.  Its pressure
is `pi D^2 L_0 rho_N rho_a,N`, but its derivative also contributes the
length-independent cost `pi D^2 L_0 rho_N` to every aggregate.  Hence the
dominant tail amplitude is

```text
q_N = exp[-beta J-pi D^2 L_0 rho_N+o(1)].          (6)
```

This term is subleading in pressure but singular in the annealed mass action.
It changes the Chapter 5 pure length and tail powers into stretched
exponentials.

With `q=exp(-beta J)` and `Pi_I*` from equation (4),

```text
R = [sqrt(2)Pi_I*/(d^(2/3)pi^(1/3))]^(3/5),       (7)
A = (d R sqrt(pi))^(2/3),                          (8)
K = (d R sqrt(pi))^(4/3),                          (9)
M = sqrt(Pi_I*/(sqrt(2)q)),                       (10)
C_tau = 1/M,                                      (11)
C_S = 3/(2A),                                     (12)
C_L = sqrt(A),                                    (13)
B = pi D^2 L_0 R/2.                               (14)
```

Therefore

```text
rho_N       ~ R l_p^(1/5),
<l>_N       ~ M l_p^(1/2) exp(B l_p^(1/5)),
-tau_N      ~ C_tau l_p^(-1/2) exp(-B l_p^(1/5)),
1-S_N       ~ C_S l_p^(-4/5),
k            ~ K l_p^(3/5),
modal scale ~ C_L l_p^(2/5).                      (15)
```

Consequently

```text
rho_a,N ~ (R/M)l_p^(-3/10)exp(-B l_p^(1/5)),
Pi_length ~ l_p^(-1/10)exp(-B l_p^(1/5)),
Pi_end ~ l_p^(-3/5)exp(-2B l_p^(1/5)).             (16)
```

Explicit solvent changes the algebraic prefactors through the isotropic root
and pressure.  Finite cylinder diameter adds the stretched-exponential factor;
the Chapter 5 pure powers are recovered when `D^2 L_0 R -> 0`.

## Maier-Saupe relevance

At fixed `U>0`, the nematic mean-field pressure scales as

```text
Pi_MS ~ -U L_0^2 rho_N^2/2 = O(l_p^(2/5)).        (17)
```

This is larger than the `O(1)` Onsager pressure balance.  Therefore fixed
`U>0` is not a regular correction to the `U=0` rigid boundary layer; a joint
`U -> 0`, `l_p -> infinity` scaling or a different branch analysis is needed.

## Verification gates

1. Equations (1)-(3) close to numerical tolerance and all densities lie in
   their physical domains.
2. Equation (4) equals the isotropic virial pressure evaluated independently.
3. Setting `D_s=0` and taking `mu_s^R` very negative recovers the corresponding
   no-solvent spherocylinder limit, not the diameter-one Chapter 5 units.
4. Equations (7)-(14) close the leading mass and pressure balances.
5. The predicted solvent logarithm, stretched exponential, and correction
   hierarchy are evaluated at finite persistence without exponent fitting.
6. Existing Chapter 5 rigid-asymptotic and Chapter 6 WLC-solvent tests remain
   unchanged and pass.

## Claim boundary

This step establishes a formal matched asymptotic expansion with independently
verified algebraic balances.  It does not provide a uniform nonlinear error
bound, prove the crossover persistence for every parameter set, or solve the
fixed-`U>0` singular limit.
