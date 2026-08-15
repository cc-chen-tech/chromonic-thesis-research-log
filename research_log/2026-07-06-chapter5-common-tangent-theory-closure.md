# Chapter 5 Onsager Equations to a Common-Tangent Closure

## Purpose

This note follows the theory-first reset: do not add another data pipeline or
scan before the Chapter 5 equations are written as a closed mathematical
problem.

The target is the open question in thesis Sections 5.4.5 and 5.5.3:

```text
What is the eigenvalue and eigenfunction of Ghat_theta?
How does one solve the self-consistent equation for H(theta) and lambda_1?
```

The answer is split into two levels:

1. The bare `Ghat` kernel has an analytic Legendre/spherical-harmonic
   structure.
2. The actual self-assembling nematic and I-N coexistence theory is a nonlinear
   finite-dimensional root problem.

## Thesis Equations Checked

PDF pages 117-125 / thesis pages 102-110 give the single-phase Onsager
construction. PDF pages 125-134 / thesis pages 110-119 give the two-population
I-N coexistence construction.

The single-phase ODF and length law are

```text
f_l(theta) =
  exp[-2 d rho l H(theta)] / Z_l[H]

Z_l[H] =
  integral_0^1 exp[-2 d rho l H(theta)] d cos(theta)

n_l / N_m =
  exp[-beta(J + lambda_1 l)]
  exp[d rho H_excl^2]
  Z_l[H].
```

The definition of the Onsager field is

```text
H(Omega) =
  sum_l (n_l / N_m) l
    integral f_l(Omega') k(Omega, Omega') dOmega',

k(Omega, Omega') = |sin gamma|.
```

Therefore the definition-consistent self-consistency equation is

```text
H(Omega) =
  [sum_l l exp[-beta lambda_1 l]
      integral k(Omega, Omega')
        exp[-2 d rho l H(Omega')] dOmega']
  /
  [sum_l exp[-beta lambda_1 l] Z_l[H]].
```

The final printed quotient in the thesis drops the leading `l` in the
numerator. Since the preceding definition of `H` contains `l`, the default
closure keeps `l`; the omitted-`l` formula is an erratum/regression variant.

## What the Eigenproblem Actually Solves

The bare operator

```text
(K q)(Omega) = integral |sin gamma(Omega, Omega')| q(Omega') dOmega'
```

is rotationally invariant. Its full-sphere eigenfunctions are spherical
harmonics. Under the thesis uniaxial and apolar reduction, the relevant basis
is

```text
P_0(mu), P_2(mu), P_4(mu), ...
mu = cos(theta).
```

This is enough to explain the leading nematic instability. In the half-range
normalization used by the current notes,

```text
Kbar[1] = pi / 4
Kbar[P_2] = -pi / 32 P_2.
```

It is not enough to solve the finite nematic state, because the kernel acts on

```text
exp[-2 d rho l H(mu)]
```

and this couples all retained Legendre modes, all retained lengths, and
`beta lambda_1`. Thus the eigenbasis is the representation and linear
stability tool; the nonlinear problem is still a root solve.

## Closed Single-Phase Residual

Use a finite length cutoff and an angular quadrature:

```text
l = 1, ..., Lmax
mu_i = cos(theta_i), i = 1, ..., M
w_i = quadrature weights on [0, 1]
K_ij = azimuth-averaged |sin gamma|
unknowns = h_i = H(mu_i), lambda = beta lambda_1.
```

Define

```text
Z_l(h) = sum_i w_i exp[-2 d rho l h_i]
A_l(h, lambda) = exp[-lambda l] Z_l(h).
```

The field update is

```text
T_i(h, lambda) =
  [sum_l l exp[-lambda l]
      sum_j w_j K_ij exp[-2 d rho l h_j]]
  /
  [sum_l A_l(h, lambda)].
```

The field residual is

```text
R_i = h_i - T_i(h, lambda).
```

The scalar normalization residual can be written as

```text
p_l = A_l / sum_m A_m
f_li = exp[-2 d rho l h_i] / Z_l
H_excl^2 = sum_l p_l l sum_i w_i f_li h_i

R_lambda =
  -beta J + d rho H_excl^2 + log(sum_l A_l).
```

So the single-phase thesis problem is

```text
R(h, lambda) = 0,
```

not a standalone linear eigenvalue problem. A modal truncation replaces `h_i`
by coefficients

```text
h(mu) = c_0 + c_2 P_2(mu) + c_4 P_4(mu) + ...
```

but it remains the same nonlinear residual.

## Why the Thesis I-N Formula Is Not Yet a Binodal

In Section 5.5 the thesis introduces two populations:

```text
n_I,l / N_m =
  exp[-beta(J + lambda_1 l)]

n_N,l / N_m =
  exp[-beta(J + lambda_1 l)]
  exp[d rho H_excl^2]
  Z_l[H].
```

This is a stationary two-population construction under a global molecule
constraint. It shows the expected length fractionation trend, but it does not
yet state the thermodynamic binodal in phase-density variables.

A physical I-N coexistence calculation must introduce

```text
rho_l^I = n_l^I / V_I
rho_l^N = n_l^N / V_N
v = V_N / (V_I + V_N)
rho_l^0 = parent aggregate-density distribution.
```

The finite root must enforce

```text
rho_l^0 = (1 - v) rho_l^I + v rho_l^N
mu_l^I = mu_l^N          for every retained l
Pi_I = Pi_N
nematic ODF stationarity.
```

This is the common-tangent version of the thesis coexistence problem.

## Phase Free Energy and Derivatives

For each phase `alpha in {I, N}`, use one phase free-energy density:

```text
beta f_alpha =
    sum_l rho_l^alpha [log rho_l^alpha - 1]
  + beta J_alpha sum_l rho_l^alpha
  + sum_l rho_l^alpha
      integral f_l^alpha log(4 pi f_l^alpha) dOmega
  + beta f_excluded,alpha
  + beta f_MS,alpha
  + beta f_solvent,alpha.
```

With

```text
B_lm^alpha =
  l m integral integral
    f_l^alpha(Omega) f_m^alpha(Omega')
    |sin gamma| dOmega dOmega',

beta f_excluded,alpha =
  (d_alpha / 2) G(phi_alpha)
  sum_l,m rho_l^alpha rho_m^alpha B_lm^alpha.
```

At ODF stationarity, the envelope theorem lets the density derivatives be taken
at fixed optimal ODF:

```text
beta mu_l^alpha =
  partial (beta f_alpha) / partial rho_l^alpha

beta Pi_alpha =
  sum_l rho_l^alpha beta mu_l^alpha - beta f_alpha.
```

The important rule is derivative consistency: any solvent, salt, counterion, or
crowding mechanism must enter through `f_alpha`, then produce both `mu_l` and
`Pi`. A pressure-only offset or a length-linear chemical-potential shift is a
diagnostic, not a final theory, unless it is integrated into such a free-energy
term.

## Balanced Finite Root

For a retained length grid of size `L` and `M` nematic modal variables, use

```text
unknowns =
  log rho_1^I, ..., log rho_L^I,
  log rho_1^N, ..., log rho_L^N,
  eta,                         # v = sigmoid(eta)
  nematic modal variables.
```

The residual vector is

```text
R_mu,l =
  beta mu_l^I - beta mu_l^N,
  l = 1, ..., L

R_Pi =
  beta Pi_I - beta Pi_N

R_lev,l =
  rho_l^0 - (1 - v) rho_l^I - v rho_l^N,
  l = 1, ..., L

R_ODF,m =
  projected nematic Onsager stationarity residuals,
  m = 1, ..., M.
```

The equation count matches the unknown count:

```text
L + 1 + L + M = 2L + 1 + M.
```

This is the finite system that should count as the real Chapter 5
I-N/fractionation closure. Low-order projections of `mu_l^I - mu_l^N` remain
useful only as diagnostics or continuation aids.

## How Recent Work Helps

Post-2019 work does not replace Lu's equations; it tells us how to close them
without breaking thermodynamics.

- De Michele 2019 revises self-assembly-driven nematic theory and is useful
  because it organizes orientational entropy, excluded volume, and
  Parsons-Lee finite-density corrections within a phase-boundary calculation.
- Berger 2024 supports natural iteration / modal ODF minimization as a valid
  way to solve the nonlinear ODF stationarity problem, rather than treating
  the finite nematic state as a closed analytic eigenproblem.
- Mrad et al. 2023 gives a modern chromonic aggregation route with
  Flory-Huggins/crowding-style thermodynamic terms. It is relevant only after
  those terms are expressed as `f_solvent/counterion/crowding` and checked
  through both `mu_l` and `Pi`.
- Classical polydisperse Onsager cloud-shadow work remains relevant for the
  numerical structure: finite cutoffs, parent distributions, common-tangent
  conditions, and shadow length enrichment are not optional details.

## Acceptance Criteria for the Next Claim

A future "Chapter 5 coexistence solved" claim should report:

```text
parent rho_l^0
rho_l^I, rho_l^N
v
nematic modal coefficients or ODFs
max_l |mu_l^I - mu_l^N|
|Pi_I - Pi_N|
max_l |rho_l^0 - (1-v)rho_l^I - v rho_l^N|
max_m |R_ODF,m|
mean_length_N / mean_length_I
```

Until these are small in one derivative-consistent free-energy model, the
result is a diagnostic closure rather than a solved binodal.

## Current Conclusion

The Chapter 5 theoretical closure is now:

```text
single phase:
  nonlinear residual R(h, beta lambda_1) = 0

I-N coexistence:
  length-resolved common-tangent root with mu_l, Pi, lever rule,
  and nematic ODF stationarity

physical extensions:
  solvent/counterion/crowding terms must be added through one free-energy
  density whose derivatives produce both chemical potentials and pressure.
```

This is the route that directly addresses the remaining thesis questions
without drifting back into data infrastructure.

## External Anchors Checked

- C. De Michele, "Theory of self-assembly-driven nematic liquid crystals
  revised", Liquid Crystals 46, 2019, DOI:
  https://doi.org/10.1080/02678292.2019.1645366.
- A. E. Berger, "Conditions under which a natural iterative method for
  calculating the orientation distribution of rodlike particles decreases the
  free energy at each step", Phys. Chem. Chem. Phys. 26, 2024, DOI:
  https://doi.org/10.1039/D4CP02217C.
- L. Mrad, L. Zhao, M. I. Espanol, L. Xu, and M. C. Calderer,
  "Aggregation phenomena in lyotropic chromonic liquid crystals",
  Communications in Nonlinear Science and Numerical Simulation 120, 2023,
  DOI: https://doi.org/10.1016/j.cnsns.2023.107139.
- P. B. Warren / P. Sollich style polydisperse Onsager cloud-shadow methods
  remain the structural reference for parent distributions, finite cutoffs,
  and cloud/shadow coexistence tests.
