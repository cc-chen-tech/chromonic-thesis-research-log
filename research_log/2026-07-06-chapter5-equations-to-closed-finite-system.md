# Chapter 5 Onsager Equations: From Thesis Formulas to a Closed Finite System

## Purpose

This note deliberately resets the work from data plumbing back to the thesis
formulas. The target is not another scan script. The target is to state the
mathematical structure that has to be solved before Chapter 5 coexistence,
Chapter 6 arbitrary-orientation entropy, and the Onsager/Maier-Saupe unified
free energy can be considered closed.

Primary thesis locations, with the PDF-page / thesis-page distinction kept
explicit:

- Chapter 5, PDF pages 117-125 / thesis pages 102-110: single-phase Onsager
  nematic self-consistency.
- Chapter 5, PDF pages 126-129 / thesis pages 111-114: I-N coexistence and
  length-fractionation formulas following the two-population setup.
- Chapter 6, PDF pages 144-153 / thesis pages 129-138: aligned-cylinder and
  rigid-body mixing entropy.
- Chapter 10, PDF pages 249-250 / thesis pages 234-235: open questions on
  arbitrary orientation, unified Onsager/Maier-Saupe theory, solvent effects,
  and nematic length distributions.

## 1. Single-Phase Chapter 5 Problem

The thesis defines the Onsager kernel and volume-exclusion field as

```text
k(Omega, Omega') = |sin gamma|

G(theta) = Ghat_theta' k(Omega, Omega')
H(theta) = G(theta) / N_m
```

After minimizing the free energy with respect to the length population and ODF,
the length-dependent ODF is

```text
f_l(theta)
  = exp[-2 d rho l H(theta)] / Z_l[H]

Z_l[H]
  = integral_0^1 exp[-2 d rho l H(theta)] d cos(theta).
```

The length law is

```text
n_l / N_m
  = exp[-beta(J + lambda_1 l)]
    exp[d rho H_excl^2]
    Z_l[H],
```

where

```text
H_excl^2 = Ghat_theta Ghat_theta' k(Omega, Omega') / N_m^2.
```

The aggregate-number normalization gives the scalar equation

```text
exp[-beta J + d rho H_excl^2]
  sum_l exp[-beta lambda_1 l] Z_l[H] = 1.
```

The self-consistency definition gives

```text
H(Omega)
  = sum_l (n_l / N_m) l
      integral f_l(Omega') k(Omega, Omega') dOmega'.
```

Substitution gives the natural finite object:

```text
H(Omega)
  = C[H, lambda_1]
    sum_l l exp[-beta lambda_1 l]
      integral k(Omega, Omega')
        exp[-2 d rho l H(Omega')] dOmega',

C[H, lambda_1]
  = exp[-beta J + d rho H_excl^2].
```

Using the scalar normalization to eliminate `C`, the fixed point is

```text
H(Omega)
  =
  [sum_l l exp[-beta lambda_1 l]
      integral k(Omega, Omega') exp[-2 d rho l H(Omega')] dOmega']
  /
  [sum_l exp[-beta lambda_1 l] Z_l[H]].
```

Important audit: the final quotient printed in the thesis omits the factor
`l` in the numerator, but the preceding definition of `H` contains `l`. The
definition-consistent route keeps `l`; the omitted-`l` version is a separate
textual variant to test, not the default theory.

## 2. What the Ghat Eigenproblem Solves, and What It Does Not

The bare operator

```text
(K q)(Omega) = integral |sin gamma(Omega, Omega')| q(Omega') dOmega'
```

is rotationally invariant. Therefore its full-sphere eigenfunctions are
spherical harmonics; under the uniaxial and apolar reduction they become even
Legendre modes.

The useful analytic result is:

```text
linear representation: q(mu) = sum_n c_{2n} P_{2n}(mu)
leading nematic channel: P_2(mu)
```

This answers the "eigenfunction" part only in the linearized sense. It does not
solve the finite-nematic Chapter 5 model because the actual source is

```text
exp[-2 d rho l H(Omega)]
```

and the scalar `lambda_1` is coupled to `H` through the length normalization.
Thus `Ghat` supplies a basis and instability diagnostic, not a closed analytic
solution.

## 3. Closed Finite Residual for Chapter 5

Use an axisymmetric quadrature

```text
mu_i = cos(theta_i), i = 1, ..., M
w_i = quadrature weights on [0, 1]
l = 1, ..., Lmax
K_ij = azimuth-averaged |sin gamma|
```

Unknowns:

```text
h_i = H(mu_i)
lambda = beta lambda_1
```

For a trial `(h, lambda)`, define

```text
Z_l(h) = sum_i w_i exp[-2 d rho l h_i]
A_l(h, lambda) = exp[-lambda l] Z_l(h)
```

The field update is

```text
T_i(h, lambda)
  =
  [sum_l l exp[-lambda l]
      sum_j w_j K_ij exp[-2 d rho l h_j]]
  /
  [sum_l A_l(h, lambda)].
```

The field residual is

```text
R_i = h_i - T_i(h, lambda), i = 1, ..., M.
```

The scalar normalization residual is

```text
p_l = A_l / sum_m A_m
f_li = exp[-2 d rho l h_i] / Z_l
H_excl^2 = sum_l p_l l sum_i w_i f_li h_i

R_lambda = -beta J + d rho H_excl^2 + log(sum_l A_l).
```

The single-phase problem is therefore exactly:

```text
R(h, lambda) = 0
```

with `M + 1` unknowns and `M + 1` equations. A Legendre truncation replaces
`h_i` by coefficients

```text
h(mu) = c_0 + c_2 P_2(mu) + c_4 P_4(mu) + ...
```

and projects `R_i` onto the same modes. This is the right reduced system
because it remains a nonlinear residual, not a linear eigenvalue solve.

## 4. Solution Method Before Code

The mathematically clean order is:

1. Linearize around isotropic `h(mu)=h_0`.
2. Use the `P_2` gain to locate the nematic instability.
3. Start above threshold from a small `P_2` perturbation.
4. Solve `R_lambda=0` for each trial field.
5. Apply damped natural iteration

   ```text
   h_new = (1 - omega) h_old + omega T(h_old, lambda(h_old)).
   ```

6. Monitor the minimized free energy or residual norm.
7. Use Anderson or Newton only once the natural iteration identifies the basin.

Modern work is useful here as a method constraint, not as a replacement for the
thesis equations. In particular, the 2019 revised self-assembly-driven nematic
theory gives a thermodynamic scaffold for orientational entropy, excluded
volume, and Parsons-Lee finite-density corrections; it does not remove the
need to solve Lu's length-resolved nonlinear residual.

## 5. I-N Coexistence and Length Fractionation

The thesis introduces separate populations

```text
n_I,l
n_N,l
f_l^N(theta)
```

with one global molecule constraint

```text
sum_l l (n_I,l + n_N,l) = N.
```

The stationary distributions printed in Chapter 5 are

```text
n_I,l / N_m
  = exp[-beta(J + lambda_1 l)]

n_N,l / N_m
  = exp[-beta(J + lambda_1 l)]
    exp[d rho H_excl^2]
    Z_l[H].
```

The combined normalization is

```text
exp[-beta J]
  sum_l exp[-beta lambda_1 l]
    (1 + exp[d rho H_excl^2] Z_l[H])
  = 1.
```

The nematic field equation has the same nonlinear kernel structure as the
single-phase problem, but its denominator is the nematic aggregate count.

This is not yet a physical binodal unless the following thermodynamic
conditions are imposed from one free-energy density:

```text
mu_l^I = mu_l^N, for all retained l
Pi_I = Pi_N
c_total = (1 - v) c_I + v c_N
0 < v < 1
Nematic ODF stationarity
```

The finite root should therefore use phase densities

```text
rho_l^I = n_l^I / V_I
rho_l^N = n_l^N / V_N
c_alpha = sum_l l rho_l^alpha
rho_a,alpha = sum_l rho_l^alpha
```

and compute both

```text
mu_l^alpha = partial f_alpha / partial rho_l^alpha
Pi_alpha = sum_l rho_l^alpha mu_l^alpha - f_alpha
```

from the same phase free energy. Low-order projections of `mu_l^N - mu_l^I`
are useful diagnostics, but the final fractionation theory must face the
length-resolved vector.

## 6. Chapter 6 Arbitrary-Orientation Cylinder Entropy

Chapter 6 derives aligned-cylinder mixing entropy. In the less dilute aligned
monodisperse case, the thesis obtains an excluded-length factor

```text
g(L) = 2L - 1
```

and a nonideal mixing entropy of the form

```text
Delta S_mix / k_B
  = -N ln[N / (N L + N_s)]
    - [(N L + N_s - N g(L)) / g(L)]
      ln[(N L + N_s - N g(L)) / (N L + N_s)].
```

The open Chapter 10 question is how to remove the assumption that all cylinders
are aligned. The first controlled replacement is to promote the scalar
excluded body to an ODF-averaged excluded volume:

```text
Vbar_ex[f]
  = integral integral f(Omega) f(Omega')
      V_ex(Omega, Omega') dOmega dOmega',

V_ex(Omega, Omega') = 2 L^2 D |sin gamma|.
```

For one monodisperse rigid-cylinder species, the dilute arbitrary-orientation
free energy is then

```text
beta f =
    rho (log rho - 1)
  + rho integral f(Omega) log f(Omega) dOmega
  + (rho^2 / 2) Vbar_ex[f].
```

This is the Onsager second-virial limit. To recover Chapter 6's less-dilute
lattice entropy, the next theoretical step is not to replace this by a scan,
but to identify an effective excluded-cell volume

```text
g_eff[f] ~ <V_ex(Omega, Omega')>_f / v_solvent
```

and insert it into the same combinatorial form, then check the aligned limit:

```text
f(Omega) -> delta(aligned) gives g_eff -> g(L)
```

up to the finite-cylinder end-cap and lattice-discretization terms that are
absent from the slender Onsager kernel.

## 7. Unified Onsager/Maier-Saupe Free Energy

The unified theory should be written before adding corrections:

```text
F = F_stack + F_mix + F_orient + F_excluded + F_meanfield + F_solvent.
```

Phase-resolved dimensionless density:

```text
beta f_alpha =
    sum_l rho_l^alpha [log rho_l^alpha - 1]
  + beta J sum_l rho_l^alpha
  + sum_l rho_l^alpha integral f_l^alpha log(4 pi f_l^alpha) dOmega
  + beta f_excluded,alpha
  + beta f_MS,alpha
  + beta f_solvent,alpha.
```

The excluded-volume term can be written as

```text
B_lm^alpha =
  l m integral integral
    f_l^alpha(Omega) f_m^alpha(Omega')
    |sin gamma| dOmega dOmega'

beta f_excluded,alpha =
  (d_alpha / 2) G(phi_alpha)
  sum_l,m rho_l^alpha rho_m^alpha B_lm^alpha.
```

The Maier-Saupe attraction can be represented as

```text
beta f_MS,alpha =
  -(epsilon_alpha / 2)
  [sum_l rho_l^alpha q_l S_l^alpha]^2.
```

This form makes the signs explicit:

- Onsager excluded volume penalizes orientational disorder through an entropic
  pair term and favors nematic order at high density or long length.
- Maier-Saupe attraction lowers the free energy of aligned aggregates.
- Solvent, salt, counterion, and crowding terms must supply both `mu_l` and
  `Pi`; pressure-only or chemical-potential-only patches are not a theory.

## 8. Immediate Theoretical Work Items

1. Derive the `P_2` linearization of the definition-consistent residual and
   keep the omitted-`l` thesis variant as a side check.
2. Treat the current direct modal root as the single-phase backend and stop
   spending effort on full-grid plumbing unless the modal truncation fails.
3. Write the coexistence root directly in variables
   `(rho_I, rho_N, v, modal coefficients, lambda controls)` and compute
   `mu_l` and `Pi` from the same `f_alpha`.
4. For Chapter 6, derive `g_eff[f]` from the ODF-averaged excluded volume and
   test the aligned limit before adding solvent/counterion details.
5. Only after items 1-4 are internally closed should 2019-present solvent,
   counterion, or crowding papers be used to choose `F_solvent`.

## Current Conclusion

The right next step is not more data infrastructure. The single-phase Chapter 5
problem is a nonlinear finite residual for `(H, lambda_1)`, with Legendre modes
as a basis. The I-N/fractionation problem is a thermodynamic root over
length-resolved chemical potentials, pressure, and lever rule. The Chapter 6
open problem is an ODF-averaged excluded-volume entropy that must reduce to the
aligned-cylinder combinatorial formula. The unified free energy above is the
minimal mathematical object on which later solvent, salt, counterion, and
crowding mechanisms should be built.

## Checked External Anchor

- A. Cuetos et al., "Theory of self-assembly-driven nematic liquid crystals
  revised", Liquid Crystals 46, 2019, DOI: 10.1080/02678292.2019.1645366.
  Use: thermodynamic organization and finite-density correction scaffold, not a
  replacement for Lu's length-resolved equations.
