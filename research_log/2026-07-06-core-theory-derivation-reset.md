# Core Theory Derivation Reset for Thesis Chapters 5-6

## Purpose

This note records the pivot back from computational infrastructure to the
formula-level theory problem. The immediate target is not another data or scan
pipeline. The target is to decide what the thesis equations actually require,
what can be analytic, what must be numerical, and how recent work should enter
without replacing the thesis model.

Primary PDF checks:

- Chapter 5 single-phase Onsager equations: PDF pages 117-125 / thesis pages
  102-110.
- Chapter 5 I-N coexistence and length fractionation: PDF pages 126-129 /
  thesis pages 111-114 for the printed two-population formulas, with the
  remaining Chapter 5 proof/conclusion material following afterward.
- Chapter 6 aligned-cylinder entropy: PDF pages 144-153 / thesis pages
  129-138.
- Chapter 10 chromonic open questions: PDF pages 249-250 / thesis pages
  234-235. Use as motivation only; the closure must come from Chapters 5-6
  free energies.

## 1. Chapter 5 Single-Phase Unknowns

The single-phase Onsager problem is not only an eigenproblem. The unknowns are

```text
H(theta)
lambda = beta lambda_1
{n_l / N_m}
{f_l(theta)}
```

After minimizing over ODFs at fixed `H` and `lambda`, the thesis gives

```text
f_l(theta) =
  exp[-2 d rho l H(theta)] / Z_l[H]

Z_l[H] =
  integral_0^1 exp[-2 d rho l H(theta)] d cos(theta).
```

The length law is

```text
n_l / N_m =
  exp[-beta (J + lambda_1 l)]
  exp[d rho H_excl^2]
  Z_l[H].
```

Normalization gives

```text
exp[-beta J + d rho H_excl^2]
  sum_l exp[-lambda l] Z_l[H] = 1.
```

The field definition gives

```text
H(Omega) =
  sum_l (n_l / N_m) l
    integral f_l(Omega') k(Omega, Omega') dOmega'.
```

Therefore the definition-consistent fixed point is

```text
H(Omega) =
  [sum_l l exp[-lambda l]
      integral k(Omega, Omega')
        exp[-2 d rho l H(Omega')] dOmega']
  /
  [sum_l exp[-lambda l] Z_l[H]].
```

Audit point:

The final printed quotient in the thesis text appears to omit the leading
factor `l` in the numerator, while the immediately preceding definition of
`H` contains it. The theory route should therefore keep two variants:

```text
R_def: definition-consistent numerator includes l
R_txt: literal printed quotient omits l
```

`R_def` is the default physical model; `R_txt` is a regression/erratum check.

## 2. What `Ghat` Can Solve Analytically

The operator

```text
(K q)(Omega) = integral |sin gamma(Omega, Omega')| q(Omega') dOmega'
```

is rotationally invariant. On the full sphere its eigenfunctions are spherical
harmonics. Under the thesis uniaxial/apolar reduction, the useful basis is

```text
P_0(mu), P_2(mu), P_4(mu), ...
```

The analytic part is therefore:

1. diagonalize or tabulate the Onsager kernel in even Legendre modes;
2. linearize the fixed point around the isotropic state;
3. identify the leading `P_2` instability/gain.

This does not solve the finite nematic state, because the source is nonlinear:

```text
exp[-2 d rho l H(mu)]
```

and `lambda` is coupled through length normalization. The full problem remains
a nonlinear residual in `(H, lambda)`.

## 3. Closed Finite Single-Phase Residual

Choose a quadrature grid

```text
mu_i = cos(theta_i), i = 1, ..., M
w_i = weights on [0, 1]
K_ij = azimuth-averaged |sin gamma|
l = 1, ..., Lmax
```

Unknowns:

```text
h_i = H(mu_i)
lambda = beta lambda_1
```

For each length:

```text
Z_l(h) = sum_i w_i exp[-2 d rho l h_i]
A_l(h, lambda) = exp[-lambda l] Z_l(h).
```

Definition-consistent field update:

```text
T_i(h, lambda) =
  [sum_l l exp[-lambda l]
      sum_j w_j K_ij exp[-2 d rho l h_j]]
  /
  [sum_l A_l(h, lambda)].
```

Residual:

```text
R_i = h_i - T_i(h, lambda).
```

Scalar normalization:

```text
p_l = A_l / sum_m A_m
f_li = exp[-2 d rho l h_i] / Z_l
H_excl^2 = sum_l p_l l sum_i w_i f_li h_i

R_lambda =
  -beta J + d rho H_excl^2 + log(sum_l A_l).
```

The closed single-phase problem is therefore

```text
R(h, lambda) = (R_1, ..., R_M, R_lambda) = 0.
```

A modal truncation

```text
h(mu) = c_0 + c_2 P_2(mu) + c_4 P_4(mu) + ...
```

turns the same equation into a smaller finite root. The existing modal work is
useful only because it solves this nonlinear residual; it should not be
described as an analytic solution of `Ghat`.

## 4. Chapter 5 I-N Coexistence and Fractionation

The coexistence problem requires two phases:

```text
rho_l^I, f_l^I(theta) = 1
rho_l^N, f_l^N(theta)
```

with phase densities

```text
rho_a,alpha = sum_l rho_l^alpha
c_alpha = sum_l l rho_l^alpha
```

and lever rule for the parent:

```text
rho_l^parent =
  (1 - v) rho_l^I + v rho_l^N.
```

The thesis stationary distributions imply a shared length multiplier, but a
physical binodal cannot be declared from that alone. The final coexistence
conditions must come from one phase-resolved free-energy density:

```text
mu_l^I = mu_l^N       for every retained l
Pi_I = Pi_N
parent lever rule
nematic ODF stationarity
```

where

```text
mu_l^alpha = partial f_alpha / partial rho_l^alpha
Pi_alpha = sum_l rho_l^alpha mu_l^alpha - f_alpha.
```

This gives the finite root:

```text
unknowns =
  rho_l^I, rho_l^N, v,
  nematic modal coefficients,
  lambda controls or equivalent normalization variables

residuals =
  mu_l^N - mu_l^I,
  Pi_N - Pi_I,
  rho_l^parent - [(1-v)rho_l^I + v rho_l^N],
  nematic ODF stationarity,
  normalization/gauge equations.
```

Low-order projections of `mu_l^N - mu_l^I` are diagnostics, not the final
fractionation theory. The recent affine-reservoir closure is useful because it
exposes the missing `mu_l` and `Pi` channels, but the real thesis solution is
the length-resolved binodal root above.

## 5. Chapter 6 Aligned Entropy to Arbitrary Orientation

Chapter 6 first counts aligned cylinders. In the less-dilute monodisperse
case, the key scalar is

```text
g(L) = 2 L - 1.
```

For a general rigid body, the thesis writes the entropy using a scalar excluded
volume `V_ex`. The unresolved step is to replace that scalar with an
orientation-dependent excluded body.

For slender rods, the Onsager excluded volume is

```text
V_ex(Omega, Omega') = 2 L^2 D |sin gamma|.
```

The first arbitrary-orientation replacement is

```text
Vbar_ex[f] =
  integral integral f(Omega) f(Omega')
    V_ex(Omega, Omega') dOmega dOmega'.
```

Then the dilute free-energy closure is

```text
beta f =
    rho (log rho - 1)
  + rho integral f(Omega) log f(Omega) dOmega
  + (rho^2 / 2) Vbar_ex[f].
```

The Chapter 6 less-dilute combinatorial entropy can be connected by defining
an effective excluded-cell factor

```text
g_eff[f] =
  g_parallel_lattice(L) + Vbar_ex[f] / v_cell,

g_parallel_lattice(L) = 2L - 1.
```

The aligned-cylinder limit should be checked as

```text
f(Omega) -> delta(Omega - Omega_0)
Vbar_ex[f] -> slender parallel-cylinder excluded volume
g_eff[f] -> thesis aligned g(L), after restoring lattice/endcap corrections.
```

Important distinction:

The Onsager slender-rod angular term gives zero for exactly parallel
centerlines. The thesis `g(L)=2L-1` is a lattice/endcap/free-line occupancy
factor, not only the continuous angular excluded-volume term. Therefore the
correct bridge is not `2 L^2 D |sin gamma| -> 2L - 1` directly. The bridge is

```text
g_eff[f] =
  g_parallel_lattice(L)
  + orientation-dependent extra excluded cell count.
```

This is the theoretical piece that should be made explicit before treating the
current Chapter 6 arbitrary-orientation ledger as a full entropy solution.

## 6. Unified Onsager and Maier-Saupe Free Energy

The minimal theory object is

```text
F =
  F_stack
  + F_mix
  + F_orient
  + F_excluded
  + F_meanfield
  + F_solvent/counterion/crowding.
```

For each phase:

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

Excluded-volume term:

```text
B_lm^alpha =
  l m integral integral
    f_l^alpha(Omega) f_m^alpha(Omega')
    |sin gamma| dOmega dOmega'

beta f_excluded,alpha =
  (d_alpha / 2) G(phi_alpha)
  sum_l,m rho_l^alpha rho_m^alpha B_lm^alpha.
```

Maier-Saupe term:

```text
beta f_MS,alpha =
  -(epsilon_alpha / 2)
  [sum_l rho_l^alpha q_l S_l^alpha]^2.
```

Solvent/counterion/crowding terms may be added only if they supply both

```text
mu_l = partial f / partial rho_l
Pi = sum_l rho_l mu_l - f.
```

A pressure-only offset or a chemical-potential-only shift can be a diagnostic
channel, but it is not a physical theory until it is assigned to a free-energy
term with the correct derivatives.

## 7. Role of 2019-Present Literature

Recent papers help with method and missing physical terms, not by replacing the
thesis equations.

- De Michele/Cuetos et al. 2019 self-assembly-driven nematic theory supplies a
  modern free-energy organization for polydisperse aggregates, orientational
  entropy, and Parsons-Lee finite-density corrections.
- Berger 2024 supplies the numerical lesson: ODFs in Onsager-type theories are
  naturally solved by grid or modal natural iteration, not by trying to find a
  closed analytic `Ghat` eigenfunction for the nonlinear state.
- 2020-present chromonic simulations and solvent/counterion studies should be
  used only after the free-energy derivative ledger is explicit, because they
  calibrate `J_eff`, `D_eff`, screening, or counterion release parameters.

## 8. Next Mathematical Steps

1. Freeze `R_def` and `R_txt` as two Chapter 5 single-phase residual variants.
2. Derive the `P_2` linearization of `R_def` around isotropic `H`.
3. Use the modal nonlinear root as the default single-phase backend.
4. Write the I-N binodal root in length-resolved `mu_l` and `Pi`, not only in
   low-order projections.
5. For Chapter 6, derive

   ```text
   g_eff[f] = g_parallel_lattice(L) + Delta g_orientation[f]
   ```

   and verify that `Delta g_orientation[f]` vanishes in the aligned limit while
   increasing toward the isotropic Onsager average.
6. Only then map solvent, salt, counterion, and crowding mechanisms into
   `F_solvent/counterion/crowding`.

## Current Judgment

The existing computational infrastructure is useful, but it is not itself the
core theory solution. The core problem is now well-defined:

```text
Chapter 5:
  nonlinear length-resolved Onsager residual for (H, lambda)
  plus a true thermodynamic I-N binodal root.

Chapter 6:
  aligned lattice entropy plus orientation-dependent excluded-cell correction,
  with the Onsager second-virial limit as the continuous-orientation anchor.

Unified theory:
  one phase-resolved free energy whose derivatives give both mu_l and Pi.
```

That is the theory-first path for the next step.
