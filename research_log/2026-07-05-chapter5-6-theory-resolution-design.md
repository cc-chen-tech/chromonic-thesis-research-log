# Chapter 5-6 Theory Resolution Design From 2019-Present Work

## Scope

This note resets the next step back to theory closure. The goal is not to add
another data pipeline. The goal is to turn the unresolved equations in Chapters
5 and 6 into finite mathematical problems whose numerical solution has a clear
thermodynamic meaning.

The thesis leaves three coupled gaps:

1. Chapter 5: solve the Onsager self-consistent equations for `H(theta)` and
   `lambda_1`.
2. Chapter 5: compute isotropic-nematic coexistence with length fractionation.
3. Chapter 6 and Chapter 10: replace aligned-cylinder mixing entropy by an
   arbitrary-orientation form, so Onsager excluded volume and Maier-Saupe
   attraction can live in one free energy.

## What Recent Work Changes

Recent work does not give a closed-form analytic solution of Lu's Chapter 5
model. It does give better closure methods.

### De Michele 2019

De Michele's revised self-assembly-driven nematic theory is the closest modern
template for Chapter 5. It writes the free energy as

```text
F = F_id + F_st + F_or + F_excl
```

for a polydisperse mixture of self-assembled chains and uses a Parsons-Lee
factor to approximate higher virial contributions. The 2019 revision focuses on
two improvements that matter here: a modified Parsons-Lee factor and a better
orientational-entropy treatment. It also calculates coexistence by imposing
equal pressure and chemical potential between isotropic and nematic phases.

Use here:

- keep Lu's length-resolved aggregation structure, but replace the scalar
  Onsager correction by a phase-resolved Parsons-Lee/scaled-excluded-volume
  factor;
- treat orientational entropy as an explicit free-energy term, not only as a
  hidden log partition factor;
- solve coexistence from free-energy derivatives and pressure, not from branch
  comparison alone.

Limitation:

- De Michele reduces the length distribution to a tractable average-chain-length
  theory. Lu's thesis wants a fully length-resolved chromonic distribution, so
  we should use De Michele as a thermodynamic scaffold, not copy its reduction
  wholesale.

### Berger 2024

Berger analyzes natural iteration for ODFs of rodlike particles and gives
conditions under which the full natural-iteration step decreases the free
energy. This is directly relevant to Lu's unresolved question about how to solve
the self-consistent `H(theta)` equation.

Use here:

- solve the nonlinear ODF equation by damped natural iteration or Anderson
  acceleration, with free-energy descent checks;
- use Legendre modes only for linear stability and diagnostics;
- switch to Newton/Krylov only after the natural iteration has found a nearby
  basin.

Limitation:

- Berger treats a single ODF model. Lu's Chapter 5 has length-dependent ODFs
  and a coupled `lambda_1` normalization, so the iteration must be wrapped in an
  outer length-distribution update.

### 2021-2025 Chromonic Solvent/Crowding Work

Mrad et al. model chromonic aggregation with Flory-Huggins mixing, nematic
elasticity, and surface terms in a biphasic setting. Cheon and Jeong's 2024
DSCG/D2O work links solvent isotope effects to counterion binding and changed
interaggregate electrostatic repulsion. Paparini's 2025 review emphasizes that
chromonic systems often have broad biphasic regions and that continuum modeling
remains unsettled.

Use here:

- keep solvent/counterion/crowding terms as phase-structured free-energy terms;
- do not insert them before the Onsager/coexistence backbone is closed;
- use them later to break degeneracies that scalar density-only corrections
  cannot break.

Limitation:

- these works help calibrate and interpret extra terms; they do not solve Lu's
  Chapter 5 equations by themselves.

## Problem 1: Chapter 5 Single-Phase Onsager Closure

The thesis has

```text
k(Omega, Omega') = |sin gamma|
H(theta) = G(theta) / N_m
f_l(theta) = exp[-2 d rho l H(theta)] / Z_l[H]
Z_l[H] = integral exp[-2 d rho l H(theta)] d cos(theta)
```

and the length law

```text
n_l / N_m
  = exp[-beta(J + lambda_1 l)] exp[d rho H_excl^2] Z_l[H].
```

The aggregate normalization gives

```text
exp[-beta J + d rho H_excl^2]
  sum_l exp[-beta lambda_1 l] Z_l[H] = 1.
```

The definition of `H` gives the self-consistent equation

```text
H(Omega)
  = [sum_l l exp[-beta lambda_1 l]
       integral k(Omega, Omega') exp[-2 d rho l H(Omega')] dOmega']
    / [sum_l exp[-beta lambda_1 l] Z_l[H]].
```

Important audit:

The final quotient printed in the thesis text drops the factor `l` in the
numerator, but the definition

```text
H = sum_l (n_l / N_m) l integral f_l k
```

requires it. The theory branch should keep `l` and preserve the omitted-`l`
variant only as a check.

### Finite Residual

Use an axisymmetric grid `mu_i = cos(theta_i)` and a finite length cutoff
`l = 1, ..., Lmax`.

Unknowns:

```text
h_i = H(mu_i), i = 1, ..., M
lambda = beta lambda_1
```

Define

```text
Z_l(h) = sum_i w_i exp[-2 d rho l h_i]
A_l(h, lambda) = exp[-lambda l] Z_l(h)
K_ij = azimuth-averaged |sin gamma|
```

Then

```text
T_i(h, lambda)
  = [sum_l l exp[-lambda l]
       sum_j w_j K_ij exp[-2 d rho l h_j]]
    / [sum_l A_l(h, lambda)]
```

and the field residual is

```text
R_i = h_i - T_i(h, lambda).
```

Compute

```text
p_l = A_l / sum_m A_m
f_li = exp[-2 d rho l h_i] / Z_l
H_excl^2 = sum_l p_l l sum_i w_i f_li h_i
```

and close the scalar normalization with

```text
R_lambda = -beta J + d rho H_excl^2 + log(sum_l A_l).
```

This turns the first unresolved thesis question into

```text
R(h, lambda) = 0.
```

### What Is Analytic

The bare operator

```text
(K q)(Omega) = integral |sin gamma| q(Omega') dOmega'
```

is rotationally invariant. Its eigenfunctions are spherical harmonics; under a
uniaxial ansatz they reduce to Legendre polynomials. The first nematic channel
is `P_2(cos theta)`.

This answers only the linearized eigenfunction question. The full problem is
not a linear eigenproblem because the source is

```text
exp[-2 d rho l H(Omega)]
```

and `lambda_1` is coupled to `H` through length normalization.

### Solution Method

1. Use `P_2` linearization to locate the isotropic instability threshold.
2. Start above threshold with a small `P_2` perturbation.
3. Use natural iteration:

   ```text
   h_new = (1 - omega) h_old + omega T(h_old, lambda(h_old))
   ```

   where `lambda(h_old)` solves `R_lambda = 0`.

4. Monitor the reduced free energy after each step; apply damping if a full
   step increases it.
5. Use Anderson or Newton-Krylov only after the natural iteration has a stable
   basin.

This is the point where Berger 2024 is useful: it supports a monotone ODF
iteration mindset instead of treating `Ghat_theta` as a one-shot eigenproblem.

## Problem 2: I-N Coexistence and Length Fractionation

The thesis writes separate populations:

```text
n_I,l
n_N,l
f_l^N(theta)
```

with one global molecule constraint

```text
sum_l l (n_I,l + n_N,l) = N.
```

The free-energy densities should be made phase-resolved:

```text
f_I = f_stack[n_I] + f_mix[n_I] + f_solvent,I[n_I]

f_N = f_stack[n_N]
    + f_mix[n_N]
    + f_orient[n_N, f_l]
    + f_excluded[n_N, f_l]
    + f_meanfield[n_N, f_l]
    + f_solvent,N[n_N, f_l].
```

The coexistence equations are

```text
mu_l^I = mu_l^N  for all l
Pi_I = Pi_N
rho_total = (1 - v) rho_I + v rho_N
0 < v < 1
```

where

```text
mu_l^alpha = partial f_alpha / partial n_l^alpha
Pi_alpha = -f_alpha + sum_l n_l^alpha mu_l^alpha.
```

### Finite Root Design

For a cutoff `Lmax`, the exact root can be written with unknowns

```text
{n_I,l}_{l<=Lmax}
{n_N,l}_{l<=Lmax}
h_i
v
```

and equations

```text
stationarity of I phase
stationarity of N phase
H fixed point in N phase
mu_l^I - mu_l^N = 0, l = 1, ..., Lmax
Pi_I - Pi_N = 0
global molecule conservation
normalizations/admissibility
```

This is large but unambiguous.

The reduced finite-dimensional version uses the fact that the ideal stacking
and mixing terms make length distributions close to exponential families:

```text
log n_l^I = a_I - lambda_I l
log n_l^N = a_N - lambda_N l + internal_log_factor_l^N.
```

If

```text
mu_l^N - mu_l^I
```

is nearly affine in `l`, equality of chemical potentials can be projected onto
`span{1, l}`. If the residual has curvature in `l`, the affine closure is not a
binodal; it is only a diagnostic. That is exactly why the current residual logs
must not be interpreted as a solved coexistence curve.

### What 2019-Present Work Helps With

De Michele 2019 gives the thermodynamic template:

```text
minimize each phase free energy with respect to its internal variables;
impose equal pressure and chemical potential.
```

For Lu's length-resolved theory, the practical route is:

1. Use De Michele-style Parsons-Lee factors as a finite-density excess term.
2. Keep Lu's length-resolved `n_l` and `f_l(theta)` rather than collapsing all
   lengths to one average `M`.
3. Solve cloud/shadow coexistence first:

   ```text
   one phase infinitesimal, v -> 0 or v -> 1
   ```

   because the lever rule is then simpler and fractionation is easiest to
   diagnose.

4. Then solve the full two-phase root with `v` free.

### Minimum Acceptance Criteria

A computed I-N solution should not be called a binodal unless all of the
following hold:

```text
max_l |mu_l^I - mu_l^N| is small over the retained length range
|Pi_I - Pi_N| is small
both phases are stationary with respect to their internal ODF/length variables
the lever rule closes the requested total molecule density
the result is stable under increasing Lmax and angular-grid resolution
```

## Problem 3: Chapter 6 Arbitrary-Orientation Cylinder Entropy

Chapter 6 counts aligned cylinders on a lattice. The less-dilute result is

```text
Delta S_mix / kB
  = -N ln[N / f(V1)]
    - (1 / V_ex) (f(V1) - N V_ex)
      ln[(f(V1) - N V_ex) / f(V1)].
```

For aligned cylinders, `V_ex` is a scalar such as `L` or `2L - 1` in lattice
units. Chapter 10 then asks how to incorporate non-aligned Onsager excluded
volume:

```text
V_excl(Omega, Omega') = 2 L^2 D |sin gamma|.
```

### First Closure

The minimal arbitrary-orientation replacement is the ODF-averaged excluded
volume

```text
Vbar_ex[f]
  = integral integral f(Omega) f(Omega')
      V_excl(Omega, Omega') dOmega dOmega'.
```

Then the aligned-cylinder formula becomes a controlled limit:

```text
Vbar_ex[f_aligned] -> V_ex,aligned.
```

A first finite-density entropy correction is therefore

```text
Delta S_mix[f] / kB
  ~= -N ln[N / f(V1)]
      - (1 / Vbar_ex[f]) (f(V1) - N Vbar_ex[f])
        ln[(f(V1) - N Vbar_ex[f]) / f(V1)].
```

This is not the final exact entropy, because replacing an orientation-dependent
free-volume operator by its average discards correlations. But it is the
correct first closure if the target is to combine Chapter 6 entropy with the
Chapter 5 Onsager kernel.

### Better Closure

A better formulation is to stop treating this term as a separate combinatorial
entropy and instead write it as a finite-density excess free energy:

```text
F_mix+excl
  = kB T sum_l n_l log n_l
  + kB T sum_l n_l integral f_l log f_l
  + kB T G(phi) / 2
      sum_l,m n_l n_m integral integral
        f_l f_m V_excl(l, m, Omega, Omega') dOmega dOmega'.
```

where `G(phi)` is a Parsons-Lee or scaled-particle factor. This automatically
includes arbitrary orientation and has the aligned case as a limit.

## Problem 4: Unified Onsager and Maier-Saupe Free Energy

The unified free energy should be written before adding correction scans:

```text
F = F_stack
  + F_mix
  + F_orient
  + F_excluded
  + F_meanfield
  + F_solvent/counterion.
```

With length-resolved variables:

```text
n_l^alpha
f_l^alpha(Omega)
alpha in {I, N}
```

the terms are:

```text
F_stack = sum_alpha sum_l n_l^alpha J_l

F_mix = kB T sum_alpha sum_l n_l^alpha
          [log n_l^alpha - 1]

F_orient = kB T sum_alpha sum_l n_l^alpha
          integral f_l^alpha log(4 pi f_l^alpha)

F_excluded = kB T / 2 sum_alpha G_alpha(phi_alpha)
          sum_l,m n_l^alpha n_m^alpha
          integral integral f_l^alpha f_m^alpha
          V_excl(l,m,Omega,Omega') dOmega dOmega'

F_meanfield = -1/2 sum_alpha epsilon_alpha
          [sum_l n_l^alpha q_l S_l^alpha]^2

F_solvent/counterion = phase-structured effective term
          calibrated only after the Onsager/coexistence backbone closes.
```

This structure separates two physically different effects:

- Onsager/Parsons-Lee hard-core terms penalize excluded volume and can drive
  alignment by reducing excluded volume.
- Maier-Saupe terms are attractive mean-field alignment terms and can favor
  long aligned aggregates if `q_l` grows with `l`.

Therefore the Maier-Saupe term should not be used to fix the current missing
positive nematic length penalty unless its sign is explicitly checked.

## Concrete Next Work

The next work should be a theory-first sequence:

1. Freeze the Chapter 5 single-phase residual exactly as written above.
2. Add the free-energy functional that generates that residual.
3. Verify descent/stationarity of natural iteration.
4. Derive the phase-resolved chemical potentials and pressure from that same
   free energy.
5. Solve a cloud-point coexistence problem before solving a full phase-fraction
   problem.
6. Add the Chapter 6 arbitrary-orientation entropy as either:

   ```text
   Vbar_ex[f] free-volume correction
   ```

   or, preferably,

   ```text
   Parsons-Lee/scaled-particle F_excluded
   ```

   and verify that the aligned limit recovers Chapter 6.

7. Only after these are closed, add solvent/counterion/crowding terms using
   recent chromonic experiments as calibration targets.

## Current Judgment

There is a credible route to resolve the thesis's Chapter 5-6 gaps, but it is
not a new analytic formula that bypasses the self-consistency. The route is:

```text
Legendre/P2 analysis for the instability
+ natural-iteration/root solve for H and lambda_1
+ phase-resolved thermodynamic coexistence root
+ orientation-averaged or Parsons-Lee finite-density entropy/excluded-volume term
+ sign-controlled solvent/counterion extensions only after the backbone closes.
```

This is a real theory closure plan. The remaining hard part is deriving all
chemical potentials and pressure from one free energy and making the
length-resolved coexistence residual small, not just projecting it onto two
moments.

## Sources

- C. De Michele, "Theory of self-assembly-driven nematic liquid crystals
  revised", Liquid Crystals, 2019. DOI: 10.1080/02678292.2019.1645366.
- A. E. Berger, "Conditions under which a natural iterative method for
  calculating the orientation distribution of rodlike particles decreases the
  free energy at each step", Physical Chemistry Chemical Physics, 2024. DOI:
  10.1039/D4CP02217C.
- L. Mrad, L. Zhao, M. I. Espanol, L. Xu, M. C. Calderer, "Aggregation
  Phenomena in Lyotropic Chromonic Liquid Crystals", arXiv:2110.15445, 2021.
- J. Cheon and J. Jeong, "Solvent isotopic effect on the phase transition of
  lyotropic chromonic liquid crystals: Heavy water makes mesogens less
  charged", arXiv:2409.05097, 2024.
- S. Paparini, "A Review on Phenomenological Models for Chromonic Liquid
  Crystals", arXiv:2509.03266, 2025.
