# Chapter 5 Phase-Resolved Thermodynamic Closure

## Question

The current Chapter 5 coexistence scaffold exposes the right residual names:

```text
mu_l^N - mu_l^I
Pi_N - Pi_I
lever rule
phase fraction admissibility
```

but it still computes pressure with a reduced ideal aggregate rule,

```text
Pi = rho_a,
```

and then patches non-ideal pressure or chemical-potential terms into the
residual vector. That is useful diagnostically, but it is not yet a binodal
theory. The next closure must derive both `mu_l` and `Pi` from one
phase-resolved free-energy density.

## Variables

For phase `alpha in {I, N}`, use aggregate number density variables

```text
rho_l^alpha = n_l^alpha / V_alpha
```

and normalized orientational distributions

```text
integral f_l^alpha(Omega) dOmega = 1.
```

The molecule density and aggregate density are

```text
c_alpha = sum_l l rho_l^alpha
rho_a,alpha = sum_l rho_l^alpha.
```

The phase fraction `v` in a two-phase sample closes the lever rule:

```text
c_total = (1 - v) c_I + v c_N.
```

## Free-Energy Density

Use the dimensionless density `beta f_alpha = beta F_alpha / V_alpha`.

The minimum viable unified Chapter 5 free energy is

```text
beta f_alpha =
    sum_l rho_l^alpha [log rho_l^alpha - 1]
  + beta J sum_l rho_l^alpha
  + sum_l rho_l^alpha integral f_l^alpha log(4 pi f_l^alpha) dOmega
  + beta f_excl,alpha
  + beta f_MS,alpha
  + beta f_solvent,alpha.
```

The isotropic phase is the special case with

```text
f_l^I = 1 / (4 pi)
S_l^I = 0
```

so its orientational entropy term vanishes in the thesis normalization.

## Onsager/Parsons-Lee Excluded Volume

Define the orientation-averaged kernel

```text
B_lm^alpha =
  l m integral integral
    f_l^alpha(Omega) f_m^alpha(Omega')
    K(Omega, Omega') dOmega dOmega',

K(Omega, Omega') = |sin gamma|.
```

A phase-resolved finite-density Onsager term is

```text
beta f_excl,alpha =
  (d_alpha / 2) G(phi_alpha)
  sum_l,m rho_l^alpha rho_m^alpha B_lm^alpha.
```

Here `G(phi)` can be the Parsons-Lee factor

```text
G(phi) = (1 - 3 phi / 4) / (1 - phi)^2,
```

and `phi_alpha` is a packing fraction such as

```text
phi_alpha = sum_l rho_l^alpha v_l.
```

The dilute thesis form is recovered by taking `G(phi)=1` and absorbing constants
into `d rho`.

## Chemical Potentials

After minimizing with respect to the ODFs, the envelope theorem lets us
differentiate the minimized free energy with respect to `rho_l^alpha` without
also differentiating the optimal `f_l^alpha`.

Write

```text
A_alpha =
  sum_l,m rho_l^alpha rho_m^alpha B_lm^alpha.
```

If `B_lm` is symmetric, the excluded-volume chemical potential is

```text
mu_excl,l^alpha =
  d_alpha G(phi_alpha) sum_m rho_m^alpha B_lm^alpha
  + (d_alpha / 2) G'(phi_alpha)
      (partial phi_alpha / partial rho_l^alpha) A_alpha.
```

The full length-resolved chemical potential is then

```text
beta mu_l^alpha =
    log rho_l^alpha
  + beta J
  + q_or,l^alpha
  + mu_excl,l^alpha
  + mu_MS,l^alpha
  + mu_solvent,l^alpha,
```

where

```text
q_or,l^alpha =
  integral f_l^alpha log(4 pi f_l^alpha) dOmega.
```

This is the thermodynamic version of the current residual's reduced expression

```text
mu_l = log n_l + beta J - internal_log_factor_l.
```

The reduced expression is acceptable only when the internal log factors are
known to be the derivative of a stated free-energy term.

## Osmotic Pressure

The pressure must be computed from the same free energy:

```text
beta Pi_alpha =
  sum_l rho_l^alpha beta mu_l^alpha - beta f_alpha.
```

For ideal aggregate mixing plus stacking only,

```text
beta Pi_ideal = sum_l rho_l^alpha = rho_a,alpha.
```

This explains why the current scaffold has `Pi = rho_a`.

For the excluded-volume term above,

```text
beta Pi_excl,alpha =
  (d_alpha / 2) G(phi_alpha) A_alpha
  + (d_alpha / 2) G'(phi_alpha) A_alpha
      sum_l rho_l^alpha partial phi_alpha / partial rho_l^alpha.
```

If `phi_alpha = sum_l rho_l^alpha v_l`, then

```text
sum_l rho_l^alpha partial phi_alpha / partial rho_l^alpha = phi_alpha.
```

So

```text
beta Pi_excl,alpha =
  (d_alpha / 2) A_alpha [G(phi_alpha) + phi_alpha G'(phi_alpha)].
```

This pressure correction is tied to the same derivative that enters
`mu_excl,l`. A pressure-only hook is therefore not a thermodynamic closure.

## Maier-Saupe Term

A length-resolved Maier-Saupe attraction can be written schematically as

```text
beta f_MS,alpha =
  - (epsilon_alpha / 2)
    [sum_l rho_l^alpha q_l S_l^alpha]^2.
```

With ODFs fixed by stationarity, its density derivative is

```text
beta mu_MS,l^alpha =
  - epsilon_alpha q_l S_l^alpha
    [sum_m rho_m^alpha q_m S_m^alpha].
```

This generally lowers the nematic chemical potential of aligned, long
aggregates if `q_l` grows with `l`. Under the current residual sign convention,
that can worsen the missing positive nematic length penalty. It should be added
only as a signed free-energy term, not as a residual patch.

## Solvent, Salt, Counterion, and Crowding Terms

Solvent/counterion terms should enter as phase-structured free-energy density
contributions, for example

```text
beta f_solvent,alpha =
  chi_alpha(c_s, salt) Phi_alpha(1 - Phi_alpha)
  + electrostatic_screening_alpha
  + crowding_alpha.
```

The exact form is not fixed yet. The non-negotiable condition is that every
term must supply both

```text
mu_solvent,l^alpha = partial f_solvent,alpha / partial rho_l^alpha
Pi_solvent,alpha = sum_l rho_l^alpha mu_solvent,l^alpha - f_solvent,alpha.
```

This is the right place to use recent chromonic solvent/counterion literature,
but only after the Onsager coexistence backbone is thermodynamically closed.

## Coexistence Root

The full finite coexistence problem is:

```text
mu_l^I - mu_l^N = 0, l = 1, ..., Lmax
Pi_I - Pi_N = 0
c_total - [(1 - v) c_I + v c_N] = 0
0 < v < 1
N-phase ODF stationarity
I-phase stationarity
```

Equivalently, with exponential-family parameterization,

```text
log rho_l^I = a_I - lambda_I l + residual_I,l
log rho_l^N = a_N - lambda_N l - q_or/excl/MS/solvent,l^N + residual_N,l,
```

the residuals `residual_I,l` and `residual_N,l` must be small over the entire
retained length range. Projection onto constants and `l` is only a diagnostic
unless the high-order residual is also small.

## Why The Current Density/Fraction Degeneracy Appears

The current reduced scaffold has

```text
Pi_alpha = rho_a,alpha
```

and uses low-order chemical-potential shifts that can be exactly canceled along
an equal-density family. Then

```text
rho_a,I = rho_a,N
```

makes pressure equality automatic, and the phase fraction only changes the
lever-rule value of `c_total`.

A scalar excess term

```text
f_ex = a rho_a^2
```

does not solve this if the two phases have equal aggregate density, because

```text
Delta mu_ex = 2 a (rho_a,N - rho_a,I) = 0
Delta Pi_ex = a (rho_a,N^2 - rho_a,I^2) = 0.
```

The degeneracy can only be broken by a term that distinguishes the two phases at
equal aggregate density, such as

```text
ODF-dependent excluded volume A_alpha
Maier-Saupe order S_alpha
length-distribution moments
packing fraction with phase-dependent effective volume
solvent/counterion/crowding environment
```

## Next Code Boundary

The next implementation should replace the reduced phase-state pressure with a
free-energy-derived pressure object:

```text
phase_state.free_energy_density
phase_state.aggregate_chemical_potentials
phase_state.osmotic_pressure =
    sum_l rho_l mu_l - f
```

and require every optional correction to provide a paired

```text
chemical_potential_shift_l
pressure_shift
free_energy_density_shift
```

The existing pressure-only and density-only hooks are useful tests because they
show what must be rejected as insufficient for a real binodal.

## Current Conclusion

The Chapter 5 coexistence problem is now mathematically pinned down:

```text
binodal = common-tangent/common-pressure solution of one phase-resolved
free-energy density, not a pressure patch plus a projected chemical-potential
residual.
```

This gives the next concrete closure path: implement the phase-resolved
`F -> mu, Pi` object first, then solve cloud-point coexistence, then solve the
full phase-fraction root.
