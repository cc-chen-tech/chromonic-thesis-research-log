# Chapter 5 I-N Binodal Root Specification

## Purpose

The existing Chapter 5 work has reached a useful boundary:

```text
single-phase modal Onsager roots are available
low-order coexistence projections can be closed
q_N-only density/fraction roots run to a phase-fraction boundary
```

This note defines the finite root that would count as a real
isotropic-nematic binodal / length-fractionation solve for Lu's Chapter 5
chromonic liquid-crystal model. It is a theory specification, not another
parameter scan.

## Why the Previous Roots Are Not the Final Binodal

The low-order root closes

```text
pressure residual = 0
global molecule residual = 0
constant projection of mu_l^N - mu_l^I = 0
linear projection of mu_l^N - mu_l^I = 0
```

by fitting an explicit nematic length-linear shift. This is useful because it
identifies the missing physical channel, but it is not a final binodal because
it does not enforce all retained length-resolved chemical potentials.

The q_N-only density/fraction root improves the thermodynamic structure by
letting density affect pressure, but the tested root still hits

```text
phi_N = 1
boundary_hit = True
nonzero residual
```

so it does not produce an interior two-phase coexistence state.

The missing step is therefore not more branch replay. The missing step is a
balanced finite root that solves the full length-resolved common-tangent
conditions.

## Parent-Distribution Formulation

For a polydisperse self-assembling system, a coexistence calculation is not
fully specified by temperature and interaction parameters alone. It also needs
a parent composition or total molecular-density constraint.

Use a retained length grid

```text
l = 1, ..., Lmax
```

and define the parent aggregate-density vector

```text
rho_l^0
```

or equivalently a total molecule density plus a specified parent length law.

The two phases have variables

```text
rho_l^I > 0
rho_l^N > 0
v in (0, 1)                 # nematic volume fraction
f_l^N(Omega)                # nematic ODFs, represented by modal coefficients
```

The isotropic phase has

```text
f_l^I(Omega) = 1 / (4 pi).
```

The lever rule is length-resolved:

```text
rho_l^0 = (1 - v) rho_l^I + v rho_l^N, for every l.
```

This condition is stronger than a single global molecule-density constraint.
The global constraint follows after multiplying by `l` and summing.

## Unified Phase Free Energy

For each phase `alpha in {I, N}`, define a dimensionless phase free-energy
density:

```text
beta f_alpha =
    sum_l rho_l^alpha [log rho_l^alpha - 1]
  + beta J sum_l rho_l^alpha
  + sum_l rho_l^alpha integral f_l^alpha log(4 pi f_l^alpha) dOmega
  + beta f_excluded,alpha
  + beta f_MS,alpha
  + beta f_solvent,alpha.
```

The excluded-volume term should be computed from the same ODFs that define
the phase:

```text
B_lm^alpha =
  l m integral integral
    f_l^alpha(Omega) f_m^alpha(Omega')
    |sin gamma| dOmega dOmega'

beta f_excluded,alpha =
  (d_alpha / 2) G(phi_alpha)
  sum_l,m rho_l^alpha rho_m^alpha B_lm^alpha.
```

The Maier-Saupe part can be kept as a separate signed mean-field attraction:

```text
beta f_MS,alpha =
  -(epsilon_alpha / 2)
  [sum_l rho_l^alpha q_l S_l^alpha]^2.
```

Solvent, salt, counterion, and crowding terms must also enter this same
`f_alpha`; otherwise the coexistence equations are not thermodynamic.

## Chemical Potentials and Pressure

At ODF stationarity, the envelope theorem gives the density derivatives without
also differentiating the optimal ODFs:

```text
beta mu_l^alpha = partial (beta f_alpha) / partial rho_l^alpha
```

and the pressure is

```text
beta Pi_alpha =
  sum_l rho_l^alpha beta mu_l^alpha - beta f_alpha.
```

The final binodal residual must use these `mu_l` and `Pi` from the same
free-energy object. A term that only changes pressure or only changes `mu_l`
is a diagnostic hook unless it can be written as a contribution to
`f_alpha`.

## Full Finite Root

Let the nematic ODFs be represented by `M` modal variables. Depending on the
chosen approximation, these can be:

```text
shared field coefficients: c_0, c_2, ..., c_2M for H(mu)
or length-dependent coefficients: c_{l,2}, c_{l,4}, ...
```

The most explicit parent-distribution root has unknowns

```text
x =
  log rho_1^I, ..., log rho_L^I,
  log rho_1^N, ..., log rho_L^N,
  eta,                         # unconstrained variable with v = sigmoid(eta)
  nematic ODF/modal variables.
```

The residual vector is

```text
R_mu,l = beta mu_l^I - beta mu_l^N, l = 1, ..., L

R_Pi = beta Pi_I - beta Pi_N

R_lev,l =
  rho_l^0 - (1 - v) rho_l^I - v rho_l^N, l = 1, ..., L

R_ODF,m =
  projected nematic ODF stationarity residuals, m = 1, ..., M.
```

Unknown count:

```text
2L + 1 + M
```

Equation count:

```text
L chemical-potential equalities
+ 1 pressure equality
+ L length-resolved lever-rule equations
+ M ODF stationarity equations
= 2L + 1 + M.
```

This is the balanced finite problem that should replace the current low-order
projection as the binodal target.

## Reduced Root Compatible With the Current Modal Backend

The current modal backend solves a single-phase Chapter 5 field. To reuse it
without creating a huge root immediately, use the reduced variables:

```text
rho_I
rho_N
v
z
modal coefficients for the nematic field
```

where `z` is a physical solvent/counterion/crowding coordinate, not a fitted
residual shift. Then impose:

```text
1. pressure equality
2. global molecule conservation
3. constant projection of mu_l^I - mu_l^N
4. linear projection of mu_l^I - mu_l^N
5. nematic modal stationarity
6. constitutive equation for z
```

This reduced root is acceptable only as a continuation stage. It becomes a
binodal claim only after the discarded high-order components of
`mu_l^I - mu_l^N` are verified small.

## Cloud-Shadow Limit

A cloud-point calculation is a useful intermediate because one phase has
infinitesimal volume fraction:

```text
v -> 0 or v -> 1.
```

In that limit the parent distribution fixes the majority phase and the root
solves for the shadow phase distribution, pressure equality, and chemical
potential equality. This is not the same as an interior finite-phase-fraction
binodal, but it is often the numerically stable way to enter the binodal
surface.

For the present project, a valid cloud/shadow claim should report:

```text
parent rho_l^0
cloud phase density and ODF
shadow rho_l and ODF
max_l |mu_l^cloud - mu_l^shadow|
|Pi_cloud - Pi_shadow|
shadow mean length / cloud mean length
```

## Acceptance Criteria for a Real Chapter 5 Binodal

A result should not be called "solved I-N coexistence" unless it satisfies all
of the following:

1. Both phase distributions are positive and the phase fraction is interior,
   unless the result is explicitly labeled cloud/shadow.
2. `mu_l^I = mu_l^N` is checked for every retained `l`, not only after
   constant/linear projection.
3. `Pi_I = Pi_N` is computed from the same free-energy density as the chemical
   potentials.
4. The parent lever rule is checked length by length.
5. The nematic ODF stationarity residual is checked in the chosen grid or modal
   basis.
6. The result includes a cutoff check in length and angular/modal basis.
7. Any solvent/counterion/crowding parameter is either fixed externally or
   solved by a stated constitutive equation; it is not fitted to the residual
   after the fact.

## Current Next Step

The next implementation step should be a small residual evaluator with this
shape:

```text
evaluate_chapter5_parent_binodal_residual(
    parent_rho_l,
    rho_l_I,
    rho_l_N,
    nematic_modal_state,
    solvent_state,
) -> {
    mu_residual_l,
    pressure_residual,
    lever_residual_l,
    odf_residual_modes,
}
```

It should first use the existing modal single-phase backend and the current
free-energy ledger. Only after this residual evaluator is correct should a
Newton/least-squares solver be added.

## Conclusion

The Chapter 5 coexistence problem becomes well posed when it is written as a
parent-distribution common-tangent problem. The finite root is balanced:
length-resolved chemical-potential equality, pressure equality, length-resolved
lever rule, and ODF stationarity. This is the mathematical target that can turn
the current low-order coexistence diagnostics into a real I-N binodal and
length-fractionation calculation.
