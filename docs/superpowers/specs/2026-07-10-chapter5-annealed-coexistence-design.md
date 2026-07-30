# Chapter 5 Annealed Onsager Coexistence Design

## Purpose

Close the Chapter 5 isotropic-nematic coexistence problem using the constraint
actually imposed in thesis Sections 5.4-5.5: reversible aggregation with one
conserved total molecular density. Aggregate length is an annealed variable, not
an independently conserved species label.

The deliverable is a derivative-consistent phase solver that computes the
isotropic and nematic aggregate distributions, the common monomer chemical
potential, the coexistence pressure, and the phase fraction without imposing a
parent distribution at every length.

## Evidence and Model Decision

PDF pages 125-128 of `Zijun_Lu_thesis-merged.pdf` vary the free energy with
respect to `n_I,l` and `n_N,l` under the single constraint

```text
sum_l l (n_I,l + n_N,l) = N.
```

The same multiplier `lambda_1` appears in both variations. The thesis therefore
describes equilibrium polymerization: aggregates can break and recombine, and
only the total number of chromonic molecules is conserved.

The existing `src/chromonic/chapter5_binodal.py` instead treats every retained
length as a separately conserved component and enforces a length-resolved lever
rule. That is a valid quenched-polydisperse Onsager model, but it is not the
primary closure of the thesis equations. It remains in the repository as a
comparison model and regression benchmark.

The annealed interpretation is also consistent with the reversible associating-
rod calculation in H. H. Wensink, *Polymeric nematics of associating rods: phase
behavior, chiral propagation and elasticity* (2019), which solves aggregate
order, aggregate normalization, and outer chemical/mechanical coexistence in
nested steps.

## Thermodynamic Functional

Use the same phase-resolved density functional already verified in
`chapter5_binodal.py`. For phase `alpha` in `{I, N}`,

```text
beta f_alpha =
    sum_l rho_l [log rho_l - 1 + beta J]
  + sum_l rho_l integral f_l log f_l dmu
  + d sum_l,m rho_l rho_m l m b_lm,

b_lm = integral integral f_l(mu) K(mu,nu) f_m(nu) dmu dnu,
K = |sin gamma|.
```

The omitted term `-beta J rho_mol` is linear in the conserved molecular density
and therefore shifts the monomer chemical potential without changing phase
stationarity or coexistence.

Define

```text
rho_mol = sum_l l rho_l,
w_l = l rho_l / rho_mol,
H(mu) = sum_l w_l K[f_l](mu).
```

Variation with respect to the ODF gives

```text
f_l(mu) = exp[-2 d rho_mol l H(mu)] / Z_l,
Z_l = integral_0^1 exp[-2 d rho_mol l H(mu)] dmu.
```

At this stationary ODF, the length-resolved chemical potential simplifies to

```text
beta mu_l = log rho_l + beta J - log Z_l.
```

## Annealed Length Equilibrium

Minimization at fixed molecular density introduces one multiplier `lambda`:

```text
beta mu_l + lambda l = 0.
```

Equivalently, with `beta mu_m = -lambda`, reaction equilibrium is

```text
mu_l = l mu_m.
```

The aggregate distribution is therefore an output:

```text
rho_l = exp[-beta J - lambda l] Z_l[H].
```

No normalized parent length law and no length-resolved lever rule enter this
equation.

## Canonical Single-Phase Residual

At fixed `rho_mol`, retain lengths `l = 1,...,Lmax` and an angular quadrature
`(mu_i,omega_i)`. The unknown vector is

```text
x = (H(mu_1), ..., H(mu_M), lambda).
```

For each trial vector, compute

```text
Z_l = sum_i omega_i exp[-2 d rho_mol l H_i],
rho_l = exp[-beta J - lambda l] Z_l,
f_l,i = exp[-2 d rho_mol l H_i] / Z_l,
w_l = l rho_l / rho_mol.
```

The field update is

```text
T_i = sum_l w_l sum_j omega_j K_ij f_l,j.
```

The closed residual is

```text
R_H,i = H_i - T_i,
R_mass = sum_l l rho_l - rho_mol.
```

This is the finite form of the thesis `(H, lambda_1)` problem with the leading
length factor retained in the field definition. The isotropic and ordered roots
are distinct branches of the same residual.

The first implementation uses the existing angular kernel and ODF utilities.
The analytic Legendre operator remains the independent refinement backend and
the local-bifurcation reference; it must not be replaced by fitted modal
coefficients.

## Exact Isotropic Reference

For the isotropic branch,

```text
H(mu) = h0 = pi/4,
r_I = exp[-lambda_I - 2 d rho_I h0].
```

At infinite length cutoff,

```text
rho_I = exp[-beta J] r_I / (1-r_I)^2,
rho_agg,I = exp[-beta J] r_I / (1-r_I),
beta Pi_I = rho_agg,I + d h0 rho_I^2.
```

These formulas provide an exact normalization, multiplier, pressure, and tail
test for the numerical branch.

## Coexistence Root

For each trial molecular density, solve the isotropic or ordered single-phase
residual and evaluate the pressure from the same free energy:

```text
beta Pi = sum_l rho_l + beta f_excluded.
```

The coexistence unknowns are the two molecular densities

```text
(rho_I, rho_N).
```

The two root equations are

```text
lambda_I(rho_I) - lambda_N(rho_N) = 0,
Pi_I(rho_I) - Pi_N(rho_N) = 0.
```

Equality of `lambda` is equality of the monomer chemical potential because
`beta mu_m = -lambda`. Reaction equilibrium then implies equality of every
aggregate chemical potential without treating each aggregate length as a
separately conserved component.

For an imposed total molecular density `rho_0` inside the tie line, the nematic
volume fraction is

```text
v_N = (rho_0 - rho_I) / (rho_N - rho_I).
```

The phase-specific length distributions are those generated by each stationary
phase state. They are not reconstructed from a per-length parent lever rule.

## Infinite-Length Criterion

Every finite-cutoff root must report whether its inferred infinite tail is
normalizable. Define

```text
tau_alpha = -lambda_alpha
            + limsup_(l->infinity) log Z_l^alpha / l.
```

The aggregate and molecular sums converge only if

```text
tau_alpha < 0.
```

For an isotropic phase this reduces exactly to `log r_I < 0`. For a regular
strongly aligned nematic field with

```text
H(theta) = H_min + a theta^2/2 + higher orders,
```

Laplace asymptotics on the solid-angle measure gives

```text
Z_l^N ~ C l^(-1) exp[-2 d rho_N H_min l],
tau_N = -lambda_N - 2 d rho_N H_min.
```

The algebraic `l^(-1)` factor does not repair a positive exponential tail.
States with `tau_N >= 0` are classified as a polymerization singularity and are
not accepted as converged infinite-length phases.

The existing quenched criterion `log q + kappa < 0` remains valid only for the
fixed-parent comparison model.

## Software Boundary

Create `src/chromonic/chapter5_annealed.py` with focused public interfaces:

```text
evaluate_chapter5_annealed_isotropic_state(...)
solve_chapter5_annealed_phase_state(...)
evaluate_chapter5_annealed_coexistence_residual(...)
solve_chapter5_annealed_coexistence_root(...)
diagnose_chapter5_annealed_cutoff_refinement(...)
```

The module owns annealed stationarity, coexistence, and tail classification. It
reuses angular quadrature, Onsager kernel, ODF normalization, and the verified
free-energy evaluator. It does not import parent-continuation or per-length
lever-rule helpers from `chapter5_binodal.py`.

Add one reproduction script under `scripts/` and one research log under
`research_log/`. Update `docs/open-problems.md` so that annealed and quenched
claims cannot be conflated.

## Verification Requirements

The implementation is accepted only when all of the following hold:

1. The finite-cutoff isotropic solver agrees with direct finite geometric sums.
2. Increasing `Lmax` agrees with the exact infinite isotropic formulas whenever
   `r_I < 1` by a fixed safety margin.
3. Every solved phase satisfies the molecular-density constraint, the field
   residual, ODF normalization, and `mu_l + lambda l = 0` over all retained
   lengths.
4. At `Lmax = 1`, the annealed coexistence root recovers the existing
   monodisperse Onsager pair within numerical tolerance.
5. A polydisperse coexistence claim satisfies both `Delta lambda = 0` and
   `Delta Pi = 0` while retaining a nonzero nematic order parameter.
6. Length-cutoff refinement reports the phase densities, mean lengths, pressure
   and multiplier residuals, and `tau_I,tau_N`.
7. No state with nonnegative tail exponent is labeled an infinite-length
   solution.
8. Existing quenched-binodal tests continue to pass, demonstrating that the
   comparison model was preserved rather than silently reinterpreted.

## Failure States

The solver reports distinct statuses for:

```text
single_phase_residual_not_converged
ordered_branch_lost
coexistence_root_not_converged
length_cutoff_not_converged
annealed_tail_non_normalizable
annealed_coexistence_converged
```

A finite residual at fixed `Lmax` is not sufficient for the last status.

## Later Physical Extensions

If the correct annealed rigid-cylinder model reaches `tau_N = 0`, the next
extension is finite persistence length or an explicitly derived end-capping
mechanism. It is not an arbitrary linear penalty, because phase-independent
linear length terms are absorbed into the common multiplier.

Salt and counterion effects enter subsequently through derived constitutive
relations such as `J(c_s,T)`, `d_eff(c_s,T)`, and persistence length
`l_p(c_s,T)`. Maier-Saupe attraction enters the same phase functional before
repeating the single-phase and coexistence minimization. Chapter 6 replaces the
dilute excluded-volume contribution with its arbitrary-orientation effective-
cell functional while preserving the same annealed reaction equilibrium.

## Claim Boundary

Completing this design closes the original Chapter 5 equilibrium-polymerization
coexistence problem only if an ordered pressure crossing exists and survives
angular and length refinement with negative tail exponents. If the ordered
branch terminates at `tau_N = 0` first, the result is instead a proof that the
perfectly rigid thesis model has a polymerization singularity and requires
additional physics before it has a finite-length binodal.
