# Chapter 5 Semiflexible Gaussian Closure Design

## Purpose

Regularize the annealed Chapter 5 rigid-chain polymerization singularity with a
finite-persistence-length contribution derived from polymer conformational
entropy. The first deliverable is a self-consistent Gaussian strong-order
closure for the nematic phase, not a fitted tail penalty.

The calculation must answer:

```text
For which persistence lengths does the annealed nematic tail become
normalizable, and how do the I-N coexistence densities and phase-specific
length distributions change?
```

## Evidence and Model Choice

Wensink, *Macromolecules* 52, 7994 (2019), derives a second-virial theory for
reversibly polymerizing weakly flexible rods. Equations (20)-(21) add the
finite-persistence-length conformational term and determine the
length-dependent Gaussian alignment parameter. Equations (28)-(32) then solve
the annealed length distribution and I-N coexistence from one conserved monomer
density.

Three implementation routes were considered:

1. a self-consistent Gaussian semiflexible closure;
2. a full wormlike-chain orientational propagator or SCFT;
3. a post-hoc linear tail penalty.

Route 1 is the current target. It is analytic enough to expose the mechanism,
retains the correct free-energy derivatives, and directly tests whether finite
persistence length removes the diagnosed singularity. Route 2 is the later
precision upgrade if short aggregates violate strong-order assumptions. Route
3 is rejected as a final model because it does not re-minimize orientation and
aggregation.

## Variables and Normalization

Retain the normalization used by `chapter5_annealed.py`:

```text
rho_l = aggregate number density of length l,
c_l = l rho_l = molecular density carried by length l,
rho_mol = sum_l c_l,
beta J = aggregate end-cap or stacking free-energy parameter,
d = excluded-volume scale.
```

For an apolar, strongly ordered aggregate, use the Gaussian ODF and its polar
mirror:

```text
f_l(theta) proportional to alpha_l exp[-alpha_l theta^2 / 2].
```

The strong-order asymptotics in the existing half-range normalization are

```text
sigma_or,l = integral f_l log f_l dmu
           approximately log alpha_l - 1,

b_lm = <|sin gamma|>_lm
     approximately C_G sqrt(1/alpha_l + 1/alpha_m),

C_G = sqrt(pi/2).
```

The nematic order parameter is

```text
S_l approximately 1 - 3/alpha_l.
```

## Semiflexible Nematic Free Energy

For finite persistence length `l_p`, define

```text
beta f_G =
    sum_l rho_l [
        log rho_l - 1
        + beta J
        + log alpha_l - 1
        + l alpha_l / (4 l_p)
    ]
  + d C_G sum_l,m c_l c_m
      sqrt(1/alpha_l + 1/alpha_m).
```

The term

```text
sum_l rho_l l alpha_l / (4 l_p)
```

is the Wensink finite-flexibility conformational entropy. It vanishes in the
rigid limit and cannot be replaced by an independently fitted phase pressure.

The isotropic phase continues to use the exact annealed isotropic branch from
`chapter5_annealed.py`. In the Wensink segmentation argument the isotropic
second-virial contribution depends on total molecular density but not chain
length or persistence length, so this is consistent at the current level of
approximation.

## Euler Equations

Variation with respect to `alpha_l` gives

```text
R_alpha,l =
    sqrt(alpha_l)
  + [l/(4 l_p)] alpha_l^(3/2)
  - d C_G l sum_m c_m
      [1 + alpha_l/alpha_m]^(-1/2)
  = 0.
```

This is the current-normalization counterpart of Wensink Eq. (21).

At stationary `alpha_l`, the aggregate chemical potential follows by the
envelope theorem:

```text
beta mu_l =
    log rho_l + beta J
  + log alpha_l - 1
  + l alpha_l/(4 l_p)
  + 2 d C_G l sum_m c_m
      sqrt(1/alpha_l + 1/alpha_m).
```

Annealed reaction equilibrium requires one multiplier:

```text
R_reaction,l = beta mu_l + beta lambda_1 l = 0.
```

The molecular constraint is

```text
R_mass = sum_l l rho_l - rho_mol = 0.
```

At fixed `rho_mol`, solve the `2 Lmax + 1` residual for

```text
log rho_1, ..., log rho_Lmax,
log alpha_1, ..., log alpha_Lmax,
beta lambda_1.
```

Log coordinates enforce positivity without clipping a physical solution.

## Pressure and Derivative Consistency

At stationary alignment, pressure is generated from the same free energy:

```text
beta Pi_N =
    sum_l rho_l
  + d C_G sum_l,m c_l c_m
      sqrt(1/alpha_l + 1/alpha_m).
```

Tests must verify both

```text
mu_l = partial f_G / partial rho_l at stationary alpha,
Pi_N = sum_l rho_l mu_l - f_G,
```

using finite differences and re-minimizing `alpha_l` when needed. No pressure or
chemical-potential correction may be added outside this ledger.

## Coexistence Architecture

For every trial nematic molecular density:

1. solve the semiflexible nematic residual;
2. eliminate the isotropic density with
   `lambda_I(rho_I) = lambda_N(rho_N)`;
3. evaluate `Pi_I - Pi_N`;
4. follow the ordered branch and solve the one-dimensional pressure root.

This reuses the branch-preserving architecture that fixed the rigid annealed
`Lmax = 3` branch switch.

For a total molecular density inside the tie line,

```text
v_N = (rho_0 - rho_I) / (rho_N - rho_I).
```

The two length distributions and their mean lengths are direct outputs.

## Infinite-Tail Closure

For finite `l_p`, the large-length alignment parameter approaches a finite
value `alpha_inf` satisfying

```text
alpha_inf^(3/2)/(4 l_p)
  = d C_G sum_m c_m
      [1 + alpha_inf/alpha_m]^(-1/2).
```

The asymptotic aggregate-density exponent is

```text
tau_G =
    -beta lambda_1
    - alpha_inf/(4 l_p)
    - 2 d C_G sum_m c_m
        sqrt(1/alpha_inf + 1/alpha_m).
```

The infinite aggregate and molecular sums are normalizable only if

```text
tau_G < 0.
```

Every finite-cutoff root must report `alpha_inf`, `tau_G`, terminal molecular
weight, and the mean length. A finite residual alone is not an infinite-length
solution.

## Persistence-Length Scan

The first reproducible scan uses

```text
l_p = 3, 5, 10, 30, 100, infinity,
Lmax = 10, 20, 40, 80.
```

Continuation proceeds from smaller to larger `Lmax` at fixed `l_p`, and from
more flexible to stiffer chains across `l_p`. The rigid entry is a comparison
limit and is not required to have a normalizable tail.

The scan reports:

```text
rho_I, rho_N, v_N(rho_0),
<l>_I, <l>_N,
S_l and alpha_l,
alpha_inf, tau_G,
terminal molecular weight,
thermodynamic and stationarity residuals.
```

## Gaussian Validity

The Gaussian approximation is accepted only on the molecularly significant
nematic support. Define significant lengths by

```text
w_l = l rho_l / rho_mol >= 1e-4.
```

Report

```text
alpha_min,significant = min alpha_l over significant lengths.
```

Use these classifications:

```text
alpha_min,significant >= 10:
    gaussian_strong_order_valid

3 <= alpha_min,significant < 10:
    gaussian_marginal_requires_wlc_check

alpha_min,significant < 3:
    gaussian_invalid_requires_wlc_scft
```

A normalizable Gaussian root with an invalid short-chain support is an
asymptotic tail result, not a quantitatively complete binodal.

## Software Boundary

Create `src/chromonic/chapter5_semiflexible.py`. It owns:

```text
evaluate_chapter5_gaussian_semiflexible_free_energy(...)
evaluate_chapter5_gaussian_semiflexible_residual(...)
solve_chapter5_gaussian_semiflexible_phase(...)
solve_chapter5_gaussian_semiflexible_coexistence(...)
diagnose_chapter5_gaussian_semiflexible_cutoff(...)
scan_chapter5_gaussian_semiflexible_persistence(...)
```

The module may import the exact annealed isotropic evaluator and shared
one-component lever-rule helper. It must not import quenched parent or
length-resolved lever-rule solvers.

Add focused tests, one reproduction script, and one research log. Preserve the
rigid annealed implementation as an independent reference rather than silently
changing its equations.

## Verification Requirements

1. Gaussian ODF entropy and pair averages agree with direct angular quadrature
   in the strong-order regime.
2. Analytic chemical potentials and pressure match derivatives of one Gaussian
   free energy.
3. Every phase root closes reaction, alignment, and molecular-mass residuals.
4. Increasing `l_p` suppresses the explicit flexibility contribution and
   approaches the finite-cutoff rigid Gaussian equations.
5. Every coexistence root closes multiplier and pressure equality and retains
   nonzero nematic order.
6. A finite-persistence-length infinite-tail claim requires `tau_G < 0`, stable
   mean lengths, and terminal molecular weight tending to zero with `Lmax`.
7. Gaussian validity is reported separately from thermodynamic convergence.
8. Existing rigid annealed and quenched tests remain unchanged and passing.

## Failure States

Use distinct statuses:

```text
gaussian_phase_not_converged
gaussian_ordered_branch_lost
gaussian_coexistence_not_converged
gaussian_tail_non_normalizable
gaussian_cutoff_not_converged
gaussian_marginal_requires_wlc_check
gaussian_invalid_requires_wlc_scft
gaussian_semiflexible_binodal_converged
```

## Claim Boundary and WLC Upgrade

This stage can establish that finite persistence length regularizes the long
aggregate tail and can produce a self-consistent approximate binodal. It cannot
claim a full arbitrary-orientation semiflexible solution when significant
short aggregates violate Gaussian strong order.

The next-level theory replaces `alpha_l` with a wormlike-chain propagator on the
sphere or an even-spherical-harmonic basis. Its contour propagator produces the
orientation partition factor `Q_l[H,l_p]`, after which the same annealed mass
action, pressure equality, and tail audit remain in place. That upgrade also
provides the natural bridge to Chapter 6 arbitrary orientation and the unified
Onsager/Maier-Saupe functional.
