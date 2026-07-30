# Chapter 6 Full-Sphere WLC Coexistence Design

## Objective

Extend the homogeneous full-`S^2` annealed WLC closure to a stability-aware
isotropic-nematic coexistence calculation. The result must recover the existing
Chapter 5 axisymmetric infinite-length binodal when end-cap coefficients vanish,
then apply the same chemical and mechanical conditions to finite
spherocylinders without introducing a chain-length cutoff.

The deliverable must also expose phase-resolved length distributions and the
lever rule. A pressure root is accepted only on adjacent valid stationary
samples with normalizable tails and a retained ordered branch.

## Alternatives

1. **One simultaneous Newton solve over both densities and all phase fields.**
   Rejected as the primary route because branch switching and rotational zero
   modes make a large unconstrained Jacobian difficult to interpret.
2. **Compare only stationary Euler roots.** Rejected because stationarity does
   not distinguish unstable isotropic roots or competing ordered roots.
3. **Eliminate aggregate activity at fixed density, classify reduced-free-
   energy roots, eliminate monomer chemical potential between phases, then
   bracket pressure in one density.** Selected because every elimination has a
   direct thermodynamic meaning and can be verified independently.

## Fixed-Density Activity Elimination

For fixed molecular density `M` and nonconstant WLC field coefficients `h`, the
spectral population is normalized to `M`. Its remaining aggregate activity
condition is

```text
R_a(lambda_e;M,h)=log a+beta J+bM+2cN=0.           (1)
```

Solve equation (1) by a safeguarded scalar bracket subject to

```text
lambda_e > epsilon_max(h).                         (2)
```

The resulting state is a physical fixed-density trial distribution even when
its field residual is nonzero. This defines the reduced free energy

```text
F_red(M,h)=F[M,h,lambda_e(M,h)].                   (3)
```

Equation (3), not the raw auxiliary-field functional at arbitrary activity, is
used for perturbation comparisons.

## Competing Roots And Local Stability

At each density, solve from:

- the analytic isotropic field;
- three rotated uniaxial real-`l=2` seeds;
- two biaxial `l=2` seeds;
- an optional continuation seed from the preceding density.

Deduplicate stationary roots using molecular density, free energy, tail
exponent, and rotational invariants of their `l=2` and higher-degree harmonic
norms. Do not deduplicate by raw field coefficients because rotated roots have
different components.

For each root, differentiate the fixed-mass segment modes and Euler residuals
after re-solving equation (1) at `h+/-delta e_a`. At a stationary point the
complete reduced Hessian is

```text
H_red=-M [dm/dh]^T [dR_h/dh].                     (4)
```

Symmetrize the finite-difference matrix, record its full eigenvalue spectrum,
and verify that the antisymmetric remainder is below tolerance. Rotational
Goldstone directions may have zero eigenvalues at finite precision; a root is
a tested local minimum when the minimum eigenvalue is not less than
`-curvature_tolerance`. Rotated roots must have the same spectrum within the
phase-solver tolerance.

The lowest-free-energy tested stationary root is called
`sampled_preferred`. This is not a proof of the global minimum or continuous
harmonic limit.

## Isotropic-Multiplier Elimination

At one ordered molecular density `M_N`, solve the ordered WLC phase and compute
its physical multiplier

```text
lambda_N=lambda_e,N-bN_N-2gM_N k_0.                (5)
```

Solve the analytic isotropic branch for `M_I` such that

```text
R_mu=lambda_I(M_I)-lambda_N=0.                     (6)
```

Because `beta mu_m=-lambda`, equation (6) is monomer chemical-potential
equality. Reaction equilibrium then makes every aggregate chemical potential
equal; no separate chemical-potential equation is required for each length.

The remaining coexistence residual is

```text
R_Pi=Pi_I-Pi_N.                                    (7)
```

The sign convention in (7) is fixed throughout all scans and logs.

## Branch Scan And Pressure Root

Continue ordered stationary samples over a strictly monotone sequence of
`M_N`. Each sample stores root identity, order norm, tested curvature, tail,
equal-multiplier isotropic density, and pressure residual.

Only adjacent original samples may form a bracket:

```text
R_Pi(M_N,left) R_Pi(M_N,right) <= 0.               (8)
```

An invalid or branch-switched sample interrupts continuity. Distinguish:

```text
insufficient_valid_stationary_samples
stationary_sample_sequence_interrupted
pressure_bracket_not_found_on_stationary_samples
pressure_bracket_found_between_adjacent_stationary_samples
```

After (8), bisect `M_N`; warm-start from the nearer endpoint and require the
same rotational-invariant root family. A coexistence candidate requires

```text
|R_mu|<tol_mu,
|R_Pi|<tol_Pi,
M_I<M_N,
S_2,N>threshold,
both tails negative,
ordered root tested locally stable.                (9)
```

## Length Fractionation

For a stationary phase and requested integer lengths `n`, reconstruct

```text
rho_n=a exp(-lambda_e n) Q_n(h).                   (10)
```

Store aggregate fractions `rho_n/N`, molecular fractions `n rho_n/M`, and the
phase ratio

```text
R_n=rho_n,N/rho_n,I.                               (11)
```

The exact asymptotic enrichment exponent is

```text
Delta_tau=tau_N-tau_I,
tau=max_i(epsilon_i-lambda_e)<0.                   (12)
```

Long chains are asymptotically enriched in the nematic when
`Delta_tau>0`. Report the first sampled enriched length, mean-length ratio,
and reconstruction errors against exact aggregate and molecular moments.

## Lever Rule

For a parent molecular density `M_0` inside the binodal,

```text
phi_N=(M_0-M_I)/(M_N-M_I),
phi_I=1-phi_N.                                     (13)
```

Reject parents outside `[M_I,M_N]`. Equation (13) gives phase volume fractions;
the phase-specific length distributions remain those from equation (10).

## Axisymmetric Benchmark

For

```text
b=c=0,
g=0.7,
U=0.4,
l_p=10,
beta=1,
J=0.3,
```

the full-sphere `m=0` solution must reproduce the Chapter 5 infinite WLC
binodal at each common harmonic cutoff. Current references are

| Maximum degree | `M_I` | `M_N` |
|---:|---:|---:|
| 4 | `1.66925449` | `2.26104370` |
| 8 | `1.62590866` | `2.72734998` |
| 12 | `1.62546316` | `2.74598459` |

The degree-4 value is a low-order implementation benchmark, not the final
phase boundary. The tighter value supersedes an older tolerance-limited
`M_N=2.26104455` record. Modal refinement remains mandatory.

## Interfaces

Extend `src/chromonic/chapter6_spherical_wlc.py` with:

```text
evaluate_chapter6_spherical_wlc_reduced_state(...)
classify_chapter6_spherical_wlc_competing_roots(...)
evaluate_chapter6_spherical_wlc_coexistence_point(...)
scan_chapter6_spherical_wlc_coexistence_bracket(...)
solve_chapter6_spherical_wlc_coexistence(...)
evaluate_chapter6_spherical_wlc_length_fractionation(...)
evaluate_chapter6_spherical_wlc_lever_rule(...)
```

Create a separate deterministic checker and research log for this stage. Do not
modify dirty Chapter 5 residual or ODF files.

## Verification Gates

1. Activity elimination closes equation (1) for isotropic, uniaxial, and
   biaxial trial fields.
2. Reduced free-energy curvature rejects a deliberately unstable isotropic
   stationary root.
3. Rotated ordered roots have equal scalar thermodynamics and stability spectra
   within modal/quadrature error.
4. Equal-multiplier bisection closes equation (6) independently of pressure.
5. The full-sphere zero-end-cap binodal matches Chapter 5 at degrees 4 and 8;
   degree 12 is run if cost remains practical.
6. The selected crossing has the isotropic-to-nematic pressure direction and
   satisfies every gate in (9).
7. Reconstructed length sums agree with exact aggregate and molecular moments.
8. Long-chain enrichment and mean-length fractionation agree with the exact
   tail exponents.
9. Lever-rule fractions reconstruct every tested parent density.
10. Finite-spherocylinder scans report either a validated bracket/root or a
    bounded no-bracket result without changing sign conventions.
11. Existing homogeneous full-sphere WLC, Chapter 5 infinite WLC, and rigid
    Chapter 6 suites remain green.

## Claim Boundary

Passing the axisymmetric benchmark proves that the full-sphere coexistence
machinery preserves the known finite-modal Chapter 5 binodal. A finite-
spherocylinder candidate remains sampled-root and finite-modal evidence until
independent harmonic, sphere, persistence, and branch refinements pass.

This stage does not add solvent, salt, counterion, or crowding terms. Those are
introduced only after the baseline coexistence and fractionation laws are
closed from one free energy.
