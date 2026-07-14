# Chapter 5 nonlinear-WLC / harmonic resolvent comparison design

## Objective

Determine whether the self-consistent WLC generator inherits the harmonic
reduced-resolvent behavior once its dominant state has been matched by the
variational localization parameter `alpha_var`.

The target is not a full operator-norm comparison. It is the source-driven
quantity that enters the annealed population theorem directly.

## Exact comparison object

For a symmetric generator `A` with dominant eigenpair index `d`, constant
source `e_0`, top gap `g`, and `p_d=<v_d,e_0>`, define

```text
u_A
 =g/|p_d| sum_(i<d) p_i/(gamma_d-gamma_i) v_i
 =g/|p_d| (gamma_d I-A)^(-1)Q_d e_0.
```

This vector is invariant under excited-eigenvector sign changes and under
adding a scalar multiple of the identity to `A`. It obeys

```text
||u_A||_2^2=kappa_R(A).
```

For each authoritative nonlinear WLC endpoint:

1. obtain `alpha_var` from the existing variational harmonic trial;
2. build the spherical harmonic-Galerkin generator at the same `alpha_var`,
   maximum degree, and quadrature order;
3. construct `u_WLC` and `u_harm` in the common even-Legendre coefficient
   space;
4. report

```text
kappa_WLC, kappa_harm,
||u_WLC-u_harm||,
||u_WLC-u_harm||/||u_WLC||,
cos(u_WLC,u_harm).
```

The exact identity

```text
||u_WLC-u_harm||^2
 =kappa_WLC+kappa_harm
  -2 sqrt(kappa_WLC kappa_harm) cos(u_WLC,u_harm)
```

is a required reconstruction gate.

## Why this is the correct next test

Dominant-state angle bounds constrain only `P_d`. The population theorem
depends on the inverse-square excited spectral measure. Two operators can have
nearby dominant states and very different `u_A`. Comparing `u_A` tests exactly
the missing implication without requiring a stronger full operator norm.

The initial read-only calculation gives:

```text
l_p:                 10       -> 300
kappa_WLC:           1.9253   -> 3.3818
kappa_harm(alpha):   1.1921   -> 1.6001
relative vector gap: 0.3011   -> 0.4667
cosine:              0.9713   -> 0.9125
```

The comparison therefore starts as a potential negative result: dominant-shape
matching does not appear to transfer the reduced resolvent over the validated
window.

## Evidence and claim levels

- `finite_modal_identity`: exact source-resolvent construction and norm
  identity for one finite pair;
- `authoritative_endpoint_evidence`: nine paired nonlinear/harmonic endpoints;
- `dominant_shape_not_sufficient`: a logical conclusion if the certified
  source-resolvent gap remains nonzero despite the existing dominant-shape
  bound;
- `asymptotic_nonconvergence_open`: finite-window separation does not prove a
  nonzero limiting gap.

No monotonicity or fitted exponent is a pass condition.

## Software

Create:

- `src/chromonic/chapter5_wlc_nonlinear_harmonic_resolvent.py` for exact vector
  construction and paired finite certificates;
- `tests/test_chapter5_wlc_nonlinear_harmonic_resolvent.py` for direct solves,
  sign/shift invariance, norm reconstruction, provenance, and fail-closed
  injected failures;
- `scripts/check_chapter5_wlc_nonlinear_harmonic_resolvent.py` for truthful
  smoke/full endpoint evidence;
- `research_log/2026-07-14-chapter5-wlc-nonlinear-harmonic-resolvent.md` for the
  physical conclusion and next analytic route.

Reuse the authoritative refinement, rigid asymptote, variational harmonic
trial, harmonic-Galerkin certificate, and population-resolvent certificate.

## Verification gates

1. Direct pseudoinverse/eigenpair construction reproduces both vectors.
2. Vector norms reproduce the independently evaluated `kappa_R` values.
3. The polarization identity for the vector gap closes.
4. Eigenvector sign flips and generator scalar shifts do not alter results.
5. Both nonlinear and harmonic source dimensions, degree, quadrature, and
   localization provenance close.
6. Every full-check row uses its own authoritative propagator and `alpha_var`.
7. Nonfinite arrays, finite-entry norm overflow, relabeled sources, truncated
   schedules, and stored-diagnostic tampering fail closed.
8. The checker reports the finite evidence and explicitly prints
   `asymptotic_nonconvergence=OPEN/NOT PROVED`.

## Claim boundary

May claim:

- exact finite-modal source-resolvent comparison;
- dominant-state matching is insufficient to identify the excited population
  resolvent at the validated endpoints;
- the real-WLC `kappa_R` growth is not reproduced by the matched harmonic
  baseline over the tested window.

May not claim:

- proof that the source-resolvent gap has a nonzero asymptotic limit;
- proof that `kappa_R` diverges for the nonlinear WLC generator;
- a uniform nonlinear-binodal error theorem;
- Chapter 6 or material-specific closure.
