# Chapter 6 Explicit-Solvent Full-Sphere Stability Design

## Objective

Close the remaining finite-diameter angular-certification gap for the tracked
exact-length annealed WLC model with explicit hard-sphere solvent.  The result
must decide whether the finite-spherocylinder I-N tie line is a local minimum
against every retained real-spherical-harmonic perturbation through degree 12,
after eliminating both aggregate activity and solvent density.

This step adds no salt, counterion, crowding, fitted osmotic offset, finite
packing closure, or material calibration.

## Existing evidence and exact gap

`chapter6_spherical_wlc_solvent.py` already provides one semi-grand Helmholtz
ledger with stacking, aggregate mixing, WLC orientational entropy, exact
second-virial spherocylinder exclusion, hard-sphere solvent, and an optional
Maier-Saupe term.  It sums all aggregate lengths spectrally and solves monomer
multiplier and pressure equality.  Degree-4 and degree-8 coexistence roots are
tracked.

Its root classifier currently computes a complete finite Hessian inline, but
it has three limitations:

1. the Hessian is not exposed as an independently reusable certificate;
2. rotational zero modes are accepted only through a loose minimum-eigenvalue
   tolerance, without analytic tangent identification;
3. the authoritative checker stops at degree 8 and cannot support a
   finite-modal refinement claim through degree 12.

## Alternatives

### Selected: solvent-specific public certificates

Add public reduced-Hessian and axisymmetric-stability evaluators beside the
existing solvent solver.  Each centered field perturbation re-solves the two
scalar eliminations.  Construct the analytic rotation tangents and project
their known span before reporting physical curvature.

This keeps the semi-grand thermodynamic provenance explicit and changes only
the module that owns solvent elimination.

### Rejected: generic cross-module Hessian framework

A callback-driven framework could share more code with the solvent-free
certificate, but it would change two mature theory modules and obscure which
thermodynamic potential is differentiated.  The current theorem needs a small
number of stable public records, not a broad abstraction.

### Rejected: post-process classifier eigenvalues

Reading the existing competition Hessian would be shorter, but it would retain
the old ambiguity between a true rotational tangent and an accidental soft
mode.  It also would not independently certify the nested scalar elimination.

## Mathematical certificate

At fixed molecular density `M` and solvent reservoir multiplier `mu_s^R`, let
both solvent density and aggregate activity be eliminated at every field `h`.
For the reduced semi-grand density `Omega_red(M,h)`, segment harmonics `m(h)`,
and field Euler residual `R_h(h)`, stationarity gives

```text
grad_h Omega_red = -M [dm/dh]^T R_h,
H_red = -M [dm/dh]^T [dR_h/dh].                  (1)
```

Both Jacobians use centered differences.  The raw matrix is symmetrized only
after recording its symmetry defect.  A direct second difference of
`Omega_red` remains an independent curvature test.

For a z-aligned axisymmetric field, signed `m` blocks must satisfy

```text
H_(l m),(l' m') = 0 for m != m',
spec H_(+|m|) = spec H_(-|m|).                   (2)
```

The two normalized infinitesimal rotation tangents have support in `m=+1` and
`m=-1`, with coefficients

```text
t_(l,+/-1) proportional to sqrt(l(l+1)/2) h_(l0). (3)
```

The certificate must verify their Hessian-vector residuals and overlap with
the numerical two-dimensional near-zero eigenspace.  If `C` spans their
orthogonal complement, the physical margin is

```text
kappa_phys = lambda_min(C^T H_red C).             (4)
```

No eigenvalue is removed by magnitude or ordering.

## Public interfaces

Add immutable records and evaluators:

```text
Chapter6SphericalWLCSolventReducedHessian
evaluate_chapter6_spherical_wlc_solvent_reduced_hessian(...)

Chapter6SphericalWLCSolventAxisymmetricStability
evaluate_chapter6_spherical_wlc_solvent_axisymmetric_stability(...)
```

The existing competing-root classifier consumes the public Hessian evaluator
so there is one solvent Hessian implementation.  Existing public arrays and
status semantics remain compatible.

## Authoritative refinement

The checker solves fresh exact-length coexistence roots for

```text
beta J=0, L0=1, D=0.05, Ds=0.1,
l_p=10, U=0, mu_s^R=-4,
maximum degree L=4,8,12.
```

Sphere grids must be independently adequate for each cutoff.  Each row must
report both phase densities, solvent densities, nematic order, mean-length
ratio, tail-enrichment exponent, pressure and multiplier residuals, scalar
normalizability, signed-`m` defects, analytic Goldstone diagnostics, projected
physical curvature, and centered-step refinement.

Full mode fails closed unless all three rows close and the degree-8 to
degree-12 observable drift is smaller than the degree-4 to degree-8 drift.
The checker prints

```text
continuum_solvent_full_sphere_stability=OPEN/NOT PROVED
```

and performs no infinite-degree fit.

## Tests

Tests must cover:

- public Hessian equality with the legacy classifier result;
- direct semi-grand curvature agreement;
- rejection of nonstationary, nonnormalizable, pressure-inconsistent, or
  non-axisymmetric sources;
- signed-`m` block separation and paired spectra;
- analytic tangent normalization, residual, and near-zero-subspace overlap;
- an adversarial paired `m=+/-1` Hessian in which a physical negative mode is
  closer to zero than the analytic rotational direction;
- checker smoke/full provenance and truthful skipped/open labels.

## Claim boundary

Passing the gate establishes a finite-modal, homogeneous, local stability
theorem for an exact-length, finite-diameter, explicit-hard-sphere-solvent WLC
binodal.  It does not establish a uniform angular gap, global absence of
disconnected biaxial phases, finite-packing accuracy, electrostatics,
counterion specificity, spatially modulated phases, or a material fit.
