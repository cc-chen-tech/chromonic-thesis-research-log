# Chapter 5 WLC Harmonic-Galerkin Resolvent Baseline

## Central result

The reduced-resolvent obstruction has now been separated into two problems:

1. the harmonic angular-cutoff problem, which is finite-matrix computable and
   shows strong cutoff-path dependence when under-resolved;
2. transfer from the harmonic operator to the self-consistent WLC generator.
   Direct source-resolvent comparison now fails at all nine validated finite
   endpoints, while its asymptotic status remains open.

The exact radial harmonic reference has

```text
kappa_R=pi^2/6.
```

The spherical even-Legendre Galerkin calculations show that
`L/sqrt(alpha)=2` does not resolve this quantity, while `C=4` and `C=6` give
nearly identical scaled gaps and reduced-resolvent constants through
`alpha=320`. This is finite path evidence, not a uniform convergence theorem.

## Exact continuum reference

After removing the irrelevant common factor `1/l_p`, the polar radial operator
is

```text
A_alpha=(1/2)(d_theta^2+theta^-1 d_theta)
        -(alpha^2/2)theta^2.
```

With `x=alpha theta^2`, its radial states are

```text
psi_n=sqrt(2alpha) exp(-x/2)L_n(x),
gamma_0-gamma_n=2alpha n.
```

The constant-source projections obey `p_n^2/p_0^2=1`. Therefore

```text
kappa_R
 =(2alpha)^2 sum_(n>=1) p_n^2/(2alpha n)^2 / p_0^2
 =sum_(n>=1)n^-2
 =pi^2/6.
```

This theorem is exact for the infinite radial harmonic operator only.

## Spherical finite matrix

For the orthonormal half-range basis

```text
phi_l(mu)=sqrt(2l+1)P_l(mu), l=0,2,...,L,
```

the tested matrix is

```text
A_(alpha,L)
 =diag[-l(l+1)/2]
  -(alpha^2/2)<phi_i|arccos(mu)^2|phi_j>.
```

It is diagonalized by `eigh`. Since `phi_0=1`, the constant-source projections
are the first row of the eigenvector matrix. The finite certificate uses the
same definition as the annealed population theorem:

```text
kappa_R^(alpha,L)
 =(g^2/p_d^2)sum_(i<d)p_i^2/(gamma_d-gamma_i)^2.
```

Every result checks symmetry, orthogonality, eigenpair residual, source
Parseval identity, direct `kappa_R`, and a componentwise two-order quadrature
refinement. Binary64 calculations are fail-closed but are not interval proofs.

## Prespecified path evidence

The full scan used `alpha=(10,20,40,80,160,320)`, fixed
`C=(2,3,4,6)`, and `C=sqrt(log alpha)`, with

```text
L=smallest even integer >=C sqrt(alpha).
```

All 30 finite certificates and quadrature comparisons closed.

| path | `L` at 10 -> 320 | scaled gap at 10 -> 320 | `kappa_R` at 10 -> 320 | harmonic ratio at 320 |
|---|---:|---:|---:|---:|
| `C=2` | `8 -> 36` | `1.0164 -> 1.4886` | `1.3558 -> 2.3513` | `1.4294` |
| `C=3` | `10 -> 54` | `1.0006 -> 1.0251` | `1.3222 -> 1.6910` | `1.0280` |
| `C=4` | `14 -> 72` | `0.9999 -> 1.0001` | `1.3210 -> 1.6282` | `0.9899` |
| `C=6` | `20 -> 108` | `0.9999 -> 1.0000` | `1.3210 -> 1.6279` | `0.9896` |
| `sqrt(log alpha)` | `6 -> 44` | `1.1501 -> 1.1620` | `1.5366 -> 1.9556` | `1.1889` |

The finite-`alpha` spherical correction makes the well-resolved paths approach
the radial value from below. `C=4` and `C=6` differ by only `3.51e-4` at the
terminal point, whereas the under-resolved paths have order-one spectral-gap
distortion. A slowly increasing `sqrt(log alpha)` ratio is still too small over
this window.

## What this resolves

The earlier real-WLC values `kappa_R=1.9253 -> 3.3818` cannot be interpreted
without checking angular resolution. The harmonic baseline now demonstrates
that:

- an apparently growing `kappa_R` can be a Galerkin-path artifact;
- resolving the dominant heat-kernel shape is not automatically enough to
  resolve the entire reduced resolvent;
- `L/sqrt(alpha)` must be included explicitly in any rigid-limit theorem;
- production-like `C=4,6` is compatible with harmonic recovery on the tested
  window.

It does not show that the real WLC increase is entirely numerical. The real
self-consistent field may have a non-harmonic rescaled limit and different
excited spectral measure.

The matched comparison has now isolated that distinction. At each authoritative
endpoint, the harmonic generator uses the WLC variational `alpha_var`, the same
degree, and the same quadrature. Nevertheless,

```text
l_p:                 10       -> 300
kappa_WLC:           1.9253   -> 3.3818
kappa_harm:          1.1921   -> 1.6001
relative vector gap: 0.3011   -> 0.4667
cosine:              0.9713   -> 0.9125.
```

Thus dominant-state matching is insufficient for excited source-resolvent
transfer on the finite validated branch. This does not prove a nonzero limiting
gap.

## Next missing theorem

The remaining analytic step is a source-weighted nonlinear comparison:

1. prove a uniform harmonic-Galerkin spectral-measure tail bound for a
   sufficiently resolved path, not just finite endpoint closure;
2. derive the first nonquadratic term of the rescaled self-consistent WLC
   generator and control its resolvent action on the projected constant source;
3. determine whether that correction has a finite source-resolvent limit or
   accounts for the observed growth of `kappa_R`.

Ordinary strong-resolvent convergence is not sufficient by itself because the
normalized source has growing unweighted norm as `p_d^2 -> 0`.

## Reproduction

```bash
PYTHONPATH=src:. python scripts/check_chapter5_wlc_harmonic_galerkin_resolvent.py --mode smoke
PYTHONPATH=src:. python scripts/check_chapter5_wlc_harmonic_galerkin_resolvent.py --mode full
PYTHONPATH=src:. python scripts/check_chapter5_wlc_nonlinear_harmonic_resolvent.py --mode full
PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 python -m pytest -q \
  tests/test_chapter5_wlc_harmonic_galerkin_resolvent.py \
  tests/test_chapter5_wlc_population_resolvent.py
```

Recorded verification:

```text
focused and adjacent tests: 90 passed
authoritative finite path rows: 30/30 closed
evidence_label=path_evidence
nonlinear_wlc_status=finite_comparison_separated_asymptotic_status_open
```

## Independent review

The read-only review checked the operator sign and factors, radial gap,
constant-source projection, reduced-resolvent formula, quadrature provenance,
checker closure, and claim boundary. Four rounds of Important evidence-gate
findings were fixed:

- dimensionless `kappa_R` now has a scale-independent scalar budget;
- actual matrix/eigenpair residuals must satisfy recomputed source budgets;
- every comparison is bound to its own `(alpha,L,q_lower,q_upper)` and all four
  quadrature differences are recomputed;
- the stored quadrature order now reconstructs the projected `theta^2` matrix,
  preventing a low-order matrix from being relabeled as high order.

The final review found no remaining Critical or Important issue and approved
the baseline.

## Claim boundary

May claim:

- exact continuum radial harmonic `kappa_R=pi^2/6`;
- exact finite spherical-Galerkin identities;
- componentwise quadrature-certified path evidence;
- demonstrated cutoff contamination on under-resolved paths.

May not claim:

- a proved fixed-`C` or `C->infinity` Galerkin limit;
- asymptotic transfer to the nonlinear self-consistent WLC generator;
- that the real-WLC `kappa_R` growth is purely numerical;
- a uniform nonlinear-binodal error theorem;
- Chapter 6 or material-specific closure.
