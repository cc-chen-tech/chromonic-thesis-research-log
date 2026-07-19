# Chapter 5 continuum angular gate and finite-wavevector identifiability

## Result

This record separates two questions that cannot be merged into one stability
claim.

1. At `q=0`, the Chapter 5 homogeneous WLC--Onsager model defines a full-sphere
   angular Hessian.  The retained degree-4, degree-8, and degree-12 Galerkin
   Hessians contain no negative physical mode at the baseline `l_p=10`
   coexistence point.  The continuum angular verdict nevertheless remains
   open because the stationary source, low block, high tail, and rotational
   quotient have not been enclosed in one outward operator inequality.
2. At `q>0`, the homogeneous model does not define a wavevector Hessian at all.
   It fixes only the spatial integral of the excluded-volume kernel, or
   equivalently its Fourier transform at `q=0`.  Two positive normalized
   real-space kernels can therefore agree at `q=0` and give opposite finite-q
   stability verdicts.  This is a model-identifiability no-go, not evidence
   that the baseline WLC--Onsager nematic is smectic or columnar unstable.

The first question has not passed the PR 3 continuum gate.  The second question
has a closed counterexample to any claim that the present homogeneous free
energy excludes finite-wavevector competitors.

## Zero-wavevector full-sphere evidence

For the baseline

```text
beta=1, J=0, d=1, U=0, l_p=10,
```

the finite full-sphere calculation gives

| maximum degree | rho_I | rho_N | minimum physical curvature | normalized finite ratio | conditional smoothed-tail ratio |
|---:|---:|---:|---:|---:|---:|
| 4 | 1.99737190459 | 2.28532804360 | 0.896504610377 | 0.392287056070 | 3.67368505799 |
| 8 | 1.97166461517 | 2.36468648732 | 1.00488181803 | 0.424953507967 | 1.36769985825 |
| 12 | 1.97157897549 | 2.36551231444 | 1.00409974748 | 0.424474538284 | 0.528053670221 |

The degree-12 conditional arithmetic is

```text
finite normalized margin       = 0.424474538284
finite-source high-tail bound  = 0.22414534 approximately
remaining normalized budget   = 0.20032920 approximately.
```

The word `conditional` is essential.  The finite-source marginal cap used in
the high-tail number is not an enclosure of the exact continuum stationary
source.  A follow-up Arb checker now proves a `0.42` lower bound for the
displayed binary64 quotient inside a two-ULP entry box.  It does not enclose
the upstream construction of that matrix from the WLC root, finite-difference
Hessian, and rotation basis.  The rotation quotient is still constructed only
in the finite Galerkin space.  See the
[Arb quotient record](2026-07-19-chapter5-wlc-arb-q0-quotient.md).

A baseline-specific WLC heat-semigroup/Sobolev refinement subsequently opens
the finite stationary-source target at `L=200`.  Its candidate field error is
`0.0285253`, inside working radius `0.04`; the occupation radius is `0.125857`
and the remaining low-block variation budget is `0.0565651`.  The needed
outward low-susceptibility derivative has not yet been enclosed, so this does
not change the continuum verdict.  See the
[source-Sobolev record](2026-07-19-chapter5-wlc-source-sobolev.md).

The first Arb low-block audit encloses the fixed-mass `P2` diagonal fourth
response.  Its direct charge `0.0358787` fits the available variation budget,
but the generic polarization charge `0.382706` does not.  The result rules out
that coarse proof route without implying a negative mixed mode.  See the
[Arb low-block record](2026-07-19-chapter5-wlc-arb-low-block.md).

The exact sufficient condition is the min--max inequality

```text
||G_phys/M - G_L,aug/M|| <= epsilon_L < m_L,
```

where `m_L` is an interval-certified lower bound for the finite physical
quotient.  If it holds, then

```text
lambda_min(G_phys) >= M (m_L-epsilon_L) > 0.
```

The new `Chapter5WLCContinuumCoercivityCertificate` records the five required
enclosures explicitly:

```text
finite interval,
exact stationary source,
high angular tail,
low-block transfer,
continuum Goldstone quotient.
```

It returns `continuum_coercivity_open` for the present production row.  A
negative finite eigenvalue is also decisive only when its interval, source,
and physical quotient are enclosed.  Increasing the cutoff or observing a
stable trend cannot switch either verdict.

## Why the finite-wavevector problem is underidentified

Let the homogeneous scalar Hessian sector be

```text
H(0)=a+b.
```

A spatial extension supplies a normalized Fourier factor `phi(q,theta)` with
`phi(0,theta)=1`, after which

```text
H(q,theta)=a+b phi(q,theta).
```

The homogeneous theory fixes `a+b` but contains no information about `phi` at
nonzero `q`.  The checker uses two explicit positive unit-integral real-space
kernels:

```text
Gaussian: phi_G(q)=exp(-q^2/2),
slab:     phi_B(q)=sinc(q).
```

For the witness `a=0.1`, `b=1`, both give `H(0)=1.1`.  The Gaussian extension
stays positive for every `q` because its Fourier factor lies in `[0,1]`, so
its curvature has the analytic global lower bound `0.1`.  The slab transform
has the explicit negative witness `sinc(3 pi/2)=-2/(3 pi)` and also yields

```text
minimum sampled curvature = -0.117233353495,
first sampled unstable q  = 3.5.
```

An anisotropic slab additionally checks wavevectors parallel, perpendicular,
and oblique to the director.  Its large-q remainder is controlled using

```text
|phi_B(q,theta)| <= min(1, sqrt(2)/(q min(widths))).
```

Thus two admissible spatial completions of the same `q=0` model have opposite
finite-q verdicts.  No scan of the homogeneous free energy can select between
them.

The implementation never promotes a finite grid with no negative samples to
an all-q stability proof.  A declared kernel must provide a global Fourier
factor interval giving a positive curvature lower bound; otherwise the result
remains open even if the sampled interval and large-q tail look positive.

## Claim ledger

Established:

- the full-sphere Fredholm factorization closes at finite degrees 4, 8, and 12
  for the baseline `l_p=10` source;
- no negative physical finite mode is observed in those three retained spaces;
- the continuum min--max gate is encoded fail closed;
- the homogeneous model does not identify finite-q stability;
- one declared Gaussian completion is all-q stable in the scalar witness;
- one declared positive slab completion has a reproducible negative finite-q
  scalar mode.

Not established:

```text
continuum_q0_coercivity=0
continuum_stationary_source_enclosed=0
continuum_goldstone_quotient_enclosed=0
baseline_smectic_instability=0
baseline_columnar_instability=0
baseline_all_q_local_stability=0
first_order_competing_phase_excluded=0
```

The slab witness is a proof of underidentification, not a prediction for a
chromonic material.  Even after a particular spatial kernel is supplied, a
positive quadratic Hessian would exclude only continuous local instability;
it would not exclude a disconnected first-order smectic or columnar phase.

## Reproduction

```bash
PYTHONWARNINGS=error PYTHONPATH=src python3 \
  scripts/check_chapter5_wlc_q0_fredholm.py

PYTHONWARNINGS=error PYTHONPATH=src python3 \
  scripts/check_chapter5_wlc_wavevector_identifiability.py

PYTHONPATH=src python3 -m pytest -q \
  tests/test_chapter5_wlc_continuum_stability.py \
  tests/test_chapter5_wlc_wavevector_stability.py
```

The inherited full-sphere similarity transforms now use the same stable
`numpy.dot` path as the axisymmetric Chapter 5 solver, so both scientific
checkers run with warnings promoted to errors on the tested Accelerate build.
This numerical warning fix is independent of the missing continuum enclosure.
