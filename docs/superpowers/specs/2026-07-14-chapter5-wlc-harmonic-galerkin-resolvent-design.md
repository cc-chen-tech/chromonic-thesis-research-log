# Chapter 5 WLC harmonic-Galerkin resolvent design

## Objective

Separate the angular-cutoff problem from the full self-consistent WLC problem
by determining the reduced-resolvent constant for the axisymmetric spherical
harmonic oscillator under the same even-Legendre Galerkin truncation used by
the Chapter 5 solver.

The stage must answer three distinct questions:

1. Is `kappa_R^harm(alpha,L)` bounded along fixed
   `C=L/sqrt(alpha)>0` paths?
2. Does a fixed `C` produce a path-dependent limiting constant?
3. Is `C->infinity` required before `kappa_R^harm->pi^2/6`?

It must not claim that the real self-consistent WLC generator is already
controlled by the harmonic baseline.

## Alternatives considered

### A. Continuum theorem plus Galerkin path certificates

Derive the continuum radial oscillator exactly, then construct its spherical
even-Legendre Galerkin matrix and certify finite path data. This cleanly
separates the exact reference theorem from numerical cutoff evidence and is the
selected approach.

### B. Matrix-only scaling scan

Evaluate many `(alpha,L)` pairs and fit a limit. This is fast but would replace
the missing proof by another numerical trend and cannot establish why
`pi^2/6` appears.

### C. Direct norm-resolvent comparison with the nonlinear WLC field

Attempt the final theorem immediately. This mixes Galerkin error, the global
shape of the rescaled self-consistent potential, source normalization, and
nonlinear-binodal convergence. The present repository lacks the uniform field
coercivity needed to make this route defensible.

## Continuum reference operator

After factoring out the irrelevant positive scale `1/l_p`, define the
axisymmetric polar operator

```text
A_alpha=(1/2) Delta_S2-(alpha^2/2) theta^2,
theta=arccos(mu), 0<=mu<=1.
```

Near the nematic pole, `Delta_S2` tends to the two-dimensional radial
Laplacian. On the infinite radial plane the normalized eigenfunctions are

```text
psi_n(theta)=sqrt(2 alpha) exp(-x/2)L_n(x),
x=alpha theta^2,
```

with gaps

```text
Delta_n=2 alpha n
```

and constant-source projections satisfying

```text
p_n^2/p_0^2=1.
```

Therefore the continuum harmonic reduced-resolvent constant is exactly

```text
kappa_R^continuum=sum_(n>=1)n^-2=pi^2/6.
```

This is a theorem for the radial reference operator, not yet for the spherical
Galerkin sequence or the nonlinear WLC generator.

## Spherical Galerkin operator

Use the existing orthonormal half-range even-Legendre basis

```text
phi_l(mu)=sqrt(2l+1)P_l(mu), l=0,2,...,L.
```

The finite matrix is

```text
A_(alpha,L)
 =diag[-l(l+1)/2]
  -(alpha^2/2) T_L,

(T_L)_ij=integral_0^1 phi_i(mu) theta(mu)^2 phi_j(mu)dmu.
```

`T_L` is evaluated by a deterministic high-order Gauss-Legendre rule with a
quadrature refinement check. The matrix is symmetrized before `eigh`; source
projections are the first row of the eigenvector matrix because `phi_0=1`.

For dominant index `d`, define

```text
g=gamma_d-gamma_(d-1),
kappa_R^harm
 =(g^2/p_d^2) sum_(i<d) p_i^2/(gamma_d-gamma_i)^2.
```

This is the exact finite-matrix quantity from the population resolvent theorem.

## Path experiment

Use geometric localization values large enough to expose the asymptotic regime
without exceeding stable matrix sizes. For each prescribed path ratio `C`, set

```text
L(alpha,C)=smallest even integer >=C sqrt(alpha).
```

Evaluate at least three classes:

- under-resolved fixed `C`;
- production-like fixed `C` corresponding to the existing squared-L2 target;
- growing `C(alpha)` tending slowly to infinity.

Report `kappa_R`, `kappa_R/(pi^2/6)`, `p_d^2`, the scaled gap
`g/(2alpha)`, quadrature defects, and endpoint effective changes. Do not fit a
power law or require monotonicity.

## Evidence levels

The result object and checker must use separate labels:

- `continuum_harmonic_theorem`: exact radial result `pi^2/6`;
- `finite_galerkin_certificate`: exact matrix identity subject to binary64 and
  quadrature budgets;
- `path_evidence`: behavior on tested `(alpha,L)` sequences;
- `nonlinear_wlc_comparison_open`: no transfer theorem to the real generator.

If fixed-`C` paths approach different constants, the design records cutoff-path
dependence rather than treating it as failed convergence. If all tested paths
appear to approach the same constant, that remains numerical evidence until a
uniform spectral-measure theorem is supplied.

## Software boundary

Create:

- `src/chromonic/chapter5_wlc_harmonic_galerkin_resolvent.py` for matrix
  construction and finite certificates;
- `tests/test_chapter5_wlc_harmonic_galerkin_resolvent.py` for independent
  quadrature, eigenbasis, sign-invariance, direct `kappa_R`, continuum formula,
  invalid inputs, and path semantics;
- `scripts/check_chapter5_wlc_harmonic_galerkin_resolvent.py` with truthful
  smoke/full modes;
- `research_log/2026-07-14-chapter5-wlc-harmonic-galerkin-resolvent.md` for the
  theorem/evidence split and the resulting next lemma.

Reuse the existing even-Legendre basis and quadrature conventions. Add no
interaction mechanism or material parameter.

## Verification gates

1. The projected `theta^2` matrix is symmetric and agrees with an independent
   higher-order quadrature oracle.
2. The generator eigenpairs and source Parseval identity close.
3. Direct eigenpair summation reproduces the returned `kappa_R` and is invariant
   under eigenvector sign flips.
4. The top gap and dominant source projection are positive.
5. Increasing quadrature order changes `kappa_R` by less than a stated
   fail-closed budget at every authoritative point.
6. The checker distinguishes smoke from full path evidence and never labels a
   fixed finite scan as a uniform theorem.
7. The continuum radial calculation returns exactly the reference label and
   `pi^2/6` value.
8. All returned arrays and derived diagnostics are finite; finite-entry norm
   overflow fails closed.

## Claim boundary

This stage may claim:

- the exact continuum radial harmonic value `pi^2/6`;
- exact finite spherical-Galerkin `kappa_R` identities;
- certified finite path behavior under the tested cutoff schedules;
- a determination of whether the available evidence is compatible with
  fixed-path dependence.

It may not claim:

- uniform Galerkin convergence without a proof beyond the finite certificates;
- transfer of any harmonic bound to the self-consistent WLC generator;
- global harmonicity of the rescaled Onsager field;
- closure of the nonlinear rigid-binodal error theorem;
- Chapter 6 or material-specific physics.
