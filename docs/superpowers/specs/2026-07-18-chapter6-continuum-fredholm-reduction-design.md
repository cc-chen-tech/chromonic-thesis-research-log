# Chapter 6 Continuum Fredholm Reduction Design

## Objective

Convert the Chapter 6 response-normalized full-sphere stability problem from
an open-ended infinite matrix question into a Fredholm problem with a precise
finite-plus-tail completion criterion.

The previous terminal theorem proves that one high-degree sequence has raw
curvature tending to zero while its response-normalized curvature tends to
the nematic molecular density. The present result must cover the complete
apolar angular space, including coupled harmonic directions, without claiming
continuum coercivity before a quantitative Galerkin-tail bound is supplied.

## Alternatives

### A. Infer continuum stability from the degree-12 positive spectrum

This is insufficient. Positive finite matrices do not exclude an unresolved
negative direction outside the retained basis.

### B. Prove the Fredholm structure and expose the missing tail bound

This is selected. It yields an analytic continuum theorem, an exact
finite-matrix factorization check, and a rigorous conditional coercivity
certificate. It also identifies the single remaining estimate needed to turn
the current finite-modal evidence into a full theorem.

### C. Attempt a direct global norm bound immediately

The full interaction correction contains exact rotational Goldstone modes,
so its unquotiented norm reaches the stability threshold. A useful direct
bound must first quotient rotations and control the Galerkin projector error.
That is the next analytic task after the Fredholm reduction.

## Continuum factorization

Let `X_0` be the nonconstant apolar tangent subspace of `L^2(S^2)` and fix a
stationary ordered phase at molecular density `M`. Let

```text
S = -D_h m |_M
```

be the fixed-density, activity-eliminated WLC susceptibility established in
the terminal theorem. At fixed finite persistence length, `S` is positive,
self-adjoint, and compact.

Let `K` be the self-adjoint Onsager convolution operator, `P_2` the projector
onto the five degree-two real harmonics, `d` the angular excluded scale, and
`u` the Maier-Saupe strength. Define

```text
W = 2 d M K - (u M / 5) P_2.                           (1)
```

Both terms in `W` are bounded and self-adjoint. Differentiating the exact
Euler residual gives the fixed-density Hessian form

```text
H = M [S + S W S].                                     (2)
```

Take `X_0/ker(S)` with norm `||h||_S^2=<h,S h>` and complete it to the
response Hilbert space. The isometry `U[h]=S^(1/2)h` extends onto
`closure(ran S^(1/2))=(ker S)^perp`. On that completed image, equation (2) is
represented by the bounded operator

```text
G = M [I + C],
C = S^(1/2) W S^(1/2).                                 (3)
```

Because `S^(1/2)` is compact and `W` is bounded, `C` is compact and
self-adjoint. This construction does not treat the unbounded `S^(-1/2)` as an
everywhere-defined bounded operator on the original `L^2` space.

At finite persistence length, the WLC heat kernel is strictly positive at
every positive contour interval. For a nonzero nonconstant angular field `h`,
the additive path observable `integral h(u(s)) ds` therefore has positive
variance. Activity elimination is a scalar covariance Schur complement;
equality would require that path observable to be affine in molecular count,
which is impossible after conditioning on any chain length of positive
annealed weight. Hence `S` is strictly positive on `X_0`. Since `X_0` is
infinite-dimensional, `S` has infinite rank and the response completion is
infinite-dimensional.

## Fredholm theorem

Equation (3) implies:

1. the essential spectrum of `G` is the singleton `{M}`;
2. every generalized eigenvalue away from `M` is isolated with finite
   multiplicity;
3. generalized eigenvalues can accumulate only at `M`;
4. quotienting the known two-dimensional rotational subspace contained in the
   kernel does not change the essential spectrum;
5. any physical instability is a discrete low-mode eigenvalue, not a hidden
   high-frequency continuum band.

In raw field coordinates, equation (2) is compact. Its eigenvalues may and in
general must accumulate at zero. Thus a closing raw gap is compatible with a
positive essential response-normalized spectrum.

This theorem establishes high-mode Fredholm control, but not positivity of
every discrete physical eigenvalue.

## Finite Galerkin identity

For an existing finite full-sphere stability source, construct

```text
S_L     = susceptibility_metric,
W_L     = diag(2 d M kappa_l - (u M/5) 1_(l=2)),
C_L     = S_L^(1/2) W_L S_L^(1/2),
G_L^pred = M (I + C_L).                                (4)
```

Equation (4) must reproduce the already computed `whitened_hessian` within
the centered finite-difference error. The two whitened rotational tangents
must satisfy

```text
C_L q_rot = -q_rot,                                    (5)
```

because `G_L q_rot=0`.

The executable factorization verifies equations (4) and (5); it does not use
them to overwrite observed Hessian values.

## Conditional coercivity certificate

Let `Q` denote the exact physical quotient and let the finite calculation,
augmented by the anchor `M I` on its complement, have physical minimum
`mu_L`. Suppose an independently proved normalized error bound satisfies

```text
||G_phys/M - G_L,aug/M|| <= epsilon_L.                 (6)
```

The error `epsilon_L` includes both the compact-operator Galerkin tail and the
rotation-projector approximation. The min-max principle gives

```text
lambda_min(G_phys)
 >= M [min(1, mu_L/M) - epsilon_L].                    (7)
```

Therefore continuum coercivity is certified whenever

```text
epsilon_L < min(1, mu_L/M).                            (8)
```

The code accepts `epsilon_L` only as an explicit certified input. Successive
cutoff differences, fitted power laws, and terminal-mode data must not be
silently promoted to a rigorous tail bound.

## Software interfaces

Create `src/chromonic/chapter6_continuum_fredholm.py` with:

```python
@dataclass(frozen=True)
class Chapter6FredholmFactorization:
    source: Chapter6SphericalWLCGeneralizedStability
    molecular_density: float
    susceptibility_half: np.ndarray
    interaction_operator: np.ndarray
    compact_correction: np.ndarray
    correction_eigenvalues: np.ndarray
    predicted_whitened_hessian: np.ndarray
    maximum_reconstruction_error: float
    operator_reconstruction_error: float
    goldstone_correction_residuals: np.ndarray
    minimum_physical_curvature: float
    finite_physical_ratio: float
    factorization_tolerance: float
    closed: bool
    status: str

def evaluate_chapter6_fredholm_factorization(
    stability: Chapter6SphericalWLCGeneralizedStability,
    factorization_tolerance: float = 2e-6,
) -> Chapter6FredholmFactorization: ...

@dataclass(frozen=True)
class Chapter6ContinuumCoercivityCertificate:
    source: Chapter6FredholmFactorization
    normalized_tail_bound: float
    normalized_quotient_bound: float
    total_normalized_error_bound: float
    finite_augmented_ratio: float
    continuum_lower_ratio: float
    continuum_lower_curvature: float
    coercive: bool
    status: str

def evaluate_chapter6_continuum_coercivity_certificate(
    factorization: Chapter6FredholmFactorization,
    normalized_tail_bound: float,
    normalized_quotient_bound: float = 0.0,
) -> Chapter6ContinuumCoercivityCertificate: ...
```

Create `scripts/check_chapter6_continuum_fredholm.py` with:

- `--mode smoke`: fresh degree-4 source and equations (4)--(5);
- `--mode full`: fresh degree-4/8/12 complete generalized spectra and
  factorization refinement;
- explicit output `continuum_coercivity=OPEN/TAIL BOUND NOT SUPPLIED`.

The production checker must not manufacture `epsilon_L`. Unit tests may pass
synthetic certified bounds to verify equations (7)--(8).

## Testing

Tests must establish:

1. equation (4) reconstructs the authoritative degree-4 whitened Hessian;
2. the compact correction is symmetric and its Goldstone action is `-I`;
3. an inconsistent Hessian fails closed;
4. invalid source types, tolerances, densities, basis dimensions, and bounds
   are rejected;
5. equation (7) certifies a positive lower bound when a supplied error is
   below the finite margin;
6. equation (8) fails closed at and above the margin;
7. checker smoke/full schedules and first-failed-gate behavior are covered by
   injected rows;
8. existing terminal and generalized stability certificates remain
   unchanged.

## Claim boundary

Established analytically:

- complete response-normalized continuum operator is identity plus compact;
- essential spectrum is anchored at the positive molecular density;
- all possible physical instabilities are discrete finite-multiplicity modes;
- a rigorous finite-plus-tail sufficient criterion for full coercivity.

Established computationally:

- exact finite-matrix Fredholm factorization at the tested cutoffs;
- positive complete physical generalized spectra through degree 12.

Still open after this package:

- an explicit analytic bound for `epsilon_L` at the production WLC binodal;
- unconditional complete continuum coercivity;
- the joint high-degree/rigid limit;
- disconnected biaxial or spatially modulated phases.
