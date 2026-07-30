# Chapter 6 Compact-Response Terminal Theorem Design

## Objective

Upgrade the finite-modal Chapter 6 WLC stability evidence into a controlled
analytic statement about the high-degree terminal harmonics at fixed finite
persistence length. The result must explain why the raw field-coordinate
curvature tends to zero while the susceptibility-normalized curvature tends
to the nematic molecular density.

This work addresses the continuum angular-control gap left after the
arbitrary-orientation full-sphere free energy and its degree-20 numerical
stability continuation. It does not claim a uniform coercivity theorem for
the complete infinite-dimensional Hessian.

## Alternatives

### A. Proof-only note

Derive compactness and the terminal limit without executable artifacts. This
is mathematically direct, but it leaves the proof disconnected from the
repository's field convention, Onsager normalization, and finite-difference
terminal data.

### B. Analytic theorem with an exact executable certificate

This is selected. The proof establishes compactness under explicit
hypotheses. A small module independently evaluates the exact Onsager spectrum
and the terminal factorization, and a checker binds those identities to the
authoritative WLC phase residual.

### C. Complete continuum coercivity theorem

This would require control of every coupled harmonic direction after
quotienting rotations, not only the weakly null terminal sequence. The
current evidence does not justify this larger claim.

## Mathematical setting

Fix a finite persistence length `0 < l_p < infinity`, an ordered stationary
axisymmetric annealed-WLC phase, a bounded orientational field, and a
normalizable aggregate activity tail with finite response moments. Let `S`
be the activity-eliminated segment susceptibility in the repository field
convention,

```text
S = -D_h m.
```

The WLC generator is elliptic diffusion on the sphere plus bounded
multiplication. Its positive-contour heat semigroup is compact. The Duhamel
field response is therefore compact. Uniformly bounded one-segment marginals
give `||S_l|| <= C_h l^2`; the geometric annealed tail has finite second
moment, so the length sum converges in operator norm. Fixed-density scalar
activity elimination is the self-adjoint rank-one Schur complement of the
`(h,lambda)` thermodynamic Hessian. Hence `S` remains compact and
self-adjoint on the apolar tangent space.

For normalized real spherical harmonics `Y_LL`, weak convergence
`Y_LL -> 0` and compactness imply

```text
s_L = <Y_LL, S Y_LL> -> 0.                       (1)
```

This statement requires fixed finite persistence length. The rigid limit is
singular and is not interchangeable with `L -> infinity`.

## Exact Onsager spectrum

For even degree `L=2n >= 2`, the half-range Onsager eigenvalue used by the
repository is

```text
k_L = -pi (2n)! (2n-2)!
      / [2^(4n+1) (n!)^2 (n-1)! (n+1)!].        (2)
```

Equivalently, for `q_n=-k_(2n)/pi`,

```text
q_1 = 1/32,
q_n/q_(n-1) = (2n-3)(2n-1) / [4n(n+1)].         (3)
```

Stirling's formula gives

```text
k_L = -L^(-3) [1 + O(L^(-1))].                  (4)
```

The executable implementation must use log-gamma arithmetic so equation (2)
remains finite at high degree.

## Terminal factorization

For `L>2`, the Maier-Saupe term is absent from the terminal residual. Write

```text
a_L = D_h m_LL,
b_L = D_h R_LL,
d   = angular_excluded_scale,
M   = nematic molecular density.
```

The repository residual gives the exact one-dimensional identity

```text
b_L = 1 - 2 d M k_L a_L.                        (5)
```

The reduced raw and response-normalized curvatures therefore factor as

```text
H_L = -M a_L b_L,
K_L = H_L/(-a_L) = M b_L.                       (6)
```

Combining equations (1), (4), and (5) yields

```text
a_L -> 0,
b_L -> 1,
H_L -> 0,
K_L/M -> 1.                                     (7)
```

Equation (7) proves that no positive uniform raw field-coordinate gap can
exist along the terminal sequence at finite persistence length. It does not
prove that every response-normalized full-sphere direction is positive.

## Software interfaces

Create `src/chromonic/chapter6_terminal_theorem.py` with:

```python
@dataclass(frozen=True)
class Chapter6OnsagerTerminalSpectrum:
    degrees: np.ndarray
    eigenvalues: np.ndarray
    recurrence_ratios: np.ndarray
    scaled_eigenvalues: np.ndarray
    maximum_asymptotic_error: float
    status: str

def chapter6_onsager_even_eigenvalue_closed_form(degree: int) -> float: ...

def evaluate_chapter6_onsager_terminal_spectrum(
    maximum_degree: int,
    minimum_degree: int = 2,
) -> Chapter6OnsagerTerminalSpectrum: ...

@dataclass(frozen=True)
class Chapter6TerminalFactorization:
    maximum_degree: int
    molecular_density: float
    angular_excluded_scale: float
    onsager_eigenvalue: float
    segment_responses: np.ndarray
    observed_residual_responses: np.ndarray
    predicted_residual_responses: np.ndarray
    observed_raw_curvatures: np.ndarray
    predicted_raw_curvatures: np.ndarray
    observed_density_ratios: np.ndarray
    predicted_density_ratios: np.ndarray
    maximum_factorization_error: float
    factorization_tolerance: float
    closed: bool
    status: str

def evaluate_chapter6_terminal_factorization(
    terminal: Chapter6SphericalWLCTerminalCurvature,
    factorization_tolerance: float = 2e-8,
) -> Chapter6TerminalFactorization: ...
```

The factorization evaluator consumes a freshly evaluated terminal response;
it does not solve a phase and does not treat stored numerical rows as new
evidence.

Create `scripts/check_chapter6_terminal_theorem.py` with two modes:

- `--mode smoke`: evaluate the exact spectrum through degree 400 and solve the
  authoritative degree-4 WLC source before checking equation (5).
- `--mode full`: additionally run the existing degree-4/8/12/16/20 terminal
  continuation and check equation (5) at every degree.

The checker must fail closed on a spectrum mismatch, nonnegative Onsager
terminal eigenvalue, noncontracting asymptotic error, factorization error,
nonpositive terminal curvature, or a density ratio that fails to approach
one. It must print the first failed gate.

## Testing

Tests must establish:

1. Equation (2) matches the existing quadrature implementation for every even
   degree from 2 through 20.
2. Equation (3) holds and `-L^3 k_L` approaches one through high degree.
3. Invalid degrees and tolerances fail explicitly.
4. Equation (5) reproduces the authoritative degree-4 residual derivative,
   raw curvature, and normalized density ratio.
5. An injected inconsistent terminal result fails closed.
6. Checker gates are unit-tested with injected rows; the production smoke path
   performs a real degree-4 solve.

## Claim boundary

Established analytically under the stated hypotheses:

- compactness of the activity-eliminated finite-persistence WLC
  susceptibility;
- exact Onsager terminal spectrum and `L^-3` asymptotic;
- exact terminal residual/curvature factorization;
- terminal raw-gap closure and normalized limit.

Established only by finite-modal computation:

- positivity of complete generalized spectra through degree 12;
- positive terminal response-normalized curvature through degree 20.

Open:

- uniform positivity of the complete continuum response-normalized operator;
- interchange of the rigid limit with the high-degree limit;
- disconnected biaxial, modulated, finite-density higher-virial, or
  material-specific solvent/salt phases.
