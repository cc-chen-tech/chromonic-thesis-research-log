# Chapter 6 interaction-weighted tail bound design

## Objective

Replace the unspecified compact-operator tail in the Chapter 6 Fredholm
reduction by an explicit analytic bound derived from three model-native
quantities: the exact Onsager spectrum, the annealed chain-length resolvent,
and positivity of the WLC susceptibility.

This stage must determine whether the universal covariance bound is already
strong enough to certify continuum coercivity at the production cutoffs.  If
it is not, the result must fail closed and identify the precise smoothing
estimate required next.  Successive-cutoff differences and fitted power laws
are not admissible inputs.

## Alternatives

### A. Fit the observed degree-4/8/12 correction tail

This is rejected.  A fitted decay rate is evidence about three matrices, not
an operator-norm bound for the continuum problem.

### B. Use only compactness of the susceptibility

Compactness proves convergence but supplies no rate.  It cannot decide whether
the finite physical margin dominates the unresolved tail.

### C. Factor the negative interaction and bound its weighted covariance tail

This is selected.  It gives a rigorous trace-tail rate without assuming an
entrywise decay law for the susceptibility.  It is intentionally paired with
a second, later elliptic-resolvent enclosure if the universal bound is too
coarse.

## Positive Birman-Schwinger form

On the nonconstant apolar response space, the interaction operator is

```text
W = 2 d M K - (u M/5) P_2.
```

Every even Onsager eigenvalue beyond the constant mode is negative, and the
Maier-Saupe term is also nonpositive.  Hence `W<=0`.  Define

```text
A = (-W)^(1/2),
D = A S A >= 0.                                      (1)
```

The compact corrections satisfy

```text
C = S^(1/2) W S^(1/2) = -B*B,
D = BB*,
B = A S^(1/2).                                       (2)
```

Therefore `D` and `-C` have the same nonzero eigenvalues.  The physical
quotient must be transported through `B`, not identified geometrically in the
two representations.  Let `R_C` be the known two-dimensional rotational
subspace contained in `ker(I+C)` and define

```text
R_D = B R_C.
```

Equation (2) makes `R_D` the corresponding `+1` invariant subspace of `D`;
`B` is isometric on `R_C` because `B*B=I` there.  The physical `D` space is
therefore `R_D^perp`.  Coercivity of `G=M(I+C)` is equivalent to requiring the
spectrum of `D` on `R_D^perp` to lie strictly below one.  Any additional
`+1` eigenvectors remain in this complement and correctly obstruct
coercivity.  No claim identifies the same raw tangent vectors in the `C` and
`D` representations or proves that the complete `+1` eigenspace is only
two-dimensional.

## Susceptibility covariance domination

Before scalar activity elimination, the WLC susceptibility is a sum of
occupation covariances.  For a real angular perturbation `g` and a chain of
length `n`, let

```text
A_g(n) = integral_0^n g(U_s) ds.
```

Then

```text
Var[A_g(n)] <= E[A_g(n)^2] <= n^2 ||g||_infinity^2.
```

Let `rho_n` be the annealed aggregate number density and

```text
M_2 = sum_(n>=1) rho_n n^2.
```

The fixed-density susceptibility is a scalar covariance Schur complement, so
activity elimination can only decrease the quadratic form.  Consequently

```text
0 <= <g,Sg> <= M_2 ||g||_infinity^2.                 (3)
```

This is a continuum inequality.  It does not use a finite harmonic
susceptibility matrix.

## Exact annealed second-moment envelope

For one transfer eigenvalue, the geometric molecular and second moments are

```text
m(r) = r/(1-r)^2,
s(r) = r(1+r)/(1-r)^3,
s(r)/m(r) = (1+r)/(1-r).
```

If `r_*<1` is the largest geometric ratio of the normalizable annealed
spectrum, every spectral component has `0<=r_i<=r_*`.  Positivity of the
source weights therefore gives the exact envelope

```text
M_2 <= M (1+r_*)/(1-r_*).                             (4)
```

Equation (4) converts a certified tail exponent `tau_*<0`, with
`r_*=exp(tau_*)`, into a certified second-length-moment upper bound.  A finite
source value of `tau_*` is diagnostic only until its continuum enclosure is
proved.

## Harmonic addition theorem and tail compression

Use the repository normalization in which the sphere measure has total mass
one and

```text
sum_(m=-l)^l |Y_lm(u)|^2 = 2l+1.                     (5)
```

Let `Q_L` project onto even degrees strictly above an even cutoff `L>=2`.
For `||v||_2=1`, equations (3) and (5) imply

```text
<v,Q_L D Q_L v>
 <= M_2 sum_(even l>L) (2l+1)(-w_l),                 (6)
```

where `w_l` is the degree-`l` eigenvalue of `W`.  The Maier-Saupe term is
absent from this tail, so

```text
-w_l = 2 d M (-kappa_l), l>L>=2.                     (7)
```

The exact factorial formula for `kappa_(2n)` and the standard central-binomial
upper bound give

```text
0 < -kappa_l <= l^(-3), even l>=4.                   (8)
```

Writing `L=2N` and applying integral tails to `sum n^-2` and `sum n^-3`
gives the explicit operator bound

```text
||Q_L D Q_L|| <= delta_L,
delta_L = 2 d M M_2 [1/L + 1/(4L^2)].                (9)
```

Combining equations (4) and (9) produces the fully scalar envelope

```text
delta_L
 <= 2 d M^2 (1+r_*)/(1-r_*) [1/L + 1/(4L^2)].       (10)
```

The implementation must also evaluate the exact factorial-recurrence tail to
a user-selected terminal degree plus the analytic remainder from (8).  That
tighter value is a certified upper bound, not a fitted asymptotic.

## Positive block completion criterion

The raw harmonic projector `Q_L` need not preserve `R_D^perp`.  Define the
compatible exact high sector and its physical orthogonal complement by

```text
H_high = R_D^perp intersect ran(Q_L),
H_low  = R_D^perp minus H_high.
```

Because `H_high` is contained in `ran(Q_L)`, equation (9) also bounds the
compression of `D` to `H_high`.  For this orthogonal decomposition of the
exact physical space, write

```text
D_phys = [[D_PP, D_PQ], [D_QP, D_QQ]].
```

Positivity gives

```text
|<p,D_PQ q>|^2
 <= <p,D_PP p><q,D_QQ q>.
```

If `||D_PP||<=alpha_L` and `||D_QQ||<=delta_L`, then

```text
||D_phys|| <= alpha_L + delta_L.                     (11)
```

Thus `alpha_L+delta_L<1` is a sufficient coercivity condition.  Equation
(11) is sharper than treating the off-diagonal block as an arbitrary operator
perturbation.

The production finite generalized spectrum supplies an observed
`alpha_L=1-mu_L/M`, but it is not automatically the exact continuum low block:
the WLC generator, stationary phase, and rotational quotient are themselves
Galerkin approximations.  The software must report these as separate gaps.

## Production interpretation

At each authoritative degree `L=4,8,12`, report:

- molecular density and observed second length moment;
- exact-recurrence interaction tail and analytic envelope;
- observed finite physical margin `mu_L/M`;
- the ratio `delta_L/(mu_L/M)`;
- the first even cutoff for which the scalar envelope could fall below the
  observed margin if the state constants were held fixed;
- `continuum_coercivity=OPEN/LOW-BLOCK AND SOURCE ENCLOSURE NOT SUPPLIED` unless
  all continuum inputs are independently certified.

The expected production result is diagnostic: the universal covariance bound
is likely too large at degree 12.  That is not a failed theorem.  It proves
that this particular compactness, normalizability, and `L^infinity` covariance
certificate does not certify transfer of the finite spectrum to the continuum
at the current cutoff; it does not exclude a sharper argument from the same
model structure.

## Software interfaces

Create `src/chromonic/chapter6_interaction_tail.py` with:

```python
@dataclass(frozen=True)
class Chapter6OnsagerWeightedTailBound:
    maximum_degree: int
    terminal_degree: int
    degrees: np.ndarray
    eigenvalues: np.ndarray
    weighted_terms: np.ndarray
    partial_weighted_tail: float
    analytic_remainder_bound: float
    recurrence_tail_upper_bound: float
    universal_tail_upper_bound: float
    closed: bool
    status: str

def chapter6_onsager_weighted_tail_bound(
    maximum_degree: int,
    terminal_degree: int = 4096,
) -> Chapter6OnsagerWeightedTailBound

@dataclass(frozen=True)
class Chapter6AnnealedSecondMomentBound:
    molecular_density: float
    tail_exponent: float
    dominant_ratio: float
    second_length_moment_upper_bound: float
    status: str

def chapter6_annealed_second_moment_bound(
    molecular_density: float,
    tail_exponent: float,
) -> Chapter6AnnealedSecondMomentBound

@dataclass(frozen=True)
class Chapter6PositiveBlockCompletion:
    molecular_density: float
    low_sector_upper_bound: float
    high_sector_upper_bound: float
    total_spectral_upper_bound: float
    lower_curvature_ratio: float
    lower_curvature: float
    algebraically_coercive: bool
    status: str

def evaluate_chapter6_positive_block_completion(
    molecular_density: float,
    low_sector_upper_bound: float,
    high_sector_upper_bound: float,
) -> Chapter6PositiveBlockCompletion

@dataclass(frozen=True)
class Chapter6InteractionTailDiagnostic:
    source: Chapter6FredholmFactorization
    onsager_tail: Chapter6OnsagerWeightedTailBound
    annealed_moment_bound: Chapter6AnnealedSecondMomentBound
    observed_second_length_moment: float
    observed_moment_tail_bound: float
    scalar_envelope_tail_bound: float
    finite_physical_margin: float
    observed_bound_to_margin: float
    envelope_bound_to_margin: float
    first_even_envelope_cutoff: int
    low_block_continuum_certified: bool
    source_continuum_certified: bool
    quotient_continuum_certified: bool
    continuum_coercive: bool
    status: str

def evaluate_chapter6_interaction_tail_diagnostic(
    factorization: Chapter6FredholmFactorization,
    terminal_degree: int = 4096,
) -> Chapter6InteractionTailDiagnostic
```

The production diagnostic always sets all three continuum-certification flags
and `continuum_coercive` to false.  The positive-block evaluator certifies only
the algebraic implication (11); it has no provenance flags and cannot promote
a finite source into a continuum theorem.  Returned data distinguish:

- observed finite-source moments;
- analytic scalar envelopes;
- independently certified continuum inputs;
- finite-block evidence;
- actual continuum coercivity status.

Create `scripts/check_chapter6_interaction_tail.py` with smoke degree 4 and
full degrees 4/8/12.  It must fail closed on nonnegative tail exponent,
nonpositive density/scale/moment, a violated exact-tail enclosure, nonpositive
finite physical margin, or any attempt to label an uncertified low block as a
continuum certificate.

## Testing

Tests must establish:

1. the exact Onsager recurrence agrees with the existing closed form;
2. the weighted partial tail is positive and lies below its returned upper
   bound;
3. the analytic `l^-3` envelope dominates direct long sums;
4. equation (4) dominates every positive mixture of geometric spectra;
5. equations (9)--(11) close on synthetic positive block matrices;
6. invalid and nonfinite inputs fail explicitly;
7. checker rows cannot promote finite-source constants to continuum-certified
   constants;
8. the existing Fredholm factorization and terminal theorem remain unchanged.

## Claim boundary

Established by this package:

- exact interaction-weighted Onsager trace-tail control;
- a model-native annealed second-moment envelope;
- an explicit high-sector norm bound for the positive Birman-Schwinger
  operator;
- a positive-block sufficient coercivity criterion;
- a quantitative verdict on whether the universal bound closes at current
  production cutoffs.

Still open if the production bound is too coarse:

- a continuum enclosure of the stationary source and tail exponent;
- an elliptic/resolvent smoothing estimate stronger than the universal
  `L^infinity` covariance bound;
- control of the exact rotational quotient across the Galerkin split;
- unconditional continuum coercivity and the joint rigid/high-degree limit.
