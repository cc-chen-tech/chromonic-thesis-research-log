# Chapter 5 WLC Dominant-Shape Bound

## Central statement

Within the axisymmetric, second-virial, equilibrium-polymer WLC theory, the
dominant orientational state at every endpoint of the authoritative finite-
persistence continuation lies in a binary64-budgeted numerical neighborhood
of an operator-selected heat-kernel shape. The underlying exact-matrix
inequality does not fit the dominant eigenvector or its order parameter.

This closes the second term, at fixed modal cutoff, in

```text
||f_annealed-f_heat||
 <= ||f_annealed-f_dominant||
  + ||f_dominant-f_heat||.
```

It does not prove that the first, annealed-population term vanishes when the
modal cutoff grows. It also does not prove uniform convergence as
`l_p -> infinity`.

The Chapter 5 theorem line is now

```text
alignment threshold
 -> orientation-driven long-chain enrichment
 -> finite-l_p normalizability
 -> singular rigid limit
 -> quantitative finite-modal dominant-shape neighborhood.
```

## Model and claim boundary

The result applies to:

- annealed association and exchange of monomers between aggregate lengths;
- a wormlike-chain orientational propagator;
- homogeneous, apolar, axisymmetric ODFs;
- second-virial Onsager exclusion;
- the finite even-Legendre generator and its exact density-product support.

It is not a chromonic material fit. It includes no salt, counterion, solvent,
crowding, arbitrary three-dimensional orientation, or finite-packing closure.
It is a conditional exact finite-matrix inequality plus binary64-budgeted
evidence along the existing exact-infinite-length continuation.

## Proposition: finite-modal dominant-shape enclosure

Let `A` be the symmetric WLC generator in the orthonormal half-range basis

```text
phi_l(mu)=sqrt(2l+1) P_l(mu),  l=0,2,...,L.
```

Let `lambda_d` and `lambda_1` be its largest and second-largest even-sector
eigenvalues. For a positive `alpha`, project

```text
g_alpha(mu)=exp[-alpha arccos(mu)^2/2]
```

into the generator basis and normalize the coefficient vector `q(alpha)`.
Choose the interior `alpha_var` candidate by a deterministic golden-section
search on the actual Rayleigh quotient

```text
r(alpha)=q(alpha)^T A q(alpha)
```

inside the fixed no-fit bracket

```text
[alpha_asym/4,4 alpha_asym],
alpha_asym=A_alpha l_p^(4/5).
```

The asymptotic result sets only the bracket. Neither the dominant eigenvector,
`S2`, nor endpoint data selects `alpha_var`. The search assumes a unimodal
score in the bracket; dense scans validate this on the reproduction fixture,
but unimodality is not asserted as a general theorem. Any returned normalized
trial still yields the angle inequalities below even if its width is not the
global Rayleigh maximizer.

Define

```text
epsilon=||Aq-rq||_2,
Delta=lambda_d-lambda_1,
delta_r=r-lambda_1.
```

If `Delta>0` and `delta_r>0`, the principal angle `theta` between `q` and the
dominant eigenvector obeys

```text
sin(theta) <= epsilon/delta_r,

sin(theta)^2
 <= (lambda_d-r)/(lambda_d-lambda_1).
```

The second bound is used for propagation. The first is retained as an
independent residual audit. Temple's variance inequality gives

```text
epsilon^2 >= (lambda_d-r)(r-lambda_1),
```

so the residual bound cannot be sharper here when the dominant eigenvalue is
known and `r>lambda_1`.

For the normalized ODF coefficients

```text
c_k(v)=v^T T_k v,
```

all exactly representable density modes are retained through degree `2L`.
Write the sign-aligned dominant state as

```text
v=a q+w,
w perpendicular to q,
||w||=sin(theta).
```

With

```text
B(X)_k=tr(T_k X),
C_q(w)_k=q^T T_k w,
P_q=I-qq^T,
```

the exact identity

```text
c(v)-c(q)
 =-||w||^2 c(q)+2a C_q(w)+B(ww^T)
```

gives

```text
||c(v)-c(q)||_2
 <= 2 ||C_q P_q|| sin(theta)
   + [||c(q)||_2+||B||] sin(theta)^2.
```

The independent global audit is

```text
||c(v)-c(q)||_2 <= sqrt(2) ||B|| sin(theta).
```

At the same `alpha_var`, the heat-kernel coefficients are

```text
h_l=sqrt(2l+1) exp[-l(l+1)/(4 alpha_var)].
```

If `eta_tail` is the Decimal-certified upper omitted squared-L2 fraction above
`2L`, the omitted relative L2 norm is at most `sqrt(eta_tail)`. Therefore the
complete reported enclosure is

```text
E_shape
 <= [E_ODF_bound+||c(q)-h||_2]/||h||_2
   + sqrt(eta_tail).
```

Here `h` and its norm are truncated through `2L`, which makes the denominator
no larger than the complete heat norm and hence keeps the displayed bound
conservative.

## Numerical semantics

The spectral and ODF inequalities are exact finite-dimensional statements.
Their evaluation uses fail-closed binary64 budgets, not interval arithmetic.
The implementation separately controls:

```text
normalization_budget
 =256 eps max(1,n_state^2),

spectral_budget
 =256 eps max(1,n_state^3)
  max(1,||A||_2,|r|,|lambda_d|,|lambda_1|,epsilon),

operator_budget
 =256 eps max(1,n_output n_state^2)
  max(1,||B||,||C_q P_q||),

coefficient_budget
 =256 eps max(1,n_output n_state^2)
  max(1,||c(q)||,||c(v)||,||h||,||B||,||C_q P_q||).
```

Numerator-like quantities are inflated and positive spectral denominators are
deflated. Trial normalization, `T0=I`, `P0=1`, map norms, and coefficient
checks retain independent budgets. A large shape bound cannot loosen these
lower-level identities.

The heat tail is the only directed certificate consumed here. Its certified
upper squared fraction is converted to a relative norm using a ceiling-rounded
60-digit Decimal square root and then an upward binary64 projection.

## Authoritative nine-endpoint evidence

The checker reuses the exact object
`CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE`. It recomputes the same finite
seed and exact-infinite-length continuation, then evaluates each final modal
endpoint's own nematic propagator. All nine endpoints pass the independent
root, tail-normalizability, physical-crossing, and modal-convergence gates.

| `l_p` | `L` | `2L` | `alpha_asym` | `alpha_var` | angle bound | shape bound | direct validation |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 20 | 40 | 8.6723 | 6.5713 | 0.03597 | 0.11055 | 0.03507 |
| 20 | 24 | 48 | 15.0993 | 11.3074 | 0.02832 | 0.08259 | 0.02777 |
| 30 | 28 | 56 | 20.8848 | 15.7979 | 0.02614 | 0.07454 | 0.02513 |
| 50 | 40 | 80 | 31.4275 | 24.1720 | 0.02458 | 0.07051 | 0.02306 |
| 70 | 42 | 84 | 41.1350 | 31.9702 | 0.02401 | 0.06713 | 0.02222 |
| 100 | 44 | 88 | 54.7184 | 42.9403 | 0.02365 | 0.06421 | 0.02163 |
| 150 | 56 | 112 | 75.6844 | 59.9278 | 0.02345 | 0.06424 | 0.02126 |
| 200 | 58 | 116 | 95.2703 | 75.8191 | 0.02335 | 0.06255 | 0.02068 |
| 300 | 62 | 124 | 131.7742 | 105.2540 | 0.02244 | 0.05829 | 0.01623 |

The largest binary64-budgeted numerical shape enclosure is `0.11056`, below
the fixed reviewer gate `0.2`. The direct validation is smaller than its
reported enclosure at every endpoint and never selects the trial. This is not
a directed-rounding certificate for LAPACK eigenvalues or singular values;
the strict result is the conditional inequality for the exact finite matrix.

Across the endpoint window, the numerical effective powers are

```text
alpha_var                 ~ l_p^( 0.81550),
relative_shape_bound      ~ l_p^(-0.18817),
direct_validation_error   ~ l_p^(-0.22649).
```

These are labeled numerical endpoint evidence only. The first is consistent
with the no-fit `4/5` localization exponent, but none of these fitted powers is
used as a theorem hypothesis or claimed as a proved asymptotic rate.

## What is now closed

For every authoritative finite-persistence endpoint and its stated finite
modal cutoff:

1. the harmonic width is chosen variationally from the actual generator;
2. the dominant-state angle is bounded by the true top-two even-sector gap;
3. the angle propagates through every exact density mode through `2L`;
4. the omitted heat-kernel tail is directedly certified;
5. the resulting budgeted numerical enclosure passes direct validation.

This converts the dominant WLC shape from a visual Gaussian analogy into a
quantitative, reviewable finite-modal statement.

## What remains open

The complete annealed ODF still requires simultaneous control of

```text
||f_annealed-f_dominant||.
```

The exact finite-modal population decomposition is known, but its all-mode
remainder does not yet vanish along the growing cutoff used by the rigid
continuation. Consequently this record does not establish:

- convergence of the complete annealed ODF to the heat kernel;
- a uniform `l_p -> infinity` theorem;
- nonlinear binodal stability under arbitrary perturbations;
- Chapter 6 arbitrary three-dimensional orientation;
- a unified salt, solvent, or material-specific free energy.

The next analytic target is therefore not another mechanism or parameter
scan. It is a joint growing-cutoff estimate for the annealed population
remainder, or a proof that such a uniform estimate fails because the rigid
limit is genuinely noncommuting.

## Reproduction

```bash
PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 \
  python scripts/check_chapter5_wlc_dominant_shape.py --mode smoke

PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 \
  python scripts/check_chapter5_wlc_dominant_shape.py --mode full
```

Smoke mode explicitly prints `full_continuation=SKIPPED/NOT RUN`. Only the
full mode produces endpoint evidence.

## Independent review

An independent read-only review checked the heat-kernel factor of two,
Rayleigh bounds, top-two even-sector gap, `2L` product support, tangent-map
coefficients, numerical budgets, Decimal tail conversion, checker provenance,
and claim boundary.

The first pass found no Critical issues and three Important issues:

1. the Decimal square-root postcheck could conceal a low root because its
   verification product used upward rounding;
2. the checker did not independently require the closed refinement status;
3. the record used certificate language too broadly for LAPACK eigenvalue and
   singular-value computations.

All three were fixed. The Decimal root now has a 130-digit downward-rounded
square postcondition and fails closed if one `next_plus` step is insufficient.
The checker gates the exact closed source status. The theorem language now
separates the exact conditional finite-matrix inequalities, binary64-budgeted
endpoint evidence, and the directed Decimal heat-tail certificate. A second
read-only review approved all three fixes with no remaining Critical or
Important finding.
