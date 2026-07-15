# Chapter 6 Susceptibility-Normalized Full-Sphere Stability Design

## Objective

Determine whether the decreasing raw field-coordinate curvature at the
axisymmetric annealed-WLC binodal represents a physical loss of full-sphere
stability or only the compact high-harmonic response of a semiflexible chain.

The existing degree-4/8/12 certificate remains authoritative for finite-modal
local stability. This extension must supply the correct response-weighted
curvature, identify the terminal `|m|=L` mode, and extend that mode beyond the
range where a complete dense Hessian is economical.

## Observation that fixes the question

At degrees 4, 8, and 12, the softest non-Goldstone raw curvature is the
one-dimensional terminal block `|m|=L`:

```text
H_h(L)=0.1958625, 0.0270868, 0.0131614.
```

The same directional calculations give the segment response

```text
A(L)=dm_L,L/dh_L,L=-0.0869183, -0.00993216, -0.00479300.
```

Therefore the susceptibility-normalized curvatures are

```text
kappa_S(L)=H_h(L)/[-A(L)]=2.2534, 2.7273, 2.7460,
```

while the nematic molecular densities are `2.2610, 2.7274, 2.7460`. The raw
gap closes because `-A(L)` closes, not because the response-normalized
curvature approaches zero.

## Alternatives

### A. Extend the complete raw Hessian to degrees 16 and 20

This is simple conceptually but expensive and answers the wrong norm question.
The number of field coordinates grows quadratically with degree, while the
high-degree WLC response shrinks approximately as `L^-2`. A vanishing minimum
raw eigenvalue is then expected even for a stable entropy operator.

### B. Susceptibility-normalized generalized curvature

This is selected. Let

```text
A=dm/dh,
S=-sym(A),
H=H_red.
```

At fixed molecular density, `S` is the WLC orientational susceptibility in the
field convention used by the repository. On a finite basis it must be
symmetric positive definite after activity elimination. The dimensionless
stability operator is the generalized problem

```text
H v = kappa S v.                                  (1)
```

Equivalently, with `y=S^(1/2)v`,

```text
K=S^(-1/2) H S^(-1/2).                            (2)
```

This norm removes the artificial shrinkage caused by a small `dm/dh` while
preserving the sign of every physical curvature.

### C. Direct infinite-dimensional coercivity proof

This remains the final analytic target. It requires an operator-domain and
weighted-norm theorem. The finite-modal generalized certificate and terminal
asymptotics developed here provide the correct norm and numerical hypothesis
for that proof.

## Goldstone quotient in the susceptibility metric

Let the two known field-space rotation tangents be the columns of `T`. Under
the whitening map their representatives are

```text
Y_T=S^(1/2)T.
```

The physical generalized curvature is the minimum eigenvalue of equation (2)
on the Euclidean complement of `span(Y_T)`. This is equivalent to choosing the
`S`-orthogonal complement of the rotation orbit in field coordinates. It
avoids both eigenvalue-order Goldstone removal and coordinate-dependent
Euclidean projection.

The existing raw tangent residual and near-zero-subspace overlap remain
required. The new certificate additionally verifies susceptibility symmetry,
positive definiteness, whitening reconstruction, and generalized Goldstone
residuals.

## High-order terminal sector

For `|m|=L`, the apolar real-harmonic block has one coordinate. A centered
directional calculation after activity elimination gives

```text
a_L = d m_L,L / d h_L,L < 0,
b_L = d R_L,L / d h_L,L,
H_L = -M_N a_L b_L,
kappa_L = H_L/(-a_L) = M_N b_L.                  (3)
```

At high degree, the WLC bending generator suppresses `|a_L|`, the
Maier-Saupe kernel is absent outside degree 2, and the Onsager correction to
the residual derivative decays. The testable terminal law is

```text
-a_L = O(L^-2),
H_L  = O(L^-2),
b_L  -> 1,
kappa_L/M_N -> 1.                                (4)
```

Equation (4) explains why a raw field-Hessian gap cannot stay uniformly
positive even when the physical response-normalized operator is stable.

## Interfaces

Extend `src/chromonic/chapter6_spherical_wlc.py` with:

```text
Chapter6SphericalWLCGeneralizedStability
evaluate_chapter6_spherical_wlc_generalized_stability(
    stability: Chapter6SphericalWLCAxisymmetricStability,
    susceptibility_tolerance: float,
)

Chapter6SphericalWLCTerminalCurvature
evaluate_chapter6_spherical_wlc_terminal_curvature(
    residual: Chapter6SphericalWLCPhaseResidual,
    perturbation_size: float,
)
```

The generalized evaluator consumes the already computed reduced Hessian and
analytic rotation tangents. The terminal evaluator performs only the two
activity-eliminated directional perturbations for each signed terminal order.

Create a dedicated checker and tests:

```text
scripts/check_chapter6_spherical_wlc_generalized_stability.py
tests/test_chapter6_spherical_wlc_generalized_stability.py
research_log/2026-07-15-chapter6-wlc-generalized-stability.md
```

## Refinement schedule

1. Reuse complete Hessians at `L=4,8,12` and compute the full generalized
   physical spectrum.
2. Track the terminal `m=+/-L` directional response at `L=4,8,12` and require
   agreement with the corresponding complete-Hessian entries.
3. Continue the axisymmetric exact-length binodal to `L=16,20`, padding the
   previous converged axial field with zeros.
4. At `L=16,20`, evaluate only the two signed terminal directions at steps
   `2e-4` and `1e-4`.
5. Require all phase, pressure, tail, symmetry, sign, and step-refinement gates
   to close before interpreting the scaling.

The full-sphere quadratures are `(40,128)` at degree 16 and `(48,160)` at
degree 20. These preserve the existing eight-azimuth-points-per-degree
schedule and increase polar resolution beyond twice the harmonic cutoff.

## Verification gates

1. `S=-sym(dm/dh)` is positive definite at degrees 4, 8, and 12.
2. The antisymmetric response defect is below a recorded finite-difference
   tolerance and contracts under step refinement.
3. Whitening reconstructs both `S` and the generalized eigenproblem within a
   binary64 budget.
4. The two analytic rotation tangents are removed in the susceptibility metric
   and no adversarial negative physical mode can be discarded.
5. Every non-Goldstone generalized curvature is positive at degrees 4, 8, and
   12.
6. Complete-Hessian and directional terminal values agree at degrees 4, 8,
   and 12.
7. At every terminal endpoint, `a_L<0`, `H_L>0`, and the `+/-L` pair agrees.
8. The step-refined terminal `kappa_L/M_N` remains positive and approaches one;
   the raw `L^2 H_L` and response `-L^2 a_L` remain bounded away from zero and
   infinity over the high-degree window.
9. The exact annealed tails remain normalizable and the nematic tail advantage
   remains positive through degree 20.
10. Existing Chapter 5 paper and Chapter 6 raw-stability suites remain green.

## Failure semantics

The checker must fail closed if the susceptibility loses positive
definiteness, the generalized physical curvature is nonpositive, a terminal
pair disagrees, a directional value fails to reproduce the complete Hessian,
or the higher-degree binodal does not converge. It must not convert a failed
degree-16/20 solve into a lower-degree success claim.

## Claim boundary

Passing this design establishes:

- a finite-modal susceptibility-normalized local-stability certificate through
  degree 12;
- a high-degree terminal-mode mechanism showing that the observed raw gap
  closure is caused by compact WLC response rather than a terminal physical
  instability through degree 20;
- a concrete weighted norm for the later continuum operator theorem.

It does not establish:

- a uniform coercivity theorem for every full-sphere mode as `L->infinity`;
- global absence of disconnected biaxial or spatially modulated phases;
- a finite-diameter or solvent-coupled binodal;
- material-specific chromonic predictions.
