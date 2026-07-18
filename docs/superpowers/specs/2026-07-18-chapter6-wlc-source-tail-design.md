# Chapter 6 WLC projected-source tail design

## Objective

Replace the vague statement "the stationary source still needs a continuum
enclosure" by two explicit analytic results and one fail-closed numerical
budget:

1. an unconditional harmonic-tail theorem for every exact axisymmetric
   stationary source;
2. a conditional block/Temple enclosure of the WLC transfer generator around
   a supplied finite projected field;
3. a production diagnostic that measures the remaining low-mode source error,
   Jacobian inverse scale, and source-specific marginal-cap threshold without
   promoting any finite quantity to a continuum certificate.

This package must identify the scalar radius within which the exact low-mode
projection has to lie for the generator gap and aggregate-length
normalizability to survive.  It does not claim that this radius has already
been certified.

## Alternatives

### A. Positivity-only field tail

Use positivity and normalization of the segment ODF to bound all omitted
field coefficients.  This is unconditional and selected as the source-tail
theorem.  By itself it does not enclose the unknown low projection.

### B. Full radii-polynomial source proof

Enclose the low Newton map, the infinite transfer operator, the activity
multiplier, and all derivative Lipschitz constants in one step.  This is the
eventual closure route, but the current repository does not yet contain a
validated transfer-Galerkin defect or a certified source-specific `p_2` cap.
Attempting the full proof now would hide those missing constants.

### C. Projected source plus conditional spectral enclosure

Prove the exact source tail, then isolate the transfer generator around a
finite projected field with an explicit low-projection uncertainty radius.
This route is selected because it makes the remaining radii-polynomial input
quantitative and independently testable.

## Exact stationary-field tail

Use the normalized axisymmetric basis

```text
Y_l(mu) = sqrt(2l+1) P_l(mu),
integral_0^1 Y_l Y_j dmu = delta_lj.                 (1)
```

For a positive normalized segment ODF `p`,

```text
p_l = integral_0^1 Y_l(mu) p(mu) dmu,
|p_l| <= ||Y_l||_infinity = sqrt(2l+1).              (2)
```

Above degree two, the stationary unified field equation is exactly

```text
h_l = 2 d M kappa_l p_l,  l=4,6,8,...,              (3)
```

because the Maier-Saupe projector is supported only at `l=2`.  Therefore, for
an even cutoff `L>=2`,

```text
||Q_L h||_infinity
 <= 2 d M sum_(l even>L) |kappa_l| (2l+1),           (4)

||Q_L h||_2
 <= 2 d M [sum_(l even>L) kappa_l^2 (2l+1)]^(1/2).  (5)
```

The established Onsager envelope is

```text
|kappa_l| <= l^-3.                                   (6)
```

Evaluate exact closed-form eigenvalues through an even terminal degree
`T=2N`.  The omitted even tails satisfy

```text
sum_(l even>T) (2l+1)/l^3
 <= 1/(2N) + 1/(16N^2),                              (7)

sum_(l even>T) (2l+1)/l^6
 <= 1/(64N^4) + 1/(320N^5).                          (8)
```

Equations (4)-(8) give finite, explicit `L^infinity` and `L^2` source-tail
bounds for every finite `M` and `d`, independent of a numerical source.

## Projected transfer generator

For a supplied finite axisymmetric field

```text
h_L = sum_(2<=l<=L, l even) h_l Y_l,                 (9)
```

let

```text
A_L = Delta/(2 l_p) - h_L                            (10)
```

act on the full even axisymmetric space.  Split it into degrees at most `L`
and degrees above `L`:

```text
A_L = [[A_PP, B*], [B, A_QQ]].                       (11)
```

Multiplication by `h_L` maps `P_L` only through degree `2L`, so `B` is
computed exactly from a degree-`2L` Gaunt basis.  The high block obeys

```text
A_QQ <= alpha_L I,
alpha_L = -(L+2)(L+3)/(2 l_p) + ||h_L||_infinity.   (12)
```

Use the coefficient bound

```text
||h_L||_infinity
 <= sum_(2<=l<=L) |h_l| sqrt(2l+1).                  (13)
```

Let `lambda_1>lambda_2` be the two largest eigenvalues of `A_PP`,
`b=||B||`, and `phi_1` its top eigenvector.  Weyl's inequality gives an upper
bound on the nonprincipal spectrum of the infinite projected-field operator:

```text
beta_L = max(lambda_2, alpha_L) + b.                 (14)
```

If `g_L=lambda_1-beta_L>0`, the top Ritz residual is

```text
r_L = ||B phi_1||,                                   (15)
```

and the top eigenvalue lies in the Temple interval

```text
lambda_1
 <= gamma_1(A_L)
 <= lambda_1 + r_L^2/g_L.                            (16)
```

## Conditional exact-source tube

Let `eta_L` be a certified `L^infinity` error between the exact low projection
`P_L h` and the supplied numerical field `h_L`.  The exact field differs from
`h_L` by multiplication-operator norm at most

```text
delta_L = eta_L + epsilon_L,
epsilon_L = ||Q_L h||_infinity.                      (17)
```

Weyl perturbation then gives the conditional exact-generator gap

```text
gap_exact >= g_L - 2 delta_L.                        (18)
```

Thus the largest admissible low-mode error preserving isolation is

```text
eta_gap = max(0, g_L/2 - epsilon_L).                  (19)
```

For a supplied activity multiplier `lambda_eff`, normalizability of the
length sum is preserved whenever

```text
lambda_1 + r_L^2/g_L + delta_L - lambda_eff < 0.     (20)
```

The admissible low-field error for (20) is

```text
eta_tail
 = max(0, lambda_eff-lambda_1-r_L^2/g_L-epsilon_L).  (21)
```

Equations (18)-(21) are conditional theorems.  Production evaluation sets
`eta_L=0` only to measure the available radius.  It must keep
`low_projection_certified=False`, `multiplier_certified=False`, and
`continuum_source_enclosed=False`.

## Finite source-lift and Newton budget

At fixed molecular density, evaluate the finite ordered root in successively
larger axisymmetric bases by padding the field with zeros while retaining the
same multiplier.  For each lift report:

- low field residual norm;
- new high field residual norm;
- molecular-mass residual;
- complete residual norm.

Also evaluate the centered finite Jacobian of the base field-plus-multiplier
system and report

```text
||J_L^-1||_2,
||J_L||_2 ||J_L^-1||_2,
||J_L^-1||_2 ||R_lift||_2.                           (22)
```

Equation (22) is a Newton correction indicator, not a certified radius,
because the transfer-Galerkin defect and Jacobian Lipschitz constant are not
yet enclosed.

Reconstruct the finite second-length-moment marginal in the axisymmetric
basis.  Its finite-polynomial global cap is

```text
P_2^(L),poly
 <= sum_(l<=L) |q_l| sqrt(2l+1).                     (23)
```

Use it only for the observed high-sector contraction diagnostic

```text
c_L^obs
 = 2 d M_2 P_2^(L),poly |kappa_(L+2)|.              (24)
```

The rigorous contraction theorem has the same formula but requires a
continuum-certified `P_2`.  Evaluate it separately with the universal Harnack
cap; never substitute the finite polynomial cap into a continuum flag.

## Production schedule

Start from the authoritative `L=12` ordered source and refine the fixed-density
axisymmetric source through

```text
L = 12, 16, 20.
```

For every row use lift degrees

```text
L+4, L+8, L+16.
```

Report the exact source-tail bounds, projected-generator gap, Temple
correction, admissible `eta_gap` and `eta_tail`, Jacobian inverse norm, lift
defect, finite-polynomial marginal cap, observed contraction, and universal
Harnack contraction.

Exploratory values at `L=12` are

```text
epsilon_L approximately 0.285,
g_L approximately 0.641,
eta_gap approximately 0.035,
Temple correction approximately 1.2e-5,
lift residual at L+16 approximately 1.60e-5,
||J_L^-1|| approximately 5.01,
c_L^obs approximately 0.15,
c_L^Harnack approximately 3.5e11.
```

The package should therefore prove source-tail regularity and a positive
conditional generator tube while leaving the exact low projection and sharp
`P_2` enclosure open.

## Software interfaces

Create `src/chromonic/chapter6_wlc_source_tail.py` with:

- `Chapter6AxisymmetricSourceTailBound` and
  `chapter6_axisymmetric_source_tail_bound(...)` for (4)-(8);
- `Chapter6ProjectedGeneratorIsolation` and
  `evaluate_chapter6_projected_generator_isolation(...)` for (9)-(21);
- `Chapter6AxisymmetricSecondMomentMarginal` and finite reconstruction of
  (23);
- `Chapter6WLCSourceLiftDiagnostic` and
  `evaluate_chapter6_wlc_source_lift_diagnostic(...)` for (22)-(24).

Create `scripts/check_chapter6_wlc_source_tail.py` with smoke `L=12` and full
`L=12,16,20` schedules.  It must fail closed on formula mismatches, malformed
roots, missing refinement rows, nonfinite values, lost ordered branches, or
any promoted continuum-source flag.

Create `tests/test_chapter6_wlc_source_tail.py` with independent direct sums,
synthetic zero-field generator checks, finite marginal reconstruction,
source-lift/Jacobian identities, production schedule gates, and injected
claim-boundary failures.

## Claim boundary

The package may claim:

1. every finite-density exact axisymmetric stationary source has explicit
   `L^2` and `L^infinity` field tails;
2. a supplied projected source has a rigorously enclosed infinite transfer
   generator and explicit admissible low-mode error radii;
3. the production source has a positive conditional spectral tube by `L=12`;
4. finite diagnostics show a small lift defect and contractive observed high
   sector by `L=12`.

It must not claim:

- that the exact low projection lies inside the admissible radius;
- a certified source-specific `P_2` cap;
- a validated Newton-Kantorovich radius;
- continuum source enclosure, normalizability of the unknown exact source, or
  continuum coercivity;
- completion of Chapter 6.
