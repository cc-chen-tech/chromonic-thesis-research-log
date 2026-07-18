# Chapter 6 WLC Harnack marginal-cap design

## Objective

Close one analytic part of the Chapter 6 continuum source gap: prove that the
second-length-moment angular marginal of every normalizable annealed WLC
source has a finite `L^infinity` cap whenever the persistence length is finite.
The result must be independent of a finite harmonic reconstruction, expose the
rigid-limit singularity, and report honestly whether the resulting universal
constant is sharp enough for the existing continuum-coercivity tail test.

This package does not enclose the stationary source or the low physical and
Goldstone-quotient blocks.  It supplies a source-independent marginal cap and
therefore removes pointwise positivity of a finite Galerkin reconstruction as
a logical prerequisite for proving finite-flexibility regularization.

## Alternatives

### A. Assume radial monotonicity on `RP^2`

The apolar free heat kernel is the antipodal symmetrization of the spherical
heat kernel.  Radial monotonicity is known on spheres, and sharp global bounds
are known on compact rank-one symmetric spaces.  However, monotonicity of the
symmetrized kernel on the projective interval does not follow immediately from
spherical monotonicity.  This package therefore does not assume that the
maximum is parallel or that the minimum is orthogonal.

### B. Enclose the full projective interval

Evaluate a finite even-Legendre heat-kernel sum on a uniform cover of
`x=|u.v| in [0,1]`.  Markov's sharp Legendre derivative bound controls the
distance between grid points, and an analytic decreasing-series estimate
controls the omitted spectral tail.  This route is selected because it proves
global lower and upper bounds without an unproved extremum location.

### C. Enclose the stationary source directly

A Newton-Kantorovich or radii-polynomial enclosure could give a much sharper
source-specific cap.  It remains the route needed for continuum coercivity,
but it depends on source residual and inverse-Jacobian bounds not supplied by
the current finite solve.  The present package records this as the next gap.

## Apolar free heat kernel

Use normalized orientation measure.  On the even subspace of `S^2`, equivalent
to `RP^2`, the free WLC heat kernel is

```text
H_t^+(x)
 = sum_(l even >= 0) (2l+1)
   exp[-a l(l+1)] P_l(x),
a = t/(2 l_p),
x in [0,1].                                           (1)
```

Let `N` be even and define the finite sum `S_N`.  Since

```text
|P_l(x)| <= 1,
max_[-1,1] |P_l'(x)| = l(l+1)/2,                     (2)
```

the finite-sum derivative satisfies

```text
D_N = sum_(l even <= N) (2l+1) exp[-a l(l+1)] l(l+1)/2.
                                                               (3)
```

For a uniform grid with spacing `Delta x`, every point lies within
`Delta x/2` of a sample.  If

```text
a (2N+1)^2 >= 2,                                     (4)
```

then `(2x+1) exp[-a x(x+1)]` is decreasing for `x>=N`, and the
omitted even tail is bounded by the larger all-degree tail

```text
T_N
 <= sum_(l>N) (2l+1) exp[-a l(l+1)]
 <= integral_N^infinity (2x+1) exp[-a x(x+1)] dx
 = exp[-a N(N+1)]/a.                                 (5)
```

Consequently, with an explicit binary64 evaluation allowance `E_N`,

```text
H_min >= min_grid S_N - D_N Delta x/2 - T_N - E_N,
H_max <= max_grid S_N + D_N Delta x/2 + T_N + E_N.   (6)
```

The enclosure closes only when the lower bound is strictly positive.  Its
ratio

```text
R_H(t) = H_max/H_min                                  (7)
```

is then a global projective heat-kernel ratio bound.

## Semigroup Harnack bound

Let

```text
G_h = Delta/(2 l_p) - h(u),
f_s = exp(s G_h) 1,
B >= osc(h).                                          (8)
```

Feynman-Kac comparison gives

```text
exp(-t h_max) H_t^+ <= K_t^h <= exp(-t h_min) H_t^+.
                                                               (9)
```

Fix any mixing time `t0>0`.  For `0<=s<t0`, direct comparison with the
constant function gives

```text
max f_s/min f_s <= exp(t0 B).                         (10)
```

For `s>=t0`, split off the final interval of length `t0` and use (9):

```text
max f_s/min f_s <= exp(t0 B) R_H(t0) = C(t0).         (11)
```

For a chain of contour length `n`, the normalized segment bridge density is

```text
b_(n,s)(u) = f_s(u) f_(n-s)(u)/Z_n.                  (12)
```

Both factors obey (10)-(11), so `max b/min b <= C(t0)^2`.  Since the
normalized mean of `b` is one,

```text
||b_(n,s)||_infinity <= C(t0)^2.                      (13)
```

The second-length-moment marginal `p_2` from the preceding smoothing package
is a convex combination of these bridge densities.  Therefore

```text
P_2 = ||p_2||_infinity
 <= exp(2 t0 B) R_H(t0)^2.                            (14)
```

Every individually closed candidate `t0` proves (14).  Taking the smallest
bound over a finite declared schedule remains rigorous; it is called the best
tested bound, not the continuous optimum.

## Self-consistent field oscillation

At a stationary unified Onsager/Maier-Saupe WLC source, up to an irrelevant
constant,

```text
h = 2 d M K*p - (u M/5) Pi_2 p.                       (15)
```

Here `p` is a normalized segment ODF, `K(u,v)=|u x v| in [0,1]`, and

```text
(1/5) Pi_2 p = integral P_2(u.v) p(v) dv,
P_2 in [-1/2,1].                                     (16)
```

Thus

```text
osc(h) <= B_univ = M [2d + (3/2)u].                  (17)
```

This is independent of the finite harmonic source.  Combining (14) and (17)
proves a finite cap for every finite `l_p` and every normalizable stationary
source in the model class.

## Rigid-limit interpretation

For fixed contour time, rotational diffusion vanishes as `l_p -> infinity`.
The projective heat kernel approaches a delta kernel, so `H_min -> 0`,
`R_H -> infinity`, and the cap in (14) loses control.  The theorem therefore
matches the physical mechanism required by the Chapter 5/6 story:

```text
finite flexibility => finite orientational amplification,
rigid limit         => singular amplification bound.           (18)
```

This theorem proves regularization, not a sharp scaling law for the exact
source-specific cap.

## Production interpretation

Use `M` from each authoritative `L=4,8,12` nematic source and the fixed model
parameters

```text
d=0.7, u=0.4, l_p=10.
```

Evaluate a declared mixing-time schedule with a global projective interval
enclosure.  Report:

- `B_univ` and the best tested `t0`;
- heat-kernel lower and upper bounds and ratio;
- the Harnack marginal cap and its ratio to the finite observed cap;
- the resulting ordered interaction-tail bound and ratio to the finite
  physical margin;
- the rigid-limit trend at fixed `M,d,u` for increasing `l_p`;
- source, low-block, quotient, and continuum-coercivity flags.

Exploratory evaluation at the `L=12` production density gives

```text
B_univ approximately 5.49197,
best tested t0 approximately 1.5,
P_2 Harnack cap approximately 3.2e13.
```

The finite reconstructed cap is approximately `14.95`, so the universal
bound is expected to prove finiteness but not submargin coercivity.

## Software interfaces

Create `src/chromonic/chapter6_wlc_harnack_cap.py` with:

- `Chapter6ApolarHeatKernelEnclosure` and
  `chapter6_apolar_heat_kernel_enclosure(...)` for equations (1)-(7);
- `Chapter6SelfConsistentFieldOscillationBound` and
  `chapter6_self_consistent_field_oscillation_bound(...)` for (17);
- `Chapter6WLCHarnackMarginalCap` and
  `chapter6_wlc_harnack_marginal_cap(...)` for (14);
- `Chapter6WLCHarnackSchedule` and
  `evaluate_chapter6_wlc_harnack_schedule(...)` for a finite candidate list.

Create `scripts/check_chapter6_wlc_harnack_cap.py` with smoke `L=4` and full
`L=4,8,12` schedules.  It must fail closed on invalid heat-kernel enclosures,
formula inconsistencies, missing rows, nonfinite values, or any promotion to
continuum coercivity.  A large but finite cap is a reported theorem result,
not a checker failure.

Create `tests/test_chapter6_wlc_harnack_cap.py` with independent direct-series
checks, global dense-grid containment, field-oscillation formula tests,
Harnack identities, schedule selection, rigid-trend tests, and injected
checker-gate failures.

## Claim boundary

The package may claim:

1. finite persistence length gives a source-independent finite cap on the
   exact positive second-moment WLC marginal;
2. the cap follows from WLC diffusion and self-consistent interaction ranges,
   not from finite modal positivity;
3. the cap becomes singular as the rigid limit is approached;
4. at production parameters the universal cap is too loose to close
   continuum coercivity.

It must not claim:

- a continuum enclosure of the stationary ordered source;
- a sharp value of `||p_2||_infinity`;
- low-block or Goldstone-quotient enclosure;
- continuum coercivity or full arbitrary-orientation phase stability;
- a complete Chapter 6 or unified-free-energy solution.
