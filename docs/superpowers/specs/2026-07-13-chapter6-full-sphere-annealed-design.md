# Chapter 6 Full-Sphere Annealed Spherocylinder Design

## Objective

Join the Chapter 5 annealed equilibrium-polymerization constraint to the
Chapter 6 full-`S^2` spherocylinder functional without a chain-length cutoff.
The result must solve one homogeneous phase in the variables actually varied
by the thesis: the orientation-resolved populations of every integer aggregate
length, subject only to total chromonic molecular density.

This is the rigid-aggregate analytic bridge. It does not yet replace the rigid
single-aggregate orientation law by a three-dimensional WLC propagator.

## Alternatives

1. Retain `Lmax` and pass every length species to the fixed-composition Chapter
   6 evaluator. This is rejected as the main route because it cannot prove tail
   normalizability or distinguish a physical binodal from a cutoff endpoint.
2. Build a full spherical-harmonic WLC transfer operator immediately. This is
   the final semiflexible extension, but it couples two new limits at once:
   internal bending modes and arbitrary laboratory-frame orientation.
3. Sum all rigid aggregate lengths pointwise on `S^2`. This is selected. The
   length sum is analytic, the remaining angular cutoff is independently
   refinable, and the resulting stationary equations are the exact rigid limit
   that a later full-sphere WLC propagator must reproduce.

## Orientation-Resolved Annealed Functional

Use the normalized measure `dmu_0=dOmega/(4 pi)`. Let `psi_n(u)` be the number
density of aggregates of integer length `n>=1` at orientation `u`, with
`psi_n(u)=psi_n(-u)`. Define

```text
N(u)=sum_n psi_n(u),        N=int N(u)dmu_0,
M(u)=sum_n n psi_n(u),      M=int M(u)dmu_0.
```

`M` is the only conserved chromonic density. For spherocylinder diameter `D`,
stacking free energy `J`, and Maier-Saupe strength `U`, use

```text
beta f = sum_n int psi_n[log psi_n-1+beta J]dmu_0
       + pi D^2 N M + (2 pi D^3/3)N^2
       + D int int M(u)M(v)|u x v|dmu_0 dmu_0'
       - U/2 int int M(u)M(v)P2(u.v)dmu_0 dmu_0'.       (1)
```

The hard-particle terms are exactly the finite-spherocylinder second virial
functional already checked in `chapter6_spherical_entropy.py`, now rewritten
in aggregate and molecular orientation densities. The Maier-Saupe term remains
a phenomenological quadratic mean field.

## Exact Infinite-Length Population

Vary equation (1) at fixed `M`, with multiplier `lambda`. The Euler equation is

```text
log psi_n(u)+beta J+c_0
 +n[lambda+c_1+2D K[M](u)-U P[M](u)]=0,             (2)

c_0=pi D^2 M+(4 pi D^3/3)N,
c_1=pi D^2 N.
```

Therefore every length is summed exactly through

```text
psi_n(u)=a r(u)^n,
log a=-beta J-c_0,
log r(u)=-lambda-c_1-2D K[M](u)+U P[M](u).         (3)
```

For every sphere node,

```text
N(u)=a r/(1-r),
M(u)=a r/(1-r)^2,
K_2(u)=a r(1+r)/(1-r)^3.                           (4)
```

Normalizability is the pointwise condition

```text
max_u log r(u) < 0.                                (5)
```

Equation (5) is evaluated exactly on the discrete sphere nodes. Establishing
it over continuous `S^2` additionally requires angular refinement or a bound
between nodes.

No `Lmax`, dominant-eigenvalue ansatz, or fitted tail penalty enters (3)-(5).
In floating-point evaluation, all three geometric moments must additionally be
finite. A mathematically negative but machine-unrepresentable tail gap is
reported as a numerical boundary failure, not as a usable physical state.

## Fixed-Density Stationary Residual

At prescribed `M`, take `log r(u)` as the apolar unknown. Compute

```text
I_1=int r/(1-r)^2 dmu_0,
a=M/I_1,
N=a int r/(1-r)dmu_0.
```

The amplitude residual is

```text
R_a=log a+beta J+pi D^2 M+(4 pi D^3/3)N.           (6)
```

The local multiplier reconstructed from equation (3) is

```text
lambda(u)=-log r(u)-pi D^2 N-2D K[M](u)+U P[M](u).
```

Subtract its `M(u)`-weighted gauge to obtain the full-sphere field residual.
A stationary root requires equation (6), the field residual, total mass, and
apolarity to close simultaneously.

A backtracked log-ratio iteration computes the interaction shape

```text
s(u)=-2D K[M](u)+U P[M](u)
```

and solves one scalar additive shift `c` in `log r=c+s` so equation (6) holds.
Every accepted step must keep (5) strict and not increase equation (1).

## Thermodynamic Ledger

The exact ideal-plus-stacking contribution is evaluated without enumerating
lengths:

```text
beta f_id+stack
 = int {N(u)[log a-1+beta J]+M(u)log r(u)}dmu_0.   (7)
```

At a stationary root,

```text
beta mu_m=-lambda,
beta Pi=N+f_hard+f_MS=-lambda M-beta f.            (8)
```

The two pressure expressions must agree numerically. Equality of `lambda` in
two phases gives equality of the monomer chemical potential and, by reaction
equilibrium, equality of every aggregate chemical potential.

## Isotropic Reference

For constant `r`, equations (3)-(6) reduce to

```text
N=M(1-r),
a=M(1-r)^2/r,
0=log a+beta J+pi D^2 M+(4 pi D^3/3)N.             (9)
```

Equation (9) has one root in `0<r<1`. The isotropic angular field is
`K[M]=pi M/4` in the continuum and `P[M]=0`. This supplies an independent
reference for mass, multiplier, pressure, and angular-cutoff errors.

## Coexistence and Stability

For stationary isotropic and ordered roots at densities `(M_I,M_N)`, define

```text
R_mu=mu_m,I-mu_m,N,
R_Pi=Pi_I-Pi_N.                                    (10)
```

An outer two-density root may be called a coexistence candidate only when
both tails satisfy (5), both phase residuals close, `M_N>M_I`, and the ordered
root has nonzero tensor order. It is not automatically an equilibrium binodal.
Both states must use the same `beta`, `J`, `D`, `U`, and sphere quadrature; the
isotropic input must have constant `log r`, not merely a vanishing second-rank
tensor. Any supplied competing-root ledger must contain the nematic root being
classified.

At every density, solve from isotropic and at least three rotated/biaxial
Watson seeds. Retain distinct stationary roots and compare their free energies.
The lowest sampled root is a competing-root result, not a proof of the global
minimum. A finite perturbation curvature gate must reject an isotropic
stationary point when a tested apolar perturbation lowers the free energy.

## Interfaces

Create `src/chromonic/chapter6_spherical_annealed.py` with:

```text
evaluate_chapter6_spherical_annealed_state(...)
evaluate_chapter6_spherical_annealed_isotropic_state(...)
solve_chapter6_spherical_annealed_phase(...)
classify_chapter6_spherical_annealed_competing_roots(...)
evaluate_chapter6_spherical_annealed_coexistence_residual(...)
scan_chapter6_spherical_annealed_coexistence_bracket(...)
```

The module reuses only public full-sphere quadrature, Onsager action, tensor,
and fixed-length free-energy interfaces. It does not modify the dirty Chapter
5 residual files or the untracked axisymmetric Chapter 6 draft.

## Verification Gates

1. Pointwise geometric moments agree with explicit sums through a long cutoff.
2. Reconstructed finite length classes agree term by term with
   `evaluate_chapter6_spherical_free_energy` as the omitted tail vanishes.
3. The isotropic state satisfies equation (9), has `P2=0`, and converges to
   `pi/4` under angular refinement.
4. At every stationary root, amplitude, field, mass, apolarity, and the two
   pressure expressions close.
5. Rotating a nonaxisymmetric stationary state leaves all scalar thermodynamic
   terms invariant within cutoff error.
6. Strong fields remain finite in log-ratio variables and preserve (5).
7. A deliberately unstable isotropic stationary root is not classified as the
   preferred competing root.
8. The fixed-length Chapter 6 and exact-infinite axisymmetric Chapter 5 suites
   remain unchanged.
9. Coexistence candidates close (10), retain ordered character, and report all
   sampled competing roots and tail gaps.
10. Angular refinement is reported separately from the exact length sum.

## Claim Boundary

Passing the single-phase gates closes the homogeneous full-`S^2`, rigid-
spherocylinder, annealed infinite-length stationary equations at hard-particle
second-virial level. Passing the outer gates produces a tested coexistence
candidate among sampled homogeneous roots.

This does not prove a global free-energy minimum, the continuum angular limit,
a three-dimensional WLC internal-bending theory, dense FMT closure, or
salt/solvent/counterion/crowding mechanisms.

## Execution Outcome

The exact-infinite residual was closed, but the sampled pure-hard rigid states
did not provide the pressure sign change needed to justify an outer root solve.
At nematic molecular densities `(0.85, 0.75, 0.68, 0.65)`, the equal-monomer-
chemical-potential pressure residual remained positive for sphere cutoffs
`(10,30)`, `(12,36)`, and `(14,42)`. The implementation therefore reports
`pressure_bracket_not_found_on_stationary_samples`; it does not manufacture a
coexistence candidate outside a demonstrated bracket.

This is a bounded negative result over warm-start stationary samples, not proof
that the samples form one continuous branch. It does not exclude a disconnected
ordered branch, an unresolved saddle continuation, a jump between stationary
roots, or a binodal restored by internal WLC flexibility. The next theory step
is the full-sphere WLC transfer operator, which must reduce to the present rigid
geometric population law as persistence length tends to infinity.
