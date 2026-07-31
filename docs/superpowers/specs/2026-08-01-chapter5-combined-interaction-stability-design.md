# Chapter 5 Combined Onsager--Maier--Saupe Stability Design

## Objective

Determine how the stable homogeneous phase changes when the exact-length
annealed-WLC model contains both the Onsager excluded-volume orientation term
and the Maier--Saupe rank-two attraction.  The calculation must include the
pure-Onsager and pure-Maier--Saupe axes as controls and must separate:

- stationarity;
- fixed-mass angular local stability;
- mechanical stability along a phase branch;
- free-energy preference among explicitly sampled stationary roots;
- isotropic--nematic coexistence.

This is a stability analysis of the existing unified free energy.  It does not
add a third physical interaction and does not alter the Chapter 3/4 isotropic
stacking model.

## Existing authoritative model

Use the exact-in-aggregate-length full-sphere implementation in
`src/chromonic/chapter6_spherical_wlc.py`.  Its homogeneous Helmholtz density is

```text
F = F_ideal+stacking + F_orientation-independent hard
  + F_Onsager + F_Maier-Saupe,                         (1)
```

with nonconstant field residual

```text
R_h = h - 2 d rho K_Onsager m + (U rho/5) P_2 m.      (2)
```

The implemented mean-field contribution is

```text
F_Maier-Saupe = -(U rho^2/10) ||P_2 m||^2.            (3)
```

Here `d=geometry.angular_excluded_scale` and
`U=maier_saupe_strength`.  Onsager exclusion is an entropic interaction, not a
second attractive pair force.  The two controls must remain independent; no
effective single coupling may replace equation (1).

The comparison line freezes

```text
beta=1, stacking energy J=0.3, persistence length l_p=10,
orientation-independent geometry coefficients b=c=0.
```

This isolates the two orientational mechanisms used in the existing reference
calculation.  The initial raw control box is

```text
d in {0, 0.35, 0.70},
U in {0, 0.20, 0.40},                                  (4)
```

with adaptive continuation in density.  Extra parameter points may be inserted
only to bracket a spinodal, branch fold, or coexistence root; they must be
reported as refinements rather than silently changing the declared grid.

## Mechanism-normalized comparison

Raw `d` and `U` have different meanings, so their numerical values are not a
valid measure of relative importance.  At a fixed isotropic state, let
`kappa_2(d,U;rho)` be the smallest normalized curvature in the retained
degree-two sector after aggregate activity has been eliminated.  Define the
paired-ablation softening diagnostics

```text
A_O  = kappa_2(0,U;rho) - kappa_2(d,U;rho),
A_MS = kappa_2(d,0;rho) - kappa_2(d,U;rho),             (5)
chi  = A_MS/(A_O+A_MS),                                (6)
```

when both softenings are nonnegative and their sum is nonzero.  `chi=0` and
`chi=1` label the pure Onsager and pure Maier--Saupe endpoints.  If a paired
ablation is not a softening, `chi` is undefined and the two signed values in
equation (5) are reported instead of forcing an interpretation.

Equation (6) is an isotropic local-response diagnostic.  It must not be used
to claim that the nonlinear nematic free energy is an additive interpolation
between the two endpoint theories.

## Isotropic stability

For each raw control pair and density sample:

1. construct the isotropic state and close activity, pressure identity, and
   aggregate-tail gates;
2. evaluate the fixed-density reduced Hessian at perturbation steps `2e-4`
   and `1e-4`;
3. group eigenvalues by angular degree and record the lowest even-sector
   curvature;
4. locate a candidate isotropic spinodal only through a sign-changing bracket
   of the degree-two curvature;
5. verify that no retained higher even degree becomes negative earlier.

The spinodal is a local loss of isotropic stability.  It is not identified
with the binodal.

## Ordered-state angular stability

At every continued nematic stationary root, reuse
`evaluate_chapter6_spherical_wlc_axisymmetric_stability`.  Aggregate activity is
re-solved after every field perturbation, so the Hessian is restricted to the
fixed-total-mass constraint.  The certificate must close:

```text
stationarity and pressure identity,
normalizable aggregate tail,
axisymmetry in the selected director frame,
signed-m block separation and +/-m spectral pairing,
two analytic rotational Goldstone modes,
positive minimum curvature on the Goldstone quotient.       (7)
```

Both finite-difference steps must give the same stability sign and curvatures
within the declared numerical drift tolerance.  A negative physical curvature
classifies a saddle even if its free energy is lower than another sampled
stationary root.

## Mechanical stability

For a stationary homogeneous branch `x(rho)`, evaluate pressure at centered
density samples after re-solving all phase variables on the same continued
branch.  Define

```text
K_Pi = d Pi/d rho.                                      (8)
```

The branch is mechanically admissible only when `K_Pi>0` with consistent sign
under density-step refinement.  A fold with `K_Pi=0` is a mechanical spinodal;
a branch with `K_Pi<0` is rejected as mechanically unstable.  Continuation
signature checks must prevent a density perturbation from jumping to a
different stationary root.

## Sampled thermodynamic preference and coexistence

At fixed controls and density, enumerate the existing isotropic seed,
symmetry-related ordered seeds, concentrated seeds, and continuation seed.
Deduplicate stationary roots and compare their Helmholtz densities only after
the stationarity, tail, angular-stability, and mechanical gates are evaluated.
The reported label is therefore

```text
lowest free energy among sampled admissible stationary roots,             (9)
```

not a global minimum over all orientational distributions.

A candidate isotropic--nematic tie line must satisfy

```text
lambda_I - lambda_N = 0,
Pi_I - Pi_N = 0,                                          (10)
```

with both tails normalizable and both endpoints locally and mechanically
stable.  The coexistence solver must preserve the ordered-branch signature and
must not equate the coexistence point with either spinodal.

## Refinement and result categories

Run the primary atlas at full-sphere degrees `L=(4,8,12)` using the established
quadrature schedules.  A row receives one of the following fail-closed labels:

- `stable_isotropic`;
- `metastable_isotropic`;
- `locally_stable_nematic`;
- `angular_saddle`;
- `mechanically_unstable`;
- `candidate_coexistence`;
- `unresolved`.

The degree sequence is finite-modal refinement evidence only.  Stability signs
must agree from degree 8 to degree 12 for a headline finite-modal conclusion;
otherwise the row remains unresolved.

## Interfaces and artifacts

Keep equation (1) and its residual in
`src/chromonic/chapter6_spherical_wlc.py` as the single source of truth.  Add a
thin analysis module with immutable records for:

```text
CombinedInteractionPoint
CombinedInteractionBranchStability
CombinedInteractionCoexistence
CombinedInteractionAtlas
```

and evaluators that compose the existing isotropic, phase, reduced-Hessian,
axisymmetric-stability, competing-root, and coexistence functions.  The new
module may compute paired-ablation curvature and density derivatives, but may
not duplicate the free-energy formula.

Create:

- `src/chromonic/chapter5_combined_stability.py`;
- `tests/test_chapter5_combined_stability.py`;
- `scripts/check_chapter5_combined_stability.py`;
- `research_log/2026-08-01-chapter5-combined-interaction-stability.md`;
- a machine-readable CSV/JSON atlas under `data/processed/` only after its
  schema and provenance fields are tested.

The checker must print raw controls, normalized softenings, curvature by
sector, Goldstone-quotient curvature, pressure derivative, free-energy rank,
coexistence residuals, cutoff/step drift, and every claim-boundary flag.

## Verification gates

1. `d=0,U=0` reproduces the noninteracting isotropic control and never receives
   an invented mechanism fraction.
2. `d>0,U=0` and `d=0,U>0` reproduce the pure-mechanism endpoints.
3. Simultaneous `d>0,U>0` uses both terms in the same residual and free energy;
   paired ablations recover equation (5).
4. The isotropic degree-two curvature agrees at both perturbation steps, and a
   spinodal closes only from a sign-changing bracket.
5. A synthetic higher-degree negative mode prevents a `stable_isotropic`
   label even when the degree-two sector is positive.
6. Ordered roots close the complete signed-m/Goldstone certificate; an
   adversarial physical negative mode is rejected.
7. Centered density derivatives remain on the same branch, converge under
   step refinement, and reject negative compressibility.
8. Free-energy ranking excludes nonstationary, nonnormalizable, angular-saddle,
   and mechanically unstable roots.
9. Coexistence requires both equation (10) residuals and stability of both
   endpoints; either endpoint failure fails closed.
10. Degree-8 and degree-12 result labels agree before a finite-modal headline
    conclusion is emitted.
11. Existing spherical-WLC phase, stability, competition, and coexistence tests
    remain green.
12. The generated research record and machine-readable atlas are reproducible
    from one checker command with explicit model and git provenance.

## Claim boundary

Passing this work establishes a reproducible finite-modal stability atlas for
the declared homogeneous exact-length WLC model with both orientational
interactions enabled.  It can identify locally stable isotropic and nematic
states, mechanically unstable branches, sampled free-energy preference, and
candidate coexistence on the scanned control box.

It does not establish:

- a continuous-full-sphere coercivity theorem;
- stability against finite-wavevector or spatially modulated perturbations;
- absence of disconnected or unsampled stationary branches;
- a global phase-selection theorem;
- uniqueness of a coexistence tie line outside the scanned box;
- nucleation barriers, interfaces, kinetics, salt/solvent corrections, or a
  material-specific prediction.
