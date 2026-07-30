# Chapter 6 WLC Axisymmetric Full-Sphere Stability Design

## Objective

Close the next gap in the tracked Chapter 6 theory: determine whether the
axisymmetric annealed-WLC coexistence root is locally stable against every
retained arbitrary-orientation perturbation on the full sphere, and whether
that conclusion survives harmonic refinement.

The result must distinguish local full-sphere stability from global phase
selection. It does not add salt, solvent, counterion, crowding, fitted osmotic
offsets, or a new interaction term.

## Current evidence and missing contract

The repository already contains:

- a full-`S^2` arbitrary-apolar rigid-spherocylinder entropy functional;
- a rotationally invariant Onsager plus Maier-Saupe free energy;
- a full-sphere WLC transfer operator with exact annealed length summation;
- a finite-modal coexistence solver and exact length-fractionation law.

The coexistence benchmark is not yet a modal stability theorem. Degree 4 and
degree 8 give visibly different nematic densities, and the existing root
classifier reports only the spectrum of a dense full Hessian. It does not use
the exact axial symmetry to identify rotational zero modes, separate biaxial
blocks, or certify every `m != 0` sector at the refined coexistence root.

## Alternatives

### A. Re-run the complete competing-root classifier at every cutoff

This would solve six symmetry-related seeds and form a full Hessian for every
stationary root. It is valid but unnecessarily expensive at degree 12, and the
raw spectrum hides which modes are physical instabilities and which are
rotational Goldstone modes.

### B. Symmetry-resolved reduced Hessian at the coexistence root

This is selected. Solve the already authoritative axisymmetric annealed-WLC
binodal, embed its `m=0` field exactly into the real full-sphere basis, verify
the full-sphere Euler and coexistence residuals, and evaluate the complete
fixed-density reduced Hessian once. Decompose it by signed azimuthal order
`m`, identify the two rotational zero modes, and gate every remaining
curvature.

### C. Fully analytic response tensors

Differentiate the WLC spectral resolvent and activity constraint in closed
form. This is the strongest long-term route, but it adds a large perturbation-
theory layer before the finite-modal symmetry question is settled. The current
stage keeps the existing centered finite-difference response and verifies step
refinement.

## Reduced Hessian identity

At fixed molecular density `M`, eliminate aggregate activity from

```text
R_a(lambda_e;M,h)=0
```

and define the reduced free energy `F_red(M,h)`. Let `m(h)` be the vector of
nonconstant segment harmonics and `R_h(h)` the field residual. At a stationary
root,

```text
grad_h F_red = -M [dm/dh]^T R_h,
H_red = -M [dm/dh]^T [dR_h/dh].                  (1)
```

The implementation evaluates both Jacobians with centered differences after
re-solving the scalar activity equation at every perturbation. It records the
raw symmetry defect before symmetrizing equation (1).

## Axial symmetry theorem

For an axisymmetric root, all source fields have `m=0`. Rotations around the
director commute with the WLC generator, Onsager kernel, Maier-Saupe kernel,
and activity elimination. Therefore

```text
H_(l m),(l' m')=0                  for m != m',   (2)
spec H_(+|m|)=spec H_(-|m|).                       (3)
```

In the real-harmonic convention, `+m` and `-m` are the cosine and sine
representatives. The broken `SO(3)/SO(2)` rotations produce one zero mode in
each `m=+1` and `m=-1` block. These are not thermodynamic instabilities.

Define the non-Goldstone curvature by removing the eigenvalue of smallest
absolute magnitude from each `m=+/-1` block and taking the minimum over all
remaining block eigenvalues. The finite-modal axisymmetric root is certified
locally stable when:

```text
stationarity and pressure identity close,
the field has no resolved m != 0 component,
cross-m block entries are below tolerance,
paired +/-m spectra agree,
the two Goldstone eigenvalues are near zero,
minimum non-Goldstone curvature > -curvature_tolerance.          (4)
```

The union of block spectra must also reproduce the full Hessian spectrum
within the cross-block error budget.

## Authoritative refinement path

Use the existing parameter line

```text
beta=1, J=0.3, g=0.7, b=c=0, l_p=10, U=0.4.
```

For degrees `L=(4,8,12)`:

1. solve the Chapter 5 exact-in-length axisymmetric binodal afresh;
2. construct a full-sphere basis with polar/azimuth grids
   `(20,48)`, `(24,64)`, `(32,96)`;
3. embed the converged axisymmetric field in the full-sphere `m=0` indices;
4. verify the full-sphere Euler residual, equal monomer multiplier, pressure,
   normalizable tails, and positive fractionation exponent;
5. evaluate equations (1)-(4) with perturbation steps `2e-4` and `1e-4`.

The degree sequence is a modal-refinement certificate only if the degree-8 to
degree-12 density changes are smaller than the degree-4 to degree-8 changes
and all three full-sphere stability certificates close. No extrapolated
infinite-degree value is fitted.

## Interfaces

Extend `src/chromonic/chapter6_spherical_wlc.py` with:

```text
Chapter6SphericalWLCReducedHessian
evaluate_chapter6_spherical_wlc_reduced_hessian(residual, perturbation_size)

Chapter6SphericalWLCAxisymmetricStability
evaluate_chapter6_spherical_wlc_axisymmetric_stability(
    residual,
    perturbation_size,
    axisymmetry_tolerance,
    block_tolerance,
    goldstone_tolerance,
    curvature_tolerance,
)
```

The existing competing-root classifier will consume the shared reduced-
Hessian evaluator so the mathematical identity has one implementation.

Create:

- `tests/test_chapter6_spherical_wlc_axisymmetric_stability.py`;
- `scripts/check_chapter6_spherical_wlc_axisymmetric_stability.py`;
- `research_log/2026-07-14-chapter6-wlc-axisymmetric-stability.md`.

## Verification gates

1. The extracted reduced Hessian reproduces the existing competition Hessian.
2. Direct second differences agree with equation (1).
3. Nonstationary and nonaxisymmetric source states are rejected.
4. Degree-4 cross-block, paired-spectrum, full/block-spectrum, and Goldstone
   gates close at both perturbation steps.
5. Every degree-4 non-Goldstone block has positive curvature.
6. Degrees 8 and 12 reproduce the axisymmetric binodal in the full-sphere
   ledger and close all stability gates.
7. Degree-8 to degree-12 density drift is smaller than degree-4 to degree-8
   drift.
8. Exact length-fractionation tails remain normalizable and long-chain
   enrichment remains positive at every degree.
9. The checker prints the minimum curvature by `m` and preserves the local/
   global claim boundary.
10. Existing Chapter 5 infinite-WLC, Chapter 6 entropy, WLC, and coexistence
    suites remain green.

## Claim boundary

Passing this stage establishes a finite-modal local-stability theorem for the
axisymmetric annealed-WLC binodal against every retained arbitrary-orientation
perturbation. It also classifies the two rotational zero modes rather than
counting them as instabilities.

It does not establish:

- global absence of disconnected biaxial or spatially modulated phases;
- an infinite-degree or continuous-sphere Hessian theorem;
- a modal-converged finite-diameter spherocylinder binodal;
- solvent, salt, counterion, crowding, or material-specific predictions.
