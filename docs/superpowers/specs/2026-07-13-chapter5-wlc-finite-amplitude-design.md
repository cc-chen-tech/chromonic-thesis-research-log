# Chapter 5 WLC Finite-Amplitude Reduction Design

## Objective

Construct a non-polynomial one-dimensional free-energy profile for the
annealed WLC model.  The profile must retain the exact finite-length WLC
partition factors and eliminate every variable except the leading `P2` field
amplitude.  It must recover the existing full isotropic and nematic phase
roots without using a low-order Landau truncation.

## Why a finite-amplitude reduction is required

The exact cubic invariant places the prolate branch on the subcritical side of
the isotropic spinodal.  Therefore the physical I-N binodal is not controlled
by a small order parameter, and a polynomial expansion around the spinodal
cannot locate it reliably.

Three possible reductions were considered:

1. truncate the Landau series at fourth or sixth order;
2. continue only the fully stationary WLC solutions;
3. constrain the `P2` field and eliminate all remaining variables exactly
   within the chosen length and modal cutoffs.

Approach 3 is selected.  Approach 1 inherits uncontrolled finite-amplitude
errors.  Approach 2 recovers solution branches but does not define the
off-shell landscape needed to identify local minima and barriers.

## Constrained manifold

Write the nonconstant field as

```text
w=(a,w_4,w_6,...,w_M),
```

where `a=w_2` is prescribed.  At fixed molecular density `rho`, solve

```text
R_4=R_6=...=R_M=0,
R_mass=0                                                   (1)
```

for

```text
(w_4,w_6,...,w_M,lambda_eff).
```

The exact WLC propagator, annealed mass-action distribution, and full
finite-modal residual evaluator define (1).  No fitted coefficients or
polynomial angular closure enter this elimination.

The remaining scalar residual is

```text
r(a;rho)=R_2.                                               (2)
```

Every zero of (2) is a fully stationary WLC phase.  The isotropic point is
`a=0`; nonzero negative roots are prolate stationary phases.

## Reduced thermodynamic profile

The existing free-energy ledger has already used the field saddle relation
`w_k rho f_k=2U_k`.  It is therefore an on-shell thermodynamic ledger and
cannot be evaluated directly as an off-shell profile.  Before imposing the
remaining `P2` equation, restore the field-density Legendre term:

```text
U_aniso=d rho^2 sum_{k>=2} kappa_k f_k^2,
C_field=rho sum_{k>=2} w_k f_k,

Phi(a;rho)=F_saddle+2U_aniso-C_field.                       (3)
```

Equation (3) is the finite-modal variational field functional restricted to
the stable-mode saddle.  At a complete phase root, `C_field=2U_aniso`, so it
reduces exactly to the existing thermodynamic ledger.  Its stationary points
must coincide numerically with zeros of (2).  Because `a` is an auxiliary
field rather than the order parameter, the test gate is coincidence of
stationary points, not the unsupported identity `dPhi/da=R_2`.

A continuation scan starts at `a=0` and walks toward negative amplitudes,
using the previous stable modes and multiplier as the next initial state.
This branch-preserving continuation avoids independent Newton solves jumping
between constrained roots.

## Interfaces

Create `src/chromonic/chapter5_wlc_reduced_free_energy.py` with:

```text
Chapter5WLCReducedFreeEnergyState
Chapter5WLCConstrainedState
Chapter5WLCReducedProfile
solve_chapter5_wlc_constrained_amplitude(...)
scan_chapter5_wlc_reduced_profile(...)
find_chapter5_wlc_profile_stationary_points(...)
```

`Chapter5WLCReducedFreeEnergyState` records `U_aniso`, `C_field`, the Legendre
correction, and `Phi`.  `Chapter5WLCConstrainedState` contains the prescribed
amplitude, the complete phase residual, both the on-shell ledger and reduced
functional, convergence histories, the stable residual norm, and the
remaining `P2` residual.  The profile is an ordered tuple of constrained
states and records whether continuation stayed closed.

## Numerical safeguards

- Require an even-Legendre basis containing at least `P2`.
- Require finite, positive density and persistence length.
- Use damped finite-difference Newton only on the stable modes and mass
  multiplier.
- Reject steps that leave the safe annealed-density range.
- Treat a failed constrained point as a bounded continuation failure; do not
  silently interpolate across it.
- Locate scalar stationary roots only across adjacent converged profile points
  with a sign change in `R_2`, then re-solve the constrained state during
  bisection.

## Verification gates

1. At `a=0`, the constrained solution reproduces the analytic annealed
   isotropic state and has vanishing stable residuals.
2. At the leading amplitude of an independently solved nematic phase, the
   constrained solve reproduces all field modes, `lambda_eff`, density
   moments, order parameter, and free energy.
3. At full phase roots, the Legendre correction vanishes; away from a root it
   is generally nonzero.
4. Zeros of `R_2` coincide with numerical stationary points of `Phi(a;rho)`.
5. A continuation profile resolves the isotropic basin, a finite-amplitude
   stationary branch, and the intervening free-energy structure whenever the
   selected density crosses those features.
6. At the existing coexistence endpoints, the reduced stationary states
   reproduce the full phase free energies, chemical multiplier equality, and
   pressure equality.  The current coexistence solver remains the independent
   authority for endpoint location.

## Claim boundary

Passing these gates establishes an exact finite-cutoff, one-dimensional
finite-amplitude reduction of the annealed WLC theory.  It does not by itself
remove the length or modal cutoffs and does not resolve the previously
identified rigid-limit modal convergence problem.
