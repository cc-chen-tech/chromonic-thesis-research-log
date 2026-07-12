# Chapter 5 Unified WLC Onsager-Maier-Saupe Binodal Design

## Objective

Extend the validated annealed Chapter 5 WLC phase, Helmholtz, reduced-profile,
coexistence, and fractionation interfaces with the same rotationally invariant
Maier-Saupe interaction used in the spherical bifurcation theory. Solve the
finite-amplitude first-order I-N binodal from one derivative-consistent free
energy.

No solvent, finite-diameter, salt, or fitted osmotic offset is allowed in this
baseline. Those effects belong to later Chapter 6 comparisons.

## Unified homogeneous free energy

For molecular density `rho`, normalized segment coefficients `f_k`, order
parameter `S=f_2/sqrt(5)`, and annealed aggregate densities `rho_n`, use

```text
F = sum_n rho_n[log rho_n-1+beta J-log Q_n(w)]
    -rho sum_k>=2 w_k f_k
    +d rho^2 sum_k>=0 kappa_k f_k^2
    -(U/2)rho^2 S^2.                              (1)
```

The field equations are

```text
w_2=2d rho kappa_2 f_2-U rho f_2/5,               (2)
w_k=2d rho kappa_k f_k, k>=4.                     (3)
```

The molecular mass equation and geometric annealed multiplier are unchanged.
The physical multiplier remains

```text
lambda_phys=lambda_eff-2d rho kappa_0,            (4)
```

because Maier-Saupe has no isotropic `l=0` component.

## Stationary thermodynamics

At a complete field root, equation (1) can use the existing on-shell Legendre
form plus the mean-field term. Define

```text
F_MS=-(U/2)rho^2 S^2.                             (5)
```

The stationary Helmholtz ledger is

```text
F_stationary=F_existing-F_MS,                     (6)
```

where `F_existing` is evaluated with the actual unified field. The minus sign
in equation (6) is the on-shell field Legendre contribution: since `F_MS<0`,
the stationary field representation contains `-F_MS>0` in addition to the
single-chain term. Equation (1) remains the authoritative off-shell physical
functional.

The osmotic pressure is the physical virial expression

```text
Pi=rho_agg+d rho^2 sum_k kappa_k f_k^2+F_MS.      (7)
```

Aggregate chemical potentials retain the existing stationary expression; the
mean-field derivative is already represented by the self-consistent field and
the envelope theorem.

## Exact reduced profile

At prescribed `P2` field amplitude, eliminate `P4,P6,...` and the mass
multiplier using equations (3) and the molecular constraint. The existing
stationary ledger is not valid off shell. Restore equation (1) with

```text
F_aniso=d rho^2 sum_k>=2 kappa_k f_k^2,
C_field=rho sum_k>=2 w_k f_k,
Phi(a;rho)=F_stationary
           +2(F_aniso+F_MS)-C_field.              (8)
```

At a complete unified field root,

```text
C_field=2(F_aniso+F_MS),
```

so the correction vanishes. The derivative of `Phi` with respect to the
prescribed amplitude must vanish exactly when the unified `P2` residual does.

## Coexistence

For isotropic and nematic phases, solve simultaneously through nested branch
continuation:

```text
lambda_phys,I=lambda_phys,N,                      (9)
Pi_I=Pi_N.                                        (10)
```

The isotropic phase is independent of `U`, but its density changes because it
must match the `U`-dependent nematic physical multiplier. The ordered phase
must satisfy all field modes and the annealed mass equation.

The root is accepted only when:

- both phase residuals close;
- pressure and physical multiplier residuals close;
- both infinite-length tail exponents are negative;
- `rho_N>rho_I` and `S_N>0`;
- the reduced-profile correction vanishes at both endpoints.

## Length fractionation

The exact coexistence identity remains

```text
log(rho_n^N/rho_n^I)
 =Delta log Q_n-n Delta lambda_eff.               (11)
```

Rewriting with equation (4) separates

```text
orientation partition advantage
- isotropic Onsager density penalty
- physical multiplier mismatch.                  (12)
```

There is no separate explicit `U n` term in equation (11). Maier-Saupe changes
fractionation through the self-consistent nematic field, phase densities, and
tail eigenvalue. The common stacking energy still cancels from the direct
phase preference.

## API changes

Add optional keyword `maier_saupe_strength: float = 0.0` to the relevant
public Chapter 5 WLC functions. Place it after existing optional numerical
controls so positional callers retain their old meaning.

Modify:

```text
src/chromonic/chapter5_wlc.py
src/chromonic/chapter5_wlc_reduced_free_energy.py
src/chromonic/chapter5_wlc_finite_fractionation.py
```

Extend free-energy and reduced-profile dataclasses with explicit mean-field
components. Do not create a second phase or coexistence solver.

## Verification gates

1. Every existing `U=0` test and reference endpoint remains unchanged.
2. The isotropic nonzero-`U` field Jacobian matches the spherical formula
   `1-[pi d/16+U/5]Xi_2`.
3. A nonzero-`U` stationary root has zero field residuals and negative physical
   `F_MS`.
4. Re-minimized finite differences of the unified Helmholtz free energy match
   the physical molecular multiplier.
5. Pressure from the Legendre identity matches equation (7).
6. The reduced off-shell derivative vanishes at an independently solved
   nonzero-`U` nematic root; its correction is zero there and nonzero away
   from the root.
7. `U=0` coexistence reproduces the existing root exactly.
8. At least two nonzero-`U` roots close equations (9)-(10), retain negative
   tails, and produce a nontrivial density jump.
9. Equation (11) reconstructs every length-resolved density ratio at the
   unified roots.
10. Length and modal refinement distinguish a converged finite result from an
    infinite-cutoff claim.
11. Negative or nonfinite `U` is rejected at every public entry point.

## Claim boundary

Established by this stage if all gates pass:

- one homogeneous uniaxial annealed WLC free energy containing both Onsager
  exclusion and Maier-Saupe attraction;
- its exact finite-cutoff reduced landscape and first-order binodal;
- the finite-amplitude effect of `U` on density jump, order, mean length, and
  length fractionation.

Not established:

- infinite length/modal convergence unless the explicit refinement gates
  pass;
- finite-packing stability of a high-density branch;
- finite-wavevector positional order;
- material-specific solvent or electrostatic parameters.
