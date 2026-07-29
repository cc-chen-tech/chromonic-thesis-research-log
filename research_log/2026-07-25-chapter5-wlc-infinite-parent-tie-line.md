# Chapter 5 exact-in-length parent tie line

## Scope

This record closes the parent-composition layer of the one-conserved-density,
annealed Chapter 5 WLC--Onsager binodal. It does not add a new coexistence
condition and does not move the isotropic or nematic endpoints.

## Lever theorem

Let a converged, tail-normalizable exact-in-length coexistence root have
molecular-density endpoints

```text
rho_I < rho_N.
```

For any parent molecular density inside this tie line,

```text
rho_I <= rho_0 <= rho_N,
```

the unique nematic fraction is

```text
phi_N = (rho_0-rho_I)/(rho_N-rho_I),
phi_I = 1-phi_N.
```

Substitution gives the exact identity

```text
rho_0 = phi_I rho_I + phi_N rho_N.
```

The same statement can be written as one complete residual:

```text
R_parent =
  (R_nematic_internal,
   lambda_phys^I-lambda_phys^N,
   Pi_I-Pi_N,
   (1-phi_N)rho_I+phi_N rho_N-rho_0).
```

The first three blocks are independent of `phi_N`, and the final diagonal
derivative is

```text
partial R_lever / partial phi_N = rho_N-rho_I > 0.
```

Thus the full Jacobian is block triangular. Solving the endpoints followed by
the explicit lever equation is the exact Schur reduction of a monolithic
parent-controlled solve. It is not a fitted phase fraction and cannot move
the coexistence endpoints.

The uniqueness here is only the algebraic uniqueness of the phase fraction
for fixed, distinct endpoints. It is not a global uniqueness theorem for the
binodal endpoints.

Because aggregate length is annealed, individual length populations are not
separately conserved parent components. Internal aggregation equilibrium
gives the length-resolved chemical-potential relation once the physical
monomer multiplier is fixed. The parent therefore contributes one molecular
lever equation, not one conservation equation for every aggregate length.

## Interface and production check

The implementation is

```text
Chapter5WLCInfiniteParentState
evaluate_chapter5_wlc_infinite_parent_state(...)
Chapter5WLCInfiniteParentResidual
evaluate_chapter5_wlc_infinite_parent_residual(...)
```

It rejects unconverged roots, non-normalizable tails, unordered endpoints,
non-finite parent densities, parents outside the tie line, and phase fractions
outside `[0,1]`. The residual object concatenates the nematic internal
field/mass residual, multiplier equality, pressure equality, and lever
residual, and records the positive phase-fraction Jacobian.

The authoritative checker freshly reconstructs the baseline
`beta=1,J=0,d=1,U=0,l_p=10` exact-in-length endpoint:

```text
rho_I = 1.9715789673
rho_N = 2.3655122811
```

At parent positions `0`, `1/2`, and `1`, it obtains nematic fractions
`0`, `1/2`, and `1`, respectively, with zero displayed lever residual. The
freshly recomputed maximum of the complete unified residual is

```text
7.21567605666e-09
```

at all three parent positions, and the checker reports

```text
block_triangular_reduction_closed=true
unified_parent_residual_closed=true
```

Run:

```bash
PYTHONPATH=src PYTHONWARNINGS=error python3 \
  scripts/check_chapter5_wlc_infinite_parent.py
```

The final line is

```text
check=passed: exact-in-length parent tie line closed
```

## Claim boundary

Established:

- exact aggregate-length endpoint reuse;
- a unique phase fraction for every parent inside one nondegenerate tie line;
- exact equivalence of the monolithic residual and its block reduction;
- explicit rejection of parents outside the two-phase interval;
- a reproducible baseline endpoint/midpoint check.

Not established:

- new binodal endpoint information from the parent density;
- uniform existence or uniqueness of endpoints in persistence length;
- a multicomponent or quenched-polydisperse lever rule;
- spatially varying phase fractions or interfacial thermodynamics.
