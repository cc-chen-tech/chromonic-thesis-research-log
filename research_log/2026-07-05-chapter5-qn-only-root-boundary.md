# Chapter 5 qN-Only Density/Fraction Root Boundary

## Question

The quadratic molecular excess term creates a pressure response:

```text
beta Pi_mol,N = 1/2 q_N rho_molecule,N^2.
```

The next question is whether this alone is enough to solve the reduced
density/fraction coexistence root at fixed total molecular density.

## Root Attempt

The attempted unknowns are:

```text
rho_I, rho_N, phi_N, k_N.
```

The residual vector is:

```text
Pi_N - Pi_I
global lever rule
constant projection of mu_N - mu_I
linear projection of mu_N - mu_I
```

with fixed `q_N`.

## Result

For the tested above-critical branch and `q_N = 0.004`, the bounded Newton
attempt does not converge to an interior coexistence point. It moves the
nematic phase fraction to the boundary while leaving a nonzero residual.

This means the qN-only model should not be reported as a solved binodal.

## Interpretation

The quadratic molecular term is necessary progress because it supplies a
pressure response, but it is not sufficient by itself on the current reduced
branch. A physical binodal likely needs either:

- state-dependent `k_alpha` / `q_alpha` in both phases,
- a solvent/counterion/crowding model that changes both pressure and chemical
  potential consistently,
- or a higher-fidelity tangent construction using the full free energy instead
  of only the low-order projected residual.
