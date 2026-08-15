# Chapter 5 Molecular-Osmotic Closure Branch

## Question

The calibrated equal-density closure shows that

```text
f_N = k_N rho_molecule,N
    + 1/2 q_N rho_molecule,N^2
    + omega_N
```

can close the reduced coexistence residual at one branch point. The next
question is how the required `k_N` and `omega_N` vary along the nonconstant
Chapter 5 branch.

## Diagnostic

For each branch point, fix:

```text
rho_I = rho_N = 2
phi_N = 0.5
q_N = 0.004
```

Then compute:

```text
k_target = - linear_projection(mu_N - mu_I)
k_N = k_target - q_N rho_molecule,N
omega_N = 1/2 q_N rho_molecule,N^2.
```

The residual is then recomputed through the same phase-state
`F -> mu, Pi` interface.

## Meaning

This branch diagnostic produces the closure functions that a physical
solvent/counterion/crowding theory must explain:

```text
k_N(d rho), omega_N(d rho), fractionation_ratio(d rho).
```

It is more useful than fitting a single point because it shows the required
state dependence. A predictive model should reproduce these trends from
solvent concentration, salt, screening length, or crowding variables, not set
them independently at every branch point.

## Boundary

This remains a calibrated scaffold. It closes the reduced low-order residual
along a branch, but it does not yet prove a full binodal or stability under
length-grid and angular-grid refinement.
