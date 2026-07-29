# Chapter 5 fixed-parent binodal section

## Scope

This record evaluates one preselected parent molecular density,

```text
rho_0 = 2.0,
```

on the existing axisymmetric annealed WLC--Onsager coexistence continuation.
The baseline remains `beta=1`, `J=0`, `d=1`, and `U=0`.  No endpoint is
re-solved, shifted, or fitted to the parent.

For every final-modal coexistence pair `rho_I<rho_N`, the unique one-component
lever fraction is

```text
phi_N = (rho_0-rho_I)/(rho_N-rho_I),  phi_I=1-phi_N.
```

Because the endpoint equations are independent of `phi_N` and the derivative
of the lever equation is `rho_N-rho_I>0`, this postprocessing is the exact
scalar Schur reduction of the unified parent-controlled residual.

## Reproduced branch

The authoritative fractionation checker runs the endpoint continuation once
and passes the resulting refinement object directly to
`evaluate_chapter5_wlc_infinite_parent_branch(...)`.  At the nine final angular
cutoffs:

| `l_p` | degree | `rho_I` | `rho_N` | `phi_N` | `S_N` | `tau_I` | `tau_N` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 20 | 1.971577 | 2.365507 | 0.072152 | 0.639098 | 0.697933 | 0.370017 |
| 20 | 24 | 1.674956 | 2.246663 | 0.568550 | 0.755339 | 0.754643 | 0.293397 |
| 30 | 28 | 1.556254 | 2.276997 | 0.615679 | 0.817088 | 0.781560 | 0.246766 |
| 50 | 40 | 1.438841 | 2.385555 | 0.592744 | 0.878674 | 0.811240 | 0.194384 |
| 70 | 42 | 1.374883 | 2.489425 | 0.560873 | 0.908991 | 0.828904 | 0.165030 |
| 100 | 44 | 1.315604 | 2.622067 | 0.523854 | 0.933508 | 0.846353 | 0.138356 |
| 150 | 56 | 1.256626 | 2.796998 | 0.482594 | 0.953773 | 0.864859 | 0.113053 |
| 200 | 58 | 1.219243 | 2.935235 | 0.454988 | 0.964369 | 0.877238 | 0.097925 |
| 300 | 62 | 1.171805 | 3.148679 | 0.418942 | 0.975344 | 0.893744 | 0.079980 |

Every fraction is strictly between zero and one.  The reconstructed parent is
`2.0` in every displayed row.  The maximum unified residual is
`1.3303e-5`, below the production tolerance `2e-5`; the maximum paired-modal
error is `1.2996e-4`, below `5e-4`.  Both phase tails are normalizable and all
crossings have direction `isotropic_to_nematic`.

## Claim boundary

This closes a reproducible fixed-parent section at the nine sampled
persistence lengths.  It does not prove:

- continuum-angular convergence or a rigorous truncation-error interval;
- existence or uniqueness at unsampled `l_p`;
- global uniqueness of the endpoint pair;
- monotonicity of `phi_N`;
- a multicomponent or quenched lever rule;
- a material-specific phase diagram.

Those stronger statements require the angular-tail and interval-root gates
that follow this branch calculation.
