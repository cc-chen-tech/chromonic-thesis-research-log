# Chapter 5 First Above-Critical Residual Root

## Question

The fixed-point checks established that the finite Chapter 5 map has the
expected local stability behavior around the isotropic branch. The next
mathematical target is stronger:

```text
Find a nonconstant above-critical solution of:

R_H(H, beta lambda_1; d rho) = 0
R_lambda(H, beta lambda_1; d rho) = 0
```

This note records the first such finite-dimensional residual root.

## Solver

The helper `solve_chapter5_single_phase_root` applies damped Newton iteration
to the full finite residual vector:

```text
[R_H(mu_1), ..., R_H(mu_N), R_lambda]
```

The Jacobian is finite-differenced and the step is accepted only when the
combined residual decreases. No external solver dependency is used.

This is not yet a continuation curve. It is a single above-critical branch
point.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_root_branch.py
```

## Current Output

For `beta = 1`, `J = 1.4`, `Lmax = 12`,
`d_rho_crit = 3.80780557159`, and
`d_rho = 1.2 d_rho_crit = 4.56936668591`:

```text
converged=True
iterations=5
beta_lambda_1=-4.90605836879
field_residual_norm=5.17896836527e-12
scalar_residual=1.27986510279e-12
p2_amplitude=0.0500955293573
anisotropy_norm=0.0487853185127
```

## Interpretation

This is the first actual closure of the Chapter 5 single-phase Onsager
equations at a nonconstant above-critical point in the finite representation:

```text
H(mu) is nonconstant
beta lambda_1 is solved simultaneously
field residual is below tolerance
scalar residual is below tolerance
```

The result closes the local single-phase nematic equation at one parameter
point. It does not yet solve:

```text
full branch continuation
free-energy comparison with isotropic branch
I-N coexistence / fractionation
```

## Next Step

Use continuation in `d rho` to trace the nonconstant branch and compute the
single-phase free energy along both isotropic and nematic solutions. Only after
that is it meaningful to build the I-N coexistence root problem.
