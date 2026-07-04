# Chapter 5 Above-Critical Branch Continuation

## Question

The previous note found one nonconstant above-critical residual root. The next
question is whether that isolated point can be continued as `d rho` changes:

```text
R_H(H, beta lambda_1; d rho) = 0
R_lambda(H, beta lambda_1; d rho) = 0
```

This is the first finite-dimensional branch trace for the Chapter 5
single-phase Onsager closure.

## Method

The helper `solve_chapter5_single_phase_branch` performs natural-parameter
continuation over a prescribed list of `d rho` values:

```text
solve root at d rho_0 from a nonconstant initial field
use that root as the initial guess at d rho_1
repeat
```

This is not pseudo-arclength continuation. It is a local above-critical branch
trace away from the bifurcation point.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_branch_continuation.py
```

## Current Output

For `beta = 1`, `J = 1.4`, `Lmax = 12`, and
`d_rho_crit = 3.80780557159`:

```text
factor  d_rho          residual_norm       scalar_residual      p2_amplitude   anisotropy_norm
1.2     4.56936668591  5.17896836527e-12   1.27986510279e-12   0.0500955294   0.0487853185
1.3     4.95014724307  5.98319171985e-11   1.47649004134e-10   0.0713278305   0.0688851179
1.4     5.33092780022  6.72351063713e-13  -5.52002887844e-13   0.0899647824   0.0862323169
1.5     5.71170835738  9.59859414174e-10   4.49367654198e-09   0.1061310871   0.1010396294
```

All four points converge to the coupled residual tolerance used in the script.
The increasing `P_2` amplitude and anisotropy norm give the expected qualitative
branch direction farther into the nematic side.

## Interpretation

This upgrades the Chapter 5 single-phase closure from:

```text
one above-critical nonconstant root
```

to:

```text
a short above-critical nonconstant branch trace
```

The result still does not settle coexistence. It only supplies the nematic
single-phase branch needed before comparing against the isotropic branch.

## Next Step

Add a definition-consistent single-phase free-energy diagnostic for both
branches:

```text
F_iso(d rho), F_nem(d rho)
```

Then use the free-energy and chemical-potential structure to formulate the
I-N coexistence / length-fractionation root problem.
