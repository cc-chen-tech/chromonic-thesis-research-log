# Chapter 5 Modal Low-Order Coexistence Root

## Question

The direct modal branch can now drive the I-N coexistence residual:

```text
direct modal branch -> free-energy comparison -> pressure / mu residuals
```

The next question is whether the existing low-order coexistence root can be
entered directly from the modal branch, without first constructing the old full
angular-grid branch comparison.

## Method

Use the deepest point of the tested direct modal branch:

```text
beta = 1
stacking_energy = 1.4
lmax = 12
grid = 40 Gauss-Legendre orientation points
max degree = 8
d rho = 5.71170835738
aggregate-density target = 2.0
nematic fraction = 0.5
```

The total molecule density is computed from the modal isotropic/nematic phase
means at aggregate density 2.0:

```text
total molecule density = 2.07653474795
```

Then the helper solves the same low-order coexistence target as before:

```text
pressure residual = 0
global molecule residual = 0
chemical-potential constant projection = 0
chemical-potential linear projection = 0
```

with one explicit nematic length-linear shift.

## Result

```text
quantity                   modal              grid reference       difference
aggregate density          2.00000000000      1.99999998360       1.64e-8
nematic linear shift       0.009799646736    0.009799651118     -4.38e-9
pressure residual          0                 0                   0
global molecule residual   0                 0                   0
chemical residual error    4.49e-9           0                   4.49e-9
```

The modal low-order root reports `converged = True`. Its projected residual
coefficients are at the `1e-13` level for the selected modal density target.

The old full-grid reference is used only as a numerical comparison. Its strict
`converged` flag is false under the same modal-defined total density because
its constant projected residual is about `4.5e-9`, while pressure and global
conservation are still zero.

## Interpretation

This is the first low-order I-N coexistence root entered directly from the
Chapter 5 modal backend:

```text
modal branch -> modal free-energy comparison -> low-order coexistence root
```

It eliminates the full-grid branch as a prerequisite for the current low-order
coexistence calculation.

## Boundary

This still does not solve the full binodal. It closes a reduced low-order
target by fitting an explicit length-linear nematic shift. The next step is to
replace that fitted shift with physical state variables and solve the full
density/fraction problem:

```text
rho_I, rho_N, phi_N, solvent/counterion/crowding or effective-stacking
parameters, pressure equality, molecule conservation, and length-resolved
chemical-potential equality.
```
