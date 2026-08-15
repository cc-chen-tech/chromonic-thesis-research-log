# Chapter 5 Modal Molecular-Quadratic Density/Fraction Root

## Question

The reduced low-order coexistence root can now be entered from the direct modal
branch. The next check is whether a more physical density/fraction root, with a
nematic molecular quadratic pressure response, can also be run from the modal
backend.

This is the `q_N`-only model previously tested on the full-grid branch. It was
not expected to produce a physical binodal; the purpose here is to verify that
the same boundary-failure conclusion is reproduced without the full-grid branch
dependency.

## Method

Use the first above-critical branch point:

```text
beta = 1
stacking_energy = 1.4
lmax = 12
d rho = 4.56936668591
grid = 24 Gauss-Legendre orientation points
max degree = 8
aggregate-density initial guess = 2.0
nematic fraction initial guess = 0.5
q_N = 0.004
```

The total molecule density is computed from the modal phase means:

```text
total molecule density = 2.1384257201
```

Then solve the same density/fraction root:

```text
unknowns = rho_I, rho_N, phi_N, k_N
residual = pressure, global molecule conservation,
           chemical-potential constant projection,
           chemical-potential linear projection
```

The reference is the same root evaluated from the old full-grid branch
diagnostics.

## Result

```text
quantity                                  modal              grid reference       difference
converged                                 False              False                same
boundary_hit                              True               True                 same
isotropic aggregate density               2.00461313165      2.00461313253       -8.82e-10
nematic aggregate density                 1.99729254842      1.99729254930       -8.76e-10
nematic fraction                          1.0                1.0                  0
nematic molecular excess coefficient      -0.007891997182    -0.007891997206      2.34e-11
max residual                              0.003658552699     0.003658552692       7.18e-12
pressure residual                         0.001825065804     0.001825065798       5.74e-12
```

## Interpretation

The modal backend reproduces the same physical conclusion as the full-grid
path: the qN-only molecular quadratic model does not isolate a physical
two-phase binodal on this test. The optimizer runs to the phase-fraction
boundary:

```text
phi_N = 1.0
boundary_hit = True
converged = False
```

The agreement with the full-grid reference is at about `1e-9` to `1e-11` in
the fitted state variables and residuals. This means the negative result is a
model limitation, not a numerical artifact of switching to the modal backend.

## Boundary

This does not solve I-N coexistence. It rules out the qN-only pressure response
as a complete closure mechanism in the modal path. The next physical root must
include an additional state-dependent molecular/osmotic or reservoir variable,
for example:

```text
k_N(x), omega_N(x), or a coupled solvent/counterion/crowding coordinate
```

that changes both the length-resolved chemical-potential trend and the pressure
balance without forcing the phase fraction to the boundary.
