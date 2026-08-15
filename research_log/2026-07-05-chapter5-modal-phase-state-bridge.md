# Chapter 5 Modal Phase-State Bridge

## Question

The Chapter 5 single-phase Onsager equation can now be solved as a direct
finite-dimensional modal continuation problem:

```text
R(c0,c2,c4,c6,c8,beta lambda_1; d rho) = 0.
```

The next I-N coexistence task needs this modal backend to enter the existing
phase-state thermodynamic interface:

```text
single-phase solution -> F -> mu_l, Pi
```

Without that bridge, the direct modal solver is still separated from the
coexistence residual.

## Method

For each direct modal branch point, reconstruct

```text
H(mu) = c0 P0 + c2 P2 + c4 P4 + c6 P6 + c8 P8
```

and feed it into the same Chapter 5 free-energy diagnostic used by the old
full-grid branch. Then pass that diagnostic into:

```text
chapter5_coexistence_phase_state(...)
```

The comparison target is the phase state built from the projected full-grid
branch at the same `d rho`.

Parameters:

```text
beta = 1
stacking_energy = 1.4
lmax = 12
grid = 40 Gauss-Legendre orientation points
max degree = 8
aggregate density = 2.0
d rho factors = 1.2, 1.3, 1.4, 1.5
```

## Result

```text
d rho          modal residual  field residual  mean-length diff  molecule-density diff  max mu diff  pressure diff
4.56936668591  9.84e-12        6.90e-7         1.57e-10          3.15e-10              1.11e-10    1.78e-15
4.95014724307  2.22e-15        6.48e-7         3.27e-11          6.54e-11              1.36e-10   -1.78e-15
5.33092780022  8.00e-13        1.19e-6        -2.91e-9          -5.81e-9               6.48e-9    -3.55e-15
5.71170835738  2.49e-14        3.21e-6        -1.70e-8          -3.41e-8               5.71e-8     1.78e-15
```

The modal residual is the finite-dimensional residual used by the direct
solver. The field residual is the full pointwise grid residual after
reconstructing the truncated modal field, so it is expected to be larger than
the projected modal residual.

## Interpretation

The direct modal backend now enters the same thermodynamic phase-state path as
the older full-grid branch. The generated phase-state quantities agree with
the full-grid reference at the tested branch points:

```text
max length-derived density difference: 3.41e-8
max chemical-potential vector difference: 5.71e-8
pressure difference: machine precision
stationarity residual: about 1e-14
```

This establishes the first reusable bridge:

```text
modal root -> single-phase free-energy diagnostic -> coexistence phase state.
```

## Boundary

This is not yet a binodal solve. It supplies the missing interface needed to
replace grid-branch diagnostics inside the I-N residual. The next step is to
drive the coexistence residual directly from modal phase states and solve for
phase densities, phase fraction, and length-fractionation constraints.
