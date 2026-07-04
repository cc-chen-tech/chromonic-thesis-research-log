# Stacking-Energy Scan of Low-Order Phase Residuals

## Question

The concentration scan showed that changing the nematic concentration `c` moves
the linear phase-residual coefficient in the wrong direction over the tested
positive range. The next candidate control is an effective stacking-energy
shift, `J_eff`, which is physically relevant to solvent, salt, counterion, and
crowding effects.

The target remains the pressure-matched linear residual:

```text
Delta mu_l^matched ~= a_0 + a_1 l
```

## Method

For each tested `J_eff`:

```text
1. solve the isotropic stack baseline,
2. solve the coupled Chapter 5 nematic fixed point at c = 2,
3. pressure-match nematic against isotropic,
4. project Delta mu_l^matched onto (1, l),
5. fit a_1(J_eff) = intercept + slope * J_eff.
```

This is still a control-direction scan, not a binodal calculation.

## Result

Command:

```bash
PYTHONPATH=src python3 scripts/scan_phase_projection_by_stacking_energy.py
```

Output:

```text
stacking_energy_projection_scan
beta=1.000000 concentration=2.000000 lmax=5

stacking_energy  converged  outer_iterations  iso_average_length  nem_average_length  pressure_scale  constant_coeff  linear_coeff  projection_residual
1.000000  True  29  2.570916281993  3.692300171149  1.436180632178  0.000000061430  1.883286611012  5.755271148544e-09
1.400000  True  28  2.857284876555  3.905767968335  1.366950842173  0.000000066196  1.807325596854  6.724958367954e-09
1.800000  True  27  3.124253380148  4.078244250581  1.305350032265  0.000000087610  1.749128309669  9.887796359465e-09

linear_coefficient_fit
intercept  slope  estimated_zero_stacking_energy  max_fit_residual
2.048023866528  -0.167697876679  12.212580785697  5.921242324241e-03
```

## Interpretation

Increasing `J_eff` moves the linear residual in the right direction: the slope
of `a_1(J_eff)` is negative. However, the local affine extrapolation predicts
zero only near `J_eff ~= 12.2`, far outside the tested reduced range.

This means an effective stacking-energy shift is a plausible component of the
coexistence correction, but it is unlikely to be sufficient by itself in the
current reduced model. The next useful control should introduce explicit
length-dependent physics, such as a solvent/crowding correction or a
Parsons-Lee finite-density correction, rather than only changing a scalar
stacking energy.
