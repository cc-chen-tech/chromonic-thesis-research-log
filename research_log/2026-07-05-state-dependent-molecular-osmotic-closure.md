# State-Dependent Molecular-Osmotic Closure Replay

## Question

The pointwise molecular-osmotic closure branch gives one calibrated
`k_N`, `q_N`, and `omega_N` per branch point. That is useful as a target, but
it is not yet a theory. The next question is whether those pointwise targets
can be compressed into a state-dependent closure function and replayed through
the same `F -> mu, Pi` coexistence residual.

## Model

Use the fractionation ratio as the current state variable:

```text
x = mean_length_N / mean_length_I
```

Fit quadratic functions of `x` for:

```text
target_linear_shift(x)
k_N(x)
omega_N(x)
```

Then replay the branch with:

```text
F_mol,N = k_N(x) rho_m,N + 1/2 q_N rho_m,N^2
F_offset,N = omega_N(x)
q_N = 0.004
```

The replay is not allowed to use pointwise target values directly. It uses only
the fitted state functions.

## Result

```text
state_dependent_within_tolerance = True
state_dependent_max_abs_residual = 0.000256942459649
```

```text
d_rho          fractionation  target_shift       predicted_target   predicted_k_N      predicted_omega_N  max_abs_residual
4.56936668591  1.00270600864  0.000661668225711  0.000730163259918 -0.00783450157537  0.00916918857346   0.0000690906369706
4.95014724307  1.00501771136  0.00218446246814   0.00196238041007  -0.00651377320615  0.0089806807871    0.000224013186205
5.33092780022  1.00721839597  0.00511828464115   0.00537301210256  -0.00302695196966  0.00881984534769   0.000256942459649
5.71170835738  1.00899470273  0.00981888374889   0.00971774331138   0.00137353484471  0.00870327091426   0.000102019910379
```

## Interpretation

This is the first step from pointwise calibration toward a function closure.
The branch can be replayed with a smooth state-dependent effective molecular
term and osmotic offset, with residuals bounded by the fit error scale.

The useful signs are:

```text
fractionation_ratio increases:
  predicted k_N increases and crosses from negative to positive
  predicted omega_N decreases
```

This is consistent with an effective stacking, solvent, counterion, or crowding
mechanism whose nematic molecular free-energy derivative becomes less favorable
at weak fractionation and more favorable at stronger fractionation, while an
osmotic/grand-potential offset decreases along the same branch.

## Boundary

This still does not solve the binodal. The state variable is taken from the
fixed-ODF branch rather than solved self-consistently with density and phase
fraction. A predictive theory must derive these state functions from physical
variables such as solvent activity, salt/screening, counterion release,
crowder concentration, or an effective stacking free energy, then solve the
coexistence root without replaying a fitted branch.
