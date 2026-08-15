# One-Latent Reservoir Replay

## Question

The previous one-latent diagnostic showed that the fitted effective-stacking
shift and solvent/grand-potential offset are almost one-dimensional along the
tested branch:

```text
omega_N ~= a + b Delta J_eff,N
```

That fit alone is not enough. The next check is whether replacing the
independently fitted `omega_N(x)` by the coupled one-latent relation still
replays the Chapter 5 coexistence residual.

## Model

Use the direct modal branch as the single-phase backend. Keep the same
state-dependent molecular slope:

```text
k_N(x) = beta Delta J_eff,N(x)
```

but replace the independent osmotic trend by a one-latent coupling:

```text
omega_N = a + b Delta J_eff,N
z = normalized Delta J_eff,N
```

Then replay the low-order residual with:

```text
F_mol,N = k_N(x) rho_m,N + 1/2 q_N rho_m,N^2
F_offset,N = omega_N(Delta J_eff,N)
q_N = 0.004
```

## Result

```text
modal_branch_converged = True
coupling_intercept = 0.0087317656265
coupling_slope = -0.0466152512045
coupling_fit_max_abs_residual = 0.0000722157178469
replay_within_tolerance = True
replay_max_abs_residual = 0.000256947839383
```

```text
d_rho          x              z              k_N              target_omega_N  coupled_omega_N  pressure_residual  linear_residual   max_abs_residual
4.56936668591  1.00270600907  0              -0.007834500452  0.009169188551 0.009096972833  0.000073487971  0.000069091746  0.000073487971
4.95014724307  1.00501771268  0.143431701383 -0.006513777003  0.008980680916 0.009035406978 -0.000058851107 -0.000224017122  0.000224017122
5.33092780022  1.00721839659  0.522104488291 -0.003026946517  0.008819845222 0.008872867499 -0.000048290846  0.000256947839  0.000256947839
5.71170835738  1.00899469307  1              0.001373529824  0.008703270810 0.008667738189  0.000033653982 -0.000102022463  0.000102022463
```

## Interpretation

This is a stricter closure than the independent `k_N(x), omega_N(x)` replay.
The osmotic offset is no longer an independent state function; it is predicted
from the same latent coordinate that controls the effective stacking shift.

The coupled replay remains within the same residual scale as the independent
state-dependent replay. The largest residual is still the chemical-potential
linear projection at the third branch point, not a new pressure failure from
the coupled osmotic offset.

This supports the current mechanism target:

```text
one reservoir/screening coordinate can first be asked to
raise J_eff,N while lowering omega_N.
```

## Boundary

This is still not a predictive binodal. The latent coordinate is inferred from
the branch through `Delta J_eff,N`, rather than derived from a microscopic
solvent, salt, counterion, or crowding free energy.

The next step is to propose that reservoir free energy explicitly, derive
`Delta J_eff,N(z)` and `omega_N(z)`, and then solve `rho_I`, `rho_N`, `phi_N`,
and `z` together instead of replaying a branch-derived `z`.
