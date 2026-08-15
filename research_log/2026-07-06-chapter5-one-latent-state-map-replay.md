# Chapter 5 One-Latent State-Map Replay

## Question

The previous one-latent fit showed that `a_N`, `k_N`, and `omega_N` lie on a
single latent coordinate `z` if `z` is defined from the calibrated `k_N`.
That is not yet predictive. This pass asks whether `z` can be predicted from a
branch state control and then replayed through the thermodynamic phase ledger.

## Model

Use a quadratic state map:

```text
z = z(d_rho)
```

and the one-latent affine reservoir:

```text
a_N(z)     = a_0 + a_1 z
k_N(z)     = k_0 + k_1 z
omega_N(z) = omega_0 + omega_1 z
```

Then rebuild the nematic phase state with these predicted coefficients and
evaluate the full parent-binodal residual.

## Result

The state-map replay gives:

```text
state_map_control = d_rho
state_map_max_latent_fit_residual = 5.82735554152e-3
state_replay_max_abs_residual = 6.40349722957e-4
state_replay_within_tolerance = True
```

Per-point replay residuals:

```text
d_rho          z_target        z_predicted      residual
4.56936668591  0               0.00194245185   2.13448722647e-4
4.95014724307  0.166294463483  0.160467107942  6.40348324730e-4
5.33092780022  0.486678117836  0.492505473377  6.40349722957e-4
5.71170835738  1               0.998057548153  2.13450120896e-4
```

## Interpretation

This is stronger than using `fractionation_ratio` trends directly for the
three reservoir coefficients. Predicting one latent coordinate from `d_rho`
and then mapping through `a_N(z), k_N(z), omega_N(z)` lowers the replay residual
from about `3.1e-3` to about `6.4e-4`.

This is still a numerical surrogate, not a microscopic reservoir theory. But
it gives a clean next target: derive a stationarity equation whose solution
produces a monotone `z(d_rho)` with this scale and curvature.

## Verification

```text
python3 -m py_compile src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py scripts/scan_chapter5_parent_binodal_affine_reservoir_branch.py
PYTHONPATH=src python3 scripts/scan_chapter5_parent_binodal_affine_reservoir_branch.py
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "affine_reservoir_branch"
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "phase_state_from_densities or aggregate_excess or molecular_excess or osmotic_offset or parent_binodal or affine_reservoir or molecular_osmotic or low_order_density_fraction_residual"
```

Results:

- `1 passed, 86 deselected`
- `29 passed, 58 deselected`
