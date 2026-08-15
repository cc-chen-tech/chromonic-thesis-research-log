# Chapter 5 One-Latent Affine Reservoir Fit

## Question

The affine-reservoir target branch gives three required nematic responses:

```text
a_N, k_N, omega_N
```

A physical solvent/counterion/crowding mechanism is much more plausible if
these do not need three independent state variables. This pass asks whether
the branch targets lie on a one-dimensional latent manifold.

## Model

Use the monotone molecular/stacking response as the latent coordinate:

```text
z = (k_N - min k_N) / (max k_N - min k_N)
```

and fit:

```text
a_N(z)     = a_0 + a_1 z
k_N(z)     = k_0 + k_1 z
omega_N(z) = omega_0 + omega_1 z
```

## Result

The one-latent fit gives:

```text
one_latent_max_parameter_error = 1.48941754763e-09
one_latent_latent_monotone = True
one_latent_a_N = -0.100083459244, 4.47117776137e-09
one_latent_k_N = 0.000661668225711, 0.00915721552318
one_latent_omega_N = 0.2, 2.53963516883e-15
```

The inferred latent coordinates are:

```text
d_rho          z
4.56936668591  0
4.95014724307  0.166294463483
5.33092780022  0.486678117836
5.71170835738  1
```

## Interpretation

This is a positive mechanism result. The three affine-reservoir responses are
not independent on the tested branch:

- `k_N` is the active monotone response.
- `a_N` is almost constant.
- `omega_N` is constant for this fixed-density setup.

So a one-dimensional reservoir coordinate is enough to represent the calibrated
branch targets. The remaining theoretical step is to derive a stationarity
equation for `z`, rather than define `z` from the fitted `k_N` after the fact.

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
