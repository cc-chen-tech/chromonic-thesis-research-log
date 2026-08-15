# Chapter 5 Affine Reservoir Trend Functions

## Question

The affine reservoir branch targets give pointwise values of:

```text
a_N, k_N, omega_N
```

To use them in a cloud/shadow continuation or a solvent/counterion/crowding
mechanism, they need to be represented as response functions of a state
coordinate. This pass fits low-order trend functions, using the existing
quadratic trend form:

```text
response = intercept + slope (x - x0) + curvature (x - x0)^2
```

with default control:

```text
x = <l>_N / <l>_I
```

## Result

For the tested branch, the fitted response summary is:

```text
trend_control = fractionation_ratio
trend_max_fit_residual = 2.54727461412e-4
trend_a_N = -0.100083458829, 6.81460260867e-7, 2.57402586791e-4
trend_k_N = 0.00319147587088, 1.48948481324, 225.328711245
trend_omega_N = 0.2, 3.87028343952e-13, 2.22941496631e-10
```

The positive `k_N` slope confirms the branch-level mechanism target:
increasing nematic length fractionation requires a stronger length-proportional
nematic reservoir/stacking shift.

## Interpretation

This trend is a compact surrogate, not an exact interpolation. The full-length
affine correction itself closes the tested branch to numerical precision, but
the low-order trend fit over `fractionation_ratio` has a finite maximum error
of about `2.55e-4`, dominated by `k_N`. Using `d_rho` as the control lowers the
quadratic-fit residual, but `fractionation_ratio` remains the more direct
physical coordinate for the mechanism target.

The next theory step is to replace this empirical quadratic response with a
reservoir free-energy derivation that predicts:

```text
a_N(z), k_N(z), omega_N(z)
```

and then solve for the reservoir coordinate `z` inside cloud/shadow
continuation.

## Verification

```text
python3 -m py_compile src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py scripts/scan_chapter5_parent_binodal_affine_reservoir_branch.py
PYTHONPATH=src python3 scripts/scan_chapter5_parent_binodal_affine_reservoir_branch.py
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "affine_reservoir_branch"
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "parent_binodal or affine_reservoir or molecular_osmotic or osmotic_offset_closes or low_order_density_fraction_residual"
```

Results:

- `1 passed, 85 deselected`
- `24 passed, 62 deselected`
