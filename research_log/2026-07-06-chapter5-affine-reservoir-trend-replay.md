# Chapter 5 Affine Reservoir Trend Replay

## Question

The affine reservoir trend functions provide a compact surrogate for:

```text
a_N(x), k_N(x), omega_N(x)
```

where `x = <l>_N / <l>_I` by default. The important test is whether those
fitted functions still work when inserted back into the actual phase-state
free-energy ledger.

## Method

For each Chapter 5 branch point:

1. compute `x`;
2. predict `a_N`, `k_N`, and `omega_N` from the fitted quadratic trends;
3. rebuild the nematic phase state with:

```text
f_agg = a_N sum_l rho_l
f_mol = k_N sum_l l rho_l
f_osm = omega_N
```

4. evaluate the full parent-binodal residual.

## Result

Using the fractionation-ratio trend:

```text
trend_max_fit_residual = 2.54727461412e-4
replay_max_abs_residual = 3.05673049823e-3
replay_within_tolerance = True  # tolerance = 4e-3
```

Per-point replay residuals:

```text
d_rho          replay_residual
4.56936668591  8.21940668970e-4
4.95014724307  2.66498553495e-3
5.33092780022  3.05673049823e-3
5.71170835738  1.21368563183e-3
```

## Interpretation

The trend surrogate is thermodynamically consistent because it replays through
the same `F -> mu_l, Pi` phase ledger. But it is not an exact phase-diagram
theory. The dominant `k_N` trend error is multiplied by aggregate length, so a
`2.5e-4` coefficient error becomes a `3e-3` full chemical-potential residual
on the tested length grid.

This gives a sharper next target: replace the empirical quadratic trend with a
reservoir stationarity equation or a more constrained microscopic response
model. A usable phase diagram needs the response functions to be predictive,
not merely fitted branch summaries.

## Verification

```text
python3 -m py_compile src/chromonic/chapter5_residual.py scripts/scan_chapter5_parent_binodal_affine_reservoir_branch.py
PYTHONPATH=src python3 scripts/scan_chapter5_parent_binodal_affine_reservoir_branch.py
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "affine_reservoir_branch"
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "phase_state_from_densities or aggregate_excess or molecular_excess or osmotic_offset or parent_binodal or affine_reservoir or molecular_osmotic or low_order_density_fraction_residual"
```

Results:

- `1 passed, 86 deselected`
- `29 passed, 58 deselected`
