# Bounded Gauge-Free Aggregate Corrections

## Question

The unconstrained gauge-free power-law scan showed that strong cubic curvature
can locally move the low-order residual, but extrapolating to its fitted zero
collapses the aggregate distribution to nearly monomeric length. This note asks
whether bounded gauge-free curvature can reduce the residual while preserving a
plausible length distribution.

## Implementation

Add:

```text
bounded_gauge_free_power_law_log_factors(
    lengths,
    exponent,
    max_abs_log_factor,
)
```

The helper removes the affine `span{1,l}` component from `l^p`, then rescales
the remaining nonlinear shape so:

```text
max_l |external_log_factor_l| = max_abs_log_factor
```

Affine shapes such as `p=0` or `p=1` become zero after gauge removal.

## Command

```bash
PYTHONPATH=src python3 scripts/scan_bounded_gauge_free_corrections.py
```

## Output

```text
bounded_gauge_free_correction_scan
baseline_concentration=2.000000 lmax=5

exponent	max_abs_log_factor	converged	outer_iterations	nem_average_length	log_factor_min	log_factor_max	constant_coeff	linear_coeff	projection_residual
2.000000	0.000000	True	28	3.905767968335	0.000000000000	0.000000000000	0.000000066196	1.807325596854	6.724958367954e-09
2.000000	0.500000	True	28	3.991897110392	-0.500000000000	0.500000000000	0.000000072562	1.736625020933	1.281433825717e-08
2.000000	1.000000	True	28	3.885898230864	-1.000000000000	1.000000000000	0.000000095139	1.662859184251	2.256194941985e-08
2.000000	1.500000	True	30	3.550977912185	-1.500000000000	1.500000000000	0.000000057383	1.601230528106	1.290259632469e-08
2.000000	2.000000	True	35	2.889296168468	-2.000000000000	2.000000000000	0.000000049069	1.593911310854	4.694877375755e-09
3.000000	0.000000	True	28	3.905767968335	0.000000000000	0.000000000000	0.000000066196	1.807325596854	6.724958367954e-09
3.000000	0.500000	True	28	4.011997791246	-0.468750000000	0.500000000000	0.000000071098	1.736361573107	1.183527986726e-08
3.000000	1.000000	True	28	3.968161685818	-0.937500000000	1.000000000000	0.000000085405	1.658175791626	1.996556875383e-08
3.000000	1.500000	True	29	3.760210252671	-1.406250000000	1.500000000000	0.000000069203	1.583498463318	2.233991924783e-08
3.000000	2.000000	True	31	3.363674905207	-1.875000000000	2.000000000000	0.000000057456	1.526972576207	1.305774954830e-08

small_cap_linear_fits
exponent	intercept	slope	estimated_zero_cap	max_fit_residual
2.000000	1.807836473647	-0.144466412603	12.513887768647	1.021753586955e-03
3.000000	1.808529223143	-0.149149805228	12.125588902891	2.407252578120e-03
```

## Interpretation

Bounding the gauge-free nonlinear correction prevents the immediate collapse
seen in the unconstrained extrapolation, but bounded curvature alone still does
not close the residual. For caps up to `2`:

```text
best linear coefficient ~= 1.526972576207
baseline linear coefficient ~= 1.807325596854
```

The small-cap linear fits estimate zero near:

```text
max_abs_log_factor ~= 12
```

which is far outside the bounded regime and consistent with the earlier
collapse. This narrows the closure design: a physically admissible nonlinear
aggregate correction cannot be just one bounded gauge-free power-law shape. The
next model should combine bounded curvature with another calibrated mechanism,
such as solvent/crowding/electrostatic dependence or a separate length-scale
renormalization.
