# Observable Length Calibration Pipeline

## Question

The target-length map showed that the preferred correction mechanism depends on
the observed nematic average aggregate length. This note adds the data path
needed for that next step: load aggregate-length targets from a CSV file and
map each target onto the best correction candidate.

The example CSV rows are explicitly synthetic scenarios, not literature
measurements:

```text
data/observables/example_aggregate_length_targets.csv
```

## CSV Schema

```text
label,system,method,phase,average_length,uncertainty,source,notes
```

The current loader requires positive `average_length`, optional positive
`uncertainty`, and keeps method/source metadata so future SAXS, NMR, or MD
targets can be audited.

## Command

```bash
PYTHONPATH=src python3 scripts/scan_observable_length_calibration.py
```

## Output

```text
observable_length_calibration_scan
observable_file=data/observables/example_aggregate_length_targets.csv
default_length_tolerance=0.500000000000
linear_scale=1.807325596854
note=example rows are synthetic scenarios, not literature measurements

observable_label	system	method	phase	target_average_length	length_tolerance	best_label	power_cap	screening_length	saturating_signed_cap	nem_average_length	linear_coeff	total_score	projection_residual	source
short_scenario	DSCG	scenario	nematic	3.000000000000	0.500000000000	combined	1.000000000000	2.000000000000	-1.000000000000	3.077616101923	1.597096792425	0.804986703788	5.835509409025e-09	scenario
mid_scenario	DSCG	scenario	nematic	3.500000000000	0.500000000000	bounded_cubic	2.000000000000	2.000000000000	0.000000000000	3.363674905207	1.526972576207	0.788159710066	1.305774954830e-08	scenario
long_scenario	DSCG	scenario	nematic	3.900000000000	0.500000000000	saturating_only	0.000000000000	8.000000000000	-1.000000000000	3.871141710534	1.671807105704	0.858987862674	2.253315578571e-08	scenario
```

## Interpretation

The pipeline now separates three things that were previously mixed together:

```text
observable target -> calibration score -> correction mechanism
```

For the synthetic scenario rows:

```text
short target <l>=3.0 -> combined correction
mid target <l>=3.5   -> bounded cubic correction
long target <l>=3.9  -> saturating-only correction
```

The next research step is to replace the scenario rows with actual literature
or simulation-derived targets. The code path is ready for measured SAXS/NMR
average stack lengths or MD/CG aggregate-length distributions summarized as an
average length with uncertainty.
