# Calibration Target-Length Map

## Question

The constrained calibration objective showed that the preferred correction
changes when the target average aggregate length changes. This note makes that
dependence explicit by sweeping possible observed nematic average lengths.

The same candidate basis is used as before:

```text
bounded cubic curvature + signed saturating finite-length correction
```

The score is the dimensionless residual-plus-length objective from the previous
note, with:

```text
target_linear_coeff = 0
linear_scale = baseline linear coefficient
length_tolerance = 0.5
length_weight = 1
projection_weight = 0
```

## Command

```bash
PYTHONPATH=src python3 scripts/scan_calibration_target_length_map.py
```

## Output

```text
calibration_target_length_map
baseline_concentration=2.000000 lmax=5 power_exponent=3.000000
length_tolerance=0.500000000000
linear_scale=1.807325596854

target_average_length	best_label	power_cap	screening_length	saturating_signed_cap	nem_average_length	linear_coeff	linear_error	length_error	total_score	projection_residual
2.800000000000	saturating_only	0.000000000000	8.000000000000	-2.000000000000	2.840801536329	1.620950946343	0.896878210083	0.081603072658	0.811049585188	3.553010330393e-09
2.900000000000	saturating_only	0.000000000000	8.000000000000	-2.000000000000	2.840801536329	1.620950946343	0.896878210083	-0.118396927342	0.818408356125	3.553010330393e-09
3.000000000000	combined	1.000000000000	2.000000000000	-1.000000000000	3.077616101923	1.597096792425	0.883679617666	0.155232203845	0.804986703788	5.835509409025e-09
3.100000000000	combined	1.000000000000	8.000000000000	-1.000000000000	3.130641300094	1.565458984013	0.866174300158	0.061282600189	0.754013475341	5.106597367188e-09
3.200000000000	combined	1.000000000000	8.000000000000	-1.000000000000	3.130641300094	1.565458984013	0.866174300158	-0.138717399811	0.769500435265	5.106597367188e-09
3.300000000000	bounded_cubic	2.000000000000	2.000000000000	0.000000000000	3.363674905207	1.526972576207	0.844879627038	0.127349810414	0.730039558397	1.305774954830e-08
3.400000000000	bounded_cubic	2.000000000000	2.000000000000	0.000000000000	3.363674905207	1.526972576207	0.844879627038	-0.072650189586	0.719099634231	1.305774954830e-08
3.500000000000	bounded_cubic	2.000000000000	2.000000000000	0.000000000000	3.363674905207	1.526972576207	0.844879627038	-0.272650189586	0.788159710066	1.305774954830e-08
3.600000000000	bounded_cubic	2.000000000000	2.000000000000	0.000000000000	3.363674905207	1.526972576207	0.844879627038	-0.472650189586	0.937219785900	1.305774954830e-08
3.700000000000	saturating_only	0.000000000000	2.000000000000	-1.000000000000	3.829847541150	1.694776162131	0.937725977589	0.259695082300	0.946771544815	2.258742903827e-08
3.800000000000	saturating_only	0.000000000000	8.000000000000	-1.000000000000	3.871141710534	1.671807105704	0.925017112918	0.142283421069	0.875901231101	2.253315578571e-08
3.900000000000	saturating_only	0.000000000000	8.000000000000	-1.000000000000	3.871141710534	1.671807105704	0.925017112918	-0.057716578931	0.858987862674	2.253315578571e-08
4.000000000000	combined	2.000000000000	2.000000000000	1.000000000000	4.073180037070	1.621616551303	0.897246491792	0.146360074139	0.826472538335	2.315012714860e-08
```

## Interpretation

The preferred correction mechanism changes across the possible observed length
range:

```text
target <l> = 2.8-2.9 -> saturating_only, negative cap 2
target <l> = 3.0-3.2 -> combined, power_cap 1 and negative saturating
target <l> = 3.3-3.6 -> bounded_cubic, power_cap 2
target <l> = 3.7-3.9 -> saturating_only, negative cap 1
target <l> = 4.0     -> combined, power_cap 2 and positive saturating
```

This makes the next requirement concrete: before claiming a physical closure,
the model needs an actual length observable. A SAXS/NMR/MD-derived average
aggregate length would select a region of this map and decide whether the
effective correction should be interpreted more like bounded nonlinear
curvature, finite-length/screened saturation, or a combination.
