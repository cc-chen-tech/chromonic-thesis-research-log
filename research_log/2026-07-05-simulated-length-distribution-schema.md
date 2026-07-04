# Simulated Length Distribution Schema

The observable pipeline now has a separate entry point for simulated
aggregate-length distributions. This avoids putting trajectory-derived cluster
counts into the scalar average-length target table too early.

## Schema

```text
label
system
model
concentration_wt_percent
temperature_K
cluster_length
cluster_count
frame_start_ns
frame_end_ns
source
notes
```

The file currently committed at
`data/observables/simulated_aggregate_length_distribution_schema.csv` is
header-only. It intentionally contains no numeric distribution rows.

## Loader

The new loader is:

```python
load_simulated_aggregate_length_distribution_csv(path)
```

It accepts header-only schema files and validates real rows when they exist:

- nonempty `label`, `system`, `model`, and `source`,
- nonnegative concentration,
- positive temperature,
- positive integer cluster length,
- positive integer cluster count,
- nonnegative start time,
- end time greater than start time.

## Command

```bash
PYTHONPATH=src python3 scripts/list_simulated_aggregate_length_distribution_schema.py
```

Expected current status:

```text
record_count=0
status=header_only_no_numeric_distribution
```

## Interpretation

This is an interface for future Soft Matter 2020 style CG trajectory analysis,
not a numeric calibration artifact. A numeric row should be added only after an
actual trajectory reproduction, explicit cluster definition, and cluster-count
analysis.

## Summary Helper

Cluster-count records can be converted to a summary with:

```python
summarize_simulated_aggregate_length_distribution(records)
```

The helper requires all rows to share one simulation condition:

```text
label
system
model
concentration_wt_percent
temperature_K
frame_start_ns
frame_end_ns
```

For one condition, it reports:

```text
total_clusters
total_molecules
weighted_average_length
max_cluster_length
```

The command-line summary is:

```bash
PYTHONPATH=src python3 scripts/summarize_simulated_aggregate_length_distribution.py
```

The committed schema is still header-only, so the expected current result is:

```text
record_count=0
summary_status=no_records
```
