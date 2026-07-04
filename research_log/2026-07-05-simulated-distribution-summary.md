# Simulated Distribution Summary Helper

The simulated aggregate-length distribution schema now has a summary helper.
This is still not a numeric literature artifact: the committed schema remains
header-only. The helper exists so future reproduced trajectory data can be
summarized in a consistent, auditable way.

## Helper

```python
summarize_simulated_aggregate_length_distribution(records)
```

Input rows must share one simulation condition:

```text
label, system, model, concentration_wt_percent, temperature_K,
frame_start_ns, frame_end_ns
```

The helper reports:

```text
total_clusters = sum(cluster_count)
total_molecules = sum(cluster_length * cluster_count)
weighted_average_length = total_molecules / total_clusters
max_cluster_length = max(cluster_length)
```

## Command

```bash
PYTHONPATH=src python3 scripts/summarize_simulated_aggregate_length_distribution.py
```

Current expected output:

```text
record_count=0
summary_status=no_records
```

## Interpretation

This creates a bridge from future cluster-count distributions to scalar
diagnostics, while keeping the raw distribution as the primary artifact. The
weighted average length can later feed calibration only after real simulation or
digitized distribution rows are present.

## Observable Conversion Gate

The final conversion to a scalar `AggregateLengthObservable` is:

```python
simulated_summary_to_aggregate_length_observable(
    summary,
    task,
    phase,
    uncertainty,
    notes,
)
```

The helper refuses conversion unless the extraction task is:

```text
status = numeric_target_ready
task_type = simulation_generation
target_observable = aggregate_distribution
```

The gate command is:

```bash
PYTHONPATH=src python3 scripts/check_simulated_summary_observable_gate.py
```

The current committed schema has no distribution rows, and the Soft Matter task
is still non-numeric, so the expected current result is:

```text
task_status=simulation_protocol_mapped_not_numeric
record_count=0
conversion_status=no_records
```
