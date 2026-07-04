# Simulated Observable Conversion Gate

The simulated distribution pipeline now has an explicit final gate before a
simulation summary can become a scalar calibration observable.

## Rule

A `SimulatedAggregateLengthSummary` can become an `AggregateLengthObservable`
only if the corresponding extraction task is:

```text
status = numeric_target_ready
task_type = simulation_generation
target_observable = aggregate_distribution
```

This preserves the difference between:

```text
simulation protocol mapped
simulated distribution schema exists
simulated distribution rows exist
validated scalar calibration observable exists
```

## Command

```bash
PYTHONPATH=src python3 scripts/check_simulated_summary_observable_gate.py
```

Current expected state:

```text
task_id=generate-soft-matter-cg-distribution
task_status=simulation_protocol_mapped_not_numeric
record_count=0
conversion_status=no_records
```

## Interpretation

The repo now has the mechanics needed to ingest and summarize reproduced
simulation cluster counts, but the current Soft Matter CG source is still not a
numeric calibration target. No scalar average-length row should be added until a
real trajectory or explicit digitized distribution exists and the extraction
task is promoted to `numeric_target_ready`.
