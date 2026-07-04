# Length Observable Extraction Tasks

## Question

Candidate sources are now tracked separately from numeric observable targets.
This note adds the next bridge: an explicit task list describing what must be
done before a source can become a numeric aggregate-length calibration row.

## Task File

```text
data/observables/length_extraction_tasks.csv
```

## Command

```bash
PYTHONPATH=src python3 scripts/list_length_extraction_tasks.py
```

## Output

```text
length_observable_extraction_tasks
task_file=data/observables/length_extraction_tasks.csv

task_id	source_label	task_type	status	target_observable	is_numeric_target_ready	expected_artifact	next_action
extract-dscg-d2o-structure	dscg_d2o_2024	figure_table_extraction	pending	average_length_or_proxy	False	derived observable csv	Inspect SAXS/X-ray figures and supplementary data for a length scale convertible to aggregate length.
extract-mrad-crowding-map	mrad_2023_crowding	model_mapping	pending	crowding_parameter_or_length_trend	False	model-mapping note	Map the paper's crowding/aggregation variables onto this repo's external log-factor or length-target controls.
generate-soft-matter-cg-distribution	soft_matter_2020_cg	simulation_generation	pending	aggregate_distribution	False	simulated aggregate-length csv	Reproduce or approximate the CG aggregation setup and summarize the aggregate length distribution.
```

## Interpretation

The calibration pipeline now has three distinct layers:

```text
candidate source -> extraction task -> numeric observable target
```

The current tasks are deliberately conservative:

```text
dscg_d2o_2024:
  Inspect SAXS/X-ray figures and supplementary data. A number can enter the
  calibration file only if the conversion from structural length scale to model
  average aggregate length is explicit.

mrad_2023_crowding:
  Map the crowding model variables to the repo's external correction controls.
  This may produce a mechanism constraint, not a direct length target.

soft_matter_2020_cg:
  Reproduce or approximate the coarse-grained aggregation setup and summarize
  the simulated aggregate-length distribution.
```

No task is marked `numeric_target_ready`. That is the key data-discipline rule:
the calibration code should not consume literature candidates until extraction
or simulation produces an auditable numeric target.
