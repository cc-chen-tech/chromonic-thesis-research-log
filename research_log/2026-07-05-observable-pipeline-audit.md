# Observable Pipeline Audit

The aggregate-length calibration step now has three distinct layers:

1. candidate literature or simulation sources,
2. extraction tasks that explain how a source becomes a numeric observable,
3. numeric aggregate-length target CSV rows used by calibration scans.

This note adds a pipeline audit between layers 1 and 2. The audit is deliberately
small: it checks that every registered source has at least one extraction task,
that every extraction task references a registered source, and that only tasks
with `status = numeric_target_ready` are counted as ready for numeric
calibration.

## Command

```bash
PYTHONPATH=src python3 scripts/audit_length_observable_pipeline.py
```

## Current Result

```text
length_observable_pipeline_audit
candidate_file=data/observables/literature_length_source_candidates.csv
task_file=data/observables/length_extraction_tasks.csv

source_count=3
task_count=3
numeric_ready_task_count=0
pending_task_count=0
sources_without_tasks=
tasks_without_sources=
has_orphans=False
```

## Interpretation

The current post-2019 source list is covered by extraction tasks, but no task is
yet marked as a numeric target. The DSCG/D2O source has been inspected and
marked `extracted_not_numeric`, because it constrains solvent/counterion
physics rather than direct average aggregate length. The Mrad crowding source
has been mapped to a future `chi_eff(c_PEG)` or phase-separation morphology
control, not to `<l>`. The Soft Matter 2020 CG source has been mapped as a
simulation protocol and phase-constraint source; it still needs trajectory
reproduction and cluster analysis before producing numeric aggregate-length
rows. The scenario length targets remain useful for algorithmic calibration
tests, while the post-2019 literature sources no longer have unmapped extraction
tasks.
