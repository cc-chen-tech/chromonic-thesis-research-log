# Literature Length-Observable Source Candidates

## Question

The observable calibration pipeline can already consume numeric average
aggregate-length targets, but the scenario rows are synthetic. This note records
post-2019 literature or simulation sources that may support future targets
without pretending that they already provide a directly usable `<l>`.

## Candidate File

```text
data/observables/literature_length_source_candidates.csv
```

## Command

```bash
PYTHONPATH=src python3 scripts/list_length_observable_source_candidates.py
```

## Output

```text
length_observable_source_candidates
candidate_file=data/observables/literature_length_source_candidates.csv

label	system	method	observable_kind	extraction_status	is_direct_average_length	source_url
dscg_d2o_2024	DSCG	SAXS/NMR	correlation_length	not_direct_average_length	False	https://arxiv.org/abs/2409.05097
mrad_2023_crowding	LCLC	crowding_model	aggregation_trend	not_direct_average_length	False	https://arxiv.org/abs/2110.15445
soft_matter_2020_cg	chromonic_mesogen	coarse_grained_simulation	aggregate_distribution	extractable_from_simulation	False	https://pubs.rsc.org/en/content/articlehtml/2020/sm/d0sm01157f
```

## Interpretation

The three sources are useful, but they are not all directly usable numeric
targets:

```text
dscg_d2o_2024:
  Useful for solvent/counterion calibration through SAXS/NMR structural
  information, but currently marked as correlation-length information rather
  than average aggregate length.

mrad_2023_crowding:
  Useful for adding a crowding/free-energy mechanism, but it is a model source
  rather than a direct stack-length measurement.

soft_matter_2020_cg:
  Useful as a simulation route to aggregate-length distributions. The target
  should come from generated/extracted simulation data, not from assuming a
  number.
```

This keeps the data discipline clear: only direct or extracted numeric targets
belong in `example_aggregate_length_targets.csv`-style calibration files. Other
papers remain candidate sources until a reproducible extraction step is added.
