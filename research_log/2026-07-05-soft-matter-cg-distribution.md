# Soft Matter CG Distribution Routing

The Soft Matter 2020 CG source was inspected as the final post-2019 observable
candidate in the current list.

## Routing Decision

Use it as:

```text
simulation protocol + phase validation constraint
```

Do not use it as:

```text
ready numeric average aggregate length
```

## Extracted Pieces

The paper gives a practical route for TP6EO2M simulations:

- HFM models can self-assemble stacks but overbind and have transferability
  issues.
- MARTINI 3 models, especially N1a, better transfer to high-concentration
  nematic and hexagonal phase checks.
- Large simulations form stacks, but clean nematic formation is slow without
  alignment or shear.
- Preassembled column simulations reproduce concentration-dependent N and M
  phases, but effectively model very long stacks instead of a finite stack-size
  distribution.

## Consequence For The Repo

This closes the current observable-source extraction queue. All three
post-2019 sources are now routed:

```text
DSCG/D2O -> solvent/counterion constraint
Mrad crowding -> chi_eff(c_PEG) / phase-separation constraint
Soft Matter CG -> simulation protocol / phase validation constraint
```

The next implementation target should be a schema for simulated aggregate-length
distributions, not a fabricated numeric target row.
