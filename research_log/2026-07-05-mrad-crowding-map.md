# Mrad Crowding Map

The Mrad et al. crowding source was inspected as the second post-2019 observable
candidate. It does not provide a direct average aggregate length for the current
Chapter 5 calibration table.

## Routing Decision

Use it as a mechanism constraint:

```text
c_PEG -> chi_eff(c_PEG) -> phase-separation margin -> morphology constraint
```

Do not use it as:

```text
c_PEG -> numeric <l>
```

## Extracted Model Pieces

The relevant free-energy structure is:

```text
E = E_bending + E_surface + E_FH
```

with a Flory-Huggins density controlled by `phi`, `N1`, `N2`, and `chi`.
The paper uses `N1 = 100`, `N2 = 1`, and identifies a critical `chi` near
`0.605`. The reported PEG fitting examples use effective values around `0.920`
and `0.955`.

## Consequence For The Repo

This closes the `extract-mrad-crowding-map` task as `model_mapped_not_numeric`.
The immediate next code-facing target is a small `chi_eff` diagnostic layer,
before using crowding to alter the aggregate length free energy.
