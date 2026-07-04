# DSCG D2O Structure Extraction Note

Source: <https://arxiv.org/abs/2409.05097>

Task: `extract-dscg-d2o-structure`

## Question

Can the 2024 DSCG solvent-isotope paper provide a numeric average aggregate
length `<l>` for the Chapter 5 calibration target?

## Extraction Result

Status: `extracted_not_numeric`

Do not add this source to `example_aggregate_length_targets.csv` or any other
numeric average-length calibration table yet.

The paper reports X-ray structural measures and 23Na NMR counterion binding. The
usable constraints are:

- D2O-DSCG has a nematic-isotropic transition temperature about 5 C higher than
  H2O-DSCG.
- SAXS/WAXD analysis gives inter-aggregate distance `D`, inter-aggregate
  correlation length `xi_D`, inter-molecular distance `d`, and intra-aggregate
  or inter-molecular correlation length `xi_d`.
- The D2O substitution leaves `xi_d` and `D` with no noticeable solvent
  difference, which the authors interpret as similar aggregate lengths.
- D2O increases the inter-aggregate correlation length `xi_D` by about 20%
  across the measured concentrations.
- 23Na FT-NMR suggests about 10% more bound Na+ on D2O-DSCG aggregates, so the
  aggregates are effectively less charged.

## Model Routing

This source should constrain solvent/counterion effective parameters, not the
average aggregate-length target:

```text
D2O effect -> q_eff or electrostatic screening / counterion binding
          -> inter-aggregate correlation and phase stability
          -> not direct <l>
```

For the current repo model, route this source into later solvent/electrostatic
controls such as:

- effective aggregate charge `q_eff`,
- Debye/Bjerrum/electrostatic excluded-volume corrections,
- solvent-dependent transition-temperature or phase-stability checks,
- possible priors that D2O should not strongly increase the model average
  aggregate length relative to H2O at matched DSCG concentration.

## Follow-Up Needed

A numeric `<l>` row would require an explicit conversion from an intra-aggregate
correlation length or independent stack-length measurement to the model's
dimensionless aggregate length. This paper, as inspected here, does not provide
that conversion.
