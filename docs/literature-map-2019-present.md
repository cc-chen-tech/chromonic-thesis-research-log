# Literature Map: 2019-Present

This map records how post-2019 work can help resolve the open problems from the
thesis. It is a working map, not a complete review.

## Self-Assembly-Driven Nematic Theory

### De Michele et al., 2019

Topic:

Revised theory of self-assembly-driven nematic liquid crystals using
polydisperse aggregates, orientational entropy, and Parsons-Lee-type corrections.

Use in this project:

- Modernize the Chapter 5 Onsager free energy.
- Compare thesis scaling assumptions against Parsons-Lee-corrected theory.
- Provide a benchmark for single-phase nematic solutions and phase boundaries.

Link:

https://cristiano-de-michele.netlify.app/publication/de-michele-20192003/de-michele-20192003.pdf

## Orientation Distribution Function Solvers

### Berger, 2024

Topic:

Natural iteration schemes for calculating orientation distribution functions of
rodlike particles under Onsager-type free energies.

Use in this project:

- Replace the unresolved eigenfunction problem in Chapter 5 with a stable
  numerical ODF iteration.
- Use angular grids or Legendre expansions for `f_l(theta)`.

Links:

- https://pubs.rsc.org/en/content/articlehtml/2024/cp/d4cp02217c
- https://github.com/AlanBerger/R-code-for-calculating-orientation-distribution-functions-for-rodlike-particles

## Crowding and Aggregation

### Mrad et al., 2023

Topic:

Aggregation phenomena in lyotropic chromonic liquid crystals using mixing,
elastic, and surface terms, including crowding/condensing-agent effects.

Use in this project:

- Add a solvent/crowding term to the free energy.
- Interpret PEG-like additives through effective parameters.

Links:

- https://www.sciencedirect.com/science/article/abs/pii/S1007570423000576
- https://arxiv.org/abs/2110.15445

## Solvent and Counterion Effects

### DSCG Solvent Isotope Work, 2024-2025

Topic:

D2O changes DSCG aggregation, counterion binding, and nematic-isotropic
transition behavior.

Use in this project:

- Treat `J`, effective diameter, charge, and screening length as
  solvent-dependent.
- Avoid assuming that solvent only changes volume fraction.

Link:

https://arxiv.org/abs/2409.05097

## Molecular and Coarse-Grained Simulation

### Soft Matter, 2020, coarse-grained chromonic simulation

Topic:

Bottom-up and top-down coarse-grained models for chromonic mesogens and their
self-assembly/mesophase formation.

Use in this project:

- Estimate stacking free energy and aggregate-length distributions.
- Compare simulated aggregate distributions with the Chapter 3 theory.

Link:

https://pubs.rsc.org/en/content/articlehtml/2020/sm/d0sm01157f

### Crystals, 2022, molecular simulation review

Topic:

Review of molecular simulations of liquid crystals, including challenges for
chromonic systems and opportunities for coarse graining and machine learning.

Use in this project:

- Guide parameter-calibration strategy.
- Separate what should be simulated from what can be fit phenomenologically.

Link:

https://www.mdpi.com/2073-4352/12/5/685

## Phenomenological Models

### Chromonic phenomenological model review, 2025

Topic:

Recent continuum and phenomenological models for chromonic liquid crystals,
including tactoids, toroids, defects, and confinement.

Use in this project:

- Later-stage extension after phase coexistence is numerically stable.
- Connect microscopic aggregate theory to mesoscopic morphology.

Link:

https://arxiv.org/abs/2509.03266
