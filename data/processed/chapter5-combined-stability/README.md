# Chapter 5 Combined Stability Atlas

This directory stores the machine-readable finite-modal stability atlas for
the exact-length annealed-WLC model with independent Onsager and Maier--Saupe
controls.

Regenerate the authoritative artifacts from the repository root with:

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_combined_stability.py --mode full \
  --json data/processed/chapter5-combined-stability/atlas.json \
  --csv data/processed/chapter5-combined-stability/atlas.csv
```

The JSON document has schema version 1 and records the model parameters, git
commit, generation time, cutoff-consistency gate, bounded claim flags, and the
same rows written to CSV. Each row contains:

- `maximum_degree`: retained full-sphere harmonic cutoff;
- `onsager_scale`, `maier_saupe_strength`: independent raw controls;
- `label`: fail-closed finite-modal classification;
- `spinodal_*`: an adjacent sampled isotropic `P2` curvature bracket, or
  `null` values when no bracket was found;
- `higher_mode_preempted`, `minimum_sampled_higher_curvature`: whether a
  retained higher even degree became negative while `P2` was still positive,
  and the lowest higher-sector curvature on the declared density schedule;
- `p2_curvature`, `higher_degree_minimum`, and `hessian_step_difference`:
  fixed-mass angular diagnostics at the recorded reference density;
- `onsager_softening`, `maier_saupe_softening`, and
  `maier_saupe_fraction`: paired-ablation mechanism attribution;
- `coexistence_closed`: whether equal multiplier, equal pressure, both tails,
  and both endpoint stability gates close;
- `coexistence_*`, `nematic_minimum_curvature`, and the two pressure
  derivatives: endpoint densities, thermodynamic residuals, angular curvature,
  and mechanical-stability evidence when a tie line is present;
- `finite_modal`: scope of the numerical result;
- `continuum_full_sphere`, `finite_wavevector_stability`, and
  `global_phase_selection`: broader claims that remain false.

The atlas distinguishes a local spinodal, a locally stable homogeneous phase,
sampled free-energy preference, and candidate coexistence. It does not certify
an unsampled global minimum or a spatially modulated stability theorem.
