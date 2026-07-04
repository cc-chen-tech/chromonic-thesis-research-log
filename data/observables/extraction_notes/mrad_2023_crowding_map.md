# Mrad 2023 Crowding Map Extraction Note

Source: <https://arxiv.org/abs/2110.15445>

Task: `extract-mrad-crowding-map`

## Question

Can the Mrad et al. crowding model provide a numeric average aggregate length
`<l>` for the Chapter 5 calibration target, or should it be routed as a
mechanism constraint?

## Extraction Result

Status: `model_mapped_not_numeric`

Do not add this source to numeric aggregate-length calibration tables.

The paper models LCLC aggregation and PEG-induced clustering with a total energy
made of:

```text
E = E_bending + E_surface + E_FH
```

where the Flory-Huggins part is governed by a chromonic volume fraction `phi`,
lattice sizes `N1`, `N2`, and interaction parameter `chi`:

```text
H(phi) = (1/N1) phi log(phi)
       + (1/N2) (1 - phi) log(1 - phi)
       + chi phi (1 - phi)
```

The paper's phase-separation condition is controlled by `chi > chi_c`. For the
large chromonic lattice size case, the useful approximation is:

```text
chi_app = 1/2 + 1/sqrt(N1)
```

For `N1 = 100` and `N2 = 1`, the paper reports a critical value around
`chi_c = 0.605`, with `chi_app = 0.6`. Its PEG simulations explore effective
values near:

```text
chi = chi_app + 0.320 = 0.920
chi = chi_app + 0.355 = 0.955
```

The PEG experimental table fixes DSCG concentration at `0.34 mol/Kg` and varies
PEG over approximately `0.011` to `0.019 mol/Kg`, reporting torus inner and
outer radii rather than stack-length distributions.

## Model Routing

This source should enter the repo through a solvent/crowding mechanism control,
not through `<l>`:

```text
c_PEG -> chi_eff(c_PEG)
      -> Flory-Huggins phase-separation tendency
      -> columnar/toroidal morphology constraint
      -> not direct average aggregate length
```

Useful future controls:

- `chi_eff`: effective Flory-Huggins incompatibility or crowding parameter.
- `phase_separation_margin = chi_eff - chi_c`.
- `gamma = surface_energy / bending_energy` for morphology diagnostics.
- `kappa_eff` and `sigma_eff` as coarse morphology controls.
- A sign constraint that increasing PEG should move the model toward stronger
  phase separation and columnar/toroidal aggregation at fixed DSCG
  concentration.

## Relation To Current Chapter 5 Closure

The current Chapter 5 solver is a length-polydisperse nematic model, while this
paper targets I+C phase separation and toroidal columnar clusters. Therefore the
best immediate use is not a numeric length observable. It is a design constraint
for the next solvent/crowding layer:

1. add a `chi_eff` control separate from stacking energy `J`,
2. use `chi_eff - chi_c` as a phase-separation diagnostic,
3. only couple it to length distribution after defining how crowding changes
   stacking, excluded volume, or external nonlinear log factors.

## Follow-Up Needed

Before implementing a numerical `chi_eff` scan, decide whether the first
crowding scaffold should:

1. add `chi_eff` as a phase-separation diagnostic only, or
2. convert `chi_eff - chi_c` into an external aggregate log-factor shape, or
3. add a separate two-phase Flory-Huggins free-energy term outside the current
   Chapter 5 length/ODF fixed point.

The most conservative next step is option 1, because it preserves the distinction
between nematic length calibration and I+C morphology constraints.
