# Open Problems From Chapters 1-6

This file turns the thesis's unresolved points into concrete research tasks.

## P1. Close the Onsager Nematic Equations

Thesis location: Chapter 5, especially Sections 5.4 and 5.5.

The thesis derives a polydisperse Onsager excluded-volume formulation but leaves
two questions unresolved:

- What are the useful eigenfunctions or numerical representation of the
  operator acting on the angular distribution?
- How should the coupled self-consistent equations for `H(theta)` and
  `lambda_1` be solved?

Working hypothesis:

The eigenfunction route is not necessary as the first practical step. A direct
orientation-distribution-function iteration on an angular grid or Legendre basis
should close the equations numerically.

Deliverable:

- A single-phase nematic solver producing `n_l`, `f_l(theta)`, order parameter
  `S_l`, average length, and free energy for fixed model parameters.

## P2. Compute I-N Coexistence and Length Fractionation

Thesis location: Chapter 5.3 and 5.5.

The thesis writes separate isotropic and nematic populations, `n_iso,l` and
`n_nem,l`, but does not compute coexistence curves or fractionation.

Working hypothesis:

I-N coexistence should be solved by equality of chemical potentials and osmotic
pressure while preserving global molecular conservation.

Deliverable:

- Binodal curves in a reduced parameter space.
- Coexisting length distributions for isotropic and nematic phases.
- A check that longer aggregates preferentially enter the nematic phase, or a
  clear explanation of when that statement fails.

First scaffold:

- Compute reduced aggregate chemical potentials, osmotic pressure, and
  stationarity residuals for any finite length distribution.
- Compare isotropic and nematic diagnostics without yet claiming coexistence;
  the nonzero residuals define the target for the later binodal/root solve.

## P3. Replace Aligned-Cylinder Mixing Entropy

Thesis location: Chapter 6.

The thesis derives mixing entropy for aligned rigid cylinders and for a less
dilute limit, but not for arbitrarily oriented cylinders coupled to nematic
order.

Working hypothesis:

The practical replacement is not a standalone closed-form entropy. It is a free
energy term that combines orientational entropy, excluded volume, and a
finite-density correction such as Parsons-Lee.

Deliverable:

- A switchable free-energy module:
  - ideal aggregate mixing entropy,
  - aligned-cylinder correction,
  - Parsons-Lee corrected excluded-volume term.

## P4. Add Solvent, Salt, Counterion, and Crowding Effects

Thesis location: Chapter 10 suggested future research, but it affects Chapters
3-6 directly.

The thesis treats stacking energy, excluded volume, and solvent effects mostly
as fixed parameters.

Working hypothesis:

Use effective parameters first, not a full molecular model:

```text
J_eff(T, c_salt, c_crowder)
D_eff(T, c_salt)
kappa_D or q_eff for electrostatic screening
chi_eff for solvent/crowding mixing
```

Deliverable:

- A reduced model showing how phase boundaries move under parameter changes.
- A later calibration layer using literature data or simulation.

## P5. Unify Maier-Saupe and Onsager Contributions

Thesis location: Chapter 5.

The thesis compares Maier-Saupe and Onsager formulations, but real systems may
contain attraction, excluded volume, electrostatic repulsion, and solvent effects
simultaneously.

Working hypothesis:

Start from the Onsager/Parsons-Lee formulation and add an optional
Maier-Saupe-like attraction term as a phenomenological contribution. Keep each
term independently switchable.

Deliverable:

- A unified free-energy interface where terms can be enabled or disabled and
  their effects on average length and transition order can be compared.
