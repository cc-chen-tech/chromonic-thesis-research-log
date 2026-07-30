# Chapter 5 Model Boundary

## Fixed model and target

This package closes evidence only for the **homogeneous, apolar,
axisymmetric WLC--Onsager** model. The baseline controls are `beta=1`, `J=0`,
`d=1`, and `U=0`. Its phase-equilibrium target is the **isotropic/nematic
binodal**; no other phase comparison is part of the declared calculation.
The spinodal is not the binodal: it is only a local-stability threshold, not
the first-order isotropic/nematic coexistence endpoint.

In compact contract form: homogeneous, apolar, axisymmetric WLC--Onsager;
`beta=1`, `J=0`, `d=1`, and `U=0`; isotropic/nematic binodal.

The model uses the WLC tangent propagator with the Onsager second-virial
interaction in the stated homogeneous axisymmetric reduction. The annealed aggregate-length
distribution is summed over every integer `n >= 1`. The parent
control supplies one conserved molecular-density equation. Aggregate lengths
are not quenched independent species, so this is not a multicomponent
quenched-mixture construction.

## Included physics

- Homogeneous, apolar, axisymmetric WLC conformations and the corresponding
  Onsager excluded-volume interaction.
- Annealed aggregate-length statistics, exactly summed over every integer
  `n >= 1`, subject to normalizability of the stated spectral population.
- Isotropic and nematic homogeneous endpoints, their coexistence conditions,
  and the single molecular-density lever relation on an already solved tie
  line.

## Excluded physics and controls

The following are deliberately outside this Chapter 5 closure: Salt, solvent,
counterions, crowding, fitted phase offsets, and phase-selective tail penalties.
No salt-dependent electrostatics, solvent thermodynamics,
counterion partitioning, crowding correction, empirical phase offset, or
phase-selective modification of the aggregate tail may be inferred from these
results.

Spatial structure is also absent: the homogeneous functional supplies no
finite-wavevector kernel and therefore does not select spatially modulated
phases. The scope has no material calibration.

## Claim limits

Exact-in-length refers only to the annealed sum over all positive integer
lengths. It is not a continuum angular theorem. Finite angular bases,
pointwise nonsingular numerical Jacobians, and sampled continuation data do
not establish global uniqueness, a global binodal, or the absence of
disconnected branches. They also do not establish a material-specific phase
diagram or stability against spatially modulated phases.

Every statement in the minimal paper must be read with these inclusions,
exclusions, and numerical-versus-analytic limits; the claim ledger records the
gate attached to each narrower statement.
