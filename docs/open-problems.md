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

The useful analytic eigenfunctions of the bare `|sin gamma|` kernel are
spherical harmonics, reducing to Legendre modes in the uniaxial ansatz. The
nematic instability channel is `P_2(cos theta)`. This does not by itself solve
the thesis model, because `H(theta)` is coupled nonlinearly to the length
distribution and to `lambda_1`.

Deliverable:

- A single-phase nematic solver producing `n_l`, `f_l(theta)`, order parameter
  `S_l`, average length, and free energy for fixed model parameters.
- A theory log deriving the finite residual for `H(mu_i)` and `lambda_1`, then
  its linearization around the isotropic state.

Current progress:

- `research_log/2026-07-05-chapter5-onsager-theory-closure.md` rewrites the
  Section 5.4 and 5.5 equations as finite residual systems.
- `research_log/2026-07-05-onsager-kernel-linearization.md` fixes the
  half-range kernel normalization and records `Kbar[P_2] = -pi / 32 P_2`.
- `research_log/2026-07-05-chapter5-p2-residual-linearization.md` linearizes
  the definition-consistent single-phase residual and gives the first
  length-moment bifurcation condition `d rho pi m_2 / 16 = 1`.
- `research_log/2026-07-05-chapter5-p2-isotropic-gain-check.md` turns that
  condition into a numerical isotropic-branch diagnostic that reports
  `alpha`, `H_0`, `m_1`, `m_2`, and `P_2` gain.
- `research_log/2026-07-05-chapter5-critical-p2-threshold.md` solves the
  critical excluded-volume scale where the isotropic branch reaches
  `P_2` gain equal to one.
- `research_log/2026-07-05-chapter5-p2-linearized-update-benchmark.md`
  converts the critical point into a below/above-threshold linearized update
  regression benchmark.
- `research_log/2026-07-05-chapter5-residual-jacobian-p2-check.md`
  implements the finite residual evaluator and verifies that its numerical
  `P_2` Jacobian matches the analytic length-moment gain.
- `research_log/2026-07-05-chapter5-first-fixed-point-step.md` adds the
  first damped nonlinear fixed-point step, solving `beta lambda_1` from the
  scalar residual at each field update and checking that a small `P_2`
  perturbation contracts below the critical excluded-volume scale and expands
  above it.
- `research_log/2026-07-05-chapter5-fixed-point-multistep.md` iterates the
  same closed map for 40 steps and records that the field anisotropy contracts
  below the `P_2` threshold and grows above it.
- `research_log/2026-07-05-chapter5-root-branch.md` solves the full finite
  residual at one above-critical nonconstant point, closing `H(mu)` and
  `beta lambda_1` simultaneously to residual tolerance.
- `research_log/2026-07-05-chapter5-branch-continuation.md` traces a short
  above-critical nonconstant branch by natural continuation in `d rho`.
- `research_log/2026-07-05-chapter5-branch-free-energy.md` adds a reduced
  single-phase free-energy component diagnostic for matching isotropic and
  nematic branch points.
- `research_log/2026-07-05-chapter5-coexistence-residual.md` builds the first
  explicit I-N coexistence residual scaffold with phase density, pressure,
  global conservation, phase fraction, and low-order chemical-potential
  projection targets.
- `research_log/2026-07-05-chapter5-low-order-coexistence-root.md` closes the
  first low-order coexistence targets by introducing an explicit linear
  length-shift control for the nematic aggregate chemical potential.
- `research_log/2026-07-05-chapter5-nematic-length-penalty.md` replaces the raw
  shift interface with a named `nematic_length_penalty` correction object,
  recording the required length-proportional scale while keeping the surrogate
  boundary explicit.
- `research_log/2026-07-05-chapter5-parsons-lee-length-penalty.md` tests a
  finite-density Parsons-Lee quadratic length penalty against that target:
  it matches the low-order linear scale but leaves a measurable high-order
  length-curvature residual.
- `research_log/2026-07-05-chapter5-parsons-lee-scaled-branch.md` wires a
  Parsons-Lee excluded-volume scale into the Chapter 5 residual/free-energy
  closure itself and shows that the matched scale changes the branch only
  weakly, motivating the full density-derivative term.
- `research_log/2026-07-05-chapter5-parsons-lee-density-derivative.md`
  implements the first `F_Onsager G'(phi) d phi / d n_l` chemical-potential
  scaffold and finds that, under the current reduced sign convention, it gives
  a linear length shift opposite in sign to the required positive nematic
  penalty.
- `research_log/2026-07-05-chapter5-unified-free-energy-sign-ledger.md`
  records the current coexistence residual sign convention and identifies
  solvent/counterion/crowding or phase-dependent effective stacking as the
  most direct candidates for the required positive nematic length penalty.
- `research_log/2026-07-05-chapter5-screened-crowding-penalty.md` implements
  the first explicitly positive screened solvent/counterion/crowding-style
  penalty. It matches the required low-order positive length scale but leaves a
  measurable high-order curvature residual.
- `research_log/2026-07-05-chapter5-screened-crowding-scan.md` scans screening
  length and shows that larger screening lengths reduce high-order curvature
  while preserving the positive low-order target, approaching the linear
  length-penalty surrogate.
- `research_log/2026-07-05-chapter5-positive-penalty-family-comparison.md`
  compares linear, screened, and surface-like positive nematic penalties on
  the same coexistence target. The linear penalty is the exact numerical
  closure baseline; the best tested physical-shape candidate is the large
  screening-length family, while surface-like sublinear powers leave larger
  curvature residuals.
- `research_log/2026-07-05-chapter5-positive-penalty-switch.md` moves the
  positive correction families into the coexistence residual interface itself.
  Linear, screened, and surface-like corrections can now be applied as named
  switches while separately reporting low-order projection closure and
  remaining length-resolved curvature.
- `research_log/2026-07-05-chapter5-positive-penalty-branch-scan.md`
  continues the switched residual diagnostic across several above-critical
  branch points. In the fixed-density/fixed-fraction scaffold, the required
  positive length penalty grows along the branch and the nematic mean length
  stays above the isotropic mean length, while screened and surface-like
  physical-shape residual curvature grows with branch strength.
- `research_log/2026-07-05-chapter5-density-fraction-family.md` attempts the
  next density/fraction root step and shows why the current reduced pressure
  scaffold is underdetermined: with `Pi = aggregate_density`, pressure equality
  fixes equal aggregate densities, while phase fraction remains a free
  parameter that only changes the implied total molecular density.
- `research_log/2026-07-05-chapter5-density-fraction-residual.md` makes the
  low-order density/fraction root vector explicit:
  pressure equality, global conservation, phase-fraction admissibility, and the
  constant/linear chemical-potential projections. It confirms that the ideal
  pressure scaffold has a continuum of near-zero residuals rather than an
  isolated binodal root.
- `research_log/2026-07-05-chapter5-nonideal-pressure-hook.md` adds the first
  non-ideal pressure hook `Pi(rho) = rho + a rho^2` to that explicit residual
  vector. It changes pressure residuals for unequal aggregate densities, but it
  does not by itself break the equal-density zero family because no matching
  chemical-potential contribution has been added yet.
- `research_log/2026-07-05-chapter5-thermodynamic-excess-hook.md` adds the
  matching chemical-potential contribution from `f_ex(rho) = a rho^2`, verifying
  `mu_ex = 2 a rho` and `Pi_ex = a rho^2` in the residual vector. This makes
  the non-ideal hook thermodynamically consistent, but a scalar
  aggregate-density-only term still cannot select phase fraction on the
  equal-density family.

Next step:

- Add a phase-structured non-ideal term to the same residual vector: it must
  depend on orientation, length distribution, finite-density excluded-volume
  content, solvent/counterion environment, or another quantity that differs
  between isotropic and nematic phases at equal aggregate density. A scalar
  aggregate-density-only free energy is thermodynamically consistent but still
  leaves the phase-fraction continuum.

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
- For Chapter 5 branch diagnostics, compute a pressure/conservation/fraction
  aware I-N residual and project the length-resolved chemical-potential
  mismatch onto low-order length moments.
- Close the constant/linear low-order coexistence targets with an explicit
  linear shift; use the required shift scale as the target for physical
  correction terms rather than treating it as a final binodal.
- Replace the raw linear shift with a named nematic length-penalty correction;
  this improves the model interface but still requires physical calibration
  before it can be interpreted as a real coexistence mechanism.
- Match a Parsons-Lee finite-density quadratic correction to the required
  low-order length scale; treat the remaining length-curvature residual as the
  next target for a physical free-energy derivative rather than as a solved
  binodal.
- Wire the corresponding Parsons-Lee scale into the Chapter 5 branch solve;
  the direct branch perturbation is small at the fitted scale, so the next
  coexistence task is the true length-resolved finite-density chemical
  potential rather than another global rescaling.
- Evaluate the first Parsons-Lee density-derivative chemical-potential term;
  it is length-linear but has the opposite sign from the required penalty,
  making sign-convention and additional-physics checks the next bottleneck.
- Use the unified free-energy sign ledger to avoid adding attractive
  mean-field or excluded-volume terms with the wrong sign for the current
  coexistence residual.
- Add a screened positive crowding penalty as the first sign-correct family;
  it closes the constant/linear projection but leaves enough curvature that a
  shape/parameter scan is required before calling it a physical mechanism.
- Scan the screened penalty length scale; large screening lengths reduce
  curvature below the Parsons-Lee quadratic diagnostic but approach the
  original linear surrogate, so physical calibration remains open.
- Compare positive correction families directly; the exact linear penalty
  closes the current finite low-order residual, while screened and surface-like
  shapes quantify how far plausible finite-length mechanisms are from that
  target.
- Apply the positive correction through a switchable coexistence residual
  interface. The next task is to continue this interface over density/branch
  points and report how residual curvature changes coexisting mean lengths.
- Continue the switched diagnostic along an above-critical branch. The current
  fixed-density/fixed-fraction scaffold shows `mean_length_N >
  mean_length_I`, with the fractionation ratio increasing from about `1.0027`
  to `1.0090`; the next missing root variables are total density and phase
  fraction.
- Trace the density/fraction coexistence family at fixed aggregate density.
  Under the current ideal aggregate pressure, phase fraction is not selected:
  pressure equality and low-order chemical-potential closure hold for a
  continuum of phase fractions, with total molecular density implied by the
  lever rule. The next binodal step must add density-dependent pressure or a
  full tangent construction.
- Make the density/fraction residual vector explicit. The current vector is
  ready for a solver, but with ideal pressure it has a zero-residual family.
  The next test should compare ideal pressure against a non-ideal pressure term
  on the same residual vector.
- Add a non-ideal pressure hook to the residual vector. This verifies the
  pressure interface but also shows the next required constraint: the same
  non-ideal free-energy term must add matching chemical-potential shifts before
  it can select a unique phase fraction.
- Add the matching chemical-potential shift for `f_ex(rho)=a rho^2`. This
  separates pressure-only hacks from thermodynamically consistent terms, but it
  also proves that scalar aggregate-density-only non-ideality is insufficient
  to break the equal-density phase-fraction degeneracy.

## P3. Extend Rigid-Cylinder Mixing Entropy Beyond Aligned Cylinders

Thesis location: Chapter 6.

The thesis derives mixing entropy for aligned rigid cylinders and for a less
dilute limit, but not for arbitrarily oriented cylinders coupled to nematic
order.

Working hypothesis:

The arbitrary-orientation version should be treated as an orientation-dependent
excluded-volume/mixing free-energy term. The aligned-cylinder formula is a
limit; the general theory needs an integral over orientational distributions
and a consistent finite-density correction.

Deliverable:

- A derivation comparing the aligned-cylinder entropy with an
  arbitrary-orientation form.
- A switchable free-energy term separating ideal aggregate mixing,
  orientational entropy, and excluded-volume/finite-density corrections.

## P4. Unify Onsager Volume Exclusion and Maier-Saupe Mean Field

Thesis location: Chapter 5.

The thesis compares Maier-Saupe and Onsager formulations, but real chromonic
systems may contain stacking attraction, orientational mean-field attraction,
hard-core excluded volume, electrostatic repulsion, and solvent effects
simultaneously.

Working hypothesis:

Start from a unified free energy:

```text
F = F_stack + F_mix + F_orient + F_excluded + F_meanfield
```

Keep the Onsager/Parsons-Lee excluded-volume term and a Maier-Saupe-like
attraction term independently switchable so their effects on length
distribution and transition order can be compared.

Current sign audit:

- Onsager/Parsons-Lee corrections explored so far do not directly supply the
  positive nematic length penalty required by the low-order coexistence
  residual.
- A Maier-Saupe-like attraction probably lowers the nematic chemical potential
  of longer aligned aggregates, so it should be added only with explicit sign
  checks.
- A unified interface must distinguish free-energy terms that favor long
  nematic aggregates from terms that penalize them.

Deliverable:

- A unified free-energy interface where terms can be enabled or disabled.
- A controlled comparison explaining why Maier-Saupe and Onsager interactions
  produce different average-length trends in the thesis.

## P5. Add Solvent, Salt, Counterion, and Crowding Effects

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
- A sign-controlled positive penalty family that can be compared against the
  measured Chapter 5 coexistence target before full solvent/counterion
  calibration.

Important constraint:

Do not let this become the next main track before P1 and P2 are mathematically
clean. Solvent/crowding terms should enter after the Chapter 5 closure and
coexistence equations are explicit.

## P6. Explain Length-Distribution and Phase-Transition Mechanisms

Thesis location: Chapters 3-6, especially the Chapter 5 comparison of
Maier-Saupe and Onsager nematic solutions.

The thesis obtains important qualitative conclusions, such as different average
length trends under Maier-Saupe versus Onsager interactions, but it does not yet
turn those conclusions into a complete computable phase-diagram theory.

Working hypothesis:

The mechanism should be explained through competing terms in the aggregate
chemical potential:

```text
stacking gain
mixing entropy
orientational entropy
excluded-volume penalty
mean-field attraction
phase coexistence constraints
```

The key question is when these terms make longer aggregates enter the nematic
phase, when they shorten the nematic distribution, and when they force I-N
coexistence rather than a single homogeneous transition.

Deliverable:

- A reduced phase-mechanism map linking model terms to average-length trends,
  transition order, and coexistence/fractionation behavior.
- A clear distinction between numerical evidence, analytic mechanism, and
  parameter-calibration assumptions.
