# SOTA Gap Audit for Thesis Chapters 1-6

## Purpose

This note checks the six chromonic-liquid-crystal open problems from thesis
Chapters 1-6 against current 2019-present methods.  The point is not to replace
Lu's equations with a newer model.  The point is to decide which recent work
can legitimately close a missing mathematical or physical mechanism.

## Source Map

The useful post-2019 anchors are:

```text
De Michele 2019:
  self-assembly-driven nematic theory, Parsons-Lee correction,
  orientational entropy, and phase-boundary benchmarking.

Berger 2024:
  natural iteration for cylindrically symmetric rod ODFs, including
  conditions where the iteration decreases the free energy.

Mrad et al. 2023:
  chromonic aggregation with concentration and condensing-agent/crowding
  effects, using thermodynamic mixing and elastic/geometric constraints.

Cheon and Jeong 2024:
  DSCG D2O/H2O isotope effect; D2O changes transition behavior and counterion
  binding/aggregate charge, so solvent cannot be treated as volume fraction
  only.
```

## Gap-by-Gap Status

### 1. Chapter 5 Onsager Nematic Self-Consistency

Recent work helps with the method, not with an analytic shortcut.

```text
Ghat eigenbasis:
  spherical harmonics / even Legendre modes.

Leading instability:
  P2 channel.

Finite nematic state:
  nonlinear residual in (H, beta lambda_1), solved by modal Newton,
  damped natural iteration, or Anderson/Newton continuation.
```

Berger 2024 supports the natural-iteration route as a free-energy descent
method under appropriate conditions.  The current project already has the
definition-consistent Chapter 5 residual, `P2` linearization, Legendre stability
ledger, and nonlinear modal branch.  This makes the `Ghat` part mostly closed
as a representation/stability problem.

Remaining gap:

```text
Use the modal single-phase backend inside a robust interior binodal solve,
not just in separate branch diagnostics.
```

### 2. I-N Coexistence and Length Fractionation

Recent polydisperse Onsager and self-assembly work supports the common-tangent
form:

```text
mu_l^I = mu_l^N
Pi_I = Pi_N
rho_l^0 = (1 - v) rho_l^I + v rho_l^N
nematic ODF stationarity = 0.
```

The current code has the residual surface, log-state vector, fixed-ODF solver,
modal residual scaffold, modal solver, and derivative-consistent term ledger.
The nontrivial attempts still collapse toward a phase-fraction boundary unless
an additional physical free-energy channel is supplied.

Remaining gap:

```text
Derive a solvent/counterion/crowding/free-volume term whose derivatives produce
the needed a_N, k_N, and omega_N channels without tuning them independently.
```

### 3. Chapter 6 Arbitrary-Orientation Cylinder Entropy

The current project has moved beyond the aligned-only entropy:

```text
g_eff[f] = g_parallel_lattice(L) + Delta g_orientation[f]
g_lm[f_l, f_m] = L_l + L_m - 1
  + 2 L_l L_m D <|sin gamma|>_lm / v_cell.
```

This gives an arbitrary-orientation, length-resolved effective-cell free energy
and a pair-matrix phase residual.  This is the correct mathematical bridge
between the Chapter 6 aligned lattice count and Onsager's angular excluded
volume.

Remaining gap:

```text
Promote the one-step alternating counts-root plus ODF-relaxation diagnostic
into a controlled nonlinear continuation, then compare it against the earlier
second-virial Chapter 6 ledger.
```

### 4. Unified Onsager and Maier-Saupe Free Energy

The unified free-energy form is now the right organizing object:

```text
F = F_stack + F_mix + F_orient + F_excluded + F_meanfield
  + F_solvent/counterion/crowding.
```

The current Chapter 6 length-dependent ledger already has Onsager excluded
volume, Maier-Saupe mean field, Parsons-Lee scaling, molecular excess, and
osmotic offset in one `F -> mu_l, Pi` interface.

Remaining gap:

```text
Use this unified ledger as the single source of truth for phase roots, rather
than maintaining separate diagnostic corrections for pressure and length
chemical potentials.
```

### 5. Solvent, Salt, Counterion, and Crowding

The post-2019 literature strongly supports adding these as physical free-energy
mechanisms:

```text
salt / counterions:
  effective charge, screening, binding, counterion release, D_eff, J_eff.

crowding / condensing agents:
  osmotic/free-volume pressure and aggregation-promoting terms.

solvent isotope:
  transition shifts and counterion binding changes, not just concentration
  rescaling.
```

The current project has reservoir, Langmuir, counterion, screened-diameter, and
crowding candidate ledgers.  These are useful only if they pass the
derivative-consistency gate:

```text
given F_mech:
  mu_l = partial F_mech / partial rho_l
  Pi = sum_l rho_l mu_l - F_mech.
```

Remaining gap:

```text
Pick one mechanism family and close the Chapter 5 or Chapter 6 residual with
its derived coefficients, not with independent fitted knobs.
```

### 6. Length-Distribution and Phase-Transition Mechanism

The emerging mechanism map is:

```text
Onsager excluded volume:
  favors longer rods in the ordered phase through length-weighted angular
  excluded-volume reduction.

Maier-Saupe mean field:
  shifts ordering through the order-density channel and can compete with the
  pure Onsager length-selection trend.

Solvent/counterion/crowding:
  can add molecular length slopes, aggregate offsets, and osmotic pressure
  shifts that select whether the root is an interior binodal or a boundary
  cloud/shadow collapse.
```

Remaining gap:

```text
Generate a mechanism-resolved phase diagram table:
  parameters -> root type -> fractionation ratio -> dominant free-energy term.
```

## Next Concrete Design

The immediate implementation target is now one step past a residual surface:
the Chapter 6 pair-matrix effective-cell entropy has a fixed-ODF cloud/shadow
root scaffold, a finite-difference-verified ODF Euler-field diagnostic, and a
combined residual vector containing pressure, length-resolved chemical
potentials, and cloud/shadow ODF stationarity.  It also has a fixed-count ODF
descent solver that lowers the pair-matrix free energy at prescribed phase
counts, plus one alternating diagnostic pass that solves fixed-ODF counts,
relaxes ODFs at those counts, and re-evaluates the coupled residual.  The next
target is a controlled continuation using this alternating map, because this
directly advances the arbitrary-orientation entropy problem while sharing the
same `mu_l, Pi` acceptance standard as Chapter 5.

Recommended minimum design:

```text
Current fixed-ODF scaffold input:
  grid, lengths, parent fractions, cloud density guess, shadow density guess,
  isotropic/nematic ODF guesses, cylinder diameter, solvent-cell count,
  solvent-cell volume.

State:
  pair-matrix thermodynamic state for cloud and shadow.

Residual:
  mu_l^shadow - mu_l^cloud for retained lengths,
  Pi_shadow - Pi_cloud,
  parent/cloud normalization or cloud-limit density constraint.

Acceptance:
  identical-state test returns zero;
  finite-difference derivatives remain valid;
  nontrivial solve reports max residual, fractionation ratio, and whether it
  collapsed to a boundary.
```

This keeps the work formula-first and avoids another data pipeline.
