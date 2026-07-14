# Chapter 5 Minimal Paper Package Design

## Objective

Turn the tracked annealed-WLC Chapter 5 results into the shortest defensible
paper package.  The central statement is:

> Along the validated binodal where `Delta t>0`, nematic ordering in an
> equilibrium-polymerizing semiflexible chain fluid produces calculable
> long-chain enrichment; whenever a finite-persistence endpoint has a positive
> tail gap, flexibility cuts off rigid-chain orientational amplification, while
> the controlled rigid-limit balance recovers singular growth.

The package must be readable without following the chronological research
log, reproducible from tracked code, and explicit about analytic theorems,
finite-modal certificates, numerical branch evidence, and open limits.

## Scope

The central model is fixed to

```text
beta=1, stacking energy J=0, excluded-volume scale d=1,
Maier-Saupe strength U=0.
```

It contains annealed aggregate populations, homogeneous apolar axisymmetric
WLC orientation, and Onsager second virial exclusion.  Aggregate length is
summed to infinity by the spectral resolvent.

Salt, solvent, counterions, crowding, finite-packing closures, material fits,
and the Chapter 6 full-sphere calculation are excluded from the main result.
The full-sphere result may appear only as a supporting robustness statement.

## Three propositions

### Proposition A: flexibility-renormalized ordering threshold

State the exact isotropic `P2` spinodal criterion and single-chain
susceptibility.  Explain that a rigid chain responds in proportion to its
length, whereas a long WLC response saturates at its persistence-controlled
tangent correlation scale.

Evidence: `scripts/check_chapter5_wlc_bifurcation.py`.

### Proposition B: exact-in-length fractionation law

State the spectral population ratio

```text
L_n = log(rho_n^N/rho_n^I)
    = log[sum_i a_i exp(n t_i)] - n log r_I.
```

If `Delta t=t_N-t_I>0` and both tails are normalizable, sufficiently long
chains are necessarily enriched in the nematic phase.  Keep short-chain
depletion and finite crossover lengths visible.

Evidence: `scripts/check_chapter5_wlc_infinite_fractionation.py`.

### Proposition C: pointwise regularization and singular rigid limit

For every validated finite persistence length, the positive tail gap implies
a normalizable infinite-support population.  The controlled high-rigidity
balance predicts

```text
rho_N ~ l_p^(1/5),
<n>_N ~ l_p^(1/2),
tau ~ l_p^(-1/2),
1-S_N ~ l_p^(-4/5).
```

Thus finite flexibility regularizes pointwise but not uniformly as
`l_p -> infinity`.

Evidence: `scripts/check_chapter5_wlc_infinite_rigid_limit.py`.

## Deliverables

Create `paper/chapter5-minimal/` with:

- `manuscript.md`: title, abstract, model, three propositions, numerical
  protocol, results, discussion, limitations, and references;
- `claim-ledger.md`: every paper-level sentence classified as exact analytic,
  exact finite-modal, numerical branch evidence, conditional asymptotic, or
  open;
- `README.md`: one-command reproduction and file provenance;
- `data/spinodal.csv`, `data/fractionation.csv`, and `data/rigid-scaling.csv`;
- three generated SVG figures tied to those CSV files.

Add `scripts/build_chapter5_minimal_paper.py`.  It runs the three authoritative
checkers as subprocesses, requires their fail-closed success lines, parses only
their tabular output, writes deterministic CSV, and renders SVG using the
Python standard library.  No new plotting dependency is allowed.

## Figures

1. **Flexibility-renormalized spinodal:** `rho_spinodal` versus `l_p`, with the
   rigid limit and leading high-stiffness approximation.
2. **Long-chain fractionation:** positive tail-enrichment exponent and
   nematic/isotropic mean-length ratio versus `l_p`; annotate the first
   enriched integer length.
3. **Rigid-limit mechanism:** four normalized observables
   `rho_N/l_p^0.2`, `<n>_N/l_p^0.5`, `tau l_p^0.5`, and
   `(1-S_N)l_p^0.8`, so convergence or preasymptotic drift is visible without
   fitting exponents in the figure builder.

Every figure caption must state that lines connect computed endpoints and are
not material fits.

## Reproduction gate

The paper package is closed only when:

- all three source checkers pass freshly;
- parsed endpoint counts are exactly `8`, `9`, and `9` for the spinodal,
  fractionation, and final-degree rigid tables;
- every fractionation tail gap is positive and every rigid tail gap is
  positive;
- generated CSV and SVG files are deterministic under a second build;
- the manuscript contains every required claim-boundary sentence;
- an independent reviewer finds no Critical or Important overclaim.

The build script supports an injected-output path for fast parser/render tests;
unit tests must not rerun the full nonlinear continuation.

## Claim boundary

The paper may claim exact identities and criteria within the stated finite
angular basis, plus numerically verified modal-converged endpoints and
controlled asymptotic exponent balance.  It may not claim a uniform nonlinear
binodal theorem, uniqueness for every persistence length, converged rigid-limit
prefactors, a continuum full-sphere theorem, a specific chromonic material
prediction, or solvent/salt/counterion/crowding physics.

## Publication state

This deliverable is a minimal technical manuscript and reproducibility package,
not a journal-formatted submission.  It is ready for scientific editing and
external review once the branch is pushed; journal-specific LaTeX and cover
materials remain downstream formatting work.
