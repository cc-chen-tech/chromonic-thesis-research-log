# Chromonic Thesis Research Log

This repository records the step-by-step reasoning, calculations, and numerical
experiments for extending Zijun Lu's 2019 thesis:

> Theoretical and Numerical Analysis of Phase Changes in Soft Condensed Matter

The immediate scope is Chapters 1-6: chromonic liquid crystals, reversible
self-assembly, isotropic and nematic phase free energies, rigid-cylinder mixing
entropy, and the unresolved problems left by the thesis.

## Current Goal

Turn the thesis-level derivations into a reproducible research program:

1. Reproduce the Chapter 3 isotropic length-distribution results.
2. Numerically close the Chapter 5 Onsager nematic equations.
3. Compute I-N coexistence with length fractionation.
4. Extend Chapter 6 rigid-cylinder mixing entropy beyond aligned cylinders.
5. Unify Onsager excluded volume and Maier-Saupe mean-field terms.
6. Add solvent/counterion/crowding effective parameters after the Chapter 5
   closure and coexistence equations are explicit.
7. Explain the physical mechanism behind average-length trends and phase
   transition conditions.

## Repository Layout

- `docs/` - research design, open-problem matrix, and literature map.
- `research_log/` - chronological notes on decisions, calculations, and evidence.
- `src/chromonic/` - reusable numerical code.
- `tests/` - checks for mathematical identities and numerical invariants.
- `notebooks/` - exploratory notebooks, once needed.
- `figures/` - generated figures.
- `data/` - small derived data only. Raw large files should stay out of git.

## First Computation

The first implemented model reproduces the Chapter 3 stacking-only isotropic
polydisperse distribution:

```text
sum_l exp[-beta (J + lambda l)] = 1
n_l proportional to exp[-beta (J + lambda l)]
sum_l l n_l = N
```

Run:

```bash
python -m pytest
PYTHONPATH=src python scripts/reproduce_isotropic_stack_only.py
PYTHONPATH=src python scripts/reproduce_isotropic_chapter3.py
PYTHONPATH=src python scripts/check_chapter4_hessian.py
PYTHONPATH=src python scripts/check_chapter5_odf_basics.py
```

The Chapter 3 reproduction currently includes:

- Section 3.1: stacking-only isotropic distribution.
- Section 3.2: stacking plus translation-energy isotropic distribution.
- Section 3.3: stacking plus translation plus rotation-energy isotropic distribution.
- Chapter 4: finite bordered-Hessian checks for the stack-only, translation,
  and rotation isotropic free energies.
- Chapter 5: ODF quadrature, Onsager excluded-volume kernel action, a first
  damped natural-iteration step, convergence diagnostics, and the first
  converged length-dependent `f_l(mu)` update plus orientational feedback into
  `lambda_1` for the future nematic solver.

## Source PDF

The PDF is kept outside this repository:

```text
/Users/luicy/AI/thesis/Zijun_Lu_thesis-merged.pdf
```

Do not commit the PDF unless there is a deliberate archival decision.

## Chapter 5 Minimal Paper

The compressed annealed-WLC Chapter 5 argument is available as a
[minimal manuscript](paper/chapter5-minimal/manuscript.md), with a fixed
[claim ledger](paper/chapter5-minimal/claim-ledger.md) and
[reproduction instructions](paper/chapter5-minimal/README.md). It covers the
flexibility-renormalized ordering threshold, exact-in-length fractionation,
and the singular rigid limit without adding solvent or fitted material terms.
