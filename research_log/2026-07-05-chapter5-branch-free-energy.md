# Chapter 5 Branch Free-Energy Diagnostic

## Question

The branch continuation gives nonconstant single-phase roots, but coexistence
requires thermodynamic comparisons. This note adds the first reduced
free-energy diagnostic for comparing the isotropic branch against the continued
nematic branch at matching `d rho`.

## Diagnostic

For a finite Chapter 5 state `(H(mu), beta lambda_1)`, the diagnostic reuses the
same normalized length probabilities and orientational Boltzmann factors as the
residual evaluator. It records:

```text
aggregate entropy       sum_l p_l log p_l
orientational entropy   sum_l p_l int f_l(mu) log f_l(mu) dmu
stacking term           beta J
excluded term          -d rho H_excl^2
```

and reports the reduced quantity:

```text
F_red = beta J
      + sum_l p_l log p_l
      + sum_l p_l int f_l log f_l
      - d rho H_excl^2
```

The sign of the excluded term follows the common `exp(+ d rho H_excl^2)` factor
in the thesis length law. This is a branch diagnostic, not yet the final
two-phase coexistence free energy.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_branch_free_energy.py
```

## Current Output

For `beta = 1`, `J = 1.4`, `Lmax = 12`, and
`d_rho_crit = 3.80780557159`:

```text
factor  d_rho          iso_F          nem_F          delta_F       nem_p2        nem_orient_entropy
1.2     4.56936668591 -2.94408602815 -2.92809593435 0.0159900938 0.0500955294 0.0226369977
1.3     4.95014724307 -3.13198528944 -3.09050963699 0.0414756525 0.0713278305 0.0488660994
1.4     5.33092780022 -3.33089384012 -3.24954616944 0.0813476707 0.0899647824 0.0822606070
1.5     5.71170835738 -3.54089900746 -3.40539433426 0.1355046732 0.1061310871 0.1205154396
```

The continued nematic branch has increasing order and increasing
orientational-entropy cost. Under this reduced diagnostic, `delta_F` is positive
over the tested interval.

## Interpretation

The positive `delta_F` should not be read as a completed phase-stability
verdict. It means:

```text
single-phase root closure: available
branch diagnostic components: available
coexistence thermodynamics: still missing phase-density / pressure constraints
```

The diagnostic is useful because it exposes which terms are competing along the
branch. The nematic branch gains excluded-volume contribution but pays
orientational entropy and shifts the length distribution.

## Next Step

Use these branch diagnostics to formulate the I-N coexistence problem with
explicit phase variables:

```text
chemical-potential equality
osmotic-pressure equality
global molecule conservation
phase fraction
```

At that point, free-energy comparison must be tied to the same density and
pressure normalization used by the coexistence residuals.
