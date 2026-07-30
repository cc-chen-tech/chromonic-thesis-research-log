# Chapter 5 P20-relative continuum tail target

## Why the previous tail budget was misleading

The finite coexistence center already solves every even nematic field equation
through P20.  Charging the older P10+ continuum source ball against that center
counts P10--P20 twice.  The correct center residual starts at P22.

Embedding the authoritative P20 coexistence center in an even-Legendre basis
through P400 gives

```text
relative mass residual       3.12221755724952e-12
retained P2--P20 residual    1.10372654895625e-11
explicit P22--P400 residual  1.13711112443552e-09
largest omitted equation     1.12812240941147e-09 at P22
```

These are finite represented residuals.  Their observed decay is not used to
claim anything about P402 and above.

## A sufficient H2 theorem target

Write the normalized segment ODF in the orthonormal even Legendre basis as

```text
q = sum_l q_l phi_l,
Lambda_l = l(l+1).
```

The interaction-energy norm of a stationary-field residual above a retained
degree `L` obeys

```text
E_tail^2
 <= 2 d rho sum_(l>L) (-kappa_l) q_l^2
 <= [2 d rho (-kappa_(L+2))/Lambda_(L+2)^2]
    sum_(l>L) Lambda_l^2 q_l^2.
```

The second inequality is exact because the closed even Onsager recurrence and
the Laplacian ratio show that

```text
(-kappa_l)/Lambda_l^2
```

decreases strictly along positive even degrees.  Thus an all-degree H2
seminorm bound is sufficient; no fitted decay exponent is required.

At the baseline density and `L=400`, the audited multiplier budget requires

```text
E_tail < 6.95015820249124e-7.
```

The corresponding sufficient total H2 ceiling is

```text
||q||_H2 < 418.017110485845.
```

The explicitly evaluated P0--P400 part is only

```text
||q_(<=400)||_H2 = 12.2376957911501.
```

Therefore the missing theorem is now narrow: enclose the P402+ H2 contribution
without allowing the total norm to exceed 418.0171.  The remaining squared
budget is `174588.543460658`.

## Claim boundary

Established:

- P20 is the retained coexistence system and P22 is the first unsolved field
  equation;
- the complete represented P22--P400 residual and normalized H2 partial sum;
- the exact monotone Onsager/Laplacian inequality;
- the quantitative H2 ceiling sufficient for the existing multiplier budget.

Not established:

```text
remote_h2_tail_enclosed=false
remote_energy_tail_enclosed=false
p20_relative_source_enclosed=false
multiplier_derivative_enclosed=false
thermodynamic_derivative_transfer=false
joint_interval_newton=false
continuous_coexistence_root_certified=false
```

The next proof must use WLC diffusion or the finite-band P20 generator to
enclose the all-degree H2 norm.  Finite decay ratios are not acceptable as a
replacement.

## Reproduction

```bash
PYTHONWARNINGS=error PYTHONPATH=src:. \
  /Users/luicy/AI/thesis/.worktrees/chapter5-analytic-binodal/.venv/bin/python \
  scripts/check_chapter5_wlc_p20_relative_tail.py --mode full

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONWARNINGS=error PYTHONPATH=src:. \
  /Users/luicy/AI/thesis/.worktrees/chapter5-analytic-binodal/.venv/bin/python \
  -m pytest -q \
  tests/test_chapter5_wlc_p20_relative_tail.py \
  tests/test_check_chapter5_wlc_p20_relative_tail.py
```
