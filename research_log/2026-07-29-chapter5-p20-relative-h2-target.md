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

The explicitly evaluated P0--P400 part is

```text
||q_(<=400)||_H2 = 28.9484340832385.
```

Therefore the missing theorem is now narrow: enclose the P402+ H2 contribution
without allowing the total norm to exceed 418.0171.  The remaining squared
budget is `173900.292823063`.

The spectral population routine already returns a normalized segment ODF with
`q_0=1`.  An earlier diagnostic divided those coefficients by `rho_N` a second
time and reported `12.2377`; the corrected value above removes that duplicate
normalization.  It does not change the fail-closed status of the remote tail.

## Stronger H4 semigroup route

The same exact Onsager recurrence can spend two more powers of the angular
Laplacian:

```text
E_tail^2
 <= [2 d rho (-kappa_(L+2))/Lambda_(L+2)^4]
    ||q||_(H4 graph)^2,

||q||_(H4 graph) = ||(1-Delta)^2 q||_2.
```

At `L=400` the resulting sufficient graph-norm ceiling is

```text
||q||_(H4 graph) < 6.77212800013697e7,
```

whereas the explicitly represented P0--P400 graph norm is only
`1306.49339872609`.

This route also has an explicit full-sphere product theorem.  Addition
identities for spherical harmonics and directed rational-series tails give

```text
||(1-Delta)^2(fg)||_2
 <= 12.5608067378898
    ||(1-Delta)^2 f||_2 ||(1-Delta)^2 g||_2.
```

For

```text
v_s = exp[s(A-lambda)] 1,
tau = lambda-gamma_0 > 0,
```

suppose the remaining semigroup proof establishes

```text
||v_s||_(H4 graph) <= C_4 exp(-tau s).
```

The annealed convolution can then be summed exactly:

```text
||q||_(H4 graph)
 <= C_alg C_4^2 exp(-tau)
    / [rho (1-exp(-tau))^2].
```

At the baseline center, it is sufficient to prove

```text
C_4 < 1328.95589227248.
```

This is the new quantitative proof target.  It is substantially looser than
the finite P20 generator's observed long-time scale (about `2.7e2`), but that
observation by itself is not an infinite-dimensional enclosure.

## Center semigroup theorem

The center-source semigroup estimate is now enclosed without a time grid.
Let `A` be the exact infinite even-Legendre generator of the displayed P20
field.  Its spectral expansion gives

```text
||exp[s(A-lambda)]1||_(H4 graph)
 <= exp(-tau_lower s)
    sum_j |<1,psi_j>| ||psi_j||_(H4 graph).
```

The spectral sum is split into:

1. the leading six infinite-operator eigencomponents, isolated by an exact
   Arb P40 Ritz block, a diffusion high-block bound, and a posteriori
   residual corrections; and
2. every remaining eigencomponent, controlled at once through
   `<1,psi_j>=<A^5 1,psi_j>/alpha_j^5` and the min--max diffusion estimate
   `alpha_j<=-l(l+1)/(2 l_p)+||W||_infinity`.

All Gaunt coefficients are evaluated from exact rational Legendre triple
integrals with Arb algebraic normalizations.  The resulting directed bounds
are

```text
tail gap lower                         0.365447051743188
leading-six spectral sum upper      1207.17221549911
all remaining spectral tail upper      3.35602107964685
C_4 upper                            1210.52823657876
C_4 required upper                  1328.95589227248.
```

Consequently the exact annealed convolution satisfies

```text
||q||_(H4 graph) <= 5.61893324273582e7
```

and the P402+ interaction-energy residual at the exact finite P20 center is

```text
E_(P402+) <= 5.76664749476991e-7
           < 6.95015820249124e-7.
```

Thus the center remote tail is closed.  The source-density rectangle has not
yet been transferred: the field coefficients, multiplier, eigencomponent
enclosures, and their derivatives still need one uniform product-rectangle
certificate before the thermodynamic derivative and joint-root steps.

The remaining represented P22--P400 band now has the finite-Galerkin Arb
interaction-energy enclosure

```text
5.58084117371580e-8
    <= E_(P22--P400,L400)
    <= 5.58084117559938e-8.
```

The same calculation encloses the finite molecular density by
`[2.36551345753993,2.36551345753996]`, and the trace/Frechet and direct
resolvent identities differ by at most `2.57685e-14`.  Adding the rigorous
finite-Galerkin upper bound linearly to the rigorous remote tail gives the
candidate complete center residual

```text
6.32473e-7 < 6.95016e-7,
```

leaving a positive numerical margin below the multiplier precision ceiling.
This closes the arithmetic and finite-Galerkin premise, but it is not yet
consumed as a rigorous multiplier certificate: the exact infinite-generator
P22--P400 response must still be transferred from the L400 Galerkin
enclosure.  Until that operator-truncation premise is closed,
`represented_interval_enclosed` and `multiplier_precision_sufficient` remain
false.

## Claim boundary

Established:

- P20 is the retained coexistence system and P22 is the first unsolved field
  equation;
- the complete represented P22--P400 residual and normalized H2 partial sum;
- the exact monotone Onsager/Laplacian inequality;
- the quantitative H2 ceiling sufficient for the existing multiplier budget;
- the directed full-sphere H4 product constant and the exact annealed
  convolution reduction;
- the sufficient semigroup threshold `C_4 < 1328.956`;
- the exact-center all-time semigroup bound `C_4<=1210.529`;
- the exact-center P402+ energy residual bound `5.767e-7`.
- the finite-Galerkin Arb enclosure
  `E_(P22--P400,L400)<=5.58084117560e-8`;
- the candidate complete-residual audit `6.325e-7`, below the multiplier
  ceiling but still awaiting the infinite-generator Galerkin transfer.

Not established:

```text
remote_h2_tail_enclosed=false
center_semigroup_h4_envelope_enclosed=true
center_remote_energy_tail_enclosed=true
source_rectangle_transferred=false
p20_relative_source_enclosed=false
multiplier_derivative_enclosed=false
thermodynamic_derivative_transfer=false
joint_interval_newton=false
continuous_coexistence_root_certified=false
```

The next proof must use WLC diffusion and the finite-band P20 generator to
bound the difference between the exact infinite P22--P400 response and its
L400 Galerkin enclosure.  Finite decay ratios or agreement between two
cutoffs are not acceptable replacements.

## Reproduction

```bash
PYTHONWARNINGS=error PYTHONPATH=src:. \
  /Users/luicy/AI/thesis/.worktrees/chapter5-analytic-binodal/.venv/bin/python \
  scripts/check_chapter5_wlc_p20_relative_tail.py --mode full

PYTHONWARNINGS=error PYTHONPATH=src:. \
  /Users/luicy/AI/thesis/.worktrees/chapter5-analytic-binodal/.venv/bin/python \
  scripts/check_chapter5_wlc_arb_represented_tail.py --mode full

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONWARNINGS=error PYTHONPATH=src:. \
  /Users/luicy/AI/thesis/.worktrees/chapter5-analytic-binodal/.venv/bin/python \
  -m pytest -q \
  tests/test_chapter5_wlc_p20_relative_tail.py \
  tests/test_check_chapter5_wlc_p20_relative_tail.py \
  tests/test_chapter5_wlc_arb_represented_tail.py \
  tests/test_check_chapter5_wlc_arb_represented_tail.py
```
