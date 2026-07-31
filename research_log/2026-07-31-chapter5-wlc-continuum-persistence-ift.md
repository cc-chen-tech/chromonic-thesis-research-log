# Chapter 5 continuous coexistence: local persistence continuation

The baseline theorem certifies one axisymmetric continuous-angular
isotropic/nematic common-tangent root at `l_p=10`.  This note records what can
be concluded about persistence length before an explicit interval tube has
been closed.

Write

```text
s = log(l_p/10).
```

For finite positive `l_p`, the WLC generator is an analytic heat-semigroup
family in `s`.  The positive annealed tail gap makes the infinite aggregate-
length geometric resolvent analytic.  The strict S24 source contraction then
gives a locally unique analytic stationary nematic source.  Substitution into
the reduced free energy gives an analytic two-component multiplier/common-
tangent residual.  The strict S37 Krawczyk inclusion implies that its density
Jacobian is nonsingular.  The analytic implicit-function theorem therefore
gives one locally unique coexistence branch on some nonzero open interval
around `s=0`.

The full replay records the strict margins

```text
source invariance slack lower    0.000326667572847629
source contraction margin lower 0.273361998169934
root Krawczyk margin lower       7.97488746367209e-7
tail gap lower                  0.140996754999137.
```

These margins prove that the neighbourhood is nonempty; they do not by
themselves provide its width.  The quantitative continuation calculation is
kept separate.  It must preserve the cancellation in the combined predictor
`J t + partial_s R`, impose the fixed-mass multiplier by interval Newton, and
transfer the reduced free energy and pressure jointly.  A finite-angular Arb
implementation now performs this correlated calculation and deliberately
leaves both continuum parameter-transfer flags false.  The remaining theorem
gap is the persistence-direction transfer of the infinite angular tail.

For that transfer the center semigroup ledger has also been sharpened in the
weaker graph norm actually needed by the interaction tail.  The same six
isolated infinite-generator components and `A^5 1` spectral-measure remainder
give

```text
finite H2 component sum upper     30.5457828480832
analytic H2 remainder upper        0.0259664075077122
all-time H2 prefactor upper       30.5717492555909,
```

compared with the existing H4 prefactor `1210.52823657876`.  This removes a
large avoidable overestimate from the pending persistence derivative, but it
does not itself transfer that derivative or certify a numerical branch
width.

Reproduce the qualitative theorem with

```bash
PYTHONWARNINGS=error PYTHONPATH=src:. \
  /Users/luicy/AI/thesis/.worktrees/chapter5-analytic-binodal/.venv/bin/python \
  scripts/check_chapter5_wlc_continuum_persistence_ift.py --mode full
```

Claim boundary: this is a qualitative local persistence theorem.  It does
not certify `|log(l_p/10)|<=1e-5`, another named persistence length, a global
branch atlas, full-sphere coercivity, or exclusion of disconnected phases.

## Exact-center P402+ persistence derivative

The first infinite-angular derivative obstruction is now closed at the exact
`l_p=10` center.  Write `B=A-lambda`, split its spectral resolution into the
first ten isolated components `P` and the complement `Q`, and denote the
leading decay gap by `tau` and the complementary gap by `gamma`.  Arb Ritz
enclosures give

```text
gamma-tau lower                         21.5562413203185
PHP derivative H2 prefactor upper       75.7265065196409
PHQ source-remainder prefactor upper      1.33189711578843
QHP projected trial remainder upper       0.00875483660367922
QHP elliptic/time-gap prefactor upper      0.0280309317679619
QHQ prefactor upper                        2.34404761991942e-8
complete semigroup derivative prefactor   77.0864345906377.
```

The mixed Duhamel blocks gain `1/(gamma-tau)` and the double-complement
block gains `exp(-(gamma-tau))` for every aggregate length `n>=1`.  Crucially,
the coarse elliptic H2 multiplier is applied only after explicitly removing
the ten-dimensional trial projection; applying it to the whole leading
output was the source of the earlier false obstruction.

After the exact all-length geometric sum and the monotone Onsager/Laplacian
tail weight are applied, the interaction-energy derivative beyond P400 is

```text
P402+ log-persistence derivative upper = 0.00105229015161621
required upper                          = 0.005.
```

Reproduce this center theorem with

```bash
PYTHONWARNINGS=error PYTHONPATH=src:. \
  /Users/luicy/AI/thesis/.worktrees/chapter5-analytic-binodal/.venv/bin/python \
  scripts/check_chapter5_wlc_persistence_semigroup_derivative.py --mode full
```

This closes the exact-center P402+ derivative tail, not the persistence
branch.  The remaining quantitative step is to combine the represented
P22--P400 differentiated source equation, the P402+ bound above, and the
two-block inverse on a density--source--persistence product rectangle.  Only
after that source response has been transferred may the multiplier/common-
tangent Jacobian and a nonzero-width Krawczyk tube be promoted.

The same monotone Onsager/Laplacian ratio can be started at P22 instead of
P402.  Without using cancellation from the represented P22--P400 equations,
it gives the deliberately coarse exact-center audit

```text
complete P22+ source-map derivative upper  25.5447695480653
charge over |s|<=1e-5                       0.000255447695480653
S24 high-block invariance slack             0.000327836933876875
formal center-budget margin                 0.000072389238396222.
```

Thus the target width is not ruled out by magnitude: even the coarse center
P22+ charge fits below the existing high-block slack.  This is not yet an
invariance proof, because the derivative bound has not been made uniform on
the density--source--persistence product rectangle.  The missing inequality
is now precise: a perturbative spectral/H4 estimate must keep the P22+
derivative charge below `0.000327836933876875` throughout that rectangle,
while the retained P2--P20 predictor residual and the mass multiplier are
transported coherently.
