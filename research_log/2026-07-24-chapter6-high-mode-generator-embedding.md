# Chapter 6 high-mode generator embedding

## Question

The complete Arb cover controls the fixed-mass fourth tensor only on the
physical P2/P4/P6 energy ball.  What can be proved, without a finite angular
cutoff assumption, about the omitted P8--L60 coordinates and the continuum
tail above L60?

This note closes their generator-level embedding and the associated uniform
angular analytic domain.  It does not promote that result to a fourth-response
or continuum-coercivity theorem.

## Normalized multiplication bound

On the apolar interval the orthonormal even Legendre basis is

```text
phi_l(mu) = sqrt(2l+1) P_l(mu).
```

Therefore its multiplication operator satisfies

```text
||G_l|| <= ||phi_l||_infinity = sqrt(2l+1).
```

In interaction-energy coordinates the generator direction is

```text
D_l = -sqrt(2 d M (-kappa_l)) G_l,
```

where `d` is the angular excluded-volume scale, `M` is molecular density, and
`kappa_l<0` is the even Onsager eigenvalue.  Cauchy--Schwarz then gives, for
any unit high-mode energy vector,

```text
||sum_(l>=8) x_l D_l||^2
    <= 2 d M sum_(l>=8) (2l+1)(-kappa_l).          (1)
```

The code evaluates the P8--L60 part exactly from the closed-form recurrence.
For `l>60` it uses the previously proved finite recurrence sum through L4096
plus the analytic inverse-cube remainder.  The two coordinate sectors are
orthogonal in the energy norm, so their squared embeddings add.  Their
operator bounds must not be added linearly.

## Authoritative source result

The full checker recomputed the current L60 equilibrium root and obtained

```text
M                                      = 2.74598432547
d                                      = 0.7
sum_(8<=l<=60) (2l+1)(-kappa_l)        = 0.117961544159926
sum_(l>60) (2l+1)(-kappa_l) upper      = 0.0162618790500155
P8--L60 generator embedding upper      = 0.673415749578
l>60 generator embedding upper         = 0.250033619667
combined l>=8 embedding upper          = 0.718335285743
```

The live L60 Gaunt matrices were also tested against several normalized
finite-sector combinations, including a coordinate vector, the uniform
direction, and an alternating weighted direction.  Every observed operator
norm lay below the analytic finite-sector bound.

## Uniform angular domain

At the same source,

```text
source angular gap Delta_0             = 1.54530700309964
full interaction embedding E           = 2.02922674792757
physical energy radius r_E              = 0.012319963762321
full field radius E r_E                 = 0.025
high-mode field radius E_high r_E       = 0.00884986468954849
```

The high embedding is subordinate to the independently derived full
interaction embedding.  Weyl's inequality gives

```text
Delta_high >= Delta_0 - 2 E_high r_E,
Delta_full >= Delta_0 - 2 E r_E
           = 1.49530700309964 > 0.                     (2)
```

Thus P8--L60 and every even mode above L60 fit inside the same simple-principal
eigenvalue analytic domain used by the P246 calculation.  Finite WLC angular
mixing continues to regularize the complete high-mode generator perturbation.

## Reproduction

```bash
PYTHONPATH=src:. /usr/bin/python3 \
  scripts/check_chapter6_wlc_modal_perturbation.py --mode full

/usr/bin/python3 -m pytest -q \
  tests/test_chapter6_interaction_tail.py \
  tests/test_chapter6_wlc_principal_gauge.py \
  tests/test_check_chapter6_wlc_modal_perturbation.py
```

The authoritative checker reports

```text
p8_l60_generator_embedding_certified=1
larger_than_l60_generator_tail_certified=1
angular_analytic_domain_certified=1
finite_low_tensor_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
status=closed
```

## Claim boundary

Established:

- exact P8--L60 interaction-weighted generator embedding;
- analytic all-even tail above L60;
- orthogonal finite/continuum energy decomposition;
- a positive full-mode angular spectral-gap lower bound on the physical ball.

Not established:

- mixed fourth derivatives involving P8 and higher directions;
- a full L60 fixed-mass tensor tube;
- the continuous source projection;
- continuum coercivity or the terminal Chapter 6 theorem.

The next lemma must combine the fixed-mass principal-projector and transient
semigroup bounds with high-direction insertions.  Equation (1) supplies the
cutoff-independent operator norm needed for that calculation, while (2)
supplies its uniform resolvent denominator.
