# Chapter 5 rigorous finite-modal local root

## Question

The earlier branch certificate checked that the complete coexistence Jacobian
was numerically nonsingular.  That supports an implicit-function
interpretation, but it does not by itself prove that a true root lies near the
computed vector.  This record closes that narrower gap at the baseline
`l_p=10` endpoint in the retained `P20` angular basis.

The physical model is unchanged: axisymmetric annealed WLC--Onsager,
`beta=1`, `J=0`, `d=1`, and `U=0`, with aggregate length summed to infinity.

## Enclosed equation

The square variable vector is

```text
(rho_I, rho_N, w_2, w_4, ..., w_20, lambda_N),
```

and the 13 residuals are the ten nematic field equations, the nematic mass
equation, equality of the physical multiplier, and equality of osmotic
pressure.

The implementation builds the even-Legendre Gaunt tensor and Onsager
eigenvalues from exact rational formulas and Arb `pi`.  Aggregate length is
not truncated: for the finite angular transfer matrix `B`, the population and
its first two derivatives use the exact resolvent

```text
R = (I-B)^(-1).
```

Arb block-matrix exponentials enclose the first and second Frechet
derivatives.  An Arb spectral enclosure proves that the transfer remains
normalizable throughout the trial box.

## Krawczyk result

Around the saved baseline vector, use the componentwise box

```text
|delta x_i| <= 1e-6.
```

A separately enclosed center residual and the full-box Jacobian are passed to
directed Decimal Krawczyk arithmetic.  At 160-bit Arb precision the checker
reports:

```text
dimension                         13
maximum angular degree            20
Krawczyk relative image radius    0.120390274633
isotropic tail-gap lower bound    0.697933037208
nematic tail-gap lower bound      0.369753557757
strict inclusion                  true
```

Since the Krawczyk image lies strictly inside the original box, there exists
exactly one zero of the retained finite-modal coexistence residual in that
box.

## Nonzero persistence interval

Let `s=log(l_p/10)` and write the branch in tangent coordinates

```text
x = x_0 + t s + y.
```

The code encloses the complete log-persistence derivative `F_s`.  It bounds
the predictor residual by integrating `F_x t+F_s` throughout the tube, so the
first-order tangent cancellation is retained rigorously rather than lost to
an uncorrelated `(x,l_p)` box.  With `|y_i|<=1e-6`, the interval

```text
|s| <= 1e-5
```

closes uniformly, with Krawczyk relative image radius `0.68165`.  Thus every
finite-modal problem in that nonzero persistence interval has one local root
inside its affine predictor box.  The same construction at half-width
`3e-5` fails strict inclusion and is reported open.

Assembling this one certified tube against the declared target
`10<=l_p<=300` fails closed.  The first uncovered interval is

```text
[10 exp(1e-5), 300] = [10.0001000005..., 300].
```

This is a quantitative stopping point, not a geometrically chosen
neighborhood.  The old nine-point numerical atlas is not promoted.

Reproduce with the python-flint runtime:

```bash
PYTHONWARNINGS=error PYTHONPATH=src \
  /Users/luicy/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
  scripts/check_chapter5_wlc_arb_local_root.py
```

## Claim boundary

This is a rigorous local existence-and-uniqueness result for one
finite-angular-basis endpoint and a small nonzero persistence segment.  It is
exact in aggregate length.  It does not yet prove:

- that the `P20` root is within a certified distance of the continuum-angular
  root;
- an overlapping persistence atlas from `l_p=10` to `300`;
- uniqueness between the nine sampled persistence lengths;
- absence of disconnected coexistence branches outside this local box;
- global free-energy selection.

Those statements still require the angular-tail certificate and a
parameter-dependent interval atlas.
