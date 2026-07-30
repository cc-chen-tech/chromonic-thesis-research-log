# Chapter 6 interaction-weighted angular tail bound

## Question

The preceding Fredholm reduction proves that the response-normalized Chapter
6 Hessian is molecular density times identity plus a compact self-adjoint
correction.  It also proves positive finite physical spectra at the tested
full-sphere cutoffs.  Compactness alone supplies no convergence rate, so it
does not by itself certify transfer of those finite margins to the continuum.

This note derives the first explicit continuum high-angular-sector bound from
the model itself.  It asks a deliberately strict question: are positivity of
the WLC covariance, normalizability of the annealed length spectrum, and the
exact Onsager eigenvalues already sufficient to dominate the observed finite
physical margin?

The answer at `L=4,8,12` is no.  That is a closed theorem-level diagnostic,
not a numerical failure: it identifies the stronger smoothing estimate still
required for unconditional continuum coercivity.

## Positive Birman-Schwinger reduction

On the nonconstant apolar response space, write the interaction as

```text
W = 2 d M K - (u M/5) P_2 <= 0.
```

Here `M` is molecular density, `d` is the excluded-volume angular scale, `K`
is the Onsager convolution, and `P_2` is the degree-two projector.  Define

```text
A = (-W)^(1/2),
D = A S A >= 0.                                      (1)
```

For the compact Fredholm correction `C`, let `B=A S^(1/2)`.  Then

```text
C = S^(1/2) W S^(1/2) = -B* B,
D = B B*.                                            (2)
```

The positive compact operators `D` and `-C` have the same nonzero spectrum,
but their physical subspaces are not obtained by removing the same raw
vectors.  Let `R_C` denote the known two-dimensional rotational subspace
contained in `ker(I+C)` and define

```text
R_D = B R_C.
```

Because `B*B=I` on `R_C`, this map is isometric there, and equation (2) makes
`R_D` the corresponding `+1` invariant subspace of `D`.  The physical `D`
space is therefore `R_D^perp`.  On these corresponding quotients, coercivity
of `G=M(I+C)` is equivalent to keeping the spectrum of `D` on `R_D^perp`
strictly below one.  Any additional `+1` eigenvectors remain in this
complement and correctly obstruct coercivity.  This construction neither
identifies the same geometric tangent vectors in both representations nor
asserts that the complete `+1` eigenspace is only two-dimensional.

## Fixed-density covariance domination

Before activity elimination, the WLC susceptibility is a positive sum of
occupation covariances.  For a chain of length `n` and real angular
perturbation `g`, define

```text
A_g(n) = integral_0^n g(U_s) ds.
```

Since `|A_g(n)| <= n ||g||_infinity`, its variance is bounded by
`n^2 ||g||_infinity^2`.  If `rho_n` is the annealed aggregate number density
and

```text
M_2 = sum_(n>=1) rho_n n^2,
```

then fixed-density activity elimination is a covariance Schur complement and
can only decrease the quadratic form.  Therefore

```text
0 <= <g,Sg> <= M_2 ||g||_infinity^2.                 (3)
```

This is a continuum statement.  It does not use a finite susceptibility
matrix.

## Annealed second-moment envelope

For a geometric component with ratio `0<=r<1`, the molecular and second
length moments satisfy

```text
m(r) = r/(1-r)^2,
s(r) = r(1+r)/(1-r)^3,
s(r)/m(r) = (1+r)/(1-r).
```

If `r_*<1` is the largest ratio in a positive spectral mixture, monotonicity
of the last expression gives

```text
M_2 <= M (1+r_*)/(1-r_*).                            (4)
```

The implementation obtains `r_*=exp(tau_*)` from the normalizable annealed
tail exponent `tau_*<0`.  At this stage `tau_*` is read from each finite
authoritative source.  Equation (4) is analytic, but using that source value
as a continuum constant remains diagnostic until the source itself is
enclosed.

## Harmonic tail

The repository uses unit-total-mass sphere measure and normalized real
spherical harmonics, for which the addition theorem is

```text
sum_(m=-l)^l |Y_lm(u)|^2 = 2l+1.                    (5)
```

Let `Q_L` project onto even degrees strictly above an even cutoff `L>=2`.
Apply equation (3) to `g=A Q_L v`, use Cauchy-Schwarz in harmonic coefficient
space, and take `||v||_2=1`.  Equation (5) gives

```text
<v,Q_L D Q_L v>
 <= M_2 sum_(even l>L) (2l+1)(-w_l),                (6)
```

where `w_l` is the degree-`l` eigenvalue of `W`.  The Maier-Saupe term is
supported only at degree two, so the unresolved tail obeys

```text
-w_l = 2 d M (-kappa_l),  l>L>=2.                   (7)
```

The exact factorial formula for the Onsager eigenvalues, together with the
standard central-binomial upper bound, yields

```text
0 < -kappa_l <= l^(-3),  even l>=4.                 (8)
```

Writing `L=2N` and bounding the resulting `n^-2` and `n^-3` series by their
integral tails gives

```text
||Q_L D Q_L|| <= delta_L,
delta_L = 2 d M M_2 [1/L + 1/(4L^2)].               (9)
```

Combining equations (4) and (9) produces a scalar bound requiring only
`M`, `d`, and `r_*`:

```text
delta_L
 <= 2 d M^2 (1+r_*)/(1-r_*)
       [1/L + 1/(4L^2)].                            (10)
```

The executable result is tighter than equation (10): it sums the exact
factorial-recurrence terms through degree 4096 and appends the analytic
inverse-cube remainder.  No fitted angular decay exponent or successive
cutoff difference enters the bound.

## Positive block completion

The raw harmonic projector `Q_L` need not preserve `R_D^perp`.  Use instead
the compatible exact decomposition

```text
H_high = R_D^perp intersect ran(Q_L),
H_low  = R_D^perp minus H_high.
```

The high sector is contained in `ran(Q_L)`, so equation (9) bounds the
compression of `D` to `H_high`.  For this orthogonal physical split,
positivity implies the block Cauchy-Schwarz bound

```text
|<p,D_PQ q>|^2
 <= <p,D_PP p><q,D_QQ q>.
```

Thus, if `||D_PP||<=alpha_L` and `||D_QQ||<=delta_L`, then

```text
||D_phys|| <= alpha_L + delta_L.                    (11)
```

Equation (11) is sharp for the extremal rank-one positive block and is
stronger than treating the off-diagonal block as an independent perturbation.
The sufficient coercivity condition is `alpha_L+delta_L<1`.

The finite physical margin `mu_L/M` supplies the observed value
`1-alpha_L` only for the finite source.  It is not yet an enclosure of the
exact continuum low block, because the stationary WLC source and rotational
quotient are also Galerkin approximations.

## Fresh production evidence

The fail-closed checker regenerated the authoritative coexistence source and
continued its axial field through `L=4,8,12`:

| L | M | observed M2 | bounded M2 | exact-recurrence weighted tail | universal weighted tail | observed interaction bound | envelope interaction bound | finite margin | envelope / margin | first even scalar cutoff |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2.26104368911 | 13.1058119049 | 13.7365064581 | 0.184077798816 | 0.265625000000 | 7.63664026257 | 8.00414038030 | 0.589609916516 | 13.5753150618 | 74 |
| 8 | 2.72735157671 | 20.8185825550 | 21.3479964443 | 0.105700967935 | 0.128906250000 | 8.40232125621 | 8.61599121014 | 0.684084796006 | 12.5949169759 | 120 |
| 12 | 2.74598432547 | 21.1365546901 | 21.6615668797 | 0.0742266482634 | 0.0850694444444 | 6.03142785655 | 6.18124286624 | 0.683088493686 | 9.04896352869 | 124 |

The exact-recurrence envelope already exceeds the finite margin by factors
between about 9 and 14.  The universal equation (10) is larger still, so it
is certainly insufficient at every tested cutoff.  The final column solves
the scalar universal inequality while freezing the state-dependent constants
at that row.  It is a scale diagnostic, not a prediction that the source,
quotient, or low block will remain unchanged up to that cutoff.

## Result and claim boundary

Established analytically:

- the negative interaction admits the positive Birman-Schwinger form (1)-(2);
- fixed-density activity elimination preserves the covariance upper bound
  (3);
- normalizability gives the annealed moment envelope (4);
- the exact Onsager spectrum and addition theorem give the explicit
  high-sector bounds (9)-(10);
- positivity gives the low-plus-high completion theorem (11).

Established computationally:

- fresh degree-4/8/12 phase, factorization, tail, moment-envelope, and finite
  physical-margin gates all close;
- both the observed-moment and scalar-envelope tails exceed the tested finite
  margins;
- the checker refuses to set any low-block, source, quotient, or continuum
  certification flag.

Not established:

- a continuum enclosure of the stationary WLC source and `tau_*`;
- a continuum enclosure of the low physical block;
- a cutoff-uniform construction of the rotational Goldstone quotient;
- unconditional continuum coercivity;
- uniformity in the joint high-degree and rigid-chain limit.

The rigorous conclusion is therefore a failed certificate, not a no-go
theorem:

```text
the present compactness + annealed normalizability + L-infinity covariance
bound does not certify transfer of the tested finite physical margins.
```

The next theorem must exploit WLC ellipticity more strongly than equation
(3), for example through a heat-semigroup or resolvent Sobolev smoothing
estimate that inserts angular derivatives and yields faster high-degree
decay.  That estimate must be paired with validated stationary-source and
Goldstone-quotient enclosures before equation (11) can certify the complete
continuum Hessian.

## Reproduction

```bash
PYTHONPATH=src /usr/bin/python3 scripts/check_chapter6_interaction_tail.py --mode smoke
/usr/bin/python3 -m pytest -q \
  tests/test_chapter6_interaction_tail.py \
  tests/test_chapter6_continuum_fredholm.py \
  tests/test_chapter6_terminal_theorem.py \
  tests/test_chapter6_spherical_wlc_generalized_stability.py \
  tests/test_chapter6_spherical_wlc_axisymmetric_stability.py
PYTHONPATH=src /usr/bin/python3 scripts/check_chapter6_interaction_tail.py --mode full
```

For the current authoritative rows, the production checker prints

```text
universal_tail_verdict=INSUFFICIENT_AT_TESTED_CUTOFF
continuum_coercivity=OPEN/LOW-BLOCK AND SOURCE ENCLOSURE NOT SUPPLIED
```

The first verdict is computed from the regenerated row and can change if the
finite-source universal tail falls below its margin.  The continuum verdict
remains open until independent source, low-block, and quotient enclosures are
supplied.
On the current macOS Accelerate-backed NumPy runtime, the authoritative finite
matrix products emit known spurious divide/overflow/invalid `matmul` warnings.
Every returned source array and diagnostic is separately required to be
finite; the warnings are not suppressed and are not treated as evidence.
