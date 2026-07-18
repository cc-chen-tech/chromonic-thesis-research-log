# Chapter 6 WLC occupation-marginal smoothing theorem

## Question

The preceding Chapter 6 Fredholm reduction writes the response-normalized
Hessian as molecular density times identity plus a compact interaction
correction.  A universal covariance estimate gave only an `L^-1` angular-tail
bound and exceeded the finite physical margin by factors between about 9 and
14 at the tested cutoffs.  Compactness was therefore known, but its available
quantitative bound was too weak to transfer finite stability to the continuum.

This note asks whether finite WLC persistence supplies a model-native local
smoothing estimate that removes the harmonic multiplicity sum.  The answer is
yes.  A second-length-moment-weighted angular marginal gives an ordered-phase
`L^-3` interaction tail, and the isotropic state has an exact `L^-5` baseline.
At the finite degree-12 production source the new conservative tail is smaller
than the observed physical margin.  Continuum coercivity nevertheless remains
open because the finite marginal maximum is not yet a certified continuum
upper bound.

## Second-moment occupation marginal

Let `rho_n` denote the annealed number density of chains with integer contour
length `n`, and let `U_s` be the orientation at contour position `s`.  Define

```text
M_2 = sum_(n>=1) rho_n n^2.                         (1)
```

The normalized second-moment occupation marginal `p_2` is defined weakly by

```text
M_2 integral p_2(u) phi(u) du
 = sum_(n>=1) rho_n n
     integral_0^n E[phi(U_s)] ds.                  (2)
```

Taking `phi=1` proves normalization.  Positivity of the exact WLC path measure
proves

```text
p_2(u) >= 0,
integral p_2(u) du = 1.                            (3)
```

The extra factor `n` in (2) is essential: after integration over the `n`
segments, each chain contributes weight `n^2`, matching (1).  Thus `p_2`
selectively probes the angular localization of the long chains that dominate
the annealed second moment.

## Local covariance bound

For a real angular perturbation `g`, define the path occupation

```text
A_g(n) = integral_0^n g(U_s) ds.
```

Pathwise Cauchy-Schwarz gives

```text
A_g(n)^2
 <= n integral_0^n g(U_s)^2 ds.                   (4)
```

Before fixing molecular density, the WLC susceptibility is the positive sum
of these second moments.  Eliminating the scalar activity at fixed density is
a covariance Schur complement and cannot increase the quadratic form.
Equations (2)-(4) therefore yield

```text
0 <= <g,Sg>
   <= M_2 integral p_2(u) g(u)^2 du
   <= M_2 P_2 ||g||_2^2,
P_2 = ||p_2||_infinity.                            (5)
```

This is the key improvement over the earlier bound
`<g,Sg> <= M_2 ||g||_infinity^2`.  Equation (5) controls the response in the
same `L^2` norm as the Onsager interaction, so no addition-theorem sum over
unresolved harmonic degeneracies appears.

## Ordered interaction tail

On nonconstant apolar modes, the negative interaction has the positive
Birman-Schwinger representation

```text
D = (-W)^(1/2) S (-W)^(1/2) >= 0,
W = 2 d M K - (u M/5) Pi_2.                        (6)
```

Here `M` is molecular density, `d` is the angular excluded-volume scale, `K`
is the Onsager convolution, and `Pi_2` is the Maier-Saupe degree-two
projector.  Let `Q_L` project onto even degrees above an even `L>=2`.  The
Maier-Saupe term is absent from this sector.  Applying (5) to
`g=(-W)^(1/2)Q_L v` gives

```text
||Q_L D Q_L||
 <= 2 d M M_2 P_2
      max_(even l>L) (-kappa_l).                   (7)
```

The exact even Onsager magnitudes decrease with degree, so the maximum is at
`l=L+2`.  The established factorial recurrence and inverse-cube envelope give

```text
0 < -kappa_(L+2) <= (L+2)^(-3),

||Q_L D Q_L||
 <= delta_L,
delta_L = 2 d M M_2 P_2/(L+2)^3.                  (8)
```

Equation (8) is an `L^-3` operator-max bound.  The implementation reports both
the exact-spectrum form of (7) and the more conservative inverse-cube form of
(8).

## Transfer-spectrum reconstruction

Let `gamma_i` and `U` be transfer-generator eigenvalues and eigenvectors,
`lambda` the annealed multiplier, and

```text
x_i = gamma_i-lambda < 0,
c(x) = exp(x)/(1-exp(x)),
m(x) = exp(x)/(1-exp(x))^2,
s(x) = exp(x)(1+exp(x))/(1-exp(x))^3.              (9)
```

The ordinary molecular harmonic density uses the divided difference of
`c`.  Multiplication by the additional chain length in (2) differentiates the
geometric series and replaces it by the divided difference of `m`:

```text
R_ij = (m(x_i)-m(x_j))/(x_i-x_j),  i != j,
R_ii = s(x_i).                                     (10)
```

For boundary projections `a_i`, Gaunt multiplication tensors `T_c`, and
activity amplitude `z`, the weighted harmonic modes are

```text
q_c = z sum_ij a_i a_j R_ij (U^T T_c U)_ij.        (11)
```

The constant mode identity is

```text
q_0 = M_2.                                         (12)
```

The test suite independently sums every finite chain length through `n=160`
for a nonzero ordered degree-two field and reproduces (10)-(11), including
degenerate transfer eigenvalues.  The finite diagnostic reconstructs

```text
p_2^(L)(u) = sum_c (q_c/M_2) Y_c(u).               (13)
```

Equation (13) is not clipped.  A finite harmonic Galerkin semigroup is not
pointwise positivity preserving, so negative ringing is a real diagnostic of
the source enclosure still missing; it is not evidence that the exact path
marginal violates (3).

## Isotropic WLC baseline

In the isotropic state, a normalized harmonic of degree `l>0` relaxes at

```text
omega_l = l(l+1)/(2 l_p).                          (14)
```

For a chain of length `n`, direct integration of the stationary WLC
correlation gives

```text
E[A_g(n)^2]
 = 2 [n/omega_l - (1-exp(-omega_l n))/omega_l^2].  (15)
```

The nonconstant harmonic has no covariance with total molecular mass, so the
fixed-density Schur complement does not change it.  Summing (15) gives

```text
S_l
 = 2 sum_(n>=1) rho_n
     [n/omega_l - (1-exp(-omega_l n))/omega_l^2]
 <= 2 M/omega_l
  = 4 M l_p/[l(l+1)].                              (16)
```

Combining (16) with the inverse-cube Onsager spectrum yields

```text
||Q_L D_iso Q_L||
 <= 8 d M^2 l_p/[(L+2)^4(L+3)].                   (17)
```

The isotropic `L^-5` rate is an exact analytic baseline for WLC diffusive
smoothing.  It is not used as an ordered-state substitute.

## Fresh production evidence

The production checker regenerated the authoritative axisymmetric
coexistence source, embedded it on the full sphere, rebuilt the generalized
stability and Fredholm factorization, and then evaluated (10)-(17):

| L | M | M2 | min p2^(L) | max p2^(L) | exact tail | inverse-cube tail | isotropic tail | finite margin | exact/margin | inverse-cube/margin |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2.26104368911 | 13.1058119049 | -0.291662287187 | 7.23262104165 | 1.15068528675 | 1.38912996564 | 0.0315575220004 | 0.589609916516 | 1.95160436505 | 2.35601526828 |
| 8 | 2.72735157671 | 20.8185825550 | -0.124654050350 | 13.5128906726 | 0.946162804410 | 1.07415902380 | 0.00378684555351 | 0.684084796006 | 1.38310748892 | 1.57021326898 |
| 12 | 2.74598432547 | 21.1365546901 | -0.00832051836725 | 14.9482469709 | 0.402496189890 | 0.442656091204 | 0.000732792022907 | 0.683088493686 | 0.589229936692 | 0.648021589143 |

The constant-mode reconstruction errors are respectively
`8.704e-14`, `3.801e-13`, and `3.908e-13`; normalization errors are
`1.066e-14`, `4.574e-14`, and `2.509e-14`.  The transfer-spectrum identities
therefore close to binary64 accuracy.

The old universal tail exceeded the finite margin by a factor `9.049` even at
`L=12`.  The new exact and inverse-cube bounds are instead only `0.589` and
`0.648` times that margin.  Thus the interaction high sector is no longer the
dominant numerical obstruction at the finest tested source.

However, `p_2^(12)` still reaches `-0.00832`, and its observed maximum changes
from `13.51` at `L=8` to `14.95` at `L=12`.  These data do not enclose the exact
continuum `P_2`.  The checker consequently reports

```text
finite_interaction_high_tail=INSUFFICIENT_AT_L4_L8/SUBMARGIN_AT_L12
finite_marginal_positivity=NOT_CLOSED_AT_TESTED_CUTOFFS
continuum_coercivity=OPEN/SOURCE MARGINAL-CAP LOW-BLOCK AND QUOTIENT ENCLOSURES NOT SUPPLIED
```

## Physical mechanism and rigid limit

Finite persistence length inserts rotational diffusion along every aggregate.
Equation (5) says that orientational response is limited by a local occupation
density rather than by the worst pointwise amplitude of an arbitrary test
function.  This is the precise mechanism by which flexibility suppresses the
unbounded angular leverage of very long chains.

The same theorem identifies how the rigid singularity can return.  A uniform
ordered tail requires a persistence-uniform cap on `P_2`.  As `l_p` increases,
the path heat kernel loses smoothing and the long-chain weighted occupation
marginal may sharpen.  If `P_2` diverges, (8) loses uniformity even though it
remains valid at every fixed finite persistence.  This connects the Chapter 6
angular stability problem directly to the Chapter 5 rigid-limit singularity.

## Claim boundary

Established analytically:

- the exact continuum local covariance inequality (5);
- the ordered `L^-3` interaction-tail theorem (7)-(8);
- the divided-mass transfer formula (10)-(12);
- the isotropic susceptibility identity and `L^-5` tail (14)-(17).

Established computationally:

- an independent finite-length reconstruction of the weighted marginal;
- fresh phase, generalized stability, Fredholm, marginal, and formula gates at
  `L=4,8,12`;
- the conservative finite-source high tail is sub-margin at `L=12`;
- finite marginal negativity is decreasing but not closed.

Not established:

- a continuum enclosure of the ordered stationary source;
- a certified continuum upper bound on `P_2`;
- a continuum enclosure of the low physical block;
- a cutoff-uniform construction of the rotational quotient;
- unconditional continuum coercivity;
- persistence-uniformity in the rigid limit.

The defensible conclusion is:

```text
finite WLC diffusion supplies an explicit occupation-marginal smoothing law
that reduces the ordered interaction tail from L^-1 to L^-3 and makes it
sub-margin at the degree-12 source, but source, marginal-cap, low-block, and
Goldstone-quotient enclosures are still required for a continuum theorem.
```

## Reproduction

```bash
PYTHONPATH=src:. /usr/bin/python3 \
  scripts/check_chapter6_wlc_marginal_smoothing.py --mode full

/usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_marginal_smoothing.py
```
