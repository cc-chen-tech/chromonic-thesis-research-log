# Chapter 5 Annealed WLC Population Boundary-Layer Split

## Central result

The growing all-mode annealed-population remainder is not a failure of the
finite-flexibility mechanism. It is the expected strong-norm signature of a
shrinking normalized angular boundary layer.

Within the radial harmonic WLC asymptote, the population correction has the
universal leading form

```text
delta f(theta)=alpha epsilon R(alpha theta^2),

epsilon=tau/g,

R(x)=4 exp(-x)[Ei(x/2)-EulerGamma-ln x].
```

Here `tau=lambda_eff-gamma_0` is the annealed tail gap, `g` is the top-two
even-sector WLC spacing, and `alpha` is the polar localization parameter. Along
the Chapter 5 rigid binodal,

```text
alpha~l_p^(4/5),
tau~l_p^(-1/2),
g~l_p^(-1/5),
epsilon~l_p^(-3/10).
```

Consequently,

```text
absolute L2 population correction  ~l_p^( 1/10),
relative L2 correction             ~l_p^(-3/10),
fixed smooth Legendre modes        ~l_p^(-11/10),
H^(-s), 0<=s<3                     ~l_p^(1/10-(2/5)s),
H^(-3) correction                  ~l_p^(-11/10)sqrt(log alpha),
H^(-s), s>3                        ~l_p^(-11/10).
```

Thus absolute L2 may grow, while relative shape error and every `H^(-s)` norm
with `s>1/4` vanish. Fixed-cutoff and boundary-layer-resolving paths are
nonuniform and path-dependent in absolute L2; full noncommutation would require
the additional existence of both iterated limits.

This is the missing interpretation of the earlier observation

```text
R01,R11 decrease,
but ||f_annealed-f_dominant||_2 increases.
```

## Model and claim boundary

The result applies to the Chapter 5 model with:

- annealed equilibrium polymerization;
- a wormlike-chain orientational propagator;
- homogeneous, apolar, axisymmetric ODFs;
- second-virial Onsager exclusion;
- the polar two-dimensional radial harmonic limit;
- exact infinite summation over aggregate length;
- an even-Legendre cutoff that resolves the shrinking angular layer.

The closed profile and norm powers are conditional on harmonic spectral/profile
convergence and uniform control of the reduced-resolvent constant `kappa_R`.
The exact finite-modal resolvent theorem now replaces termwise
excited-ladder summability at every checked endpoint. The endpoint certificates
do not prove uniform `kappa_R` control or a uniform nonlinear-binodal error
theorem as `l_p -> infinity`.

No salt, counterion, solvent, crowding, arbitrary three-dimensional
orientation, finite-packing correction, or material fit enters this result.

## Exact finite-modal starting point

Let the symmetric WLC generator have eigenpairs `(gamma_i,v_i)`, with dominant
index `d`, and define

```text
p_i=(v_i)_0,
x_i=gamma_i-lambda_eff<0,
G_ij^(k)=v_i^T T_k v_j.
```

The exact annealed segment-ODF coefficient is

```text
c_k
 =sum_ij p_i p_j D_1(x_i,x_j)G_ij^(k)
  /sum_i p_i^2 M_1(x_i).
```

Subtracting the dominant-state coefficient gives the exact decomposition

```text
c-c_d
 =(B_cross+B_diag+B_excited_cross)/M.
```

This identity is evaluated without a chain-length cutoff by
`chapter5_wlc_population_remainder.py`. The new calculation takes its polar
harmonic limit; it does not replace the exact endpoint identity.

## Radial harmonic ladder

Set

```text
x=alpha theta^2,
dmu=theta dtheta=dx/(2 alpha).
```

The normalized axisymmetric oscillator amplitudes are

```text
psi_n(theta)
 =sqrt(2 alpha) exp(-x/2)L_n(x),

integral psi_n psi_m dmu=delta_nm.
```

The harmonic spectrum and constant-state projections are

```text
gamma_n=gamma_0-n g,

p_n=<1|psi_n>
 =sqrt(2/alpha)(-1)^n.
```

The projection follows from the Laguerre Laplace transform

```text
integral_0^infinity exp(-x/2)L_n(x)dx=2(-1)^n.
```

For minimum chain length one, write the positive decay arguments as

```text
a_0=tau,
a_n=tau+n g.
```

The exact geometric length functions may be written

```text
C(a)=1/(exp(a)-1),
M(a)=-dC(a)/da,
D(a,b)=[C(a)-C(b)]/(b-a).
```

In the joint limit `tau/g=epsilon->0`, `g->0`, for each fixed `n>=1`,

```text
D(tau,tau+n g)/M(tau)
 =epsilon/n+o(epsilon),

M(tau+n g)/M(tau)
 =epsilon^2/n^2+o(epsilon^2).
```

The finite-modal reduced-resolvent theorem proves that the dominant/excited
block is first order and the normalization and excited/excited blocks are
second order whenever `kappa_R` is bounded. In the ideal harmonic ladder,
`kappa_R=sum n^-2=pi^2/6`; uniform convergence to that ladder remains an open
singular-limit step.

## Closed universal profile

The first-order cross correction is

```text
delta f(theta)
 =2 epsilon sum_(n>=1)(-1)^n psi_0(theta)psi_n(theta)/n.
```

Define

```text
S(x)=sum_(n>=1)(-1)^n L_n(x)/n.
```

The Laguerre generating function is

```text
sum_(n>=0)t^n L_n(x)
 =(1-t)^(-1)exp[-xt/(1-t)].
```

Integrating `[G(t,x)-1]/t` from `t=0` to `t=-1` gives

```text
S(x)=Ei(x/2)-EulerGamma-ln x,
S(0)=-ln 2.
```

Since `psi_0 psi_n=2 alpha exp(-x)L_n(x)`, the profile is

```text
delta f(theta)=alpha epsilon R(x),

R(x)=4 exp(-x)S(x).
```

The implementation evaluates the scaled expression directly. It uses the
entire-series representation for `x<=80` and a least-term truncated scaled
asymptotic expansion for larger `x`, avoiding an overflowing intermediate
`Ei(x/2)`.

## Exact profile identities

Laguerre orthogonality gives

```text
(1/2) integral_0^infinity R(x)dx=0.
```

Thus the correction preserves `P0=1` at first order.

Since

```text
x=L_0(x)-L_1(x),
```

only the `n=1` term contributes to the next moment, giving

```text
(1/2) integral_0^infinity x R(x)dx=2.
```

Independent Laguerre summation and split Gauss-Legendre quadrature give

```text
integral R(x)^2 dx=2.23009728697...,

C_BL
 =sqrt[(1/2) integral R(x)^2 dx]
 =1.055958637204... .
```

`C_BL` is universal. It is not fitted to the WLC continuation.

## Norm-splitting theorem

The dominant harmonic density is

```text
f_0(theta)=2 alpha exp(-x),
||f_0||_2=sqrt(alpha).
```

The cross correction therefore obeys

```text
||delta f||_2
 ~C_BL epsilon sqrt(alpha),

||delta f||_2/||f_0||_2
 ~C_BL epsilon.
```

Using `epsilon~l_p^(-3/10)` and `sqrt(alpha)~l_p^(2/5)` gives

```text
||delta f||_2~l_p^(1/10),

||delta f||_2/||f_0||_2~l_p^(-3/10).
```

The first statement explains the growing retained-mode norm. The second says
the population correction is nevertheless a vanishing fraction of the
dominant boundary-layer ODF.

## Fixed observables

For any fixed even `ell>0`,

```text
P_ell(cos theta)
 =1-ell(ell+1)theta^2/4+O(theta^4).
```

The zero-mass and second-moment identities yield

```text
delta c_ell
 ~-sqrt(2ell+1)ell(ell+1)epsilon/(2alpha).
```

Therefore

```text
delta c_ell=O(l_p^(-11/10)).
```

This provides the analytic reason scalar order parameters can converge much
faster than an unweighted norm over a growing modal set.

## Negative Sobolev topology

For coefficient weights

```text
[1+ell(ell+1)]^(-s),
```

the boundary-layer modal scale is `ell~sqrt(alpha)`. Counting the
`O(sqrt(alpha))` active modes and retaining the fixed low-mode contribution
gives

```text
||delta f||_(H^-s)
 = O(epsilon alpha^((1-s)/2)),           0<=s<3,
 = O(epsilon alpha^(-1)sqrt(log alpha)), s=3,
 = O(epsilon alpha^(-1)),                s>3.

l_p power = 1/10-(2/5)s,                 0<=s<3,
          = -11/10 with sqrt(log alpha), s=3,
          = -11/10,                      s>3.
```

The topology threshold is

```text
s>1/4  =>  ||delta f||_(H^-s)->0.
```

In particular,

```text
H^-1/2 power=-1/10,
H^-1   power=-3/10.
```

## Absolute-L2 cutoff-path nonuniformity

Let `P_L` project onto fixed Legendre degrees through `L`. The fixed-mode law
implies

```text
lim_(l_p->infinity)||P_L delta f||_2=0
```

for every fixed `L`. Sending `L` to infinity after this limit gives zero.

To resolve the physical angular layer, however, the cutoff must satisfy

```text
L~sqrt(alpha)~l_p^(2/5).
```

Along such a path,

```text
||P_L delta f||_2~l_p^(1/10).
```

Thus fixed-cutoff and boundary-layer-resolving paths are nonuniform and
path-dependent in absolute L2 within the stated harmonic asymptotic theory.
This calculation does not by itself prove that both full iterated limits exist
and differ; noncommutation is only a conditional consequence if they do. This
does not mean the normalized ODF becomes unphysical: relative L2 and all
`H^-s`, `s>1/4`, still converge.

## Authoritative continuation evidence

The checker reuses the exact object
`CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE`, the same finite seed, and the
same exact-infinite continuation controls as the population-remainder checker.
Each final endpoint supplies its own propagator, spectral population, physical
multiplier, and variational dominant shape.

All nine rows pass root, tail-normalizability, physical-crossing, paired-modal,
source-status, exact-population, and dominant-shape gates. The terminal
`l_p=300` endpoint passes the `10%` profile-asymptote gate; earlier rows are
retained as preasymptotic evidence and are not required to pass that terminal
gate.

| `l_p` | `L` | `alpha_var` | absolute L2 | relative L2 | `H^-1` | `P2` | cross/profile ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 20 | 6.5713 | 0.75140 | 0.28524 | 0.18483 | -0.35340 | 0.87682 |
| 20 | 24 | 11.3074 | 0.94445 | 0.27565 | 0.18280 | -0.27007 | 0.89220 |
| 30 | 28 | 15.7979 | 1.03431 | 0.25628 | 0.17030 | -0.20668 | 0.90583 |
| 50 | 40 | 24.1720 | 1.12876 | 0.22677 | 0.14993 | -0.13668 | 0.92611 |
| 70 | 42 | 31.9702 | 1.18384 | 0.20708 | 0.13608 | -0.10087 | 0.93908 |
| 100 | 44 | 42.9403 | 1.23898 | 0.18720 | 0.12210 | -0.07176 | 0.95162 |
| 150 | 56 | 59.9278 | 1.30017 | 0.16643 | 0.10757 | -0.04794 | 0.96406 |
| 200 | 58 | 75.8191 | 1.34320 | 0.15293 | 0.09823 | -0.03574 | 0.97144 |
| 300 | 62 | 105.2540 | 1.40050 | 0.13555 | 0.08642 | -0.02358 | 0.97715 |

The final cross/profile ratio is `0.97715`: the exact dominant/excited block is
within `2.3%` of the universal no-fit amplitude `C_BL R01`. Its systematic
approach from below is much stronger evidence than agreement of a fitted
power.

## Analytic powers versus endpoint powers

The analytic conditional powers and finite-window effective powers are

| quantity | analytic | endpoints `10 -> 300` |
|---|---:|---:|
| absolute L2 | 0.10000 | 0.18307 |
| relative L2 | -0.30000 | -0.21873 |
| cross relative L2 | -0.30000 | -0.19286 |
| `H^-1` | -0.30000 | -0.22351 |
| fixed `P2` | -1.10000 | -0.79595 |

The endpoint powers have the predicted signs and move toward the asymptotic
laws, but remain preasymptotic. They are numerical evidence only and do not
replace the derivation.

## Physical interpretation

The chain length scale grows as `tau^-1`, while orientation relaxes over the
contour scale `g^-1`. Their ratio

```text
epsilon=tau/g
```

is the fraction of a long aggregate occupied by orientational end regions.
Those end regions broaden the segment ODF by the universal profile `R(x)`.
Their fractional weight vanishes, but the angular peak itself narrows and its
absolute L2 norm diverges. The product of these two effects is the weak
`l_p^(1/10)` absolute growth.

This supplies the mechanism that the raw modal norm lacked:

> a positive annealed tail gap regularizes aggregate length at every validated
> finite-persistence endpoint,
> while chain ends generate a universal, vanishing-relative-weight angular
> shoulder whose absolute strong norm remains singular in the rigid limit.

## Chapter 5 theorem line

The defensible axisymmetric Chapter 5 chain is now

```text
alignment threshold
 -> orientation-driven long-chain enrichment
 -> finite-l_p exact-length normalizability
 -> singular rigid length/localization limit
 -> quantitative dominant heat-kernel neighborhood
 -> annealed population relative/weak convergence
    with absolute-L2 cutoff-path nonuniformity.
```

This resolves the previous ambiguity about the growing population remainder.
It does not close the full objective beyond the axisymmetric second-virial WLC
model.

## Remaining open problems

The following are not established here:

- a uniform error theorem for the self-consistent nonlinear binodal;
- a rigorous bound on the dominated harmonic-ladder remainder for the complete
  nonlinear WLC operator;
- arbitrary three-dimensional Chapter 6 cylinder orientation entropy;
- a final unified Onsager/Maier-Saupe free energy;
- salt, solvent, counterion, or crowding dependence;
- material-specific chromonic parameter inference.

The next Chapter 5-level mathematical step is to promote the dominated-ladder
assumption to an operator resolvent bound for the self-consistent generator.
The next full-thesis step is then a requirement-by-requirement audit of the
Chapter 5 binodal/fractionation closure before moving to Chapter 6.

## Reproduction

```bash
PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 \
  python scripts/check_chapter5_wlc_population_boundary_layer.py --mode smoke

PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 \
  python scripts/check_chapter5_wlc_population_boundary_layer.py --mode full
```

Smoke mode explicitly prints `full_continuation=SKIPPED/NOT RUN`. Only full
mode makes the nine-endpoint evidence claim.

## Verification and independent review

Fresh verification after the final claim corrections produced:

```text
focused boundary-layer tests: 56 passed
adjacent Chapter 5 theory tests: 310 passed in 234.11 s
py_compile: passed
smoke checker: passed, full continuation explicitly not run
full checker: nine endpoints closed; terminal cross/profile ratio=0.977154478210
git diff --check: passed
```

Independent review first found three Important claim-boundary defects and no
Critical defect: the missing `H^{-s}` saturation at `s=3`, an overstatement of
the rowwise profile gate, and an overstatement of full limit noncommutation. It
also requested that finite-persistence normalizability be tied to a positive
tail gap. All four points were corrected. The same reviewer then repeated a
focused read-only review and reported no Critical or Important findings with
verdict `Approved` (`56 passed` in its focused verification).

During self-review, an independent profile-series regression at large `x`
exposed premature convergence before the series-term peak. The stopping rule
now requires the term index to be past that peak; tests cover `x=40,80,100,200`
and continuity across the implementation switch.
