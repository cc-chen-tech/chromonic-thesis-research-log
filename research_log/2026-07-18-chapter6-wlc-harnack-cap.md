# Chapter 6 WLC Harnack marginal cap

## Question

The preceding marginal-smoothing package reduced the ordered interaction tail
to

```text
||Q_L D Q_L||
 <= 2 d M M_2 ||p_2||_infinity (-kappa_(L+2)).       (1)
```

Its unresolved source constant was the exact positive second-length-moment
angular marginal cap

```text
P_2 = ||p_2||_infinity.                              (2)
```

The finite harmonic reconstruction could not supply a continuum cap: its
quadrature minimum was still negative at `L=12`.  The question here is more
basic and analytic:

> Does finite WLC flexibility itself prevent `p_2` from developing an
> unbounded angular spike, independently of a finite modal reconstruction?

The answer is yes.  The resulting universal constant is finite but too loose
to close the current continuum-coercivity inequality.

## Free apolar heat-kernel enclosure

With normalized orientation measure, the free WLC heat kernel on the even
subspace of `S^2`, equivalently `RP^2`, is

```text
H_t^+(x)
 = sum_(l even >= 0) (2l+1)
   exp[-t l(l+1)/(2 l_p)] P_l(x),
x=|u.v| in [0,1].                                    (3)
```

The implementation does not assume that the maximum lies at `x=1` or that
the minimum lies at `x=0`.  This matters because spherical heat-kernel
monotonicity does not immediately prove monotonicity of the antipodally
symmetrized projective kernel.  For context, sphere monotonicity is proved in
[Alonso-Oran et al.](https://arxiv.org/abs/1807.11072), while global sharp
estimates on compact rank-one symmetric spaces are given by
[Nowak, Sjogren, and Szarek](https://arxiv.org/abs/1905.10581).  Neither
result is used as an unproved extremum-location shortcut here.

For an even terminal degree `N`, write the finite sum as `S_N` and set

```text
a = t/(2 l_p),
D_N = sum_(l even <=N)
      (2l+1) exp[-a l(l+1)] l(l+1)/2.                (4)
```

The Legendre bound `||P_l'||_infinity=l(l+1)/2` controls each interval of a
uniform projective grid.  If `a(2N+1)^2>=2`, the omitted all-degree majorant is
decreasing and

```text
T_N
 <= integral_N^infinity (2x+1) exp[-a x(x+1)] dx
 = exp[-a N(N+1)]/a.                                 (5)
```

For grid spacing `Delta x` and explicit binary64 allowance `E_N`, the global
enclosure is

```text
H_min >= min_grid S_N - D_N Delta x/2 - T_N - E_N,
H_max <= max_grid S_N + D_N Delta x/2 + T_N + E_N.   (6)
```

Only a strictly positive lower bound is accepted.  The ratio

```text
R_H(t) = H_max/H_min                                 (7)
```

then bounds the heat kernel on the complete projective interval.

## Harnack theorem for the exact WLC bridge

Let

```text
G_h = Delta/(2 l_p) - h,
f_s = exp(s G_h) 1,
B >= osc(h).                                         (8)
```

Feynman-Kac comparison gives

```text
exp(-t h_max) H_t^+ <= K_t^h <= exp(-t h_min) H_t^+.
                                                               (9)
```

Fix any `t0>0`.  For `s<t0`, direct comparison gives
`max f_s/min f_s <= exp(t0 B)`.  For `s>=t0`, split off a semigroup interval
of length `t0` and use (9):

```text
max f_s/min f_s
 <= exp(t0 B) R_H(t0)
 = C(t0).                                             (10)
```

The segment bridge of a chain of length `n` is

```text
b_(n,s)(u) = f_s(u) f_(n-s)(u)/Z_n.                  (11)
```

Both factors satisfy (10), so its maximum-to-minimum ratio is at most
`C(t0)^2`.  Its normalized mean is one, hence

```text
||b_(n,s)||_infinity <= C(t0)^2.                      (12)
```

The marginal `p_2` is a convex combination of these bridge densities.  Thus

```text
P_2
 <= exp(2 t0 B) R_H(t0)^2.                           (13)
```

This statement is independent of chain length and of the annealed length
weights, provided their second moment is normalizable as required by the
preceding package.

## Source-independent field range

At a stationary unified Onsager/Maier-Saupe source,

```text
h = 2 d M K*p - (u M/5) Pi_2 p                       (14)
```

up to an irrelevant constant.  Since `K=|u x v|` ranges over `[0,1]`, and
the normalized second-Legendre convolution ranges over `[-1/2,1]`,

```text
B_univ = M [2d + (3/2)u]                             (15)
```

is a source-independent oscillation bound.  Equations (13)-(15) prove:

> **Finite-flexibility regularization theorem.** For every finite `l_p`,
> finite molecular density `M`, and normalizable annealed WLC stationary
> source in the axis-free unified Onsager/Maier-Saupe model, the exact positive
> second-moment angular marginal has a finite `L^infinity` cap.

The theorem is conditional only on the model's finite scalar controls and
normalizability, not on positivity of a finite Galerkin reconstruction.

## Production evaluation

The checker regenerated the authoritative nematic sources at `L=4,8,12` and
used

```text
d=0.7,
u=0.4,
l_p=10,
N=40,
grid points=65537,
t0 in {1.20,1.25,...,2.20}.
```

Each candidate time independently proves (13).  The smallest cap on this
declared finite schedule is reported as the best tested cap, not as a
continuous optimum.

| `L` | `M` | `B_univ` | best `t0` | `H_min` | `H_max` | `P_2` cap | observed finite `p_2` max | cap / observed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2.26104368911 | 4.52208737822 | 1.70 | 0.0104506022085 | 6.05216368196 | 1.59535933975e12 | 7.23262104165 | 2.20578311869e11 |
| 8 | 2.72735157671 | 5.45470315342 | 1.55 | 0.00548926811791 | 6.62121922829 | 3.21058546376e13 | 13.5128906726 | 2.37594275092e12 |
| 12 | 2.74598432547 | 5.49196865094 | 1.55 | 0.00548926811791 | 6.62121922829 | 3.60375497432e13 | 14.9482469709 | 2.41082113598e12 |

The resulting ordered-tail bounds remain far above the observed finite
physical margin:

| `L` | exact-spectrum tail | inverse-cube tail | exact tail / margin | inverse-cube tail / margin |
|---:|---:|---:|---:|---:|
| 4 | 2.53816218044e11 | 3.06411942788e11 | 4.30481596280e11 | 5.19685870615e11 |
| 8 | 2.24802865633e12 | 2.55214034592e12 | 3.28618421203e12 | 3.73073683383e12 |
| 12 | 9.70346321739e11 | 1.06716466065e12 | 1.42052798533e12 | 1.56226414368e12 |

Therefore:

```text
finite-flexibility regularization = CLOSED,
universal-cap sharpness           = FINITE BUT NOT SUBMARGIN,
continuum coercivity               = OPEN.            (16)
```

The numerical cap uses the finite-source value of `M`; it is not promoted to
a continuum source enclosure.  The analytic theorem itself applies for every
finite `M`.

## Rigid-limit diagnostic

At the `L=12` density and fixed interaction controls, the same declared time
schedule gives

| `l_p` | best tested `P_2` cap |
|---:|---:|
| 2 | 5.11647419402e6 |
| 5 | 2.45976115610e9 |
| 10 | 3.60375497432e13 |

The rapid growth is the expected loss of heat-kernel mixing as rotational
diffusion vanishes.  Analytically, for fixed `t0`, `l_p -> infinity` drives the
projective heat kernel toward a delta kernel, so `H_min -> 0` and (13) loses
control.  This is the required mechanism-level statement: finite flexibility
regularizes the angular marginal, while the rigid limit is singular.

## Verification

```text
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 \
  scripts/check_chapter6_wlc_harnack_cap.py --mode full

finite_flexibility_regularization=CLOSED
universal_cap_sharpness=FINITE/BUT_NOT_SUBMARGIN
continuum_coercivity=OPEN/SOURCE LOW-BLOCK QUOTIENT AND SHARP CAP ENCLOSURES NOT SUPPLIED
check=passed: Chapter 6 WLC Harnack cap theorem closed
```

The focused checker/module suite contains independent series, formula,
schedule, rigid-trend, and injected fail-closed tests.

## Claim boundary and next step

This package proves a new analytic part of the Chapter 6 mechanism:

```text
finite WLC diffusion + bounded self-consistent field
=> finite exact second-moment angular concentration.              (17)
```

It does not prove that the stationary source is enclosed, does not give a
sharp source-specific `P_2`, and does not enclose the low physical block or
Goldstone quotient.  The universal Harnack constant is too loose by roughly
12 orders of magnitude at `L=12`.

The next defensible route is therefore not a broader parameter scan.  It is
an a posteriori enclosure of the actual stationary source:

1. bound the omitted source harmonics from the WLC elliptic equation;
2. turn the finite `p_2` reconstruction into a Sobolev or analytic-norm
   interval enclosure;
3. enclose the low physical block and rotational quotient;
4. combine those sharp constants with the already submargin finite high tail.

Only after those four items close can the current Chapter 6 ordered source be
called continuum coercive.
