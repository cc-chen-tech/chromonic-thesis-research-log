# Chapter 5 WLC Rigid-Limit Singularity

## Result in one sentence

The annealed finite-persistence WLC binodal does not converge to a finite rigid
annealed binodal.  Its high-persistence boundary layer predicts

```text
rho_N       ~ l_p^(1/5),
<l>_N       ~ l_p^(1/2),
-tau_WLC    ~ l_p^(-1/2),
1-S_N       ~ l_p^(-4/5),
modal scale ~ l_p^(2/5).
```

Thus every finite-`l_p` tail can remain normalizable while the rigid limit is
singular: the tail gap closes, the mean length and nematic density diverge,
and the angular distribution becomes a shrinking boundary layer.

## Polar WLC boundary layer

Near the nematic pole, expand the nonconstant field as

```text
Wbar(theta)=Wmin+k theta^2/2+O(theta^4).
```

The WLC generator

```text
A=(1/(2l_p))nabla_u^2-Wbar
```

reduces locally to a radial two-dimensional harmonic oscillator.  With

```text
alpha=sqrt(k l_p),
```

its dominant spectral data are

```text
zeta_max=-Wmin-sqrt(k/l_p)+O(l_p^-1),              (1)
|<1|psi_0>|^2=2/alpha+o(alpha^-1),                 (2)
1-S_0=3/(2alpha)+o(alpha^-1).                      (3)
```

The local segment distribution is

```text
p(t)=alpha/pi exp(-alpha |t|^2),
```

where `t` is the two-dimensional small-angle vector.

For a prescribed smooth `P2` field, exact matrix-generator checks give:

| `l_p` | spectral-gap relative error | dominant-overlap relative error |
|---:|---:|---:|
| 100 | 1.95e-2 | 2.05e-2 |
| 1000 | 6.12e-3 | 6.22e-3 |
| 10000 | 1.93e-3 | 1.94e-3 |

Both errors decrease with persistence and verify the constants in (1)-(2),
not only their powers.

## Exact modal pole geometry

For modal coefficients `w_L` in the orthonormal basis
`sqrt(2L+1)P_L`, the field value and curvature are

```text
Wmin=sum_(L>=2) w_L sqrt(2L+1),

k=-1/2 sum_(L>=2)
    w_L sqrt(2L+1)L(L+1).                          (4)
```

The implementation evaluates (4) analytically and independently checks it
against direct small-angle field differences.  This also supplies a precise
diagnostic for when the polar harmonic approximation is inapplicable:
`k<=0` or a lower off-pole minimum is rejected.

## Self-consistent Onsager curvature

At small angle,

```text
|sin gamma|=|t-t'|+higher-order terms.
```

For the Gaussian segment distribution,

```text
K(t)=int p(t')|t-t'|d^2t',
K''(0)=1/2 <1/|t'|>=sqrt(pi alpha)/2.
```

The field equation `W=2d rho K` therefore gives

```text
k=d rho sqrt(pi alpha),
alpha=sqrt(k l_p).
```

Solving yields

```text
k=(d rho sqrt(pi))^(4/3) l_p^(1/3),                (5)
alpha=(d rho sqrt(pi))^(2/3) l_p^(2/3),            (6)
sigma_theta=alpha^(-1/2)
           =(d rho sqrt(pi)l_p)^(-1/3).             (7)
```

At fixed density the angular modal demand would scale as `l_p^(1/3)`.  The
coexistence density also changes with persistence, modifying this to the final
`l_p^(2/5)` law below.

## Dominant annealed tail

The long-chain partition factor is

```text
Qbar_l ~ (2/alpha) exp(zeta_max l).
```

Define

```text
delta=lambda_eff-zeta_max=-tau_WLC>0.
```

Then

```text
rho_l ~ exp(-beta J)(2/alpha)exp(-delta l).
```

With `m_N=1/(1-exp(-delta))`, exact geometric mass balance in the dominant
tail is

```text
rho_N=exp(-beta J)(2/alpha)m_N(m_N-1).              (8)
```

This equation explains why the spectral overlap matters.  As angular
localization narrows, the constant-to-ground-state overlap vanishes, forcing
the tail gap to close and the mean length to grow in order to retain finite
molecular mass.

## Chemical potential and pressure

For the isotropic geometric branch,

```text
mu_I=-log r_I-d pi rho_I/2,
rho_I=exp(-beta J)r_I/(1-r_I)^2,
Pi_I=rho_I/m_I+d pi rho_I^2/4.                     (9)
```

For the narrow nematic Gaussian,

```text
<|t-t'|>=sqrt(pi/(2alpha)),
Pi_N=rho_N/m_N+d rho_N^2 sqrt(pi/(2alpha)).         (10)
```

The constant Onsager gauge cancels in the physical nematic multiplier.  The
field minimum and harmonic zero-point gap are equal at leading order, giving

```text
mu_N=delta
     -2(d rho_N sqrt(pi))^(2/3)l_p^(-1/3)
     +lower-order terms.                            (11)
```

## Why the density exponent is one fifth

Assume `rho_N=R l_p^p`.  Equations (6) and (10) give

```text
Pi_N,ex=O(l_p^((5p-1)/3)).
```

Pressure equality with a finite isotropic pressure requires

```text
p=1/5.                                              (12)
```

Substitution into the other boundary-layer quantities gives

```text
rho_N ~ R l_p^(1/5),                                (13)
m_N ~ M l_p^(1/2),                                  (14)
delta ~ M^(-1)l_p^(-1/2),                           (15)
1-S_N ~ C_S l_p^(-4/5),                             (16)
modal scale ~ l_p^(2/5).                            (17)
```

The finite-`l_p` result is therefore not a regular perturbation of a fixed
rigid binodal.

## Asymptotic constants

The limiting isotropic density is determined by

```text
mu_I(rho_I*)=0.                                     (18)
```

For `beta=1`, `J=0`, and `d=1`, the generated values are

```text
rho_I* = 0.714825994285,
m_I*   = 1.48225556465,
Pi_I*  = 0.883575335323.
```

Let `q=exp(-beta J)`.  The nematic prefactors are

```text
R=[sqrt(2)Pi_I*/(d^(2/3)pi^(1/3))]^(3/5),          (19)
M=sqrt(Pi_I*/(sqrt(2)q)),                           (20)
C_S=3/[2(dR sqrt(pi))^(2/3)].                       (21)
```

For the same reference parameters,

```text
R       = 0.909128295130,
M       = 0.790431598114,
1/M     = 1.26513160960,
C_S     = 1.09133441726.
```

The implementation verifies independently that (19) reproduces the limiting
pressure and that (20), together with the localization amplitude, reproduces
the molecular-mass amplitude in (8).

## Generated finite-persistence comparison

Reproduction command:

```bash
PYTHONPATH=src:. python -W error \
  scripts/check_chapter5_wlc_rigid_asymptotics.py
```

The script re-solves the degree-28, `Lmax=160` coexistence endpoints rather
than copying the previous table:

| `l_p` | `rho_I` | `rho_N` | mean N | `S_N` | `delta` |
|---:|---:|---:|---:|---:|---:|
| 10 | 1.971579 | 2.365512 | 2.845467 | 0.639100 | 0.370015 |
| 30 | 1.556257 | 2.277017 | 3.759873 | 0.817092 | 0.246763 |
| 100 | 1.315598 | 2.621979 | 6.242495 | 0.933502 | 0.138361 |

All roots close, all tails remain normalizable, and the length-cutoff gate
passes.  From `l_p=30` to 100, the generated effective powers are

| quantity | measured power | predicted power |
|---|---:|---:|
| `rho_N` | 0.1172 | 0.2 |
| mean N | 0.4211 | 0.5 |
| `delta` | -0.4805 | -0.5 |
| `1-S_N` | -0.8404 | -0.8 |

The tail and order exponents are already close to the boundary-layer values.
Density and mean length retain larger preasymptotic corrections, as expected
because `rho_I` is still well above its limiting value and typical chains are
not yet purely ground-state dominated.

Useful scaled combinations are

| `l_p` | `rho_N/l_p^0.2` | `mean_N/l_p^0.5` | `delta l_p^0.5` | `(1-S_N)l_p^0.8` |
|---:|---:|---:|---:|---:|
| 10 | 1.4925 | 0.8998 | 1.1701 | 2.2771 |
| 30 | 1.1533 | 0.6865 | 1.3516 | 2.7793 |
| 100 | 1.0438 | 0.6242 | 1.3836 | 2.6473 |

The asymptotic constants are `R=0.9091`, `M=0.7904`, `1/M=1.2651`, and
`C_S=1.0913`.  Current values should not be fitted to replace those constants;
they quantify how far the available branch remains from the leading limit.

## Consequence for numerical convergence

Along coexistence,

```text
sigma_theta~l_p^(-2/5).
```

A Legendre representation therefore requires a modal degree growing at least
as `l_p^(2/5)`.  Simultaneously,

```text
mean_N~l_p^(1/2),
```

so the required length cutoff also diverges.  Modal and length refinement
cannot be held fixed while taking the rigid limit.  This explains why the
degree-12/16/20 scan appeared poorly converged at `l_p=100`, while degree
24-to-28 convergence could still be recovered at that finite persistence.

## Claim boundary

Established:

- exact modal pole geometry;
- controlled harmonic WLC spectral gap and overlap;
- self-consistent small-angle Onsager curvature;
- the singular binodal powers and leading prefactors;
- independent trend agreement from newly generated finite-persistence roots;
- a quantitative reason modal and length cutoffs must grow together.

Not established:

- a rigorous uniform error bound for the nonlinear binodal;
- all subleading corrections to `rho_I` and `rho_N`;
- the exact persistence at which a chosen fixed cutoff ceases to be adequate;
- a finite annealed rigid-rod coexistence endpoint, because the theory predicts
  that no such regular endpoint exists.

The combined Chapter 5 physical picture is now coherent: finite flexibility
regularizes long-chain orientational gain, drives a provable long-chain
fractionation law, and produces a normalizable binodal; the regularization
vanishes through a coupled angular/length boundary layer as rigidity becomes
infinite.
