# Chapter 5 Annealed WLC Length-Fractionation Law

## Result in one sentence

Near the isotropic state, the exact WLC partition function produces a unique
short-chain-depletion/long-chain-enrichment crossover and a strictly positive
quadratic increase of mean aggregate length:

```text
<l>(S)/<l>_0 = 1+A_frac S^2+O(S^3),
A_frac > 0.
```

Finite persistence bounds the length-specific ordering advantage, and the
strong-assembly geometric limit gives the universal coefficient
`A_frac -> 5/8`.

This is the local orientation-driven part of fractionation.  It is not yet the
complete finite-amplitude coexistence ratio `<l>_N/<l>_I`.

## Input from the bifurcation theory

For the leading orthonormal angular field `w phi_1`, with
`phi_1=sqrt(5)P_2`, the zero-field WLC partition function is

```text
log Qbar_l(w) = I_l(a) w^2+O(w^3),
a=3/l_p,
I_l(a)=l/a-[1-exp(-a l)]/a^2
      =l chi_l(a)/2.
```

The single-chain segment response is

```text
chi_l(a)=2/a-2[1-exp(-a l)]/(a^2 l).
```

It is strictly increasing because, with `x=a l`,

```text
d/dx [1-(1-exp(-x))/x]
  = [1-(1+x)exp(-x)]/x^2 > 0,
```

where the sign follows from `exp(x)>1+x` for `x>0`.  It approaches `l` in the
rigid limit and saturates at `2l_p/3` for contours long compared with `l_p`.

## Length-dependent order law

The length-specific and total order parameters obey

```text
S_l = -chi_l w/sqrt(5)+O(w^2),
S   = -chi_bar w/sqrt(5)+O(w^2),
chi_bar = [sum_l l rho_l chi_l]/rho.
```

Therefore

```text
S_l/S = chi_l/chi_bar+O(S).                         (1)
```

Equation (1) proves that longer chains are more ordered at weak field.  Unlike
a rigid-chain law, the advantage stops increasing once the contour exceeds
the tangent correlation length.

## Population redistribution at fixed molecular mass

Let

```text
lambda_eff(w)=lambda_0+c_lambda w^2+O(w^3).
```

Annealed mass action gives

```text
log[rho_l(w)/rho_l(0)]
  = w^2[I_l-c_lambda l]+O(w^3).                    (2)
```

The fixed molecular-mass condition determines the multiplier shift:

```text
c_lambda
  = [sum_l l rho_l I_l]/[sum_l l^2 rho_l]
  = [sum_l l^2 rho_l chi_l/2]/[sum_l l^2 rho_l].  (3)
```

Thus `c_lambda` is a weighted average of the strictly increasing sequence
`chi_l/2`.  The quadratic population shift per monomer is

```text
[I_l-c_lambda l]/l = chi_l/2-c_lambda.
```

It follows immediately that a polydisperse support has one crossover interval:

```text
chi_l/2 < c_lambda: short-chain depletion,
chi_l/2 > c_lambda: long-chain enrichment.        (4)
```

This sign statement is independent of a fitted binodal trend.  The numerical
implementation verifies

```text
sum_l l rho_l[I_l-c_lambda l]=0
```

to relative error below `2.2e-13` over the reproduction grid.

## Mean-length law and positivity proof

At fixed molecular density `rho`,

```text
<l>(w)=rho/rho_agg(w).
```

Expanding the aggregate count gives

```text
<l>(w)/<l>_0 = 1+C_w w^2+O(w^3),

C_w = c_lambda S_1/S_0
      -[sum_l rho_l I_l]/S_0,
S_n=sum_l l^n rho_l.                               (5)
```

Write `I_l=l h_l`, with `h_l=chi_l/2` strictly increasing.  Then the average
of `l` under weights `l rho_l h_l` is strictly larger than its average under
weights `l rho_l`.  Cross multiplication is exactly `C_w>0`.  Hence

```text
<l>(S)/<l>_0 = 1+A_frac S^2+O(S^3),
A_frac = 5 C_w/chi_bar^2 > 0.                     (6)
```

This proves that the orientational part of annealed WLC ordering increases the
mean aggregate length.

## Infinite geometric closed form

For `rho_l=q r^l`, define

```text
s=exp(-a),
G_0(x)=x/(1-x),
G_1(x)=x/(1-x)^2,
G_2(x)=x(1+x)/(1-x)^3.
```

The multiplier numerator and aggregate response are

```text
sum_l rho_l I_l
 =q[G_1(r)/a-(G_0(r)-G_0(rs))/a^2],

sum_l l rho_l I_l
 =q[G_2(r)/a-(G_1(r)-G_1(rs))/a^2].
```

After cancellation of the length-linear terms,

```text
C_w(r,a)=1/a^2 {
  1-s(1-r)/(1-rs)
  -[1/(1+r)][1-s(1-r)^2/(1-rs)^2]
}.                                                   (7)
```

Together with

```text
chi_bar(r,a)
 =2/a[1-(1-r)(1-s)/(a(1-rs))],
```

equation (7) closes `A_frac` without a length cutoff.

## Controlled limits

For rigid chains, with `m=1/(1-r)`,

```text
C_w^rigid = m^2(m-1)/(2m-1),
A_frac^rigid = 5m^2(m-1)/(2m-1)^3.                (8)
```

For a long geometric distribution at finite persistence,

```text
r -> 1:
C_w -> 1/(2a^2),
chi_bar -> 2/a,
A_frac -> 5/8.                                     (9)
```

The strong-assembly limit of the rigid expression also tends to `5/8`.  The
same dimensionless endpoint hides two distinct mechanisms:

- rigid chains retain `chi_l~l`, so both ordering and fractionation continue
  to grow with contour length;
- WLC chains have `chi_l->2l_p/3`, so `C_w` and `chi_bar` separately saturate
  and only their finite ratio remains.

## Generated coefficients and crossover lengths

Reproduction command:

```bash
PYTHONPATH=src:. python -W error \
  scripts/check_chapter5_wlc_fractionation.py
```

Selected infinite-support coefficients are:

| `r` | `l_p` | mean length | `chi_bar` | `C_w` | `A_frac` | finite `L160` crossover |
|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 3 | 1.25 | 0.908283 | 0.077594 | 0.470280 | 1 / 2 |
| 0.2 | 100 | 1.25 | 1.471775 | 0.249045 | 0.574865 | 1 / 2 |
| 0.5 | 3 | 2.00 | 1.225400 | 0.200002 | 0.665961 | 3 / 4 |
| 0.5 | 10 | 2.00 | 2.092589 | 0.627666 | 0.716688 | 3 / 4 |
| 0.5 | 100 | 2.00 | 2.875392 | 1.220798 | 0.738278 | 4 / 5 |
| 0.8 | 3 | 5.00 | 1.641704 | 0.356600 | 0.661549 | 9 / 10 |
| 0.8 | 10 | 5.00 | 3.838799 | 1.999209 | 0.678325 | 10 / 11 |
| 0.8 | 100 | 5.00 | 7.933396 | 8.623993 | 0.685110 | 12 / 13 |
| 0.95 | 10 | 20.0 | 5.694493 | 4.143991 | 0.638967 | 39 / 40 |
| 0.99 | 10 | 100.0 | 6.450620 | 5.224695 | 0.627810 | 91 / 92 |
| 0.99 | 100 | 100.0 | 49.937580 | 313.263012 | 0.628093 | 99 / 100 |

Here `x/y` means length `x` is the last depleted class and `y` is the first
enriched class.  The crossover moves to longer chains as the baseline
distribution broadens and as persistence increases.

The smallest `A_frac` in the full reproduction grid is `0.470280`; every case
is positive.  In the `r=1-1e-9`, `l_p=10` limit,

```text
A_frac = 0.625000000281,
```

agreeing with `5/8`.

## Full WLC propagator validation

At `rho=2`, `r=0.5`, `l_p=10`, and `Lmax=120`, the complete matrix-exponential
WLC propagator was evaluated at `w=+0.002`, `-0.002`, and zero.  The effective
multiplier was independently re-solved at each field to keep molecular mass
fixed.  The symmetric response

```text
{[<l>(+w)+<l>(-w)]/[2<l>(0)]-1}/w^2
```

differs from the analytic `C_w` by only

```text
2.31e-6 relative.
```

The maximum mass residual is `8.88e-16`.  Symmetrization cancels the cubic
term, so this directly tests the quadratic coefficient against the full WLC
partition function rather than against its own closed form.

## What this explains and what remains

Established:

- longer chains are more ordered at linear order;
- finite persistence bounds that length advantage;
- fixed-mass weak ordering has a unique depletion/enrichment crossover;
- the orientation-driven mean-length response is strictly positive;
- both finite sums and the infinite geometric distribution have closed
  coefficients;
- the strong-assembly order-based coefficient tends to `5/8`.

Not established:

- the full coexistence ratio `<l>_N/<l>_I`;
- density-induced fractionation between phases;
- the pressure and physical-multiplier shifts along the binodal;
- finite-amplitude corrections at the strongly ordered coexistence points.

The next derivation should combine equations (2)-(6) with a weakly nonlinear
coexistence expansion.  That requires eliminating the two density shifts and
the stable `P4,P6,...` modes together with pressure equality.  Only then can
the local positive law be promoted to a quantitative two-phase
`<l>_N/<l>_I` formula.
