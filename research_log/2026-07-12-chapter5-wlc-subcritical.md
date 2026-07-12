# Chapter 5 WLC Subcritical Bifurcation

## Result

The prolate annealed-WLC nematic branch emerging from the isotropic `P2`
spinodal is generically subcritical.  The exact reduced field equation is

```text
R_2=(1-g)w+B w^2+O(w^3),
B>0,
```

and `g'(rho_c)>0`.  Therefore

```text
w=[g'(rho_c)/B](rho-rho_c)+higher order.
```

A prolate state has `w<0`, so it lies on the `rho<rho_c` side.  This proves
that the isotropic spinodal is not a weak-order coexistence point.

## Exact cubic WLC invariant

For a pure orthonormal `P2` field, the only third-order path returning the WLC
propagator to the constant mode is

```text
0 -> P2 -> P2 -> 0.
```

The relevant Gaunt coefficient is

```text
T_111=int_0^1 [sqrt(5)P2(mu)]^3 dmu
     =2sqrt(5)/7 > 0.
```

With `a=3/l_p`, time ordering gives

```text
log Qbar_l
 =I_l w^2-T_111 J_l w^3+O(w^4),

J_l=[a l-2+(a l+2)exp(-a l)]/a^3 > 0.            (1)
```

Thus the length-specific segment response is

```text
f_l,2=-chi_l w+[3T_111 J_l/l]w^2+O(w^3).          (2)
```

The implementation uses a cancellation-free series for `a l<1e-3`.

## Amplitude equation

Summing equation (2) over the annealed isotropic distribution gives

```text
B=-6d kappa_2 T_111 sum_l rho_l J_l,               (3)
```

where `kappa_2=-pi/32`.  Every factor in (3) fixes `B>0`.

For `rho_l=q r^l`, `s=exp(-a)`, and

```text
G_0(x)=x/(1-x),
G_1(x)=x/(1-x)^2,
```

the cubic density sum closes as

```text
sum_l rho_l J_l
 =q/a^3[aG_1(r)-2G_0(r)+aG_1(rs)+2G_0(rs)].        (4)
```

The linear gain is

```text
g=-2d kappa_2 M_chi,

M_chi=2qG_1(r)/a
      -2q[G_0(r)-G_0(rs)]/a^2.                     (5)
```

Differentiating (5) and `rho=qG_1(r)` gives an exact positive `g'(rho_c)`.
Neither the mass multiplier nor stable higher angular modes changes (3): both
begin at quadratic order and feed back into the `P2` residual only at cubic or
higher order.

## Generated branch slopes

Reproduction command:

```bash
PYTHONPATH=src:. python -W error \
  scripts/check_chapter5_wlc_subcritical.py
```

For `beta=1`, `J=0`, and `d=1`:

| `l_p` | `rho_c` | `B` | `g'` | `dw/d rho` | `dS/d rho` |
|---:|---:|---:|---:|---:|---:|
| 3 | 3.767084 | 0.635996 | 0.304203 | 0.478309 | -0.289193 |
| 10 | 2.326188 | 1.016312 | 0.558237 | 0.549278 | -0.537814 |
| 30 | 1.958589 | 1.199497 | 0.706428 | 0.588937 | -0.684874 |
| 100 | 1.836332 | 1.276020 | 0.773852 | 0.606457 | -0.752201 |

All `B` and `g'` values are positive.  Moving `1e-3` below each spinodal gives
a negative predicted field, hence a positive prolate order parameter.

## Independent derivative checks

The exact matrix-exponential propagator gives

```text
maximum relative error in d^3 log Qbar_l/dw^3 = 1.94e-4
```

for lengths `1,3,10` using a finite-difference step `0.002`.  More decisively,
the second derivative of the complete finite-cutoff phase residual at the
`l_p=10`, `Lmax=160` spinodal agrees with `2B` to

```text
5.92e-9 relative.
```

This full-residual check includes the actual WLC propagator, annealed length
distribution, Onsager eigenvalue, and repository normalization.

## Consequence for length fractionation and coexistence

The fixed-density result

```text
<l>(S)/<l>_0=1+A_frac S^2+O(S^3)
```

remains valid.  However, along the subcritical branch,

```text
rho-rho_c=O(S),
```

so density-induced changes enter before the local `S^2` orientational
fractionation.  Pressure equality then selects a finite-amplitude point away
from the spinodal.

Therefore a generic weak-spinodal two-phase law does not exist for this model.
Promoting the local fractionation formula to `<l>_N/<l>_I` requires either:

1. a finite-amplitude free-energy reduction retaining stable angular modes; or
2. an additional physical control parameter that tunes the cubic coefficient
   to zero, creating a genuine weak-order endpoint.

No such tuning is present in the current pure annealed Onsager WLC theory.

## Claim boundary

Established:

- the exact WLC cubic partition invariant;
- the exact quadratic coefficient of the `P2` residual;
- positive gain derivative and subcritical prolate branch direction;
- a proof that spinodal and binodal cannot be connected by a generic weak-order
  coexistence expansion.

Not established:

- the full finite-amplitude common-tangent reduction;
- quartic and higher stable-mode-eliminated coefficients;
- a tuned critical endpoint with vanishing cubic invariant.

This resolves the apparent conflict in the next-step plan: pressure and density
cannot be eliminated as a regular weak expansion around the ordinary
isotropic spinodal.  The existing nonlinear binodal solver remains necessary.
