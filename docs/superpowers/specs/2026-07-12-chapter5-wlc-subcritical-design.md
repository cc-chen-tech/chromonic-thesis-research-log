# Chapter 5 Annealed WLC Subcritical-Bifurcation Design

## Objective

Determine analytically whether the `P2` WLC branch emerging from the isotropic
spinodal is supercritical or subcritical.  This must be resolved before using
the weak-order fractionation law as a two-phase coexistence law.

## Exact cubic single-chain term

For a pure `P2` field `w`, the zero-field WLC generator has relaxation rate

```text
a=3/l_p.
```

The only third-order return path to the constant mode is

```text
0 -> P2 -> P2 -> 0,
```

because `T_1,01=1`.  Its diagonal Gaunt coefficient is

```text
T_111=int_0^1 phi_1^3 dmu=2 sqrt(5)/7 > 0.
```

Time ordering gives

```text
log Qbar_l(w)
 = I_l w^2-T_111 J_l w^3+O(w^4),

J_l(a)=int_0^l (l-u)u exp(-a u)du
      =[a l-2+(a l+2)exp(-a l)]/a^3 > 0.          (1)
```

Consequently

```text
f_l,2
 =-chi_l w+[3T_111 J_l/l]w^2+O(w^3).              (2)
```

## Reduced amplitude equation

Let `g(rho)` be the `P2` linear gain derived previously.  The `P2` field
residual near the spinodal is

```text
R_2=(1-g)w+B w^2+O(w^3),

B=-6d kappa_2 T_111 sum_l rho_l J_l > 0,           (3)
```

because `kappa_2=-pi/32`.  The mass multiplier starts at `O(w^2)` and stable
angular modes also start at `O(w^2)`; neither changes (3).

For the infinite geometric isotropic distribution `rho_l=q r^l`,

```text
sum_l rho_l J_l
 =q/a^3 [aG_1(r)-2G_0(r)+aG_1(rs)+2G_0(rs)],
s=exp(-a).                                          (4)
```

The gain derivative is positive and can be evaluated analytically from

```text
M_chi(r)
 =2qG_1(r)/a-2q[G_0(r)-G_0(rs)]/a^2,
g=-2d kappa_2 M_chi,
rho=qG_1(r).                                        (5)
```

At `rho=rho_c`, the nonzero branch therefore obeys

```text
w=[g'(rho_c)/B](rho-rho_c)+O((rho-rho_c)^2).       (6)
```

A prolate nematic has `w<0`.  Since `g'>0` and `B>0`, equation (6) places the
prolate branch at `rho<rho_c`: the bifurcation is subcritical.

The total order is

```text
S=-chi_bar w/sqrt(5)+O(w^2),
```

so its leading slope is also closed analytically.

## Consequence for coexistence

The generic cubic invariant means there is no controlled binodal with both
`S -> 0` and the two densities approaching the isotropic spinodal.  The actual
I-N coexistence is finite-amplitude.  The previously derived fixed-density
`A_frac S^2` law remains correct locally, but pressure equality and density
partitioning contribute at lower order along the subcritical branch.

Therefore the next coexistence calculation must be a finite-amplitude
free-energy reduction or a controlled expansion around an additional point
where the cubic coefficient is tuned to zero.  It must not be presented as a
generic weak-spinodal binodal expansion.

## Implementation and gates

Create:

```text
src/chromonic/chapter5_wlc_subcritical.py
tests/test_chapter5_wlc_subcritical.py
scripts/check_chapter5_wlc_subcritical.py
research_log/2026-07-12-chapter5-wlc-subcritical.md
```

Verification must establish:

1. `T_111=2sqrt(5)/7`;
2. equation (1) matches the third derivative of the exact WLC partition;
3. `2B` matches the second derivative of the complete `P2` residual;
4. `g'>0`, `B>0`, and the prolate branch slope is subcritical over the
   reproduction cases;
5. no coexistence claim is inferred from the spinodal alone.
