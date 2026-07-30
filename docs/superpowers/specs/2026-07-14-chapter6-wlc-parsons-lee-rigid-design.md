# Chapter 6 WLC Parsons-Lee Rigid Boundary-Layer Design

## Objective

Determine what the minimal derivative-consistent finite-packing extension of
the unified WLC-solvent free energy predicts beyond the second-virial
Maier-Saupe saddle node.

The purpose is diagnostic: establish whether finite packing restores a
homogeneous branch and identify its asymptotic character.  It is not permitted
to call a near-close-packed Parsons-Lee state a quantitatively reliable
nematic phase.

## One-fluid hard-core functional

Let `E_2` be the complete hard-core second-virial density: angular rod-rod,
orientation-independent rod-rod, rod-solvent, and solvent-solvent terms.  Use

```text
F_hc=G(eta)E_2,
G(eta)=(1-3eta/4)/(1-eta)^2.                       (1)
```

The physical occupied volumes are

```text
v_l=pi D^2 L_0 l/4+pi D^3/6,
v_s=pi D_s^3/6,
eta=sum_l rho_l v_l+rho_s v_s.                    (2)
```

Every chemical potential contains both

```text
G dE_2/d rho_i + G' E_2 v_i.                      (3)
```

The pressure is

```text
Pi=rho_agg+rho_s+[G+eta G']E_2+Pi_MS.             (4)
```

Equations (1)-(4) recover the second virial at `eta -> 0`; for pure hard
spheres they recover the Carnahan-Starling excess free energy and pressure.

## Isotropic limiting equations

For isotropic geometric ratio `r`, molecular density `rho`, aggregate density
`rho_a=rho(1-r)`, and solvent density `rho_s`, define

```text
E_2=pi d rho^2/4+g rho rho_a+h rho_a^2
    +rho_s(a rho+b rho_a)+E_ss rho_s^2/2,
d=D L_0^2,
g=pi D^2L_0,
h=2piD^3/3.
```

The direct length and aggregate derivatives are

```text
A=pi d rho/2+g rho_a+a rho_s,
B=g rho+2h rho_a+b rho_s.
```

With `v=piD^2L_0/4` and `v_c=piD^3/6`,

```text
0=log[rho(1-r)^2/r]+beta J+G B+G'E_2 v_c,         (5)
mu_I=log r+G A+G'E_2 v,                            (6)
mu_s^R=log rho_s+G(a rho+b rho_a+E_ss rho_s)
       +G'E_2 v_s.                                 (7)
```

## Dense high-rigidity limit

The molecular density is capped by the contour packing volume,

```text
rho_cp=1/v,
eta_N=1-epsilon.
```

For fixed `U`, the dense nematic pressure and chemical potential satisfy

```text
Pi_hc*=Pi_I*+U L_0^2 rho_cp^2/2,                  (8)
mu_N*=v Pi_I*-U L_0^2 rho_cp/2.                   (9)
```

Equation (9), together with (5)-(7), closes the isotropic limiting root.

Near `eta=1`, both the Parsons-Lee factor and the WLC localization must be
retained:

```text
G~1/(4epsilon^2),
alpha~[G d rho_cp sqrt(pi)]^(2/3)l_p^(2/3).
```

Pressure balance gives the new boundary layer

```text
epsilon=E l_p^(-1/7),
alpha=A_PL l_p^(6/7),
1-S_N~3/(2A_PL)l_p^(-6/7),
modal scale~sqrt(A_PL)l_p^(3/7).                  (10)
```

Define

```text
A_0=(d rho_cp sqrt(pi)/4)^(2/3),
K=d rho_cp^2 sqrt(pi) A_0^(-1/2)/(2sqrt(2)),
E=(K/Pi_hc*)^(3/7),
A_PL=A_0 E^(-4/3).                                (11)
```

The per-aggregate common hard-core cost produces

```text
log <l>_N = [g rho_cp/(8E^2)]l_p^(2/7)+O(l_p^(1/7)),
log rho_s,N = mu_s^R
              -[a rho_cp/(4E^2)]l_p^(2/7)
              +O(l_p^(1/7)).                     (12)
```

Thus the finite-packing replacement is a near-close-packed, solvent-expelling
dense state, not the finite-density continuation of the dilute nematic.

## Verification gates

1. The isotropic root closes equations (5)-(9) with `0<=eta<1`.
2. Direct differentiation of `G(eta)E_2` reproduces chemical potentials and
   pressure.
3. Equation (11) closes the leading dense pressure balance.
4. Generated scalings reproduce the `-1/7`, `6/7`, and `3/7` powers.
5. `U=0.02` reference values reproduce the dilute-gas isotropic root and dense
   close-packing density.
6. The result is explicitly classified as outside quantitative PL accuracy as
   `eta -> 1`.

## Claim boundary

This calculation identifies the mathematical finite-packing branch replacing
the second-virial saddle node.  It does not establish that the physical phase
is homogeneous nematic; columnar, smectic, crystalline, or other positional
order is expected to compete before the formal close-packing limit.
