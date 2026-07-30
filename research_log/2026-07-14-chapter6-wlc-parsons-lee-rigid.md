# Chapter 6 WLC Parsons-Lee Rigid Boundary Layer

## Result in one sentence

A derivative-consistent one-fluid Parsons-Lee closure mathematically restores
a fixed-`U` branch beyond the second-virial saddle node, but the restored state
is a solvent-expelling near-close-packed boundary layer rather than a
controlled continuation of the dilute homogeneous nematic:

```text
1-eta_N ~ E l_p^(-1/7),
alpha_N ~ A_PL l_p^(6/7),
1-S_N ~ [3/(2A_PL)] l_p^(-6/7),
log <l>_N ~ C_l l_p^(2/7),
log rho_s,N ~ mu_s^R-C_s l_p^(2/7).
```

This removes the algebraic branch loss, but it does not identify the physical
high-density phase. Positional order is expected to intervene before the
formal `eta_N -> 1` limit.

## Derivative-consistent finite-packing closure

Let `rho` denote molecular density, `rho_a` aggregate density, and `rho_s`
solvent density. For contour length `L_0`, rod diameter `D`, and solvent
diameter `D_s`, define

```text
d=D L_0^2,
g=pi D^2 L_0,
h=2piD^3/3,
a=pi(D+D_s)^2L_0/4,
b=pi(D+D_s)^3/6,
E_ss=4piD_s^3/3.
```

The complete isotropic hard-core second-virial density is

```text
E_2=pi d rho^2/4+g rho rho_a+h rho_a^2
    +rho_s(a rho+b rho_a)+E_ss rho_s^2/2.
```

The one-fluid correction is applied to the complete hard-core functional,
not separately to selected pressure terms:

```text
F_hc=G(eta)E_2,
G(eta)=(1-3eta/4)/(1-eta)^2,
eta=v rho+v_c rho_a+v_s rho_s,
v=piD^2L_0/4,
v_c=piD^3/6,
v_s=piD_s^3/6.
```

Consequently every hard-core chemical potential contains

```text
mu_i^hc=G partial_i E_2+G'E_2 partial_i eta,
```

and the hard-core pressure is

```text
Pi_hc=(G+eta G')E_2.
```

Finite-difference tests reproduce all three derivatives. The pure-solvent
limit reproduces the Carnahan-Starling excess free energy and pressure. These
checks rule out the common inconsistency of rescaling the pressure without
rescaling the chemical potentials from the same Helmholtz functional.

## Isotropic matching problem

For geometric ratio `r`, `rho_a=rho(1-r)`. With

```text
A=pi d rho/2+g rho_a+a rho_s,
B=g rho+2h rho_a+b rho_s,
```

the limiting isotropic root satisfies

```text
0=log[rho(1-r)^2/r]+beta J+G B+G'E_2v_c,
mu_I=log r+G A+G'E_2v,
mu_s^R=log rho_s+G(a rho+b rho_a+E_ss rho_s)+G'E_2v_s.
```

For fixed mean-field attraction `U`, the close-packed molecular density and
dense matching conditions are

```text
rho_cp=1/v,
Pi_hc*=Pi_I+U L_0^2 rho_cp^2/2,
mu_N*=v Pi_I-U L_0^2 rho_cp/2,
mu_I=mu_N*.
```

The last equation closes the three-variable isotropic root without an osmotic
offset or fitted nematic correction.

## Close-packing boundary layer

Write `eta_N=1-epsilon`. Since

```text
G~1/(4epsilon^2),
alpha~[G d rho_cp sqrt(pi)]^(2/3)l_p^(2/3),
```

the angular hard-core pressure scales as

```text
Pi_hc~K epsilon^(-7/3)l_p^(-1/3).
```

Balancing this against the finite required pressure gives

```text
epsilon=E l_p^(-1/7),
alpha=A_PL l_p^(6/7),
E=(K/Pi_hc*)^(3/7),
A_PL=A_0 E^(-4/3),
A_0=(d rho_cp sqrt(pi)/4)^(2/3),
K=d rho_cp^2 sqrt(pi)A_0^(-1/2)/(2sqrt(2)).
```

The Gaussian WLC ground state then gives

```text
1-S_N~3/(2A_PL)l_p^(-6/7),
modal scale~sqrt(A_PL)l_p^(3/7).
```

The orientation-independent aggregate insertion cost is amplified by
`G~epsilon^-2`, producing

```text
log <l>_N=[g rho_cp/(8E^2)]l_p^(2/7)+O(l_p^(1/7)),
log rho_s,N=mu_s^R-[a rho_cp/(4E^2)]l_p^(2/7)
            +O(l_p^(1/7)).
```

The formal large-but-finite-`l_p` asymptote predicts a finite mean length, but
that mean grows stretched-exponentially while solvent is expelled. This
boundary-layer calculation does not construct the full tail at arbitrary
finite `l_p`.

## Reproduction

The authoritative command is

```bash
PYTHONPATH=src python \
  scripts/check_chapter6_wlc_parsons_lee_rigid.py
```

For `beta=1`, `J=0`, `L_0=1`, `D=0.05`, `D_s=0.1`, and `mu_s^R=-4`, the
limiting isotropic roots are:

| `U` | `rho_I` | `rho_a,I` | `rho_s,I` | `eta_I` | `Pi_I` | `mu` |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5.205553 | 1.805224 | 0.016618 | 0.010348 | 2.992270 | 0.005875 |
| 0.001 | 3.374254 | 1.389539 | 0.017197 | 0.006725 | 1.900509 | -0.250916 |
| 0.005 | 0.499638 | 0.365495 | 0.018141 | 0.001014 | 0.395111 | -1.272464 |
| 0.02 | 0.006210 | 0.006172 | 0.018312 | 0.000022 | 0.024489 | -5.092910 |

For `U=0.02`,

```text
rho_cp=509.295817894,
Pi_hc*=2593.84679020,
E=1.15403485506,
A_PL=4.15602487546,
C_l=0.375432748179,
C_s=1.68944736680.
```

The evaluated boundary layer is:

| `l_p` | `1-eta_N` | `eta_N` | `rho_N` | `1-S_N` | leading `log <l>_N` | `log rho_s,N` |
|---:|---:|---:|---:|---:|---:|---:|
| `1e7` | 0.115403 | 0.884597 | 450.521 | `3.61e-7` | 37.543 | -172.945 |
| `1e10` | 0.043018 | 0.956982 | 487.387 | `9.68e-10` | 270.194 | -1219.871 |
| `1e14` | 0.011540 | 0.988460 | 503.418 | `3.61e-13` | 3754.327 | -16898.474 |

The script checks the isotropic residual, chemical-potential equality, dense
pressure reconstruction, parameter monotonicity, and the exact predicted
ratios for all five boundary-layer powers before printing `check=passed`.

## Physical interpretation

The second-virial saddle node was not proof that no thermodynamic state can
exist. It marked the point where an unbounded-density attractive model stopped
being a valid closure. Finite packing supplies the missing repulsive
divergence and creates a mathematical branch.

However, this branch does not solve the original homogeneous I-N coexistence
problem in a quantitatively controlled way:

- the asymptotic molecular density approaches the contour close-packing limit;
- the solvent density becomes exponentially small;
- the aggregate mean length becomes stretched-exponentially large;
- Parsons-Lee is extrapolated precisely where positional correlations are
  strongest.

The defensible conclusion is therefore a phase-selection result:

> Fixed attraction drives the annealed high-rigidity system out of the dilute
> nematic scaling regime into a dense-packing regime. The next missing theory
> is positional order, not another homogeneous-nematic correction parameter.

Columnar, smectic, crystalline, or another spatially modulated phase may
pre-empt the formal boundary layer. Distinguishing them requires a density
functional with spatial order parameters; the present calculation cannot do
so.

## Claim boundary

Established:

- a single derivative-consistent finite-packing Helmholtz closure;
- exact low-density structure and pure-sphere Carnahan-Starling consistency;
- a closed isotropic/dense matching root for fixed `U`;
- the `-1/7`, `6/7`, `-6/7`, `3/7`, and `2/7` powers;
- the mathematical branch replacing the second-virial saddle node;
- a precise diagnostic that this branch is a dense-collapse regime.

Not established:

- quantitative validity of Parsons-Lee as `eta -> 1`;
- identification or stability of a homogeneous nematic at those densities;
- competition with columnar, smectic, crystalline, or phase-separated states;
- a uniform crossover from the finite-`l_p` nonlinear solver to this boundary
  layer;
- material-specific chromonic predictions.
