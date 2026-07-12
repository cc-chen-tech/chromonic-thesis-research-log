# Chapter 6 WLC-Solvent Rigid Asymptotics

## Result in one sentence

Explicit hard-sphere solvent does not change the leading high-persistence
Onsager density and angular exponents, but finite spherocylinder diameter adds
a previously absent stretched-exponential factor to the annealed mean length
and tail gap:

```text
rho_N       ~ R l_p^(1/5),
<l>_N       ~ M l_p^(1/2) exp(B l_p^(1/5)),
-tau_N      ~ M^(-1) l_p^(-1/2) exp(-B l_p^(1/5)),
1-S_N       ~ C_S l_p^(-4/5),
modal scale ~ C_L l_p^(2/5),
B=pi D^2 L_0 R/2.
```

Thus finite flexibility still normalizes every finite-`l_p` tail, but the
finite-diameter Chapter 6 model approaches the rigid singularity faster in
chain length than the slender Chapter 5 pure power law.

## Fixed-field spectral baseline

For a smooth polar field

```text
Wbar(theta)=Wmin+k theta^2/2+O(theta^4),
A=(1/(2l_p))nabla_u^2-Wbar,
alpha=sqrt(k l_p),
```

the inherited WLC harmonic problem gives

```text
zeta_max=-Wmin-sqrt(k/l_p)+O(l_p^-1),
|<1|psi_0>|^2=2/alpha+o(alpha^-1),
1-S_0=3/(2alpha)+o(alpha^-1).
```

The self-consistent small-angle Onsager curvature remains

```text
k=(d rho_N sqrt(pi))^(4/3) l_p^(1/3),
alpha=(d rho_N sqrt(pi))^(2/3) l_p^(2/3),
d=D L_0^2.
```

This part is unchanged by an orientation-independent solvent.

## Solvent-renormalized isotropic limit

Define

```text
a=pi(D+D_s)^2 L_0/4,
b=pi(D+D_s)^3/6,
c=4piD^3/3,
E_ss=4piD_s^3/3.
```

Let `r` be the isotropic geometric ratio, `rho_a=rho_I(1-r)` the aggregate
density, and `rho_s` the solvent density.  Equality with the limiting nematic
monomer chemical potential gives the closed system

```text
0=log[rho_I(1-r)^2/r]+beta J
  +piD^2L_0 rho_I+c rho_a+b rho_s,
0=log r+pi d rho_I/2+piD^2L_0 rho_a+a rho_s,
mu_s^R=log rho_s+E_ss rho_s+a rho_I+b rho_a.
```

The corresponding limiting pressure is

```text
Pi_I*=rho_a+rho_s+pi d rho_I^2/4
      +piD^2L_0 rho_I rho_a+2piD^3 rho_a^2/3
      +rho_s(a rho_I+b rho_a)+E_ss rho_s^2/2.
```

For `beta J=0`, `L_0=1`, `D=0.05`, `D_s=0.1`, and `mu_s^R=-4`, the independent
three-variable root is

```text
rho_I* = 5.22743679814,
rho_a* = 1.81014576099,
rho_s* = 0.0166450076658,
<l>_I* = 2.88785406723,
Pi_I*  = 2.97665097148.
```

The maximum equation residual is below `2e-11`.  Substitution into the
original finite-length Chapter 6 phase residual with `Lmax=200` independently
recovers zero physical monomer chemical potential and closes the full phase
residual below the same tolerance.

## Why finite diameter changes the length law

The orientation-independent spherocylinder term has Helmholtz contribution

```text
F_length=piD^2L_0 rho_mol rho_a.
```

Its pressure tends to zero because `rho_a` vanishes, but differentiating with
respect to one aggregate produces a length-independent common cost
`piD^2L_0 rho_N`.  Therefore the dominant tail amplitude is

```text
q_N=exp[-beta J-piD^2L_0 rho_N+o(1)].
```

The ground-state mass balance is

```text
rho_N=(2q_N/alpha)m_N(m_N-1).
```

Pressure equality still requires `rho_N=R l_p^(1/5)`, but mass balance now
gives

```text
m_N ~ M l_p^(1/2)exp(B l_p^(1/5)),
delta=-tau_N ~ M^(-1)l_p^(-1/2)exp(-B l_p^(1/5)),
B=piD^2L_0R/2.
```

This distinction is essential: a term can be asymptotically negligible in the
pressure and still be singular in an annealed chain-number amplitude.

The aggregate density and end corrections consequently obey

```text
rho_a,N ~ (R/M)l_p^(-3/10)exp(-B l_p^(1/5)),
Pi_length ~ l_p^(-1/10)exp(-B l_p^(1/5)),
Pi_end ~ l_p^(-3/5)exp(-2B l_p^(1/5)).
```

## Solvent expulsion

The nematic solvent equation gives

```text
log rho_s,N=mu_s^R-aR l_p^(1/5)+o(l_p^(1/5)).
```

Thus finite-size solvent is exponentially expelled from the singular nematic
boundary layer.  It changes the isotropic pressure and all prefactors, but its
nematic cross pressure vanishes asymptotically.

## Derived constants

With `q=exp(-beta J)`, the prefactors are

```text
R=[sqrt(2)Pi_I*/(d^(2/3)pi^(1/3))]^(3/5),
A=(dR sqrt(pi))^(2/3),
M=sqrt(Pi_I*/(sqrt(2)q)),
C_tau=1/M,
C_S=3/(2A),
C_L=sqrt(A).
```

For the reference parameters:

```text
R       = 6.24493282242,
A       = 0.674085741837,
M       = 1.45079636309,
C_tau   = 0.689276610722,
C_S     = 2.22523620795,
C_L     = 0.821027247926,
B       = 0.0245237938463,
aR      = 0.110357072309.
```

The implementation verifies independently that `2qM^2/A=R` and that the
Gaussian angular pressure equals `Pi_I*`.

## Nonlinear-binodal comparison

The authoritative command is

```bash
PYTHONPATH=src:. python \
  scripts/check_chapter6_wlc_solvent_rigid_asymptotics.py
```

It re-solves 32 coexistence roots over `l_p=5,10,30,100`, degrees `16,20`, and
`Lmax=20,40,80,160`.  Degree-20, `Lmax=160` endpoints are:

| `l_p` | `rho_I` | `rho_N` | `<l>_N` | `S_N` | `-tau_N` | `rho_s,N` |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 32.530749 | 35.460523 | 8.552555 | 0.481752 | 0.120027 | 0.009716 |
| 10 | 21.273071 | 23.646347 | 6.977797 | 0.514658 | 0.140286 | 0.011987 |
| 30 | 14.169755 | 17.264201 | 6.699974 | 0.647943 | 0.124924 | 0.013438 |
| 100 | 11.188645 | 17.418136 | 9.395258 | 0.838621 | 0.076246 | 0.013418 |

The ratios of each finite root to its leading prediction are:

| `l_p` | `rho_N/(R l_p^0.2)` | `<l>_N/[M l_p^0.5 exp(B l_p^0.2)]` | `(-tau_N)/[C_tau l_p^-0.5 exp(-B l_p^0.2)]` | `(1-S_N)/(C_S l_p^-0.8)` | solvent log error |
|---:|---:|---:|---:|---:|---:|
| 5 | 4.1155 | 2.5486 | 0.4028 | 0.8440 | -0.4772 |
| 10 | 2.3891 | 1.4630 | 0.6691 | 1.3762 | -0.2453 |
| 30 | 1.4002 | 0.8033 | 1.0419 | 2.4040 | -0.0892 |
| 100 | 1.1104 | 0.6089 | 1.1765 | 2.8872 | -0.0321 |

The density, tail-gap, and solvent-log combinations are approaching their
derived constants.  The mean-length and order prefactors are not yet in their
leading regime; the result is therefore evidence for the asymptotic mechanism,
not a claim that `l_p=100` is quantitatively asymptotic in every observable.

At `l_p=100`, the `Lmax=80 -> 160` relative changes are `0.041%` in `rho_I`,
`0.322%` in `rho_N`, `0.965%` in `<l>_N`, and `0.026%` in the tail gap.  The
degree `16 -> 20` changes are `0.0015%`, `0.0057%`, `0.0126%`, and `0.0010%`,
respectively.  All phase and thermodynamic roots close; all final tails are
negative.  The largest reported pressure residual is `3.18e-5` under a
`5e-5` tolerance.

## Maier-Saupe relevance

For fixed `U>0`,

```text
Pi_MS~-U L_0^2 rho_N^2/2=O(l_p^(2/5)).
```

This exceeds the `O(1)` Onsager pressure balance.  A fixed Maier-Saupe
attraction is therefore not a regular correction to this `U=0` boundary
layer.  It requires a joint `U -> 0`, `l_p -> infinity` scaling or a separate
branch analysis, consistent with the previously observed weak-attraction
branch loss in the rigid solver.

## Claim boundary

Established:

- the explicit-solvent isotropic limiting equations and pressure;
- solvent-renormalized density and angular prefactors;
- the finite-diameter stretched-exponential mean-length and tail law;
- exponential solvent expulsion from the high-rigidity nematic;
- converged finite nonlinear roots through `l_p=100` with independent length
  and modal refinement;
- a precise reason fixed nonzero Maier-Saupe attraction is asymptotically
  relevant.

Not established:

- a uniform nonlinear error bound or all subleading coefficients;
- quantitative leading-order accuracy for mean length and order at
  `l_p<=100`;
- the fixed-`U>0` singular branch;
- finite-packing, electrostatic, biaxial, spatially modulated, or fluctuation
  corrections.
