# Chapter 5 WLC Onsager closure and binodal refinement

## Question and model boundary

This calculation replaces the strong-alignment Gaussian ansatz by a uniform,
axisymmetric wormlike-chain (WLC) propagator in an even-Legendre basis.  It
closes the thesis Chapter 5 orientation field, annealed length distribution,
and I-N coexistence without an osmotic offset, `k_N`, or a fitted tail penalty.

It does not yet solve the Chapter 6 non-axisymmetric `Y_lm` problem, add a
Maier-Saupe attraction, or derive solvent, salt, counterion, and crowding
terms.

## Implemented equations

On `mu=cos(theta)` in `[0,1]`, use

```text
phi_n(mu) = sqrt(4n+1) P_(2n)(mu),
K[phi_n] = kappa_(2n) phi_n.
```

The constant Onsager field is removed exactly:

```text
w_0 = 2 d rho_mol kappa_0,
W_bar = W_phys-w_0,
lambda_eff = lambda_phys+w_0.
```

For the Gaunt tensors `T_k,ij=int phi_i phi_k phi_j dmu`, the WLC generator is

```text
A_ij = -[(2i)(2i+1)/(2 l_p)] delta_ij - sum_(k>=1) w_k T_k,ij,
Q_bar_l = e_0^T exp(l A) e_0.
```

The segment ODF is not independently parametrized.  Its modes are the exact
finite-modal Frechet derivatives

```text
f_l,k = -(1/l) partial log(Q_bar_l)/partial w_k.
```

Mass action and field stationarity close the finite system:

```text
rho_l = exp[-beta J-lambda_eff l+log Q_bar_l],
F_k = rho_mol^(-1) sum_l l rho_l f_l,k,
w_k = 2 d rho_mol kappa_(2k) F_k,
sum_l l rho_l = rho_mol.
```

The derivative-consistent thermodynamic ledger is

```text
log Q_phys,l = log Q_bar_l-w_0 l,
E_ex = d rho_mol^2 sum_k kappa_(2k) F_k^2,
beta f = sum_l rho_l(log rho_l-1+beta J-log Q_phys,l)-E_ex,
beta mu_l = log rho_l+beta J-log Q_phys,l,
beta Pi = sum_l rho_l+E_ex.
```

Coexistence eliminates `rho_I` by matching the physical multiplier
`lambda_phys=lambda_eff-w_0`, then solves `Pi_I-Pi_N=0` on a preserved ordered
branch.  The exact finite-modal infinite-length test is

```text
tau_WLC = -lambda_eff+zeta_max(A) < 0.
```

## Independent checks

- Half-range Legendre orthonormality and Gaunt products agree with direct
  quadrature to about `2e-13`.
- Analytic Onsager eigenvalues agree with direct azimuthal-kernel action.
- Frechet derivatives agree with finite differences of `log Q_bar_l`.
- Zero field gives `Q_bar_l=1` and a uniform segment ODF.
- The long-contour slope of `log Q_bar_l` tends to `zeta_max(A)`.
- At `l_p=1e8`, the WLC propagator approaches the rigid direct orientation
  integral; the monodisperse binodal matches `rho_I=4.1884`, `rho_N=5.3361`
  within relative `3e-3`.
- Re-minimized density derivatives reproduce the aggregate chemical
  potentials, and `Pi=sum rho_l mu_l-f` holds.

## Generated refinement table

Command:

```bash
PYTHONPATH=src:. python -W error scripts/check_chapter5_wlc_onsager.py
```

Each entry is `rho_I/rho_N`; columns are the requested length cutoffs.  This
table contains all 60 finite-cutoff roots.

| `l_p` | degree | L20 | L40 | L80 | L160 |
|---:|---:|---:|---:|---:|---:|
| 3 | 12 | 3.253484/3.584700 | 3.252949/3.585312 | 3.252949/3.585312 | 3.252949/3.585312 |
| 3 | 16 | 3.253484/3.584700 | 3.252949/3.585312 | 3.252949/3.585312 | 3.252949/3.585312 |
| 3 | 20 | 3.253484/3.584700 | 3.252949/3.585312 | 3.252949/3.585312 | 3.252949/3.585312 |
| 5 | 12 | 2.515714/2.836204 | 2.515302/2.837031 | 2.515302/2.837031 | 2.515302/2.837031 |
| 5 | 16 | 2.515714/2.836204 | 2.515302/2.837031 | 2.515302/2.837031 | 2.515302/2.837031 |
| 5 | 20 | 2.515714/2.836204 | 2.515302/2.837031 | 2.515302/2.837031 | 2.515302/2.837031 |
| 10 | 12 | 1.972169/2.363262 | 1.971583/2.365523 | 1.971582/2.365523 | 1.971582/2.365523 |
| 10 | 16 | 1.972169/2.363262 | 1.971583/2.365523 | 1.971581/2.365523 | 1.971581/2.365523 |
| 10 | 20 | 1.972169/2.363262 | 1.971583/2.365523 | 1.971581/2.365523 | 1.971581/2.365523 |
| 30 | 12 | 1.559019/2.258280 | 1.556413/2.274278 | 1.556391/2.274552 | 1.556391/2.274552 |
| 30 | 16 | 1.558902/2.260327 | 1.556268/2.276615 | 1.556267/2.277028 | 1.556267/2.277028 |
| 30 | 20 | 1.558896/2.260327 | 1.556284/2.276753 | 1.556259/2.277028 | 1.556259/2.277028 |
| 100 | 12 | 1.336597/2.405656 | 1.328344/2.441312 | 1.328039/2.444874 | 1.328036/2.444874 |
| 100 | 16 | 1.327757/2.518262 | 1.317816/2.574725 | 1.317337/2.581942 | 1.317337/2.582015 |
| 100 | 20 | 1.326605/2.543319 | 1.316278/2.608134 | 1.315752/2.616923 | 1.315759/2.617072 |

At degree 20 and `Lmax=160`, the fractionation and exact tail results are:

| `l_p` | mean I | mean N | `S_N` | `zeta_max` | `tau_WLC` | terminal weight |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 2.371617 | 2.904945 | 0.505422 | 0.664904 | -0.404753 | 1.95e-27 |
| 5 | 2.162920 | 2.764531 | 0.546505 | 0.714032 | -0.411864 | 6.28e-28 |
| 10 | 1.990497 | 2.845486 | 0.639105 | 0.946723 | -0.370013 | 3.94e-25 |
| 30 | 1.843971 | 3.759897 | 0.817094 | 1.666977 | -0.246762 | 6.40e-17 |
| 100 | 1.751303 | 6.221296 | 0.933050 | 2.751615 | -0.138790 | 6.65e-10 |

Across the 60 points, the largest phase residual is below `6.8e-10`, the
largest physical-multiplier residual is below `1.0e-12`, and the largest
pressure residual is below the requested `2e-5`.  Every nematic mean length is
larger than its isotropic partner.

## Verdict and claim boundary

All finite-cutoff thermodynamic roots converge.  Every exact WLC tail exponent
is negative, and the last two length cutoffs pass the `1e-4` terminal-weight
and `1e-3` relative-change gates.  Thus the Gaussian-marginal branches are no
longer marginal because of the strong-alignment ansatz: the WLC calculation
gives a normalizable tail and converged length distribution for all five
finite persistence lengths.

The initial degree-12/16/20 scan status was

```text
wlc_modal_cutoff_not_converged
```

because the stiffest `l_p=100` branch still changes materially from degree 16
to 20 at `Lmax=160` (especially `rho_N` and the nematic mean length).  The
stiff branch was therefore continued through degrees 24 and 28, using the
physical path `l_p=10 -> 30 -> 100` before increasing modal cutoff.  The
independent reproduction command is

```bash
PYTHONPATH=src:. python -W error \
  scripts/check_chapter5_wlc_stiff_modal_refinement.py
```

At `l_p=100` and `Lmax=160`, the high-mode endpoint is:

| degree | `rho_I` | `rho_N` | mean I | mean N | `S_N` | `tau_WLC` | terminal weight |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 1.315757 | 2.617060 | 1.751302 | 6.221257 | 0.933049 | -0.138790 | 6.65e-10 |
| 24 | 1.315619 | 2.621681 | 1.751247 | 6.241119 | 0.933472 | -0.138390 | 7.05e-10 |
| 28 | 1.315598 | 2.621979 | 1.751239 | 6.242495 | 0.933502 | -0.138361 | 7.08e-10 |

From degree 24 to 28, relative changes in `rho_I`, `rho_N`, mean I, and mean N
are approximately `1.6e-5`, `1.1e-4`, `4.9e-6`, and `2.2e-4`.  All are below
the `1e-3` modal gate.  The high-mode scan therefore reports

```text
wlc_binodal_converged
```

The strongest supported statement is now:

> The finite-persistence, uniform axisymmetric WLC Chapter 5 binodal is
> thermodynamically closed, normalizable, length-cutoff converged, and
> even-Legendre-cutoff converged on the tested `l_p=3...100` range.

The rigid singularity remains recovered by the separate `l_p=1e8`
monodisperse limit check.  The finite-persistence conclusion does not claim a
uniform error bound all the way to `l_p=infinity`, and it does not close
Chapter 6 or the unified solvent-dependent free energy.
