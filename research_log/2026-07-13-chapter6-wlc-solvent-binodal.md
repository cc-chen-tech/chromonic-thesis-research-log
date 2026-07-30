# Chapter 6 Explicit-Solvent WLC Binodal

## Question closed in this step

The rigid arbitrary-orientation Chapter 6 closure has a positive annealed
large-length exponent and therefore no normalizable infinite-length nematic
shadow.  This calculation replaces each rigid aggregate ODF by a
finite-persistence wormlike-chain propagator while retaining the explicit
hard-sphere solvent and the spherocylinder end corrections in one Helmholtz
ledger.

For the homogeneous uniaxial second-virial model tested here, finite
persistence produces I-N coexistence roots whose isotropic and nematic length
tails are both normalizable.  The roots pass independent length-cutoff,
Legendre-cutoff, phase-stationarity, chemical-potential, and pressure checks.
Thus the Chapter 5 WLC tail regularization survives the Chapter 6 solvent
partitioning bridge; it is not an artifact of omitting the solvent.

## Controlled WLC-solvent closure

For contour length `L_l=l L_0`, persistence length `l_p`, rod diameter `D`,
and solvent diameter `D_s`, the segment angular exclusion is

```text
F_ang = D L_0^2 rho_mol^2 <|sin gamma|>.
```

The orientation-independent thin-tube terms retained from the exact rigid
spherocylinder geometry are

```text
C_lm = pi D^2(L_l+L_m) + 4 pi D^3/3,
E_ls = pi(D+D_s)^2 L_l/4 + pi(D+D_s)^3/6,
E_ss = 4 pi D_s^3/3.
```

After removing the constant angular mode, the WLC propagator sees

```text
w_k = 2 D L_0^2 rho_mol kappa_k c_k
      - delta_k2 U L_0^2 rho_mol S/sqrt(5).
```

Its length partition functions close the annealed mass action,

```text
log rho_l = l mu_eff + log Qbar_l - C,
C = beta J + pi D^2 L_0 rho_mol
    + 4 pi D^3 rho_agg/3 + rho_s pi(D+D_s)^3/6.
```

The restored physical monomer chemical potential and solvent equation are

```text
mu = mu_eff + 2D kappa_0 L_0^2 rho_mol
     + pi D^2 L_0 rho_agg
     + rho_s pi(D+D_s)^2 L_0/4,
mu_s = log rho_s + rho_s E_ss + sum_l rho_l E_ls = mu_s^R.
```

The on-shell WLC term is

```text
F_WLC = -sum_l rho_l log Qbar_l + U_0 - U_an - U_MS.
```

Together with aggregate and solvent ideal terms, stacking, constant rod-rod
pairs, rod-solvent pairs, and solvent-solvent pairs, this gives one Helmholtz
functional.  Re-minimized finite differences recover the physical monomer and
solvent chemical potentials, and its Legendre-transform pressure agrees with
the virial pressure identity.

The large-length diagnostic is

```text
tau = mu_eff + zeta_max.
```

Normalizability requires `tau<0`; finite residual closure alone is not used as
evidence for an infinite-length state.

## Reproduction grid

The authoritative script is
`scripts/check_chapter6_wlc_solvent_binodal.py`.  It uses

```text
beta J=0, L_0=1, D=0.05, D_s=0.1, U=0,
quadrature points=128,
mu_s^R=-6,-4,-2 at l_p=10,
l_p=5,10,30 at mu_s^R=-4,
maximum Legendre degree=12,16,
Lmax=10,20,40 and, for the persistence scan, 80.
```

### Solvent-reservoir endpoints

The table reports degree 16 and `Lmax=40`.

| `mu_s^R` | `rho_I` | `rho_N` | `rho_s,I` | `rho_s,N` | `<l>_I` | `<l>_N` | `S_N` | `tau_I` | `tau_N` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -6 | 21.319413 | 23.632819 | 0.001689 | 0.001623 | 5.543406 | 6.900299 | 0.510105 | -0.198365 | -0.139124 |
| -4 | 21.319291 | 23.632819 | 0.012480 | 0.011989 | 5.543437 | 6.900371 | 0.510108 | -0.198364 | -0.139122 |
| -2 | 21.318387 | 23.632819 | 0.092190 | 0.088562 | 5.543662 | 6.900902 | 0.510133 | -0.198354 | -0.139110 |

The nematic phase enriches longer chains by a factor near `1.245`, while the
solvent density is lower in the nematic phase.  Over this dilute-solvent grid,
the coexistence densities and order change weakly; this is a prediction of the
specified hard-core solvent ledger, not a claim about ionic chromonic solvent
effects.

For every solvent point, the `Lmax=20 -> 40` changes are below `3.07%` in
`rho_I`, `1.98%` in `rho_N`, and `7.08%` in `<l>_N`.  The degree `12 -> 16`
changes are below `3e-9` for these observables.  Both tails remain negative.

### Persistence-length endpoints

The table reports degree 16 and `Lmax=80` at `mu_s^R=-4`.

| `l_p` | `rho_I` | `rho_N` | `<l>_I` | `<l>_N` | `<l>_N/<l>_I` | `S_N` | `tau_I` | `tau_N` | terminal mass |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 32.531741 | 35.459513 | 7.007900 | 8.549443 | 1.2200 | 0.481640 | -0.153954 | -0.119997 | 7.76e-5 |
| 10 | 21.273224 | 23.645674 | 5.544085 | 6.976953 | 1.2584 | 0.514594 | -0.198905 | -0.140285 | 2.03e-5 |
| 30 | 14.170029 | 17.261623 | 4.514297 | 6.697072 | 1.4835 | 0.647751 | -0.250410 | -0.124930 | 5.16e-5 |

Increasing persistence lowers the coexistence densities, raises nematic
order, and strengthens length fractionation.  It does not make the tested
finite-persistence tails positive.  This is the numerical bridge expected
between the flexible-chain regularization and the singular rigid limit.

From `Lmax=40 -> 80`, the largest relative changes are `0.323%` in `rho_I`,
`0.548%` in `rho_N`, and `2.271%` in `<l>_N`.  From degree `12 -> 16` at
`Lmax=80`, the largest relative change among the same observables is
`5.34e-7`.  The terminal molecular weights are at most `7.76e-5`.

Across the final grid, phase residuals are at most `4.10e-9`, physical monomer
chemical-potential residuals at most `9.90e-12`, solvent chemical-potential
residuals at most `1.62e-9`, and pressure residuals at most `2.94e-5` under a
`5e-5` coexistence tolerance.

## Physical result and claim boundary

Established here:

- one derivative-consistent finite-persistence WLC, explicit-solvent,
  hard-body Helmholtz closure;
- nontrivial homogeneous uniaxial I-N coexistence with simultaneous monomer,
  solvent, and pressure equality;
- preferential long-chain enrichment in the nematic phase;
- negative isotropic and nematic large-length exponents;
- stable coexistence observables under the tested length and Legendre
  refinements for `l_p=5,10,30`;
- survival of the Chapter 5 finite-flexibility regularization after adding the
  Chapter 6 solvent partitioning ledger.

Not established:

- uniform convergence as `l_p -> infinity`, or removal of the known rigid-rod
  singularity at the endpoint itself;
- a closed analytic scaling law for the approach to that singular limit;
- finite-packing corrections beyond second virial;
- electrostatics, counterions, salt-specific solvent physics, or microscopic
  values of `J` and `U`;
- biaxial, spatially modulated, interfacial, or fluctuation physics.

The next theoretical step is not another mechanism scan.  It is to derive the
large-`l_p` spectral asymptotics of `zeta_max`, connect it to the negative
finite-persistence `tau`, and determine the crossover scale at which the
normalizable WLC tail approaches the rigid annealed singularity.
