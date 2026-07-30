# Chapter 5 Semiflexible Gaussian Closure

## Question

The rigid annealed Chapter 5 calculation has finite-cutoff I-N roots but its
nematic aggregate-length tail is non-normalizable as the cutoff is removed.
This calculation asks whether a finite persistence length supplies a derived
regularization, rather than an added osmotic offset or fitted tail penalty.

The closure follows the strong-order Gaussian treatment in H. H. Wensink,
*Macromolecules* 52, 7994 (2019), DOI `10.1021/acs.macromol.9b01421`, mapped to
the density and excluded-volume normalization used in this repository.

## Free-Energy Ledger

For aggregate number densities `rho_l`, molecular densities `c_l = l rho_l`,
Gaussian alignment parameters `alpha_l`, persistence length `l_p`, and
`C_G = sqrt(pi/2)`, the nematic free-energy density is

```text
beta f_G =
  sum_l rho_l [
      log rho_l - 1 + beta J
      + log alpha_l - 1
      + l alpha_l/(4 l_p)
  ]
  + d C_G sum_lm c_l c_m sqrt(1/alpha_l + 1/alpha_m).
```

All equations used by the solver are derivatives of this one ledger:

```text
beta mu_l =
  log rho_l + beta J + log alpha_l - 1
  + l alpha_l/(4 l_p)
  + 2 d C_G l sum_m c_m sqrt(1/alpha_l + 1/alpha_m),

beta Pi_N =
  sum_l rho_l
  + d C_G sum_lm c_l c_m sqrt(1/alpha_l + 1/alpha_m),

R_alpha,l =
  sqrt(alpha_l)
  + l alpha_l^(3/2)/(4 l_p)
  - d C_G l sum_m c_m [1 + alpha_l/alpha_m]^(-1/2).
```

The fixed-density phase solve closes

```text
beta mu_l + beta lambda_1 l = 0,
R_alpha,l = 0,
sum_l l rho_l = rho_mol.
```

The unknowns are `log rho_l`, `log alpha_l`, and `beta lambda_1`. Chemical
potentials, pressure, and the alpha derivative were checked against finite
differences of the same free energy before coexistence was attempted.

## Infinite-Tail Criterion

At finite `l_p`, the large-length alignment approaches the positive root of

```text
alpha_inf^(3/2)/(4 l_p)
  = d C_G sum_m c_m [1 + alpha_inf/alpha_m]^(-1/2).
```

The aggregate-density exponent is

```text
tau_G =
  -beta lambda_1
  - alpha_inf/(4 l_p)
  - 2 d C_G sum_m c_m
      sqrt(1/alpha_inf + 1/alpha_m).
```

The infinite aggregate and molecular sums can converge only when `tau_G < 0`.
The rigid comparison has no finite `alpha_inf` in this closure and is reported
as `gaussian_rigid_tail_undefined`.

## Coexistence Construction

At every trial nematic molecular density, the calculation:

1. solves all reaction, alignment, and mass equations in the nematic;
2. solves the exact annealed isotropic branch for
   `lambda_I(rho_I) = lambda_N`;
3. evaluates `Pi_I - Pi_N`;
4. follows the ordered branch until the pressure residual is bracketed;
5. bisects in `log rho_N`, inheriting the nearest ordered phase as the seed.

No phase pressure, chemical-potential offset, or `k_N` correction is present.

## Reproduction

```bash
PYTHONPATH=src:. python -W error \
  scripts/check_chapter5_semiflexible_gaussian.py
```

Parameters:

```text
beta J = 0
d = 1
(N_mu, N_phi) = (24, 64)
l_p = 3, 5, 10, 30, 100, infinity
Lmax = 10, 20, 40, 80
phase tolerance = 1e-7
coexistence tolerance = 2e-5
```

The script prints all internal residuals. Across the table below, the maximum
nematic phase residual is below `1e-7`, the multiplier mismatch is below
`1e-12`, and the pressure mismatch is below `2e-5`.

## Persistence and Cutoff Table

`w_L` is the molecular weight carried by the terminal aggregate length.
`alpha_min` is restricted to species with molecular weight at least `1e-4`.

| `l_p` | `Lmax` | `rho_I` | `rho_N` | `<l>_I` | `<l>_N` | `w_L` | `alpha_inf` | `tau_G` | `alpha_min` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 10 | 4.578703 | 6.009042 | 2.641736 | 4.737048 | 1.396e-1 | 15.7299 | -0.07447 | 9.9714 |
| 3 | 20 | 4.475349 | 5.917430 | 2.672821 | 5.674895 | 2.428e-2 | 15.6093 | -0.15996 | 9.8518 |
| 3 | 40 | 4.461565 | 5.914035 | 2.670614 | 5.956875 | 1.129e-3 | 15.6133 | -0.17389 | 9.8537 |
| 3 | 80 | 4.461203 | 5.914497 | 2.670531 | 5.973653 | 2.047e-6 | 15.6147 | -0.17448 | 9.8549 |
| 5 | 10 | 3.348470 | 4.529636 | 2.370746 | 4.459682 | 1.257e-1 | 18.1500 | -0.09981 | 9.3609 |
| 5 | 20 | 3.264483 | 4.467660 | 2.374485 | 5.227450 | 1.993e-2 | 18.0483 | -0.17685 | 9.2575 |
| 5 | 40 | 3.254931 | 4.469090 | 2.372146 | 5.433107 | 7.327e-4 | 18.0671 | -0.18810 | 9.2702 |
| 5 | 80 | 3.254745 | 4.469535 | 2.372096 | 5.442608 | 7.649e-7 | 18.0690 | -0.18847 | 9.2717 |
| 10 | 10 | 2.425525 | 3.468784 | 2.124900 | 4.282653 | 1.202e-1 | 23.7396 | -0.10578 | 8.6994 |
| 10 | 20 | 2.355907 | 3.435824 | 2.114248 | 4.993768 | 1.891e-2 | 23.7270 | -0.17934 | 8.6499 |
| 10 | 40 | 2.348408 | 3.442429 | 2.111958 | 5.185577 | 6.774e-4 | 23.7903 | -0.18982 | 8.6862 |
| 10 | 80 | 2.348262 | 3.443017 | 2.111913 | 5.194236 | 6.611e-7 | 23.7944 | -0.19014 | 8.6888 |
| 30 | 10 | 1.761173 | 2.836120 | 1.914226 | 4.409932 | 1.375e-1 | 42.0203 | -0.05873 | 8.4625 |
| 30 | 20 | 1.694060 | 2.843958 | 1.894292 | 5.362301 | 2.707e-2 | 42.6575 | -0.14233 | 8.6134 |
| 30 | 40 | 1.684903 | 2.866216 | 1.891008 | 5.717701 | 1.675e-3 | 43.0475 | -0.15713 | 8.7553 |
| 30 | 80 | 1.684587 | 2.868745 | 1.890894 | 5.747528 | 5.788e-6 | 43.0862 | -0.15793 | 8.7704 |
| 100 | 10 | 1.456996 | 2.768058 | 1.804505 | 4.961801 | 1.827e-1 | 89.9650 | +0.03895 | 9.6385 |
| 100 | 20 | 1.376642 | 2.841470 | 1.775398 | 6.674865 | 5.103e-2 | 94.1327 | -0.07211 | 10.3073 |
| 100 | 40 | 1.360208 | 2.908376 | 1.768940 | 7.729394 | 7.121e-3 | 96.6189 | -0.10061 | 10.8248 |
| 100 | 80 | 1.358721 | 2.924973 | 1.768354 | 7.967109 | 1.850e-4 | 97.1757 | -0.10427 | 10.9500 |
| inf | 10 | 1.164602 | 4.545395 | 1.688521 | 7.770267 | 4.241e-1 | n/a | n/a | 31.3809 |
| inf | 20 | 0.972162 | 7.528133 | 1.605514 | 16.756748 | 3.117e-1 | n/a | n/a | 88.3429 |
| inf | 40 | 0.862296 | 13.380094 | 1.554654 | 35.252569 | 2.124e-1 | n/a | n/a | 280.7338 |
| inf | 80 | 0.798807 | 24.796758 | 1.524113 | 72.556630 | 1.358e-1 | n/a | n/a | 6.855e5 |

## Cutoff Audit

Relative changes from `Lmax=40` to `80` are:

| `l_p` | `rho_I` | `rho_N` | `<l>_I` | `<l>_N` |
|---:|---:|---:|---:|---:|
| 3 | 8.10e-5 | 7.82e-5 | 3.11e-5 | 2.81e-3 |
| 5 | 5.74e-5 | 9.96e-5 | 2.10e-5 | 1.75e-3 |
| 10 | 6.23e-5 | 1.71e-4 | 2.15e-5 | 1.67e-3 |
| 30 | 1.88e-4 | 8.82e-4 | 6.01e-5 | 5.19e-3 |
| 100 | 1.09e-3 | 5.67e-3 | 3.31e-4 | 2.98e-2 |

The strict cutoff gate is `1e-3` for all four observables and `w_L < 1e-4`.
It therefore returns

```text
scan_converged=false
status=gaussian_cutoff_not_converged
check=passed
```

`check=passed` means every finite-cutoff thermodynamic root closed without a
runtime warning. It does not mean the infinite-cutoff physical claim passed.

## Interpretation

1. Finite persistence length changes the tail mechanism in the required
   direction. At `Lmax=80`, every finite `l_p` branch has a finite `alpha_inf`
   and negative `tau_G`.
2. This is not a post-hoc correction. The same finite-flexibility term changes
   alignment stationarity, chemical potentials, pressure, coexistence
   densities, and the tail exponent.
3. The rigid comparison remains singular. Its nematic coexistence density and
   mean length grow strongly with cutoff, while its terminal molecular weight
   remains large.
4. The finite-persistence branches are much better behaved, but the requested
   `1e-3` cutoff criterion is not yet met for nematic mean length. The `l_p=100`
   branch also has `w_L=1.85e-4` at `Lmax=80`.
5. Gaussian validity is marginal for `l_p=3,5,10,30`, because the significant
   support has `alpha_min` between about `8.69` and `9.85`. The `l_p=100`
   `Lmax=80` state is strong-order valid with `alpha_min=10.95`, but is the least
   cutoff-converged finite branch.

## Bounded Verdict

Finite persistence length supplies a derived regularization of the rigid
annealed polymerization singularity and produces self-consistent finite-cutoff
I-N coexistence roots with length fractionation. The data strongly support a
normalizable finite-persistence tail.

They do not yet establish a scan-wide quantitative Chapter 5 binodal because:

```text
the strict cutoff gate is not passed, and
four of five finite-persistence branches are only Gaussian-marginal.
```

The next theory steps are:

1. extend the stiff and slow-converging branches to `Lmax=160` and `320`;
2. replace the Gaussian ODF with a wormlike-chain orientational propagator for
   branches whose significant support has `alpha_min < 10`;
3. retain the same annealed reaction, pressure-equality, lever-rule, and tail
   audits when performing that WLC-SCFT upgrade.
