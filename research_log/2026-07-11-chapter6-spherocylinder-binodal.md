# Chapter 6 Explicit-Solvent Spherocylinder Binodal

## Question closed in this step

Chapter 6 obtains the aligned lattice count `g(L)=2L-1` only after fixing
monodisperse cylinders parallel to the lattice axis.  The present calculation
replaces that orientation restriction by a homogeneous uniaxial ODF and puts
stacking, length mixing, orientational entropy, exact hard-body second virial,
explicit hard-sphere solvent, and an optional Maier-Saupe term in one Helmholtz
functional.  No osmotic offset, fitted `k_N`, or effective-cell substitution is
used.

This closes the finite-cutoff arbitrary-orientation thermodynamics.  It also
finds a sharper remaining obstruction: the annealed rigid-rod length tail is
not normalizable, even when every finite phase and coexistence residual closes.

## Pair geometry

For an aggregate of cylindrical length `L_l=l L_0`, diameter `D`, solvent
sphere diameter `D_s`, and rod relative angle `gamma`, the exact pair excluded
volumes used here are

```text
E_lm(gamma) = C_lm + 2 D L_l L_m |sin(gamma)|,
C_lm = pi D^2 (L_l+L_m) + 4 pi D^3/3,
E_ls = pi(D+D_s)^2 L_l/4 + pi(D+D_s)^3/6,
E_ss = 4 pi D_s^3/3.
```

The implementation verifies the identical-sphere, point-solvent, aligned,
and slender-rod limits.  Perfect alignment removes the angular term only; the
spherocylinder end-cap contribution remains.

## One free-energy ledger

Let `rho_l` and `f_l(mu)` be aggregate densities and normalized ODFs, `rho_s`
the solvent density,

```text
S_l = integral f_l P_2 dmu,
M = sum_l rho_l L_l S_l,
A_lm = double integral f_l f_m |sin(gamma)| dOmega dOmega'.
```

The dimensionless Helmholtz density is

```text
beta f = beta J sum_l rho_l
       + sum_l rho_l(log rho_l-1)
       + rho_s(log rho_s-1)
       + sum_l rho_l integral f_l log f_l dmu
       + 1/2 sum_lm rho_l rho_m(C_lm+2D L_l L_m A_lm)
       + rho_s sum_l rho_l E_ls
       + 1/2 rho_s^2 E_ss
       - 1/2 U M^2.
```

All chemical potentials and the pressure are derivatives of this same
functional.  Finite-difference tests cover aggregate and solvent density
derivatives.  The Legendre-transform pressure agrees with

```text
beta Pi = sum_l rho_l + rho_s + f_rr + f_rs + f_ss + f_MS.
```

## Euler equation and annealed mass action

With `kappa_0=pi/4`, subtract the constant angular eigenmode and define

```text
Psi_bar(mu) = 2D sum_m rho_m L_m(K[f_m](mu)-kappa_0)
              - U M P_2(mu).
f_l(mu) = exp[-L_l Psi_bar(mu)]/Q_l,
Q_l = integral exp[-L_l Psi_bar(mu)] dmu.
```

`Psi_bar` is expanded in nonconstant even Legendre modes.  This generates a
different ODF for every length from one common field; it is not a separate ODF
ansatz per species.

The mass-action form implemented by the reduced variables is

```text
log rho_l = l lambda_eff + log Q_l
            - [beta J + pi D^2 L_0 rho_mol
               + 4 pi D^3 rho_agg/3
               + rho_s pi(D+D_s)^3/6].
```

The physical monomer multiplier restores the removed constant field:

```text
lambda = lambda_eff
         + 2D kappa_0 L_0^2 rho_mol
         + pi D^2 L_0 rho_agg
         + rho_s pi(D+D_s)^2 L_0/4.
```

Omitting the `kappa_0` term breaks derivative consistency; a regression test
now fixes this gauge bookkeeping.  The explicit solvent equation is

```text
mu_s = log rho_s + rho_s E_ss + sum_l rho_l E_ls = mu_s^R.
```

At fixed molecular density a phase root closes field self-consistency,
molecular mass, aggregate count, and solvent chemical potential.  Coexistence
then eliminates `lambda_I-lambda_N` by an isotropic density solve and finds the
ordered-branch pressure zero.  Molecular and solvent lever rules are evaluated
from the resulting tie line.

## Reproduction grid

The authoritative script is
`scripts/check_chapter6_spherocylinder_binodal.py`.  It uses

```text
mu_s^R = -6,-4,-2,0
maximum Legendre degree = 12,16,20
Lmax = 20,40,80,160 (with 2,3,5,10 continuation warmups)
L_0=1, D=0.05, D_s=0.1, beta J=0
U=0 and U=0.02
quadrature points=160, finite-difference step=1e-6.
```

### Finite-cutoff `U=0` endpoints

These are degree-20, `Lmax=160` values.  Residuals are absolute values.

| `mu_s^R` | `rho_I` | `rho_N` | `rho_s,I` | `rho_s,N` | `<l>_I` | `<l>_N` | `S_N` | `tau_N` | terminal mass | `|Delta Pi|` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -6 | 7.100032 | 35.996976 | 0.002178 | 0.001311 | 3.286705 | 72.314622 | 0.997453 | 0.021226 | 0.023450 | 4.74e-6 |
| -4 | 7.099485 | 36.006707 | 0.016093 | 0.009685 | 3.286629 | 72.337208 | 0.997455 | 0.021231 | 0.023455 | <2e-5 |
| -2 | 7.095427 | 36.078490 | 0.118873 | 0.071451 | 3.286059 | 72.503592 | 0.997472 | 0.021266 | 0.023491 | <2e-5 |
| 0 | 7.065391 | 36.619359 | 0.876052 | 0.521951 | 3.281825 | 73.743737 | 0.997596 | 0.021527 | 0.023765 | <2e-5 |

Across the `U=0` grid, both phase roots and the monomer, solvent, and pressure
equalities close; the largest pressure residual is below the requested
`2e-5` tolerance and phase residuals are of order `1e-9`.  Solvent partitions
preferentially into the isotropic phase.  The nematic phase strongly enriches
long aggregates, with `<l>_N` about 22 times `<l>_I` at the largest cutoff.

### Weak Maier-Saupe response

At `U=0.02`, degree 20, the finite binodal exists for `Lmax=2,3`.  At
`Lmax=5` the ordered branch terminates before its pressure difference changes
sign; the same obstruction persists through `Lmax=160`.  At the last endpoint:

| `mu_s^R` | candidate `rho_I` | branch-end `rho_N` | phase residual | `Delta Pi` | `tau_N` | status |
|---:|---:|---:|---:|---:|---:|---|
| -6 | 2.006334 | 36.739852 | 9.76e-12 | 10.3988 | 0.021941 | ordered branch lost |
| -4 | 2.005801 | 36.739852 | 1.52e-9 | 10.4007 | 0.021941 | ordered branch lost |
| -2 | 2.001872 | 36.739852 | 3.99e-12 | 10.4149 | 0.021942 | ordered branch lost |
| 0 | 1.973191 | 36.739852 | 7.27e-11 | 10.5190 | 0.021949 | ordered branch lost |

The small phase residuals show that the individual states are valid.  The
large, same-sign pressure residual and subsequent loss of the ordered branch
show that they are not coexistence points.  Thus this attractive mean field
does not repair the rigid annealed tail; at high angular resolution it changes
the branch topology before producing a long-length binodal.  Low-mode results
that appear to retain the root are therefore not sufficient evidence.

## Infinite-length verdict

For the rigid common field,

```text
tau = lambda_eff - min_mu Psi_bar(mu),
log rho_l / l -> tau.
```

Normalizability requires `tau<0`.  For every reported `U=0` endpoint,
`tau` is positive and the terminal molecular weight remains about `2.3e-2` at
`Lmax=160`.  The mean nematic length continues to track the cutoff.  Therefore
the finite-cutoff roots are thermodynamically closed but do not converge to an
annealed infinite-length rigid-rod binodal.

`beta J sum_l rho_l` is an end cost per aggregate, not a term proportional to
`l`; it changes amplitudes but cannot change `tau`.  The Maier-Saupe attraction
also does not supply the required positive large-length penalty.  This is the
same rigid infinite-aggregation singularity isolated in Chapter 5.  The
finite-persistence WLC calculation regularizes it because bending entropy
changes the long-chain spectrum; that is the physically controlled next bridge
for Chapter 6, rather than adding an osmotic offset.

## Claim boundary and next theory step

Established here:

- exact second-virial hard-spherocylinder/hard-sphere geometry;
- arbitrary polar orientation in a homogeneous uniaxial even-Legendre basis;
- one derivative-consistent stacking/mixing/orientation/exclusion/mean-field
  Helmholtz ledger;
- explicit solvent partitioning, physical chemical potentials, pressure, and
  two-component lever rules;
- converged finite-cutoff `U=0` I-N roots and a reproducible weak-attraction
  branch-topology diagnosis;
- proof by the tail exponent and cutoff trend that the annealed rigid limit is
  not yet normalizable.

Not established:

- an infinite-length annealed rigid-rod binodal;
- a finite-packing SPT, Carnahan-Starling, Parsons-Lee, or free-volume equation
  of state;
- electrostatics, counterions, or a microscopic derivation of `J` and `U`;
- biaxial/full-`Y_lm`, spatially modulated, interfacial, or fluctuation physics.

The next controlled calculation is to replace each rigid aggregate ODF by the
finite-persistence WLC propagator while retaining the explicit hard-sphere
solvent derivatives in this ledger.  That directly tests whether the Chapter 5
tail regularization survives solvent partitioning and removes the remaining
Chapter 6 infinite-length obstruction without phenomenological offsets.
