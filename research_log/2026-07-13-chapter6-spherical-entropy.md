# Chapter 6 full-sphere rigid-cylinder entropy

## Question closed in this stage

Chapter 6 derives a lattice mixing entropy for rigid cylinders under the
assumption that every cylinder is parallel. The future-work section asks how
to incorporate a general orientation distribution and the Onsager excluded
volume.

The previous untracked `chapter6_entropy.py` draft did not answer the full
question: its ODF depends only on `mu=cos(theta)`, so it contains only `m=0`
Legendre modes. This stage implements a tracked full-`S^2` theory that can
represent arbitrary apolar ODFs, including rotated and biaxial fields.

## Thesis-to-Onsager derivation

The negative of the Chapter 6 aligned-cell mixing entropy is

```text
beta F_cell
  = N log(N/M) + (M-Ng)/g log(1-Ng/M),
```

where `M` is the placement volume and `g=2L-1` is the aligned excluded-cell
count. With `x=Ng/M`, its controlled dilute expansion is

```text
beta F_cell
  = N[log(N/M)-1]
    + N^2 g/(2M)
    + N^3 g^2/(6M^2)
    + O(M x^4/g).
```

Thus the thesis formula reduces to ideal translational mixing plus a second
virial term. This is the mathematically controlled point at which the scalar
aligned `g` becomes a pair kernel `E_ab(Omega,Omega')`. Directly replacing
`g` by one ODF-averaged number inside the finite-density logarithm would not
be an exact counting identity.

The reproduction uses `N=20`, `M=200000`, and `g=7`. The ratio of the exact
remainder to `N^3 g^2/(6M^2)` differs from one by

```text
3.50148295146e-4.
```

## Full-sphere functional

Use the normalized measure

```text
dmu_0=dOmega/(4pi),       integral dmu_0=1,
```

and orientation-resolved number densities

```text
psi_a(Omega)=rho_a f_a(Omega),
integral f_a dmu_0=1,
f_a(Omega)=f_a(-Omega).
```

Translation and orientation are one ideal functional:

```text
beta F_id/V
  = sum_a integral psi_a(log psi_a-1)dmu_0
  = sum_a rho_a[log rho_a-1+integral f_a log f_a dmu_0].
```

The implemented particle shape is a finite spherocylinder, not a flat-ended
cylinder. For finite spherocylinders, the complete pair excluded volume is

```text
E_ab(gamma)
  = pi D^2(L_a+L_b) + 4pi D^3/3
    + 2D L_a L_b |sin gamma|.
```

The hard-particle excess free energy is

```text
beta F_ex/V
  = 1/2 sum_ab rho_a rho_b
      integral integral f_a f_b E_ab dmu_0 dmu_0'.
```

The rotationally invariant Maier-Saupe term is

```text
beta F_MS/V
  = -U/2 integral integral h(Omega)h(Omega')
      P2(Omega dot Omega') dmu_0 dmu_0',
h(Omega)=sum_a rho_a L_a f_a(Omega).
```

With

```text
Q_a=integral f_a(3uu-I)/2 dmu_0,
```

the pair average is exactly

```text
<P2>_ab=(2/3)Q_a:Q_b.
```

This removes any need to select a director. In the axisymmetric limit it
reduces to

```text
F_MS/V=-U[sum_a rho_a L_a S_a]^2/2,
```

which is the normalization of the tracked Chapter 6 spherocylinder model.

## Variational closure

At fixed aggregate densities, the ODF equation is

```text
log f_a(Omega)+1
  + sum_b rho_b 2D L_a L_b
      integral f_b(Omega')|sin gamma|dmu_0'
  - U L_a sum_b rho_b L_b
      integral f_b(Omega')P2(cos gamma)dmu_0'
  = lambda_a.
```

The implementation evaluates this derivative analytically and subtracts its
`f_a`-weighted gauge. A damped log-ODF iteration solves the equivalent
Boltzmann equation with free-energy backtracking.

For a nonaxisymmetric two-species state containing both Onsager and
Maier-Saupe fields, the maximum relative discrepancy between the analytic
directional derivative and a central free-energy difference is

```text
5.68296131670e-9.
```

Starting from two differently directed Watson ODFs, the low-density solver
reaches a stationary root in 32 accepted steps. Its maximum Euler residual is

```text
6.19322815254e-10,
```

and no accepted step increases the free energy.

Two additional solver regimes close numerical gaps that the low-density test
cannot expose. For a finite-density, generically directed state, the Euler
residual is `8.22481638352e-9` and the antipodal mismatch is exactly zero at
the represented precision. For a deliberately extreme Maier-Saupe field
`U=1000`, the solver retains normalized log probabilities down to
`log f=-1494.66800304` and reaches residual `8.80561401573e-9`. Linear ODF
entries may underflow there, but the variational calculation does not take a
logarithm of those underflowed entries.

`stationary` is intentionally not called `equilibrium`. A strong-field
counterexample makes the distinction explicit: with `D=1e-12` and `U=10`, an
isotropic initialization is already an Euler root at free-energy density
`-0.999999999999`, while a `kappa=20` Watson competitor has lower free-energy
density `-2.62503453655`. Selecting a phase therefore requires stability
analysis and competing initializations after solving the self-consistency
equation.

## Full-sphere checks

The tensor-product quadrature uses Gauss-Legendre polar nodes and uniform
azimuths with exact antipodal partners. The final diagnostic reports:

```text
sphere_weight_error=0
sphere_antipodal_error=7.77156117238e-16
isotropic_onsager_error=1.60852098072e-05
isotropic_field_range=1.08430803506e-05
y22_onsager_error=1.81832398512e-05
y22_p2_error=6.38378239159e-16
rotation_free_energy_error=8.35267272015e-10
axisymmetric_max_term_error=3.55395816615e-08
dilute_cell_cubic_remainder_ratio_error=4.99999996961e-9
finite_density_apolarity_error=0
strong_meanfield_min_log_odf=-1494.66800304
```

The `Y_22` test is decisive: it directly verifies the nonaxisymmetric
Onsager eigenvalue `-pi/32` and Maier-Saupe kernel eigenvalue `1/5`. An
axisymmetric-only implementation cannot pass this test by construction.

For Watson concentrations `kappa=(0,4,16)`, the self excluded-volume averages
and orientation entropies are

```text
<|sin gamma|> = 0.785382078188, 0.628239917327, 0.313693300197
int f log f   = 0,              0.711168342918, 2.39370712069.
```

Alignment therefore lowers angular excluded volume while increasing the
orientational entropy cost. The finite-cylinder end contribution remains
when the angular term tends to zero.

The `kappa=16` angular pair average was also evaluated at sphere orders
`(N_mu,N_phi)=(44,132),(52,156),(60,180)`:

```text
0.313803681333, 0.313831002197, 0.313845698960.
```

The adjacent changes decrease from `2.73208641508e-5` to
`1.46967620864e-5`. This is a cutoff-convergence gate for the raw angular
observable; it is not an extrapolation to an exact infinite-grid value.

## Relation to recent work

El Moumane, te Vrugt, Lowen, and Wittmann, *J. Chem. Phys.* **160**, 094903
(2024), doi:10.1063/5.0188117, formulate fundamental-measure descriptions of
general orientational order for hard cylinders and related shapes. This
supports full orientation resolution as the correct state space and identifies
FMT as the later finite-density extension. The present result deliberately
stops where the hard-particle excess is exact through second order in density,
so the thesis-to-Onsager bridge and all normalization factors remain
controlled. The Maier-Saupe term is a phenomenological quadratic mean field
unless a microscopic attractive pair potential is specified.

## Reproduction

Run:

```bash
PYTHONPATH=src:. python scripts/check_chapter6_spherical_entropy.py
```

The final line must be

```text
check=passed: Chapter 6 full-sphere hard-particle entropy closed through second virial order
```

Focused verification:

```bash
pytest -q tests/test_chapter6_spherical_entropy.py
```

Final verification on the working branch reports:

```text
Chapter 6 focused tests: 31 passed
Adjacent Chapter 5/6 spherical and geometry regressions: 59 passed
Full repository suite: 655 passed, 10 failed
```

All ten full-suite failures are in the unrelated dirty
`tests/test_chapter5_residual.py`: one missing continuation-history attribute
and nine `scripts.*` import failures. No Chapter 6 test fails. An independent
follow-up review found no remaining actionable issue after the stationarity,
zero-density, quadrature-metadata, and ultradilute-series fixes.

## Claim boundary and next problem

This stage establishes:

- the controlled low-density continuation of the thesis aligned-cell entropy;
- a homogeneous arbitrary-apolar-ODF free energy for finite rigid
  spherocylinders;
- one rotationally invariant functional combining hard-particle exclusion
  exact through second virial order with a phenomenological Maier-Saupe term;
- its analytic ODF derivative and full-sphere fixed-count stationary roots in
  the documented low-density, finite-density, and strong-field regimes;
- isotropic, axisymmetric, rotated-biaxial, angular-cutoff, and strong-field
  checks.

It does not establish:

- an exact arbitrary-orientation lattice count at finite packing fraction;
- a full FMT or scaled-particle correction;
- spatially modulated columnar, smectic, crystalline, or interfacial phases;
- the annealed length-distribution binodal after replacing the Chapter 5
  angular sector by this full-sphere functional;
- solvent, salt, counterion, or crowding mechanisms.
- that every stationary root returned by one initialization is a local or
  global free-energy minimum; phase selection still requires stability tests
  and competing initializations.

The next theory step is not another angular correction. It is to insert this
full-sphere ODF functional into the already closed annealed length-distribution
thermodynamics and determine whether the equilibrium homogeneous I-N branch
remains uniaxial or admits a lower full-sphere perturbation.
